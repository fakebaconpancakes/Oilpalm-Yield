// =====================================================
// Johor oil palm – monthly Sentinel-2 indices per district
// SAFE VERSION: one export task per year (2019–2026)
// =====================================================

// ========== 1. JOHOR DISTRICTS (geoBoundaries, up to date) ==========
var johorState = ee.FeatureCollection('FAO/GAUL/2015/level1')
  .filter(ee.Filter.eq('ADM1_NAME', 'Johor')).geometry();

var districts = ee.FeatureCollection('WM/geoLab/geoBoundaries/600/ADM2')
  .filter(ee.Filter.eq('shapeGroup', 'MYS'))
  .filterBounds(johorState)
  .map(function (f) {
    var inside = f.geometry().centroid(100).intersects(johorState, 100);
    return f.set('inJohor', inside);
  })
  .filter(ee.Filter.eq('inJohor', true));

var NAME_FIELD = 'shapeName';
print('Districts found:', districts.aggregate_array(NAME_FIELD));
Map.centerObject(districts, 8);
Map.addLayer(districts, {color: 'red'}, 'Johor districts');

// ========== 2. OIL PALM MASK (built into Earth Engine) ==========
var palm = ee.ImageCollection('BIOPAMA/GlobalOilPalm/v1_2')
  .select('classification').mosaic().gt(0);   // 1 = industrial, 2 = smallholder
Map.addLayer(palm.selfMask(), {palette: ['orange']}, 'Oil palm');

// ========== 3. VEGETATION INDICES + CLOUD REMOVAL ==========
function addIndices(img) {
  var scl = img.select('SCL');
  var clear = scl.eq(4).or(scl.eq(5));                  // keep clear pixels only
  var s = img.select(['B3', 'B4', 'B5', 'B8']).divide(10000);
  var ndvi = s.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var ndre = s.normalizedDifference(['B8', 'B5']).rename('NDRE');
  var gci  = s.select('B8').divide(s.select('B3')).subtract(1).rename('GCI');
  return ee.Image.cat([ndvi, ndre, gci]).toFloat()
    .updateMask(clear).updateMask(palm);
}

// Blank backup image so months with no satellite images don't crash
var emptyImg = ee.Image.constant([0, 0, 0]).toFloat()
  .rename(['NDVI', 'NDRE', 'GCI']).updateMask(0);

var reducer = ee.Reducer.median()
  .combine({reducer2: ee.Reducer.count(), sharedInputs: true});

// ========== 4. FUNCTION: build table for one period ==========
function buildTable(startDate, nMonths) {
  var start = ee.Date(startDate);
  return ee.FeatureCollection(ee.List.sequence(0, nMonths - 1).map(function (m) {
    var s = start.advance(m, 'month');
    var e = s.advance(1, 'month');
    var col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
      .filterDate(s, e)
      .filterBounds(districts);
    var img = col.map(addIndices)
      .merge(ee.ImageCollection([emptyImg]))
      .median();
    return img.reduceRegions({
        collection: districts,
        reducer: reducer,
        scale: 20,
        tileScale: 8
      })
      .map(function (f) {
        return ee.Feature(null, {
          district: f.get(NAME_FIELD),
          year: s.get('year'),
          month: s.get('month'),
          n_images: col.size(),                 // satellite passes that month
          NDVI: f.get('NDVI_median'),
          NDRE: f.get('NDRE_median'),
          GCI: f.get('GCI_median'),
          valid_pixels: f.get('NDVI_count')     // clear palm pixels (0 = fully cloudy)
        });
      });
  })).flatten();
}

// ========== 5. CREATE ONE EXPORT TASK PER YEAR ==========
var FIRST_YEAR = 2019;
var LAST_YEAR = 2026;
var LAST_MONTH_OF_LAST_YEAR = 9;   // 2026 data up to September

for (var y = FIRST_YEAR; y <= LAST_YEAR; y++) {
  var nMonths = (y === LAST_YEAR) ? LAST_MONTH_OF_LAST_YEAR : 12;
  var table = buildTable(y + '-01-01', nMonths);

  Export.table.toDrive({
    collection: table,
    description: 'johor_s2_' + y,
    folder: 'johor_s2',
    fileFormat: 'CSV',
    selectors: ['district', 'year', 'month', 'n_images',
                'NDVI', 'NDRE', 'GCI', 'valid_pixels']
  });
}

print('Done. Go to the Tasks tab and click RUN on each of the 8 tasks.');