"""State-level Extra Trees ablation, with a separate causal climate-warning export."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

SEED = 42
TARGET = 'ffb_yield_state'
LEADS = (1, 3, 6, 12)
DEVELOPMENT_YEARS = (2021, 2022)
TEST_START = pd.Timestamp('2023-01-01')
TEST_END = pd.Timestamp('2025-05-01')
GROUPS = ('A0', 'A1')

PAPER_PREDICTORS = {
    'Temperature range': 'temperature_range',
    'Surface pressure': 'surface_pressure',
    'Earth skin temperature': 'earth_skin_temperature',
    'Specific humidity': 'specific_humidity',
    'Precipitation': 'precipitation',
    'Cloud amount': 'cloud_amount',
    'Rain days': 'rain_days',
    'Wind speed': 'wind_speed',
    'Rainfall': 'rainfall_mm',
    'Solar irradiance': 'solar_radiation',
    'Relative humidity': 'humidity',
    'Profile soil moisture': 'profile_soil_moisture',
    'Surface soil wetness': 'surface_soil_wetness',
    'Root zone soil wetness': 'root_zone_soil_wetness',
    'Minimum temperature': 'temp_min',
    'Maximum temperature': 'temp_max',
}
SOURCE_ALIASES = {'temperature_range': 'temp_range', 'earth_skin_temperature': 'skin_temp',
                  'surface_soil_wetness': 'soil_wet_surface', 'root_zone_soil_wetness': 'soil_wet_root',
                  'profile_soil_moisture': 'soil_wet_profile'}


@dataclass(frozen=True)
class Settings:
    min_samples_leaf: int = 2
    max_depth: int | None = None
    max_features: float = 1.0


GRID = (Settings(2), Settings(5), Settings(3, 8), Settings(2, 8, .7))


def relative_path(path):
    """Display project paths without exposing the computer's directory names."""
    path = Path(path)
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix() or '.'
    except ValueError:
        return path.name


def metrics(actual, predicted):
    return {'MAE': float(mean_absolute_error(actual, predicted)),
            'RMSE': float(np.sqrt(mean_squared_error(actual, predicted))),
            'R2': float(r2_score(actual, predicted)), 'n': int(len(actual))}


def readable(table):
    result = table.drop(columns=['MAE', 'RMSE', 'R2'], errors='ignore').copy()
    result['Average miss (kg/ha/month)'] = (table.MAE * 1000).round(1)
    result['RMSE (kg/ha/month)'] = (table.RMSE * 1000).round(1)
    result['R2 (%)'] = (table.R2 * 100).round(1)
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def paper_mapping(data):
    return pd.DataFrame([{'paper_predictor': label, 'expected_column': column,
                          'source_column': SOURCE_ALIASES.get(column, column),
                          'available': bool(column in data and data[column].notna().any()),
                          'note': ('Separate precipitation field absent; rainfall is not duplicated.' if column == 'precipitation'
                                   else 'GWETPROF relative saturation per supplied notes; not PRMC volumetric moisture; paper units not matched.' if column == 'profile_soil_moisture'
                                   else 'Supplied definition: days >=1 mm; fractional CSV values require aggregation clarification.' if column == 'rain_days'
                                   else 'Named variable type mapped; upstream units/definitions not independently verified.')}
                         for label, column in PAPER_PREDICTORS.items()])


def load_inputs(state_path):
    state = pd.read_csv(state_path, parse_dates=['date']).sort_values('date').reset_index(drop=True)
    required = {'date', TARGET, 'yield_estimated', 'ONI'}
    if missing := required - set(state):
        raise ValueError(f'Missing state fields: {sorted(missing)}')
    expected = pd.date_range(state.date.min(), state.date.max(), freq='MS')
    if not pd.DatetimeIndex(state.date).equals(expected):
        raise ValueError('State rows must be unique consecutive monthly dates.')
    data = state
    data['year'], data['month'] = data.date.dt.year, data.date.dt.month
    return data


def make_design(data, lead, label_delay=0, exclude_2006=False):
    """All measured inputs precede the forecast target by the configured horizon.

    Main forests receive NO yield history, calendar variables or cloud gate.
    Calendar month is used only for the separate seasonal benchmarks/normal.
    """
    if lead not in LEADS or label_delay < 0:
        raise ValueError('Invalid forecast lead or yield publication delay.')
    mapping = paper_mapping(data)
    sources = mapping.loc[mapping.available, 'expected_column'].tolist()
    if not sources:
        raise ValueError('No paper predictor is available.')
    feature = {}
    for source in sources:
        known = data[source].shift(lead)
        feature[f'{source}_origin'] = known
        feature[f'{source}_mean12'] = known.rolling(12, min_periods=12).mean()
    a0 = list(feature)
    # ONI is a centered three-month series; origin month's ONI is unavailable.
    for offset in (1, 5, 11, 17, 23):
        feature[f'ONI_origin_minus_{offset}'] = data.ONI.shift(lead + offset)
    feature['ONI_max_12to24'] = data.ONI.shift(lead + 11).rolling(13).max()
    feature['ONI_mean_6to12'] = data.ONI.shift(lead + 5).rolling(7).mean()
    a1 = list(feature)
    X = pd.DataFrame(feature).replace([np.inf, -np.inf], np.nan)
    label = data[TARGET].astype(float).where(data.yield_estimated.eq(0))
    if exclude_2006:
        label = label.mask(data.year.eq(2006))
    meta = pd.DataFrame({'date': data.date, 'year': data.year, 'month': data.month,
                         'origin': data.date - pd.DateOffset(months=lead),
                         'label': label, 'estimated': data.yield_estimated})
    meta['eligible'] = label.notna() & data.yield_estimated.eq(0)
    meta['label_cutoff'] = meta.origin - pd.DateOffset(months=label_delay)
    return X, meta, {'A0': a0, 'A1': a1}


def training_ids(meta, origin, label_delay=0):
    cutoff = pd.Timestamp(origin) - pd.DateOffset(months=label_delay)
    return meta.index[meta.eligible & meta.date.le(cutoff)]


def fit_model(X, meta, columns, settings, origin, trees=300, target_mode='raw', label_delay=0):
    ids = training_ids(meta, origin, label_delay)
    if len(ids) < 36:
        raise ValueError('At least 36 earlier reported target months are required.')
    train = meta.loc[ids]
    normal = train.groupby('month').label.mean().reindex(range(1, 13))
    if normal.isna().any():
        raise ValueError('Every calendar month needs an earlier seasonal normal.')
    y = train.label.to_numpy().copy()
    if target_mode == 'anomaly':
        y -= train.month.map(normal).to_numpy()
    elif target_mode != 'raw':
        raise ValueError('Unknown target transformation.')
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', MinMaxScaler()),
        ('forest', ExtraTreesRegressor(n_estimators=trees, criterion='squared_error',
                                      random_state=SEED, n_jobs=1, **asdict(settings)))])
    model.fit(X.loc[ids, columns], y)
    return model, normal, ids


def predict_cohort(X, meta, columns, settings, dates, lead, variant,
                   trees=300, monthly=True, target_mode='raw', label_delay=0):
    ids = meta.index[meta.date.isin(dates)]
    records, cache = [], {}
    for i in ids:
        row = meta.loc[i]
        key = str(row.date) if monthly else int(row.year)
        if key not in cache:
            fitted, normal, train_ids = fit_model(X, meta, columns, settings, row.origin,
                                                  trees, target_mode, label_delay)
            cache = {key: (fitted, normal, train_ids, row.origin)}
        fitted, normal, train_ids, fit_origin = cache[key]
        p = float(fitted.predict(X.loc[[i], columns])[0])
        if target_mode == 'anomaly':
            p += float(normal.loc[row.month])
        train = meta.loc[train_ids]
        same_month = train[train.month.eq(row.month)]
        records.append({'h': lead, 'variant': variant, 'date': row.date, 'origin': row.origin,
                        'model_fit_origin': fit_origin, 'latest_training_label': train.date.max(),
                        'training_months': len(train_ids), 'y': row.label, 'p': max(p, 0),
                        'seasonal_normal': float(normal.loc[row.month]),
                        'same_month_last_year': float(same_month.iloc[-1].label),
                        'missing_inputs': int(X.loc[i, columns].isna().sum()),
                        'inputs_empty_in_training': int(X.loc[train_ids, columns].isna().all().sum())})
    result = pd.DataFrame(records)
    assert result.latest_training_label.le(result.origin - pd.DateOffset(months=label_delay)).all()
    return result


def _development_task(X, meta, columns, settings, dates, lead, variant, trees, label_delay):
    p = predict_cohort(X, meta, columns, settings, dates, lead, variant, trees,
                      monthly=False, label_delay=label_delay)
    return {'h': lead, 'variant': variant, **asdict(settings), **metrics(p.y, p.p)}


def select_shared_settings(X, meta, groups, lead, trees, workers, label_delay):
    dates = meta.loc[meta.eligible & meta.year.isin(DEVELOPMENT_YEARS), 'date']
    assert dates.max() < TEST_START
    jobs = [(index, variant) for index in range(len(GRID)) for variant in GROUPS]
    completed = joblib.Parallel(n_jobs=workers)(joblib.delayed(_development_task)(
        X, meta, groups[variant], GRID[index], dates, lead, variant, trees, label_delay)
        for index, variant in jobs)
    trials = pd.DataFrame([dict(row, candidate=index) for (index, _), row in zip(jobs, completed)])
    # One shared recipe across both variants isolates the ONI predictor addition.
    average = trials.assign(MSE=trials.RMSE ** 2).groupby('candidate', sort=True).MSE.mean()
    index = int(average.idxmin())
    return GRID[index], trials, {'candidate': index, 'mean_development_MSE': float(average.loc[index]),
                                'settings': asdict(GRID[index]), 'validation_months_per_variant': len(dates)}


def _one_forecast(X, meta, columns, settings, date, lead, variant, trees, label_delay):
    return predict_cohort(X, meta, columns, settings, [date], lead, variant, trees,
                          monthly=True, label_delay=label_delay)


def score_main(predictions):
    rows = []
    for lead, cohort in predictions.groupby('h'):
        reference = cohort[cohort.variant.eq('A0')]
        for variant in GROUPS:
            group = cohort[cohort.variant.eq(variant)]
            assert group.date.tolist() == reference.date.tolist()
            np.testing.assert_array_equal(group.y, reference.y)
            rows.append({'h': int(lead), 'variant': variant, **metrics(group.y, group.p)})
        for label, field in [('Seasonal mean', 'seasonal_normal'), ('Same month last year', 'same_month_last_year')]:
            rows.append({'h': int(lead), 'variant': label, **metrics(reference.y, reference[field])})
    return pd.DataFrame(rows)


def ablation_changes(results):
    rows = []
    for lead, cohort in results.groupby('h'):
        indexed = cohort.set_index('variant')
        for candidate, reference in [('A1', 'A0')]:
            before, after = indexed.loc[reference], indexed.loc[candidate]
            rows.append({'h': int(lead), 'comparison': f'{candidate} versus {reference}',
                         'MAE_reduction_percent': float((1 - after.MAE / before.MAE) * 100),
                         'RMSE_reduction_percent': float((1 - after.RMSE / before.RMSE) * 100),
                         'R2_change_percentage_points': float((after.R2 - before.R2) * 100)})
    return pd.DataFrame(rows)


def score_warning_predictions(predictions):
    observed = predictions[predictions.y.notna()]
    rows = []
    for label, cohort in [('All actual export months', observed),
                           ('Same main evaluation months', observed[observed.date.between(TEST_START, TEST_END)])]:
        for target in ['Reconstructed yield', 'Yield anomaly']:
            actual = cohort.y if target == 'Reconstructed yield' else cohort.y - cohort.seasonal_normal
            model = cohort.p if target == 'Reconstructed yield' else cohort.elnino_warning
            baseline = cohort.seasonal_normal if target == 'Reconstructed yield' else np.zeros(len(cohort))
            for name, values in [('Climate warning model', model), ('Zero warning (normal yield)', baseline)]:
                rows.append({'cohort': label, 'scored_target': target, 'model': name, **metrics(actual, values)})
    return pd.DataFrame(rows)


def build_warning(data, trees=300, label_delay=0, years=range(2019, 2027)):
    X, meta, groups = make_design(data, 1, label_delay)
    columns = groups['A1']
    assert not any(name.startswith('sat_') or name.startswith('ffb') for name in columns)
    all_predictions, audits, trials = [], [], []
    for year in years:
        dates = meta.loc[meta.year.eq(year), 'date']
        if dates.empty:
            continue
        development = meta.loc[meta.eligible & meta.year.isin([year - 2, year - 1]), 'date']
        if len(development) < 12:
            raise ValueError('Warning selection needs at least twelve earlier observed validation months.')
        losses = []
        for candidate, settings in enumerate(GRID):
            p = predict_cohort(X, meta, columns, settings, development, 1, 'climate warning',
                              trees, monthly=False, target_mode='anomaly', label_delay=label_delay)
            loss = metrics(p.y, p.p)
            trials.append({'export_year': year, 'candidate': candidate, **asdict(settings), **loss})
            losses.append(loss['RMSE'] ** 2)
        best = int(np.argmin(losses))
        predicted = predict_cohort(X, meta, columns, GRID[best], dates, 1, 'climate warning',
                                   trees, monthly=False, target_mode='anomaly', label_delay=label_delay)
        predicted['elnino_warning'] = predicted.p - predicted.seasonal_normal
        predicted['year'], predicted['month'] = predicted.date.dt.year, predicted.date.dt.month
        assert predicted.latest_training_label.lt(pd.Timestamp(year, 1, 1)).all()
        all_predictions.append(predicted)
        audits.append({'year': year, 'selected_candidate': best, 'settings': json.dumps(asdict(GRID[best])),
                       'validation_start': str(development.min().date()),
                       'validation_end': str(development.max().date()),
                       'validation_months': len(development), 'validation_MSE': float(losses[best]),
                       'fit_origin': str(predicted.model_fit_origin.iloc[0].date()),
                       'latest_training_label': str(predicted.latest_training_label.iloc[0].date()),
                       'training_months': int(predicted.training_months.iloc[0]),
                       'features': ';'.join(columns), 'target': 'departure from earlier-data monthly normal'})
        print(f'Warning {year}: selected using {len(development)} earlier actual validation months.', flush=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    warning = predictions[['year', 'month', 'elnino_warning']].round({'elnino_warning': 4})
    assert not warning.duplicated(['year', 'month']).any()
    assert np.isfinite(warning.elnino_warning).all()
    return warning, predictions, pd.DataFrame(audits), pd.DataFrame(trials), score_warning_predictions(predictions)


def plots(predictions, results, warning_predictions, data, directory, dpi=160, vector_formats=()):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    def save(figure, name):
        figure.savefig(directory / (name + '.png'), dpi=dpi)
        for format_name in vector_formats:
            if format_name not in ('pdf', 'svg'):
                raise ValueError('Supported vector formats are pdf and svg.')
            figure.savefig(directory / (name + '.' + format_name))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'A0': '#687584', 'A1': '#257de0', 'Seasonal mean': '#ed8a50'}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, field, multiplier, label in [(axes[0], 'MAE', 1000, 'Average miss (kg/ha/month)'),
                                         (axes[1], 'R2', 100, 'R2 (%; not accuracy)')]:
        x = np.arange(len(LEADS))
        for number, variant in enumerate(colors):
            values = results[results.variant.eq(variant)].set_index('h').reindex(LEADS)
            ax.bar(x + (number - 1) * .24, values[field] * multiplier,
                   width=.23, label=variant, color=colors[variant])
        ax.set_xticks(x, LEADS)
        ax.set_xlabel('Months ahead')
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(frameon=False, ncol=2)
    figure.suptitle('Johor state ablation: same 29 observed months, January 2023-May 2025')
    figure.tight_layout()
    save(figure, 'ablation_comparison')
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(11, 4))
    cohort = predictions[predictions.h.eq(1)]
    reference = cohort[cohort.variant.eq('A0')]
    ax.plot(reference.date, reference.y * 1000, label='Actual yield', color='#222222', linewidth=2)
    ax.plot(reference.date, reference.seasonal_normal * 1000, label='Seasonal mean',
            color=colors['Seasonal mean'], linestyle='--', linewidth=1.6)
    for variant in GROUPS:
        group = cohort[cohort.variant.eq(variant)]
        ax.plot(group.date, group.p * 1000, label=variant, color=colors[variant], alpha=.8)
    ax.set_ylabel('FFB yield (kg/ha/month)')
    ax.set_title('One-month-ahead yield forecasts: January 2023-May 2025')
    ax.legend(frameon=False, ncol=4)
    ax.grid(alpha=.2)
    figure.tight_layout()
    save(figure, 'one_month_predictions')
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(11, 4))
    ax.plot(warning_predictions.date, warning_predictions.elnino_warning * 1000, color='#257de0', label='Climate warning')
    ax.axhline(0, color='#888888', linewidth=.8)
    ax.set_ylabel('Yield anomaly (kg/ha/month)')
    ax.set_title('Separate climate-only warning; negative values indicate below-normal yield')
    second = ax.twinx()
    oni = data[data.date.isin(warning_predictions.date)]
    second.plot(oni.date, oni.ONI, color='#ed8a50', alpha=.45, label='Historical ONI (context)')
    second.set_ylabel('ONI (degrees C)')
    lines = ax.get_lines()[:1] + second.get_lines()
    ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc='lower right')
    figure.tight_layout()
    save(figure, 'climate_warning')
    plt.close(figure)


def run(state_path, output_dir, trees=300, workers=2, label_delay=0):
    started = time.monotonic()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    data = load_inputs(state_path)
    mapping = paper_mapping(data)
    mapping.to_csv(directory / 'paper_feature_mapping.csv', index=False)
    protocol = {'algorithm': 'ExtraTreesRegressor', 'random_seed': SEED, 'trees': trees,
                'development_years': list(DEVELOPMENT_YEARS), 'test_start': str(TEST_START.date()),
                'test_end': str(TEST_END.date()), 'expected_test_months': 29, 'leads': list(LEADS),
                'feature_groups': {'A0': 'Available same-quantity paper predictors',
                                   'A1': 'A0 plus seven ONI history/summary features'},
                'available_paper_predictors': int(mapping.available.sum()), 'paper_predictor_types': 16,
                'baseline_status': 'Expanded paper-style baseline; not an exact replication. Upstream units/definitions unverified.',
                'preprocessing': 'Training-only median imputation and MinMax scaling; raw yield target.',
                'selection': 'Minimize equal-weight mean development MSE across A0/A1; one shared recipe per lead.',
                'refitting': 'Annual fits for development; monthly fits for main evaluation.',
                'settings_grid': [asdict(settings) for settings in GRID], 'label_delay_months': label_delay,
                'origin_assumption': 'Origin-month weather available after month closes; actual release delays unverified.',
                'training': 'Same reported target dates for all variants; no estimated targets; no target-history input.',
                'scope': 'State climate-only ablation; no satellite inputs or district data access.',
                'cloud_aware_model': False, 'historical_data_comparison': False,
                'test_status': 'Retrospective: these months were examined in earlier project experiments.',
                'warning': 'Separate climate-only anomaly model, annually selected using previous two years only.',
                'source_quality': '2006 monthly cells retained; printed totals disagree. Separate fixed-recipe exclusion sensitivity.',
                'input_sha256': {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                 for path in [state_path]}}
    write_json(directory / 'protocol.json', protocol)
    print(f'Paper baseline coverage: {mapping.available.sum()}/16 predictor types. A0 is adapted.', flush=True)
    selections, designs, selection_rows = {}, {}, []
    for lead in LEADS:
        X, meta, groups = make_design(data, lead, label_delay)
        settings, trials, details = select_shared_settings(X, meta, groups, lead, trees, workers, label_delay)
        selections[str(lead)] = details
        selection_rows.append(trials)
        designs[lead] = (X, meta, groups, settings)
        print(f'Lead {lead}: shared settings selected on 2021-2022: {asdict(settings)}', flush=True)
    pd.concat(selection_rows, ignore_index=True).to_csv(directory / 'development_trials.csv', index=False)
    write_json(directory / 'frozen_settings.json', selections)
    frozen_hash = hashlib.sha256((directory / 'frozen_settings.json').read_bytes()).hexdigest()
    print('All settings frozen. Evaluating A0/A1 on the same 29 months.', flush=True)
    predictions = []
    for lead in LEADS:
        X, meta, groups, settings = designs[lead]
        dates = meta.loc[meta.eligible & meta.date.between(TEST_START, TEST_END), 'date']
        assert len(dates) == 29
        pieces = joblib.Parallel(n_jobs=workers)(joblib.delayed(_one_forecast)(
            X, meta, groups[variant], settings, date, lead, variant, trees, label_delay)
            for variant in GROUPS for date in dates)
        predictions.append(pd.concat(pieces, ignore_index=True))
        print(f'Lead {lead}: completed both variants.', flush=True)
    P = pd.concat(predictions, ignore_index=True)
    results = score_main(P)
    P.to_csv(directory / 'predictions.csv', index=False)
    results.to_csv(directory / 'results.csv', index=False)
    readable(results).to_csv(directory / 'results_readable.csv', index=False)
    ablation_changes(results).to_csv(directory / 'ablation_changes.csv', index=False)
    P.drop(columns=['y', 'p', 'seasonal_normal', 'same_month_last_year']).to_csv(directory / 'forecast_audit.csv', index=False)
    # Fixed-recipe source-quality sensitivity, never used to choose the main model.
    quality = []
    for lead in LEADS:
        X, meta, groups = make_design(data, lead, label_delay, exclude_2006=True)
        settings = designs[lead][3]
        dates = meta.loc[meta.eligible & meta.date.between(TEST_START, TEST_END), 'date']
        pieces = joblib.Parallel(n_jobs=workers)(joblib.delayed(_one_forecast)(
            X, meta, groups[variant], settings, date, lead, variant, trees, label_delay)
            for variant in GROUPS for date in dates)
        quality.append(pd.concat(pieces, ignore_index=True))
    Q = pd.concat(quality, ignore_index=True)
    Q.to_csv(directory / 'quality_sensitivity_predictions.csv', index=False)
    readable(score_main(Q)).to_csv(directory / 'quality_sensitivity_readable.csv', index=False)
    warning, warning_p, warning_audit, warning_trials, warning_scores = build_warning(data, trees, label_delay)
    warning.to_csv(directory / 'partA_elnino_warning.csv', index=False)
    warning_p.to_csv(directory / 'warning_predictions.csv', index=False)
    warning_audit.to_csv(directory / 'warning_audit.csv', index=False)
    warning_trials.to_csv(directory / 'warning_development_trials.csv', index=False)
    warning_scores.to_csv(directory / 'warning_results.csv', index=False)
    readable(warning_scores).to_csv(directory / 'warning_results_readable.csv', index=False)
    assert hashlib.sha256((directory / 'frozen_settings.json').read_bytes()).hexdigest() == frozen_hash
    assert P.groupby(['h', 'variant']).date.nunique().eq(29).all()
    assert P.groupby(['h', 'date']).training_months.nunique().eq(1).all()
    assert np.isfinite(P[['y', 'p']]).all().all()
    assert len(warning) == 94
    plots(P, results, warning_p, data, directory)
    summary = {'elapsed_seconds': round(time.monotonic() - started, 1), 'main_forecasts': len(P),
               'test_months_per_variant_per_lead': 29, 'warning_rows': len(warning),
               'settings_sha256': frozen_hash, 'baseline_matches_all_paper_predictors': bool(mapping.available.all()),
               'estimated_targets_scored': False, 'district_model_modified': False,
               'best_observed_R2_by_lead': {str(lead): float(group.R2.max()) for lead, group in results.groupby('h')}}
    write_json(directory / 'run_summary.json', summary)
    print('\nMain ablation results (R2 percentages are NOT accuracy):\n' + readable(results).to_string(index=False), flush=True)
    print('\nSeparate warning evaluation:\n' + readable(warning_scores).to_string(index=False), flush=True)
    print(f'Finished in {summary["elapsed_seconds"]:.1f} seconds. Saved to {relative_path(directory)}', flush=True)
    return results, warning_scores


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, default=root / 'data/state_features.csv')
    parser.add_argument('--output', type=Path, default=root / 'outputs')
    parser.add_argument('--trees', type=int, default=300)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--label-delay', type=int, default=0)
    arguments = parser.parse_args()
    run(arguments.state, arguments.output, arguments.trees,
        arguments.workers, arguments.label_delay)


if __name__ == '__main__':
    main()
