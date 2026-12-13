"""Simple Streamlit presentation demo using the existing state-ablation models."""
from pathlib import Path
from inspect import signature
import ast
import contextlib
import hashlib
import io
import json
import sys

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent / 'PartA_State_Ablation'
DISTRICT_PROJECT = ROOT.parent / 'PartB_District_Ablation'
sys.path.insert(0, str(PROJECT))
from run_ablation import Settings, fit_model, load_inputs, make_design, predict_cohort

DATA_FILE = PROJECT / 'data/state_features.csv'
ARTIFACTS = ROOT / 'artifacts'
CHART_CONFIG = {'displaylogo': False, 'scrollZoom': False}
st.set_page_config(page_title='Johor Yield Explorer', page_icon='🌴', layout='wide')


def stretch(render, *args, **kwargs):
    parameters = signature(render).parameters
    width = parameters.get('width')
    # Older tables expose width=None but only accept an integer. Modern
    # components advertise their string sizing API with a string default.
    if width is not None and width.default in ('stretch', 'content'):
        kwargs['width'] = 'stretch'
    elif 'use_container_width' in parameters:
        kwargs['use_container_width'] = True
    return render(*args, **kwargs)

def text_fingerprint(path):
    """Check content consistently across Windows and Git/Linux line endings."""
    content = Path(path).read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(content).hexdigest()


def load_study():
    manifest = json.loads((ARTIFACTS / 'manifest.json').read_text())
    if text_fingerprint(DATA_FILE) != manifest['input_sha256']:
        raise ValueError('The input dataset has changed since these settings were exported.')
    for name, fingerprint in manifest['artifacts'].items():
        if text_fingerprint(ARTIFACTS / name) != fingerprint:
            raise ValueError(f'The saved study artifact has changed: {name}.')
    data = load_inputs(DATA_FILE)
    frozen = json.loads((ARTIFACTS / 'frozen_settings.json').read_text())
    audit = pd.read_csv(ARTIFACTS / 'warning_audit.csv')
    return data, frozen, audit

def predict_month(target, lead):
    data, frozen, audit = load_study()
    date = pd.Timestamp(target)
    if lead not in (1, 3, 6, 12) or date not in set(data.date) or date < pd.Timestamp('2023-01-01'):
        raise ValueError('Choose a target in the supplied data from January 2023 onward and a supported lead.')
    X, meta, groups = make_design(data, lead)
    settings = Settings(**frozen[str(lead)]['settings'])
    main = pd.concat([
        predict_cohort(X, meta, groups[name], settings, [date], lead, name, trees=300)
        for name in ('A0', 'A1')
    ], ignore_index=True)
    index = meta.index[meta.date.eq(date)][0]
    inputs = pd.DataFrame({'Feature': X.columns, 'Value': X.loc[index].to_numpy(),
                           'Used by': ['A0 and A1' if column in groups['A0'] else 'A1 only' for column in X.columns]})

    # The warning is a separate one-month, annually fitted anomaly model.
    WX, wm, wg = make_design(data, 1)
    record = audit[audit.year.eq(date.year)].iloc[0]
    fit_origin = pd.Timestamp(record.fit_origin)
    warning_model, normal, ids = fit_model(
        WX, wm, wg['A1'], Settings(**json.loads(record.settings)), fit_origin,
        trees=300, target_mode='anomaly')
    wi = wm.index[wm.date.eq(date)][0]
    monthly_normal = float(normal.loc[date.month])
    raw_anomaly = float(warning_model.predict(WX.loc[[wi], wg['A1']])[0])
    warning = max(raw_anomaly + monthly_normal, 0) - monthly_normal
    actual = float(main.iloc[0].y) if pd.notna(main.iloc[0].y) else None
    return {'main': main, 'inputs': inputs, 'warning': warning,
            'warning_normal': monthly_normal, 'warning_origin': date - pd.DateOffset(months=1),
            'warning_fit_origin': fit_origin, 'warning_training_months': len(ids),
            'warning_latest_label': wm.loc[ids].date.max(), 'actual': actual,
            'actual_anomaly': actual - monthly_normal if actual is not None else None,
            'target': date, 'lead': lead}


@st.cache_resource(show_spinner=False)
def load_district_study(source_version):
    """Read the supplied notebook's definitions without running its experiments."""
    provenance = json.loads((ARTIFACTS / 'district_provenance.json').read_text())
    for name, expected in provenance['source_sha256'].items():
        if text_fingerprint(ROOT.parent / name) != expected:
            raise ValueError('District source files have changed since the demo was integrated.')
    notebook = json.loads((DISTRICT_PROJECT / 'Johor_PartB_Modelling.ipynb').read_text(encoding='utf-8'))
    cells = notebook['cells']
    namespace = {}
    # Reuse the exact imports and model factories; skip setup side effects.
    imports = [node for index in (2, 9) for node in ast.parse(''.join(cells[index]['source'])).body
               if isinstance(node, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(body=imports, type_ignores=[]), 'district-imports', 'exec'), namespace)
    exec(''.join(cells[3]['source']), namespace)
    district_data = pd.read_csv(DISTRICT_PROJECT / 'data/partB_district_features.csv', parse_dates=['date'])
    district_data = district_data.sort_values(['district', 'date']).reset_index(drop=True)
    district_data['labour_shortage'] = district_data.year.isin(namespace['LABOUR_YEARS']).astype(int)
    warning = pd.read_csv(DISTRICT_PROJECT / 'data/partA_elnino_warning.csv')
    namespace['df'] = district_data.merge(warning, on=['year', 'month'], how='left').rename(
        columns={'elnino_warning': 'elnino_warning_lag1'})
    namespace['HAS_WARNING'] = True
    with contextlib.redirect_stdout(io.StringIO()):
        for index in (6, 9, 12):
            exec(''.join(cells[index]['source']), namespace)
    return namespace


@st.cache_data(show_spinner=False)
def district_forecasts(year, lead, model_name, source_version):
    """Replay the final pruned-satellite comparison with the original annual fits."""
    study = load_district_study(source_version)
    source = study['df']
    extra = study['PRUNED_SAT_BASE'] + ['NDVI_clean_lag1', 'clear_frac_lag1', 'sat_cloudy_lag1'] + study['WARNING']
    design = study['build_pruned_horizon_df'](source, lead, extra_shift_cols=extra)
    design = design[design.ffb_yield.notna() & design.ffb_yield_lag12.notna()].copy()
    train, test = study['attach_fold_ndvi_anomaly'](
        design[design.year.lt(year)].copy(), design[design.year.eq(year)].copy(), source, lead,
        ref_col='NDVI_clean_lag1')
    if test.empty:
        raise ValueError('No district observations are available for that year.')
    normal = train.groupby(['district', 'month']).ffb_yield.mean()
    train_normal = np.asarray(train.set_index(['district', 'month']).index.map(normal), dtype=float)
    test_normal = np.asarray(test.set_index(['district', 'month']).index.map(normal), dtype=float)
    valid = train.ffb_yield.notna() & ~np.isnan(train_normal)
    target = train.loc[valid, 'ffb_yield'].to_numpy(dtype=float)
    if lead == 3:
        target = target - train_normal[valid]
    base = study['CALENDAR'] + study['YIELD_PAST'] + study['WEATHER'] + study['RAIN_ENSO'] + study['PRUNED_SAT']
    records = []
    lookup = source.set_index(['district', 'date']).ffb_yield
    for label, columns in [('Without state warning', base), ('With state warning', base + study['WARNING'])]:
        model = study['models']()[model_name]
        model.fit(train.loc[valid, columns], target)
        predicted = model.predict(test[columns])
        if lead == 3:
            predicted = predicted + test_normal
        result = test[['district', 'date', 'ffb_yield']].rename(columns={'ffb_yield': 'Actual yield'}).copy()
        result['Prediction'] = predicted
        result['Variant'] = label
        result['Seasonal mean'] = test_normal
        result['Same month last year'] = [lookup.get((district, date - pd.DateOffset(years=1)), np.nan)
                                           for district, date in zip(test.district, test.date)]
        records.append(result)
    return pd.concat(records, ignore_index=True), train.date.max(), int(valid.sum())


def district_version():
    paths = [DISTRICT_PROJECT / 'Johor_PartB_Modelling.ipynb',
             DISTRICT_PROJECT / 'data/partB_district_features.csv',
             DISTRICT_PROJECT / 'data/partA_elnino_warning.csv']
    return tuple(path.stat().st_mtime_ns for path in paths)


def prediction_chart(frame, result, visible):
    figure = go.Figure()
    for name in ['Actual yield', 'A0', 'A1', 'Seasonal mean']:
        points = frame[frame.Series.eq(name)].sort_values('date')
        x, y = [], []
        for segment in ['Evaluation', 'Selected replay']:
            group = points[points.Segment.eq(segment)]
            if not group.empty:
                x += [None] + group.date.tolist()
                y += [None] + group.Yield.tolist()
        figure.add_trace(go.Scatter(
            x=x, y=y, name=name, mode='lines+markers', connectgaps=False,
            visible=True if name in visible else 'legendonly',
            line=dict(width=2, dash='dash' if name == 'Seasonal mean' else 'solid'),
            hovertemplate='%{y:.3f} t/ha/month<extra>%{fullData.name}</extra>'))
    figure.add_shape(type='line', x0=result['target'], x1=result['target'],
                     y0=0, y1=1, xref='x', yref='paper', line=dict(color='#94a3b8', dash='dot'))
    figure.update_layout(height=390, xaxis_title='Target month', yaxis_title='Yield (t/ha/month)',
                         legend=dict(orientation='h', y=-0.2), hovermode='x unified',
                         uirevision=f"{result['target']}:{result['lead']}:{','.join(visible)}")
    return figure


def evaluation_bars(frame, metric, warning=False):
    frame = frame.copy()
    if warning:
        figure = px.bar(frame, x='model', y=metric, color='model', text=metric,
                        labels={'model': 'Prediction'})
    else:
        frame['Lead (months)'] = frame['Lead (months)'].astype(str)
        figure = px.bar(frame, x='Lead (months)', y=metric, color='Model',
                        barmode='group', text=metric)
    figure.update_traces(texttemplate='%{y:.1f}', textposition='outside', cliponaxis=False)
    figure.update_layout(height=370, legend=dict(orientation='h', y=-0.25),
                         yaxis_title='R² (%)' if metric == 'R2 (%)' else 'Error (kg/ha/month)')
    return figure


def warning_chart(history):
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=history.date.tolist(), y=(history.elnino_warning * 1000).tolist(),
                                name='Climate warning', mode='lines'))
    figure.add_trace(go.Scatter(x=[history.date.min(), history.date.max()], y=[0, 0],
                                name='Zero warning', mode='lines', line=dict(dash='dash')))
    figure.update_layout(height=320, yaxis_title='Yield departure (kg/ha/month)',
                         legend=dict(orientation='h', y=-0.2))
    return figure


@st.cache_data(show_spinner=False)
def forecast(target, lead, fingerprint):
    return predict_month(target, lead)


def chart_values(data, result):
    saved = pd.read_csv(ARTIFACTS / 'predictions.csv', parse_dates=['date'])
    saved = saved[saved.h.eq(result['lead'])]
    dates = saved.date.unique()
    actual = data[data.date.isin(dates) & data.yield_estimated.eq(0)]
    rows = [{'date': r.date, 'Yield': r.ffb_yield_state, 'Series': 'Actual yield', 'Segment': 'Evaluation'}
            for r in actual.itertuples() if pd.notna(r.ffb_yield_state)]
    rows += [{'date': r.date, 'Yield': r.p, 'Series': r.variant, 'Segment': 'Evaluation'} for r in saved.itertuples()]
    rows += [{'date': r.date, 'Yield': r.seasonal_normal, 'Series': 'Seasonal mean', 'Segment': 'Evaluation'}
             for r in saved[saved.variant.eq('A0')].itertuples()]

    frame = pd.DataFrame(rows)
    frame = frame[frame.date.ne(result['target'])]
    segment = 'Evaluation' if result['target'] in dates else 'Selected replay'
    new = [{'date': result['target'], 'Yield': r.p, 'Series': r.variant, 'Segment': segment}
           for r in result['main'].itertuples()]
    new.append({'date': result['target'], 'Yield': result['main'].iloc[0].seasonal_normal,
                'Series': 'Seasonal mean', 'Segment': segment})
    if result['actual'] is not None:
        new.append({'date': result['target'], 'Yield': result['actual'], 'Series': 'Actual yield', 'Segment': segment})
    return pd.concat([frame, pd.DataFrame(new)], ignore_index=True).sort_values('date')




def change_month(step, dates):
    index = dates.index(st.session_state['target-month'])
    st.session_state['target-month'] = dates[max(0, min(index + step, len(dates) - 1))]


st.title('Johor yield explorer')
st.caption('Replay a forecast using recorded environmental data and the state-level Extra Trees models.')
try:
    data, _, _ = load_study()
except (ValueError, FileNotFoundError) as error:
    st.error(str(error))
    st.stop()

intro_tab, prediction_tab, district_tab, warning_tab, evaluation_tab = st.tabs(
    ['Introduction', 'State prediction', 'District prediction', 'Climate warning', 'Evaluation results'])
with intro_tab:
    st.subheader('Oil palm yield forecasts for Johor and its districts')
    st.write('Compare state climate models and district satellite models using the real project datasets.')
    c1, c2, c3, c4 = st.columns(4)
    for column, heading, body in [
        (c1, 'A0 · Environment', 'Extra Trees with 15 environmental variables and their histories.'),
        (c2, 'A1 · Environment + ONI', 'The same model, with seven ONI history features added.'),
        (c3, 'Seasonal mean', 'The average of earlier observed yields for the same calendar month.'),
        (c4, 'District · Satellite + climate', 'Uses satellite vegetation indicators alongside climate and yield history to forecast each district. Compare predictions with and without the state climate warning.'),
    ]:
        column.markdown(f'**{heading}**\n\n{body}')
    st.markdown('**Try the demo**\n\n1. Open **State prediction** to compare A0 and A1.\n2. Open **District prediction** to compare satellite models with and without the state warning.\n3. Open **Climate warning** for the separate one-month yield-departure forecast.')
    st.caption('State evaluation: January 2023–May 2025. District evaluation: 2023–October 2026. The two studies use different targets and evaluation procedures.')

result = st.session_state.get('forecast')
with prediction_tab:
    dates = data.loc[data.date.ge('2023-01-01'), 'date'].dt.strftime('%Y-%m').tolist()
    previous, month_column, following, lead_column, run_column = st.columns([1, 2, 1, 3, 1.6], vertical_alignment='bottom')
    previous.button('← Previous', on_click=change_month, args=(-1, dates), disabled=st.session_state.get('target-month', dates[0]) == dates[0])
    target = month_column.selectbox('Target month', dates, key='target-month')
    following.button('Next →', on_click=change_month, args=(1, dates), disabled=target == dates[-1])
    lead = lead_column.radio('Lead (months)', [1, 3, 6, 12], horizontal=True)
    submitted = run_column.button('Predict yield', type='primary')
    if submitted:
        st.session_state['demo-started'] = True
    if st.session_state.get('demo-started'):
        with st.spinner('Preparing the forecast…'):
            result = forecast(target, lead, DATA_FILE.stat().st_mtime_ns)
            st.session_state['forecast'] = result
    if result is None:
        st.info('Select a month and lead, then click Predict yield. January 2023 is a useful starting point.')
    else:
        main = result['main']
        first = main.iloc[0]
        st.subheader(f"{result['target']:%B %Y} · {result['lead']}-month forecast")
        st.caption(f"Environmental information through {first.origin:%B %Y}. Trained on {int(first.training_months)} observed months through {first.latest_training_label:%B %Y}.")
        toggle_columns = st.columns(4)
        visible = []
        for column, name in zip(toggle_columns, ['Actual yield', 'A0', 'A1', 'Seasonal mean']):
            if column.toggle(name, value=name == 'A1', key=f'overlay-{name}'):
                visible.append(name)
        if visible:
            stretch(st.plotly_chart, prediction_chart(chart_values(data, result), result, visible), config=CHART_CONFIG)
        else:
            st.info('Turn on at least one series to display the chart.')
        st.caption('Use the switches above or click a legend label to show or hide a series. The dotted marker is your selected month; later replays appear as separate points.')
        columns = st.columns(4)
        for column, label, value in zip(columns, ['A0 · Environment', 'A1 · Environment + ONI', 'Seasonal mean', 'Last available same month'],
                                         [main.iloc[0].p, main.iloc[1].p, first.seasonal_normal, first.same_month_last_year]):
            column.metric(label, f'{value:.3f} t/ha')
        st.caption('All yield values are tonnes per hectare per month. The final two predictions are seasonal benchmarks.')
        reveal = 'Actual yield' in visible
        st.session_state['reveal'] = reveal
        if reveal:
            if result['actual'] is None:
                st.info('No observed yield is available for this month. Estimated target values are excluded.')
            else:
                st.metric('Actual yield', f"{result['actual']:.3f} t/ha/month")
                errors = pd.DataFrame({'Model': ['A0', 'A1', 'Seasonal mean', 'Last available same month'],
                                      'Prediction (t/ha/month)': [main.iloc[0].p, main.iloc[1].p, first.seasonal_normal, first.same_month_last_year]})
                errors['Absolute error (kg/ha/month)'] = (errors['Prediction (t/ha/month)'] - result['actual']).abs() * 1000
                stretch(st.dataframe, errors.round(3), hide_index=True)
        with st.expander('View the real model inputs'):
            stretch(st.dataframe, result['inputs'], hide_index=True)
            st.caption('Missing inputs use medians learned from earlier training rows.')
        export = main.copy()
        export['climate_warning_t_ha_month'] = result['warning']
        st.download_button('Download this forecast', export.to_csv(index=False), file_name=f"state_forecast_{result['target']:%Y_%m}_lead{result['lead']}.csv", mime='text/csv')

with district_tab:
    st.subheader('District yield prediction')
    st.caption('Replay the notebook’s final pruned-satellite models, with and without the state warning.')
    try:
        version = district_version()
        districts = pd.read_csv(DISTRICT_PROJECT / 'data/partB_district_features.csv', usecols=['district', 'date'])
        district_column, date_column, lead_column, model_column = st.columns([2, 2, 2, 3])
        district = district_column.selectbox('District', sorted(districts.district.unique()))
        district_dates = sorted(districts.loc[districts.date.ge('2023-01-01'), 'date'].str[:7].unique())
        district_month = date_column.selectbox('District target month', district_dates)
        district_lead = lead_column.radio('District lead (months)', [1, 3], horizontal=True)
        model_names = ['Gradient Boosting', 'Extra Trees', 'Random Forest', 'RidgeCV', 'LassoCV']
        model_name = model_column.selectbox('District model', model_names,
                                           index=0 if district_lead == 1 else 1, key=f'district-model-{district_lead}')
        if st.button('Predict district yield', type='primary'):
            st.session_state['district-started'] = True
        if st.session_state.get('district-started'):
            with st.spinner('Fitting the original district models…'):
                year = pd.Timestamp(district_month).year
                predictions, cutoff, count = district_forecasts(year, district_lead, model_name, version)
            subset = predictions[predictions.district.eq(district)]
            selected = subset[subset.date.eq(pd.Timestamp(district_month))]
            if selected.empty:
                st.info('The original notebook has no eligible prediction for this district and month.')
            else:
                st.subheader(f'{district} · {district_month} · {model_name}')
                mode = 'raw monthly yield' if district_lead == 1 else 'yield anomaly, added back to the monthly normal'
                st.caption(f'Annual pooled fit using {count} rows across all districts, with labels through {cutoff:%B %Y}. Target: {mode}.')
                st.caption('This replay preserves the district notebook’s prior-calendar-year training procedure and horizon feature shifts.')
                actual = float(selected.iloc[0]['Actual yield'])
                without = float(selected.loc[selected.Variant.eq('Without state warning'), 'Prediction'].iloc[0])
                with_warning = float(selected.loc[selected.Variant.eq('With state warning'), 'Prediction'].iloc[0])
                a, b, c, d = st.columns(4)
                for column, label, value in [(a, 'Without state warning', without), (b, 'With state warning', with_warning),
                                              (c, 'Recorded district yield', actual),
                                              (d, 'Seasonal mean', selected.iloc[0]['Seasonal mean'])]:
                    column.metric(label, f'{value:.3f} t/ha')
                chart_data = subset.pivot(index='date', columns='Variant', values='Prediction')
                references = subset.drop_duplicates('date').set_index('date')
                chart_data['Actual yield'] = references['Actual yield']
                chart_data['Seasonal mean'] = references['Seasonal mean']
                series = ['Actual yield', 'Without state warning', 'With state warning', 'Seasonal mean']
                switches = st.columns(4)
                visible = [name for column, name in zip(switches, series)
                           if column.toggle(name, value=True, key=f'district-overlay-{name}')]
                if visible:
                    frame = chart_data[visible].reset_index().melt('date', var_name='Prediction', value_name='Yield')
                    figure = px.line(frame, x='date', y='Yield', color='Prediction', markers=True,
                                     labels={'date': 'Target month', 'Yield': 'Yield (t/ha/month)'})
                    figure.update_layout(height=360, legend=dict(orientation='h', y=-0.2))
                    stretch(st.plotly_chart, figure, config=CHART_CONFIG)
                else:
                    st.info('Turn on at least one district series to display the chart.')
                errors = pd.DataFrame({'Prediction': ['Without state warning', 'With state warning', 'Seasonal mean', 'Same month last year'],
                                       'Yield (t/ha/month)': [without, with_warning, selected.iloc[0]['Seasonal mean'],
                                                              selected.iloc[0]['Same month last year']]})
                errors['Absolute error (kg/ha/month)'] = (errors['Yield (t/ha/month)'] - actual).abs() * 1000
                with st.expander('View prediction errors and exported values'):
                    stretch(st.dataframe, errors.round(3), hide_index=True)
                st.download_button('Download district forecasts', subset.to_csv(index=False),
                                   file_name=f'district_forecasts_{district.replace(" ", "_")}_{year}_lead{district_lead}.csv', mime='text/csv')
        else:
            st.info('Choose a district, month, lead and model, then click Predict district yield.')
    except (ValueError, FileNotFoundError) as error:
        st.error(str(error))

with warning_tab:
    st.subheader('Monthly climate warning')
    st.write('A separate Extra Trees model predicts how far yield will be above or below its historical average for that calendar month. Zero warning predicts no difference.')
    if result is None:
        st.info('Click Predict yield to generate a warning for the selected target month.')
    else:
        st.caption(f"Target: {result['target']:%B %Y} · One-month lead · Inputs through {result['warning_origin']:%B %Y}. This lead is independent of the yield tab’s lead.")
        c1, c2 = st.columns(2)
        c1.metric('Predicted yield departure', f"{result['warning'] * 1000:+.1f} kg/ha/month")
        c2.metric('Zero-warning benchmark', '0.0 kg/ha/month')
        direction = 'above' if result['warning'] >= 0 else 'below'
        st.write(f"The warning predicts yield {abs(result['warning']) * 1000:.1f} kg/ha/month {direction} the historical {result['target']:%B} average of {result['warning_normal']:.3f} t/ha/month.")
        st.caption('The sign describes predicted yield departure, not El Niño probability or proof of El Niño damage.')
        st.caption(f"Annual model fitted using {result['warning_training_months']} observed months through {result['warning_latest_label']:%B %Y}.")
        if st.session_state.get('reveal') and result['actual_anomaly'] is not None:
            st.metric('Recorded yield departure', f"{result['actual_anomaly'] * 1000:+.1f} kg/ha/month")
            st.write(f"Warning absolute error: {abs(result['warning'] - result['actual_anomaly']) * 1000:.1f} kg/ha/month. Zero-warning absolute error: {abs(result['actual_anomaly']) * 1000:.1f} kg/ha/month.")
    history = pd.read_csv(ARTIFACTS / 'warning_predictions.csv', parse_dates=['date'])
    stretch(st.plotly_chart, warning_chart(history), config=CHART_CONFIG)
    st.caption('Saved warnings generated from real inputs, January 2019–October 2026.')

with evaluation_tab:
    st.subheader('Choose which results to view')
    evaluation_level = st.session_state.get('evaluation-level', 'State')
    state_button, district_button = st.columns(2)
    stretch(state_button.button, 'State results · Johor', key='show-state-results',
            type='primary' if evaluation_level == 'State' else 'secondary',
            on_click=st.session_state.update, args=({'evaluation-level': 'State'},))
    stretch(district_button.button, 'District results · 10 districts', key='show-district-results',
            type='primary' if evaluation_level == 'District' else 'secondary',
            on_click=st.session_state.update, args=({'evaluation-level': 'District'},))
    if evaluation_level == 'District':
        st.subheader('District evaluation')
        replay_file = ARTIFACTS / 'district_replay_results.csv'
        district_scores = pd.read_csv(replay_file if replay_file.is_file() else ARTIFACTS / 'district_results.csv')
        st.caption('Final pruned-satellite comparison, pooled across districts, 2023–October 2026. These are separate from the state-level evaluation.')
        if replay_file.is_file():
            st.caption('Scores below were recomputed with the supplied files and original notebook model functions. The notebook’s older saved scores are retained separately below.')
        else:
            st.caption('Showing the original saved notebook scores while current replay verification is pending.')
        metric_name = st.radio('District performance metric', ['MAE', 'RMSE', 'R²'], horizontal=True)
        district_model = st.selectbox('Evaluation model', ['Gradient Boosting', 'Extra Trees', 'Random Forest', 'RidgeCV', 'LassoCV'])
        metric = 'R2' if metric_name == 'R²' else metric_name
        chart_data = district_scores[district_scores.model.eq(district_model)].copy()
        chart_data['Lead (months)'] = chart_data.h.astype(str)
        chart_data['Prediction'] = chart_data.features.map({'Pruned sat (no warning)': 'Without state warning',
                                                            'Pruned sat + Part A warning': 'With state warning'})
        chart_data['Score'] = chart_data[metric] * (100 if metric == 'R2' else 1000)
        st.caption('Higher is better. R² is not an accuracy percentage.' if metric == 'R2' else 'Lower is better. Errors are in kg/ha/month.')
        figure = px.bar(chart_data, x='Lead (months)', y='Score', color='Prediction', barmode='group', text='Score',
                        labels={'Score': 'R² (%)' if metric == 'R2' else 'Error (kg/ha/month)'})
        figure.update_traces(texttemplate='%{y:.1f}', textposition='outside')
        figure.update_layout(height=370, legend=dict(orientation='h', y=-0.2))
        stretch(st.plotly_chart, figure, config=CHART_CONFIG)
        with st.expander('View all district replay scores'):
            stretch(st.dataframe, district_scores, hide_index=True)
        with st.expander('View original scores saved in the district notebook'):
            stretch(st.dataframe, pd.read_csv(ARTIFACTS / 'district_results.csv'), hide_index=True)

    else:
        st.subheader('Performance across 29 observed months')
        st.caption('January 2023–May 2025. A single replay is an illustration; these scores evaluate the full study period.')
        scores = pd.read_csv(ARTIFACTS / 'results_readable.csv').rename(columns={'h': 'Lead (months)', 'variant': 'Model'})
        metric_name = st.radio('Compare performance', ['MAE', 'RMSE', 'R²'], horizontal=True)
        metric = {'MAE': 'Average miss (kg/ha/month)', 'RMSE': 'RMSE (kg/ha/month)', 'R²': 'R2 (%)'}[metric_name]
        direction = 'Higher is better' if metric_name == 'R²' else 'Lower is better'
        st.markdown(f'**{metric_name} · {direction}**')
        stretch(st.plotly_chart, evaluation_bars(scores, metric), config=CHART_CONFIG)
        st.write('Lower MAE and RMSE are better. Higher R² is better; R² can be negative and is not an accuracy percentage.')
        st.info('Adding ONI helped at some leads, but neither yield model beat the seasonal-mean benchmark over this evaluation period.')
        warning_scores = pd.read_csv(ARTIFACTS / 'warning_results_readable.csv')
        warning_scores = warning_scores[warning_scores.cohort.eq('Same main evaluation months') & warning_scores.scored_target.eq('Yield anomaly')]
        st.markdown(f'**Separate one-month warning · {metric_name}**')
        stretch(st.plotly_chart, evaluation_bars(warning_scores, metric, warning=True), config=CHART_CONFIG)
        with st.expander('View exact scores'):
            stretch(st.dataframe, scores, hide_index=True)
            stretch(st.dataframe, warning_scores.drop(columns=['cohort', 'scored_target']), hide_index=True)
