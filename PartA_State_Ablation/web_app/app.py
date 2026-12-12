"""Simple Streamlit presentation demo using the existing state-ablation models."""
from pathlib import Path
from inspect import signature
import hashlib
import json
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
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

def load_study():
    manifest = json.loads((ARTIFACTS / 'manifest.json').read_text())
    if hashlib.sha256(DATA_FILE.read_bytes()).hexdigest() != manifest['input_sha256']:
        raise ValueError('The input dataset has changed since these settings were exported.')
    for name, fingerprint in manifest['artifacts'].items():
        if hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest() != fingerprint:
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
    # The selected live replay replaces its saved points, or appears separately
    # outside the scored period; do not draw invented forecasts between dates.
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

intro_tab, prediction_tab, warning_tab, evaluation_tab = st.tabs(['Introduction', 'Yield prediction', 'Climate warning', 'Evaluation results'])
with intro_tab:
    st.subheader('Can climate information help forecast Johor’s oil palm yield?')
    st.write('Compare monthly state-level yield forecasts with and without Oceanic Niño Index (ONI) information, using real recorded data.')
    c1, c2, c3 = st.columns(3)
    for column, heading, body in [
        (c1, 'A0 · Environment', 'Extra Trees with 15 environmental variables and their histories.'),
        (c2, 'A1 · Environment + ONI', 'The same model, with seven ONI history features added.'),
        (c3, 'Seasonal mean', 'The average of earlier observed yields for the same calendar month.'),
    ]:
        column.markdown(f'**{heading}**\n\n{body}')
    st.markdown('**Try the demo**\n\n1. Open **Yield prediction** and run a forecast.\n2. Change the month or lead; use the chart toggles to compare the lines.\n3. Open **Climate warning** for the separate one-month yield-departure forecast.')
    st.caption('All model forecasts use real project inputs and 300 trees. Evaluation covers January 2023–May 2025; later months have no observed yield to verify.')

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
