"""Presentation demo: real-data state yield forecasts and climate warnings."""
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prediction_service import ARTIFACTS, DATA_FILE, load_study, predict_month

st.set_page_config(page_title='Johor Yield Forecast', page_icon='🌴', layout='wide')


def light_chart(chart):
    return (chart.configure(background='#ffffff')
            .configure_view(stroke='#e2e8f0')
            .configure_axis(labelColor='#334155', titleColor='#0f172a', gridColor='#e2e8f0',
                            domainColor='#94a3b8', labelFontSize=12, titleFontSize=13)
            .configure_legend(labelColor='#0f172a', titleColor='#0f172a', labelFontSize=13,
                              symbolSize=120, labelLimit=280, orient='bottom')
            .configure_title(color='#0f172a'))


def evaluation_bars(frame, metric, warning=False):
    models = (['Climate warning model', 'Zero warning (normal yield)'] if warning else
              ['A0', 'A1', 'Seasonal mean', 'Same month last year'])
    colors = ['#059669', '#64748b'] if warning else ['#2563eb', '#059669', '#ea580c', '#7c3aed']
    model_column = 'model' if warning else 'Model'
    y_title = 'R² (%)' if metric == 'R2 (%)' else 'Error (kg/ha/month)'
    base = alt.Chart(frame).encode(
        y=alt.Y(f'{metric}:Q', title=y_title),
        color=alt.Color(f'{model_column}:N', scale=alt.Scale(domain=models, range=colors),
                        legend=alt.Legend(title='Prediction', orient='bottom', columns=2)),
        tooltip=[alt.Tooltip(f'{model_column}:N', title='Prediction'), alt.Tooltip(f'{metric}:Q', format='.1f')])
    if warning:
        base = base.encode(x=alt.X('model:N', title=None, sort=models, axis=alt.Axis(labels=False, ticks=False)))
    else:
        base = base.encode(x=alt.X('Lead (months):O', title='Forecast lead (months)', axis=alt.Axis(labelAngle=0)),
                           xOffset=alt.XOffset('Model:N', sort=models))
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
    labels = base.mark_text(dy=-8, color='#0f172a', fontSize=12).encode(text=alt.Text(f'{metric}:Q', format='.1f'))
    zero = alt.Chart(pd.DataFrame({'zero': [0]})).mark_rule(color='#64748b').encode(y='zero:Q')
    return light_chart((bars + labels + zero).properties(height=340))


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


def prediction_chart(frame, result, visible):
    frame = frame[frame.Series.isin(visible)]
    colors = alt.Scale(domain=['Actual yield', 'A0', 'A1', 'Seasonal mean'],
                       range=['#111827', '#2563eb', '#059669', '#ea580c'])
    base = alt.Chart(frame).encode(
        x=alt.X('date:T', title='Target month'),
        y=alt.Y('Yield:Q', title='Yield (t/ha/month)', scale=alt.Scale(zero=False)),
        color=alt.Color('Series:N', scale=colors, legend=alt.Legend(title=None, orient='bottom')),
        tooltip=[alt.Tooltip('date:T', title='Month', format='%b %Y'), 'Series:N',
                 alt.Tooltip('Yield:Q', format='.3f')])
    lines = base.mark_line(point=True).encode(detail='Segment:N')
    selected = base.mark_point(size=160, filled=True)
    selected.data = frame[frame.date.eq(result['target'])]
    marker = alt.Chart(pd.DataFrame({'date': [result['target']]})).mark_rule(color='#94a3b8', strokeDash=[4, 4]).encode(x='date:T')
    return light_chart((lines + selected + marker).properties(height=330))


def change_month(step, dates):
    index = dates.index(st.session_state['target-month'])
    st.session_state['target-month'] = dates[max(0, min(index + step, len(dates) - 1))]


st.title('🌴 Johor yield forecast')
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
    c1.markdown('**A0 · Environment**\n\nExtra Trees with 15 environmental variables and their histories.')
    c2.markdown('**A1 · Environment + ONI**\n\nThe same model with seven ONI history features added.')
    c3.markdown('**Seasonal mean**\n\nA benchmark based on earlier yields for the same calendar month.')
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
            if column.toggle(name, value=True, key=f'overlay-{name}'):
                visible.append(name)
        if visible:
            st.altair_chart(prediction_chart(chart_values(data, result), result, visible), width='stretch', theme=None)
        else:
            st.info('Turn on at least one series to display the chart.')
        st.caption('Lines show the saved 29-month evaluation forecasts at the selected lead. The vertical marker highlights the selected replay. Later replays appear as separate points.')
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
                st.dataframe(errors.round(3), hide_index=True, width='stretch')
        with st.expander('View the real model inputs'):
            st.dataframe(result['inputs'], hide_index=True, width='stretch')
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
    history['Yield departure (kg/ha/month)'] = history.elnino_warning * 1000
    warning_line = alt.Chart(history).mark_line(color='#059669', strokeWidth=2.5).encode(
        x=alt.X('date:T', title='Target month'),
        y=alt.Y('Yield departure (kg/ha/month):Q', title='Yield departure (kg/ha/month)'),
        tooltip=[alt.Tooltip('date:T', format='%b %Y'), alt.Tooltip('Yield departure (kg/ha/month):Q', format='.1f')])
    warning_line = warning_line.transform_calculate(Prediction="'Climate warning'").encode(
        color=alt.Color('Prediction:N', scale=alt.Scale(domain=['Climate warning', 'Zero warning'], range=['#059669', '#64748b']),
                        legend=alt.Legend(title=None)))
    zero_line = alt.Chart(pd.DataFrame({'value': [0], 'Prediction': ['Zero warning']})).mark_rule(strokeDash=[5, 4]).encode(
        y='value:Q', color=alt.Color('Prediction:N', scale=alt.Scale(domain=['Climate warning', 'Zero warning'], range=['#059669', '#64748b'])))
    st.altair_chart(light_chart((warning_line + zero_line).properties(height=280)), width='stretch', theme=None)
    st.caption('Saved warnings generated from real inputs, January 2019–October 2026.')

with evaluation_tab:
    st.subheader('Performance across 29 observed months')
    st.caption('January 2023–May 2025. A single replay is an illustration; these scores evaluate the full study period.')
    scores = pd.read_csv(ARTIFACTS / 'results_readable.csv').rename(columns={'h': 'Lead (months)', 'variant': 'Model'})
    metric_name = st.radio('Compare performance', ['MAE', 'RMSE', 'R²'], horizontal=True)
    metric = {'MAE': 'Average miss (kg/ha/month)', 'RMSE': 'RMSE (kg/ha/month)', 'R²': 'R2 (%)'}[metric_name]
    direction = 'Higher is better' if metric_name == 'R²' else 'Lower is better'
    st.markdown(f'**{metric_name} · {direction}**')
    st.altair_chart(evaluation_bars(scores, metric), width='stretch', theme=None)
    st.write('Lower MAE and RMSE are better. Higher R² is better; R² can be negative and is not an accuracy percentage.')
    st.info('Adding ONI helped at some leads, but neither yield model beat the seasonal-mean benchmark over this evaluation period.')
    warning_scores = pd.read_csv(ARTIFACTS / 'warning_results_readable.csv')
    warning_scores = warning_scores[warning_scores.cohort.eq('Same main evaluation months') & warning_scores.scored_target.eq('Yield anomaly')]
    st.markdown(f'**Separate one-month warning · {metric_name}**')
    st.altair_chart(evaluation_bars(warning_scores, metric, warning=True), width='stretch', theme=None)
    with st.expander('View exact scores'):
        st.dataframe(scores, hide_index=True, width='stretch')
        st.dataframe(warning_scores.drop(columns=['cohort', 'scored_target']), hide_index=True, width='stretch')
