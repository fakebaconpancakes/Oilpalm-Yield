"""Replay state forecasts using the study's real data and frozen model settings."""
from pathlib import Path
import hashlib
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
from run_ablation import Settings, fit_model, load_inputs, make_design, predict_cohort

DATA_FILE = PROJECT / 'data/state_features.csv'
ARTIFACTS = ROOT / 'artifacts'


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
