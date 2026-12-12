JOHOR STATE YIELD PRESENTATION DEMO

From the project root:
  python -m pip install -r PartA_State_Ablation/web_app/requirements.txt
  python -m streamlit run PartA_State_Ablation/web_app/app.py

Open the local URL printed in the terminal (normally http://localhost:8501).
Start with the Introduction tab, then open Yield prediction.
Choose January 2023 and a one-month lead, then click Predict yield.
Use Previous/Next or change the month/lead to update the replay automatically.
Toggle Actual yield, A0, A1 and Seasonal mean to overlay their lines.
The lines use the real 29-month evaluation predictions; selected replays outside
that period appear as separate points, without invented intermediate forecasts.
Visit the climate-warning and evaluation tabs for the separate warning and scores.

The demo uses ../data/state_features.csv and imports the
existing modelling code. It refits all three Extra Trees configurations with
300 trees and the study's previously selected settings; no synthetic inputs,
random mock predictions, new tuning or changes to the study models are used.
Only actual yields train models or appear as recorded outcomes. Estimated
yield entries are excluded. Dates are limited to the supplied dataset.

A0 and A1 refit using observed labels available at the selected forecast origin.
The separate warning model uses one-month inputs and a fixed annual fit on
earlier calendar years, matching the original warning export protocol.
Seasonal mean and last available same-month yield are also shown.

artifacts/ contains copies of the study's frozen settings, annual warning
selection records, and saved evaluation tables. Their provenance is recorded
in artifacts/manifest.json. Predictions are cached in memory for a responsive
presentation. The original dataset, notebook, code and results are not modified.
Part B and earlier archived experiments are outside this state-level demo.
