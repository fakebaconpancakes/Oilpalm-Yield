JOHOR STATE YIELD PRESENTATION DEMO

From the project root:
  python -m pip install -r PartA_State_Ablation/web_app/requirements.txt
  python -m streamlit run PartA_State_Ablation/web_app/app.py

Open the local URL printed in the terminal (normally http://localhost:8501).
Start with the Introduction tab, then open Yield prediction.
Use Streamlit's Settings menu to choose its default light or dark appearance.
Choose January 2023 and a one-month lead, then click Predict yield.
Use Previous/Next or change the month/lead to update the replay automatically.
Toggle Actual yield, A0, A1 and Seasonal mean to overlay their lines.
A1 is enabled by default.
Charts use Plotly. Click a legend entry to show/hide a series without rerunning
the app; the switches above the yield chart also control each series independently.
The lines use the real 29-month evaluation predictions; selected replays outside
that period appear as separate points, without invented intermediate forecasts.
Visit the climate-warning and evaluation tabs for the separate warning and scores.

All web-app Python code is in app.py. There are no custom styles or theme scripts.
The demo uses ../data/state_features.csv and imports the existing run_ablation.py
modelling code. It refits all three Extra Trees configurations with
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
