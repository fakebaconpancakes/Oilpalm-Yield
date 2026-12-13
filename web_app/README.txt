JOHOR STATE AND DISTRICT YIELD PRESENTATION DEMO

From the project root:
  python -m pip install -r web_app/requirements.txt
  python -m streamlit run web_app/app.py

Open the local URL printed in the terminal (normally http://localhost:8501).
Start with Introduction, then open State prediction or District prediction.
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
The state demo uses ../PartA_State_Ablation/data/state_features.csv and imports its run_ablation.py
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

DISTRICT MODELS
The district tab reads the final pruned-satellite comparison from
../PartB_District_Ablation/Johor_PartB_Modelling.ipynb. Its functions are loaded
read-only; the original notebook and input files are never edited or run in place.
The notebook's setup output/export cells and full experiments are not executed.
Choose Gradient Boosting, Extra Trees, Random Forest, RidgeCV or LassoCV.
One-month forecasts retain the raw target; three-month forecasts retain the
anomaly target with the earlier-data calendar-month normal added back.
Both variants preserve the notebook's annual pooled fits on earlier years.
The warning variant uses the exact warning CSV supplied with the district work.
The source hashes and original saved evaluation scores are retained in
artifacts/district_provenance.json and artifacts/district_results.csv.
Fresh demo evaluation scores use the same supplied inputs and unchanged model
functions, in artifacts/district_replay_results.csv. Original notebook outputs
can differ from a fresh run; both sets of scores are labelled separately.
The app's adapter was checked against the unchanged notebook's final cell.
State and district results use separate evaluation periods and should not be
treated as a controlled comparison between spatial levels.
