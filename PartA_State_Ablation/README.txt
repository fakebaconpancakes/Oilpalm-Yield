STATE-LEVEL EXTRA TREES SUBMISSION

PartA_State_Ablation.ipynb: standalone notebook, including model code and saved results.
run_ablation.py: equivalent command-line implementation.
data/state_features.csv: prepared input required by both implementations.
requirements.txt: required Python packages.

Kaggle: upload data/state_features.csv as an input dataset, open the notebook,
and run all cells. No supporting scripts or Colab are required.

Local, from the project root:
  python -m pip install -r PartA_State_Ablation/requirements.txt
  python PartA_State_Ablation/run_ablation.py --workers 2

Alternatively, open the notebook and run all cells.
Running creates an outputs folder containing forecasts, metrics, plots and the
separate monthly climate-warning export. No district-level code is included.

The notebook and script are two ways to run the same study; running both is optional.

Presentation demo: ../web_app/ (combined state and district app).
From the project root: python -m streamlit run web_app/app.py
