# AIT301 Project (Final Assessment)
* **Project Title**: Oil Palm Yield Forecasting
* **Project Description**: Forecasting oil palm yield in Johor at state and district levels using environmental, El Niño and satellite data. The state-level study compares Extra Trees models with and without El Niño information and generates a climate-based yield warning. The district-level study evaluates whether satellite indicators and the state warning improve local forecasts. Both are compared against seasonal benchmarks to assess their value for early planning.
* **Tech Stack**: Python, Pandas, NumPy, Scikit-learn, Matplotlib, Plotly, Streamlit, Jupyter Notebook.

Run the state and district demo from the project root:
```powershell
python -m pip install -r web_app/requirements.txt
python -m streamlit run web_app/app.py
```
