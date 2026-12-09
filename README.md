# EnergyWise – Smart Energy Monitoring System

Streamlit application for predicting `Appliances` energy consumption (Wh per observation) using the Random Forest workflow in `lala_coba_uts.ipynb`.

## Requirements
- Python 3.10–3.12 recommended
- Internet access when the application starts (the training script downloads the dataset from GitHub)

## Setup (Windows PowerShell)
```powershell
cd energywise_app
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run the commands without activating the environment using `.venv\Scripts\python.exe -m pip install -r requirements.txt`, then `.venv\Scripts\python.exe -m streamlit run app.py`.

## Setup (macOS/Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The application automatically runs `train_model.py` once when its Streamlit server starts. Training is cached across page reruns and runs again after the server is restarted. An internet connection is required to download the dataset.

## What training does
`train_model.py` downloads the same `energydata_complete.csv` source referenced in the notebook, performs a random 70:30 train/test split with `random_state=42`, adds `hour` and `day_of_week`, removes `rv1` and `rv2`, and fits `RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=-1)`.

Generated artifacts are placed in `artifacts/`:
- `energy_model_uas.joblib`
- `feature_names_uas.joblib`
- `feature_metadata.json`
- `model_metrics.json`
- `energy_reference.csv`

## App pages
- Dashboard: overview and historical dataset charts
- Energy Prediction: input all model features and generate a prediction
- Analytics: explore historical target patterns by hour/day/date range
- Prediction History: SQLite-backed local prediction log and CSV export
- Model Information: model configuration, metrics, and feature list

## Important interpretation notes
- The model target is `Appliances`, expressed as Wh per observation in the source dataset. It is not a monthly bill or whole-home kWh total.
- The dataset is historical and the application does not read live smart-meter/IoT sensor data. The dashboard and analytics are therefore historical-data views, while prediction uses user-entered scenario inputs.
- Prediction requires all 27 model features. `hour` and `day_of_week` are generated from the scenario date/time; the other 25 values are entered by the user. Input ranges/defaults are initialized from the downloaded training data.
- Joblib files should only be loaded from trusted sources.
