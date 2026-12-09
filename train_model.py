"""Train the EnergyWise Random Forest model using the notebook's workflow."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS = BASE_DIR / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
DATA_URL = "https://raw.githubusercontent.com/gantarimentari/energyDataset/main/energydata_complete.csv"

print("Downloading dataset...")
df = pd.read_csv(DATA_URL)
required = {"date", "Appliances", "rv1", "rv2"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

# Match the notebook: 27 original predictors, random 70:30 split, seed 42.
features = df.drop(columns=["date", "Appliances"]).astype(float).copy()
y = df["Appliances"].astype(float).copy()
X_train, X_test, y_train, y_test = train_test_split(
    features, y, test_size=0.30, random_state=42
)

# Match notebook feature engineering on the original row indices.
X_train_final = X_train.copy()
train_dates = pd.to_datetime(df.loc[X_train_final.index, "date"])
X_train_final["hour"] = train_dates.dt.hour
X_train_final["day_of_week"] = train_dates.dt.day_of_week
X_train_final = X_train_final.drop(columns=["rv1", "rv2"])

X_test_final = X_test.copy()
test_dates = pd.to_datetime(df.loc[X_test_final.index, "date"])
X_test_final["hour"] = test_dates.dt.hour
X_test_final["day_of_week"] = test_dates.dt.day_of_week
X_test_final = X_test_final.drop(columns=["rv1", "rv2"])
X_test_final = X_test_final[X_train_final.columns]

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)
print("Training RandomForestRegressor...")
model.fit(X_train_final, y_train)
pred_train = model.predict(X_train_final)
pred_test = model.predict(X_test_final)

joblib.dump(model, ARTIFACTS / "energy_model_uas.joblib")
joblib.dump(list(X_train_final.columns), ARTIFACTS / "feature_names_uas.joblib")

# Metadata enables reasonable UI defaults/ranges without changing model inputs.
meta = {
    "features": list(X_train_final.columns),
    "defaults": X_train_final.median(numeric_only=True).to_dict(),
    "minimums": X_train_final.min(numeric_only=True).to_dict(),
    "maximums": X_train_final.max(numeric_only=True).to_dict(),
    "dataset_rows": int(len(df)),
    "target": "Appliances",
    "target_unit": "Wh per observation",
}
(ARTIFACTS / "feature_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

metrics = {
    "training": {
        "RMSE": float(mean_squared_error(y_train, pred_train) ** 0.5),
        "MAE": float(mean_absolute_error(y_train, pred_train)),
        "R2": float(r2_score(y_train, pred_train)),
        "rows": int(len(y_train)),
    },
    "testing": {
        "RMSE": float(mean_squared_error(y_test, pred_test) ** 0.5),
        "MAE": float(mean_absolute_error(y_test, pred_test)),
        "R2": float(r2_score(y_test, pred_test)),
        "rows": int(len(y_test)),
    },
    "model": {
        "algorithm": "RandomForestRegressor",
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "random_state": 42,
        "n_features": int(model.n_features_in_),
    },
}
(ARTIFACTS / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

# Retain a compact historical series for the analytics page.
history = df[["date", "Appliances"]].copy()
history["date"] = pd.to_datetime(history["date"])
history.to_csv(ARTIFACTS / "energy_reference.csv", index=False)

print("\nModel saved in:", ARTIFACTS)
print("Features:", len(X_train_final.columns))
print("Testing metrics:", json.dumps(metrics["testing"], indent=2))
print("Artifacts created: model, feature names, metadata, metrics, reference data")
