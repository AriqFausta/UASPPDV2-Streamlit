from pathlib import Path
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, date, time

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
ART = BASE_DIR / "artifacts"
DB_PATH = BASE_DIR / "energywise_history.db"
MODEL_PATH = ART / "energy_model_uas.joblib"
FEATURE_PATH = ART / "feature_names_uas.joblib"
META_PATH = ART / "feature_metadata.json"
METRICS_PATH = ART / "model_metrics.json"
REFERENCE_PATH = ART / "energy_reference.csv"

st.set_page_config(page_title="EnergyWise | Smart Energy Monitoring", page_icon="⚡", layout="wide")

st.markdown("""
<style>
    .stApp { background: #0b1220; color: #e6edf3; }
    [data-testid="stHeader"] { background: rgba(11, 18, 32, 0.9); }
    [data-testid="stSidebar"] { background: #111c2c; border-right: 1px solid #263449; }
    [data-testid="stSidebar"] * { color: #e6edf3; }
    .hero { background: linear-gradient(120deg, #14283a, #155e59); padding: 1.5rem 1.8rem; border: 1px solid #28645e; border-radius: 18px; color: #f8fafc; margin-bottom: 1rem; }
    .hero h1 { color: #f8fafc; margin: 0; font-size: 2rem; }
    .hero p { color: #d1e8e4; margin: .35rem 0 0 0; }
    .small-note { color: #a9bacb; font-size: .85rem; }
    div[data-testid="stMetric"] { background: #142133; border: 1px solid #2a3b52; padding: 14px 16px; border-radius: 13px; }
    div[data-testid="stMetric"] label, div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #e6edf3; }
    .result { background: #102b2a; border: 1px solid #24645d; border-left: 5px solid #2dd4bf; padding: 1rem 1.2rem; border-radius: 10px; }
    input, textarea, [data-baseweb="select"] > div, [data-baseweb="input"] > div { background-color: #142133; color: #e6edf3; }
</style>
""", unsafe_allow_html=True)


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            scenario_time TEXT NOT NULL,
            predicted_wh REAL NOT NULL,
            inputs_json TEXT NOT NULL
        )""")


def save_prediction(scenario_time, prediction, inputs):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO predictions(created_at, scenario_time, predicted_wh, inputs_json) VALUES (?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), scenario_time, float(prediction), json.dumps(inputs)),
        )


def read_history():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", conn)


@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, features, metadata, metrics


@st.cache_resource(show_spinner=False)
def train_model_on_startup():
    result = subprocess.run(
        [sys.executable, str(BASE_DIR / "train_model.py")],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        output = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(output or f"train_model.py exited with code {result.returncode}")

    required_assets = [MODEL_PATH, FEATURE_PATH, META_PATH, METRICS_PATH]
    missing_assets = [str(path.relative_to(BASE_DIR)) for path in required_assets if not path.exists()]
    if missing_assets:
        raise RuntimeError(f"Training completed but did not create required files: {', '.join(missing_assets)}")


def page_header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def safe_float(value):
    return float(value)

init_db()

try:
    with st.spinner("Training model for this application session..."):
        train_model_on_startup()
except RuntimeError as error:
    st.title("⚡ EnergyWise")
    st.error("Training model otomatis gagal. Periksa koneksi internet dan log error berikut, lalu coba buka ulang aplikasi.")
    st.code(str(error))
    st.stop()

model, feature_names, metadata, metrics = load_assets()

with st.sidebar:
    st.markdown("# ⚡ ENERGYWISE")
    st.caption("Smart Energy Monitoring System")
    page = st.radio("NAVIGATION", ["Dashboard", "Energy Prediction", "Analytics", "Prediction History", "Model Information"])
    st.divider()
    st.caption("Machine Learning Engine")
    st.success("Random Forest loaded")
    st.caption(f"{len(feature_names)} input features")

if page == "Dashboard":
    page_header("Energy Overview", "Ringkasan prediksi konsumsi energi dan pola historis dari dataset.")
    history = read_history()
    ref = pd.read_csv(REFERENCE_PATH) if REFERENCE_PATH.exists() else pd.DataFrame()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", f"{len(history):,}")
    c2.metric("Model Features", len(feature_names))
    c3.metric("Historical Records", f"{len(ref):,}" if not ref.empty else "—")
    c4.metric("Test R²", f"{metrics['testing']['R2']:.3f}")
    st.subheader("Historical energy consumption")
    if not ref.empty:
        ref["date"] = pd.to_datetime(ref["date"])
        daily = ref.set_index("date")["Appliances"].resample("D").mean()
        st.line_chart(daily, height=280)
        left, right = st.columns(2)
        with left:
            st.markdown("**Average consumption by hour**")
            hourly = ref.assign(hour=ref["date"].dt.hour).groupby("hour")["Appliances"].mean()
            st.bar_chart(hourly)
        with right:
            st.markdown("**Recent prediction results**")
            if not history.empty:
                st.dataframe(history[["created_at", "predicted_wh"]].head(8), use_container_width=True, hide_index=True)
            else:
                st.info("Belum ada prediksi. Buka Energy Prediction untuk memulai.")
    else:
        st.warning("Data historis belum tersedia. Jalankan train_model.py kembali.")
    st.caption("Data historis berasal dari energydata_complete.csv, bukan pembacaan sensor langsung.")

elif page == "Energy Prediction":
    page_header("Energy Prediction", "Masukkan 27 fitur sesuai urutan dan definisi model dari notebook.")
    st.warning("Prediksi ini merupakan estimasi Appliances (Wh per pengamatan), bukan total kWh tagihan listrik. Model membutuhkan input seluruh 27 fitur.")
    scenario_date = st.date_input("Tanggal skenario", value=date.today())
    scenario_time = st.time_input("Jam skenario", value=time(12, 0))
    hour = scenario_time.hour
    day_of_week = scenario_date.weekday()
    st.caption(f"Fitur waktu otomatis: hour = {hour}, day_of_week = {day_of_week} (Senin=0 sampai Minggu=6).")

    labels = {
        "lights": "Lights (W)", "T1": "T1 – Temperature (°C)", "RH_1": "RH_1 – Humidity (%)",
        "T2": "T2 – Temperature (°C)", "RH_2": "RH_2 – Humidity (%)", "T3": "T3 – Temperature (°C)",
        "RH_3": "RH_3 – Humidity (%)", "T4": "T4 – Temperature (°C)", "RH_4": "RH_4 – Humidity (%)",
        "T5": "T5 – Temperature (°C)", "RH_5": "RH_5 – Humidity (%)", "T6": "T6 – Temperature (°C)",
        "RH_6": "RH_6 – Humidity (%)", "T7": "T7 – Temperature (°C)", "RH_7": "RH_7 – Humidity (%)",
        "T8": "T8 – Temperature (°C)", "RH_8": "RH_8 – Humidity (%)", "T9": "T9 – Temperature (°C)",
        "RH_9": "RH_9 – Humidity (%)", "T_out": "Outdoor Temperature (°C)", "Press_mm_hg": "Pressure (mmHg)",
        "RH_out": "Outdoor Humidity (%)", "Windspeed": "Wind Speed (m/s)", "Visibility": "Visibility (km)",
        "Tdewpoint": "Dew Point (°C)", "hour": "Hour", "day_of_week": "Day of Week",
    }
    with st.form("prediction_form"):
        st.markdown("#### Indoor conditions")
        indoor = [f for f in feature_names if f.startswith("T") or f.startswith("RH_")]
        indoor = [f for f in indoor if f not in ["T_out", "Tdewpoint", "RH_out"]]
        cols = st.columns(3)
        values = {}
        for i, feature in enumerate(indoor):
            with cols[i % 3]:
                default = safe_float(metadata["defaults"][feature])
                lo = safe_float(metadata["minimums"][feature]); hi = safe_float(metadata["maximums"][feature])
                values[feature] = st.number_input(labels.get(feature, feature), value=default, min_value=lo, max_value=hi, key=f"input_{feature}", format="%.2f")
        st.markdown("#### Outdoor and environmental conditions")
        outdoor = ["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint", "lights"]
        cols = st.columns(3)
        for i, feature in enumerate(outdoor):
            with cols[i % 3]:
                default = safe_float(metadata["defaults"][feature])
                lo = safe_float(metadata["minimums"][feature]); hi = safe_float(metadata["maximums"][feature])
                values[feature] = st.number_input(labels.get(feature, feature), value=default, min_value=lo, max_value=hi, key=f"input_{feature}", format="%.2f")
        submitted = st.form_submit_button("⚡ Predict Energy Consumption", type="primary", use_container_width=True)
    if submitted:
        values["hour"] = hour
        values["day_of_week"] = day_of_week
        input_df = pd.DataFrame([[values[f] for f in feature_names]], columns=feature_names)
        prediction = float(model.predict(input_df)[0])
        save_prediction(datetime.combine(scenario_date, scenario_time).isoformat(timespec="minutes"), prediction, values)
        st.markdown("### Prediction result")
        st.markdown(f'<div class="result"><div style="font-size:.9rem;color:#b9d8d2">Estimated Appliances consumption</div><div style="font-size:2.3rem;font-weight:750;color:#5eead4">{prediction:,.2f} Wh</div><div style="color:#b9d8d2">per observation interval in the source dataset</div></div>', unsafe_allow_html=True)
        st.success("Prediksi berhasil disimpan ke Prediction History.")
        st.caption("Hasil adalah estimasi model berdasarkan input pengguna. Nilai tidak otomatis mewakili konsumsi seluruh rumah atau tagihan bulanan.")

elif page == "Analytics":
    page_header("Energy Analytics", "Eksplorasi pola konsumsi dari dataset historis yang digunakan notebook.")
    if not REFERENCE_PATH.exists():
        st.warning("Data referensi belum tersedia. Jalankan train_model.py.")
    else:
        data = pd.read_csv(REFERENCE_PATH)
        data["date"] = pd.to_datetime(data["date"])
        min_d, max_d = data["date"].min().date(), data["date"].max().date()
        start, end = st.date_input("Rentang tanggal", value=(min_d, max_d), min_value=min_d, max_value=max_d)
        filtered = data[(data["date"].dt.date >= start) & (data["date"].dt.date <= end)].copy()
        if filtered.empty:
            st.info("Tidak ada data pada rentang tersebut.")
        else:
            a, b, c = st.columns(3)
            a.metric("Average", f"{filtered['Appliances'].mean():.2f} Wh")
            b.metric("Maximum", f"{filtered['Appliances'].max():.0f} Wh")
            c.metric("Minimum", f"{filtered['Appliances'].min():.0f} Wh")
            filtered["hour"] = filtered["date"].dt.hour
            filtered["day"] = filtered["date"].dt.day_name()
            left, right = st.columns(2)
            with left:
                st.markdown("**Mean Appliances by hour**")
                st.bar_chart(filtered.groupby("hour")["Appliances"].mean())
            with right:
                st.markdown("**Mean Appliances by day of week**")
                order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
                day_means = filtered.groupby("day")["Appliances"].mean().reindex(order)
                st.bar_chart(day_means)
            st.markdown("**Consumption over time**")
            st.line_chart(filtered.set_index("date")["Appliances"].resample("D").mean())
            st.dataframe(filtered.head(100), use_container_width=True, hide_index=True)
    st.caption("Analytics ini bersumber dari dataset statis. Belum terhubung ke smart meter atau IoT sensor.")

elif page == "Prediction History":
    page_header("Prediction History", "Riwayat prediksi yang tersimpan secara lokal di SQLite.")
    history = read_history()
    if history.empty:
        st.info("Belum ada riwayat prediksi. Buat prediksi terlebih dahulu.")
    else:
        st.metric("Saved predictions", len(history))
        st.dataframe(history.drop(columns=["inputs_json"]), use_container_width=True, hide_index=True)
        csv = history.to_csv(index=False).encode("utf-8")
        st.download_button("Download history CSV", csv, "energywise_prediction_history.csv", "text/csv")
        with st.expander("Inspect prediction inputs"):
            selected_id = st.selectbox("Prediction ID", history["id"].tolist())
            row = history.loc[history["id"] == selected_id].iloc[0]
            st.json(json.loads(row["inputs_json"]))

elif page == "Model Information":
    page_header("Model Information", "Detail model machine learning dan evaluasi dari proses training.")
    st.subheader("Model configuration")
    st.json(metrics["model"])
    st.subheader("Evaluation metrics")
    train, test = metrics["training"], metrics["testing"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Test R²", f"{test['R2']:.4f}")
    c2.metric("Test MAE", f"{test['MAE']:.2f} Wh")
    c3.metric("Test RMSE", f"{test['RMSE']:.2f} Wh")
    st.dataframe(pd.DataFrame([{"Dataset": "Training", **train}, {"Dataset": "Testing", **test}]), use_container_width=True, hide_index=True)
    st.subheader("Model input features")
    st.write(", ".join(feature_names))
    st.caption("Metrik dihitung ulang oleh train_model.py pada split acak 70:30 dengan random_state=42, mengikuti notebook. Nilainya tidak diklaim sebagai hasil yang sudah diverifikasi sampai training dijalankan.")
