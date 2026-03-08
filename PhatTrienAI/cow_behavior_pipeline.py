import gspread
import pandas as pd
import numpy as np
import sqlite3
import os
import json
import requests
from datetime import datetime
from google.oauth2.service_account import Credentials
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import warnings
from dotenv import load_dotenv
import os

load_dotenv("token.env")
warnings.filterwarnings("ignore")

# =============================
# CONFIG
# =============================

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

RAW_URL = "https://docs.google.com/spreadsheets/d/15M1-Gzf7PS6qJ0tZT5sBLVgdOWnLo3ZoENH2mQOZZTY"
CLEAN_URL = "https://docs.google.com/spreadsheets/d/1QvYroTd-Wei4gT5XD2C8vdh57kX-5fWkhuPTSXOwSXE"

DB_PATH = "cow_behavior.db"
MODEL_PATH = "cow_anomaly_model.pkl"
SCALER_PATH = "cow_scaler.pkl"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]
FEATURE_COLS = ["ax", "ay", "az", "gx", "gy", "gz", "acc_magnitude", "temp"]


# =============================
# 1. GOOGLE SHEET CONNECTION
# =============================

def connect_google_sheet():
    creds = Credentials.from_service_account_file(
        "esp32project-489515-64611e0c6c4f.json",
        scopes=SCOPES
    )
    client = gspread.authorize(creds)
    return client


# =============================
# 2. LOAD RAW DATA
# =============================

def load_raw_data(client):
    raw_ws = client.open_by_url(RAW_URL).sheet1
    raw_data = raw_ws.get_all_records()
    df = pd.DataFrame(raw_data)
    df.columns = df.columns.str.strip().str.lower()
    print("[OK] RAW DATA LOADED:", len(df), "rows")
    print(df.head())
    return df


# =============================
# 3. CLEAN DATA
# =============================

def clean_data(df):
    df = df.dropna(how="all").drop_duplicates()

    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()

    df = df.replace(",", ".", regex=True)

    for col in SENSOR_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "temp" in df.columns:
        df["temp"] = pd.to_numeric(df["temp"], errors="coerce")

    df = df.dropna(subset=SENSOR_COLS)

    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])

    df = df[
        (df["ax"].between(-2000, 2000)) &
        (df["ay"].between(-2000, 2000)) &
        (df["az"].between(-2000, 2000)) &
        (df["gx"].between(-500, 500)) &
        (df["gy"].between(-500, 500)) &
        (df["gz"].between(-500, 500))
    ]

    df["acc_magnitude"] = np.sqrt(df["ax"]**2 + df["ay"]**2 + df["az"]**2)
    df = df[df["acc_magnitude"].between(400, 2000)]
    df = df.sort_values("time")

    df["gyro_magnitude"] = np.sqrt(df["gx"]**2 + df["gy"]**2 + df["gz"]**2)
    df["ax_roll"]  = np.arctan2(df["ay"], df["az"]) * (180 / np.pi)
    df["ay_pitch"] = np.arctan2(-df["ax"], np.sqrt(df["ay"]**2 + df["az"]**2)) * (180 / np.pi)

    df["hour"] = df["time"].dt.hour
    df["time_period"] = df["hour"].apply(categorize_time)
    df["time_str"] = df["time"].dt.strftime("%Y-%m-%d %H:%M:%S")

    print("[OK] CLEAN DATA:", len(df), "rows")
    return df


def categorize_time(hour):
    if 6 <= hour < 12:
        return "morning"
    elif 12 <= hour < 18:
        return "afternoon"
    elif 18 <= hour < 22:
        return "evening"
    else:
        return "night"


# =============================
# 4. WRITE CLEAN DATA TO SHEET
# =============================

def write_clean_to_sheet(client, df):
    clean_ws = client.open_by_url(CLEAN_URL).sheet1
    clean_ws.clear()

    export_df = df.copy()
    export_df["time"] = export_df["time_str"]
    export_df = export_df.drop(columns=["time_str", "hour"], errors="ignore")

    data = [export_df.columns.tolist()] + export_df.values.tolist()
    clean_ws.update("A1", data)
    print("[OK] Clean data written to Google Sheet")


# =============================
# 5. SAVE TO SQLite DATABASE
# =============================

def save_to_database(df):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS cow_sensor_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            time TEXT NOT NULL,
            ax REAL, ay REAL, az REAL,
            gx REAL, gy REAL, gz REAL,
            temp REAL,
            acc_magnitude REAL,
            gyro_magnitude REAL,
            ax_roll REAL,
            ay_pitch REAL,
            time_period TEXT,
            anomaly_score REAL DEFAULT NULL,
            is_anomaly INTEGER DEFAULT NULL,
            behavior_label TEXT DEFAULT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analysis_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_time TEXT,
            total_records INTEGER,
            anomaly_count INTEGER,
            anomaly_rate REAL,
            avg_acc_magnitude REAL,
            avg_gyro_magnitude REAL,
            max_acc_magnitude REAL,
            summary TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)

    conn.commit()

    insert_count = 0
    for _, row in df.iterrows():
        time_str = row["time_str"] if "time_str" in row else str(row["time"])

        existing = cursor.execute(
            "SELECT id FROM cow_sensor_data WHERE time = ?", (time_str,)
        ).fetchone()

        if not existing:
            cursor.execute("""
                INSERT INTO cow_sensor_data
                (time, ax, ay, az, gx, gy, gz, temp, acc_magnitude,
                 gyro_magnitude, ax_roll, ay_pitch, time_period)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                time_str,
                float(row.get("ax", 0)),
                float(row.get("ay", 0)),
                float(row.get("az", 0)),
                float(row.get("gx", 0)),
                float(row.get("gy", 0)),
                float(row.get("gz", 0)),
                float(row.get("temp", 0)) if pd.notna(row.get("temp")) else None,
                float(row.get("acc_magnitude", 0)),
                float(row.get("gyro_magnitude", 0)),
                float(row.get("ax_roll", 0)),
                float(row.get("ay_pitch", 0)),
                str(row.get("time_period", "unknown"))
            ))
            insert_count += 1

    conn.commit()
    conn.close()
    print(f"[OK] Database: {insert_count} new rows inserted -> {DB_PATH}")
    return insert_count


# =============================
# 6. TRAIN ANOMALY DETECTION AI
# =============================

def train_ai_model():
    conn = sqlite3.connect(DB_PATH)
    df_train = pd.read_sql("SELECT * FROM cow_sensor_data", conn)
    conn.close()

    if len(df_train) < 10:
        print("[WARN] Not enough data to train AI (need >= 10 rows)")
        return None, None

    features = ["ax", "ay", "az", "gx", "gy", "gz",
                "acc_magnitude", "gyro_magnitude", "ax_roll", "ay_pitch"]
    available_features = [f for f in features if f in df_train.columns]

    X = df_train[available_features].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=100,
        contamination=0.1,
        random_state=42,
        max_samples="auto"
    )
    model.fit(X_scaled)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    print(f"[OK] AI Model trained on {len(df_train)} samples -> {MODEL_PATH}")
    return model, scaler


# =============================
# 7. ANALYZE WITH AI
# =============================

def analyze_with_ai(df_raw):
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("[INFO] Model not found. Training now...")
        model, scaler = train_ai_model()
    else:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("[OK] Model loaded from file")

    if model is None:
        return None

    features = ["ax", "ay", "az", "gx", "gy", "gz",
                "acc_magnitude", "gyro_magnitude", "ax_roll", "ay_pitch"]
    available_features = [f for f in features if f in df_raw.columns]

    X = df_raw[available_features].fillna(0)
    X_scaled = scaler.transform(X)

    predictions = model.predict(X_scaled)    # 1 = normal, -1 = anomaly
    scores = model.score_samples(X_scaled)

    df_result = df_raw.copy()
    df_result["anomaly_score"] = scores
    df_result["is_anomaly"] = (predictions == -1).astype(int)
    df_result["behavior_label"] = df_result.apply(classify_behavior, axis=1)

    update_database_with_analysis(df_result)
    return df_result


def classify_behavior(row):
    acc = row.get("acc_magnitude", 0)
    gyro = row.get("gyro_magnitude", 0)
    is_anomaly = row.get("is_anomaly", 0)

    if is_anomaly == 1:
        if acc > 1500 or gyro > 200:
            return "RUNNING/PANIC"
        elif acc > 1200 or gyro > 100:
            return "ACTIVE_MOVEMENT"
        else:
            return "ABNORMAL_BEHAVIOR"
    else:
        if acc < 600 and gyro < 20:
            return "RESTING/SLEEPING"
        elif acc < 800 and gyro < 50:
            return "STANDING_STILL"
        elif acc < 1100 and gyro < 100:
            return "WALKING_NORMAL"
        else:
            return "NORMAL_ACTIVE"


def update_database_with_analysis(df_result):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    for _, row in df_result.iterrows():
        time_str = row.get("time_str", str(row.get("time", "")))
        cursor.execute("""
            UPDATE cow_sensor_data
            SET anomaly_score = ?, is_anomaly = ?, behavior_label = ?
            WHERE time = ?
        """, (
            float(row.get("anomaly_score", 0)),
            int(row.get("is_anomaly", 0)),
            str(row.get("behavior_label", "UNKNOWN")),
            time_str
        ))

    conn.commit()
    conn.close()
    print("[OK] Database updated with AI analysis results")


# =============================
# 8. GENERATE ANALYSIS REPORT
# =============================

def generate_report(df_result):
    total = len(df_result)
    anomaly_count = df_result["is_anomaly"].sum()
    anomaly_rate = (anomaly_count / total * 100) if total > 0 else 0

    avg_acc  = df_result["acc_magnitude"].mean()
    max_acc  = df_result["acc_magnitude"].max()
    avg_gyro = df_result["gyro_magnitude"].mean()
    max_gyro = df_result["gyro_magnitude"].max()

    behavior_counts = df_result["behavior_label"].value_counts()
    anomaly_df = df_result[df_result["is_anomaly"] == 1]

    if len(anomaly_df) > 0:
        anomaly_times = anomaly_df["time_str"].tolist() if "time_str" in anomaly_df.columns else []
        top_anomaly_time = anomaly_times[0] if anomaly_times else "N/A"
        anomaly_period = anomaly_df["time_period"].value_counts()
        peak_period = anomaly_period.index[0] if len(anomaly_period) > 0 else "N/A"
    else:
        top_anomaly_time = "N/A"
        peak_period = "N/A"

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO analysis_log
        (analysis_time, total_records, anomaly_count, anomaly_rate,
         avg_acc_magnitude, avg_gyro_magnitude, max_acc_magnitude, summary)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        total, anomaly_count, round(anomaly_rate, 2),
        round(avg_acc, 2), round(avg_gyro, 2), round(max_acc, 2),
        json.dumps(behavior_counts.to_dict())
    ))
    conn.commit()
    conn.close()

    return {
        "total": total,
        "anomaly_count": anomaly_count,
        "anomaly_rate": anomaly_rate,
        "avg_acc": avg_acc,
        "max_acc": max_acc,
        "avg_gyro": avg_gyro,
        "max_gyro": max_gyro,
        "behavior_counts": behavior_counts.to_dict(),
        "peak_anomaly_period": peak_period,
        "first_anomaly_time": top_anomaly_time,
    }


# =============================
# 9. SEND TELEGRAM MESSAGE
# =============================

def send_telegram(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            print("[OK] Telegram message sent!")
        else:
            print(f"[WARN] Telegram error: {resp.status_code} - {resp.text}")
    except Exception as e:
        print(f"[ERROR] Telegram failed: {e}")


def format_telegram_message(report, db_path):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    anomaly_rate = report["anomaly_rate"]

    if anomaly_rate >= 30:
        status_text = "[!!! CANH BAO CAO !!!]"
    elif anomaly_rate >= 15:
        status_text = "[! CANH BAO TRUNG BINH !]"
    else:
        status_text = "[BINH THUONG]"

    behavior_lines = ""
    for label, count in report["behavior_counts"].items():
        prefix = "  [!!]" if "ABNORMAL" in label or "PANIC" in label else "  --"
        behavior_lines += f"{prefix} {label}: {count} lan\n"

    msg = (
        "<b>BAO CAO PHAN TICH HANH VI DAN BO</b>\n"
        f"Thoi gian : {now}\n"
        f"Trang thai: <b>{status_text}</b>\n\n"
        "<b>TONG QUAN DU LIEU</b>\n"
        f"  Tong so mau phan tich : <b>{report['total']}</b>\n"
        f"  So mau bat thuong     : <b>{report['anomaly_count']}</b>\n"
        f"  Ty le bat thuong      : <b>{anomaly_rate:.1f}%</b>\n\n"
        "<b>CHI SO CAM BIEN</b>\n"
        f"  Gia toc TB  : {report['avg_acc']:.2f} | Max: {report['max_acc']:.2f}\n"
        f"  Con quay TB : {report['avg_gyro']:.2f} | Max: {report['max_gyro']:.2f}\n"
        f"  Bat thuong nhieu nhat luc : {report['peak_anomaly_period']}\n"
        f"  Lan bat thuong dau tien   : {report['first_anomaly_time']}\n\n"
        "<b>PHAN LOAI HANH VI</b>\n"
        f"{behavior_lines}\n"
        f"Database : {db_path}\n"
        "Model    : Isolation Forest AI\n"
    )
    return msg


# =============================
# 10. MAIN PIPELINE
# =============================

def run_pipeline():
    print("=" * 50)
    print("COW BEHAVIOR ANALYSIS PIPELINE")
    print("=" * 50)

    print("\n[1/7] Connecting to Google Sheets...")
    client = connect_google_sheet()

    print("\n[2/7] Loading raw data...")
    df_raw = load_raw_data(client)

    print("\n[3/7] Cleaning data...")
    df_clean = clean_data(df_raw)

    if len(df_clean) == 0:
        print("[ERROR] No valid data after cleaning!")
        return

    print("\n[4/7] Writing clean data to Google Sheet...")
    write_clean_to_sheet(client, df_clean)

    print("\n[5/7] Saving to SQLite database...")
    inserted = save_to_database(df_clean)

    print("\n[6/7] Training/Loading AI model...")
    model, scaler = train_ai_model()

    print("\n[7/7] Analyzing & sending results...")
    df_result = analyze_with_ai(df_clean)

    if df_result is not None:
        report = generate_report(df_result)
        message = format_telegram_message(report, DB_PATH)

        print("\n" + "=" * 50)
        print("ANALYSIS REPORT")
        print("=" * 50)
        print(f"Total samples : {report['total']}")
        print(f"Anomalies     : {report['anomaly_count']} ({report['anomaly_rate']:.1f}%)")
        print(f"Behaviors     : {report['behavior_counts']}")

        send_telegram(message)

    print("\n[DONE] PIPELINE COMPLETE!")
    print(f"  Database : {DB_PATH}")
    print(f"  Model    : {MODEL_PATH}")


if __name__ == "__main__":
    run_pipeline()
