"""
cow_ai_analyzer.py
------------------
Script doc lap: Doc du lieu tu database, chay AI phan tich hanh vi bo,
gui ket qua qua Telegram.

Chay rieng biet hoac theo lich (cron job / Task Scheduler).

  python cow_ai_analyzer.py        -> phan tich toan bo du lieu
  python cow_ai_analyzer.py 24h    -> 24 gio gan nhat
  python cow_ai_analyzer.py 48h    -> 48 gio gan nhat
"""

import sqlite3
import pandas as pd
import numpy as np
import requests
import joblib
import os
import sys
from datetime import datetime, timedelta
from dotenv import load_dotenv
import os

load_dotenv("token.env")

# =============================
# CONFIG
# =============================

DB_PATH     = "cow_behavior.db"
MODEL_PATH  = "cow_anomaly_model.pkl"
SCALER_PATH = "cow_scaler.pkl"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# =============================
# QUERY DATABASE
# =============================

def load_recent_data(hours=24):
    if not os.path.exists(DB_PATH):
        print(f"[ERROR] Database {DB_PATH} not found. Run main pipeline first.")
        return None

    conn = sqlite3.connect(DB_PATH)
    cutoff = (datetime.now() - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")
    df = pd.read_sql(
        f"SELECT * FROM cow_sensor_data WHERE time >= '{cutoff}' ORDER BY time ASC",
        conn
    )
    conn.close()
    print(f"[OK] Loaded {len(df)} records from last {hours} hours")
    return df


def load_all_data():
    if not os.path.exists(DB_PATH):
        print(f"[ERROR] Database {DB_PATH} not found. Run main pipeline first.")
        return None

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM cow_sensor_data ORDER BY time ASC", conn)
    conn.close()
    print(f"[OK] Loaded all {len(df)} records from database")
    return df


# =============================
# RE-ANALYZE WITH AI
# =============================

def re_analyze(df):
    if not os.path.exists(MODEL_PATH):
        print("[ERROR] Model not found. Run main pipeline first.")
        return df

    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    features  = ["ax", "ay", "az", "gx", "gy", "gz",
                 "acc_magnitude", "gyro_magnitude", "ax_roll", "ay_pitch"]
    available = [f for f in features if f in df.columns]

    X        = df[available].fillna(0)
    X_scaled = scaler.transform(X)

    predictions = model.predict(X_scaled)
    scores      = model.score_samples(X_scaled)

    df = df.copy()
    df["anomaly_score"] = scores
    df["is_anomaly"]    = (predictions == -1).astype(int)
    df["behavior_label"] = df.apply(_classify, axis=1)

    return df


def _classify(row):
    acc       = row.get("acc_magnitude", 0) or 0
    gyro      = row.get("gyro_magnitude", 0) or 0
    is_anomaly = row.get("is_anomaly", 0) or 0

    if is_anomaly:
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


# =============================
# BUILD DETAILED REPORT
# =============================

def build_detailed_report(df):
    total = len(df)
    if total == 0:
        return None

    anomaly_df = df[df["is_anomaly"] == 1] if "is_anomaly" in df.columns else pd.DataFrame()
    anomaly_count = len(anomaly_df)
    anomaly_rate  = anomaly_count / total * 100

    period_anomaly = (
        anomaly_df["time_period"].value_counts().to_dict()
        if ("time_period" in anomaly_df.columns and len(anomaly_df) > 0) else {}
    )

    behavior_counts = (
        df["behavior_label"].value_counts().to_dict()
        if "behavior_label" in df.columns else {}
    )

    top_anomalies = []
    if "anomaly_score" in anomaly_df.columns and len(anomaly_df) > 0:
        worst = anomaly_df.nsmallest(3, "anomaly_score")
        for _, r in worst.iterrows():
            top_anomalies.append({
                "time":  str(r.get("time", "")),
                "acc":   round(float(r.get("acc_magnitude", 0)), 2),
                "gyro":  round(float(r.get("gyro_magnitude", 0)), 2),
                "label": str(r.get("behavior_label", "?")),
            })

    time_start = df["time"].min() if "time" in df.columns else "N/A"
    time_end   = df["time"].max() if "time" in df.columns else "N/A"

    return {
        "total":            total,
        "anomaly_count":    anomaly_count,
        "normal_count":     total - anomaly_count,
        "anomaly_rate":     anomaly_rate,
        "avg_acc":  round(df["acc_magnitude"].mean(),  2) if "acc_magnitude"  in df.columns else 0,
        "max_acc":  round(df["acc_magnitude"].max(),   2) if "acc_magnitude"  in df.columns else 0,
        "avg_gyro": round(df["gyro_magnitude"].mean(), 2) if "gyro_magnitude" in df.columns else 0,
        "max_gyro": round(df["gyro_magnitude"].max(),  2) if "gyro_magnitude" in df.columns else 0,
        "avg_temp": round(df["temp"].mean(), 2) if "temp" in df.columns else None,
        "behavior_counts":  behavior_counts,
        "period_anomaly":   period_anomaly,
        "top_anomalies":    top_anomalies,
        "time_start":       str(time_start),
        "time_end":         str(time_end),
    }


# =============================
# FORMAT & SEND TELEGRAM
# =============================

def send_telegram_report(report, mode="realtime"):
    if report is None:
        send_telegram_raw("[WARN] Khong co du lieu de phan tich.")
        return

    now  = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    rate = report["anomaly_rate"]

    if rate >= 30:
        status = "[!!! CANH BAO CAO - Kiem tra ngay !!!]"
    elif rate >= 15:
        status = "[! CANH BAO - Theo doi chat hon !]"
    else:
        status = "[BINH THUONG]"

    beh_text = ""
    for k, v in report["behavior_counts"].items():
        prefix = "  [!!]" if any(w in k for w in ["ABNORMAL", "PANIC", "RUNNING"]) else "  --"
        beh_text += f"{prefix} {k}: <b>{v}</b>\n"

    top_text = ""
    for i, a in enumerate(report["top_anomalies"], 1):
        top_text += f"  {i}. [{a['time']}] {a['label']} | Acc:{a['acc']} Gyro:{a['gyro']}\n"

    period_text = ""
    for p, c in report["period_anomaly"].items():
        period_text += f"  -- {p}: {c} lan\n"

    temp_line = f"  Nhiet do TB : {report['avg_temp']} C\n" if report.get("avg_temp") else ""

    msg = (
        f"<b>PHAN TICH HANH VI DAN BO</b> [{mode.upper()}]\n"
        f"Thoi gian : {now}\n"
        f"Trang thai: <b>{status}</b>\n\n"
        f"Du lieu   : {report['time_start']}  ->  {report['time_end']}\n\n"
        "<b>THONG KE TONG QUAN</b>\n"
        f"  Tong mau    : <b>{report['total']}</b>\n"
        f"  Binh thuong : <b>{report['normal_count']}</b>\n"
        f"  Bat thuong  : <b>{report['anomaly_count']} ({rate:.1f}%)</b>\n\n"
        "<b>CHI SO CAM BIEN</b>\n"
        f"  Gia toc TB/Max  : {report['avg_acc']} / {report['max_acc']}\n"
        f"  Con quay TB/Max : {report['avg_gyro']} / {report['max_gyro']}\n"
        f"{temp_line}\n"
        "<b>PHAN LOAI HANH VI</b>\n"
        f"{beh_text or '  -- (chua co)\n'}\n"
        "<b>BAT THUONG THEO KHUNG GIO</b>\n"
        f"{period_text or '  -- Khong co bat thuong\n'}\n"
        "<b>TOP BAT THUONG NGHIEM TRONG NHAT</b>\n"
        f"{top_text or '  -- Khong phat hien bat thuong\n'}\n"
        "DB    : cow_behavior.db\n"
        "Model : Isolation Forest AI\n"
    )
    send_telegram_raw(msg)


def send_telegram_raw(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code == 200:
            print("[OK] Telegram sent!")
        else:
            print(f"[WARN] Telegram error {resp.status_code}: {resp.text}")
    except Exception as e:
        print(f"[ERROR] Telegram failed: {e}")


# =============================
# MAIN
# =============================

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode == "24h":
        print("[INFO] Analyzing last 24 hours...")
        df = load_recent_data(hours=24)
    elif mode == "48h":
        print("[INFO] Analyzing last 48 hours...")
        df = load_recent_data(hours=48)
    else:
        print("[INFO] Analyzing ALL data...")
        df = load_all_data()

    if df is not None and len(df) > 0:
        df     = re_analyze(df)
        report = build_detailed_report(df)
        send_telegram_report(report, mode=mode)

        print("\nSummary:")
        print(f"  Total    : {report['total']}")
        print(f"  Anomaly  : {report['anomaly_count']} ({report['anomaly_rate']:.1f}%)")
        print(f"  Behaviors: {report['behavior_counts']}")
    else:
        print("[ERROR] No data available")
