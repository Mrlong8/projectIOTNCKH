import gspread
import pandas as pd
import numpy as np
from google.oauth2.service_account import Credentials

# =============================
# 1. GOOGLE SHEET CONNECTION
# =============================

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]

creds = Credentials.from_service_account_file(
    "esp32project-489515-64611e0c6c4f.json",
    scopes=SCOPES
)

client = gspread.authorize(creds)

# =============================
# 2. LOAD RAW DATA
# =============================

raw_url = "https://docs.google.com/spreadsheets/d/15M1-Gzf7PS6qJ0tZT5sBLVgdOWnLo3ZoENH2mQOZZTY"

raw_ws = client.open_by_url(raw_url).sheet1
raw_data = raw_ws.get_all_records()

df = pd.DataFrame(raw_data)

# chuẩn hóa tên cột
df.columns = df.columns.str.strip().str.lower()

print("RAW DATA SAMPLE")
print(df.head())

# =============================
# 3. BASIC CLEANING
# =============================

# xóa dòng trống
df = df.dropna(how="all")

# xóa dòng trùng
df = df.drop_duplicates()

# xóa khoảng trắng
for col in df.columns:
    df[col] = df[col].astype(str).str.strip()

# =============================
# 4. FIX NUMBER FORMAT
# =============================

# đổi dấu phẩy -> dấu chấm
df = df.replace(",", ".", regex=True)

# =============================
# 5. CONVERT DATA TYPE
# =============================

sensor_cols = ["ax","ay","az","gx","gy","gz"]

for col in sensor_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# xóa dòng sensor lỗi
df = df.dropna(subset=sensor_cols)

# =============================
# 6. TIME FORMAT
# =============================

df["time"] = pd.to_datetime(df["time"], errors="coerce")

df = df.dropna(subset=["time"])

# =============================
# 7. REMOVE SENSOR OUTLIERS
# =============================

df = df[
    (df["ax"].between(-2000,2000)) &
    (df["ay"].between(-2000,2000)) &
    (df["az"].between(-2000,2000)) &
    (df["gx"].between(-500,500)) &
    (df["gy"].between(-500,500)) &
    (df["gz"].between(-500,500))
]

# =============================
# 8. CALCULATE ACC MAGNITUDE
# =============================

df["acc_magnitude"] = np.sqrt(
    df["ax"]**2 +
    df["ay"]**2 +
    df["az"]**2
)

# =============================
# 9. REMOVE ABNORMAL VALUES
# =============================

df = df[df["acc_magnitude"].between(400,2000)]

# =============================
# 10. SORT DATA
# =============================

df = df.sort_values("time")

# chuyển time về string
df["time"] = df["time"].dt.strftime("%Y-%m-%d %H:%M:%S")

print("\nCLEAN DATA SAMPLE")
print(df.head())

print("\nTOTAL CLEAN ROWS:", len(df))

# =============================
# 11. WRITE CLEAN DATA
# =============================

clean_url = "https://docs.google.com/spreadsheets/d/1QvYroTd-Wei4gT5XD2C8vdh57kX-5fWkhuPTSXOwSXE"

clean_ws = client.open_by_url(clean_url).sheet1

# xóa dữ liệu cũ
clean_ws.clear()

# ghi dữ liệu mới
data = [df.columns.tolist()] + df.values.tolist()

clean_ws.update("A1", data)

print("\nSUCCESS: Clean data written to Google Sheet")