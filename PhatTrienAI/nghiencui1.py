import pandas as pd
import numpy as np

# =========================
# 1. Đọc dữ liệu
# =========================
df = pd.read_csv("dataset.csv")

# Chuẩn hóa tên cột
df.columns = df.columns.str.strip().str.lower()

print("Columns in dataset:")
print(df.columns)

# =========================
# 2. Chuyển dữ liệu sensor sang float
# =========================
sensor_cols = ["ax","ay","az","gx","gy","gz","temp"]

for col in sensor_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.replace(",", ".").astype(float)

# =========================
# 3. Chuyển time sang datetime
# =========================
if "time" in df.columns:
    df["time"] = pd.to_datetime(df["time"], dayfirst=True, errors="coerce")

# =========================
# 4. Xóa dữ liệu lỗi
# =========================
df = df.dropna()

# =========================
# 5. Loại bỏ outlier (giới hạn cảm biến)
# =========================
df = df[(df["gx"].abs() < 300)]
df = df[(df["gy"].abs() < 300)]
df = df[(df["gz"].abs() < 300)]

# =========================
# 6. Tạo feature mới cho AI
# =========================

# Magnitude acceleration
df["acc_mag"] = np.sqrt(
    df["ax"]**2 +
    df["ay"]**2 +
    df["az"]**2
)

# Magnitude gyro
df["gyro_mag"] = np.sqrt(
    df["gx"]**2 +
    df["gy"]**2 +
    df["gz"]**2
)

# =========================
# 7. Lưu dữ liệu sạch
# =========================
df.to_csv("dataset_clean.csv", index=False)

print("Cleaning complete")
print("Số dòng dữ liệu:", len(df))