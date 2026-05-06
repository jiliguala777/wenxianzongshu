"""
用与原版 build_time_feature_datasets.py 完全一致的逻辑，
从 data_1.xlsx 聚合生成 5/10/30/60 分钟数据，命名为 data_X_x.xlsx
同时为 data_1.xlsx 自身也生成 data_1_x.xlsx（仅添加时间特征，不聚合）
"""
import numpy as np
import pandas as pd
from pathlib import Path

TRAIN_DIR = Path("train_data")
INPUT_FILE = TRAIN_DIR / "data_1.xlsx"

def add_time_features(df):
    result = df.copy()
    result["Date"] = pd.to_datetime(result["Date"], errors="coerce")
    dt = result["Date"].dt
    result["month"] = dt.month
    result["day"] = dt.day
    result["hour"] = dt.hour
    result["minute"] = dt.minute
    result["dayofweek"] = dt.dayofweek
    result["is_weekend"] = (result["dayofweek"] >= 5).astype(int)
    result["month_sin"] = np.sin(2 * np.pi * (result["month"] - 1) / 12)
    result["month_cos"] = np.cos(2 * np.pi * (result["month"] - 1) / 12)
    result["hour_sin"] = np.sin(2 * np.pi * result["hour"] / 24)
    result["hour_cos"] = np.cos(2 * np.pi * result["hour"] / 24)
    result["minute_sin"] = np.sin(2 * np.pi * result["minute"] / 60)
    result["minute_cos"] = np.cos(2 * np.pi * result["minute"] / 60)
    result["dow_sin"] = np.sin(2 * np.pi * result["dayofweek"] / 7)
    result["dow_cos"] = np.cos(2 * np.pi * result["dayofweek"] / 7)
    return result

def main():
    print(f"加载源数据: {INPUT_FILE}")
    df = pd.read_excel(INPUT_FILE).iloc[:, :5].dropna().copy()
    df.columns = ["Date", "Tout", "Tin", "RH", "Load"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("Date").drop_duplicates(subset=["Date"])
    df = df.set_index("Date")
    print(f"  清洗后行数: {len(df)}")

    # 1. 先为 data_1 本身生成（不聚合，只添加时间特征）
    df1 = df.reset_index().copy()
    df1 = add_time_features(df1)
    out1 = TRAIN_DIR / "data_1_x.xlsx"
    df1.to_excel(out1, index=False)
    print(f"data_1_x.xlsx: {len(df1)} 行")

    # 2. 聚合生成 5/10/30/60
    agg_map = {"Tout": "mean", "Tin": "mean", "RH": "mean", "Load": "mean"}
    scales = {
        5:  "data_5_x.xlsx",
        10: "data_10_x.xlsx",
        30: "data_30_x.xlsx",
        60: "data_60_x.xlsx",
    }

    for minutes, out_name in scales.items():
        df_res = df.resample(f"{minutes}min").agg(agg_map)
        df_res = df_res.dropna(how="all").reset_index()
        df_res = add_time_features(df_res)
        out_path = TRAIN_DIR / out_name
        df_res.to_excel(out_path, index=False)
        print(f"{out_name}: {len(df_res)} 行")

    print("全部完成！")

if __name__ == "__main__":
    main()
