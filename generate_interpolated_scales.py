import pandas as pd
from pathlib import Path
import numpy as np

TRAIN_DATA_DIR = Path('e:/VScode Projects/codes/wenxianzongshu/train_data')
INPUT_FILE = TRAIN_DATA_DIR / 'data_1_with_time_features.xlsx'

SCALES = [
    (5,  'data_5_perfect_T.xlsx'),
    (10, 'data_10_with_time_features.xlsx'),
    (30, 'data_30_with_time_features.xlsx'),
    (60, 'data_60_with_time_features.xlsx'),
]

def add_time_features(df):
    dt = df["Date"].dt
    df["month"] = dt.month
    df["hour"] = dt.hour
    df["minute"] = dt.minute
    df["dayofweek"] = dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(np.float32)

    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["minute_sin"] = np.sin(2 * np.pi * df["minute"] / 60)
    df["minute_cos"] = np.cos(2 * np.pi * df["minute"] / 60)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    return df

def main():
    if not INPUT_FILE.exists():
        print(f"ERROR: 源文件不存在 {INPUT_FILE}")
        return

    print("正在加载 1 分钟源数据...")
    raw_df = pd.read_excel(INPUT_FILE)
    
    rename_dict = {}
    for c in raw_df.columns:
        cl = c.lower().strip()
        if cl == 'date' or c == '日期': rename_dict[c] = 'Date'
        elif cl == 'tout': rename_dict[c] = 'Tout'
        elif cl == 'tin':  rename_dict[c] = 'Tin'
        elif cl == 'rh':   rename_dict[c] = 'RH'
        elif cl == 'load': rename_dict[c] = 'Load'
        elif cl == 'ts':   rename_dict[c] = 'Ts'
        elif cl == 'tr':   rename_dict[c] = 'Tr'
    raw_df = raw_df.rename(columns=rename_dict)
    
    cols_to_keep = ["Date", "Tout", "Tin", "RH", "Load", "Ts", "Tr"]
    df = raw_df[cols_to_keep].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"])
    df = df.set_index("Date")

    for minutes, output_name in SCALES:
        print(f"正在生成 {minutes} 分钟数据...")
        # 1. 聚合平均
        df_res = df.resample(f"{minutes}min").mean()
        
        # 2. 对空值进行线性插值补全
        df_res = df_res.interpolate(method='linear', limit_direction='both')
        
        df_res = df_res.reset_index()
        
        # 3. 生成时间特征
        df_res = add_time_features(df_res)
        
        output_path = TRAIN_DATA_DIR / output_name
        df_res.to_excel(output_path, index=False)
        print(f" -> 已保存: {output_name} | 行数: {len(df_res)} | 列: {list(df_res.columns)}")

if __name__ == "__main__":
    main()
