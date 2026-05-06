import pandas as pd
import numpy as np
from pathlib import Path

TRAIN_DATA_DIR = Path('e:/VScode Projects/codes/wenxianzongshu/train_data')
INPUT_FILE = TRAIN_DATA_DIR / 'data_1_with_time_features.xlsx'
OUTPUT_FILE = TRAIN_DATA_DIR / 'data_1_new.xlsx'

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
        print(f"ERROR: 找不到文件 {INPUT_FILE}")
        return

    print("加载原始 1 分钟数据...")
    raw_df = pd.read_excel(INPUT_FILE)
    
    # 重命名规范化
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
    
    # 丢弃相同时间刻度的重复数据
    df = df.sort_values("Date").drop_duplicates(subset=["Date"])
    df = df.set_index("Date")
    
    start_time = df.index.min()
    end_time = df.index.max()
    print(f"原始时间范围: {start_time} -> {end_time}")
    print(f"原始有效行数: {len(df)}")
    
    # 1. 强制重采样到绝对等距的 1分钟 连续时间轴！
    print("\n步骤1: 构建绝对连续的 1 分钟时间轴...")
    # 这将自动插入缺失的时间点，并用 NaN 填充其数据值
    df_continuous = df.resample('1min').mean()
    print(f"连续轴行数: {len(df_continuous)} (相差 {len(df_continuous) - len(df)} 个缺失时间点被暴露出)")

    # 2. 线性插值
    print("\n步骤2: 对暴露出的 NaN 空白区间进行线性插值...")
    # limit=120 表示最大一次连续插值容忍度为 120 分钟 (2小时)，防止断层好几天的也被拉成直线
    df_continuous = df_continuous.interpolate(method='linear', limit=120, limit_direction='both')
    
    # 打印残留 NaN (如果有超过 2 小时的断层的话)
    rem_nans = df_continuous.isna().sum()
    if rem_nans.sum() > 0:
        print("注意: 有些大断层(>2小时)未被插值填充，保留了 NaN：\n", rem_nans[rem_nans > 0])
    
    # 3. 再把所有的无效断层(超过2小时无法插值的)丢弃，但在模型输入时我们会有更健壮的分段策略
    # 对于本层，我们选择保存所有数据，让 NaN 保留，使得模型只切不断层的时间窗
    df_continuous = df_continuous.reset_index()
    
    # 4. 重新计算干净的时间特征
    print("\n步骤3: 重新生成严密的时间特征...")
    df_final = add_time_features(df_continuous)
    
    # 保存结果
    df_final.to_excel(OUTPUT_FILE, index=False)
    print(f"\n生成完毕! 已保存至: {OUTPUT_FILE}")
    print(f"新数据最终行数: {len(df_final)}")

if __name__ == "__main__":
    main()
