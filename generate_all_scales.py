"""
从 data_1_with_time_features.xlsx (1分钟数据) 出发，
通过聚合平均生成 5/10/30/60 分钟尺度的数据，保留 Ts 和 Tr 列。
输出文件覆盖 train_data/ 下的 data_X_with_time_features.xlsx。
"""
import pandas as pd
from pathlib import Path
import numpy as np

TRAIN_DATA_DIR = Path('e:/VScode Projects/codes/wenxianzongshu/train_data')
INPUT_FILE = TRAIN_DATA_DIR / 'data_1_with_time_features.xlsx'

# 要生成的时间尺度 (分钟) 和输出文件名
SCALES = [
    (5,  'data_5_perfect_T.xlsx'),
    (10, 'data_10_with_time_features.xlsx'),
    (30, 'data_30_with_time_features.xlsx'),
    (60, 'data_60_with_time_features.xlsx'),
]

def add_time_features(df):
    """为 DataFrame 添加时间编码特征"""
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
        print(f"ERROR: 源数据文件不存在: {INPUT_FILE}")
        return

    print(f"正在加载 1 分钟源数据: {INPUT_FILE}")
    raw_df = pd.read_excel(INPUT_FILE)
    print(f"  原始列: {raw_df.columns.tolist()}")
    print(f"  原始行数: {len(raw_df)}")

    # 统一列名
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
    
    # 只保留核心列
    cols_to_keep = ["Date", "Tout", "Tin", "RH", "Load", "Ts", "Tr"]
    missing_cols = [c for c in cols_to_keep if c not in raw_df.columns]
    if missing_cols:
        print(f"ERROR: 源数据缺少以下列: {missing_cols}")
        return
    
    df = raw_df[cols_to_keep].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"])
    df = df.set_index("Date")
    
    print(f"  清洗后有效行数: {len(df)}")
    print(f"  时间范围: {df.index.min()} ~ {df.index.max()}")
    print()

    for minutes, output_name in SCALES:
        print(f"{'='*60}")
        print(f"  生成 {minutes} 分钟尺度数据: {output_name}")
        print(f"{'='*60}")
        
        # resample 聚合平均
        df_res = df.resample(f"{minutes}min").mean()
        df_res = df_res.reset_index()
        
        # 添加时间特征
        df_res = add_time_features(df_res)
        
        # 统计信息
        nan_counts = df_res[["Tout", "Tin", "RH", "Load", "Ts", "Tr"]].isna().sum()
        print(f"  聚合后行数: {len(df_res)}")
        print(f"  NaN 统计:")
        for col, cnt in nan_counts.items():
            if cnt > 0:
                print(f"    {col}: {cnt} ({cnt/len(df_res)*100:.1f}%)")
        
        if nan_counts.sum() == 0:
            print(f"    无 NaN ✅")
        
        
        # 还原: 剔除供回水温度
        cols_to_drop = [c for c in ["Ts", "Tr"] if c in df_res.columns]
        if cols_to_drop:
            df_res = df_res.drop(columns=cols_to_drop)
            
        # 保存
        output_path = TRAIN_DATA_DIR / output_name

        df_res.to_excel(output_path, index=False)
        print(f"  已保存: {output_path}")
        print(f"  列: {df_res.columns.tolist()}")
        print()

    print("全部生成完毕！")


if __name__ == "__main__":
    main()
