import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "Date" not in result.columns:
        # try to rename
        for c in result.columns:
            if c.lower() in ['date', 'time', 't']:
                result.rename(columns={c: "Date"}, inplace=True)
                break
    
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
    input_file = Path("train_data/data_1_with_time_features.xlsx")
    out_dir = Path("train_data")
    
    print(f"Loading 1-min raw data: {input_file}")
    df = pd.read_excel(input_file).iloc[:, :5].copy()
    df.columns = ["Date", "Tout", "Tin", "RH", "Load"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").drop_duplicates(subset=["Date"]).set_index("Date")

    agg_map = {
        "Tout": "mean",
        "Tin": "mean",
        "RH": "mean",
        "Load": "mean",
    }

    intervals = [5, 10, 30, 60]

    for mins in intervals:
        file_name = f"data_{mins}_with_time_features.xlsx"
        
        # 第一步：老方法 resample 聚合并暴力移除所有空行 (对应老版本 build_time_feature_datasets 的做法)
        print(f"\n--- 处理 {mins} 分钟数据 ---")
        df_res = df.resample(f"{mins}min").agg(agg_map)
        df_res = df_res.dropna(how="all")  # 产生时间跳跃
        
        # 还原回普通的列
        df_res = df_res.reset_index()
        
        # 第二步：老方法 check_and_fill 强行重新撑开时间轴并无死角双向插值
        start_time = df_res["Date"].min()
        end_time = df_res["Date"].max()
        full_time_range = pd.date_range(start=start_time, end=end_time, freq=f'{mins}min')
        
        # 强行撑满完整时间轴
        df_res.set_index("Date", inplace=True)
        df_res = df_res.reindex(full_time_range)
        df_res.index.name = "Date"
        df_res.reset_index(inplace=True)
        
        # 核心魔法：无下限双向线性插值（画长段平滑直线）
        df_res = df_res.interpolate(method='linear', limit_direction='both')
        
        # 重新生成完美、严丝合缝的时间特征参数（取代以前残缺的插值特征）
        df_res = add_time_features(df_res)
        
        # 保存
        output_path = out_dir / file_name
        df_res.to_excel(output_path, index=False)
        print(f" -> 成功生成并双步魔法对齐: {file_name} (行数: {len(df_res)})")

if __name__ == "__main__":
    main()
