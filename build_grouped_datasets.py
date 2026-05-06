import pandas as pd
import numpy as np
from pathlib import Path
import sys

# 把 add_time_features 函数直接写在这里，防路径依赖
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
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
    input_file = Path("train_data/data_1_with_time_features.xlsx")
    if not input_file.exists():
        print(f"Error: 找不到 1 分钟文件 {input_file}")
        return

    print(f"加载原始 1 分钟数据: {input_file}")
    df = pd.read_excel(input_file).iloc[:, :5].copy()
    df.columns = ["Date", "Tout", "Tin", "RH", "Load"]
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    # 我们按你的要求，仅取前面完整包括的特征，不再线性插值跨越 0 或 NaN，
    # 每 N 行为一组，算平均，并取第一行的时间戳
    intervals = [5, 10, 30, 60]
    out_dir = Path("train_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    for interval in intervals:
        print(f"\n正在按严格 {interval} 行分组生成 {interval} 分钟数据...")
        
        chunk_df = df.copy()
        chunk_df['group_id'] = chunk_df.index // interval
        
        agg_df = chunk_df.groupby('group_id').agg({
            'Date': 'first',  # 时间点取该组第一行的时间
            'Tout': 'mean',   # 组内取聚合平均（自动跳过空值）
            'Tin': 'mean',
            'RH': 'mean',
            'Load': 'mean'
        }).reset_index(drop=True)
        
        # 添加时间特征
        agg_df = add_time_features(agg_df)
        
        out_file = out_dir / f"data_{interval}_with_time_features.xlsx"
        agg_df.to_excel(out_file, index=False)
        print(f" -> 保存成功: {out_file.name} | 总共生成 {len(agg_df)} 行")

if __name__ == "__main__":
    main()
