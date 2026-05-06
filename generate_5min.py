import pandas as pd
from pathlib import Path
import numpy as np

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
    input_file = Path('e:/VScode Projects/codes/wenxianzongshu/train_data/data_1_with_time_features.xlsx')
    if not input_file.exists():
        print(f"File not found: {input_file}")
        return

    print(f"Loading {input_file}...")
    df = pd.read_excel(input_file)
    print("Found columns:", df.columns.tolist())

    rename_dict = {}
    for c in df.columns:
        if c.lower() == 'date' or c == '日期': rename_dict[c] = 'Date'
        elif c.lower() == 'tout': rename_dict[c] = 'Tout'
        elif c.lower() == 'tin': rename_dict[c] = 'Tin'
        elif c.lower() == 'rh': rename_dict[c] = 'RH'
        elif c.lower() == 'load': rename_dict[c] = 'Load'
        elif c.lower() == 'ts': rename_dict[c] = 'Ts'
        elif c.lower() == 'tr': rename_dict[c] = 'Tr'
    
    df = df.rename(columns=rename_dict)
    cols_to_keep = ["Date", "Tout", "Tin", "RH", "Load", "Ts", "Tr"]

    df = df[cols_to_keep].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"])
    df = df.set_index("Date")

    print(f"Resampling to 5 minutes...")
    # Resample without dropping NA. We do not use dropna(how='all') 
    # so we don't break consecutive sliding windows!!
    df_res = df.resample("5min").mean()
    df_res = df_res.reset_index()
    
    # Add time features
    df_res = add_time_features(df_res)
    
    output_path = Path('e:/VScode Projects/codes/wenxianzongshu/train_data/data_5_perfect_T.xlsx')
    df_res.to_excel(output_path, index=False)
    print(f" -> Saved {output_path} (Rows: {len(df_res)})")

if __name__ == "__main__":
    main()
