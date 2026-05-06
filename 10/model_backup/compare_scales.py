import pandas as pd
import numpy as np

for scale, fname in [("30", "data_30_with_time_features.xlsx"), ("60", "data_60_with_time_features.xlsx")]:
    path = rf'e:\VScode Projects\codes\wenxianzongshu\test_data\{fname}'
    try:
        df = pd.read_excel(path)
        load = df.iloc[:, 4]
        s = pd.Series(load.values)
        diff = load.diff().dropna()
        print(f"=== Scale {scale}min ===")
        print(f"  Rows: {len(df)}")
        print(f"  Load: mean={load.mean():.4f}, std={load.std():.4f}, CV={load.std()/load.mean()*100:.1f}%")
        print(f"  Near-zero (<0.1) ratio: {(load.abs() < 0.1).mean()*100:.1f}%")
        print(f"  lag-1 autocorr: {s.autocorr(lag=1):.4f}")
        print(f"  |Diff|>2 ratio: {(diff.abs()>2).mean()*100:.1f}%")
        print(f"  First 20 values: {load.head(20).tolist()}")
        print()
    except Exception as e:
        print(f"  Error: {e}")
