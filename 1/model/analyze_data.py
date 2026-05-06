import pandas as pd
import numpy as np

path = r'e:\VScode Projects\codes\wenxianzongshu\test_data\data_1_with_time_features.xlsx'
df = pd.read_excel(path)
load = df.iloc[:, 4]
s = pd.Series(load.values)

print(f"=== 1min Data Analysis ===")
print(f"  Rows: {len(df)}")
print(f"  Load: mean={load.mean():.4f}, std={load.std():.4f}, CV={load.std()/load.mean()*100:.1f}%")
print(f"  Near-zero (<0.1) ratio: {(load.abs() < 0.1).mean()*100:.1f}%")
print(f"  lag-1 autocorr: {s.autocorr(lag=1):.4f}")
print(f"  lag-5 autocorr: {s.autocorr(lag=5):.4f}")
print(f"  lag-10 autocorr: {s.autocorr(lag=10):.4f}")
print(f"  lag-30 autocorr: {s.autocorr(lag=30):.4f}")
print(f"  lag-60 autocorr: {s.autocorr(lag=60):.4f}")
print(f"  |Diff|>2 ratio: {(load.diff().dropna().abs()>2).mean()*100:.1f}%")
print(f"  |Diff|>5 ratio: {(load.diff().dropna().abs()>5).mean()*100:.1f}%")
print()
print("First 30 Load values:")
for i in range(30):
    print(f"  [{i:3d}] Load={load.iloc[i]:.4f}")
print()

bins = [0, 0.1, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15]
counts, _ = np.histogram(load, bins=bins)
total = len(load)
print("Load Distribution:")
for i in range(len(bins)-1):
    pct = counts[i] / total * 100
    bar = '#' * int(pct)
    print(f'  [{bins[i]:5.1f}, {bins[i+1]:5.1f}): {counts[i]:5d} ({pct:5.1f}%) {bar}')
