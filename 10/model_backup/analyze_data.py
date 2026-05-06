import pandas as pd
import numpy as np

df = pd.read_excel(r'e:\VScode Projects\codes\wenxianzongshu\test_data\data_10_with_time_features.xlsx')
load = df.iloc[:, 4]

print("=== Load Distribution ===")
bins = [0, 0.1, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15]
counts, _ = np.histogram(load, bins=bins)
total = len(load)
for i in range(len(bins)-1):
    pct = counts[i] / total * 100
    bar = '#' * int(pct)
    print(f'  [{bins[i]:5.1f}, {bins[i+1]:5.1f}): {counts[i]:5d} ({pct:5.1f}%) {bar}')

print("\n=== Consecutive Change Analysis ===")
diff = load.diff().dropna()
print(f'  Diff mean={diff.mean():.4f}, std={diff.std():.4f}')
print(f'  Diff min={diff.min():.4f}, max={diff.max():.4f}')
print(f'  |Diff|>2 ratio: {(diff.abs()>2).mean()*100:.1f}%')
print(f'  |Diff|>5 ratio: {(diff.abs()>5).mean()*100:.1f}%')

print("\n=== Autocorrelation ===")
s = pd.Series(load.values)
print(f'  lag-1 autocorr:   {s.autocorr(lag=1):.4f}')
print(f'  lag-6 autocorr:   {s.autocorr(lag=6):.4f}')
print(f'  lag-12 autocorr:  {s.autocorr(lag=12):.4f}')
print(f'  lag-144 autocorr: {s.autocorr(lag=144):.4f}')

print("\n=== Zero/Near-zero Runs ===")
is_low = (load < 0.1).values
run_lengths = []
current_run = 0
for v in is_low:
    if v:
        current_run += 1
    else:
        if current_run > 0:
            run_lengths.append(current_run)
        current_run = 0
if current_run > 0:
    run_lengths.append(current_run)
if run_lengths:
    print(f'  Num of near-zero runs: {len(run_lengths)}')
    print(f'  Mean run length: {np.mean(run_lengths):.1f}')
    print(f'  Max run length: {max(run_lengths)}')
    print(f'  Total near-zero points: {sum(run_lengths)} / {len(load)} = {sum(run_lengths)/len(load)*100:.1f}%')

print("\n=== Pattern Check: alternating spikes ===")
# Check if data shows a pattern of high->low->high alternation
sign_changes = 0
prev_high = load.iloc[0] > load.median()
for i in range(1, min(200, len(load))):
    cur_high = load.iloc[i] > load.median()
    if cur_high != prev_high:
        sign_changes += 1
    prev_high = cur_high
print(f'  Sign changes in first 200 points: {sign_changes} / 199 = {sign_changes/199*100:.1f}%')

print("\n=== First 50 Load values ===")
for i in range(50):
    print(f'  [{i:3d}] Load={load.iloc[i]:.4f}')
