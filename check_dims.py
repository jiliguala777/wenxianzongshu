import sys; sys.stdout.reconfigure(encoding='utf-8')
import pandas as pd
scales = [1,5,10,30,60]
for s in scales:
    df = pd.read_excel(f"test_data/data_{s}_with_time_features.xlsx")
    print(f"{s}min: {len(df)} rows, columns: {list(df.columns[:7])}")
