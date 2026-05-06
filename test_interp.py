import pandas as pd
import numpy as np

df = pd.read_excel("data_10_with_time_features.xlsx")
df = df.iloc[:, :5].copy()
df.columns = ["Date", "Tout", "Tin", "RH", "Load"]
for col in df.columns:
    if col != "Date":
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].interpolate(method='linear', limit_direction='both')
        
print("NaNs after interpolation:", df.isna().sum())
print("Zero load count:", (df['Load'] == 0).sum())
print("Mean Load:", df['Load'].mean())
print("Head 5:\n", df.head())
