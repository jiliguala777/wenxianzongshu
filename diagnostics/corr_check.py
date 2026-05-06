import pandas as pd
from model_utils import load_base_dataframe

df, _ = load_base_dataframe('data_60.xlsx', max_rows=None)
print("Correlation of Load with Load(t-1):", df['Load'].corr(df['Load'].shift(1)))
print("Correlation of Load with Tout:", df['Load'].corr(df['Tout']))

df1, _ = load_base_dataframe('data_1.xlsx', max_rows=10000)
print("Data_1 Correlation of Load with Load(t-1):", df1['Load'].corr(df1['Load'].shift(1)))
print("Data_1 Correlation of Load with Tout:", df1['Load'].corr(df1['Tout']))
