import os
import sys
import pandas as pd
from model_utils import load_base_dataframe, split_train_test_time_series, build_lag_feature_dataset

df, _ = load_base_dataframe('data_30.xlsx', max_rows=None)
print("Data_30 length:", len(df))
print(df.head())
print(df.tail())

X, y = build_lag_feature_dataset(df, ["Tout", "Tin", "RH"], "Load", lag_steps=24)
X_train, X_test, y_train, y_test = split_train_test_time_series(X, y.values, train_ratio=0.8)

print(f"y_train - Mean: {y_train.mean():.2f}, Min: {y_train.min():.2f}, Max: {y_train.max():.2f}, Zeros: {(y_train == 0).sum()}/{len(y_train)}")
print(f"y_test  - Mean: {y_test.mean():.2f},  Min: {y_test.min():.2f},  Max: {y_test.max():.2f},  Zeros: {(y_test == 0).sum()}/{len(y_test)}")
