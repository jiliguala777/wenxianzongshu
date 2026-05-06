import pandas as pd
data_path = r"..\train_data\data_10_with_time_features.xlsx"
df = pd.read_excel(data_path)
print("Data shape:", df.shape)
print("\nIsNA:\n", df.isna().sum())
print("\nDescribe:\n", df.describe())
print("\nHead:\n", df.head())
