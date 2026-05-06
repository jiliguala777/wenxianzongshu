import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor
from sklearn.metrics import r2_score
from model_utils import load_base_dataframe, build_lag_feature_dataset

df, _ = load_base_dataframe('data_60.xlsx', max_rows=None)
X, y = build_lag_feature_dataset(df, ["Tout", "Tin", "RH"], "Load", lag_steps=12)

# SHUFFLE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

model = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, verbose=0)
model.fit(X_train, y_train)

p_train = model.predict(X_train)
p_test = model.predict(X_test)
print("Train R2:", r2_score(y_train, p_train))
print("Test R2:", r2_score(y_test, p_test))

# NO SHUFFLE
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
model_c = CatBoostRegressor(iterations=500, learning_rate=0.05, depth=6, verbose=0)
model_c.fit(X_train_c, y_train_c)
print("No-Shuffle Train R2:", r2_score(y_train_c, model_c.predict(X_train_c)))
print("No-Shuffle Test R2:", r2_score(y_test_c, model_c.predict(X_test_c)))
