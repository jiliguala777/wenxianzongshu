import pandas as pd
import time
with open("debug.log", "w") as f:
    f.write("Starting...\n")
try:
    data_path = r"..\train_data\data_10_with_time_features.xlsx"
    t0 = time.time()
    df = pd.read_excel(data_path)
    t1 = time.time()
    with open("debug.log", "a") as f:
        f.write(f"Loaded excel in {t1-t0:.2f}s\n")
        f.write(f"Shape: {df.shape}\n")
        f.write(f"Head:\n{df.head()}\n")
except Exception as e:
    with open("debug.log", "a") as f:
        f.write(f"Error: {e}\n")
