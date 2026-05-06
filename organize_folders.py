import os
import shutil
import glob
import re

SCALES = [1, 5, 10, 30, 60]

CONFIGS = {
    1: {"name": "data_1", "file": "data_1_T.xlsx", "out": "result1_02", "window": 1440, "batch": 128, "epochs": 40, "kernel_size": 3},
    5: {"name": "data_5", "file": "data_5_T.xlsx", "out": "result5_02", "window": 288, "batch": 128, "epochs": 40, "kernel_size": 3},
    10: {"name": "data_10", "file": "data_10_T.xlsx", "out": "result10_02", "window": 144, "batch": 64, "epochs": 40, "kernel_size": 3},
    30: {"name": "data_30", "file": "data_30_T.xlsx", "out": "result30_02", "window": 48, "batch": 32, "epochs": 40, "kernel_size": 3},
    60: {"name": "data_60", "file": "data_60_T.xlsx", "out": "result60_02", "window": 24, "batch": 16, "epochs": 40, "kernel_size": 3},
}

for scale in SCALES:
    folder = str(scale)
    os.makedirs(folder, exist_ok=True)
    
    # 1. model_utils.py
    with open("models/model_utils.py", "r", encoding="utf-8") as f:
        mu = f.read()
    
    if scale in [1, 5]:
        sensor_cols = '["Tout", "Tin", "RH", "Ts", "Tr"]'
    else:
        sensor_cols = '["Tout", "Tin", "RH"]'
        
    mu = re.sub(r'def get_feature_cols\(.*?\):.*?return.*?\+ TIME_FEATURE_COLS\n', 
                f'def get_feature_cols(data_path=None):\n    return {sensor_cols} + TIME_FEATURE_COLS\n', 
                mu, flags=re.DOTALL)
                
    mu = mu.replace('interpolate_nans=False', 'interpolate_nans=True')
    
    with open(os.path.join(folder, "model_utils.py"), "w", encoding="utf-8") as f:
        f.write(mu)

    # 2. Models
    for mf in glob.glob("models/0*.py"):
        base_name = os.path.basename(mf)
        dest = os.path.join(folder, base_name)
        
        with open(mf, "r", encoding="utf-8") as f:
            content = f.read()
            
        if "01" in base_name or "02" in base_name or "03" in base_name:
            block_to_remove = """    path_str = str(data_path) if data_path else ""
    is_1_or_5_min = "data_1_" in path_str or "data_5_" in path_str

    if is_1_or_5_min:
        mean = df[TARGET_COL].mean()
        std = df[TARGET_COL].std()
        df[TARGET_COL] = np.where(np.abs(df[TARGET_COL] - mean) > 3 * std, np.nan, df[TARGET_COL])
        df[TARGET_COL] = df[TARGET_COL].interpolate(method='linear')
        df = df.dropna().copy()"""

            block_to_replace_1_5 = """    # Fixed 3-sigma anomaly rejection
    mean = df[TARGET_COL].mean()
    std = df[TARGET_COL].std()
    df[TARGET_COL] = np.where(np.abs(df[TARGET_COL] - mean) > 3 * std, np.nan, df[TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].interpolate(method='linear')
    df = df.dropna().copy()"""
            
            if scale in [1, 5]:
                content = content.replace(block_to_remove, block_to_replace_1_5)
            else:
                content = content.replace(block_to_remove, "")
                
        with open(dest, "w", encoding="utf-8") as f:
            f.write(content)

    # 3. run_models.py
    with open("batch_run_all.py", "r", encoding="utf-8") as f:
        batch_text = f.read()
        
    cfg = CONFIGS[scale]
    new_configs = 'CONFIGS = [\n    ' + str(cfg) + ',\n]'
    batch_text = re.sub(r'CONFIGS\s*=\s*\[.*?\]', new_configs, batch_text, flags=re.DOTALL)
    
    batch_text = batch_text.replace('"models/', '"')
    
    with open(os.path.join(folder, "run_models.py"), "w", encoding="utf-8") as f:
        f.write(batch_text)

print("Folders created successfully.")
