import os
import glob

def patch_model_utils():
    filepath = "e:/VScode Projects/codes/wenxianzongshu/models/model_utils.py"
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    
    # 1. Add get_feature_cols
    add_block = """
def get_feature_cols(data_path):
    path_str = str(data_path) if data_path else ""
    if "data_1_" in path_str or "data_5_" in path_str:
        sensor_cols = ["Tout", "Tin", "RH", "Ts", "Tr"]
    elif "data_10_" in path_str or "data_30_" in path_str or "data_60_" in path_str:
        sensor_cols = ["Tout", "Tin", "RH"]
    else:
        sensor_cols = ["Tout", "Tin", "RH", "Ts", "Tr"]
    return sensor_cols + TIME_FEATURE_COLS
"""
    if "def get_feature_cols" not in content:
        content = content.replace("DEFAULT_MAX_ROWS = 10000", "DEFAULT_MAX_ROWS = 10000\n" + add_block)
        
    # 2. Modify build_lag_feature_dataset to not depend on global SENSOR_FEATURE_COLS
    target_lag = """    current_feature_cols = feature_cols
    sensor_lag_cols = {
        f"{col}_lag_{lag}": base[col].shift(lag)
        for col in SENSOR_FEATURE_COLS
        for lag in range(1, lag_steps + 1)
    }"""
    
    replacement_lag = """    current_feature_cols = feature_cols
    sensor_cols_to_lag = [c for c in feature_cols if c not in TIME_FEATURE_COLS]
    sensor_lag_cols = {
        f"{col}_lag_{lag}": base[col].shift(lag)
        for col in sensor_cols_to_lag
        for lag in range(1, lag_steps + 1)
        if col in base.columns
    }"""
    content = content.replace(target_lag, replacement_lag)
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)


def patch_dl_models():
    for i in range(1, 4):
        for suffix in ["", "_remote"]:
            base = f"0{i}_"
            filepath = None
            for p in glob.glob(f"e:/VScode Projects/codes/wenxianzongshu/models/{base}*.py"):
                if (suffix == "_remote" and "_remote.py" in p) or (suffix == "" and "_remote.py" not in p):
                    filepath = p
                    break
            
            if filepath and os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Import get_feature_cols
                if "get_feature_cols" not in content:
                    content = content.replace("split_train_test_time_series,", "split_train_test_time_series,\n    get_feature_cols,")
                
                # Use get_feature_cols
                target_col_selection = "feature_cols = SEQUENCE_FEATURE_COLS"
                if target_col_selection in content:
                    content = content.replace(target_col_selection, "feature_cols = get_feature_cols(resolved_path)")
                    
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)

def patch_tree_models():
    for i in range(4, 8):
        for suffix in ["", "_remote"]:
            base = f"0{i}_"
            filepath = None
            for p in glob.glob(f"e:/VScode Projects/codes/wenxianzongshu/models/{base}*.py"):
                if (suffix == "_remote" and "_remote.py" in p) or (suffix == "" and "_remote.py" not in p):
                    filepath = p
                    break
            
            if filepath and os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                
                # Import get_feature_cols
                if "get_feature_cols" not in content:
                    content = content.replace("FEATURE_COLS,", "FEATURE_COLS,\n    get_feature_cols,")
                
                # Use it
                target_build = "X, y = build_lag_feature_dataset(df, FEATURE_COLS, TARGET_COL,"
                if target_build in content:
                    content = content.replace(target_build, "X, y = build_lag_feature_dataset(df, get_feature_cols(data_path), TARGET_COL,")
                
                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)

if __name__ == "__main__":
    patch_model_utils()
    patch_dl_models()
    patch_tree_models()
    print("Patching complete!")
