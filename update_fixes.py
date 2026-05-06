import os
import glob
import re

ROOT = r"e:\VScode Projects\codes\wenxianzongshu"

def dict_to_replacements(content, r_dict):
    for k, v in r_dict.items():
        content = content.replace(k, v)
    return content

def fix_run_models_1():
    src = os.path.join(ROOT, "5", "run_models.py")
    dst = os.path.join(ROOT, "1", "run_models.py")
    if not os.path.exists(src):
        return
    with open(src, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Structural replacements based on 5 vs 1
    content = content.replace('REMOTE_DIR = "/home/ubuntu/wenxianzongshu/scale_5"', 'REMOTE_DIR = "/home/ubuntu/wenxianzongshu/scale_1"')
    
    # The config replace
    old_cfg = '{"name": "data_5", "file": "data_5_perfect_T.xlsx", "out": "result", "window": 144, "batch": 16, "epochs": 40, "kernel_size": 3}'
    new_cfg = '{"name": "data_1", "file": "data_1_T.xlsx", "out": "result", "window": 720, "batch": 16, "epochs": 40, "kernel_size": 3}'
    content = content.replace(old_cfg, new_cfg)
    
    content = content.replace('run_5.log', 'run_1.log')
    
    with open(dst, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Created {dst}")

def fix_model_utils():
    # 5 files
    targets = [
        os.path.join(ROOT, "1", "model_utils.py"),
        os.path.join(ROOT, "5", "model_utils.py"),
        os.path.join(ROOT, "10", "model", "model_utils.py"),
        os.path.join(ROOT, "30", "model", "model_utils.py"),
        os.path.join(ROOT, "60", "model", "model_utils.py"),
    ]
    
    sigma_code = """
    if interpolate_nans:
        # Applying 3-sigma robust filtration uniformly
        for col in ["Tout", "Tin", "RH", "Ts", "Tr", "Load"]:
            if col in df.columns:
                col_mean = df[col].mean()
                col_std = df[col].std()
                l_bound = col_mean - 3 * col_std
                u_bound = col_mean + 3 * col_std
                df.loc[(df[col] < l_bound) | (df[col] > u_bound), col] = np.nan
                
        for col in df.columns:"""
        
    for p in targets:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                content = f.read()
            
            # 1. Fix DEFAULT_MAX_ROWS
            content = re.sub(r"DEFAULT_MAX_ROWS\s*=\s*\d+", "DEFAULT_MAX_ROWS = None", content)

            # 2. Setup 3-sigma anomaly filtering natively inside load_base_dataframe
            if "# Applying 3-sigma robust filtration uniformly" not in content:
                content = content.replace("    if interpolate_nans:\n        for col in df.columns:", sigma_code)
                
            # 3. Add Ts and Tr in get_feature_cols if missing
            old_func = 'def get_feature_cols(data_path=None):\n    return ["Tout", "Tin", "RH"] + TIME_FEATURE_COLS'
            new_func = 'def get_feature_cols(data_path=None):\n    return ["Tout", "Tin", "RH", "Ts", "Tr"] + TIME_FEATURE_COLS'
            content = content.replace(old_func, new_func)

            with open(p, "w", encoding="utf-8") as f:
                f.write(content)
            print(f"Patched {p}")


if __name__ == '__main__':
    fix_run_models_1()
    fix_model_utils()
    print("All tasks completed.")
