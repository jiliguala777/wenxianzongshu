import os
import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path('e:/VScode Projects/codes/wenxianzongshu')

# ==========================================
# 1. 还原 5 个文件夹的 model_utils.py
# ==========================================
print("=== 1. 还原 model_utils.py ===")
SCALE_DIRS = ['1', '5', '10', '30', '60']

for scale in SCALE_DIRS:
    utils_path = BASE_DIR / scale / "model" / "model_utils.py"
    if not utils_path.exists():
        continue
    
    with open(utils_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. 还原 SENSOR_FEATURE_COLS
    content = re.sub(
        r'SENSOR_FEATURE_COLS = \["Tout", "Tin", "RH", "Ts", "Tr"\]',
        r'SENSOR_FEATURE_COLS = ["Tout", "Tin", "RH"]',
        content
    )
    
    # 2. 还原 get_feature_cols
    content = re.sub(
        r'return \["Tout", "Tin", "RH", "Ts", "Tr"\] \+ TIME_FEATURE_COLS',
        r'return ["Tout", "Tin", "RH"] + TIME_FEATURE_COLS',
        content
    )
    
    # 3. 还原 build_lag_feature_dataset (去掉 LAG_ONLY_COLS 相关修改)
    lag_dataset_original = """def build_lag_feature_dataset(df, feature_cols, target_col, lag_steps=60):
    base = df[feature_cols + [target_col]].copy()

    current_feature_cols = feature_cols
    sensor_cols_to_lag = [c for c in feature_cols if c not in TIME_FEATURE_COLS]"""

    # 匹配当前带文档字符串和复杂逻辑的版本
    lag_dataset_modified_pattern = re.compile(
        r'def build_lag_feature_dataset\(df, feature_cols, target_col, lag_steps=60\):.*?'
        r'sensor_cols_to_lag = \[c for c in feature_cols if c not in TIME_FEATURE_COLS\]',
        re.DOTALL
    )
    
    content = lag_dataset_modified_pattern.sub(lag_dataset_original, content)

    with open(utils_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"已还原: {utils_path.relative_to(BASE_DIR)}")


# ==========================================
# 2. 还原修改 generate_all_scales.py 并生成数据
# ==========================================
print("\n=== 2. 重新聚合数据，剔除 Ts 和 Tr ===")
generate_script = BASE_DIR / "generate_all_scales.py"

with open(generate_script, 'r', encoding='utf-8') as f:
    gen_content = f.read()

# 强制在保存前 Drop 掉 'Ts' 和 'Tr'
drop_code = """
        # 还原: 剔除供回水温度
        cols_to_drop = [c for c in ["Ts", "Tr"] if c in df_res.columns]
        if cols_to_drop:
            df_res = df_res.drop(columns=cols_to_drop)
            
        # 保存
        output_path = TRAIN_DATA_DIR / output_name
"""
gen_content = gen_content.replace(
    "# 保存\n        output_path = TRAIN_DATA_DIR / output_name",
    drop_code
)

with open(generate_script, 'w', encoding='utf-8') as f:
    f.write(gen_content)

print("生成脚本已更新，正在重新生成不带 Ts/Tr 的数据文件...")
