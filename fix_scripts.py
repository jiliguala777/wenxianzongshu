import os
import glob
import re

def fix_tree_models():
    for i in range(4, 8):
        for suffix in ["", "_remote"]:
            base = f"0{i}_"
            for p in glob.glob(f"e:/VScode Projects/codes/wenxianzongshu/models/{base}*.py"):
                if (suffix == "_remote" and "_remote.py" in p) or (suffix == "" and "_remote.py" not in p):
                    with open(p, "r", encoding="utf-8") as f:
                        content = f.read()

                    # Fix the botch
                    # Original call might be broken into lines due to our botch
                    bad_pattern = re.compile(r"X, y = build_lag_feature_dataset\(df, FEATURE_COLS,\n    get_feature_cols, TARGET_COL, lag_steps=args\.window_size\)")
                    
                    if bad_pattern.search(content):
                        content = bad_pattern.sub("X, y = build_lag_feature_dataset(df, get_feature_cols(data_path), TARGET_COL, lag_steps=args.window_size)", content)
                    else:
                        # Maybe it wasn't replaced at all, try normal replacement
                        target_build = "X, y = build_lag_feature_dataset(df, FEATURE_COLS, TARGET_COL, lag_steps=args.window_size)"
                        if target_build in content:
                            content = content.replace(target_build, "X, y = build_lag_feature_dataset(df, get_feature_cols(data_path), TARGET_COL, lag_steps=args.window_size)")

                    with open(p, "w", encoding="utf-8") as f:
                        f.write(content)

if __name__ == "__main__":
    fix_tree_models()
    print("Fix complete!")
