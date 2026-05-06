import pandas as pd
from pathlib import Path
import glob

def main():
    train_dir = Path("train_data")
    norm_files = glob.glob(str(train_dir / "*_with_time_features_normalized.xlsx"))
    
    if not norm_files:
        print("未找到任何 normalized 文件！")
        return
        
    for norm_file in norm_files:
        print(f"正在还原: {norm_file}")
        df = pd.read_excel(norm_file)
        if "Load" in df.columns:
            df["Load"] = df["Load"] * 110.0
            
            orig_name = Path(norm_file).name.replace("_normalized", "")
            out_file = train_dir / orig_name
            df.to_excel(out_file, index=False)
            print(f" -> 成功生成绝版恢复数据: {orig_name} (包含 {len(df)} 行)")
        else:
            print(f" -> 警告: {norm_file} 中没有 Load 列，跳过")

if __name__ == "__main__":
    main()
