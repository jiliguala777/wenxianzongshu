import pandas as pd
from pathlib import Path

TRAIN_DATA_DIR = Path('e:/VScode Projects/codes/wenxianzongshu/train_data')
INPUT_FILE = TRAIN_DATA_DIR / 'data_1_new.xlsx'

SCALES = [
    (5,  'data_5_new.xlsx'),
    (10, 'data_10_new.xlsx'),
    (30, 'data_30_new.xlsx'),
    (60, 'data_60_new.xlsx'),
]

def main():
    if not INPUT_FILE.exists():
        print(f"ERROR: 找不到连续化的基础文件 {INPUT_FILE}")
        return

    print(f"加载绝对完整的 1 分钟数据: {INPUT_FILE}")
    df = pd.read_excel(INPUT_FILE)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date")

    for minutes, output_name in SCALES:
        print(f"正在重采样 {minutes} 分钟数据...")
        
        # 因为1分钟已经是绝对连贯的，无漏跳时间，所以直接 mean() 它将完全保持绝对的等距时间戳
        df_res = df.resample(f"{minutes}min").mean()
        
        df_res = df_res.reset_index()
        
        output_path = TRAIN_DATA_DIR / output_name
        df_res.to_excel(output_path, index=False)
        print(f" -> 已保存: {output_name} | 行数: {len(df_res)}")

if __name__ == "__main__":
    main()
