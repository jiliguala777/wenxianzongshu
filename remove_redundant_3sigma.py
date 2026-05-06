"""
批量移除深度学习模型脚本中冗余的第二层 3-sigma 过滤代码。
3-sigma 已统一在 model_utils.py 的 load_base_dataframe() 中处理，
模型脚本中的 is_high_freq 条件式 3-sigma 是多余的。
"""
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 所有需要处理的文件夹和文件
SCALE_DIRS = [
    os.path.join(BASE_DIR, "1", "model"),
    os.path.join(BASE_DIR, "5", "model"),
    os.path.join(BASE_DIR, "10", "model"),
    os.path.join(BASE_DIR, "30", "model"),
    os.path.join(BASE_DIR, "60", "model"),
    os.path.join(BASE_DIR, "models"),  # 旧的 models 目录也清理掉
]

DL_SCRIPTS = [
    "01_CNN+LSTM.py",
    "01_CNN+LSTM_remote.py",
    "02_CNN+GRU.py",
    "02_CNN+GRU_remote.py",
    "03_LSTM+GRU.py",
    "03_LSTM+GRU_remote.py",
]

# 匹配两种模式:
# 模式1 (01/02): process_cols + is_high_freq + for loop + 3行处理 (含 bfill/ffill)
# 模式2 (03): 带中文注释 + process_cols + is_high_freq + for loop + 2行处理 (无 bfill)

# 通用正则: 匹配从 process_cols 开始到 is_high_freq 块结束的所有代码
PATTERN = re.compile(
    r'\n'
    r'([ \t]*)'                              # 缩进
    r'(?:# .*\n\1)?'                         # 可选的注释行
    r'process_cols = feature_cols \+ \[TARGET_COL\]\n'
    r'\1is_high_freq = resolved_path and \("data_1_" in str\(resolved_path\) or "data_5_" in str\(resolved_path\)\)\n'
    r'\1if is_high_freq:\n'
    r'(?:\1[ \t]+.*\n)*?'                    # if 块内的所有缩进行
    r'(?=\n|\1[^ \t\n]|\1\n)',               # 直到下一个同级缩进行或空行
    re.MULTILINE
)

total_modified = 0
total_checked = 0

for scale_dir in SCALE_DIRS:
    if not os.path.isdir(scale_dir):
        continue
    for script in DL_SCRIPTS:
        filepath = os.path.join(scale_dir, script)
        if not os.path.isfile(filepath):
            continue
        
        total_checked += 1
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if 'is_high_freq' not in content:
            print(f"  SKIP (no is_high_freq): {filepath}")
            continue
        
        # 按行处理，更精准
        lines = content.split('\n')
        new_lines = []
        i = 0
        removed = False
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            
            # 检测 "process_cols = feature_cols + [TARGET_COL]" 行
            if stripped == 'process_cols = feature_cols + [TARGET_COL]':
                # 检查后面是否是 is_high_freq 模式
                j = i + 1
                if j < len(lines) and 'is_high_freq' in lines[j]:
                    # 找 if is_high_freq: 行
                    k = j + 1
                    if k < len(lines) and lines[k].strip() == 'if is_high_freq:':
                        # 确定 if 块的缩进级别
                        indent = len(lines[k]) - len(lines[k].lstrip())
                        # 跳过 if 块内的所有行
                        m = k + 1
                        while m < len(lines):
                            if lines[m].strip() == '':
                                m += 1
                                continue
                            current_indent = len(lines[m]) - len(lines[m].lstrip())
                            if current_indent <= indent:
                                break
                            m += 1
                        
                        # 可能前面有注释行 "# 应用 3-sigma..."
                        if i > 0 and lines[i-1].strip().startswith('#') and ('3-sigma' in lines[i-1] or '异常值' in lines[i-1]):
                            # 移除上一行的注释
                            new_lines.pop()
                        
                        print(f"  REMOVED lines {i+1}-{m} in: {os.path.relpath(filepath, BASE_DIR)}")
                        i = m
                        removed = True
                        continue
            
            new_lines.append(line)
            i += 1
        
        if removed:
            # 清理多余的连续空行
            cleaned = []
            prev_empty = False
            for line in new_lines:
                is_empty = line.strip() == ''
                if is_empty and prev_empty:
                    continue
                cleaned.append(line)
                prev_empty = is_empty
            
            new_content = '\n'.join(cleaned)
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(new_content)
            total_modified += 1
            print(f"  SAVED: {os.path.relpath(filepath, BASE_DIR)}")
        else:
            print(f"  WARN (pattern not matched): {os.path.relpath(filepath, BASE_DIR)}")

print(f"\nDone! Checked {total_checked} files, modified {total_modified} files.")
