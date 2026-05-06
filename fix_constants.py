import os
import re

SCALES = [1, 5, 10, 30, 60]

for scale in SCALES:
    file_path = os.path.join(str(scale), "model", "model_utils.py")
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        content = re.sub(r'DEFAULT_DATA_FILE\s*=\s*".*?"', f'DEFAULT_DATA_FILE = "data_{scale}_T.xlsx"', content)
        content = re.sub(r'DEFAULT_MAX_ROWS\s*=\s*\d+', r'DEFAULT_MAX_ROWS = None', content)
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(content)
