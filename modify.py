import re 
open(r'e:\VScode Projects\codes\wenxianzongshu\30\run_models.py', 'w', encoding='utf-8').write(open(r'e:\VScode Projects\codes\wenxianzongshu\60\model\run_models.py', 'r', encoding='utf-8').read().replace('scale_60', 'scale_30').replace('data_60', 'data_30').replace('run_60.log', 'run_30.log').replace('\"window\": 12', '\"window\": 24')) 
d = open(r'e:\VScode Projects\codes\wenxianzongshu\30\model_utils.py', 'r', encoding='utf-8').read() 
d = re.sub(r'DEFAULT_DATA_FILE *=.*', 'DEFAULT_DATA_FILE = \"data_30_with_time_features.xlsx\"', d) 
d = re.sub(r'DEFAULT_MAX_ROWS *=.*', 'DEFAULT_MAX_ROWS = None', d) 
open(r'e:\VScode Projects\codes\wenxianzongshu\30\model_utils.py', 'w', encoding='utf-8').write(d) 
