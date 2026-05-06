import os
import shutil

def organize():
    base_dir = r"e:\VScode Projects\codes\wenxianzongshu"
    
    dirs_to_create = ["data", "data_processing", "models", "diagnostics", "archive_scripts"]
    for d in dirs_to_create:
        os.makedirs(os.path.join(base_dir, d), exist_ok=True)
        
    def move(filename, target_dir):
        src = os.path.join(base_dir, filename)
        if os.path.exists(src):
            dst = os.path.join(base_dir, target_dir, filename)
            shutil.move(src, dst)
            
    # Data files
    data_files = ["data_1.xlsx", "data_5.xlsx", "data_10.xlsx", "data_30.xlsx", "data_60.xlsx", 
                  "minute_humidity.xlsx", "shidu.xlsx", "源数据_yuanshi.xlsx"]
    for f in data_files:
        move(f, "data")
        
    # Data processing
    dp_files = ["data_handle.py", "generate_data.py", "generate_data_30_60.py", "shidu.py"]
    for f in dp_files:
        move(f, "data_processing")
        
    # Models
    model_files = ["01_CNN+LSTM.py", "01_CNN+LSTM_remote.py", 
                   "02_CNN+GRU.py", "02_CNN+GRU_remote.py",
                   "03_LSTM+GRU.py", "03_LSTM+GRU_remote.py",
                   "04_CatBoost.py", "04_CatBoost_remote.py",
                   "05_LightGBM.py", "05_LightGBM_remote.py",
                   "06_GBDT.py", "06_GBDT_remote.py",
                   "07_XGBoost.py", "07_XGBoost_remote.py",
                   "model_utils.py"]
    for f in model_files:
        move(f, "models")
        
    # Diagnostics
    diag_files = ["check_distribution.py", "corr_check.py", "dist_check.py", "test_catboost.py"]
    for f in diag_files:
        move(f, "diagnostics")
        
    # Archive Scripts
    archive_files = ["batch_run_data60.py", "upload_and_run.py", "check_and_download.py", 
                     "patch_scripts.py", "fix_and_restart.py", "restart_models.py", 
                     "tmp_fetch_papers.py", "kill_remote.py"]
    for f in archive_files:
        move(f, "archive_scripts")
        
    # Delete logs
    log_files = ["batch_all.log", "batch_all_new.log", "batch_60.log"]
    for f in log_files:
        path = os.path.join(base_dir, f)
        if os.path.exists(path):
            os.remove(path)
            
    print("Organization completed!")

if __name__ == '__main__':
    organize()
