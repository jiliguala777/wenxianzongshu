import os
import sys
import paramiko
import time

HOST = "43.159.58.82"
PORT = 22
USERNAME = "ubuntu"
PASSWORD = "760430mjt.."

LOCAL_DIR = r"e:\VScode Projects\codes\wenxianzongshu"
REMOTE_DIR = "/home/ubuntu/wenxianzongshu"
CONDA_PYTHON = "/home/ubuntu/miniforge3/envs/wenxianzongshu/bin/python"

SCRIPTS = [
    "01_CNN+LSTM_remote.py",
    "02_CNN+GRU_remote.py",
    "03_LSTM+GRU_remote.py",
    "04_CatBoost_remote.py",
    "05_LightGBM_remote.py",
    "06_GBDT_remote.py",
    "07_XGBoost_remote.py"
]

DATA_FILE = "data_60.xlsx"
OUTPUT_DIR = "output_excel60"

LOCAL_OUTPUT_DIR = os.path.join(LOCAL_DIR, OUTPUT_DIR)
os.makedirs(LOCAL_OUTPUT_DIR, exist_ok=True)

def run_cmd(ssh, cmd):
    print(f"Running: {cmd}")
    stdin, stdout, stderr = ssh.exec_command(cmd)
    
    while True:
        line = stdout.readline()
        if not line:
            break
        print(line.strip())
        
    err = stderr.read().decode().strip()
    if err:
        print("STDERR:", err)
        
    exit_code = stdout.channel.recv_exit_status()
    if exit_code != 0:
        print(f"WARNING: Command failed with exit code {exit_code}")
    return exit_code

def main():
    print(f"Connecting to {HOST}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        ssh.connect(HOST, PORT, USERNAME, PASSWORD, timeout=30)
    except Exception as e:
        print(f"Connection failed: {e}")
        return
        
    ssh.get_transport().set_keepalive(30)
    
    try:
        sftp = ssh.open_sftp()
        print("\n[Step 1] Uploading scripts and data...")
        files_to_upload = SCRIPTS + [DATA_FILE, "model_utils.py"]
        for f in files_to_upload:
            local_path = os.path.join(LOCAL_DIR, f)
            remote_path = f"{REMOTE_DIR}/{f}"
            if os.path.exists(local_path):
                print(f" -> {f}")
                sftp.put(local_path, remote_path)
            else:
                print(f" -> WARNING: Local file {f} not found!")

        # Ensure output dir exists on remote
        run_cmd(ssh, f"mkdir -p {REMOTE_DIR}/{OUTPUT_DIR}")
        
        print("\n[Step 2] Running Models sequentially...")
        for script in SCRIPTS:
            print(f"\n================ Running {script} ================")
            cmd = f"cd {REMOTE_DIR} && {CONDA_PYTHON} {script} --data {DATA_FILE} --output_dir {OUTPUT_DIR}"
            run_cmd(ssh, cmd)
            
        print("\n[Step 3] Downloading Results to local output_excel60/ ...")
        try:
            remote_files = sftp.listdir(f"{REMOTE_DIR}/{OUTPUT_DIR}")
            for rf in remote_files:
                rpath = f"{REMOTE_DIR}/{OUTPUT_DIR}/{rf}"
                lpath = os.path.join(LOCAL_OUTPUT_DIR, rf)
                sftp.get(rpath, lpath)
                print(f"Downloaded {rf}")
        except Exception as e:
            print(f"Error downloading: {e}")
            
        print("\n[Step 4] Cleaning up remote data...")
        run_cmd(ssh, f"rm -rf {REMOTE_DIR}/{OUTPUT_DIR}")
        run_cmd(ssh, f"rm -f {REMOTE_DIR}/{DATA_FILE}")
        print("Remote files cleaned up successfully!")
        
    finally:
        if 'sftp' in locals(): sftp.close()
        ssh.close()
        print("Done.")

if __name__ == '__main__':
    main()
