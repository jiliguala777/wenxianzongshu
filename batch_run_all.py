import os
import sys
import re
import csv
import glob
from contextlib import contextmanager, redirect_stderr, redirect_stdout

import paramiko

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
    "07_XGBoost_remote.py",
]

CONFIGS = [
    {"name": "data_60", "file": "data_60_T.xlsx", "out": "result60_02", "window": 24, "batch": 16, "epochs": 40, "kernel_size": 3},
]


class TeeStream:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            try:
                stream.write(data)
            except UnicodeEncodeError:
                safe_data = data.encode('gbk', errors='replace').decode('gbk')
                stream.write(safe_data)
            stream.flush()
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def build_run_log_path(cfg):
    name = str(cfg.get("name", "")).strip()
    file_name = str(cfg.get("file", "")).strip()

    suffix = ""
    if name.startswith("data_"):
        suffix = name.split("data_", 1)[1]
    elif file_name.startswith("data_") and file_name.endswith(".xlsx"):
        suffix = file_name.replace("data_", "").replace(".xlsx", "")
    else:
        match = re.search(r"\d+", name or file_name)
        suffix = match.group(0) if match else "run"

    return os.path.join(LOCAL_DIR, f"run_{suffix}.log")


@contextmanager
def tee_to_log(log_path):
    with open(log_path, "w", encoding="utf-8", buffering=1) as log_file:
        out = TeeStream(sys.stdout, log_file)
        err = TeeStream(sys.stderr, log_file)
        with redirect_stdout(out), redirect_stderr(err):
            yield


def format_num(value):
    try:
        return f"{float(value):.6f}"
    except Exception:
        return "N/A"


def print_metrics_summary(local_out_dir, dataset_name):
    metric_paths = sorted(glob.glob(os.path.join(local_out_dir, "*_metrics.csv")))
    if not metric_paths:
        print(f"[{dataset_name}] No metrics csv found in: {local_out_dir}")
        return

    rows = []
    for path in metric_paths:
        model_name = os.path.basename(path).replace("_metrics.csv", "")
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if str(row.get("Split", "")).strip().lower() == "test":
                        rows.append(
                            {
                                "Model": model_name,
                                "MAE": row.get("MAE", ""),
                                "RMSE": row.get("RMSE", ""),
                                "MAPE": row.get("MAPE", ""),
                                "CVRMSE": row.get("CVRMSE", ""),
                                "R2": row.get("R2", ""),
                            }
                        )
                        break
        except Exception as e:
            print(f"[{dataset_name}] Failed to read metrics file: {path} ({e})")

    if not rows:
        print(f"[{dataset_name}] Metrics files exist but no 'Test' rows were found.")
        return

    rows.sort(key=lambda r: float(r["RMSE"]) if str(r["RMSE"]).strip() else float("inf"))

    print(f"\n[{dataset_name}] Metrics Summary (Test Split)")
    print("-" * 93)
    header = "{:<18} {:>12} {:>12} {:>12} {:>12} {:>12}".format(
        "Model", "MAE", "RMSE", "MAPE", "CVRMSE", "R2"
    )
    print(header)
    print("-" * 93)
    for row in rows:
        line = "{:<18} {:>12} {:>12} {:>12} {:>12} {:>12}".format(
            row["Model"],
            format_num(row["MAE"]),
            format_num(row["RMSE"]),
            format_num(row["MAPE"]),
            format_num(row["CVRMSE"]),
            format_num(row["R2"]),
        )
        print(line)
    print("-" * 93)


def run_cmd(ssh, cmd):
    print(f"Running: {cmd}")
    stdin, stdout, stderr = ssh.exec_command(cmd)
    while True:
        line = stdout.readline()
        if not line:
            break
        print(line.strip())
    out = stdout.read().decode("utf-8", errors="ignore").strip()
    err = stderr.read().decode("utf-8", errors="ignore").strip()
    if out:
        print("STDOUT:", out.encode("utf-8", errors="replace").decode("utf-8"))
    if err:
        print("STDERR:", err.encode("utf-8", errors="replace").decode("utf-8"))
    return stdout.channel.recv_exit_status()

def main():
    print(f"Connecting to {HOST}...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, PORT, USERNAME, PASSWORD, timeout=30, banner_timeout=200)
    ssh.get_transport().set_keepalive(30)
    
    try:
        sftp = ssh.open_sftp()
        print("\n[Global Step] Uploading scripts and utils to server...")
        for f in SCRIPTS + ["model_utils.py"]:
            local_path = os.path.join(LOCAL_DIR, "models", f)
            remote_path = f"{REMOTE_DIR}/{f}"
            if os.path.exists(local_path):
                sftp.put(local_path, remote_path)
            else:
                print(f"WARNING: File {f} missing!")
                
        for cfg in CONFIGS:
            dataset_name = cfg['name']
            data_file = cfg['file']
            out_dir = cfg['out']
            w_size = cfg['window']
            b_size = cfg['batch']
            eps = cfg['epochs']
            log_path = build_run_log_path(cfg)

            # One dataset => one run_xx.log capturing the full run process.
            with tee_to_log(log_path):
                print(f"\n=======================================================")
                print(f"           STARTING EXPERIMENT: {dataset_name}         ")
                print(f"=======================================================")
                print(f"[{dataset_name}] Writing run log to: {log_path}")

                local_data = os.path.join(LOCAL_DIR, "train_data", data_file)
                remote_data = f"{REMOTE_DIR}/{data_file}"
                remote_out_dir = f"{REMOTE_DIR}/{out_dir}"
                local_out_dir = os.path.join(LOCAL_DIR, out_dir)

                # Step 1: Upload dataset
                print(f"[{dataset_name}] Uploading {data_file}...")
                if not os.path.exists(local_data):
                    print(f"[{dataset_name}] ERROR: Data file {local_data} not found locally! Skipping.")
                    continue
                sftp.put(local_data, remote_data)

                # Ensure output dir exists
                try:
                    run_cmd(ssh, f"mkdir -p {remote_out_dir}")

                    # Step 2: Run models
                    print(f"[{dataset_name}] Running models (window={w_size}, batch={b_size}, epochs={eps})...")
                    for script in SCRIPTS:
                        print(f"  --> {script}")
                        lr = cfg.get("lr", 5e-4)
                        lr_p = cfg.get("lr_patience", 2)
                        k_sz = cfg.get("kernel_size", 3)
                        cmd = (f"cd {REMOTE_DIR} && {CONDA_PYTHON} {script} "
                               f"--data {data_file} --output_dir {out_dir} "
                               f"--window_size {w_size} --batch_size {b_size} --epochs {eps}")
                        
                        if any(dl in script for dl in ["01", "02", "03"]):
                            cmd += f" --learning_rate {lr} --lr_patience {lr_p} --kernel_size {k_sz}"
                        run_cmd(ssh, cmd)

                    # Step 3: Download results
                    os.makedirs(local_out_dir, exist_ok=True)
                    print(f"[{dataset_name}] Downloading results to {local_out_dir}...")
                    try:
                        remote_files = sftp.listdir(remote_out_dir)
                        for rf in remote_files:
                            rpath = f"{remote_out_dir}/{rf}"
                            lpath = os.path.join(local_out_dir, rf)
                            sftp.get(rpath, lpath)
                    except Exception as e:
                        print(f"[{dataset_name}] Error downloading: {e}")

                    print_metrics_summary(local_out_dir, dataset_name)
                finally:
                    # Always cleanup remote files to avoid occupying server disk space.
                    print(f"[{dataset_name}] Cleaning up remote server (Deleting data and output dir)...")
                    try:
                        run_cmd(ssh, f"rm -rf {remote_out_dir}")
                        run_cmd(ssh, f"rm -f {remote_data}")
                        print(f"[{dataset_name}] Done and Cleaned Up!")
                    except Exception as e:
                        print(f"[{dataset_name}] WARNING: Remote cleanup failed: {e}")
            
    finally:
        if 'sftp' in locals(): sftp.close()
        ssh.close()
        print("\nAll experiments finished successfully.")

if __name__ == '__main__':
    main()
