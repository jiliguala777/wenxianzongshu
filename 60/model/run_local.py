"""
本地批量运行脚本 - 60分钟尺度
依次运行7个模型，结果输出�?result/ 目录
"""
import os
import sys

# ���� CUDA DLL ·����ȷ�� TF 2.10 ���ҵ� GPU
os.environ['PATH'] = r'D:\Anaconda\Anaconda3\envs\tf_gpu\Library\bin;' + os.environ.get('PATH', '')
import csv
import glob
import time
import subprocess
from contextlib import contextmanager, redirect_stderr, redirect_stdout

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SCALE_FOLDER = os.path.dirname(CURRENT_DIR)
ROOT_DIR = os.path.dirname(SCALE_FOLDER)

# ============ 配置 ============
SCALE_NAME = "data_60"
DATA_FILE = "data_60_with_time_features.xlsx"
OUTPUT_DIR = "result"
WINDOW_SIZE = 12
BATCH_SIZE = 16
EPOCHS = 40
KERNEL_SIZE = 3
LEARNING_RATE = 5e-4
LR_PATIENCE = 2

SCRIPTS = [
    "01_CNN+LSTM.py",
    "02_CNN+GRU.py",
    "03_LSTM+GRU.py",
    "04_CatBoost.py",
    "05_LightGBM.py",
    "06_GBDT.py",
    "07_XGBoost.py",
]
# ==============================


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


def build_run_log_path():
    return os.path.join(SCALE_FOLDER, "log", f"run_local_60.log")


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


def print_metrics_summary(out_dir, dataset_name, elapsed_times=None):
    if elapsed_times is None:
        elapsed_times = {}

    metric_paths = sorted(glob.glob(os.path.join(out_dir, "*_metrics.csv")))
    if not metric_paths:
        print(f"[{dataset_name}] No metrics csv found in: {out_dir}")
        return

    rows = []
    for path in metric_paths:
        model_name = os.path.basename(path).replace("_metrics.csv", "")
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if str(row.get("Split", "")).strip().lower() == "test":
                        rows.append({
                            "Model": model_name,
                            "MAE": row.get("MAE", ""),
                            "RMSE": row.get("RMSE", ""),
                            "MAPE": row.get("MAPE", ""),
                            "CVRMSE": row.get("CVRMSE", ""),
                            "R2": row.get("R2", ""),
                            "Time": elapsed_times.get(model_name, None),
                        })
                        break
        except Exception as e:
            print(f"[{dataset_name}] Failed to read metrics file: {path} ({e})")

    if not rows:
        print(f"[{dataset_name}] Metrics files exist but no 'Test' rows were found.")
        return

    rows.sort(key=lambda r: float(r["RMSE"]) if str(r["RMSE"]).strip() else float("inf"))

    print(f"\n[{dataset_name}] Metrics Summary (Test Split)")
    print("-" * 105)
    header = "{:<18} {:>12} {:>12} {:>12} {:>12} {:>12} {:>10}".format(
        "Model", "MAE", "RMSE", "MAPE", "CVRMSE", "R2", "Time(s)")
    print(header)
    print("-" * 105)
    for row in rows:
        time_str = f"{row['Time']:.1f}" if row['Time'] is not None else "N/A"
        line = "{:<18} {:>12} {:>12} {:>12} {:>12} {:>12} {:>10}".format(
            row["Model"], format_num(row["MAE"]), format_num(row["RMSE"]),
            format_num(row["MAPE"]), format_num(row["CVRMSE"]), format_num(row["R2"]),
            time_str
        )
        print(line)
    print("-" * 105)

    # 打印总运行时�?    total_time = sum(t for t in elapsed_times.values() if t is not None)
    print(f"  Total training time: {total_time:.1f}s ({total_time/60:.1f}min)")


def main():
    data_path = os.path.join(ROOT_DIR, "test_data", DATA_FILE)
    out_dir = os.path.join(SCALE_FOLDER, OUTPUT_DIR)
    log_dir = os.path.join(SCALE_FOLDER, "log")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    log_path = build_run_log_path()

    if not os.path.exists(data_path):
        print(f"ERROR: Data file not found: {data_path}")
        sys.exit(1)

    # 使用 pyenv 环境�?Python（base 环境 TF DLL 加载有问题）
    python_exe = r"D:\\Anaconda\\Anaconda3\\envs\\tf_gpu\\python.exe"
    if not os.path.exists(python_exe):
        python_exe = sys.executable  # 回退到当前解释器

    with tee_to_log(log_path):
        print(f"\n=======================================================")
        print(f"           STARTING EXPERIMENT: {SCALE_NAME}         ")
        print(f"=======================================================")
        print(f"[{SCALE_NAME}] Writing run log to: {log_path}")
        print(f"[{SCALE_NAME}] Data file: {data_path}")
        print(f"[{SCALE_NAME}] Output dir: {out_dir}")
        print(f"[{SCALE_NAME}] Params: window={WINDOW_SIZE}, batch={BATCH_SIZE}, epochs={EPOCHS}")

        elapsed_times = {}  # 记录每个模型的运行时�?
        for script in SCRIPTS:
            script_path = os.path.join(CURRENT_DIR, script)
            if not os.path.exists(script_path):
                print(f"WARNING: Script not found: {script_path}, skipping.")
                continue

            cmd = [
                python_exe, script_path,
                "--data", data_path,
                "--output_dir", out_dir,
                "--window_size", str(WINDOW_SIZE),
                "--batch_size", str(BATCH_SIZE),
                "--epochs", str(EPOCHS),
            ]

            # 深度学习模型额外参数
            if any(dl in script for dl in ["01_", "02_", "03_"]):
                cmd += [
                    "--learning_rate", str(LEARNING_RATE),
                    "--lr_patience", str(LR_PATIENCE),
                    "--kernel_size", str(KERNEL_SIZE),
                ]

            # 从脚本名推导模型名（�?metrics csv 文件名一致）
            model_name = script.replace(".py", "").replace("+", "_")

            print(f"\n  --> {script}")
            start_time = time.time()

            try:
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=CURRENT_DIR,
                )
                for line in process.stdout:
                    print(line, end="")
                process.wait()
                elapsed = time.time() - start_time
                elapsed_times[model_name] = elapsed

                if process.returncode != 0:
                    print(f"[{script}] FAILED with return code {process.returncode} ({elapsed:.1f}s)")
                else:
                    print(f"[{script}] Completed successfully ({elapsed:.1f}s)")
            except Exception as e:
                elapsed = time.time() - start_time
                elapsed_times[model_name] = elapsed
                print(f"[{script}] ERROR: {e}")

        print_metrics_summary(out_dir, SCALE_NAME, elapsed_times)

    print(f"\nAll experiments finished. Log saved to: {log_path}")


if __name__ == "__main__":
    main()
