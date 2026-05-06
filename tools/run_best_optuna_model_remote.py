import argparse
import os
import posixpath
import shutil
import stat
from pathlib import Path

import paramiko


HOST = "43.159.58.82"
USER = "ubuntu"
PASSWORD = "760430mjt.."
REMOTE_DIR = "/home/ubuntu/wenxianzongshu"
REMOTE_PYTHON = "/home/ubuntu/miniforge3/envs/wenxianzongshu/bin/python"

REPO_ROOT = Path(__file__).resolve().parents[1]

REMOTE_UPLOADS = {
    REPO_ROOT / "models" / "model_utils.py": "model_utils.py",
    REPO_ROOT / "models" / "01_CNN+LSTM_remote.py": "01_CNN+LSTM.py",
    REPO_ROOT / "models" / "02_CNN+GRU_remote.py": "02_CNN+GRU.py",
    REPO_ROOT / "models" / "03_LSTM+GRU_remote.py": "03_LSTM+GRU.py",
    REPO_ROOT / "tools" / "run_best_optuna_model.py": "run_best_optuna_model.py",
}

MODEL_DIRS = {"01": "01_CNN_LSTM", "02": "02_CNN_GRU", "03": "03_LSTM_GRU"}


def run_remote_command(ssh, command):
    stdin, stdout, stderr = ssh.exec_command(command)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    code = stdout.channel.recv_exit_status()
    if out.strip():
        print(out.rstrip())
    if err.strip():
        print(err.rstrip())
    if code != 0:
        raise RuntimeError(f"Remote command failed ({code}): {command}")


def download_dir(sftp, remote_dir, local_dir):
    os.makedirs(local_dir, exist_ok=True)
    for entry in sftp.listdir_attr(remote_dir):
        remote_path = posixpath.join(remote_dir, entry.filename)
        local_path = os.path.join(local_dir, entry.filename)
        if stat.S_ISDIR(entry.st_mode):
            download_dir(sftp, remote_path, local_path)
        else:
            sftp.get(remote_path, local_path)


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Run best Optuna params remotely and compare against baseline metrics.")
    parser.add_argument("--model", choices=["01", "02", "03"], required=True, help="Model id.")
    parser.add_argument("--data", required=True, help="Local path to dataset.")
    parser.add_argument("--baseline_metrics", required=True, help="Local path to baseline metrics csv.")
    parser.add_argument("--best_params", default=None, help="Local path to best_params.json. Defaults to optuna/<model>/best_params.json.")
    parser.add_argument("--window_size", type=int, default=None, help="Optional fixed window size. Overrides best_params if provided.")
    parser.add_argument("--max_rows", type=int, default=None, help="Maximum rows. Use -1 for all rows.")
    parser.add_argument("--run_name", default="best_run_remote", help="Output folder name for the tuned run.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    local_data_path = Path(args.data).resolve()
    local_baseline_path = Path(args.baseline_metrics).resolve()
    if not local_data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {local_data_path}")
    if not local_baseline_path.exists():
        raise FileNotFoundError(f"Baseline metrics not found: {local_baseline_path}")

    model_dir = MODEL_DIRS[args.model]
    local_best_params_path = (
        Path(args.best_params).resolve()
        if args.best_params
        else (REPO_ROOT / "optuna" / model_dir / "best_params.json").resolve()
    )
    if not local_best_params_path.exists():
        raise FileNotFoundError(f"best_params.json not found: {local_best_params_path}")

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, username=USER, password=PASSWORD, timeout=30)
    sftp = ssh.open_sftp()

    try:
        print("Uploading scripts...")
        for local_path, remote_name in REMOTE_UPLOADS.items():
            sftp.put(str(local_path), posixpath.join(REMOTE_DIR, remote_name))

        remote_data_name = local_data_path.name
        remote_baseline_name = local_baseline_path.name
        remote_best_name = local_best_params_path.name
        remote_data_path = posixpath.join(REMOTE_DIR, remote_data_name)
        remote_baseline_path = posixpath.join(REMOTE_DIR, remote_baseline_name)
        remote_best_path = posixpath.join(REMOTE_DIR, remote_best_name)
        sftp.put(str(local_data_path), remote_data_path)
        sftp.put(str(local_baseline_path), remote_baseline_path)
        sftp.put(str(local_best_params_path), remote_best_path)

        max_rows_arg = "" if args.max_rows is None else f" --max_rows {args.max_rows}"
        window_size_arg = "" if args.window_size is None else f" --window_size {args.window_size}"
        remote_cmd = (
            f"cd {REMOTE_DIR} && "
            f"{REMOTE_PYTHON} run_best_optuna_model.py "
            f"--model {args.model} --data {remote_data_name} "
            f"--best_params {remote_best_name} "
            f"--baseline_metrics {remote_baseline_name} "
            f"--run_name {args.run_name}"
            f"{window_size_arg}{max_rows_arg}"
        )
        print("Running best-params comparison on remote...")
        run_remote_command(ssh, remote_cmd)

        remote_output_dir = posixpath.join(REMOTE_DIR, "optuna", model_dir, args.run_name)
        local_output_dir = REPO_ROOT / "optuna" / model_dir / args.run_name
        print(f"Downloading results to: {local_output_dir}")
        if local_output_dir.exists():
            shutil.rmtree(local_output_dir)
        download_dir(sftp, remote_output_dir, str(local_output_dir))

        print("Cleaning remote temporary files...")
        run_remote_command(ssh, f"rm -rf {remote_output_dir}")
        run_remote_command(ssh, f"rm -f {remote_data_path} {remote_baseline_path} {remote_best_path}")
        run_remote_command(ssh, f"rm -f {posixpath.join(REMOTE_DIR, 'run_best_optuna_model.py')}")

        print(f"Done. Results saved locally to: {local_output_dir}")
    finally:
        sftp.close()
        ssh.close()


if __name__ == "__main__":
    main()
