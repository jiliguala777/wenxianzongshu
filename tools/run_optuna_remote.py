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
    REPO_ROOT / "tools" / "tune_sequence_model_optuna.py": "tune_sequence_model_optuna.py",
}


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
    parser = argparse.ArgumentParser(description="Run Optuna tuning remotely and download results locally.")
    parser.add_argument("--model", choices=["01", "02", "03"], required=True, help="Model id to tune.")
    parser.add_argument("--data", required=True, help="Local path to dataset.")

    parser.add_argument("--trials", type=int, default=30, help="Number of Optuna trials.")
    parser.add_argument("--timeout", type=int, default=None, help="Optional timeout in seconds.")
    parser.add_argument("--max_rows", type=int, default=None, help="Maximum rows. Use -1 for all rows.")
    parser.add_argument("--study_name", default=None, help="Custom study name.")
    return parser


def main():
    args = build_arg_parser().parse_args()
    local_data_path = Path(args.data).resolve()
    if not local_data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {local_data_path}")

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, username=USER, password=PASSWORD, timeout=30)
    sftp = ssh.open_sftp()

    try:
        print("Installing optuna on remote environment...")
        run_remote_command(ssh, f"{REMOTE_PYTHON} -m pip install optuna")

        print("Uploading scripts...")
        for local_path, remote_name in REMOTE_UPLOADS.items():
            sftp.put(str(local_path), posixpath.join(REMOTE_DIR, remote_name))

        remote_data_name = local_data_path.name
        remote_data_path = posixpath.join(REMOTE_DIR, remote_data_name)
        print(f"Uploading dataset: {local_data_path}")
        sftp.put(str(local_data_path), remote_data_path)

        remote_study_name = args.study_name or f"remote_{args.model}_{local_data_path.stem}"
        max_rows_arg = "" if args.max_rows is None else f" --max_rows {args.max_rows}"
        timeout_arg = "" if args.timeout is None else f" --timeout {args.timeout}"
        remote_cmd = (
            f"cd {REMOTE_DIR} && "
            f"{REMOTE_PYTHON} tune_sequence_model_optuna.py "
            f"--model {args.model} --data {remote_data_name} "
            f"--trials {args.trials} --study_name {remote_study_name}"
            f"{max_rows_arg}{timeout_arg}"
        )
        print("Running Optuna on remote...")
        run_remote_command(ssh, remote_cmd)

        remote_model_dir = {"01": "01_CNN_LSTM", "02": "02_CNN_GRU", "03": "03_LSTM_GRU"}[args.model]
        remote_optuna_dir = posixpath.join(REMOTE_DIR, "optuna", remote_model_dir)
        local_optuna_dir = REPO_ROOT / "optuna" / remote_model_dir
        print(f"Downloading results to: {local_optuna_dir}")
        if local_optuna_dir.exists():
            shutil.rmtree(local_optuna_dir)
        download_dir(sftp, remote_optuna_dir, str(local_optuna_dir))

        print("Cleaning remote temporary files...")
        run_remote_command(ssh, f"rm -rf {remote_optuna_dir}")
        run_remote_command(ssh, f"rm -f {remote_data_path}")
        run_remote_command(ssh, f"rm -f {posixpath.join(REMOTE_DIR, 'tune_sequence_model_optuna.py')}")

        print(f"Done. Results saved locally to: {local_optuna_dir}")
    finally:
        sftp.close()
        ssh.close()


if __name__ == "__main__":
    main()
