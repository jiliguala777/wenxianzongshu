import os
import time

import paramiko


HOST = "43.159.58.82"
PORT = 22
USERNAME = "ubuntu"
PASSWORD = "760430mjt.."

LOCAL_DIR = r"e:\VScode Projects\codes\wenxianzongshu"
REMOTE_DIR = "/home/ubuntu/wenxianzongshu"

SCRIPT_NAME = "01_CNN+LSTM_remote.py"
DATA_FILE = "\u6e90\u6570\u636e.xlsx"
LOG_FILE = SCRIPT_NAME.replace(".py", ".log")

CONDA_ROOT = "/home/ubuntu/miniforge3"
CONDA_ENV = "wenxianzongshu"
CONDA_PYTHON = f"{CONDA_ROOT}/envs/{CONDA_ENV}/bin/python"
CONDA_PIP = f"{CONDA_PYTHON} -m pip"

REQUIRED_PACKAGES = [
    "tensorflow==2.13.*",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "openpyxl",
]


def run_command(ssh, command, timeout=1200, check=True):
    stdin, stdout, stderr = ssh.exec_command(command, timeout=timeout)
    exit_code = stdout.channel.recv_exit_status()
    out = stdout.read().decode("utf-8", errors="ignore").strip()
    err = stderr.read().decode("utf-8", errors="ignore").strip()
    if out:
        print(out)
    if err:
        print(err)
    if check and exit_code != 0:
        raise RuntimeError(f"Remote command failed ({exit_code}): {command}")
    return exit_code, out, err


def upload_files(ssh):
    sftp = ssh.open_sftp()
    try:
        for name in [SCRIPT_NAME, DATA_FILE]:
            local_path = os.path.join(LOCAL_DIR, name)
            remote_path = f"{REMOTE_DIR}/{name}"
            if not os.path.exists(local_path):
                raise FileNotFoundError(local_path)
            print(f"Uploading {name} ...")
            sftp.put(local_path, remote_path)
    finally:
        sftp.close()


def ensure_remote_dir(ssh):
    run_command(ssh, f"mkdir -p {REMOTE_DIR}/output_excel")


def ensure_miniforge(ssh):
    run_command(
        ssh,
        "bash -lc '"
        "set -e; "
        "if [ ! -x " + CONDA_ROOT + "/bin/conda ]; then "
        "  arch=$(uname -m); "
        "  case \"$arch\" in "
        "    x86_64) installer=Miniforge3-Linux-x86_64.sh ;; "
        "    aarch64) installer=Miniforge3-Linux-aarch64.sh ;; "
        "    *) echo Unsupported architecture: $arch; exit 1 ;; "
        "  esac; "
        "  cd /tmp; "
        "  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/$installer -O $installer; "
        "  bash $installer -b -p " + CONDA_ROOT + "; "
        "fi'"
    )


def rebuild_conda_env(ssh):
    run_command(
        ssh,
        "bash -lc '"
        f"set -e; "
        f"{CONDA_ROOT}/bin/conda env remove -n {CONDA_ENV} -y >/dev/null 2>&1 || true; "
        f"{CONDA_ROOT}/bin/conda create -n {CONDA_ENV} -y python=3.10 pip"
        "'",
        timeout=2400,
    )


def ensure_conda_env(ssh):
    check_cmd = (
        "bash -lc '"
        f"{CONDA_PYTHON} -c \"import tensorflow, pandas, sklearn, matplotlib, openpyxl\""
        "'"
    )
    exit_code, _, _ = run_command(ssh, check_cmd, timeout=120, check=False)
    if exit_code == 0:
        print("Remote conda environment is ready.")
        return

    rebuild_conda_env(ssh)
    install_packages(ssh)


def install_packages(ssh):
    run_command(
        ssh,
        f"bash -lc '{CONDA_PIP} install --upgrade pip setuptools wheel'",
        timeout=1800,
    )
    run_command(
        ssh,
        "bash -lc '" + CONDA_PIP + " install " + " ".join(REQUIRED_PACKAGES) + "'",
        timeout=3600,
    )


def start_job(ssh):
    run_command(ssh, f"pkill -f '/home/ubuntu/wenxianzongshu/.venv/bin/python {SCRIPT_NAME}' || true", check=False)
    run_command(ssh, f"pkill -f '{CONDA_PYTHON} {SCRIPT_NAME}' || true", check=False)
    command = (
        "bash -lc '"
        f"cd {REMOTE_DIR} && "
        f"nohup {CONDA_PYTHON} {SCRIPT_NAME} > {LOG_FILE} 2>&1 < /dev/null &"
        "'"
    )
    ssh.exec_command(command, timeout=10)


def show_status(ssh):
    print("\n=== Process ===")
    run_command(
        ssh,
        f"bash -lc \"ps -ef | grep '{SCRIPT_NAME}' | grep -v grep || true\"",
        check=False,
    )
    print("\n=== Log Tail ===")
    run_command(
        ssh,
        f"bash -lc 'tail -n 40 {REMOTE_DIR}/{LOG_FILE} 2>/dev/null || true'",
        check=False,
    )


def main():
    print(f"Connecting to {HOST}:{PORT} ...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(
        hostname=HOST,
        port=PORT,
        username=USERNAME,
        password=PASSWORD,
        timeout=20,
    )
    ssh.get_transport().set_keepalive(30)

    try:
        ensure_remote_dir(ssh)
        ensure_miniforge(ssh)
        ensure_conda_env(ssh)
        upload_files(ssh)
        start_job(ssh)
        time.sleep(10)
        show_status(ssh)
    finally:
        ssh.close()


if __name__ == "__main__":
    main()
