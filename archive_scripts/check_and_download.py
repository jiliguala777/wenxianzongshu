import paramiko
import os

host = "43.159.58.82"
port = 22
username = "ubuntu"
password = "760430mjt.."
remote_dir = "/home/ubuntu/wenxianzongshu"
local_dir = r"e:\VScode Projects\codes\wenxianzongshu\output_excel"

os.makedirs(local_dir, exist_ok=True)

print("Connecting to server...")
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(host, port, username, password)
print("Connected.")

# 1. Check running processes
stdin, stdout, stderr = ssh.exec_command("ps aux | grep python3 | grep -v grep")
procs = stdout.read().decode().strip()
print("\n=== Running Python processes ===")
print(procs if procs else "(No python3 processes running)")

# 2. Check log files
for log in ['01_CNN+LSTM_remote.log', '02_CNN+GRU_remote.log', '03_LSTM+GRU_remote.log']:
    stdin, stdout, stderr = ssh.exec_command(f"wc -l {remote_dir}/{log} 2>/dev/null && tail -3 {remote_dir}/{log} 2>/dev/null || echo 'File not found'")
    out = stdout.read().decode().strip()
    print(f"\n=== {log} ===")
    print(out)

# 3. Check output_excel folder
stdin, stdout, stderr = ssh.exec_command(f"ls -lh {remote_dir}/output_excel/ 2>/dev/null || echo 'Folder not found'")
out = stdout.read().decode().strip()
print(f"\n=== output_excel/ contents ===")
print(out)

# 4. Download any PNG files that exist and are not empty
sftp = ssh.open_sftp()
try:
    files = sftp.listdir(f"{remote_dir}/output_excel")
    print(f"\nFiles found: {files}")
    for f in files:
        if f.endswith('.png'):
            remote_path = f"{remote_dir}/output_excel/{f}"
            local_path = os.path.join(local_dir, f)
            stat = sftp.stat(remote_path)
            print(f"Downloading {f} ({stat.st_size} bytes)...")
            if stat.st_size > 0:
                sftp.get(remote_path, local_path)
                print(f"  Saved to {local_path}")
            else:
                print(f"  Skipping (empty file)")
except Exception as e:
    print(f"Error listing output_excel: {e}")

sftp.close()
ssh.close()
print("\nDone.")
