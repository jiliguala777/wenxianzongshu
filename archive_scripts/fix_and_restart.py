import paramiko
import time
import os

host = "43.159.58.82"
port = 22
username = "ubuntu"
password = "760430mjt.."
remote_dir = "/home/ubuntu/wenxianzongshu"
local_output = r"e:\VScode Projects\codes\wenxianzongshu\output_excel"

os.makedirs(local_output, exist_ok=True)

print("Connecting to server...")
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(host, port, username, password, timeout=15)
print("Connected.\n")

def run(cmd, timeout=120):
    print(f">>> {cmd}")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout, get_pty=True)
    out = stdout.read().decode(errors='ignore').strip()
    if out:
        print(out)
    return out

# -------------------------------------------------------
# Strategy 1: use python3 -m pip (bypasses broken pip3 bin)
# -------------------------------------------------------
print("=" * 55)
print("STEP 1: Try python3 -m pip to fix pyopenssl...")
out = run("python3 -m pip install pyopenssl cryptography --upgrade --user 2>&1 | tail -5", timeout=120)

# -------------------------------------------------------
# Strategy 2: if that fails, use correct Python 3.8 pip URL
# -------------------------------------------------------
if "Successfully installed" not in out and "already satisfied" not in out.lower() and "Requirement already" not in out:
    print("\nStrategy 1 failed. Trying Python 3.8 pip bootstrap...")
    run("python3 -c \"import urllib.request; urllib.request.urlretrieve('https://bootstrap.pypa.io/pip/3.8/get-pip.py', '/tmp/get-pip38.py')\"", timeout=30)
    run("python3 /tmp/get-pip38.py --user 2>&1 | tail -3", timeout=60)
    run("python3 -m pip install pyopenssl cryptography --upgrade --user 2>&1 | tail -5", timeout=120)

# -------------------------------------------------------
# Verify fix
# -------------------------------------------------------
print("\n" + "=" * 55)
print("STEP 2: Verifying fix...")
result = run("python3 -c \"import OpenSSL; print('OpenSSL OK:', OpenSSL.__version__)\" 2>&1")
if "OK" not in result:
    # Strategy 3: Patch sys path to exclude broken system openssl
    # Install pyopenssl in a way that overrides system version
    print("\nStrategy: install cryptography via direct wheel download...")
    run("python3 -m pip install --upgrade --user pip 2>&1 | tail -3", timeout=60)
    run("python3 -m pip install pyopenssl cryptography --upgrade --user --no-deps 2>&1 | tail -5", timeout=120)
    run("python3 -m pip install pyopenssl cryptography --upgrade --user 2>&1 | tail -5", timeout=120)
    result = run("python3 -c \"import sys; sys.path.insert(0,'/home/ubuntu/.local/lib/python3.8/site-packages'); import OpenSSL; print('OpenSSL OK:', OpenSSL.__version__)\" 2>&1")

if "OK" not in result:
    print("\nERROR: Could not fix pyOpenSSL automatically.")
    print("Please try in your SSH terminal:")
    print("  sudo apt-get install python3-cryptography -y")
    ssh.close()
    exit(1)

print("pyOpenSSL fixed!\n")

# -------------------------------------------------------
# Update scripts to use user-space OpenSSL via sys.path
# -------------------------------------------------------
print("STEP 3: Ensure scripts use fixed OpenSSL...")
patch_header = """import sys
sys.path.insert(0, '/home/ubuntu/.local/lib/python3.8/site-packages')
"""

for script in ["01_CNN+LSTM_remote.py", "02_CNN+GRU_remote.py", "03_LSTM+GRU_remote.py"]:
    check = run(f"head -1 {remote_dir}/{script}")
    if "sys.path.insert" not in check:
        run(f"sed -i '1s/^/import sys\\nsys.path.insert(0, \"\\/home\\/ubuntu\\/.local\\/lib\\/python3.8\\/site-packages\")\\n/' {remote_dir}/{script} && echo 'Patched {script}'")

# -------------------------------------------------------
# Kill old crashed processes and restart
# -------------------------------------------------------
print("\nSTEP 4: Restarting models...")
run("pkill -f 'python3.*remote.py' 2>/dev/null; sleep 1; echo 'old processes cleared'")

for script in ["01_CNN+LSTM_remote.py", "02_CNN+GRU_remote.py", "03_LSTM+GRU_remote.py"]:
    log = script.replace('.py', '.log')
    run(f"cd {remote_dir} && nohup python3 {script} > {log} 2>&1 & sleep 1 && echo 'Started {script}'")

time.sleep(8)
print("\nSTEP 5: Confirming processes...")
procs = run("ps aux | grep 'python3.*remote' | grep -v grep | awk '{print $11, $12}'")
if procs:
    print("All models running in background!")
else:
    print("Checking early log output for errors...")
    for s in ["01_CNN+LSTM_remote.py", "02_CNN+GRU_remote.py", "03_LSTM+GRU_remote.py"]:
        log = s.replace('.py', '.log')
        run(f"tail -5 {remote_dir}/{log}")

ssh.close()
print("\n=== Done. Monitor progress by checking logs on server. ===")
