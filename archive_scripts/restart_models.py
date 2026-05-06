import paramiko, time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('43.159.58.82', 22, 'ubuntu', '760430mjt..', timeout=15)

def run(cmd, timeout=180):
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    o = stdout.read().decode(errors='ignore').strip()
    e = stderr.read().decode(errors='ignore').strip()
    result = o or e
    print(f"CMD: {cmd}\nOUT: {result}\n")
    return result

# 1. Check if pip fix is still running
run("ps aux | grep pip | grep -v grep")

# 2. Wait for pip to finish if running, then verify
time.sleep(5)
run("python3 -m pip install pyopenssl cryptography --upgrade --user 2>&1 | tail -5")

# 3. Verify
r = run("python3 -c 'import sys; sys.path.insert(0,\"/home/ubuntu/.local/lib/python3.8/site-packages\"); import OpenSSL; print(OpenSSL.__version__)'")

# 4. Restart models
rd = "/home/ubuntu/wenxianzongshu"
run(f"pkill -f 'python3.*remote.py' 2>/dev/null; echo done")

for s in ["01_CNN+LSTM_remote.py","02_CNN+GRU_remote.py","03_LSTM+GRU_remote.py"]:
    log = s.replace('.py','.log')
    run(f"cd {rd} && nohup python3 {s} > {log} 2>&1 &")
    time.sleep(2)

time.sleep(10)
run("ps aux | grep 'remote.py' | grep -v grep")
for s in ["01_CNN+LSTM_remote.py","02_CNN+GRU_remote.py","03_LSTM+GRU_remote.py"]:
    run(f"tail -5 {rd}/{s.replace('.py','.log')}")

ssh.close()
print("ALL DONE")
