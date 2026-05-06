import paramiko
import time

HOST = "43.159.58.82"
PORT = 22
USERNAME = "ubuntu"
PASSWORD = "760430mjt.."

print(f"Testing SSH connection to {HOST}...")
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
try:
    ssh.connect(HOST, PORT, USERNAME, PASSWORD, timeout=10, banner_timeout=15)
    print("Connection successful!")
    
    # Try a simple command
    stdin, stdout, stderr = ssh.exec_command("ls -la /home/ubuntu")
    time.sleep(1)
    
    out = stdout.read().decode()
    err = stderr.read().decode()
    
    print("STDOUT:")
    print(out)
    
    print("STDERR:")
    print(err)
    
    ssh.close()
    print("Done")
except Exception as e:
    print(f"Connection failed: {e}")
