import paramiko

HOST = "43.159.58.82"
PORT = 22
USERNAME = "ubuntu"
PASSWORD = "760430mjt.."

def main():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        ssh.connect(HOST, PORT, USERNAME, PASSWORD, timeout=10)
        stdin, stdout, stderr = ssh.exec_command("ps aux | grep 06_GBDT | grep -v grep")
        out = stdout.read().decode('utf-8')
        if out.strip():
            print("Process is STILL RUNNING:")
            print(out)
        else:
            print("Process is NOT running.")
    except Exception as e:
        print(f"Connection failed: {e}")
    finally:
        ssh.close()

if __name__ == "__main__":
    main()
