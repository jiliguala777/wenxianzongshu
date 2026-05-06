import paramiko

HOST = "43.159.58.82"
PORT = 22
USERNAME = "ubuntu"
PASSWORD = "760430mjt.."
REMOTE_FILE = "/home/ubuntu/wenxianzongshu/scale_5/result/01_CNN_LSTM_metrics.csv"

def main():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        ssh.connect(HOST, PORT, USERNAME, PASSWORD, timeout=10)
        sftp = ssh.open_sftp()
        try:
            with sftp.file(REMOTE_FILE, "r") as f:
                content = f.read().decode('utf-8')
                print("=== 01_CNN_LSTM_metrics.csv ===")
                print(content)
        except IOError:
            print("File not found on remote server.")
    except Exception as e:
        print(f"Connection failed: {e}")
    finally:
        ssh.close()

if __name__ == "__main__":
    main()
