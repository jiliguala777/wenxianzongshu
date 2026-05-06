import paramiko

def kill_remote():
    host, port, username, password = "43.159.58.82", 22, "ubuntu", "760430mjt.."
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, port, username, password, timeout=10)
    
    print("Killing remote python processes...")
    ssh.exec_command("pkill -f '0[1-7].*remote.py'")
    ssh.exec_command("pkill -f 'wenxianzongshu/bin/python'")
    print("All backend processes on the remote server have been stopped.")
    ssh.close()

if __name__ == '__main__':
    kill_remote()
