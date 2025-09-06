import os
import datetime

LOG_DIR = 'logs'
LOG_FILE = 'app.log'
log_path = os.path.join(LOG_DIR, LOG_FILE)


def rotate_log_file():
    if not os.path.exists(log_path):
        print(f"Log file not found at '{log_path}'. Nothing to do.")
        return

    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    new_path = os.path.join(LOG_DIR, f'app_{timestamp}.log')

    os.rename(log_path, new_path)
    print(f"Log file rotated to '{new_path}'")


if __name__ == '__main__':
    rotate_log_file()