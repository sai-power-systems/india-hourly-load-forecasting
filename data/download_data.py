# Download via Kaggle API
# 1. pip install kaggle
# 2. Put kaggle.json in C:\Users\Administrator\.kaggle\kaggle.json
#    (Kaggle > Profile pic > Account > Create New Token)
# 3. Run: python data/download_data.py
import subprocess
import sys
from pathlib import Path

# Always run from project root, no matter where PyCharm runs it from
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

result = subprocess.run([
    sys.executable, "-m", "kaggle",
    "datasets", "download",
    "-d", "shubhamvashisht/hourly-load-india-electrical-load-forecasting",
    "-p", str(DATA_DIR),
    "--unzip"
])

if result.returncode == 0:
    print("Download complete. Check data/ folder.")
    # List what we got
    for f in DATA_DIR.iterdir():
        print(f" - {f.name}")
else:
    print("Download failed. Check kaggle.json is in C:\\Users\\Administrator\\.kaggle\\")
    sys.exit(1)