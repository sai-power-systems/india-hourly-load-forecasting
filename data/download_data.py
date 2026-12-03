# Download via Kaggle API
# 1. pip install kaggle
# 2. Put kaggle.json in ~/.kaggle/ (Kaggle > Account > Create New Token)
# 3. Run: python data/download_data.py
import subprocess, sys
try:
    subprocess.run(["kaggle","datasets","download","-d","shubhamvashisht/hourly-load-india-electrical-load-forecasting","-p","data","--unzip"], check=True)
    print("Download complete. Check data/ folder.")
except FileNotFoundError:
    print("Kaggle CLI not found. Run: pip install kaggle")
    sys.exit(1)
except subprocess.CalledProcessError:
    print("Download failed. Check kaggle.json and dataset URL.")
    sys.exit(1)
