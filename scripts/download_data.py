import os
import subprocess
import shutil
from pathlib import Path

DATA_DIR = Path("data/raw")
os.makedirs(DATA_DIR, exist_ok=True)

def download_mimic_cxr():
    print("Downloading MIMIC-CXR-JPG...")
    url = "https://physionet.org/files/mimic-cxr-jpg/2.0.0/"
    cmd = f"wget -O mimic_cxr_jpg.zip {url} && unzip mimic_cxr_jpg.zip -d {DATA_DIR}"
    subprocess.run(cmd, shell=True, check=True)
    print("✅ MIMIC-CXR-JPG downloaded.")

def download_mpii():
    print("Downloading MPII Human Pose...")
    url = "http://datasets.d2.mpi-inf.mpg.de/pose-track/Posetrack2018.tar.gz"
    cmd = f"wget -O mpii.tar.gz {url} && tar -xzf mpii.tar.gz -C {DATA_DIR}"
    subprocess.run(cmd, shell=True, check=True)
    print("✅ MPII downloaded.")

if __name__ == "__main__":
    download_mimic_cxr()
    download_mpii()