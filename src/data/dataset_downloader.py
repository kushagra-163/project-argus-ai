import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = PROJECT_ROOT / "dataset_prototype" / "_raw"
KAGGLE_DATASETS = ["kaustubhdikshit/neu-surface-defect-database"]

def verify_kaggle_cli_available():
    try:
        result = subprocess.run(["kaggle", "--version"], capture_output=True, text=True, timeout=15)
    except FileNotFoundError:
        print("[FATAL] 'kaggle' CLI not found. Run: pip install kaggle")
        sys.exit(1)
    if result.returncode != 0:
        print(f"[FATAL] kaggle CLI check failed: {result.stderr.strip()}")
        sys.exit(1)
    print(f"[OK] Kaggle CLI is ready: {result.stdout.strip()}")

def download_dataset(slug, target_dir):
    folder_name = slug.replace("/", "__")
    dataset_dir = target_dir / folder_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[DOWNLOAD] Fetching '{slug}'...")
    result = subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", str(dataset_dir)], capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        print(f"[FAIL] Download failed:\n{result.stderr.strip()}")
        raise RuntimeError("Download failed")
    
    zip_files = list(dataset_dir.glob("*.zip"))
    for zf in zip_files:
        print(f"[UNZIP] Extracting {zf.name}...")
        with zipfile.ZipFile(zf, "r") as archive:
            archive.extractall(dataset_dir)
        zf.unlink()
    return dataset_dir

def main():
    print("=" * 60)
    print("PROJECT ARGUS — Dataset Downloader")
    print("=" * 60)
    verify_kaggle_cli_available()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for slug in KAGGLE_DATASETS:
        download_dataset(slug, RAW_DIR)
    print("\n[PASS] Download and extraction complete.")
    return 0

if __name__ == "__main__":
    sys.exit(main())