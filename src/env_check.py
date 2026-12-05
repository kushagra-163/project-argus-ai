"""
src/env_check.py
Module 1 — Workspace & Environment Initialization.
Checks directory structure and device capabilities.
"""
import os
import sys
import platform
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = [
    "dataset_prototype/images/train",
    "dataset_prototype/images/val",
    "dataset_prototype/labels/train",
    "dataset_prototype/labels/val",
    "dataset_production/images/train",
    "dataset_production/images/val",
    "dataset_production/labels/train",
    "dataset_production/labels/val",
    "weights/baseline",
    "weights/prototype",
    "weights/production",
    "configs",
    "src/data",
    "src/training",
    "src/evaluation",
    "src/inference",
    "src/deployment",
    "engine",
    "logs/training",
    "logs/runtime",
    "exports",
]

def check_directory_structure(project_root: Path) -> list[str]:
    errors = []
    for rel_path in REQUIRED_DIRS:
        full_path = project_root / rel_path
        if not full_path.exists():
            errors.append(f"MISSING directory: {full_path}")
            continue
        if not full_path.is_dir():
            errors.append(f"NOT A DIRECTORY: {full_path}")
            continue
    return errors

def main():
    print("==================================================")
    print("PROJECT ARGUS — SYSTEM CHECK")
    print("==================================================")
    print(f"Python version : {platform.python_version()}")
    print(f"Platform       : {platform.platform()}")
    print(f"Project root   : {PROJECT_ROOT}\n")

    # 1. Check folders
    errors = check_directory_structure(PROJECT_ROOT)
    if errors:
        for err in errors:
            print(f" [FAIL] {err}")
        print("\nFolder structure is NOT complete.")
        sys.exit(1)
    else:
        print(" [PASS] Folder structure checks out completely!")

    # 2. Check imports
    print("\nChecking Package Imports...")
    try:
        import torch
        print(f" [PASS] PyTorch is installed: version {torch.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"        CUDA (GPU acceleration) available: {cuda_avail}")
        if cuda_avail:
            print(f"        Using GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print(" [FAIL] PyTorch is NOT installed yet.")

    try:
        import cv2
        print(f" [PASS] OpenCV is installed: version {cv2.__version__}")
    except ImportError:
        print(" [FAIL] OpenCV is NOT installed yet.")

    try:
        import ultralytics
        print(f" [PASS] Ultralytics (YOLO) is installed: version {ultralytics.__version__}")
    except ImportError:
        print(" [FAIL] Ultralytics is NOT installed yet.")

    print("\nTo install missing packages, run: pip install -r requirements.txt")

if __name__ == "__main__":
    main()