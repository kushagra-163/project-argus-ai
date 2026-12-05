import argparse
import random
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset_prototype"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-images", required=True)
    parser.add_argument("--source-labels", required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()
    
    print("=" * 60)
    print("PROJECT ARGUS — Dataset Splitter (Recursive)")
    print("=" * 60)
    
    src_img = Path(args.source_images)
    src_lbl = Path(args.source_labels)
    
    pairs = []
    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
    
    # Using rglob to scan inside class sub-folders recursively
    for img in src_img.rglob("*"):
        if img.suffix.lower() in VALID_EXTS:
            if img.stem == "crazing_240":
                continue
            # Labels are inside the flat root label directory
            lbl = src_lbl / f"{img.stem}.txt"
            if lbl.exists():
                pairs.append((img, lbl))
            
    if not pairs:
        print("[FATAL] Zero valid image-label pairs found! Double check path structures.")
        return 1
        
    random.seed(42)
    random.shuffle(pairs)
    
    val_size = int(len(pairs) * args.val_ratio)
    val_pairs = pairs[:val_size]
    train_pairs = pairs[val_size:]
    
    # Nuke old directories to prevent corrupt overlay states
    if DATASET_ROOT.exists():
        shutil.rmtree(DATASET_ROOT / "images", ignore_errors=True)
        shutil.rmtree(DATASET_ROOT / "labels", ignore_errors=True)
        
    for split, data in [("train", train_pairs), ("val", val_pairs)]:
        img_dst = DATASET_ROOT / "images" / split
        lbl_dst = DATASET_ROOT / "labels" / split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)
        
        for img, lbl in data:
            shutil.copy2(img, img_dst / img.name)
            shutil.copy2(lbl, lbl_dst / lbl.name)
        print(f"[OK] Distributed {len(data)} items to {split}")
        
    print("[PASS] Dataset successfully split and structured for YOLOv8.")
    return 0

if __name__ == "__main__":
    sys.exit(main())