import argparse
import sys
from pathlib import Path

def run_validation(images_dir, labels_dir, num_classes):
    img_files = list(Path(images_dir).rglob("*"))
    valid_imgs = [f for f in img_files if f.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]]
    errors = []
    
    for img in valid_imgs:
        lbl = Path(labels_dir) / f"{img.stem}.txt"
        if not lbl.exists():
            errors.append(f"Missing label for {img.name}")
            continue
        content = lbl.read_text().strip()
        if not content:
            continue
        for line_num, line in enumerate(content.splitlines(), 1):
            parts = line.strip().split()
            if len(parts) != 5:
                errors.append(f"{lbl.name}:{line_num} - Shape mismatch")
                continue
            try:
                cid = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                if cid < 0 or cid >= num_classes:
                    errors.append(f"{lbl.name}:{line_num} - Class ID out of range")
                for c in coords:
                    if not (0.0 <= c <= 1.0):
                        errors.append(f"{lbl.name}:{line_num} - Coordinates out of bounds")
            except ValueError:
                errors.append(f"{lbl.name}:{line_num} - Non-numeric data")
    return len(valid_imgs), errors

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--num-classes", type=int, default=3)
    args = parser.parse_args()
    
    print("=" * 60)
    print("PROJECT ARGUS — Dataset Validator")
    print("=" * 60)
    
    total, errors = run_validation(args.images_dir, args.labels_dir, args.num_classes)
    print(f"Checked {total} pairs. Errors found: {len(errors)}")
    if errors:
        for e in errors[:10]: print(f"  [FAIL] {e}")
        return 1
    print("[PASS] All annotations valid.")
    return 0

if __name__ == "__main__":
    sys.exit(main())