"""
src/data/add_background_images.py

Project Argus — Background (Negative) Image Integration.
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset_prototype"
BACKGROUND_STAGING_DIR = DATASET_ROOT / "images" / "background"

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
RANDOM_SEED = 42
BG_PREFIX = "bg_"

# 1a. Synthetic steel texture generation
def generate_synthetic_steel_texture(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    base_gray = rng.integers(90, 130)
    texture = np.full((height, width), base_gray, dtype=np.float32)
    fine_noise = rng.normal(loc=0.0, scale=8.0, size=(height, width))
    texture += fine_noise

    low_res = rng.normal(loc=0.0, scale=12.0, size=(height // 20, width // 20)).astype(np.float32)
    blotchy = cv2.resize(low_res, (width, height), interpolation=cv2.INTER_CUBIC)
    texture += blotchy

    freq = rng.uniform(0.05, 0.15)
    phase = rng.uniform(0, 2 * np.pi)
    amplitude = rng.uniform(2.0, 5.0)
    row_indices = np.arange(height)
    line_pattern = amplitude * np.sin(freq * row_indices + phase)
    texture += line_pattern[:, np.newaxis]

    texture = np.clip(texture, 0, 255).astype(np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), sigmaX=0.6)
    texture_bgr = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)

    return texture_bgr

def generate_synthetic_batch(count: int, staging_dir: Path, imgsz: int = 640) -> list[Path]:
    rng = np.random.default_rng(RANDOM_SEED)
    generated_paths = []

    print(f"[SYNTHETIC] Generating {count} synthetic clean steel textures ({imgsz}x{imgsz})...")

    for i in range(count):
        texture = generate_synthetic_steel_texture(imgsz, imgsz, rng)
        filename = f"{BG_PREFIX}synth_{i:04d}.jpg"
        out_path = staging_dir / filename
        success = cv2.imwrite(str(out_path), texture, [cv2.IMWRITE_JPEG_QUALITY, 95])

        if not success:
            print(f"[WARN] Failed to write {out_path}")
            continue

        generated_paths.append(out_path)

    print(f"[OK] Generated {len(generated_paths)} synthetic images in {staging_dir}")
    return generated_paths

# 1b. Manual image collection
def collect_manual_images(staging_dir: Path) -> list[Path]:
    manual_images = [
        f for f in staging_dir.iterdir()
        if f.is_file()
        and f.suffix.lower() in VALID_IMAGE_EXTENSIONS
        and not f.name.startswith(BG_PREFIX)
    ]

    if manual_images:
        print(f"[MANUAL] Found {len(manual_images)} manually-added images in {staging_dir}")
    else:
        print(f"[MANUAL] No manually-added images found in {staging_dir}")

    return manual_images

def rename_manual_images_with_prefix(manual_images: list[Path]) -> list[Path]:
    renamed_paths = []
    for img_path in manual_images:
        new_name = f"{BG_PREFIX}manual_{img_path.stem}{img_path.suffix.lower()}"
        new_path = img_path.parent / new_name

        if new_path.exists():
            print(f"[WARN] Skipping rename for {img_path.name} — target {new_name} already exists.")
            renamed_paths.append(img_path)
            continue

        img_path.rename(new_path)
        renamed_paths.append(new_path)

    return renamed_paths

# 2. Split + copy into train/val, with matching empty labels
def split_background_images(images: list[Path], val_ratio: float) -> tuple[list[Path], list[Path]]:
    shuffled = images.copy()
    random.Random(RANDOM_SEED).shuffle(shuffled)

    val_count = int(len(shuffled) * val_ratio)
    val_set = shuffled[:val_count]
    train_set = shuffled[val_count:]

    return train_set, val_set

def integrate_background_split(images: list[Path], split_name: str) -> int:
    img_dest_dir = DATASET_ROOT / "images" / split_name
    label_dest_dir = DATASET_ROOT / "labels" / split_name

    integrated = 0
    for img_path in images:
        img_dest = img_dest_dir / img_path.name
        label_dest = label_dest_dir / f"{img_path.stem}.txt"

        if img_dest.exists():
            print(f"[WARN] Image already exists at destination, skipping: {img_dest}")
            continue

        shutil.copy2(img_path, img_dest)
        label_dest.touch()
        integrated += 1

    print(f"[OK] Integrated {integrated} background images into {split_name}/ with matching empty labels.")
    return integrated

# 3. Data integrity verification (full dataset)
def verify_full_dataset_integrity() -> bool:
    print("\n" + "=" * 70)
    print("FULL DATASET INTEGRITY CHECK")
    print("=" * 70)

    all_ok = True

    for split in ["train", "val"]:
        img_dir = DATASET_ROOT / "images" / split
        label_dir = DATASET_ROOT / "labels" / split

        image_stems = {
            f.stem for f in img_dir.iterdir()
            if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTENSIONS
        }
        label_stems = {
            f.stem for f in label_dir.iterdir()
            if f.is_file() and f.suffix.lower() == ".txt"
        }

        images_missing_labels = image_stems - label_stems
        labels_missing_images = label_stems - image_stems

        if images_missing_labels:
            all_ok = False
            print(f"[FAIL] {split}: {len(images_missing_labels)} image(s) have NO matching label file:")
            for stem in sorted(images_missing_labels)[:10]:
                print(f"    - {stem}")

        if labels_missing_images:
            all_ok = False
            print(f"[FAIL] {split}: {len(labels_missing_images)} label file(s) have NO matching image:")
            for stem in sorted(labels_missing_images)[:10]:
                print(f"    - {stem}")

        matched_stems = image_stems & label_stems
        background_count = 0
        defect_count = 0

        for stem in matched_stems:
            label_path = label_dir / f"{stem}.txt"
            content = label_path.read_text().strip()
            if content == "":
                background_count += 1
            else:
                defect_count += 1

        total = background_count + defect_count
        bg_pct = (background_count / total * 100) if total > 0 else 0.0

        print(f"\n[{split.upper()}] {total} total images | {defect_count} defect | {background_count} background ({bg_pct:.1f}% background)")

        if images_missing_labels or labels_missing_images:
            continue
        print(f"[PASS] {split}: all {total} images have exactly one matching label file.")

    print("\n" + "=" * 70)
    if all_ok:
        print("[PASS] Full dataset integrity verified. Safe to proceed to training.")
    else:
        print("[FAIL] Dataset integrity issues found. Fix before running Module 3 training.")
    print("=" * 70)

    return all_ok

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Project Argus — Add background (defect-free) images to the prototype dataset."
    )
    # Fixed the missing comma here:
    parser.add_argument(
        "--mode", type=str, choices=["synthetic", "manual", "both"], default="both",
        help="'synthetic' = auto-generate textures, 'manual' = use images you pasted, 'both' = do both"
    )
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    print("=" * 70)
    print("PROJECT ARGUS — Background Image Integration")
    print("=" * 70)

    if not (0.0 < args.val_ratio < 1.0):
        print(f"[FATAL] --val-ratio must be between 0 and 1, got {args.val_ratio}")
        return 1

    BACKGROUND_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    all_background_images: list[Path] = []

    if args.mode in ("synthetic", "both"):
        generated = generate_synthetic_batch(args.count, BACKGROUND_STAGING_DIR, args.imgsz)
        all_background_images.extend(generated)

    if args.mode in ("manual", "both"):
        manual_raw = collect_manual_images(BACKGROUND_STAGING_DIR)
        if manual_raw:
            manual_renamed = rename_manual_images_with_prefix(manual_raw)
            all_background_images.extend(manual_renamed)

    if not all_background_images:
        print(f"\n[FATAL] No background images available in {BACKGROUND_STAGING_DIR}.")
        return 1

    print(f"\n[INFO] Total background images to integrate: {len(all_background_images)}")

    train_imgs, val_imgs = split_background_images(all_background_images, args.val_ratio)
    train_integrated = integrate_background_split(train_imgs, "train")
    val_integrated = integrate_background_split(val_imgs, "val")

    if train_integrated == 0 and val_integrated == 0:
        print("\n[FATAL] No images were integrated. Aborting.")
        return 1

    integrity_ok = verify_full_dataset_integrity()

    if not integrity_ok:
        print("\n[FATAL] Integrity check failed. Fix errors.")
        return 1

    print("\n[SUCCESS] Background images integrated and verified.")
    return 0

if __name__ == "__main__":
    sys.exit(main())