"""
src/data/prepare_severstal_and_train.py

1. Parses Severstal train.csv RLE annotations.
2. Converts RLE masks to YOLO bounding boxes (0-indexed class IDs).
3. Splits images into train and val directories (80/20 train/val split).
4. Updates data.yaml with dataset paths and class labels.
5. Launches YOLOv8s training on CUDA device 0.
"""

import os
import sys
import glob
import shutil
import random
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from ultralytics import YOLO

# Setup paths
PROJECT_ROOT = Path("D:/project_argus")
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_CSV = DATA_DIR / "train.csv"
TRAIN_IMG_DIR = DATA_DIR / "train_images"

OUTPUT_DATASET_DIR = PROJECT_ROOT / "dataset"
IMAGES_TRAIN = OUTPUT_DATASET_DIR / "images" / "train"
IMAGES_VAL = OUTPUT_DATASET_DIR / "images" / "val"
LABELS_TRAIN = OUTPUT_DATASET_DIR / "labels" / "train"
LABELS_VAL = OUTPUT_DATASET_DIR / "labels" / "val"

DATA_YAML = PROJECT_ROOT / "data.yaml"

IMG_H, IMG_W = 256, 1600

def rle2mask(rle_str, shape=(256, 1600)):
    """Converts Severstal RLE string to 2D binary numpy mask (Fortran order)."""
    s = rle_str.split()
    starts = np.asarray(s[0::2], dtype=int) - 1
    lengths = np.asarray(s[1::2], dtype=int)
    ends = starts + lengths
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        mask[lo:hi] = 1
    return mask.reshape(shape, order='F')

def mask2yolo_bboxes(mask, class_id, min_area=10):
    """Finds contours in mask and converts them to normalized YOLO bounding boxes."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        
        # Normalize coordinates
        x_center = (x + w / 2.0) / IMG_W
        y_center = (y + h / 2.0) / IMG_H
        norm_w = w / IMG_W
        norm_h = h / IMG_H
        
        # Clip coordinates between 0 and 1
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))
        
        bboxes.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")
    return bboxes

def prepare_dataset():
    print("⏳ [1/4] Creating output directory structure...")
    for d in [IMAGES_TRAIN, IMAGES_VAL, LABELS_TRAIN, LABELS_VAL]:
        os.makedirs(d, exist_ok=True)

    print("⏳ [2/4] Parsing train.csv RLE annotations & converting to YOLO format...")
    df = pd.read_csv(TRAIN_CSV)
    image_annotations = {}

    for idx, row in df.iterrows():
        img_id = row['ImageId']
        class_id = int(row['ClassId']) - 1 # Convert 1..4 to 0..3
        rle = row['EncodedPixels']
        
        if pd.isna(rle) or not isinstance(rle, str) or len(rle.strip()) == 0:
            continue
            
        if img_id not in image_annotations:
            image_annotations[img_id] = []
            
        mask = rle2mask(rle, shape=(IMG_H, IMG_W))
        bboxes = mask2yolo_bboxes(mask, class_id)
        image_annotations[img_id].extend(bboxes)

    annotated_images = list(image_annotations.keys())
    all_disk_images = [os.path.basename(p) for p in glob.glob(str(TRAIN_IMG_DIR / "*.jpg"))]
    
    # Add a subset of background images (no defects) for balanced training
    background_images = list(set(all_disk_images) - set(annotated_images))
    random.seed(42)
    sample_bg_count = min(1000, len(background_images))
    selected_bg_images = random.sample(background_images, sample_bg_count)
    
    total_selected_images = annotated_images + selected_bg_images
    print(f"📊 Dataset Stats: {len(annotated_images)} defective images, {len(selected_bg_images)} background images. Total: {len(total_selected_images)}")

    # Split into train / val sets (80 / 20)
    random.seed(42)
    random.shuffle(total_selected_images)
    split_idx = int(len(total_selected_images) * 0.8)
    train_imgs = total_selected_images[:split_idx]
    val_imgs = total_selected_images[split_idx:]
    print(f"✂️ [3/4] Train set: {len(train_imgs)} images | Val set: {len(val_imgs)} images")

    def copy_and_write_labels(img_list, dest_img_dir, dest_lbl_dir):
        copied_count = 0
        for img_name in img_list:
            src_img = TRAIN_IMG_DIR / img_name
            if not src_img.exists():
                continue
            
            # Copy image file
            shutil.copy2(src_img, dest_img_dir / img_name)
            
            # Write label file (.txt)
            txt_name = os.path.splitext(img_name)[0] + ".txt"
            label_path = dest_lbl_dir / txt_name
            
            bboxes = image_annotations.get(img_name, [])
            with open(label_path, "w") as f:
                if bboxes:
                    f.write("\n".join(bboxes) + "\n")
            copied_count += 1
        return copied_count

    print("📁 Copying images and writing YOLO annotation files to train directory...")
    n_train = copy_and_write_labels(train_imgs, IMAGES_TRAIN, LABELS_TRAIN)
    print(f"✅ Processed {n_train} train items.")

    print("📁 Copying images and writing YOLO annotation files to val directory...")
    n_val = copy_and_write_labels(val_imgs, IMAGES_VAL, LABELS_VAL)
    print(f"✅ Processed {n_val} val items.")

    # Create/update data.yaml
    yaml_content = f"""path: D:/project_argus/dataset
train: images/train
val: images/val

nc: 4
names:
  0: Defect_Class_1
  1: Defect_Class_2
  2: Defect_Class_3
  3: Defect_Class_4
"""
    with open(DATA_YAML, "w") as f:
        f.write(yaml_content)
    print(f"📝 [4/4] Updated data.yaml at {DATA_YAML}")

def run_training():
    print("🚀 Starting YOLOv8s training on device 0 (workers=2)...")
    model = YOLO("yolov8s.pt")
    
    results = model.train(
        data=str(DATA_YAML),
        epochs=15,
        imgsz=640,
        batch=16,
        workers=2,
        device=0,
        project=str(PROJECT_ROOT / "runs" / "detect"),
        name="severstal_yolov8s",
        exist_ok=True,
    )
    print("🎉 YOLOv8s Training completed successfully!")

if __name__ == "__main__":
    if not (IMAGES_TRAIN.exists() and len(os.listdir(IMAGES_TRAIN)) > 100):
        prepare_dataset()
    else:
        print("✅ Dataset already prepared in D:/project_argus/dataset. Proceeding directly to training.")
    run_training()
