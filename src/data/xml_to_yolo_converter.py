import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_BASE = PROJECT_ROOT / "dataset_prototype" / "_raw" / "kaustubhdikshit__neu-surface-defect-database" / "NEU-DET"

# Mapping defect text classes to index IDs (0, 1, 2)
CLASS_MAPPING = {
    "crazing": 0,
    "inclusion": 1,
    "patches": 1,       # merging complex defects into surrogate slots
    "pitted_surface": 2,
    "rolled-in_scale": 2,
    "scratches": 1
}

def convert_xml_to_txt(xml_dir, img_dir, output_label_dir):
    output_label_dir.mkdir(parents=True, exist_ok=True)
    xml_files = list(xml_dir.glob("*.xml"))
    
    if not xml_files:
        print(f"[WARN] No XML files found in {xml_dir}")
        return
        
    for xml_file in xml_files:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # Get image dimensions to normalize coordinates
        size = root.find("size")
        width = float(size.find("width").text)
        height = float(size.find("height").text)
        
        txt_filename = output_label_dir / f"{xml_file.stem}.txt"
        
        with open(txt_filename, "w") as f:
            for obj in root.findall("object"):
                cls_name = obj.find("name").text.lower()
                if cls_name not in CLASS_MAPPING:
                    continue
                class_id = CLASS_MAPPING[cls_name]
                
                bndbox = obj.find("bndbox")
                xmin = float(bndbox.find("xmin").text)
                ymin = float(bndbox.find("ymin").text)
                xmax = float(bndbox.find("xmax").text)
                ymax = float(bndbox.find("ymax").text)
                
                # Convert absolute coordinates to normalized YOLO format
                x_center = ((xmin + xmax) / 2.0) / width
                y_center = ((ymin + ymax) / 2.0) / height
                w = (xmax - xmin) / width
                h = (ymax - ymin) / height
                
                f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")

def main():
    print("=" * 60)
    print("PROJECT ARGUS — XML to YOLO Format Converter")
    print("=" * 60)
    
    # Process both train and validation pools from raw data
    for folder in ["train", "validation"]:
        xml_path = RAW_BASE / folder / "annotations"
        img_path = RAW_BASE / folder / "images"
        
        # Creating a uniform output labels directory alongside images
        out_labels = RAW_BASE / folder / "labels"
        
        print(f"[CONVERT] Transforming {folder} annotations...")
        convert_xml_to_txt(xml_path, img_path, out_labels)
        
    print("[PASS] XML datasets successfully converted to YOLO format.")
    return 0

if __name__ == "__main__":
    sys.exit(main())