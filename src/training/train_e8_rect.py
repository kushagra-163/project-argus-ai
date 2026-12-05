from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(r"D:\project_argus")
DATA = ROOT / "data.yaml"
RUN_NAME = "severstal_yolov8m_e8_rect"

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Missing dataset config: {DATA}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; stopping before training.")

    # Start from pretrained YOLOv8m, not E5/E7.
    model = YOLO("yolov8m.pt")

    model.train(
        data=str(DATA),
        epochs=50,
        batch=8,
        imgsz=640,
        rect=True,
        device=0,
        workers=0,
        patience=20,
        project=str(ROOT / "runs" / "detect"),
        name=RUN_NAME,
        exist_ok=False,
        pretrained=True,
        seed=7,
        deterministic=True,
        val=True,
        plots=True,
        save=True,
        verbose=True,
    )

if __name__ == "__main__":
    main()
