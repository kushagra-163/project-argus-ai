import argparse
import sys
import time
import shutil
from datetime import datetime
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BASELINE_WEIGHTS = PROJECT_ROOT / "weights" / "baseline" / "yolov8n.pt"
DATA_CONFIG = PROJECT_ROOT / "configs" / "prototype.yaml"
PROTOTYPE_WEIGHTS_DIR = PROJECT_ROOT / "weights" / "prototype"
LOGS_DIR = PROJECT_ROOT / "logs" / "training"

ULTRALYTICS_RUN_NAME = "argus_prototype"

# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------

def verify_prerequisites() -> None:
    """
    Hard-fails immediately if anything this script depends on is missing.
    """
    errors = []

    if not BASELINE_WEIGHTS.exists():
        errors.append(
            f"Baseline weights not found at {BASELINE_WEIGHTS}. "
            f"Run the baseline weights download command first."
        )

    if not DATA_CONFIG.exists():
        errors.append(
            f"Dataset config not found at {DATA_CONFIG}. "
            f"Copying your dataset.yaml to configs/prototype.yaml is required."
        )

    train_images = PROJECT_ROOT / "dataset_prototype" / "images" / "train"
    val_images = PROJECT_ROOT / "dataset_prototype" / "images" / "val"

    if not train_images.exists() or not any(train_images.iterdir()):
        errors.append(f"Training images folder is missing or empty: {train_images}")

    if not val_images.exists() or not any(val_images.iterdir()):
        errors.append(f"Validation images folder is missing or empty: {val_images}")

    if errors:
        print("[FATAL] Cannot start training — prerequisites not met:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print("[OK] All prerequisites verified. Proceeding to training.")


def resolve_device(requested_device: str) -> str:
    """
    Resolves CPU/GPU selection.
    """
    if requested_device == "auto":
        if torch.cuda.is_available():
            device = "0"
            print(f"[DEVICE] CUDA available — training on GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = "cpu"
            print("[DEVICE] CUDA not available — training on CPU.")
        return device

    if requested_device == "cpu":
        print("[DEVICE] Forcing CPU training (user override).")
        return "cpu"

    if not torch.cuda.is_available():
        print(f"[WARN] GPU '{requested_device}' requested but CUDA is unavailable. Falling back to CPU.")
        return "cpu"

    print(f"[DEVICE] Training on requested GPU index: {requested_device}")
    return requested_device


# ---------------------------------------------------------------------------
# Monitoring Callbacks
# ---------------------------------------------------------------------------

class TrainingMonitor:
    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.epoch_start_time = None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "w") as f:
            f.write(f"Project Argus — Module 3 Training Log\n")
            f.write(f"Started: {datetime.now().isoformat()}\n")
            f.write("=" * 70 + "\n")

    def _log(self, message: str) -> None:
        with open(self.log_path, "a") as f:
            f.write(message + "\n")
        print(message)

    def on_train_epoch_start(self, trainer) -> None:
        self.epoch_start_time = time.time()

    def on_train_epoch_end(self, trainer) -> None:
        epoch_duration = time.time() - self.epoch_start_time if self.epoch_start_time else 0.0

        mem_info = "N/A (CPU mode)"
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            peak = torch.cuda.max_memory_allocated() / 1e9
            mem_info = f"allocated={allocated:.2f}GB reserved={reserved:.2f}GB peak={peak:.2f}GB"

        epoch_num = getattr(trainer, "epoch", "?")
        self._log(
            f"[EPOCH {epoch_num}] duration={epoch_duration:.1f}s | GPU memory: {mem_info}"
        )

        if epoch_duration > 300:
            self._log(
                f"  [WARN] Epoch {epoch_num} took unusually long ({epoch_duration:.1f}s). "
                f"Possible data loader bottleneck — check disk I/O."
            )

    def on_train_end(self, trainer) -> None:
        self._log("=" * 70)
        self._log(f"Training finished: {datetime.now().isoformat()}")
        if torch.cuda.is_available():
            self._log(f"Peak GPU memory used: {torch.cuda.max_memory_allocated() / 1e9:.2f}GB")


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def run_training(epochs: int, batch: int, imgsz: int, device: str, workers: int) -> Path:
    model = YOLO(str(BASELINE_WEIGHTS))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"prototype_run_{timestamp}.log"
    monitor = TrainingMonitor(log_path)

    model.add_callback("on_train_epoch_start", monitor.on_train_epoch_start)
    model.add_callback("on_train_epoch_end", monitor.on_train_epoch_end)
    model.add_callback("on_train_end", monitor.on_train_end)

    print(f"\n[TRAIN] Starting training: epochs={epochs}, batch={batch}, imgsz={imgsz}, device={device}")
    print(f"[TRAIN] Data config: {DATA_CONFIG}")
    print(f"[TRAIN] Logging to: {log_path}\n")

    results = model.train(
        data=str(DATA_CONFIG),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=workers,
        project=str(PROJECT_ROOT / "runs"),
        name=ULTRALYTICS_RUN_NAME,
        exist_ok=True,
        patience=50,
        verbose=True,
        pretrained=True,
    )

    run_dir = PROJECT_ROOT / "runs" / ULTRALYTICS_RUN_NAME
    best_pt = run_dir / "weights" / "best.pt"

    if not best_pt.exists():
        raise RuntimeError(f"Training completed but best.pt was not produced: {best_pt}")

    return run_dir


def relocate_outputs(run_dir: Path) -> None:
    PROTOTYPE_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    src_best = run_dir / "weights" / "best.pt"
    src_last = run_dir / "weights" / "last.pt"
    src_results = run_dir / "results.csv"

    dst_best = PROTOTYPE_WEIGHTS_DIR / "best.pt"
    dst_last = PROTOTYPE_WEIGHTS_DIR / "last.pt"
    dst_results = PROTOTYPE_WEIGHTS_DIR / "results.csv"

    shutil.copy2(src_best, dst_best)
    print(f"[OK] Copied best.pt -> {dst_best}")

    if src_last.exists():
        shutil.copy2(src_last, dst_last)
        print(f"[OK] Copied last.pt -> {dst_last}")

    if src_results.exists():
        shutil.copy2(src_results, dst_results)
        print(f"[OK] Copied results.csv -> {dst_results}")


def verify_checkpoint(checkpoint_path: Path) -> bool:
    print("\n" + "=" * 70)
    print("CHECKPOINT VERIFICATION")
    print("=" * 70)

    if not checkpoint_path.exists():
        print(f"[FAIL] Checkpoint does not exist: {checkpoint_path}")
        return False

    size_mb = checkpoint_path.stat().st_size / 1e6
    print(f"[INFO] Checkpoint size: {size_mb:.2f} MB")

    if size_mb < 1.0:
        print("[FAIL] Checkpoint file is suspiciously small.")
        return False

    try:
        test_model = YOLO(str(checkpoint_path))
        num_classes = len(test_model.names)
        print(f"[OK] Checkpoint loads successfully. Model reports {num_classes} classes: {test_model.names}")
    except Exception as exc:
        print(f"[FAIL] Checkpoint failed to load: {exc}")
        return False

    print("[PASS] Checkpoint verified and ready for Module 4 evaluation.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Project Argus — Module 3: YOLOv8 Prototype Training")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', or GPU index")
    parser.add_argument("--workers", type=int, default=4, help="Data loader workers")
    args = parser.parse_args()

    print("=" * 70)
    print("PROJECT ARGUS — Module 3: YOLOv8 Prototype Training")
    print("=" * 70)

    verify_prerequisites()
    device = resolve_device(args.device)

    try:
        run_dir = run_training(
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=device,
            workers=args.workers,
        )
    except Exception as exc:
        print(f"\n[FATAL] Training failed: {exc}")
        return 1

    relocate_outputs(run_dir)
    checkpoint_ok = verify_checkpoint(PROTOTYPE_WEIGHTS_DIR / "best.pt")

    if not checkpoint_ok:
        print("\n[FATAL] Checkpoint verification failed.")
        return 1

    print("\n[SUCCESS] Module 3 complete. best.pt is verified and ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())