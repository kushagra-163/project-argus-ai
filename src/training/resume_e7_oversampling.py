from pathlib import Path
from collections import Counter
import random

import torch
from torch.utils.data import WeightedRandomSampler
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

ROOT = Path(r"D:\project_argus")
DATA = ROOT / "data.yaml"
MODEL = "yolov8m.pt"
RUN_NAME = "severstal_yolov8m_e7"


class E7Trainer(DetectionTrainer):
    """Training-only weighted sampler for rare-class image exposure."""

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            raise RuntimeError("E7 weighted sampler supports single-GPU training only.")

        # Force a non-distributed loader; E7 is configured for one GPU.
        loader = super().get_dataloader(dataset_path, batch_size, -1, mode)

        if mode != "train":
            return loader

        dataset = loader.dataset
        image_weights = []

        for label in dataset.labels:
            classes = set(int(c) for c in label["cls"].reshape(-1).tolist())
            image_weights.append(2.0 if 1 in classes else 1.0)

        if not image_weights or len(image_weights) != len(dataset):
            raise RuntimeError("Could not align E7 weights with training images.")

        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(image_weights, dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
            generator=torch.Generator().manual_seed(7),
        )

        from ultralytics.data.build import InfiniteDataLoader

        new_loader = InfiniteDataLoader(
            dataset=dataset,
            batch_size=loader.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=loader.num_workers,
            collate_fn=loader.collate_fn,
            pin_memory=loader.pin_memory,
            drop_last=loader.drop_last,
            worker_init_fn=loader.worker_init_fn,
            generator=loader.generator,
        )

        rare_count = sum(1 for w in image_weights if w > 1)
        print(
            f"[E7] Train images={len(dataset)}, "
            f"Class-1-containing images={rare_count}, "
            f"weighted priority=2x"
        )
        return new_loader

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Missing dataset config: {DATA}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; stopping before training.")

    # E7 full experiment from pretrained YOLOv8m; separate from E5.
    model = YOLO(str(ROOT / "runs" / "detect" / RUN_NAME / "weights" / "last.pt"))
    model.train(
        trainer=E7Trainer,
        data=str(DATA),
        epochs=50,
        batch=8,
        imgsz=640,
        device=0,
        workers=0,
        patience=20,
        project=str(ROOT / "runs" / "detect"),
        name=RUN_NAME,
        resume=True,
        pretrained=True,
        seed=7,
        deterministic=True,
        val=True,
        plots=False,
        save=True,
        verbose=True,
    )


if __name__ == "__main__":
    main()





