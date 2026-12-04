"""COCO reader and geometry-safe OpenCV augmentations for detection."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from geometry import transform_xywh_boxes


class CocoDetectionDataset(Dataset):
    def __init__(self, annotation_file: str | Path, image_root: str | Path, size: int = 384, augment: bool = False):
        self.coco = json.loads(Path(annotation_file).read_text(encoding="utf-8"))
        self.root, self.size, self.augment = Path(image_root), size, augment
        self.images = self.coco["images"]
        self.by_image: dict[int, list[dict]] = {im["id"]: [] for im in self.images}
        for ann in self.coco["annotations"]:
            self.by_image[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        info = self.images[index]
        img = cv2.imread(str(self.root / info["file_name"]))
        if img is None:
            raise FileNotFoundError(self.root / info["file_name"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        boxes = np.array([a["bbox"] for a in self.by_image[info["id"]]], dtype=np.float32).reshape(-1, 4)
        labels = np.ones(len(boxes), dtype=np.int64)
        # Resize coordinates exactly with the image.
        sx, sy = self.size / w, self.size / h
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        boxes[:, [0, 2]] *= sx
        boxes[:, [1, 3]] *= sy
        boxes[:, 2] += boxes[:, 0]
        boxes[:, 3] += boxes[:, 1]
        if self.augment:
            angle = random.uniform(-12, 12)
            scale = random.uniform(0.92, 1.08)
            tx = random.uniform(-0.04, 0.04) * self.size
            ty = random.uniform(-0.04, 0.04) * self.size
            mat = cv2.getRotationMatrix2D((self.size/2, self.size/2), angle, scale)
            mat[:, 2] += [tx, ty]
            img = cv2.warpAffine(img, mat, (self.size, self.size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            if len(boxes):
                affine_boxes = boxes.copy()
                affine_boxes[:, 2:] -= affine_boxes[:, :2]
                boxes = transform_xywh_boxes(affine_boxes, mat, self.size)
                boxes[:, 2:] += boxes[:, :2]
                valid = (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
                boxes, labels = boxes[valid], labels[valid]
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
                if len(boxes):
                    x1 = self.size - boxes[:, 2].copy()
                    boxes[:, 2] = self.size - boxes[:, 0]
                    boxes[:, 0] = x1
        # ImageNet-style normalization without a pretrained backbone.
        img = img.astype(np.float32) / 255.0
        img = (img - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32), "labels": torch.as_tensor(labels, dtype=torch.int64), "image_id": torch.tensor([info["id"]])}
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), target


def collate_detection(batch):
    images, targets = zip(*batch)
    return torch.stack(images), list(targets)
