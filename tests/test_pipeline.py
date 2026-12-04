import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import cv2
import torch

from coco_utils import validate_coco
from dataset import CocoDetectionDataset
from geometry import transform_xywh_boxes
from llm_auditor import PersistentVectorStore, audit_small_boxes, average_box_area, class_imbalance
from train import GridDetector, detection_loss


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def coco(self):
        return {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}], "categories": [{"id": 1, "name": "robot"}], "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40], "area": 1200, "iscrowd": 0}]}

    def test_coco_valid(self):
        validate_coco(self.coco())

    def test_opencv_dataset_resize_and_target(self):
        cv2.imwrite(str(self.root / "a.jpg"), np.zeros((100, 100, 3), dtype=np.uint8))
        annotation = self.root / "annotations.json"
        annotation.write_text(json.dumps(self.coco()), encoding="utf-8")
        image, target = CocoDetectionDataset(annotation, self.root, size=50)[0]
        self.assertEqual(tuple(image.shape), (3, 50, 50))
        np.testing.assert_allclose(target["boxes"].numpy(), [[5, 10, 20, 30]])

    def test_detector_forward_and_backward(self):
        model = GridDetector(grid=2)
        images = torch.randn(1, 3, 64, 64)
        targets = [{"boxes": torch.tensor([[10., 12., 38., 42.]]), "labels": torch.tensor([1])}]
        output = model(images)
        self.assertEqual(tuple(output.shape), (1, 5, 2, 2))
        loss = detection_loss(output, targets, grid=2, size=64, device=torch.device("cpu"))
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_affine_box_geometry(self):
        boxes = np.array([[10, 20, 30, 40]], dtype=np.float32)
        scale = np.array([[.5, 0, 0], [0, .5, 0]], dtype=np.float32)
        np.testing.assert_allclose(transform_xywh_boxes(boxes, scale, 50), [[5, 10, 15, 20]])
        flip = np.array([[-1, 0, 100], [0, 1, 0]], dtype=np.float32)
        np.testing.assert_allclose(transform_xywh_boxes(boxes, flip, 100), [[60, 20, 30, 40]])

    def test_python_audits(self):
        path = self.root / "annotations.json"; path.write_text(json.dumps(self.coco()))
        self.assertEqual(average_box_area(path)["mean_pixels"], 1200)
        self.assertEqual(class_imbalance(path)["counts"], {"robot": 1})
        self.assertEqual(audit_small_boxes(path, fraction=.2)["suspicious_count"], 1)

    def test_persistent_vector_search(self):
        db = self.root / "vectors.sqlite3"
        store = PersistentVectorStore(db)
        store.upsert(["a", "b"], ["robot annotation", "training loss"], [[1, 0], [0, 1]])
        self.assertEqual(store.query([.9, .1], 1), ["robot annotation"])
        reopened = PersistentVectorStore(db)
        self.assertEqual(reopened.count(), 2)

    def test_rejects_invalid_geometry(self):
        data = self.coco(); data["annotations"][0]["bbox"] = [10, 20, 0, 40]
        with self.assertRaises(AssertionError): validate_coco(data)


if __name__ == "__main__": unittest.main()
