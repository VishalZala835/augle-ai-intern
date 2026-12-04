"""Dependency-light COCO structure and geometry validation."""
from __future__ import annotations


def validate_coco(coco: dict) -> None:
    image_ids = {im["id"] for im in coco["images"]}
    category_ids = {cat["id"] for cat in coco["categories"]}
    assert len(image_ids) == len(coco["images"]), "duplicate image ids"
    assert len({a["id"] for a in coco["annotations"]}) == len(coco["annotations"]), "duplicate annotation ids"
    for im in coco["images"]:
        assert all(k in im for k in ("id", "file_name", "width", "height"))
        assert im["width"] > 0 and im["height"] > 0
    images_by_id = {im["id"]: im for im in coco["images"]}
    assert all("id" in c and "name" in c for c in coco["categories"])
    for a in coco["annotations"]:
        assert all(k in a for k in ("id", "image_id", "category_id", "bbox", "area", "iscrowd"))
        x, y, w, h = a["bbox"]
        assert a["image_id"] in image_ids and a["category_id"] in category_ids
        im = images_by_id[a["image_id"]]
        assert x >= 0 and y >= 0 and w > 0 and h > 0
        assert x+w <= im["width"]+1e-3 and y+h <= im["height"]+1e-3
        assert abs(a["area"] - w*h) < 1e-3
