"""Small, testable affine geometry helpers shared by OpenCV preprocessing."""
from __future__ import annotations

import numpy as np


def transform_xywh_boxes(boxes: np.ndarray, matrix: np.ndarray, size: int) -> np.ndarray:
    """Transform xywh boxes by a 2x3 affine matrix, then clip to a square canvas."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes.copy()
    x, y, w, h = boxes.T
    corners = np.stack([np.stack([x,y],1), np.stack([x,y+h],1), np.stack([x+w,y],1), np.stack([x+w,y+h],1)], axis=1)
    homogeneous = np.concatenate([corners, np.ones((*corners.shape[:2],1), dtype=np.float32)], axis=2)
    moved = homogeneous @ np.asarray(matrix, dtype=np.float32).T
    result = np.stack([moved[:,:,0].min(1), moved[:,:,1].min(1), moved[:,:,0].max(1), moved[:,:,1].max(1)], axis=1)
    result[:,[0,2]] = result[:,[0,2]].clip(0,size)
    result[:,[1,3]] = result[:,[1,3]].clip(0,size)
    valid = (result[:,2] > result[:,0]) & (result[:,3] > result[:,1])
    kept = result[valid]
    kept[:,2:] -= kept[:,:2]
    return kept.astype(np.float32, copy=False)
