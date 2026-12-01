"""Shared HOG / sliding-window utilities for the HOG+SVM baseline.

Design (a simplified DPM "root filter" detector, no deformable parts):
  * one linear SVM per animal class, trained on HOG features of a fixed-size window
  * the window shape (aspect ratio) is chosen per class from the training boxes
  * detection = HOG of an image pyramid, score every window position with the SVM,
    then greedy non-maximum suppression per class
"""
import os

import numpy as np
from PIL import Image
from skimage.feature import hog
from skimage.transform import resize

ANIMALS = ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]

CELL = 8                              # pixels per HOG cell
BLOCK = 2                             # cells per block side
ORIENT = 9                            # orientation bins
BLOCK_DIM = BLOCK * BLOCK * ORIENT    # 36 numbers per block


def image_dir(coco_root, split):
    """Folder with the {split}2017 images: <root>/<split>2017 or <root>/data/<split>2017."""
    for d in (os.path.join(coco_root, f"{split}2017"), os.path.join(coco_root, "data", f"{split}2017")):
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(f"no {split}2017 image folder under {coco_root}")


def load_gray(path, max_side):
    """Load an image as float32 grayscale in [0,1], downscaled so its long side <= max_side.

    Returns (image, scale) where scale maps ORIGINAL pixel coords -> returned image coords.
    """
    img = Image.open(path).convert("L")
    w, h = img.size
    scale = 1.0
    if max_side and max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0, scale


def hog_blocks(img):
    """HOG for a whole image as a grid of blocks: shape (n_block_rows, n_block_cols, 36)."""
    b = hog(img, orientations=ORIENT, pixels_per_cell=(CELL, CELL),
            cells_per_block=(BLOCK, BLOCK), block_norm="L2-Hys", feature_vector=False)
    return b.reshape(b.shape[0], b.shape[1], -1).astype(np.float32)


def window_blocks(win):
    """Number of block rows/cols covered by a window of win=(h, w) pixels."""
    return win[0] // CELL - BLOCK + 1, win[1] // CELL - BLOCK + 1


def crop_feature(patch, win):
    """Resize a grayscale patch to the window size and return its flat HOG feature."""
    patch = resize(np.ascontiguousarray(patch), win, anti_aliasing=True).astype(np.float32)
    return hog_blocks(patch).ravel()


def hog_pyramid(img, min_hw, scale_factor=1.2, start_scale=2.0):
    """List of (scale, hog_blocks) for progressively smaller copies of the image.

    A window of h x w pixels at pyramid scale s corresponds to an h/s x w/s region of `img`.
    Stops when the image is smaller than the smallest window (min_hw).
    """
    pyr = []
    s = start_scale
    H, W = img.shape
    while True:
        h, w = int(round(H * s)), int(round(W * s))
        if h < min_hw[0] or w < min_hw[1]:
            break
        cur = img if s == 1.0 else resize(img, (h, w), anti_aliasing=(s < 1)).astype(np.float32)
        pyr.append((s, hog_blocks(cur)))
        s /= scale_factor
    return pyr


def score_blocks(blocks, w, b, bh, bw):
    """Linear-SVM score for every window position of a block grid.

    Equivalent to w . blocks[r:r+bh, c:c+bw].ravel() + b for all (r, c), but vectorised.
    Returns a (rows, cols) array or None if the grid is smaller than the window.
    """
    R, C, _ = blocks.shape
    Ro, Co = R - bh + 1, C - bw + 1
    if Ro <= 0 or Co <= 0:
        return None
    W = w.reshape(bh, bw, BLOCK_DIM)
    s = np.full((Ro, Co), b, dtype=np.float32)
    for i in range(bh):
        for j in range(bw):
            s += blocks[i:i + Ro, j:j + Co] @ W[i, j]
    return s


def nms(boxes, scores, iou_thr):
    """Greedy non-maximum suppression. boxes: (N,4) as x1,y1,x2,y2. Returns kept indices."""
    order = np.argsort(-scores)
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        if rest.size == 0:
            break
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def candidate_windows(pyr, m, thr, per_level_top=300):
    """All windows scoring above thr for one class model.

    Returns (boxes_xyxy in the coordinates of the image the pyramid was built from,
             scores, (level, row, col) index array).
    """
    wh, ww = m["win"]
    bh, bw = window_blocks(m["win"])
    boxes, scores, idxs = [], [], []
    for lvl, (s, blocks) in enumerate(pyr):
        sc = score_blocks(blocks, m["w"], m["b"], bh, bw)
        if sc is None:
            continue
        rr, cc = np.nonzero(sc > thr)
        if rr.size == 0:
            continue
        vals = sc[rr, cc]
        if rr.size > per_level_top:
            top = np.argpartition(-vals, per_level_top)[:per_level_top]
            rr, cc, vals = rr[top], cc[top], vals[top]
        x1 = cc * CELL / s
        y1 = rr * CELL / s
        boxes.append(np.stack([x1, y1, x1 + ww / s, y1 + wh / s], axis=1))
        scores.append(vals)
        idxs.append(np.stack([np.full(rr.size, lvl), rr, cc], axis=1))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros((0, 3), dtype=int)
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(idxs)


def detect(pyr, models, cap_scale, thr=-1.0, nms_iou=0.3, topk=20):
    """Run every class model on one image pyramid.

    Returns a list of (class_name, [x1,y1,x2,y2] in ORIGINAL image coords, score).
    """
    out = []
    for cname, m in models.items():
        boxes, scores, _ = candidate_windows(pyr, m, thr)
        if len(scores) == 0:
            continue
        boxes = boxes / cap_scale
        for i in nms(boxes, scores, nms_iou)[:topk]:
            out.append((cname, boxes[i], float(scores[i])))
    return out
