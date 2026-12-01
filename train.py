"""Train one HOG + linear-SVM detector per animal class (with hard negative mining).

Example:
  python train.py --coco_root /content/coco --splits splits.json --out hog_svm_models.joblib
"""
import argparse
import json
import os
from collections import defaultdict

import joblib
import numpy as np
from joblib import Parallel, delayed
from pycocotools.coco import COCO
from sklearn.svm import LinearSVC
from tqdm import tqdm

from common import (ANIMALS, CELL, candidate_windows, crop_feature, hog_pyramid, image_dir,
                    load_gray, nms, window_blocks)


# ----------------------------------------------------------------------------- windows
def pick_window(anns, win_area):
    """Fixed window (h, w) in pixels for a class: median aspect ratio, fixed area, snapped to cells."""
    ar = np.median([a["bbox"][2] / a["bbox"][3] for a in anns if a["bbox"][3] > 0])
    ar = float(np.clip(ar, 0.5, 2.0))
    h = np.sqrt(win_area / ar)
    w = h * ar
    snap = lambda v: max(CELL * 5, int(round(v / CELL)) * CELL)
    return snap(h), snap(w)


# ----------------------------------------------------------------------------- workers
def pos_worker(path, items, wins, max_side):
    """Positive features (plus horizontal flips) for every (class, bbox) in one image."""
    img, scale = load_gray(path, max_side)
    H, W = img.shape
    out = []
    for cname, (x, y, w, h) in items:
        x1, y1 = max(0, int(round(x * scale))), max(0, int(round(y * scale)))
        x2, y2 = min(W, int(round((x + w) * scale))), min(H, int(round((y + h) * scale)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        patch = img[y1:y2, x1:x2]
        out.append((cname, crop_feature(patch, wins[cname])))
        out.append((cname, crop_feature(patch[:, ::-1], wins[cname])))
    return out


def neg_worker(path, absent, wins, models, max_side, scale_factor, n_random,
               mine_thr, mine_topk, seed):
    """Negative features from one image, for each class in `absent` (classes NOT in the image).

    models is None -> sample random windows (initial negatives).
    otherwise      -> hard negatives: highest-scoring windows (after NMS) of the current detector.
    """
    img, _ = load_gray(path, max_side)
    min_hw = (min(w[0] for w in wins.values()), min(w[1] for w in wins.values()))
    pyr = hog_pyramid(img, min_hw, scale_factor)
    rng = np.random.RandomState(seed)
    out = {}
    for c in absent:
        bh, bw = window_blocks(wins[c])
        feats = []
        if models is None:
            valid = [b for _, b in pyr if b.shape[0] >= bh and b.shape[1] >= bw]
            for _ in range(n_random if valid else 0):
                b = valid[rng.randint(len(valid))]
                r = rng.randint(b.shape[0] - bh + 1)
                col = rng.randint(b.shape[1] - bw + 1)
                feats.append(b[r:r + bh, col:col + bw].ravel())
        else:
            boxes, scores, idxs = candidate_windows(pyr, models[c], mine_thr)
            if len(scores):
                for k in nms(boxes, scores, 0.3)[:mine_topk]:
                    lvl, r, col = idxs[k]
                    feats.append(pyr[lvl][1][r:r + bh, col:col + bw].ravel())
        if feats:
            out[c] = np.stack(feats)
    return out


# ----------------------------------------------------------------------------- SVM
def fit_all(pos, neg, wins, C):
    models = {}
    for c in pos:
        P, N = np.stack(pos[c]), np.concatenate(neg[c])
        X = np.concatenate([P, N])
        y = np.concatenate([np.ones(len(P)), -np.ones(len(N))])
        clf = LinearSVC(C=C, dual="auto", max_iter=5000)
        clf.fit(X, y)
        models[c] = {"w": clf.coef_.ravel().astype(np.float32),
                     "b": float(clf.intercept_[0]), "win": wins[c]}
        print(f"  {c:9s} pos={len(P):5d} neg={len(N):6d} train_acc={clf.score(X, y):.3f}")
    return models


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_root", required=True)
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--out", default="hog_svm_models.joblib")
    ap.add_argument("--classes", nargs="+", default=ANIMALS)
    ap.add_argument("--max_side", type=int, default=320, help="downscale images so the long side <= this")
    ap.add_argument("--win_area", type=int, default=6400, help="window area in pixels (80x80)")
    ap.add_argument("--min_box", type=int, default=32, help="skip positives whose short side (after downscaling) is smaller")
    ap.add_argument("--max_pos", type=int, default=1500, help="max positive boxes per class")
    ap.add_argument("--neg_images", type=int, default=1200, help="animal images used for negatives")
    ap.add_argument("--extra_bg", type=int, default=300, help="non-animal train images added as pure background")
    ap.add_argument("--rand_per_image", type=int, default=6, help="random negative windows per image per class")
    ap.add_argument("--mine_rounds", type=int, default=2)
    ap.add_argument("--mine_images", type=int, default=800)
    ap.add_argument("--mine_thr", type=float, default=-1.0)
    ap.add_argument("--mine_topk", type=int, default=5, help="hard negatives kept per image per class per round")
    ap.add_argument("--scale_factor", type=float, default=1.2)
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--n_jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    splits = json.load(open(args.splits))
    train_ids = splits["train"]
    coco = COCO(os.path.join(args.coco_root, "annotations", "instances_train2017.json"))
    img_dir = image_dir(args.coco_root, "train")
    path_of = lambda i: os.path.join(img_dir, coco.imgs[i]["file_name"])

    # which classes are present in each image (crowd boxes count as present)
    present, anns_by_class = defaultdict(set), {}
    for c in args.classes:
        cid = coco.getCatIds(catNms=[c])[0]
        anns = coco.loadAnns(coco.getAnnIds(catIds=[cid], imgIds=train_ids))
        for a in anns:
            present[a["image_id"]].add(c)
        anns_by_class[c] = [a for a in anns if not a["iscrowd"]]

    # --- positives
    wins, pos_items = {}, defaultdict(list)       # pos_items: img_id -> [(class, bbox)]
    for c, anns in list(anns_by_class.items()):
        keep = []
        for a in anns:
            im = coco.imgs[a["image_id"]]
            sc = min(1.0, args.max_side / max(im["width"], im["height"]))
            if min(a["bbox"][2], a["bbox"][3]) * sc >= args.min_box:
                keep.append(a)
        if len(keep) < 10:
            print(f"[skip] {c}: only {len(keep)} usable positives")
            del anns_by_class[c]
            continue
        if len(keep) > args.max_pos:
            keep = [keep[i] for i in rng.choice(len(keep), args.max_pos, replace=False)]
        wins[c] = pick_window(keep, args.win_area)
        for a in keep:
            pos_items[a["image_id"]].append((c, a["bbox"]))
    classes = list(wins)
    print("windows (h, w):", wins)

    print("extracting positives ...")
    res = Parallel(n_jobs=args.n_jobs)(
        delayed(pos_worker)(path_of(i), items, wins, args.max_side)
        for i, items in tqdm(pos_items.items()))
    pos = {c: [] for c in classes}
    for r in res:
        for c, f in r:
            pos[c].append(f)

    # --- initial random negatives
    neg_imgs = [train_ids[k] for k in rng.choice(len(train_ids), min(args.neg_images, len(train_ids)), replace=False)]
    bg_imgs = []
    if args.extra_bg:       # pure-background images: must contain NO animal and must exist on disk
        all_animal = set()
        for cid in coco.getCatIds(catNms=ANIMALS):
            all_animal.update(coco.getImgIds(catIds=[cid]))
        other = [i for i in coco.getImgIds() if i not in all_animal and os.path.exists(path_of(i))]
        if other:
            bg_imgs = [other[k] for k in rng.choice(len(other), min(args.extra_bg, len(other)), replace=False)]
        else:
            print("[info] no non-animal images on disk -> skipping extra background images")
    neg_pool = neg_imgs + bg_imgs

    def run_negatives(img_ids, models, tag):
        jobs = []
        for n, i in enumerate(img_ids):
            absent = [c for c in classes if c not in present[i]]
            if absent:
                jobs.append((i, absent, n))
        res = Parallel(n_jobs=args.n_jobs)(
            delayed(neg_worker)(path_of(i), absent, wins, models, args.max_side, args.scale_factor,
                                args.rand_per_image, args.mine_thr, args.mine_topk,
                                args.seed * 100003 + n)
            for i, absent, n in tqdm(jobs, desc=tag))
        out = {c: [] for c in classes}
        for r in res:
            for c, f in r.items():
                out[c].append(f)
        return out

    neg = run_negatives(neg_pool, None, "random negatives")
    print("training (initial)")
    models = fit_all(pos, neg, wins, args.C)

    # --- hard negative mining
    for rnd in range(args.mine_rounds):
        mine_pool = [neg_pool[k] for k in rng.choice(len(neg_pool), min(args.mine_images, len(neg_pool)), replace=False)]
        hard = run_negatives(mine_pool, models, f"mining round {rnd + 1}")
        for c in classes:
            neg[c].extend(hard[c])
        print(f"training (after mining round {rnd + 1})")
        models = fit_all(pos, neg, wins, args.C)

    joblib.dump({"models": models, "config": vars(args)}, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
