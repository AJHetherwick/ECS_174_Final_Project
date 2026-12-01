"""Run the trained HOG+SVM detectors on dev/test images and score them with pycocotools.

"""
import argparse
import contextlib
import io
import json
import os

import joblib
import numpy as np
from joblib import Parallel, delayed
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from common import detect, hog_pyramid, image_dir, load_gray


def det_worker(img_id, path, models, max_side, scale_factor, thr, nms_iou, topk):
    img, cap_scale = load_gray(path, max_side)
    min_hw = (min(m["win"][0] for m in models.values()), min(m["win"][1] for m in models.values()))
    pyr = hog_pyramid(img, min_hw, scale_factor)
    return img_id, detect(pyr, models, cap_scale, thr, nms_iou, topk)


def run_detection(coco, img_ids, img_dir, bundle, cat_ids, args):
    models, cfg = bundle["models"], bundle["config"]
    max_side = args.max_side or cfg["max_side"]
    scale_factor = args.scale_factor or cfg["scale_factor"]
    res = Parallel(n_jobs=args.n_jobs)(
        delayed(det_worker)(i, os.path.join(img_dir, coco.imgs[i]["file_name"]), models,
                            max_side, scale_factor, args.thr, args.nms_iou, args.topk)
        for i in tqdm(img_ids, desc="detecting"))
    dets = []
    for img_id, found in res:
        W, H = coco.imgs[img_id]["width"], coco.imgs[img_id]["height"]
        for cname, (x1, y1, x2, y2), score in found:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            if x2 > x1 and y2 > y1:
                dets.append({"image_id": int(img_id), "category_id": int(cat_ids[cname]),
                             "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                             "score": float(score)})
    return dets


def evaluate(coco, dets, img_ids, cat_ids):
    """Standard COCO bbox evaluation restricted to the given images and categories."""
    if not dets:
        print("no detections -> all APs are 0")
        return {"mAP50_95": 0.0, "mAP50": 0.0, "per_class_AP50": {c: 0.0 for c in cat_ids}}
    dt = coco.loadRes(dets)
    ev = COCOeval(coco, dt, "bbox")
    ev.params.imgIds = list(img_ids)
    ev.params.catIds = list(cat_ids.values())
    ev.evaluate(); ev.accumulate(); ev.summarize()

    id_to_name = {v: k for k, v in cat_ids.items()}
    prec = ev.eval["precision"]                       # [IoU, recall, class, area, maxDets]
    per_class = {}
    for k, cid in enumerate(ev.params.catIds):        # pycocotools sorts catIds internally
        p = prec[0, :, k, 0, -1]                      # IoU=0.50, area=all, maxDets=100
        p = p[p > -1]
        per_class[id_to_name[cid]] = float(p.mean()) if p.size else float("nan")
    return {"mAP50_95": float(ev.stats[0]), "mAP50": float(ev.stats[1]), "per_class_AP50": per_class}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_root", required=True)
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--split", choices=["dev", "test"], default="dev",
                    help="use dev while tuning; use test ONCE for final numbers")
    ap.add_argument("--models", default="hog_svm_models.joblib")
    ap.add_argument("--out", default=None, help="where to write the detections json")
    ap.add_argument("--eval_only", default=None, help="skip detection; evaluate this detections json")
    ap.add_argument("--metrics_out", default=None)
    ap.add_argument("--thr", type=float, default=-1.0, help="min SVM score kept (low = better recall for AP)")
    ap.add_argument("--nms_iou", type=float, default=0.3)
    ap.add_argument("--topk", type=int, default=20, help="max detections per class per image")
    ap.add_argument("--max_side", type=int, default=None)
    ap.add_argument("--scale_factor", type=float, default=None)
    ap.add_argument("--n_jobs", type=int, default=-1)
    args = ap.parse_args()

    splits = json.load(open(args.splits))
    img_ids = splits[args.split]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(os.path.join(args.coco_root, "annotations", "instances_val2017.json"))
    cat_ids = {c: coco.getCatIds(catNms=[c])[0] for c in splits["classes"]}

    if args.eval_only:
        dets = json.load(open(args.eval_only))
    else:
        bundle = joblib.load(args.models)
        dets = run_detection(coco, img_ids, image_dir(args.coco_root, "val"), bundle, cat_ids, args)
        out = args.out or f"dets_hog_{args.split}.json"
        json.dump(dets, open(out, "w"))
        print(f"{len(dets)} detections -> {out}")

    metrics = evaluate(coco, dets, img_ids, cat_ids)
    print(f"\n{args.split}: mAP@[.5:.95]={metrics['mAP50_95']:.3f}  mAP@.5={metrics['mAP50']:.3f}")
    for c, v in metrics["per_class_AP50"].items():
        print(f"  {c:9s} AP@.5 = {v:.3f}")
    if args.metrics_out:
        json.dump(metrics, open(args.metrics_out, "w"), indent=2)


if __name__ == "__main__":
    main()
