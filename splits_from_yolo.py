"""Build splits.json from an EXISTING YOLO dataset folder, so the HOG+SVM baseline uses exactly the
same train / dev / test images as the YOLO models.

  python splits_from_yolo.py --yolo_dir /path/to/yolo_animals --coco_root /path/to/coco_data --out splits.json
"""
import argparse
import json
import os

from pycocotools.coco import COCO

from common import ANIMALS


def ids_in(folder):
    ids = []
    for f in os.listdir(folder):
        stem, ext = os.path.splitext(f)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if not stem.isdigit():
            raise ValueError(f"{f}: file names must be numeric COCO image ids")
        ids.append(int(stem))
    return sorted(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo_dir", required=True)
    ap.add_argument("--coco_root", default=None, help="optional: verify ids exist in the COCO annotation files")
    ap.add_argument("--out", default="splits.json")
    args = ap.parse_args()

    splits = {k: ids_in(os.path.join(args.yolo_dir, "images", k)) for k in ("train", "dev", "test")}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        both = set(splits[a]) & set(splits[b])
        assert not both, f"{a} and {b} share {len(both)} images"

    if args.coco_root:
        for key, ann_split in (("train", "train"), ("dev", "val"), ("test", "val")):
            coco = COCO(os.path.join(args.coco_root, "annotations", f"instances_{ann_split}2017.json"))
            missing = [i for i in splits[key] if i not in coco.imgs]
            assert not missing, f"{key}: {len(missing)} ids are not in {ann_split}2017 (e.g. {missing[:3]})"
        print("verified: train ids are in train2017; dev/test ids are in val2017")

    with open(args.out, "w") as f:
        json.dump({"classes": ANIMALS, **splits}, f)
    print({k: len(v) for k, v in splits.items()}, "->", args.out)


if __name__ == "__main__":
    main()
