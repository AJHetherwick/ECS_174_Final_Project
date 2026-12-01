"""Download the COCO data needed for the HOG+SVM baseline and write splits.json.

What it does
  1. downloads instances_train2017.json / instances_val2017.json if they are missing
  2. picks the SAME images as the teammates' YOLO build script (seed 42, 8000 train images from train2017,
     the animal images of val2017 shuffled and halved into dev / test, images with no usable box dropped)
  3. downloads ONLY those images (about 1.3 GB train + 160 MB val), skipping files you already have
  4. writes <out_dir>/splits.json   (run_all.py picks it up automatically)

Layout produced (what run_all.py expects):
  <data_dir>/annotations/instances_{train,val}2017.json
  <data_dir>/data/train2017/*.jpg      <data_dir>/data/val2017/*.jpg

Usage
  python get_data.py --data_dir C:/coco_data
  python run_all.py  --coco_root C:/coco_data          # same cwd, so hog_outputs/splits.json is found

If the counts it prints differ from the line your teammate's script printed ("train: N | dev: N | test: N"),
ask them for their splits.json (made with splits_from_yolo.py) and run:
  python get_data.py --data_dir C:/coco_data --splits_json their_splits.json

Tip: use a plain local folder (e.g. C:/coco_data), not OneDrive/Documents: syncing thousands of images is slow.
"""
import argparse
import json
import os
import random
import shutil
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pycocotools.coco import COCO
from tqdm import tqdm

from common import ANIMALS

ANN_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def download(url, dest, tries=4):
    """Download to dest (via a .part file so a crash never leaves a half-written image behind)."""
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(tmp, dest)
            return
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def ensure_annotations(data_dir):
    ann_dir = data_dir / "annotations"
    need = [f"instances_{s}2017.json" for s in ("train", "val")]
    if all((ann_dir / n).exists() for n in need):
        return
    ann_dir.mkdir(parents=True, exist_ok=True)
    zpath = data_dir / "annotations_trainval2017.zip"
    print("downloading annotations (~240 MB) ...")
    download(ANN_ZIP, zpath)
    with zipfile.ZipFile(zpath) as z:
        for n in need:
            with z.open(f"annotations/{n}") as src, open(ann_dir / n, "wb") as dst:
                shutil.copyfileobj(src, dst)
    zpath.unlink()


def load_coco(data_dir, split):
    return COCO(str(data_dir / "annotations" / f"instances_{split}2017.json"))


def animal_image_ids(coco):
    animal_cat_ids = sorted(coco.getCatIds(supNms=["animal"]))
    ids = set()
    for cid in animal_cat_ids:
        ids.update(coco.getImgIds(catIds=[cid]))
    return animal_cat_ids, sorted(ids)


def has_usable_box(coco, img_id, animal_cat_ids):
    """Same test the YOLO build script uses to decide whether an image is written out."""
    info = coco.imgs[img_id]
    W, H = info["width"], info["height"]
    for a in coco.loadAnns(coco.getAnnIds(imgIds=img_id, catIds=animal_cat_ids, iscrowd=False)):
        x, y, w, h = a["bbox"]
        x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x2 - x1 > 1 and y2 - y1 > 1:
            return True
    return False


def select_splits(train_coco, val_coco, n_train, seed):
    rng = random.Random(seed)                      # one rng, used in this order (train, then val)
    tr_cats, tr_ids = animal_image_ids(train_coco)
    rng.shuffle(tr_ids)
    va_cats, va_ids = animal_image_ids(val_coco)
    rng.shuffle(va_ids)
    half = len(va_ids) // 2
    keep = lambda coco, cats, ids: sorted(i for i in ids if has_usable_box(coco, i, cats))
    return {
        "train": keep(train_coco, tr_cats, tr_ids[:n_train]),
        "dev": keep(val_coco, va_cats, va_ids[:half]),
        "test": keep(val_coco, va_cats, va_ids[half:]),
    }, tr_cats


def download_images(coco, ids, out_dir, workers=16):
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [coco.imgs[i] for i in ids if not (out_dir / coco.imgs[i]["file_name"]).exists()]
    print(f"{out_dir.name}: {len(ids)} images needed, {len(todo)} to download")
    failed = []

    def fetch(img):
        try:
            download(img["coco_url"], out_dir / img["file_name"])
        except Exception as e:                      # keep going; report at the end
            failed.append((img["file_name"], str(e)))

    with ThreadPoolExecutor(workers) as ex:
        list(tqdm(ex.map(fetch, todo), total=len(todo)))
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="coco_data", help="where annotations/ and data/ will live")
    ap.add_argument("--out_dir", default="hog_outputs", help="where splits.json is written (same as run_all.py --out_dir)")
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits_json", default=None, help="use this splits.json (from a teammate) instead of re-deriving")
    ap.add_argument("--skip_download", action="store_true", help="only write splits.json; do not download images")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ensure_annotations(data_dir)
    train_coco, val_coco = load_coco(data_dir, "train"), load_coco(data_dir, "val")
    names = sorted(train_coco.cats[c]["name"] for c in train_coco.getCatIds(supNms=["animal"]))
    assert names == sorted(ANIMALS), f"unexpected animal classes: {names}"

    if args.splits_json:
        splits = json.load(open(args.splits_json))
        splits = {k: splits[k] for k in ("train", "dev", "test")}
    else:
        splits, _ = select_splits(train_coco, val_coco, args.n_train, args.seed)
    print(f"train: {len(splits['train'])} | dev: {len(splits['dev'])} | test: {len(splits['test'])} images")

    with open(out_dir / "splits.json", "w") as f:
        json.dump({"classes": ANIMALS, **{k: [int(i) for i in v] for k, v in splits.items()}}, f)
    print("wrote", out_dir / "splits.json")

    if not args.skip_download:
        failed = download_images(train_coco, splits["train"], data_dir / "data" / "train2017", args.workers)
        failed += download_images(val_coco, splits["dev"] + splits["test"], data_dir / "data" / "val2017", args.workers)
        if failed:
            print(f"\n{len(failed)} downloads failed (e.g. {failed[0]}). Re-run the same command to retry just those.")
            sys.exit(1)
    print(f"\nDone. Next:  python run_all.py --coco_root \"{data_dir}\" --out_dir \"{args.out_dir}\"")


if __name__ == "__main__":
    main()
