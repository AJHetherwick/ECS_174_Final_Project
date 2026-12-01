"""One-command runner for the HOG+SVM baseline

Steps: install missing requirements -> build splits.json -> train -> evaluate on dev -> (--final) evaluate on test.
It just calls the existing scripts, so nothing else needs to change.

"""
import argparse
import importlib.util
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# import name -> pip name (used only to decide whether `pip install -r requirements.txt` is needed)
REQUIRED = {"numpy": "numpy", "scipy": "scipy", "PIL": "pillow", "skimage": "scikit-image",
            "sklearn": "scikit-learn", "joblib": "joblib", "tqdm": "tqdm", "pycocotools": "pycocotools"}


def run(cmd, step):
    print(f"\n=== {step} ===\n$ {' '.join(map(str, cmd))}", flush=True)
    t = time.time()
    subprocess.run([str(c) for c in cmd], cwd=HERE, check=True)
    print(f"--- {step} done in {(time.time() - t) / 60:.1f} min", flush=True)


def ensure_requirements():
    missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        missing_list = ", ".join(missing)
        run([sys.executable, "-m", "pip", "install", "-r", HERE / "requirements.txt"],
            f"installing requirements (missing: {missing_list})")
    else:
        print("requirements already installed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco_root", required=True,
                    help="folder with annotations/, and train2017/ + val2017/ (or data/train2017 + data/val2017)")
    ap.add_argument("--yolo_dir", default=None, help="existing YOLO dataset (images/train, dev, test); "
                    "if given, splits.json is built from it so all models use identical images")
    ap.add_argument("--out_dir", default="hog_outputs", help="where splits, model, detections and metrics go")
    ap.add_argument("--train_args", default="--max_pos 100000 --neg_images 2000",
                    help="extra args for train.py, as one quoted string")
    ap.add_argument("--eval_args", default="", help="extra args for detect_eval.py, as one quoted string")
    ap.add_argument("--final", action="store_true", help="also score the TEST split (do this once, at the very end)")
    ap.add_argument("--retrain", action="store_true", help="retrain even if the model file already exists")
    ap.add_argument("--rebuild_splits", action="store_true", help="rebuild splits.json even if it exists")
    ap.add_argument("--skip_install", action="store_true", help="never try to pip install anything")
    args = ap.parse_args()

    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    coco_root = str(Path(args.coco_root).resolve())
    splits, model = out / "splits.json", out / "hog_svm_models.joblib"
    py = sys.executable

    if not args.skip_install:
        ensure_requirements()

    # 1) splits
    if splits.exists() and not args.rebuild_splits:
        print(f"using existing {splits} (use --rebuild_splits to redo)")
    elif args.yolo_dir:
        run([py, "splits_from_yolo.py", "--yolo_dir", Path(args.yolo_dir).resolve(),
             "--coco_root", coco_root, "--out", splits], "splits from YOLO folders")
    else:
        run([py, "prepare_splits.py", "--coco_root", coco_root, "--out", splits], "splits from full COCO")

    # 2) train
    if model.exists() and not args.retrain:
        print(f"using existing {model} (use --retrain to redo)")
    else:
        run([py, "train.py", "--coco_root", coco_root, "--splits", splits, "--out", model,
             *shlex.split(args.train_args)], "training")

    # 3) evaluate
    for split in ["dev"] + (["test"] if args.final else []):
        run([py, "detect_eval.py", "--coco_root", coco_root, "--splits", splits, "--split", split,
             "--models", model, "--out", out / f"dets_hog_{split}.json",
             "--metrics_out", out / f"metrics_hog_{split}.json", *shlex.split(args.eval_args)],
            f"evaluating on {split}")

    print(f"\nAll done. Outputs in {out}")
    if not args.final:
        print("Dev only. When finished tuning, rerun with --final to score the test split (once).")


if __name__ == "__main__":
    main()
