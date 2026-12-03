# COCO 8k Animal Detection — Ablation Results
 
YOLO11s fine-tuned on an 8k-image COCO 2017 subset (10 animal classes), 30 epochs per run.
All runs use the same validation set: **1,016 images, 2,666 instances**.
 
- **P / R**: precision / recall at the max-F1 confidence threshold (Ultralytics val)
- **mAP50**: AP at IoU ≥ 0.5, averaged over classes
- **mAP50-95**: AP averaged over IoU 0.50:0.05:0.95 (Ultralytics)
- **COCO AP**: official COCO AP@[.5:.95] from pycocotools (101-point interpolation, max 100 dets/image)
- `—` = not recorded for that run
 
## Runs
 
| Run | Image size | Augmentation | Train time | P | R | mAP50 | mAP50-95 | COCO AP |
|---|---|---|---|---|---|---|---|---|
| `s_finetune_960` | 960 | none | 52 min | 0.809 | 0.703 | 0.774 | 0.578 | 0.561 |
| `s_finetune_1280` | 1280 | none | 139 min | 0.799 | 0.735 | 0.795 | 0.573 | 0.555 |
| `s_960_birdaug` | 960 | bird scale/copy-paste | 56 min | 0.838 | 0.699 | 0.780 | 0.573 | 0.553 |
 
`m_finetune_960` (larger backbone) crashed during training and has no results.
 
## s_finetune_960 — baseline (960 px)
 
| Class | Images | Instances | P | R | mAP50 | mAP50-95 | COCO AP |
|---|---|---|---|---|---|---|---|
| **all** | 1016 | 2666 | 0.809 | 0.703 | 0.774 | 0.578 | 0.561 |
| bird | 125 | 427 | 0.685 | 0.383 | 0.474 | 0.309 | 0.311 |
| cat | 184 | 202 | 0.854 | 0.822 | 0.876 | 0.650 | — |
| dog | 177 | 218 | 0.756 | 0.716 | 0.763 | 0.595 | — |
| horse | 128 | 272 | 0.804 | 0.707 | 0.770 | 0.567 | — |
| sheep | 65 | 354 | 0.740 | 0.637 | 0.715 | 0.489 | — |
| cow | 87 | 372 | 0.781 | 0.618 | 0.733 | 0.530 | — |
| elephant | 89 | 252 | 0.801 | 0.786 | 0.833 | 0.624 | — |
| bear | 49 | 71 | 0.868 | 0.775 | 0.796 | 0.640 | — |
| zebra | 85 | 266 | 0.905 | 0.771 | 0.880 | 0.674 | — |
| giraffe | 101 | 232 | 0.900 | 0.819 | 0.903 | 0.701 | — |
 
Per-class COCO AP was only recorded for `all` and `bird` in this run.
 
## s_finetune_1280 — higher resolution (1280 px)
 
| Class | Images | Instances | P | R | mAP50 | mAP50-95 | COCO AP |
|---|---|---|---|---|---|---|---|
| **all** | 1016 | 2666 | 0.799 | 0.735 | 0.795 | 0.573 | 0.555 |
| bird | 125 | 427 | 0.604 | 0.468 | 0.517 | 0.334 | 0.348 |
| cat | 184 | 202 | 0.798 | 0.822 | 0.861 | 0.574 | 0.557 |
| dog | 177 | 218 | 0.754 | 0.733 | 0.769 | 0.571 | 0.551 |
| horse | 128 | 272 | 0.818 | 0.724 | 0.790 | 0.574 | 0.561 |
| sheep | 65 | 354 | 0.779 | 0.681 | 0.748 | 0.515 | 0.515 |
| cow | 87 | 372 | 0.748 | 0.710 | 0.768 | 0.567 | 0.563 |
| elephant | 89 | 252 | 0.766 | 0.804 | 0.809 | 0.576 | 0.562 |
| bear | 49 | 71 | 0.918 | 0.785 | 0.877 | 0.671 | 0.582 |
| zebra | 85 | 266 | 0.879 | 0.805 | 0.892 | 0.679 | 0.651 |
| giraffe | 101 | 232 | 0.922 | 0.820 | 0.915 | 0.671 | 0.659 |
 
## s_960_birdaug — 960 px + bird augmentation
 
| Class | Images | Instances | P | R | mAP50 | mAP50-95 | COCO AP |
|---|---|---|---|---|---|---|---|
| **all** | 1016 | 2666 | 0.838 | 0.699 | 0.780 | 0.573 | 0.553 |
| bird | 125 | 427 | 0.729 | 0.396 | 0.488 | 0.322 | 0.324 |
| cat | 184 | 202 | 0.871 | 0.842 | 0.889 | 0.644 | 0.602 |
| dog | 177 | 218 | 0.799 | 0.683 | 0.753 | 0.571 | 0.540 |
| horse | 128 | 272 | 0.845 | 0.688 | 0.794 | 0.583 | 0.562 |
| sheep | 65 | 354 | 0.745 | 0.624 | 0.691 | 0.474 | 0.467 |
| cow | 87 | 372 | 0.811 | 0.648 | 0.757 | 0.555 | 0.534 |
| elephant | 89 | 252 | 0.796 | 0.794 | 0.821 | 0.596 | 0.586 |
| bear | 49 | 71 | 0.944 | 0.711 | 0.823 | 0.628 | 0.595 |
| zebra | 85 | 266 | 0.889 | 0.785 | 0.888 | 0.679 | 0.658 |
| giraffe | 101 | 232 | 0.955 | 0.818 | 0.901 | 0.674 | 0.661 |
 
## Bird and counting metrics
 
| Run | Bird mAP50-95 | Bird COCO AP | Count MAE (all classes) | Bird count MAE | Exact counts |
|---|---|---|---|---|---|
| `s_finetune_960` | 0.309 | 0.311 | 0.071 | 0.126 | 0.641 |
| `s_finetune_1280` | 0.334 | 0.348 | 0.066 | 0.133 | 0.641 |
| `s_960_birdaug` | 0.322 | 0.324 | 0.069 | 0.122 | 0.650 |
| Pretrained only (no fine-tuning) | — | — | 0.056 | 0.108 | — |
 
Count MAE = mean absolute difference between predicted and true object count per image (lower is better).
 
## Combined (long format)
 
One row per run × class, for merging into a larger results table.
 
| run | img_size | augmentation | dataset | class | images | instances | P | R | mAP50 | mAP50-95 | COCO_AP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s_finetune_960 | 960 | none | coco_8k | all | 1016 | 2666 | 0.809 | 0.703 | 0.774 | 0.578 | 0.561 |
| s_finetune_960 | 960 | none | coco_8k | bird | 125 | 427 | 0.685 | 0.383 | 0.474 | 0.309 | 0.311 |
| s_finetune_960 | 960 | none | coco_8k | cat | 184 | 202 | 0.854 | 0.822 | 0.876 | 0.650 | — |
| s_finetune_960 | 960 | none | coco_8k | dog | 177 | 218 | 0.756 | 0.716 | 0.763 | 0.595 | — |
| s_finetune_960 | 960 | none | coco_8k | horse | 128 | 272 | 0.804 | 0.707 | 0.770 | 0.567 | — |
| s_finetune_960 | 960 | none | coco_8k | sheep | 65 | 354 | 0.740 | 0.637 | 0.715 | 0.489 | — |
| s_finetune_960 | 960 | none | coco_8k | cow | 87 | 372 | 0.781 | 0.618 | 0.733 | 0.530 | — |
| s_finetune_960 | 960 | none | coco_8k | elephant | 89 | 252 | 0.801 | 0.786 | 0.833 | 0.624 | — |
| s_finetune_960 | 960 | none | coco_8k | bear | 49 | 71 | 0.868 | 0.775 | 0.796 | 0.640 | — |
| s_finetune_960 | 960 | none | coco_8k | zebra | 85 | 266 | 0.905 | 0.771 | 0.880 | 0.674 | — |
| s_finetune_960 | 960 | none | coco_8k | giraffe | 101 | 232 | 0.900 | 0.819 | 0.903 | 0.701 | — |
| s_finetune_1280 | 1280 | none | coco_8k | all | 1016 | 2666 | 0.799 | 0.735 | 0.795 | 0.573 | 0.555 |
| s_finetune_1280 | 1280 | none | coco_8k | bird | 125 | 427 | 0.604 | 0.468 | 0.517 | 0.334 | 0.348 |
| s_finetune_1280 | 1280 | none | coco_8k | cat | 184 | 202 | 0.798 | 0.822 | 0.861 | 0.574 | 0.557 |
| s_finetune_1280 | 1280 | none | coco_8k | dog | 177 | 218 | 0.754 | 0.733 | 0.769 | 0.571 | 0.551 |
| s_finetune_1280 | 1280 | none | coco_8k | horse | 128 | 272 | 0.818 | 0.724 | 0.790 | 0.574 | 0.561 |
| s_finetune_1280 | 1280 | none | coco_8k | sheep | 65 | 354 | 0.779 | 0.681 | 0.748 | 0.515 | 0.515 |
| s_finetune_1280 | 1280 | none | coco_8k | cow | 87 | 372 | 0.748 | 0.710 | 0.768 | 0.567 | 0.563 |
| s_finetune_1280 | 1280 | none | coco_8k | elephant | 89 | 252 | 0.766 | 0.804 | 0.809 | 0.576 | 0.562 |
| s_finetune_1280 | 1280 | none | coco_8k | bear | 49 | 71 | 0.918 | 0.785 | 0.877 | 0.671 | 0.582 |
| s_finetune_1280 | 1280 | none | coco_8k | zebra | 85 | 266 | 0.879 | 0.805 | 0.892 | 0.679 | 0.651 |
| s_finetune_1280 | 1280 | none | coco_8k | giraffe | 101 | 232 | 0.922 | 0.820 | 0.915 | 0.671 | 0.659 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | all | 1016 | 2666 | 0.838 | 0.699 | 0.780 | 0.573 | 0.553 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | bird | 125 | 427 | 0.729 | 0.396 | 0.488 | 0.322 | 0.324 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | cat | 184 | 202 | 0.871 | 0.842 | 0.889 | 0.644 | 0.602 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | dog | 177 | 218 | 0.799 | 0.683 | 0.753 | 0.571 | 0.540 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | horse | 128 | 272 | 0.845 | 0.688 | 0.794 | 0.583 | 0.562 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | sheep | 65 | 354 | 0.745 | 0.624 | 0.691 | 0.474 | 0.467 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | cow | 87 | 372 | 0.811 | 0.648 | 0.757 | 0.555 | 0.534 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | elephant | 89 | 252 | 0.796 | 0.794 | 0.821 | 0.596 | 0.586 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | bear | 49 | 71 | 0.944 | 0.711 | 0.823 | 0.628 | 0.595 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | zebra | 85 | 266 | 0.889 | 0.785 | 0.888 | 0.679 | 0.658 |
| s_960_birdaug | 960 | bird scale/copy-paste | coco_8k | giraffe | 101 | 232 | 0.955 | 0.818 | 0.901 | 0.674 | 0.661 |
 
<details>
<summary>Same data as CSV</summary>
 
```csv
run,img_size,augmentation,dataset,class,images,instances,P,R,mAP50,mAP50_95,COCO_AP
s_finetune_960,960,none,coco_8k,all,1016,2666,0.809,0.703,0.774,0.578,0.561
s_finetune_960,960,none,coco_8k,bird,125,427,0.685,0.383,0.474,0.309,0.311
s_finetune_960,960,none,coco_8k,cat,184,202,0.854,0.822,0.876,0.650,
s_finetune_960,960,none,coco_8k,dog,177,218,0.756,0.716,0.763,0.595,
s_finetune_960,960,none,coco_8k,horse,128,272,0.804,0.707,0.770,0.567,
s_finetune_960,960,none,coco_8k,sheep,65,354,0.740,0.637,0.715,0.489,
s_finetune_960,960,none,coco_8k,cow,87,372,0.781,0.618,0.733,0.530,
s_finetune_960,960,none,coco_8k,elephant,89,252,0.801,0.786,0.833,0.624,
s_finetune_960,960,none,coco_8k,bear,49,71,0.868,0.775,0.796,0.640,
s_finetune_960,960,none,coco_8k,zebra,85,266,0.905,0.771,0.880,0.674,
s_finetune_960,960,none,coco_8k,giraffe,101,232,0.900,0.819,0.903,0.701,
s_finetune_1280,1280,none,coco_8k,all,1016,2666,0.799,0.735,0.795,0.573,0.555
s_finetune_1280,1280,none,coco_8k,bird,125,427,0.604,0.468,0.517,0.334,0.348
s_finetune_1280,1280,none,coco_8k,cat,184,202,0.798,0.822,0.861,0.574,0.557
s_finetune_1280,1280,none,coco_8k,dog,177,218,0.754,0.733,0.769,0.571,0.551
s_finetune_1280,1280,none,coco_8k,horse,128,272,0.818,0.724,0.790,0.574,0.561
s_finetune_1280,1280,none,coco_8k,sheep,65,354,0.779,0.681,0.748,0.515,0.515
s_finetune_1280,1280,none,coco_8k,cow,87,372,0.748,0.710,0.768,0.567,0.563
s_finetune_1280,1280,none,coco_8k,elephant,89,252,0.766,0.804,0.809,0.576,0.562
s_finetune_1280,1280,none,coco_8k,bear,49,71,0.918,0.785,0.877,0.671,0.582
s_finetune_1280,1280,none,coco_8k,zebra,85,266,0.879,0.805,0.892,0.679,0.651
s_finetune_1280,1280,none,coco_8k,giraffe,101,232,0.922,0.820,0.915,0.671,0.659
s_960_birdaug,960,bird scale/copy-paste,coco_8k,all,1016,2666,0.838,0.699,0.780,0.573,0.553
s_960_birdaug,960,bird scale/copy-paste,coco_8k,bird,125,427,0.729,0.396,0.488,0.322,0.324
s_960_birdaug,960,bird scale/copy-paste,coco_8k,cat,184,202,0.871,0.842,0.889,0.644,0.602
s_960_birdaug,960,bird scale/copy-paste,coco_8k,dog,177,218,0.799,0.683,0.753,0.571,0.540
s_960_birdaug,960,bird scale/copy-paste,coco_8k,horse,128,272,0.845,0.688,0.794,0.583,0.562
s_960_birdaug,960,bird scale/copy-paste,coco_8k,sheep,65,354,0.745,0.624,0.691,0.474,0.467
s_960_birdaug,960,bird scale/copy-paste,coco_8k,cow,87,372,0.811,0.648,0.757,0.555,0.534
s_960_birdaug,960,bird scale/copy-paste,coco_8k,elephant,89,252,0.796,0.794,0.821,0.596,0.586
s_960_birdaug,960,bird scale/copy-paste,coco_8k,bear,49,71,0.944,0.711,0.823,0.628,0.595
s_960_birdaug,960,bird scale/copy-paste,coco_8k,zebra,85,266,0.889,0.785,0.888,0.679,0.658
s_960_birdaug,960,bird scale/copy-paste,coco_8k,giraffe,101,232,0.955,0.818,0.901,0.674,0.661
```
 
</details>
 
---
 
## s_finetune_1280_24k — 1280 px on the full ~24k-image dataset
 
Same config as `s_finetune_1280` (YOLO11s, 1280 px, 30 epochs, no extra augmentation), trained on the full ~24k-image animal dataset instead of the 8k subset. Training time: ~5.3 hours. Evaluated on the **same 1,016-image validation set** as the 8k runs, so the numbers are directly comparable.
 
| Class | Images | Instances | P | R | mAP50 | mAP50-95 | COCO AP |
|---|---|---|---|---|---|---|---|
| **all** | 1016 | 2666 | 0.854 | 0.767 | 0.835 | 0.630 | 0.610 |
| bird | 125 | 427 | 0.767 | 0.466 | 0.573 | 0.383 | 0.387 |
| cat | 184 | 202 | 0.876 | 0.876 | 0.893 | 0.665 | 0.652 |
| dog | 177 | 218 | 0.800 | 0.780 | 0.823 | 0.646 | 0.624 |
| horse | 128 | 272 | 0.869 | 0.779 | 0.872 | 0.676 | 0.640 |
| sheep | 65 | 354 | 0.846 | 0.698 | 0.815 | 0.585 | 0.572 |
| cow | 87 | 372 | 0.810 | 0.726 | 0.807 | 0.604 | 0.589 |
| elephant | 89 | 252 | 0.787 | 0.848 | 0.831 | 0.605 | 0.599 |
| bear | 49 | 71 | 0.966 | 0.803 | 0.899 | 0.719 | 0.656 |
| zebra | 85 | 266 | 0.906 | 0.831 | 0.909 | 0.699 | 0.684 |
| giraffe | 101 | 232 | 0.911 | 0.862 | 0.926 | 0.722 | 0.701 |
 
### 8k vs 24k (1280 px)
 
| Metric | s_finetune_1280 (8k) | s_finetune_1280_24k | Change |
|---|---|---|---|
| COCO AP (all) | 0.555 | 0.610 | +0.055 |
| mAP50-95 (all) | 0.573 | 0.630 | +0.057 |
| mAP50 (all) | 0.795 | 0.835 | +0.040 |
| Bird COCO AP | 0.348 | 0.387 | +0.039 |
| Bird mAP50-95 | 0.334 | 0.383 | +0.049 |
| Bird recall | 0.468 | 0.466 | ≈ 0 |
| Count MAE (all classes) | 0.066 | 0.060 | −0.006 |
| Bird count MAE | 0.133 | 0.121 | −0.012 |
 
Bird count MAE is still higher than the pretrained-only baseline (0.108).
 
### Long-format rows (same columns as the combined table above)
 
| run | img_size | augmentation | dataset | class | images | instances | P | R | mAP50 | mAP50-95 | COCO_AP |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s_finetune_1280_24k | 1280 | none | coco_24k | all | 1016 | 2666 | 0.854 | 0.767 | 0.835 | 0.630 | 0.610 |
| s_finetune_1280_24k | 1280 | none | coco_24k | bird | 125 | 427 | 0.767 | 0.466 | 0.573 | 0.383 | 0.387 |
| s_finetune_1280_24k | 1280 | none | coco_24k | cat | 184 | 202 | 0.876 | 0.876 | 0.893 | 0.665 | 0.652 |
| s_finetune_1280_24k | 1280 | none | coco_24k | dog | 177 | 218 | 0.800 | 0.780 | 0.823 | 0.646 | 0.624 |
| s_finetune_1280_24k | 1280 | none | coco_24k | horse | 128 | 272 | 0.869 | 0.779 | 0.872 | 0.676 | 0.640 |
| s_finetune_1280_24k | 1280 | none | coco_24k | sheep | 65 | 354 | 0.846 | 0.698 | 0.815 | 0.585 | 0.572 |
| s_finetune_1280_24k | 1280 | none | coco_24k | cow | 87 | 372 | 0.810 | 0.726 | 0.807 | 0.604 | 0.589 |
| s_finetune_1280_24k | 1280 | none | coco_24k | elephant | 89 | 252 | 0.787 | 0.848 | 0.831 | 0.605 | 0.599 |
| s_finetune_1280_24k | 1280 | none | coco_24k | bear | 49 | 71 | 0.966 | 0.803 | 0.899 | 0.719 | 0.656 |
| s_finetune_1280_24k | 1280 | none | coco_24k | zebra | 85 | 266 | 0.906 | 0.831 | 0.909 | 0.699 | 0.684 |
| s_finetune_1280_24k | 1280 | none | coco_24k | giraffe | 101 | 232 | 0.911 | 0.862 | 0.926 | 0.722 | 0.701 |
 
<details>
<summary>Same rows as CSV (no header — append to the CSV above)</summary>
 
```csv
s_finetune_1280_24k,1280,none,coco_24k,all,1016,2666,0.854,0.767,0.835,0.630,0.610
s_finetune_1280_24k,1280,none,coco_24k,bird,125,427,0.767,0.466,0.573,0.383,0.387
s_finetune_1280_24k,1280,none,coco_24k,cat,184,202,0.876,0.876,0.893,0.665,0.652
s_finetune_1280_24k,1280,none,coco_24k,dog,177,218,0.800,0.780,0.823,0.646,0.624
s_finetune_1280_24k,1280,none,coco_24k,horse,128,272,0.869,0.779,0.872,0.676,0.640
s_finetune_1280_24k,1280,none,coco_24k,sheep,65,354,0.846,0.698,0.815,0.585,0.572
s_finetune_1280_24k,1280,none,coco_24k,cow,87,372,0.810,0.726,0.807,0.604,0.589
s_finetune_1280_24k,1280,none,coco_24k,elephant,89,252,0.787,0.848,0.831,0.605,0.599
s_finetune_1280_24k,1280,none,coco_24k,bear,49,71,0.966,0.803,0.899,0.719,0.656
s_finetune_1280_24k,1280,none,coco_24k,zebra,85,266,0.906,0.831,0.909,0.699,0.684
s_finetune_1280_24k,1280,none,coco_24k,giraffe,101,232,0.911,0.862,0.926,0.722,0.701
```
 
</details>
 
