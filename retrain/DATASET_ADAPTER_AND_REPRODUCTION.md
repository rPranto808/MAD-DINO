# Datasets, the dataset adapter, and how to reproduce each reported experiment

## 1. The study's datasets

Every dataset the study used has a **profile** in `mad_dino.py` (`DATASET_PROFILES`, copied from the study pipeline). The profile fixes the folder layout, the colour rule (`RGB`, or `L` = grey replicated to three channels), the epoch budget, the split files with their **SHA-256**, the split sizes, the grouping unit that must not cross splits (patients, video sequences, near-duplicate groups), and notes. The notebook refuses a folder whose split files differ from the study's (`STRICT_SPLITS = True`).

| Role | Folder (profile key) | Dataset | Images | Root |
|---|---|---|---|---|
| source | `Updated_Kvaisr_seg` | Kvasir-SEG | 800 / 100 / 100 | SEEN |
| source | `BUSI_GT_MADG_seen` | BUSI (near-duplicate-group-disjoint split) | 326 / 160 / 161 | SEEN |
| source | `ISIC2018_madgnet` | ISIC 2018 task 1 | 1,868 / 465 / 261 | SEEN |
| source | `REFUGE_OD`, `REFUGE_OC` | REFUGE train, optic disc / cup (crops, 512 px) | 256 / 64 / 80 | FUNDUS |
| development target | `cvc/PNG` | CVC-ClinicDB (all 612 images) | 612 | SEEN |
| unseen target | `cvc-300`, `CVC-ColonDB`, `ETIS-LaribPolypDB` | polyp test sets | 60, 380, 196 | UNSEEN |
| unseen target | `STU-Hospital-master` | STU breast ultrasound | 42 | UNSEEN |
| unseen target | `PH2` | PH2 dermoscopy | 200 | UNSEEN |
| unseen target | `REFUGEval_*`, `DrishtiGS_*`, `RIMONEDL_*` | REFUGE validation, Drishti-GS1, RIM-ONE DL (disc / cup) | 400, 101, 485 | FUNDUS |
| locked target | `PolypGen_locked`, `BUSBRA_locked` | PolypGen (6 centres), BUS-BRA (1,063 patients) | 1,409, 1,874 | LOCKED |

Each folder holds `images/`, `masks/` (same file stems; mask suffixes `''`, `_mask`, `_Segmentation`, `_segmentation`, `_gt`, `_lesion` are recognised) and its split files (`train.txt`, `val.txt`, `test.txt`; BUSI: `split/…`). The ISIC 2018 folder keeps the challenge's folder names. CVC-ClinicDB also needs `sequence_split.csv`, BUSI `near_duplicate_groups.csv`, and the locked sets `units.csv`. The SHA-256 of each of these files is in the profile.

**Rebuilding the folders from the public sources.** The images come from the public datasets (cited in the thesis, Chapter 3). The split and grouping files were made by the study; they are in `../data/splits/` of this repository. Download the public images, place them under the folder names above, add the study's split files, and run the notebook. Validation passes only if every file the profile pins is identical. The fundus package was prepared by the study's scripts (disc-centred crops with a fixed per-image shift, 512 px; records W6 b1–b4), and its `manifest.json` lists the SHA-256 of every file, which the notebook checks. The locked sets were prepared once (`../data/preparation/locked_set_check.py`); their prepared images are not redistributed.

## 2. Reproducing the reported experiments

| Reported result (thesis) | Cell [1] | Recorded MAD-DINO DSC × 100 (mean of 5 seeds) |
|---|---|---|
| Kvasir-SEG test; CVC-300, CVC-ColonDB, ETIS; CVC-ClinicDB (dev.) | `EXPERIMENT='kvasir'` | 93.99; 85.75, 76.46, 78.10; 87.80 |
| PolypGen (locked) | `EXPERIMENT='kvasir'`, `INCLUDE_LOCKED_SETS=True` | 82.94 |
| BUSI test; STU | `EXPERIMENT='busi'` | 76.52; 86.64 |
| BUS-BRA (locked) | `EXPERIMENT='busi'`, `INCLUDE_LOCKED_SETS=True` | 80.90 |
| ISIC 2018 test; PH2 | `EXPERIMENT='isic2018'` | 91.50; 92.45 |
| REFUGE test; REFUGE val., Drishti-GS1, RIM-ONE DL (disc) | `EXPERIMENT='refuge_od'` | 96.10; 93.85, 97.16, 77.95 |
| the same (cup) | `EXPERIMENT='refuge_oc'` | 88.37; 71.62, 78.25, 62.78 |

All values come from `reference_results.json`, which holds the per-seed values. REFUGE validation is reported without the 4 images that overlap the REFUGE training data (`V0187`, `V0258`, `V0313`, `V0353`). The notebook computes both conventions and compares with this one.

**Two levels of reproduction:**

1. **Exact (evaluation of the original checkpoints).** Attach the core package and set `MODE = 'evaluate'`, `EXPERIMENT = 'kvasir'` (or `'busi'`) and `CHECKPOINTS` = the five `best_model.pth` of `w3_checkpoints/results_v5/Kvasir__dino_lora__*` (or `BUSI__dino_lora__*`). On the same GPU type and software, inference is deterministic, so every seed should come out **EXACT** (within 0.01 DSC points). The study saw identical per-image values when the same checkpoints were re-evaluated in a later session (P3 check). Only the Kvasir-SEG and BUSI checkpoints were released; the ISIC 2018 and fundus checkpoints are not in the package.
2. **Close (retraining).** Set `MODE = 'train'` with the experiment's name. GPU training is not bit-deterministic, so each retrained seed is a new draw; the seed mean should be **CLOSE** to the recorded one. The tolerance is at least 1 DSC point, and larger where the recorded seeds differ more: RIM-ONE DL, for example, has a recorded seed SD of 4.7 points.

A **DIFFERENT** status is not hidden. The notebook prints the per-seed values, the selected epochs and validation DSC against the recorded ones, the image counts and the software and GPU differences, so the cause can be investigated.

## 3. The dataset adapter (your own data)

Set `EXPERIMENT = 'custom'` and describe the data in cell [1].

```python
CUSTOM_SOURCE = dict(
    name='MyDataset', modality='custom', kind='seen', path='/kaggle/input/my-dataset/MyDataset',
    # layout A: folders with matching file stems
    image_dir='images', mask_dir='masks', mask_suffixes=['', '_mask'],
    # layout B (instead of A): a CSV with columns image, mask [, split] [, id] [, group], paths relative to `path`
    manifest_csv=None,
    color='RGB',             # 'RGB', or 'L' for grey images (replicated to three channels, as the study did)
    mask_mode='original',    # 'original' = the study rule (grey mask, >= 128 after resizing; 0/1 masks are scaled)
                             # 'nonzero' = any non-zero pixel; 'label=K' = pixels equal to K; 'label>=K' = pixels >= K
    splits=None,             # {'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt'}: one image id per line
    auto_split=dict(val=0.1, test=0.1, seed=2026),   # used when splits is None and the manifest has no split column
    epochs=100)
CUSTOM_TARGETS = [dict(name='MyExternal', path='/kaggle/input/ext/MyExternal', image_dir='images', mask_dir='masks',
                       color='RGB', mask_mode='original', splits=None)]   # splits=None: every image is a test image
```

* The adapter builds a profile with the same fields as the study's and runs the same validation: every image has a mask, there are no duplicate ids and no overlap between splits, and a `group` column, if present, must not cross splits.
* An automatic split is seeded and written to `runs/<run>/splits/<dataset>/`, so it can be reused.
* Multi-class masks: choose the class with `mask_mode='label=K'`. Several classes can be merged with `label>=K`.
* Binary segmentation only: MAD-DINO has one output channel.
* Results on custom data are reported with the status **NO REFERENCE**, because the study recorded no result for them.

The adapter was tested locally with a manifest CSV and an automatic split (source), and with a folder layout using a mask suffix and grey images (target). See `validation/VALIDATION_REPORT.md`.
