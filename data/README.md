# Data

No images or masks are included. `reproduce.py` does not need them: it works from the stored per-image results.

## Split files (`splits/`)

Each folder holds the split, grouping and unit files of one dataset, at the path the pipeline expects inside that dataset's
folder (for example `BUSI/split/train.txt`, `COVID19/splits/train.txt`, `Kvasir/train.txt`). `splits/SPLITS.csv` lists every
file with its SHA-256. These are the values pinned in the pipeline's dataset profiles, and the pipeline stops if a file differs.

* `CVC-ClinicDB/sequence_split.csv` and `BUSI/near_duplicate_groups.csv` keep video sequences and near-duplicate images in one
  split.
* `units.csv` of PolypGen, BUS-BRA, BrEaST and BUS-UCLM defines the resampling unit of the bootstrap (sequence, patient or case).
* The fundus folders (`REFUGE-*`, `REFUGEval-*`, `DrishtiGS-*`, `RIMONEDL-*`) refer to the cropped fundus package described below.

The folder layout and image/mask naming the pipeline expects are described in
`../retrain/DATASET_ADAPTER_AND_REPRODUCTION.md` (section 1). Download each dataset from its official source (cited in the
paper), place it under that layout and add the split files from here.

## External test sets (`preparation/`)

PolypGen, BUS-BRA, BrEaST and BUS-UCLM (and MosMedData, checked for the CT extension) were audited with
`preparation/locked_set_check.py` before any model was run on them. Its exclusion rules were fixed before its first run. Each
report folder in `preparation/locked_sets/` holds `check.json`, `exclusions.csv`, `near_duplicate_pairs.csv` (against all
training and development data), `per_image_checks.csv` and `prepared_sha256.txt`, the SHA-256 of every prepared file.
`*_sha256_*.txt` are the checksums of the downloads. `preparation/locked_set_rebuild.py` rebuilds a prepared folder from the
raw download and the frozen report, and fails unless every file hash matches.

## Fundus package (`fundus/`, `preparation/prep_fundus.py`)

`prep_fundus.py` builds the fundus package from REFUGE, Drishti-GS1 and RIM-ONE DL: disc-centred crops of 512 px with a fixed
per-image shift. `fundus/manifest.json` lists the SHA-256 of every file of the package, and `fundus/meta/crop_info.csv` the crop
of every image. The crops of the test images are centred on the reference optic disc; the paper discusses what this implies
for the fundus results.

## Lesion sizes (`derived/mask_fraction.json`)

The foreground fraction of every ground-truth mask after the pipeline's preprocessing (352 px, bilinear, threshold 128), for
Kvasir-SEG, CVC-ClinicDB, CVC-ColonDB, ETIS-Larib, BUSI and STU. It was computed with `w3_lib.mask_sizes`, the function the
error analysis uses. With the masks available, set `MADDINO_SEEN_ROOT` and `MADDINO_UNSEEN_ROOT` to the dataset folders (the
expected sub-folders are listed in `w3_lib.MASKS`), and the analysis computes the fractions from the masks instead.

## Lung CT

The CT test set is the COVID-19 lung CT collection of the unseen benchmark (`splits/COVID19_2/test.txt`). Its composition
(which slices come from MosMedData and which overlap the training source) is in
`../study/analysis/covid19_2_composition_2026-11-02/covid19_2_composition.csv`, which `ct_analysis.py` reads.
