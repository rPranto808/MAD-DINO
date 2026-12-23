# ======================================================================================================================
# [1] CONFIGURATION — the only cell you edit
# ======================================================================================================================
# ---------------------------------------------------------------- what to run
MODE = 'train'                 # 'train'    : train MAD-DINO (one run per seed), then evaluate it automatically on the seen
                               #              test split and on every unseen dataset of the experiment
                               # 'evaluate' : evaluate finished MAD-DINO checkpoints (CHECKPOINTS below); no training
EXPERIMENT = 'kvasir'          # the five reported experiments:
                               #   'kvasir'    Kvasir-SEG -> CVC-300, CVC-ColonDB, ETIS, CVC-ClinicDB (dev.) [+ PolypGen, locked]
                               #   'busi'      BUSI       -> STU [+ BUS-BRA, locked]
                               #   'isic2018'  ISIC 2018  -> PH2
                               #   'refuge_od' REFUGE optic disc -> REFUGE validation, Drishti-GS1, RIM-ONE DL
                               #   'refuge_oc' REFUGE optic cup  -> REFUGE validation, Drishti-GS1, RIM-ONE DL
                               # or 'custom': your own dataset(s), described in CUSTOM_SOURCE / CUSTOM_TARGETS below
SEEDS = [42, 1234, 2024, 3407, 777]   # one training run per seed (the study used these five)
INCLUDE_LOCKED_SETS = False    # True: also evaluate PolypGen (kvasir) / BUS-BRA (busi); attach the locked-set dataset

# ---------------------------------------------------------------- data folders ('' = found automatically in /kaggle/input)
SEEN_ROOT = ''                 # the folder named WavDisNet_v5_SEEN   (Kvasir-SEG, CVC-ClinicDB, BUSI, ISIC 2018)
UNSEEN_ROOT = ''               # the folder named WavDisNet_v5_UNSEEN (CVC-300, CVC-ColonDB, ETIS, STU, PH2)
LOCKED_ROOT = ''               # the folder that holds PolypGen_locked / BUSBRA_locked
FUNDUS_ROOT = ''               # the folder named WavDisNet_W6_fundus (REFUGE, Drishti-GS1, RIM-ONE DL; disc and cup)

# ---------------------------------------------------------------- your own data (EXPERIMENT = 'custom')
# Dataset adapter: see DATASET_ADAPTER_AND_REPRODUCTION.md. A folder layout (images/ + masks/ with the same file stems)
# or a manifest CSV (columns image, mask[, split][, id][, group]); split files or a seeded automatic split.
CUSTOM_SOURCE = dict(
    name='MyDataset', modality='custom', kind='seen', path='/kaggle/input/my-dataset/MyDataset',
    image_dir='images', mask_dir='masks', mask_suffixes=['', '_mask'], color='RGB',   # 'RGB' or 'L' (grey)
    mask_mode='original',      # 'original' (study rule: grey >= 128) | 'nonzero' | 'label=K' | 'label>=K'
    splits=None,               # e.g. {'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt'} (relative to path)
    auto_split=dict(val=0.1, test=0.1, seed=2026),   # used only when splits is None (written to the run folder)
    manifest_csv=None,         # e.g. 'manifest.csv' instead of image_dir / mask_dir
    epochs=100)
CUSTOM_TARGETS = []            # unseen test sets, e.g. [dict(name='MyExternal', path='/kaggle/input/ext/MyExternal',
                               #   image_dir='images', mask_dir='masks', color='RGB', mask_mode='original', splits=None)]

# ---------------------------------------------------------------- evaluate mode
CHECKPOINTS = []               # best_model.pth files of MAD-DINO runs (this notebook's or the study's), e.g. the released
                               # checkpoints of the WavDisNet_W3_core package: w3_checkpoints/results_v5/Kvasir__dino_lora__*/

# ---------------------------------------------------------------- protocol (leave as is to reproduce the study)
PROTOCOL_OVERRIDES = {}        # {} = the verified MAD-DINO protocol (mad_dino.PROTOCOL). Any change, e.g.
                               # {'physical_batch': 4} or {'tta': 'hflip'}, labels the runs "modified protocol".
EPOCHS = None                  # None = the dataset profile (colonoscopy 50, all others 100)

# ---------------------------------------------------------------- outputs and compute
OUTPUT_DIR = '/kaggle/working/mad_dino_outputs'
GPUS = 'auto'                  # 'auto' = all visible GPUs, one run per GPU at a time (T4 x 2 -> two runs in parallel)
SESSION_LIMIT_HOURS = 12.0     # Kaggle session limit; runs that cannot finish stop cleanly and resume next session
PREVIOUS_OUTPUT = ''           # an earlier session's OUTPUT_DIR, attached as input: finished runs are reused, unfinished
                               # runs resume from their last checkpoint
RESUME = True
SAVE_PREDICTIONS = True        # probability maps and binary masks of every evaluated image
STRICT_SPLITS = True           # study datasets: split files must be the study's (SHA-256); False = report only
EXPORT_CHECKPOINTS = False     # True: the final zip also holds best_model.pth of every run (~27 MB each)
SMOKE_TEST = False             # True: 1 epoch x 4 steps per run, 8 images per evaluation set: checks the pipeline in a few
                               # minutes (also on a CPU). Its numbers are never results.
