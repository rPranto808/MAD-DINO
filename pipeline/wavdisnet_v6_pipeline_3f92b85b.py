# >>> v6
# WavDisNet-v6 PILOT pipeline = the v5 pipeline (SHA-256 8cb5922f...) + additions inside "v6" blocks only.
# Run: python wavdisnet_v6_pipeline.py <run_config.json>. Removing every v6 block restores the v5 file byte for byte
# (checked by wavdisnet_v6_verify.py, check S1).
# <<< v6
# WavDisNet-v5 pipeline (generated from Thesis/v5_notebook_source/part1-6.py by build_nb.py - do not edit here).
# Run: python wavdisnet_v5_pipeline.py <run_config.json>   (the launcher cell writes one config per experiment)
# %% [markdown]
# # WavDisNet-v5 — real-data training and evaluation (ONE dataset per run)
#
# **Companion documents** (thesis repository): `Thesis/WavDisNet_v5_Architecture.md` (method),
# `Thesis/WavDisNet_v5_Experiment_Plan.md` (protocol, hypotheses), `dataset_audit/reports/FINAL_DATASET_DECISIONS.md`
# (verified datasets and splits).
#
# **One dataset per run.** The dataset is selected ONLY by `DATA_PATH` in the CONFIGURATION cell. Nothing searches
# `/kaggle/input`, nothing switches datasets, and there is no synthetic, placeholder or fallback data: an invalid or
# incomplete dataset stops the notebook before any training.
#
# **Modes** (`MODE` in the CONFIGURATION cell)
# * `train` — train `MODEL_VARIANT` with `SEED` on the train split of `DATA_PATH`, keep the best-validation-DSC epoch,
#   evaluate it on the test split of `DATA_PATH`.
# * `evaluate` — evaluate trained checkpoints (`CHECKPOINT_PATHS`) on the test images of `DATA_PATH`, e.g. an unseen
#   dataset of the same modality. No training.
# * `analyze` — statistics across finished runs (`ANALYSIS_RESULTS_DIRS`): tables, paired tests, macro endpoint,
#   robustness, band-shift diagnostic, efficiency. No dataset is read.
#
# **Every run writes `results_v5/<RUN_ID>/`** (a new, unique folder; nothing is overwritten): `config.json`,
# `training_log.csv`, `epoch_metrics.csv`, `best_model.pth`, `final_model.pth`, `validation_metrics.json`,
# `test_metrics.json`, `timing.json`, `run_summary.json`, `predictions/`, `figures/`, `tables/`.
#
# Each step prints one status line, e.g. `[4] Dataset validation ........ PASS`; a failing step prints `FAIL` and stops
# the notebook.

# %%
# ======================================================================================================================
# [1] Environment
# ======================================================================================================================
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # needed for deterministic cuBLAS kernels
import sys, json, time, math, random, re, shutil, subprocess, warnings, platform, glob, hashlib, datetime, zipfile
from collections import defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import models
from tqdm import tqdm          # plain-text progress bars (saved Kaggle output cannot show widget bars)

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
Image.MAX_IMAGE_PIXELS = None          # ISIC 2018 images reach 6668 x 4459 px; this is not a decompression bomb

NOTEBOOK_START = time.time()
ON_KAGGLE = os.path.isdir('/kaggle/working')
WORK_DIR = '/kaggle/working' if ON_KAGGLE else os.getcwd()
STEP_STATUS = OrderedDict()
RUN_WARNINGS = []


def report(step, name, status, detail=''):
    """One status line per notebook step, e.g. '[4] Dataset validation ........ PASS'."""
    STEP_STATUS[step] = dict(name=name, status=status, detail=detail)
    print(f'[{step}] {name} '.ljust(46, '.') + f' {status}' + (f'   ({detail})' if detail else ''), flush=True)


CURRENT_STEP = None


def begin_step(step, name):
    """Marks the step a cell is executing, so that an unexpected exception is reported as '[n] name ... FAIL'."""
    global CURRENT_STEP
    CURRENT_STEP = (step, name)


def _report_unexpected_error(shell, etype, evalue, tb, tb_offset=None):
    if CURRENT_STEP and STEP_STATUS.get(CURRENT_STEP[0], {}).get('status') != 'FAIL':
        report(CURRENT_STEP[0], CURRENT_STEP[1], 'FAIL', f'{etype.__name__}: {str(evalue)[:150]}')
    shell.showtraceback((etype, evalue, tb), tb_offset=tb_offset)


try:
    get_ipython().set_custom_exc((Exception,), _report_unexpected_error)   # Jupyter / Kaggle kernels
except NameError:
    pass


def warn(msg):
    """Warnings are collected and repeated in the FINAL RUN REPORT."""
    RUN_WARNINGS.append(msg)
    print('WARNING:', msg, flush=True)


CUDA_AVAILABLE = torch.cuda.is_available()
GPU_COUNT = torch.cuda.device_count() if CUDA_AVAILABLE else 0
DEVICE = torch.device('cuda:0' if CUDA_AVAILABLE else 'cpu')
GPUS = [dict(index=i, name=torch.cuda.get_device_name(i),
             memory_GB=round(torch.cuda.get_device_properties(i).total_memory / 1024 ** 3, 2)) for i in range(GPU_COUNT)]
ENV_INFO = {
    'python': platform.python_version(), 'torch': torch.__version__, 'torchvision': torchvision.__version__,
    'numpy': np.__version__, 'pandas': pd.__version__, 'cuda_available': CUDA_AVAILABLE, 'cuda': torch.version.cuda,
    'cudnn': torch.backends.cudnn.version() if CUDA_AVAILABLE else None, 'gpu_count': GPU_COUNT, 'gpus': GPUS,
    'selected_device': str(DEVICE), 'gpu': GPUS[0]['name'] if GPUS else 'cpu', 'cpu_count': os.cpu_count(),
    'platform': platform.platform(), 'on_kaggle': ON_KAGGLE,
    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')}
print(f"Python {ENV_INFO['python']} | torch {ENV_INFO['torch']} | torchvision {ENV_INFO['torchvision']} | "
      f"CUDA {ENV_INFO['cuda']} | cuDNN {ENV_INFO['cudnn']}")
print(f'CUDA available: {CUDA_AVAILABLE} | GPU count: {GPU_COUNT} | selected device: {DEVICE}')
for _g in GPUS:
    print(f"  GPU {_g['index']}: {_g['name']} ({_g['memory_GB']} GB)")
if GPU_COUNT > 1:
    print(f'  Only {DEVICE} is used: the v5 protocol is single-GPU (no DataParallel, no DDP).')
report(1, 'Environment setup', 'PASS', f'device {DEVICE}')

# %% [markdown]
# ## [2] CONFIGURATION — the only cell you edit
#
# * **`DATA_PATH`** — the ONE dataset folder of this run (the folder that contains the images, masks and split files).
#   Its last folder name identifies the dataset (printed in step [4]); an unknown folder is an error.
# * **`MODEL_VARIANT`** — `'madgnet'` (reference) or `'wbu'` (proposed: MADGNet + Wavelet-Band Uncertainty). The planned
#   ablations of the experiment plan are also available (see `MODEL_VARIANTS`).
# * **`SEED`** — 42, 1234 or 2024; one seed per run.
# * The PROTOCOL block below the edit block is fixed by `WavDisNet_v5_Experiment_Plan.md` §5 and must not be edited.

# %%
# ---------------------------------------------------------------- EDIT HERE ------------------------------------------
MODE = 'train'               # 'train' | 'evaluate' | 'analyze'
DATA_PATH = ''               # ONE dataset folder. Kaggle examples (<slug> = the name of your Kaggle dataset):
#   '/kaggle/input/<seen-slug>/WavDisNet_v5_SEEN/BUSI_GT_MADG_seen'
#   '/kaggle/input/<seen-slug>/WavDisNet_v5_SEEN/Updated_Kvaisr_seg'
#   '/kaggle/input/<seen-slug>/WavDisNet_v5_SEEN/cvc/PNG'
#   '/kaggle/input/<seen-slug>/WavDisNet_v5_SEEN/ISIC2018_madgnet'
#   '/kaggle/input/<seen-slug>/WavDisNet_v5_SEEN/COVID19_Preprocessed'
#   '/kaggle/input/<seen-slug>/WavDisNet_v5_SEEN/UPDATED-data-science-bowl-2018'
#   '/kaggle/input/<unseen-slug>/WavDisNet_v5_UNSEEN/STU-Hospital-master'        (unseen sets: MODE = 'evaluate')
MODEL_VARIANT = 'madgnet'    # 'madgnet' (reference) | 'wbu' (proposed)
SEED = 42                    # 42 | 1234 | 2024
RESUME_FROM = None           # train only: folder of an INTERRUPTED run (same dataset, variant and seed) that contains
                             # last_checkpoint.pth, e.g. '/kaggle/input/<previous-notebook-output>/results_v5/<RUN_ID>'
CHECKPOINT_PATHS = []        # evaluate only: best_model.pth files of finished train runs of the SAME modality
ANALYSIS_RESULTS_DIRS = []   # analyze only: results_v5 folders that contain finished runs
COLONOSCOPY_ENDPOINT_TRAIN_DATASET = 'Kvasir'   # decided 2026-10-05: the Kvasir-trained model supplies the
                             # CVC-300 / CVC-ColonDB / ETIS scores; CVC-ClinicDB is a seen-domain dataset only
UNSEEN_ROOT = None           # train: folder that contains the unseen test datasets (WavDisNet_v5_UNSEEN). After training,
                             # the best checkpoint is evaluated automatically on the unseen sets of the SOURCE modality
AUTO_UNSEEN_EVAL = True      # train: evaluate on the source modality's unseen sets in the same run
CPU_THREADS = None           # torch CPU threads (None = default); set by the launcher when two runs share the CPUs
GPU_LABEL = None             # physical GPU of this run (set by the launcher; informational)
TIME_BUDGET_HOURS = 11.0     # operational: training stops cleanly (resumable) after this; the launcher sets it so that every
                             # run ends inside the 12-hour Kaggle session
MADGNET_REPO_PATH = None     # None = git clone of the pinned commit (Internet ON); or a folder with an attached copy
RUN_ROBUSTNESS = True        # train: corruption x severity evaluation of the best checkpoint on the test split
RUN_BAND_STATS = True        # train / evaluate: wavelet band statistics (input of the band-shift diagnostic)
RUN_EFFICIENCY = True        # train: parameters, FLOPs, latency of the trained model
SAVE_PREDICTIONS = True      # probability map (PNG) of every test image
MAKE_SUMMARY_ZIP = True      # results_v5_<RUN_ID>_summary.zip without .pth files, for download
TQDM_MININTERVAL = 5.0       # seconds between progress-bar refreshes
RESULTS_ROOT = '/kaggle/working/results_v5' if ON_KAGGLE else os.path.abspath('results_v5')
# ---------------------------------------------------------------------------------------------------------------------

# ---- run configuration written by the launcher cell (one JSON file per run; the launcher prints it) ----
CONFIGURABLE = {'MODE', 'DATA_PATH', 'MODEL_VARIANT', 'SEED', 'RESUME_FROM', 'CHECKPOINT_PATHS', 'ANALYSIS_RESULTS_DIRS',
                'COLONOSCOPY_ENDPOINT_TRAIN_DATASET', 'MADGNET_REPO_PATH', 'RUN_ROBUSTNESS', 'RUN_BAND_STATS',
                'RUN_EFFICIENCY', 'SAVE_PREDICTIONS', 'MAKE_SUMMARY_ZIP', 'TQDM_MININTERVAL', 'RESULTS_ROOT', 'UNSEEN_ROOT',
                'AUTO_UNSEEN_EVAL', 'CPU_THREADS', 'GPU_LABEL', 'TIME_BUDGET_HOURS'}
# >>> v6
DEBUG_EPOCHS = None          # verification suite only: epochs of a debug run (never set for an experiment)
DEBUG_MAX_STEPS = None       # verification suite only: micro-batches per epoch of a debug run
DEBUG_MAX_EVAL_IMAGES = None # verification suite only: first n images of every val / test / unseen set of a debug run
CONFIGURABLE |= {'DEBUG_EPOCHS', 'DEBUG_MAX_STEPS', 'DEBUG_MAX_EVAL_IMAGES'}
CLINICDB_DEV = True          # train (Kvasir source): also score all 612 CVC-ClinicDB images as the polyp development target
                             # 'CVC-ClinicDB-dev' (Pilot Plan amendment 2026-10-21, E2); ClinicDB is never trained on
EVAL_ALL_SPLITS = False      # evaluate only: score the union of train / val / test of DATA_PATH (CVC-ClinicDB-dev)
FINAL_PIPELINES = []         # analyze only: SHA-256 prefixes of the pipelines that trained final runs (recorded in the plan)
CONFIGURABLE |= {'CLINICDB_DEV', 'EVAL_ALL_SPLITS', 'FINAL_PIPELINES'}
DINO_WEIGHTS_SHA256 = '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
                             # W (DRAFT amendment 2026-11-05 W): SHA-256 of the official dinov2_vitb14_pretrain.pth, recorded
                             # by the first W-S1 attempt (L16, 2026-11-05; plan record 2026-11-05 e); a different file stops
                             # the run. None = record only
DINO_REPO_PATH = None        # W: an existing checkout of the DINOv2 code at DINO_COMMIT (default: cloned into WORK_DIR)
CONFIGURABLE |= {'DINO_WEIGHTS_SHA256', 'DINO_REPO_PATH'}
SAM_WEIGHTS_SHA256 = None    # W9 SAM: SHA-256 of sam_vit_b_01ec64.pth; None = record only (every run stores the SHA-256 it used)
SAM_REPO_PATH = None         # W9 SAM: an existing checkout of the segment-anything code at SAM_COMMIT (default: cloned into WORK_DIR)
CONFIGURABLE |= {'SAM_WEIGHTS_SHA256', 'SAM_REPO_PATH'}
# <<< v6
CONFIG_FILE = None
for _a in sys.argv[1:]:
    if _a.endswith('.json') and os.path.isfile(_a):
        try:
            _c = json.load(open(_a))
        except Exception:
            continue
        if isinstance(_c, dict) and _c.get('__wavdisnet_run_config__'):
            CONFIG_FILE = _a
            break
if CONFIG_FILE:
    _c = {k: v for k, v in json.load(open(CONFIG_FILE)).items() if k != '__wavdisnet_run_config__'}
    _unknown = sorted(set(_c) - CONFIGURABLE)
    if _unknown:
        report(2, 'Configuration', 'FAIL', f'unknown keys in {CONFIG_FILE}: {_unknown}')
        raise ValueError(f'unknown configuration keys {_unknown}')
    globals().update(_c)
    print(f'Configuration file: {CONFIG_FILE} -> {sorted(_c)}')
if CPU_THREADS:
    torch.set_num_threads(int(CPU_THREADS))
CODE_VERSION = 'wavdisnet-v5.2 (2026-10-05)'
try:
    PIPELINE_SHA256 = hashlib.sha256(open(__file__, 'rb').read()).hexdigest()
except NameError:
    PIPELINE_SHA256 = 'notebook cells (no script file)'
# >>> v6
CODE_VERSION = 'wavdisnet-v6-pilot (2026-10-16; v5.2 code paths unchanged, additions in "v6" blocks)'
V5_REFERENCE_SHA256 = '8cb5922f7a2cae219e065ad2902d97b0c556942425ee041aa19b6573f52462c8'   # this file minus its v6 blocks
# <<< v6

# ---------------- PROTOCOL — fixed by WavDisNet_v5_Experiment_Plan.md §5 (do not edit) ----------------
IMAGE_SIZE = 352                                  # MADGNet: all images resized to 352 x 352
MULTISCALE_RATES = (0.75, 1.0, 1.25)              # PraNet multi-scale training -> {256, 352, 448}
EFFECTIVE_BATCH = 16                              # MADGNet batch size
PHYSICAL_BATCH = {'madgnet': 8, 'unet': 16}       # fixed per host family (plan §4: T4 memory probe 2026-10-03);
                                                  # identical for a baseline and its WBU / DSU / MixStyle variants
MEMORY_SAFETY = 0.80                              # the configured batch must keep peak GPU memory <= 80 % (else: error)
LR, MIN_LR, WEIGHT_DECAY = 1e-4, 1e-6, 0.0        # Adam, cosine annealing 1e-4 -> 1e-6, stepped per epoch
PATIENCE_FRAC, MIN_EPOCH_FRAC = 0.20, 0.30        # early stopping: patience max(10, 20 %), never before 30 % of epochs
AUG_HFLIP, AUG_VFLIP, AUG_ROT_DEG = 0.5, 0.5, 5.0  # MADGNet augmentation
PERTURB_P = 0.5                                   # WBU / DSU / MixStyle probability (DSU default)
USE_AMP = True                                    # mixed precision (fp16 autocast + GradScaler)
PLANNED_SEEDS = (42, 1234, 2024)
NUM_LOADER_THREADS = 8
MADGNET_REPO_URL = 'https://github.com/Inha-CVAI/MADGNet.git'
MADGNET_COMMIT = '4f62578dcaddfe880ecc2f489e5e8b5ab395711c'   # commit audited for this notebook (2026-10-02)
MS_SIZES = sorted(set(int(round(IMAGE_SIZE * r / 32) * 32) for r in MULTISCALE_RATES))
# epochs per dataset (colonoscopy 50, others 100) come from the dataset profile printed in step [4]

# model variant -> model definition (section [6]); 'madgnet' and 'wbu' are the primary comparison
MODEL_VARIANTS = OrderedDict([
    ('madgnet', 'madgnet'), ('wbu', 'madgnet_wbu'),                                   # primary (H1)
    ('dsu', 'madgnet_dsu'), ('mixstyle', 'madgnet_mixstyle'),                         # planned ablations (H2, H5)
    ('wbu_ll', 'madgnet_wbu_ll'), ('wbu_hf', 'madgnet_wbu_hf'),                       # planned ablations (H3)
    ('unet_r34', 'unet_r34'), ('unet_r34_wbu', 'unet_r34_wbu'),                       # planned (H4)
    ('v4_original', 'v4_original'), ('v4_noCFDM', 'v4_noCFDM')])                      # thesis lineage (E1, E2)
# >>> v6
# ---------------- v6 PILOT (Thesis/WavDisNet_Pilot_Plan.md, 2026-10-16) - fixed a priori, never tuned ----------------
V5_VARIANTS = tuple(MODEL_VARIANTS)                # v5 variants: code paths unchanged (checked by the verification suite)
MODEL_VARIANTS.update([
    ('gate', 'madgnet_gate'),                      # A1  MADGNet + BandGate
    ('cons', 'madgnet_cons'),                      # A2  MADGNet + band-perturbation consistency
    ('wbu_gate', 'madgnet_wbu_gate'),              # A3  WBU + BandGate                       (only if A1 is promising)
    ('dsu_gate', 'madgnet_dsu_gate'),              # A4  DSU + BandGate = tied-gain control of A3
    ('gate_cons', 'madgnet_gate_cons'),            # A5  BandGate + consistency               (only if A1 and A2 are promising)
    ('aug', 'madgnet_aug'),                        # B1  MADGNet + ERM+ appearance augmentation (amendment 2026-10-17)
    ('wbu_aug', 'madgnet_wbu_aug'),                # B2  WBU + the same ERM+ augmentation
    ('aug_nohf', 'madgnet_aug_nohf'),              # B3  B1 with detail-band gains fixed at 1 (ablation, amendment 2026-10-19)
    ('randconv', 'madgnet_randconv'),              # C1  MADGNet + RandConv augmentation (comparator, amendment 2026-10-20)
    ('aug_fourier', 'madgnet_aug_fourier'),        # C2  B1 with the detail-band gains in the Fourier domain (amendment 2026-10-20 b)
    ('aug_r', 'madgnet_aug'),                      # E3  B1 rerun (same model and code path; separate name, amendment 2026-10-21)
    ('madgnet_e200', 'madgnet'),                   # E4  MADGNet with 200 epochs (amendment 2026-10-21)
    ('aug_e200', 'madgnet_aug'),                   # E4  B1 with 200 epochs
    ('aug_wa', 'madgnet_aug_wa'),                  # I1  B1 + dense weight averaging (amendment 2026-10-22 b)
    ('madgnet_wa', 'madgnet_wa'),                  # I1 control: MADGNet + the same weight averaging
    ('aug_rc', 'madgnet_aug_rc'),                  # I2  B1 then RandConv
    ('aug_p08', 'madgnet_aug_p08'),                # I3a B1 with p = 0.8
    ('aug_g3', 'madgnet_aug_g3'),                  # I3b B1 with detail gains log-U(1/3, 3)
    ('adct', 'madgnet_adct'),                      # F1a MADGNet + content-adaptive DCT frequency selection (amendment 2026-10-25 e)
    ('adct_aug', 'madgnet_adct_aug'),              # F1b F1a + the frozen B1 augmentation
    ('dino', 'dino'),                              # W1  frozen DINOv2 ViT-B/14 + light decoder (DRAFT amendment 2026-11-05 W)
    ('dino_aug', 'dino_aug')])                     # W2  W1 + the frozen B1 augmentation (WavDisNet-v2)
VARIANT_EPOCHS = {'madgnet_e200': 200, 'aug_e200': 200}   # E4: epochs replace the dataset profile's budget for these variants
V6_VARIANTS = tuple(k for k in MODEL_VARIANTS if k not in V5_VARIANTS)
GATE_REDUCTION = 16              # BandGate MLP hidden width = C / 16 (squeeze-and-excitation default)
GATE_MAX = 2.0                   # per-channel band gain in (0, GATE_MAX); zero-initialised output layer -> gain 1 (identity)
CONS_LAMBDA = 1.0                # weight of the consistency term after the ramp
CONS_RAMP_FRAC = 0.10            # linear ramp 0 -> CONS_LAMBDA over the first 10 % of the epochs (per micro-batch)
IBP_LEVELS = 2                   # image band perturbation T (consistency view): Haar levels
IBP_DETAIL_GAIN = (0.5, 2.0)     # log-uniform gain per image, level and orientation (shared by the colour channels)
IBP_CONTRAST = (0.7, 1.3)        # contrast of the coarsest approximation band (per image)
IBP_BRIGHTNESS = (0.8, 1.2)      # brightness factor of the approximation band (per image)
IBP_COLOUR = (0.9, 1.1)          # extra factor per colour channel (colour images only; grey images stay grey)
AUG_P = 0.5                      # ERM+ (B arms): probability that a training image is augmented
AUG_GAMMA = (0.7, 1.5)           # ERM+: gamma g, log-uniform; x <- x ** g after the band perturbation T
AUG_NOISE_SIGMA = (0.0, 0.03)    # ERM+: additive Gaussian noise sigma, uniform (grey noise for grey images)
RC_KERNELS = (1, 3, 5, 7)        # C1 RandConv (Xu et al., ICLR 2021): kernel size, uniform per image; p = AUG_P (as B1)
RC_MIX = (0.0, 1.0)              # C1: x' = a x + (1 - a) r, a ~ U(RC_MIX) (RandConv "mix")
WA_START_FRAC = MIN_EPOCH_FRAC   # I1: weights averaged after every optimizer step from epoch > 30 % of the budget (the floor)
BN_RECOMPUTE_BATCHES = None      # I1: None = every training batch (352 px, no augmentation) for the BatchNorm recompute
ADCT_SETTINGS = {                # F1 adaptive DCT: the authors' documented settings per source (not retuned; amendment 2026-10-25 e)
    'default': dict(T_start=2.0, T_end=0.4, lam=0.25, warmup=20),     # "Exp4", 100-epoch runs
    'Kvasir': dict(T_start=2.0, T_end=0.5, lam=0.2, warmup=10),       # short-run setting (50 epochs)
    'BUSI': dict(T_start=2.0, T_end=0.4, lam=0.1, warmup=20)}         # authors' BUSI setting
ADCT_RAMP_EPOCHS = 10            # F1: lambda ramps linearly over this many epochs after the warmup
ADCT_LR_MULT = 15.0              # F1: freq_selector learning rate = LR x this (no weight decay)
ADCT_INFER_T = 1.5               # F1: fixed temperature for validation, test, unseen sets and diagnostics
ADCT_T_MIN = 0.1                 # F1: lower bound of the temperature
ADCT_INIT_STD = 0.1              # F1: N(0, 0.1^2) last selector layer, zero bias, under a fixed seed 0 (fork_rng)
ADCT_REDUCTION = 16              # F1: selector hidden width = max(C / 16, 16)
FINAL_SEEDS = (3407, 777)        # final validation P1 (DRAFT Amendment 2026-10-27, approved with conditions 2026-10-27 d)
PLANNED_SEEDS = PLANNED_SEEDS + FINAL_SEEDS
PHYSICAL_BATCH['dino'] = 8       # W: as MADGNet (effective batch 16 = 8 x 2)
DINO_REPO_URL = 'https://github.com/facebookresearch/dinov2.git'   # official code (Apache 2.0), pinned:
DINO_COMMIT = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
DINO_WEIGHTS_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth'   # official ViT-B/14 weights
DINO_LAYERS = (2, 5, 8, 11)      # W: outputs of blocks 3, 6, 9, 12 (get_intermediate_layers, final LayerNorm applied)
DINO_PATCH = 14                  # W: inputs resized inside the model to the nearest multiple of 14 (256 -> 252, 352 -> 350)
DINO_DEC = dict(proj=128, fuse=256, detail=(32, 64), head=128)     # W: decoder widths (fixed a priori, never tuned)
DINO_ENCODER_PARAMS = 86_580_480 # W: parameters of the official ViT-B/14 (checked against the built model)
MODEL_VARIANTS.update([          # W3 (DRAFT amendment 2026-11-07 W3), Stage 1: candidate C1 and the W2 rerun control
    ('dino_aug_r', 'dino_aug'),                    # W2-R W2 rerun control (same model and code path; separate name, as aug_r)
    ('dino_hr', 'dino_hr'),                        # C1-  W1 with the encoder input at DINO_ENC_SCALE x the image size (no B1)
    ('dino_hr_aug', 'dino_hr_aug')])               # C1   W2 with the encoder input at DINO_ENC_SCALE x the image size
MODEL_VARIANTS.update([          # W3 Stage 2: candidate C2 (LoRA on the frozen encoder)
    ('dino_lora', 'dino_lora'),                    # C2-  W1 + LoRA (no B1)
    ('dino_lora_aug', 'dino_lora_aug')])           # C2   W2 + LoRA
MODEL_VARIANTS.update([          # W4 (DRAFT amendment 2026-11-16 W4), Stage A: single-factor changes of W3- (no B1)
    ('dino_lora_r', 'dino_lora'),                  # A0   W3- rerun control (same model and code path; separate name, as aug_r)
    ('dino_lora_hr', 'dino_lora_hr'),              # NG   W3- with the encoder input at DINO_ENC_SCALE x the image size
    ('dino_lclora', 'dino_lclora'),                # LC   W3- + a 3 x 3 convolution on the token grid in every LoRA bottleneck
    ('dino_lclora_k1', 'dino_lclora_k1')])         # LC1  the same path with a 1 x 1 convolution (parameter control of LC)
MODEL_VARIANTS.update([          # W7 (Amendment 2026-11-25 W7): adaptation ablations of W3- (= MAD-DINO); W3- stays the final model
    ('dino_ft', 'dino_ft'),                        # FT   full fine-tuning of the DINOv2 encoder (no LoRA), encoder lr x DINO_FT_LR_MULT
    ('dino_lora_r4', 'dino_lora_r4'),              # R4   W3- with LoRA rank 4 (alpha 4) on q and v
    ('dino_lora_r16', 'dino_lora_r16'),            # R16  W3- with LoRA rank 16 (alpha 16) on q and v
    ('dino_lora_qkv', 'dino_lora_qkv')])           # QKV  W3- with LoRA rank 8 on q, k and v
MODEL_VARIANTS.update([          # W8 (DRAFT Amendment 2026-11-28 W8), Part A: 2 x 2 isolation of adaptation and decoder
    ('dino_lin', 'dino_lin'),                      # LIN   frozen DINOv2 + a linear 1 x 1 decoder on block 12 (769 parameters)
    ('dino_lora_lin', 'dino_lora_lin')])           # LLIN  MAD-DINO's LoRA (rank 8, q and v) + the same linear decoder
MODEL_VARIANTS.update([          # W9 (DRAFT Amendment 2026-12-18 W9, record b), Part B: baselines and confound controls
    ('madgnet_sl', 'madgnet_sl'),                  # SL    MADGNet trained with MAD-DINO's loss (official region term, final map)
    ('madgnet_dino', 'madgnet_dino'),              # MD    MADGNet's decoder + E-SDM loss on DINOv2 ViT-B/14 + MAD-DINO's LoRA
    ('sam_lora', 'sam_lora')])                     # SAM   SAM ViT-B frozen + LoRA (rank 8, q and v); prompt-free mask decoder
V6_VARIANTS = tuple(k for k in MODEL_VARIANTS if k not in V5_VARIANTS)
DINO_ENC_SCALE = 37 / 25         # W3 C1: encoder input = round(37/25 x H / 14) x 14 -> 352 px -> 518 px = the native 37 x 37 grid
DINO_LORA = dict(rank=8, alpha=8, targets=('q', 'v'))   # W3 C2: LoRA on the query and value parts of attn.qkv, all 12 blocks
DINO_LORA_INIT_SEED = 0          # W3 C2: LoRA A matrices drawn under a forked RNG with this seed (global stream unchanged; B = 0)
DINO_LC = dict(kernel=3, control_kernel=1)   # W4 LC: convolution on the patch-token grid inside the rank-8 LoRA bottleneck (zero at start)
DINO_LIN_INIT_SEED = 0           # W8: the linear decoder is drawn under a forked RNG with this seed (global stream = W1 / W3-)
DINO_FT_LR_MULT = 0.1            # W7 FT: learning rate of the fine-tuned encoder = LR x this (decoder at LR); fixed a priori, not tuned
MD_PYRAMID = dict(channels=(256, 512, 1024, 2048), stem=64)   # W9 MD: ResNeSt-50 stage widths fed to MADGNet's decoder (fixed)
SAM_REPO_URL = 'https://github.com/facebookresearch/segment-anything.git'   # W9 SAM: official code (Apache 2.0), pinned:
SAM_COMMIT = 'dca509fe793f601edb92606367a655c15ac00fdf'
SAM_WEIGHTS_URL = 'https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth'   # official SAM ViT-B weights
SAM_PATCH = 16                   # W9 SAM: inputs resized inside the model to a multiple of 16 (256 / 352 / 448 already are)
PHYSICAL_BATCH['sam'] = 8        # W9 SAM: as MADGNet / DINOv2 (effective batch 16 = 8 x 2)
# <<< v6

begin_step(2, 'Configuration')
_errors = []
if MODE not in ('train', 'evaluate', 'analyze'):
    _errors.append(f"MODE must be 'train', 'evaluate' or 'analyze', got {MODE!r}")
if MODE in ('train', 'evaluate') and not (isinstance(DATA_PATH, str) and DATA_PATH.strip()):
    _errors.append('DATA_PATH is empty: set it to ONE dataset folder')
if MODE == 'train':
    if MODEL_VARIANT not in MODEL_VARIANTS:
        _errors.append(f'MODEL_VARIANT {MODEL_VARIANT!r} unknown; choose one of {list(MODEL_VARIANTS)}')
    if SEED not in PLANNED_SEEDS:
        _errors.append(f'SEED {SEED!r} is not one of the planned seeds {PLANNED_SEEDS}')
if MODE == 'evaluate' and not CHECKPOINT_PATHS:
    _errors.append("MODE='evaluate' needs CHECKPOINT_PATHS (best_model.pth files)")
if MODE == 'analyze' and not ANALYSIS_RESULTS_DIRS:
    _errors.append("MODE='analyze' needs ANALYSIS_RESULTS_DIRS")
if RESUME_FROM and MODE != 'train':
    _errors.append('RESUME_FROM is only valid in train mode')
if any(EFFECTIVE_BATCH % b for b in PHYSICAL_BATCH.values()):
    _errors.append('every physical batch must divide the effective batch')
if MODE == 'train' and AUTO_UNSEEN_EVAL and UNSEEN_ROOT and not os.path.isdir(UNSEEN_ROOT):
    _errors.append(f'UNSEEN_ROOT does not exist: {UNSEEN_ROOT}')
if COLONOSCOPY_ENDPOINT_TRAIN_DATASET not in (None, 'Kvasir', 'CVC-ClinicDB'):
    _errors.append("COLONOSCOPY_ENDPOINT_TRAIN_DATASET must be None, 'Kvasir' or 'CVC-ClinicDB'")

print(f'MODE            : {MODE}')
if MODE in ('train', 'evaluate'):
    print(f'DATA_PATH       : {DATA_PATH}')
if MODE == 'train':
    print(f'MODEL_VARIANT   : {MODEL_VARIANT} -> {MODEL_VARIANTS.get(MODEL_VARIANT)}')
    print(f'SEED            : {SEED}')
    print(f'RESUME_FROM     : {RESUME_FROM}')
if MODE == 'evaluate':
    print(f'CHECKPOINT_PATHS: {len(CHECKPOINT_PATHS)} file(s) (model variant and seed are read from each checkpoint)')
    for _p in CHECKPOINT_PATHS:
        print('   ', _p)
if MODE == 'analyze':
    print(f'ANALYSIS_RESULTS_DIRS: {ANALYSIS_RESULTS_DIRS}')
    print(f'COLONOSCOPY_ENDPOINT_TRAIN_DATASET: {COLONOSCOPY_ENDPOINT_TRAIN_DATASET}')
print(f'RESULTS_ROOT    : {RESULTS_ROOT}')
if MODE == 'train':
    print(f'UNSEEN_ROOT     : {UNSEEN_ROOT} (automatic unseen evaluation: {AUTO_UNSEEN_EVAL})')
print(f'code version    : {CODE_VERSION} | pipeline SHA-256 {PIPELINE_SHA256[:16]} | GPU label {GPU_LABEL}')
print(f'protocol        : image {IMAGE_SIZE}, multi-scale {MS_SIZES}, Adam lr {LR} -> {MIN_LR} cosine, wd {WEIGHT_DECAY}, '
      f'effective batch {EFFECTIVE_BATCH}, physical batch {PHYSICAL_BATCH}, AMP {USE_AMP}, memory safety {MEMORY_SAFETY:.0%}')
print(f'                  early stopping patience max(10, {PATIENCE_FRAC:.0%}), min {MIN_EPOCH_FRAC:.0%} of epochs; '
      f'perturbation p = {PERTURB_P}; time budget {TIME_BUDGET_HOURS} h')
if _errors:
    report(2, 'Configuration', 'FAIL', '; '.join(_errors))
    raise ValueError('Configuration errors:\n  - ' + '\n  - '.join(_errors))
report(2, 'Configuration', 'PASS', f'MODE = {MODE}')

# %%
# ======================================================================================================================
# [3] Reference code (official MADGNet, pinned commit) and determinism
# ======================================================================================================================
begin_step(3, 'Reference code (MADGNet)')


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
try:
    # Bilinear-upsampling backward has no deterministic CUDA kernel: warn instead of failing.
    # Bit-exact reruns are therefore NOT guaranteed; seeds fix data order, augmentation and initialisation.
    torch.use_deterministic_algorithms(True, warn_only=True)
except Exception as _e:
    print('use_deterministic_algorithms not available:', _e)

MADGNET_DIR, MADGNET_HEAD = None, None
MADGNET_AVAILABLE = OFFICIAL_METRICS_AVAILABLE = False
if MODE == 'analyze':
    report(3, 'Reference code (MADGNet)', 'SKIPPED', 'not needed in analyze mode')
else:
    if MADGNET_REPO_PATH:
        MADGNET_DIR = MADGNET_REPO_PATH
        if not os.path.isdir(os.path.join(MADGNET_DIR, 'IS2D_models')):
            report(3, 'Reference code (MADGNet)', 'FAIL', f'MADGNET_REPO_PATH has no IS2D_models: {MADGNET_DIR}')
            raise FileNotFoundError(MADGNET_DIR)
    else:
        MADGNET_DIR = os.path.join(WORK_DIR, 'MADGNet')
        if not os.path.isdir(os.path.join(MADGNET_DIR, 'IS2D_models')):
            print('Cloning', MADGNET_REPO_URL, '->', MADGNET_DIR)
            try:
                subprocess.run(['git', 'clone', '--quiet', MADGNET_REPO_URL, MADGNET_DIR], check=True)
                subprocess.run(['git', '-C', MADGNET_DIR, 'checkout', '--quiet', MADGNET_COMMIT], check=True)
            except Exception as _e:
                report(3, 'Reference code (MADGNet)', 'FAIL', f'git clone failed (Internet ON?): {_e}')
                raise
    try:
        MADGNET_HEAD = subprocess.run(['git', '-C', MADGNET_DIR, 'rev-parse', 'HEAD'], capture_output=True,
                                      text=True).stdout.strip() or 'unknown (not a git checkout)'
    except Exception:
        MADGNET_HEAD = 'unknown (not a git checkout)'
    if MADGNET_HEAD != MADGNET_COMMIT:
        warn(f'MADGNet code is {MADGNET_HEAD}, audited commit is {MADGNET_COMMIT}')
    if MADGNET_DIR not in sys.path:
        sys.path.insert(0, MADGNET_DIR)
    try:
        from IS2D_models.mfmsnet import MFMSNet
        MADGNET_AVAILABLE = True
    except Exception as _e:
        print('MADGNet model import failed:', repr(_e))
    try:
        from utils.calculate_metrics import BMIS_Metrics_Calculator
        OFFICIAL_METRICS_AVAILABLE = True
    except Exception as _e:
        print('Official metric code import failed:', repr(_e))
    print(f'MADGNet code: {MADGNET_DIR} | commit {MADGNET_HEAD} | model import {MADGNET_AVAILABLE} | '
          f'official metrics {OFFICIAL_METRICS_AVAILABLE}')
    if not OFFICIAL_METRICS_AVAILABLE:
        report(3, 'Reference code (MADGNet)', 'FAIL', 'official metric code (DSC, IoU, F^w, S, E, MAE) not importable')
        raise ImportError('utils.calculate_metrics.BMIS_Metrics_Calculator')
    if MODE == 'train' and MODEL_VARIANTS[MODEL_VARIANT].startswith('madgnet') and not MADGNET_AVAILABLE:
        report(3, 'Reference code (MADGNet)', 'FAIL', 'MADGNet model code not importable')
        raise ImportError('IS2D_models.mfmsnet.MFMSNet')
    report(3, 'Reference code (MADGNet)', 'PASS', f'commit {MADGNET_HEAD[:12]}')

# %% [markdown]
# ## [4] Dataset validation — `DATA_PATH` only
#
# The last folder name(s) of `DATA_PATH` identify the dataset in the table below. Each profile holds that dataset's
# fixed protocol facts: layout, colour handling of the official MADGNet loaders, epoch budget (colonoscopy 50, others
# 100), the split sizes and the **SHA-256 of the split files verified in Phase 1** (`FINAL_DATASET_DECISIONS.md`).
# A different split file, a missing image or mask, a duplicate id, a train/val/test overlap or a patient / sequence /
# near-duplicate-group overlap stops the notebook here, before anything is trained.

# %%
begin_step(4, 'Dataset validation')
DATASET_PROFILES = OrderedDict([
    # ------------------------------------------------ seen datasets (train / evaluate) ------------------------------
    ('Updated_Kvaisr_seg', dict(
        name='Kvasir', modality='colonoscopy', kind='seen', image_dir='images', mask_dir='masks', color='RGB', epochs=50,
        splits={'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt'}, counts={'train': 800, 'val': 100, 'test': 100},
        sha256={'train': '7a52b155fbc1dc3f94184fdb9a48b6c0bb0888f5d55097d50ccfd8bd9415d046',
                'val': 'd524fbe38482c4d0d8ae33dc6897ac2e3113ea1bc6fed88860e9a1a634cfd10f',
                'test': '67d96a28acc44aa4d6892df3ef5a6557f92825e3d9fc59163dfce4ff0e37221f'},
        grouping=None, known_test_duplicates=['cju772304yw5t0818vbw8kkjf'],
        notes=['Known sensitivity item: test cju772304yw5t0818vbw8kkjf is a re-encoded copy of train '
               'cju76lsehyia10987u54vn8rb (kept by decision); test metrics are also reported without it.',
               'Kvasir is the colonoscopy SOURCE of the unseen polyp endpoint (CVC-300, CVC-ColonDB, ETIS); MADGNet '
               'trained Kvasir + CVC-ClinicDB jointly (deviation, decided 2026-10-05).'])),
    ('cvc/PNG', dict(
        name='CVC-ClinicDB', modality='colonoscopy', kind='seen', image_dir='images', mask_dir='masks', color='RGB', epochs=50,
        splits={'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt'}, counts={'train': 490, 'val': 60, 'test': 62},
        sha256={'train': 'dfdada92a8e5a17eec88e7141fa768f28644a5a91a9a3d9cceafafd8069a9c5a',
                'val': '79bdc0fd24f65e27266bb02c7ba672689744159379cbdae3ddf5192526200100',
                'test': 'eb260a5464f5e9c6a276f1a2a9f8a1e4cc766670545d4eaa1f94f7457f448803'},
        grouping=dict(kind='sequence', file='sequence_split.csv', column='sequence_id',
                      sha256='3393596e28f45600efd51f6484413a1c950b87b5338c3270293549946dcfb431'),
        known_test_duplicates=[],
        notes=['Split is sequence-disjoint (29 video sequences; test 3, 12, 14; val 6, 10, 21, 23). A sequence is not '
               'necessarily a patient.',
               'Seen-domain dataset only (decided 2026-10-05): no unseen evaluation from this source; the unseen polyp '
               'endpoint uses the Kvasir-trained model.'])),
    ('ISIC2018_madgnet', dict(
        name='ISIC2018', modality='dermoscopy', kind='seen', image_dir='ISIC2018_Task1-2_Training_Image_Input',
        mask_dir='ISIC2018_Task1_Training_Mask_GroundTruth', color='RGB', epochs=100,
        splits={'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt'}, counts={'train': 1868, 'val': 465, 'test': 261},
        sha256={'train': '887c85fb7bfb88a9656d9ba4c36bdd1071ba4495a704c3e179e7bf795f03697e',
                'val': 'b6a53cbafe89e7fe3a9f87107d176762631f31161158e1617ad82291a3fc94d3',
                'test': '85a31d178db64268d582d94f3fadd137719ad4b5fd71eff7761c0496b1ec7ea7'},
        grouping=None, known_test_duplicates=[],
        notes=['Phase-1 audit: 2 val and 1 test image are near-duplicates of train/val images (not changed; no lesion '
               'metadata).'])),
    ('COVID19_Preprocessed', dict(
        name='COVID19', modality='radiology', kind='seen', image_dir='images', mask_dir='masks', color='L', epochs=100,
        splits={'train': 'splits/train.txt', 'val': 'splits/val.txt', 'test': 'splits/test.txt'},
        counts={'train': 894, 'val': 192, 'test': 191},
        sha256={'train': '9ed0d0c89fb1772976351e33e034c32939251dd5659a29a5fdf2d5e41338598e',
                'val': '38c153f3c8a1683aa9add3baf9376073892a2f490f618d75a2e66c3921f79e5b',
                'test': '56dc58acd4b9ebf621a21e753fbc677272c3e71adffd00ecc1d878dac8507a60'},
        grouping=dict(kind='patient', regex=r'^(.*)_slice_?\d+$'), known_test_duplicates=[],
        notes=['Patient-level split: 19 CT volumes (11 / 4 / 4).',
               'Trained for 100 epochs (protocol cap); MADGNet used 200 epochs for radiology.'])),
    ('BUSI_GT_MADG_seen', dict(
        name='BUSI', modality='ultrasound', kind='seen', image_dir='images', mask_dir='masks', color='L', epochs=100,
        splits={'train': 'split/train.txt', 'val': 'split/val.txt', 'test': 'split/test.txt'},
        counts={'train': 326, 'val': 160, 'test': 161},
        sha256={'train': 'a02bb8cb080874e6414bf5bb541d330416c4a9aa7a5e096e5c8390182286b103',
                'val': 'ae40c03e4032f59c4a443949c923133d404384cfe01fd088a3cce1e33f1788f7',
                'test': '8e20c1e3f88839ad08e974d615feb85da206367059cedcbcf34308c0fcf3e361'},
        grouping=dict(kind='near_duplicate_group', file='near_duplicate_groups.csv', column='group_id',
                      sha256='2b7eac7873606ad759656ba01dbb689efe7b423c7dfa1bb341c940c39b77bde6'),
        known_test_duplicates=[],
        notes=['Split is NEAR-DUPLICATE-GROUP-DISJOINT, NOT patient-disjoint (BUSI has no patient ids).',
               'Residual: 5 clear + 1 probable same-lesion pairs across splits are not caught by the grouping rule.',
               'benign (433) / malignant (145): identical image with two different masks, both in test.'])),
    ('UPDATED-data-science-bowl-2018', dict(
        name='DSB2018', modality='microscopy', kind='seen', image_dir='images', mask_dir='masks', color='DSB', epochs=100,
        splits={'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt'}, counts={'train': 483, 'val': 120, 'test': 67},
        sha256={'train': '3174b43c09604a94c9e479fd7654b5698e617de16b7b634aa060a76a0efa6320',
                'val': '2ad7f8a7ff8e2fe642d81207179302ff7d7f3eb03794556bc676caf3c93b59c2',
                'test': 'ad2496220db4bf91a620cd4397812c00d0a98165231df4874ea1b6cd977f2370'},
        grouping=None, known_test_duplicates=[],
        notes=['Phase-1 audit: 1 val image is a near-duplicate of a train image (not changed).'])),
    # ------------------------------------------------ unseen test-only datasets (evaluate) ---------------------------
    ('PH2', dict(name='PH2', modality='dermoscopy', kind='unseen', image_dir='images', mask_dir='masks', color='RGB',
                 epochs=None, splits={'test': 'test.txt'}, counts={'test': 200},
                 sha256={'test': '5b82313913b7ae13dcc1282698bfc5f72dc1c1971c03ec7924be8e82d431918b'},
                 grouping=None, known_test_duplicates=[], notes=[])),
    ('Covid19_LungCT', dict(name='COVID19_2', modality='radiology', kind='unseen', image_dir='images', mask_dir='masks',
                            color='L', epochs=None, splits={'test': 'test.txt'}, counts={'test': 2534},
                            sha256={'test': '5538d746559f7ff3c2f03fa3f7dc3fe0958d323d24f09c4bef2288ba301b1db6'},
                            grouping=None, known_test_duplicates=[],
                            notes=['No patient / volume / case ids exist: evaluation is slice-level and slices of one '
                                   'patient are NOT independent observations.',
                                   'Image 2504 is absent (its mask exists in the raw data); mask 46 is empty.'])),
    ('STU-Hospital-master', dict(name='STU', modality='ultrasound', kind='unseen', image_dir='images', mask_dir='masks',
                                 color='L', epochs=None, splits={'test': 'test.txt'}, counts={'test': 42},
                                 sha256={'test': 'c085d239e195d57c6159388a67217f0ff48f0728c4ec7142ab57616ac94f65d8'},
                                 grouping=None, known_test_duplicates=[],
                                 notes=['Images 128 x 128; 36 masks are 400-512 px (same aspect; aligned at 352 px).'])),
    ('monuseg2018', dict(name='MoNuSeg2018', modality='microscopy', kind='unseen', image_dir='images', mask_dir='masks',
                         color='RGB', epochs=None, splits={'test': 'test.txt'}, counts={'test': 82},
                         sha256={'test': 'e3b7d55cb6372cbdb653cfb8602d0db6a015008a18d1668eb25eeca9f705f4f7'},
                         grouping=None, known_test_duplicates=[],
                         notes=['Images 51-82 are 1000 x 1000 with 256 x 256 masks (aligned at 352 px); masks are '
                                'smoothed and binarised at 128.'])),
    ('cvc-300', dict(name='CVC-300', modality='colonoscopy', kind='unseen', image_dir='images', mask_dir='masks',
                     color='RGB', epochs=None, splits={'test': 'test.txt'}, counts={'test': 60},
                     sha256={'test': '17feefd2a09a120cbb672e8b6218941b21cb7e30905651c572b8f07e6994bb02'},
                     grouping=None, known_test_duplicates=[],
                     notes=['All 60 images are pixel-identical to CVC-ColonDB ids 149-208: not independent of '
                            'CVC-ColonDB. One score per dataset; never pool their images.'])),
    ('CVC-ColonDB', dict(name='CVC-ColonDB', modality='colonoscopy', kind='unseen', image_dir='images', mask_dir='masks',
                         color='RGB', epochs=None, splits={'test': 'test.txt'}, counts={'test': 380},
                         sha256={'test': '2610383d5e6d7b117b90cbf23339acff74b46f44e5fb76975c80d6bd7cab9e43'},
                         grouping=None, known_test_duplicates=[],
                         notes=['Contains all 60 CVC-300 images (ids 149-208) and groups of identical frames.'])),
    ('ETIS-LaribPolypDB', dict(name='ETIS', modality='colonoscopy', kind='unseen', image_dir='images', mask_dir='masks',
                               color='RGB', epochs=None, splits={'test': 'test.txt'}, counts={'test': 196},
                               sha256={'test': '7ea5d91be3f77812c8742b05e34a1713133911fd6df4a5f2b8e11104f401553d'},
                               grouping=None, known_test_duplicates=[],
                               notes=['3 pairs of identical frames (some with different masks).'])),
])
UNSEEN_FOR_SOURCE = {'BUSI': ['STU'], 'DSB2018': ['MoNuSeg2018'], 'Kvasir': ['CVC-300', 'CVC-ColonDB', 'ETIS'],
                     'ISIC2018': ['PH2'], 'COVID19': ['COVID19_2'], 'CVC-ClinicDB': []}   # evaluated automatically after training
UNSEEN_FOLDER = {prof['name']: key for key, prof in DATASET_PROFILES.items() if prof['kind'] == 'unseen'}
UNSEEN_OF_MODALITY = {'colonoscopy': ['CVC-300', 'CVC-ColonDB', 'ETIS'], 'dermoscopy': ['PH2'], 'radiology': ['COVID19_2'],
                      'ultrasound': ['STU'], 'microscopy': ['MoNuSeg2018']}
VALID_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
MASK_SUFFIXES = ('', '_mask', '_Segmentation', '_segmentation', '_gt', '_lesion')
# >>> v6
# Locked external test sets (Amendment 2026-10-27 d): prepared folders written by Thesis/analysis/locked_set_check.py
# after their dated check report (exclusions final). Test-only and never in UNSEEN_FOR_SOURCE: no automatic evaluation;
# each is evaluated once, in evaluate mode, after all final runs (P3). units.csv = statistical unit (patient / volume).
LOCKED_PROFILES = OrderedDict([
    ('BUSBRA_locked', dict(
        name='BUS-BRA', modality='ultrasound', kind='unseen', locked=True, image_dir='images', mask_dir='masks', color='L',
        epochs=None, splits={'test': 'test.txt'}, counts={'test': 1874},
        sha256={'test': '6b24fed0b22ae938635adef85947d3bd2c7d43292270eb3f9b47ec001bc41b19'},
        grouping=dict(kind='unit', file='units.csv', column='unit',
                      sha256='52dbcdfb305f59573cc385b470e499b59264223453fe6f8a8c69e560338c492d'),
        known_test_duplicates=[],
        notes=['LOCKED secondary external ultrasound set (check report 2026-10-27: 1 of 1,875 images excluded by rule E6).',
               'Statistical unit = patient (units.csv from the BUS-BRA Case column; 1,063 patients).'])),
    ('PolypGen_locked', dict(
        name='PolypGen', modality='colonoscopy', kind='unseen', locked=True, image_dir='images', mask_dir='masks', color='RGB',
        epochs=None, splits={'test': 'test.txt'}, counts={'test': 1409},
        sha256={'test': '5d4e392a04c486693a3691197f6de583de64f74eb763bdb02187e2f9cd695854'},
        grouping=dict(kind='unit', file='units.csv', column='unit',
                      sha256='19b3766016a0a2124d5ed2b916fe89797932942fc5c0db57761f1ffefe367671'),
        known_test_duplicates=[],
        notes=['LOCKED primary external colonoscopy set (check report 2026-11-02: 128 of 1,537 single frames excluded, '
               '125 of them frames without a polyp; no centre excluded).',
               'Statistical unit = image (no patient or sequence ids exist); ids are prefixed with the centre C1-C6.',
               'Two pairs of pixel-identical consecutive frames in centre C5 are kept (check report).'])),
])
LOCKED_PROFILES.update([         # W9 Part U (DRAFT Amendment 2026-12-18 W9, records b, c): untouched breast-ultrasound sets
    ('BrEaST_locked', dict(
        name='BrEaST', modality='ultrasound', kind='unseen', locked=True, image_dir='images', mask_dir='masks', color='L',
        epochs=None, splits={'test': 'test.txt'}, counts={'test': 252},
        sha256={'test': '79ee05300d1019f7b23fb3bbe2c5f2175fd0f41e4fe137e360d3d1859723ce29'},
        grouping=dict(kind='unit', file='units.csv', column='unit',
                      sha256='6755e2852e8492abe4bf25f18823421d0bf2f15262cf2b1a0b92b4c4132f8841'),
        known_test_duplicates=[],
        notes=['UNTOUCHED breast-ultrasound set (TCIA BrEaST-Lesions_USG, CC BY 4.0; check report 2026-12-18: 252 lesion cases, '
               '0 excluded; 4 normal cases have no mask). Target = tumour mask OR other-lesion masks. RGBA images flattened on '
               'black. Statistical unit = case = patient (252).'])),
    ('BUSUCLM_locked', dict(
        name='BUS-UCLM', modality='ultrasound', kind='unseen', locked=True, image_dir='images', mask_dir='masks', color='L',
        epochs=None, splits={'test': 'test.txt'}, counts={'test': 260},
        sha256={'test': 'a7820f365b28fd8adac61771196f261594e28b95b1712d950d44244a352cb214'},
        grouping=dict(kind='unit', file='units.csv', column='unit',
                      sha256='920bdea250c59a8a2363caf6a5e5e546a5f5ab3aed4c280ebb107a2e6caef1f4'),
        known_test_duplicates=['CHVI_005'],     # pixel-identical to CHCO_000 (record 2026-12-18 c: sensitivity drops CHVI_005)
        notes=['UNTOUCHED breast-ultrasound set (Mendeley Data BUS-UCLM v3, CC BY 4.0; check report 2026-12-18: 264 lesion '
               'images, 4 excluded by E2 (HESN_002-005), normal images not used). Target = red or green mask pixels. '
               'Statistical unit = patient code (35).'])),
])
DATASET_PROFILES.update(LOCKED_PROFILES)
# <<< v6


class DatasetValidationError(RuntimeError):
    pass


def resolve_profile(path):
    """The dataset profile whose key is the last folder name(s) of `path` (exactly one must match)."""
    norm = path.replace('\\', '/').rstrip('/')
    hits = [k for k in DATASET_PROFILES if norm == k or norm.endswith('/' + k)]
    if len(hits) != 1:
        raise DatasetValidationError(
            f'DATA_PATH {path!r} does not end with exactly one known dataset folder {list(DATASET_PROFILES)} (matches: {hits})')
    return hits[0], DATASET_PROFILES[hits[0]]


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def stem_map(directory):
    """{stem: filename} of the image files in `directory`, plus stems that occur twice and non-image entries."""
    m, dup, other = {}, [], []
    for f in sorted(os.listdir(directory)):
        stem, ext = os.path.splitext(f)
        if os.path.isdir(os.path.join(directory, f)) or ext.lower() not in VALID_EXTS:
            other.append(f)
            continue
        if stem in m:
            dup.append(stem)
        m[stem] = f
    return m, dup, other


def read_split(path):
    """Ids listed in a split file: one per line; blank lines and '#' comments ignored; an image extension is stripped."""
    ids = []
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            base = os.path.basename(s.replace('\\', '/'))
            stem, ext = os.path.splitext(base)
            ids.append(stem if ext.lower() in VALID_EXTS else base)
    return ids


def validate_dataset(data_path, mode):
    """Fail-loud validation of ONE dataset folder. Returns (key, profile, records{split: [record]}, rows)."""
    rows, fails = [], []

    def check(name, ok, detail='', info=False):
        rows.append(dict(check=name, result='INFO' if info else ('PASS' if ok else 'FAIL'), detail=detail))
        if not ok and not info:
            fails.append(f'{name}: {detail}')
        return ok

    if not check('DATA_PATH exists', os.path.isdir(data_path), data_path):
        return None, None, None, rows, fails
    try:
        key, prof = resolve_profile(data_path)
    except DatasetValidationError as e:
        check('dataset identified from DATA_PATH', False, str(e))
        return None, None, None, rows, fails
    check('dataset identified from DATA_PATH', True, f"folder '{key}' -> {prof['name']} ({prof['modality']}, {prof['kind']})")
    if mode == 'train':
        check('dataset can be trained (has train/val/test)', prof['kind'] == 'seen',
              'seen dataset' if prof['kind'] == 'seen' else f"{prof['name']} is a test-only (unseen) dataset: use MODE='evaluate'")
    idir, mdir = os.path.join(data_path, prof['image_dir']), os.path.join(data_path, prof['mask_dir'])
    if not (check('image directory exists', os.path.isdir(idir), idir) & check('mask directory exists', os.path.isdir(mdir), mdir)):
        return key, prof, None, rows, fails
    imap, idup, iother = stem_map(idir)
    mmap, mdup, mother = stem_map(mdir)
    check('no duplicate image ids (same stem, two files)', not idup, f'{len(imap)} images; duplicates: {idup[:5]}')
    check('no duplicate mask ids', not mdup, f'{len(mmap)} masks; duplicates: {mdup[:5]}')
    if iother or mother:
        check('non-image entries ignored', True, f'images dir: {iother[:3]}; masks dir: {mother[:3]}', info=True)
    pairs = {s: next((s + suf for suf in MASK_SUFFIXES if s + suf in mmap), None) for s in imap}
    check('every image has a mask (same stem)', all(pairs.values()), f'without mask: {[s for s, m in pairs.items() if not m][:5]}')
    used = {m for m in pairs.values() if m}
    check('every mask has an image', set(mmap) <= used, f'masks without image: {sorted(set(mmap) - used)[:5]}')
    ids = {}
    for sp, rel in prof['splits'].items():
        p = os.path.join(data_path, rel)
        if not check(f'split file {rel} exists', os.path.isfile(p), p):
            continue
        h = sha256_file(p)
        check(f'split file {rel} = Phase-1 verified version (SHA-256)', h == prof['sha256'][sp],
              f'{h[:16]}... expected {prof["sha256"][sp][:16]}... (FINAL_DATASET_DECISIONS.md)')
        ids[sp] = read_split(p)
        dups = sorted({i for i in ids[sp] if ids[sp].count(i) > 1})
        check(f'{sp}: no duplicate ids', not dups, f'duplicates: {dups[:5]}')
        check(f'{sp}: every listed image exists', all(i in imap for i in ids[sp]),
              f'missing: {[i for i in ids[sp] if i not in imap][:5]}')
        check(f'{sp}: every listed image has a mask', all(pairs.get(i) for i in ids[sp] if i in imap),
              f'without mask: {[i for i in ids[sp] if i in imap and not pairs[i]][:5]}')
        check(f'{sp}: count = {prof["counts"][sp]}', len(ids[sp]) == prof['counts'][sp], f'found {len(ids[sp])}')
    if len(ids) != len(prof['splits']):
        return key, prof, None, rows, fails
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if a in ids and b in ids:
            ov = set(ids[a]) & set(ids[b])
            check(f'no {a}/{b} overlap', not ov, f'{len(ov)} shared: {sorted(ov)[:5]}')
    listed = set().union(*map(set, ids.values()))
    check('every image belongs to a split', set(imap) <= listed, f'not in any split: {sorted(set(imap) - listed)[:5]}')
    # grouping unit (patients / sequences / near-duplicate groups) must not cross splits
    group_of = {}
    g = prof['grouping']
    if g and g['kind'] == 'patient':
        rx = re.compile(g['regex'])
        group_of = {i: (rx.match(i).group(1) if rx.match(i) else None) for i in listed}
        check('patient id parsed from every file name', all(group_of.values()),
              f'unparsed: {[i for i, v in group_of.items() if not v][:5]}')
    elif g:
        gp = os.path.join(data_path, g['file'])
        if check(f"{g['file']} exists", os.path.isfile(gp), gp):
            check(f"{g['file']} = Phase-1 verified version (SHA-256)", sha256_file(gp) == g['sha256'], gp)
            gdf = pd.read_csv(gp, dtype={'id': str})
            group_of = dict(zip(gdf['id'], gdf[g['column']].astype(str)))
            check(f"every image has a {g['kind']}", all(i in group_of for i in listed),
                  f'missing: {[i for i in listed if i not in group_of][:5]}')
    if g and group_of:
        G = {sp: {group_of.get(i) for i in v} for sp, v in ids.items()}
        shared = {f'{a}&{b}': len(G[a] & G[b]) for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')) if a in G and b in G}
        check(f"no {g['kind']} shared between splits", not any(shared.values()),
              f"{ {sp: len(v) for sp, v in G.items()} } {g['kind']}s per split; shared {shared}")
    records = {sp: [dict(id=i, img=os.path.join(idir, imap[i]), mask=os.path.join(mdir, mmap[pairs[i]]),
                         case=(group_of.get(i) if g and g['kind'] == 'patient' else None),
                         group=group_of.get(i), color=prof['color']) for i in v] for sp, v in ids.items()}
    return key, prof, records, rows, fails


def make_run_id(parts):
    return '__'.join(parts + [datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%SZ')])


def new_run_dir(run_id):
    d = os.path.join(RESULTS_ROOT, run_id)
    if os.path.exists(d):
        raise FileExistsError(f'{d} already exists: a run is never overwritten')
    for sub in ('', 'predictions', 'figures', 'tables'):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d


DS_KEY = DS = RECORDS = None
SPLIT_COUNTS = {}
UNSEEN_TARGETS = []        # train mode: unseen datasets of the source modality (validated here, evaluated in step [10b])
RUN_ID = RUN_DIR = None
if MODE == 'analyze':
    RUN_ID = make_run_id(['analysis'])
    RUN_DIR = new_run_dir(RUN_ID)
    report(4, 'Dataset validation', 'SKIPPED', 'analyze mode reads finished runs, not a dataset')
else:
    DS_KEY, DS, RECORDS, _rows, _fails = validate_dataset(DATA_PATH, MODE)
    _w = max(len(r['check']) for r in _rows)
    print(f'Dataset validation of DATA_PATH = {DATA_PATH}')
    for r in _rows:
        print(f"  {r['result']:4s}  {r['check'].ljust(_w)}  {r['detail']}")
    if _fails:
        report(4, 'Dataset validation', 'FAIL', f'{len(_fails)} problem(s)')
        raise DatasetValidationError('Dataset validation failed:\n  - ' + '\n  - '.join(_fails))
    # >>> v6
    if MODE == 'evaluate' and EVAL_ALL_SPLITS:      # E2: score every image of a dataset that was never trained on
        RECORDS = {'test': [r for _sp in ('train', 'val', 'test') for r in RECORDS.get(_sp, [])]}
        DS = dict(DS, name=f"{DS['name']}-dev", kind='unseen', known_test_duplicates=[],
                  notes=list(DS['notes']) + ['EVAL_ALL_SPLITS: all splits merged into one evaluation set (development target).'])
    # <<< v6
    SPLIT_COUNTS = {sp: len(v) for sp, v in RECORDS.items()}
    print(f"\nDataset: {DS['name']} | modality {DS['modality']} | {DS['kind']} | colour mode {DS['color']} | "
          f"split counts {SPLIT_COUNTS}" + (f" | epochs {DS['epochs']}" if DS['epochs'] else ''))
    print('Structure:', {k: DS[k] for k in ('image_dir', 'mask_dir')}, '| split files', DS['splits'])
    for n in DS['notes']:
        print('  NOTE:', n)
    if MODE == 'train' and AUTO_UNSEEN_EVAL and UNSEEN_FOR_SOURCE.get(DS['name']):
        if not UNSEEN_ROOT:
            report(4, 'Dataset validation', 'FAIL', 'UNSEEN_ROOT is not set (needed for the automatic unseen evaluation)')
            raise DatasetValidationError('set UNSEEN_ROOT to the WavDisNet_v5_UNSEEN folder (or AUTO_UNSEEN_EVAL = False)')
        print(f"\nUnseen datasets of the source modality ({DS['modality']}), validated before training:")
        _ufails = []
        for _u in UNSEEN_FOR_SOURCE[DS['name']]:
            _up = os.path.join(UNSEEN_ROOT, UNSEEN_FOLDER[_u])
            _uk, _upr, _urec, _urows, _uf = validate_dataset(_up, 'evaluate')
            print(f"  {'PASS' if not _uf else 'FAIL'}  {_u:12s} {sum(r['result'] == 'PASS' for r in _urows)} checks passed, "
                  f"{len(_urec['test']) if _urec else 0} images  {_up}")
            for _x in _uf:
                print('        FAIL:', _x)
            _ufails += [f'{_u}: {_x}' for _x in _uf]
            if not _uf:
                UNSEEN_TARGETS.append(dict(name=_u, path=_up, profile=_upr, records=_urec['test']))
                for _n in _upr['notes']:
                    print(f'        NOTE: {_n}')
        # >>> v6
        if CLINICDB_DEV and DS['name'] == 'Kvasir':   # E2 (amendment 2026-10-21): polyp development target, never trained on
            _cp = os.path.join(os.path.dirname(os.path.normpath(DATA_PATH)), 'cvc', 'PNG')
            _ckey, _cpr, _crec, _crows, _cf = validate_dataset(_cp, 'evaluate')
            _call = [r for _sp in ('train', 'val', 'test') for r in (_crec or {}).get(_sp, [])]
            print(f"  {'PASS' if not _cf else 'FAIL'}  {'CVC-ClinicDB-dev':12s} {sum(r['result'] == 'PASS' for r in _crows)} checks "
                  f"passed, {len(_call)} images (all three splits)  {_cp}")
            for _x in _cf:
                print('        FAIL:', _x)
            _ufails += [f'CVC-ClinicDB-dev: {_x}' for _x in _cf]
            if not _cf:
                UNSEEN_TARGETS.append(dict(name='CVC-ClinicDB-dev', path=_cp, records=_call, profile=dict(
                    _cpr, name='CVC-ClinicDB-dev', kind='unseen', known_test_duplicates=[],
                    notes=['Polyp development target since 2026-10-21 (all 612 images, sequence-disjoint splits merged). '
                           'Used for selection from then on: report as development, not as unseen-domain evidence.'])))
        # <<< v6
        if _ufails:
            report(4, 'Dataset validation', 'FAIL', f'{len(_ufails)} problem(s) in the unseen datasets')
            raise DatasetValidationError('Unseen dataset validation failed:\n  - ' + '\n  - '.join(_ufails))
    if MODE == 'train':
        if RESUME_FROM:
            RUN_ID = os.path.basename(os.path.normpath(RESUME_FROM))
        else:
            RUN_ID = make_run_id([DS['name'], MODEL_VARIANT, f'seed{SEED}'])
    else:
        RUN_ID = make_run_id([DS['name'], 'evaluate'])
    RUN_DIR = new_run_dir(RUN_ID)
    with open(os.path.join(RUN_DIR, 'dataset_validation.json'), 'w') as f:
        json.dump(dict(data_path=DATA_PATH, profile_key=DS_KEY, dataset=DS['name'], modality=DS['modality'], kind=DS['kind'],
                       split_counts=SPLIT_COUNTS, checks=_rows, notes=DS['notes'],
                       unseen_targets=[dict(name=t['name'], path=t['path'], images=len(t['records'])) for t in UNSEEN_TARGETS]),
                  f, indent=1)
    report(4, 'Dataset validation', 'PASS', f"{DS['name']}: {SPLIT_COUNTS}" +
           (f" + unseen {[t['name'] for t in UNSEEN_TARGETS]}" if UNSEEN_TARGETS else ''))
print('RUN_ID  =', RUN_ID)
print('RUN_DIR =', RUN_DIR)

# %%
# ======================================================================================================================
# [5] Dataset loading (RAM cache at 352 px, official order: resize -> augment) and statistics
# ======================================================================================================================
begin_step(5, 'Dataset loading and statistics')
try:
    import cv2
except ImportError:
    cv2 = None
from scipy import ndimage as ndi

CACHE = {}


def _load_image(rec):
    """Colour handling of the official MADGNet loaders: 'L' = grey replicated to 3 channels; 'DSB' = official
    DataScienceBowl2018Dataset rule (Otsu-based inversion of bright-background images)."""
    img = Image.open(rec['img'])
    if rec['color'] == 'L':
        return img.convert('L')
    if rec['color'] == 'DSB':
        if cv2 is None:
            raise ImportError('cv2 (OpenCV) is required for the DSB2018 colour rule')
        img = img.convert('RGB')
        gray = cv2.cvtColor(np.array(img), cv2.COLOR_BGR2GRAY)
        _, a = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
        if np.count_nonzero(a) > a.size / 2:
            img = Image.fromarray(cv2.bitwise_not(gray))
        return img
    return img.convert('RGB')


def _load_mask(rec):
    m = np.array(Image.open(rec['mask']).convert('L'))
    if 0 < m.max() <= 1:          # masks stored as 0/1
        m = m * 255
    return Image.fromarray(m.astype(np.uint8))


def _prep(rec, size):
    img, mask = _load_image(rec), _load_mask(rec)
    orig_img, orig_mask = img.size, mask.size
    img = np.array(img.resize((size, size), Image.BILINEAR))
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, -1)
    mask = (np.array(mask.resize((size, size), Image.BILINEAR)) >= 128).astype(np.uint8)
    return img.transpose(2, 0, 1), mask[None], orig_img, orig_mask


def get_cache(split, size=None, records=None, tag=None):
    """Decode + resize every image of a split once (RAM, uint8). Any unreadable file raises (no substitution).
    `records` / `tag`: another validated record list (the unseen datasets of step [10b]) cached under its own key."""
    size = size or IMAGE_SIZE
    key = (tag or split, size)
    if key not in CACHE:
        recs = RECORDS[split] if records is None else records
        with ThreadPoolExecutor(NUM_LOADER_THREADS) as ex:
            out = list(tqdm(ex.map(lambda r: _prep(r, size), recs), total=len(recs), desc=f'loading {tag or split}',
                            mininterval=TQDM_MININTERVAL, leave=False))
        CACHE[key] = dict(img=torch.from_numpy(np.stack([o[0] for o in out])), mask=torch.from_numpy(np.stack([o[1] for o in out])),
                          orig=[o[2] for o in out], orig_mask=[o[3] for o in out], ids=[r['id'] for r in recs],
                          cases=[r['case'] for r in recs], groups=[r['group'] for r in recs], recs=recs, split=split)
    return CACHE[key]


# >>> v6
if DEBUG_MAX_EVAL_IMAGES:        # verification suite only: shrink every val / test / unseen set (never set for an experiment)
    _get_cache_full = get_cache

    def get_cache(split, size=None, records=None, tag=None):
        c = _get_cache_full(split, size, records, tag)
        if split != 'train' and not c.get('_debug_subset'):
            n = int(DEBUG_MAX_EVAL_IMAGES)
            c = dict(c, **{k: c[k][:n] for k in ('img', 'mask', 'orig', 'orig_mask', 'ids', 'cases', 'groups', 'recs', 'dist', 'bnd')
                           if k in c}, _debug_subset=True)
            CACHE[(tag or split, size or IMAGE_SIZE)] = c
        return c


# <<< v6
def add_esdm_targets(cache):
    """Boundary and distance-map targets for MADGNet's E-SDM sub-tasks. The official repository does not release its
    target-generation code: boundary = 3x3 morphological gradient, distance = Euclidean distance transform of the
    foreground normalised to [0, 1] per image (reconstruction, documented in the Architecture document)."""
    if 'dist' in cache:
        return cache
    m = cache['mask'][:, 0].numpy().astype(bool)
    dist = np.zeros(m.shape, np.float16)
    bnd = np.zeros(m.shape, np.uint8)
    for i in range(len(m)):
        if m[i].any():
            d = ndi.distance_transform_edt(m[i])
            dist[i] = d / max(d.max(), 1e-6)
            bnd[i] = ndi.binary_dilation(m[i]) ^ ndi.binary_erosion(m[i])
    cache['dist'] = torch.from_numpy(dist)[:, None]
    cache['bnd'] = torch.from_numpy(bnd)[:, None]
    return cache


def _ahash(cache, k=16):
    x = F.adaptive_avg_pool2d(cache['img'].float().mean(1, keepdim=True), k).flatten(1)
    return (x > x.median(dim=1, keepdim=True).values).numpy()


def near_duplicates_within_dataset(max_hamming=4):
    """Informational: (train image, val/test image) pairs whose 16x16 average hashes differ in <= 4 of 256 bits
    (the Phase-1 audit rule). Nothing is removed."""
    H = _ahash(get_cache('train'))
    rows = []
    for sp in ('val', 'test'):
        c = get_cache(sp)
        Hc = _ahash(c)
        for i in range(len(Hc)):
            d = (H != Hc[i]).sum(1)
            j = int(d.argmin())
            if d[j] <= max_hamming:
                rows.append(dict(split=sp, id=c['ids'][i], train_id=get_cache('train')['ids'][j], hamming=int(d[j])))
    return pd.DataFrame(rows, columns=['split', 'id', 'train_id', 'hamming'])


DATA_STATS = {}
if MODE == 'analyze':
    report(5, 'Dataset loading and statistics', 'SKIPPED', 'analyze mode')
else:
    _t0 = time.time()
    _splits = ['train', 'val', 'test'] if MODE == 'train' else ['test']
    _stat_rows = []
    for sp in _splits:
        c = get_cache(sp)
        fg = c['mask'].float().mean(dim=(1, 2, 3)).numpy()
        w = [s[0] for s in c['orig']]; h = [s[1] for s in c['orig']]
        diff_size = sum(a != b for a, b in zip(c['orig'], c['orig_mask']))
        n_groups = len({g for g in c['groups'] if g is not None})
        _stat_rows.append(dict(split=sp, images=len(c['ids']), width=f'{min(w)}-{max(w)}', height=f'{min(h)}-{max(h)}',
                               distinct_sizes=len(set(c['orig'])), image_mask_size_differs=diff_size,
                               mask_fg_mean=round(float(fg.mean()), 4), mask_fg_min=round(float(fg.min()), 5),
                               mask_fg_max=round(float(fg.max()), 4), empty_masks=int((fg == 0).sum()),
                               groups=n_groups if n_groups else '-'))
    DATA_STATS['splits'] = _stat_rows
    print(pd.DataFrame(_stat_rows).to_string(index=False))
    print('(mask statistics at 352 px after the >= 128 threshold; "groups" = patients / sequences / near-duplicate groups)')
    if MODE == 'train':
        _nd = near_duplicates_within_dataset()
        _nd.to_csv(os.path.join(RUN_DIR, 'tables', 'near_duplicates_train_vs_val_test.csv'), index=False)
        DATA_STATS['near_duplicates'] = _nd.groupby('split').size().to_dict() if len(_nd) else {}
        print(f"Near-duplicates of training images (aHash <= 4/256, informational, nothing removed): "
              f"{DATA_STATS['near_duplicates'] or 'none'}")
        if MODEL_VARIANTS[MODEL_VARIANT].startswith('madgnet'):
            for sp in ('train', 'val'):
                add_esdm_targets(get_cache(sp))
            print('E-SDM boundary / distance targets built for train and val.')
    DATA_STATS['load_time_s'] = round(time.time() - _t0, 1)
    with open(os.path.join(RUN_DIR, 'tables', 'dataset_statistics.json'), 'w') as f:
        json.dump(DATA_STATS, f, indent=1)
    report(5, 'Dataset loading and statistics', 'PASS', f"{sum(r['images'] for r in _stat_rows)} images cached in "
           f"{DATA_STATS['load_time_s']} s")

# %% [markdown]
# ## Wavelet operators (from wavdisnet-v4, unchanged) + odd-size handling
#
# `HaarDWT2D` / `HaarIDWT2D` are copied verbatim from `wavdisnet-v4.ipynb` (orthonormal 2-D Haar, verified there to
# reconstruct with max error 3.6e-07). The only addition is `dwt_padded` / `idwt_cropped`, because at the reference input
# size 352 the deepest ResNet feature is 11x11 (odd) and v4's slicing DWT assumed even sizes (v4 used 256 px).

# %%
class HaarDWT2D(nn.Module):
    """2D Haar DWT (orthonormal). (N,C,H,W) -> LL, LH, HL, HH each (N,C,H/2,W/2). Copied from wavdisnet-v4."""
    def forward(self, x):
        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]
        ll = (x00 + x01 + x10 + x11) * 0.5
        lh = (-x00 - x01 + x10 + x11) * 0.5
        hl = (-x00 + x01 - x10 + x11) * 0.5
        hh = (x00 - x01 - x10 + x11) * 0.5
        return ll, lh, hl, hh


class HaarIDWT2D(nn.Module):
    """Inverse 2D Haar DWT. Copied from wavdisnet-v4 (with the v3 0.5-factor fix)."""
    def forward(self, ll, lh, hl, hh):
        N, C, H2, W2 = ll.size()
        x00 = (ll - lh - hl + hh) * 0.5
        x01 = (ll - lh + hl - hh) * 0.5
        x10 = (ll + lh - hl - hh) * 0.5
        x11 = (ll + lh + hl + hh) * 0.5
        out = torch.zeros((N, C, H2 * 2, W2 * 2), device=ll.device, dtype=ll.dtype)
        out[:, :, 0::2, 0::2] = x00
        out[:, :, 0::2, 1::2] = x01
        out[:, :, 1::2, 0::2] = x10
        out[:, :, 1::2, 1::2] = x11
        return out


_DWT, _IDWT = HaarDWT2D(), HaarIDWT2D()


def dwt_padded(x):
    H, W = x.shape[-2:]
    if H % 2 or W % 2:
        x = F.pad(x, (0, W % 2, 0, H % 2), mode='replicate')
    return (*_DWT(x), (H, W))


def idwt_cropped(ll, lh, hl, hh, hw):
    return _IDWT(ll, lh, hl, hh)[..., :hw[0], :hw[1]]


_t = torch.randn(2, 8, 11, 13)
assert torch.allclose(idwt_cropped(*dwt_padded(_t)), _t, atol=1e-5), 'Haar DWT/IDWT round trip failed'
print('Haar DWT -> IDWT round trip (odd size 11x13) max error:', (idwt_cropped(*dwt_padded(_t)) - _t).abs().max().item())

# %% [markdown]
# ## Feature-statistics perturbation: DSU, MixStyle and the proposed Wavelet-Band Uncertainty (WBU)
#
# * **DSU** (Li et al., ICLR 2022, Eqs. 1–7) and **MixStyle** (Zhou et al., ICLR 2021, Eqs. 5–7) are implemented as
#   published (comparison baselines / ablations).
# * **WBU (proposed)**: Haar-decompose the feature map; resample the LL band's channel mean/std with DSU's uncertainty
#   model; independently resample the RMS energy of **each** detail band (LH, HL, HH) from a Gaussian whose spread is the
#   batch variability of that band's energy; reconstruct with IDWT. DSU is the special case in which all four band gains
#   are tied (Proposition 1 in the Architecture document; checked numerically below). Training only; identity at test time;
#   no parameters.
# * Variants for ablation: `wbu_ll` (LL band only — the band choice of DG-DETR's wavelet style augmentation) and
#   `wbu_hf` (detail bands only).

# %%
class FeatureStatPerturbation(nn.Module):
    MODES = ('dsu', 'mixstyle', 'wbu', 'wbu_ll', 'wbu_hf')

    def __init__(self, mode, p=0.5, eps=1e-6, mix_alpha=0.1):
        super().__init__()
        assert mode in self.MODES, mode
        self.mode, self.p, self.eps = mode, p, eps
        self.beta = torch.distributions.Beta(mix_alpha, mix_alpha)

    def _sqrtvar(self, v):                       # DSU Eqs. 3-4: batch std of a statistic (1/B normalisation)
        return (v.var(dim=0, keepdim=True, unbiased=False) + self.eps).sqrt()

    def _dsu(self, x):                           # DSU Eqs. 1-7 (AdaIN form)
        mu = x.mean(dim=(2, 3), keepdim=True)
        sig = (x.var(dim=(2, 3), keepdim=True, unbiased=False) + self.eps).sqrt()
        beta = mu + torch.randn_like(mu) * self._sqrtvar(mu)
        gamma = sig + torch.randn_like(sig) * self._sqrtvar(sig)
        return (x - mu) / sig * gamma + beta

    def _mixstyle(self, x):                      # MixStyle Eqs. 5-7, random shuffle, statistics detached as in the paper
        B = x.size(0)
        mu = x.mean(dim=(2, 3), keepdim=True).detach()
        sig = (x.var(dim=(2, 3), keepdim=True, unbiased=False) + self.eps).sqrt().detach()
        lmda = self.beta.sample((B, 1, 1, 1)).to(x)
        perm = torch.randperm(B, device=x.device)
        return (x - mu) / sig * (lmda * sig + (1 - lmda) * sig[perm]) + (lmda * mu + (1 - lmda) * mu[perm])

    def _energy_resample(self, d):               # WBU Eq. (W3): orientation-specific detail-energy resampling
        s = (d.pow(2).mean(dim=(2, 3), keepdim=True) + self.eps).sqrt()
        g = (s + torch.randn_like(s) * self._sqrtvar(s)).clamp_min(0.0)
        return d * (g / s)

    def _wbu(self, x):
        ll, lh, hl, hh, hw = dwt_padded(x)
        if self.mode in ('wbu', 'wbu_ll'):
            ll = self._dsu(ll)                   # WBU Eq. (W2): DSU restricted to the LL band
        if self.mode in ('wbu', 'wbu_hf'):
            lh, hl, hh = self._energy_resample(lh), self._energy_resample(hl), self._energy_resample(hh)
        return idwt_cropped(ll, lh, hl, hh, hw)

    def forward(self, x):
        if not self.training or x.size(0) < 2 or random.random() >= self.p:
            return x
        x32 = x.float()
        out = self._dsu(x32) if self.mode == 'dsu' else self._mixstyle(x32) if self.mode == 'mixstyle' else self._wbu(x32)
        return out.to(x.dtype)


def attach_perturbation(net, module_names, mode, p):
    """Inserts the perturbation after the named sub-modules with forward hooks (no change to the host code)."""
    perturbers = nn.ModuleList([FeatureStatPerturbation(mode, p) for _ in module_names])
    for name, P in zip(module_names, perturbers):
        net.get_submodule(name).register_forward_hook(lambda m, i, o, P=P: P(o))
    return perturbers


# >>> v6
# ---------------------------------------------------------------------------------------------------------------------
# v6 pilot components (Thesis/WavDisNet_Pilot_Plan.md). Every name below is new; no v5 object is changed.
#
# BandGate (repaired v4 AFFD). At a feature map F (B, C, H, W): (A, D_h, D_v, D_d) = DWT(F) (one-level orthonormal Haar).
#   u_k     = [GAP(A) ; log RMS(D_k)]                                   in R^{2C}, k in {LH, HL, HH}
#   alpha_k = GATE_MAX * sigmoid(W2_k ReLU(W1_k u_k + b1_k) + b2_k)      in (0, GATE_MAX)^C   (per sample and channel)
#   F'      = IDWT(A, alpha_h * D_h, alpha_v * D_v, alpha_d * D_d)      (A = LL band is never modified)
#   W2_k = 0, b2_k = 0 at initialisation -> alpha = 1 exactly -> F' = F up to float round-off (identity start).
#   Always active (training and inference), float32. Repairs w.r.t. v4 AFFD: band ENERGY (log RMS) instead of the
#   near-zero GAP of a detail band, per-channel instead of one scalar gain, identity initialisation, range (0, 2).
#
# Band-perturbation consistency. For a training micro-batch x (after the v5 augmentation) with label y:
#   L = L_ESDM(f(x), y) + lambda(t) * L_cons,   L_cons = mean_i [1 - softDice(sigmoid f(T(x))_i, sg[sigmoid f(x)_i])]
#   f(.) = final output map; sg = stop-gradient (target = the clean prediction of the SAME step); T(x) is never
#   supervised with y, so any effect comes from the invariance term. T = image band perturbation (below). BatchNorm
#   running statistics are frozen during the f(T(x)) pass (they keep describing clean source images, as in v5).
#   lambda(t) ramps linearly 0 -> CONS_LAMBDA over the first CONS_RAMP_FRAC of the epochs.
#
# Image band perturbation T (input-level analogue of WBU: the same LL / detail-band decomposition, explicit bounded
#   ranges instead of batch statistics): IBP_LEVELS-level Haar; every detail band (level, orientation) x g,
#   log g ~ U(log IBP_DETAIL_GAIN); coarsest approximation band: contrast c and brightness b (and a colour factor r_ch for
#   colour images only): A <- c (A - mean A) + b r_ch mean A; IDWT; clamp to [0, 1].
# ---------------------------------------------------------------------------------------------------------------------
class BandGate(nn.Module):
    BANDS = ('LH', 'HL', 'HH')

    def __init__(self, channels, reduction=None, eps=1e-6):
        super().__init__()
        self.channels, self.eps = channels, eps
        hidden = max(channels // (reduction or GATE_REDUCTION), 4)
        self.mlp = nn.ModuleList([nn.Sequential(nn.Linear(2 * channels, hidden), nn.ReLU(inplace=True),
                                                nn.Linear(hidden, channels)) for _ in self.BANDS])
        for m in self.mlp:
            nn.init.zeros_(m[2].weight)
            nn.init.zeros_(m[2].bias)
        self.record, self.last_alpha = False, None        # record = keep the last gains (mechanism statistics only)

    def gains(self, ll, details):
        g = ll.mean(dim=(2, 3))
        return torch.stack([GATE_MAX * torch.sigmoid(mlp(torch.cat([g, 0.5 * torch.log(d.pow(2).mean(dim=(2, 3)) + self.eps)], 1)))
                            for mlp, d in zip(self.mlp, details)], 1)                     # (B, 3, C)

    def forward(self, x):
        if x.dim() != 4 or x.size(1) != self.channels:
            raise RuntimeError(f'BandGate({self.channels}) received a tensor of shape {tuple(x.shape)}')
        with torch.autocast(x.device.type, enabled=False):
            ll, lh, hl, hh, hw = dwt_padded(x.float())
            a = self.gains(ll, (lh, hl, hh))
            if self.record:
                self.last_alpha = a.detach()
            out = idwt_cropped(ll, lh * a[:, 0, :, None, None], hl * a[:, 1, :, None, None], hh * a[:, 2, :, None, None], hw)
        return out.to(x.dtype)


def attach_gate(net, module_names, channels):
    """BandGate after the named sub-modules (forward hooks; registered AFTER attach_perturbation, so WBU / DSU acts first)."""
    gates = nn.ModuleList([BandGate(c) for c in channels])
    for name, G in zip(module_names, gates):
        net.get_submodule(name).register_forward_hook(lambda m, i, o, G=G: G(o))
    return gates


def fourier_band_gains(x, gains, levels):
    """C2 (amendment 2026-10-20 b): multiply the 2-D Fourier spectrum of x (B, C, H, W) by the Haar detail-band gains placed
    on the ideal frequency regions of each Haar band: level l (0 = finest) = square annulus 0.5/2^(l+1) < max(|fx|, |fy|)
    <= 0.5/2^l cycles/pixel; LH = |fy| high and |fx| low (Haar LH here is high-pass along rows), HL = |fx| high and |fy|
    low, HH = both high; the LL region keeps gain 1. The mask is real and symmetric -> real image; shared by the channels."""
    B, H, W = x.size(0), x.size(-2), x.size(-1)
    ay = torch.fft.fftfreq(H, device=x.device).abs()[:, None]
    ax = torch.fft.fftfreq(W, device=x.device).abs()[None, :]
    G = torch.ones(B, 1, H, W, device=x.device)
    for lvl in range(levels):
        hi = 0.5 / 2 ** lvl
        lo = hi / 2
        inside = (ay <= hi) & (ax <= hi)
        yh, xh = ay > lo, ax > lo
        for k, m in enumerate((inside & yh & ~xh, inside & xh & ~yh, inside & xh & yh)):
            G = torch.where(m, gains[lvl][:, k, None, None, None], G)
    return torch.fft.ifft2(torch.fft.fft2(x) * G).real


def wa_init(model):
    """I1: running equal-weight average of the floating-point parameters (fp32 copies, same device)."""
    return dict(n=0, avg={k: p.detach().float().clone() for k, p in model.named_parameters()})


@torch.no_grad()
def wa_update(wa, model):
    wa['n'] += 1
    for k, p in model.named_parameters():
        wa['avg'][k].add_(p.detach().float() - wa['avg'][k], alpha=1.0 / wa['n'])   # avg_n = avg_{n-1} + (p - avg_{n-1}) / n


@torch.no_grad()
def wa_apply(model, wa):
    """Copy the averaged parameters into the model (buffers untouched; call bn_recompute afterwards)."""
    for k, p in model.named_parameters():
        p.copy_(wa['avg'][k].to(p.dtype))


@torch.no_grad()
def bn_recompute(model, batches):
    """Recompute BatchNorm running statistics as a cumulative average over `batches` (train mode, no gradients)."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats(); m.momentum = None
    was_training = model.training
    model.train()
    n = 0
    for x in batches:
        model(x); n += 1
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.train(was_training)
    return n


# F1 content-adaptive DCT frequency selection (amendment 2026-10-25 e; port of the authors' "v5" MFCA): the official MFCA
# averages its 16 DCT-basis responses with weight 1/16; here each image gets w = softmax(MLP(GAP(x)) / T). With uniform w
# (zero last layer) the forward equals the official one up to float rounding (verification check L15).
def _adct_forward(self, x):
    B = x.shape[0]
    x_pooled = x
    if x.shape[2] != self.dct_h or x.shape[3] != self.dct_w:
        x_pooled = F.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))
    logits = self.freq_selector(self.average_channel_pooling(x_pooled).flatten(1))
    w = torch.softmax(logits.float() / max(float(self.temperature), ADCT_T_MIN), dim=1)
    self._last_freq_weights = w
    f_avg = f_max = f_min = 0
    for i in range(self.num_freq):
        xs = x_pooled * getattr(self, f'dct_weight_{i}')
        wi = w[:, i].view(B, 1, 1, 1).to(xs.dtype)
        f_avg = f_avg + wi * self.average_channel_pooling(xs)
        f_max = f_max + wi * self.max_channel_pooling(xs)
        f_min = f_min + wi * (-self.max_channel_pooling(-xs))
    return x * torch.sigmoid(self.fc(f_avg) + self.fc(f_max) + self.fc(f_min)).expand_as(x)


_ADCT_CLASSES = {}


def attach_adaptive_mfca(net):
    """F1: turn every official MultiFrequencyChannelAttention of `net` into its adaptive version (class swap + a
    `freq_selector` submodule). The selectors are built under a fixed seed 0 inside fork_rng: the host's initial weights and
    the global random stream stay those of MADGNet. Returns the list of adaptive blocks (decoder order)."""
    targets = [m for m in net.modules() if type(m).__name__ == 'MultiFrequencyChannelAttention']
    for m in targets:
        base = type(m)
        if base not in _ADCT_CLASSES:
            _ADCT_CLASSES[base] = type('AdaptiveMFCA', (base,), {'forward': _adct_forward})
        c = m.fc[0].in_channels
        hidden = max(c // ADCT_REDUCTION, m.num_freq)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            sel = nn.Sequential(nn.Linear(c, hidden, bias=False), nn.ReLU(inplace=True), nn.Linear(hidden, m.num_freq))
            nn.init.normal_(sel[-1].weight, std=ADCT_INIT_STD)
            nn.init.zeros_(sel[-1].bias)
        m.freq_selector = sel
        m.temperature = ADCT_INFER_T
        m._last_freq_weights = None
        m.__class__ = _ADCT_CLASSES[base]
    return targets


def adct_settings(dataset):
    s = dict(ADCT_SETTINGS['default'])
    s.update(ADCT_SETTINGS.get(dataset, {}))
    return s


def adct_temperature(epoch1, epochs, s):
    """Cosine T_start -> T_end over the epochs; epoch1 is 1-based (the authors' convention)."""
    return s['T_end'] + (s['T_start'] - s['T_end']) * 0.5 * (1 + math.cos(math.pi * epoch1 / epochs))


def adct_lambda(epoch1, s):
    return 0.0 if epoch1 <= s['warmup'] else s['lam'] * min((epoch1 - s['warmup']) / ADCT_RAMP_EPOCHS, 1.0)


def adct_set_temperature(blocks, T):
    for m in blocks:
        m.temperature = float(T)


def adct_mi_loss(blocks):
    """-mean over blocks of [H(mean_b w) - mean_b H(w)]: maximal when images use different bands with focused weights."""
    mis = []
    for m in blocks:
        w = m._last_freq_weights
        if w is None or w.size(0) < 2:
            continue
        mw = w.mean(0)
        mis.append(-(mw * mw.clamp_min(1e-8).log()).sum() + (w * w.clamp_min(1e-8).log()).sum(1).mean())
    return -torch.stack(mis).mean() if mis else None


@torch.no_grad()
def adct_weight_stats(blocks):
    """Training log: max weight, entropy (nats) and inter-sample SD of the routing weights, means over blocks."""
    W = [m._last_freq_weights for m in blocks if m._last_freq_weights is not None]
    if not W:
        return {}
    return dict(adct_maxw=float(np.mean([float(w.max(1).values.mean()) for w in W])),
                adct_entropy=float(np.mean([float(-(w * w.clamp_min(1e-8).log()).sum(1).mean()) for w in W])),
                adct_istd=float(np.mean([float(w.std(0).mean()) if w.size(0) > 1 else 0.0 for w in W])))


@torch.no_grad()
def routing_statistics(model, cache, label, max_images=300):
    """F1 diagnostic (descriptive): routing weights at the inference temperature, per adaptive block."""
    blocks = getattr(model, 'adct_blocks', None)
    if not blocks:
        return None
    model.eval()
    adct_set_temperature(blocks, ADCT_INFER_T)
    n = min(len(cache['ids']), max_images)
    acc = [[] for _ in blocks]
    for _, b in iterate(cache, torch.arange(n), 8, False):
        with torch.autocast(DEVICE.type, enabled=USE_AMP and DEVICE.type == 'cuda'):
            model(b['img'])
        for k, m in enumerate(blocks):
            acc[k].append(m._last_freq_weights.float().cpu())
    rows = []
    for k, a in enumerate(acc):
        w = torch.cat(a)
        counts = torch.bincount(w.argmax(1), minlength=w.size(1))
        rows.append(dict(set=label, block=k, images=len(w), max_weight=float(w.max(1).values.mean()),
                         entropy=float(-(w * w.clamp_min(1e-8).log()).sum(1).mean()), intersample_std=float(w.std(0).mean()),
                         unique_dominant=int((counts > 0).sum()), mean_w=json.dumps([round(float(v), 6) for v in w.mean(0)]),
                         dominant_counts=json.dumps(counts.tolist())))
    return pd.DataFrame(rows)


def js_divergence(p, q):
    p, q = np.asarray(p, float) + 1e-12, np.asarray(q, float) + 1e-12
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * (p * np.log(p / m)).sum() + 0.5 * (q * np.log(q / m)).sum())


def image_band_perturbation(x, gen, levels=None, detail=True, fourier=False, detail_gain=None):
    """T(x) for an image batch x in [0, 1], shape (B, 3, H, W). Same number of random draws for every batch (exact
    reproducibility with a seeded generator); grey images (3 identical channels) stay grey. detail=False (B3 ablation):
    the detail-band gains are drawn as usual (identical random stream) and then replaced by 1. fourier=True (C2): the
    same drawn gains act on the Fourier regions of the Haar bands instead of the Haar bands (fourier_band_gains)."""
    levels = levels or IBP_LEVELS
    B, dev = x.size(0), x.device

    def U(lo, hi, *shape):
        return lo + (hi - lo) * torch.rand(*shape, device=dev, generator=gen)

    grey = ((x[:, 0] == x[:, 1]) & (x[:, 1] == x[:, 2])).flatten(1).all(1)
    with torch.autocast(dev.type, enabled=False):
        ll, details, sizes = x.float(), [], []
        for _ in range(levels):
            ll, lh, hl, hh, hw = dwt_padded(ll)
            details.append((lh, hl, hh))
            sizes.append(hw)
        dg = IBP_DETAIL_GAIN if detail_gain is None else detail_gain     # I3b: wider range, same number of draws
        lo, hi = math.log(dg[0]), math.log(dg[1])
        gains = [torch.exp(U(lo, hi, B, 3)) for _ in range(levels)]
        drawn = gains
        if not detail or fourier:
            gains = [torch.ones_like(g) for g in gains]
        contrast = U(*IBP_CONTRAST, B, 1, 1, 1)
        bright = U(*IBP_BRIGHTNESS, B, 1, 1, 1)
        colour = torch.where(grey[:, None, None, None], torch.ones(B, 3, 1, 1, device=dev), U(*IBP_COLOUR, B, 3, 1, 1))
        mu = ll.mean(dim=(2, 3), keepdim=True)
        ll = contrast * (ll - mu) + bright * colour * mu
        for lvl in reversed(range(levels)):
            lh, hl, hh = (d * gains[lvl][:, k, None, None, None] for k, d in enumerate(details[lvl]))
            ll = idwt_cropped(ll, lh, hl, hh, sizes[lvl])
        if fourier and detail:
            ll = fourier_band_gains(ll, drawn, levels)
    return ll.clamp(0, 1).to(x.dtype)


def appearance_augment(x, gen, p=None, detail=True, fourier=False, detail_gain=None):
    """ERM+ (B arms, amendment 2026-10-17): every image of the batch is augmented with probability AUG_P:
    x <- clamp(noise(gamma(T(x))), 0, 1); T = image band perturbation, gamma log-uniform in AUG_GAMMA, additive Gaussian
    noise with sigma ~ U(AUG_NOISE_SIGMA) (one noise field for grey images, per channel for colour images). Fixed number of
    random draws per batch (reproducible with a seeded generator). detail=False: B3 ablation (detail-band gains = 1, same
    random stream as B1). Returns (augmented batch, fraction augmented)."""
    p = AUG_P if p is None else p
    B, dev = x.size(0), x.device
    grey = ((x[:, 0] == x[:, 1]) & (x[:, 1] == x[:, 2])).flatten(1).all(1)
    with torch.autocast(dev.type, enabled=False):
        x32 = x.float()
        sel = torch.rand(B, device=dev, generator=gen) < p
        xt = image_band_perturbation(x32, gen, detail=detail, fourier=fourier, detail_gain=detail_gain)
        lo, hi = math.log(AUG_GAMMA[0]), math.log(AUG_GAMMA[1])
        g = torch.exp(lo + (hi - lo) * torch.rand(B, 1, 1, 1, device=dev, generator=gen))
        xt = xt.clamp_min(1e-6) ** g
        sigma = AUG_NOISE_SIGMA[0] + (AUG_NOISE_SIGMA[1] - AUG_NOISE_SIGMA[0]) * torch.rand(B, 1, 1, 1, device=dev, generator=gen)
        n_col = torch.randn(x32.shape, device=dev, generator=gen)
        noise = torch.where(grey[:, None, None, None], n_col[:, :1].expand_as(n_col), n_col)
        xt = (xt + sigma * noise).clamp(0, 1)
        out = torch.where(sel[:, None, None, None], xt, x32)
    return out.to(x.dtype), float(sel.float().mean())


def randconv_augment(x, gen, p=None):
    """C1 comparator (amendment 2026-10-20): RandConv (Xu et al., ICLR 2021), augmentation-only "mix" form. Every image is
    augmented with probability AUG_P (as B1): r = conv(x, w), kernel size k ~ U(RC_KERNELS), w ~ N(0, 1/(k^2 C_in)), no bias,
    reflect padding; r rescaled to the mean / SD of the input image (MADGNet takes un-normalised [0, 1] inputs), then
    x' = clamp(a x + (1 - a) r, 0, 1), a ~ U(RC_MIX). Colour images: 3 -> 3 kernel; grey images: 1 -> 1 kernel, replicated
    (grey stays grey). Fixed number of random draws per batch (a full 7x7 kernel is drawn, its centre k x k part used).
    Returns (augmented batch, fraction augmented)."""
    p = AUG_P if p is None else p
    B, dev, kmax = x.size(0), x.device, max(RC_KERNELS)
    grey = ((x[:, 0] == x[:, 1]) & (x[:, 1] == x[:, 2])).flatten(1).all(1)
    with torch.autocast(dev.type, enabled=False):
        x32 = x.float()
        sel = torch.rand(B, device=dev, generator=gen) < p
        kidx = torch.randint(len(RC_KERNELS), (B,), device=dev, generator=gen)
        w_all = torch.randn(B, 3, 3, kmax, kmax, device=dev, generator=gen)
        mix = RC_MIX[0] + (RC_MIX[1] - RC_MIX[0]) * torch.rand(B, device=dev, generator=gen)
        outs = []
        for i in range(B):
            k = RC_KERNELS[int(kidx[i])]
            c0, cin = (kmax - k) // 2, 1 if bool(grey[i]) else 3
            w = w_all[i, :cin, :cin, c0:c0 + k, c0:c0 + k] / math.sqrt(k * k * cin)
            xi = x32[i:i + 1, :cin]
            r = F.conv2d(F.pad(xi, (k // 2,) * 4, mode='reflect') if k > 1 else xi, w).expand(1, 3, -1, -1)
            r = (r - r.mean()) / (r.std() + 1e-6) * x32[i].std() + x32[i].mean()
            outs.append((mix[i] * x32[i:i + 1] + (1 - mix[i]) * r).clamp(0, 1))
        out = torch.where(sel[:, None, None, None], torch.cat(outs), x32)
    return out.to(x.dtype), float(sel.float().mean())


def soft_dice_consistency(p, q, eps=1.0):
    """mean over images of 1 - soft Dice(p, q); p, q probability maps (B, 1, H, W); in [0, 1]; two empty maps -> 0."""
    p, q = p.flatten(1), q.flatten(1)
    return (1 - (2 * (p * q).sum(1) + eps) / (p.sum(1) + q.sum(1) + eps)).mean()


class bn_running_stats_frozen:
    """Context manager: BatchNorm layers still normalise with batch statistics (train mode) but do not update their
    running mean / variance / counter (momentum 0, counter restored)."""
    def __init__(self, model):
        self.bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats]

    def __enter__(self):
        self.saved = [(m.momentum, m.num_batches_tracked.clone() if m.num_batches_tracked is not None else None) for m in self.bns]
        for m in self.bns:
            m.momentum = 0.0
        return self

    def __exit__(self, *exc):
        for m, (mom, nbt) in zip(self.bns, self.saved):
            m.momentum = mom
            if nbt is not None:
                m.num_batches_tracked.copy_(nbt)
        return False


def cons_lambda(ep, step, steps_per_epoch, epochs):
    t = (ep + step / max(steps_per_epoch, 1)) / max(CONS_RAMP_FRAC * epochs, 1e-8)
    return float(CONS_LAMBDA * min(1.0, t))


def consistency_backward(model, x, out, lam, scaler, gen):
    """Second pass of a consistency micro-batch, called AFTER the supervised backward of the same micro-batch: target =
    sigmoid of this step's clean final map (detached); student = final map of T(x) through the same network with frozen
    BatchNorm running statistics. Accumulates lam * L_cons / ACCUM into the gradients; returns L_cons."""
    target = torch.sigmoid(out[-1][0].detach().float())
    with torch.no_grad():
        xt = image_band_perturbation(x, gen)
    with bn_running_stats_frozen(model), torch.autocast('cuda', enabled=USE_AMP):
        out_t = model(xt)
    lc = soft_dice_consistency(torch.sigmoid(out_t[-1][0].float()), target)
    if not torch.isfinite(lc):
        raise FloatingPointError('non-finite consistency loss')
    scaler.scale(lam * lc / ACCUM).backward()
    return float(lc)


@torch.no_grad()
def gate_statistics(model, cache, label, max_images=300):
    """Mechanism diagnostic (descriptive): learned band gains per position and band on one test set."""
    gates = getattr(model, 'gates', None)
    if not gates:
        return None
    model.eval()
    acc = defaultdict(list)
    n = min(len(cache['ids']), max_images)
    for G in gates:
        G.record = True
    try:
        for _, b in iterate(cache, torch.arange(n), 8, False):
            with torch.autocast(DEVICE.type, enabled=USE_AMP and DEVICE.type == 'cuda'):
                model(b['img'])
            for name, G in zip(PERT_LAYERS[model.host], gates):
                for k, band in enumerate(BandGate.BANDS):
                    acc[(name, band)].append(G.last_alpha[:, k].float().cpu())
    finally:
        for G in gates:
            G.record, G.last_alpha = False, None
    rows = []
    for (name, band), v in acc.items():
        v = torch.cat(v)                                           # (images, channels)
        rows.append(dict(set=label, position=name, band=band, images=len(v), channels=v.size(1),
                         alpha_mean=float(v.mean()), alpha_sd_over_images=float(v.mean(1).std()) if len(v) > 1 else float('nan'),
                         abs_dev_from_1=float((v - 1).abs().mean()), frac_below_0p9=float((v < 0.9).float().mean()),
                         frac_above_1p1=float((v > 1.1).float().mean()), alpha_min=float(v.min()), alpha_max=float(v.max())))
    return pd.DataFrame(rows)


@torch.no_grad()
def perturbation_invariance(model, cache, label, max_images=300, seed=0):
    """Mechanism diagnostic (descriptive): eval-mode predictions on x and on T(x) (fixed generator): agreement DSC between
    the two binary predictions, DSC of each against the ground truth."""
    model.eval()
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(seed)
    n = min(len(cache['ids']), max_images)
    P, Q, M = [], [], []
    for _, b in iterate(cache, torch.arange(n), 8, False):
        xt = image_band_perturbation(b['img'], gen)
        with torch.autocast(DEVICE.type, enabled=USE_AMP and DEVICE.type == 'cuda'):
            p, q = model(b['img']), model(xt)
        P.append(torch.sigmoid(p.float()).cpu()); Q.append(torch.sigmoid(q.float()).cpu()); M.append(b['mask'].cpu())
    P, Q, M = torch.cat(P)[:, 0], torch.cat(Q)[:, 0], torch.cat(M)
    agree = dsc_iou(Q, (P >= 0.5).float()[:, None])[0]
    clean, pert = dsc_iou(P, M)[0], dsc_iou(Q, M)[0]
    return pd.DataFrame([dict(set=label, images=n, agreement_dsc=float(agree.mean()), dsc_clean=float(clean.mean()),
                              dsc_perturbed=float(pert.mean()), dsc_drop=float(clean.mean() - pert.mean()))])


# <<< v6
# Proposition 1 (numerical check): sigma^2 = (sigma_LL^2 + s_LH^2 + s_HL^2 + s_HH^2) / 4, mu_LL = 2 mu, and DSU == tied band gains
_x = torch.randn(4, 3, 16, 16) * 2 + 1
_ll, _lh, _hl, _hh, _hw = dwt_padded(_x)
_var = _x.var(dim=(2, 3), unbiased=False)
_rhs = (_ll.var(dim=(2, 3), unbiased=False) + sum(d.pow(2).mean(dim=(2, 3)) for d in (_lh, _hl, _hh))) / 4
assert torch.allclose(_var, _rhs, atol=1e-4) and torch.allclose(_ll.mean(dim=(2, 3)), 2 * _x.mean(dim=(2, 3)), atol=1e-5)
_a, _b = torch.rand(4, 3, 1, 1) + 0.5, torch.randn(4, 3, 1, 1)
_mu = _x.mean(dim=(2, 3), keepdim=True)
_dsu_like = _a * (_x - _mu) + _b
_tied = idwt_cropped(_a * (_ll - 2 * _mu) + 2 * _b, _a * _lh, _a * _hl, _a * _hh, _hw)
assert torch.allclose(_dsu_like, _tied, atol=1e-4)
print('Proposition 1 verified numerically: DSU-style affine re-styling == WBU with tied band gains.')

# %% [markdown]
# ## Models
#
# * `WavDisNetV4` — the thesis model from `wavdisnet-v4.ipynb` (ResNet-34 + WSFDM/AFFD + CFDM), code kept as is except:
#   flags to switch AFFD / CFDM off (ablations, plain U-Net control) and odd-size padding in the DWT.
# * `MFMSNet` — **official MADGNet model** imported from the pinned repository (ResNeSt-50, MFMSA, E-SDM).
# * WBU / DSU / MixStyle are attached to the encoder of either host after the stem and the first three stages
#   (DSU's insertion positions 0, 2, 3, 4; stage 4 is skipped because its 11x11 map is the decoder bottleneck).

# %%
class ResNet34Encoder(nn.Module):                     # wavdisnet-v4, unchanged
    def __init__(self, pretrained=True):
        super().__init__()
        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.maxpool = resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4

    def forward(self, x):
        f1 = self.stem(x)
        f2 = self.layer1(self.maxpool(f1))
        f3 = self.layer2(f2)
        f4 = self.layer3(f3)
        f5 = self.layer4(f4)
        return [f1, f2, f3, f4, f5]


class ProjectionHead(nn.Module):                      # wavdisnet-v4, unchanged
    def __init__(self, in_channels, proj_dim=128):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(nn.Linear(in_channels, 256), nn.ReLU(inplace=True), nn.Linear(256, proj_dim))

    def forward(self, x):
        return F.normalize(self.mlp(self.gap(x).view(x.size(0), -1)), p=2, dim=1)


class CFDMModule(nn.Module):   # wavdisnet-v4 logic unchanged (loop vectorised, exp/CE in fp32 for AMP); v4 baseline + CFDM ablation only
    def __init__(self, in_channels, num_domains=4, tau=0.07, proj_dim=128):
        super().__init__()
        self.tau = tau
        self.proj_ll, self.proj_lh = ProjectionHead(in_channels, proj_dim), ProjectionHead(in_channels, proj_dim)
        self.proj_hl, self.proj_hh = ProjectionHead(in_channels, proj_dim), ProjectionHead(in_channels, proj_dim)
        self.domain_cls = nn.Sequential(nn.Linear(proj_dim * 3, proj_dim), nn.ReLU(inplace=True), nn.Linear(proj_dim, num_domains))
        self.register_buffer('running_ll_mean', torch.zeros(proj_dim))
        self.momentum = 0.999

    def forward(self, ll, lh, hl, hh, domain_labels=None):
        z_ll, z_lh, z_hl, z_hh = self.proj_ll(ll), self.proj_lh(lh), self.proj_hl(hl), self.proj_hh(hh)
        B = z_ll.size(0)
        sim = torch.matmul(z_ll, z_ll.T) / self.tau
        sim = sim.masked_fill(torch.eye(B, device=z_ll.device).bool(), -1e4)
        pos = torch.zeros_like(sim)
        pos[torch.arange(B), (torch.arange(B) + 1) % B] = 1.0
        e = torch.exp(sim.float())
        l_contrast = -torch.log((torch.sum(e * pos, 1) + 1e-8) / (torch.sum(e, 1, keepdim=True).squeeze(1) + 1e-8)).mean()
        logits = self.domain_cls(torch.cat([z_lh, z_hl, z_hh], 1))
        if domain_labels is None:
            domain_labels = torch.zeros(B, dtype=torch.long, device=ll.device)
        l_style = F.cross_entropy(logits.float(), domain_labels)
        if self.training:
            with torch.no_grad():
                self.running_ll_mean.copy_(self.momentum * self.running_ll_mean + (1 - self.momentum) * z_ll.float().mean(0))
        l_freq = torch.mean((z_ll.float() - self.running_ll_mean.unsqueeze(0)) ** 2)
        return l_contrast, l_style, l_freq


class AFFDBlock(nn.Module):                           # wavdisnet-v4, unchanged except crop to the pre-padding size
    def __init__(self, in_channels):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        mk = lambda: nn.Sequential(nn.Linear(in_channels * 2, in_channels // 4), nn.ReLU(inplace=True),
                                   nn.Linear(in_channels // 4, 1), nn.Sigmoid())
        self.gate_lh, self.gate_hl, self.gate_hh = mk(), mk(), mk()

    def forward(self, ll, lh, hl, hh, hw):
        g = lambda t: self.gap(t).view(t.size(0), -1)
        a_lh = self.gate_lh(torch.cat([g(ll), g(lh)], 1))[..., None, None]
        a_hl = self.gate_hl(torch.cat([g(ll), g(hl)], 1))[..., None, None]
        a_hh = self.gate_hh(torch.cat([g(ll), g(hh)], 1))[..., None, None]
        return idwt_cropped(ll, lh * a_lh, hl * a_hl, hh * a_hh, hw)


class DecoderBlock(nn.Module):   # wavdisnet-v4; upsampling now size-matched to the skip (identical to x2 for even sizes)
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, size=skip.shape[-2:] if skip is not None else None,
                          scale_factor=None if skip is not None else 2, mode='bilinear', align_corners=True)
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv2(self.conv1(x))


class WavDisNetV4(nn.Module):
    """wavdisnet-v4 architecture. use_affd=False & use_cfdm=False -> plain ResNet-34 U-Net (control)."""
    def __init__(self, use_affd=True, use_cfdm=True, pretrained=True):
        super().__init__()
        self.use_affd, self.use_cfdm = use_affd, use_cfdm
        self.encoder = ResNet34Encoder(pretrained)
        if use_affd:
            self.affd2, self.affd3, self.affd4, self.affd5 = AFFDBlock(64), AFFDBlock(128), AFFDBlock(256), AFFDBlock(512)
        if use_cfdm:
            self.cfdm_loss5, self.cfdm_loss4 = CFDMModule(512), CFDMModule(256)
        self.decoder5, self.decoder4 = DecoderBlock(512, 256, 256), DecoderBlock(256, 128, 128)
        self.decoder3, self.decoder2 = DecoderBlock(128, 64, 64), DecoderBlock(64, 64, 64)
        self.seg_head = nn.Sequential(nn.Conv2d(64, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                                      nn.Conv2d(32, 1, 1))

    def forward(self, x):
        f1, f2, f3, f4, f5 = self.encoder(x)
        lc = ls = lf = x.new_zeros(())
        if self.use_affd or self.use_cfdm:
            w2, w3, w4, w5 = dwt_padded(f2), dwt_padded(f3), dwt_padded(f4), dwt_padded(f5)
        if self.use_cfdm and self.training:
            lc5, ls5, lf5 = self.cfdm_loss5(*w5[:4])
            lc4, ls4, lf4 = self.cfdm_loss4(*w4[:4])
            lc, ls, lf = (lc5 + lc4) * 0.5, (ls5 + ls4) * 0.5, (lf5 + lf4) * 0.5
        if self.use_affd:
            f5, f4, f3, f2 = self.affd5(*w5), self.affd4(*w4), self.affd3(*w3), self.affd2(*w2)
        d = self.decoder2(self.decoder3(self.decoder4(self.decoder5(f5, f4), f3), f2), f1)
        logits = F.interpolate(self.seg_head(d), size=x.shape[2:], mode='bilinear', align_corners=True)
        return (logits, lc, ls, lf) if self.training else logits


class V4CombinedLoss(nn.Module):                      # wavdisnet-v4 CombinedLoss, unchanged weights 0.1/0.05/0.05
    def __init__(self, lambda_contrast=0.1, lambda_style=0.05, lambda_freq=0.05, smooth=1e-5):
        super().__init__()
        self.lc, self.ls, self.lf, self.smooth = lambda_contrast, lambda_style, lambda_freq, smooth

    def forward(self, logits, target, l_contrast, l_style, l_freq):
        logits = logits.float()
        p = torch.sigmoid(logits).reshape(-1)
        t = target.reshape(-1)
        dice = 1.0 - (2.0 * (p * t).sum() + self.smooth) / (p.sum() + t.sum() + self.smooth)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        seg = dice + bce
        total = seg + self.lc * l_contrast + self.ls * l_style + self.lf * l_freq
        return total, dict(seg=seg.item(), contrast=float(l_contrast), style=float(l_style), freq=float(l_freq))


def esdm_loss(net, outputs, mask, dist, bnd):
    """MADGNet Eq. (10), lambda_t = 1 for region/distance/boundary at all four decoder stages. Region loss = the official
    `structure_loss` (weighted IoU + BCE, PraNet/F3Net form, called from the official model object so that it behaves
    exactly like the released code); boundary = BCE; distance = MSE (paper Sec. 3.2)."""
    total, parts = 0.0, defaultdict(float)
    for m, d, b in outputs:
        lr = net.structure_loss(m.float(), mask)
        lb = F.binary_cross_entropy_with_logits(b.float(), bnd)
        ld = F.mse_loss(d.float(), dist)
        total = total + lr + lb + ld
        parts['region'] += lr.item(); parts['boundary'] += lb.item(); parts['distance'] += ld.item()
    return total, dict(parts)


IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MODEL_ZOO = OrderedDict([
    # name                  host       options
    ('v4_original',      dict(host='unet', affd=True, cfdm=True, pert=None, role='existing baseline (wavdisnet-v4)')),
    ('v4_noCFDM',        dict(host='unet', affd=True, cfdm=False, pert=None, role='ablation: CFDM removed')),
    ('unet_r34',         dict(host='unet', affd=False, cfdm=False, pert=None, role='control: plain ResNet-34 U-Net')),
    ('unet_r34_wbu',     dict(host='unet', affd=False, cfdm=False, pert='wbu', role='proposed WBU on the U-Net host')),
    ('madgnet',          dict(host='madgnet', pert=None, role='reference baseline (official MADGNet model)')),
    ('madgnet_wbu',      dict(host='madgnet', pert='wbu', role='PROPOSED (primary): MADGNet host + WBU')),
    ('madgnet_dsu',      dict(host='madgnet', pert='dsu', role='ablation/SOTA: DSU (tied band gains)')),
    ('madgnet_mixstyle', dict(host='madgnet', pert='mixstyle', role='ablation/SOTA: MixStyle')),
    ('madgnet_wbu_ll',   dict(host='madgnet', pert='wbu_ll', role='ablation: LL band only')),
    ('madgnet_wbu_hf',   dict(host='madgnet', pert='wbu_hf', role='ablation: detail bands only')),
])
PERT_LAYERS = {'unet': ['encoder.stem', 'encoder.layer1', 'encoder.layer2', 'encoder.layer3'],
               'madgnet': ['feature_encoding.relu', 'feature_encoding.layer1', 'feature_encoding.layer2', 'feature_encoding.layer3']}
# >>> v6
MODEL_ZOO.update([
    ('madgnet_gate',      dict(host='madgnet', pert=None, gate=True, role='v6 A1: MADGNet + BandGate')),
    ('madgnet_cons',      dict(host='madgnet', pert=None, cons=True, role='v6 A2: MADGNet + band-perturbation consistency')),
    ('madgnet_wbu_gate',  dict(host='madgnet', pert='wbu', gate=True, role='v6 A3: WBU + BandGate')),
    ('madgnet_dsu_gate',  dict(host='madgnet', pert='dsu', gate=True, role='v6 A4: DSU + BandGate (tied-gain control of A3)')),
    ('madgnet_gate_cons', dict(host='madgnet', pert=None, gate=True, cons=True, role='v6 A5: BandGate + consistency')),
    ('madgnet_aug',       dict(host='madgnet', pert=None, aug=True, role='v6 B1: MADGNet + ERM+ appearance augmentation')),
    ('madgnet_wbu_aug',   dict(host='madgnet', pert='wbu', aug=True, role='v6 B2: WBU + ERM+ appearance augmentation')),
    ('madgnet_aug_nohf',  dict(host='madgnet', pert=None, aug=True, aug_detail=False,
                               role='v6 B3: B1 with detail-band gains fixed at 1 (ablation)')),
    ('madgnet_randconv',  dict(host='madgnet', pert=None, randconv=True, role='v6 C1: MADGNet + RandConv augmentation (comparator)')),
    ('madgnet_aug_fourier', dict(host='madgnet', pert=None, aug=True, aug_fourier=True,
                                 role='v6 C2: B1 with the detail-band gains applied in the Fourier domain (wavelet vs Fourier)')),
    ('madgnet_aug_wa',    dict(host='madgnet', pert=None, aug=True, wa=True, role='v6 I1: B1 + dense weight averaging')),
    ('madgnet_wa',        dict(host='madgnet', pert=None, wa=True, role='v6 I1 control: MADGNet + dense weight averaging')),
    ('madgnet_aug_rc',    dict(host='madgnet', pert=None, aug=True, randconv=True, role='v6 I2: B1 then RandConv')),
    ('madgnet_aug_p08',   dict(host='madgnet', pert=None, aug=True, aug_params=dict(p=0.8), role='v6 I3a: B1 with p = 0.8')),
    ('madgnet_aug_g3',    dict(host='madgnet', pert=None, aug=True, aug_params=dict(detail_gain=(1 / 3, 3.0)),
                               role='v6 I3b: B1 with detail gains log-U(1/3, 3)')),
    ('madgnet_adct',      dict(host='madgnet', pert=None, adct=True,
                               role='v6 F1a: MADGNet + content-adaptive DCT frequency selection (MI diversity loss)')),
    ('madgnet_adct_aug',  dict(host='madgnet', pert=None, adct=True, aug=True,
                               role='v6 F1b: content-adaptive DCT + the frozen B1 augmentation')),
])
PERT_CHANNELS = {'madgnet': [64, 256, 512, 1024]}      # channels at PERT_LAYERS['madgnet'] (checked by the verification suite)
MODEL_ZOO.update([                                     # W (DRAFT amendment 2026-11-05 W): the DINOv2 host
    ('dino',              dict(host='dino', pert=None, role='v6 W1: frozen DINOv2 ViT-B/14 + light decoder')),
    ('dino_aug',          dict(host='dino', pert=None, aug=True, role='v6 W2: W1 + the frozen B1 augmentation (WavDisNet-v2)')),
    ('dino_hr',           dict(host='dino', pert=None, enc_scale=DINO_ENC_SCALE,
                               role='v6 W3 C1-: W1 with the encoder input at 37/25 of the image size (352 -> 518 px)')),
    ('dino_hr_aug',       dict(host='dino', pert=None, aug=True, enc_scale=DINO_ENC_SCALE,
                               role='v6 W3 C1: W2 with the encoder input at 37/25 of the image size (352 -> 518 px)')),
    ('dino_lora',         dict(host='dino', pert=None, lora=True,
                               role='v6 W3 C2-: W1 + LoRA (query and value of all 12 blocks, rank 8), pretrained weights frozen')),
    ('dino_lora_aug',     dict(host='dino', pert=None, aug=True, lora=True,
                               role='v6 W3 C2: W2 + LoRA (query and value of all 12 blocks, rank 8), pretrained weights frozen')),
    ('dino_lora_hr',      dict(host='dino', pert=None, lora=True, enc_scale=DINO_ENC_SCALE,
                               role='v6 W4 NG: W3- (LoRA, no B1) with the encoder input at 37/25 of the image size (352 -> 518 px)')),
    ('dino_lclora',       dict(host='dino', pert=None, lora=True, lc=DINO_LC['kernel'],
                               role='v6 W4 LC: W3- + a 3 x 3 convolution on the token grid in every LoRA bottleneck (zero at start)')),
    ('dino_lclora_k1',    dict(host='dino', pert=None, lora=True, lc=DINO_LC['control_kernel'],
                               role='v6 W4 LC1: W3- + a 1 x 1 convolution in every LoRA bottleneck (parameter control of LC)')),
])
MODEL_ZOO.update([                                     # W7 (Amendment 2026-11-25 W7): adaptation ablations of W3- (= MAD-DINO)
    ('dino_ft',           dict(host='dino', pert=None, ft=True,
                               role='v6 W7 FT: full fine-tuning of the DINOv2 encoder (no LoRA; encoder lr x 0.1) + the W decoder')),
    ('dino_lora_r4',      dict(host='dino', pert=None, lora=True, lora_rank=4,
                               role='v6 W7 R4: W3- with LoRA rank 4 (alpha 4) on q and v of all 12 blocks')),
    ('dino_lora_r16',     dict(host='dino', pert=None, lora=True, lora_rank=16,
                               role='v6 W7 R16: W3- with LoRA rank 16 (alpha 16) on q and v of all 12 blocks')),
    ('dino_lora_qkv',     dict(host='dino', pert=None, lora=True, lora_k=True,
                               role='v6 W7 QKV: W3- with LoRA rank 8 on q, k and v of all 12 blocks')),
])
MODEL_ZOO.update([                                     # W8 (DRAFT Amendment 2026-11-28 W8), Part A: linear-decoder arms
    ('dino_lin',          dict(host='dino', pert=None, lin=True,
                               role='v6 W8 LIN: frozen DINOv2 ViT-B/14 + a linear 1 x 1 decoder on block 12')),
    ('dino_lora_lin',     dict(host='dino', pert=None, lora=True, lin=True,
                               role='v6 W8 LLIN: frozen DINOv2 + LoRA rank 8 on q and v (= MAD-DINO) + the linear decoder')),
])
PERT_LAYERS['dino'] = []                               # no feature perturbation on this host (band statistics: image only)
MODEL_ZOO.update([                                     # W9 (DRAFT Amendment 2026-12-18 W9, record b), Part B
    ('madgnet_sl',        dict(host='madgnet', pert=None, sl=True,
                               role='v6 W9 SL: official MADGNet trained with the loss of MAD-DINO (its own region term, '
                                    'structure_loss, on the final map only; no distance / boundary / deep-supervision terms)')),
    ('madgnet_dino',      dict(host='madgnet', pert=None, dino_enc=True,
                               role='v6 W9 MD: MADGNet decoder + E-SDM loss on frozen DINOv2 ViT-B/14 with the LoRA of MAD-DINO '
                                    '(rank 8, q and v); blocks 3/6/9/12 -> ResNeSt-50 stage widths and resolutions')),
    ('sam_lora',          dict(host='sam', pert=None,
                               role='v6 W9 SAM: SAM ViT-B image encoder frozen + LoRA rank 8 on q and v of all 12 blocks; '
                                    'prompt-free mask decoder (pretrained, trained) and no-mask embedding trained; MAD-DINO loss')),
])
PERT_LAYERS['sam'] = []                                # W9: no feature perturbation on the SAM host (band statistics: image only)
# <<< v6


class SegModel(nn.Module):
    """Uniform wrapper: input normalisation, perturbation hooks, train/eval outputs and the loss of each host."""
    def __init__(self, name, pretrained=True):
        super().__init__()
        cfg = MODEL_ZOO[name]
        self.name, self.host = name, cfg['host']
        if self.host == 'madgnet':
            if not MADGNET_AVAILABLE:
                raise RuntimeError('MADGNet code not available')
            self.net = MFMSNet(1, 3, 16, 'top', 1, 32, 8, 'resnest50')   # official defaults (IS2D_main.py)
            # official pipeline feeds ToTensor() images in [0, 1] without mean/std normalisation -> keep it
            self.register_buffer('mean', torch.zeros(1, 3, 1, 1)); self.register_buffer('std', torch.ones(1, 3, 1, 1))
        else:
            self.net = WavDisNetV4(cfg['affd'], cfg['cfdm'], pretrained)
            self.criterion = V4CombinedLoss()
            self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))   # as in wavdisnet-v4
            self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.perturbers = attach_perturbation(self.net, PERT_LAYERS[self.host], cfg['pert'], PERTURB_P) if cfg['pert'] else None
        # >>> v6
        if cfg.get('gate'):                 # built after the host and the perturbation: host initialisation unchanged
            self.gates = attach_gate(self.net, PERT_LAYERS[self.host], PERT_CHANNELS[self.host])
        if cfg.get('adct'):                 # F1: after the host; fixed-seed selectors, global random stream unchanged
            self.adct_blocks = attach_adaptive_mfca(self.net)
        if cfg.get('dino_enc'):             # W9 MD: after the official host (decoder init = MADGNet's at the same seed), the
            self.net.feature_encoding = DinoPyramidEncoder()   # ResNeSt-50 encoder is replaced by DINOv2 + LoRA
        # <<< v6

    def forward(self, x):
        x = (x - self.mean) / self.std
        if self.host == 'madgnet':
            return self.net(x, mode='train' if self.training else 'test')
        return self.net(x)

    def eval_forward(self, x):
        """Forward in EVAL mode (BatchNorm running statistics; perturbations are identity) that also returns what the
        training loss needs, so validation loss = training loss definition. Returns (loss_outputs, final_logits).
        MADGNet: stage-4 map of the 'train' outputs == the map returned in 'test' mode (official code)."""
        assert not self.training, 'eval_forward must be called in eval mode'
        x = (x - self.mean) / self.std
        if self.host == 'madgnet':
            out = self.net(x, mode='train')
            return out, out[-1][0]
        logits = self.net(x)
        z = logits.new_zeros(())
        return (logits, z, z, z), logits

    def loss(self, out, batch):
        if self.host == 'madgnet':
            return esdm_loss(self.net, out, batch['mask'], batch['dist'], batch['bnd'])
        logits, lc, ls, lf = out
        return self.criterion(logits, batch['mask'], lc, ls, lf)


def build_model(name, pretrained=True):
    return SegModel(name, pretrained)


def count_params(m):
    total = sum(p.numel() for p in m.parameters())
    train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    train_only = sum(p.numel() for n, p in m.named_parameters() if 'cfdm' in n)   # CFDM heads are unused at inference
    return dict(params_M=total / 1e6, trainable_M=train / 1e6, inference_params_M=(total - train_only) / 1e6)
# >>> v6


# ---------------------------------------------------------------------------------------------------------------------
# W host (DRAFT amendment 2026-11-05 W): frozen DINOv2 ViT-B/14 + light trainable decoder.
#   x (ImageNet-normalised) -> resized to the nearest multiple of 14 -> encoder (no gradients, eval mode) -> the outputs of
#   blocks 3, 6, 9, 12 after the final LayerNorm, 768 x h x w each -> 1x1 conv to 128 each -> concat (512) -> 3x3 conv-BN-ReLU
#   256 -> bilinear to H/4 ; detail branch on x: 3x3 s2 conv-BN-ReLU 32, 3x3 s2 conv-BN-ReLU 64 (H/4) ; concat (320) -> 3x3
#   conv-BN-ReLU 128 -> 1x1 conv -> 1 logit at H/4 -> bilinear to H x W. Loss: PraNet / F3Net structure loss.
#   Checkpoints hold the decoder and the SHA-256 of the encoder weights, not the frozen encoder itself (rebuilt from the
#   official file, whose SHA-256 must match).
# ---------------------------------------------------------------------------------------------------------------------
def structure_loss(pred, mask):
    """MADGNet's region term exactly as released (official MFMSNet.structure_loss, PraNet / F3Net form; checked by the
    verification suite, L16). The official call binary_cross_entropy_with_logits(pred, mask, reduce='none') takes the
    legacy `reduce` path and returns the scalar MEAN BCE, so its BCE term is unweighted and only the IoU term is
    boundary-weighted; reproduced here with reduction='mean' (plan record 2026-11-05 e)."""
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='mean')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
    p = torch.sigmoid(pred)
    inter = ((p * mask) * weit).sum(dim=(2, 3))
    union = ((p + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


DINO_FOUND = {}                  # filled by dinov2_backbone(): code commit, weights file and its SHA-256


def dinov2_backbone():
    """The official DINOv2 ViT-B/14: code at DINO_COMMIT (cloned once into WORK_DIR, or DINO_REPO_PATH), weights from
    DINO_WEIGHTS_URL (downloaded once). Stops if the commit differs, or if DINO_WEIGHTS_SHA256 is set and the file differs."""
    root = DINO_REPO_PATH or os.path.join(WORK_DIR, 'dinov2')
    wfile = os.path.join(WORK_DIR, 'dinov2_weights', os.path.basename(DINO_WEIGHTS_URL))
    os.makedirs(os.path.dirname(wfile), exist_ok=True)
    with open(os.path.join(WORK_DIR, '.dinov2.lock'), 'w') as lock:      # parallel runs: one clone / download at a time
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except ImportError:
            pass
        if not os.path.isdir(os.path.join(root, 'dinov2')):
            tmp = f'{root}.tmp{os.getpid()}'
            subprocess.run(['git', 'clone', '--quiet', DINO_REPO_URL, tmp], check=True)
            subprocess.run(['git', '-C', tmp, 'checkout', '--quiet', DINO_COMMIT], check=True)
            os.replace(tmp, root)
        if not os.path.isfile(wfile):
            torch.hub.download_url_to_file(DINO_WEIGHTS_URL, wfile + '.part', progress=False)
            os.replace(wfile + '.part', wfile)
    head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if head != DINO_COMMIT:
        raise RuntimeError(f'DINOv2 code at {root} is {head!r}, the pinned commit is {DINO_COMMIT}')
    sha = _file_sha256(wfile)
    if DINO_WEIGHTS_SHA256 and sha != DINO_WEIGHTS_SHA256:
        raise RuntimeError(f'DINOv2 weights {wfile}: SHA-256 {sha}, recorded {DINO_WEIGHTS_SHA256}')
    if root not in sys.path:
        sys.path.insert(0, root)
    from dinov2.hub.backbones import dinov2_vitb14
    enc = dinov2_vitb14(pretrained=False)
    enc.load_state_dict(torch.load(wfile, map_location='cpu', weights_only=True), strict=True)
    DINO_FOUND.update(commit=head, weights_file=wfile, weights_sha256=sha)
    return enc


class LoRAQV(nn.Module):
    """W3 C2: the frozen fused qkv projection of a DINOv2 block plus low-rank updates of its query and value parts
    (LoRA, Hu et al., ICLR 2022; q and v as in its section 7.1). B = 0 at initialisation, so the block computes exactly the
    frozen projection until training moves B. The key part, attn.proj and the MLP are untouched."""
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.dim, self.scale = base, base.in_features, alpha / rank
        assert base.out_features == 3 * self.dim, base
        self.lora_A_q = nn.Linear(self.dim, rank, bias=False)      # Kaiming-uniform (a = sqrt 5): nn.Linear's default
        self.lora_B_q = nn.Linear(rank, self.dim, bias=False)
        self.lora_A_v = nn.Linear(self.dim, rank, bias=False)
        self.lora_B_v = nn.Linear(rank, self.dim, bias=False)
        nn.init.zeros_(self.lora_B_q.weight)
        nn.init.zeros_(self.lora_B_v.weight)
        self.lc_kernel, self.grid = 0, None      # W4 LC: off (W3 / W3-: forward is the two-line path below, unchanged)
        self.k_on = False                        # W7 QKV: off (no key update; the key part is the frozen projection)

    def add_key(self):
        """W7 QKV (Amendment 2026-11-25 W7): a low-rank update of the key part as well, with the same rank and scale.
        A is Kaiming-uniform and B = 0, so the block still computes exactly the frozen projection at the start. Called by
        DinoSegNet after all q and v matrices exist, so those equal W3-'s at the same seed."""
        r = self.lora_A_q.out_features
        self.lora_A_k = nn.Linear(self.dim, r, bias=False)
        self.lora_B_k = nn.Linear(r, self.dim, bias=False)
        nn.init.zeros_(self.lora_B_k.weight)
        self.k_on = True

    def add_local_context(self, kernel):
        """W4 LC (DRAFT amendment 2026-11-16 W4): a kernel x kernel convolution on the patch-token grid inside the rank-r
        bottleneck of the query and the value update: delta = B(u + Conv(u)) * alpha / r with u = A x. Weights and bias are
        zero at initialisation, so the model starts exactly as LoRA (and LoRA starts as the frozen projection, B = 0).
        A simplified Conv-LoRA (Zhong et al., ICLR 2024): one scale, no expert gating. Prefix tokens (the class token)
        are not mixed. `grid` = (rows, columns) of the patch tokens, set by DinoSegNet before every encoder call."""
        self.lc_kernel, r = int(kernel), self.lora_A_q.out_features
        self.lora_C_q = nn.Conv2d(r, r, self.lc_kernel, padding=self.lc_kernel // 2)
        self.lora_C_v = nn.Conv2d(r, r, self.lc_kernel, padding=self.lc_kernel // 2)
        for c in (self.lora_C_q, self.lora_C_v):
            nn.init.zeros_(c.weight)
            nn.init.zeros_(c.bias)

    def _local(self, u, conv):
        gh, gw = self.grid
        B, N, r = u.shape
        k = N - gh * gw                          # prefix tokens (DINOv2 ViT-B/14: 1 class token, no registers)
        assert k >= 0, (N, gh, gw)
        p = conv(u[:, k:].transpose(1, 2).reshape(B, r, gh, gw)).flatten(2).transpose(1, 2)
        return u + F.pad(p, (0, 0, k, 0))        # zeros for the prefix tokens

    def forward(self, x):
        if self.lc_kernel:
            dq = self.lora_B_q(self._local(self.lora_A_q(x), self.lora_C_q)) * self.scale
            dv = self.lora_B_v(self._local(self.lora_A_v(x), self.lora_C_v)) * self.scale
            return self.base(x) + torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)
        dq = self.lora_B_q(self.lora_A_q(x)) * self.scale
        dv = self.lora_B_v(self.lora_A_v(x)) * self.scale
        if self.k_on:                            # W7 QKV
            dk = self.lora_B_k(self.lora_A_k(x)) * self.scale
            return self.base(x) + torch.cat([dq, dk, dv], dim=-1)
        return self.base(x) + torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)


def dino_lora_params(rank=None, targets=2):
    """W3 C2: LoRA parameters, 12 blocks x (q, v) x (A + B) (checked against the built model by L18); W7: rank and number of
    targets (3 = q, k, v) as arguments (L21)."""
    r = rank or DINO_LORA['rank']
    return 12 * targets * (r * 768 + 768 * r)


def dino_lc_params(kernel, rank=None):
    """W4 LC: local-context parameters, 12 blocks x (q, v) x (r x r x k x k weights + r biases); 0 without LC (L19)."""
    r = rank or DINO_LORA['rank']
    return 12 * 2 * (r * r * kernel * kernel + r) if kernel else 0


class DinoSegNet(nn.Module):
    """Frozen ViT encoder (an object with get_intermediate_layers, as DINOv2) + the trainable decoder described above."""
    def __init__(self, encoder, weights_sha256, embed_dim=768, enc_scale=1.0, lora_rank=0, lc_kernel=0, lora_alpha=None,
                 lora_k=False, finetune=False, linear=False):
        super().__init__()
        self.encoder, self.layers, self.patch = encoder, tuple(DINO_LAYERS), DINO_PATCH
        self.enc_scale = float(enc_scale)    # W3 C1: encoder input size / image size (1.0 = W1 / W2); not a tensor, not saved
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.register_buffer('encoder_sha256', torch.tensor(list(bytes.fromhex(weights_sha256)), dtype=torch.uint8))
        c, (d1, d2) = DINO_DEC, DINO_DEC['detail']
        self.proj = nn.ModuleList([nn.Conv2d(embed_dim, c['proj'], 1) for _ in self.layers])
        self.fuse = nn.Sequential(nn.Conv2d(c['proj'] * len(self.layers), c['fuse'], 3, padding=1, bias=False),
                                  nn.BatchNorm2d(c['fuse']), nn.ReLU(inplace=True))
        self.detail = nn.Sequential(nn.Conv2d(3, d1, 3, 2, 1, bias=False), nn.BatchNorm2d(d1), nn.ReLU(inplace=True),
                                    nn.Conv2d(d1, d2, 3, 2, 1, bias=False), nn.BatchNorm2d(d2), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Conv2d(c['fuse'] + d2, c['head'], 3, padding=1, bias=False), nn.BatchNorm2d(c['head']),
                                  nn.ReLU(inplace=True), nn.Conv2d(c['head'], 1, 1))
        self.lora_rank = int(lora_rank)      # W3 C2: after the decoder, under a forked RNG: decoder init and RNG stream = W2
        if self.lora_rank:
            blocks = self.encoder.blocks
            assert isinstance(blocks, nn.ModuleList) and len(blocks) == 12 and \
                all(not isinstance(b, nn.ModuleList) for b in blocks), 'expected 12 un-chunked DINOv2 blocks'
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(DINO_LORA_INIT_SEED)
                for blk in blocks:
                    blk.attn.qkv = LoRAQV(blk.attn.qkv, self.lora_rank, lora_alpha or DINO_LORA['alpha'])
                if lc_kernel:                # W4 LC: after all 24 A matrices, which therefore equal W3-'s at this seed
                    for blk in blocks:
                        blk.attn.qkv.add_local_context(lc_kernel)
                if lora_k:                   # W7 QKV: after all 24 q / v A matrices, which therefore equal W3-'s at this seed
                    for blk in blocks:
                        blk.attn.qkv.add_key()
        self.lc_kernel = int(lc_kernel) if self.lora_rank else 0
        assert self.lc_kernel == int(lc_kernel), 'the local-context path needs LoRA'
        assert not (lora_k and (lc_kernel or not self.lora_rank)), 'W7 QKV: LoRA without the local-context path'
        self.finetune = bool(finetune)       # W7 FT: every encoder weight trainable (no LoRA); the encoder stays in eval mode
        assert not (self.finetune and self.lora_rank), 'W7 FT: full fine-tuning has no LoRA'
        if self.finetune:
            for p in self.encoder.parameters():
                p.requires_grad_(True)
        self.linear = bool(linear)           # W8: the decoder is one 1 x 1 convolution on the normalised block-12 tokens
        assert not (self.linear and (self.finetune or self.lc_kernel or lora_k or self.enc_scale != 1.0)), (
            'W8: the linear decoder is combined only with the frozen encoder or with the LoRA of MAD-DINO')
        if self.linear:                      # the W decoder above was built first, so the global RNG stream = W1 / W3-;
            with torch.random.fork_rng(devices=[]):   # the linear layer is drawn under its own seed, then the W decoder
                torch.manual_seed(DINO_LIN_INIT_SEED)  # is removed (it is not part of this model)
                self.lin = nn.Conv2d(embed_dim, 1, 1)
            for name in ('proj', 'fuse', 'detail', 'head'):
                delattr(self, name)

    def train(self, mode=True):              # the frozen encoder always stays in eval mode
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        H, W = x.shape[-2:]
        h, w = (max(self.patch, int(round(self.enc_scale * s / self.patch)) * self.patch) for s in (H, W))
        xe = x if (h, w) == (H, W) else F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        if self.lc_kernel:                   # W4 LC: the patch-token grid of this batch, for the convolutions in LoRAQV
            for blk in self.encoder.blocks:
                blk.attn.qkv.grid = (h // self.patch, w // self.patch)
        taps = list(self.layers[-1:]) if self.linear else list(self.layers)   # W8: block 12 only
        if self.lora_rank or self.finetune:  # W3 C2: gradients reach the LoRA matrices (W7 FT: every encoder weight)
            feats = self.encoder.get_intermediate_layers(xe, n=taps, reshape=True, norm=True)
        else:
            with torch.no_grad():
                feats = self.encoder.get_intermediate_layers(xe, n=taps, reshape=True, norm=True)
        if self.linear:                      # W8: logits on the token grid, bilinearly upsampled to the input size
            return F.interpolate(self.lin(feats[-1]), size=(H, W), mode='bilinear', align_corners=False)
        f = self.fuse(torch.cat([p(t) for p, t in zip(self.proj, feats)], 1))
        d = self.detail(x)
        f = F.interpolate(f, size=d.shape[-2:], mode='bilinear', align_corners=False)
        y = self.head(torch.cat([f, d], 1))
        return F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)


class DinoSegModel(nn.Module):
    """SegModel interface (forward, eval_forward, loss) for the DINOv2 host; ImageNet mean / SD input normalisation."""
    def __init__(self, name, pretrained=True):
        super().__init__()
        cfg = MODEL_ZOO[name]
        self.name, self.host, self.perturbers = name, cfg['host'], None
        enc = dinov2_backbone()
        self.net = DinoSegNet(enc, DINO_FOUND['weights_sha256'], enc_scale=cfg.get('enc_scale', 1.0),
                              lora_rank=cfg.get('lora_rank', DINO_LORA['rank']) if cfg.get('lora') else 0, lc_kernel=cfg.get('lc', 0),
                              lora_alpha=cfg.get('lora_rank'), lora_k=cfg.get('lora_k', False), finetune=cfg.get('ft', False),
                              linear=cfg.get('lin', False))
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

    def eval_forward(self, x):
        assert not self.training, 'eval_forward must be called in eval mode'
        logits = self.forward(x)
        return logits, logits

    def loss(self, out, batch):
        l = structure_loss(out.float(), batch['mask'])
        return l, dict(region=l.item())


_v5_build_model = build_model


def build_model(name, pretrained=True):
    if MODEL_ZOO[name]['host'] == 'dino':
        return DinoSegModel(name, pretrained)
    return _v5_build_model(name, pretrained)


def dino_decoder_params():
    """Trainable parameters of the W decoder, from DINO_DEC (checked against the built model by L16)."""
    c, (d1, d2), k = DINO_DEC, DINO_DEC['detail'], len(DINO_LAYERS)
    bn = lambda n: 2 * n
    return (k * (768 * c['proj'] + c['proj']) + 9 * k * c['proj'] * c['fuse'] + bn(c['fuse']) + 9 * 3 * d1 + bn(d1)
            + 9 * d1 * d2 + bn(d2) + 9 * (c['fuse'] + d2) * c['head'] + bn(c['head']) + c['head'] + 1)


def dino_head_params(name):
    """W8: trainable decoder parameters of a W arm: 768 + 1 for the linear decoder, else the W decoder (L22, D5, D10)."""
    return 768 + 1 if MODEL_ZOO[name].get('lin') else dino_decoder_params()


# ---------------------------------------------------------------------------------------------------------------------
# W9 (DRAFT Amendment 2026-12-18 W9, record b), Part B: confound controls and a second foundation-encoder family.
#   SL  `madgnet_sl`   official MADGNet; loss = its own region term (MFMSNet.structure_loss) on the final map only (= the
#                      loss of MAD-DINO); validation loss = the same definition.
#   MD  `madgnet_dino` official MADGNet decoder, sub-decoders and E-SDM loss; the ResNeSt-50 encoder is replaced by
#                      DinoPyramidEncoder (frozen DINOv2 ViT-B/14 + the LoRA of MAD-DINO, same A matrices).
#   SAM `sam_lora`     official SAM ViT-B: image encoder frozen + LoRAQV (rank 8, q and v, same A matrices), position
#                      embeddings bicubically interpolated to the token grid, no prompts (dense = the no-mask embedding,
#                      sparse = none), the pretrained mask decoder trained, single mask output at 4 x the token grid ->
#                      bilinear to H x W; loss = structure_loss (as MAD-DINO); ImageNet mean / SD (= SAM's pixel mean / SD).
# ---------------------------------------------------------------------------------------------------------------------
class _ProjResize(nn.Module):
    """W9 MD: 1 x 1 conv-BN-ReLU on the tokens of one DINOv2 block, then bilinear resize to a ResNeSt-50 stage resolution."""
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, t, size):
        return F.interpolate(self.proj(t), size=size, mode='bilinear', align_corners=False)


class DinoPyramidEncoder(nn.Module):
    """W9 MD: frozen DINOv2 ViT-B/14 (official code and weights) with the LoRA of MAD-DINO, behind ResNeSt-50's
    forward_feature interface: blocks 3 / 6 / 9 / 12 -> `layer1`-`layer4` (256 / 512 / 1024 / 2048 channels at H/4, H/8, H/16,
    H/32); `conv1` + `relu`: a 3 x 3 stride-2 conv-BN-ReLU stem on the image (64 channels, H/2). Module names follow ResNeSt so
    that PERT_LAYERS['madgnet'] and the band statistics find their layers. The input arrives in [0, 1] (MADGNet host) and is
    normalised here with the ImageNet mean / SD, as in MAD-DINO."""
    def __init__(self):
        super().__init__()
        self.encoder = dinov2_backbone()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.register_buffer('encoder_sha256', torch.tensor(list(bytes.fromhex(DINO_FOUND['weights_sha256'])), dtype=torch.uint8))
        self.register_buffer('in_mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('in_std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        c = MD_PYRAMID['channels']
        self.conv1 = nn.Sequential(nn.Conv2d(3, MD_PYRAMID['stem'], 3, 2, 1, bias=False), nn.BatchNorm2d(MD_PYRAMID['stem']))
        self.relu = nn.ReLU(inplace=True)
        self.layer1, self.layer2, self.layer3, self.layer4 = (_ProjResize(768, k) for k in c)
        blocks = self.encoder.blocks
        assert isinstance(blocks, nn.ModuleList) and len(blocks) == 12 and \
            all(not isinstance(b, nn.ModuleList) for b in blocks), 'expected 12 un-chunked DINOv2 blocks'
        with torch.random.fork_rng(devices=[]):          # the A matrices of MAD-DINO (same seed, same order); B = 0
            torch.manual_seed(DINO_LORA_INIT_SEED)
            for blk in blocks:
                blk.attn.qkv = LoRAQV(blk.attn.qkv, DINO_LORA['rank'], DINO_LORA['alpha'])

    def train(self, mode=True):              # the frozen encoder always stays in eval mode
        super().train(mode)
        self.encoder.eval()
        return self

    def forward_feature(self, x, out_block_stage=4):
        assert out_block_stage == 4, out_block_stage
        H, W = x.shape[-2:]
        xn = (x - self.in_mean) / self.in_std
        h, w = (max(DINO_PATCH, int(round(s / DINO_PATCH)) * DINO_PATCH) for s in (H, W))
        xe = xn if (h, w) == (H, W) else F.interpolate(xn, size=(h, w), mode='bilinear', align_corners=False)
        t = self.encoder.get_intermediate_layers(xe, n=list(DINO_LAYERS), reshape=True, norm=True)
        f1 = self.layer1(t[0], (H // 4, W // 4))
        f2 = self.layer2(t[1], (H // 8, W // 8))
        f3 = self.layer3(t[2], (H // 16, W // 16))
        f4 = self.layer4(t[3], (H // 32, W // 32))
        return [f3, f2, f1, self.relu(self.conv1(xn))], f4


def md_pyramid_params():
    """W9 MD: trainable parameters of the stem and the four projections (checked against the built model by L23)."""
    c, s = MD_PYRAMID['channels'], MD_PYRAMID['stem']
    return 9 * 3 * s + 2 * s + sum(768 * k + 2 * k for k in c)


_v5_segmodel_loss = SegModel.loss


def _w9_segmodel_loss(self, out, batch):
    """W9 SL: the official region term on the final map only; every other MADGNet-host arm: the v5 loss, unchanged."""
    if MODEL_ZOO[self.name].get('sl'):
        l = self.net.structure_loss(out[-1][0].float(), batch['mask'])
        return l, dict(region=l.item())
    return _v5_segmodel_loss(self, out, batch)


SegModel.loss = _w9_segmodel_loss

SAM_FOUND = {}                   # filled by sam_backbone(): code commit, weights file and its SHA-256


def sam_backbone():
    """The official SAM ViT-B: code at SAM_COMMIT (cloned once into WORK_DIR, or SAM_REPO_PATH), weights from SAM_WEIGHTS_URL
    (downloaded once). Stops if the commit differs, or if SAM_WEIGHTS_SHA256 is set and the file differs."""
    root = SAM_REPO_PATH or os.path.join(WORK_DIR, 'segment-anything')
    wfile = os.path.join(WORK_DIR, 'sam_weights', os.path.basename(SAM_WEIGHTS_URL))
    os.makedirs(os.path.dirname(wfile), exist_ok=True)
    with open(os.path.join(WORK_DIR, '.sam.lock'), 'w') as lock:      # parallel runs: one clone / download at a time
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except ImportError:
            pass
        if not os.path.isdir(os.path.join(root, 'segment_anything')):
            tmp = f'{root}.tmp{os.getpid()}'
            subprocess.run(['git', 'clone', '--quiet', SAM_REPO_URL, tmp], check=True)
            subprocess.run(['git', '-C', tmp, 'checkout', '--quiet', SAM_COMMIT], check=True)
            os.replace(tmp, root)
        if not os.path.isfile(wfile):
            torch.hub.download_url_to_file(SAM_WEIGHTS_URL, wfile + '.part', progress=False)
            os.replace(wfile + '.part', wfile)
    head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    if head != SAM_COMMIT:
        raise RuntimeError(f'SAM code at {root} is {head!r}, the pinned commit is {SAM_COMMIT}')
    sha = _file_sha256(wfile)
    if SAM_WEIGHTS_SHA256 and sha != SAM_WEIGHTS_SHA256:
        raise RuntimeError(f'SAM weights {wfile}: SHA-256 {sha}, recorded {SAM_WEIGHTS_SHA256}')
    if root not in sys.path:
        sys.path.insert(0, root)
    from segment_anything import sam_model_registry
    sam = sam_model_registry['vit_b'](checkpoint=None)
    sam.load_state_dict(torch.load(wfile, map_location='cpu', weights_only=True), strict=True)
    SAM_FOUND.update(commit=head, weights_file=wfile, weights_sha256=sha)
    return sam


class SamSegNet(nn.Module):
    """W9 SAM: see the section header. `forward(x)` takes the ImageNet-normalised image and returns logits at H x W."""
    def __init__(self, sam, weights_sha256):
        super().__init__()
        self.image_encoder, self.prompt_encoder, self.mask_decoder = sam.image_encoder, sam.prompt_encoder, sam.mask_decoder
        for p in self.image_encoder.parameters():
            p.requires_grad_(False)
        for p in self.prompt_encoder.parameters():
            p.requires_grad_(False)
        self.prompt_encoder.no_mask_embed.weight.requires_grad_(True)   # the only prompt input used (no prompts)
        for p in self.mask_decoder.parameters():
            p.requires_grad_(True)
        self.register_buffer('encoder_sha256', torch.tensor(list(bytes.fromhex(weights_sha256)), dtype=torch.uint8))
        blocks = self.image_encoder.blocks
        assert len(blocks) == 12 and all(b.attn.qkv.out_features == 3 * b.attn.qkv.in_features == 3 * 768 for b in blocks)
        with torch.random.fork_rng(devices=[]):          # the A matrices of MAD-DINO (same seed, same order); B = 0
            torch.manual_seed(DINO_LORA_INIT_SEED)
            for blk in blocks:
                blk.attn.qkv = LoRAQV(blk.attn.qkv, DINO_LORA['rank'], DINO_LORA['alpha'])

    def train(self, mode=True):              # the frozen image encoder always stays in eval mode
        super().train(mode)
        self.image_encoder.eval()
        return self

    def embed(self, x):
        """Image embedding (B x 256 x h/16 x w/16) with the position embedding interpolated to the token grid."""
        enc = self.image_encoder
        t = enc.patch_embed(x)                           # B x h/16 x w/16 x 768
        pe = enc.pos_embed
        if pe.shape[1:3] != t.shape[1:3]:
            pe = F.interpolate(pe.permute(0, 3, 1, 2), size=tuple(t.shape[1:3]), mode='bicubic',
                               align_corners=False).permute(0, 2, 3, 1)
        t = t + pe
        for blk in enc.blocks:
            t = blk(t)
        return enc.neck(t.permute(0, 3, 1, 2))

    def forward(self, x):
        H, W = x.shape[-2:]
        h, w = (max(SAM_PATCH, int(round(s / SAM_PATCH)) * SAM_PATCH) for s in (H, W))
        xe = x if (h, w) == (H, W) else F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        emb = self.embed(xe)
        gh, gw = emb.shape[-2:]
        image_pe = self.prompt_encoder.pe_layer((gh, gw)).unsqueeze(0)                     # 1 x 256 x gh x gw
        dense = self.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(1, -1, gh, gw)
        sparse = emb.new_zeros((1, 0, emb.shape[1]))
        low, _ = self.mask_decoder(image_embeddings=emb, image_pe=image_pe, sparse_prompt_embeddings=sparse,
                                   dense_prompt_embeddings=dense, multimask_output=False)  # B x 1 x 4gh x 4gw
        return F.interpolate(low.float(), size=(H, W), mode='bilinear', align_corners=False)


class SamSegModel(nn.Module):
    """SegModel interface (forward, eval_forward, loss) for the SAM host; ImageNet mean / SD input normalisation."""
    def __init__(self, name, pretrained=True):
        super().__init__()
        cfg = MODEL_ZOO[name]
        self.name, self.host, self.perturbers = name, cfg['host'], None
        sam = sam_backbone()
        self.net = SamSegNet(sam, SAM_FOUND['weights_sha256'])
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

    def eval_forward(self, x):
        assert not self.training, 'eval_forward must be called in eval mode'
        logits = self.forward(x)
        return logits, logits

    def loss(self, out, batch):
        l = structure_loss(out.float(), batch['mask'])
        return l, dict(region=l.item())


_w8_build_model = build_model


def build_model(name, pretrained=True):
    if MODEL_ZOO[name]['host'] == 'sam':
        return SamSegModel(name, pretrained)
    return _w8_build_model(name, pretrained)
# <<< v6

# %% [markdown]
# ## GPU augmentation (MADGNet protocol), checkpoints

# %%
def gpu_augment(batch, gen):
    """h/v flips (p=0.5) and rotation in [-AUG_ROT_DEG, AUG_ROT_DEG] applied identically to image and targets."""
    img = batch['img']
    B, dev = img.size(0), img.device
    hf = torch.rand(B, device=dev, generator=gen) < AUG_HFLIP
    vf = torch.rand(B, device=dev, generator=gen) < AUG_VFLIP
    ang = (torch.rand(B, device=dev, generator=gen) * 2 - 1) * math.radians(AUG_ROT_DEG)
    cos, sin = torch.cos(ang), torch.sin(ang)
    sx = torch.where(hf, -1.0, 1.0)
    sy = torch.where(vf, -1.0, 1.0)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = cos * sx, -sin * sy
    theta[:, 1, 0], theta[:, 1, 1] = sin * sx, cos * sy
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    out = dict(batch)
    out['img'] = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    out['mask'] = F.grid_sample(batch['mask'], grid, mode='nearest', padding_mode='zeros', align_corners=False)
    if 'dist' in batch:
        out['dist'] = F.grid_sample(batch['dist'], grid, mode='bilinear', padding_mode='zeros', align_corners=False)
        out['bnd'] = F.grid_sample(batch['bnd'], grid, mode='nearest', padding_mode='zeros', align_corners=False)
    return out


def rescale_batch(batch, size):
    """PraNet multi-scale training: size = round(352 * rate / 32) * 32."""
    if size == batch['img'].shape[-1]:
        return batch
    out = dict(batch)
    out['img'] = F.interpolate(batch['img'], size=(size, size), mode='bilinear', align_corners=True)
    out['mask'] = (F.interpolate(batch['mask'], size=(size, size), mode='bilinear', align_corners=True) >= 0.5).float()
    if 'dist' in batch:
        out['dist'] = F.interpolate(batch['dist'], size=(size, size), mode='bilinear', align_corners=True)
        out['bnd'] = (F.interpolate(batch['bnd'], size=(size, size), mode='bilinear', align_corners=True) >= 0.5).float()
    return out


_FIXED_BUFFERS = ('dct_weight',)   # MADGNet's DCT filter banks: rebuilt identically at construction, ~120 MB per checkpoint


def model_state(model):
    """model.state_dict() without MADGNet's constant DCT buffers (re-created identically when the model is built)."""
    return {k: v for k, v in model.state_dict().items() if not any(b in k for b in _FIXED_BUFFERS)}


def load_model_state(model, state):
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not any(b in k for b in _FIXED_BUFFERS)]
    if bad or unexpected:
        raise RuntimeError(f'checkpoint does not match the model: missing {bad[:5]}, unexpected {unexpected[:5]}')
    return model
# >>> v6


_v5_model_state, _v5_load_model_state = model_state, load_model_state


def model_state(model):
    """W host: without the frozen encoder (rebuilt from the official weights; their SHA-256 is part of the state)."""
    st = _v5_model_state(model)
    if getattr(model, 'host', None) == 'dino' and not getattr(model.net, 'finetune', False):
        st = {k: v for k, v in st.items() if not k.startswith('net.encoder.') or '.lora_' in k}   # W3 C2: LoRA kept
    return st                                           # W7 FT: the fine-tuned encoder weights are part of the state


def load_model_state(model, state):
    if getattr(model, 'host', None) != 'dino':
        return _v5_load_model_state(model, state)
    if not torch.equal(state['net.encoder_sha256'].cpu(), model.net.encoder_sha256.cpu()):
        raise RuntimeError('checkpoint was trained on DINOv2 weights with SHA-256 '
                           f"{bytes(state['net.encoder_sha256'].tolist()).hex()}, this model has "
                           f'{bytes(model.net.encoder_sha256.tolist()).hex()}')
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith('net.encoder.') or '.lora_' in k]
    if getattr(model.net, 'finetune', False):           # W7 FT: a fine-tuned encoder must come from the checkpoint
        bad += [k for k in missing if k.startswith('net.encoder.')]
    if bad or unexpected:
        raise RuntimeError(f'checkpoint does not match the model: missing {bad[:5]}, unexpected {unexpected[:5]}')
    return model


def _w9_frozen_spec(model):
    """W9 MD / SAM: (prefixes of the frozen pretrained tensors, kept prefixes, key of the weights SHA-256 buffer) or None."""
    name = getattr(model, 'name', None)
    if name in MODEL_ZOO and MODEL_ZOO[name].get('dino_enc'):
        return ('net.feature_encoding.encoder.',), (), 'net.feature_encoding.encoder_sha256'
    if getattr(model, 'host', None) == 'sam':
        return ('net.image_encoder.', 'net.prompt_encoder.'), ('net.prompt_encoder.no_mask_embed.',), 'net.encoder_sha256'
    return None


def _w9_is_frozen(k, spec):
    return k.startswith(spec[0]) and '.lora_' not in k and not k.startswith(spec[1])


_w8_model_state, _w8_load_model_state = model_state, load_model_state


def model_state(model):
    """W9 MD / SAM: without the frozen pretrained weights (rebuilt from the official files; their SHA-256 is part of the
    state); LoRA, the trained stem / projections / decoders and SAM's no-mask embedding are kept."""
    st = _w8_model_state(model)
    spec = _w9_frozen_spec(model)
    return st if spec is None else {k: v for k, v in st.items() if not _w9_is_frozen(k, spec)}


def load_model_state(model, state):
    spec = _w9_frozen_spec(model)
    if spec is None:
        return _w8_load_model_state(model, state)
    sk = spec[2]
    if sk not in state or not torch.equal(state[sk].cpu(), model.state_dict()[sk].cpu()):
        raise RuntimeError(f'checkpoint was trained on other pretrained weights (or is not a {model.name} checkpoint): '
                           f'{sk} differs or is missing')
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not _w9_is_frozen(k, spec) and not any(b in k for b in _FIXED_BUFFERS)]
    if bad or unexpected:
        raise RuntimeError(f'checkpoint does not match the model: missing {bad[:5]}, unexpected {unexpected[:5]}')
    return model
# <<< v6


def save_checkpoint(path, model, opt, sched, scaler, state, gen, kind):
    """Self-contained checkpoint: weights, optimizer / scheduler / AMP-scaler state, epoch, best validation DSC, model
    variant, seed, complete run configuration, DATA_PATH, split counts and every random-number-generator state."""
    torch.save(dict(
        format='wavdisnet-v5-checkpoint/1', kind=kind, run_id=RUN_ID, model_variant=MODEL_VARIANT, model_name=MODEL_NAME,
        host=MODEL_ZOO[MODEL_NAME]['host'], seed=SEED, epoch=state['epoch'], best_epoch=state['best_epoch'],
        best_val_dsc=state['best'], early_stopping_bad_epochs=state['bad'], data_path=DATA_PATH, dataset=DS['name'],
        modality=DS['modality'], split_counts=SPLIT_COUNTS, config=RUN_CONFIG,
        model_state_dict=model_state(model), fixed_buffers_excluded=list(_FIXED_BUFFERS),
        optimizer_state_dict=opt.state_dict(), scheduler_state_dict=sched.state_dict(), scaler_state_dict=scaler.state_dict(),
        rng_state=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                       cuda=torch.cuda.get_rng_state_all() if DEVICE.type == 'cuda' else None, augmentation=gen.get_state()),
        torch_version=torch.__version__, saved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()), path)
# >>> v6


class _EncoderMomentsDropped:
    """W7 FT: stands in for the optimizer when a best / final checkpoint is saved. Its state is the optimizer's own, except
    that the two Adam moment tensors of the encoder group (group 1) are dropped; every step count and the decoder's moments
    stay (record 2026-11-25 d)."""
    def __init__(self, opt):
        self.opt = opt

    def state_dict(self):
        sd = self.opt.state_dict()
        enc = set(sd['param_groups'][1]['params']) if len(sd['param_groups']) > 1 else set()
        sd['state'] = {i: ({'step': s['step']} if i in enc and 'step' in s else s) for i, s in sd['state'].items()}
        sd['w7_note'] = 'encoder-group Adam moments dropped (size); resume uses last_checkpoint.pth'
        return sd


_v5_save_checkpoint = save_checkpoint


def save_checkpoint(path, model, opt, sched, scaler, state, gen, kind):
    """W7 FT (records 2026-11-25 b, d): the best and final checkpoints of a fine-tuned encoder store the optimizer state
    without the encoder group's Adam moments (about 0.36 GB instead of 1.4 GB); the last checkpoint, which resuming reads,
    keeps everything. Every other case unchanged."""
    if kind in ('best', 'final') and getattr(getattr(model, 'net', None), 'finetune', False):
        opt = _EncoderMomentsDropped(opt)
    return _v5_save_checkpoint(path, model, opt, sched, scaler, state, gen, kind)
# <<< v6

# %%
# ======================================================================================================================
# [6] Model construction
# ======================================================================================================================
begin_step(6, 'Model construction')
MODEL = MODEL_NAME = None
if MODE != 'train':
    report(6, 'Model construction', 'SKIPPED', 'evaluate: models are rebuilt from each checkpoint' if MODE == 'evaluate' else 'analyze mode')
else:
    MODEL_NAME = MODEL_VARIANTS[MODEL_VARIANT]
    _cfg = MODEL_ZOO[MODEL_NAME]
    seed_everything(SEED)
    MODEL = build_model(MODEL_NAME)
    _pc = count_params(MODEL)
    print(f"Model variant : {MODEL_VARIANT} -> {MODEL_NAME} ({_cfg['role']})")
    print(f"Host          : {_cfg['host']} | input normalisation: "
          f"{'none (official MADGNet: [0,1] input)' if _cfg['host'] == 'madgnet' else 'ImageNet mean/std (wavdisnet-v4)'}")
    if _cfg['pert']:
        print(f"Perturbation  : {_cfg['pert']} after {PERT_LAYERS[_cfg['host']]} with p = {PERTURB_P} "
              f"(training only; identity in eval mode; 0 parameters)")
    else:
        print('Perturbation  : none')
    # >>> v6
    if _cfg.get('gate'):
        print(f"BandGate      : after {PERT_LAYERS[_cfg['host']]} (after the perturbation), channels {PERT_CHANNELS[_cfg['host']]}, "
              f"{sum(p.numel() for p in MODEL.gates.parameters()) / 1e6:.3f} M parameters, gains in (0, {GATE_MAX}), "
              'identity at initialisation, active at inference')
    if _cfg.get('cons'):
        print(f'Consistency   : 1 - softDice(f(T(x)), sg f(x)) on the final map, lambda {CONS_LAMBDA} (ramp {CONS_RAMP_FRAC:.0%} of '
              f'the epochs), T = image band perturbation ({IBP_LEVELS} Haar levels), training only')
    if _cfg.get('aug'):
        print(f'ERM+ augment.: p = {AUG_P} per training image: band perturbation T, gamma {AUG_GAMMA}, Gaussian noise sigma '
              f'{AUG_NOISE_SIGMA}; training only (validation / test / unseen unchanged)'
              + ('' if _cfg.get('aug_detail', True) else '; detail-band gains fixed at 1 (B3 ablation)')
              + ('; detail-band gains applied in the Fourier domain (C2)' if _cfg.get('aug_fourier') else ''))
    if _cfg.get('aug_params'):
        print(f"ERM+ settings: {_cfg['aug_params']} (overrides the B1 defaults p = {AUG_P}, detail gain {IBP_DETAIL_GAIN})")
    if _cfg.get('wa'):
        print(f'Weight avg.  : equal-weight average of the weights after every optimizer step from epoch > '
              f'{WA_START_FRAC:.0%} of the budget; BatchNorm recomputed on the training images; the averaged model is evaluated')
    if _cfg.get('randconv'):
        print(f'RandConv     : p = {AUG_P} per training image: random convolution, kernel {RC_KERNELS}, mix a ~ U{RC_MIX}, output '
              'rescaled to the input mean / SD; training only (validation / test / unseen unchanged)')
    if _cfg.get('adct'):
        _as = adct_settings(DS['name'])
        print(f"Adaptive DCT : {len(MODEL.adct_blocks)} MFCA blocks, selector "
              f"{sum(p.numel() for m in MODEL.adct_blocks for p in m.freq_selector.parameters()):,} parameters; T {_as['T_start']} -> "
              f"{_as['T_end']} (cosine), MI diversity lambda {_as['lam']} after epoch {_as['warmup']} (ramp {ADCT_RAMP_EPOCHS}), "
              f'selector lr x {ADCT_LR_MULT:g}; validation / test / unseen at T = {ADCT_INFER_T}')
    if _cfg['host'] == 'dino':
        print(f"DINOv2 host  : ViT-B/14 frozen (code {DINO_FOUND['commit'][:12]}, weights SHA-256 "
              f"{DINO_FOUND['weights_sha256'][:16]}), "
              + (f'block 12 -> LINEAR decoder (one 1 x 1 convolution, {dino_head_params(MODEL_NAME):,} trainable parameters; W8), '
                 if _cfg.get('lin') else f'blocks {[i + 1 for i in DINO_LAYERS]}, decoder {DINO_DEC} '
                 f'({dino_decoder_params():,} trainable parameters), ')
              + f'input resized to multiples of {DINO_PATCH}, '
              'ImageNet mean/SD normalisation, PraNet structure loss'
              + (f"; encoder input = {_cfg['enc_scale']:.4f} x the image size (352 -> "
                 f"{max(DINO_PATCH, int(round(_cfg['enc_scale'] * 352 / DINO_PATCH)) * DINO_PATCH)} px)"
                 if _cfg.get('enc_scale', 1.0) != 1.0 else '')
              + (f"; LoRA rank {_cfg.get('lora_rank', DINO_LORA['rank'])} alpha {_cfg.get('lora_rank', DINO_LORA['alpha'])} on "
                 f"{('q', 'k', 'v') if _cfg.get('lora_k') else DINO_LORA['targets']} of attn.qkv in all 12 blocks "
                 f"({dino_lora_params(_cfg.get('lora_rank'), 3 if _cfg.get('lora_k') else 2):,} trainable parameters, B = 0 at "
                 f"start; pretrained weights frozen)" if _cfg.get('lora') else '')
              + (f"; FULL FINE-TUNING (W7): all {DINO_ENCODER_PARAMS:,} encoder weights trainable at lr x {DINO_FT_LR_MULT:g}"
                 if _cfg.get('ft') else '')
              + (f"; local context: {_cfg['lc']} x {_cfg['lc']} convolution on the token grid in each LoRA bottleneck "
                 f"({dino_lc_params(_cfg['lc']):,} trainable parameters, zero at start)" if _cfg.get('lc') else ''))
    if _cfg.get('sl'):
        print('Loss (W9 SL)  : the official MADGNet region term (structure_loss) on the final map only = the loss of MAD-DINO')
    if _cfg.get('dino_enc'):
        print(f"Encoder (MD)  : DINOv2 ViT-B/14 frozen (code {DINO_FOUND['commit'][:12]}, weights SHA-256 "
              f"{DINO_FOUND['weights_sha256'][:16]}) + LoRA rank {DINO_LORA['rank']} on q and v of all 12 blocks "
              f"({dino_lora_params():,}); blocks {[i + 1 for i in DINO_LAYERS]} -> {MD_PYRAMID['channels']} channels at "
              f"H/4 ... H/32 + stem {MD_PYRAMID['stem']} at H/2 ({md_pyramid_params():,}); MADGNet decoder and E-SDM loss")
    if _cfg['host'] == 'sam':
        print(f"SAM host      : ViT-B image encoder frozen (code {SAM_FOUND['commit'][:12]}, weights SHA-256 "
              f"{SAM_FOUND['weights_sha256'][:16]}) + LoRA rank {DINO_LORA['rank']} on q and v of all 12 blocks "
              f"({dino_lora_params():,}); position embeddings interpolated to the token grid; no prompts; mask decoder "
              f"({sum(p.numel() for p in MODEL.net.mask_decoder.parameters()):,}) and no-mask embedding trained; "
              'ImageNet mean/SD, PraNet structure loss')
    # <<< v6
    print(f"Parameters    : {_pc['params_M']:.2f} M total, {_pc['trainable_M']:.2f} M trainable, "
          f"{_pc['inference_params_M']:.2f} M used at inference")
    report(6, 'Model construction', 'PASS', f"{MODEL_NAME}, {_pc['params_M']:.2f} M parameters")

# %%
# ======================================================================================================================
# [7] GPU / memory check — the configured batch must fit; it is never reduced automatically
# ======================================================================================================================
begin_step(7, 'GPU / memory check')
PHYS_BATCH = ACCUM = None
MEMORY_CHECK = {}
if MODE != 'train':
    if MODE == 'evaluate':
        print(f'Evaluation device: {DEVICE}' + ('' if CUDA_AVAILABLE else ' (CPU: slow but valid)'))
    report(7, 'GPU / memory check', 'SKIPPED', f'{MODE} mode (no training)')
else:
    _host = MODEL_ZOO[MODEL_NAME]['host']
    PHYS_BATCH = PHYSICAL_BATCH[_host]
    ACCUM = EFFECTIVE_BATCH // PHYS_BATCH
    print(f'GPU: {ENV_INFO["gpu"]} | GPU count: {GPU_COUNT} | CUDA: {CUDA_AVAILABLE} | device: {DEVICE}')
    print(f'Physical batch: {PHYS_BATCH} | gradient accumulation: {ACCUM} | effective batch: {PHYS_BATCH * ACCUM}')
    if not CUDA_AVAILABLE:
        report(7, 'GPU / memory check', 'FAIL', 'no CUDA GPU: real training requires a GPU (Kaggle: Accelerator = GPU T4)')
        raise RuntimeError('No CUDA GPU available for training.')
    _total = torch.cuda.get_device_properties(DEVICE).total_memory
    _S = max(MS_SIZES)
    _probe = _opt = None
    _status, _peak = 'PASS', None
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(DEVICE)
        _probe = build_model(MODEL_NAME).to(DEVICE).train()          # separate copy; the real model is untouched
        _opt = torch.optim.Adam(_probe.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        _scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
        _g = torch.Generator(device=DEVICE); _g.manual_seed(0)
        _b = dict(img=torch.rand(PHYS_BATCH, 3, _S, _S, device=DEVICE, generator=_g),
                  mask=(torch.rand(PHYS_BATCH, 1, _S, _S, device=DEVICE, generator=_g) > 0.7).float(),
                  dist=torch.rand(PHYS_BATCH, 1, _S, _S, device=DEVICE, generator=_g),
                  bnd=(torch.rand(PHYS_BATCH, 1, _S, _S, device=DEVICE, generator=_g) > 0.9).float())
        for _ in range(2):                                            # forward + backward + optimizer step at 448 px
            with torch.autocast('cuda', enabled=USE_AMP):
                _out = _probe(_b['img'])
            _loss, _ = _probe.loss(_out, _b)
            _scaler.scale(_loss / ACCUM).backward(); _scaler.step(_opt); _scaler.update(); _opt.zero_grad(set_to_none=True)
            # >>> v6
            if MODEL_ZOO[MODEL_NAME].get('cons'):     # the second (consistency) forward / backward is part of the probe
                consistency_backward(_probe, _b['img'], _out, 1.0, _scaler, _g)
                _scaler.step(_opt); _scaler.update(); _opt.zero_grad(set_to_none=True)
            # <<< v6
        torch.cuda.synchronize(DEVICE)
        _peak = torch.cuda.max_memory_reserved(DEVICE) / _total
        if _peak > MEMORY_SAFETY:
            _status = 'FAIL'
    except torch.cuda.OutOfMemoryError:
        _status = 'OOM'
    except Exception as _e:
        report(7, 'GPU / memory check', 'FAIL', repr(_e)[:150])
        raise
    finally:
        del _probe, _opt
        torch.cuda.empty_cache()
    MEMORY_CHECK = dict(gpu=ENV_INFO['gpu'], gpu_memory_GB=round(_total / 1024 ** 3, 2), physical_batch=PHYS_BATCH,
                        accumulation=ACCUM, effective_batch=PHYS_BATCH * ACCUM, probe_size=_S,
                        peak_reserved_fraction=None if _peak is None else round(_peak, 4), memory_safety=MEMORY_SAFETY,
                        result=_status)
    with open(os.path.join(RUN_DIR, 'memory_check.json'), 'w') as f:
        json.dump(MEMORY_CHECK, f, indent=1)
    print(f'Memory check at {_S} px, batch {PHYS_BATCH}: peak reserved = '
          f"{'OOM' if _peak is None else f'{_peak:.1%}'} of {MEMORY_CHECK['gpu_memory_GB']} GB (limit {MEMORY_SAFETY:.0%})")
    if _status != 'PASS':
        report(7, 'GPU / memory check', 'FAIL', f'batch {PHYS_BATCH} does not fit within {MEMORY_SAFETY:.0%}')
        raise RuntimeError(f'The protocol batch ({PHYS_BATCH} x {ACCUM}) does not fit on {ENV_INFO["gpu"]} within '
                           f'{MEMORY_SAFETY:.0%} of GPU memory. The batch is NOT reduced automatically: use a GPU with '
                           f'more memory or change the protocol explicitly (and document it).')
    MODEL = MODEL.to(DEVICE)
    report(7, 'GPU / memory check', 'PASS', f'batch {PHYS_BATCH} x {ACCUM} = {PHYS_BATCH * ACCUM}, peak {_peak:.1%}')

# %% [markdown]
# ## Metrics (official MADGNet code) + HD95, precision, recall; evaluation helpers
#
# Per-image metrics use the official `BMIS_Metrics_Calculator` (DSC, IoU, weighted F-measure, S-measure, E-measure,
# MAE; prediction threshold 0.5; at 352 x 352 exactly as `IS2D_main.py`) plus HD95 (pixels), precision and recall.
# A dataset-level score is the mean over its images (official convention).

# %%
OFFICIAL_METRICS = ['DSC', 'IoU', 'WeightedF-Measure', 'S-Measure', 'E-Measure', 'MAE']
METRIC_COLUMNS = OFFICIAL_METRICS + ['HD95', 'Precision', 'Recall']
_OFFICIAL_CALC = BMIS_Metrics_Calculator(OFFICIAL_METRICS) if OFFICIAL_METRICS_AVAILABLE else None


def _s_object_rows(self, in1, in2):
    """Same value as the official BMIS_Metrics_Calculator.s_object, computed without materialising its H x W x W array.
    The official code indexes `in1[in2]` with an int64 0/1 array (integer row indexing, NOT a boolean mask), i.e. it averages
    rows 0 and 1 of in1, each repeated as often as that value occurs in in2. That statistic is reproduced from row sums
    (~1.4 s and ~350 MB per 352 x 352 image -> < 1 ms). The official definition is kept on purpose (comparability with
    MADGNet); it is not the textbook S-measure object term (documented limitation)."""
    in1 = np.array(in1, dtype=np.int64)
    in2 = np.array(in2, dtype=np.int64)
    rows, counts = np.unique(in2, return_counts=True)
    if rows.min() < 0 or rows.max() >= in1.shape[0]:
        return BMIS_Metrics_Calculator.s_object(self, in1, in2)
    sel = in1[rows].astype(np.float64)                       # (n_rows, W)
    n = counts.sum() * in1.shape[1]
    x = float((counts * sel.sum(1)).sum() / n)
    sigma_x = float(np.sqrt((counts * ((sel - x) ** 2).sum(1)).sum() / n))
    return 2 * x / (pow(x, 2) + 1 + sigma_x + 1e-8)


FAST_SMEASURE = None      # set by verify_fast_smeasure(): True = verified equal to the official code on real masks


def verify_fast_smeasure(cache, n=4, tol=1e-6):
    """Compares the fast S-measure with the unmodified official code on real ground-truth masks of `cache` (prediction =
    the mask dilated by 3 px, i.e. a realistic imperfect prediction). Installs the fast version only if all agree within
    1e-6 (offline check on 30 real masks of 5 datasets x 4 prediction types: max difference 2.4e-8, which is float
    summation error of the official code over its ~43 million-element array)."""
    global FAST_SMEASURE
    if FAST_SMEASURE is not None or _OFFICIAL_CALC is None:
        return FAST_SMEASURE
    ref = BMIS_Metrics_Calculator(['S-Measure'])
    fast = BMIS_Metrics_Calculator(['S-Measure'])
    import types
    fast.s_object = types.MethodType(_s_object_rows, fast)
    idx = [i for i in range(len(cache['ids'])) if 0 < int(cache['mask'][i, 0].sum()) < cache['mask'][i, 0].numel()][:n]
    diffs = []
    for i in idx:
        gt = cache['mask'][i, 0]
        pred = torch.from_numpy(ndi.binary_dilation(gt.numpy().astype(bool), iterations=3).astype(np.float32) * 0.9)
        diffs.append(abs(float(ref.get_metrics_dict(pred, gt.float())['S-Measure']) -
                         float(fast.get_metrics_dict(pred, gt.float())['S-Measure'])))
    FAST_SMEASURE = bool(idx) and max(diffs) <= tol
    if FAST_SMEASURE:
        _OFFICIAL_CALC.s_object = types.MethodType(_s_object_rows, _OFFICIAL_CALC)
        print(f'S-measure: fast exact implementation verified on {len(idx)} real masks (max |difference| '
              f'{max(diffs):.1e}) and installed')
    else:
        warn(f'fast S-measure not verified (differences {diffs}); using the slow official implementation')
    return FAST_SMEASURE


def hd95(pred, gt):
    """95th percentile of the symmetric surface distances (pixels). Both empty -> 0; exactly one empty -> NaN."""
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float('nan')
    sp = pred ^ ndi.binary_erosion(pred)
    sg = gt ^ ndi.binary_erosion(gt)
    d_pg = ndi.distance_transform_edt(~sg)[sp]
    d_gp = ndi.distance_transform_edt(~sp)[sg]
    return float(np.percentile(np.hstack([d_pg, d_gp]), 95))


def image_metrics(prob, gt):
    """prob: float tensor (H,W) in [0,1]; gt: uint8 tensor (H,W). Official metrics + HD95 + precision + recall."""
    if _OFFICIAL_CALC is None:
        raise RuntimeError('official metric code is required')
    p = (prob.numpy() >= 0.5)
    g = gt.numpy().astype(bool)
    res = {k: float(v) for k, v in _OFFICIAL_CALC.get_metrics_dict(prob, gt.float()).items()}
    tp, fp, fn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
    res['Precision'] = float(tp / (tp + fp)) if tp + fp else float('nan')
    res['Recall'] = float(tp / (tp + fn)) if tp + fn else float('nan')
    res['HD95'] = hd95(p, g)
    return res


def iterate(cache, idx, bs, with_aux):
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        b = dict(img=cache['img'][j].to(DEVICE, non_blocking=True).float().div_(255),
                 mask=cache['mask'][j].to(DEVICE, non_blocking=True).float())
        if with_aux:
            b['dist'] = cache['dist'][j].to(DEVICE).float()
            b['bnd'] = cache['bnd'][j].to(DEVICE).float()
        yield j, b


def dsc_iou(probs, masks):
    """Per-image DSC and IoU at threshold 0.5 (same smoothing as the official DSC)."""
    p = (probs >= 0.5).float().flatten(1)
    g = masks[:, 0].float().flatten(1)
    inter = (p * g).sum(1)
    ps, gs = p.sum(1), g.sum(1)
    return ((2 * inter + 1e-5) / (ps + gs + 1e-5)).numpy(), ((inter + 1e-5) / (ps + gs - inter + 1e-5)).numpy()


def sync():
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize(DEVICE)


@torch.no_grad()
def eval_pass(model, cache, bs, need_loss, desc, transform=None, show=True):
    """Eval-mode pass (BatchNorm running statistics, perturbations off). Returns (probs N x H x W on CPU, mean loss or
    None). With need_loss the loss is the training loss definition (MADGNet: E-SDM loss of all four stages)."""
    model.eval()
    probs, loss_sum, dsc_sum, n = [], 0.0, 0.0, 0
    aux = need_loss and model.host == 'madgnet'
    idx = torch.arange(len(cache['ids']))
    it = iterate(cache, idx, bs, aux)
    pbar = tqdm(it, total=math.ceil(len(idx) / bs), desc=desc, leave=False, mininterval=TQDM_MININTERVAL, disable=not show)
    for _, b in pbar:
        x = b['img'] if transform is None else transform(b['img'])
        with torch.autocast(DEVICE.type, enabled=USE_AMP and DEVICE.type == 'cuda'):
            if need_loss:
                out, logits = model.eval_forward(x)
            else:
                logits = model(x)
        if need_loss:
            l, _ = model.loss(out, b)
            loss_sum += float(l) * x.size(0)
        pr = torch.sigmoid(logits.float())
        dsc_sum += float(dsc_iou(pr.cpu(), b['mask'].cpu())[0].sum())
        n += x.size(0)
        probs.append(pr.cpu())
        pbar.set_postfix({**({'loss': f'{loss_sum / n:.4f}'} if need_loss else {}), 'DSC': f'{dsc_sum / n:.4f}'})
    pbar.close()
    return torch.cat(probs)[:, 0], (loss_sum / n if need_loss else None)


def evaluate_full(model, cache, pred_dir=None, desc='test'):
    """Per-image metrics of every test image (official metrics + HD95 + precision + recall) and optional probability
    PNGs. Returns (DataFrame, timing dict). Inference time (model forward) and metric time are measured separately."""
    verify_fast_smeasure(cache)
    sync(); t0 = time.time()
    probs, _ = eval_pass(model, cache, 8, need_loss=False, desc=f'{desc} inference')
    sync(); t_inf = time.time() - t0
    t1 = time.time()
    rows = []
    for i in tqdm(range(len(probs)), desc=f'{desc} metrics', leave=False, mininterval=TQDM_MININTERVAL):
        r = dict(id=cache['ids'][i], case=cache['cases'][i], group=cache['groups'][i])
        r.update(image_metrics(probs[i], cache['mask'][i, 0]))
        rows.append(r)
        if pred_dir:
            Image.fromarray((probs[i].numpy() * 255).astype(np.uint8)).save(os.path.join(pred_dir, f"{cache['ids'][i]}.png"))
    t_met = time.time() - t1
    n = len(probs)
    return pd.DataFrame(rows), dict(images=n, inference_s=t_inf, inference_ms_per_image=1000 * t_inf / max(n, 1),
                                    metrics_and_saving_s=t_met)


def summarise_metrics(df, exclude_ids=()):
    D = df[~df.id.isin(set(exclude_ids))]
    out = dict(n_images=int(len(D)))
    for k in METRIC_COLUMNS:
        v = D[k].astype(float)
        out[k] = dict(mean=float(np.nanmean(v)), std=float(np.nanstd(v)), median=float(np.nanmedian(v)),
                      n_valid=int(v.notna().sum()))
    out['HD95_nan_images'] = int(D['HD95'].isna().sum())
    return out


class TimeBudgetExceeded(Exception):
    pass

# %%
# ======================================================================================================================
# [8] Training
# ======================================================================================================================
begin_step(8, 'Training')
TRAINING_COMPLETE = False
TRAIN_STATE = None
RUN_CONFIG = {}
EPOCHS = PATIENCE = MIN_EPOCHS = None
SESSION_TIMING = dict(memory_check=MEMORY_CHECK, data_load_s=DATA_STATS.get('load_time_s'))
if MODE != 'train':
    report(8, 'Training', 'SKIPPED', f'{MODE} mode')
else:
    EPOCHS = DS['epochs']
    # >>> v6
    if MODEL_VARIANT in VARIANT_EPOCHS:              # E4 (amendment 2026-10-21): longer schedule for the e200 variants
        EPOCHS = int(VARIANT_EPOCHS[MODEL_VARIANT])
    if DEBUG_EPOCHS:                                  # verification suite only
        EPOCHS = int(DEBUG_EPOCHS)
    # <<< v6
    PATIENCE = max(10, int(round(EPOCHS * PATIENCE_FRAC)))
    MIN_EPOCHS = int(round(EPOCHS * MIN_EPOCH_FRAC))
    _host = MODEL_ZOO[MODEL_NAME]['host']
    RUN_CONFIG = dict(
        run_id=RUN_ID, mode=MODE, data_path=DATA_PATH, dataset=DS['name'], profile_key=DS_KEY, modality=DS['modality'],
        split_counts=SPLIT_COUNTS, split_sha256=DS['sha256'], model_variant=MODEL_VARIANT, model_name=MODEL_NAME, host=_host,
        perturbation=MODEL_ZOO[MODEL_NAME]['pert'], perturbation_p=PERTURB_P, perturbation_layers=PERT_LAYERS[_host],
        seed=SEED, planned_seeds=list(PLANNED_SEEDS), epochs=EPOCHS, patience=PATIENCE, min_epochs=MIN_EPOCHS,
        image_size=IMAGE_SIZE, multiscale_sizes=MS_SIZES, optimizer='Adam', lr=LR, min_lr=MIN_LR, weight_decay=WEIGHT_DECAY,
        scheduler='CosineAnnealingLR(T_max=epochs, eta_min=min_lr), stepped once per epoch', effective_batch=EFFECTIVE_BATCH,
        physical_batch=PHYS_BATCH, accumulation=ACCUM, amp=USE_AMP, memory_safety=MEMORY_SAFETY, memory_check=MEMORY_CHECK,
        augmentation=dict(hflip=AUG_HFLIP, vflip=AUG_VFLIP, rotation_deg=AUG_ROT_DEG, multiscale=MS_SIZES),
        loss='MADGNet Eq. 10 (E-SDM, 4 stages)' if _host == 'madgnet' else 'Dice + BCE (+ CFDM terms for v4_original)',
        model_selection='best validation mean DSC (threshold 0.5, 352 px)', time_budget_hours=TIME_BUDGET_HOURS,
        random_state=dict(seed_everything='python, numpy, torch, cuda seeded with SEED at model construction and at '
                                          'training start', data_order='torch.Generator().manual_seed(SEED*1000 + epoch)',
                          augmentation='CUDA torch.Generator seeded with SEED', cudnn_deterministic=True,
                          use_deterministic_algorithms='warn_only (bilinear upsampling backward is non-deterministic)'),
        madgnet_commit=MADGNET_HEAD, environment=ENV_INFO,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), resume_history=[])
    # >>> v6
    CONS_ON = bool(MODEL_ZOO[MODEL_NAME].get('cons'))
    AUG_ON = bool(MODEL_ZOO[MODEL_NAME].get('aug'))
    AUG_DETAIL = bool(MODEL_ZOO[MODEL_NAME].get('aug_detail', True))      # False only for the B3 ablation
    RC_ON = bool(MODEL_ZOO[MODEL_NAME].get('randconv'))                  # C1 comparator
    AUG_FOURIER = bool(MODEL_ZOO[MODEL_NAME].get('aug_fourier'))         # C2: detail-band gains in the Fourier domain
    AUG_PARAMS = dict(MODEL_ZOO[MODEL_NAME].get('aug_params') or {})     # I3: per-variant ERM+ settings (empty = B1)
    WA_ON = bool(MODEL_ZOO[MODEL_NAME].get('wa'))                        # I1: dense weight averaging
    WA_START_EPOCH = int(round(EPOCHS * WA_START_FRAC))                  # average from epoch index >= this (epoch > floor)
    ADCT_ON = bool(MODEL_ZOO[MODEL_NAME].get('adct'))                    # F1: content-adaptive DCT frequency selection
    ADCT_S = adct_settings(DS['name']) if ADCT_ON else None
    if MODEL_ZOO[MODEL_NAME].get('gate') or CONS_ON or AUG_ON or RC_ON or MODEL_VARIANT in V6_VARIANTS:   # v5 variants: v5 keys only
        RUN_CONFIG['v6'] = dict(
            code_version=CODE_VERSION, v5_reference_sha256=V5_REFERENCE_SHA256, gate=bool(MODEL_ZOO[MODEL_NAME].get('gate')),
            consistency=CONS_ON, gate_layers=PERT_LAYERS[_host], gate_channels=PERT_CHANNELS.get(_host),
            gate_reduction=GATE_REDUCTION, gate_max=GATE_MAX, cons_lambda=CONS_LAMBDA, cons_ramp_frac=CONS_RAMP_FRAC,
            ibp=dict(levels=IBP_LEVELS, detail_gain=list(IBP_DETAIL_GAIN), contrast=list(IBP_CONTRAST),
                     brightness=list(IBP_BRIGHTNESS), colour=list(IBP_COLOUR)),
            consistency_definition='L = L_ESDM(f(x), y) + lambda(t) [1 - softDice(sigmoid f(T(x)), sg sigmoid f(x))], final map, '
                                   'BatchNorm running statistics frozen in the T(x) pass, T seeded with SEED * 1000003 + epoch',
            erm_plus=AUG_ON, aug_p=AUG_P, aug_gamma=list(AUG_GAMMA), aug_noise_sigma=list(AUG_NOISE_SIGMA),
            aug_detail_bands=AUG_DETAIL, aug_fourier_bands=AUG_FOURIER,
            erm_plus_definition='with probability AUG_P per training image: clamp(noise(gamma(T(x))), 0, 1) after the v5 geometric '
                                'augmentation and rescale; own generator SEED * 1000033 + epoch; training only')
        RUN_CONFIG['v6'].update(epochs_override=VARIANT_EPOCHS.get(MODEL_VARIANT), clinicdb_dev=bool(CLINICDB_DEV),
                                aug_params={k: list(v) if isinstance(v, tuple) else v for k, v in AUG_PARAMS.items()},
                                weight_averaging=WA_ON, wa_start_epoch=(WA_START_EPOCH + 1) if WA_ON else None,
                                randconv_after_erm=bool(AUG_ON and RC_ON), adaptive_dct=ADCT_ON)
        if ADCT_ON:
            RUN_CONFIG['v6'].update(adct=dict(ADCT_S, ramp_epochs=ADCT_RAMP_EPOCHS, lr_mult=ADCT_LR_MULT, infer_T=ADCT_INFER_T,
                                              T_min=ADCT_T_MIN, init_std=ADCT_INIT_STD, reduction=ADCT_REDUCTION),
                                    adct_definition='w = softmax(MLP(GAP(x)) / T) over the 16 DCT bases of every MFCA block (official: '
                                    '1/16); L = L_ESDM + lambda(e) * (-mean_blocks [H(mean_b w) - mean_b H(w)]); T cosine T_start -> '
                                    'T_end per 1-based epoch; lambda 0 until warmup, then linear ramp; selector lr x lr_mult, no '
                                    'weight decay; selectors initialised under seed 0 (fork_rng); validation / test at infer_T')
        if _host == 'dino':           # W (DRAFT amendment 2026-11-05 W)
            RUN_CONFIG['loss'] = ('MADGNet region term as released (official MFMSNet.structure_loss: mean BCE + weighted IoU) '
                                  'on the final map')
            RUN_CONFIG['v6'].update(dino=dict(repo=DINO_REPO_URL, commit=DINO_FOUND['commit'], weights_url=DINO_WEIGHTS_URL,
                                              weights_sha256=DINO_FOUND['weights_sha256'], layers=list(DINO_LAYERS),
                                              patch=DINO_PATCH, decoder=DINO_DEC, frozen_encoder=True,
                                              decoder_params=dino_decoder_params(),
                                              enc_scale=MODEL_ZOO[MODEL_NAME].get('enc_scale', 1.0),
                                              lora=(dict(rank=DINO_LORA['rank'], alpha=DINO_LORA['alpha'],
                                                         targets=list(DINO_LORA['targets']), blocks=12,
                                                         init_seed=DINO_LORA_INIT_SEED, params=dino_lora_params())
                                                    if MODEL_ZOO[MODEL_NAME].get('lora') else None)))
            if MODEL_ZOO[MODEL_NAME].get('lc'):     # W4 LC (DRAFT amendment 2026-11-16 W4); absent for every earlier variant
                RUN_CONFIG['v6']['dino'].update(local_context=dict(
                    kernel=MODEL_ZOO[MODEL_NAME]['lc'], params=dino_lc_params(MODEL_ZOO[MODEL_NAME]['lc']), init='zero',
                    definition='delta = B(A x + Conv_kxk(A x)) * alpha / r on the patch-token grid, in the query and value '
                               'LoRA paths of all 12 blocks; prefix (class) tokens not mixed'))
            if MODEL_ZOO[MODEL_NAME].get('lin'):    # W8 (DRAFT Amendment 2026-11-28 W8); absent for every earlier variant
                RUN_CONFIG['v6']['dino'].update(
                    decoder_params=dino_head_params(MODEL_NAME),
                    w8=dict(record='Thesis/WavDisNet_Pilot_Plan.md, record 2026-11-28 (b)', decoder='linear',
                            definition='logits = Conv1x1(768 -> 1) on the normalised patch tokens of block 12 (DINOv2 '
                                       'get_intermediate_layers, norm=True), bilinear upsampling to the input size',
                            init_seed=DINO_LIN_INIT_SEED, params=dino_head_params(MODEL_NAME)))
            _z7 = MODEL_ZOO[MODEL_NAME]
            if _z7.get('ft') or _z7.get('lora_rank') or _z7.get('lora_k'):   # W7 (Amendment 2026-11-25); absent for earlier variants
                _r7 = _z7.get('lora_rank', DINO_LORA['rank'])
                _t7 = ['q', 'k', 'v'] if _z7.get('lora_k') else list(DINO_LORA['targets'])
                RUN_CONFIG['v6']['dino'].update(
                    frozen_encoder=not _z7.get('ft', False),
                    lora=(dict(rank=_r7, alpha=_r7, targets=_t7, blocks=12, init_seed=DINO_LORA_INIT_SEED,
                               params=dino_lora_params(_r7, len(_t7))) if _z7.get('lora') else None),
                    w7=dict(record='Thesis/WavDisNet_Pilot_Plan.md, records 2026-11-25 (a, b)',
                            finetune=(dict(encoder_lr_mult=DINO_FT_LR_MULT, encoder_params=DINO_ENCODER_PARAMS,
                                           encoder_mode='eval (no dropout / drop-path)',
                                           best_final_checkpoints='optimizer state without the encoder-group Adam '
                                                                  'moments (records 2026-11-25 b, d)')
                                      if _z7.get('ft') else None)))
        _z9 = MODEL_ZOO[MODEL_NAME]
        if _z9.get('sl') or _z9.get('dino_enc') or _host == 'sam':   # W9 (DRAFT Amendment 2026-12-18); absent for earlier variants
            _w9 = dict(record='Thesis/WavDisNet_Pilot_Plan.md, records 2026-12-18 (b, c)', arm=MODEL_NAME)
            if _z9.get('sl'):
                RUN_CONFIG['loss'] = ('MADGNet region term as released (official MFMSNet.structure_loss: mean BCE + weighted IoU) '
                                      'on the final map only (= the loss of MAD-DINO)')
            if _z9.get('dino_enc'):
                _w9.update(encoder=dict(repo=DINO_REPO_URL, commit=DINO_FOUND['commit'], weights_sha256=DINO_FOUND['weights_sha256'],
                                        layers=list(DINO_LAYERS), patch=DINO_PATCH, pyramid=MD_PYRAMID,
                                        pyramid_params=md_pyramid_params(),
                                        lora=dict(rank=DINO_LORA['rank'], alpha=DINO_LORA['alpha'],
                                                  targets=list(DINO_LORA['targets']), blocks=12,
                                                  init_seed=DINO_LORA_INIT_SEED, params=dino_lora_params()),
                                        normalisation='ImageNet mean / SD inside the encoder (MADGNet host input in [0, 1])'))
            if _host == 'sam':
                RUN_CONFIG['loss'] = ('MADGNet region term as released (official MFMSNet.structure_loss: mean BCE + weighted IoU) '
                                      'on the final map')
                _w9.update(sam=dict(repo=SAM_REPO_URL, commit=SAM_FOUND['commit'], weights_url=SAM_WEIGHTS_URL,
                                    weights_sha256=SAM_FOUND['weights_sha256'], patch=SAM_PATCH, frozen_image_encoder=True,
                                    lora=dict(rank=DINO_LORA['rank'], alpha=DINO_LORA['alpha'],
                                              targets=list(DINO_LORA['targets']), blocks=12,
                                              init_seed=DINO_LORA_INIT_SEED, params=dino_lora_params()),
                                    trained=['LoRA', 'mask_decoder (pretrained init)', 'prompt_encoder.no_mask_embed'],
                                    prompts='none (dense = no-mask embedding, sparse = empty); single mask output',
                                    position_embedding='bicubic interpolation of the 64 x 64 table to the token grid'))
            RUN_CONFIG['v6']['w9'] = _w9
        if RC_ON:
            RUN_CONFIG['v6'].update(randconv=True, rc_p=AUG_P, rc_kernels=list(RC_KERNELS), rc_mix=list(RC_MIX),
                                    randconv_definition='with probability AUG_P per training image: clamp(a x + (1 - a) r, 0, 1), r = '
                                    'random convolution (k ~ U(RC_KERNELS), w ~ N(0, 1/(k^2 C_in)), reflect padding) rescaled to the '
                                    'input mean / SD, a ~ U(RC_MIX); grey images stay grey; own generator SEED * 1000033 + epoch; '
                                    'training only')
    if DEBUG_EPOCHS or DEBUG_MAX_STEPS or DEBUG_MAX_EVAL_IMAGES:
        RUN_CONFIG['debug'] = dict(epochs=DEBUG_EPOCHS, max_steps=DEBUG_MAX_STEPS, max_eval_images=DEBUG_MAX_EVAL_IMAGES,
                                   note='verification run, not an experiment')
    # <<< v6
    _best_path, _last_path = os.path.join(RUN_DIR, 'best_model.pth'), os.path.join(RUN_DIR, 'last_checkpoint.pth')
    _em_path, _tl_path = os.path.join(RUN_DIR, 'epoch_metrics.csv'), os.path.join(RUN_DIR, 'training_log.csv')
    _resume_ck = None
    if RESUME_FROM:
        _src_last = os.path.join(RESUME_FROM, 'last_checkpoint.pth')
        if not (os.path.isfile(_src_last) and os.path.isfile(os.path.join(RESUME_FROM, 'config.json'))):
            report(8, 'Training', 'FAIL', f'RESUME_FROM has no last_checkpoint.pth / config.json: {RESUME_FROM}')
            raise FileNotFoundError(_src_last)
        _old = json.load(open(os.path.join(RESUME_FROM, 'config.json')))
        _keys = ['dataset', 'model_variant', 'model_name', 'seed', 'epochs', 'patience', 'min_epochs', 'image_size',
                 'multiscale_sizes', 'lr', 'min_lr', 'weight_decay', 'effective_batch', 'physical_batch', 'accumulation',
                 'amp', 'perturbation_p', 'split_sha256']
        _diff = {k: (_old.get(k), RUN_CONFIG[k]) for k in _keys if _old.get(k) != RUN_CONFIG[k]}
        # >>> v6
        for _k6 in ('v6', 'debug'):
            _o6 = json.loads(json.dumps(_old.get(_k6), default=str))
            _n6 = json.loads(json.dumps(RUN_CONFIG.get(_k6), default=str))
            if _o6 != _n6:
                _diff[_k6] = (_o6, _n6)
        # <<< v6
        if _diff:
            report(8, 'Training', 'FAIL', 'RESUME_FROM belongs to a different experiment')
            raise ValueError(f'RESUME_FROM config differs from this run: {_diff}')
        for _root, _dirs, _files in os.walk(RESUME_FROM):          # copy the interrupted run into the new session
            _rel = os.path.relpath(_root, RESUME_FROM)
            os.makedirs(os.path.join(RUN_DIR, _rel), exist_ok=True)
            for _fn in _files:
                _dst = os.path.join(RUN_DIR, _rel, _fn)
                if not os.path.exists(_dst):
                    shutil.copy2(os.path.join(_root, _fn), _dst)
        _resume_ck = torch.load(_last_path, map_location=DEVICE, weights_only=False)
        # >>> v6
        # Fix of a v5 resume bug found by the verification suite (check D6, 2026-10-16): map_location=DEVICE also moves the
        # saved RNG states to the GPU, but torch.set_rng_state / CUDA set_rng_state accept CPU ByteTensors only ("RNG state
        # must be a torch.ByteTensor"), so a GPU resume crashed. No v5 run was ever resumed: the v5 results are unaffected.
        _rs6 = _resume_ck['rng_state']
        _rs6['torch'] = _rs6['torch'].cpu()
        _rs6['augmentation'] = _rs6['augmentation'].cpu()
        if _rs6.get('cuda') is not None:
            _rs6['cuda'] = [t.cpu() for t in _rs6['cuda']]
        # <<< v6
        RUN_CONFIG['created_utc'] = _old.get('created_utc')
        RUN_CONFIG['resume_history'] = _old.get('resume_history', []) + [dict(
            resumed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), resumed_from=RESUME_FROM,
            at_epoch=_resume_ck['epoch'], data_path=DATA_PATH, gpu=ENV_INFO['gpu'])]
    with open(os.path.join(RUN_DIR, 'config.json'), 'w') as f:
        json.dump(RUN_CONFIG, f, indent=1, default=str)

    model = MODEL
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # >>> v6
    if ADCT_ON:      # F1: selector parameters in their own group (lr x ADCT_LR_MULT, no weight decay); group 0 = the host
        opt = torch.optim.Adam([dict(params=[p for n, p in model.named_parameters() if 'freq_selector' not in n]),
                                dict(params=[p for n, p in model.named_parameters() if 'freq_selector' in n],
                                     lr=LR * ADCT_LR_MULT, weight_decay=0.0)], lr=LR, weight_decay=WEIGHT_DECAY)
    if getattr(getattr(model, 'net', None), 'finetune', False):   # W7 FT: group 0 = decoder at LR, group 1 = encoder at LR x mult
        opt = torch.optim.Adam([dict(params=[p for n, p in model.named_parameters() if not n.startswith('net.encoder.')]),
                                dict(params=[p for n, p in model.named_parameters() if n.startswith('net.encoder.')],
                                     lr=LR * DINO_FT_LR_MULT)], lr=LR, weight_decay=WEIGHT_DECAY)
    # <<< v6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=MIN_LR)
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    gen = torch.Generator(device=DEVICE)
    state = dict(epoch=0, best=-1.0, best_epoch=-1, bad=0)
    if _resume_ck is not None:
        load_model_state(model, _resume_ck['model_state_dict'])
        opt.load_state_dict(_resume_ck['optimizer_state_dict'])
        sched.load_state_dict(_resume_ck['scheduler_state_dict'])
        scaler.load_state_dict(_resume_ck['scaler_state_dict'])
        state = dict(epoch=_resume_ck['epoch'], best=_resume_ck['best_val_dsc'], best_epoch=_resume_ck['best_epoch'],
                     bad=_resume_ck['early_stopping_bad_epochs'])
        _rs = _resume_ck['rng_state']
        random.setstate(_rs['python']); np.random.set_state(_rs['numpy']); torch.set_rng_state(_rs['torch'])
        if _rs['cuda'] is not None:
            torch.cuda.set_rng_state_all(_rs['cuda'])
        gen.set_state(_rs['augmentation'].cpu())
        for _p in (_em_path, _tl_path):                            # drop log rows of an epoch that was not checkpointed
            if os.path.isfile(_p):
                _d = pd.read_csv(_p)
                _d[_d.epoch <= state['epoch']].to_csv(_p, index=False)
        print(f"RESUMED from epoch {state['epoch']} (best val DSC {state['best']:.4f} @ epoch {state['best_epoch']})")
        del _resume_ck
    else:
        seed_everything(SEED)          # identical RNG stream at training start, independent of earlier cells
        gen.manual_seed(SEED)
    # >>> v6
    WA, _wa_path = None, os.path.join(RUN_DIR, 'wa_state.pth')
    if WA_ON:                          # I1: running average, saved with every last_checkpoint (resume restores it)
        WA = torch.load(_wa_path, map_location=DEVICE, weights_only=False) if (RESUME_FROM and os.path.isfile(_wa_path)) \
            else wa_init(model)
        print(f"Weight averaging: from epoch {WA_START_EPOCH + 1} (floor {MIN_EPOCHS}), {WA['n']} snapshots so far")
    # <<< v6

    tr, va = get_cache('train'), get_cache('val')
    n_train = len(tr['ids'])
    steps_per_epoch = (n_train // (PHYS_BATCH * ACCUM)) * ACCUM     # complete effective batches of 16 only
    print(f"Training {MODEL_VARIANT} ({MODEL_NAME}) on {DS['name']} | seed {SEED} | {DEVICE} ({ENV_INFO['gpu']})")
    print(f'  {n_train} train / {len(va["ids"])} val images | batch {PHYS_BATCH} x {ACCUM} = {PHYS_BATCH * ACCUM} | '
          f'{steps_per_epoch} micro-batches = {steps_per_epoch // ACCUM} optimizer steps per epoch '
          f'({n_train - steps_per_epoch * PHYS_BATCH} images left out per epoch, a different random subset each epoch)')
    print(f'  epochs {EPOCHS} | early stopping: patience {PATIENCE}, not before epoch {MIN_EPOCHS} | '
          f'checkpoints -> {RUN_DIR}')
    report(8, 'Training', 'RUNNING', f'{EPOCHS} epochs max')
    _is_madg = _host == 'madgnet'
    try:
        while state['epoch'] < EPOCHS and not (state['epoch'] >= MIN_EPOCHS and state['bad'] >= PATIENCE):
            ep = state['epoch']
            lr_now = opt.param_groups[0]['lr']
            model.train()
            torch.cuda.reset_peak_memory_stats(DEVICE)
            perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(SEED * 1000 + ep))
            # >>> v6
            if CONS_ON:      # own generator for T(x), reseeded per epoch: exact resume, geometric augmentation stream = v5
                ibp_gen = torch.Generator(device=DEVICE)
                ibp_gen.manual_seed(SEED * 1000003 + ep)
            if AUG_ON or RC_ON:       # own generator for ERM+ / RandConv, reseeded per epoch (same reasons)
                aug_gen = torch.Generator(device=DEVICE)
                aug_gen.manual_seed(SEED * 1000033 + ep)
            if AUG_ON and RC_ON:      # I2: RandConv on its own generator, so the ERM+ stream equals B1's
                rc_gen = torch.Generator(device=DEVICE)
                rc_gen.manual_seed(SEED * 1000037 + ep)
            if ADCT_ON:               # F1: this epoch's training temperature and diversity weight (1-based epoch)
                _adct_T, _adct_lam = adct_temperature(ep + 1, EPOCHS, ADCT_S), adct_lambda(ep + 1, ADCT_S)
                adct_set_temperature(model.adct_blocks, _adct_T)
            # <<< v6
            sync(); t_ep = time.time()
            sums, cnt, log_rows = defaultdict(float), 0, []
            opt.zero_grad(set_to_none=True)
            pbar = tqdm(iterate(tr, perm[:steps_per_epoch * PHYS_BATCH], PHYS_BATCH, _is_madg), total=steps_per_epoch,
                        desc=f'Epoch {ep + 1}/{EPOCHS} train', leave=False, mininterval=TQDM_MININTERVAL)
            for step, (_, b) in enumerate(pbar):
                # >>> v6
                if DEBUG_MAX_STEPS and step >= int(DEBUG_MAX_STEPS):          # verification suite only
                    break
                # <<< v6
                with torch.no_grad():
                    b = gpu_augment(b, gen)
                    size = MS_SIZES[int(torch.randint(len(MS_SIZES), (1,), generator=gen, device=DEVICE).item())]
                    b = rescale_batch(b, size)
                    # >>> v6
                    if AUG_ON:                   # ERM+ on the supervised view (B arms); masks / targets unchanged
                        b['img'], _aug_frac = appearance_augment(b['img'], aug_gen, p=AUG_PARAMS.get('p'), detail=AUG_DETAIL,
                                                                 fourier=AUG_FOURIER, detail_gain=AUG_PARAMS.get('detail_gain'))
                    if RC_ON:                    # C1 RandConv (alone), or I2 RandConv after ERM+ (own generator)
                        b['img'], _rc_frac = randconv_augment(b['img'], rc_gen if AUG_ON else aug_gen)
                        if not AUG_ON:
                            _aug_frac = _rc_frac
                    # <<< v6
                with torch.autocast('cuda', enabled=USE_AMP):
                    out = model(b['img'])
                loss, parts = model.loss(out, b)
                # >>> v6
                if AUG_ON or RC_ON:
                    parts['aug_fraction'] = _aug_frac
                if AUG_ON and RC_ON:
                    parts['rc_fraction'] = _rc_frac
                if ADCT_ON:                      # F1: mutual-information diversity loss on this forward's routing weights
                    _ldiv = adct_mi_loss(model.adct_blocks)
                    if _ldiv is not None:
                        loss = loss + _adct_lam * _ldiv
                    parts.update(adct_T=_adct_T, adct_lambda=_adct_lam, adct_div=float('nan') if _ldiv is None else float(_ldiv),
                                 **adct_weight_stats(model.adct_blocks))
                # <<< v6
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'non-finite loss at epoch {ep + 1} step {step + 1}')
                scaler.scale(loss / ACCUM).backward()
                # >>> v6
                if CONS_ON:
                    parts['cons_lambda'] = cons_lambda(ep, step, steps_per_epoch, EPOCHS)
                    parts['consistency'] = consistency_backward(model, b['img'], out, parts['cons_lambda'], scaler, ibp_gen)
                # <<< v6
                stepped = (step + 1) % ACCUM == 0
                if stepped:
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
                # >>> v6
                if WA_ON and stepped and ep >= WA_START_EPOCH:      # I1: dense equal-weight average after every step
                    wa_update(WA, model)
                # <<< v6
                lv = loss.item()
                sums['loss'] += lv; cnt += 1
                for k, v in parts.items():
                    sums[k] += v
                log_rows.append(dict(epoch=ep + 1, step=step + 1, input_size=size, loss=lv, lr=lr_now, optimizer_step=stepped,
                                     **parts))
                pbar.set_postfix(loss=f"{sums['loss'] / cnt:.4f}", lr=f'{lr_now:.2e}', size=size)
            pbar.close()
            sync(); train_time = time.time() - t_ep
            sched.step()
            # >>> v6
            if ADCT_ON:      # F1: validation (checkpoint selection) at the fixed inference temperature
                adct_set_temperature(model.adct_blocks, ADCT_INFER_T)
            # <<< v6
            t_val = time.time()
            vprobs, vloss = eval_pass(model, va, PHYS_BATCH, need_loss=True, desc=f'Epoch {ep + 1}/{EPOCHS} val')
            vd, vi = dsc_iou(vprobs, va['mask'])
            sync(); val_time = time.time() - t_val
            val_dsc, val_iou = float(vd.mean()), float(vi.mean())
            state['epoch'] = ep + 1
            is_best = val_dsc > state['best']
            if is_best:
                state.update(best=val_dsc, best_epoch=ep + 1, bad=0)
            else:
                state['bad'] += 1
            peak = torch.cuda.max_memory_reserved(DEVICE) / 1024 ** 3
            t_ck = time.time()
            if is_best:
                save_checkpoint(_best_path, model, opt, sched, scaler, state, gen, kind='best')
            save_checkpoint(_last_path, model, opt, sched, scaler, state, gen, kind='last')
            # >>> v6
            if WA_ON:                                          # I1: the running average belongs to this last_checkpoint
                torch.save(WA, _wa_path)
            # <<< v6
            ckpt_time = time.time() - t_ck
            rec = dict(epoch=ep + 1, lr=lr_now, train_loss=sums['loss'] / cnt,
                       **{f'train_{k}': v / cnt for k, v in sums.items() if k != 'loss'},
                       val_loss=vloss, val_dsc=val_dsc, val_iou=val_iou, train_time_s=train_time, val_time_s=val_time,
                       checkpoint_time_s=ckpt_time, epoch_time_s=time.time() - t_ep, peak_mem_GB=peak,
                       best_val_dsc=state['best'], best_epoch=state['best_epoch'], is_best=is_best, bad_epochs=state['bad'])
            pd.DataFrame(log_rows).to_csv(_tl_path, mode='a', header=not os.path.isfile(_tl_path), index=False)
            pd.DataFrame([rec]).to_csv(_em_path, mode='a', header=not os.path.isfile(_em_path), index=False)
            print(f"Epoch {ep + 1}/{EPOCHS}\n  Train Loss: {rec['train_loss']:.4f} | Val Loss: {vloss:.4f} | "
                  f"Val DSC: {val_dsc:.4f} | IoU: {val_iou:.4f} | LR: {lr_now:.2e}\n"
                  f"  Time: {rec['epoch_time_s']:.0f} s (train {train_time:.0f} s, val {val_time:.0f} s, checkpoint "
                  f"{ckpt_time:.0f} s) | peak GPU memory {peak:.1f} GB | Best DSC: {state['best']:.4f} @ epoch "
                  f"{state['best_epoch']}", flush=True)
            if is_best:
                print(f"  >>> NEW BEST CHECKPOINT (val DSC {val_dsc:.4f}) saved to best_model.pth", flush=True)
            if (time.time() - NOTEBOOK_START) / 3600 > TIME_BUDGET_HOURS:
                raise TimeBudgetExceeded(f'time budget of {TIME_BUDGET_HOURS} h reached after epoch {ep + 1}')
        if state['epoch'] < EPOCHS:
            print(f"EARLY STOPPING after epoch {state['epoch']}: no improvement for {state['bad']} epochs "
                  f"(patience {PATIENCE}); best epoch {state['best_epoch']}.")
        save_checkpoint(os.path.join(RUN_DIR, 'final_model.pth'), model, opt, sched, scaler, state, gen, kind='final')
        os.remove(_last_path)                       # final_model.pth holds the complete final state
        TRAINING_COMPLETE = True
        TRAIN_STATE = dict(state)
        report(8, 'Training', 'DONE', f"{state['epoch']} epochs, best val DSC {state['best']:.4f} @ {state['best_epoch']}")
    except TimeBudgetExceeded as e:
        TRAIN_STATE = dict(state)
        report(8, 'Training', 'STOPPED', f'{e}; resume with RESUME_FROM = <this run folder>')
        warn(f'Training incomplete: {e}. Resume in a new session with RESUME_FROM pointing to {RUN_ID}.')
    except Exception as e:
        report(8, 'Training', 'FAIL', repr(e)[:200])
        raise
    # >>> v6
    WA_INFO = None
    if TRAINING_COMPLETE and WA_ON:   # I1: the averaged model (BatchNorm recomputed) replaces the best-validation checkpoint
        if WA['n'] == 0:
            raise RuntimeError('weight averaging: no snapshot was averaged (training ended before the averaging window)')
        os.replace(_best_path, os.path.join(RUN_DIR, 'best_val_model.pth'))
        wa_apply(model, WA)
        _bn_idx = torch.arange(n_train)

        def _bn_batches():
            for _k, (_, _b) in enumerate(iterate(tr, _bn_idx, PHYS_BATCH, False)):
                if BN_RECOMPUTE_BATCHES and _k >= BN_RECOMPUTE_BATCHES:
                    break
                with torch.autocast('cuda', enabled=USE_AMP):
                    yield _b['img']
        _nb = bn_recompute(model, _bn_batches())
        model.eval()
        _wp, _ = eval_pass(model, va, PHYS_BATCH, need_loss=False, desc='val (averaged model)')
        _wd, _wi = dsc_iou(_wp, va['mask'])
        WA_INFO = dict(snapshots=int(WA['n']), first_epoch=WA_START_EPOCH + 1, last_epoch=int(state['epoch']), bn_batches=int(_nb),
                       val_dsc_averaged=float(_wd.mean()), val_iou_averaged=float(_wi.mean()),
                       val_dsc_best_single=float(state['best']), best_single_epoch=int(state['best_epoch']))
        save_checkpoint(_best_path, model, opt, sched, scaler, state, gen, kind='best')
        json.dump(WA_INFO, open(os.path.join(RUN_DIR, 'weight_averaging.json'), 'w'), indent=1)
        os.remove(_wa_path)
        print(f"WEIGHT AVERAGING: {WA['n']} snapshots (epochs {WA_START_EPOCH + 1}-{state['epoch']}), BatchNorm recomputed on "
              f"{_nb} training batches; val DSC averaged {WA_INFO['val_dsc_averaged']:.4f} vs best single "
              f"{state['best']:.4f} @ {state['best_epoch']}. best_model.pth = averaged model (best_val_model.pth kept)")
    # <<< v6

# %%
# ======================================================================================================================
# [9] Best checkpoint (reload and re-validate)
# ======================================================================================================================
begin_step(9, 'Best checkpoint')
VAL_METRICS = {}
if MODE != 'train':
    report(9, 'Best checkpoint', 'SKIPPED', f'{MODE} mode')
elif not TRAINING_COMPLETE:
    report(9, 'Best checkpoint', 'SKIPPED', 'training incomplete (time budget)')
else:
    _ck = torch.load(os.path.join(RUN_DIR, 'best_model.pth'), map_location=DEVICE, weights_only=False)
    load_model_state(MODEL, _ck['model_state_dict'])
    _em = pd.read_csv(os.path.join(RUN_DIR, 'epoch_metrics.csv'))
    _row = _em[_em.epoch == _ck['epoch']].iloc[0]
    _vp, _vl = eval_pass(MODEL, get_cache('val'), PHYS_BATCH, need_loss=True, desc='re-validate best checkpoint')
    _vd, _vi = dsc_iou(_vp, get_cache('val')['mask'])
    VAL_METRICS = dict(best_epoch=int(_ck['epoch']), epochs_run=int(TRAIN_STATE['epoch']), max_epochs=EPOCHS,
                       stopped_early=bool(TRAIN_STATE['epoch'] < EPOCHS), patience=PATIENCE, min_epochs=MIN_EPOCHS,
                       n_val=SPLIT_COUNTS['val'], recorded=dict(val_dsc=float(_row.val_dsc), val_iou=float(_row.val_iou),
                                                                val_loss=float(_row.val_loss)),
                       recomputed_from_checkpoint=dict(val_dsc=float(_vd.mean()), val_iou=float(_vi.mean()), val_loss=_vl))
    # >>> v6
    if WA_INFO:                        # I1: best_model.pth is the averaged model; the epoch row belongs to the last single model
        VAL_METRICS['weight_averaging'] = WA_INFO
        VAL_METRICS['recorded'] = dict(VAL_METRICS['recomputed_from_checkpoint'], note='averaged model (I1)')
    # <<< v6
    with open(os.path.join(RUN_DIR, 'validation_metrics.json'), 'w') as f:
        json.dump(VAL_METRICS, f, indent=1)
    _gap = abs(VAL_METRICS['recorded']['val_dsc'] - VAL_METRICS['recomputed_from_checkpoint']['val_dsc'])
    print(f"Best checkpoint: epoch {VAL_METRICS['best_epoch']} | recorded val DSC {VAL_METRICS['recorded']['val_dsc']:.4f} | "
          f"recomputed {VAL_METRICS['recomputed_from_checkpoint']['val_dsc']:.4f}")
    if _gap > 1e-3:
        warn(f'recomputed validation DSC differs from the recorded one by {_gap:.4f} (non-deterministic kernels?)')
    del _ck
    report(9, 'Best checkpoint', 'SAVED', f"best_model.pth, epoch {VAL_METRICS['best_epoch']}")

# %%
# ======================================================================================================================
# [10] Test evaluation (train: best checkpoint on the test split of DATA_PATH; evaluate: every checkpoint on DATA_PATH)
# ======================================================================================================================
begin_step(10, 'Test evaluation' if MODE != 'evaluate' else 'Checkpoint evaluation')
TEST_METRICS, TEST_TIMING, PER_IMAGE = {}, {}, None
EVAL_RESULTS = []          # evaluate mode: one entry per checkpoint


def write_metrics(folder, df, timing, extra, prof=None, data_path=None):
    prof = prof or DS
    df.to_csv(os.path.join(folder, 'tables', 'per_image_metrics.csv'), index=False)
    summ = dict(dataset=prof['name'], data_path=data_path or DATA_PATH, split='test', **extra, metrics=summarise_metrics(df),
                timing=timing)
    if prof['known_test_duplicates']:
        summ['sensitivity_without_known_duplicates'] = dict(excluded_ids=prof['known_test_duplicates'],
                                                            metrics=summarise_metrics(df, prof['known_test_duplicates']))
    with open(os.path.join(folder, 'test_metrics.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    return summ


def print_metrics(summ, label):
    m = summ['metrics']
    print(f"{label}: n = {m['n_images']} | " + ' | '.join(f"{k} {m[k]['mean']:.4f}" for k in METRIC_COLUMNS))
    if 'sensitivity_without_known_duplicates' in summ:
        s = summ['sensitivity_without_known_duplicates']['metrics']
        print(f"   without known duplicate(s) {summ['sensitivity_without_known_duplicates']['excluded_ids']}: "
              f"n = {s['n_images']} | DSC {s['DSC']['mean']:.4f} | IoU {s['IoU']['mean']:.4f}")


if MODE == 'analyze':
    report(10, 'Test evaluation', 'SKIPPED', 'analyze mode')
elif MODE == 'train' and not TRAINING_COMPLETE:
    report(10, 'Test evaluation', 'SKIPPED', 'training incomplete (time budget)')
elif MODE == 'train':
    PER_IMAGE, TEST_TIMING = evaluate_full(MODEL, get_cache('test'),
                                           os.path.join(RUN_DIR, 'predictions') if SAVE_PREDICTIONS else None)
    TEST_METRICS = write_metrics(RUN_DIR, PER_IMAGE, TEST_TIMING, dict(
        mode='train', model_variant=MODEL_VARIANT, model_name=MODEL_NAME, seed=SEED, checkpoint='best_model.pth',
        checkpoint_epoch=VAL_METRICS['best_epoch'], train_dataset=DS['name'], train_run_id=RUN_ID))
    print_metrics(TEST_METRICS, f"TEST {DS['name']} (best checkpoint, epoch {VAL_METRICS['best_epoch']})")
    print(f"Inference: {TEST_TIMING['inference_s']:.1f} s ({TEST_TIMING['inference_ms_per_image']:.1f} ms / image incl. "
          f"transfer, batch 8, AMP) | metrics + saving {TEST_TIMING['metrics_and_saving_s']:.1f} s")
    report(10, 'Test evaluation', 'PASS', f"DSC {TEST_METRICS['metrics']['DSC']['mean']:.4f}, "
           f"IoU {TEST_METRICS['metrics']['IoU']['mean']:.4f}")
else:   # evaluate
    _seen_runs = set()
    _cache = get_cache('test')
    for _i, _cp in enumerate(CHECKPOINT_PATHS, 1):
        if not os.path.isfile(_cp):
            report(10, 'Checkpoint evaluation', 'FAIL', f'not found: {_cp}')
            raise FileNotFoundError(_cp)
        _ck = torch.load(_cp, map_location='cpu', weights_only=False)
        if not str(_ck.get('format', '')).startswith('wavdisnet-v5-checkpoint'):
            report(10, 'Checkpoint evaluation', 'FAIL', f'not a WavDisNet-v5 checkpoint: {_cp}')
            raise ValueError(_cp)
        if _ck['modality'] != DS['modality']:
            report(10, 'Checkpoint evaluation', 'FAIL', f"checkpoint modality {_ck['modality']} != {DS['modality']}")
            raise ValueError(f"{_cp} was trained on {_ck['dataset']} ({_ck['modality']}); DATA_PATH is {DS['name']} "
                             f"({DS['modality']}). Cross-modality evaluation is not part of the protocol.")
        if _ck['run_id'] in _seen_runs:
            report(10, 'Checkpoint evaluation', 'FAIL', f"checkpoint of run {_ck['run_id']} listed twice")
            raise ValueError(_cp)
        _seen_runs.add(_ck['run_id'])
        if _ck['kind'] != 'best':
            warn(f"{_cp} is a '{_ck['kind']}' checkpoint; the protocol evaluates the best-validation checkpoint")
        print(f"\n[{_i}/{len(CHECKPOINT_PATHS)}] {_ck['run_id']}: {_ck['model_variant']} seed {_ck['seed']} trained on "
              f"{_ck['dataset']}, epoch {_ck['epoch']} (best val DSC {_ck['best_val_dsc']:.4f})")
        _m = build_model(_ck['model_name']).to(DEVICE)
        load_model_state(_m, _ck['model_state_dict'])
        _sub = os.path.join(RUN_DIR, _ck['run_id'])
        for _d in ('tables', 'predictions', 'figures'):
            os.makedirs(os.path.join(_sub, _d), exist_ok=True)
        _df, _tm = evaluate_full(_m, _cache, os.path.join(_sub, 'predictions') if SAVE_PREDICTIONS else None)
        _summ = write_metrics(_sub, _df, _tm, dict(
            mode='evaluate', model_variant=_ck['model_variant'], model_name=_ck['model_name'], seed=_ck['seed'],
            checkpoint=_cp, checkpoint_kind=_ck['kind'], checkpoint_epoch=_ck['epoch'], train_dataset=_ck['dataset'],
            train_run_id=_ck['run_id']))
        print_metrics(_summ, f"TEST {DS['name']}")
        EVAL_RESULTS.append(dict(dir=_sub, ck_path=_cp, run_id=_ck['run_id'], model_variant=_ck['model_variant'],
                                 model_name=_ck['model_name'], seed=_ck['seed'], train_dataset=_ck['dataset'],
                                 epoch=_ck['epoch'], summary=_summ, per_image=_df))
        del _m, _ck
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    report(10, 'Checkpoint evaluation', 'PASS', f"{len(EVAL_RESULTS)} checkpoint(s) on {DS['name']}")

# %%
# ======================================================================================================================
# [10b] Unseen evaluation (train mode): the best checkpoint on every unseen test set of the SOURCE modality
# ======================================================================================================================
# BUSI -> STU, DSB2018 -> MoNuSeg2018, Kvasir -> CVC-300 / CVC-ColonDB / ETIS, ISIC2018 -> PH2, COVID19 -> COVID19_2;
# CVC-ClinicDB: none (seen-domain dataset only). The datasets were validated in step [4], before training.
begin_step('10b', 'Unseen evaluation')
UNSEEN_RESULTS = []
if MODE != 'train' or not TRAINING_COMPLETE or not AUTO_UNSEEN_EVAL:
    report('10b', 'Unseen evaluation', 'SKIPPED', 'train mode with completed training and AUTO_UNSEEN_EVAL only')
elif not UNSEEN_TARGETS:
    report('10b', 'Unseen evaluation', 'SKIPPED', f"no unseen evaluation for {DS['name']} in the protocol")
else:
    for _t in UNSEEN_TARGETS:
        _tag = f"unseen:{_t['name']}"
        _c = get_cache('test', records=_t['records'], tag=_tag)
        _sub = os.path.join(RUN_DIR, 'unseen', _t['name'])
        for _d in ('tables', 'predictions', 'figures'):
            os.makedirs(os.path.join(_sub, _d), exist_ok=True)
        _df, _tm = evaluate_full(MODEL, _c, os.path.join(_sub, 'predictions') if SAVE_PREDICTIONS else None, desc=_t['name'])
        _summ = write_metrics(_sub, _df, _tm, dict(
            mode='evaluate', automatic=True, model_variant=MODEL_VARIANT, model_name=MODEL_NAME, seed=SEED,
            checkpoint=os.path.join(RUN_DIR, 'best_model.pth'), checkpoint_kind='best', checkpoint_epoch=VAL_METRICS['best_epoch'],
            train_dataset=DS['name'], train_run_id=RUN_ID), prof=_t['profile'], data_path=_t['path'])
        print_metrics(_summ, f"UNSEEN {_t['name']}")
        UNSEEN_RESULTS.append(dict(name=_t['name'], dir=_sub, profile=_t['profile'], path=_t['path'], cache_tag=_tag,
                                   records=_t['records'], summary=_summ, per_image=_df))
    _macro = np.mean([r['summary']['metrics']['DSC']['mean'] for r in UNSEEN_RESULTS])
    report('10b', 'Unseen evaluation', 'PASS', f"{len(UNSEEN_RESULTS)} unseen set(s), mean DSC {_macro:.4f}")
# >>> v6

# [10c] v6 mechanism diagnostics (descriptive, never used for decisions on their own): BandGate gains and agreement of the
# predictions on x and on T(x), on the seen test split and every unseen set. Evaluate mode: for every checkpoint (this
# gives the same diagnostics for the v5 MADGNet / WBU checkpoints).
begin_step('10c', 'v6 mechanism diagnostics')
V6_MECH = []


def _v6_mechanism(model, folder, cache, label):
    inv = perturbation_invariance(model, cache, label)
    inv.to_csv(os.path.join(folder, 'tables', 'v6_invariance.csv'), index=False)
    gs = gate_statistics(model, cache, label)
    if gs is not None:
        gs.to_csv(os.path.join(folder, 'tables', 'v6_gate_statistics.csv'), index=False)
    rs = routing_statistics(model, cache, label)          # F1 adaptive DCT only (None otherwise)
    if rs is not None:
        rs.to_csv(os.path.join(folder, 'tables', 'v6_routing_statistics.csv'), index=False)
    V6_MECH.append(dict(label=label, invariance=inv, gates=gs, routing=rs))


if MODE == 'train' and TRAINING_COMPLETE:
    _v6_mechanism(MODEL, RUN_DIR, get_cache('test'), DS['name'])
    for _r in UNSEEN_RESULTS:
        _v6_mechanism(MODEL, _r['dir'], get_cache('test', records=_r['records'], tag=_r['cache_tag']), _r['name'])
    report('10c', 'v6 mechanism diagnostics', 'PASS', f'{len(V6_MECH)} set(s)')
elif MODE == 'evaluate':
    for _r in EVAL_RESULTS:
        _m = build_model(_r['model_name']).to(DEVICE)
        load_model_state(_m, torch.load(_r['ck_path'], map_location='cpu', weights_only=False)['model_state_dict'])
        _v6_mechanism(_m, _r['dir'], get_cache('test'), f"{DS['name']} ({_r['model_variant']} s{_r['seed']})")
        del _m
    report('10c', 'v6 mechanism diagnostics', 'PASS', f'{len(V6_MECH)} checkpoint(s)')
else:
    report('10c', 'v6 mechanism diagnostics', 'SKIPPED', 'completed train run or evaluate mode only')


def v6_mechanism_lines(mech):
    L = []
    for e in mech:
        i = e['invariance'].iloc[0]
        L.append(f"  {e['label']:28s} agreement DSC(f(x), f(T(x))) {i.agreement_dsc:.4f} | DSC clean {i.dsc_clean:.4f} -> "
                 f"perturbed {i.dsc_perturbed:.4f} (drop {i.dsc_drop:+.4f})")
        if e['gates'] is not None:
            for r in e['gates'].groupby('position').agg(alpha_mean=('alpha_mean', 'mean'), dev=('abs_dev_from_1', 'mean'),
                                                        lo=('alpha_min', 'min'), hi=('alpha_max', 'max')).itertuples():
                L.append(f"      gate {r.Index:24s} mean alpha {r.alpha_mean:.3f} | mean |alpha - 1| {r.dev:.3f} | range [{r.lo:.2f}, {r.hi:.2f}]")
        rs, r0 = e.get('routing'), mech[0].get('routing')
        if rs is not None:
            js = [js_divergence(json.loads(a), json.loads(b)) for a, b in zip(rs.mean_w, r0.mean_w)] if r0 is not None else []
            b0 = json.loads(rs.dominant_counts.iloc[0])
            L.append(f"      routing (T = {ADCT_INFER_T}, mean over {len(rs)} blocks): max weight {rs.max_weight.mean():.1%} | entropy "
                     f"{rs.entropy.mean():.3f} nats | inter-sample SD {rs.intersample_std.mean():.4f} | dominant bands "
                     f"{rs.unique_dominant.mean():.1f} | JS(mean band use vs {mech[0]['label']}) "
                     f"{np.mean(js) if js else float('nan'):.4f} | block 0 "
                     f"dominant: " + ', '.join(f'#{k:02d} {c}' for k, c in sorted(enumerate(b0), key=lambda t: -t[1]) if c)[:120])
    return L
# <<< v6

# %% [markdown]
# ## Inference-only analyses of this run: robustness, wavelet band statistics, efficiency, figures, timing
#
# Cross-run analyses (paired tests, macro endpoint, band-shift effect sizes) are computed in `MODE = 'analyze'` from the
# files written here.

# %%
# ======================================================================================================================
# [11] Robustness (best checkpoint on the SEEN test split under synthetic acquisition shifts)
# ======================================================================================================================
# train mode: the trained model. evaluate mode: every checkpoint, only when DATA_PATH is a SEEN dataset (re-scoring).
# Noise raises detail-band energy, blur lowers it, contrast/gamma change low-frequency statistics -> each corruption maps
# to the band(s) WBU perturbs. Severities are fixed a priori (not tuned).
# Definition version 2 (2026-10-04): Gaussian noise follows the colour space of each image (one noise field shared by the
# three channels of a grey image, independent per channel for a colour image) and the noise stream continues across
# batches. Version 1 drew noise independently per channel for every image (turning grey ultrasound / CT images into
# colour-noise images never seen in training) and re-seeded it for every batch; it is kept as the DIAGNOSTIC condition
# 'gaussian_noise_per_channel' so that the change is documented, and is excluded from the robustness results.
begin_step(11, 'Robustness')
ROBUSTNESS_DEFINITION_VERSION = 2


def _gauss_kernel(sigma):
    k = int(2 * math.ceil(3 * sigma) + 1)
    x = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return g


def corrupt(kind, sev):
    """Transform of a batch x in [0, 1] (B, 3, H, W). Noise is reproducible: seeded once per condition."""
    state = {}

    def f(x):
        if kind in ('gaussian_noise', 'gaussian_noise_per_channel'):
            if 'gen' not in state:
                state['gen'] = torch.Generator(device=x.device)
                state['gen'].manual_seed(int(round(sev * 1000)))
            n = torch.randn(x.shape, generator=state['gen'], device=x.device) * sev
            if kind == 'gaussian_noise':      # grey image (3 identical channels) -> grey noise
                grey = ((x[:, 0] == x[:, 1]) & (x[:, 1] == x[:, 2])).flatten(1).all(1)
                n = torch.where(grey[:, None, None, None], n[:, :1].expand_as(n), n)
            return (x + n).clamp(0, 1)
        if kind == 'gaussian_blur':
            g = _gauss_kernel(sev).to(x)
            k = g.numel()
            x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='reflect'), g.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
            return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode='reflect'), g.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)
        if kind == 'contrast':
            m = x.mean(dim=(1, 2, 3), keepdim=True)
            return ((x - m) * sev + m).clamp(0, 1)
        if kind == 'gamma':
            return x.clamp_min(1e-6) ** sev
        raise KeyError(kind)
    return f


CORRUPTIONS = OrderedDict([('gaussian_noise', [0.03, 0.06, 0.10]), ('gaussian_blur', [0.8, 1.6, 2.4]),
                           ('contrast', [0.7, 0.5, 0.3]), ('gamma', [0.6, 1.6, 2.2]),
                           ('gaussian_noise_per_channel', [0.03, 0.06, 0.10])])   # version-1 noise: DIAGNOSTIC only
DIAGNOSTIC_CORRUPTIONS = {'gaussian_noise_per_channel'}


def robustness_eval(model, cache, variant, seed):
    """DSC / IoU of one model under every corruption x severity, plus collapse indicators: share of images with an empty
    prediction and mean predicted foreground fraction."""
    rows = []
    cases = [('clean', 0, 0.0)] + [(k, i, s) for k, sevs in CORRUPTIONS.items() for i, s in enumerate(sevs, 1)]
    for kind, si, sev in tqdm(cases, desc='robustness', mininterval=TQDM_MININTERVAL):
        p, _ = eval_pass(model, cache, 8, need_loss=False, desc=f'{kind} {si}', show=False,
                         transform=None if kind == 'clean' else corrupt(kind, sev))
        d, i = dsc_iou(p, cache['mask'])
        fg = (p >= 0.5).flatten(1).float().mean(1)
        rows.append(dict(dataset=DS['name'], model_variant=variant, seed=seed, corruption=kind, severity=si, parameter=sev,
                         diagnostic=kind in DIAGNOSTIC_CORRUPTIONS, DSC=float(d.mean()), IoU=float(i.mean()),
                         empty_prediction_share=float((fg == 0).float().mean()), mean_pred_fg=float(fg.mean()),
                         definition_version=ROBUSTNESS_DEFINITION_VERSION))
    return pd.DataFrame(rows)


def robustness_flags(df):
    """Suspicious behaviour of NON-diagnostic conditions: DSC below half of clean, > 50 % empty predictions, or mean
    predicted foreground > 80 % (near all-foreground output)."""
    clean = float(df[df.corruption == 'clean'].DSC.iloc[0])
    bad = df[(df.corruption != 'clean') & ~df.diagnostic & ((df.DSC < 0.5 * clean) | (df.empty_prediction_share > 0.5)
                                                            | (df.mean_pred_fg > 0.8))]
    return [f"{r.corruption} severity {r.severity}: DSC {r.DSC:.4f} (clean {clean:.4f}), empty predictions "
            f"{r.empty_prediction_share:.0%}, mean predicted foreground {r.mean_pred_fg:.0%}" for r in bad.itertuples()]


ROBUST = None
if (not RUN_ROBUSTNESS or MODE == 'analyze' or (MODE == 'train' and not TRAINING_COMPLETE)
        or (MODE == 'evaluate' and DS['kind'] != 'seen')):
    report(11, 'Robustness', 'SKIPPED', 'seen test split only: completed train run, or evaluate mode on a seen dataset')
else:
    _t0 = time.time()
    _tc = get_cache('test')
    _grey = ((_tc['img'][:, 0] == _tc['img'][:, 1]) & (_tc['img'][:, 1] == _tc['img'][:, 2])).flatten(1).all(1)
    print(f"{int(_grey.sum())} of {len(_grey)} test images are grey (3 identical channels): grey noise for these, "
          f"per-channel noise for colour images")
    _items = ([(MODEL, RUN_DIR, MODEL_VARIANT, SEED, None)] if MODE == 'train' else
              [(None, _r['dir'], _r['model_variant'], _r['seed'], _r) for _r in EVAL_RESULTS])
    _nflags = 0
    for _m, _dir, _var, _seed, _r in _items:
        if _m is None:
            _m = build_model(_r['model_name']).to(DEVICE)
            load_model_state(_m, torch.load(_r['ck_path'], map_location='cpu', weights_only=False)['model_state_dict'])
        _df = robustness_eval(_m, _tc, _var, _seed)
        _df.to_csv(os.path.join(_dir, 'tables', 'robustness.csv'), index=False)
        print(f'\n{_var} seed {_seed} - DSC (rows: corruption, columns: severity; '
              f'gaussian_noise_per_channel = version-1 definition, diagnostic only)')
        print(_df.pivot_table(index='corruption', columns='severity', values='DSC').round(4).to_string())
        print('empty-prediction share / mean predicted foreground at the strongest severity:')
        print(_df[_df.severity == 3][['corruption', 'empty_prediction_share', 'mean_pred_fg']].round(3).to_string(index=False))
        for _flag in robustness_flags(_df):
            _nflags += 1
            warn(f'SUSPICIOUS robustness ({_var} seed {_seed}): {_flag}')
        if MODE == 'train':
            ROBUST = _df
        else:
            del _m
    SESSION_TIMING['robustness_s'] = time.time() - _t0
    report(11, 'Robustness', 'PASS', f"{len(_items)} model(s), {1 + sum(map(len, CORRUPTIONS.values()))} conditions, "
           f"{_nflags} suspicious, {SESSION_TIMING['robustness_s']:.0f} s")

# %%
# ======================================================================================================================
# [12] Wavelet band statistics (input of the band-shift diagnostic computed in analyze mode)
# ======================================================================================================================
# Image level (model-free, grey image, Haar level 1) and feature level (per channel after the stem and stages 1-3 of the
# trained model, eval mode = no perturbation) for at most 300 test images of DATA_PATH.
begin_step(12, 'Band statistics')
BAND_MAX_IMAGES = 300


def _band_stats(x):
    ll, lh, hl, hh, _ = dwt_padded(x)
    st = {'LL_mean': ll.mean(dim=(2, 3)), 'LL_std': ll.std(dim=(2, 3), unbiased=False)}
    for n, d in (('LH', lh), ('HL', hl), ('HH', hh)):
        st[f'{n}_rms'] = d.pow(2).mean(dim=(2, 3)).sqrt()
    return st


@torch.no_grad()
def band_statistics(model, cache, path):
    n = min(len(cache['ids']), BAND_MAX_IMAGES)
    arrays = {f'image__{k}': v[:, 0].numpy().astype(np.float32)
              for k, v in _band_stats(cache['img'][:n].float().div(255).mean(1, keepdim=True)).items()}
    names, captured, acc = PERT_LAYERS[model.host], {}, defaultdict(list)
    hooks = [model.net.get_submodule(nm).register_forward_hook(lambda m, i, o, nm=nm: captured.__setitem__(nm, o.float()))
             for nm in names]
    model.eval()
    try:
        for _, b in iterate(cache, torch.arange(n), 8, False):
            model(b['img'])
            for nm in names:
                for k, v in _band_stats(captured[nm]).items():
                    acc[f"feature__{nm.replace('.', '-')}__{k}"].append(v.cpu().numpy().astype(np.float32))
    finally:
        for h in hooks:
            h.remove()
    arrays.update({k: np.concatenate(v) for k, v in acc.items()})
    np.savez_compressed(path, ids=np.array(cache['ids'][:n]), **arrays)
    return n


if MODE == 'analyze' or not RUN_BAND_STATS or (MODE == 'train' and not TRAINING_COMPLETE):
    report(12, 'Band statistics', 'SKIPPED', 'not requested / not applicable')
else:
    _t0 = time.time()
    if MODE == 'train':
        _n = band_statistics(MODEL, get_cache('test'), os.path.join(RUN_DIR, 'tables', 'band_stats.npz'))
        for _r in UNSEEN_RESULTS:      # same model on the unseen sets of the source modality
            band_statistics(MODEL, get_cache('test', records=_r['records'], tag=_r['cache_tag']),
                            os.path.join(_r['dir'], 'tables', 'band_stats.npz'))
    else:
        for _r in EVAL_RESULTS:
            _m = build_model(_r['model_name']).to(DEVICE)
            load_model_state(_m, torch.load(_r['ck_path'], map_location='cpu', weights_only=False)['model_state_dict'])
            _n = band_statistics(_m, get_cache('test'), os.path.join(_r['dir'], 'tables', 'band_stats.npz'))
            del _m
    SESSION_TIMING['band_stats_s'] = time.time() - _t0
    report(12, 'Band statistics', 'PASS', f'{_n} images per model, {SESSION_TIMING["band_stats_s"]:.0f} s')

# %%
# ======================================================================================================================
# [13] Efficiency (train: parameters, measured FLOPs, latency, peak inference memory of the trained model)
# ======================================================================================================================
begin_step(13, 'Efficiency')
from torch.utils.flop_counter import FlopCounterMode

EFFICIENCY = {}
if MODE != 'train' or not TRAINING_COMPLETE or not RUN_EFFICIENCY:
    report(13, 'Efficiency', 'SKIPPED', 'train mode with completed training and RUN_EFFICIENCY only')
else:
    MODEL.eval()
    EFFICIENCY = dict(model_variant=MODEL_VARIANT, model_name=MODEL_NAME, gpu=ENV_INFO['gpu'], input_size=IMAGE_SIZE,
                      **count_params(MODEL), note='WBU/DSU/MixStyle are training-only: identical inference cost to their host')
    # >>> v6
    if MODEL_ZOO[MODEL_NAME].get('gate'):
        EFFICIENCY['gate_params_M'] = sum(p.numel() for p in MODEL.gates.parameters()) / 1e6
        EFFICIENCY['note'] = (f"BandGate is active at inference ({EFFICIENCY['gate_params_M']:.3f} M parameters, included above); "
                              'its Haar DWT/IDWT element-wise operations are not counted by FlopCounterMode: latency is the cost measure')
    elif MODEL_ZOO[MODEL_NAME].get('cons'):
        EFFICIENCY['note'] = 'consistency learning is training-only: identical inference cost to MADGNet (training cost: see [C] time)'
    elif MODEL_ZOO[MODEL_NAME].get('aug'):
        EFFICIENCY['note'] = 'ERM+ augmentation is training-only: identical inference cost to its host (WBU is training-only too)'
    elif MODEL_ZOO[MODEL_NAME].get('randconv'):
        EFFICIENCY['note'] = 'RandConv augmentation is training-only: identical inference cost to MADGNet'
    # <<< v6
    _x = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
    with torch.no_grad(), FlopCounterMode(display=False) as _fc:
        MODEL(_x)
    EFFICIENCY['GFLOPs_inference'] = _fc.get_total_flops() / 1e9
    torch.cuda.reset_peak_memory_stats(DEVICE)
    with torch.no_grad(), torch.autocast('cuda', enabled=USE_AMP):
        for _ in range(20):
            MODEL(_x)
        sync(); _ts = []
        for _ in range(100):
            _t = time.perf_counter(); MODEL(_x); sync(); _ts.append((time.perf_counter() - _t) * 1000)
    EFFICIENCY.update(latency_ms_median=float(np.median(_ts)), latency_ms_p90=float(np.percentile(_ts, 90)),
                      peak_infer_mem_MB=torch.cuda.max_memory_allocated(DEVICE) / 1024 ** 2,
                      latency_protocol='batch 1, AMP, 20 warm-up + 100 timed runs')
    with open(os.path.join(RUN_DIR, 'tables', 'efficiency.json'), 'w') as f:
        json.dump(EFFICIENCY, f, indent=1)
    print(f"Params {EFFICIENCY['params_M']:.2f} M | {EFFICIENCY['GFLOPs_inference']:.1f} GFLOPs at {IMAGE_SIZE} px | "
          f"latency {EFFICIENCY['latency_ms_median']:.1f} ms (p90 {EFFICIENCY['latency_ms_p90']:.1f}) on {ENV_INFO['gpu']}")
    report(13, 'Efficiency', 'PASS', f"{EFFICIENCY['latency_ms_median']:.1f} ms / image")

# %%
# ======================================================================================================================
# [14] Figures of this run (real outputs only)
# ======================================================================================================================
begin_step(14, 'Figures')
import matplotlib
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})


def _savefig(fig, folder, name):
    fig.savefig(os.path.join(folder, 'figures', name + '.png')); fig.savefig(os.path.join(folder, 'figures', name + '.pdf'))
    plt.close(fig)


def _overlay(ax, img, gt, prob, title):
    ax.imshow(img)
    if gt is not None and gt.any():
        ax.contour(gt, levels=[0.5], colors='lime', linewidths=0.8)
    if prob is not None:
        pb = prob >= 0.5      # translucent fill makes empty / all-foreground predictions visible (they have no contour)
        ax.imshow(np.ma.masked_where(~pb, pb.astype(float)), cmap=matplotlib.colors.ListedColormap(['red']), alpha=0.30, vmin=0, vmax=1)
        if pb.any() and not pb.all():
            ax.contour(pb, levels=[0.5], colors='red', linewidths=0.8)
    ax.set_title(title, fontsize=7); ax.axis('off')


def qualitative_figure(folder, per_image, label, cache=None):
    """Rows chosen by rule: 2 best, 2 median, 2 worst test images by DSC (no hand-picking)."""
    pdir = os.path.join(folder, 'predictions')
    D = per_image.sort_values('DSC').reset_index(drop=True)
    m = len(D) // 2
    pick = [('worst', i) for i in (0, 1)] + [('median', i) for i in (m - 1, m)] + [('best', i) for i in (len(D) - 2, len(D) - 1)]
    tc = cache if cache is not None else get_cache('test'); pos = {k: i for i, k in enumerate(tc['ids'])}
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4))
    for ax, (why, i) in zip(axes.T.ravel(), pick):
        iid = D.id[i]; k = pos[iid]
        pr = np.array(Image.open(os.path.join(pdir, f'{iid}.png'))) / 255.0
        _overlay(ax, tc['img'][k].permute(1, 2, 0).numpy(), tc['mask'][k, 0].numpy(), pr, f'{why}: {iid[:22]}\nDSC {D.DSC[i]:.3f}')
    fig.suptitle(f'{label} — green: ground truth, red: prediction', fontsize=9)
    _savefig(fig, folder, 'qualitative_best_median_worst')


def distribution_figure(folder, per_image, label):
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.hist(per_image.DSC, bins=30, color='steelblue')
    ax.set_xlabel('per-image DSC'); ax.set_ylabel('images'); ax.set_title(label, fontsize=8)
    _savefig(fig, folder, 'test_dsc_distribution')


if MODE == 'analyze' or (MODE == 'train' and not TRAINING_COMPLETE):
    report(14, 'Figures', 'SKIPPED', 'not applicable')
else:
    if MODE == 'train':
        _em = pd.read_csv(os.path.join(RUN_DIR, 'epoch_metrics.csv'))
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot(_em.epoch, _em.train_loss, label='train'); ax[0].plot(_em.epoch, _em.val_loss, label='validation')
        ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].legend(fontsize=7)
        ax[1].plot(_em.epoch, _em.val_dsc, label='val DSC'); ax[1].plot(_em.epoch, _em.val_iou, label='val IoU')
        ax[1].axvline(VAL_METRICS['best_epoch'], color='k', ls='--', lw=0.8, label=f"best epoch {VAL_METRICS['best_epoch']}")
        ax[1].set_xlabel('epoch'); ax[1].legend(fontsize=7)
        fig.suptitle(f'{DS["name"]} | {MODEL_VARIANT} | seed {SEED}', fontsize=9)
        _savefig(fig, RUN_DIR, 'learning_curves')
        distribution_figure(RUN_DIR, PER_IMAGE, f'{DS["name"]} test | {MODEL_VARIANT} | seed {SEED}')
        if SAVE_PREDICTIONS:
            qualitative_figure(RUN_DIR, PER_IMAGE, f'{DS["name"]} test | {MODEL_VARIANT} | seed {SEED}')
        if ROBUST is not None:
            _kinds = [c for c in CORRUPTIONS if c not in DIAGNOSTIC_CORRUPTIONS]
            fig, ax = plt.subplots(1, len(_kinds), figsize=(3 * len(_kinds), 2.8), squeeze=False)
            clean = float(ROBUST[ROBUST.corruption == 'clean'].DSC.iloc[0])
            for j, kind in enumerate(_kinds):
                s = ROBUST[ROBUST.corruption == kind].sort_values('severity')
                ax[0, j].plot([0] + list(s.severity), [clean] + list(s.DSC), marker='o')
                ax[0, j].set_title(kind); ax[0, j].set_xlabel('severity'); ax[0, j].set_ylabel('DSC')
            _savefig(fig, RUN_DIR, 'robustness')
        for _r in UNSEEN_RESULTS:
            _lab = f"{_r['name']} (unseen) | {MODEL_VARIANT} | seed {SEED} | trained on {DS['name']}"
            distribution_figure(_r['dir'], _r['per_image'], _lab)
            if SAVE_PREDICTIONS:
                qualitative_figure(_r['dir'], _r['per_image'], _lab, get_cache('test', records=_r['records'], tag=_r['cache_tag']))
        _figs = sorted(os.listdir(os.path.join(RUN_DIR, 'figures'))) + [f'+ unseen: {len(UNSEEN_RESULTS)} set(s)']
    else:
        for _r in EVAL_RESULTS:
            _lab = f"{DS['name']} | {_r['model_variant']} seed {_r['seed']} (trained on {_r['train_dataset']})"
            distribution_figure(_r['dir'], _r['per_image'], _lab)
            if SAVE_PREDICTIONS:
                qualitative_figure(_r['dir'], _r['per_image'], _lab)
        _figs = [f"{len(EVAL_RESULTS)} x {len(os.listdir(os.path.join(EVAL_RESULTS[0]['dir'], 'figures')))} files"]
    report(14, 'Figures', 'PASS', ', '.join(_figs)[:120])
for _k in [k for k in CACHE if str(k[0]).startswith('unseen:')]:     # free the unseen caches
    del CACHE[_k]

# %%
# ======================================================================================================================
# [15] Timing
# ======================================================================================================================
begin_step(15, 'Timing')
TIMING = {}
if MODE == 'analyze':
    report(15, 'Timing', 'SKIPPED', 'analyze mode')
else:
    TIMING = dict(notebook_wall_time_s=time.time() - NOTEBOOK_START, data_load_s=DATA_STATS.get('load_time_s'),
                  **{k: v for k, v in SESSION_TIMING.items() if k not in ('memory_check', 'data_load_s')})
    if MODE == 'train' and os.path.isfile(os.path.join(RUN_DIR, 'epoch_metrics.csv')):
        _em = pd.read_csv(os.path.join(RUN_DIR, 'epoch_metrics.csv'))
        TIMING.update(
            epochs_run=int(len(_em)), max_epochs=EPOCHS, training_complete=TRAINING_COMPLETE,
            total_train_time_s=float(_em.train_time_s.sum()), total_validation_time_s=float(_em.val_time_s.sum()),
            total_checkpoint_time_s=float(_em.checkpoint_time_s.sum()), total_epoch_time_s=float(_em.epoch_time_s.sum()),
            mean_train_time_per_epoch_s=float(_em.train_time_s.mean()), mean_validation_time_per_epoch_s=float(_em.val_time_s.mean()),
            mean_epoch_time_s=float(_em.epoch_time_s.mean()),
            projected_full_run_h_upper_bound=float(_em.epoch_time_s.mean() * EPOCHS / 3600),
            projection_note='mean wall time of a COMPLETE epoch (training + validation + checkpoint saving) x max epochs; '
                            'upper bound because early stopping can end the run earlier',
            per_epoch=_em[['epoch', 'train_time_s', 'val_time_s', 'checkpoint_time_s', 'epoch_time_s']].to_dict('records'))
        if TEST_TIMING:
            TIMING['test'] = TEST_TIMING
    if MODE == 'evaluate':
        TIMING['per_checkpoint'] = {r['run_id']: r['summary']['timing'] for r in EVAL_RESULTS}
    with open(os.path.join(RUN_DIR, 'timing.json'), 'w') as f:
        json.dump(TIMING, f, indent=1)
    if 'total_epoch_time_s' in TIMING:
        print(f"Training {TIMING['total_train_time_s'] / 3600:.2f} h + validation {TIMING['total_validation_time_s'] / 3600:.2f} h "
              f"+ checkpoints {TIMING['total_checkpoint_time_s'] / 60:.1f} min = {TIMING['total_epoch_time_s'] / 3600:.2f} h over "
              f"{TIMING['epochs_run']} epochs (mean {TIMING['mean_epoch_time_s']:.0f} s / epoch; full {EPOCHS}-epoch run "
              f"<= {TIMING['projected_full_run_h_upper_bound']:.2f} h)")
    report(15, 'Timing', 'PASS', f"notebook {TIMING['notebook_wall_time_s'] / 60:.1f} min")

# %% [markdown]
# ## [16] Statistical analysis across finished runs (`MODE = 'analyze'`)
#
# Reads the `run_summary.json` files under `ANALYSIS_RESULTS_DIRS` (train runs = seen test sets; evaluate runs = unseen
# test sets). No dataset is read. The statistical framework is the existing v5 one:
# * dataset-level score of a run = mean over test images; tables report mean (std) over seeds;
# * paired tests on per-image scores averaged over the seeds both models share (per **patient** for the COVID19 test
#   split); two-sided Wilcoxon, Holm across the test sets of one comparison and metric, matched-pairs rank-biserial
#   correlation, bootstrap 95 % CI; the seed-level one-tailed t-test (as MADGNet) is flagged as low-powered;
# * PRIMARY ENDPOINT: macro average over the unseen test sets of the mean paired per-image difference, stratified
#   bootstrap CI — **one score per dataset**; images of different datasets are never pooled.
#
# Sensitivity analyses decided in Phase 1 (`FINAL_DATASET_DECISIONS.md`): macro endpoint without CVC-300 (its 60 images
# are identical to CVC-ColonDB images); Kvasir test without the known duplicate image.

# %%
begin_step(16, 'Statistical analysis')
from scipy import stats as sps

UNSEEN_ORDER = ['CVC-300', 'CVC-ColonDB', 'ETIS', 'PH2', 'COVID19_2', 'STU', 'MoNuSeg2018']
SEEN_ORDER = ['Kvasir', 'CVC-ClinicDB', 'ISIC2018', 'COVID19', 'BUSI', 'DSB2018']
COMPARISONS = [('wbu', 'madgnet', 'PRIMARY: proposed WBU vs reference MADGNet'),
               ('unet_r34_wbu', 'unet_r34', 'generality: WBU on the U-Net host'),
               ('wbu', 'dsu', 'mechanism: band-decoupled vs tied gains (DSU)'),
               ('wbu', 'wbu_ll', 'mechanism: adding detail-band perturbation to LL-only'),
               ('wbu', 'wbu_hf', 'mechanism: adding LL perturbation to detail-only'),
               ('wbu', 'mixstyle', 'SOTA feature augmentation: MixStyle'),
               ('v4_original', 'v4_noCFDM', 'evidence on CFDM (thesis v4 component)'),
               ('v4_noCFDM', 'unet_r34', 'evidence on AFFD wavelet skips (thesis v4 component)'),
               ('wbu', 'v4_original', 'proposed vs original thesis model')]
REPORTED_MADGNET_DSC_IOU = {  # MADGNet CVPR 2024, Table 1 (seen) and Table 2 (unseen): (DSC, mIoU) in %
    'ISIC2018': (90.2, 83.7), 'COVID19': (83.7, 76.8), 'BUSI': (81.3, 73.4), 'DSB2018': (92.0, 85.5),
    'CVC-ClinicDB': (93.9, 89.5), 'Kvasir': (90.7, 85.3), 'PH2': (91.3, 84.6), 'COVID19_2': (72.2, 62.6),
    'STU': (88.4, 79.9), 'MoNuSeg2018': (46.7, 32.0), 'CVC-300': (87.4, 79.9), 'CVC-ColonDB': (77.5, 69.7),
    'ETIS': (77.0, 69.7)}
ANALYSIS_LIMITATIONS = [
    'Partitions differ from MADGNet\'s released splits: comparisons with the paper\'s printed numbers are indicative only.',
    'Polyp datasets are trained separately (one dataset per run); MADGNet trained Kvasir + CVC-ClinicDB jointly.',
    'COVID19_2 has no patient ids: its per-image tests treat CT slices as independent (pseudo-replication).',
    'CVC-300 is a subset of CVC-ColonDB (60/60 images identical): the 7 unseen sets are not independent; see the '
    'macro endpoint without CVC-300.',
    'BUSI split is near-duplicate-group-disjoint, not patient-disjoint; 5 clear + 1 probable cross-split same-lesion '
    'pairs remain.',
    'Kvasir test contains one re-encoded copy of a training image (sensitivity table without it).',
    'Holm correction runs over all test sets (seen and unseen) of a comparison and metric, as in the existing framework.',
    'Bootstrap CIs resample images only; variation between training seeds is not part of the CI.',
    'COVID19 trained 100 epochs (MADGNet: 200).',
    'S-measure = official MADGNet code, whose object term indexes with an int64 0/1 array (not a boolean mask): values are '
    'comparable with MADGNet\'s code, not with the textbook S-measure.',
    'Robustness definition version 2 since 2026-10-04 (grey noise for grey images); version-1 tables are excluded.',
    'Development domains (BUSI->STU, DSB2018->MoNuSeg2018, Kvasir->CVC-300/CVC-ColonDB/ETIS) are used for development '
    'decisions; ISIC2018->PH2 and COVID19->COVID19_2 are held out until the architecture is frozen (amendment 2026-10-05).']


def _has(v):
    """True for a non-empty path string (JSON null becomes NaN in a DataFrame, which must count as missing)."""
    return isinstance(v, str) and bool(v)


def collect_runs(dirs):
    rows = []
    for d in dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f'ANALYSIS_RESULTS_DIRS entry not found: {d}')
        for f in sorted(glob.glob(os.path.join(d, '**', 'run_summary.json'), recursive=True)):
            r = json.load(open(f))
            r['_dir'] = os.path.dirname(f)
            rows.append(r)
    R = pd.DataFrame(rows)
    if not len(R):
        raise FileNotFoundError(f'no run_summary.json under {dirs}')
    global REEVAL_RUNS
    _reeval = (R['mode'] == 'evaluate') & (R.dataset == R.train_dataset)
    REEVAL_RUNS = R[_reeval].reset_index(drop=True)
    if _reeval.any():       # seen-test re-evaluations (e.g. robustness re-scoring): metrics come from the train run
        print(f'{int(_reeval.sum())} seen-dataset re-evaluation(s) excluded from metric tables (their robustness is used)')
        R = R[~_reeval]
    dup = R[R.duplicated(['dataset', 'model_variant', 'seed', 'train_dataset'], keep=False)]
    if len(dup):
        raise ValueError('the same (dataset, model variant, seed, training dataset) appears more than once:\n'
                         + dup[['dataset', 'model_variant', 'seed', 'train_dataset', '_dir']].to_string())
    polyp = R[R.dataset.isin(UNSEEN_OF_MODALITY['colonoscopy'])]
    if polyp.train_dataset.nunique() > 1 and COLONOSCOPY_ENDPOINT_TRAIN_DATASET is None:
        raise ValueError('unseen polyp results come from models trained on more than one polyp dataset '
                         f'{sorted(polyp.train_dataset.unique())}: set COLONOSCOPY_ENDPOINT_TRAIN_DATASET (pre-declared)')
    if COLONOSCOPY_ENDPOINT_TRAIN_DATASET is not None:
        R = R[~(R.dataset.isin(UNSEEN_OF_MODALITY['colonoscopy']) & (R.train_dataset != COLONOSCOPY_ENDPOINT_TRAIN_DATASET))]
    return R.reset_index(drop=True)


_PI_CACHE = {}


def per_image(dataset, variant, exclude_ids=()):
    """Per-image test metrics of every seed of (dataset, variant), with a `seed` column."""
    key = (dataset, variant)
    if key not in _PI_CACHE:
        S = RUNS[(RUNS.dataset == dataset) & (RUNS.model_variant == variant)]
        _PI_CACHE[key] = (pd.concat([pd.read_csv(os.path.join(r['_dir'], r['per_image_csv']), dtype={'id': str, 'case': str,
                                                                                                    'group': str}).assign(seed=int(r['seed']))
                                     for _, r in S.iterrows()], ignore_index=True) if len(S) else None)
    P = _PI_CACHE[key]
    return None if P is None else P[~P.id.isin(set(exclude_ids))]


def rank_biserial(diff):
    d = diff[diff != 0]
    if len(d) == 0:
        return 0.0
    ranks = sps.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def bootstrap_ci(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, (n, len(diff)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[i]))
        adj[i] = running
    return adj


def compare_pair(A, B, metric):
    seeds = sorted(set(A.seed) & set(B.seed))
    if not seeds:
        return None
    A, B = A[A.seed.isin(seeds)], B[B.seed.isin(seeds)]
    # CT slices of one patient are not independent: pair per patient when patient ids exist (COVID19 test split)
    unit = 'patient' if (A['case'].notna().all() and A['case'].nunique() > 1) else 'image'
    key = 'case' if unit == 'patient' else 'id'
    a_m = A.groupby(key)[metric].mean(); b_m = B.groupby(key)[metric].mean()
    common = a_m.index.intersection(b_m.index)
    if len(common) == 0:
        return None
    diff = (a_m[common] - b_m[common]).values
    if metric in ('MAE', 'HD95'):
        diff = -diff                      # positive = model a better
    diff = diff[~np.isnan(diff)]
    p = sps.wilcoxon(diff).pvalue if len(diff) >= 6 and np.any(diff != 0) else np.nan
    seed_a = A.groupby('seed')[metric].mean(); seed_b = B.groupby('seed')[metric].mean()
    p_seed = sps.ttest_rel(seed_a[seeds], seed_b[seeds], alternative='greater').pvalue if len(seeds) >= 2 else np.nan
    lo, hi = bootstrap_ci(diff) if len(diff) > 1 else (np.nan, np.nan)
    return dict(unit=unit, n_units=len(diff), n_seeds=len(seeds), mean_a=float(a_m[common].mean()),
                mean_b=float(b_m[common].mean()), mean_diff=float(np.mean(diff)), ci95_low=lo, ci95_high=hi, wilcoxon_p=p,
                rank_biserial=rank_biserial(diff), wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                seed_ttest_one_tailed_p=p_seed)


def compare_models(a, b, metric='DSC'):
    rows = []
    for ds in [d for d in SEEN_ORDER + UNSEEN_ORDER if d in set(RUNS.dataset)]:
        A, B = per_image(ds, a), per_image(ds, b)
        if A is None or B is None:
            continue
        r = compare_pair(A, B, metric)
        if r:
            rows.append(dict(model_a=a, model_b=b, dataset=ds, split='unseen' if ds in UNSEEN_ORDER else 'seen', metric=metric, **r))
    df = pd.DataFrame(rows)
    if len(df):
        ok = df.wilcoxon_p.notna()
        df.loc[ok, 'wilcoxon_p_holm'] = holm(df.loc[ok, 'wilcoxon_p'].values)
    return df


def macro_endpoint(a, b, split='unseen', metric='DSC', n=5000, seed=0, exclude_datasets=()):
    """Macro-average over test sets of the mean paired per-image difference (a - b), stratified bootstrap 95 % CI
    (images resampled within each test set). One score per dataset: images of different datasets are never pooled."""
    diffs = []
    for ds in [d for d in (UNSEEN_ORDER if split == 'unseen' else SEEN_ORDER) if d not in exclude_datasets]:
        A, B = per_image(ds, a), per_image(ds, b)
        if A is None or B is None:
            continue
        seeds = sorted(set(A.seed) & set(B.seed))
        d = (A[A.seed.isin(seeds)].groupby('id')[metric].mean() - B[B.seed.isin(seeds)].groupby('id')[metric].mean()).dropna().values
        if len(d):
            diffs.append((ds, d))
    if not diffs:
        return None
    rng = np.random.default_rng(seed)
    boot = np.mean([[rng.choice(d, len(d)).mean() for _, d in diffs] for _ in range(n)], axis=1)
    return dict(model_a=a, model_b=b, split=split, metric=metric, excluded=list(exclude_datasets), n_test_sets=len(diffs),
                sets=[k for k, _ in diffs], macro_mean_diff=float(np.mean([d.mean() for _, d in diffs])),
                ci95_low=float(np.percentile(boot, 2.5)), ci95_high=float(np.percentile(boot, 97.5)),
                sets_positive=int(sum(d.mean() > 0 for _, d in diffs)))


def _cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / max(len(a) + len(b) - 2, 1))
    return float((b.mean() - a.mean()) / s) if s > 0 else float('nan')


DEV_UNSEEN = ['STU', 'MoNuSeg2018', 'CVC-300', 'CVC-ColonDB', 'ETIS']        # development domains (amendment 2026-10-05)
HELDOUT_UNSEEN = ['PH2', 'COVID19_2']                                       # held out until the architecture is frozen
PRIMARY_SOURCES = ['BUSI', 'DSB2018', 'Kvasir', 'ISIC2018', 'COVID19']
KNOWN_VARIANTS = set(MODEL_VARIANTS)


def _num(v, d=2, w=7):
    return 'n/a'.rjust(w) if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:{w}.{d}f}'


def ds_score(ds, variant, seed, metric='DSC', train_dataset=None):
    """Dataset-level mean (x100 for DSC/IoU) of one run, or None."""
    R = RAW[(RAW.dataset == ds) & (RAW.model_variant == variant) & (RAW.seed == seed)]
    if train_dataset is not None:
        R = R[R.train_dataset == train_dataset]
    if not len(R):
        return None
    return float(R[metric].iloc[0]) * (1 if metric in ('HD95', 'MAE') else 100)


def paired_deltas(a, b, sets, seeds):
    rows = []
    for ds in sets:
        for s in seeds:
            va, vb = ds_score(ds, a, s), ds_score(ds, b, s)
            rows.append(dict(dataset=ds, seed=s, a=va, b=vb, delta=None if va is None or vb is None else va - vb))
    D = pd.DataFrame(rows)
    D['delta'] = pd.to_numeric(D['delta'])
    return D


def dev_gate_inputs(a, b, seeds):
    """Per-set mean (over seeds) of the paired dataset-level DSC difference a - b on the 5 development unseen sets."""
    D = paired_deltas(a, b, DEV_UNSEEN, seeds)
    missing = [f'{r.dataset}/s{r.seed}' for r in D.itertuples() if np.isnan(r.delta)]
    if missing:
        return dict(complete=False, missing=missing, table=D)
    per = D.groupby('dataset').delta.mean().reindex(DEV_UNSEEN)
    return dict(complete=True, per_set=per, macro=float(per.mean()), n_pos=int((per > 0).sum()), n_neg=int((per < 0).sum()),
                worst=float(per.min()), table=D)


def _per_set_line(g):
    return ', '.join(f'{k} {v:+.2f}' for k, v in g['per_set'].items())


def compute_gates():
    """Pre-declared decision gates (reply of 2026-10-04, approved 2026-10-05). Rule outcomes only - no interpretation."""
    out = []
    V = set(RUNS.model_variant)
    # G0: reproduced MADGNet within 3 DSC points of the paper on each development unseen set (polyp sets: warning only)
    rows, status = [], 'INCOMPLETE'
    for ds in DEV_UNSEEN:
        for s in sorted(RAW[(RAW.model_variant == 'madgnet') & (RAW.dataset == ds)].seed.unique()):
            v = ds_score(ds, 'madgnet', s)
            gap = REPORTED_MADGNET_DSC_IOU[ds][0] - v
            res = 'PASS' if gap <= 3 else ('WARN' if ds in ('CVC-300', 'CVC-ColonDB', 'ETIS') else 'FAIL')
            rows.append(f'{ds} s{s}: {v:.2f} vs paper {REPORTED_MADGNET_DSC_IOU[ds][0]:.1f} (gap {gap:+.2f}) {res}')
    done = {ds for ds in DEV_UNSEEN if len(RAW[(RAW.model_variant == 'madgnet') & (RAW.dataset == ds)])}
    if rows:
        status = 'FAIL' if any(r.endswith('FAIL') for r in rows) else ('WARN' if any(r.endswith('WARN') for r in rows) else 'PASS')
        if len(done) < len(DEV_UNSEEN):
            status += f' (partial: {len(done)}/5 sets)'
    out.append(dict(gate='G0', rule='MADGNet within 3 DSC of the paper on each dev unseen set (polyp sets: WARN only, '
                                    'Kvasir-only training)', result=status, details=rows))
    # G1a: early abort after WBU seed 42
    g = dev_gate_inputs('wbu', 'madgnet', [42]) if {'wbu', 'madgnet'} <= V else None
    if g is None or not g['complete']:
        out.append(dict(gate='G1a', rule='WBU vs MADGNet, seed 42, 5 dev sets: ABORT if macro delta <= -2.0 or >= 4 sets worse',
                        result='INCOMPLETE', details=[f"missing: {g['missing'] if g else 'wbu and/or madgnet runs'}"]))
    else:
        res = 'ABORT' if (g['macro'] <= -2.0 or g['n_neg'] >= 4) else 'CONTINUE'
        out.append(dict(gate='G1a', rule='WBU vs MADGNet, seed 42, 5 dev sets: ABORT if macro delta <= -2.0 or >= 4 sets worse',
                        result=res, details=[f"macro delta {g['macro']:+.2f}, worse {g['n_neg']}/5, better {g['n_pos']}/5",
                                             _per_set_line(g)]))
    # G1: two seeds
    g = dev_gate_inputs('wbu', 'madgnet', [42, 1234]) if {'wbu', 'madgnet'} <= V else None
    rule = ('WBU vs MADGNet, seeds 42+1234, 5 dev sets: PROMISING if macro delta >= +1.0 and >= 3 sets positive and worst '
            '>= -2.0; MARGINAL if macro > 0 otherwise; NEGATIVE if macro <= 0')
    if g is None or not g['complete']:
        out.append(dict(gate='G1', rule=rule, result='INCOMPLETE', details=[f"missing: {g['missing'] if g else 'runs'}"]))
    else:
        res = ('PROMISING' if (g['macro'] >= 1.0 and g['n_pos'] >= 3 and g['worst'] >= -2.0) else
               'MARGINAL' if g['macro'] > 0 else 'NEGATIVE')
        sd = [np.std([ds_score(ds, 'madgnet', s) for s in (42, 1234)]) for ds in DEV_UNSEEN]
        out.append(dict(gate='G1', rule=rule, result=res, details=[
            f"macro delta {g['macro']:+.2f}, positive {g['n_pos']}/5, worst {g['worst']:+.2f}", _per_set_line(g),
            'MADGNet seed-to-seed SD per set (2 seeds): ' + ', '.join(f'{ds} {v:.2f}' for ds, v in zip(DEV_UNSEEN, sd))]))
    # G2: band decoupling vs DSU
    g = dev_gate_inputs('wbu', 'dsu', [42, 1234]) if {'wbu', 'dsu'} <= V else None
    rule = 'WBU vs DSU, seeds 42+1234, 5 dev sets: SUPPORTED if macro delta >= +0.5 and >= 3 sets positive'
    if g is None or not g['complete']:
        out.append(dict(gate='G2 (H2)', rule=rule, result='INCOMPLETE', details=[f"missing: {g['missing'] if g else 'dsu runs'}"]))
    else:
        out.append(dict(gate='G2 (H2)', rule=rule, result='SUPPORTED' if (g['macro'] >= 0.5 and g['n_pos'] >= 3) else 'NOT SUPPORTED',
                        details=[f"macro delta {g['macro']:+.2f}, positive {g['n_pos']}/5", _per_set_line(g)]))
    # G3: simpler variants (delta = simpler - WBU)
    for v in ('wbu_ll', 'wbu_hf'):
        g = dev_gate_inputs(v, 'wbu', [42]) if {v, 'wbu'} <= V else None
        rule = f'{v} vs WBU, seed 42, 5 dev sets: SIMPLER PREFERRED if macro delta >= -0.3 and sets worse <= sets better'
        if g is None or not g['complete']:
            out.append(dict(gate=f'G3 {v}', rule=rule, result='INCOMPLETE', details=[f"missing: {g['missing'] if g else 'runs'}"]))
        else:
            out.append(dict(gate=f'G3 {v}', rule=rule, result='SIMPLER PREFERRED' if (g['macro'] >= -0.3 and g['n_neg'] <= g['n_pos'])
                            else 'FULL WBU PREFERRED', details=[f"macro delta {g['macro']:+.2f}", _per_set_line(g)]))
    # H5 (descriptive): MixStyle
    g = dev_gate_inputs('wbu', 'mixstyle', [42]) if {'wbu', 'mixstyle'} <= V else None
    out.append(dict(gate='H5 (descr.)', rule='WBU vs MixStyle, seed 42, 5 dev sets (descriptive only)',
                    result='INCOMPLETE' if g is None or not g['complete'] else 'REPORTED',
                    details=[] if g is None or not g['complete'] else [f"macro delta {g['macro']:+.2f}", _per_set_line(g)]))
    # G4: new candidates (variants not in the original plan) vs WBU
    for v in sorted(V - KNOWN_VARIANTS):
        g = dev_gate_inputs(v, 'wbu', [42])
        rule = f'{v} vs WBU, seed 42: KEEP if macro >= +0.5, >= 3 sets positive, worst >= -1.5 (cost <= +50 % checked separately)'
        if not g['complete']:
            out.append(dict(gate=f'G4 {v}', rule=rule, result='INCOMPLETE', details=[f"missing: {g['missing']}"]))
        else:
            out.append(dict(gate=f'G4 {v}', rule=rule, result='KEEP' if (g['macro'] >= 0.5 and g['n_pos'] >= 3 and g['worst'] >= -1.5)
                            else 'REJECT', details=[f"macro delta {g['macro']:+.2f}, positive {g['n_pos']}/5, worst {g['worst']:+.2f}",
                                                    _per_set_line(g)]))
    # H1 confirmatory (all 7 unseen sets, 3 seeds) and H1-seen
    seeds3 = (42, 1234, 2024)
    have = all(ds_score(ds, v, s) is not None for ds in UNSEEN_ORDER for v in ('wbu', 'madgnet') for s in seeds3)
    rule = ('H1: WBU vs MADGNet, 7 unseen sets x 3 seeds: SUPPORTED if macro delta > 0 with bootstrap CI excluding 0, '
            '>= 5/7 sets positive, Holm-adjusted (over the 7 unseen sets) Wilcoxon p < 0.05 on >= 3 sets')
    if not have:
        n_have = sum(ds_score(ds, v, s) is not None for ds in UNSEEN_ORDER for v in ('wbu', 'madgnet') for s in seeds3)
        out.append(dict(gate='H1 (confirm.)', rule=rule, result='INCOMPLETE', details=[f'{n_have}/42 dataset-level results present']))
    else:
        e = macro_endpoint('wbu', 'madgnet', 'unseen')
        ps = [compare_pair(per_image(ds, 'wbu'), per_image(ds, 'madgnet'), 'DSC') for ds in UNSEEN_ORDER]
        pv = np.array([r['wilcoxon_p'] if r else np.nan for r in ps], float)
        md = np.array([r['mean_diff'] if r else np.nan for r in ps], float)          # positive = WBU better
        ok = ~np.isnan(pv)
        adj = np.full(len(pv), np.nan); adj[ok] = holm(pv[ok])
        # clarification 2026-10-12 (before H1 was computed): only significant IMPROVEMENTS count towards H1
        n_sig = int(((adj < 0.05) & (md > 0)).sum())
        n_worse = int(((adj < 0.05) & (md < 0)).sum())
        sup = e['macro_mean_diff'] > 0 and e['ci95_low'] > 0 and e['sets_positive'] >= 5 and n_sig >= 3
        # sensitivity (amendment 2026-10-12): same endpoint without MoNuSeg2018, whose DSC sits near the
        # predict-every-pixel level (27.62); reported next to the primary rule, never instead of it
        e6 = macro_endpoint('wbu', 'madgnet', 'unseen', exclude_datasets=('MoNuSeg2018',))
        n_sig6 = int(((adj < 0.05) & (md > 0) & (np.array(UNSEEN_ORDER) != 'MoNuSeg2018')).sum())
        out.append(dict(gate='H1 (confirm.)', rule=rule, result='SUPPORTED' if sup else 'NOT SUPPORTED', details=[
            f"macro delta {100 * e['macro_mean_diff']:+.2f} (95% CI {100 * e['ci95_low']:+.2f} to {100 * e['ci95_high']:+.2f}), "
            f"positive {e['sets_positive']}/7, Holm-significant improvements {n_sig}/7 (significant degradations {n_worse}/7)",
            'Holm p (delta): ' + ', '.join(f'{ds} {q:.3g} ({100 * d:+.2f})' for ds, q, d in zip(UNSEEN_ORDER, adj, md)),
            f"sensitivity without MoNuSeg2018: macro delta {100 * e6['macro_mean_diff']:+.2f} (95% CI {100 * e6['ci95_low']:+.2f} "
            f"to {100 * e6['ci95_high']:+.2f}), positive {e6['sets_positive']}/6, Holm-significant improvements {n_sig6}/6 "
            f"(Holm over the 7 sets)"]))
    have = all(ds_score(ds, v, s) is not None for ds in PRIMARY_SOURCES for v in ('wbu', 'madgnet') for s in seeds3)
    rule = 'H1-seen: macro seen-test delta (5 sources x 3 seeds) >= -0.5 DSC points (non-inferiority)'
    if not have:
        out.append(dict(gate='H1-seen', rule=rule, result='INCOMPLETE', details=[]))
    else:
        e = macro_endpoint('wbu', 'madgnet', 'seen', exclude_datasets=('CVC-ClinicDB',))
        out.append(dict(gate='H1-seen', rule=rule, result='PASS' if 100 * e['macro_mean_diff'] >= -0.5 else 'FAIL',
                        details=[f"macro delta {100 * e['macro_mean_diff']:+.2f} (95% CI {100 * e['ci95_low']:+.2f} to "
                                 f"{100 * e['ci95_high']:+.2f})"]))
    return out


# >>> v6
# ---------------------------------------------------------------------------------------------------------------------
# v6 PILOT ANALYSIS - rules pre-declared in Thesis/WavDisNet_Pilot_Plan.md (v6 amendment 2026-10-16) BEFORE any v6 run.
# Endpoint M (DSC points, paired by seed) = 1/2 [d STU + 1/2 (d CVC-ColonDB + d ETIS)]; CVC-300 is secondary (its 60
# images are CVC-ColonDB images 149-208). References: the v5 MADGNet and WBU runs (identical protocol and code paths).
# ---------------------------------------------------------------------------------------------------------------------
PILOT_TARGETS = OrderedDict([('BUSI', ['STU']), ('Kvasir', ['CVC-ColonDB', 'ETIS'])])
PILOT_SECONDARY = {'Kvasir': ['CVC-300']}
PILOT_ARMS = OrderedDict([('gate', 'A1'), ('cons', 'A2'), ('wbu_gate', 'A3'), ('dsu_gate', 'A4'), ('gate_cons', 'A5')])
PILOT_SIMPLICITY = {'cons': 0, 'gate': 1, 'wbu_gate': 2, 'dsu_gate': 2, 'gate_cons': 3}   # zero inference cost first
SCREEN_SEEDS, CONFIRM_SEEDS = (42, 1234), (42, 1234, 2024)
VALIDATION_TARGETS = OrderedDict([('COVID19', ['COVID19_2']), ('ISIC2018', ['PH2'])])
PILOT_RULES = [
    'PROMISING (screen, seeds 42+1234, vs MADGNet): mean M >= +1.0, M > 0 in each seed, mean dUS >= -1.0, mean dPolyp >= -1.0',
    'PASS (screen): PROMISING and mean M >= +1.5 vs MADGNet and mean M >= +0.5 vs WBU; seen BUSI and Kvasir >= -1.0 vs '
    'MADGNet; cost: latency <= 1.15 x, parameters <= 1.05 x, training time per epoch <= 2.5 x MADGNet, memory check PASS',
    'A3 wbu_gate only if A1 PROMISING; A4 dsu_gate only if A3 PROMISING and M(A3 - A1) >= +0.5; A5 gate_cons only if A1 and A2 '
    'PROMISING; at most 5 v6 arms; STOP (R1) if neither A1 nor A2 is PROMISING',
    'SELECT one PASS arm: highest mean M vs MADGNet; a simpler arm (zero inference cost first, then fewer components) within 0.5 wins',
    'CONFIRM (seed 2024 added): 3-seed mean M >= +1.5 vs MADGNet, M > 0 in 3/3 seeds, mean M >= +0.5 vs WBU, seen >= -0.5 vs '
    'MADGNet; must also hold without seed pairs whose best epoch precedes the early-stopping floor (BUSI 30, Kvasir 15)',
    'VALIDATION (COVID19 -> COVID19_2, ISIC2018 -> PH2, 3 seeds, never used for selection): transfer OK if seed-mean delta vs '
    'MADGNet >= 0 and vs WBU >= -0.5; "+3 target met" on a set if 3-seed mean delta vs MADGNet >= +3.0 with all seeds positive']


V5_REFERENCE = {   # (source, variant, seed) -> v5 run: transcribed from the v5 session reports (2026-10-05 .. 10-15); DSC / IoU in %
                   # (None = not reported). Used only when the v5 run folders are not attached (HISTORY_DIRS); if they are,
                   # the real runs are used and compared with this table (check of the transcription).
    ('BUSI', 'madgnet', 42): dict(run='BUSI__madgnet__seed42__20261005-194056Z', best=58, epoch_s=47, latency=104.7, sets={'BUSI': (72.72, 63.03), 'STU': (86.87, 77.58)}),
    ('BUSI', 'madgnet', 1234): dict(run='BUSI__madgnet__seed1234__20261006-095652Z', best=43, epoch_s=45, latency=105.5, sets={'BUSI': (72.46, 62.14), 'STU': (86.37, 76.76)}),
    ('BUSI', 'madgnet', 2024): dict(run='BUSI__madgnet__seed2024__20261010-055921Z', best=25, epoch_s=48, latency=104.8, sets={'BUSI': (72.14, 61.31), 'STU': (78.92, 67.16)}),
    ('BUSI', 'wbu', 42): dict(run='BUSI__wbu__seed42__20261006-061749Z', best=68, epoch_s=48, latency=104.5, sets={'BUSI': (74.9, 65.64), 'STU': (86.98, 77.82)}),
    ('BUSI', 'wbu', 1234): dict(run='BUSI__wbu__seed1234__20261007-041215Z', best=42, epoch_s=47, latency=107.3, sets={'BUSI': (73.33, 63.06), 'STU': (88.14, 79.59)}),
    ('BUSI', 'wbu', 2024): dict(run='BUSI__wbu__seed2024__20261010-063918Z', best=73, epoch_s=50, latency=107.0, sets={'BUSI': (74.33, 65.32), 'STU': (86.04, 76.39)}),
    ('Kvasir', 'madgnet', 42): dict(run='Kvasir__madgnet__seed42__20261005-223635Z', best=25, epoch_s=103, latency=105.5, sets={'Kvasir': (91.07, 85.79), 'CVC-300': (83.52, 74.42), 'CVC-ColonDB': (72.94, 64.03), 'ETIS': (68.98, 59.8)}),
    ('Kvasir', 'madgnet', 1234): dict(run='Kvasir__madgnet__seed1234__20261006-104825Z', best=23, epoch_s=99, latency=106.7, sets={'Kvasir': (89.81, 83.97), 'CVC-300': (81.5, 71.46), 'CVC-ColonDB': (72.92, 63.73), 'ETIS': (72.32, 62.34)}),
    ('Kvasir', 'madgnet', 2024): dict(run='Kvasir__madgnet__seed2024__20261010-080027Z', best=28, epoch_s=104, latency=104.8, sets={'Kvasir': (90.08, 84.34), 'CVC-300': (85.31, 76.62), 'CVC-ColonDB': (72.1, 63.73), 'ETIS': (69.01, 60.46)}),
    ('Kvasir', 'wbu', 42): dict(run='Kvasir__wbu__seed42__20261006-073226Z', best=21, epoch_s=106, latency=106.1, sets={'Kvasir': (91.64, 86.25), 'CVC-300': (84.87, 76.22), 'CVC-ColonDB': (74.36, 65.4), 'ETIS': (74.26, 65.13)}),
    ('Kvasir', 'wbu', 1234): dict(run='Kvasir__wbu__seed1234__20261007-050600Z', best=24, epoch_s=104, latency=108.5, sets={'Kvasir': (90.87, 85.24), 'CVC-300': (85.4, 76.9), 'CVC-ColonDB': (72.73, 64.13), 'ETIS': (68.56, 59.14)}),
    ('Kvasir', 'wbu', 2024): dict(run='Kvasir__wbu__seed2024__20261010-091051Z', best=12, epoch_s=110, latency=107.0, sets={'Kvasir': (88.15, 81.22), 'CVC-300': (77.71, 67.88), 'CVC-ColonDB': (67.74, 58.3), 'ETIS': (69.85, 59.03)}),
    ('COVID19', 'madgnet', 42): dict(run='COVID19__madgnet__seed42__20261012-111215Z', best=None, epoch_s=None, latency=None, sets={'COVID19': (82.5, None), 'COVID19_2': (53.92, None)}),
    ('COVID19', 'madgnet', 1234): dict(run='COVID19__madgnet__seed1234__20261012-234439Z', best=46, epoch_s=115, latency=113.0, sets={'COVID19': (81.59, 69.66), 'COVID19_2': (53.88, 42.4)}),
    ('COVID19', 'madgnet', 2024): dict(run='COVID19__madgnet__seed2024__20261013-063716Z', best=49, epoch_s=116, latency=108.2, sets={'COVID19': (81.51, 69.52), 'COVID19_2': (48.63, 37.42)}),
    ('COVID19', 'wbu', 42): dict(run='COVID19__wbu__seed42__20261012-111215Z', best=None, epoch_s=None, latency=None, sets={'COVID19': (82.32, None), 'COVID19_2': (59.36, None)}),
    ('COVID19', 'wbu', 1234): dict(run='COVID19__wbu__seed1234__20261012-230921Z', best=66, epoch_s=122, latency=112.0, sets={'COVID19': (82.79, 71.4), 'COVID19_2': (46.09, 35.31)}),
    ('COVID19', 'wbu', 2024): dict(run='COVID19__wbu__seed2024__20261013-091144Z', best=41, epoch_s=122, latency=108.1, sets={'COVID19': (81.72, 69.87), 'COVID19_2': (56.98, 44.85)}),
    ('ISIC2018', 'madgnet', 42): dict(run='ISIC2018__madgnet__seed42__20261012-192855Z', best=30, epoch_s=247, latency=118.8, sets={'ISIC2018': (89.62, 82.79), 'PH2': (90.11, 82.49)}),
    ('ISIC2018', 'madgnet', 1234): dict(run='ISIC2018__madgnet__seed1234__20261013-032530Z', best=61, epoch_s=247, latency=106.9, sets={'ISIC2018': (90.24, 83.64), 'PH2': (90.8, 83.79)}),
    ('ISIC2018', 'madgnet', 2024): dict(run='ISIC2018__madgnet__seed2024__20261015-080751Z', best=36, epoch_s=250, latency=107.5, sets={'ISIC2018': (90.24, 83.53), 'PH2': (90.99, 84.01)}),
    ('ISIC2018', 'wbu', 42): dict(run='ISIC2018__wbu__seed42__20261012-192855Z', best=36, epoch_s=259, latency=111.4, sets={'ISIC2018': (90.07, 83.44), 'PH2': (90.3, 82.86)}),
    ('ISIC2018', 'wbu', 1234): dict(run='ISIC2018__wbu__seed1234__20261013-032530Z', best=21, epoch_s=260, latency=110.8, sets={'ISIC2018': (90.61, 84.13), 'PH2': (90.87, 83.98)}),
    ('ISIC2018', 'wbu', 2024): dict(run='ISIC2018__wbu__seed2024__20261015-080751Z', best=30, epoch_s=257, latency=108.9, sets={'ISIC2018': (90.67, 84.32), 'PH2': (90.52, 83.95)}),
}
V6B_REFERENCE = {   # (source, variant, seed) -> v6-B run, transcribed for the same reason (amendment 2026-10-20: the B1 history
                    # notebook was lost). B1 'aug': DSC from the v6-B session reports as recorded in Thesis/memory.txt
                    # (2026-10-17 .. 10-19); run IDs, IoU, latency and most best epochs were not recorded (None). B3 'aug_nohf':
                    # session report of 2026-10-20 (run IDs, DSC / IoU %). Attached run folders always take precedence.
    ('BUSI', 'aug', 42): dict(run='BUSI__aug__seed42__20261017-075144Z', best=73, epoch_s=None, latency=None, sets={'BUSI': (76.24, 67.15), 'STU': (86.69, 77.24)}),
    ('BUSI', 'aug', 1234): dict(run='BUSI__aug__seed1234__20261017-080844Z', best=64, epoch_s=None, latency=None, sets={'BUSI': (75.93, 67.31), 'STU': (87.78, 79.02)}),
    ('BUSI', 'aug', 2024): dict(run=None, best=73, epoch_s=None, latency=None, sets={'BUSI': (75.13, None), 'STU': (87.05, None)}),
    # Kvasir 'aug' s42 / s1234: run folders recovered 2026-10-22 (values verified, max diff 0.005); 'CVC-ClinicDB-dev' = the
    # original best checkpoints evaluated 2026-10-22 (local CPU, evaluate mode with EVAL_ALL_SPLITS, 612 images)
    ('Kvasir', 'aug', 42): dict(run='Kvasir__aug__seed42__20261017-054843Z', best=20, epoch_s=None, latency=None, sets={'Kvasir': (90.06, 83.89), 'CVC-300': (83.81, 73.62), 'CVC-ColonDB': (74.88, 65.51), 'ETIS': (72.85, 63.54), 'CVC-ClinicDB-dev': (82.45, 74.06)}),
    ('Kvasir', 'aug', 1234): dict(run='Kvasir__aug__seed1234__20261017-054909Z', best=27, epoch_s=None, latency=None, sets={'Kvasir': (91.42, 86.20), 'CVC-300': (82.56, 73.34), 'CVC-ColonDB': (74.89, 65.65), 'ETIS': (74.94, 65.17), 'CVC-ClinicDB-dev': (84.67, 76.84)}),
    ('Kvasir', 'aug', 2024): dict(run=None, best=27, epoch_s=None, latency=None, sets={'Kvasir': (90.65, None), 'CVC-300': (83.74, None), 'CVC-ColonDB': (74.02, None), 'ETIS': (73.11, None)}),
    ('COVID19', 'aug', 42): dict(run=None, best=None, epoch_s=None, latency=None, sets={'COVID19': (80.76, None), 'COVID19_2': (60.72, None)}),
    ('COVID19', 'aug', 1234): dict(run=None, best=None, epoch_s=None, latency=None, sets={'COVID19': (80.40, None), 'COVID19_2': (63.25, None)}),
    ('COVID19', 'aug', 2024): dict(run=None, best=46, epoch_s=None, latency=None, sets={'COVID19': (79.49, None), 'COVID19_2': (60.88, None)}),
    ('ISIC2018', 'aug', 42): dict(run=None, best=None, epoch_s=None, latency=None, sets={'ISIC2018': (90.35, None), 'PH2': (90.65, None)}),
    ('ISIC2018', 'aug', 1234): dict(run=None, best=15, epoch_s=None, latency=None, sets={'ISIC2018': (90.36, None), 'PH2': (89.22, None)}),
    ('ISIC2018', 'aug', 2024): dict(run=None, best=40, epoch_s=None, latency=None, sets={'ISIC2018': (90.82, None), 'PH2': (91.17, None)}),
    ('BUSI', 'aug_nohf', 42): dict(run='BUSI__aug_nohf__seed42__20261019-214859Z', best=52, epoch_s=None, latency=106.8, sets={'BUSI': (74.88, 66.17), 'STU': (87.26, 78.21)}),
    ('BUSI', 'aug_nohf', 1234): dict(run='BUSI__aug_nohf__seed1234__20261019-223230Z', best=67, epoch_s=None, latency=105.0, sets={'BUSI': (75.45, 66.83), 'STU': (86.19, 76.83)}),
    ('Kvasir', 'aug_nohf', 42): dict(run='Kvasir__aug_nohf__seed42__20261019-204900Z', best=21, epoch_s=None, latency=107.5, sets={'Kvasir': (92.17, 86.33), 'CVC-300': (84.16, 74.72), 'CVC-ColonDB': (71.04, 62.19), 'ETIS': (68.82, 59.62)}),
    ('Kvasir', 'aug_nohf', 1234): dict(run='Kvasir__aug_nohf__seed1234__20261019-211459Z', best=32, epoch_s=None, latency=106.0, sets={'Kvasir': (90.67, 85.17), 'CVC-300': (81.54, 71.87), 'CVC-ColonDB': (72.23, 62.93), 'ETIS': (69.40, 59.79)}),
    ('COVID19', 'aug_nohf', 42): dict(run='COVID19__aug_nohf__seed42__20261019-182859Z', best=46, epoch_s=None, latency=107.4, sets={'COVID19': (80.12, 67.69), 'COVID19_2': (57.29, 45.58)}),
    ('COVID19', 'aug_nohf', 1234): dict(run='COVID19__aug_nohf__seed1234__20261019-182859Z', best=61, epoch_s=None, latency=106.9, sets={'COVID19': (80.56, 68.20), 'COVID19_2': (63.06, 50.60)}),
    # C1 'randconv' seeds 42 / 1234: session report of 2026-10-20 (pipeline 7b2ea7ab), added after that session
    ('BUSI', 'randconv', 42): dict(run='BUSI__randconv__seed42__20261020-045631Z', best=44, epoch_s=None, latency=107.0, sets={'BUSI': (74.12, 64.66), 'STU': (86.42, 76.91)}),
    ('BUSI', 'randconv', 1234): dict(run='BUSI__randconv__seed1234__20261020-044634Z', best=83, epoch_s=None, latency=107.8, sets={'BUSI': (75.12, 65.80), 'STU': (86.75, 77.63)}),
    ('Kvasir', 'randconv', 42): dict(run='Kvasir__randconv__seed42__20261020-035101Z', best=25, epoch_s=None, latency=106.0, sets={'Kvasir': (90.64, 85.24), 'CVC-300': (84.87, 76.28), 'CVC-ColonDB': (72.46, 63.43), 'ETIS': (73.47, 63.93)}),
    ('Kvasir', 'randconv', 1234): dict(run='Kvasir__randconv__seed1234__20261020-033935Z', best=25, epoch_s=None, latency=106.2, sets={'Kvasir': (89.81, 84.02), 'CVC-300': (85.80, 77.35), 'CVC-ColonDB': (72.69, 64.13), 'ETIS': (73.98, 64.69)}),
    ('COVID19', 'randconv', 42): dict(run='COVID19__randconv__seed42__20261020-013705Z', best=44, epoch_s=None, latency=107.1, sets={'COVID19': (81.67, 69.83), 'COVID19_2': (60.95, 48.37)}),
    ('COVID19', 'randconv', 1234): dict(run='COVID19__randconv__seed1234__20261020-013705Z', best=36, epoch_s=None, latency=107.8, sets={'COVID19': (81.08, 68.98), 'COVID19_2': (61.51, 48.43)}),
    # C1 'randconv' seed 2024 and C2 'aug_fourier' seeds 42 / 1234: session reports of 2026-10-20 (pipelines 7b2ea7ab / b031d397)
    ('BUSI', 'randconv', 2024): dict(run='BUSI__randconv__seed2024__20261020-084221Z', best=37, epoch_s=None, latency=106.2, sets={'BUSI': (73.68, 63.91), 'STU': (80.67, 69.78)}),
    ('Kvasir', 'randconv', 2024): dict(run='Kvasir__randconv__seed2024__20261020-072749Z', best=31, epoch_s=None, latency=107.8, sets={'Kvasir': (90.69, 84.87), 'CVC-300': (83.96, 75.24), 'CVC-ColonDB': (74.94, 66.05), 'ETIS': (73.84, 64.13)}),
    ('COVID19', 'randconv', 2024): dict(run='COVID19__randconv__seed2024__20261020-072754Z', best=32, epoch_s=None, latency=107.9, sets={'COVID19': (80.87, 68.62), 'COVID19_2': (56.90, 44.91)}),
    ('BUSI', 'aug_fourier', 42): dict(run='BUSI__aug_fourier__seed42__20261020-215142Z', best=99, epoch_s=None, latency=110.0, sets={'BUSI': (75.29, 66.43), 'STU': (85.54, 75.82)}),
    ('BUSI', 'aug_fourier', 1234): dict(run='BUSI__aug_fourier__seed1234__20261020-204341Z', best=42, epoch_s=None, latency=113.3, sets={'BUSI': (75.16, 65.52), 'STU': (87.04, 77.71)}),
    ('Kvasir', 'aug_fourier', 42): dict(run='Kvasir__aug_fourier__seed42__20261020-202542Z', best=36, epoch_s=None, latency=108.9, sets={'Kvasir': (90.96, 85.25), 'CVC-300': (83.18, 73.79), 'CVC-ColonDB': (71.64, 61.90), 'ETIS': (72.09, 63.57)}),
    ('Kvasir', 'aug_fourier', 1234): dict(run='Kvasir__aug_fourier__seed1234__20261020-192941Z', best=30, epoch_s=None, latency=112.7, sets={'Kvasir': (90.62, 84.82), 'CVC-300': (83.59, 74.19), 'CVC-ColonDB': (73.88, 65.10), 'ETIS': (71.07, 62.17)}),
    ('COVID19', 'aug_fourier', 42): dict(run='COVID19__aug_fourier__seed42__20261020-165909Z', best=85, epoch_s=None, latency=112.6, sets={'COVID19': (78.98, 66.08), 'COVID19_2': (63.23, 50.55)}),
    ('COVID19', 'aug_fourier', 1234): dict(run='COVID19__aug_fourier__seed1234__20261020-165909Z', best=52, epoch_s=None, latency=111.4, sets={'COVID19': (80.68, 68.43), 'COVID19_2': (58.26, 46.20)}),
}
V5_REFERENCE.update(V6B_REFERENCE)     # one lookup table for ref_score(); the v5 entries are unchanged
V5_TABLE_USED = set()     # (dataset, variant, seed) values taken from V5_REFERENCE in this analysis


def ref_score(ds, variant, seed, metric='DSC', train_dataset=None):
    """ds_score(), or - for the v5 references madgnet / wbu when their run folders are not attached - the transcribed value."""
    v = ds_score(ds, variant, seed, metric, train_dataset=train_dataset)
    tab = V5_REFERENCE.get((train_dataset, variant, seed))
    if tab is not None and ds in tab['sets'] and metric in ('DSC', 'IoU'):
        t = tab['sets'][ds][0 if metric == 'DSC' else 1]
        if v is None:
            if t is not None:
                V5_TABLE_USED.add((ds, variant, seed))
            return t
        if t is not None and abs(v - t) > 0.011:
            warn(f'v5 reference table differs from the attached run: {ds} {variant} s{seed} {metric} table {t} vs run {v:.2f}')
    return v


def _pilot_floor(source):
    prof = next(p for p in DATASET_PROFILES.values() if p['name'] == source)
    return int(round(prof['epochs'] * MIN_EPOCH_FRAC))


def _pilot_best_epoch(source, variant, seed):
    R = RUNS[(RUNS['mode'] == 'train') & (RUNS.dataset == source) & (RUNS.model_variant == variant) & (RUNS.seed == seed)]
    if not len(R) or 'best_epoch' not in R or pd.isna(R.best_epoch.iloc[0]):
        tab = V5_REFERENCE.get((source, variant, seed))
        return tab['best'] if tab else None
    return int(R.best_epoch.iloc[0])


def pilot_seed_table(arm, ref, seeds, metric='DSC', targets=None):
    """One row per seed: delta (arm - ref, points) on every target and seen set, dUS, dPolyp, M, spike flag."""
    targets = targets or PILOT_TARGETS
    rows = []
    for s in seeds:
        r = dict(seed=s)
        for src, tl in targets.items():
            for t in list(tl) + PILOT_SECONDARY.get(src, []) + [src]:
                a, b = ref_score(t, arm, s, metric, train_dataset=src), ref_score(t, ref, s, metric, train_dataset=src)
                r[t] = np.nan if a is None or b is None else a - b
        r['spike'] = False
        for src in targets:
            for v in (arm, ref):
                be = _pilot_best_epoch(src, v, s)
                if be is not None and be < _pilot_floor(src):
                    r['spike'] = True
        rows.append(r)
    D = pd.DataFrame(rows)
    if targets is PILOT_TARGETS and len(D):
        D['dUS'] = D['STU']
        D['dPolyp'] = (D['CVC-ColonDB'] + D['ETIS']) / 2
        D['M'] = (D['dUS'] + D['dPolyp']) / 2
        D['complete'] = D[['STU', 'CVC-ColonDB', 'ETIS', 'BUSI', 'Kvasir']].notna().all(1)
    return D


def _pilot_json(r, rel):
    p = os.path.join(r['_dir'], rel) if isinstance(rel, str) else None
    return json.load(open(p)) if p and os.path.isfile(p) else None


def pilot_cost(arm, seeds=SCREEN_SEEDS):
    """Arm / MADGNet ratios (same sources and seeds): latency, parameters, training time per epoch; memory checks."""
    vals = defaultdict(list)
    for v in (arm, 'madgnet'):
        for src in PILOT_TARGETS:
            for _, r in RUNS[(RUNS['mode'] == 'train') & (RUNS.dataset == src) & (RUNS.model_variant == v) & RUNS.seed.isin(seeds)].iterrows():
                e = _pilot_json(r, r.get('efficiency_json'))
                t = _pilot_json(r, 'timing.json')
                m = _pilot_json(r, 'memory_check.json')
                if e:
                    vals[(v, 'latency')].append(e['latency_ms_median']); vals[(v, 'params')].append(e['params_M'])
                if t and t.get('mean_epoch_time_s'):
                    vals[(v, 'epoch_s', src)].append(t['mean_epoch_time_s'])
                if m:
                    vals[(v, 'mem')].append(m.get('result') == 'PASS')
    tabs = [V5_REFERENCE[(src, 'madgnet', sd)] for src in PILOT_TARGETS for sd in seeds if (src, 'madgnet', sd) in V5_REFERENCE]
    if not vals.get(('madgnet', 'latency')):        # v5 MADGNet runs not attached: transcribed latency (33.37 M parameters)
        vals[('madgnet', 'latency')] = [t['latency'] for t in tabs if t['latency']]
        vals[('madgnet', 'params')] = [33.37] * len(vals[('madgnet', 'latency')])
    for src in PILOT_TARGETS:                       # ... and transcribed epoch time (training + validation, s)
        if not vals.get(('madgnet', 'epoch_s', src)):
            vals[('madgnet', 'epoch_s', src)] = [V5_REFERENCE[(src, 'madgnet', sd)]['epoch_s'] for sd in seeds
                                                  if (src, 'madgnet', sd) in V5_REFERENCE and V5_REFERENCE[(src, 'madgnet', sd)]['epoch_s']]

    def ratio(key):
        a, b = vals.get((arm,) + key), vals.get(('madgnet',) + key)
        return float(np.mean(a) / np.mean(b)) if a and b else np.nan
    epoch_ratios = [ratio(('epoch_s', src)) for src in PILOT_TARGETS]
    return dict(latency_ratio=ratio(('latency',)), params_ratio=ratio(('params',)),
                train_time_ratio=float(np.nanmean(epoch_ratios)) if not np.all(np.isnan(epoch_ratios)) else np.nan,
                memory_ok=bool(vals.get((arm, 'mem'))) and all(vals[(arm, 'mem')]))


def pilot_evaluate(arm, max_time_ratio=2.5):
    Sm, Sw = pilot_seed_table(arm, 'madgnet', SCREEN_SEEDS), pilot_seed_table(arm, 'wbu', SCREEN_SEEDS)
    out = dict(arm=arm, Sm=Sm, Sw=Sw, status='INCOMPLETE')
    if not (len(Sm) and Sm.complete.all() and Sw.complete.all()):
        return out
    c = pilot_cost(arm)
    out.update(Mm=float(Sm.M.mean()), Mw=float(Sw.M.mean()), cost=c)
    out['promising'] = bool(Sm.M.mean() >= 1.0 and (Sm.M > 0).all() and Sm.dUS.mean() >= -1.0 and Sm.dPolyp.mean() >= -1.0)
    out['seen_ok'] = bool(Sm.BUSI.mean() >= -1.0 and Sm.Kvasir.mean() >= -1.0)
    out['cost_ok'] = bool(c['latency_ratio'] <= 1.15 and c['params_ratio'] <= 1.05 and c['train_time_ratio'] <= max_time_ratio and c['memory_ok'])
    out['pass'] = bool(out['promising'] and out['Mm'] >= 1.5 and out['Mw'] >= 0.5 and out['seen_ok'] and out['cost_ok'])
    out['status'] = 'PASS' if out['pass'] else ('PROMISING' if out['promising'] else 'NOT PROMISING')
    S3m, S3w = pilot_seed_table(arm, 'madgnet', CONFIRM_SEEDS), pilot_seed_table(arm, 'wbu', CONFIRM_SEEDS)
    if S3m.complete.all() and S3w.complete.all():
        def _c(Am, Aw):
            return bool(len(Am) >= 2 and Am.M.mean() >= 1.5 and (Am.M > 0).all() and Aw.M.mean() >= 0.5
                        and Am.BUSI.mean() >= -0.5 and Am.Kvasir.mean() >= -0.5)
        keep = ~(S3m.spike | S3w.spike)
        out.update(S3m=S3m, S3w=S3w, confirm_primary=_c(S3m, S3w), confirm_sensitivity=_c(S3m[keep], S3w[keep]),
                   n_spike_pairs=int((~keep).sum()))
        out['confirmed'] = out['confirm_primary'] and out['confirm_sensitivity']
    return out


def _f(x, d=2):
    return '   n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:+.{d}f}'


def v6_pilot_report():
    V = set(RUNS.model_variant)
    arms = [a for a in PILOT_ARMS if a in V]
    if not arms:
        return []
    L = ['', '[V6] PILOT ANALYSIS (Thesis/WavDisNet_Pilot_Plan.md, rules pre-declared 2026-10-16; exploratory evidence)',
         '  endpoint M = 1/2 [dSTU + 1/2 (dCVC-ColonDB + dETIS)] in DSC points, paired by seed; CVC-300 secondary',
         '  references: v5 MADGNet and WBU runs (same protocol; v5 code paths verified unchanged)']
    L += ['  rules:'] + [f'    - {r}' for r in PILOT_RULES]
    # per-seed scores
    for metric in ('DSC', 'IoU'):
        L += ['', f'  [V6.1] {metric} x100 per run (targets and seen test sets)']
        cols = ['STU', 'CVC-ColonDB', 'ETIS', 'CVC-300', 'BUSI', 'Kvasir']
        L.append('    ' + f"{'variant':10s}{'seed':>6s}" + ''.join(f'{c:>13s}' for c in cols))
        for v in ['madgnet', 'wbu'] + arms:
            for s in CONFIRM_SEEDS:
                vals = [ref_score(c, v, s, metric, train_dataset='BUSI' if c in ('STU', 'BUSI') else 'Kvasir') for c in cols]
                if any(x is not None for x in vals):
                    L.append('    ' + f'{v:10s}{s:6d}' + ''.join(f'{x:13.2f}' if x is not None else f"{'-':>13s}" for x in vals))
    # arm vs references
    res = {a: pilot_evaluate(a) for a in arms}
    _rows = [S.assign(arm=a, reference=ref, seeds_used='screen') for a in arms for ref, S in (('madgnet', res[a]['Sm']), ('wbu', res[a]['Sw']))]
    _rows += [res[a][k].assign(arm=a, reference=ref, seeds_used='confirm') for a in arms for ref, k in (('madgnet', 'S3m'), ('wbu', 'S3w'))
              if k in res[a]]
    pd.concat(_rows, ignore_index=True).to_csv(os.path.join(TAB, 'v6_pilot_per_seed_deltas.csv'), index=False)
    json.dump({a: {k: v for k, v in res[a].items() if not isinstance(v, pd.DataFrame)} for a in arms},
              open(os.path.join(TAB, 'v6_pilot_decisions.json'), 'w'), indent=1, default=str)
    L += ['', '  [V6.2] arm - reference (DSC points; per seed, then mean and SD over seeds)']
    for a in arms:
        for ref, key in (('madgnet', 'Sm'), ('wbu', 'Sw')):
            S = res[a][key]
            for _, r in S.iterrows():
                L.append(f"    {PILOT_ARMS[a]} {a:9s} - {ref:8s} s{int(r['seed']):<5d} STU {_f(r['STU'])} | ColonDB {_f(r['CVC-ColonDB'])} | "
                         f"ETIS {_f(r['ETIS'])} | dPolyp {_f(r['dPolyp'])} | M {_f(r['M'])} | CVC-300 {_f(r['CVC-300'])} | seen BUSI "
                         f"{_f(r['BUSI'])}, Kvasir {_f(r['Kvasir'])}" + (' | SPIKE checkpoint in pair' if r['spike'] else ''))
            if len(S) and S.complete.any():
                L.append(f'    {"":13s} {ref:8s} mean   dUS {_f(S.dUS.mean())} | dPolyp {_f(S.dPolyp.mean())} | M {_f(S.M.mean())} '
                         f'(SD {S.M.std():.2f}, {int(S.complete.sum())} seeds)')
    # decisions
    L += ['', '  [V6.3] screening decisions (rule outcomes only)']
    for a in arms:
        r = res[a]
        if r['status'] == 'INCOMPLETE':
            L.append(f'    {PILOT_ARMS[a]} {a:9s} INCOMPLETE (needs seeds {SCREEN_SEEDS} on BUSI and Kvasir for {a}, madgnet and wbu)')
            continue
        c = r['cost']
        L.append(f"    {PILOT_ARMS[a]} {a:9s} {r['status']:13s} M vs MADGNet {_f(r['Mm'])} | M vs WBU {_f(r['Mw'])} | seen ok "
                 f"{r['seen_ok']} | cost: latency x{c['latency_ratio']:.3f}, params x{c['params_ratio']:.3f}, train time/epoch "
                 f"x{c['train_time_ratio']:.2f}, memory {'PASS' if c['memory_ok'] else 'FAIL/unknown'} -> cost ok {r['cost_ok']}")
    prom = {a for a in arms if res[a].get('promising')}
    nxt, pending = [], []
    if {'gate', 'cons'} <= set(arms) and all(res[a]['status'] != 'INCOMPLETE' for a in ('gate', 'cons')) and not ({'gate', 'cons'} & prom):
        nxt.append('STOP (R1): neither A1 nor A2 is PROMISING - no further v6 arms; report the negative result')
    if 'gate' in prom and 'wbu_gate' not in arms:
        nxt.append('A3 wbu_gate is eligible (A1 PROMISING)')
        pending.append('wbu_gate')
    if 'wbu_gate' in arms and 'dsu_gate' not in arms and res['wbu_gate'].get('promising'):
        d = pilot_seed_table('wbu_gate', 'gate', SCREEN_SEEDS)
        eligible = bool(d.complete.all() and d.M.mean() >= 0.5)
        nxt.append(f"A4 dsu_gate {'is eligible' if eligible else 'is NOT eligible'} (M(A3 - A1) = {_f(d.M.mean())})")
        if eligible:
            pending.append('dsu_gate')
    if {'gate', 'cons'} <= prom and 'gate_cons' not in arms:
        nxt.append('A5 gate_cons is eligible (A1 and A2 PROMISING)')
        pending.append('gate_cons')
    passing = [a for a in arms if res[a].get('pass')]
    if passing:
        best = max(passing, key=lambda a: res[a]['Mm'])
        pick = min([a for a in passing if res[a]['Mm'] >= res[best]['Mm'] - 0.5], key=lambda a: (PILOT_SIMPLICITY[a], -res[a]['Mm']))
        nxt.append((f'PROVISIONAL selection (eligible arms {pending} not run yet: run them first, then re-read this line)'
                    if pending else 'SELECTION') + f' among PASS arms {passing}: {pick} (highest M: {best}; parsimony margin 0.5)'
                   + ('' if pending else ' -> run seed 2024 on BUSI and Kvasir for the selected arm only'))
    elif {'gate', 'cons'} & set(arms):
        nxt.append('no arm PASSES the screening rule yet: no seed-2024 run')
    L += ['    next (pre-declared logic):'] + [f'      - {x}' for x in nxt]
    # confirmation
    conf = [a for a in arms if 'confirmed' in res[a]]
    if conf:
        L += ['', '  [V6.4] confirmation with seed 2024 (rule outcomes only)']
        for a in conf:
            r = res[a]
            L.append(f"    {PILOT_ARMS[a]} {a:9s} {'CONFIRMED' if r['confirmed'] else 'NOT CONFIRMED'} | 3-seed M vs MADGNet "
                     f"{_f(r['S3m'].M.mean())} (per seed {', '.join(_f(x) for x in r['S3m'].M)}) | vs WBU {_f(r['S3w'].M.mean())} | "
                     f"primary {r['confirm_primary']}, without spike pairs ({r['n_spike_pairs']} dropped) {r['confirm_sensitivity']}")
            for t in ['STU', 'CVC-ColonDB', 'ETIS']:
                d = r['S3m'][t]
                L.append(f"        {t:12s} 3-seed delta vs MADGNet {_f(d.mean())} (seeds {', '.join(_f(x) for x in d)}) -> "
                         f"+3 target {'MET' if d.mean() >= 3.0 and (d > 0).all() else 'not met'}")
    # image-level paired tests (descriptive)
    L += ['', '  [V6.5] image-level paired differences vs MADGNet, pooled seeds (descriptive; no significance claim)']
    for a in arms:
        for src, tl in PILOT_TARGETS.items():
            for t in tl + PILOT_SECONDARY.get(src, []):
                A, B = per_image(t, a), per_image(t, 'madgnet')
                if A is None or B is None:
                    continue
                for metric in ('DSC', 'IoU'):
                    p = compare_pair(A, B, metric)
                    if p:
                        L.append(f"    {a:9s} {t:12s} {metric:4s} diff {100 * p['mean_diff']:+.2f} [{100 * p['ci95_low']:+.2f}, "
                                 f"{100 * p['ci95_high']:+.2f}] seeds {p['n_seeds']} W/L {p['wins']}/{p['losses']} "
                                 f"Wilcoxon p {p['wilcoxon_p']:.3g} (unadjusted)")
    # mechanism
    rows = []
    for _, r in RUNS.iterrows():
        f_inv = os.path.join(r['_dir'], 'tables', 'v6_invariance.csv')
        f_g = os.path.join(r['_dir'], 'tables', 'v6_gate_statistics.csv')
        if os.path.isfile(f_inv):
            i = pd.read_csv(f_inv).iloc[0]
            g = pd.read_csv(f_g) if os.path.isfile(f_g) else None
            rows.append(dict(variant=r.model_variant, dataset=r.dataset, seed=r.seed, agreement=i.agreement_dsc, drop=i.dsc_drop,
                             gate_dev=float(g.abs_dev_from_1.mean()) if g is not None else np.nan))
    if rows:
        Mx = pd.DataFrame(rows).groupby(['variant', 'dataset']).agg(seeds=('seed', 'nunique'), agreement=('agreement', 'mean'),
                                                                   dsc_drop=('drop', 'mean'), gate_abs_dev=('gate_dev', 'mean'))
        L += ['', '  [V6.6] mechanism diagnostics (descriptive): agreement DSC(f(x), f(T(x))), DSC drop under T, mean |alpha - 1|']
        L += ['    ' + l for l in Mx.round(4).to_string().splitlines()]
    # validation datasets
    vrows = []
    for a in arms:
        for src, tl in VALIDATION_TARGETS.items():
            for t in tl:
                dm = [ds_score(t, a, s, train_dataset=src) for s in CONFIRM_SEEDS]
                if all(x is None for x in dm):
                    continue
                for ref in ('madgnet', 'wbu'):
                    d = [None if x is None or ds_score(t, ref, s, train_dataset=src) is None else x - ds_score(t, ref, s, train_dataset=src)
                         for x, s in zip(dm, CONFIRM_SEEDS)]
                    vrows.append((a, t, ref, d))
    if vrows:
        L += ['', '  [V6.7] validation datasets (never used for selection)']
        for a, t, ref, d in vrows:
            dd = [x for x in d if x is not None]
            m = float(np.mean(dd)) if dd else np.nan
            ok = (m >= 0.0) if ref == 'madgnet' else (m >= -0.5)
            L.append(f"    {a:9s} {t:10s} - {ref:8s} per seed {', '.join(_f(x) for x in d)} | mean {_f(m)} ({len(dd)} seeds) | "
                     f"{'transfer criterion met' if ok else 'transfer criterion NOT met'}"
                     + (f" | +3 target {'MET' if m >= 3.0 and len(dd) == 3 and all(x > 0 for x in dd) else 'not met'}" if ref == 'madgnet' else ''))
    return L


AUG_ARMS = OrderedDict([('aug', 'B1'), ('wbu_aug', 'B2')])
AUG_RULES = [
    'PROMISING (screen, seeds 42+1234, vs v5 MADGNet): mean M >= +1.0, M > 0 in each seed, mean dUS >= -1.0, mean dPolyp >= -1.0',
    'PASS: PROMISING and mean M >= +1.5 vs MADGNet and >= +0.5 vs WBU; seen BUSI and Kvasir >= -1.0 vs MADGNet; cost: parameters '
    '<= 1.05 x, latency <= 1.15 x, epoch time <= 1.3 x MADGNet, memory check PASS',
    'WBU ADDS VALUE under ERM+: M(B2 - B1) >= +1.0 and > 0 in both seeds',
    'SELECT: both PASS -> B2 only if WBU adds value, else B1; one PASS -> that arm; none -> no seed 2024. STOP if neither is PROMISING',
    'CONFIRM (seed 2024; plus B1 if B2 is selected): rule C vs MADGNet (3-seed M >= +1.5, 3/3 > 0, >= +0.5 vs WBU, seen >= -0.5, '
    'also without spike pairs); for B2 also M(B2 - B1) >= +1.0 in 3/3 seeds',
    'VALIDATION (COVID19 -> COVID19_2, ISIC2018 -> PH2, 3 seeds, never used for selection): transfer OK if delta vs MADGNet >= 0 '
    'and vs WBU >= -0.5; "+3 target met" descriptive']


def _delta_lines(label, S, ref):
    L = []
    for _, r in S.iterrows():
        L.append(f"    {label:13s} - {ref:8s} s{int(r['seed']):<5d} STU {_f(r['STU'])} | ColonDB {_f(r['CVC-ColonDB'])} | ETIS "
                 f"{_f(r['ETIS'])} | dPolyp {_f(r['dPolyp'])} | M {_f(r['M'])} | CVC-300 {_f(r['CVC-300'])} | seen BUSI "
                 f"{_f(r['BUSI'])}, Kvasir {_f(r['Kvasir'])}" + (' | SPIKE checkpoint in pair' if r['spike'] else ''))
    if len(S) and S.complete.any():
        L.append(f"    {'':13s}   {ref:8s} mean   dUS {_f(S.dUS.mean())} | dPolyp {_f(S.dPolyp.mean())} | M {_f(S.M.mean())} "
                 f"(SD {S.M.std():.2f}, {int(S.complete.sum())} seeds)")
    return L


def v6_aug_report():
    V = set(RUNS.model_variant)
    arms = [a for a in AUG_ARMS if a in V]
    if not arms:
        return []
    L = ['', '[V6-B] APPEARANCE-AUGMENTATION STUDY (Thesis/WavDisNet_Pilot_Plan.md, amendment 2026-10-17; rules fixed before any run)',
         f'  recipe ERM+: p = {AUG_P} per training image, band perturbation T + gamma {AUG_GAMMA} + Gaussian noise sigma {AUG_NOISE_SIGMA}; '
         'same recipe in B1 (MADGNet) and B2 (WBU)',
         '  endpoint M = 1/2 [dSTU + 1/2 (dCVC-ColonDB + dETIS)], DSC points, paired by seed; CVC-300 secondary',
         '  rules:'] + [f'    - {r}' for r in AUG_RULES]
    for metric in ('DSC', 'IoU'):
        L += ['', f'  [V6-B.1] {metric} x100 per run (v5 references: attached runs or the transcribed V5_REFERENCE table)']
        cols = ['STU', 'CVC-ColonDB', 'ETIS', 'CVC-300', 'BUSI', 'Kvasir']
        L.append('    ' + f"{'variant':10s}{'seed':>6s}" + ''.join(f'{c:>13s}' for c in cols))
        for v in ['madgnet', 'wbu'] + arms:
            for s in CONFIRM_SEEDS:
                vals = [ref_score(c, v, s, metric, train_dataset='BUSI' if c in ('STU', 'BUSI') else 'Kvasir') for c in cols]
                if any(x is not None for x in vals):
                    L.append('    ' + f'{v:10s}{s:6d}' + ''.join(f'{x:13.2f}' if x is not None else f"{'-':>13s}" for x in vals))
    res = {a: pilot_evaluate(a, max_time_ratio=1.3) for a in arms}
    L += ['', '  [V6-B.2] arm - reference (DSC points; per seed, then mean and SD over seeds)']
    for a in arms:
        L += _delta_lines(f'{AUG_ARMS[a]} {a}', res[a]['Sm'], 'madgnet') + _delta_lines(f'{AUG_ARMS[a]} {a}', res[a]['Sw'], 'wbu')
    D2 = pilot_seed_table('wbu_aug', 'aug', SCREEN_SEEDS) if {'aug', 'wbu_aug'} <= set(arms) else None
    if D2 is not None:
        L += _delta_lines('B2 wbu_aug', D2, 'aug (B1)')
    L += ['', '  [V6-B.3] screening decisions (rule outcomes only)']
    for a in arms:
        r = res[a]
        if r['status'] == 'INCOMPLETE':
            L.append(f'    {AUG_ARMS[a]} {a:8s} INCOMPLETE (needs seeds {SCREEN_SEEDS} on BUSI and Kvasir)')
            continue
        c = r['cost']
        L.append(f"    {AUG_ARMS[a]} {a:8s} {r['status']:13s} M vs MADGNet {_f(r['Mm'])} | M vs WBU {_f(r['Mw'])} | seen ok {r['seen_ok']} | "
                 f"cost: latency x{c['latency_ratio']:.3f}, params x{c['params_ratio']:.3f}, epoch time x{c['train_time_ratio']:.2f}, "
                 f"memory {'PASS' if c['memory_ok'] else 'FAIL/unknown'} -> cost ok {r['cost_ok']}")
    wbu_adds = bool(D2.M.mean() >= 1.0 and (D2.M > 0).all()) if D2 is not None and D2.complete.all() else None
    if D2 is not None:
        L.append(f"    WBU adds value under ERM+ (M(B2 - B1) >= +1.0, both seeds > 0): {wbu_adds} (M = {_f(D2.M.mean()) if D2.complete.all() else 'n/a'})")
    evaluated = [a for a in arms if res[a]['status'] != 'INCOMPLETE']
    passing = [a for a in evaluated if res[a].get('pass')]
    pick = None
    if len(passing) == 2:
        pick = 'wbu_aug' if wbu_adds else 'aug'
    elif passing:
        pick = passing[0]
    nxt = []
    if len(evaluated) == len(AUG_ARMS) and not any(res[a].get('promising') for a in evaluated):
        nxt.append('STOP: neither B1 nor B2 is PROMISING - report the negative result')
    elif pick:
        nxt.append(f'SELECTED: {pick} -> seed 2024 on BUSI and Kvasir for {pick}' + (' and for aug (B1)' if pick == 'wbu_aug' else ''))
    elif evaluated:
        nxt.append('no arm PASSES: no seed-2024 run (PROMISING arms are reported as such, not confirmed)')
    L += ['    next (pre-declared logic):'] + [f'      - {x}' for x in nxt]
    if pick and 'confirmed' in res[pick]:
        r = res[pick]
        ok_b2 = True
        if pick == 'wbu_aug':
            D3 = pilot_seed_table('wbu_aug', 'aug', CONFIRM_SEEDS)
            ok_b2 = bool(D3.complete.all() and D3.M.mean() >= 1.0 and (D3.M > 0).all())
        L += ['', '  [V6-B.4] confirmation with seed 2024 (rule outcomes only)',
              f"    {pick}: {'CONFIRMED' if r['confirmed'] and ok_b2 else 'NOT CONFIRMED'} | 3-seed M vs MADGNet {_f(r['S3m'].M.mean())} "
              f"(per seed {', '.join(_f(x) for x in r['S3m'].M)}) | vs WBU {_f(r['S3w'].M.mean())} | primary {r['confirm_primary']}, without "
              f"spike pairs ({r['n_spike_pairs']} dropped) {r['confirm_sensitivity']}" + ('' if pick == 'aug' else f' | B2 - B1 rule {ok_b2}')]
        for t in ['STU', 'CVC-ColonDB', 'ETIS']:
            d = r['S3m'][t]
            L.append(f"        {t:12s} 3-seed delta vs MADGNet {_f(d.mean())} (seeds {', '.join(_f(x) for x in d)}) -> +3 target "
                     f"{'MET' if d.mean() >= 3.0 and (d > 0).all() else 'not met'}")
    vrows = []
    for a in arms:
        for src, tl in VALIDATION_TARGETS.items():
            for t in tl:
                dm = [ref_score(t, a, s, train_dataset=src) for s in CONFIRM_SEEDS]
                if all(x is None for x in dm):
                    continue
                for ref in ('madgnet', 'wbu') + (('aug',) if a == 'wbu_aug' else ()):
                    rv = [ref_score(t, ref, s, train_dataset=src) for s in CONFIRM_SEEDS]
                    vrows.append((a, t, ref, [None if x is None or y is None else x - y for x, y in zip(dm, rv)]))
    if vrows:
        L += ['', '  [V6-B.5] validation datasets (never used for selection)']
        for a, t, ref, d in vrows:
            dd = [x for x in d if x is not None]
            m = float(np.mean(dd)) if dd else np.nan
            ok = (m >= 0.0) if ref == 'madgnet' else (m >= -0.5)
            L.append(f"    {a:8s} {t:10s} - {ref:8s} per seed {', '.join(_f(x) for x in d)} | mean {_f(m)} ({len(dd)} seeds)"
                     + ('' if ref == 'aug' else f" | transfer criterion {'met' if ok else 'NOT met'}")
                     + (f" | +3 target {'MET' if m >= 3.0 and len(dd) == 3 and all(x > 0 for x in dd) else 'not met'}" if ref == 'madgnet' else ''))
    L += ['', '  [V6-B.6] image-level paired differences vs MADGNet (descriptive)']
    n_img = 0
    for a in arms:
        for t in ('STU', 'CVC-ColonDB', 'ETIS', 'CVC-300'):
            A, B = per_image(t, a), per_image(t, 'madgnet')
            if A is None or B is None:
                continue
            p = compare_pair(A, B, 'DSC')
            if p:
                n_img += 1
                L.append(f"    {a:8s} {t:12s} DSC diff {100 * p['mean_diff']:+.2f} [{100 * p['ci95_low']:+.2f}, {100 * p['ci95_high']:+.2f}] "
                         f"seeds {p['n_seeds']} W/L {p['wins']}/{p['losses']} Wilcoxon p {p['wilcoxon_p']:.3g} (unadjusted)")
    if not n_img:
        L.append('    not available: the v5 per-image files are not attached (HISTORY_DIRS); dataset-level comparison above only')
    rows = []
    for _, r in RUNS[RUNS.model_variant.isin(arms)].iterrows():
        f_inv = os.path.join(r['_dir'], 'tables', 'v6_invariance.csv')
        if os.path.isfile(f_inv):
            i = pd.read_csv(f_inv).iloc[0]
            rows.append(dict(variant=r.model_variant, dataset=r.dataset, seed=r.seed, agreement=i.agreement_dsc, drop=i.dsc_drop))
    if rows:
        Mx = pd.DataFrame(rows).groupby(['variant', 'dataset']).agg(seeds=('seed', 'nunique'), agreement=('agreement', 'mean'),
                                                                   dsc_drop=('drop', 'mean'))
        L += ['', '  [V6-B.7] mechanism diagnostics (descriptive): agreement DSC(f(x), f(T(x))), DSC drop under T']
        L += ['    ' + l for l in Mx.round(4).to_string().splitlines()]
    if V5_TABLE_USED:
        L += ['', f'  NOTE: {len(V5_TABLE_USED)} v5 reference values were taken from the transcribed V5_REFERENCE table (run IDs in the '
                  'pipeline source); IoU of COVID19 seed 42 was not reported (shown as -)']
    _rows = [S.assign(arm=a, reference=ref) for a in arms for ref, S in (('madgnet', res[a]['Sm']), ('wbu', res[a]['Sw']))]
    if D2 is not None:
        _rows.append(D2.assign(arm='wbu_aug', reference='aug'))
    pd.concat(_rows, ignore_index=True).to_csv(os.path.join(TAB, 'v6B_aug_per_seed_deltas.csv'), index=False)
    json.dump(dict(arms={a: {k: v for k, v in res[a].items() if not isinstance(v, pd.DataFrame)} for a in arms}, wbu_adds_value=wbu_adds,
                   selected=pick, next=nxt), open(os.path.join(TAB, 'v6B_aug_decisions.json'), 'w'), indent=1, default=str)
    return L



ABL_RULES = [
    'DETAIL BANDS MATTER: mean M(B1 - B3) >= +1.0 and M(B1 - B3) > 0 in both seeds (42, 1234)',
    'DETAIL BANDS NOT NEEDED: mean M(B1 - B3) <= +0.5 (the simpler recipe suffices; no wavelet-specific claim)',
    'INCONCLUSIVE otherwise -> add seed 2024 for B3 (BUSI, Kvasir, COVID19); same thresholds on the 3-seed mean, M > 0 in >= 2/3 '
    'seeds for "matter"',
    'secondary (never changes the primary outcome): COVID19_2 B1 - B3 ("matter for CT" only if >= +1.0 in both seeds); B3 vs '
    'MADGNet / WBU and seen sets descriptive']


def _abl_outcome(D, seeds):
    D = D[D.seed.isin(seeds)]
    if not len(D) or not D.complete.all() or len(D) < len(seeds):
        return 'INCOMPLETE', None
    m = float(D.M.mean())
    need_pos = len(seeds) if len(seeds) == 2 else 2
    if m >= 1.0 and int((D.M > 0).sum()) >= need_pos:
        return 'DETAIL BANDS MATTER', m
    if m <= 0.5:
        return 'DETAIL BANDS NOT NEEDED', m
    return 'INCONCLUSIVE', m


def v6_ablation_report():
    if 'aug_nohf' not in set(RUNS.model_variant):
        return []
    L = ['', '[V6-B3] DETAIL-BAND ABLATION (Thesis/WavDisNet_Pilot_Plan.md, amendment 2026-10-19; rules fixed before any B3 run)',
         '  B3 aug_nohf = B1 aug with every detail-band gain fixed at 1; same random stream (paired with B1 per seed)',
         '  endpoint M(B1 - B3) = 1/2 [dSTU + 1/2 (dCVC-ColonDB + dETIS)], DSC points, paired by seed', '  rules:'] + \
        [f'    - {r}' for r in ABL_RULES]
    D = pilot_seed_table('aug', 'aug_nohf', CONFIRM_SEEDS)
    D = D[D[['STU', 'CVC-ColonDB', 'ETIS', 'BUSI', 'Kvasir']].notna().any(axis=1)]
    L += ['', '  [V6-B3.1] B1 - B3 per seed (DSC points)'] + _delta_lines('B1 aug', D, 'B3')
    seeds = [s for s in CONFIRM_SEEDS if s in set(D.seed)]
    status, m = _abl_outcome(D, list(SCREEN_SEEDS))
    if status == 'INCONCLUSIVE' and 2024 in seeds:
        status, m = _abl_outcome(D, CONFIRM_SEEDS)
        status += ' (3 seeds)'
    L += ['', f"  [V6-B3.2] primary outcome (rule only): {status}" + ('' if m is None else f' | mean M(B1 - B3) {_f(m)}')]
    if status == 'INCONCLUSIVE':
        L.append('    next (pre-declared): seed 2024 for aug_nohf on BUSI, Kvasir and COVID19')
    L += ['', '  [V6-B3.3] secondary (descriptive; COVID19_2 = mechanism question only, B1 already validated on it)']
    sec = {}
    for t, src in (('COVID19_2', 'COVID19'), ('COVID19', 'COVID19'), ('BUSI', 'BUSI'), ('Kvasir', 'Kvasir'), ('CVC-300', 'Kvasir')):
        for ref in ('aug', 'madgnet', 'wbu'):
            d = [None if ref_score(t, 'aug_nohf', s, train_dataset=src) is None or ref_score(t, ref, s, train_dataset=src) is None
                 else ref_score(t, 'aug_nohf', s, train_dataset=src) - ref_score(t, ref, s, train_dataset=src) for s in CONFIRM_SEEDS]
            dd = [x for x in d if x is not None]
            if not dd:
                continue
            sec[(t, ref)] = d
            lbl = 'B1 - B3' if ref == 'aug' else f'B3 - {ref}'
            vals = [None if x is None else (-x if ref == 'aug' else x) for x in d]
            L.append(f"    {t:10s} {lbl:12s} per seed {', '.join(_f(x) for x in vals)} | mean {_f(float(np.mean([v for v in vals if v is not None])))}")
    c = sec.get(('COVID19_2', 'aug'))
    if c and all(x is not None for x in c[:2]):
        ct = all(-x >= 1.0 for x in c[:2])
        L.append(f"    COVID19_2 claim 'detail bands matter for the CT shift' (B1 - B3 >= +1.0 in seeds 42 and 1234): {ct}")
    S3 = pilot_seed_table('aug_nohf', 'madgnet', CONFIRM_SEEDS)
    S3 = S3[S3.complete]
    if len(S3):
        L.append(f"    B3 - MADGNet M per seed {', '.join(_f(x) for x in S3.M)} | mean {_f(S3.M.mean())} (B1 screening: +1.61)")
    D.to_csv(os.path.join(TAB, 'v6B3_ablation_per_seed.csv'), index=False)
    json.dump(dict(primary=status, mean_M_B1_minus_B3=m, secondary={f'{k[0]}|{k[1]}': v for k, v in sec.items()}),
              open(os.path.join(TAB, 'v6B3_ablation_decision.json'), 'w'), indent=1, default=str)
    return L


RC_RULES = [
    'WAVELET RECIPE BETTER: mean M(B1 - C1) >= +1.0 and M(B1 - C1) > 0 in both seeds (42, 1234)',
    'NOT BETTER: mean M(B1 - C1) <= +0.5 (no claim over standard augmentation); RANDCONV BETTER if mean <= -1.0 and < 0 in both seeds',
    'INCONCLUSIVE otherwise -> add seed 2024 for C1 (BUSI, Kvasir, COVID19); same thresholds on the 3-seed mean, M > 0 in >= 2/3 '
    'seeds for "better"',
    'secondary (never changes the primary outcome): COVID19_2 B1 - C1 ("better on the CT shift" only if >= +1.0 in both seeds); C1 '
    'vs MADGNet / B3 and seen sets descriptive']


def _rc_outcome(D, seeds, better='WAVELET RECIPE BETTER', worse='RANDCONV BETTER'):
    D = D[D.seed.isin(seeds)]
    if not len(D) or not D.complete.all() or len(D) < len(seeds):
        return 'INCOMPLETE', None
    m = float(D.M.mean())
    need = len(seeds) if len(seeds) == 2 else 2
    if m >= 1.0 and int((D.M > 0).sum()) >= need:
        return better, m
    if m <= -1.0 and int((D.M < 0).sum()) >= need:
        return f'NOT BETTER ({worse})', m
    if m <= 0.5:
        return 'NOT BETTER', m
    return 'INCONCLUSIVE', m


def v6_randconv_report():
    if 'randconv' not in set(RUNS.model_variant):
        return []
    L = ['', '[V6-C1] RANDCONV COMPARATOR (Thesis/WavDisNet_Pilot_Plan.md, amendment 2026-10-20; rules fixed before any C1 run)',
         f'  C1 randconv = MADGNet + RandConv (Xu et al., ICLR 2021, "mix"): p = {AUG_P}, kernel {RC_KERNELS}, a ~ U{RC_MIX}, output '
         'rescaled to the input mean / SD; B1 aug from attached runs or the transcribed V6B_REFERENCE table',
         '  endpoint M(B1 - C1) = 1/2 [dSTU + 1/2 (dCVC-ColonDB + dETIS)], DSC points, paired by seed', '  rules:'] + \
        [f'    - {r}' for r in RC_RULES]
    D = pilot_seed_table('aug', 'randconv', CONFIRM_SEEDS)
    D = D[D[['STU', 'CVC-ColonDB', 'ETIS', 'BUSI', 'Kvasir']].notna().any(axis=1)]
    L += ['', '  [V6-C1.1] B1 - C1 per seed (DSC points)'] + _delta_lines('B1 aug', D, 'C1')
    seeds = [s for s in CONFIRM_SEEDS if s in set(D.seed)]
    status, m = _rc_outcome(D, list(SCREEN_SEEDS))
    if status == 'INCONCLUSIVE' and 2024 in seeds:
        status, m = _rc_outcome(D, CONFIRM_SEEDS)
        status += ' (3 seeds)'
    L += ['', f"  [V6-C1.2] primary outcome (rule only): {status}" + ('' if m is None else f' | mean M(B1 - C1) {_f(m)}')]
    if status == 'INCONCLUSIVE':
        L.append('    next (pre-declared): seed 2024 for randconv on BUSI, Kvasir and COVID19')
    elif status == 'INCONCLUSIVE (3 seeds)':
        L.append('    write-up (clarification 2026-10-20, fixed before seed 2024): no superiority claim over RandConv; no further C1 seeds')
    L += ['', '  [V6-C1.3] secondary (descriptive; COVID19_2 = comparison with a published method, not a selection)']
    sec = {}
    for t, src in (('COVID19_2', 'COVID19'), ('COVID19', 'COVID19'), ('BUSI', 'BUSI'), ('Kvasir', 'Kvasir'), ('CVC-300', 'Kvasir')):
        for ref in ('aug', 'madgnet', 'aug_nohf'):
            d = [None if ref_score(t, 'randconv', s, train_dataset=src) is None or ref_score(t, ref, s, train_dataset=src) is None
                 else ref_score(t, 'randconv', s, train_dataset=src) - ref_score(t, ref, s, train_dataset=src) for s in CONFIRM_SEEDS]
            dd = [x for x in d if x is not None]
            if not dd:
                continue
            sec[(t, ref)] = d
            lbl = 'B1 - C1' if ref == 'aug' else f'C1 - {ref}'
            vals = [None if x is None else (-x if ref == 'aug' else x) for x in d]
            L.append(f"    {t:10s} {lbl:12s} per seed {', '.join(_f(x) for x in vals)} | mean {_f(float(np.mean([v for v in vals if v is not None])))}")
    c = sec.get(('COVID19_2', 'aug'))
    if c and all(x is not None for x in c[:2]):
        L.append(f"    COVID19_2 claim 'B1 better on the CT shift' (B1 - C1 >= +1.0 in seeds 42 and 1234): {all(-x >= 1.0 for x in c[:2])}")
    for ref in ('madgnet', 'aug_nohf'):
        S = pilot_seed_table('randconv', ref, CONFIRM_SEEDS)
        S = S[S.complete]
        if len(S):
            L.append(f"    C1 - {ref:8s} M per seed {', '.join(_f(x) for x in S.M)} | mean {_f(S.M.mean())}")
    if V5_TABLE_USED:
        L.append(f'  NOTE: {len(V5_TABLE_USED)} reference values came from the transcribed tables (V5_REFERENCE / V6B_REFERENCE; B1 '
                 'run folders were lost, so the B1 comparison is dataset-level only)')
    D.to_csv(os.path.join(TAB, 'v6C1_randconv_per_seed.csv'), index=False)
    json.dump(dict(primary=status, mean_M_B1_minus_C1=m, secondary={f'{k[0]}|{k[1]}': v for k, v in sec.items()}),
              open(os.path.join(TAB, 'v6C1_randconv_decision.json'), 'w'), indent=1, default=str)
    return L


FOURIER_RULES = [
    'WAVELET BETTER THAN FOURIER: mean M(B1 - C2) >= +1.0 and M(B1 - C2) > 0 in both seeds (42, 1234)',
    'NOT BETTER: mean M(B1 - C2) <= +0.5 (band-wise perturbation claimed, not the transform); FOURIER BETTER if mean <= -1.0 '
    'and < 0 in both seeds',
    'INCONCLUSIVE otherwise -> add seed 2024 for C2 (BUSI, Kvasir, COVID19); same thresholds on the 3-seed mean, M > 0 in >= 2/3 '
    'seeds for "better"; a 3-seed INCONCLUSIVE = no claim, no further seeds',
    'secondary (never changes the primary outcome): COVID19_2 B1 - C2 ("better on CT" only if >= +1.0 in both seeds); C2 vs B3 / '
    'MADGNet and seen sets descriptive']


def v6_fourier_report():
    if 'aug_fourier' not in set(RUNS.model_variant):
        return []
    L = ['', '[V6-C2] WAVELET VS FOURIER BAND AUGMENTATION (Thesis/WavDisNet_Pilot_Plan.md, amendment 2026-10-20 b; rules fixed '
         'before any C2 run)',
         '  C2 aug_fourier = B1 with the same drawn detail-band gains applied on the Fourier regions of the Haar bands (same random '
         'stream, paired with B1 per seed); B1 from attached runs or the transcribed V6B_REFERENCE table',
         '  endpoint M(B1 - C2) = 1/2 [dSTU + 1/2 (dCVC-ColonDB + dETIS)], DSC points, paired by seed', '  rules:'] + \
        [f'    - {r}' for r in FOURIER_RULES]
    D = pilot_seed_table('aug', 'aug_fourier', CONFIRM_SEEDS)
    D = D[D[['STU', 'CVC-ColonDB', 'ETIS', 'BUSI', 'Kvasir']].notna().any(axis=1)]
    L += ['', '  [V6-C2.1] B1 - C2 per seed (DSC points)'] + _delta_lines('B1 aug', D, 'C2')
    seeds = [s for s in CONFIRM_SEEDS if s in set(D.seed)]
    lab = dict(better='WAVELET BETTER THAN FOURIER', worse='FOURIER BETTER')
    status, m = _rc_outcome(D, list(SCREEN_SEEDS), **lab)
    if status == 'INCONCLUSIVE' and 2024 in seeds:
        status, m = _rc_outcome(D, CONFIRM_SEEDS, **lab)
        status += ' (3 seeds)'
    L += ['', f"  [V6-C2.2] primary outcome (rule only): {status}" + ('' if m is None else f' | mean M(B1 - C2) {_f(m)}')]
    if status == 'INCONCLUSIVE':
        L.append('    next (pre-declared): seed 2024 for aug_fourier on BUSI, Kvasir and COVID19')
    elif status == 'INCONCLUSIVE (3 seeds)':
        L.append('    write-up (pre-declared): no claim that the wavelet basis beats the Fourier basis; no further C2 seeds')
    L += ['', '  [V6-C2.3] secondary (descriptive)']
    sec = {}
    for t, src in (('COVID19_2', 'COVID19'), ('COVID19', 'COVID19'), ('BUSI', 'BUSI'), ('Kvasir', 'Kvasir'), ('CVC-300', 'Kvasir')):
        for ref in ('aug', 'madgnet', 'aug_nohf'):
            d = [None if ref_score(t, 'aug_fourier', s, train_dataset=src) is None or ref_score(t, ref, s, train_dataset=src) is None
                 else ref_score(t, 'aug_fourier', s, train_dataset=src) - ref_score(t, ref, s, train_dataset=src) for s in CONFIRM_SEEDS]
            dd = [x for x in d if x is not None]
            if not dd:
                continue
            sec[(t, ref)] = d
            lbl = 'B1 - C2' if ref == 'aug' else f'C2 - {ref}'
            vals = [None if x is None else (-x if ref == 'aug' else x) for x in d]
            L.append(f"    {t:10s} {lbl:12s} per seed {', '.join(_f(x) for x in vals)} | mean {_f(float(np.mean([v for v in vals if v is not None])))}")
    c = sec.get(('COVID19_2', 'aug'))
    if c and all(x is not None for x in c[:2]):
        L.append(f"    COVID19_2 claim 'wavelet better on the CT shift' (B1 - C2 >= +1.0 in seeds 42 and 1234): {all(-x >= 1.0 for x in c[:2])}")
    for ref in ('madgnet', 'aug_nohf'):
        S = pilot_seed_table('aug_fourier', ref, CONFIRM_SEEDS)
        S = S[S.complete]
        if len(S):
            L.append(f"    C2 - {ref:8s} M per seed {', '.join(_f(x) for x in S.M)} | mean {_f(S.M.mean())}")
    if V5_TABLE_USED:
        L.append(f'  NOTE: {len(V5_TABLE_USED)} reference values came from the transcribed tables (V5_REFERENCE / V6B_REFERENCE)')
    D.to_csv(os.path.join(TAB, 'v6C2_fourier_per_seed.csv'), index=False)
    json.dump(dict(primary=status, mean_M_B1_minus_C2=m, secondary={f'{k[0]}|{k[1]}': v for k, v in sec.items()}),
              open(os.path.join(TAB, 'v6C2_fourier_decision.json'), 'w'), indent=1, default=str)
    return L


E3_SETS = OrderedDict([('BUSI', ['BUSI', 'STU']), ('Kvasir', ['Kvasir', 'CVC-ColonDB', 'ETIS', 'CVC-300']),
                       ('COVID19', ['COVID19', 'COVID19_2'])])


def v6_reliability_report():
    """E3 (B1 rerun 'aug_r' vs the original 'aug') and E4 (200-epoch CT schedule), amendments 2026-10-21 / 2026-10-22."""
    V = set(RUNS.model_variant)
    L = []
    if 'aug_r' in V:
        L += ['', '[V6-E3] B1 RERUN REPRODUCIBILITY (amendment 2026-10-21, revised 2026-10-22; rule fixed before any aug_r run)',
              '  rule: REPRODUCED if, on every set with reruns, mean over seeds |rerun - original| <= 1.5 DSC and the mean (rerun - '
              'original) is within +-1.0; otherwise NOT REPRODUCED (E5-E7 not started). Originals stay primary. Primary outcome '
              'over seeds 42 + 1234; seed 2024 is descriptive (amendment 2026-10-24).']
        rows, ok_all, n_sets = [], True, 0
        for src, sets in E3_SETS.items():
            for t in sets:
                d = [None if ref_score(t, 'aug_r', s, train_dataset=src) is None or ref_score(t, 'aug', s, train_dataset=src) is None
                     else ref_score(t, 'aug_r', s, train_dataset=src) - ref_score(t, 'aug', s, train_dataset=src) for s in CONFIRM_SEEDS]
                dd = [x for x, s in zip(d, CONFIRM_SEEDS) if x is not None and s in SCREEN_SEEDS]   # primary: seeds 42 + 1234
                d3 = [x for x in d if x is not None]                                              # amendment 2026-10-24: + 2024, descriptive
                if not dd:
                    continue
                n_sets += 1
                ok = float(np.mean(np.abs(dd))) <= 1.5 and abs(float(np.mean(dd))) <= 1.0
                ok_all &= ok
                rows.append(dict(source=src, dataset=t, deltas=d, mean_abs=float(np.mean(np.abs(dd))), mean=float(np.mean(dd)), ok=ok,
                                 mean_abs_3=float(np.mean(np.abs(d3))), mean_3=float(np.mean(d3)), n_3=len(d3)))
                L.append(f"    {t:12s} rerun - original per seed {', '.join(_f(x) for x in d)} | mean |d| {np.mean(np.abs(dd)):.2f} | "
                         f"mean d {_f(float(np.mean(dd)))} | {'ok' if ok else 'OUT OF RANGE'}"
                         + (f" | with s2024 (descr.): mean |d| {np.mean(np.abs(d3)):.2f}, mean d {_f(float(np.mean(d3)))}"
                            if len(d3) > len(dd) else ''))
        status = 'INCOMPLETE' if not n_sets else ('REPRODUCED' if ok_all else 'NOT REPRODUCED')
        L.append(f'  [V6-E3.1] outcome (rule only): {status} ({n_sets} sets)')
        dev = [(s, ref_score('CVC-ClinicDB-dev', v, s, train_dataset='Kvasir'), v) for v in ('aug_r', 'aug') for s in CONFIRM_SEEDS]
        dev = [x for x in dev if x[1] is not None]
        if dev:
            L.append('  [V6-E3.2] CVC-ClinicDB-dev (development target, all 612 images): '
                     + '; '.join(f'{v} s{s} {x:.2f}' for s, x, v in dev))
        json.dump(dict(primary=status, rows=rows), open(os.path.join(TAB, 'v6E3_reproducibility.json'), 'w'), indent=1, default=str)
    if {'madgnet_e200', 'aug_e200'} & V:
        L += ['', '[V6-E4] 200-EPOCH CT SCHEDULE (amendment 2026-10-21; rule fixed before any e200 run)',
              '  D(e) = B1 - MADGNet on the seen COVID19 test at e epochs, paired by seed (seeds 42, 1234)',
              '  rule: SCHEDULE EXPLAINS THE DROP if mean D(200) >= -0.5 and mean [D(200) - D(100)] >= +1.0; NOT EXPLAINED if mean '
              'D(200) <= -1.0; otherwise INCONCLUSIVE']
        r = []
        for s in SCREEN_SEEDS:
            a2, m2 = ref_score('COVID19', 'aug_e200', s, train_dataset='COVID19'), ref_score('COVID19', 'madgnet_e200', s, train_dataset='COVID19')
            a1, m1 = ref_score('COVID19', 'aug', s, train_dataset='COVID19'), ref_score('COVID19', 'madgnet', s, train_dataset='COVID19')
            d2 = None if a2 is None or m2 is None else a2 - m2
            d1 = None if a1 is None or m1 is None else a1 - m1
            r.append((s, d1, d2))
            L.append(f'    s{s:<5d} D(100) {_f(d1)} | D(200) {_f(d2)} | change {_f(None if d1 is None or d2 is None else d2 - d1)}')
        if all(x[2] is not None and x[1] is not None for x in r):
            m200 = float(np.mean([x[2] for x in r])); mch = float(np.mean([x[2] - x[1] for x in r]))
            status = ('SCHEDULE EXPLAINS THE DROP' if m200 >= -0.5 and mch >= 1.0 else
                      'NOT EXPLAINED' if m200 <= -1.0 else 'INCONCLUSIVE')
            L.append(f'  [V6-E4.1] outcome (rule only): {status} | mean D(200) {_f(m200)} | mean change {_f(mch)}')
        else:
            status = 'INCOMPLETE'
            L.append('  [V6-E4.1] outcome (rule only): INCOMPLETE (needs aug_e200 and madgnet_e200 for seeds 42 and 1234)')
        L.append('  [V6-E4.2] secondary (descriptive; paper COVID19 83.7, COVID19_2 72.2):')
        for t in ('COVID19', 'COVID19_2'):
            for v in ('madgnet', 'madgnet_e200', 'aug', 'aug_e200'):
                vals = [ref_score(t, v, s, train_dataset='COVID19') for s in SCREEN_SEEDS]
                if any(x is not None for x in vals):
                    L.append(f"    {t:10s} {v:13s} per seed {', '.join(f'{x:.2f}' if x is not None else 'n/a' for x in vals)}")
        json.dump(dict(primary=status, per_seed=r), open(os.path.join(TAB, 'v6E4_schedule.json'), 'w'), indent=1, default=str)
    return L


IMPROVE_ARMS = OrderedDict([('aug_p08', 'I3a'), ('aug_g3', 'I3b'), ('aug_wa', 'I1'), ('aug_rc', 'I2')])   # simplest first
IMPROVE_SIMPLICITY = {'aug_p08': 0, 'aug_g3': 0, 'aug_wa': 1, 'aug_rc': 2}
IMPROVE_SEEN = [('BUSI', 'BUSI'), ('Kvasir', 'Kvasir'), ('COVID19', 'COVID19')]


VAL_REFERENCE = {   # validation DSC x100 of the evaluated checkpoint, original B1 runs recovered 2026-10-22 (validation_metrics.json)
    ('BUSI', 'aug', 42): 79.46, ('BUSI', 'aug', 1234): 79.34, ('Kvasir', 'aug', 42): 91.85, ('Kvasir', 'aug', 1234): 91.80}


def val_score(source, variant, seed):
    """Validation DSC x100 of the checkpoint a train run evaluates (recomputed value in validation_metrics.json), or the table."""
    R = RUNS[(RUNS['mode'] == 'train') & (RUNS.dataset == source) & (RUNS.model_variant == variant) & (RUNS.seed == seed)]
    for _, r in R.iterrows():
        p = os.path.join(r['_dir'], 'validation_metrics.json')
        if os.path.isfile(p):
            return 100 * float(json.load(open(p))['recomputed_from_checkpoint']['val_dsc'])
    return VAL_REFERENCE.get((source, variant, seed))


def _ref_with_rerun(fn, ref, *args):
    """Reference value; for B1 ('aug') the rerun 'aug_r' of the same seed replaces a missing original (revision 2026-10-22 c)."""
    v = fn(*args[:1], ref, *args[1:])
    return fn(*args[:1], 'aug_r', *args[1:]) if (v is None and ref == 'aug') else v


def improve_score(arm, ref, seed):
    """S = 1/2 mean(source-validation deltas) + 1/2 delta CVC-ClinicDB-dev (amendment 2026-10-22 b, revision c); None if the
    validation part is incomplete. Returns (S, deltas)."""
    d = {}
    for t, src in IMPROVE_SEEN:
        a, b = val_score(src, arm, seed), _ref_with_rerun(val_score, ref, src, seed)
        d[t] = None if a is None or b is None else a - b
    a = ref_score('CVC-ClinicDB-dev', arm, seed, train_dataset='Kvasir')
    b = ref_score('CVC-ClinicDB-dev', ref, seed, train_dataset='Kvasir')
    if b is None and ref == 'aug':
        b = ref_score('CVC-ClinicDB-dev', 'aug_r', seed, train_dataset='Kvasir')
    d['CVC-ClinicDB-dev'] = None if a is None or b is None else a - b
    if any(d[t] is None for t, _ in IMPROVE_SEEN):
        return None, d
    seen = float(np.mean([d[t] for t, _ in IMPROVE_SEEN]))
    return (seen if d['CVC-ClinicDB-dev'] is None else 0.5 * seen + 0.5 * d['CVC-ClinicDB-dev']), d


def v6_improvement_report():
    V = set(RUNS.model_variant)
    arms = [a for a in IMPROVE_ARMS if a in V]
    if not arms and 'madgnet_wa' not in V:
        return []
    L = ['', '[V6-I] IMPROVEMENT ARMS I1-I3 (Thesis/WavDisNet_Pilot_Plan.md, amendment 2026-10-22 b; rules fixed before any I-run)',
         '  S = 1/2 mean(delta VAL BUSI, Kvasir, COVID19) + 1/2 delta CVC-ClinicDB-dev vs B1 of the same seed (revision 2026-10-22 c); '
         'VAL = validation DSC of the evaluated checkpoint; B1 = original run, else its rerun aug_r',
         '  screening (seed 42): PASS if S >= +0.5, every VAL delta >= -1.0 and delta ClinicDB-dev >= -0.5; SELECT the highest S '
         '(within 0.3: simpler wins, I3 < I1 < I2); confirmation (seeds 1234, 2024): mean S over 3 seeds >= +0.5 and S > 0 in >= 2/3 '
         'seeds; I1 also needs mean S(I1 vs madgnet_wa) >= +1.0. Seen tests and the six previously used unseen sets: reported only.',
         '  known limitation (accepted): a best-validation checkpoint\'s VAL is a maximum over epochs; I1 is evaluated as one averaged model',
         '  deviation (amendment 2026-10-24): the seed-42 screening ran before the E3 block was applied -> EXPLORATORY; only the '
         'aug_g3 confirmation may follow, under the stricter dual-reference rule [V6-I.3]']
    res = {}
    L.append('  [V6-I.1] screening, seed 42 (DSC points vs B1)')
    for a in arms:
        S, d = improve_score(a, 'aug', 42)
        if S is None:
            L.append(f'    {IMPROVE_ARMS[a]:4s} {a:8s} INCOMPLETE')
            continue
        ok = S >= 0.5 and all(d[t] >= -1.0 for t, _ in IMPROVE_SEEN) and (d['CVC-ClinicDB-dev'] is None or d['CVC-ClinicDB-dev'] >= -0.5)
        res[a] = dict(S=S, d=d, passed=ok)
        L.append(f"    {IMPROVE_ARMS[a]:4s} {a:8s} S {_f(S)} | VAL BUSI {_f(d['BUSI'])}, Kvasir {_f(d['Kvasir'])}, COVID19 {_f(d['COVID19'])} | "
                 f"ClinicDB-dev {_f(d['CVC-ClinicDB-dev']) if d['CVC-ClinicDB-dev'] is not None else 'n/a (seen term only)'} | "
                 f"{'PASS' if ok else 'not passed'}")
    passing = [a for a in res if res[a]['passed']]
    pick = None
    if passing:
        best = max(res[a]['S'] for a in passing)
        near = [a for a in passing if res[a]['S'] >= best - 0.3 - 1e-9]      # "within 0.3" inclusive (float tolerance)
        pick = sorted(near, key=lambda a: (IMPROVE_SIMPLICITY[a], -res[a]['S']))[0]
    if len(res) == len(IMPROVE_ARMS):
        L.append(f"  [V6-I.2] selection (rule only): {('SELECTED ' + pick + ' (' + IMPROVE_ARMS[pick] + ')') if pick else 'NO ARM PASSES - B1 stays the recipe'}")
        if pick:
            L.append(f"    next (pre-declared): {pick} on seeds 1234 and 2024 (BUSI, Kvasir, COVID19)"
                     + (' + madgnet_wa on seeds 42, 1234, 2024' if pick == 'aug_wa' else ''))
    else:
        L.append(f'  [V6-I.2] selection: INCOMPLETE ({len(res)} of {len(IMPROVE_ARMS)} arms screened)')
    conf, CL = {}, []

    def _rule(Ss):
        return float(np.mean(Ss)) >= 0.5 and sum(x > 0 for x in Ss) >= 2
    for a in arms:
        S1 = [improve_score(a, 'aug', s)[0] for s in CONFIRM_SEEDS]      # R1: original B1, rerun where the original is missing
        S2 = [improve_score(a, 'aug_r', s)[0] for s in CONFIRM_SEEDS]    # R2: B1 rerun aug_r (amendment 2026-10-24)
        if sum(x is not None for x in S1) < 2:
            continue                                                       # screened only: no confirmation line
        ok = None
        line = f"    {IMPROVE_ARMS[a]:4s} {a:8s} R1 (original B1) S per seed {', '.join(_f(x) for x in S1)}"
        if all(x is not None for x in S1):
            line += f" | mean {_f(float(np.mean(S1)))} -> {'holds' if _rule(S1) else 'fails'}"
        line += f"\n    {'':4s} {'':8s} R2 (B1 rerun)    S per seed {', '.join(_f(x) for x in S2)}"
        if all(x is not None for x in S2):
            line += f" | mean {_f(float(np.mean(S2)))} -> {'holds' if _rule(S2) else 'fails'}"
        if all(x is not None for x in S1 + S2):
            ok = _rule(S1) and _rule(S2)
        if a == 'aug_wa' and ok is not None:
            Sc = [improve_score('aug_wa', 'madgnet_wa', s)[0] for s in CONFIRM_SEEDS]
            if all(x is not None for x in Sc):
                ok = ok and float(np.mean(Sc)) >= 1.0
                line += f" | vs madgnet_wa {', '.join(_f(x) for x in Sc)} (mean {_f(float(np.mean(Sc)))}, needs >= +1.0)"
            else:
                ok, line = None, line + ' | madgnet_wa control INCOMPLETE'
        conf[a] = dict(R1=S1, R2=S2, confirmed=ok)
        CL.append(line + f"\n    {'':4s} {'':8s} outcome: {'CONFIRMED' if ok else ('INCOMPLETE' if ok is None else 'NOT CONFIRMED - B1 stays the recipe')}")
    if CL:
        L.append('  [V6-I.3] confirmation (amendment 2026-10-24, rule only): CONFIRMED only if mean S over seeds 42/1234/2024 >= +0.5 '
                 'and S > 0 in >= 2/3 seeds against BOTH R1 (original B1; rerun where missing) and R2 (B1 rerun aug_r of the same seed)')
        L += CL
    nul = [improve_score('aug_r', 'aug', s)[0] if val_score('BUSI', 'aug', s) is not None else None   # n/a without an original
           for s in CONFIRM_SEEDS]
    if any(x is not None for x in nul):
        L.append(f"  [V6-I.3b] no-change arm (B1 rerun aug_r vs original B1; descriptive noise reference, COVID19 VAL term 0 by "
                 f"construction): S per seed {', '.join(_f(x) for x in nul)}")
    L.append('  [V6-I.4] seen tests and previously used unseen sets (descriptive only; never used for selection): arm - B1 | arm - MADGNet, seed 42')
    for a in arms:
        parts = []
        for t, src in (('BUSI', 'BUSI'), ('Kvasir', 'Kvasir'), ('COVID19', 'COVID19'), ('STU', 'BUSI'), ('CVC-ColonDB', 'Kvasir'),
                       ('ETIS', 'Kvasir'), ('CVC-300', 'Kvasir'), ('COVID19_2', 'COVID19')):
            x, b1, m = (ref_score(t, v, 42, train_dataset=src) for v in (a, 'aug', 'madgnet'))
            if x is not None:
                parts.append(f"{t} {_f(None if b1 is None else x - b1)} | {_f(None if m is None else x - m)}")
        if parts:
            L.append(f"    {a:8s} " + '; '.join(parts))
    multi = [a for a in conf]
    if multi:
        L.append('  [V6-I.5] seed-mean deltas over the seeds present (descriptive only; never used for the decision): arm - B1 | arm - MADGNet [n seeds]')
        for a in multi:
            parts = []
            for t, src in (('BUSI', 'BUSI'), ('Kvasir', 'Kvasir'), ('COVID19', 'COVID19'), ('STU', 'BUSI'), ('CVC-ColonDB', 'Kvasir'),
                           ('ETIS', 'Kvasir'), ('CVC-300', 'Kvasir'), ('COVID19_2', 'COVID19')):
                db, dm = [], []
                for s in CONFIRM_SEEDS:
                    x, b1, m = (ref_score(t, v, s, train_dataset=src) for v in (a, 'aug', 'madgnet'))
                    if x is not None and b1 is not None:
                        db.append(x - b1)
                    if x is not None and m is not None:
                        dm.append(x - m)
                if db or dm:
                    parts.append(f"{t} {_f(float(np.mean(db)) if db else None)} | {_f(float(np.mean(dm)) if dm else None)} [{max(len(db), len(dm))}]")
            L.append(f"    {a:8s} " + '; '.join(parts))
    json.dump(dict(screening={a: {k: v for k, v in r.items()} for a, r in res.items()}, selected=pick, confirmation=conf,
                   no_change_arm=nul),
              open(os.path.join(TAB, 'v6I_improvement.json'), 'w'), indent=1, default=str)
    return L


ADCT_RULE = ('ADVANCES only if, against BOTH B1 references (R1 = original B1, R2 = B1 rerun aug_r of the same seed), mean M(adct_aug '
             '- B1) over seeds 42/1234/2024 >= +1.0 and M > 0 in >= 2/3 seeds, and mean delta CVC-ClinicDB-dev vs R2 >= -0.5; '
             'otherwise KILLED (adaptive DCT not added; negative result). ADVANCES does not change the frozen B1 recipe.')


def _clinic_deltas(arm, ref, seeds):
    out = []
    for s in seeds:
        a = ref_score('CVC-ClinicDB-dev', arm, s, train_dataset='Kvasir')
        b = ref_score('CVC-ClinicDB-dev', ref, s, train_dataset='Kvasir')
        out.append(None if a is None or b is None else a - b)
    return out


def v6_adct_report():
    """F1 adaptive-DCT screening (amendment 2026-10-25 e)."""
    V = set(RUNS.model_variant)
    if not {'adct', 'adct_aug'} & V:
        return []
    L = ['', '[V6-F] ADAPTIVE-DCT SCREENING F1 (Thesis/WavDisNet_Pilot_Plan.md, amendment 2026-10-25 e; rules fixed before any adct run)',
         "  adct = MADGNet + content-adaptive DCT selection in all MFCA blocks (MI diversity loss, the authors' settings); adct_aug = "
         'adct + the frozen B1 augmentation', '  endpoint M = 1/2 [dSTU + 1/2 (dCVC-ColonDB + dETIS)], DSC points, paired by seed; '
         'sources BUSI + Kvasir', f'  rule: {ADCT_RULE}', '  [V6-F.1] adct_aug - B1 per seed (DSC points)']
    res, complete, holds = {}, True, []
    for ref, lbl in (('aug', 'R1 original B1'), ('aug_r', 'R2 B1 rerun')):
        D = pilot_seed_table('adct_aug', ref, CONFIRM_SEEDS)
        L += [f'   {lbl}'] + _delta_lines('adct_aug', D, ref)
        Dc = D[D.complete] if len(D) else D
        if len(Dc) < len(CONFIRM_SEEDS):
            complete = False
            L.append(f'    {lbl}: INCOMPLETE ({len(Dc)} of {len(CONFIRM_SEEDS)} seeds)')
            continue
        m, npos = float(Dc.M.mean()), int((Dc.M > 0).sum())
        ok = m >= 1.0 and npos >= 2
        holds.append(ok)
        res[ref] = dict(M=[float(x) for x in Dc.M], mean=m, positive=npos, holds=ok)
        L.append(f"    {lbl}: mean M {_f(m)}, M > 0 in {npos}/{len(Dc)} seeds -> {'holds' if ok else 'fails'}")
    cd = _clinic_deltas('adct_aug', 'aug_r', CONFIRM_SEEDS)
    cdd = [x for x in cd if x is not None]
    c_ok = len(cdd) == len(CONFIRM_SEEDS) and float(np.mean(cdd)) >= -0.5
    c_failed = len(cdd) == len(CONFIRM_SEEDS) and not c_ok
    complete &= len(cdd) == len(CONFIRM_SEEDS)
    L.append(f"    CVC-ClinicDB-dev adct_aug - aug_r per seed {', '.join(_f(x) for x in cd)}"
             + (f" | mean {_f(float(np.mean(cdd)))} -> {'holds' if c_ok else 'fails'} (needs >= -0.5)" if cdd else ''))
    # amendment 2026-10-25 e: INCOMPLETE only if one of the 12 screening runs is missing; a complete reference that fails
    # already decides KILLED (ADVANCES needs every condition), missing reference runs then do not matter
    T12 = RUNS[RUNS['mode'] == 'train']
    runs_missing = [(src, a, s) for a in ('adct', 'adct_aug') for src in PILOT_TARGETS for s in CONFIRM_SEEDS
                    if not len(T12[(T12.dataset == src) & (T12.model_variant == a) & (T12.seed == s)])]
    status = ('INCOMPLETE (missing screening runs: ' + ', '.join(f'{src}/{a}/s{s}' for src, a, s in runs_missing) + ')' if runs_missing else
              'KILLED - adaptive DCT is not added to the method; reported as a negative result'
              + ('' if complete else ' (decided by the complete references; missing reference runs cannot change it)')
              if (False in holds or c_failed) else
              'ADVANCES (optional third arm for the final validation; supervisor decision)' if complete and c_ok else
              'INCOMPLETE (reference runs missing: attach the session that holds the B1 reruns aug_r)')
    L.append(f'  [V6-F.2] outcome (rule only): {status}')
    L.append('  [V6-F.3] secondary (descriptive, never a decision)')
    for arm, ref, lbl in (('adct', 'madgnet', 'adct - MADGNet: does the adaptive module itself help SSDG?'),
                          ('adct_aug', 'adct', 'adct_aug - adct: B1 on the adaptive host'),
                          ('aug', 'madgnet', 'B1 - MADGNet: B1 on the official host (same seeds, for comparison)'),
                          ('aug_r', 'aug', 'no-change arm: B1 rerun - original B1 (noise reference)')):
        if arm not in V and arm != 'aug':
            continue
        D = pilot_seed_table(arm, ref, CONFIRM_SEEDS)
        D = D[D[['STU', 'CVC-ColonDB', 'ETIS']].notna().any(axis=1)] if len(D) else D
        if len(D):
            L += [f'   {lbl}'] + _delta_lines(arm, D, ref)
    for arm in ('adct', 'adct_aug', 'aug_r', 'aug'):
        vals = [ref_score('CVC-ClinicDB-dev', arm, s, train_dataset='Kvasir') for s in CONFIRM_SEEDS]
        if any(v is not None for v in vals):
            L.append(f"    CVC-ClinicDB-dev {arm:9s} per seed {', '.join('n/a' if v is None else f'{v:.2f}' for v in vals)}")
    rows = []
    for _, r in RUNS[RUNS.model_variant.isin(['adct', 'adct_aug'])].iterrows():
        p = os.path.join(r['_dir'], 'tables', 'v6_routing_statistics.csv')
        if os.path.isfile(p):
            R = pd.read_csv(p)
            rows.append(dict(variant=r.model_variant, source=r.train_dataset, dataset=r.dataset, seed=int(r.seed),
                             max_weight=float(R.max_weight.mean()), entropy=float(R.entropy.mean()),
                             istd=float(R.intersample_std.mean()), bands=float(R.unique_dominant.mean()),
                             mean_w=[json.loads(x) for x in R.mean_w]))
    if rows:
        Rt = pd.DataFrame(rows)
        js = []
        for _, r in Rt.iterrows():
            s = Rt[(Rt.variant == r.variant) & (Rt.source == r.source) & (Rt.seed == r.seed) & (Rt.dataset == r.source)]
            js.append(float(np.mean([js_divergence(a, b) for a, b in zip(r.mean_w, s.mean_w.iloc[0])])) if len(s) else np.nan)
        Rt['js_vs_source'] = js
        G = Rt.groupby(['variant', 'source', 'dataset']).agg(seeds=('seed', 'nunique'), max_weight=('max_weight', 'mean'),
                                                             entropy=('entropy', 'mean'), istd=('istd', 'mean'),
                                                             bands=('bands', 'mean'), js_vs_source=('js_vs_source', 'mean'))
        L.append(f'  [V6-F.4] routing at T = {ADCT_INFER_T} (means over blocks and seeds; JS = Jensen-Shannon divergence of the mean '
                 'band use vs the source test of the same run)')
        L += ['    ' + l for l in G.round(4).to_string().splitlines()]
        Rt.drop(columns='mean_w').to_csv(os.path.join(TAB, 'v6F_routing.csv'), index=False)
    json.dump(dict(primary=status, refs=res, clinicdb_dev_vs_rerun=cd), open(os.path.join(TAB, 'v6F_adct.json'), 'w'),
              indent=1, default=str)
    return L


# ---------------- final validation (DRAFT Amendment 2026-10-27, approved with the binding conditions of 2026-10-27 d) -------
# Decisions use real runs only: MADGNet = the P1 runs (never the transcribed v5 values), B1 = FINAL_B1 per seed (section 4).
FINAL_SEEDS_ALL = (42, 1234, 2024, 3407, 777)
FINAL_B1 = {42: 'aug_r', 1234: 'aug_r', 2024: 'aug_r', 3407: 'aug', 777: 'aug'}
FINAL_MADGNET = {s: 'madgnet' for s in FINAL_SEEDS_ALL}
FINAL_LOCKED_PRIMARY = [('PolypGen', 'Kvasir'), ('MosMedData', 'COVID19')]      # primary macro (the pre-declared scope)
FINAL_LOCKED_SECONDARY = [('BUS-BRA', 'BUSI')]                                  # separate rule, outside the macro
FINAL_DEV = [('CVC-ColonDB', 'Kvasir'), ('ETIS', 'Kvasir'), ('COVID19_2', 'COVID19')]   # cross-dataset development results
FINAL_LOCKED_NAMES = {t for t, _ in FINAL_LOCKED_PRIMARY + FINAL_LOCKED_SECONDARY}     # unit = units.csv (patients / volumes)
FINAL_INDOMAIN = [('BUSI', 'BUSI')]
FINAL_REPORTED = [('STU', 'BUSI'), ('CVC-300', 'Kvasir'), ('CVC-ClinicDB-dev', 'Kvasir'), ('Kvasir', 'Kvasir'), ('COVID19', 'COVID19')]
FINAL_NOISE_DSC = 2.0            # E3: measured rerun noise on unseen sets 1.3-2.5 DSC
FINAL_BOOT = 10000
COVID19_2_STRATA = dict(q1=0.004145682679063361, q2=0.012770639634986225,      # P0a audit 2026-10-27, fixed before P1
                        counts={'T1_small': 844, 'T2_medium': 844, 'T3_large': 844, 'empty': 2})
B1_PATH_PIPELINES = ('3783b81458f1762e', '7f8194f527410563', '6d9cc4b851f67e23', '1f67840ff304ec6e')   # B1 path unchanged
FINAL_RULES = [
    'per target: delta = mean over the 5 seeds of (B1 - MADGNet) DSC points, paired by seed; 95 % CI = two-level bootstrap '
    '(seeds, then units = patients / volumes where the set has them, else images; 10,000 draws, percentile)',
    '"B1 improves on t" only if delta > 0 and the CI excludes 0; otherwise "no reliable gain" (|delta| < 2.0: also "within the '
    'measured rerun noise")',
    'PRIMARY (locked PolypGen + MosMedData): CONFIRMED if the macro delta > 0 with its CI excluding 0 and delta > 0 on every '
    'locked set; PARTIAL if the macro delta > 0 but a condition fails; NOT CONFIRMED otherwise',
    'BUS-BRA (secondary locked ultrasound set, outside the macro): "B1 improves unseen ultrasound" only if its CI excludes 0',
    'without locked sets: SUPPORTED (development evidence) if the macro delta over CVC-ColonDB, ETIS, COVID19_2 > 0 with its CI '
    'excluding 0 and delta > 0 on at least 2 of 3; these are cross-dataset development results, never confirmatory tests',
    'in-domain ultrasound: delta on the BUSI test > 0 with its CI excluding 0; always labelled in-domain',
    'mechanism (seeds 42 / 1234 / 2024): B1 - B3 (and B1 - C2) > 0 on the mean of CVC-ColonDB and ETIS in >= 2 of 3 seeds',
    'COVID19_2: a CT gain is claimed only in the lesion-size terciles where delta > 0 (all three for an unrestricted claim)']


def _final_pi(ds, src, vmap):
    """Per-image rows of (ds trained on src) for every seed of vmap {seed: variant}, from real runs. -> (frame, missing)."""
    T = RUNS[(RUNS.dataset == ds) & (RUNS.train_dataset == src)]
    frames, missing = [], []
    for s, v in vmap.items():
        R = T[(T.model_variant == v) & (T.seed == s)]
        if not len(R):
            missing.append(f'{v}/s{s}')
            continue
        r = R.iloc[0]
        P = pd.read_csv(os.path.join(r['_dir'], r['per_image_csv']), dtype={'id': str, 'case': str, 'group': str})
        frames.append(P.assign(seed=s))
    return (pd.concat(frames, ignore_index=True) if frames else None), missing


def _two_level(D, unit_codes, n=FINAL_BOOT, seed=0):
    """D: seeds x images matrix of paired differences; unit_codes: unit index of every image. Each draw resamples the seeds and,
    independently, the units (all images of a drawn unit enter); the statistic is the mean over the drawn seeds of the
    image-weighted mean difference. Returns the bootstrap distribution."""
    rng = np.random.default_rng(seed)
    n_s, n_u = D.shape[0], int(unit_codes.max()) + 1
    S = np.zeros((n_s, n_u))
    for k in range(n_s):
        S[k] = np.bincount(unit_codes, weights=D[k], minlength=n_u)
    N = np.bincount(unit_codes, minlength=n_u).astype(float)
    out = np.empty(n)
    for a in range(0, n, 500):
        b = min(n, a + 500)
        W = np.stack([np.bincount(rng.integers(0, n_u, n_u), minlength=n_u) for _ in range(b - a)]).astype(float)
        per_seed = (W @ S.T) / (W @ N)[:, None]
        pick = rng.integers(0, n_s, (b - a, n_s))
        out[a:b] = np.take_along_axis(per_seed, pick, 1).mean(1)
    return out


def final_compare(ds, src, metric='DSC', a_map=None, b_map=None, n=FINAL_BOOT):
    """B1 (a_map) - MADGNet (b_map) on one target. Points x100 for DSC / IoU; HD95 sign flipped (positive = B1 better)."""
    a_map, b_map = a_map or FINAL_B1, b_map or FINAL_MADGNET
    A, ma = _final_pi(ds, src, a_map)
    B, mb = _final_pi(ds, src, b_map)
    out = dict(target=ds, source=src, metric=metric, missing=ma + [f'MADGNet {m}' for m in mb], complete=not ma and not mb)
    if not out['complete']:
        return out
    sc = 100.0 if metric in ('DSC', 'IoU') else (-1.0 if metric in ('HD95', 'MAE') else 1.0)
    pa = A.groupby(['id', 'seed'])[metric].first().unstack('seed')   # keeps images whose value is NaN in every seed (HD95
    pb = B.groupby(['id', 'seed'])[metric].first().unstack('seed')   # of an empty prediction); pivot_table would drop them
    seeds = sorted(a_map)
    if set(pa.index) != set(pb.index):
        out.update(complete=False, missing=['image sets differ between runs'])
        return out
    pb = pb.loc[pa.index]
    D = (pa[seeds].values - pb[seeds].values).T * sc               # seeds x images
    keep = ~np.isnan(D).any(0)
    D = D[:, keep]
    ids = pa.index[keep]
    grp = A.drop_duplicates('id').set_index('id')['group'].reindex(ids)
    unit = 'image'
    if ds in FINAL_LOCKED_NAMES and grp.notna().all() and grp.nunique() < len(grp):   # units.csv of a locked set
        codes, unit = pd.factorize(grp.values)[0], 'patient/volume'
    else:
        codes = np.arange(len(ids))
    boot = _two_level(D, codes, n=n)
    per_seed = D.mean(1)
    out.update(n_images=int(D.shape[1]), n_units=int(codes.max()) + 1, unit=unit, delta=float(per_seed.mean()),
               ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)),
               per_seed={int(s): float(x) for s, x in zip(seeds, per_seed)},
               madgnet=float(np.nanmean(pb.loc[ids, seeds].values) * abs(sc)), b1=float(np.nanmean(pa.loc[ids, seeds].values) * abs(sc)),
               _boot=boot, _unit_diff=pd.Series(D.mean(0), index=ids).groupby(codes).mean().values, _ids=ids, _D=D)
    return out


def final_label(c):
    if not c.get('complete'):
        return 'INCOMPLETE (missing: ' + ', '.join(c['missing']) + ')'
    lab = 'B1 improves' if c['delta'] > 0 and c['ci_low'] > 0 else 'no reliable gain'
    if lab != 'B1 improves' and abs(c['delta']) < FINAL_NOISE_DSC:
        lab += ' (within the measured rerun noise)'
    return lab


def _final_macro(cs):
    boot = np.mean([c['_boot'] for c in cs], axis=0)
    return dict(delta=float(np.mean([c['delta'] for c in cs])), ci_low=float(np.percentile(boot, 2.5)),
                ci_high=float(np.percentile(boot, 97.5)), n_pos=int(sum(c['delta'] > 0 for c in cs)), sets=[c['target'] for c in cs])


def _final_line(role, c):
    if not c.get('complete'):
        return f"    {c['target']:17s} {role:22s} {final_label(c)}"
    ps = ' '.join(f'{x:+.2f}' for x in c['per_seed'].values())
    return (f"    {c['target']:17s} {role:22s} n {c['n_images']:5d} ({c['n_units']} {c['unit']}s) | MADGNet {c['madgnet']:6.2f} B1 "
            f"{c['b1']:6.2f} | delta {c['delta']:+6.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] | per seed {ps} | {final_label(c)}")


def _covid19_2_strata():
    """Lesion-size strata of COVID19_2 recomputed from its masks with the P0a cut-points (must reproduce the P0a counts)."""
    root = globals().get('UNSEEN_ROOT')
    d = os.path.join(root, 'Covid19_LungCT', 'masks') if root else None
    if not d or not os.path.isdir(d):
        return None, 'UNSEEN_ROOT not available in this analysis: strata not computed'
    st = {}
    for f in os.listdir(d):
        m = np.array(Image.open(os.path.join(d, f)).convert('L'))
        if 0 < m.max() <= 1:
            m = m * 255
        fg = float((np.array(Image.fromarray(m.astype(np.uint8)).resize((352, 352), Image.BILINEAR)) >= 128).mean())
        st[os.path.splitext(f)[0]] = ('empty' if fg == 0 else 'T1_small' if fg <= COVID19_2_STRATA['q1'] else
                                      'T2_medium' if fg <= COVID19_2_STRATA['q2'] else 'T3_large')
    ids = set(open(os.path.join(root, 'Covid19_LungCT', 'test.txt')).read().split())
    st = {k: v for k, v in st.items() if k in ids}
    counts = pd.Series(st).value_counts().to_dict()
    if counts != COVID19_2_STRATA['counts']:
        return None, f'strata counts {counts} differ from the P0a audit {COVID19_2_STRATA["counts"]}: not applied'
    return st, None


def _final_protocol_check():
    """P0b reuse criteria (Amendment 2026-10-27 d, f) for the B1 reruns, and the same protocol check for every P1 run."""
    rows = []
    T = RUNS[RUNS['mode'] == 'train']
    allowed = set(B1_PATH_PIPELINES) | {PIPELINE_SHA256[:16]} | {str(p)[:16] for p in FINAL_PIPELINES}
    for src in ('Kvasir', 'COVID19', 'BUSI'):
        prof = next(p for p in DATASET_PROFILES.values() if p['name'] == src)
        for s in FINAL_SEEDS_ALL:
            for v, role in ((FINAL_B1[s], 'B1'), ('madgnet', 'MADGNet')):
                R = T[(T.dataset == src) & (T.model_variant == v) & (T.seed == s)]
                if not len(R):
                    rows.append(dict(source=src, role=role, variant=v, seed=s, run_id=None, result='MISSING', problems='no run'))
                    continue
                r = R.iloc[0]
                probs = []
                cfgp, repp = os.path.join(r['_dir'], 'config.json'), os.path.join(r['_dir'], 'final_run_report.txt')
                c = json.load(open(cfgp)) if os.path.isfile(cfgp) else None
                if c is None:
                    probs.append('config.json missing')
                else:
                    want = dict(seed=s, model_name='madgnet_aug' if role == 'B1' else 'madgnet', epochs=prof['epochs'],
                                image_size=IMAGE_SIZE, multiscale_sizes=MS_SIZES, lr=LR, min_lr=MIN_LR, weight_decay=WEIGHT_DECAY,
                                effective_batch=EFFECTIVE_BATCH, physical_batch=PHYSICAL_BATCH['madgnet'], amp=USE_AMP,
                                split_sha256=prof['sha256'], madgnet_commit=MADGNET_COMMIT,
                                augmentation=dict(hflip=AUG_HFLIP, vflip=AUG_VFLIP, rotation_deg=AUG_ROT_DEG, multiscale=MS_SIZES))
                    probs += [f'{k} {c.get(k)!r} != {w!r}' for k, w in want.items() if json.loads(json.dumps(c.get(k))) != json.loads(json.dumps(w))]
                    if c.get('debug'):
                        probs.append('debug run')
                    v6 = c.get('v6') or {}
                    if role == 'B1':
                        w6 = dict(erm_plus=True, aug_p=AUG_P, aug_gamma=list(AUG_GAMMA), aug_noise_sigma=list(AUG_NOISE_SIGMA),
                                  aug_detail_bands=True, aug_fourier_bands=False, ibp=dict(levels=IBP_LEVELS, detail_gain=list(IBP_DETAIL_GAIN),
                                  contrast=list(IBP_CONTRAST), brightness=list(IBP_BRIGHTNESS), colour=list(IBP_COLOUR)))
                        probs += [f'v6.{k} {v6.get(k)!r} != {w!r}' for k, w in w6.items() if v6.get(k) != w]
                        probs += [f'v6.{k} = {v6.get(k)!r}' for k in ('weight_averaging', 'randconv_after_erm', 'adaptive_dct', 'epochs_override')
                                  if v6.get(k) not in (None, False)]
                        if v6.get('aug_params'):
                            probs.append(f"v6.aug_params {v6.get('aug_params')} (not B1)")
                rep = open(repp, errors='replace').read() if os.path.isfile(repp) else ''
                m = re.search(r'pipeline SHA-256 ([0-9a-f]{16})', rep)
                sha = m.group(1) if m else None
                if role == 'B1' and sha not in allowed:
                    probs.append(f'pipeline {sha} not one with the frozen B1 path {sorted(allowed)}')
                for u in [src] + UNSEEN_FOR_SOURCE.get(src, []):
                    if not len(RUNS[(RUNS.dataset == u) & (RUNS.train_dataset == src) & (RUNS.model_variant == v) & (RUNS.seed == s)]):
                        probs.append(f'no per-image results for {u}')
                if not os.path.isfile(os.path.join(r['_dir'], 'epoch_metrics.csv')):
                    probs.append('epoch_metrics.csv missing')
                rows.append(dict(source=src, role=role, variant=v, seed=s, run_id=r['run_id'], pipeline=sha,
                                 result='PASS' if not probs else 'FAIL', problems='; '.join(probs)))
    return pd.DataFrame(rows)


def v6_final_report():
    if not (RUNS.seed.isin(FINAL_SEEDS).any() or set(RUNS.dataset) & FINAL_LOCKED_NAMES):
        return []                    # no final-validation run in this analysis
    L = ['', '[V6-FV] FINAL VALIDATION (DRAFT Amendment 2026-10-27, approved 2026-10-27 with the binding conditions of Amendment '
         '2026-10-27 d; rules fixed before any final run)',
         '  B1 = aug_r (seeds 42 / 1234 / 2024) + aug (3407 / 777); MADGNet = the final P1 runs only (never the transcribed v5 values)',
         '  wording (condition a): CVC-ColonDB, ETIS and COVID19_2 influenced experimental decisions -> cross-dataset development '
         'results, never untouched or confirmatory tests']
    L += [f'  rule: {r}' for r in FINAL_RULES]
    # FV.0 protocol / P0b
    P = _final_protocol_check()
    P.to_csv(os.path.join(TAB, 'v6FV_protocol_check.csv'), index=False)
    L.append('  [FV.0] protocol check of the final runs (P0b criteria; the B1 pipeline must keep the frozen B1 path)')
    for r in P.itertuples():
        L.append(f'    {r.source:8s} {r.role:7s} {r.variant:8s} s{r.seed:<5} {r.result:7s} {r.run_id or "-"}'
                 + (f' | {r.problems}' if r.problems else '') + (f' | pipeline {r.pipeline}' if isinstance(getattr(r, 'pipeline', None), str) else ''))
    bad = P[P.result == 'FAIL']
    if len(bad):
        L.append(f'    !!! {len(bad)} run(s) fail the protocol check: they must not be used (EXCLUDED_RUN_IDS) and are retrained '
                 'with the frozen code (record in the plan first)')
    # FV.1 per-target results
    groups = [('locked primary', FINAL_LOCKED_PRIMARY), ('locked secondary', FINAL_LOCKED_SECONDARY),
              ('development', FINAL_DEV), ('in-domain', FINAL_INDOMAIN), ('reported', FINAL_REPORTED)]
    C = {}
    L.append('  [FV.1] B1 - MADGNet per target (DSC points; 95 % CI two-level bootstrap; label by rule)')
    for role, items in groups:
        for ds, src in items:
            if role.startswith('locked') and ds not in set(RUNS.dataset):
                L.append(f"    {ds:17s} {role:22s} not evaluated (locked set not part of this analysis)")
                continue
            C[ds] = c = final_compare(ds, src)
            c['role'] = role
            L.append(_final_line(role, c))
    # FV.2 primary outcome
    locked = [C[d] for d, _ in FINAL_LOCKED_PRIMARY if d in C]
    dev = [C[d] for d, _ in FINAL_DEV if d in C]
    out = {}
    L.append('  [FV.2] primary outcome (rule only)')
    if locked:
        if not all(c['complete'] for c in locked):
            out['primary'] = 'INCOMPLETE (locked-set runs missing: ' + '; '.join(f"{c['target']}: {', '.join(c['missing'])}"
                                                                               for c in locked if not c['complete']) + ')'
        else:
            mac = _final_macro(locked)
            ok = mac['delta'] > 0 and mac['ci_low'] > 0 and mac['n_pos'] == len(locked)
            out['primary'] = ('CONFIRMED' if ok else 'PARTIAL' if mac['delta'] > 0 else 'NOT CONFIRMED')
            out['primary_macro'] = mac
            L.append(f"    locked macro over {mac['sets']}: delta {mac['delta']:+.2f} [{mac['ci_low']:+.2f}, {mac['ci_high']:+.2f}], "
                     f"delta > 0 on {mac['n_pos']}/{len(locked)}")
            dropped = [d for d, _ in FINAL_LOCKED_PRIMARY if d not in C]
            if dropped:
                out['primary_sets'] = f'{len(locked)} of {len(FINAL_LOCKED_PRIMARY)} pre-declared locked sets'
                L.append(f'    locked sets NOT in this analysis: {dropped} (dropped only if their check report was not complete by '
                         '2026-11-05; otherwise their evaluation is missing and must be run before any conclusion)')
        L.append(f"    PRIMARY: {out['primary']}" + (f" (over {out['primary_sets']})" if 'primary_sets' in out else ''))
    else:
        L.append('    no locked primary set in this analysis (P3 not run / dropped)')
    if dev and all(c['complete'] for c in dev):
        mac = _final_macro(dev)
        out['development'] = ('SUPPORTED (development evidence)' if mac['delta'] > 0 and mac['ci_low'] > 0 and mac['n_pos'] >= 2
                              else 'NOT SUPPORTED')
        out['development_macro'] = mac
        L.append(f"    development (cross-dataset, not confirmatory) macro over {mac['sets']}: delta {mac['delta']:+.2f} "
                 f"[{mac['ci_low']:+.2f}, {mac['ci_high']:+.2f}], delta > 0 on {mac['n_pos']}/3 -> {out['development']}"
                 + ('' if not locked else ' (secondary: the locked sets decide)'))
    elif dev:
        out['development'] = 'INCOMPLETE'
        L.append('    development macro: INCOMPLETE')
    # FV.3 / FV.4
    for key, ds, txt in (('bus_bra', 'BUS-BRA', '"B1 improves unseen ultrasound"'), ('in_domain', 'BUSI', '"B1 improves in-domain ultrasound segmentation"')):
        if ds in C:
            c = C[ds]
            res = ('INCOMPLETE' if not c['complete'] else 'holds' if c['delta'] > 0 and c['ci_low'] > 0 else 'does not hold')
            out[key] = res
            L.append(f"  [FV.{3 if key == 'bus_bra' else 4}] {ds}: {txt} {res}" + (
                ' (secondary locked set, outside the macro; reported whatever the result)' if key == 'bus_bra' else
                ' (in-domain, never domain generalisation)'))
    # FV.5 mechanism (dataset level, seeds 42 / 1234 / 2024; B3 / C2 may come from the transcribed V6B table, flagged)
    L.append('  [FV.5] mechanism (polyps): B1 (aug_r) - ablation on the mean of CVC-ColonDB and ETIS, per seed')
    _n_tab = len(V5_TABLE_USED)
    for abl, claim in (('aug_nohf', 'the detail bands matter'), ('aug_fourier', 'the Haar basis beats the matched Fourier basis')):
        vals = []
        for s in CONFIRM_SEEDS:
            a = [ds_score(t, 'aug_r', s, train_dataset='Kvasir') for t in ('CVC-ColonDB', 'ETIS')]
            b = [ref_score(t, abl, s, train_dataset='Kvasir') for t in ('CVC-ColonDB', 'ETIS')]
            vals.append(None if None in a + b else float(np.mean(a) - np.mean(b)))
        ct = []
        for s in CONFIRM_SEEDS:
            a, b = ds_score('COVID19_2', 'aug_r', s, train_dataset='COVID19'), ref_score('COVID19_2', abl, s, train_dataset='COVID19')
            ct.append(None if a is None or b is None else a - b)
        done = [v for v in vals if v is not None]
        res = ('INCOMPLETE' if len(done) < len(CONFIRM_SEEDS) else 'holds' if sum(v > 0 for v in done) >= 2 else 'does not hold')
        out[f'mechanism_{abl}'] = res
        L.append(f"    {abl:11s} per seed {', '.join('n/a' if v is None else f'{v:+.2f}' for v in vals)} -> \"{claim}\" {res} | "
                 f"CT (COVID19_2, descriptive) {', '.join('n/a' if v is None else f'{v:+.2f}' for v in ct)}")
    if len(V5_TABLE_USED) > _n_tab:
        L.append(f'    NOTE: {len(V5_TABLE_USED) - _n_tab} ablation values came from the transcribed tables (V6B_REFERENCE)')
    # FV.6 COVID19_2 lesion-size terciles
    if 'COVID19_2' in C and C['COVID19_2'].get('complete'):
        st, err = _covid19_2_strata()
        L.append('  [FV.6] COVID19_2 by lesion size (P0a terciles; 5-seed mean delta, image bootstrap within the stratum)')
        if err:
            L.append(f'    {err}')
        else:
            c = C['COVID19_2']
            lab = np.array([st.get(i, 'missing') for i in c['_ids']])
            pos = []
            for k in ('T1_small', 'T2_medium', 'T3_large', 'empty'):
                msk = lab == k
                if not msk.any():
                    continue
                Dk = c['_D'][:, msk]
                bk = _two_level(Dk, np.arange(Dk.shape[1]), n=2000)
                d = float(Dk.mean(1).mean())
                if k != 'empty':
                    pos.append(d > 0)
                L.append(f'    {k:10s} n {int(msk.sum()):5d} | delta {d:+.2f} [{np.percentile(bk, 2.5):+.2f}, {np.percentile(bk, 97.5):+.2f}]')
            gain = c['delta'] > 0 and c['ci_low'] > 0          # the scope rule limits a claim; it never creates one
            out['covid19_2_terciles'] = (('delta > 0 in all three terciles' if all(pos) else
                                          f'delta > 0 in {sum(pos)} of 3 terciles (report P0a findings)')
                                         + ('' if gain else ' - scope rule only: COVID19_2 shows no reliable gain, so no CT gain is '
                                                            'claimed from it'))
            L.append(f"    -> {out['covid19_2_terciles']}")
    # FV.7 secondary
    L.append('  [FV.7] secondary (reported, no decision)')
    prim = [c for c in dev + locked if c.get('complete')]
    if prim:
        ps = [sps.wilcoxon(c['_unit_diff']).pvalue if np.any(c['_unit_diff'] != 0) else np.nan for c in prim]
        ok = [i for i, p in enumerate(ps) if not np.isnan(p)]
        adj = dict(zip(ok, holm([ps[i] for i in ok]))) if ok else {}
        for i, c in enumerate(prim):
            L.append(f"    Wilcoxon (seed-averaged per {c['unit']}) {c['target']:12s} p {ps[i]:.4g} | Holm p {adj.get(i, np.nan):.4g}")
    for metric in ('IoU', 'HD95'):
        for ds, src in FINAL_LOCKED_PRIMARY + FINAL_LOCKED_SECONDARY + FINAL_DEV + FINAL_INDOMAIN:
            if ds in C and C[ds].get('complete'):
                c = final_compare(ds, src, metric, n=2000)
                if not c.get('complete'):
                    L.append(f"    {metric:4s} {ds:12s} {final_label(c)}")
                    continue
                L.append(f"    {metric:4s} {ds:12s} delta {c['delta']:+.2f} [{c['ci_low']:+.2f}, {c['ci_high']:+.2f}] "
                         f"({'positive = B1 lower HD95' if metric == 'HD95' else 'IoU points'})")
    rep = []
    for src in ('Kvasir', 'COVID19', 'BUSI'):
        for s in (42, 1234, 2024):
            tab = V5_REFERENCE.get((src, 'madgnet', s))
            if tab:
                for ds, (dsc, _) in tab['sets'].items():
                    v = ds_score(ds, 'madgnet', s, train_dataset=src)
                    if v is not None and dsc is not None:
                        rep.append(v - dsc)
    if rep:
        L.append(f'    reproducibility: final MADGNet runs - transcribed v5 MADGNet (same seeds), {len(rep)} set-seed values: mean '
                 f'{np.mean(rep):+.2f}, range [{min(rep):+.2f}, {max(rep):+.2f}] DSC points (check only, never used for decisions)')
    rep = []
    for src in ('Kvasir', 'COVID19', 'BUSI'):
        for s in (42, 1234, 2024):
            tab = V5_REFERENCE.get((src, 'aug', s))
            for ds, (dsc, _) in (tab['sets'].items() if tab else []):
                v = ds_score(ds, 'aug_r', s, train_dataset=src)
                if v is not None and dsc is not None:
                    rep.append(v - dsc)
    if rep:
        L.append(f'    reproducibility: final B1 (aug_r) - original B1 runs of 2026-10-17 / 18 (same seeds, transcribed), {len(rep)} '
                 f'set-seed values: mean {np.mean(rep):+.2f}, range [{min(rep):+.2f}, {max(rep):+.2f}] DSC points (check only)')
    rows = [{k: v for k, v in c.items() if not k.startswith('_')} for c in C.values()]
    pd.DataFrame(rows).to_csv(os.path.join(TAB, 'v6FV_targets.csv'), index=False)
    json.dump(dict(outcomes=out, targets=rows), open(os.path.join(TAB, 'v6FV_final.json'), 'w'), indent=1, default=str)
    return L

# <<< v6
def build_analysis_report():
    L = ['=' * 110, f'CROSS-RUN ANALYSIS ({CODE_VERSION}) - {len(RUNS)} result sets', '=' * 110]
    held = sorted(set(RUNS.dataset) & set(HELDOUT_UNSEEN))
    if held:
        L.append(f'NOTE: held-out domain results present ({held}). Per the 2026-10-05 amendment they must not inform '
                 f'development decisions before the architecture is frozen.')
    L += ['', '[1] RUNS INCLUDED (dataset <- training source: variant [seeds])']
    for (ds, tr, v), G in RUNS.groupby(['dataset', 'train_dataset', 'model_variant']):
        L.append(f'  {ds:13s} <- {tr:13s}: {v:12s} {sorted(int(s) for s in G.seed)}')
    L += ['', '[2] DSC x100: mean (SD over seeds) [n seeds]']
    for split in ('seen', 'unseen'):
        A = AGG[AGG.split == split]
        if not len(A):
            continue
        order = [d for d in (SEEN_ORDER if split == 'seen' else UNSEEN_ORDER) if d in set(A.dataset)]
        L.append(f'  {split.upper()}' + ''.join(f'{d[:11]:>15s}' for d in order) + ('       mean' if split == 'unseen' else ''))
        for v in sorted(set(A.model_variant)):
            cells, means = [], []
            for d in order:
                r = A[(A.dataset == d) & (A.model_variant == v)]
                if len(r):
                    m, s, n = 100 * r.DSC_mean.iloc[0], 100 * r.DSC_std.iloc[0], int(r.n_seeds.iloc[0])
                    cells.append(f"{m:6.2f}({'  -  ' if n < 2 else f'{s:4.2f}'})[{n}]".rjust(15)); means.append(m)
                else:
                    cells.append('-'.rjust(15))
            L.append(f'  {v:12s}' + ''.join(cells) + (f'{np.mean(means):11.2f}' if split == 'unseen' and len(means) == len(order) else ''))
    L += ['', '[3] PAIRED COMPARISON WITH THE BASELINE (variant - MADGNet, same source dataset and seed; DSC points)']
    tr_runs = RUNS[RUNS['mode'] == 'train']
    for (src, seed), G in tr_runs.groupby(['dataset', 'seed']):
        units = [src] + UNSEEN_FOR_SOURCE.get(src, [])
        base = {u: ds_score(u, 'madgnet', seed, train_dataset=src) for u in units}
        L.append(f'  source {src}, seed {seed}:  ' + ' | '.join(f'{u}' for u in units))
        best = None
        for v in sorted(set(G.model_variant)):
            vals = [ds_score(u, v, seed, train_dataset=src) for u in units]
            line = f'    {v:12s}' + ''.join(_num(x, 2, 8) for x in vals)
            if v != 'madgnet' and all(b is not None for b in base.values()) and all(x is not None for x in vals):
                d = [x - base[u] for x, u in zip(vals, units)]
                du = d[1:]
                line += '   delta: ' + ' '.join(f'{x:+.2f}' for x in d)
                if du:
                    line += f'  (unseen: {sum(x > 0 for x in du)} improved, {sum(x < 0 for x in du)} degraded, mean {np.mean(du):+.2f})'
                    if best is None or np.mean(du) > best[1]:
                        best = (v, np.mean(du))
            L.append(line)
        if best:
            L.append(f'    strongest variant on this source/seed by mean unseen delta (descriptive only): {best[0]} ({best[1]:+.2f})')
    L += ['', '[4] PRE-DECLARED GATES (rule outcomes only; the scientific verdict is made after reading this report)']
    for g in compute_gates():
        L.append(f"  {g['gate']:14s} {g['result']}")
        L.append(f"  {'':14s} rule: {g['rule']}")
        for d in g['details']:
            L.append(f"  {'':14s} {d}")
    if len(STATS):
        L += ['', '[5] PAIRED TESTS (DSC, existing v5 framework; Holm over all test sets of a comparison)']
        S = STATS[STATS.metric == 'DSC']
        for r in S.itertuples():
            L.append(f'  {r.model_a} vs {r.model_b} | {r.dataset:12s} {r.split:6s} {r.unit:7s} n={r.n_units:<4d} seeds={r.n_seeds} '
                     f'diff {100 * r.mean_diff:+.2f} [{100 * r.ci95_low:+.2f}, {100 * r.ci95_high:+.2f}] '
                     f'p_holm={_num(getattr(r, "wilcoxon_p_holm", np.nan), 4, 6)} r_rb={r.rank_biserial:+.2f} W/L {r.wins}/{r.losses}')
    if ENDPOINTS:
        L += ['', '[6] MACRO ENDPOINTS (DSC points; stratified bootstrap 95% CI)']
        for e in ENDPOINTS:
            L.append(f"  {e['model_a']} vs {e['model_b']} | {e['analysis']:28s} sets={e['n_test_sets']} diff {100 * e['macro_mean_diff']:+.2f} "
                     f"[{100 * e['ci95_low']:+.2f}, {100 * e['ci95_high']:+.2f}] positive {e['sets_positive']}/{e['n_test_sets']}")
    if ROB_SUMMARY is not None and len(ROB_SUMMARY):
        L += ['', '[7] ROBUSTNESS (seen test, definition v2, DSC x100 mean over seeds; diagnostic conditions excluded)']
        L += ['  ' + l for l in ROB_SUMMARY.round(1).to_string().splitlines()]
    if EFF_SUMMARY is not None and len(EFF_SUMMARY):
        L += ['', '[8] EFFICIENCY (inference; measured on the GPU of each run)']
        L += ['  ' + l for l in EFF_SUMMARY.round(2).to_string(index=False).splitlines()]
    # >>> v6
    L += v6_pilot_report()
    L += v6_aug_report()
    L += v6_ablation_report()
    L += v6_randconv_report()
    L += v6_fourier_report()
    L += v6_reliability_report()
    L += v6_improvement_report()
    L += v6_adct_report()
    L += v6_final_report()
    # <<< v6
    L += ['', '[9] WARNINGS AND LIMITATIONS'] + [f'  - {w}' for w in RUN_WARNINGS] + [f'  - {l}' for l in ANALYSIS_LIMITATIONS]
    L.append('=' * 110)
    return L


RUNS = None
REEVAL_RUNS = pd.DataFrame()
ANALYSIS_OUTPUTS = []
STATS, ENDPOINTS, ROB_SUMMARY, EFF_SUMMARY = pd.DataFrame(), [], None, None
if MODE != 'analyze':
    report(16, 'Statistical analysis', 'SKIPPED', f'{MODE} mode (run MODE = "analyze" after the runs are finished)')
else:
    TAB, FIG = os.path.join(RUN_DIR, 'tables'), os.path.join(RUN_DIR, 'figures')
    RUNS = collect_runs(ANALYSIS_RESULTS_DIRS)
    print(f'{len(RUNS)} run summaries:')
    print(RUNS.groupby(['dataset', 'train_dataset', 'model_variant']).seed.apply(lambda s: sorted(s)).to_string())
    RUNS.drop(columns=['_dir']).to_csv(os.path.join(TAB, 'runs_used.csv'), index=False)
    # ---- results tables: mean (std) over seeds of the dataset-level means ----
    _rows = []
    for _, r in RUNS.iterrows():
        P = pd.read_csv(os.path.join(r['_dir'], r['per_image_csv']))
        _rows.append(dict(dataset=r['dataset'], split=r['kind'], train_dataset=r['train_dataset'], model_variant=r['model_variant'],
                          seed=r['seed'], **{m: float(np.nanmean(P[m])) for m in METRIC_COLUMNS}))
    RAW = pd.DataFrame(_rows)
    RAW.to_csv(os.path.join(TAB, 'results_per_seed.csv'), index=False)
    AGG = RAW.groupby(['split', 'dataset', 'model_variant']).agg(
        n_seeds=('seed', 'nunique'), **{f'{m}_mean': (m, 'mean') for m in METRIC_COLUMNS},
        **{f'{m}_std': (m, 'std') for m in METRIC_COLUMNS}).reset_index()
    AGG.to_csv(os.path.join(TAB, 'results_mean_std.csv'), index=False)
    for _m, _sc in (('DSC', 100), ('IoU', 100), ('HD95', 1)):
        _T = AGG.assign(cell=AGG.apply(lambda r: f"{r[f'{_m}_mean'] * _sc:.1f} ({(r[f'{_m}_std'] if r.n_seeds > 1 else float('nan')) * _sc:.1f})", axis=1)
                        ).pivot_table(index='model_variant', columns=['split', 'dataset'], values='cell', aggfunc='first')
        _T.to_csv(os.path.join(TAB, f'table_{_m}.csv'))
        print(f'\n===== {_m}: mean (std over seeds) =====\n{_T.to_string()}')
    _rep = AGG[AGG.model_variant == 'madgnet'][['dataset', 'DSC_mean', 'IoU_mean', 'n_seeds']].copy()
    _rep['DSC_reported'] = _rep.dataset.map(lambda t: REPORTED_MADGNET_DSC_IOU.get(t, (np.nan, np.nan))[0])
    _rep['DSC_reproduced'] = _rep.DSC_mean * 100
    _rep.to_csv(os.path.join(TAB, 'madgnet_reported_vs_reproduced.csv'), index=False)
    # ---- paired statistics + primary endpoint + sensitivity analyses ----
    _variants = set(RUNS.model_variant)
    _frames = [compare_models(a, b, m).assign(question=q) for a, b, q in COMPARISONS for m in ('DSC', 'IoU', 'HD95')
               if a in _variants and b in _variants]
    _frames = [f for f in _frames if len(f)]
    STATS = pd.concat(_frames, ignore_index=True) if _frames else pd.DataFrame()
    if len(STATS):
        STATS.to_csv(os.path.join(TAB, 'statistics_pairwise.csv'), index=False)
        print('\n===== paired comparisons (DSC) =====')
        print(STATS[STATS.metric == 'DSC'][['question', 'dataset', 'split', 'unit', 'n_units', 'n_seeds', 'mean_diff', 'ci95_low',
                                            'ci95_high', 'wilcoxon_p_holm', 'rank_biserial', 'wins', 'losses']].round(4).to_string(index=False))
    ENDPOINTS = []
    for a, b, q in COMPARISONS:
        if a in _variants and b in _variants:
            for _split, _excl in (('unseen', ()), ('seen', ()), ('unseen', ('CVC-300',))):
                e = macro_endpoint(a, b, _split, exclude_datasets=_excl)
                if e:
                    e['analysis'] = 'primary' if (_split == 'unseen' and not _excl) else ('H1-seen' if _split == 'seen' else
                                                                                         'sensitivity: without CVC-300')
                    ENDPOINTS.append(e)
    if ENDPOINTS:
        _E = pd.DataFrame(ENDPOINTS)
        _E.to_csv(os.path.join(TAB, 'primary_endpoint_macro.csv'), index=False)
        print('\n===== macro endpoints (DSC) =====')
        print(_E[['model_a', 'model_b', 'analysis', 'n_test_sets', 'macro_mean_diff', 'ci95_low', 'ci95_high', 'sets_positive']].round(4).to_string(index=False))
        if (_E.analysis == 'primary').any() and _E[_E.analysis == 'primary'].n_test_sets.min() < len(UNSEEN_ORDER):
            warn(f'primary endpoint uses fewer than {len(UNSEEN_ORDER)} unseen test sets (missing runs)')
    _sens = []
    _kv_dup = DATASET_PROFILES['Updated_Kvaisr_seg']['known_test_duplicates']
    for a, b, q in COMPARISONS:
        if a in _variants and b in _variants:
            A, B = per_image('Kvasir', a, _kv_dup), per_image('Kvasir', b, _kv_dup)
            if A is not None and B is not None:
                r = compare_pair(A, B, 'DSC')
                if r:
                    _sens.append(dict(model_a=a, model_b=b, dataset='Kvasir', excluded=_kv_dup, metric='DSC', **r))
    if _sens:
        pd.DataFrame(_sens).to_csv(os.path.join(TAB, 'sensitivity_kvasir_without_known_duplicate.csv'), index=False)
    # ---- robustness ----
    _rb = [pd.read_csv(os.path.join(r['_dir'], r['robustness_csv'])).assign(_source=r['_dir'])
           for _, r in pd.concat([RUNS, REEVAL_RUNS], ignore_index=True).iterrows() if _has(r.get('robustness_csv'))]
    if _rb:
        ROB = pd.concat(_rb, ignore_index=True)
        if 'definition_version' not in ROB:
            ROB['definition_version'] = 1
        ROB['definition_version'] = ROB['definition_version'].fillna(1).astype(int)
        if 'diagnostic' not in ROB:
            ROB['diagnostic'] = False
        _old = ROB[ROB.definition_version < ROBUSTNESS_DEFINITION_VERSION]
        if len(_old):
            warn(f'{_old._source.nunique()} robustness table(s) use definition version 1 (per-channel noise) and are '
                 f'excluded; re-score those checkpoints in evaluate mode on their seen dataset')
        ROB = ROB[(ROB.definition_version == ROBUSTNESS_DEFINITION_VERSION) & ~ROB.diagnostic.fillna(False).astype(bool)]
        ROB = ROB.drop_duplicates(['dataset', 'model_variant', 'seed', 'corruption', 'severity'], keep='last')
        ROB.to_csv(os.path.join(TAB, 'robustness_all_runs.csv'), index=False)
        _ra = ROB.groupby(['dataset', 'model_variant', 'corruption', 'severity']).DSC.agg(['mean', 'std', 'count']).reset_index()
        _ra.to_csv(os.path.join(TAB, 'robustness_mean_std.csv'), index=False)
        ROB_SUMMARY = (_ra.assign(cond=_ra.corruption.str.replace('gaussian_', '') + _ra.severity.astype(str), DSC=100 * _ra['mean'])
                       .pivot_table(index=['dataset', 'model_variant'], columns='cond', values='DSC'))
        for ds, G in _ra.groupby('dataset'):
            _kinds = [c for c in CORRUPTIONS if c not in DIAGNOSTIC_CORRUPTIONS]
            fig, ax = plt.subplots(1, len(_kinds), figsize=(3 * len(_kinds), 2.8), squeeze=False)
            for j, kind in enumerate(_kinds):
                for v, M in G.groupby('model_variant'):
                    clean = M[M.corruption == 'clean']['mean'].mean()
                    s = M[M.corruption == kind].sort_values('severity')
                    ax[0, j].plot([0] + list(s.severity), [clean] + list(s['mean']), marker='o', label=v)
                ax[0, j].set_title(kind); ax[0, j].set_xlabel('severity'); ax[0, j].set_ylabel('DSC')
            ax[0, -1].legend(fontsize=6)
            fig.savefig(os.path.join(FIG, f'robustness__{ds}.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
    # ---- band-shift diagnostic: seen test images vs unseen test images, feature model = reference MADGNet ----
    _bs_rows = []
    for _, tr_run in RUNS[(RUNS['mode'] == 'train') & (RUNS.model_variant == 'madgnet')].sort_values('seed').drop_duplicates('dataset').iterrows():
        if not _has(tr_run.get('band_stats')):
            continue
        Sz = np.load(os.path.join(tr_run['_dir'], tr_run['band_stats']))
        for _, ev in RUNS[(RUNS['mode'] == 'evaluate') & (RUNS.train_run_id == tr_run['run_id'])].iterrows():
            if not _has(ev.get('band_stats')):
                continue
            Uz = np.load(os.path.join(ev['_dir'], ev['band_stats']))
            for k in Sz.files:
                if k == 'ids' or k not in Uz.files:
                    continue
                parts = k.split('__')
                A, B = Sz[k], Uz[k]
                if parts[0] == 'image':
                    d = abs(_cohen_d(A, B)); level, stage, stat = 'image', 'pixels', parts[1]
                else:
                    d = float(np.nanmedian([abs(_cohen_d(A[:, c], B[:, c])) for c in range(A.shape[1])]))
                    level, stage, stat = 'feature', parts[1], parts[2]
                _bs_rows.append(dict(modality=tr_run['modality'], seen=tr_run['dataset'], unseen=ev['dataset'], seed=tr_run['seed'],
                                     level=level, stage=stage, stat=stat, abs_cohen_d=d))
    if _bs_rows:
        BS = pd.DataFrame(_bs_rows)
        BS.to_csv(os.path.join(TAB, 'band_shift_diagnostic.csv'), index=False)
        for (seen, unseen), G in BS.groupby(['seen', 'unseen']):
            P_ = G.pivot_table(index='stage', columns='stat', values='abs_cohen_d', aggfunc='mean')
            fig, ax = plt.subplots(figsize=(4.8, 0.6 + 0.45 * len(P_)))
            im = ax.imshow(P_.values, cmap='viridis'); plt.colorbar(im, ax=ax, label="|Cohen's d|")
            ax.set_xticks(range(P_.shape[1])); ax.set_xticklabels(P_.columns, rotation=45)
            ax.set_yticks(range(P_.shape[0])); ax.set_yticklabels(P_.index)
            for (i, j), v in np.ndenumerate(P_.values):
                ax.text(j, i, f'{v:.2f}', ha='center', va='center', color='w', fontsize=7)
            ax.set_title(f'band statistic shift: {seen} -> {unseen}', fontsize=8)
            fig.savefig(os.path.join(FIG, f'bandshift__{seen}__{unseen}.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
    # ---- efficiency ----
    _ef = [dict(json.load(open(os.path.join(r['_dir'], r['efficiency_json']))), dataset=r['dataset'], seed=r['seed'])
           for _, r in RUNS.iterrows() if _has(r.get('efficiency_json'))]
    if _ef:
        _EF = pd.DataFrame(_ef)
        _EF.to_csv(os.path.join(TAB, 'efficiency_all_runs.csv'), index=False)
        EFF_SUMMARY = _EF.groupby('model_variant').agg(params_M=('params_M', 'first'), GFLOPs=('GFLOPs_inference', 'first'),
                                                       latency_ms=('latency_ms_median', 'mean'), runs=('seed', 'size')).reset_index()
    # ---- per-image DSC distributions ----
    for ds in [d for d in SEEN_ORDER + UNSEEN_ORDER if d in set(RUNS.dataset)]:
        data, labels = [], []
        for v in sorted(set(RUNS[RUNS.dataset == ds].model_variant)):
            P = per_image(ds, v)
            data.append(P.groupby('id').DSC.mean().values); labels.append(v)
        fig, ax = plt.subplots(figsize=(1.2 + 0.8 * len(data), 3))
        ax.boxplot(data, showfliers=False); ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, rotation=45, fontsize=7)
        ax.set_title(ds); ax.set_ylabel('per-image DSC (seed mean)')
        fig.savefig(os.path.join(FIG, f'distribution__{ds}.png'), dpi=200, bbox_inches='tight'); plt.close(fig)
    with open(os.path.join(TAB, 'analysis_limitations.txt'), 'w') as f:
        f.write('\n'.join(ANALYSIS_LIMITATIONS) + '\n')
    print('\nKnown limitations (also in tables/analysis_limitations.txt):')
    for l in ANALYSIS_LIMITATIONS:
        print('  -', l)
    ANALYSIS_REPORT = build_analysis_report()
    with open(os.path.join(TAB, 'analysis_report.txt'), 'w') as f:
        f.write('\n'.join(ANALYSIS_REPORT) + '\n')
    print('\n'.join(ANALYSIS_REPORT))
    ANALYSIS_OUTPUTS = sorted(os.listdir(TAB)) + sorted(os.listdir(FIG))
    report(16, 'Statistical analysis', 'PASS', f'{len(RUNS)} runs, {len(ANALYSIS_OUTPUTS)} output files')

# %%
# ======================================================================================================================
# [17] Results summary and FINAL RUN REPORT
# ======================================================================================================================
begin_step(17, 'Results summary')


def _rel(folder, path):
    return os.path.relpath(path, folder).replace('\\', '/') if path and os.path.exists(path) else None


def write_run_summary(folder, prof=None, data_path=None, **kw):
    prof = prof or DS
    s = dict(format='wavdisnet-v5-run-summary/1', code_version=CODE_VERSION, eval_run_id=RUN_ID, data_path=data_path or DATA_PATH,
             dataset=prof['name'], modality=prof['modality'], kind=prof['kind'], split='test',
             per_image_csv=_rel(folder, os.path.join(folder, 'tables', 'per_image_metrics.csv')),
             band_stats=_rel(folder, os.path.join(folder, 'tables', 'band_stats.npz')),
             robustness_csv=_rel(folder, os.path.join(folder, 'tables', 'robustness.csv')),
             efficiency_json=_rel(folder, os.path.join(folder, 'tables', 'efficiency.json')), **kw)
    with open(os.path.join(folder, 'run_summary.json'), 'w') as f:
        json.dump(s, f, indent=1, default=str)


def _metric_block(summ, indent='  '):
    m = summ['metrics']
    out = [f"{indent}{'metric':18s}{'mean':>9s}{'SD':>9s}{'median':>9s}{'n':>6s}"]
    for k in METRIC_COLUMNS:
        out.append(f"{indent}{k:18s}{m[k]['mean']:9.4f}{m[k]['std']:9.4f}{m[k]['median']:9.4f}{m[k]['n_valid']:6d}")
    if m.get('HD95_nan_images'):
        out.append(f"{indent}(HD95 undefined for {m['HD95_nan_images']} image(s): exactly one of prediction / mask empty)")
    if 'sensitivity_without_known_duplicates' in summ:
        s = summ['sensitivity_without_known_duplicates']
        out.append(f"{indent}without known duplicate(s) {s['excluded_ids']}: n {s['metrics']['n_images']} | DSC "
                   f"{s['metrics']['DSC']['mean']:.4f} | IoU {s['metrics']['IoU']['mean']:.4f}")
    return out


_now = datetime.datetime.now(datetime.timezone.utc)
_lines = ['=' * 110, f'FINAL RUN REPORT - {RUN_ID}', '=' * 110]
if MODE == 'train':
    if TRAINING_COMPLETE:
        write_run_summary(RUN_DIR, mode='train', run_id=RUN_ID, model_variant=MODEL_VARIANT, model_name=MODEL_NAME, seed=SEED,
                          train_dataset=DS['name'], train_run_id=RUN_ID, best_epoch=VAL_METRICS['best_epoch'],
                          best_val_dsc=VAL_METRICS['recorded']['val_dsc'],
                          test_metrics_mean={k: TEST_METRICS['metrics'][k]['mean'] for k in METRIC_COLUMNS})
        for _r in UNSEEN_RESULTS:
            write_run_summary(_r['dir'], prof=_r['profile'], data_path=_r['path'], mode='evaluate', automatic=True,
                              run_id=RUN_ID, model_variant=MODEL_VARIANT, model_name=MODEL_NAME, seed=SEED,
                              train_dataset=DS['name'], train_run_id=RUN_ID, checkpoint=os.path.join(RUN_DIR, 'best_model.pth'),
                              checkpoint_epoch=VAL_METRICS['best_epoch'],
                              test_metrics_mean={k: _r['summary']['metrics'][k]['mean'] for k in METRIC_COLUMNS})
    _vr = json.load(open(os.path.join(RUN_DIR, 'dataset_validation.json')))
    _npass = sum(c['result'] == 'PASS' for c in _vr['checks'])
    _em = pd.read_csv(os.path.join(RUN_DIR, 'epoch_metrics.csv')) if os.path.isfile(os.path.join(RUN_DIR, 'epoch_metrics.csv')) else None
    _cfg = MODEL_ZOO[MODEL_NAME]
    _pert_txt = f"{_cfg['pert']} after {PERT_LAYERS[_cfg['host']]}, p = {PERTURB_P}" if _cfg['pert'] else 'none'
    _lines += ['[A] EXPERIMENT IDENTITY',
               f'  run ID            : {RUN_ID}',
               f"  started / reported: {datetime.datetime.fromtimestamp(NOTEBOOK_START, datetime.timezone.utc):%Y-%m-%d %H:%M:%SZ} / {_now:%Y-%m-%d %H:%M:%SZ}",
               f'  code / protocol   : {CODE_VERSION} | pipeline SHA-256 {PIPELINE_SHA256[:16]} | MADGNet {str(MADGNET_HEAD)[:12]} | '
               f'Experiment Plan §5 + amendment 2026-10-05',
               f"  dataset (source)  : {DS['name']} ({DS['modality']}) | DATA_PATH {DATA_PATH}",
               f"  model             : {MODEL_VARIANT} -> {MODEL_NAME} ({_cfg['role']}) | perturbation {_pert_txt}",
               f'  seed              : {SEED}',
               f"  GPU               : {ENV_INFO['gpu']} (physical GPU {GPU_LABEL}, {DEVICE}) | torch {ENV_INFO['torch']} | CUDA {ENV_INFO['cuda']}",
               f"  checkpoint        : {os.path.join(RUN_DIR, 'best_model.pth')}" + (f" (epoch {VAL_METRICS['best_epoch']})" if VAL_METRICS else ''),
               '', '[B] DATASET',
               f'  train / val / test: {SPLIT_COUNTS.get("train")} / {SPLIT_COUNTS.get("val")} / {SPLIT_COUNTS.get("test")}',
               f"  split verification: {_npass}/{len(_vr['checks'])} checks PASS (split files = Phase-1 SHA-256, no missing / "
               f"duplicate ids, no overlap, every image has a mask" + (', grouping unit disjoint' if DS['grouping'] else '') + ')',
               f"  near-duplicates   : train vs val/test (aHash <= 4/256, informational): {DATA_STATS.get('near_duplicates') or 'none'}"]
    _lines += [f'  limitation        : {_n}' for _n in DS['notes']]
    _lines += [f"  unseen validated  : {t['name']} ({len(t['records'])} images)" for t in UNSEEN_TARGETS]
    _lines += ['', '[C] TRAINING',
               f"  status            : {'complete' if TRAINING_COMPLETE else 'INCOMPLETE (time budget) - resume with RESUME_FROM'}"
               f" | epochs run {TRAIN_STATE['epoch'] if TRAIN_STATE else 0} / {EPOCHS}"]
    if TRAINING_COMPLETE:
        _stop = (f"early stopping after epoch {TRAIN_STATE['epoch']} (patience {PATIENCE}, not before epoch {MIN_EPOCHS})"
                 if TRAIN_STATE['epoch'] < EPOCHS else f'all {EPOCHS} epochs run')
        _lines += [f"  best epoch        : {VAL_METRICS['best_epoch']} | val DSC {VAL_METRICS['recorded']['val_dsc']:.4f} | "
                   f"val IoU {VAL_METRICS['recorded']['val_iou']:.4f} | val loss {VAL_METRICS['recorded']['val_loss']:.4f} "
                   f"(recomputed DSC {VAL_METRICS['recomputed_from_checkpoint']['val_dsc']:.4f})",
                   f'  stopping          : {_stop}']
    _lines += [f'  optimiser / LR    : Adam, lr {LR} -> {MIN_LR} cosine (per epoch), weight decay {WEIGHT_DECAY}' +
               (f" | LR at best epoch {float(_em[_em.epoch == VAL_METRICS['best_epoch']].lr.iloc[0]):.2e}, last epoch "
                f"{float(_em.lr.iloc[-1]):.2e}" if _em is not None and VAL_METRICS else ''),
               f'  batch             : physical {PHYS_BATCH} x accumulation {ACCUM} = effective {PHYS_BATCH * ACCUM} (BatchNorm batch {PHYS_BATCH})',
               f'  input             : {IMAGE_SIZE} px, multi-scale {MS_SIZES}, augmentation h/v flip {AUG_HFLIP}/{AUG_VFLIP}, '
               f'rotation +-{AUG_ROT_DEG} deg',
               f"  loss / AMP        : {RUN_CONFIG.get('loss')} | AMP {USE_AMP}"]
    if TIMING.get('total_epoch_time_s') is not None:
        _lines.append(f"  time              : {TIMING['total_epoch_time_s'] / 3600:.2f} h = train {TIMING['total_train_time_s'] / 3600:.2f} h + "
                      f"validation {TIMING['total_validation_time_s'] / 3600:.2f} h + checkpoints {TIMING['total_checkpoint_time_s'] / 60:.1f} min "
                      f"| mean {TIMING['mean_epoch_time_s']:.0f} s / epoch | process wall {TIMING['notebook_wall_time_s'] / 3600:.2f} h")
    if _em is not None:
        _lines.append(f"  GPU memory        : check {MEMORY_CHECK.get('peak_reserved_fraction', 0):.1%} at {MEMORY_CHECK.get('probe_size')} px | "
                      f"training peak {_em.peak_mem_GB.max():.1f} GB of {MEMORY_CHECK.get('gpu_memory_GB')} GB")
        _step = max(1, len(_em) // 10)
        _pick = sorted(set(list(range(_step, len(_em) + 1, _step)) + [1, len(_em)] +
                           ([VAL_METRICS['best_epoch']] if VAL_METRICS else [])))
        _lines.append('  learning curve    :  epoch  train_loss  val_loss  val_DSC  val_IoU        LR')
        for _e in _pick:
            _r = _em[_em.epoch == _e].iloc[0]
            _lines.append(f"                       {_e:5d}  {_r.train_loss:10.4f}  {_r.val_loss:8.4f}  {_r.val_dsc:7.4f}  {_r.val_iou:7.4f}  "
                          f"{_r.lr:8.2e}" + ('  <- best' if VAL_METRICS and _e == VAL_METRICS['best_epoch'] else ''))
    if TRAINING_COMPLETE:
        _lines += ['', f"[D] SOURCE TEST: {DS['name']} (seen), n = {TEST_METRICS['metrics']['n_images']}"] + _metric_block(TEST_METRICS)
        if TEST_TIMING:
            _lines.append(f"  inference {TEST_TIMING['inference_s']:.1f} s ({TEST_TIMING['inference_ms_per_image']:.1f} ms / image, batch 8, AMP)")
        _lines += ['', f"[E] UNSEEN TEST (source modality {DS['modality']}): "
                   + (', '.join(r['name'] for r in UNSEEN_RESULTS) if UNSEEN_RESULTS else 'none in the protocol for this source')]
        for _r in UNSEEN_RESULTS:
            _lines += [f"  -- {_r['name']} (n = {_r['summary']['metrics']['n_images']}) {_r['path']}"] + _metric_block(_r['summary'], '     ')
            _lines += [f'     limitation: {_n}' for _n in _r['profile']['notes']]
        if UNSEEN_RESULTS:
            _u = sorted(((r['summary']['metrics']['DSC']['mean'], r['summary']['metrics']['IoU']['mean'], r['name']) for r in UNSEEN_RESULTS), reverse=True)
            _lines += [f"  mean over these unseen sets: DSC {np.mean([x[0] for x in _u]):.4f} | IoU {np.mean([x[1] for x in _u]):.4f} "
                       f"({len(_u)} set(s); 7-set macro: see the cross-run analysis)",
                       '  ranking by DSC    : ' + ' > '.join(f'{n} {d:.4f}' for d, _, n in _u),
                       f"  source vs unseen  : source DSC {TEST_METRICS['metrics']['DSC']['mean']:.4f} -> unseen mean "
                       f"{np.mean([x[0] for x in _u]):.4f} (gap {TEST_METRICS['metrics']['DSC']['mean'] - np.mean([x[0] for x in _u]):+.4f})"]
        if ROBUST is not None:
            _rv = ROBUST.pivot_table(index='corruption', columns='severity', values='DSC').round(4)
            _lines += ['', '[F] ROBUSTNESS (seen test, definition v2; gaussian_noise_per_channel = v1 diagnostic, not a result)']
            _lines += ['  ' + l for l in _rv.to_string().splitlines()]
            _fl = robustness_flags(ROBUST)
            _lines += ['  suspicious        : ' + ('none' if not _fl else '')] + [f'    - {x}' for x in _fl]
        if EFFICIENCY:
            _lines += ['', '[G] EFFICIENCY',
                       f"  parameters {EFFICIENCY['params_M']:.2f} M | {EFFICIENCY['GFLOPs_inference']:.1f} GFLOPs at {IMAGE_SIZE} px | "
                       f"latency {EFFICIENCY['latency_ms_median']:.1f} ms (p90 {EFFICIENCY['latency_ms_p90']:.1f}) | peak inference memory "
                       f"{EFFICIENCY['peak_infer_mem_MB']:.0f} MB | {EFFICIENCY['note']}"]
    # >>> v6
    if RUN_CONFIG.get('v6'):
        _c6 = RUN_CONFIG['v6']
        _lines += ['', '[V6] PILOT ARM', f"  components        : BandGate {_c6['gate']} | consistency {_c6['consistency']} | perturbation "
                   f"{MODEL_ZOO[MODEL_NAME]['pert']}", f"  code              : {CODE_VERSION} | v5 reference SHA-256 {V5_REFERENCE_SHA256[:16]}"]
    if RUN_CONFIG.get('debug'):
        _lines += ['', '[DEBUG] VERIFICATION RUN - NOT AN EXPERIMENT ' + json.dumps(RUN_CONFIG['debug'])]
    if TRAINING_COMPLETE and V6_MECH:
        _lines += ['', '[V6-M] MECHANISM DIAGNOSTICS (descriptive)'] + v6_mechanism_lines(V6_MECH)
    # <<< v6
    _lines += ['', '[H] FILES', f'  results directory : {RUN_DIR}',
               f"  checkpoints       : {os.path.join(RUN_DIR, 'best_model.pth')}" +
               (f" ; {os.path.join(RUN_DIR, 'final_model.pth')}" if TRAINING_COMPLETE else f" ; {os.path.join(RUN_DIR, 'last_checkpoint.pth')}")]
elif MODE == 'evaluate':
    _lines += ['Mode              : evaluate', f'Results directory : {RUN_DIR}']
    for _r in EVAL_RESULTS:
        write_run_summary(_r['dir'], mode='evaluate', run_id=_r['run_id'], model_variant=_r['model_variant'],
                          model_name=_r['model_name'], seed=_r['seed'], train_dataset=_r['train_dataset'],
                          train_run_id=_r['run_id'], checkpoint=_r['ck_path'], checkpoint_epoch=_r['epoch'],
                          test_metrics_mean={k: _r['summary']['metrics'][k]['mean'] for k in METRIC_COLUMNS})
    _lines += [f'DATA_PATH         : {DATA_PATH}', f"Dataset           : {DS['name']} ({DS['modality']}, {DS['kind']})",
               f"Test images       : {SPLIT_COUNTS['test']}", f"Device            : {DEVICE} ({ENV_INFO['gpu']})"]
    for _r in EVAL_RESULTS:
        _mm = _r['summary']['metrics']
        _lines.append(f"  {_r['model_variant']:8s} seed {_r['seed']:<5} (trained on {_r['train_dataset']}, epoch {_r['epoch']}): "
                      f"DSC {_mm['DSC']['mean']:.4f} | IoU {_mm['IoU']['mean']:.4f} | HD95 {_mm['HD95']['mean']:.2f} | "
                      f"inference {_r['summary']['timing']['inference_s']:.1f} s")
else:
    _lines += ['Mode              : analyze', f'Results directory : {RUN_DIR}',
               f'Runs analysed     : {len(RUNS) if RUNS is not None else 0}', f'Outputs           : {len(ANALYSIS_OUTPUTS)} files in tables/ and figures/']
if MODE == 'evaluate':
    for _n in DS['notes']:
        _lines.append(f'Dataset note      : {_n}')
_issues = RUN_WARNINGS + [f"step [{k}] {v['name']}: {v['status']} {v['detail']}" for k, v in STEP_STATUS.items()
                          if v['status'] not in ('PASS', 'SKIPPED', 'DONE', 'SAVED')]
_lines.append(('\n[I] WARNINGS / ISSUES: ' if MODE == 'train' else 'Warnings/issues   : ') + ('none' if not _issues else ''))
_lines += [f'  - {i}' for i in _issues]
report(17, 'Results summary', 'PASS', 'final_run_report.txt, run_summary.json, step_status.json')
_lines.append('-' * 100)
for _k, _v in STEP_STATUS.items():
    _lines.append(f'[{_k}] {_v["name"]} '.ljust(46, '.') + f' {_v["status"]}')
_lines.append('=' * 100)
with open(os.path.join(RUN_DIR, 'final_run_report.txt'), 'w') as f:
    f.write('\n'.join(_lines) + '\n')
with open(os.path.join(RUN_DIR, 'step_status.json'), 'w') as f:
    json.dump(dict(steps=STEP_STATUS, warnings=RUN_WARNINGS), f, indent=1)
if MAKE_SUMMARY_ZIP:
    _zip = os.path.join(WORK_DIR, f'results_v5_{RUN_ID}_summary.zip')
    with zipfile.ZipFile(_zip, 'w', zipfile.ZIP_DEFLATED) as z:
        for _root, _dirs, _files in os.walk(RUN_DIR):
            if os.sep + 'predictions' in _root + os.sep:
                continue
            for _fn in _files:
                if not _fn.endswith('.pth'):
                    _p = os.path.join(_root, _fn)
                    z.write(_p, os.path.relpath(_p, os.path.dirname(RUN_DIR)))
    _lines.insert(-1, f'Summary zip       : {_zip} (no .pth, no prediction PNGs)')
print('\n'.join(_lines))
