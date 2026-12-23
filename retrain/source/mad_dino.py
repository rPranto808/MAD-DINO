# ======================================================================================================================
# mad_dino.py — MAD-DINO: training, evaluation and reporting (written by MAD-DINO_Reproducibility_Kaggle.ipynb)
# ======================================================================================================================
"""MAD-DINO (Modality-Agnostic, Domain-Generalizable DINO): a frozen DINOv2 ViT-B/14 encoder, LoRA on the query and value
projections of all 12 blocks (rank 8, alpha 8), and a light convolutional decoder (2,257,313 trainable parameters), trained
with MADGNet's region loss and training protocol.

Provenance. Every reported MAD-DINO run (code name `dino_lora`, W3-) was trained by the study pipeline
`wavdisnet_v6_pipeline.py` with SHA-256 8e403ebc63054da7 (Kvasir-SEG, BUSI, ISIC 2018) or by its fundus version
1efee822cb2061c2, which is 8e403ebc plus the fundus dataset profiles and nothing else. That pipeline is a 5,600-line step
script that also holds every other model of the study. This module keeps only the MAD-DINO code path:
  * functions marked `# [verbatim]` are copied unchanged from that pipeline (checked by validation/test_verbatim.py with the
    Python AST);
  * functions marked `# [adapted]` keep the pipeline's statements in the same order but take their settings from a run
    configuration instead of notebook globals; each says what changed;
  * functions marked `# [new]` add what the notebook needs (configurable datasets, extra metrics, reports).
validation/test_equivalence.py runs this module and the original pipeline side by side (same data, seed and stand-in
encoder) and requires identical training logs, checkpoints and per-image metrics.

Usage (the notebook does this):
    python mad_dino.py train <run_config.json>        one training run (one source dataset, one seed) + its evaluation
    python mad_dino.py evaluate <eval_config.json>    evaluation of finished checkpoints on configured datasets
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')   # needed for deterministic cuBLAS kernels
import sys, json, time, math, random, re, shutil, subprocess, warnings, platform, hashlib, datetime, types, importlib.util
from collections import defaultdict, OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from tqdm import tqdm
from scipy import ndimage as ndi
try:
    import cv2
except ImportError:
    cv2 = None

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)
Image.MAX_IMAGE_PIXELS = None          # ISIC 2018 images reach 6668 x 4459 px; this is not a decompression bomb

MODULE_VERSION = 'mad-dino-repro 1.0 (2026-11-24)'
SOURCE_PIPELINE_SHA256 = '8e403ebc63054da7 (fundus profiles: 1efee822cb2061c2)'   # study pipeline of every MAD-DINO run
ON_KAGGLE = bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE')) or (sys.platform.startswith('linux') and
                                                            os.path.isdir('/kaggle/working'))
PROCESS_START = time.time()

# ---------------------------------------------------------------------------------------------------------------------
# LOCAL TESTS ONLY: MADDINO_STANDIN_MODULE names a file with a small stand-in encoder (`dinov2_backbone`) and a stand-in
# metric class (`BMIS_Metrics_Calculator`), so that the code paths can be tested on a CPU without the 330 MB DINOv2 weights.
# It is refused on Kaggle, and every output of a stand-in run is marked TEST (never a result).
# ---------------------------------------------------------------------------------------------------------------------
STANDIN = os.environ.get('MADDINO_STANDIN_MODULE') or None
STANDIN_MOD = None
if STANDIN:
    if ON_KAGGLE:
        raise RuntimeError('MADDINO_STANDIN_MODULE is a local-test hook and is refused on Kaggle')
    _spec = importlib.util.spec_from_file_location('maddino_standin', STANDIN)
    STANDIN_MOD = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(STANDIN_MOD)
    print(f'*** TEST MODE: stand-in encoder and metric code from {STANDIN}. Nothing produced here is a result. ***',
          flush=True)

# =====================================================================================================================
# 1. Verified protocol (defaults) and pinned code
# =====================================================================================================================
# The defaults below are the settings every reported MAD-DINO run used (run config.json of e.g.
# Kvasir__dino_lora__seed42__20261108-105242Z; pipeline constants). Changing any of them is allowed, but the run is then
# labelled "modified protocol" and is not compared with the recorded results as a reproduction.
PROTOCOL = OrderedDict(
    image_size=352,                      # MADGNet: all images resized to 352 x 352
    multiscale_rates=[0.75, 1.0, 1.25],  # PraNet multi-scale training -> {256, 352, 448}
    effective_batch=16,                  # MADGNet batch size
    physical_batch=8,                    # per micro-batch (2 accumulation steps)
    memory_safety=0.80,                  # the configured batch must keep peak GPU memory <= 80 % (else: error)
    lr=1e-4, min_lr=1e-6, weight_decay=0.0,   # Adam, cosine annealing 1e-4 -> 1e-6, stepped once per epoch
    patience_frac=0.20, min_epoch_frac=0.30,  # early stopping: patience max(10, 20 %), never before 30 % of the epochs
    hflip=0.5, vflip=0.5, rotation_deg=5.0,   # MADGNet augmentation
    amp=True,                            # mixed precision (fp16 autocast + GradScaler)
    num_loader_threads=8,
    eval_batch=8,                        # test / target inference batch (validation uses the physical batch)
    threshold=0.5,                       # prediction threshold (official MADGNet metrics)
    tta='none',                          # test-time augmentation: none in the study ('hflip' / 'hvflip' are options)
    postprocess='none',                  # post-processing: none in the study ('largest_component' is an option)
    lora_rank=8, lora_alpha=8, lora_init_seed=0,
    dino_layers=[2, 5, 8, 11],           # outputs of blocks 3, 6, 9, 12 (final LayerNorm applied)
    dino_patch=14,                       # inputs resized inside the model to the nearest multiple of 14 (352 -> 350)
    decoder=dict(proj=128, fuse=256, detail=[32, 64], head=128))
PROTOCOL_NOTES = {
    'epochs': 'from the dataset profile: colonoscopy 50, all other modalities 100 (override: run config "epochs")',
    'seeds': '42, 1234, 2024, 3407, 777 (five seeds per configuration in the study)',
    'model_selection': 'best validation mean DSC (threshold 0.5, 352 px)'}

DINO_REPO_URL = 'https://github.com/facebookresearch/dinov2.git'   # official code (Apache 2.0), pinned:
DINO_COMMIT = '7764ea0f912e53c92e82eb78a2a1631e92725fc8'
DINO_WEIGHTS_URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth'   # official ViT-B/14 weights
DINO_WEIGHTS_SHA256 = '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'
DINO_ENCODER_PARAMS = 86_580_480
MADGNET_REPO_URL = 'https://github.com/Inha-CVAI/MADGNet.git'     # official metric code (BMIS_Metrics_Calculator)
MADGNET_COMMIT = '4f62578dcaddfe880ecc2f489e5e8b5ab395711c'
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
VERIFIED_COUNTS = dict(total=88_837_793, trainable=2_257_313, decoder=1_962_401, lora=294_912, encoder=86_580_480)
MODEL_VARIANT = MODEL_NAME = 'dino_lora'     # the study's code name of MAD-DINO (kept so checkpoints stay interchangeable)
MODEL_ZOO = {'dino_lora': dict(host='dino', pert=None, lora=True,
                               role='MAD-DINO (v6 W3 C2-): W1 + LoRA (query and value of all 12 blocks, rank 8), '
                                    'pretrained weights frozen')}

# Globals set by apply_protocol() (names as in the study pipeline, so that the verbatim functions read them unchanged)
IMAGE_SIZE = MS_SIZES = EFFECTIVE_BATCH = PHYS_BATCH = ACCUM = MEMORY_SAFETY = None
LR = MIN_LR = WEIGHT_DECAY = PATIENCE_FRAC = MIN_EPOCH_FRAC = None
AUG_HFLIP = AUG_VFLIP = AUG_ROT_DEG = USE_AMP = NUM_LOADER_THREADS = EVAL_BATCH = None
THRESHOLD, TTA, POSTPROCESS = 0.5, 'none', 'none'
DINO_LAYERS, DINO_PATCH, DINO_DEC, DINO_LORA, DINO_LORA_INIT_SEED = (2, 5, 8, 11), 14, None, None, 0
TQDM_MININTERVAL = 5.0
DEBUG_EPOCHS = DEBUG_MAX_STEPS = DEBUG_MAX_EVAL_IMAGES = None     # local tests / smoke runs only (never an experiment)
WORK_DIR = '/kaggle/working' if ON_KAGGLE else os.getcwd()
DINO_REPO_PATH = None            # an existing checkout of the DINOv2 code at DINO_COMMIT (default: cloned into WORK_DIR)
DINO_WEIGHTS_PATH = None         # the official weight file (default: downloaded once into WORK_DIR/dinov2_weights)
MADGNET_REPO_PATH = None         # an existing checkout of the MADGNet code (metrics); default: cloned into WORK_DIR


def apply_protocol(p):                                                                             # [new]
    """Sets the module globals from a protocol dict (defaults: PROTOCOL). Returns the list of deviations."""
    global IMAGE_SIZE, MS_SIZES, EFFECTIVE_BATCH, PHYS_BATCH, ACCUM, MEMORY_SAFETY, LR, MIN_LR, WEIGHT_DECAY
    global PATIENCE_FRAC, MIN_EPOCH_FRAC, AUG_HFLIP, AUG_VFLIP, AUG_ROT_DEG, USE_AMP, NUM_LOADER_THREADS, EVAL_BATCH
    global THRESHOLD, TTA, POSTPROCESS, DINO_LAYERS, DINO_PATCH, DINO_DEC, DINO_LORA, DINO_LORA_INIT_SEED
    q = json.loads(json.dumps(PROTOCOL))
    unknown = sorted(set(p or {}) - set(q))
    if unknown:
        raise ValueError(f'unknown protocol keys {unknown}; known: {list(q)}')
    q.update(p or {})
    IMAGE_SIZE = int(q['image_size'])
    MS_SIZES = sorted(set(int(round(IMAGE_SIZE * r / 32) * 32) for r in q['multiscale_rates']))
    EFFECTIVE_BATCH, PHYS_BATCH = int(q['effective_batch']), int(q['physical_batch'])
    if EFFECTIVE_BATCH % PHYS_BATCH:
        raise ValueError('the physical batch must divide the effective batch')
    ACCUM = EFFECTIVE_BATCH // PHYS_BATCH
    MEMORY_SAFETY = float(q['memory_safety'])
    LR, MIN_LR, WEIGHT_DECAY = float(q['lr']), float(q['min_lr']), float(q['weight_decay'])
    PATIENCE_FRAC, MIN_EPOCH_FRAC = float(q['patience_frac']), float(q['min_epoch_frac'])
    AUG_HFLIP, AUG_VFLIP, AUG_ROT_DEG = float(q['hflip']), float(q['vflip']), float(q['rotation_deg'])
    USE_AMP, NUM_LOADER_THREADS, EVAL_BATCH = bool(q['amp']), int(q['num_loader_threads']), int(q['eval_batch'])
    THRESHOLD, TTA, POSTPROCESS = float(q['threshold']), str(q['tta']), str(q['postprocess'])
    if TTA not in ('none', 'hflip', 'hvflip'):
        raise ValueError(f"tta must be 'none', 'hflip' or 'hvflip', got {TTA!r}")
    if POSTPROCESS not in ('none', 'largest_component'):
        raise ValueError(f"postprocess must be 'none' or 'largest_component', got {POSTPROCESS!r}")
    DINO_LAYERS, DINO_PATCH = tuple(int(i) for i in q['dino_layers']), int(q['dino_patch'])
    DINO_DEC = dict(proj=int(q['decoder']['proj']), fuse=int(q['decoder']['fuse']),
                    detail=tuple(int(i) for i in q['decoder']['detail']), head=int(q['decoder']['head']))
    DINO_LORA = dict(rank=int(q['lora_rank']), alpha=int(q['lora_alpha']), targets=('q', 'v'))
    DINO_LORA_INIT_SEED = int(q['lora_init_seed'])
    return [k for k in PROTOCOL if json.dumps(PROTOCOL[k]) != json.dumps(q[k])]


apply_protocol({})

# =====================================================================================================================
# 2. Environment and determinism
# =====================================================================================================================
CUDA_AVAILABLE = torch.cuda.is_available()
GPU_COUNT = torch.cuda.device_count() if CUDA_AVAILABLE else 0
DEVICE = torch.device('cuda:0' if CUDA_AVAILABLE else 'cpu')


def environment_info():                                                                            # [adapted]
    """The study pipeline's ENV_INFO (step [1]), as a function."""
    gpus = [dict(index=i, name=torch.cuda.get_device_name(i),
                 memory_GB=round(torch.cuda.get_device_properties(i).total_memory / 1024 ** 3, 2)) for i in range(GPU_COUNT)]
    return {'python': platform.python_version(), 'torch': torch.__version__, 'torchvision': torchvision.__version__,
            'numpy': np.__version__, 'pandas': pd.__version__, 'cuda_available': CUDA_AVAILABLE, 'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version() if CUDA_AVAILABLE else None, 'gpu_count': GPU_COUNT, 'gpus': gpus,
            'selected_device': str(DEVICE), 'gpu': gpus[0]['name'] if gpus else 'cpu', 'cpu_count': os.cpu_count(),
            'platform': platform.platform(), 'on_kaggle': ON_KAGGLE,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'module_version': MODULE_VERSION,
            'test_mode_standin': STANDIN}


def seed_everything(seed):                                                                         # [verbatim]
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

RUN_WARNINGS = []


def warn(msg):                                                                                     # [verbatim]
    """Warnings are collected and repeated in the FINAL RUN REPORT."""
    RUN_WARNINGS.append(msg)
    print('WARNING:', msg, flush=True)


STEP_STATUS = OrderedDict()


def report(step, name, status, detail=''):                                                         # [verbatim]
    """One status line per notebook step, e.g. '[4] Dataset validation ........ PASS'."""
    STEP_STATUS[step] = dict(name=name, status=status, detail=detail)
    print(f'[{step}] {name} '.ljust(46, '.') + f' {status}' + (f'   ({detail})' if detail else ''), flush=True)


def _run_git(args):
    return subprocess.run(['git'] + args, capture_output=True, text=True)


def fetch_madgnet_metrics():                                                                       # [adapted]
    """Step [3] of the study pipeline, metric part only: the official MADGNet code at the audited commit (cloned into
    WORK_DIR unless MADGNET_REPO_PATH is given), from which `BMIS_Metrics_Calculator` is imported. MAD-DINO does not use
    the MADGNet model; only its metric definitions (DSC, IoU, weighted F-measure, S-measure, E-measure, MAE)."""
    if STANDIN_MOD is not None:
        return STANDIN_MOD.BMIS_Metrics_Calculator, 'stand-in (TEST)'
    d = MADGNET_REPO_PATH or os.path.join(WORK_DIR, 'MADGNet')
    if not os.path.isdir(os.path.join(d, 'utils')):
        tmp = f'{d}.tmp{os.getpid()}'
        r = _run_git(['clone', '--quiet', MADGNET_REPO_URL, tmp])
        if r.returncode:
            raise RuntimeError(f'git clone of {MADGNET_REPO_URL} failed (Internet ON?): {r.stderr.strip()[:200]}')
        _run_git(['-C', tmp, 'checkout', '--quiet', MADGNET_COMMIT])
        if not os.path.isdir(os.path.join(d, 'utils')):
            os.replace(tmp, d)
    head = _run_git(['-C', d, 'rev-parse', 'HEAD']).stdout.strip() or 'unknown (not a git checkout)'
    if head != MADGNET_COMMIT:
        warn(f'MADGNet code is {head}, audited commit is {MADGNET_COMMIT}')
    if d not in sys.path:
        sys.path.insert(0, d)
    from utils.calculate_metrics import BMIS_Metrics_Calculator
    return BMIS_Metrics_Calculator, head


# =====================================================================================================================
# 3. Datasets: profiles of the study (verbatim), presets of the reported experiments, custom-dataset adapter
# =====================================================================================================================
DATASET_PROFILES = OrderedDict([                                                                    # [verbatim] values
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
LOCKED_PROFILES = OrderedDict([                                                                    # [verbatim] values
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
DATASET_PROFILES.update(LOCKED_PROFILES)
_REFUGE_NOTE = ('REFUGE `train` (400; Zeiss Visucam 500 [I]), split 256 / 64 / 80 stratified by glaucoma label '
                '(default_rng(20261120)); crop = 0.4 x FOV width around the disc centroid + a fixed per-image shift of up to '
                '0.15 x side (records b1 / b2), 512 px.')
_REFUGE_SHA = {'train': 'bb9d2d5b35b863951ea48e2531e88168e335beb161ec5b72b049bbf231cda0b5',
               'val': '7aafc3846977f6cbdc77b6f79ec0a12f66b35e876916dbd0c719d85ef41987ec',
               'test': '6177d3e05f6d998403bf230b84ab6ced33816906defda3622f3d5348656728c7'}
FUNDUS_PROFILES = OrderedDict()                                                                    # [verbatim] values
for _t, _task in (('OD', 'optic disc (disc incl. cup)'), ('OC', 'optic cup')):
    FUNDUS_PROFILES[f'REFUGE_{_t}'] = dict(
        name=f'REFUGE-{_t}', modality='fundus', kind='seen', image_dir='images', mask_dir='masks', color='RGB', epochs=100,
        splits={'train': 'train.txt', 'val': 'val.txt', 'test': 'test.txt'}, counts={'train': 256, 'val': 64, 'test': 80},
        sha256=dict(_REFUGE_SHA), grouping=None, known_test_duplicates=[], notes=[_REFUGE_NOTE, f'Task {_t}: {_task}'])
for _t in ('OD', 'OC'):                                  # the study's order: REFUGEval, DrishtiGS, RIMONEDL; OD then OC
    FUNDUS_PROFILES[f'REFUGEval_{_t}'] = dict(
        name=f'REFUGEval-{_t}', modality='fundus', kind='unseen', image_dir='images', mask_dir='masks', color='RGB',
        epochs=None, splits={'test': 'test.txt'}, counts={'test': 400},
        sha256={'test': '2b5042ffd1b6c3a12f534cc41a08397ab26243c88453babf2664c06f1faf843f'}, grouping=None,
        known_test_duplicates=[], notes=['REFUGE `val` set (400 images, 1940 x 1940, camera not documented here); target of '
                                         'the REFUGE source.'])
for _t in ('OD', 'OC'):
    FUNDUS_PROFILES[f'DrishtiGS_{_t}'] = dict(
        name=f'DrishtiGS-{_t}', modality='fundus', kind='unseen', image_dir='images', mask_dir='masks', color='RGB',
        epochs=None, splits={'test': 'test.txt'}, counts={'test': 101},
        sha256={'test': '189e0ce9a43c19f19b0bc3ee5235e6df1427f16e2ce9a79ec84f08eabad54235'}, grouping=None,
        known_test_duplicates=[], notes=['Drishti-GS1 training + test (101 images, India); soft maps of 4 experts, '
                                         'foreground = >= 2 experts.'])
for _t in ('OD', 'OC'):
    FUNDUS_PROFILES[f'RIMONEDL_{_t}'] = dict(
        name=f'RIMONEDL-{_t}', modality='fundus', kind='unseen', image_dir='images', mask_dir='masks', color='RGB',
        epochs=None, splits={'test': 'test.txt'}, counts={'test': 485},
        sha256={'test': '3e5e0c515bab8835f04e05a6d6783f7291e6b324d701f59769d115279483160f'}, grouping=None,
        known_test_duplicates=[], notes=['RIM-ONE DL (485 images, 3 Spanish hospitals); reference segmentations as provided.'])
DATASET_PROFILES.update(FUNDUS_PROFILES)
VALID_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
MASK_SUFFIXES = ('', '_mask', '_Segmentation', '_segmentation', '_gt', '_lesion')
# REFUGE validation images that overlap the REFUGE training data (fundus record b3): left out of the fundus results
REFUGE_VAL_OVERLAP_IDS = ['V0187', 'V0258', 'V0313', 'V0353']

# The five reported experiments. `root` names the folder that holds the dataset folder (set in the notebook):
# SEEN = WavDisNet_v5_SEEN, UNSEEN = WavDisNet_v5_UNSEEN, LOCKED = the folder holding PolypGen_locked / BUSBRA_locked,
# FUNDUS = WavDisNet_W6_fundus. Targets are evaluated automatically after training, exactly as in the study.
PRESETS = OrderedDict([                                                                            # [new]
    ('kvasir', dict(
        title='Colonoscopy: Kvasir-SEG -> CVC-300, CVC-ColonDB, ETIS, CVC-ClinicDB (development), PolypGen (locked)',
        source=dict(root='SEEN', profile='Updated_Kvaisr_seg'),
        targets=[dict(root='UNSEEN', profile='cvc-300'), dict(root='UNSEEN', profile='CVC-ColonDB'),
                 dict(root='UNSEEN', profile='ETIS-LaribPolypDB'),
                 dict(root='SEEN', profile='cvc/PNG', name='CVC-ClinicDB-dev', splits='all', role='development')],
        locked=[dict(root='LOCKED', profile='PolypGen_locked', role='locked')])),
    ('busi', dict(
        title='Breast ultrasound: BUSI -> STU, BUS-BRA (locked)',
        source=dict(root='SEEN', profile='BUSI_GT_MADG_seen'),
        targets=[dict(root='UNSEEN', profile='STU-Hospital-master')],
        locked=[dict(root='LOCKED', profile='BUSBRA_locked', role='locked')])),
    ('isic2018', dict(
        title='Dermoscopy: ISIC 2018 -> PH2',
        source=dict(root='SEEN', profile='ISIC2018_madgnet'),
        targets=[dict(root='UNSEEN', profile='PH2')], locked=[])),
    ('refuge_od', dict(
        title='Fundus, optic disc: REFUGE train -> REFUGE validation, Drishti-GS1, RIM-ONE DL',
        source=dict(root='FUNDUS', profile='REFUGE_OD'),
        targets=[dict(root='FUNDUS', profile='REFUGEval_OD', reference_exclude_ids=REFUGE_VAL_OVERLAP_IDS),
                 dict(root='FUNDUS', profile='DrishtiGS_OD'), dict(root='FUNDUS', profile='RIMONEDL_OD')], locked=[])),
    ('refuge_oc', dict(
        title='Fundus, optic cup: REFUGE train -> REFUGE validation, Drishti-GS1, RIM-ONE DL',
        source=dict(root='FUNDUS', profile='REFUGE_OC'),
        targets=[dict(root='FUNDUS', profile='REFUGEval_OC', reference_exclude_ids=REFUGE_VAL_OVERLAP_IDS),
                 dict(root='FUNDUS', profile='DrishtiGS_OC'), dict(root='FUNDUS', profile='RIMONEDL_OC')], locked=[])),
])


class DatasetValidationError(RuntimeError):                                                       # [verbatim]
    pass


def sha256_file(path, chunk=1 << 20):                                                             # [verbatim]
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def stem_map(directory):                                                                           # [verbatim]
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


def read_split(path):                                                                              # [verbatim]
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


def custom_profile(spec, run_dir=None):                                                            # [new]
    """Dataset adapter: a profile (same fields as the study profiles) for a dataset the study did not use.

    spec keys (see DATASET_ADAPTER_AND_REPRODUCTION.md):
      name, modality, kind ('seen' = train/val/test, 'unseen' = test only), path (dataset folder)
      layout A (folders): image_dir, mask_dir (relative to path), mask_suffixes (how a mask file name extends the image
               stem, e.g. ['', '_mask']); split files: splits = {'train': 'train.txt', ...} relative to path, or
               auto_split = {'val': 0.1, 'test': 0.1, 'seed': 2026} (seeded random split, written to the run folder)
      layout B (manifest): manifest_csv with columns image, mask[, split][, id][, group] (paths relative to path)
      color: 'RGB' | 'L' (grey, replicated to 3 channels); mask_mode: 'original' (study rule: grey >= 128 after resizing,
             0/1 masks scaled) | 'nonzero' | 'label=K' | 'label>=K' (multi-class masks); epochs (seen datasets)."""
    prof = dict(name=spec['name'], modality=spec.get('modality', 'custom'), kind=spec.get('kind', 'seen'),
                image_dir=spec.get('image_dir', 'images'), mask_dir=spec.get('mask_dir', 'masks'),
                color=spec.get('color', 'RGB'), epochs=spec.get('epochs', 100 if spec.get('kind', 'seen') == 'seen' else None),
                splits=dict(spec.get('splits') or {}), counts=dict(spec.get('counts') or {}), sha256=dict(spec.get('sha256') or {}),
                grouping=None, known_test_duplicates=list(spec.get('known_test_duplicates') or []),
                notes=list(spec.get('notes') or []) + ['custom dataset (adapter): no recorded MAD-DINO result to compare with'],
                custom=True, mask_suffixes=tuple(spec.get('mask_suffixes') or MASK_SUFFIXES),
                mask_mode=spec.get('mask_mode', 'original'), manifest_csv=spec.get('manifest_csv'),
                auto_split=spec.get('auto_split'))
    if prof['color'] not in ('RGB', 'L', 'DSB'):
        raise DatasetValidationError(f"{prof['name']}: color must be 'RGB' or 'L', got {prof['color']!r}")
    if not re.fullmatch(r'original|nonzero|label=\d+|label>=\d+', str(prof['mask_mode'])):
        raise DatasetValidationError(f"{prof['name']}: mask_mode {prof['mask_mode']!r} unknown")
    return prof


def _auto_split(ids, spec, kind):                                                                  # [new]
    if kind != 'seen':
        return {'test': list(ids)}
    a = dict(val=0.1, test=0.1, seed=2026)
    a.update(spec or {})
    rng = np.random.default_rng(int(a['seed']))
    order = [ids[i] for i in rng.permutation(len(ids))]
    n_val, n_test = int(round(a['val'] * len(ids))), int(round(a['test'] * len(ids)))
    return {'val': sorted(order[:n_val]), 'test': sorted(order[n_val:n_val + n_test]), 'train': sorted(order[n_val + n_test:])}


def validate_dataset(data_path, prof, mode, strict=True, run_dir=None, tag=None):                  # [adapted]
    """Fail-loud validation of ONE dataset folder. Returns (records{split: [record]}, rows, fails).
    Adapted from the study's validate_dataset: the profile is passed in (the study found it from the folder name), the
    split-file SHA-256 and count checks can be relaxed (`strict=False`, then reported as INFO), and custom profiles may use
    a manifest CSV or a seeded automatic split. With a study profile and strict=True the checks are the study's."""
    rows, fails = [], []

    def check(name, ok, detail='', info=False):
        rows.append(dict(check=name, result='INFO' if info else ('PASS' if ok else 'FAIL'), detail=detail))
        if not ok and not info:
            fails.append(f'{name}: {detail}')
        return ok

    if not check('dataset folder exists', os.path.isdir(data_path), data_path):
        return None, rows, fails
    check('dataset profile', True, f"{prof['name']} ({prof['modality']}, {prof['kind']})" +
          (' [custom adapter]' if prof.get('custom') else ''))
    if mode == 'train':
        check('dataset can be trained (has train/val/test)', prof['kind'] == 'seen',
              'seen dataset' if prof['kind'] == 'seen' else f"{prof['name']} is a test-only (unseen) dataset")
    suffixes = prof.get('mask_suffixes', MASK_SUFFIXES)
    if prof.get('manifest_csv'):                                         # custom layout B: manifest CSV
        mp = os.path.join(data_path, prof['manifest_csv'])
        if not check('manifest CSV exists', os.path.isfile(mp), mp):
            return None, rows, fails
        man = pd.read_csv(mp, dtype=str).fillna('')
        need = {'image', 'mask'}
        if not check('manifest has columns image, mask', need <= set(man.columns), f'columns {list(man.columns)}'):
            return None, rows, fails
        man['id'] = man['id'] if 'id' in man else [os.path.splitext(os.path.basename(p))[0] for p in man['image']]
        dups = sorted(set(man['id'][man['id'].duplicated()]))
        check('no duplicate ids in the manifest', not dups, f'duplicates: {dups[:5]}')
        miss = [p for p in list(man['image']) + list(man['mask']) if not os.path.isfile(os.path.join(data_path, p))]
        check('every manifest file exists', not miss, f'missing: {miss[:5]}')
        if 'split' in man and man['split'].str.len().gt(0).all():
            ids = {sp: list(man['id'][man['split'] == sp]) for sp in sorted(set(man['split']))}
        else:
            ids = _auto_split(list(man['id']), prof.get('auto_split'), prof['kind'])
            check('automatic split (seeded; not a study split)', True, {k: len(v) for k, v in ids.items()}, info=True)
        byid = {r['id']: r for r in man.to_dict('records')}
        imap = {i: os.path.join(data_path, byid[i]['image']) for i in byid}
        mpath = {i: os.path.join(data_path, byid[i]['mask']) for i in byid}
        group_of = {i: byid[i].get('group') or None for i in byid}
    else:                                                                # study layout / custom layout A
        idir, mdir = os.path.join(data_path, prof['image_dir']), os.path.join(data_path, prof['mask_dir'])
        if not (check('image directory exists', os.path.isdir(idir), idir) & check('mask directory exists', os.path.isdir(mdir), mdir)):
            return None, rows, fails
        im, idup, iother = stem_map(idir)
        mm, mdup, mother = stem_map(mdir)
        check('no duplicate image ids (same stem, two files)', not idup, f'{len(im)} images; duplicates: {idup[:5]}')
        check('no duplicate mask ids', not mdup, f'{len(mm)} masks; duplicates: {mdup[:5]}')
        if iother or mother:
            check('non-image entries ignored', True, f'images dir: {iother[:3]}; masks dir: {mother[:3]}', info=True)
        pairs = {s: next((s + suf for suf in suffixes if s + suf in mm), None) for s in im}
        check('every image has a mask (same stem)', all(pairs.values()), f'without mask: {[s for s, m in pairs.items() if not m][:5]}')
        used = {m for m in pairs.values() if m}
        check('every mask has an image', set(mm) <= used, f'masks without image: {sorted(set(mm) - used)[:5]}')
        ids = {}
        if prof['splits']:
            for sp, rel in prof['splits'].items():
                p = os.path.join(data_path, rel)
                if not check(f'split file {rel} exists', os.path.isfile(p), p):
                    continue
                if prof['sha256'].get(sp):
                    h = sha256_file(p)
                    check(f'split file {rel} = Phase-1 verified version (SHA-256)', h == prof['sha256'][sp] or not strict,
                          f'{h[:16]}... expected {prof["sha256"][sp][:16]}...' + ('' if h == prof['sha256'][sp] else
                                                                                   ' (DIFFERENT: not the study split)'),
                          info=not strict and h != prof['sha256'][sp])
                ids[sp] = read_split(p)
        else:
            ids = _auto_split(sorted(im), prof.get('auto_split'), prof['kind'])
            check('automatic split (seeded; not a study split)', True, {k: len(v) for k, v in ids.items()}, info=True)
        for sp in list(ids):
            dups = sorted({i for i in ids[sp] if ids[sp].count(i) > 1})
            check(f'{sp}: no duplicate ids', not dups, f'duplicates: {dups[:5]}')
            check(f'{sp}: every listed image exists', all(i in im for i in ids[sp]),
                  f'missing: {[i for i in ids[sp] if i not in im][:5]}')
            check(f'{sp}: every listed image has a mask', all(pairs.get(i) for i in ids[sp] if i in im),
                  f'without mask: {[i for i in ids[sp] if i in im and not pairs[i]][:5]}')
            if prof['counts'].get(sp) is not None:
                ok = len(ids[sp]) == prof['counts'][sp]
                check(f'{sp}: count = {prof["counts"][sp]}', ok or not strict, f'found {len(ids[sp])}',
                      info=not strict and not ok)
        imap = {i: os.path.join(idir, im[i]) for i in im}
        mpath = {i: os.path.join(mdir, mm[pairs[i]]) for i in im if pairs.get(i)}
        group_of = {}
    if fails:
        return None, rows, fails
    for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        if a in ids and b in ids:
            ov = set(ids[a]) & set(ids[b])
            check(f'no {a}/{b} overlap', not ov, f'{len(ov)} shared: {sorted(ov)[:5]}')
    listed = set().union(*map(set, ids.values())) if ids else set()
    if not prof.get('manifest_csv'):
        check('every image belongs to a split', set(imap) <= listed, f'not in any split: {sorted(set(imap) - listed)[:5]}',
              info=bool(prof.get('custom')) and not set(imap) <= listed)
    # grouping unit (patients / sequences / near-duplicate groups) must not cross splits
    g = prof.get('grouping')
    if g and g['kind'] == 'patient':
        rx = re.compile(g['regex'])
        group_of = {i: (rx.match(i).group(1) if rx.match(i) else None) for i in listed}
        check('patient id parsed from every file name', all(group_of.values()),
              f'unparsed: {[i for i, v in group_of.items() if not v][:5]}')
    elif g:
        gp = os.path.join(data_path, g['file'])
        if check(f"{g['file']} exists", os.path.isfile(gp), gp):
            check(f"{g['file']} = Phase-1 verified version (SHA-256)", sha256_file(gp) == g['sha256'] or not strict, gp)
            gdf = pd.read_csv(gp, dtype={'id': str})
            group_of = dict(zip(gdf['id'], gdf[g['column']].astype(str)))
            check(f"every image has a {g['kind']}", all(i in group_of for i in listed),
                  f'missing: {[i for i in listed if i not in group_of][:5]}')
    if group_of and any(group_of.values()):
        G = {sp: {group_of.get(i) for i in v} for sp, v in ids.items()}
        shared = {f'{a}&{b}': len(G[a] & G[b]) for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test')) if a in G and b in G}
        check(f"no {(g or {}).get('kind', 'group')} shared between splits", not any(shared.values()),
              f"{ {sp: len(v) for sp, v in G.items()} } groups per split; shared {shared}")
    if fails:
        return None, rows, fails
    if run_dir and (prof.get('custom') or not prof['splits']):              # the split actually used, for reproduction
        sd = os.path.join(run_dir, 'splits', tag or prof['name'])
        os.makedirs(sd, exist_ok=True)
        for sp, v in ids.items():
            open(os.path.join(sd, f'{sp}.txt'), 'w').write('\n'.join(v) + '\n')
    records = {sp: [dict(id=i, img=imap[i], mask=mpath[i], case=(group_of.get(i) if g and g['kind'] == 'patient' else None),
                         group=group_of.get(i), color=prof['color'], mask_mode=prof.get('mask_mode', 'original'))
                    for i in v] for sp, v in ids.items()}
    return records, rows, fails


# =====================================================================================================================
# 4. Loading (RAM cache at 352 px, official order: resize -> augment)
# =====================================================================================================================
CACHE = {}
RECORDS = None


def _load_image(rec):                                                                              # [verbatim]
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


def _load_mask(rec):                                                                               # [adapted]
    """Study rule for mask_mode 'original' (unchanged): grey mask, 0/1 masks scaled to 255; the >= 128 threshold follows
    after resizing in _prep. Added for custom datasets: 'nonzero', 'label=K', 'label>=K' (applied before resizing)."""
    mode = rec.get('mask_mode', 'original')
    if mode == 'original':
        m = np.array(Image.open(rec['mask']).convert('L'))
        if 0 < m.max() <= 1:          # masks stored as 0/1
            m = m * 255
        return Image.fromarray(m.astype(np.uint8))
    raw = np.array(Image.open(rec['mask']))
    if raw.ndim == 3:
        raw = raw[..., 0] if raw.shape[-1] in (3, 4) and (raw[..., :3] == raw[..., :1]).all() else np.array(
            Image.open(rec['mask']).convert('L'))
    if mode == 'nonzero':
        b = raw > 0
    elif mode.startswith('label>='):
        b = raw >= int(mode[7:])
    else:
        b = raw == int(mode[6:])
    return Image.fromarray((b * 255).astype(np.uint8))


def _prep(rec, size):                                                                              # [verbatim]
    img, mask = _load_image(rec), _load_mask(rec)
    orig_img, orig_mask = img.size, mask.size
    img = np.array(img.resize((size, size), Image.BILINEAR))
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, -1)
    mask = (np.array(mask.resize((size, size), Image.BILINEAR)) >= 128).astype(np.uint8)
    return img.transpose(2, 0, 1), mask[None], orig_img, orig_mask


def get_cache(split, size=None, records=None, tag=None):                                           # [verbatim]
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


def _debug_subset(c, split, size, tag):                                                            # [adapted]
    """The study's DEBUG_MAX_EVAL_IMAGES wrapper of get_cache (verification / smoke runs only; never an experiment)."""
    if DEBUG_MAX_EVAL_IMAGES and split != 'train' and not c.get('_debug_subset'):
        n = int(DEBUG_MAX_EVAL_IMAGES)
        c = dict(c, **{k: c[k][:n] for k in ('img', 'mask', 'orig', 'orig_mask', 'ids', 'cases', 'groups', 'recs')
                       if k in c}, _debug_subset=True)
        CACHE[(tag or split, size or IMAGE_SIZE)] = c
    return c


def cache(split, size=None, records=None, tag=None):                                               # [new]
    return _debug_subset(get_cache(split, size, records, tag), split, size, tag)


def _ahash(cache_, k=16):                                                                          # [verbatim] (renamed arg)
    x = F.adaptive_avg_pool2d(cache_['img'].float().mean(1, keepdim=True), k).flatten(1)
    return (x > x.median(dim=1, keepdim=True).values).numpy()


def near_duplicates_within_dataset(max_hamming=4):                                                 # [adapted]
    """Informational: (train image, val/test image) pairs whose 16x16 average hashes differ in <= 4 of 256 bits
    (the Phase-1 audit rule). Nothing is removed."""
    H = _ahash(cache('train'))
    rows = []
    for sp in ('val', 'test'):
        c = cache(sp)
        Hc = _ahash(c)
        for i in range(len(Hc)):
            d = (H != Hc[i]).sum(1)
            j = int(d.argmin())
            if d[j] <= max_hamming:
                rows.append(dict(split=sp, id=c['ids'][i], train_id=cache('train')['ids'][j], hamming=int(d[j])))
    return pd.DataFrame(rows, columns=['split', 'id', 'train_id', 'hamming'])


# =====================================================================================================================
# 5. Model: frozen DINOv2 ViT-B/14 + LoRA (q, v) + light decoder; MADGNet region loss
# =====================================================================================================================
def structure_loss(pred, mask):                                                                    # [verbatim]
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


def _file_sha256(path):                                                                            # [verbatim]
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''):
            h.update(blk)
    return h.hexdigest()


DINO_FOUND = {}                  # filled by dinov2_backbone(): code commit, weights file and its SHA-256


def fetch_dinov2():                                                                                # [new]
    """Clones the pinned DINOv2 code and downloads the official weights once (the notebook calls this before any run, so
    that parallel runs never download at the same time). Returns (code folder, weight file, commit, SHA-256)."""
    root = DINO_REPO_PATH or os.path.join(WORK_DIR, 'dinov2')
    wfile = DINO_WEIGHTS_PATH or os.path.join(WORK_DIR, 'dinov2_weights', os.path.basename(DINO_WEIGHTS_URL))
    os.makedirs(os.path.dirname(wfile), exist_ok=True)
    if not os.path.isdir(os.path.join(root, 'dinov2')):
        tmp = f'{root}.tmp{os.getpid()}'
        subprocess.run(['git', 'clone', '--quiet', DINO_REPO_URL, tmp], check=True)
        subprocess.run(['git', '-C', tmp, 'checkout', '--quiet', DINO_COMMIT], check=True)
        os.replace(tmp, root)
    if not os.path.isfile(wfile):
        torch.hub.download_url_to_file(DINO_WEIGHTS_URL, wfile + '.part', progress=True)
        os.replace(wfile + '.part', wfile)
    head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    sha = _file_sha256(wfile)
    if head != DINO_COMMIT:
        raise RuntimeError(f'DINOv2 code at {root} is {head!r}, the pinned commit is {DINO_COMMIT}')
    if sha != DINO_WEIGHTS_SHA256:
        raise RuntimeError(f'DINOv2 weights {wfile}: SHA-256 {sha}, recorded {DINO_WEIGHTS_SHA256}')
    return root, wfile, head, sha


def dinov2_backbone():                                                                             # [adapted]
    """The official DINOv2 ViT-B/14: code at DINO_COMMIT (cloned once into WORK_DIR, or DINO_REPO_PATH), weights from
    DINO_WEIGHTS_URL (downloaded once, or DINO_WEIGHTS_PATH). Stops if the commit differs, or if the weight file's SHA-256
    differs from the one recorded by the study. Adapted: DINO_WEIGHTS_PATH added; the SHA-256 check is always on."""
    if STANDIN_MOD is not None:
        enc = STANDIN_MOD.dinov2_backbone()
        DINO_FOUND.update(commit='stand-in', weights_file='stand-in', weights_sha256=STANDIN_MOD.STANDIN_SHA256)
        return enc
    root = DINO_REPO_PATH or os.path.join(WORK_DIR, 'dinov2')
    wfile = DINO_WEIGHTS_PATH or os.path.join(WORK_DIR, 'dinov2_weights', os.path.basename(DINO_WEIGHTS_URL))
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
    if sha != DINO_WEIGHTS_SHA256:
        raise RuntimeError(f'DINOv2 weights {wfile}: SHA-256 {sha}, recorded {DINO_WEIGHTS_SHA256}')
    if root not in sys.path:
        sys.path.insert(0, root)
    from dinov2.hub.backbones import dinov2_vitb14
    enc = dinov2_vitb14(pretrained=False)
    enc.load_state_dict(torch.load(wfile, map_location='cpu', weights_only=True), strict=True)
    DINO_FOUND.update(commit=head, weights_file=wfile, weights_sha256=sha)
    return enc


class LoRAQV(nn.Module):                                                                           # [verbatim]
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

    def forward(self, x):
        dq = self.lora_B_q(self.lora_A_q(x)) * self.scale
        dv = self.lora_B_v(self.lora_A_v(x)) * self.scale
        return self.base(x) + torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)


def dino_lora_params(rank=None):                                                                   # [verbatim]
    """W3 C2: LoRA parameters, 12 blocks x (q, v) x (A + B) (checked against the built model by L18)."""
    r = rank or DINO_LORA['rank']
    return 12 * 2 * (r * 768 + 768 * r)


class DinoSegNet(nn.Module):                                                                       # [verbatim]
    """Frozen ViT encoder (an object with get_intermediate_layers, as DINOv2) + the trainable decoder described above."""
    def __init__(self, encoder, weights_sha256, embed_dim=768, enc_scale=1.0, lora_rank=0):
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
                    blk.attn.qkv = LoRAQV(blk.attn.qkv, self.lora_rank, DINO_LORA['alpha'])

    def train(self, mode=True):              # the frozen encoder always stays in eval mode
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x):
        H, W = x.shape[-2:]
        h, w = (max(self.patch, int(round(self.enc_scale * s / self.patch)) * self.patch) for s in (H, W))
        xe = x if (h, w) == (H, W) else F.interpolate(x, size=(h, w), mode='bilinear', align_corners=False)
        if self.lora_rank:                   # W3 C2: gradients reach the LoRA matrices (the pretrained weights stay frozen)
            feats = self.encoder.get_intermediate_layers(xe, n=list(self.layers), reshape=True, norm=True)
        else:
            with torch.no_grad():
                feats = self.encoder.get_intermediate_layers(xe, n=list(self.layers), reshape=True, norm=True)
        f = self.fuse(torch.cat([p(t) for p, t in zip(self.proj, feats)], 1))
        d = self.detail(x)
        f = F.interpolate(f, size=d.shape[-2:], mode='bilinear', align_corners=False)
        y = self.head(torch.cat([f, d], 1))
        return F.interpolate(y, size=(H, W), mode='bilinear', align_corners=False)


class DinoSegModel(nn.Module):                                                                     # [verbatim]
    """SegModel interface (forward, eval_forward, loss) for the DINOv2 host; ImageNet mean / SD input normalisation."""
    def __init__(self, name, pretrained=True):
        super().__init__()
        cfg = MODEL_ZOO[name]
        self.name, self.host, self.perturbers = name, cfg['host'], None
        enc = dinov2_backbone()
        self.net = DinoSegNet(enc, DINO_FOUND['weights_sha256'], enc_scale=cfg.get('enc_scale', 1.0),
                              lora_rank=DINO_LORA['rank'] if cfg.get('lora') else 0)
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


def build_model(name=MODEL_NAME, pretrained=True):                                                 # [adapted]
    """The study's build_model for the DINOv2 host (MAD-DINO only)."""
    return DinoSegModel(name, pretrained)


def count_params(m):                                                                               # [verbatim]
    total = sum(p.numel() for p in m.parameters())
    train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    train_only = sum(p.numel() for n, p in m.named_parameters() if 'cfdm' in n)   # CFDM heads are unused at inference
    return dict(params_M=total / 1e6, trainable_M=train / 1e6, inference_params_M=(total - train_only) / 1e6)


def dino_decoder_params():                                                                         # [verbatim]
    """Trainable parameters of the W decoder, from DINO_DEC (checked against the built model by L16)."""
    c, (d1, d2), k = DINO_DEC, DINO_DEC['detail'], len(DINO_LAYERS)
    bn = lambda n: 2 * n
    return (k * (768 * c['proj'] + c['proj']) + 9 * k * c['proj'] * c['fuse'] + bn(c['fuse']) + 9 * 3 * d1 + bn(d1)
            + 9 * d1 * d2 + bn(d2) + 9 * (c['fuse'] + d2) * c['head'] + bn(c['head']) + c['head'] + 1)


def model_checks(model):                                                                           # [new]
    """Structural checks of a built MAD-DINO (printed by the notebook): parameter counts, trainable set, LoRA layout."""
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    lora = [n for n in names if '.lora_' in n]
    dec = [n for n in names if '.lora_' not in n]
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    n_lora = sum(p.numel() for n, p in model.named_parameters() if '.lora_' in n)
    out = OrderedDict(total=n_all, trainable=n_tr, lora=n_lora, decoder=n_tr - n_lora, lora_tensors=len(lora),
                      trainable_outside_lora_and_decoder=[n for n in dec if n.startswith('net.encoder.')],
                      expected_decoder=dino_decoder_params(), expected_lora=dino_lora_params())
    out['ok'] = (out['decoder'] == out['expected_decoder'] and out['lora'] == out['expected_lora'] and
                 not out['trainable_outside_lora_and_decoder'] and len(lora) == 48)
    return out


def lora_identity_check(model, x):                                                                 # [new]
    """At initialisation (B = 0) the LoRA-wrapped encoder must compute exactly the frozen encoder: max |difference| of the
    four tapped feature maps with LoRA active and with every LoRA path bypassed."""
    enc = model.net.encoder
    wraps = [b.attn.qkv for b in enc.blocks if isinstance(b.attn.qkv, LoRAQV)]
    with torch.no_grad():
        a = enc.get_intermediate_layers(x, n=list(DINO_LAYERS), reshape=True, norm=True)
        for w in wraps:
            w.forward = w.base.forward               # instance attribute: bypasses LoRAQV.forward
        try:
            b = enc.get_intermediate_layers(x, n=list(DINO_LAYERS), reshape=True, norm=True)
        finally:
            for w in wraps:
                del w.forward                        # back to LoRAQV.forward
    return max(float((p - q).abs().max()) for p, q in zip(a, b)), len(wraps)


def self_checks(model, device):                                                                    # [new]
    """Quick structural checks printed by the notebook before any run: parameter counts and the trainable set, the LoRA
    identity at initialisation, output shapes at the three training sizes, a finite loss with gradients only on LoRA and the
    decoder, and an exact checkpoint round trip (model_state -> load_model_state)."""
    out = OrderedDict(structure=model_checks(model))
    model = model.to(device)
    model.eval()
    xs = torch.rand(1, 3, max(DINO_PATCH * 2, 70), max(DINO_PATCH * 2, 70), device=device)
    out['lora_identity_max_abs_diff'], out['lora_wrapped_blocks'] = lora_identity_check(model, xs)
    shapes = {}
    for s in MS_SIZES + ([IMAGE_SIZE] if IMAGE_SIZE not in MS_SIZES else []):
        with torch.no_grad():
            y = model(torch.rand(1, 3, s, s, device=device))
        shapes[s] = list(y.shape)
    out['output_shapes'] = shapes
    out['shapes_ok'] = all(v == [1, 1, s, s] for s, v in shapes.items())
    model.train()
    b = dict(img=torch.rand(2, 3, 256, 256, device=device), mask=(torch.rand(2, 1, 256, 256, device=device) > 0.7).float())
    loss, _ = model.loss(model(b['img']), b)
    loss.backward()
    with_grad = [n for n, p in model.named_parameters() if p.grad is not None]
    out['loss_finite'] = bool(torch.isfinite(loss))
    out['gradients_only_on_lora_and_decoder'] = all(('.lora_' in n) or not n.startswith('net.encoder.') for n in with_grad)
    model.zero_grad(set_to_none=True)
    model.eval()
    st = {k: v.detach().clone() for k, v in model_state(model).items()}
    load_model_state(model, st)
    out['checkpoint_round_trip_exact'] = all(torch.equal(st[k], v) for k, v in model_state(model).items())
    out['ok'] = bool(out['structure']['ok'] and out['lora_identity_max_abs_diff'] == 0.0 and out['lora_wrapped_blocks'] == 12
                     and out['shapes_ok'] and out['loss_finite'] and out['gradients_only_on_lora_and_decoder']
                     and out['checkpoint_round_trip_exact'])
    return out


# =====================================================================================================================
# 6. GPU augmentation (MADGNet protocol) and checkpoints
# =====================================================================================================================
def gpu_augment(batch, gen):                                                                       # [verbatim]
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


def rescale_batch(batch, size):                                                                    # [verbatim]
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


def model_state(model):                                                                            # [adapted]
    """W host: model.state_dict() without the frozen encoder (rebuilt from the official weights; their SHA-256 is part of
    the state); the LoRA matrices are kept. (The study's v5 wrapper also dropped MADGNet's DCT buffers; none exist here.)"""
    st = model.state_dict()
    return {k: v for k, v in st.items() if not k.startswith('net.encoder.') or '.lora_' in k}


def load_model_state(model, state):                                                                # [adapted]
    """The study's load_model_state for the DINOv2 host (refuses a checkpoint trained on other encoder weights)."""
    if not torch.equal(state['net.encoder_sha256'].cpu(), model.net.encoder_sha256.cpu()):
        raise RuntimeError('checkpoint was trained on DINOv2 weights with SHA-256 '
                           f"{bytes(state['net.encoder_sha256'].tolist()).hex()}, this model has "
                           f'{bytes(model.net.encoder_sha256.tolist()).hex()}')
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.startswith('net.encoder.') or '.lora_' in k]
    if bad or unexpected:
        raise RuntimeError(f'checkpoint does not match the model: missing {bad[:5]}, unexpected {unexpected[:5]}')
    return model


RUN_ID = RUN_DIR = DATA_PATH = SEED = DS = None
SPLIT_COUNTS = {}
RUN_CONFIG = {}
_FIXED_BUFFERS = ('dct_weight',)   # kept in the checkpoint format of the study (MADGNet DCT buffers; none in MAD-DINO)


def save_checkpoint(path, model, opt, sched, scaler, state, gen, kind):                            # [verbatim]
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


# =====================================================================================================================
# 7. Metrics (official MADGNet code) + HD95, precision, recall; added: specificity, ASD; evaluation helpers
# =====================================================================================================================
# Per-image metrics use the official `BMIS_Metrics_Calculator` (DSC, IoU, weighted F-measure, S-measure, E-measure, MAE;
# prediction threshold 0.5; at 352 x 352 exactly as `IS2D_main.py`) plus HD95 (pixels), precision and recall. A dataset-level
# score is the mean over its images (official convention). Specificity and ASD are ADDED by this notebook (not reported in
# the study); they are computed from the same binary prediction and do not change any other metric.
OFFICIAL_METRICS = ['DSC', 'IoU', 'WeightedF-Measure', 'S-Measure', 'E-Measure', 'MAE']
STUDY_METRIC_COLUMNS = OFFICIAL_METRICS + ['HD95', 'Precision', 'Recall']
ADDED_METRIC_COLUMNS = ['Specificity', 'ASD']
METRIC_COLUMNS = STUDY_METRIC_COLUMNS + ADDED_METRIC_COLUMNS
BMIS_Metrics_Calculator = None
_OFFICIAL_CALC = None
MADGNET_METRICS_COMMIT = None


def init_metrics():                                                                                # [new]
    global BMIS_Metrics_Calculator, _OFFICIAL_CALC, MADGNET_METRICS_COMMIT
    if _OFFICIAL_CALC is None:
        BMIS_Metrics_Calculator, MADGNET_METRICS_COMMIT = fetch_madgnet_metrics()
        _OFFICIAL_CALC = BMIS_Metrics_Calculator(OFFICIAL_METRICS)
    return _OFFICIAL_CALC


def _s_object_rows(self, in1, in2):                                                                # [verbatim]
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


def verify_fast_smeasure(cache_, n=4, tol=1e-6):                                                   # [verbatim] (renamed arg)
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
    idx = [i for i in range(len(cache_['ids'])) if 0 < int(cache_['mask'][i, 0].sum()) < cache_['mask'][i, 0].numel()][:n]
    diffs = []
    for i in idx:
        gt = cache_['mask'][i, 0]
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


def hd95(pred, gt):                                                                                # [verbatim]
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


def asd(pred, gt):                                                                                 # [new]
    """Average symmetric surface distance (pixels), same surface definition and empty-mask rules as hd95."""
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return float('nan')
    sp = pred ^ ndi.binary_erosion(pred)
    sg = gt ^ ndi.binary_erosion(gt)
    d_pg = ndi.distance_transform_edt(~sg)[sp]
    d_gp = ndi.distance_transform_edt(~sp)[sg]
    return float(np.hstack([d_pg, d_gp]).mean())


def largest_component(b):                                                                          # [new] (option, off)
    lab, n = ndi.label(b)
    if n <= 1:
        return b
    sizes = ndi.sum(b, lab, range(1, n + 1))
    return lab == (int(np.argmax(sizes)) + 1)


def image_metrics(prob, gt):                                                                       # [adapted]
    """prob: float tensor (H,W) in [0,1]; gt: uint8 tensor (H,W). Official metrics + HD95 + precision + recall
    (study), + specificity + ASD (added). With the study settings (threshold 0.5, no post-processing) the study's values
    are computed by the study's statements. With another threshold or post-processing, the binary prediction is passed to
    the official calculator, so MAE and E-measure then refer to the binary map (documented)."""
    if _OFFICIAL_CALC is None:
        raise RuntimeError('official metric code is required')
    if THRESHOLD == 0.5 and POSTPROCESS == 'none':
        p = (prob.numpy() >= 0.5)
        src = prob
    else:
        p = prob.numpy() >= THRESHOLD
        if POSTPROCESS == 'largest_component':
            p = largest_component(p)
        src = torch.from_numpy(p.astype(np.float32))
    g = gt.numpy().astype(bool)
    res = {k: float(v) for k, v in _OFFICIAL_CALC.get_metrics_dict(src, gt.float()).items()}
    tp, fp, fn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
    tn = (~p & ~g).sum()
    res['Precision'] = float(tp / (tp + fp)) if tp + fp else float('nan')
    res['Recall'] = float(tp / (tp + fn)) if tp + fn else float('nan')
    res['HD95'] = hd95(p, g)
    res['Specificity'] = float(tn / (tn + fp)) if tn + fp else float('nan')
    res['ASD'] = asd(p, g)
    return res


def iterate(cache_, idx, bs, with_aux):                                                            # [verbatim] (renamed arg)
    for s in range(0, len(idx), bs):
        j = idx[s:s + bs]
        b = dict(img=cache_['img'][j].to(DEVICE, non_blocking=True).float().div_(255),
                 mask=cache_['mask'][j].to(DEVICE, non_blocking=True).float())
        if with_aux:
            b['dist'] = cache_['dist'][j].to(DEVICE).float()
            b['bnd'] = cache_['bnd'][j].to(DEVICE).float()
        yield j, b


def dsc_iou(probs, masks):                                                                         # [verbatim]
    """Per-image DSC and IoU at threshold 0.5 (same smoothing as the official DSC)."""
    p = (probs >= 0.5).float().flatten(1)
    g = masks[:, 0].float().flatten(1)
    inter = (p * g).sum(1)
    ps, gs = p.sum(1), g.sum(1)
    return ((2 * inter + 1e-5) / (ps + gs + 1e-5)).numpy(), ((inter + 1e-5) / (ps + gs - inter + 1e-5)).numpy()


def sync():                                                                                        # [verbatim]
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize(DEVICE)


@torch.no_grad()
def eval_pass(model, cache_, bs, need_loss, desc, transform=None, show=True):                      # [verbatim] (renamed arg)
    """Eval-mode pass (BatchNorm running statistics, perturbations off). Returns (probs N x H x W on CPU, mean loss or
    None). With need_loss the loss is the training loss definition (MADGNet: E-SDM loss of all four stages)."""
    model.eval()
    probs, loss_sum, dsc_sum, n = [], 0.0, 0.0, 0
    aux = need_loss and model.host == 'madgnet'
    idx = torch.arange(len(cache_['ids']))
    it = iterate(cache_, idx, bs, aux)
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


def tta_probs(model, cache_, bs, desc):                                                            # [new] (option, off)
    """Test-time augmentation (not used in the study): mean probability over the identity and the flipped inputs."""
    flips = [None, (3,)] + ([(2,)] if TTA == 'hvflip' else [])
    acc = None
    for fl in flips:
        tf = None if fl is None else (lambda x, d=fl: torch.flip(x, d))
        p, _ = eval_pass(model, cache_, bs, need_loss=False, desc=f'{desc} tta', transform=tf, show=False)
        if fl is not None:
            p = torch.flip(p, tuple(d - 1 for d in fl))
        acc = p if acc is None else acc + p
    return acc / len(flips)


def evaluate_full(model, cache_, pred_dir=None, desc='test', mask_dir=None):                       # [adapted]
    """Per-image metrics of every test image and the probability PNGs (study), + binary prediction masks (added).
    Returns (DataFrame, timing dict). Inference time (model forward) and metric time are measured separately."""
    verify_fast_smeasure(cache_)
    sync(); t0 = time.time()
    if TTA == 'none':
        probs, _ = eval_pass(model, cache_, EVAL_BATCH, need_loss=False, desc=f'{desc} inference')
    else:
        probs = tta_probs(model, cache_, EVAL_BATCH, desc)
    sync(); t_inf = time.time() - t0
    t1 = time.time()
    rows = []
    for i in tqdm(range(len(probs)), desc=f'{desc} metrics', leave=False, mininterval=TQDM_MININTERVAL):
        r = dict(id=cache_['ids'][i], case=cache_['cases'][i], group=cache_['groups'][i])
        r.update(image_metrics(probs[i], cache_['mask'][i, 0]))
        rows.append(r)
        if pred_dir:
            Image.fromarray((probs[i].numpy() * 255).astype(np.uint8)).save(os.path.join(pred_dir, f"{cache_['ids'][i]}.png"))
        if mask_dir:
            b = probs[i].numpy() >= THRESHOLD
            if POSTPROCESS == 'largest_component':
                b = largest_component(b)
            Image.fromarray((b * 255).astype(np.uint8)).save(os.path.join(mask_dir, f"{cache_['ids'][i]}.png"))
    t_met = time.time() - t1
    n = len(probs)
    return pd.DataFrame(rows), dict(images=n, inference_s=t_inf, inference_ms_per_image=1000 * t_inf / max(n, 1),
                                    metrics_and_saving_s=t_met)


def summarise_metrics(df, exclude_ids=()):                                                         # [verbatim]
    D = df[~df.id.isin(set(exclude_ids))]
    out = dict(n_images=int(len(D)))
    for k in METRIC_COLUMNS:
        v = D[k].astype(float)
        out[k] = dict(mean=float(np.nanmean(v)), std=float(np.nanstd(v)), median=float(np.nanmedian(v)),
                      n_valid=int(v.notna().sum()))
    out['HD95_nan_images'] = int(D['HD95'].isna().sum())
    return out


def write_metrics(folder, df, timing, extra, prof=None, data_path=None):                           # [verbatim]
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


def print_metrics(summ, label):                                                                    # [verbatim]
    m = summ['metrics']
    print(f"{label}: n = {m['n_images']} | " + ' | '.join(f"{k} {m[k]['mean']:.4f}" for k in METRIC_COLUMNS))
    if 'sensitivity_without_known_duplicates' in summ:
        s = summ['sensitivity_without_known_duplicates']['metrics']
        print(f"   without known duplicate(s) {summ['sensitivity_without_known_duplicates']['excluded_ids']}: "
              f"n = {s['n_images']} | DSC {s['DSC']['mean']:.4f} | IoU {s['IoU']['mean']:.4f}")


class TimeBudgetExceeded(Exception):                                                               # [verbatim]
    pass


# =====================================================================================================================
# 8. Figures
# =====================================================================================================================
def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})
    return matplotlib, plt


def _savefig(fig, folder, name):                                                                   # [adapted] (import added)
    import matplotlib.pyplot as plt
    fig.savefig(os.path.join(folder, 'figures', name + '.png')); fig.savefig(os.path.join(folder, 'figures', name + '.pdf'))
    plt.close(fig)


def _overlay(ax, img, gt, prob, title):                                                            # [adapted] (import added)
    import matplotlib
    ax.imshow(img)
    if gt is not None and gt.any():
        ax.contour(gt, levels=[0.5], colors='lime', linewidths=0.8)
    if prob is not None:
        pb = prob >= 0.5      # translucent fill makes empty / all-foreground predictions visible (they have no contour)
        ax.imshow(np.ma.masked_where(~pb, pb.astype(float)), cmap=matplotlib.colors.ListedColormap(['red']), alpha=0.30, vmin=0, vmax=1)
        if pb.any() and not pb.all():
            ax.contour(pb, levels=[0.5], colors='red', linewidths=0.8)
    ax.set_title(title, fontsize=7); ax.axis('off')


def _pick_rows(per_image):
    """Rows chosen by rule: 2 worst, 2 median, 2 best images by DSC (no hand-picking)."""
    D = per_image.sort_values('DSC').reset_index(drop=True)
    m = len(D) // 2
    pick = [('worst', i) for i in (0, 1)] + [('median', i) for i in (m - 1, m)] + [('best', i) for i in (len(D) - 2, len(D) - 1)]
    seen, out = set(), []
    for why, i in pick:
        if 0 <= i < len(D) and i not in seen:
            seen.add(i); out.append((why, i))
    return D, out


def qualitative_figure(folder, per_image, label, cache_):                                          # [adapted]
    """The study's best / median / worst overlay figure (2 x 3)."""
    _, plt = _plt()
    pdir = os.path.join(folder, 'predictions')
    D, pick = _pick_rows(per_image)
    pos = {k: i for i, k in enumerate(cache_['ids'])}
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4))
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (why, i) in zip(axes.T.ravel(), pick):
        iid = D.id[i]; k = pos[iid]
        pr = np.array(Image.open(os.path.join(pdir, f'{iid}.png'))) / 255.0
        _overlay(ax, cache_['img'][k].permute(1, 2, 0).numpy(), cache_['mask'][k, 0].numpy(), pr, f'{why}: {iid[:22]}\nDSC {D.DSC[i]:.3f}')
    fig.suptitle(f'{label} — green: ground truth, red: prediction', fontsize=9)
    _savefig(fig, folder, 'qualitative_best_median_worst')


def qualitative_panels(folder, per_image, label, cache_):                                          # [new]
    """Input | ground truth | MAD-DINO prediction | probability map | overlay, for the same rule-chosen images."""
    _, plt = _plt()
    pdir = os.path.join(folder, 'predictions')
    D, pick = _pick_rows(per_image)
    pos = {k: i for i, k in enumerate(cache_['ids'])}
    fig, axes = plt.subplots(len(pick), 5, figsize=(11, 2.2 * len(pick)), squeeze=False)
    for r, (why, i) in enumerate(pick):
        iid = D.id[i]; k = pos[iid]
        img = cache_['img'][k].permute(1, 2, 0).numpy()
        gt = cache_['mask'][k, 0].numpy()
        pr = np.array(Image.open(os.path.join(pdir, f'{iid}.png'))) / 255.0
        pb = pr >= THRESHOLD
        axes[r, 0].imshow(img); axes[r, 0].set_title(f'{why}: {iid[:18]}', fontsize=7)
        axes[r, 1].imshow(gt, cmap='gray', vmin=0, vmax=1); axes[r, 1].set_title('ground truth', fontsize=7)
        axes[r, 2].imshow(pb, cmap='gray', vmin=0, vmax=1); axes[r, 2].set_title(f'MAD-DINO (DSC {D.DSC[i]:.3f})', fontsize=7)
        axes[r, 3].imshow(pr, cmap='viridis', vmin=0, vmax=1); axes[r, 3].set_title('probability', fontsize=7)
        _overlay(axes[r, 4], img, gt, pr, 'overlay (green GT, red pred.)')
        for c in range(4):
            axes[r, c].axis('off')
    fig.suptitle(label, fontsize=9)
    _savefig(fig, folder, 'qualitative_panels')


def distribution_figure(folder, per_image, label):                                                 # [adapted] (plt from _plt())
    _, plt = _plt()
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.hist(per_image.DSC, bins=30, color='steelblue')
    ax.set_xlabel('per-image DSC'); ax.set_ylabel('images'); ax.set_title(label, fontsize=8)
    _savefig(fig, folder, 'test_dsc_distribution')


def learning_curves(run_dir, best_epoch, title):                                                   # [adapted]
    _, plt = _plt()
    _em = pd.read_csv(os.path.join(run_dir, 'epoch_metrics.csv'))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(_em.epoch, _em.train_loss, label='train'); ax[0].plot(_em.epoch, _em.val_loss, label='validation')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('loss'); ax[0].legend(fontsize=7)
    ax[1].plot(_em.epoch, _em.val_dsc, label='val DSC'); ax[1].plot(_em.epoch, _em.val_iou, label='val IoU')
    ax[1].axvline(best_epoch, color='k', ls='--', lw=0.8, label=f'best epoch {best_epoch}')
    ax[1].set_xlabel('epoch'); ax[1].legend(fontsize=7)
    fig.suptitle(title, fontsize=9)
    _savefig(fig, run_dir, 'learning_curves')


# =====================================================================================================================
# 9. One training run (study steps [4]-[15] for MAD-DINO)
# =====================================================================================================================
def resolve_dataset(spec, roots):                                                                  # [new]
    """(path, profile, name, splits, role, exclude) of a dataset spec of a preset or of the notebook configuration."""
    if spec.get('custom'):
        prof = custom_profile(spec['custom'])
        return spec['custom']['path'], prof, prof['name'], spec.get('splits', 'test'), spec.get('role', 'unseen'), \
            list(spec.get('reference_exclude_ids') or [])
    key = spec['profile']
    prof = dict(DATASET_PROFILES[key])
    root = roots.get(spec.get('root', 'SEEN')) if spec.get('root') else None
    path = spec.get('path') or (os.path.join(root, key) if root else None)
    if not path:
        raise DatasetValidationError(f"no folder for {key}: set the {spec.get('root')} root in the configuration")
    name = spec.get('name') or prof['name']
    if spec.get('splits') == 'all':
        prof = dict(prof, name=name, kind='unseen', known_test_duplicates=[],
                    notes=list(prof['notes']) + ['All splits merged into one evaluation set (development target).'])
    return path, prof, name, spec.get('splits', 'test'), spec.get('role', 'locked' if prof.get('locked') else 'unseen'), \
        list(spec.get('reference_exclude_ids') or [])


def _validate_targets(targets, roots, strict, run_dir):
    out, fails, lines = [], [], []
    for spec in targets:
        path, prof, name, splits, role, excl = resolve_dataset(spec, roots)
        rec, rows, f = validate_dataset(path, prof, 'evaluate', strict=strict, run_dir=run_dir, tag=name)
        if f:
            fails += [f'{name}: {x}' for x in f]
            lines.append(f'  FAIL  {name:18s} {path}')
            for x in f:
                lines.append(f'        FAIL: {x}')
            continue
        recs = [r for sp in ('train', 'val', 'test') for r in rec.get(sp, [])] if splits == 'all' else rec['test']
        lines.append(f"  PASS  {name:18s} {sum(r['result'] == 'PASS' for r in rows)} checks passed, {len(recs)} images  {path}")
        out.append(dict(name=name, path=path, profile=prof, records=recs, role=role, reference_exclude_ids=excl,
                        checks=rows))
    return out, fails, lines


def train_run(cfg):                                                                                # [adapted]
    """One MAD-DINO training run: the study pipeline's steps [4]-[15] in train mode for variant dino_lora, statement order
    unchanged (so that model initialisation, data order and augmentation draws are the study's for a given seed)."""
    global RUN_ID, RUN_DIR, DATA_PATH, SEED, DS, SPLIT_COUNTS, RUN_CONFIG, RECORDS, DEBUG_EPOCHS, DEBUG_MAX_STEPS
    global DEBUG_MAX_EVAL_IMAGES, TQDM_MININTERVAL, WORK_DIR, DINO_REPO_PATH, DINO_WEIGHTS_PATH, MADGNET_REPO_PATH
    deviations = apply_protocol(cfg.get('protocol'))
    SEED = int(cfg['seed'])
    DEBUG_EPOCHS, DEBUG_MAX_STEPS, DEBUG_MAX_EVAL_IMAGES = (cfg.get('debug') or {}).get('epochs'), \
        (cfg.get('debug') or {}).get('max_steps'), (cfg.get('debug') or {}).get('max_eval_images')
    TQDM_MININTERVAL = float(cfg.get('tqdm_mininterval', 5.0))
    WORK_DIR = cfg.get('work_dir') or WORK_DIR
    DINO_REPO_PATH, DINO_WEIGHTS_PATH = cfg.get('dino_repo_path'), cfg.get('dino_weights_path')
    MADGNET_REPO_PATH = cfg.get('madgnet_repo_path')
    if cfg.get('cpu_threads'):
        torch.set_num_threads(int(cfg['cpu_threads']))
    env = environment_info()
    print(f"Python {env['python']} | torch {env['torch']} | torchvision {env['torchvision']} | CUDA {env['cuda']} | "
          f"cuDNN {env['cudnn']} | device {DEVICE} ({env['gpu']}) | CUDA_VISIBLE_DEVICES {env['cuda_visible_devices']}")
    report(1, 'Environment setup', 'PASS', f'device {DEVICE}')
    init_metrics()
    report(3, 'Metric code (MADGNet)', 'PASS', f'commit {str(MADGNET_METRICS_COMMIT)[:12]}')

    # ------------------------------------------------------------------------------------------------ [4] datasets
    roots = cfg.get('roots', {})
    strict = bool(cfg.get('strict_splits', True))
    src_path, src_prof, _, _, _, _ = resolve_dataset(cfg['source'], roots)
    DS, DATA_PATH = src_prof, src_path
    RUN_ID = cfg['run_name']
    RUN_DIR = os.path.join(cfg['output_dir'], 'runs', RUN_ID)
    resume = bool(cfg.get('resume', True)) and os.path.isfile(os.path.join(RUN_DIR, 'last_checkpoint.pth'))
    if os.path.exists(RUN_DIR) and not resume:
        if os.path.isfile(os.path.join(RUN_DIR, 'run_summary.json')) and cfg.get('resume', True):
            print(f'{RUN_DIR} is complete: nothing to do'); return 0
        stale = f"{RUN_DIR}__stale_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%SZ')}"
        os.replace(RUN_DIR, stale)
        warn(f'an unfinished run folder without a checkpoint was moved to {stale}')
    for sub in ('', 'predictions', 'predictions_mask', 'figures', 'tables'):
        os.makedirs(os.path.join(RUN_DIR, sub), exist_ok=True)
    RECORDS, _rows, _fails = validate_dataset(DATA_PATH, DS, 'train', strict=strict, run_dir=RUN_DIR, tag=DS['name'])
    print(f'Dataset validation of {DATA_PATH}')
    _w = max(len(r['check']) for r in _rows)
    for r in _rows:
        print(f"  {r['result']:4s}  {r['check'].ljust(_w)}  {r['detail']}")
    if _fails:
        report(4, 'Dataset validation', 'FAIL', f'{len(_fails)} problem(s)')
        raise DatasetValidationError('Dataset validation failed:\n  - ' + '\n  - '.join(_fails))
    SPLIT_COUNTS = {sp: len(v) for sp, v in RECORDS.items()}
    print(f"\nDataset: {DS['name']} | modality {DS['modality']} | {DS['kind']} | colour mode {DS['color']} | "
          f"split counts {SPLIT_COUNTS}" + (f" | epochs {DS['epochs']}" if DS['epochs'] else ''))
    for n in DS['notes']:
        print('  NOTE:', n)
    TARGETS, _tf, _tl = _validate_targets(cfg.get('targets', []), roots, strict, RUN_DIR)
    if _tl:
        print('\nTarget datasets (evaluated automatically after training; never used for training or selection):')
        print('\n'.join(_tl))
    if _tf:
        report(4, 'Dataset validation', 'FAIL', f'{len(_tf)} problem(s) in the target datasets')
        raise DatasetValidationError('Target dataset validation failed:\n  - ' + '\n  - '.join(_tf))
    with open(os.path.join(RUN_DIR, 'dataset_validation.json'), 'w') as f:
        json.dump(dict(data_path=DATA_PATH, dataset=DS['name'], modality=DS['modality'], kind=DS['kind'],
                       split_counts=SPLIT_COUNTS, checks=_rows, notes=DS['notes'], strict_splits=strict,
                       targets=[dict(name=t['name'], path=t['path'], images=len(t['records']), role=t['role'],
                                     checks=t['checks']) for t in TARGETS]), f, indent=1, default=str)
    manifest = dict(source=dict(dataset=DS['name'], path=DATA_PATH,
                                splits={sp: [r['id'] for r in v] for sp, v in RECORDS.items()}),
                    targets=[dict(dataset=t['name'], path=t['path'], ids=[r['id'] for r in t['records']]) for t in TARGETS])
    json.dump(manifest, open(os.path.join(RUN_DIR, 'dataset_manifest.json'), 'w'), indent=1)
    report(4, 'Dataset validation', 'PASS', f"{DS['name']}: {SPLIT_COUNTS} + targets {[t['name'] for t in TARGETS]}")

    # ------------------------------------------------------------------------------------------------ [5] loading
    DATA_STATS = {}
    _t0 = time.time()
    _stat_rows = []
    for sp in ['train', 'val', 'test']:
        c = cache(sp)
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
    _nd = near_duplicates_within_dataset()
    _nd.to_csv(os.path.join(RUN_DIR, 'tables', 'near_duplicates_train_vs_val_test.csv'), index=False)
    DATA_STATS['near_duplicates'] = _nd.groupby('split').size().to_dict() if len(_nd) else {}
    print(f"Near-duplicates of training images (aHash <= 4/256, informational, nothing removed): "
          f"{DATA_STATS['near_duplicates'] or 'none'}")
    DATA_STATS['load_time_s'] = round(time.time() - _t0, 1)
    with open(os.path.join(RUN_DIR, 'tables', 'dataset_statistics.json'), 'w') as f:
        json.dump(DATA_STATS, f, indent=1)
    report(5, 'Dataset loading and statistics', 'PASS', f"{sum(r['images'] for r in _stat_rows)} images cached in "
           f"{DATA_STATS['load_time_s']} s")

    # ------------------------------------------------------------------------------------------------ [6] model
    seed_everything(SEED)
    MODEL = build_model(MODEL_NAME)
    _pc = count_params(MODEL)
    _mc = model_checks(MODEL)
    print(f"Model         : MAD-DINO ({MODEL_NAME}) — {MODEL_ZOO[MODEL_NAME]['role']}")
    print(f"DINOv2 host   : ViT-B/14 frozen (code {DINO_FOUND['commit'][:12]}, weights SHA-256 "
          f"{DINO_FOUND['weights_sha256'][:16]}), blocks {[i + 1 for i in DINO_LAYERS]}, decoder {DINO_DEC} "
          f'({dino_decoder_params():,} trainable parameters), input resized to multiples of {DINO_PATCH}, '
          f"ImageNet mean/SD normalisation, PraNet structure loss; LoRA rank {DINO_LORA['rank']} alpha {DINO_LORA['alpha']} "
          f"on {DINO_LORA['targets']} of attn.qkv in all 12 blocks ({dino_lora_params():,} trainable parameters, B = 0 at "
          'start; pretrained weights frozen)')
    print(f"Parameters    : {_pc['params_M']:.2f} M total, {_pc['trainable_M']:.2f} M trainable "
          f"({_mc['trainable']:,}; decoder {_mc['decoder']:,} + LoRA {_mc['lora']:,}) | structure checks "
          f"{'PASS' if _mc['ok'] else 'FAIL'}")
    if not _mc['ok']:
        report(6, 'Model construction', 'FAIL', str(_mc))
        raise RuntimeError(f'model structure differs from MAD-DINO: {_mc}')
    if STANDIN is None and not deviations and _mc['trainable'] != VERIFIED_COUNTS['trainable']:
        raise RuntimeError(f"trainable parameters {_mc['trainable']:,} != verified {VERIFIED_COUNTS['trainable']:,}")
    report(6, 'Model construction', 'PASS', f"{MODEL_NAME}, {_pc['params_M']:.2f} M parameters")

    # ------------------------------------------------------------------------------------------------ [7] memory
    MEMORY_CHECK = {}
    print(f'Physical batch: {PHYS_BATCH} | gradient accumulation: {ACCUM} | effective batch: {PHYS_BATCH * ACCUM}')
    if not CUDA_AVAILABLE:
        if not cfg.get('allow_cpu'):
            report(7, 'GPU / memory check', 'FAIL', 'no CUDA GPU: real training requires a GPU (Kaggle: Accelerator = GPU T4)')
            raise RuntimeError('No CUDA GPU available for training.')
        MEMORY_CHECK = dict(result='SKIPPED (CPU smoke / test run)')
        report(7, 'GPU / memory check', 'SKIPPED', 'CPU run (allow_cpu): smoke / test only, not an experiment')
    else:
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
            torch.cuda.synchronize(DEVICE)
            _peak = torch.cuda.max_memory_reserved(DEVICE) / _total
            if _peak > MEMORY_SAFETY:
                _status = 'FAIL'
        except torch.cuda.OutOfMemoryError:
            _status = 'OOM'
        finally:
            del _probe, _opt
            torch.cuda.empty_cache()
        MEMORY_CHECK = dict(gpu=env['gpu'], gpu_memory_GB=round(_total / 1024 ** 3, 2), physical_batch=PHYS_BATCH,
                            accumulation=ACCUM, effective_batch=PHYS_BATCH * ACCUM, probe_size=_S,
                            peak_reserved_fraction=None if _peak is None else round(_peak, 4), memory_safety=MEMORY_SAFETY,
                            result=_status)
        print(f'Memory check at {_S} px, batch {PHYS_BATCH}: peak reserved = '
              f"{'OOM' if _peak is None else f'{_peak:.1%}'} of {MEMORY_CHECK['gpu_memory_GB']} GB (limit {MEMORY_SAFETY:.0%})")
        if _status != 'PASS':
            report(7, 'GPU / memory check', 'FAIL', f'batch {PHYS_BATCH} does not fit within {MEMORY_SAFETY:.0%}')
            raise RuntimeError(f'The protocol batch ({PHYS_BATCH} x {ACCUM}) does not fit on {env["gpu"]} within '
                               f'{MEMORY_SAFETY:.0%} of GPU memory. The batch is NOT reduced automatically.')
        report(7, 'GPU / memory check', 'PASS', f'batch {PHYS_BATCH} x {ACCUM} = {PHYS_BATCH * ACCUM}, peak {_peak:.1%}')
    json.dump(MEMORY_CHECK, open(os.path.join(RUN_DIR, 'memory_check.json'), 'w'), indent=1)
    MODEL = MODEL.to(DEVICE)

    # ------------------------------------------------------------------------------------------------ [8] training
    TRAINING_COMPLETE = False
    EPOCHS = int(cfg.get('epochs') or DS['epochs'])
    if DEBUG_EPOCHS:                                  # verification / smoke runs only
        EPOCHS = int(DEBUG_EPOCHS)
    PATIENCE = max(10, int(round(EPOCHS * PATIENCE_FRAC)))
    MIN_EPOCHS = int(round(EPOCHS * MIN_EPOCH_FRAC))
    RUN_CONFIG = dict(
        run_id=RUN_ID, mode='train', data_path=DATA_PATH, dataset=DS['name'], profile_key=cfg['source'].get('profile'),
        modality=DS['modality'], split_counts=SPLIT_COUNTS, split_sha256=DS['sha256'], model_variant=MODEL_VARIANT,
        model_name=MODEL_NAME, host='dino', perturbation=None, perturbation_p=0.5, perturbation_layers=[],
        seed=SEED, planned_seeds=[42, 1234, 2024, 3407, 777], epochs=EPOCHS, patience=PATIENCE, min_epochs=MIN_EPOCHS,
        image_size=IMAGE_SIZE, multiscale_sizes=MS_SIZES, optimizer='Adam', lr=LR, min_lr=MIN_LR, weight_decay=WEIGHT_DECAY,
        scheduler='CosineAnnealingLR(T_max=epochs, eta_min=min_lr), stepped once per epoch', effective_batch=EFFECTIVE_BATCH,
        physical_batch=PHYS_BATCH, accumulation=ACCUM, amp=USE_AMP, memory_safety=MEMORY_SAFETY, memory_check=MEMORY_CHECK,
        augmentation=dict(hflip=AUG_HFLIP, vflip=AUG_VFLIP, rotation_deg=AUG_ROT_DEG, multiscale=MS_SIZES),
        loss='MADGNet region term as released (official MFMSNet.structure_loss: mean BCE + weighted IoU) on the final map',
        model_selection='best validation mean DSC (threshold 0.5, 352 px)', time_budget_hours=cfg.get('time_budget_hours'),
        random_state=dict(seed_everything='python, numpy, torch, cuda seeded with SEED at model construction and at '
                                          'training start', data_order='torch.Generator().manual_seed(SEED*1000 + epoch)',
                          augmentation='CUDA torch.Generator seeded with SEED', cudnn_deterministic=True,
                          use_deterministic_algorithms='warn_only (bilinear upsampling backward is non-deterministic)'),
        madgnet_metrics_commit=MADGNET_METRICS_COMMIT, environment=env,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), resume_history=[],
        dino=dict(repo=DINO_REPO_URL, commit=DINO_FOUND['commit'], weights_url=DINO_WEIGHTS_URL,
                  weights_sha256=DINO_FOUND['weights_sha256'], layers=list(DINO_LAYERS), patch=DINO_PATCH, decoder=DINO_DEC,
                  frozen_encoder=True, decoder_params=dino_decoder_params(), enc_scale=1.0,
                  lora=dict(rank=DINO_LORA['rank'], alpha=DINO_LORA['alpha'], targets=list(DINO_LORA['targets']), blocks=12,
                            init_seed=DINO_LORA_INIT_SEED, params=dino_lora_params())),
        evaluation=dict(threshold=THRESHOLD, tta=TTA, postprocess=POSTPROCESS, eval_batch=EVAL_BATCH),
        protocol_deviations=deviations, strict_splits=strict, module_version=MODULE_VERSION,
        source_pipeline=SOURCE_PIPELINE_SHA256, test_mode_standin=STANDIN)
    if DEBUG_EPOCHS or DEBUG_MAX_STEPS or DEBUG_MAX_EVAL_IMAGES:
        RUN_CONFIG['debug'] = dict(epochs=DEBUG_EPOCHS, max_steps=DEBUG_MAX_STEPS, max_eval_images=DEBUG_MAX_EVAL_IMAGES,
                                   note='verification run, not an experiment')
    _best_path, _last_path = os.path.join(RUN_DIR, 'best_model.pth'), os.path.join(RUN_DIR, 'last_checkpoint.pth')
    _em_path, _tl_path = os.path.join(RUN_DIR, 'epoch_metrics.csv'), os.path.join(RUN_DIR, 'training_log.csv')
    _resume_ck = None
    if resume:
        _old = json.load(open(os.path.join(RUN_DIR, 'config.json')))
        _keys = ['dataset', 'model_variant', 'model_name', 'seed', 'epochs', 'patience', 'min_epochs', 'image_size',
                 'multiscale_sizes', 'lr', 'min_lr', 'weight_decay', 'effective_batch', 'physical_batch', 'accumulation',
                 'amp', 'perturbation_p', 'split_sha256', 'dino', 'debug', 'protocol_deviations']
        _diff = {k: (_old.get(k), RUN_CONFIG.get(k)) for k in _keys
                 if json.dumps(_old.get(k), default=str) != json.dumps(RUN_CONFIG.get(k), default=str)}
        if _diff:
            report(8, 'Training', 'FAIL', 'the unfinished run in this folder belongs to a different experiment')
            raise ValueError(f'resume: config differs from the unfinished run: {_diff}')
        _resume_ck = torch.load(_last_path, map_location=DEVICE, weights_only=False)
        _rs6 = _resume_ck['rng_state']
        _rs6['torch'] = _rs6['torch'].cpu()
        _rs6['augmentation'] = _rs6['augmentation'].cpu()
        if _rs6.get('cuda') is not None:
            _rs6['cuda'] = [t.cpu() for t in _rs6['cuda']]
        RUN_CONFIG['created_utc'] = _old.get('created_utc')
        RUN_CONFIG['resume_history'] = _old.get('resume_history', []) + [dict(
            resumed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), at_epoch=_resume_ck['epoch'],
            data_path=DATA_PATH, gpu=env['gpu'])]
    with open(os.path.join(RUN_DIR, 'config.json'), 'w') as f:
        json.dump(RUN_CONFIG, f, indent=1, default=str)

    model = MODEL
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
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
                # round-trip parsing (added): the study's pd.read_csv default parser can change the last digit of a
                # logged float when the log is rewritten here; training itself is not affected
                _d = pd.read_csv(_p, float_precision='round_trip')
                _d[_d.epoch <= state['epoch']].to_csv(_p, index=False)
        print(f"RESUMED from epoch {state['epoch']} (best val DSC {state['best']:.4f} @ epoch {state['best_epoch']})")
        del _resume_ck
    else:
        seed_everything(SEED)          # identical RNG stream at training start, independent of earlier cells
        gen.manual_seed(SEED)

    tr, va = cache('train'), cache('val')
    n_train = len(tr['ids'])
    steps_per_epoch = (n_train // (PHYS_BATCH * ACCUM)) * ACCUM     # complete effective batches of 16 only
    print(f"Training MAD-DINO ({MODEL_NAME}) on {DS['name']} | seed {SEED} | {DEVICE} ({env['gpu']})")
    print(f'  {n_train} train / {len(va["ids"])} val images | batch {PHYS_BATCH} x {ACCUM} = {PHYS_BATCH * ACCUM} | '
          f'{steps_per_epoch} micro-batches = {steps_per_epoch // ACCUM} optimizer steps per epoch '
          f'({n_train - steps_per_epoch * PHYS_BATCH} images left out per epoch, a different random subset each epoch)')
    print(f'  epochs {EPOCHS} | early stopping: patience {PATIENCE}, not before epoch {MIN_EPOCHS} | checkpoints -> {RUN_DIR}')
    report(8, 'Training', 'RUNNING', f'{EPOCHS} epochs max')
    _is_madg = False
    budget_h = float(cfg.get('time_budget_hours') or 11.0)
    try:
        while state['epoch'] < EPOCHS and not (state['epoch'] >= MIN_EPOCHS and state['bad'] >= PATIENCE):
            ep = state['epoch']
            lr_now = opt.param_groups[0]['lr']
            model.train()
            if DEVICE.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(DEVICE)
            perm = torch.randperm(n_train, generator=torch.Generator().manual_seed(SEED * 1000 + ep))
            sync(); t_ep = time.time()
            sums, cnt, log_rows = defaultdict(float), 0, []
            opt.zero_grad(set_to_none=True)
            pbar = tqdm(iterate(tr, perm[:steps_per_epoch * PHYS_BATCH], PHYS_BATCH, _is_madg), total=steps_per_epoch,
                        desc=f'Epoch {ep + 1}/{EPOCHS} train', leave=False, mininterval=TQDM_MININTERVAL)
            for step, (_, b) in enumerate(pbar):
                if DEBUG_MAX_STEPS and step >= int(DEBUG_MAX_STEPS):          # verification / smoke runs only
                    break
                with torch.no_grad():
                    b = gpu_augment(b, gen)
                    size = MS_SIZES[int(torch.randint(len(MS_SIZES), (1,), generator=gen, device=DEVICE).item())]
                    b = rescale_batch(b, size)
                with torch.autocast('cuda', enabled=USE_AMP):
                    out = model(b['img'])
                loss, parts = model.loss(out, b)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'non-finite loss at epoch {ep + 1} step {step + 1}')
                scaler.scale(loss / ACCUM).backward()
                stepped = (step + 1) % ACCUM == 0
                if stepped:
                    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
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
            peak = torch.cuda.max_memory_reserved(DEVICE) / 1024 ** 3 if DEVICE.type == 'cuda' else 0.0
            t_ck = time.time()
            if is_best:
                save_checkpoint(_best_path, model, opt, sched, scaler, state, gen, kind='best')
            save_checkpoint(_last_path, model, opt, sched, scaler, state, gen, kind='last')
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
            if (time.time() - PROCESS_START) / 3600 > budget_h:
                raise TimeBudgetExceeded(f'time budget of {budget_h} h reached after epoch {ep + 1}')
        if state['epoch'] < EPOCHS:
            print(f"EARLY STOPPING after epoch {state['epoch']}: no improvement for {state['bad']} epochs "
                  f"(patience {PATIENCE}); best epoch {state['best_epoch']}.")
        save_checkpoint(os.path.join(RUN_DIR, 'final_model.pth'), model, opt, sched, scaler, state, gen, kind='final')
        os.remove(_last_path)                       # final_model.pth holds the complete final state
        TRAINING_COMPLETE = True
        TRAIN_STATE = dict(state)
        report(8, 'Training', 'DONE', f"{state['epoch']} epochs, best val DSC {state['best']:.4f} @ {state['best_epoch']}")
    except TimeBudgetExceeded as e:
        report(8, 'Training', 'STOPPED', f'{e}; run the notebook again (RESUME) to continue')
        warn(f'Training incomplete: {e}. Resume in a new session (same OUTPUT_DIR / attached previous output).')
        json.dump(dict(state=state, warnings=RUN_WARNINGS), open(os.path.join(RUN_DIR, 'INCOMPLETE.json'), 'w'), indent=1)
        return 3

    # ------------------------------------------------------------------------------------------------ [9] best checkpoint
    _ck = torch.load(_best_path, map_location=DEVICE, weights_only=False)
    load_model_state(MODEL, _ck['model_state_dict'])
    _em = pd.read_csv(_em_path)
    _row = _em[_em.epoch == _ck['epoch']].iloc[0]
    _vp, _vl = eval_pass(MODEL, cache('val'), PHYS_BATCH, need_loss=True, desc='re-validate best checkpoint')
    _vd, _vi = dsc_iou(_vp, cache('val')['mask'])
    VAL_METRICS = dict(best_epoch=int(_ck['epoch']), epochs_run=int(TRAIN_STATE['epoch']), max_epochs=EPOCHS,
                       stopped_early=bool(TRAIN_STATE['epoch'] < EPOCHS), patience=PATIENCE, min_epochs=MIN_EPOCHS,
                       n_val=SPLIT_COUNTS['val'], recorded=dict(val_dsc=float(_row.val_dsc), val_iou=float(_row.val_iou),
                                                                val_loss=float(_row.val_loss)),
                       recomputed_from_checkpoint=dict(val_dsc=float(_vd.mean()), val_iou=float(_vi.mean()), val_loss=_vl))
    with open(os.path.join(RUN_DIR, 'validation_metrics.json'), 'w') as f:
        json.dump(VAL_METRICS, f, indent=1)
    _gap = abs(VAL_METRICS['recorded']['val_dsc'] - VAL_METRICS['recomputed_from_checkpoint']['val_dsc'])
    print(f"Best checkpoint: epoch {VAL_METRICS['best_epoch']} | recorded val DSC {VAL_METRICS['recorded']['val_dsc']:.4f} | "
          f"recomputed {VAL_METRICS['recomputed_from_checkpoint']['val_dsc']:.4f}")
    if _gap > 1e-3:
        warn(f'recomputed validation DSC differs from the recorded one by {_gap:.4f} (non-deterministic kernels?)')
    del _ck
    report(9, 'Best checkpoint', 'SAVED', f"best_model.pth, epoch {VAL_METRICS['best_epoch']}")

    # ------------------------------------------------------------------------------------------------ [10] evaluation
    results = evaluate_model_on(MODEL, RUN_DIR, TARGETS, dict(
        mode='train', model_variant=MODEL_VARIANT, model_name=MODEL_NAME, seed=SEED,
        checkpoint=_best_path, checkpoint_kind='best', checkpoint_epoch=VAL_METRICS['best_epoch'],
        train_dataset=DS['name'], train_run_id=RUN_ID), seen=True,
        label=f"{DS['name']} | MAD-DINO | seed {SEED}", save_predictions=cfg.get('save_predictions', True))

    # ------------------------------------------------------------------------------------------------ [13] efficiency
    EFFICIENCY = efficiency_report(MODEL, os.path.join(RUN_DIR, 'tables', 'efficiency.json')) \
        if cfg.get('run_efficiency', True) else {}

    # ------------------------------------------------------------------------------------------------ [14] figures
    learning_curves(RUN_DIR, VAL_METRICS['best_epoch'], f"{DS['name']} | MAD-DINO | seed {SEED}")
    report(14, 'Figures', 'PASS', 'learning curves, distributions, qualitative panels')

    # ------------------------------------------------------------------------------------------------ [15] timing / summary
    _em = pd.read_csv(_em_path)
    TIMING = dict(process_wall_time_s=time.time() - PROCESS_START, data_load_s=DATA_STATS.get('load_time_s'),
                  epochs_run=int(len(_em)), max_epochs=EPOCHS, training_complete=TRAINING_COMPLETE,
                  total_train_time_s=float(_em.train_time_s.sum()), total_validation_time_s=float(_em.val_time_s.sum()),
                  total_checkpoint_time_s=float(_em.checkpoint_time_s.sum()), total_epoch_time_s=float(_em.epoch_time_s.sum()),
                  mean_train_time_per_epoch_s=float(_em.train_time_s.mean()),
                  mean_epoch_time_s=float(_em.epoch_time_s.mean()), peak_train_mem_GB=float(_em.peak_mem_GB.max()),
                  per_target={r['name']: r['summary']['timing'] for r in results})
    json.dump(TIMING, open(os.path.join(RUN_DIR, 'timing.json'), 'w'), indent=1)
    summary = dict(format='mad-dino-run-summary/1', mode='train', run_id=RUN_ID, dataset=DS['name'], modality=DS['modality'],
                   model='MAD-DINO', model_variant=MODEL_VARIANT, seed=SEED, best_epoch=VAL_METRICS['best_epoch'],
                   epochs_run=VAL_METRICS['epochs_run'], best_val_dsc=VAL_METRICS['recorded']['val_dsc'],
                   protocol_deviations=deviations, debug=RUN_CONFIG.get('debug'), test_mode_standin=STANDIN,
                   evaluations=[dict(dataset=r['name'], role=r['role'], dir=os.path.relpath(r['dir'], cfg['output_dir']),
                                     n_images=r['summary']['metrics']['n_images'],
                                     **{k: r['summary']['metrics'][k]['mean'] for k in METRIC_COLUMNS},
                                     reference_exclude_ids=r.get('reference_exclude_ids', []))
                                for r in results],
                   efficiency=EFFICIENCY, timing=TIMING, warnings=RUN_WARNINGS, steps=STEP_STATUS,
                   completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    json.dump(summary, open(os.path.join(RUN_DIR, 'run_summary.json'), 'w'), indent=1, default=str)
    print(f"RUN COMPLETE: {RUN_ID} | best epoch {VAL_METRICS['best_epoch']} | " +
          ' | '.join(f"{r['name']} DSC {100 * r['summary']['metrics']['DSC']['mean']:.2f}" for r in results), flush=True)
    return 0


def evaluate_model_on(model, out_dir, targets, extra, seen, label, save_predictions=True):        # [adapted]
    """Steps [10] / [10b] / [14] of the study pipeline: the test split of the source (seen=True, written into out_dir) and
    every target (written into out_dir/unseen/<name>): per-image metrics, probability maps, binary masks, figures."""
    results = []
    jobs = ([dict(name=DS['name'], role='seen (in-domain test)', profile=DS, records=None, path=DATA_PATH,
                  reference_exclude_ids=[])] if seen else []) + list(targets)
    for t in jobs:
        is_src = t['records'] is None
        c = cache('test') if is_src else cache('test', records=t['records'], tag=f"unseen:{t['name']}")
        sub = out_dir if is_src else os.path.join(out_dir, 'unseen', t['name'])
        for d in ('tables', 'predictions', 'predictions_mask', 'figures'):
            os.makedirs(os.path.join(sub, d), exist_ok=True)
        df, tm = evaluate_full(model, c, os.path.join(sub, 'predictions') if save_predictions else None, desc=t['name'],
                               mask_dir=os.path.join(sub, 'predictions_mask') if save_predictions else None)
        ex = dict(extra) if is_src else dict(extra, mode='evaluate', automatic=True)
        summ = write_metrics(sub, df, tm, dict(ex, role=t['role']), prof=t['profile'], data_path=t['path'])
        if t.get('reference_exclude_ids'):
            summ['reference_convention'] = dict(excluded_ids=t['reference_exclude_ids'],
                                                metrics=summarise_metrics(df, t['reference_exclude_ids']))
            json.dump(summ, open(os.path.join(sub, 'test_metrics.json'), 'w'), indent=1)
        print_metrics(summ, f"{'TEST' if is_src else 'TARGET'} {t['name']}")
        lab = f"{t['name']} ({t['role']}) | {label}"
        distribution_figure(sub, df, lab)
        if save_predictions:
            qualitative_figure(sub, df, lab, c)
            qualitative_panels(sub, df, lab, c)
        results.append(dict(name=t['name'], role=t['role'], dir=sub, summary=summ,
                            reference_exclude_ids=t.get('reference_exclude_ids', [])))
        if not is_src:
            CACHE.pop((f"unseen:{t['name']}", IMAGE_SIZE), None)
    report(10, 'Evaluation', 'PASS', ', '.join(f"{r['name']} {100 * r['summary']['metrics']['DSC']['mean']:.2f}"
                                               for r in results))
    return results


def efficiency_report(model, path):                                                                # [adapted]
    """Step [13] of the study pipeline: parameters, measured FLOPs, latency (batch 1, AMP, 20 warm-up + 100 timed runs)
    and peak inference memory of the trained model."""
    from torch.utils.flop_counter import FlopCounterMode
    model.eval()
    eff = dict(model='MAD-DINO', model_variant=MODEL_VARIANT, gpu=environment_info()['gpu'], input_size=IMAGE_SIZE,
               **count_params(model))
    _x = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
    with torch.no_grad(), FlopCounterMode(display=False) as _fc:
        model(_x)
    eff['GFLOPs_inference'] = _fc.get_total_flops() / 1e9
    if DEVICE.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(DEVICE)
    n_warm, n_run = (20, 100) if DEVICE.type == 'cuda' else (1, 3)
    with torch.no_grad(), torch.autocast(DEVICE.type, enabled=USE_AMP and DEVICE.type == 'cuda'):
        for _ in range(n_warm):
            model(_x)
        sync(); _ts = []
        for _ in range(n_run):
            _t = time.perf_counter(); model(_x); sync(); _ts.append((time.perf_counter() - _t) * 1000)
    eff.update(latency_ms_median=float(np.median(_ts)), latency_ms_p90=float(np.percentile(_ts, 90)),
               peak_infer_mem_MB=(torch.cuda.max_memory_allocated(DEVICE) / 1024 ** 2) if DEVICE.type == 'cuda' else None,
               latency_protocol=f'batch 1, AMP, {n_warm} warm-up + {n_run} timed runs on {DEVICE.type}')
    json.dump(eff, open(path, 'w'), indent=1)
    print(f"Params {eff['params_M']:.2f} M ({eff['trainable_M']:.3f} M trainable) | {eff['GFLOPs_inference']:.1f} GFLOPs at "
          f"{IMAGE_SIZE} px | latency {eff['latency_ms_median']:.1f} ms (p90 {eff['latency_ms_p90']:.1f})")
    report(13, 'Efficiency', 'PASS', f"{eff['latency_ms_median']:.1f} ms / image")
    return eff


# =====================================================================================================================
# 10. Evaluation of finished checkpoints (study evaluate mode)
# =====================================================================================================================
def evaluate_checkpoints(cfg):                                                                     # [adapted]
    """The study pipeline's evaluate mode for MAD-DINO checkpoints: each checkpoint on the configured datasets (the source's
    test split and the targets). The checkpoint's run, seed and source dataset are read from the checkpoint itself."""
    global RUN_DIR, DATA_PATH, SEED, DS, RECORDS, SPLIT_COUNTS, DEBUG_MAX_EVAL_IMAGES, TQDM_MININTERVAL, WORK_DIR
    global DINO_REPO_PATH, DINO_WEIGHTS_PATH, MADGNET_REPO_PATH
    deviations = apply_protocol(cfg.get('protocol'))
    DEBUG_MAX_EVAL_IMAGES = (cfg.get('debug') or {}).get('max_eval_images')
    TQDM_MININTERVAL = float(cfg.get('tqdm_mininterval', 5.0))
    WORK_DIR = cfg.get('work_dir') or WORK_DIR
    DINO_REPO_PATH, DINO_WEIGHTS_PATH = cfg.get('dino_repo_path'), cfg.get('dino_weights_path')
    MADGNET_REPO_PATH = cfg.get('madgnet_repo_path')
    init_metrics()
    roots, strict = cfg.get('roots', {}), bool(cfg.get('strict_splits', True))
    src_path, src_prof, _, _, _, _ = resolve_dataset(cfg['source'], roots)
    DS, DATA_PATH = src_prof, src_path
    eval_root = os.path.join(cfg['output_dir'], 'evaluations')
    RECORDS, rows, fails = validate_dataset(DATA_PATH, DS, 'evaluate', strict=strict)
    if fails:
        raise DatasetValidationError('Dataset validation failed:\n  - ' + '\n  - '.join(fails))
    SPLIT_COUNTS = {sp: len(v) for sp, v in RECORDS.items()}
    targets, tf, tl = _validate_targets(cfg.get('targets', []), roots, strict, None)
    print('\n'.join(tl))
    if tf:
        raise DatasetValidationError('Target dataset validation failed:\n  - ' + '\n  - '.join(tf))
    out = []
    for i, cp in enumerate(cfg['checkpoints'], 1):
        ck = torch.load(cp, map_location='cpu', weights_only=False)
        if not str(ck.get('format', '')).startswith('wavdisnet-v5-checkpoint'):
            raise ValueError(f'not a MAD-DINO / WavDisNet checkpoint: {cp}')
        if ck.get('host') != 'dino' or ck.get('model_name') != 'dino_lora':
            raise ValueError(f"{cp} is a {ck.get('model_name')} checkpoint, not MAD-DINO (dino_lora)")
        if ck['modality'] != DS['modality'] and not cfg.get('allow_cross_modality'):
            raise ValueError(f"{cp} was trained on {ck['dataset']} ({ck['modality']}); the source dataset here is "
                             f"{DS['name']} ({DS['modality']}). Cross-modality evaluation is not part of the protocol.")
        if ck['dataset'] != DS['name']:
            warn(f"{cp} was trained on {ck['dataset']}, the configured source is {DS['name']}: its 'seen test' is then "
                 'another dataset of the same modality')
        print(f"\n[{i}/{len(cfg['checkpoints'])}] {ck['run_id']}: seed {ck['seed']} trained on {ck['dataset']}, epoch "
              f"{ck['epoch']} (best val DSC {ck['best_val_dsc']:.4f}, kind {ck['kind']})")
        SEED = int(ck['seed'])
        m = build_model(MODEL_NAME).to(DEVICE)
        load_model_state(m, ck['model_state_dict'])
        sub = os.path.join(eval_root, ck['run_id'])
        os.makedirs(sub, exist_ok=True)
        res = evaluate_model_on(m, sub, targets, dict(
            mode='evaluate', model_variant=ck['model_variant'], model_name=ck['model_name'], seed=ck['seed'], checkpoint=cp,
            checkpoint_kind=ck['kind'], checkpoint_epoch=ck['epoch'], train_dataset=ck['dataset'], train_run_id=ck['run_id']),
            seen=True, label=f"MAD-DINO seed {ck['seed']} (checkpoint of {ck['run_id']})",
            save_predictions=cfg.get('save_predictions', True))
        summary = dict(format='mad-dino-run-summary/1', mode='evaluate', run_id=ck['run_id'], dataset=ck['dataset'],
                       modality=ck['modality'], model='MAD-DINO', model_variant=ck['model_variant'], seed=ck['seed'],
                       best_epoch=ck['best_epoch'], checkpoint=cp, protocol_deviations=deviations,
                       debug=dict(max_eval_images=DEBUG_MAX_EVAL_IMAGES) if DEBUG_MAX_EVAL_IMAGES else None,
                       test_mode_standin=STANDIN,
                       evaluations=[dict(dataset=r['name'], role=r['role'], dir=os.path.relpath(r['dir'], cfg['output_dir']),
                                         n_images=r['summary']['metrics']['n_images'],
                                         **{k: r['summary']['metrics'][k]['mean'] for k in METRIC_COLUMNS},
                                         reference_exclude_ids=r.get('reference_exclude_ids', [])) for r in res],
                       warnings=RUN_WARNINGS, completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        json.dump(summary, open(os.path.join(sub, 'run_summary.json'), 'w'), indent=1, default=str)
        out.append(summary)
        del m, ck
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
    return 0


# =====================================================================================================================
# 11. Aggregation and comparison with the recorded results (used by the notebook)
# =====================================================================================================================
SEED_ORDER = [42, 1234, 2024, 3407, 777]
EXACT_TOL = 0.01          # DSC points (x 100): per seed, for the evaluation of the ORIGINAL checkpoints
CLOSE_TOL = 1.0           # DSC points (x 100): minimum tolerance of the seed-mean difference of a retrained model


def close_tolerance(sd_orig, k):                                                                   # [new]
    """Tolerance (DSC points) for |reproduced seed mean - recorded seed mean| over k paired seeds: the larger of CLOSE_TOL
    and two standard errors of a difference of two k-seed means when both have the recorded seed SD (GPU training is not
    bit-deterministic, so a retrained seed behaves like a new draw from the seed distribution)."""
    return max(CLOSE_TOL, 2.0 * sd_orig * math.sqrt(2.0 / max(k, 1)))


def collect_results(output_dir):                                                                   # [new]
    """One row per (run, evaluated dataset): seed, origin (train / evaluate), metrics (dataset means; the reference
    convention, i.e. without the REFUGE-validation overlap images, in the *_ref columns)."""
    rows = []
    for sub in ('runs', 'evaluations'):
        base = os.path.join(output_dir, sub)
        if not os.path.isdir(base):
            continue
        for d in sorted(os.listdir(base)):
            f = os.path.join(base, d, 'run_summary.json')
            if not os.path.isfile(f):
                continue
            s = json.load(open(f))
            for e in s['evaluations']:
                tm = json.load(open(os.path.join(output_dir, e['dir'], 'test_metrics.json')))
                ref_m = tm.get('reference_convention', {}).get('metrics', tm['metrics'])
                rows.append(dict(origin=s['mode'], run_id=s['run_id'], source=s['dataset'], seed=int(s['seed']),
                                 dataset=e['dataset'], role=e['role'], n_images=e['n_images'],
                                 test_mode=bool(s.get('test_mode_standin')), debug=bool(s.get('debug')),
                                 modified_protocol=bool(s.get('protocol_deviations')),
                                 **{k: e[k] for k in METRIC_COLUMNS},
                                 DSC_ref=ref_m['DSC']['mean'], IoU_ref=ref_m['IoU']['mean'], n_ref=ref_m['n_images']))
    return pd.DataFrame(rows)


def summary_table(df, metrics=('DSC', 'IoU', 'Precision', 'Recall', 'Specificity', 'HD95', 'ASD', 'MAE')):  # [new]
    """Mean and SD over seeds (x 100 for ratios) per (origin, source, dataset)."""
    out = []
    for (o, src, ds, role), g in df.groupby(['origin', 'source', 'dataset', 'role'], sort=False):
        r = dict(origin=o, source=src, dataset=ds, role=role, seeds=len(g), n_images=int(g.n_images.iloc[0]))
        for m in metrics:
            v = g[m].astype(float) * (1 if m in ('HD95', 'ASD') else 100)
            r[m] = f'{v.mean():.2f} ± {v.std(ddof=1):.2f}' if len(v) > 1 else f'{v.mean():.2f}'
        out.append(r)
    return pd.DataFrame(out)


def compare_with_reference(df, reference):                                                         # [new]
    """Original (recorded) vs reproduced DSC per (source, dataset), with an explicit status:
    EXACT       original checkpoints re-evaluated; every seed within EXACT_TOL DSC points of the recorded value
    CLOSE       retrained (or not exact); |seed-mean difference| <= CLOSE_TOL DSC points
    DIFFERENT   |seed-mean difference| > CLOSE_TOL: investigate (see the notebook's discrepancy section)
    NO REFERENCE  no recorded MAD-DINO result for this (source, dataset): an unverified reconstruction
    TEST ONLY   stand-in / debug / modified-protocol rows are never compared."""
    rows = []
    for (o, src, ds), g in df.groupby(['origin', 'source', 'dataset'], sort=False):
        flags = [n for n, b in (('stand-in', g.test_mode.any()), ('debug', g.debug.any()),
                                ('modified protocol', g.modified_protocol.any())) if b]
        ref = reference.get(src, {}).get(ds)
        base = dict(origin=o, source=src, dataset=ds, seeds_run=sorted(g.seed.tolist()))
        if flags:
            rows.append(dict(base, status='TEST ONLY', note=', '.join(flags))); continue
        if not ref:
            rows.append(dict(base, status='NO REFERENCE', note='unverified: no recorded MAD-DINO result')); continue
        rs = {int(k): 100 * v['DSC'] for k, v in ref['per_seed'].items()}
        got = {int(s): 100 * float(v) for s, v in zip(g.seed, g.DSC_ref)}
        common = [s for s in SEED_ORDER if s in rs and s in got]
        if not common:
            rows.append(dict(base, status='NO REFERENCE', note='no recorded value for these seeds')); continue
        d = [got[s] - rs[s] for s in common]
        orig_mean, rep_mean = float(np.mean([rs[s] for s in common])), float(np.mean([got[s] for s in common]))
        tol = close_tolerance(100 * float(ref['sd_DSC']), len(common))
        if o == 'evaluate' and all(abs(x) <= EXACT_TOL for x in d):
            st = 'EXACT'
        elif abs(rep_mean - orig_mean) <= tol:
            st = 'CLOSE'
        else:
            st = 'DIFFERENT'
        lo, hi = min(rs.values()), max(rs.values())
        rows.append(dict(base, original_DSC=round(orig_mean, 2), reproduced_DSC=round(rep_mean, 2),
                         difference=round(rep_mean - orig_mean, 2), tolerance=round(tol, 2),
                         max_abs_seed_difference=round(max(abs(x) for x in d), 3),
                         original_seed_range=f'{lo:.2f}-{hi:.2f}', within_original_range=bool(lo - 1e-9 <= rep_mean <= hi + 1e-9),
                         seeds_compared=len(common), status=st,
                         note=('' if len(common) == len(rs) else f'{len(common)} of {len(rs)} seeds') +
                              (f" | n = {ref['n_images']} (" + ref['convention'] + ')' if ref.get('convention') else '')))
    return pd.DataFrame(rows)


# =====================================================================================================================
# 12. Command line (used by the notebook's launcher)
# =====================================================================================================================
def main(argv):
    if len(argv) != 3 or argv[1] not in ('train', 'evaluate'):
        print(__doc__)
        return 2
    cfg = json.load(open(argv[2]))
    return train_run(cfg) if argv[1] == 'train' else evaluate_checkpoints(cfg)


if __name__ == '__main__':
    sys.exit(main(sys.argv))
