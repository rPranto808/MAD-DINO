# ======================================================================================================================
# [3] ENVIRONMENT, GPUS AND PINNED EXTERNAL CODE
# ======================================================================================================================
import os, sys, json, time, glob, shutil, subprocess, importlib, platform, datetime
SESSION_START = time.time()
NB_DIR = os.getcwd()
if NB_DIR not in sys.path:
    sys.path.insert(0, NB_DIR)
import mad_dino as M
importlib.reload(M)
import numpy as np, pandas as pd, torch
from IPython.display import display, Image as IPImage, Markdown

pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 80)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------- packages
PACKAGES = {}
for _name in ('torch', 'torchvision', 'numpy', 'pandas', 'scipy', 'PIL', 'tqdm', 'matplotlib', 'cv2'):
    try:
        _m = importlib.import_module(_name)
        PACKAGES[_name] = getattr(_m, '__version__', 'installed')
    except ImportError:
        PACKAGES[_name] = None
_missing = [k for k, v in PACKAGES.items() if v is None and k != 'cv2']      # cv2 is needed only for the DSB2018 profile
if _missing:
    raise ImportError(f'missing packages: {_missing} (pip install -r requirements.txt)')
_git = shutil.which('git')
if not _git and not M.STANDIN:
    raise RuntimeError('git is required to fetch the pinned DINOv2 and MADGNet code')
print('Python', platform.python_version(), '|', ' | '.join(f'{k} {v}' for k, v in PACKAGES.items()))

# ---------------------------------------------------------------- GPUs
N_GPU = torch.cuda.device_count()
GPU_INFO = [dict(index=i, name=torch.cuda.get_device_name(i),
                 memory_GB=round(torch.cuda.get_device_properties(i).total_memory / 1024 ** 3, 2)) for i in range(N_GPU)]
GPU_LIST = list(range(N_GPU)) if GPUS == 'auto' else [int(g) for g in GPUS]
if any(g >= N_GPU for g in GPU_LIST):
    raise ValueError(f'GPUS = {GPUS}: only {N_GPU} GPU(s) visible')
for g in GPU_INFO:
    print(f"GPU {g['index']}: {g['name']} ({g['memory_GB']} GB)")
if not GPU_LIST:
    print('No GPU: training is possible only as a SMOKE_TEST; evaluation runs on the CPU (slowly).')
    if MODE == 'train' and not SMOKE_TEST:
        raise RuntimeError('MODE = "train" needs a GPU (Kaggle: Settings -> Accelerator -> GPU T4 x2), or set SMOKE_TEST = True')
elif len(GPU_LIST) == 1:
    print('One GPU: runs are executed one after another.')
else:
    print(f'{len(GPU_LIST)} GPUs: up to {len(GPU_LIST)} runs in parallel, one per GPU (the study protocol is single-GPU per run).')
if GPU_INFO and any('T4' not in g['name'] for g in GPU_INFO):
    print('NOTE: the study ran on Tesla T4 GPUs; another GPU type can change the last digits of every result.')
try:
    print(subprocess.run(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used,driver_version',
                          '--format=csv'], capture_output=True, text=True, timeout=20).stdout)
except Exception:
    pass

# ---------------------------------------------------------------- pinned external code
WORK = '/kaggle/working' if M.ON_KAGGLE else os.path.abspath('external_code')
os.makedirs(WORK, exist_ok=True)
M.WORK_DIR = WORK
EXTERNAL = {}
if M.STANDIN:
    print('*** TEST MODE (MADDINO_STANDIN_MODULE): stand-in encoder and metric code; nothing is fetched. '
          'Nothing produced in this session is a result. ***')
    EXTERNAL = dict(dinov2='stand-in', madgnet_metrics='stand-in')
else:
    _t = time.time()
    _root, _wfile, _head, _sha = M.fetch_dinov2()
    _calc, _mhead = M.fetch_madgnet_metrics()
    EXTERNAL = dict(dinov2_code=_root, dinov2_commit=_head, dinov2_weights=_wfile, dinov2_weights_sha256=_sha,
                    madgnet_code=os.path.join(WORK, 'MADGNet'), madgnet_commit=_mhead)
    print(f'DINOv2 code {_head[:12]} (pinned {M.DINO_COMMIT[:12]}) | weights SHA-256 {_sha[:16]}... = recorded | '
          f'MADGNet metric code {_mhead[:12]} | {time.time() - _t:.0f} s')

ENVIRONMENT = dict(M.environment_info(), packages=PACKAGES, gpus_used=GPU_LIST, external=EXTERNAL,
                   recorded_environment_of_the_study=json.load(open('reference_results.json'))['environment'],
                   started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
json.dump(ENVIRONMENT, open(os.path.join(OUTPUT_DIR, 'environment.json'), 'w'), indent=1, default=str)
try:
    open(os.path.join(OUTPUT_DIR, 'pip_freeze.txt'), 'w').write(
        subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, timeout=120).stdout)
except Exception as _e:
    print('pip freeze not recorded:', _e)
_rec = ENVIRONMENT['recorded_environment_of_the_study']['Kvasir']
print(f"Recorded environment of the study runs: Python {_rec['python']}, torch {_rec['torch']}, CUDA {_rec['cuda']}, "
      f"cuDNN {_rec['cudnn']}, {_rec['gpu']}.  This session: Python {platform.python_version()}, torch {torch.__version__}, "
      f"CUDA {torch.version.cuda}.")
print('[3] Environment ........................ PASS')
