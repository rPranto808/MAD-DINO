"""Shared loaders for the W3 stage rules (DRAFT Amendment 2026-11-07 W3). Reads run folders of a results_history only
(run_summary.json, unseen/<set>/run_summary.json, tables/per_image_metrics.csv); executes nothing from them."""
import csv, glob, io, json, math, os, zipfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
P3_HISTORY = os.path.join(HERE, '..', '..', 'kaggle_outputs', 'p3_2026-11-03', 'raw', 'results_history')
SEEDS = (42, 1234, 2024, 3407, 777)
B1_VARIANT = {42: 'aug_r', 1234: 'aug_r', 2024: 'aug_r', 3407: 'aug', 777: 'aug'}
SOURCE_OF = {'Kvasir': 'Kvasir', 'CVC-ColonDB': 'Kvasir', 'ETIS': 'Kvasir', 'CVC-300': 'Kvasir', 'CVC-ClinicDB-dev': 'Kvasir',
             'BUSI': 'BUSI', 'STU': 'BUSI'}
T_RULE = ('CVC-ColonDB', 'ETIS', 'STU')            # the rule-S macro (amendment W3, section 5)
SEEN = os.environ.get('MADDINO_SEEN_ROOT', 'not-available')                # dataset folders (optional, see data/README.md)
UNSEEN = os.environ.get('MADDINO_UNSEEN_ROOT', 'not-available')
MASK_FRACTION = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'data', 'derived', 'mask_fraction.json')
MASKS = {'Kvasir': ('dir', f'{SEEN}/Madg_SEEN-DATASET/Updated_Kvaisr_seg/masks'),
         'CVC-ColonDB': ('dir', f'{UNSEEN}/CVC-ColonDB/masks'), 'ETIS': ('dir', f'{UNSEEN}/ETIS-LaribPolypDB/masks'),
         'CVC-300': ('dir', f'{UNSEEN}/cvc-300/masks'), 'CVC-ClinicDB-dev': ('dir', f'{SEEN}/Madg_SEEN-DATASET/cvc/PNG/masks'),
         'BUSI': ('zip', f'{SEEN}/BUSI_GT_MADG_seen.zip', 'BUSI_GT_MADG_seen/masks/'),
         'STU': ('dir', f'{UNSEEN}/STU-Hospital-master/masks')}


def load_runs(history):
    """{(source, variant, seed): run folder} for every TRAINING run in a results_history (evaluate-mode folders skipped).
    A duplicate (source, variant, seed) is an error: the rules pair exactly one run per seed."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(history, '*', 'run_summary.json'))):
        s = json.load(open(f))
        if s.get('mode') != 'train':
            continue
        key = (s['dataset'], s['model_variant'], int(s['seed']))
        if key in runs:
            raise RuntimeError(f'two runs for {key}: {runs[key]} and {os.path.dirname(f)}')
        runs[key] = os.path.dirname(f)
    return runs


def _summary(run_dir, target, source):
    f = os.path.join(run_dir, 'run_summary.json') if target == source else os.path.join(run_dir, 'unseen', target, 'run_summary.json')
    return json.load(open(f))


def dsc(runs, variant, seed, target):
    """Dataset-level DSC x 100 (mean over images) of one run on one target; None if the run or the target is missing."""
    src = SOURCE_OF[target]
    rd = runs.get((src, variant, seed))
    if rd is None:
        return None
    try:
        return 100.0 * float(_summary(rd, target, src)['test_metrics_mean']['DSC'])
    except (FileNotFoundError, KeyError):
        return None


def per_image(runs, variant, seed, target):
    """{image id: row} of one run's per-image metrics on one target."""
    src = SOURCE_OF[target]
    rd = runs[(src, variant, seed)]
    sub = 'tables' if target == src else os.path.join('unseen', target, 'tables')
    with open(os.path.join(rd, sub, 'per_image_metrics.csv'), newline='') as f:
        return {r['id']: r for r in csv.DictReader(f)}


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float('nan')
    except (TypeError, ValueError):
        return float('nan')


def mask_sizes(target):
    """Foreground fraction of every ground-truth mask after the pipeline's preprocessing (352 px bilinear, >= 128)."""
    spec = MASKS[target]
    if not os.path.exists(spec[1]):    # repository: the masks are not redistributed; use the fractions computed from them
        return json.load(open(MASK_FRACTION, encoding='utf-8'))[target]
    from PIL import Image

    def frac(img):
        m = np.asarray(img.convert('L').resize((352, 352), Image.BILINEAR))
        return float((m >= 128).mean())
    out = {}
    if spec[0] == 'dir':
        for p in glob.glob(os.path.join(spec[1], '*')):
            out[os.path.splitext(os.path.basename(p))[0]] = frac(Image.open(p))
    else:
        z = zipfile.ZipFile(spec[1])
        for n in z.namelist():
            if n.startswith(spec[2]) and not n.endswith('/'):
                out[os.path.splitext(n[len(spec[2]):])[0]] = frac(Image.open(io.BytesIO(z.read(n))))
    return out
