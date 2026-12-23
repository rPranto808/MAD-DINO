"""Record 2026-11-25 (a), section 5: seen / unseen / locked tables and statistics for the thesis (descriptive analyses of
recorded per-image files; nothing is run or trained).

- Colonoscopy and breast ultrasound: the recorded results_history of the WavDisNet_W3_core package (MADGNet `madgnet`,
  frozen encoder `dino`, MAD-DINO `dino_lora`; 5 seeds); intervals for MAD-DINO - MADGNet by the unchanged W-E bootstrap
  code (core_src/w3_compare.py: two-level, units = per-image `group`), 10,000 draws, default_rng(20261125), 95 %.
- Dermoscopy and fundus: the recorded SK3 / FD1 results_history; intervals are the recorded rule outputs (SK / FD).
- Metrics: DSC, IoU, precision, recall (x 100) and HD95 (px): mean over images (precision and HD95 over images with a
  prediction), then over seeds; SD over seeds for DSC. Consistency: dataset DSC must equal the recorded tables to 0.01.
usage: python -I seen_unseen_stats.py <extracted reference results_history> <out json>
"""
import csv, json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TH = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(TH, 'v6_notebook_source', 'core_src'))
import w3_compare as WC                                                  # noqa: E402  (unchanged W-E functions)

REF, OUT = sys.argv[1], sys.argv[2]
SEEDS = (42, 1234, 2024, 3407, 777)
KO = os.path.join(TH, 'kaggle_outputs')
REFUGE_EXCL = {'V0187', 'V0258', 'V0313', 'V0353'}                       # record W6 (b3): overlap with the training data


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float('nan')
    except (TypeError, ValueError):
        return float('nan')


def metrics(rows, exclude=()):
    if isinstance(rows, dict):                      # w3_compare.read_csv: {image id: row}
        rows = [dict(r, id=r.get('id', k)) for k, r in rows.items()]
    rows = [r for r in rows if r['id'] not in exclude]
    col = lambda k: np.array([f(r[k]) for r in rows])
    return dict(DSC=100 * np.nanmean(col('DSC')), IoU=100 * np.nanmean(col('IoU')), Precision=100 * np.nanmean(col('Precision')),
                Recall=100 * np.nanmean(col('Recall')), HD95=float(np.nanmean(col('HD95'))), n=len(rows))


def summarise(per_seed):
    out = {k: float(np.mean([m[k] for m in per_seed])) for k in ('DSC', 'IoU', 'Precision', 'Recall', 'HD95')}
    out['DSC_sd'] = float(np.std([m['DSC'] for m in per_seed], ddof=1))
    out['n'] = per_seed[0]['n']
    return out


# ---------------------------------------------------------------- colonoscopy and breast ultrasound (W-E code)
data = WC.Data(REF)
boot = WC.Boot(data, draws=WC.DRAWS, seed=20261125)
ARMS = {'MADGNet': 'MADGNet', 'Frozen DINOv2, no LoRA': 'W1', 'MAD-DINO': 'W3-'}
CB = [('Kvasir', 'Kvasir-SEG test', 'colonoscopy', 'seen'), ('BUSI', 'BUSI test', 'breast ultrasound', 'seen'),
      ('CVC-300', 'CVC-300', 'colonoscopy', 'unseen'), ('CVC-ColonDB', 'CVC-ColonDB', 'colonoscopy', 'unseen'),
      ('ETIS', 'ETIS-Larib', 'colonoscopy', 'unseen'), ('CVC-ClinicDB-dev', 'CVC-ClinicDB', 'colonoscopy', 'unseen'),
      ('STU', 'STU', 'breast ultrasound', 'unseen')]
we = json.load(open(os.path.join(TH, 'analysis', 'w_e_2026-11-10', 'we_rules.json'), encoding='utf-8'))['primary']['table']
WE_KEY = {'Kvasir': 'Kvasir', 'BUSI': 'BUSI', 'CVC-300': 'CVC-300', 'CVC-ColonDB': 'CVC-ColonDB', 'ETIS': 'ETIS',
          'CVC-ClinicDB-dev': 'CVC-ClinicDB-dev', 'STU': 'STU'}
rows_out, problems = [], []
for t, label, mod, kind in CB:
    entry = dict(target=label, modality=mod, kind=kind, status='in-domain test' if kind == 'seen' else 'development target',
                 arms={})
    for name, arm in ARMS.items():
        per = [metrics(data.rows(arm, s, t)) for s in SEEDS]
        entry['arms'][name] = summarise(per)
        rec = we[f'{arm} / {WE_KEY[t]}']['mean']
        if abs(entry['arms'][name]['DSC'] - rec) > 0.01:
            problems.append(f'{label} {name}: DSC {entry["arms"][name]["DSC"]:.4f} vs recorded {rec:.4f}')
    c = WC.improves(WC.compare(data, boot, 'W3-', 'MADGNet', t), 95)
    entry['delta'] = dict(value=c['delta'], ci=c['ci'], level=95, per_seed=c['per_seed'],
                          seeds_positive=int(sum(x > 0 for x in c['per_seed'])), p=WC.p_two_sided(c['draws']),
                          source='new descriptive interval (record 2026-11-25 a, section 5), W-E bootstrap code, rng 20261125',
                          units=len(boot.units[t]['names']))
    rows_out.append(entry)

# ---------------------------------------------------------------- dermoscopy (SK3 history = all 10 runs)
SKH = os.path.join(KO, 'sk3_2026-11-20', 'raw', 'results_history')
sk = json.load(open(os.path.join(TH, 'analysis', 'w5_skin_2026-11-20', 'sk_rules_result.json'), encoding='utf-8'))


def run_dir(hist, prefix):
    d = [x for x in os.listdir(hist) if x.startswith(prefix)]
    if len(d) != 1:
        raise RuntimeError(f'{hist}: {prefix} -> {d}')
    return os.path.join(hist, d[0])


def read(path):
    return list(csv.DictReader(open(path, encoding='utf-8', newline='')))


SK_SEC = {s['target']: s for s in sk['secondary'] if s['metric'] == 'DSC'}
for t, label, sub, kind in (('ISIC2018', 'ISIC 2018 test', 'tables', 'seen'), ('PH2', 'PH2', os.path.join('unseen', 'PH2', 'tables'), 'unseen')):
    entry = dict(target=label, modality='dermoscopy', kind=kind,
                 status='in-domain test' if kind == 'seen' else 'extension target (pre-declared test; used earlier)', arms={})
    for name, arm in (('MADGNet', 'madgnet'), ('MAD-DINO', 'dino_lora')):
        per = [metrics(read(os.path.join(run_dir(SKH, f'ISIC2018__{arm}__seed{s}__'), sub, 'per_image_metrics.csv'))) for s in SEEDS]
        entry['arms'][name] = summarise(per)
    rec = sk['p1'] if t == 'PH2' else SK_SEC['ISIC2018']
    for name, key in (('MADGNet', 'ref_mean'), ('MAD-DINO', 'cand_mean')):
        if abs(entry['arms'][name]['DSC'] - rec[key]) > 0.01:
            problems.append(f'{label} {name}: DSC {entry["arms"][name]["DSC"]:.4f} vs recorded {rec[key]:.4f}')
    entry['delta'] = dict(value=rec['delta'], ci=rec['ci'], level=rec['level'], per_seed=rec['per_seed'],
                          seeds_positive=int(sum(x > 0 for x in rec['per_seed'])), p=rec.get('p'), p_holm=rec.get('p_holm'),
                          source='recorded rule output ' + ('SK-P1 (primary)' if t == 'PH2' else 'SK-S1 (secondary)'))
    rows_out.append(entry)

# ---------------------------------------------------------------- fundus (FD1 history = all 20 runs); per task OD / OC
FDH = os.path.join(KO, 'fd1_2026-11-21', 'raw', 'results_history')
fd = json.load(open(os.path.join(TH, 'analysis', 'w6_fundus_2026-11-21', 'fd_rules_result.json'), encoding='utf-8'))
FD_DESC = fd['descriptive']
PT = fd['p1']['per_target']                                             # {target: delta, ci, per_seed, cand, ref}
S3 = [s for s in fd['secondary'] if s['name'].startswith('FD-S3')][0]
for t, label, folder, kind in (('REFUGE', 'REFUGE test', None, 'seen'), ('REFUGEval', 'REFUGE validation', 'REFUGEval', 'unseen'),
                               ('DrishtiGS', 'Drishti-GS1', 'DrishtiGS', 'unseen'), ('RIMONEDL', 'RIM-ONE DL', 'RIMONEDL', 'unseen')):
    for task in ('OD', 'OC'):
        entry = dict(target=f'{label}, {"disc" if task == "OD" else "cup"}', modality='fundus', kind=kind,
                     status='in-domain test' if kind == 'seen' else 'extension target (pre-declared test)', arms={})
        for name, arm in (('MADGNet', 'madgnet'), ('MAD-DINO', 'dino_lora')):
            per = []
            for s in SEEDS:
                d = run_dir(FDH, f'REFUGE-{task}__{arm}__seed{s}__')
                sub = 'tables' if folder is None else os.path.join('unseen', f'{folder}-{task}', 'tables')
                per.append(metrics(read(os.path.join(d, sub, 'per_image_metrics.csv')), REFUGE_EXCL if t == 'REFUGEval' else ()))
            entry['arms'][name] = summarise(per)
            rec = np.mean([r['DSC'] for r in FD_DESC[f'{"MADGNet" if arm == "madgnet" else "W3-"} / {t} / {task}']])
            if abs(entry['arms'][name]['DSC'] - rec) > 0.01:
                problems.append(f'{entry["target"]} {name}: DSC {entry["arms"][name]["DSC"]:.4f} vs recorded {rec:.4f}')
        src = S3 if t == 'REFUGE' else PT[t]
        entry['delta'] = dict(value=src['delta'], ci=src['ci'], level=src.get('level', 95), per_seed=src.get('per_seed'),
                              seeds_positive=(int(sum(x > 0 for x in src['per_seed'])) if src.get('per_seed') else None),
                              p=src.get('p'), p_holm=src.get('p_holm'), basis='(OD + OC) / 2 per image',
                              source='recorded rule output ' + ('FD-S3 (secondary)' if t == 'REFUGE' else f'FD-P1 per-target ({t})'))
        rows_out.append(entry)

json.dump(dict(record='Thesis/WavDisNet_Pilot_Plan.md, record 2026-11-25 (a), section 5', problems=problems, rows=rows_out),
          open(OUT, 'w', encoding='utf-8'), indent=1)
print('consistency problems:', problems or 'none')
for r in rows_out:
    d = r['delta']
    print(f"{r['kind']:6s} {r['target']:28s} " + ' | '.join(f"{n[:8]} {a['DSC']:.2f}" for n, a in r['arms'].items())
          + f" | delta {d['value']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] ({d['level']} %)")
