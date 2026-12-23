"""W9 Part CT (records 2026-12-18 b, 2026-12-20 b): MAD-DINO - MADGNet on lung CT. SECONDARY (MADGNet's COVID19_2 results were
seen in v6). Reads per-image CSV / JSON files only; executes nothing from them.

usage: python -I ct_analysis.py <Thesis/kaggle_outputs> <covid19_2_composition.csv> <out prefix>

Order: integrity (no value is read before it passes) -> CT-P1 on C2-MosMed (ids 1807-2535, unit = MosMed study) -> descriptive
C2-overlap (ids 1-1806, unit = nearest COVID19 volume) and COVID19-test (unit = volume).
Engine: core_src/w3_compare.py (pinned SHA-256), functions unchanged, configured for one source (COVID19); 10,000 draws,
default_rng(20261218); fixed order of the unit draws C2-MosMed, C2-overlap, COVID19-test.
"""
import csv, glob, hashlib, importlib.util, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, '..', '..', 'v6_notebook_source', 'core_src', 'w3_compare.py')
ENGINE_SHA16 = '49f14daf32d53251'
SEEDS = (42, 1234, 2024, 3407, 777)
RUNS = {'MADGNet': ('w_e_2026-11-10', 'madgnet', 'efdfb4bc09aa8326'), 'MAD-DINO': ('w9ct_2026-12-20', 'dino_lora', '28613db3006e6c47')}
TARGETS = ('C2-MosMed', 'C2-overlap', 'COVID19-test')
DRAWS, RNG = 10_000, 20261218
problems = []

K, COMP, OUT = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]
raw = open(ENGINE, 'rb').read()
if hashlib.sha256(raw).hexdigest()[:16] != ENGINE_SHA16:
    raise SystemExit('engine is not the pinned w3_compare.py')
spec = importlib.util.spec_from_file_location('w3_compare_engine', ENGINE)
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
E.SEEDS, E.SOURCES, E.SOURCE, E.T_ALL = SEEDS, ('COVID19',), {t: 'COVID19' for t in TARGETS}, TARGETS
E.ARM_VARIANT = {'MADGNet': lambda s: 'madgnet', 'MAD-DINO': lambda s: 'dino_lora'}

comp = {r['covid19_2_id']: r for r in csv.DictReader(open(COMP, newline=''))}
UNIT = {'C2-MosMed': lambda i: comp[i]['mosmed_nearest'].split('__')[0], 'C2-overlap': lambda i: comp[i]['covid19_nearest_volume']}


# ---- integrity (ids, groups, identities; no metric value is read here) ----
runs = {}
for arm, (folder, variant, pipe) in RUNS.items():
    for s in SEEDS:
        ds = sorted(glob.glob(os.path.join(K, folder, 'raw', 'results_history', f'COVID19__{variant}__seed{s}__*')))
        if len(ds) != 1:
            problems.append(f'{arm} seed {s}: {len(ds)} runs')
            continue
        d = ds[0]
        sm = json.load(open(os.path.join(d, 'run_summary.json')))
        cfg = json.load(open(os.path.join(d, 'config.json')))
        rep = open(os.path.join(d, 'final_run_report.txt'), encoding='utf-8', errors='replace').read()
        m = re.search(r'pipeline SHA-256 ([0-9a-f]{16})', rep)
        if (sm.get('mode'), sm.get('dataset'), sm.get('model_variant'), int(sm.get('seed', -1))) != ('train', 'COVID19', variant, s):
            problems.append(f'{d}: identity')
        if not m or m.group(1) != pipe:
            problems.append(f'{d}: pipeline {m.group(1) if m else None} != {pipe}')
        runs[(arm, s)] = dict(dir=d, code=sm.get('code_version'), summary=sm)
# record 2026-12-20 (b) amendment: the stored runs predate the v5_reference_sha256 field -> same code_version string instead
if len({r['code'] for r in runs.values()}) != 1 or None in {r['code'] for r in runs.values()}:
    problems.append(f"code_version differs: {sorted({str(r['code'])[:40] for r in runs.values()})}")


def table(arm, s, target):
    d = runs[(arm, s)]['dir']
    p = os.path.join(d, 'tables' if target == 'COVID19-test' else os.path.join('unseen', 'COVID19_2', 'tables'), 'per_image_metrics.csv')
    rows = {r['id']: r for r in csv.DictReader(open(p, newline=''))}
    if target == 'COVID19-test':
        return rows
    keep = {i: r for i, r in rows.items() if (int(i) >= 1807) == (target == 'C2-MosMed')}
    for i, r in keep.items():
        r['group'] = UNIT[target](i)
    return keep


want = {'C2-MosMed': (728, 50), 'C2-overlap': (1806, 19), 'COVID19-test': (191, 4)}
if not problems:
    for t in TARGETS:
        ref = None
        for (arm, s) in runs:
            rows = table(arm, s, t)
            key = (sorted(rows), [rows[i]['group'] for i in sorted(rows)])
            ref = ref or key
            if key != ref:
                problems.append(f'{t} {arm} seed {s}: ids / units differ')
        if (len(ref[0]), len(set(ref[1]))) != want[t]:
            problems.append(f'{t}: {len(ref[0])} images / {len(set(ref[1]))} units, expected {want[t]}')
    if set(comp) != set(table('MADGNet', 42, 'C2-MosMed')) | set(table('MADGNet', 42, 'C2-overlap')):
        problems.append('COVID19_2 ids differ from the composition file')
print('integrity:', 'PASS' if not problems else 'FAIL', problems[:5])
if problems:
    sys.exit(1)


class CTData:
    def rows(self, arm, seed, target, ref=None):
        return table(arm, seed, target)


data = CTData()
boot = E.Boot(data, draws=DRAWS, seed=RNG)
R = dict(rules='records 2026-12-18 b (Part CT), 2026-12-20 b', engine=ENGINE_SHA16, draws=DRAWS, rng=f'default_rng({RNG})',
         units={t: len(boot.units[t]['names']) for t in TARGETS}, images={t: len(boot.units[t]['ids']) for t in TARGETS})


def lab(c):
    lo, hi = c['ci']
    return 'MAD-DINO better' if lo > 0 else ('MADGNet better' if hi < 0 else 'no reliable difference')


for t in TARGETS:
    for metric in ('DSC', 'IoU'):
        if t != 'C2-MosMed' and metric == 'IoU':
            continue
        c = E.improves(E.compare(data, boot, 'MAD-DINO', 'MADGNet', t, metric=metric), 95)
        c['p_two_sided'] = E.p_two_sided(c['draws'])
        c['label'] = lab(c)
        c['role'] = 'CT-P1 (secondary)' if (t, metric) == ('C2-MosMed', 'DSC') else 'descriptive'
        c.pop('draws')
        R[f'{t} {metric}'] = c


def per_run(arm, s, t):
    rows = table(arm, s, t)
    dsc = np.array([E.fnum(r['DSC']) for r in rows.values()])
    pr = [r['Precision'] for r in rows.values()]
    return dict(mean_dsc=float(100 * dsc.mean()), empty_pred=int(sum(p == '' for p in pr)), dsc_lt_0_1=int((dsc < 0.1).sum()),
                recall=float(100 * np.mean([E.fnum(r['Recall']) for r in rows.values()])))


R['per_run'] = {t: {arm: {s: per_run(arm, s, t) for s in SEEDS} for arm in RUNS} for t in TARGETS}
R['train_hours'] = {arm: {s: (json.load(open(os.path.join(runs[(arm, s)]['dir'], 'timing.json'))).get('total_epoch_time_s') or 0) / 3600
                          for s in SEEDS} for arm in RUNS}
R['best_epoch'] = {arm: {s: runs[(arm, s)]['summary'].get('best_epoch') for s in SEEDS} for arm in RUNS}
json.dump(R, open(OUT + '.json', 'w'), indent=1, default=float)

L = [f"W9 Part CT (records 2026-12-18 b, 2026-12-20 b) | engine w3_compare {ENGINE_SHA16} | {DRAWS} draws, default_rng({RNG}) | integrity PASS",
     'MAD-DINO - MADGNet, DSC / IoU x 100, paired by seed and unit; 95% percentile interval', '']
for k in [k for k in R if k.split(' ')[0] in TARGETS]:
    c = R[k]
    L.append(f"{k:22s} [{c['role']}] delta {c['delta']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]  p {c['p_two_sided']:.4f}  "
             f"MAD-DINO {c['cand_mean']:.2f} vs MADGNet {c['ref_mean']:.2f}  per seed {' '.join(f'{x:+.2f}' for x in c['per_seed'])}  -> {c['label']}"
             f"  ({R['images'][k.split(' ')[0]]} images, {R['units'][k.split(' ')[0]]} units)")
L.append('')
for t in TARGETS:
    for arm in RUNS:
        pr = R['per_run'][t][arm]
        L.append(f"{t:13s} {arm:8s} per seed DSC " + ' '.join(f"{pr[s]['mean_dsc']:.2f}" for s in SEEDS)
                 + f" | empty predictions {sum(pr[s]['empty_pred'] for s in SEEDS)} | DSC<0.1 {sum(pr[s]['dsc_lt_0_1'] for s in SEEDS)} (over 5 runs)")
L.append('')
for arm in RUNS:
    L.append(f"training: {arm:8s} hours " + ' '.join(f"{R['train_hours'][arm][s]:.2f}" for s in SEEDS) + ' | best epoch ' + ' '.join(str(R['best_epoch'][arm][s]) for s in SEEDS))
open(OUT + '.txt', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
