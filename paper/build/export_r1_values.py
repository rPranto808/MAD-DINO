"""Revision R1 (record 2026-12-20 i): exports every value the R1 tables and Fig. 2 need that is not already in recomputed/*.json,
computed DIRECTLY from the per-image CSV files through the explicit W9 run map (Thesis/analysis/w9_rules/w9_analysis.py,
sections 1-2, re-run unchanged with their integrity and self-checks), and cross-checks them against the recorded W9 analysis.

Output: recomputed/r1_values.json
  means[arm][target]   five-run mean DSC x 100, SD over runs, per-run means (all W9 arms; 9, 11 or 2 targets)
  per_image[arm][t]    per-image DSC x 100 averaged over the five runs, untouched sets (Fig. 2c)
  cost[arm][source]    recorded W9 cost + GFLOPs and peak inference memory from each run's efficiency.json (mean over runs)
  ct                   CT per-run means (ct_results.json) and the COVID19 split sizes
usage: python -I export_r1_values.py"""
import glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
K = f'{TH}/kaggle_outputs'
W9A = f'{TH}/analysis/w9_rules/w9_analysis.py'
src = open(W9A, encoding='utf-8').read()
cut = src.index('# ---------------------------------------------------------------- (3) analysis')
argv0 = sys.argv
scratch = os.path.join(HERE, 'recomputed', '_w9a_checks')
sys.argv = [W9A, K, scratch]
NS = {'__name__': 'w9a', '__file__': W9A}
exec(compile(src[:cut], W9A, 'exec'), NS)
sys.argv = argv0
assert not NS['PROBLEMS'], NS['PROBLEMS']
WC, DATA, SEEDS = NS['WC'], NS['DATA'], NS['SEEDS']
W9J = json.load(open(f'{TH}/analysis/w9_2026-12-20/w9_analysis.json', encoding='utf-8'))
CTJ = json.load(open(f'{TH}/analysis/w9_ct_2026-12-20/ct_results.json', encoding='utf-8'))
checks = []

means = {}
for arm in NS['VARIANT']:
    means[arm] = {}
    for t in NS['arm_targets'](arm):
        m, per = NS['mean_metric'](arm, t)
        n = len(DATA.rows(arm, SEEDS[0], t))
        means[arm][t] = dict(mean=m, sd=float(np.std(per, ddof=1)), per_run=per, n=n)
        rec = W9J['means_part_B'].get(arm, {}).get(t)
        if rec is None and t in W9J['means_part_U'].get(arm, {}):
            rec = W9J['means_part_U'][arm][t]['DSC']
        if rec is not None:
            checks.append((f'{arm} {t}', abs(rec - m) < 1e-9))
        if t in W9J['means_part_U'].get(arm, {}):
            checks.append((f'{arm} {t} per seed', max(abs(a - b) for a, b in zip(per, W9J['means_part_U'][arm][t]['DSC_per_seed'])) < 1e-9))

per_image = {}
for arm in NS['VARIANT']:
    for t in NS['UNTOUCHED']:
        runs = [DATA.rows(arm, s, t) for s in SEEDS]
        ids = sorted(runs[0])
        assert all(sorted(r) == ids for r in runs)
        v = 100 * np.array([np.mean([WC.fnum(r[i]['DSC']) for r in runs]) for i in ids])
        per_image.setdefault(arm, {})[t] = v.tolist()
        checks.append((f'per-image mean = dataset mean {arm} {t}', abs(v.mean() - means[arm][t]['mean']) < 1e-9))

cost = {}
for arm, srcs in W9J['cost'].items():
    cost[arm] = {}
    for s, c in srcs.items():
        g, im = [], []
        for seed in SEEDS:
            d = NS['TRAIN'][(arm, s, seed)]
            e = json.load(open(os.path.join(d, 'tables', 'efficiency.json')))
            g.append(float(e['GFLOPs_inference']) if e.get('GFLOPs_inference') not in (None, '') else float('nan'))
            im.append(float(e['peak_infer_mem_MB']) if e.get('peak_infer_mem_MB') not in (None, '') else float('nan'))
        cost[arm][s] = dict(c, gflops=float(np.nanmean(g)) if np.isfinite(g).any() else None,
                            infer_mem_MB=float(np.nanmean(im)) if np.isfinite(im).any() else None, gflops_runs=g)

# COVID19 split sizes (dataset_validation / statistics of one MAD-DINO CT run)
d = sorted(glob.glob(f'{K}/w9ct_2026-12-20/raw/results_history/COVID19__dino_lora__seed42__*'))[0]
dv = json.load(open(os.path.join(d, 'dataset_validation.json')))
ct = dict(per_run=CTJ['per_run'], train_hours=CTJ['train_hours'], dataset_validation_keys=list(dv)[:40],
          empty_total={t: {a: int(sum(v['empty_pred'] for v in CTJ['per_run'][t][a].values())) for a in CTJ['per_run'][t]} for t in CTJ['per_run']},
          run_mean={t: {a: float(np.mean([v['mean_dsc'] for v in CTJ['per_run'][t][a].values()])) for a in CTJ['per_run'][t]} for t in CTJ['per_run']},
          run_sd={t: {a: float(np.std([v['mean_dsc'] for v in CTJ['per_run'][t][a].values()], ddof=1)) for a in CTJ['per_run'][t]} for t in CTJ['per_run']})
for k in ('n_train', 'n_val', 'n_test', 'counts', 'split_counts', 'splits'):
    if k in dv:
        ct['split'] = dv[k]
ds = os.path.join(d, 'tables', 'dataset_statistics.json')
if os.path.isfile(ds):
    st = json.load(open(ds))
    ct['dataset_statistics_keys'] = list(st)[:40]
    for k in ('train', 'val', 'test'):
        if k in st:
            ct.setdefault('split_stats', {})[k] = st[k] if not isinstance(st[k], dict) else {kk: st[k][kk] for kk in list(st[k])[:6]}

nf = [n for n, ok in checks if not ok]
print(f'checks: {len(checks) - len(nf)} / {len(checks)} passed', nf[:5])
assert not nf
json.dump(dict(record='Thesis/WavDisNet_Pilot_Plan.md record 2026-12-20 (i)', means=means, per_image=per_image, cost=cost, ct=ct,
               checks=f'{len(checks)} / {len(checks)} passed'),
          open(os.path.join(HERE, 'recomputed', 'r1_values.json'), 'w', encoding='utf-8'), indent=1, default=float)
print('wrote recomputed/r1_values.json')
print('CT split info:', json.dumps({k: ct.get(k) for k in ('split', 'split_stats', 'dataset_validation_keys', 'dataset_statistics_keys')})[:1500])
print('CT empty totals:', ct['empty_total'], 'means', {t: {a: round(v, 2) for a, v in x.items()} for t, x in ct['run_mean'].items()})
print('GFLOPs:', {a: {s: (round(c['gflops'], 1) if c['gflops'] else None) for s, c in v.items()} for a, v in cost.items()})
