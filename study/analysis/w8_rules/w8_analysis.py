"""W8 Part A analysis (plan records 2026-11-28 b, Part A, and 2026-11-29 a). Descriptive; it selects nothing and MAD-DINO
stays the final model. Reads run files and per-image CSV files only; executes nothing from them.

- Control re-computed from the per-image files: this session's `dino_lora_r` (Kvasir, seed 42) vs the stored W-S4 run,
  every Kvasir set and the macro within 1.0 DSC point; also equal to control_check.json (1e-3).
- Engine: core_src/w3_compare.py unchanged (paired two-level bootstrap, seeds then units = per-image `group`), 10,000 draws,
  default_rng(20261125), 95 %; macro over the seven sets. Arms: W1 `dino`, W3- `dino_lora` (recorded), LIN `dino_lin`,
  LLIN `dino_lora_lin` (this session).
- Contrasts: adaptation | linear = LLIN - LIN; adaptation | W decoder = W3- - W1; decoder | frozen = W1 - LIN;
  decoder | LoRA = W3- - LLIN; interaction = (W3- - W1) - (LLIN - LIN) (draws = difference of the two adaptation draws);
  LIN - W3-, LLIN - W3-.
- Cost by the W7 definitions (record 2026-11-26 a).

usage: python -I w8_analysis.py <recorded W-E results_history> <W8 session raw dir> <out prefix>
"""
import csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'v6_notebook_source', 'core_src'))
import w3_compare as WC                                                  # noqa: E402  (unchanged W-E functions)

REF, RAW, OUT = sys.argv[1:4]
HS = os.path.join(RAW, 'results_history')
SEEDS = WC.SEEDS
WC.ARM_VARIANT['LIN'] = lambda s: 'dino_lin'
WC.ARM_VARIANT['LLIN'] = lambda s: 'dino_lora_lin'
NAMES = {'LIN': 'Frozen DINOv2 + linear decoder', 'LLIN': 'LoRA r8 + linear decoder',
         'W1': 'Frozen DINOv2 + MAD-DINO decoder (W1)', 'W3-': 'MAD-DINO: LoRA r8 + MAD-DINO decoder'}
ORDER = ('LIN', 'LLIN', 'W1', 'W3-')
TARGETS = ('Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'BUSI', 'STU')
KV_SETS = ('Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev')
CONTRASTS = [('adaptation | linear decoder', 'LLIN', 'LIN'), ('adaptation | MAD-DINO decoder', 'W3-', 'W1'),
             ('decoder | frozen encoder', 'W1', 'LIN'), ('decoder | LoRA', 'W3-', 'LLIN'),
             ('linear arm - MAD-DINO', 'LIN', 'W3-'), ('LoRA linear arm - MAD-DINO', 'LLIN', 'W3-')]
WS4_K42 = 'Kvasir__dino_lora__seed42__20261108-105242Z'
L, problems = [], []

data = WC.Data(REF, sessions=(HS,))
for a in ('W1', 'W3-'):
    for src in ('Kvasir', 'BUSI'):
        for s in SEEDS:
            if data.train[(src, WC.ARM_VARIANT[a](s), s)][1] != 'recorded':
                problems.append(f'{a} {src} seed {s} not from the recorded files')
for a in ('LIN', 'LLIN'):
    for src in ('Kvasir', 'BUSI'):
        for s in SEEDS:
            e = data.train.get((src, WC.ARM_VARIANT[a](s), s))
            if e is None or e[1] != 'session 1':
                problems.append(f'{a} {src} seed {s}: {e}')
if os.path.basename(data.train[('Kvasir', 'dino_lora', 42)][0]) != WS4_K42:
    problems.append('MAD-DINO Kvasir seed 42 is not the stored W-S4 run')


def dsc_mean(path):
    rows = list(csv.DictReader(open(path, newline='', encoding='utf-8')))
    return 100 * float(np.mean([WC.fnum(r['DSC']) for r in rows])), len(rows)


# ---- control, re-computed from the per-image files
d = WC.load_train_runs(HS)[('Kvasir', 'dino_lora_r', 42)]
cc = json.load(open(os.path.join(RAW, 'control_check.json')))
sets = {}
for t in KV_SETS:
    sub = 'tables' if t == 'Kvasir' else os.path.join('unseen', t, 'tables')
    m, n = dsc_mean(os.path.join(d, sub, 'per_image_metrics.csv'))
    r = 100 * float(np.mean([WC.fnum(x['DSC']) for x in data.rows('W3-', 42, t).values()]))
    sets[t] = dict(dsc=m, ref=r, diff=m - r, n=n)
    if abs(cc['sets'][t]['dsc'] - m) > 1e-3 or abs(cc['reference'][t] - r) > 1e-3:
        problems.append(f'control {t}: control_check.json {cc["sets"][t]["dsc"]} / {cc["reference"][t]} vs re-computed {m:.4f} / {r:.4f}')
md = float(np.mean([v['diff'] for v in sets.values()]))
ctl_ok = all(abs(v['diff']) <= 1.0 for v in sets.values()) and abs(md) <= 1.0
control = dict(run=os.path.basename(d), sets=sets, macro_diff=md, passed=ctl_ok)
L.append(f'control ({os.path.basename(d)}): ' + ', '.join(f'{t} {v["diff"]:+.3f}' for t, v in sets.items())
         + f' | macro {md:+.3f} -> {"PASS" if ctl_ok else "FAIL"}')
if not ctl_ok:
    problems.append('control FAILED: no comparison is reported (record 2026-11-29 a)')


def label(lo, hi):
    return 'higher' if lo > 0 else ('lower' if hi < 0 else 'no reliable difference')


means = {a: {t: float(np.mean([100 * np.mean([WC.fnum(x['DSC']) for x in data.rows(a, s, t).values()]) for s in SEEDS]))
             for t in TARGETS} for a in ORDER}
res, draws = {}, {}
if ctl_ok:
    boot = WC.Boot(data, draws=WC.DRAWS, seed=20261125)
    for name, a, b in CONTRASTS:
        comps = [WC.improves(WC.compare(data, boot, a, b, t), 95) for t in TARGETS]
        m = WC.macro(comps, 95)
        draws[name] = dict(per_target={c['target']: c['draws'] for c in comps}, macro=m['draws'])
        res[name] = dict(cand=a, ref=b,
                         per_target={c['target']: dict(delta=c['delta'], ci=c['ci'], per_seed=c['per_seed'],
                                                       seeds_positive=int(sum(x > 0 for x in c['per_seed'])),
                                                       p=WC.p_two_sided(c['draws']), label=label(*c['ci']))
                                     for c in comps},
                         macro=dict(delta=m['delta'], ci=m['ci'], p=WC.p_two_sided(m['draws']), label=label(*m['ci'])))
        for c in comps:
            if abs(c['cand_mean'] - means[a][c['target']]) > 1e-6 or abs(c['ref_mean'] - means[b][c['target']]) > 1e-6:
                problems.append(f'{name} {c["target"]}: compare() means differ from the per-seed means')
    # interaction = (W3- - W1) - (LLIN - LIN)
    A1, A0 = draws['adaptation | MAD-DINO decoder'], draws['adaptation | linear decoder']
    per = {}
    for t in TARGETS:
        dlt = res['adaptation | MAD-DINO decoder']['per_target'][t]['delta'] - res['adaptation | linear decoder']['per_target'][t]['delta']
        dr = A1['per_target'][t] - A0['per_target'][t]
        lo, hi = WC.pct(dr, 95)
        per[t] = dict(delta=dlt, ci=[lo, hi], p=WC.p_two_sided(dr), label=label(lo, hi))
    dm = res['adaptation | MAD-DINO decoder']['macro']['delta'] - res['adaptation | linear decoder']['macro']['delta']
    drm = A1['macro'] - A0['macro']
    lo, hi = WC.pct(drm, 95)
    res['interaction: (adaptation | MAD-DINO decoder) - (adaptation | linear decoder)'] = dict(
        cand='W3- - W1', ref='LLIN - LIN', per_target=per, macro=dict(delta=dm, ci=[lo, hi], p=WC.p_two_sided(drm), label=label(lo, hi)))
    # cross-check: the recomputed adaptation | MAD-DINO decoder equals -(W1 - MAD-DINO) of W7 (record 2026-11-26 b: -5.82)
    w7 = json.load(open(os.path.join(HERE, '..', 'w7_2026-11-26', 'w7_analysis.json')))['comparisons']['W1']['macro']
    if abs(res['adaptation | MAD-DINO decoder']['macro']['delta'] + w7['delta']) > 1e-9 or \
            abs(res['adaptation | MAD-DINO decoder']['macro']['ci'][0] + w7['ci'][1]) > 1e-6:
        problems.append(f'W3- - W1 macro {res["adaptation | MAD-DINO decoder"]["macro"]} is not -(W7 W1 - MAD-DINO) {w7}')


# ---- cost
def cost(history, variant, srcs=('Kvasir', 'BUSI')):
    out = {}
    for src in srcs:
        vals = []
        for s in SEEDS:
            ds = [x for x in os.listdir(history) if x.startswith(f'{src}__{variant}__seed{s}__')]
            if len(ds) != 1:
                raise RuntimeError(f'{history}: {src} {variant} seed {s} -> {ds}')
            dd = os.path.join(history, ds[0])
            t = json.load(open(os.path.join(dd, 'timing.json')))
            e = json.load(open(os.path.join(dd, 'tables', 'efficiency.json')))
            pk = max(WC.fnum(r['peak_mem_GB']) for r in csv.DictReader(open(os.path.join(dd, 'epoch_metrics.csv'), newline='')))
            be = json.load(open(os.path.join(dd, 'run_summary.json'))).get('best_epoch')
            vals.append(dict(trainable_M=e['trainable_M'], params_M=e['params_M'], train_min=t['total_train_time_s'] / 60,
                             epochs=t['epochs_run'], best_epoch=be, min_per_epoch=t['total_train_time_s'] / 60 / t['epochs_run'],
                             peak_GB=pk, latency_ms=e['latency_ms_median'], gpu=e['gpu']))
        out[src] = {k: (float(np.mean([v[k] for v in vals])) if k != 'gpu' else sorted({v[k] for v in vals})) for k in vals[0]}
    return out


costs = {'LIN': cost(HS, 'dino_lin'), 'LLIN': cost(HS, 'dino_lora_lin'), 'W1': cost(REF, 'dino'), 'W3-': cost(REF, 'dino_lora')}
t = json.load(open(os.path.join(d, 'timing.json')))
e = json.load(open(os.path.join(d, 'tables', 'efficiency.json')))
pk = max(WC.fnum(r['peak_mem_GB']) for r in csv.DictReader(open(os.path.join(d, 'epoch_metrics.csv'), newline='')))
ctl_cost = dict(train_min=t['total_train_time_s'] / 60, epochs=t['epochs_run'], min_per_epoch=t['total_train_time_s'] / 60 / t['epochs_run'],
                peak_GB=pk, latency_ms=e['latency_ms_median'])

# ---- report
L.insert(0, 'W8 Part A analysis (records 2026-11-28 b, 2026-11-29 a); DSC x 100; DESCRIPTIVE, selects nothing')
L.append('')
L.append(f'{"mean DSC over 5 seeds":38s}' + ''.join(f'{x[:11]:>12s}' for x in TARGETS) + f'{"macro":>8s}')
for a in ORDER:
    L.append(f'{NAMES[a][:38]:38s}' + ''.join(f'{means[a][x]:12.2f}' for x in TARGETS) + f'{np.mean(list(means[a].values())):8.2f}')
L.append('')
L.append('contrasts: delta [95 % CI] (seeds > 0 of 5) label')
for name, r in res.items():
    L.append(f'{name}  ({r["cand"]} vs {r["ref"]}):')
    for x, c in r['per_target'].items():
        sp = f' ({c["seeds_positive"]}/5)' if 'seeds_positive' in c else ''
        L.append(f'   {x:17s} {c["delta"]:+6.2f} [{c["ci"][0]:+6.2f}, {c["ci"][1]:+6.2f}]{sp}  {c["label"]}')
    m = r['macro']
    L.append(f'   {"MACRO (7 sets)":17s} {m["delta"]:+6.2f} [{m["ci"][0]:+6.2f}, {m["ci"][1]:+6.2f}]  p {m["p"]:.4f}  -> {m["label"]}')
L.append('')
L.append('cost (mean over 5 seeds): trainable M | train min | epochs | best epoch | min/epoch | peak train GB | latency ms')
for a in ORDER:
    for src, c in costs[a].items():
        L.append(f'   {NAMES[a][:38]:38s} {src:6s} {c["trainable_M"]:8.6f} {c["train_min"]:7.1f} {c["epochs"]:6.1f} {c["best_epoch"]:6.1f}'
                 f' {c["min_per_epoch"]:6.2f} {c["peak_GB"]:6.2f} {c["latency_ms"]:7.2f}  {c["gpu"]}')
L.append(f'   control MAD-DINO (this session) Kvasir s42: {ctl_cost["train_min"]:.1f} min, {ctl_cost["epochs"]} epochs, '
         f'{ctl_cost["min_per_epoch"]:.2f} min/epoch, peak {ctl_cost["peak_GB"]:.2f} GB, latency {ctl_cost["latency_ms"]:.2f} ms')
L.append('')
L.append('problems: ' + ('; '.join(problems) if problems else 'none'))
json.dump(dict(record='Thesis/WavDisNet_Pilot_Plan.md, records 2026-11-28 (b) Part A and 2026-11-29 (a)', problems=problems,
               control=control, means=means, contrasts=res, cost=costs, control_cost=ctl_cost, names=NAMES, order=ORDER, targets=TARGETS,
               bootstrap=dict(draws=WC.DRAWS, rng='default_rng(20261125)', level=95, units='per-image group (W-E)')),
          open(OUT + '.json', 'w', encoding='utf-8'), indent=1)
open(OUT + '.txt', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
