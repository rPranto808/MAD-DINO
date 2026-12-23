"""W7 ablation analysis (plan records 2026-11-25 a, section 3, and 2026-11-26 a). Descriptive; it selects nothing and MAD-DINO
stays the final model. Reads run files and per-image CSV files only; executes nothing from them.

- Controls re-computed from the per-image files: each shard's `dino_lora_r` (Kvasir, seed 42) vs the stored W-S4 run, every
  set and the macro within 1.0 DSC point; also equal to the shard's own control_check.json (1e-3).
- Arms vs MAD-DINO (W3- = `dino_lora`, the stored W-S4 runs, same seeds): R4 `dino_lora_r4`, R16 `dino_lora_r16`, QKV
  `dino_lora_qkv`, FT `dino_ft`, and (record 2026-11-26 a) W1 `dino` (frozen, no LoRA). Engine: core_src/w3_compare.py
  unchanged (paired two-level bootstrap, seeds then units = per-image `group`), 10,000 draws, default_rng(20261125), 95 %.
  Macro over the seven sets Kvasir test, CVC-300, CVC-ColonDB, ETIS, CVC-ClinicDB-dev, BUSI test, STU.
  Label: 'higher' if the macro interval is above 0, 'lower' if below 0, else 'no reliable difference'.
- Cost: trainable parameters (efficiency.json trainable_M), training time (timing.json total_train_time_s, epochs_run), peak
  training memory (max epoch_metrics.csv peak_mem_GB), latency (efficiency.json); mean over five seeds per source.

usage: python -I w7_analysis.py <recorded reference results_history> <W-S4 raw results_history> <shard A history>
                                <shard B history> <shard C history> <out prefix>
"""
import csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'v6_notebook_source', 'core_src'))
import w3_compare as WC                                                  # noqa: E402  (unchanged W-E functions)

REF, WS4, HA, HB, HC, OUT = sys.argv[1:7]
SEEDS = WC.SEEDS
ARMS = {'R4': 'dino_lora_r4', 'R16': 'dino_lora_r16', 'QKV': 'dino_lora_qkv', 'FT': 'dino_ft'}
for a, v in ARMS.items():
    WC.ARM_VARIANT[a] = (lambda vv: (lambda s: vv))(v)
NAMES = {'W1': 'Frozen DINOv2, no LoRA', 'R4': 'LoRA rank 4 (q, v)', 'W3-': 'MAD-DINO: LoRA rank 8 (q, v)',
         'R16': 'LoRA rank 16 (q, v)', 'QKV': 'LoRA rank 8 (q, k, v)', 'FT': 'Full fine-tuning'}
ORDER = ('W1', 'R4', 'W3-', 'R16', 'QKV', 'FT')
TARGETS = ('Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'BUSI', 'STU')
KV_SETS = ('Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev')
WS4_RUNS = {('Kvasir', 42): 'Kvasir__dino_lora__seed42__20261108-105242Z', ('Kvasir', 1234): 'Kvasir__dino_lora__seed1234__20261108-105242Z',
            ('Kvasir', 2024): 'Kvasir__dino_lora__seed2024__20261108-113012Z', ('Kvasir', 3407): 'Kvasir__dino_lora__seed3407__20261108-112012Z',
            ('Kvasir', 777): 'Kvasir__dino_lora__seed777__20261108-120143Z', ('BUSI', 42): 'BUSI__dino_lora__seed42__20261108-115242Z',
            ('BUSI', 1234): 'BUSI__dino_lora__seed1234__20261108-121812Z', ('BUSI', 2024): 'BUSI__dino_lora__seed2024__20261108-123643Z',
            ('BUSI', 3407): 'BUSI__dino_lora__seed3407__20261108-124843Z', ('BUSI', 777): 'BUSI__dino_lora__seed777__20261108-130243Z'}
L, problems = [], []

data = WC.Data(REF, sessions=(HA, HB, HC))
# ---- where every compared run comes from: MAD-DINO / W1 = recorded; the W7 arms = this session's shards
for (src, s), rid in WS4_RUNS.items():
    d, origin = data.train[(src, 'dino_lora', s)]
    if os.path.basename(d) != rid or origin != 'recorded':
        problems.append(f'MAD-DINO {src} seed {s}: {os.path.basename(d)} ({origin}), expected the stored W-S4 run {rid}')
for a, v in ARMS.items():
    for src in ('Kvasir', 'BUSI'):
        for s in SEEDS:
            e = data.train.get((src, v, s))
            if e is None or not e[1].startswith('session'):
                problems.append(f'{a} {src} seed {s}: {e}')
for src in ('Kvasir', 'BUSI'):
    for s in SEEDS:
        if data.train[(src, 'dino', s)][1] != 'recorded':
            problems.append(f'W1 {src} seed {s} not from the recorded files')

# ---- controls, re-computed from the per-image files
def dsc_mean(path):
    rows = list(csv.DictReader(open(path, newline='', encoding='utf-8')))
    return 100 * float(np.mean([WC.fnum(r['DSC']) for r in rows])), len(rows)


controls = {}
for shard, h in (('A', HA), ('B', HB), ('C', HC)):
    runs = WC.load_train_runs(h)
    d = runs[('Kvasir', 'dino_lora_r', 42)]
    cc = json.load(open(os.path.join(os.path.dirname(h), 'control_check.json')))
    sets = {}
    for t in KV_SETS:
        sub = 'tables' if t == 'Kvasir' else os.path.join('unseen', t, 'tables')
        m, n = dsc_mean(os.path.join(d, sub, 'per_image_metrics.csv'))
        r = 100 * float(np.mean([WC.fnum(x['DSC']) for x in data.rows('W3-', 42, t).values()]))
        sets[t] = dict(dsc=m, ref=r, diff=m - r, n=n)
        if abs(cc['sets'][t]['dsc'] - m) > 1e-3 or abs(cc['reference'][t] - r) > 1e-3:
            problems.append(f'control {shard} {t}: control_check.json {cc["sets"][t]["dsc"]} / {cc["reference"][t]} vs re-computed {m:.4f} / {r:.4f}')
    md = float(np.mean([v['diff'] for v in sets.values()]))
    ok = all(abs(v['diff']) <= 1.0 for v in sets.values()) and abs(md) <= 1.0
    controls[shard] = dict(run=os.path.basename(d), sets=sets, macro_diff=md, passed=ok)
    L.append(f'control shard {shard} ({os.path.basename(d)}): ' + ', '.join(f'{t} {v["diff"]:+.3f}' for t, v in sets.items())
             + f' | macro {md:+.3f} -> {"PASS" if ok else "FAIL"}')
    if not ok:
        problems.append(f'control shard {shard} FAILED: its runs must not be compared')

# ---- arms vs MAD-DINO
boot = WC.Boot(data, draws=WC.DRAWS, seed=20261125)


def label(lo, hi):
    return 'higher' if lo > 0 else ('lower' if hi < 0 else 'no reliable difference')


means = {a: {t: float(np.mean([100 * np.mean([WC.fnum(x['DSC']) for x in data.rows(a, s, t).values()]) for s in SEEDS]))
             for t in TARGETS} for a in ORDER}
res = {}
for a in [x for x in ORDER if x != 'W3-']:
    comps = []
    for t in TARGETS:
        c = WC.improves(WC.compare(data, boot, a, 'W3-', t), 95)
        comps.append(c)
    m = WC.macro(comps, 95)
    res[a] = dict(name=NAMES[a], variant=ARMS.get(a, 'dino'),
                  per_target={c['target']: dict(delta=c['delta'], ci=c['ci'], per_seed=c['per_seed'],
                                                seeds_positive=int(sum(x > 0 for x in c['per_seed'])), p=WC.p_two_sided(c['draws']),
                                                label=label(*c['ci']), arm_mean=c['cand_mean'] * 1.0, mad_dino_mean=c['ref_mean'] * 1.0)
                              for c in comps},
                  macro=dict(delta=m['delta'], ci=m['ci'], p=WC.p_two_sided(m['draws']), label=label(*m['ci'])))
    for c in comps:
        if abs(c['cand_mean'] - means[a][c['target']]) > 1e-6 or abs(c['ref_mean'] - means['W3-'][c['target']]) > 1e-6:
            problems.append(f'{a} {c["target"]}: compare() means differ from the per-seed means')

# ---- cost
def cost(history, prefix_of, srcs=('Kvasir', 'BUSI')):
    out = {}
    for src in srcs:
        vals = []
        for s in SEEDS:
            d = prefix_of(history, src, s)
            t = json.load(open(os.path.join(d, 'timing.json')))
            e = json.load(open(os.path.join(d, 'tables', 'efficiency.json')))
            pk = max(WC.fnum(r['peak_mem_GB']) for r in csv.DictReader(open(os.path.join(d, 'epoch_metrics.csv'), newline='')))
            vals.append(dict(trainable_M=e['trainable_M'], params_M=e['params_M'], train_min=t['total_train_time_s'] / 60,
                             epochs=t['epochs_run'], min_per_epoch=t['total_train_time_s'] / 60 / t['epochs_run'], peak_GB=pk,
                             latency_ms=e['latency_ms_median'], gpu=e['gpu']))
        out[src] = {k: (float(np.mean([v[k] for v in vals])) if k != 'gpu' else sorted({v[k] for v in vals})) for k in vals[0]}
    return out


def by_variant(variant):
    def f(history, src, s):
        ds = [x for x in os.listdir(history) if x.startswith(f'{src}__{variant}__seed{s}__')]
        if len(ds) != 1:
            raise RuntimeError(f'{history}: {src} {variant} seed {s} -> {ds}')
        return os.path.join(history, ds[0])
    return f


costs = {'W1': cost(WS4, by_variant('dino')), 'W3-': cost(WS4, by_variant('dino_lora'))}
for a, v in ARMS.items():
    hs = [h for h in (HA, HB, HC) if any(x.startswith(f'Kvasir__{v}__') or x.startswith(f'BUSI__{v}__') for x in os.listdir(h))]
    per = {}
    for h in hs:
        srcs = tuple(src for src in ('Kvasir', 'BUSI') if any(x.startswith(f'{src}__{v}__') for x in os.listdir(h)))
        per.update(cost(h, by_variant(v), srcs))
    costs[a] = per
ctl_cost = {}
for shard, h in (('A', HA), ('B', HB), ('C', HC)):
    d = by_variant('dino_lora_r')(h, 'Kvasir', 42)
    t = json.load(open(os.path.join(d, 'timing.json')))
    pk = max(WC.fnum(r['peak_mem_GB']) for r in csv.DictReader(open(os.path.join(d, 'epoch_metrics.csv'), newline='')))
    e = json.load(open(os.path.join(d, 'tables', 'efficiency.json')))
    ctl_cost[shard] = dict(train_min=t['total_train_time_s'] / 60, epochs=t['epochs_run'],
                           min_per_epoch=t['total_train_time_s'] / 60 / t['epochs_run'], peak_GB=pk, latency_ms=e['latency_ms_median'])

# ---- report
L.insert(0, 'W7 ablation analysis (records 2026-11-25 a section 3, 2026-11-26 a); DSC x 100; DESCRIPTIVE, selects nothing')
L.append('')
L.append('mean DSC over 5 seeds' + ''.join(f'{t[:11]:>13s}' for t in TARGETS) + f'{"macro":>9s}')
for a in ORDER:
    L.append(f'{NAMES[a][:28]:28s}' + ''.join(f'{means[a][t]:13.2f}' for t in TARGETS) + f'{np.mean(list(means[a].values())):9.2f}')
L.append('')
L.append('arm - MAD-DINO: delta [95 % CI] (seeds > 0)')
for a, r in res.items():
    L.append(f'{r["name"]}:')
    for t, c in r['per_target'].items():
        L.append(f'   {t:17s} {c["delta"]:+6.2f} [{c["ci"][0]:+6.2f}, {c["ci"][1]:+6.2f}] ({c["seeds_positive"]}/5)  {c["label"]}')
    m = r['macro']
    L.append(f'   {"MACRO (7 sets)":17s} {m["delta"]:+6.2f} [{m["ci"][0]:+6.2f}, {m["ci"][1]:+6.2f}]  p {m["p"]:.4f}  -> {m["label"]}')
L.append('')
L.append('cost (mean over 5 seeds): trainable M | train min | epochs | min/epoch | peak train GB | latency ms')
for a in ORDER:
    for src, c in costs[a].items():
        L.append(f'   {NAMES[a][:28]:28s} {src:6s} {c["trainable_M"]:8.3f} {c["train_min"]:8.1f} {c["epochs"]:6.1f} {c["min_per_epoch"]:7.2f}'
                 f' {c["peak_GB"]:7.2f} {c["latency_ms"]:7.2f}  {c["gpu"]}')
for shard, c in ctl_cost.items():
    L.append(f'   control MAD-DINO shard {shard} Kvasir s42: {c["train_min"]:.1f} min, {c["epochs"]} epochs, {c["min_per_epoch"]:.2f} min/epoch, peak {c["peak_GB"]:.2f} GB, latency {c["latency_ms"]:.2f} ms')
L.append('')
L.append('problems: ' + ('; '.join(problems) if problems else 'none'))
json.dump(dict(record='Thesis/WavDisNet_Pilot_Plan.md, records 2026-11-25 (a) section 3 and 2026-11-26 (a)', problems=problems,
               controls=controls, means=means, comparisons=res, cost=costs, control_cost=ctl_cost, names=NAMES, order=ORDER,
               targets=TARGETS, bootstrap=dict(draws=WC.DRAWS, rng='default_rng(20261125)', level=95, units='per-image group (W-E)')),
          open(OUT + '.json', 'w', encoding='utf-8'), indent=1)
open(OUT + '.txt', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
