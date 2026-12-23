"""W9 Part U (registered) and Part B (descriptive) analysis: plan records 2026-12-18 (b, c) and 2026-12-20 (g).
Reads run summaries and per-image CSV files only; executes nothing from them. MAD-DINO stays the final model.

usage: python -I w9_analysis.py <Thesis/kaggle_outputs> <out dir> [--check-only]

Order: (1) integrity of the explicit run map; (2) self-checks against recorded values (W-E table of the paper's models,
W-E post hoc held-out deltas, X - X = 0); (3) only if (1) and (2) pass: Part U, sensitivity, Part B, cost.
With --check-only it stops after (2) and prints no new value.
"""
import csv, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'v6_notebook_source', 'core_src'))
import w3_compare as WC                                                  # noqa: E402  (unchanged W-E functions)

K, OUT = sys.argv[1], sys.argv[2]
CHECK_ONLY = '--check-only' in sys.argv
RECOMP = os.path.join(HERE, '..', '..', '..', 'paper', 'build', 'recomputed')
os.makedirs(OUT, exist_ok=True)


def H(f):
    return os.path.join(K, f, 'raw', 'results_history')


REF = H('w_e_2026-11-10')
UF, UCUF = H('w9uf_2026-12-20'), H('w9uc_uf_2026-12-20c')
SLH, SAMH, MDH, RCH = H('w9b_sl_2026-12-20'), H('w9b_sam_2026-12-20'), H('w9b_md_2026-12-20b'), H('w9b_rc_2026-12-20b')
UCSLRC, UCSAM = H('w9uc_slrc_2026-12-20c'), H('w9uc_sam_2026-12-20c')

SEEDS = WC.SEEDS
DEV = ('Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'BUSI', 'STU')
EXPOSED = ('PolypGen', 'BUS-BRA')
UNTOUCHED = ('BrEaST', 'BUS-UCLM')
EVAL_T = EXPOSED + UNTOUCHED
WC.SOURCE = dict(WC.SOURCE_OF, **{'PolypGen': 'Kvasir', 'BUS-BRA': 'BUSI', 'BrEaST': 'BUSI', 'BUS-UCLM': 'BUSI'})
VARIANT = {'MADGNet': 'madgnet', 'W1': 'dino', 'MAD-DINO': 'dino_lora', 'FT': 'dino_ft', 'QKV': 'dino_lora_qkv',
           'SL': 'madgnet_sl', 'MD': 'madgnet_dino', 'RC': 'randconv', 'SAM': 'sam_lora'}
NAMES = {'MADGNet': 'MADGNet (stored)', 'W1': 'Frozen DINOv2 + MAD-DINO decoder', 'MAD-DINO': 'MAD-DINO (stored)',
         'FT': 'Full fine-tuning (W9 Part F)', 'QKV': 'LoRA on q,k,v (W9 Part F)', 'SL': 'MADGNet + MAD-DINO loss',
         'MD': 'MADGNet decoder on DINOv2 + LoRA', 'RC': 'MADGNet + RandConv', 'SAM': 'SAM ViT-B + LoRA (SAMed-type)'}
TRAIN_HIST = {'MADGNet': REF, 'W1': REF, 'MAD-DINO': REF, 'FT': UF, 'QKV': UF, 'SL': SLH, 'MD': MDH, 'RC': RCH, 'SAM': SAMH}
SRC_OF_ARM = {a: (('BUSI',) if a in ('FT', 'QKV') else ('Kvasir', 'BUSI')) for a in VARIANT}
_stored = {'PolypGen': REF, 'BUS-BRA': REF, 'BrEaST': UF, 'BUS-UCLM': UCUF}
EVAL_HIST = {'MADGNet': _stored, 'W1': _stored, 'MAD-DINO': _stored,
             'FT': {'BrEaST': UF, 'BUS-UCLM': UCUF}, 'QKV': {'BrEaST': UF, 'BUS-UCLM': UCUF},
             'SL': {'PolypGen': SLH, 'BUS-BRA': SLH, 'BrEaST': SLH, 'BUS-UCLM': UCSLRC},
             'MD': {'PolypGen': MDH, 'BUS-BRA': MDH, 'BrEaST': MDH, 'BUS-UCLM': MDH},
             'RC': {'PolypGen': RCH, 'BUS-BRA': RCH, 'BrEaST': RCH, 'BUS-UCLM': UCSLRC},
             'SAM': {'PolypGen': SAMH, 'BUS-BRA': SAMH, 'BrEaST': SAMH, 'BUS-UCLM': UCSAM}}
PROBLEMS = []


# ---------------------------------------------------------------- (1) explicit run map + integrity
def evaluations(history, target):
    out = {}
    for f in sorted(glob.glob(os.path.join(history, f'{target}__evaluate__*', '*', 'run_summary.json'))):
        s = json.load(open(f))
        if s.get('mode') != 'evaluate':
            continue
        k = (s['model_variant'], int(s['seed']))
        if k in out:
            PROBLEMS.append(f'{history}: two evaluations of {k} on {target}')
        out[k] = dict(dir=os.path.dirname(f), s=s)
    return out


_TR, _EV = {}, {}
TRAIN, EVAL = {}, {}
for arm, h in TRAIN_HIST.items():
    if h not in _TR:
        _TR[h] = WC.load_train_runs(h)
    for src in SRC_OF_ARM[arm]:
        for s in SEEDS:
            d = _TR[h].get((src, VARIANT[arm], s))
            if d is None:
                PROBLEMS.append(f'{arm}: no training run {src} seed {s} in {h}')
            TRAIN[(arm, src, s)] = d
for arm, m in EVAL_HIST.items():
    for t, h in m.items():
        if (h, t) not in _EV:
            _EV[(h, t)] = evaluations(h, t)
        for s in SEEDS:
            e = _EV[(h, t)].get((VARIANT[arm], s))
            src = WC.SOURCE[t]
            tr = TRAIN.get((arm, src, s))
            if e is None:
                PROBLEMS.append(f'{arm}: no evaluation on {t} seed {s} in {h}')
                continue
            ok = (e['s'].get('train_dataset') == src and tr is not None and e['s'].get('train_run_id') == os.path.basename(tr)
                  and str(e['s'].get('data_path', '')).rstrip('/').split('/')[-1].replace('_locked', '').replace('BUSUCLM', 'BUS-UCLM')
                  .replace('BUSBRA', 'BUS-BRA').replace('PolypGen', 'PolypGen') in (t, t.replace('-', '')))
            if not ok:
                PROBLEMS.append(f'{arm} {t} seed {s}: train_run_id {e["s"].get("train_run_id")} vs {tr and os.path.basename(tr)}, '
                                f'train_dataset {e["s"].get("train_dataset")}, data_path {e["s"].get("data_path")}')
            EVAL[(arm, t, s)] = e['dir']


class Data:
    """rows(arm, seed, target) from the explicit map; optional ids dropped (sensitivity)."""

    def __init__(self, drop=()):
        self.drop = set(drop)

    def rows(self, arm, seed, target, ref=None):
        if target in EVAL_T:
            p = os.path.join(EVAL[(arm, target, seed)], 'tables', 'per_image_metrics.csv')
        else:
            d = TRAIN[(arm, WC.SOURCE[target], seed)]
            p = os.path.join(d, 'tables' if target == WC.SOURCE[target] else os.path.join('unseen', target, 'tables'), 'per_image_metrics.csv')
        r = WC.read_csv(p)
        return {k: v for k, v in r.items() if k not in self.drop} if self.drop else r


DATA = Data()


def arm_targets(arm):
    dev = tuple(t for t in DEV if WC.SOURCE[t] in SRC_OF_ARM[arm])
    return dev + tuple(EVAL_HIST[arm])


# ids equal MADGNet's for every arm / target / seed (diff_matrix checks this again per comparison)
for arm in VARIANT:
    for t in arm_targets(arm):
        ref_ids = sorted(DATA.rows('MADGNet', 42, t))
        for s in SEEDS:
            try:
                if sorted(DATA.rows(arm, s, t)) != ref_ids:
                    PROBLEMS.append(f'{arm} {t} seed {s}: image ids differ from MADGNet')
            except (KeyError, FileNotFoundError, TypeError) as ex:
                PROBLEMS.append(f'{arm} {t} seed {s}: {ex}')


def mean_metric(arm, t, metric='DSC', data=DATA):
    per = [100 * float(np.mean([WC.fnum(x[metric]) for x in data.rows(arm, s, t).values()])) for s in SEEDS]
    return float(np.mean(per)), per


# ---------------------------------------------------------------- (2) self-checks against recorded values
if not PROBLEMS:
    we = json.load(open(os.path.join(RECOMP, 'we_rules.json')))['table']
    for arm, wa in (('MADGNet', 'MADGNet'), ('W1', 'W1'), ('MAD-DINO', 'W3-')):
        for t in DEV + EXPOSED:
            m, per = mean_metric(arm, t)
            r = we[f'{wa} / {t}']
            if abs(m - r['mean']) > 1e-9 or max(abs(a - b) for a, b in zip(per, r['per_seed'])) > 1e-9:
                PROBLEMS.append(f'self-check: {arm} {t} mean {m} != recorded W-E table {r["mean"]}')
    WC.SOURCES, WC.T_ALL = ('Kvasir', 'BUSI'), WC.U + WC.R4_TARGETS        # the W-E order of the unit draws
    b_ref = WC.Boot(DATA, draws=WC.DRAWS, seed=WC.RNG_SEED)       # the W-E draws (20261108): post hoc held-out must reproduce
    ho = json.load(open(os.path.join(RECOMP, 'heldout_maddino_vs_madgnet.json')))
    for t in EXPOSED:
        c = WC.improves(WC.compare(DATA, b_ref, 'MAD-DINO', 'MADGNet', t), 97.5)
        if abs(c['delta'] - ho[t]['delta']) > 1e-9 or max(abs(a - b) for a, b in zip(c['ci'], ho[t]['ci'])) > 1e-9:
            PROBLEMS.append(f'self-check: post hoc {t} {c["delta"]} {c["ci"]} != recorded {ho[t]["delta"]} {ho[t]["ci"]}')
    z = WC.compare(DATA, b_ref, 'MAD-DINO', 'MAD-DINO', 'ETIS')
    if z['delta'] != 0 or np.any(z['draws'] != 0):
        PROBLEMS.append('self-check: X - X is not exactly 0')
    del b_ref

print('integrity + self-checks:', 'PASS' if not PROBLEMS else 'FAIL')
for p in PROBLEMS:
    print('  PROBLEM', p)
if PROBLEMS or CHECK_ONLY:
    json.dump(dict(problems=PROBLEMS, check_only=CHECK_ONLY), open(os.path.join(OUT, 'w9_checks.json'), 'w'), indent=1)
    sys.exit(1 if PROBLEMS else 0)


# ---------------------------------------------------------------- (3) analysis
def label(lo, hi):
    return 'higher' if lo > 0 else ('lower' if hi < 0 else 'no reliable difference')


def unpaired(data, boot, cand, ref_arm, t, Q2):
    C, R = WC.diff_matrix(data, boot, cand, ref_arm, t)
    uof = boot.units[t]['unit_of']
    n = len(boot.units[t]['names'])
    Cu = np.bincount(uof, minlength=n).astype(float)
    den = (boot.M[t] @ Cu)[:, None]
    Vc = (boot.M[t] @ np.stack([np.bincount(uof, weights=C[k], minlength=n) for k in range(5)]).T) / den
    Vr = (boot.M[t] @ np.stack([np.bincount(uof, weights=R[k], minlength=n) for k in range(5)]).T) / den
    return (boot.Q[WC.SOURCE[t]] * Vc).sum(1) / 5 - (Q2 * Vr).sum(1) / 5


def comp(data, boot, a, b, t, level):
    c = WC.improves(WC.compare(data, boot, a, b, t), level)
    return dict(target=t, delta=c['delta'], ci=c['ci'], level=level, per_seed=c['per_seed'],
                seeds_positive=int(sum(x > 0 for x in c['per_seed'])), p=WC.p_two_sided(c['draws']), label=label(*c['ci']),
                cand_mean=c['cand_mean'], ref_mean=c['ref_mean']), c['draws']


L = ['W9 analysis (records 2026-12-18 b, c; 2026-12-20 g). DSC x 100. Engine w3_compare.py 49f14daf (unchanged).', '']
RES = dict(record='Thesis/WavDisNet_Pilot_Plan.md, records 2026-12-18 (b, c), 2026-12-20 (f, g)')

# ---- Part U
WC.SOURCES, WC.T_ALL = ('BUSI',), UNTOUCHED
BU = WC.Boot(DATA, draws=WC.DRAWS, seed=20261218)
units = {t: dict(images=len(BU.units[t]['ids']), units=len(BU.units[t]['names'])) for t in UNTOUCHED}
U_ARMS = ('MADGNet', 'MAD-DINO', 'W1', 'FT', 'QKV', 'SL', 'MD', 'RC', 'SAM')
means_u = {a: {t: dict(DSC=mean_metric(a, t)[0], DSC_per_seed=mean_metric(a, t)[1], IoU=mean_metric(a, t, 'IoU')[0])
               for t in UNTOUCHED} for a in U_ARMS}
p1, p1_draws = {}, {}
for t in UNTOUCHED:
    p1[t], p1_draws[t] = comp(DATA, BU, 'MAD-DINO', 'MADGNet', t, 97.5)
adj = WC.holm([p1[t]['p'] for t in UNTOUCHED])
for t, a in zip(UNTOUCHED, adj):
    p1[t]['p_holm'] = a
n_up = sum(p1[t]['ci'][0] > 0 for t in UNTOUCHED)
n_down = [t for t in UNTOUCHED if p1[t]['ci'][1] < 0]
p1_label = 'CONFIRMED' if n_up == 2 else ('PARTIAL' if n_up == 1 else 'NOT CONFIRMED')
holm_pass = sum(p1[t]['p_holm'] < 0.05 and p1[t]['delta'] > 0 for t in UNTOUCHED)
p1_note = '' if holm_pass == n_up else f' (Holm at 0.05 would pass {holm_pass} set(s); the registered interval rule decides)'
RES['U-P1'] = dict(per_set=p1, label=p1_label, reliable_deficit=n_down, holm_note=p1_note, units=units)
# U-S
us = {}
for b in ('W1', 'FT', 'QKV', 'SL', 'MD', 'RC', 'SAM'):
    us[f'MAD-DINO - {b}'] = {t: comp(DATA, BU, 'MAD-DINO', b, t, 95)[0] for t in UNTOUCHED}
for a in ('W1', 'FT', 'QKV', 'SL', 'MD', 'RC', 'SAM'):
    us[f'{a} - MADGNet'] = {t: comp(DATA, BU, a, 'MADGNet', t, 95)[0] for t in UNTOUCHED}
RES['U-S'] = us
# sensitivity (i): drop case186 / CHVI_005
DS = Data(drop=('case186', 'CHVI_005'))
BS = WC.Boot(DS, draws=WC.DRAWS, seed=20261218)
sens = {t: comp(DS, BS, 'MAD-DINO', 'MADGNet', t, 97.5)[0] for t in UNTOUCHED}
sens_units = {t: dict(images=len(BS.units[t]['ids']), units=len(BS.units[t]['names'])) for t in UNTOUCHED}
# sensitivity (ii): runs not paired
r2 = np.random.default_rng(20261219)
Q2 = np.stack([np.bincount(r, minlength=5) for r in r2.integers(0, 5, (WC.DRAWS, 5))]).astype(float)
unp = {}
for t in UNTOUCHED:
    dr = unpaired(DATA, BU, 'MAD-DINO', 'MADGNet', t, Q2)
    lo, hi = WC.pct(dr, 97.5)
    unp[t] = dict(delta=p1[t]['delta'], ci=[lo, hi], level=97.5, p=WC.p_two_sided(dr), label=label(lo, hi))
RES['U-P1 sensitivity'] = dict(drop_case186_CHVI005=dict(per_set=sens, units=sens_units), runs_not_paired=unp)

# ---- Part B
WC.SOURCES, WC.T_ALL = ('Kvasir', 'BUSI'), DEV + EXPOSED
BB = WC.Boot(DATA, draws=WC.DRAWS, seed=20261218)
B_ARMS = ('MADGNet', 'MAD-DINO', 'SL', 'MD', 'RC', 'SAM')
CONTR = [('loss: SL - MADGNet', 'SL', 'MADGNet'), ('encoder: MD - MADGNet', 'MD', 'MADGNet'),
         ('decoder + loss on DINOv2: MAD-DINO - MD', 'MAD-DINO', 'MD'), ('RC - MADGNet', 'RC', 'MADGNet'),
         ('SAM - MADGNet', 'SAM', 'MADGNet'), ('MAD-DINO - SL', 'MAD-DINO', 'SL'), ('MAD-DINO - RC', 'MAD-DINO', 'RC'),
         ('MAD-DINO - SAM', 'MAD-DINO', 'SAM'), ('MAD-DINO - MADGNet', 'MAD-DINO', 'MADGNet')]
means_b = {a: {t: mean_metric(a, t)[0] for t in DEV + EXPOSED + UNTOUCHED} for a in B_ARMS}
pb = {}
for name, a, b in CONTR:
    per, dr = {}, {}
    for t in DEV + EXPOSED:
        per[t], dr[t] = comp(DATA, BB, a, b, t, 95)
    for t in UNTOUCHED:
        per[t], dr[t] = comp(DATA, BU, a, b, t, 95)
    mac = {}
    for g, ts in (('development (7)', DEV), ('exposed (PolypGen, BUS-BRA)', EXPOSED), ('untouched (BrEaST, BUS-UCLM)', UNTOUCHED)):
        d = float(np.mean([per[t]['delta'] for t in ts]))
        dd = np.mean(np.stack([dr[t] for t in ts]), axis=0)
        lo, hi = WC.pct(dd, 95)
        mac[g] = dict(delta=d, ci=[lo, hi], p=WC.p_two_sided(dd), label=label(lo, hi))
    pb[name] = dict(cand=a, ref=b, per_target=per, macro=mac)
RES['Part B'] = pb


# ---- cost
def cost(arm, src):
    vals = []
    for s in SEEDS:
        dd = TRAIN[(arm, src, s)]
        try:
            t = json.load(open(os.path.join(dd, 'timing.json')))
            e = json.load(open(os.path.join(dd, 'tables', 'efficiency.json')))
            pk = max(WC.fnum(r['peak_mem_GB']) for r in csv.DictReader(open(os.path.join(dd, 'epoch_metrics.csv'), newline='')))
            be = json.load(open(os.path.join(dd, 'run_summary.json'))).get('best_epoch')
            vals.append(dict(trainable_M=e['trainable_M'], params_M=e['params_M'], train_min=t['total_train_time_s'] / 60,
                             epochs=t['epochs_run'], best_epoch=be, peak_GB=pk, latency_ms=e['latency_ms_median'], gpu=e['gpu']))
        except (OSError, KeyError, ValueError) as ex:
            return dict(error=f'{type(ex).__name__}: {ex}'[:120])
    return {k: (float(np.mean([v[k] for v in vals])) if k != 'gpu' else sorted({v[k] for v in vals})) for k in vals[0]}


RES['cost'] = {a: {src: cost(a, src) for src in SRC_OF_ARM[a]} for a in U_ARMS}
RES['means_part_U'] = means_u
RES['means_part_B'] = means_b
RES['bootstrap'] = dict(draws=WC.DRAWS, part_U='Boot SOURCES (BUSI,), T_ALL (BrEaST, BUS-UCLM), default_rng(20261218)',
                        part_B='Boot SOURCES (Kvasir, BUSI), T_ALL dev7 + PolypGen, BUS-BRA, default_rng(20261218); Part U targets use the Part U draws',
                        unpaired_reference_seeds='default_rng(20261219)')


# ---- report
def f(c):
    return f'{c["delta"]:+6.2f} [{c["ci"][0]:+6.2f}, {c["ci"][1]:+6.2f}]'


L.append(f'PART U units: ' + ', '.join(f'{t} {u["images"]} images / {u["units"]} units' for t, u in units.items()))
L.append(f'{"mean DSC (IoU) over 5 seeds":40s}' + ''.join(f'{t:>22s}' for t in UNTOUCHED))
for a in U_ARMS:
    L.append(f'{NAMES[a][:40]:40s}' + ''.join(f'{means_u[a][t]["DSC"]:12.2f} ({means_u[a][t]["IoU"]:6.2f})' for t in UNTOUCHED))
L.append('')
L.append('U-P1 (primary): MAD-DINO - MADGNet, 97.5 % intervals, Holm over the two sets')
for t in UNTOUCHED:
    c = p1[t]
    L.append(f'   {t:9s} {f(c)}  seeds > 0: {c["seeds_positive"]}/5  per seed ' + ' '.join(f'{x:+.2f}' for x in c['per_seed'])
             + f'  p {c["p"]:.4f}  Holm p {c["p_holm"]:.4f}  -> {c["label"]}')
L.append(f'   U-P1: {p1_label}' + (f'; reliable deficit on {n_down}' if n_down else '') + p1_note)
L.append('   sensitivity (i) without BrEaST case186 / BUS-UCLM CHVI_005: ' + '; '.join(f'{t} {f(c)} ({sens_units[t]["images"]} images)' for t, c in sens.items()))
L.append('   sensitivity (ii) runs not paired: ' + '; '.join(f'{t} {f(c)} -> {c["label"]}' for t, c in unp.items()))
L.append('')
L.append('U-S (secondary, 95 %, descriptive)')
for name, r in us.items():
    L.append(f'   {name:22s} ' + ' | '.join(f'{t} {f(c)} ({c["seeds_positive"]}/5) {c["label"]}' for t, c in r.items()))
L.append('')
L.append('PART B (descriptive, 95 %): mean DSC over 5 seeds')
L.append(f'{"":34s}' + ''.join(f'{t[:10]:>11s}' for t in DEV + EXPOSED + UNTOUCHED))
for a in B_ARMS:
    L.append(f'{NAMES[a][:34]:34s}' + ''.join(f'{means_b[a][t]:11.2f}' for t in DEV + EXPOSED + UNTOUCHED))
for name, r in pb.items():
    L.append(f'{name}:')
    L.append('   ' + ' '.join(f'{t[:10]} {c["delta"]:+.2f}{"*" if c["label"] != "no reliable difference" else ""}' for t, c in r['per_target'].items()))
    for g, m in r['macro'].items():
        L.append(f'   macro {g:30s} {f(m)}  p {m["p"]:.4f}  -> {m["label"]}')
L.append('   (* = 95 % interval excludes 0)')
L.append('')
L.append('cost (mean over 5 seeds): source | trainable M | params M | train min | epochs | best epoch | peak GB | latency ms | GPU')
for a, d in RES['cost'].items():
    for src, c in d.items():
        if 'error' in c:
            L.append(f'   {NAMES[a][:34]:34s} {src:6s} {c["error"]}')
        else:
            L.append(f'   {NAMES[a][:34]:34s} {src:6s} {c["trainable_M"]:8.3f} {c["params_M"]:8.2f} {c["train_min"]:7.1f} {c["epochs"]:6.1f} '
                     f'{c["best_epoch"]:6.1f} {c["peak_GB"]:6.2f} {c["latency_ms"]:7.2f} {c["gpu"]}')
L.append('')
L.append('problems: none')
json.dump(RES, open(os.path.join(OUT, 'w9_analysis.json'), 'w', encoding='utf-8'), indent=1)
open(os.path.join(OUT, 'w9_analysis.txt'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
