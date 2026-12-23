"""Sensitivity analyses registered in record 2026-12-18 (b) ("Statistics added for the review"), implemented as fixed in
record 2026-12-20 (i) before any value was computed. Descriptive; the registered results stay primary.

usage: python -I w9_sensitivity.py <Thesis/kaggle_outputs> <out dir>

(S-a) runs not paired; (S-b) Wilcoxon signed-rank on five-run means (per unit where a set has grouped units);
(S-c) moving-block bootstrap (CVC-ColonDB, CVC-300) and centre-level bootstrap (PolypGen); (S-d) frozen encoder over the
nine colonoscopy / breast-ultrasound sets; plus the share of full fine-tuning's gain on the untouched sets.
Reads per-image CSV files and run summaries only; executes nothing from them.
"""
import csv, glob, json, os, sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
K, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
os.makedirs(OUT, exist_ok=True)
TH = os.path.abspath(os.path.join(HERE, '..', '..'))
RECOMP = os.path.join(TH, '..', 'paper', 'build', 'recomputed')

# ---- (0) run map, integrity and self-checks of w9_analysis.py (sections 1 and 2, unchanged)
W9A = os.path.join(HERE, 'w9_analysis.py')
src = open(W9A, encoding='utf-8').read()
cut = src.index('# ---------------------------------------------------------------- (3) analysis')
argv0 = sys.argv
sys.argv = [W9A, K, os.path.join(OUT, '_w9a_checks')]
NS = {'__name__': 'w9a', '__file__': W9A}
exec(compile(src[:cut], W9A, 'exec'), NS)
sys.argv = argv0
WC, DATA, SEEDS = NS['WC'], NS['DATA'], NS['SEEDS']
DEV, EXPOSED, UNTOUCHED = NS['DEV'], NS['EXPOSED'], NS['UNTOUCHED']
PROBLEMS = list(NS['PROBLEMS'])
DRAWS = WC.DRAWS

# ---- nnU-Net runs (as Paper/build/make_tables.py): session k <-> SEEDS[k - 1] (run order)
ROOTS = {1: f'{K}/w8b_s1_100ep/raw', **{k: f'{K}/w8b_s{k}/raw' for k in (2, 3, 4, 5)}}
LOCK_OF = {'Kvasir': 'PolypGen', 'BUSI': 'BUS-BRA'}
NNU = {}
for k, root in ROOTS.items():
    for run in glob.glob(f'{root}/w8b_results/*__nnunet__rep{k}__*'):
        s = os.path.basename(run).split('__')[0]
        if (s, SEEDS[k - 1]) in NNU:
            PROBLEMS.append(f'nnU-Net: two runs {s} session {k}')
        NNU[(s, SEEDS[k - 1])] = run
if len(NNU) != 10:
    PROBLEMS.append(f'nnU-Net: {len(NNU)} runs, expected 10')


class Data2:
    def rows(self, arm, seed, target, ref=None):
        if arm != 'NNU':
            return DATA.rows(arm, seed, target)
        src = WC.SOURCE[target]
        run = NNU[(src, seed)]
        if target in EXPOSED:
            p = os.path.join(run, 'locked', target, 'tables', 'per_image_metrics.csv')
        else:
            p = os.path.join(run, 'tables' if target == src else os.path.join('unseen', target, 'tables'), 'per_image_metrics.csv')
        return WC.read_csv(p)


D2 = Data2()
NUM = json.load(open(os.path.join(TH, '..', 'paper', 'build', 'numbers.json'), encoding='utf-8'))
W8B = json.load(open(os.path.join(RECOMP, 'w8b_analysis.json'), encoding='utf-8'))
NNU_T = DEV + EXPOSED
if not PROBLEMS:
    for t in NNU_T:
        ref_ids = sorted(D2.rows('MADGNet', 42, t))
        per = []
        for s in SEEDS:
            r = D2.rows('NNU', s, t)
            if sorted(r) != ref_ids:
                PROBLEMS.append(f'nnU-Net {t} seed {s}: ids differ from MADGNet')
            per.append(100 * float(np.mean([WC.fnum(x['DSC']) for x in r.values()])))
        if abs(np.mean(per) - NUM['colon_bus_means'][f'NNU / {t}']['DSC']) > 1e-9:
            PROBLEMS.append(f'self-check: nnU-Net {t} mean != numbers.json')

print('integrity + self-checks:', 'PASS' if not PROBLEMS else 'FAIL')
for p in PROBLEMS:
    print('  PROBLEM', p)
if PROBLEMS:
    json.dump(dict(problems=PROBLEMS), open(os.path.join(OUT, 'w9_sensitivity_checks.json'), 'w'), indent=1)
    sys.exit(1)


def label(lo, hi):
    return 'higher' if lo > 0 else ('lower' if hi < 0 else 'n.s.')


def unpaired_draws(data, boot, cand, ref_arm, t, Q2):          # as w9_analysis.unpaired, reference seeds from Q2
    C, R = WC.diff_matrix(data, boot, cand, ref_arm, t)
    uof = boot.units[t]['unit_of']
    n = len(boot.units[t]['names'])
    Cu = np.bincount(uof, minlength=n).astype(float)
    den = (boot.M[t] @ Cu)[:, None]
    Vc = (boot.M[t] @ np.stack([np.bincount(uof, weights=C[k], minlength=n) for k in range(5)]).T) / den
    Vr = (boot.M[t] @ np.stack([np.bincount(uof, weights=R[k], minlength=n) for k in range(5)]).T) / den
    return (boot.Q[WC.SOURCE[t]] * Vc).sum(1) / 5 - (Q2[WC.SOURCE[t]] * Vr).sum(1) / 5, float((C - R).mean())


RES = dict(record='Thesis/WavDisNet_Pilot_Plan.md, records 2026-12-18 (b), 2026-12-20 (i)', draws=DRAWS)
L = ['W9 sensitivity analyses (records 2026-12-18 b, 2026-12-20 i). DSC x 100. Descriptive; registered results stay primary.', '']

# ---- (S-a) runs not paired
WC.SOURCES, WC.T_ALL = ('Kvasir', 'BUSI'), DEV + EXPOSED + UNTOUCHED
B = WC.Boot(D2, draws=DRAWS, seed=20261218)
r2 = np.random.default_rng(20261219)
Q2 = {}
for s in ('Kvasir', 'BUSI'):
    idx = r2.integers(0, 5, (DRAWS, 5))
    Q2[s] = np.stack([np.bincount(r, minlength=5) for r in idx]).astype(float)

CONTRASTS = [('MAD-DINO', b) for b in ('MADGNet', 'RC', 'SAM', 'SL', 'MD', 'NNU')] + [('NNU', 'MADGNet')]
GROUPS = dict(development=DEV, exposed=EXPOSED, untouched=UNTOUCHED)
SA, changes, total = {}, [], 0
L.append('(S-a) runs not paired vs paired (same unit draws): delta [paired CI] label | [unpaired CI] label')
for cand, ref in CONTRASTS:
    key = f'{cand} - {ref}'
    tg = NNU_T if 'NNU' in (cand, ref) else DEV + EXPOSED + UNTOUCHED
    SA[key] = {}
    pd_, ud_ = {}, {}
    for t in tg:
        lev = 97.5 if (key == 'MAD-DINO - MADGNet' and t in EXPOSED + UNTOUCHED) else 95
        c = WC.compare(D2, B, cand, ref, t)
        u, d = unpaired_draws(D2, B, cand, ref, t, Q2)
        pci, uci = WC.pct(c['draws'], lev), WC.pct(u, lev)
        pd_[t], ud_[t] = c['draws'], u
        SA[key][t] = dict(delta=c['delta'], level=lev, paired_ci=pci, paired=label(*pci), unpaired_ci=uci, unpaired=label(*uci))
        total += 1
        if label(*pci) != label(*uci):
            changes.append(f'{key} {t}: {label(*pci)} -> {label(*uci)}')
    for g, ts in GROUPS.items():
        ts = [t for t in ts if t in tg]
        if not ts:
            continue
        dlt = float(np.mean([SA[key][t]['delta'] for t in ts]))
        pci = WC.pct(np.mean([pd_[t] for t in ts], 0), 95)
        uci = WC.pct(np.mean([ud_[t] for t in ts], 0), 95)
        SA[key][f'macro {g}'] = dict(delta=dlt, level=95, paired_ci=pci, paired=label(*pci), unpaired_ci=uci, unpaired=label(*uci))
        total += 1
        if label(*pci) != label(*uci):
            changes.append(f'{key} macro {g}: {label(*pci)} -> {label(*uci)}')
    for t, v in SA[key].items():
        L.append(f'   {key:22s} {t:24s} {v["delta"]:+7.2f} [{v["paired_ci"][0]:+6.2f}, {v["paired_ci"][1]:+6.2f}] {v["paired"]:7s} | '
                 f'[{v["unpaired_ci"][0]:+6.2f}, {v["unpaired_ci"][1]:+6.2f}] {v["unpaired"]}')
L.append(f'   labels changed by not pairing: {len(changes)} of {total}' + (': ' + '; '.join(changes) if changes else ''))
RES['S-a runs not paired'] = dict(per_contrast=SA, changed=changes, total=total,
                                  boot='Boot(SOURCES Kvasir, BUSI; T_ALL dev7 + exposed + untouched; default_rng(20261218))',
                                  reference_seeds='default_rng(20261219)')

# consistency with the registered / recorded paired labels (descriptive note only)
W9J = json.load(open(os.path.join(TH, 'analysis', 'w9_2026-12-20', 'w9_analysis.json'), encoding='utf-8'))
RES['S-a note'] = 'paired labels above use new unit draws; the recorded labels are in w9_analysis.json and w8b_analysis.json'


# ---- (S-b) Wilcoxon signed-rank on five-run means (one value per unit where units are grouped)
def unit_values(rows_by_seed_c, rows_by_seed_r, unit_of_id):
    ids = sorted(rows_by_seed_r[SEEDS[0]])
    mc = {i: np.mean([WC.fnum(rows_by_seed_c[s][i]['DSC']) for s in SEEDS]) for i in ids}
    mr = {i: np.mean([WC.fnum(rows_by_seed_r[s][i]['DSC']) for s in SEEDS]) for i in ids}
    units = {}
    for i in ids:
        units.setdefault(unit_of_id(i), []).append(i)
    d = np.array([100 * (np.mean([mc[i] for i in v]) - np.mean([mr[i] for i in v])) for v in units.values()])
    return d, len(ids), len(units)


SB = {}
L += ['', '(S-b) Wilcoxon signed-rank, MAD-DINO vs MADGNet, five-run means (unadjusted, two-sided)']
for t in DEV + EXPOSED + UNTOUCHED:
    rc = {s: D2.rows('MAD-DINO', s, t) for s in SEEDS}
    rr = {s: D2.rows('MADGNet', s, t) for s in SEEDS}
    grp = {i: (rr[SEEDS[0]][i].get('group') or i) for i in rr[SEEDS[0]]}
    d, n_img, n_u = unit_values(rc, rr, lambda i: grp[i])
    w = wilcoxon(d, zero_method='wilcox', alternative='two-sided')
    SB[t] = dict(images=n_img, units=n_u, median_diff=float(np.median(d)), mean_diff=float(d.mean()), statistic=float(w.statistic),
                 p=float(w.pvalue))

# PH2 (sk3 results history; overlap exclusions of SK1, none expected)
SKH = os.path.join(K, 'sk3_2026-11-20', 'raw', 'results_history')
excl = json.load(open(os.path.join(K, 'sk1_2026-11-19', 'raw', 'overlap_check', 'ph2_overlap.json'), encoding='utf-8'))
excl_ids = set(excl['excluded_ph2'])


def ph2_rows(variant, s):
    ds = sorted(glob.glob(os.path.join(SKH, f'ISIC2018__{variant}__seed{s}__*')))
    ds = [d for d in ds if os.path.isfile(os.path.join(d, 'unseen', 'PH2', 'tables', 'per_image_metrics.csv'))]
    if len(ds) != 1:
        raise SystemExit(f'PH2: {len(ds)} runs of {variant} seed {s}')
    r = WC.read_csv(os.path.join(ds[0], 'unseen', 'PH2', 'tables', 'per_image_metrics.csv'))
    return {k: v for k, v in r.items() if k not in excl_ids}


rc = {s: ph2_rows('dino_lora', s) for s in SEEDS}
rr = {s: ph2_rows('madgnet', s) for s in SEEDS}
SK = json.load(open(os.path.join(RECOMP, 'sk_rules_result.json'), encoding='utf-8'))
mc_ = np.mean([100 * np.mean([WC.fnum(x['DSC']) for x in rc[s].values()]) for s in SEEDS])
mr_ = np.mean([100 * np.mean([WC.fnum(x['DSC']) for x in rr[s].values()]) for s in SEEDS])
if abs(mc_ - SK['p1']['cand_mean']) > 1e-9 or abs(mr_ - SK['p1']['ref_mean']) > 1e-9:
    raise SystemExit(f'self-check PH2 means {mc_} {mr_} != recorded SK-P1')
d, n_img, n_u = unit_values(rc, rr, lambda i: i)
w = wilcoxon(d, zero_method='wilcox', alternative='two-sided')
SB['PH2'] = dict(images=n_img, units=n_u, median_diff=float(np.median(d)), mean_diff=float(d.mean()), statistic=float(w.statistic),
                 p=float(w.pvalue))

# C2-MosMed (CT; runs and units as ct_analysis.py)
COMP = {r['covid19_2_id']: r for r in csv.DictReader(open(os.path.join(TH, 'analysis', 'covid19_2_composition_2026-11-02',
                                                                      'covid19_2_composition.csv'), newline=''))}


def ct_rows(folder, variant, s):
    ds = sorted(glob.glob(os.path.join(K, folder, 'raw', 'results_history', f'COVID19__{variant}__seed{s}__*')))
    if len(ds) != 1:
        raise SystemExit(f'CT: {len(ds)} runs of {variant} seed {s}')
    r = {x['id']: x for x in csv.DictReader(open(os.path.join(ds[0], 'unseen', 'COVID19_2', 'tables', 'per_image_metrics.csv'), newline=''))}
    return {i: x for i, x in r.items() if int(i) >= 1807}


rc = {s: ct_rows('w9ct_2026-12-20', 'dino_lora', s) for s in SEEDS}
rr = {s: ct_rows('w_e_2026-11-10', 'madgnet', s) for s in SEEDS}
CTJ = json.load(open(os.path.join(TH, 'analysis', 'w9_ct_2026-12-20', 'ct_results.json'), encoding='utf-8'))
d, n_img, n_u = unit_values(rc, rr, lambda i: COMP[i]['mosmed_nearest'].split('__')[0])
if (n_img, n_u) != (728, 50):
    raise SystemExit(f'CT units {n_img} / {n_u}')
w = wilcoxon(d, zero_method='wilcox', alternative='two-sided')
SB['C2-MosMed'] = dict(images=n_img, units=n_u, median_diff=float(np.median(d)), mean_diff=float(d.mean()), statistic=float(w.statistic),
                       p=float(w.pvalue))
for t, v in SB.items():
    L.append(f'   {t:18s} units {v["units"]:5d} (images {v["images"]:5d})  median diff {v["median_diff"]:+6.2f}  mean diff '
             f'{v["mean_diff"]:+6.2f}  W {v["statistic"]:10.1f}  p {v["p"]:.2e}')
RES['S-b Wilcoxon'] = SB

# ---- (S-c) dependence-aware intervals for MAD-DINO - MADGNet
rng_c = np.random.default_rng(20261218)
SC = {}
L += ['', '(S-c) dependence-aware intervals, MAD-DINO - MADGNet (runs paired by seed, seed draws of S-a)']


def custom_draws(t, M, uof, n):
    C, R = WC.diff_matrix(D2, B, 'MAD-DINO', 'MADGNet', t)
    Dm = C - R
    Su = np.stack([np.bincount(uof, weights=Dm[k], minlength=n) for k in range(5)])
    Cu = np.bincount(uof, minlength=n).astype(float)
    V = (M @ Su.T) / (M @ Cu)[:, None]
    return (B.Q[WC.SOURCE[t]] * V).sum(1) / 5, float(Dm.mean())


for t, BL in (('CVC-ColonDB', 25), ('CVC-300', 25)):
    ids = B.units[t]['ids']
    if B.units[t]['names'] != ids:
        raise SystemExit(f'{t}: units are not images')
    order = sorted(range(len(ids)), key=lambda k: int(ids[k]))       # positions (in ids order) sorted by frame number
    n = len(ids)
    nb = -(-n // BL)
    M = np.zeros((DRAWS, n))
    for b in range(DRAWS):
        st = rng_c.integers(0, n - BL + 1, nb)
        pos = np.concatenate([np.arange(s0, s0 + BL) for s0 in st])[:n]
        M[b] = np.bincount(np.array(order)[pos], minlength=n)
    dr, dl = custom_draws(t, M, np.arange(n), n)
    ci = WC.pct(dr, 95)
    SC[t] = dict(method=f'moving block, {BL} frames', units=n, delta=dl, ci=ci, level=95, label=label(*ci),
                 main_ci=SA['MAD-DINO - MADGNet'][t]['paired_ci'])
t = 'PolypGen'
ids = B.units[t]['ids']
cen = sorted({i.split('__')[0] for i in ids})
uof = np.array([cen.index(i.split('__')[0]) for i in ids])
n = len(cen)
idx = rng_c.integers(0, n, (DRAWS, n))
M = np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)
dr, dl = custom_draws(t, M, uof, n)
ci = WC.pct(dr, 97.5)
SC[t] = dict(method='centre as unit', units=n, centres=cen, images_per_centre=np.bincount(uof).tolist(), delta=dl, ci=ci, level=97.5,
             label=label(*ci), main_ci=SA['MAD-DINO - MADGNet'][t]['paired_ci'])
for t, v in SC.items():
    L.append(f'   {t:12s} {v["method"]:20s} units {v["units"]:4d}  {v["delta"]:+6.2f} [{v["ci"][0]:+6.2f}, {v["ci"][1]:+6.2f}] '
             f'({v["level"]}%) {v["label"]}   image-level interval of S-a [{v["main_ci"][0]:+6.2f}, {v["main_ci"][1]:+6.2f}]')
RES['S-c dependence-aware'] = SC

# ---- (S-d) frozen encoder W1 - MADGNet over all nine sets (W-E order, default_rng(20261125))
WC.SOURCES, WC.T_ALL = ('Kvasir', 'BUSI'), WC.U + WC.R4_TARGETS
B9 = WC.Boot(D2, draws=DRAWS, seed=20261125)
mac7_check = WC.macro([WC.improves(WC.compare(D2, B9, 'MAD-DINO', 'MADGNet', t), 95) for t in DEV], 95)
nm7 = NUM['new_macro7_maddino_minus_madgnet']
if abs(mac7_check['delta'] - nm7['delta']) > 1e-9 or max(abs(a - b) for a, b in zip(mac7_check['ci'], nm7['ci'])) > 1e-9:
    raise SystemExit('self-check: the 20261125 bootstrap does not reproduce the paper\'s 7-set macro')
c9 = {t: WC.improves(WC.compare(D2, B9, 'W1', 'MADGNet', t), 95) for t in DEV + EXPOSED}
m9 = WC.macro([c9[t] for t in DEV + EXPOSED], 95)
SD_ = dict(macro9=dict(delta=m9['delta'], ci=m9['ci'], label=label(*m9['ci']), p=WC.p_two_sided(m9['draws'])),
           per_set={t: dict(delta=c['delta'], ci=c['ci'], label=label(*c['ci'])) for t, c in c9.items()},
           self_check='MAD-DINO - MADGNet 7-set macro with this bootstrap = numbers.json (1e-9)')
L += ['', '(S-d) frozen encoder W1 - MADGNet, macro over the nine colonoscopy / breast-ultrasound sets (95%)',
      f'   macro 9 {m9["delta"]:+.2f} [{m9["ci"][0]:+.2f}, {m9["ci"][1]:+.2f}] {label(*m9["ci"])}; per set: ' +
      ' '.join(f'{t} {c["delta"]:+.2f}{"*" if label(*c["ci"]) != "n.s." else ""}' for t, c in c9.items())]
RES['S-d frozen encoder nine sets'] = SD_

# ---- share of full fine-tuning's gain over the frozen encoder reached by MAD-DINO (untouched sets, five-run means)
mm = NS['mean_metric']
SH = {}
for t in UNTOUCHED:
    a, f_, w1 = mm('MAD-DINO', t)[0], mm('FT', t)[0], mm('W1', t)[0]
    SH[t] = dict(maddino=a, ft=f_, w1=w1, share=(a - w1) / (f_ - w1))
L += ['', 'share of FT gain over W1 reached by MAD-DINO (untouched, descriptive): ' +
      '; '.join(f'{t} ({v["maddino"]:.2f} - {v["w1"]:.2f}) / ({v["ft"]:.2f} - {v["w1"]:.2f}) = {100 * v["share"]:.1f}%' for t, v in SH.items())]
RES['FT gain share untouched'] = SH

open(os.path.join(OUT, 'w9_sensitivity.txt'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
json.dump(RES, open(os.path.join(OUT, 'w9_sensitivity.json'), 'w', encoding='utf-8'), indent=1, default=float)
print('\n'.join(L))
