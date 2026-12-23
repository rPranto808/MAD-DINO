"""WavDisNet W3 core - comparison of W3 / W3- with MADGNet and the other models evaluated on the locked test sets (plan
record 2026-11-12 e). Local or Kaggle, CPU; reads run summaries and per-image CSV files only and executes nothing from them.

usage: python -I w3_compare.py --reference <recorded results_history> [--session <results_history> ...] [--json OUT]
                               [--draws N]

  --reference  the study's recorded per-image results of the six models (the reproduction dataset's
               reference/results_history: MADGNet / B1 = the P3 files, W1 / W2 / W3- / W3 = the W-E files)
  --session    results_history folder(s) of this notebook (evaluations of the locked sets, training runs); their results
               are used first, the recorded ones fill the rest

Models (seeds 42 / 1234 / 2024 / 3407 / 777): MADGNet `madgnet`; B1 `aug_r` (42 / 1234 / 2024) + `aug` (3407 / 777);
W1 `dino`; W2 `dino_aug`; W3- `dino_lora`; W3 `dino_lora_aug`. Values: DSC x 100 (IoU x 100, HD95 in pixels).
Reported (rules declared before the W-E results, Amendment W3 section 7, records 2026-11-08 o / p):
  P1  W3 - MADGNet on PolypGen and BUS-BRA (97.5 % intervals; CONFIRMED needs the average's interval above 0 and both
      differences > 0);   P2  W3 - W3- (97.5 %);
  secondary: W3 - B1 and W3 - W2 (95 %, two-sided bootstrap p, Holm over the 4), IoU and HD95 of W3 vs MADGNet / B1 / W2;
  R3 (reported): W1 - MADGNet over PolypGen, BUS-BRA, CVC-ColonDB, ETIS, STU (does frozen DINOv2 alone beat MADGNet?);
  the dataset DSC table of the six models on the 9 targets.
Post hoc (declared in plan record 2026-11-12 e before it was computed; descriptive, never a confirmation):
  W3- - MADGNet on PolypGen and BUS-BRA (97.5 %).
Bootstrap: numpy default_rng(20261108), 10,000 draws; per draw seed indices per source, then unit indices per target in the
fixed target order; units = the per-image `group` of the MADGNet files. The functions below marked "we_rules.py" are copied
unchanged from the W-E rules code (Thesis/analysis/w3_stage_rules/we_rules.py; tested by local_tests/test_core.py), so with
the recorded results the output equals the W-E report (Thesis/analysis/w_e_2026-11-10/we_rules.txt) line for line.
"""
import argparse, csv, glob, json, math, os

import numpy as np

SEEDS = (42, 1234, 2024, 3407, 777)
B1_VARIANT = {42: 'aug_r', 1234: 'aug_r', 2024: 'aug_r', 3407: 'aug', 777: 'aug'}
SOURCE_OF = {'Kvasir': 'Kvasir', 'CVC-ColonDB': 'Kvasir', 'ETIS': 'Kvasir', 'CVC-300': 'Kvasir', 'CVC-ClinicDB-dev': 'Kvasir',
             'BUSI': 'BUSI', 'STU': 'BUSI'}
DRAWS, RNG_SEED = 10_000, 20261108
LOCKED = {'PolypGen': 'Kvasir', 'BUS-BRA': 'BUSI'}
SOURCE = dict(SOURCE_OF, **LOCKED)
SOURCES = ('Kvasir', 'BUSI')
U = ('PolypGen', 'BUS-BRA', 'CVC-ColonDB', 'ETIS', 'STU')
R4_TARGETS = ('Kvasir', 'BUSI', 'CVC-300', 'CVC-ClinicDB-dev')
T_ALL = U + R4_TARGETS                                                    # fixed order of the unit draws
ARM_VARIANT = {'MADGNet': lambda s: 'madgnet', 'B1': lambda s: B1_VARIANT[s], 'W1': lambda s: 'dino',
               'W2': lambda s: 'dino_aug', 'W3': lambda s: 'dino_lora_aug', 'W3-': lambda s: 'dino_lora'}
ARMS = tuple(ARM_VARIANT)
DISCLOSURES = ['this is the second use of the locked sets (the first: P3, 2026-11-03, B1 / MADGNet)',
               'W3 was selected on development sets that had already guided decisions',
               'the direction (a foundation-model host) was chosen after the P3 and W-S1 results',
               'W was run before a recorded supervisor approval',
               'LoRA on DINOv2 for polyp segmentation is prior art (PolypDINO)']


def fnum(x):                                                              # we_rules.py
    try:
        v = float(x)
        return v if math.isfinite(v) else float('nan')
    except (TypeError, ValueError):
        return float('nan')


_CSV = {}


def read_csv(path):                                                       # we_rules.py
    if path not in _CSV:
        with open(path, newline='') as f:
            _CSV[path] = {r['id']: r for r in csv.DictReader(f)}
    return _CSV[path]


def load_train_runs(history):                                             # we_rules.py
    """{(source, variant, seed): run folder} of TRAINING runs; a duplicate key is an error."""
    runs = {}
    for f in sorted(glob.glob(os.path.join(history, '*', 'run_summary.json'))):
        s = json.load(open(f))
        if s.get('mode') != 'train':
            continue
        k = (s['dataset'], s['model_variant'], int(s['seed']))
        if k in runs:
            raise RuntimeError(f'two training runs for {k}: {runs[k]} and {os.path.dirname(f)}')
        runs[k] = os.path.dirname(f)
    return runs


def load_locked(history, target):                                         # we_rules.py
    """{(variant, seed): dict(dir, run_id, summary)} of the evaluate-mode folders of one locked set; duplicates are an error."""
    out = {}
    for f in sorted(glob.glob(os.path.join(history, f'{target}__evaluate__*', '*', 'run_summary.json'))):
        s = json.load(open(f))
        if s.get('mode') != 'evaluate' or s.get('dataset') != target:
            continue
        if s.get('train_dataset') != LOCKED[target]:
            raise RuntimeError(f"{f}: trained on {s.get('train_dataset')}, {target} belongs to {LOCKED[target]}")
        k = (s['model_variant'], int(s['seed']))
        if k in out:
            raise RuntimeError(f'two evaluations of {k} on {target}: {out[k]["dir"]} and {os.path.dirname(f)}')
        out[k] = dict(dir=os.path.dirname(f), run_id=s['train_run_id'], summary=s)
    return out


class Data:
    """Per-image rows of every (model, seed, target): this session's results first (--session), the recorded ones otherwise."""

    def __init__(self, reference, sessions=()):
        self.origin = [(f'session {i + 1}', h) for i, h in enumerate(sessions)] + [('recorded', reference)]
        self.train, self.locked, self.recorded_locked = {}, {t: {} for t in LOCKED}, {}
        for name, h in self.origin:
            for k, d in load_train_runs(h).items():
                self.train.setdefault(k, (d, name))
            for t in LOCKED:
                for k, e in load_locked(h, t).items():
                    self.locked[t].setdefault(k, dict(e, origin=name))
                    if name == 'recorded':
                        self.recorded_locked[(t, k)] = e

    def rows(self, arm, seed, target, ref='p3'):          # `ref` kept for the we_rules.py functions (one value source here)
        v = ARM_VARIANT[arm](seed)
        if target in LOCKED:
            e = self.locked[target].get((v, seed))
            if e is None:
                raise KeyError(f'no evaluation of {arm} ({v}) seed {seed} on {target}')
            return read_csv(os.path.join(e['dir'], 'tables', 'per_image_metrics.csv'))
        e = self.train.get((SOURCE[target], v, seed))
        if e is None:
            raise KeyError(f'no training run {arm} seed {seed} for {target}')
        sub = 'tables' if target == SOURCE[target] else os.path.join('unseen', target, 'tables')
        return read_csv(os.path.join(e[0], sub, 'per_image_metrics.csv'))

    def where(self, arm, target):
        """Where the 5 seeds of (arm, target) come from, e.g. 'recorded 5/5' or 'session 1 5/5'."""
        got = []
        for s in SEEDS:
            v = ARM_VARIANT[arm](s)
            e = self.locked[target].get((v, s)) if target in LOCKED else self.train.get((SOURCE[target], v, s))
            got.append(None if e is None else (e['origin'] if target in LOCKED else e[1]))
        names = sorted({g for g in got if g})
        return ', '.join(f'{n} {sum(g == n for g in got)}/5' for n in names) or 'missing'


def units_of(rows):                                                       # we_rules.py
    """(ids sorted, unit index per image, unit names) from the `group` column (else the image id)."""
    ids = sorted(rows)
    grp = [rows[i].get('group') or i for i in ids]
    names = sorted(set(grp))
    pos = {u: k for k, u in enumerate(names)}
    return ids, np.array([pos[g] for g in grp]), names


class Boot:                                                               # we_rules.py
    """The declared draws: seed indices per source, then unit indices per target, in a fixed order (record p)."""

    def __init__(self, data, draws=DRAWS, seed=RNG_SEED):
        self.draws = draws
        rng = np.random.default_rng(seed)
        S = len(SEEDS)
        self.seed_idx = {s: rng.integers(0, S, (draws, S)) for s in SOURCES}
        self.Q = {s: np.stack([np.bincount(r, minlength=S) for r in self.seed_idx[s]]).astype(float) for s in SOURCES}
        self.units, self.unit_idx, self.M = {}, {}, {}
        for t in T_ALL:
            ids, uof, names = units_of(data.rows('MADGNet', SEEDS[0], t))
            self.units[t] = dict(ids=ids, unit_of=uof, names=names)
            n = len(names)
            self.unit_idx[t] = rng.integers(0, n, (draws, n))
            off = self.unit_idx[t] + (np.arange(draws)[:, None] * n)
            self.M[t] = np.bincount(off.ravel(), minlength=draws * n).reshape(draws, n).astype(float)

    def check_units(self, t, ids, uof):
        u = self.units[t]
        if ids != u['ids'] or not np.array_equal(uof, u['unit_of']):
            raise RuntimeError(f'{t}: image ids / groups differ from the reference file')

    def target_draws(self, t, D):
        """D: seeds x images (aligned with units[t]['ids']) -> per-draw value of mean over drawn seeds of the image-weighted
        mean over the drawn units (record p)."""
        uof = self.units[t]['unit_of']
        n = len(self.units[t]['names'])
        Su = np.stack([np.bincount(uof, weights=D[k], minlength=n) for k in range(D.shape[0])])   # seeds x units
        Cu = np.bincount(uof, minlength=n).astype(float)
        V = (self.M[t] @ Su.T) / (self.M[t] @ Cu)[:, None]                                          # draws x seeds
        return (self.Q[SOURCE[t]] * V).sum(1) / len(SEEDS)


def pct(v, level):                                                        # we_rules.py
    v = v[np.isfinite(v)]
    a = (100.0 - level) / 2
    return float(np.percentile(v, a)), float(np.percentile(v, 100 - a))


def p_two_sided(v):                                                       # we_rules.py
    v = v[np.isfinite(v)]
    return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))


def holm(ps):                                                             # we_rules.py
    ps = np.asarray(ps, float)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(np.argsort(ps, kind='mergesort')):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def diff_matrix(data, boot, cand, ref_arm, t, metric='DSC', ref='p3'):   # we_rules.py
    """(cand, ref): seeds x images of the metric (DSC / IoU x 100, HD95 in px), paired by seed and image, aligned with boot.units[t]."""
    rows_c = {s: data.rows(cand, s, t, ref) for s in SEEDS}
    rows_r = {s: data.rows(ref_arm, s, t, ref) for s in SEEDS}
    ids = boot.units[t]['ids']
    for s in SEEDS:
        if sorted(rows_c[s]) != ids or sorted(rows_r[s]) != ids:
            raise RuntimeError(f'{t} seed {s}: image ids of {cand} / {ref_arm} differ')
        for rr in (rows_c[s], rows_r[s]):
            boot.check_units(t, ids, units_of(rr)[1])
    k = 1.0 if metric == 'HD95' else 100.0                 # DSC / IoU x 100; HD95 stays in pixels
    C = np.array([[fnum(rows_c[s][i][metric]) * k for i in ids] for s in SEEDS])       # pandas writes NaN as ''
    R = np.array([[fnum(rows_r[s][i][metric]) * k for i in ids] for s in SEEDS])
    return C, R


def compare(data, boot, cand, ref_arm, t, ref='p3', metric='DSC'):      # we_rules.py
    """Delta (mean over seeds of the paired difference of dataset means), its draws, per-seed deltas, arm means."""
    C, R = diff_matrix(data, boot, cand, ref_arm, t, metric, ref)
    if metric == 'HD95':                       # descriptive: point only, NaN images excluded per run
        per_seed = np.nanmean(C, 1) - np.nanmean(R, 1)
        return dict(target=t, delta=float(per_seed.mean()), per_seed=per_seed.tolist(), draws=None,
                    nan_images=[int(np.isnan(C).sum()), int(np.isnan(R).sum())])
    if not (np.isfinite(C).all() and np.isfinite(R).all()):
        raise RuntimeError(f'{t}: non-finite {metric} values')
    D = C - R
    per_seed = D.mean(1)
    return dict(target=t, delta=float(per_seed.mean()), per_seed=per_seed.tolist(), draws=boot.target_draws(t, D),
                cand_mean=float(C.mean()), ref_mean=float(R.mean()))


def improves(c, level=95):                                                # we_rules.py
    lo, hi = pct(c['draws'], level)
    c.update(ci=[lo, hi], level=level, improves=bool(c['delta'] > 0 and lo > 0), decrease=bool(hi < 0))
    return c


def macro(comps, level):                                                  # we_rules.py
    d = np.mean([c['delta'] for c in comps])
    dr = np.mean(np.stack([c['draws'] for c in comps]), axis=0)
    lo, hi = pct(dr, level)
    return dict(targets=[c['target'] for c in comps], delta=float(d), ci=[lo, hi], level=level, holds=bool(d > 0 and lo > 0),
                decrease=bool(hi < 0), draws=dr)


def r1_label(m, n_improve, need=3):                                       # we_rules.py
    if m['holds']:
        return 'CONFIRMED' if n_improve >= need else 'PARTIAL'
    return 'NOT CONFIRMED' + (' (macro CI below 0: a significant decrease)' if m['decrease'] else '')


def p1_label(m, per_set):                                                 # we_rules.py
    if m['holds']:
        return 'CONFIRMED' if all(c['delta'] > 0 for c in per_set) else 'PARTIAL'
    return 'NOT CONFIRMED' + (' (macro CI below 0: a significant decrease)' if m['decrease'] else '')


def fmt_ci(c, key='ci'):                                                  # we_rules.py
    lo, hi = c[key]
    return f"[{lo:+6.2f}, {hi:+6.2f}]"


def to_json(o):                                                           # we_rules.py
    if isinstance(o, dict):
        return {(' / '.join(k) if isinstance(k, tuple) else k): to_json(v) for k, v in o.items() if k != 'draws'}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def analyse(data, boot):
    """The W-E analysis restricted to the W3 / W3- comparisons and R3 (W1 - MADGNet), plus the post hoc W3- - MADGNet."""
    R = {}
    cmp = lambda a, b, t, metric='DSC', level=95: improves(compare(data, boot, a, b, t, 'p3', metric), level)
    p1 = [cmp('W3', 'MADGNet', t, level=97.5) for t in LOCKED]
    mp1 = macro(p1, 97.5)
    R['P1'] = dict(per_set=p1, macro=mp1, label=p1_label(mp1, p1))
    p2 = [cmp('W3', 'W3-', t, level=97.5) for t in LOCKED]
    mp2 = macro(p2, 97.5)
    R['P2'] = dict(per_set=p2, macro=mp2, holds=mp2['holds'],
                   label=('HOLDS: B1 adds value on the final foundation-model host' if mp2['holds'] else
                          'does not hold' + (' (macro CI below 0: a significant decrease)' if mp2['decrease'] else '')))
    sec = []
    for b in ('B1', 'W2'):
        for t in LOCKED:
            c = cmp('W3', b, t)
            c.update(comparison=f'W3 - {b}', p=p_two_sided(c['draws']))
            sec.append(c)
    for c, a in zip(sec, holm([c['p'] for c in sec])):
        c.update(p_holm=a, improves_holm=bool(c['delta'] > 0 and a < 0.05))
    R['secondary'] = sec
    R['secondary_metrics'] = {f'W3 - {b}': dict(iou=[cmp('W3', b, t, 'IoU') for t in LOCKED],
                                                hd95=[compare(data, boot, 'W3', b, t, 'p3', 'HD95') for t in LOCKED])
                              for b in ('MADGNet', 'B1', 'W2')}
    cs = [cmp('W1', 'MADGNet', t) for t in U]
    m = macro(cs, 95)
    n = sum(c['improves'] for c in cs)
    R['R3'] = dict(per_target=cs, macro=m, n_improve=n, label=r1_label(m, n))
    ph = [cmp('W3-', 'MADGNet', t, level=97.5) for t in LOCKED]
    R['post_hoc'] = dict(per_set=ph, macro=macro(ph, 97.5))
    R['table'] = {}
    for t in T_ALL:
        for arm in ARMS:
            try:
                v = [100 * np.mean([float(r['DSC']) for r in data.rows(arm, s, t).values()]) for s in SEEDS]
                R['table'][(arm, t)] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), per_seed=v)
            except KeyError:
                R['table'][(arm, t)] = None
    return R


def report_lines(R):
    L = []

    def block(title, d, key='per_target'):                               # we_rules.py report format
        L.append(title)
        for c in d[key]:
            L.append(f"    {c['target']:17s} Delta {c['delta']:+6.2f} {fmt_ci(c)} ({c['level']} %)  "
                     f"{'improves' if c['improves'] else 'decrease (CI < 0)' if c['decrease'] else '-'}   per seed "
                     + ' '.join(f'{x:+.2f}' for x in c['per_seed']))
        m = d['macro']
        L.append(f"    macro over {len(m['targets'])}: Delta {m['delta']:+6.2f} {fmt_ci(m)} ({m['level']} %)")

    block('P1: W3 - MADGNet over PolypGen + BUS-BRA (97.5 % CI)', R['P1'], 'per_set')
    L.append(f"    => P1 {R['P1']['label']} (CONFIRMED needs the macro CI > 0 and both Delta > 0)")
    block('P2: W3 - W3- over PolypGen + BUS-BRA (97.5 % CI)', R['P2'], 'per_set')
    L.append(f"    => P2 {R['P2']['label']}")
    L.append('Secondary (Holm over the 4 comparisons; two-sided bootstrap p; "improves" iff Delta > 0 and Holm p < 0.05):')
    for c in R['secondary']:
        L.append(f"    {c['comparison']:10s} {c['target']:9s} Delta {c['delta']:+6.2f} {fmt_ci(c)} p {c['p']:.4f} Holm "
                 f"{c['p_holm']:.4f} -> {'improves' if c['improves_holm'] else '-'}")
    for name, d in R['secondary_metrics'].items():
        L.append(f"    {name:12s} IoU " + ' | '.join(f"{c['target']} {c['delta']:+.2f} {fmt_ci(c)}" for c in d['iou'])
                 + ' ; HD95 ' + ' | '.join(f"{c['target']} {c['delta']:+.2f} px" for c in d['hd95']))
    block('R3 (reported): W1 - MADGNet (host effect) over U', R['R3'])
    L.append(f"    => R1 label applied: {R['R3']['label']} (improves on {R['R3']['n_improve']} / 5)")
    block('Post hoc (plan record 2026-11-12 e; descriptive, not a pre-declared test): W3- - MADGNet over PolypGen + BUS-BRA '
          '(97.5 % CI)', R['post_hoc'], 'per_set')
    L.append('Dataset DSC x 100, mean (SD) over the 5 seeds (descriptive):')
    L.append('    ' + ' ' * 17 + ''.join(f'{a:>15s}' for a in ARMS))
    for t in T_ALL:
        L.append(f'    {t:17s}' + ''.join(f"{R['table'][(a, t)]['mean']:8.2f} ({R['table'][(a, t)]['sd']:4.2f})"
                                           if R['table'][(a, t)] else f"{'-':>15s}" for a in ARMS))
    return L


def recheck(data):
    """Session evaluations of a checkpoint whose recorded evaluation exists (same run ID): largest per-image DSC difference."""
    out = []
    for t in LOCKED:
        for k, e in sorted(data.locked[t].items()):
            r = data.recorded_locked.get((t, k))
            if e['origin'] == 'recorded' or r is None or r['run_id'] != e['run_id']:
                continue
            a = read_csv(os.path.join(e['dir'], 'tables', 'per_image_metrics.csv'))
            b = read_csv(os.path.join(r['dir'], 'tables', 'per_image_metrics.csv'))
            if sorted(a) != sorted(b):
                out.append((t, k, float('inf')))
                continue
            out.append((t, k, max(abs(fnum(a[i]['DSC']) - fnum(b[i]['DSC'])) for i in a)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--reference', required=True)
    ap.add_argument('--session', action='append', default=[])
    ap.add_argument('--json', default=None)
    ap.add_argument('--draws', type=int, default=DRAWS)
    a = ap.parse_args(argv)
    data = Data(a.reference, a.session)
    L = ['WavDisNet W3 core: W3 / W3- vs MADGNet and the other locked-set models (W-E rules code; values DSC x 100)']
    for arm in ARMS:
        L.append(f"  {arm:8s} " + ' | '.join(f"{t} {data.where(arm, t)}" for t in ('PolypGen', 'BUS-BRA'))
                 + f" | development sets {data.where(arm, 'CVC-ColonDB')}")
    rc = recheck(data)
    if rc:
        worst = max(x[2] for x in rc)
        L.append(f"  re-evaluated original checkpoints: {len(rc)} | largest per-image DSC difference from the recorded value "
                 f"{worst:.2e}" + ('' if worst <= 1e-4 else '  <- an environment difference: see w3_compare.json'))
    boot = Boot(data, a.draws)
    L.append(f"Bootstrap: {a.draws} draws, default_rng({RNG_SEED}); units "
             + ', '.join(f"{t} {len(boot.units[t]['names'])}/{len(boot.units[t]['ids'])}" for t in T_ALL))
    R = analyse(data, boot)
    L += report_lines(R)
    L += ['Disclosures (fixed in Amendment W3 section 7): ' + '; '.join(DISCLOSURES) + '.']
    print('\n'.join(L))
    if a.json:
        R['recheck'] = [dict(target=t, variant=k[0], seed=k[1], max_abs_dsc_diff=d) for t, k, d in rc]
        R['sources'] = {arm: {t: data.where(arm, t) for t in T_ALL} for arm in ARMS}
        json.dump(to_json(R), open(a.json, 'w'), indent=1)
    return R, L


if __name__ == '__main__':
    main()
