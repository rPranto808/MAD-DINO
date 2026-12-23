"""Fundus extension (DRAFT Amendment 2026-11-20 W6): the rules of plan record (a) as amended by (b1)-(b3) and the build
record, computed ONCE after all 20 runs exist. Local, CPU; reads run summaries, timing files, run reports and per-image CSV
files of the results history plus the package's manifest / overlap / prior-mask files, and executes nothing from them.

usage: python -I fd_rules.py <results_history> <package dir> [--json OUT] [--draws N]

  <results_history>  the cumulative results_history of the last fundus session (from fd_results.zip)
  <package dir>      the prepared W6 package (WavDisNet_W6_fundus; its manifest.json must be the pinned one)

Order (record a):
  0. integrity: exactly the 20 planned runs (REFUGE-OD / REFUGE-OC x madgnet / dino_lora x seeds 42 / 1234 / 2024 / 3407 /
     777), each complete, pipeline PIPELINE, per-image files for the in-domain test (80) and every target (all images of
     the package); the package manifest is the pinned one. Any problem -> INCOMPLETE, no verdict.
  1. CONTROL: C1 MADGNet 5-seed mean in-domain (REFUGE test) DSC >= 85 (OD) and >= 70 (OC); C2 on every target and task
     MADGNet 5-seed mean DSC > the prior-mask DSC on the same images. Otherwise no verdict.
  2. FD-P1: W3- - MADGNet on the per-image mean of OD and OC DSC x 100, paired by seed and image, macro over the targets
     (weight 1/3 each); two-level bootstrap (seeds, then images within each target), 10,000 draws, default_rng(20261120),
     unit-draw order REFUGEval, DrishtiGS, RIMONEDL, then REFUGE (in-domain, FD-S3); percentile 95 % interval.
     CONFIRMED if the lower bound > 0; RELIABLY WORSE if the upper bound < 0; otherwise NO RELIABLE DIFFERENCE.
  3. Secondary (95 %, two-sided bootstrap p, Holm over the three): FD-S1 OC DSC macro; FD-S2 OD DSC macro; FD-S3 in-domain
     REFUGE test, mean of OD and OC.
  4. Descriptive: per target, task and seed DSC / IoU / recall / precision / empty predictions / failures (DSC < 0.1); the
     prior-mask level; training epochs and time. (The vertical cup-to-disc ratio is computed by a separate descriptive
     script from the returned prediction masks: build record.)
Target images flagged by the overlap check (union of the two checks, record b3) leave every target statistic.
Engine: w3_compare.py of the W3 core package (SHA-256 pinned below), functions unchanged; configured for one source (REFUGE).
"""
import argparse, glob, hashlib, importlib.util, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, '..', '..', 'release', 'WavDisNet_W3_core', 'w3_compare.py')
ENGINE_SHA256 = '49f14daf32d532517e32ba9dbea24fc6994ed322dd51a9c8aa1871a2aab3224e'
PIPELINE = '1efee822cb2061c2'            # the built W6 pipeline (build record c2)
MANIFEST_SHA256 = '2ed6089d04b0809adf11cd44b6132d9ce6e4a80bf296a4b1628940cceb75b138'   # final package manifest.json (c2)
SEEDS = (42, 1234, 2024, 3407, 777)
TASKS = ('OD', 'OC')
VARIANT = {'MADGNet': 'madgnet', 'W3-': 'dino_lora'}
TARGETS = ('REFUGEval', 'DrishtiGS', 'RIMONEDL')
INDOMAIN = 'REFUGE'
DRAWS, RNG_SEED = 10_000, 20261120
C1_MIN = {'OD': 85.0, 'OC': 70.0}
OK_STATUS = ('PASS', 'SKIPPED', 'DONE', 'SAVED')
RUN_RE = re.compile(r'^REFUGE-(OD|OC)__(madgnet|dino_lora)__seed(42|1234|2024|3407|777)__\d{8}-\d{6}Z$')
OVERLAP_RULE = dict(hamming_max=4, thumb_corr_min=0.95, orientations=8, isic_splits=['train', 'val'])
DISCLOSURES = ['no supervisor approval is recorded for Amendment W6 (nor for W5)',
               'started after the 2026-11-11 "experiments ended" decision, the W4 null result and the W5 result',
               'crops use the reference disc position plus a fixed random shift (record b2); not comparable to centred-ROI papers',
               'the OC prior mask is empty, so control C2 for OC only checks DSC > 0 (record b3)',
               'foundation models with PEFT for disc / cup segmentation are prior art (FunduSegmenter, SAM2LoRA; WaveSDG to be read)']


def sha256_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def load_engine(path=ENGINE):
    raw = open(path, 'rb').read()
    if hashlib.sha256(raw).hexdigest() != ENGINE_SHA256:
        raise SystemExit(f'{path}: not the pinned w3_compare.py ({ENGINE_SHA256[:16]})')
    spec = importlib.util.spec_from_file_location('w3_compare_engine', path)
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    E.SEEDS = SEEDS
    E.SOURCES = (INDOMAIN,)
    E.T_ALL = TARGETS + (INDOMAIN,)
    E.SOURCE = {t: INDOMAIN for t in E.T_ALL}
    E.ARM_VARIANT = {a: (lambda v: (lambda s: v))(v) for a, v in VARIANT.items()}
    return E


def run_problems(d, n_rows):
    """Problems of one run folder; n_rows = {'REFUGE': 80, '<target>-<task>': n}."""
    out = []
    try:
        if f'pipeline SHA-256 {PIPELINE}' not in open(os.path.join(d, 'final_run_report.txt'), encoding='utf-8',
                                                      errors='replace').read():
            out.append(f'not pipeline {PIPELINE}')
    except FileNotFoundError:
        out.append('no final_run_report.txt')
    try:
        if not json.load(open(os.path.join(d, 'timing.json'))).get('training_complete'):
            out.append('training not complete')
    except FileNotFoundError:
        out.append('no timing.json')
    try:
        st = json.load(open(os.path.join(d, 'step_status.json')))['steps']
        bad = {k: v['status'] for k, v in st.items() if v['status'] not in OK_STATUS}
        if bad:
            out.append(f'steps not PASS: {bad}')
    except (FileNotFoundError, KeyError):
        out.append('no step_status.json')
    for t, n in n_rows.items():
        p = os.path.join(d, 'tables' if t == INDOMAIN else os.path.join('unseen', t, 'tables'), 'per_image_metrics.csv')
        if not os.path.isfile(p):
            out.append(f'no per-image file for {t}')
            continue
        k = sum(1 for _ in open(p)) - 1
        if k != n:
            out.append(f'{t}: {k} per-image rows, expected {n}')
    return out


class FundusData:
    """Rows per (arm, seed, target): per image the OD and OC values of the two task runs of that arm and seed, their mean as
    DSC / IoU; target images in `excluded` are left out (never the in-domain test)."""

    def __init__(self, E, history, counts, excluded):
        self.E, self.excluded, self.runs, self.problems, self.extra = E, excluded, {}, [], []
        for f in sorted(glob.glob(os.path.join(history, '*', 'run_summary.json'))):
            d = os.path.dirname(f)
            s = json.load(open(f))
            if s.get('mode') != 'train':
                continue
            m = RUN_RE.match(os.path.basename(d))
            if not m or s.get('dataset') != f'REFUGE-{m.group(1)}' or s.get('model_variant') != m.group(2) \
                    or int(s.get('seed')) != int(m.group(3)):
                self.extra.append(os.path.basename(d))
                continue
            k = (m.group(1), m.group(2), int(m.group(3)))
            if k in self.runs:
                self.problems.append(f'two runs for {k}: {os.path.basename(self.runs[k])} and {os.path.basename(d)}')
            self.runs[k] = d
        for task in TASKS:
            n_rows = {INDOMAIN: counts[f'REFUGE_{task}']['test']}
            n_rows.update({f'{t}-{task}': counts[f'{t}_{task}']['test'] for t in TARGETS})
            for a, v in VARIANT.items():
                for s in SEEDS:
                    d = self.runs.get((task, v, s))
                    if d is None:
                        self.problems.append(f'missing run {a} ({v}) {task} seed {s}')
                        continue
                    self.problems += [f'{os.path.basename(d)}: {p}' for p in run_problems(d, n_rows)]
        if self.extra:
            self.problems.append(f'unexpected training runs in the history: {self.extra}')
        self._cache = {}

    def task_rows(self, arm, seed, target, task):
        d = self.runs[(task, VARIANT[arm], seed)]
        sub = 'tables' if target == INDOMAIN else os.path.join('unseen', f'{target}-{task}', 'tables')
        return self.E.read_csv(os.path.join(d, sub, 'per_image_metrics.csv'))

    def rows(self, arm, seed, target, ref=None):
        key = (arm, seed, target)
        if key not in self._cache:
            od, oc = self.task_rows(arm, seed, target, 'OD'), self.task_rows(arm, seed, target, 'OC')
            if set(od) != set(oc):
                raise RuntimeError(f'{arm} seed {seed} {target}: OD and OC image ids differ')
            ex = set() if target == INDOMAIN else set(self.excluded.get(target, []))
            f = self.E.fnum
            out = {}
            for i in sorted(set(od) - ex):
                r = {'id': i, 'group': ''}
                for m in ('DSC', 'IoU', 'Precision', 'Recall'):
                    r[f'{m}_OD'], r[f'{m}_OC'] = f(od[i][m]), f(oc[i][m])
                r['DSC'] = (r['DSC_OD'] + r['DSC_OC']) / 2
                r['IoU'] = (r['IoU_OD'] + r['IoU_OC']) / 2
                out[i] = r
            self._cache[key] = out
        return self._cache[key]


def label(ci):
    lo, hi = ci
    return 'CONFIRMED' if lo > 0 else 'RELIABLY WORSE' if hi < 0 else 'NO RELIABLE DIFFERENCE'


def seed_means(data, arm, target, metric):
    return [100 * float(np.mean([r[metric] for r in data.rows(arm, s, target).values()])) for s in SEEDS]


def control(data, prior):
    c1 = {t: dict(seed_means=seed_means(data, 'MADGNet', INDOMAIN, f'DSC_{t}')) for t in TASKS}
    for t, v in c1.items():
        v.update(mean=float(np.mean(v['seed_means'])), min=C1_MIN[t])
        v['ok'] = bool(v['mean'] >= C1_MIN[t])
    c2 = {}
    for tg in TARGETS:
        for t in TASKS:
            ids = sorted(data.rows('MADGNet', SEEDS[0], tg))
            pr = prior['tasks'][t]['targets'][tg]['per_image']
            pm = float(np.mean([pr[i] for i in ids]))
            mm = float(np.mean(seed_means(data, 'MADGNet', tg, f'DSC_{t}')))
            c2[f'{tg}-{t}'] = dict(madgnet=mm, prior=pm, ok=bool(mm > pm))
    return dict(c1=c1, c2=c2, ok=all(v['ok'] for v in c1.values()) and all(v['ok'] for v in c2.values()))


def analyse(E, data, draws):
    boot = E.Boot(data, draws=draws, seed=RNG_SEED)

    def macro_of(metric):
        comps = [E.compare(data, boot, 'W3-', 'MADGNet', t, metric=metric) for t in TARGETS]
        for c in comps:
            E.improves(c, 95)
        m = E.macro(comps, 95)
        m.update(per_target={c['target']: dict(delta=c['delta'], ci=c['ci'], cand=c['cand_mean'], ref=c['ref_mean'],
                                               per_seed=c['per_seed']) for c in comps},
                 per_seed=np.mean([c['per_seed'] for c in comps], 0).tolist(),
                 cand_mean=float(np.mean([c['cand_mean'] for c in comps])), ref_mean=float(np.mean([c['ref_mean'] for c in comps])))
        m['label'] = label(m['ci'])
        m['seeds_positive'] = int(sum(x > 0 for x in m['per_seed']))
        return m
    p1 = macro_of('DSC')
    sec = []
    for name, metric in (('FD-S1 OC DSC (macro)', 'DSC_OC'), ('FD-S2 OD DSC (macro)', 'DSC_OD')):
        m = macro_of(metric)
        m.update(name=name, p=E.p_two_sided(m['draws']))
        sec.append(m)
    c3 = E.improves(E.compare(data, boot, 'W3-', 'MADGNet', INDOMAIN, metric='DSC'), 95)
    c3.update(name='FD-S3 in-domain REFUGE test (OD+OC)/2', p=E.p_two_sided(c3['draws']), label=label(c3['ci']),
              seeds_positive=int(sum(x > 0 for x in c3['per_seed'])))
    sec.append(c3)
    for c, ph in zip(sec, E.holm([c['p'] for c in sec])):
        c['p_holm'] = ph
    return dict(p1=p1, secondary=sec, boot_units={t: len(boot.units[t]['names']) for t in E.T_ALL})


def descriptive(E, data, prior):
    out = {}
    for a in VARIANT:
        for tg in TARGETS + (INDOMAIN,):
            for t in TASKS:
                per = []
                for s in SEEDS:
                    rows = data.rows(a, s, tg)
                    d = np.array([r[f'DSC_{t}'] for r in rows.values()])
                    p = np.array([r[f'Precision_{t}'] for r in rows.values()])
                    rc = np.array([r[f'Recall_{t}'] for r in rows.values()])
                    per.append(dict(seed=s, DSC=100 * float(d.mean()), IoU=100 * float(np.mean([r[f'IoU_{t}'] for r in rows.values()])),
                                    recall=float(np.nanmean(rc)), precision=float(np.nanmean(p)) if np.isfinite(p).any() else float('nan'),
                                    empty=float(np.isnan(p).mean()), failures=float((d < 0.1).mean())))
                out[(a, tg, t)] = per
        for t in TASKS:
            for s in SEEDS:
                d = data.runs[(t, VARIANT[a], s)]
                sm, tm = json.load(open(os.path.join(d, 'run_summary.json'))), json.load(open(os.path.join(d, 'timing.json')))
                out[(a, 'train', t, s)] = dict(best_epoch=sm.get('best_epoch'), epochs_run=tm.get('epochs_run'),
                                               mean_epoch_s=tm.get('mean_epoch_time_s'),
                                               train_h=(tm.get('total_epoch_time_s') or 0) / 3600)
    return out


def package_problems(pkg, man):
    out = []
    if MANIFEST_SHA256 and sha256_file(os.path.join(pkg, 'manifest.json')) != MANIFEST_SHA256:
        out.append('the package manifest.json is not the pinned one')
    for t in TARGETS:
        if f'{t}_OD' not in man.get('counts', {}):
            out.append(f'target {t} is not in the package')
    ov = json.load(open(os.path.join(pkg, 'meta', 'fd_overlap.json')))
    if ov.get('rule') != OVERLAP_RULE:
        out.append(f"overlap rule {ov.get('rule')} is not the declared rule")
    for k in ('shifted_crops', 'centred_crops'):
        if set(ov.get(k, {})) < set(TARGETS):
            out.append(f'overlap check ({k}) misses a target')
    for t in TARGETS:
        u = set(ov.get('shifted_crops', {}).get(t, {}).get('excluded', [])) | set(ov.get('centred_crops', {}).get(t, {}).get('excluded', []))
        if sorted(u) != sorted(ov.get('excluded', {}).get(t, [])):
            out.append(f'{t}: the excluded list is not the union of the two checks')
    return out, ov


def report(R):
    L = ['WavDisNet fundus extension (DRAFT Amendment 2026-11-20 W6) - W3- vs MADGNet, REFUGE -> ' + ' / '.join(TARGETS),
         f"history: {R['history']}", f"package: {R['package']}",
         f"engine: w3_compare.py {ENGINE_SHA256[:16]} | pipeline {PIPELINE} | bootstrap {R['draws']} draws, default_rng({RNG_SEED}), "
         f"unit-draw order {list(TARGETS) + [INDOMAIN]}; values DSC / IoU x 100", '']
    L.append('overlap exclusions (union of two checks, record b3): ' + '; '.join(f'{t} {len(v)} {v}' for t, v in R['excluded'].items()))
    if R['status'] == 'INCOMPLETE':
        L += ['', 'STATUS: INCOMPLETE - no verdict. Problems:'] + [f'  - {p}' for p in R['problems']]
        return L
    C = R['control']
    L += ['', f"[1] CONTROL: {'OK' if C['ok'] else 'FAILED - no verdict until the cause is explained'}"]
    for t, v in C['c1'].items():
        L.append(f"  C1 in-domain {t}: MADGNet {' / '.join('%.2f' % x for x in v['seed_means'])} (mean {v['mean']:.2f}) "
                 f">= {v['min']:.0f} -> {'ok' if v['ok'] else 'NOT ok'}")
    for k, v in C['c2'].items():
        L.append(f"  C2 {k:14s} MADGNet {v['madgnet']:.2f} > prior mask {v['prior']:.2f} -> {'ok' if v['ok'] else 'NOT ok'}")
    tag = '' if C['ok'] else '  [control failed: reported, not a verdict]'
    p1 = R['p1']
    L += ['', f"[2] FD-P1  W3- - MADGNet, (OD + OC) / 2 DSC, macro over {len(TARGETS)} targets: {p1['delta']:+.2f} "
              f"{R['fmt'](p1)} (95 %) -> {p1['label'] if C['ok'] else 'NO VERDICT'}{tag}",
          f"     per seed {' / '.join(f'{x:+.2f}' for x in p1['per_seed'])} ({p1['seeds_positive']} / 5 > 0) | W3- "
          f"{p1['cand_mean']:.2f}, MADGNet {p1['ref_mean']:.2f}"]
    for t, v in p1['per_target'].items():
        L.append(f"     {t:10s} ({R['boot_units'][t]} images) {v['delta']:+.2f} {R['fmt'](v)} | W3- {v['cand']:.2f}, MADGNet {v['ref']:.2f}")
    L += ['', '[3] Secondary (95 %, two-sided bootstrap p, Holm over the three):']
    for c in R['secondary']:
        L.append(f"  {c['name']:40s} {c['delta']:+.2f} {R['fmt'](c)} | p {c['p']:.4f}, Holm {c['p_holm']:.4f} | {c['label']} | "
                 f"per seed {' / '.join(f'{x:+.2f}' for x in c['per_seed'])}{tag}")
    D = R['descriptive']
    L += ['', '[4] Descriptive (targets without the excluded images):',
          '  arm      set        task seed   DSC     IoU    recall  precision  empty %  failures %']
    for a in VARIANT:
        for tg in TARGETS + (INDOMAIN,):
            for t in TASKS:
                for r in D[(a, tg, t)]:
                    L.append(f"  {a:8s} {tg:10s} {t:4s} {r['seed']:<5} {r['DSC']:6.2f}  {r['IoU']:6.2f}  {r['recall']:.3f}   "
                             f"{r['precision']:.3f}      {100 * r['empty']:5.1f}    {100 * r['failures']:5.1f}")
                L.append(f"  {a:8s} {tg:10s} {t:4s} mean  {np.mean([r['DSC'] for r in D[(a, tg, t)]]):6.2f}")
    L += ['  training (best epoch / epochs run / mean s per epoch / hours):']
    for a in VARIANT:
        for t in TASKS:
            L.append(f"  {a:8s} {t}: " + ' | '.join(
                f"s{s} {D[(a, 'train', t, s)]['best_epoch']} / {D[(a, 'train', t, s)]['epochs_run']} / "
                f"{(D[(a, 'train', t, s)]['mean_epoch_s'] or 0):.0f} / {D[(a, 'train', t, s)]['train_h']:.2f}" for s in SEEDS))
    L += ['', 'Disclosures:'] + [f'  - {d}' for d in DISCLOSURES]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('history')
    ap.add_argument('package')
    ap.add_argument('--json')
    ap.add_argument('--draws', type=int, default=DRAWS)
    a = ap.parse_args(argv)
    E = load_engine()
    man = json.load(open(os.path.join(a.package, 'manifest.json')))
    problems, ov = package_problems(a.package, man)
    excluded = {t: ov.get('excluded', {}).get(t, []) for t in TARGETS}
    R = dict(history=os.path.abspath(a.history), package=os.path.abspath(a.package), draws=a.draws, excluded=excluded,
             problems=problems, fmt=E.fmt_ci)
    if not problems:
        data = FundusData(E, a.history, man['counts'], excluded)
        R['problems'] = problems = data.problems
    R['status'] = 'INCOMPLETE' if problems else 'COMPLETE'
    if not problems:
        prior = json.load(open(os.path.join(a.package, 'meta', 'prior_mask_dsc.json')))
        R['control'] = control(data, prior)
        R.update(analyse(E, data, a.draws))
        R['descriptive'] = descriptive(E, data, prior)
    text = '\n'.join(report(R)) + '\n'
    sys.stdout.write(text)
    if a.json:
        out = {k: v for k, v in R.items() if k != 'fmt'}
        if 'descriptive' in out:
            out['descriptive'] = {' / '.join(map(str, k)): v for k, v in out['descriptive'].items()}
        json.dump(E.to_json(out), open(a.json, 'w'), indent=1)
    return R


if __name__ == '__main__':
    main()
