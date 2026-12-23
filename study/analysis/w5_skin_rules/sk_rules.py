"""Skin extension (DRAFT Amendment 2026-11-18 W5): the rules of plan records 2026-11-18 (a) and (b), computed once all 10
runs exist. Local, CPU; reads run summaries, timing files, run reports and per-image CSV files only, and executes nothing
from them.

usage: python -I sk_rules.py <results_history> <ph2_overlap.json> [--json OUT] [--draws N]

  <results_history>   the cumulative results_history of the last skin session (from sk_results.zip)
  <ph2_overlap.json>  overlap_check/ph2_overlap.json of session SK1 (cell [O]); its excluded PH2 ids leave every PH2 statistic
                      except the MADGNet control (which compares with v5 values computed on all 200 images)

Order (record a):
  0. integrity: exactly the 10 planned runs (ISIC2018 x madgnet / dino_lora x seeds 42 / 1234 / 2024 / 3407 / 777), each
     complete, pipeline 8e403ebc63054da7, per-image files for the ISIC test split (261) and PH2 (200); the overlap file
     follows the declared rule and the pinned split lists. Any problem -> INCOMPLETE, no verdict.
  1. CONTROL: MADGNet seeds 42 / 1234 / 2024, mean of the three dataset means (DSC x 100), against the transcribed v5 runs
     (PH2 90.11 / 90.80 / 90.99; ISIC test 89.62 / 90.24 / 90.24): OK if |difference| <= 2.0 on both. Otherwise no verdict.
  2. SK-P1: W3- - MADGNet on PH2, DSC x 100, paired by seed and image; two-level bootstrap (seeds, then images), 10,000
     draws, numpy default_rng(20261108), percentile 95 % interval. CONFIRMED if the lower bound > 0; RELIABLY WORSE if the
     upper bound < 0; otherwise NO RELIABLE DIFFERENCE.
  3. Secondary (95 %, two-sided bootstrap p, Holm over the two): SK-S1 ISIC test DSC; SK-S2 PH2 IoU.
  4. Descriptive: per-seed values, recall / precision / empty predictions / failures (DSC < 0.1), training epochs and time,
     MADGNet against the published values (PH2 91.3, ISIC 90.2).
Engine: w3_compare.py of the W3 core package (SHA-256 pinned below), its functions unchanged; configured for one source
(ISIC2018) and the fixed target order of the unit draws (PH2, then ISIC2018), declared in record (b).
"""
import argparse, glob, hashlib, importlib.util, json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, '..', '..', 'release', 'WavDisNet_W3_core', 'w3_compare.py')
ENGINE_SHA256 = '49f14daf32d532517e32ba9dbea24fc6994ed322dd51a9c8aa1871a2aab3224e'
PIPELINE = '8e403ebc63054da7'
SEEDS = (42, 1234, 2024, 3407, 777)
VARIANT = {'MADGNet': 'madgnet', 'W3-': 'dino_lora'}
TARGETS = ('PH2', 'ISIC2018')                          # fixed order of the unit draws (record b)
N_IMAGES = {'PH2': 200, 'ISIC2018': 261}
V5_MADGNET = {'PH2': {42: 90.11, 1234: 90.80, 2024: 90.99}, 'ISIC2018': {42: 89.62, 1234: 90.24, 2024: 90.24}}
CONTROL_TOL = 2.0
PAPER_MADGNET = {'PH2': 91.3, 'ISIC2018': 90.2}
OVERLAP_RULE = dict(hamming_max=4, thumb_corr_min=0.95, orientations=8, isic_splits=['train', 'val'])
LIST_SHA256 = {'train': '887c85fb7bfb88a9656d9ba4c36bdd1071ba4495a704c3e179e7bf795f03697e',
               'val': 'b6a53cbafe89e7fe3a9f87107d176762631f31161158e1617ad82291a3fc94d3',
               'PH2': '5b82313913b7ae13dcc1282698bfc5f72dc1c1971c03ec7924be8e82d431918b'}
OK_STATUS = ('PASS', 'SKIPPED', 'DONE', 'SAVED')      # step statuses of a healthy run (FAIL / RUNNING / STOPPED / OOM / WARN are not)
RUN_RE = re.compile(r'^ISIC2018__(madgnet|dino_lora)__seed(42|1234|2024|3407|777)__\d{8}-\d{6}Z$')
DISCLOSURES = ['PH2 is an external test used before with MADGNet / WBU (v5) and B1 (v6); never with a DINOv2 model; not locked',
               'no supervisor approval is recorded for Amendment W5',
               'started after the 2026-11-11 "experiments ended" decision and after the W4 null result',
               'a concurrent preprint (Kutlusan & Li, arXiv 2611.14519) evaluated LoRA-DINOv2 on PH2']


def load_engine(path=ENGINE):
    raw = open(path, 'rb').read()
    if hashlib.sha256(raw).hexdigest() != ENGINE_SHA256:
        raise SystemExit(f'{path}: not the pinned w3_compare.py ({ENGINE_SHA256[:16]})')
    spec = importlib.util.spec_from_file_location('w3_compare_engine', path)
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    E.SEEDS = SEEDS
    E.SOURCES = ('ISIC2018',)
    E.SOURCE = {t: 'ISIC2018' for t in TARGETS}
    E.T_ALL = TARGETS
    E.ARM_VARIANT = {a: (lambda v: (lambda s: v))(v) for a, v in VARIANT.items()}
    return E


class SkinData:
    """Per-image rows of (arm, seed, target) from the 10 training runs; PH2 rows without the excluded ids."""

    def __init__(self, E, history, excluded=()):
        self.E, self.excluded = E, set(excluded)
        self.runs, self.problems, self.extra = {}, [], []
        for f in sorted(glob.glob(os.path.join(history, '*', 'run_summary.json'))):
            d = os.path.dirname(f)
            s = json.load(open(f))
            if s.get('mode') != 'train':
                continue
            m = RUN_RE.match(os.path.basename(d))
            if not m or s.get('dataset') != 'ISIC2018' or s.get('model_variant') != m.group(1) or int(s.get('seed')) != int(m.group(2)):
                self.extra.append(os.path.basename(d))
                continue
            k = (m.group(1), int(m.group(2)))
            if k in self.runs:
                self.problems.append(f'two runs for {k}: {os.path.basename(self.runs[k])} and {os.path.basename(d)}')
            self.runs[k] = d
        for a, v in VARIANT.items():
            for s in SEEDS:
                d = self.runs.get((v, s))
                if d is None:
                    self.problems.append(f'missing run {a} ({v}) seed {s}')
                    continue
                self.problems += [f'{os.path.basename(d)}: {p}' for p in run_problems(d)]
        if self.extra:
            self.problems.append(f'unexpected training runs in the history: {self.extra}')

    def rows(self, arm, seed, target, ref=None, all_images=False):
        d = self.runs[(VARIANT[arm], seed)]
        sub = 'tables' if target == 'ISIC2018' else os.path.join('unseen', 'PH2', 'tables')
        rows = self.E.read_csv(os.path.join(d, sub, 'per_image_metrics.csv'))
        if target == 'PH2' and self.excluded and not all_images:
            rows = {k: r for k, r in rows.items() if k not in self.excluded}
        return rows


def run_problems(d):
    out = []
    try:
        rep = open(os.path.join(d, 'final_run_report.txt'), encoding='utf-8', errors='replace').read()
        if f'pipeline SHA-256 {PIPELINE}' not in rep:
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
    for t, sub in (('ISIC2018', 'tables'), ('PH2', os.path.join('unseen', 'PH2', 'tables'))):
        p = os.path.join(d, sub, 'per_image_metrics.csv')
        if not os.path.isfile(p):
            out.append(f'no per-image file for {t}')
            continue
        n = sum(1 for _ in open(p)) - 1
        if n != N_IMAGES[t]:
            out.append(f'{t}: {n} per-image rows, expected {N_IMAGES[t]}')
    return out


def overlap_problems(ov):
    out = []
    if ov.get('rule') != OVERLAP_RULE:
        out.append(f"overlap rule {ov.get('rule')} is not the declared rule {OVERLAP_RULE}")
    for k, v in LIST_SHA256.items():
        if (ov.get('list_sha256') or {}).get(k) != v:
            out.append(f'overlap check used another {k} list')
    if ov.get('n_ph2') != 200:
        out.append(f"overlap check covered {ov.get('n_ph2')} PH2 images, expected 200")
    return out


def dataset_mean(E, rows, metric='DSC'):
    return float(np.mean([E.fnum(r[metric]) for r in rows.values()]) * 100)


def control(E, data):
    out = {}
    for t in TARGETS:
        new = {s: dataset_mean(E, data.rows('MADGNet', s, t, all_images=True)) for s in V5_MADGNET[t]}
        mn, mv = float(np.mean(list(new.values()))), float(np.mean(list(V5_MADGNET[t].values())))
        out[t] = dict(new=new, v5=V5_MADGNET[t], new_mean=mn, v5_mean=mv, diff=mn - mv, ok=bool(abs(mn - mv) <= CONTROL_TOL))
    return dict(sets=out, ok=all(v['ok'] for v in out.values()), tolerance=CONTROL_TOL)


def label(c):
    lo, hi = c['ci']
    return 'CONFIRMED' if lo > 0 else 'RELIABLY WORSE' if hi < 0 else 'NO RELIABLE DIFFERENCE'


def descriptive(E, data):
    out = {}
    for a, v in VARIANT.items():
        for t in TARGETS:
            per = []
            for s in SEEDS:
                rows = data.rows(a, s, t)
                d = np.array([E.fnum(r['DSC']) for r in rows.values()])
                p = np.array([E.fnum(r['Precision']) for r in rows.values()])
                rc = np.array([E.fnum(r['Recall']) for r in rows.values()])
                per.append(dict(seed=s, DSC=100 * float(d.mean()), IoU=dataset_mean(E, rows, 'IoU'),
                                recall=float(np.nanmean(rc)), precision=float(np.nanmean(p)), empty=float(np.isnan(p).mean()),
                                failures=float((d < 0.1).mean())))
            out[(a, t)] = per
        for s in SEEDS:
            d = data.runs[(v, s)]
            sm, tm = json.load(open(os.path.join(d, 'run_summary.json'))), json.load(open(os.path.join(d, 'timing.json')))
            out[(a, 'train', s)] = dict(best_epoch=sm.get('best_epoch'), best_val_dsc=sm.get('best_val_dsc'),
                                        epochs_run=tm.get('epochs_run'), mean_epoch_s=tm.get('mean_epoch_time_s'),
                                        train_h=(tm.get('total_epoch_time_s') or 0) / 3600)
    return out


def analyse(E, data, draws):
    boot = E.Boot(data, draws=draws)
    p1 = E.improves(E.compare(data, boot, 'W3-', 'MADGNet', 'PH2'), 95)
    p1.update(label=label(p1), seeds_positive=int(sum(x > 0 for x in p1['per_seed'])))
    sec = []
    for name, t, metric in (('SK-S1 ISIC test DSC', 'ISIC2018', 'DSC'), ('SK-S2 PH2 IoU', 'PH2', 'IoU')):
        c = E.improves(E.compare(data, boot, 'W3-', 'MADGNet', t, metric=metric), 95)
        c.update(name=name, metric=metric, p=E.p_two_sided(c['draws']), label=label(c))
        sec.append(c)
    for c, ph in zip(sec, E.holm([c['p'] for c in sec])):
        c['p_holm'] = ph
    return dict(p1=p1, secondary=sec, boot_units={t: len(boot.units[t]['names']) for t in TARGETS})


def report(R):
    L = ['WavDisNet skin extension (DRAFT Amendment 2026-11-18 W5) - W3- vs MADGNet, ISIC 2018 -> PH2',
         f"history: {R['history']}", f"overlap file: {R['overlap_file']}",
         f"engine: w3_compare.py {ENGINE_SHA256[:16]} | bootstrap {R['draws']} draws, default_rng(20261108), targets in the "
         f"order {list(TARGETS)}; values DSC / IoU x 100", '']
    L.append(f"PH2 overlap exclusions (record a rule): {len(R['excluded'])} {R['excluded']}")
    if R['status'] == 'INCOMPLETE':
        L += ['', 'STATUS: INCOMPLETE - no verdict. Problems:'] + [f'  - {p}' for p in R['problems']]
        return L
    C = R['control']
    L += ['', f"[1] CONTROL (MADGNet seeds 42 / 1234 / 2024 vs v5; all images; |difference| <= {CONTROL_TOL}): "
              f"{'OK' if C['ok'] else 'FAILED - no verdict until the cause is explained'}"]
    for t, v in C['sets'].items():
        new = ' / '.join('%.2f' % x for x in v['new'].values())
        old = ' / '.join('%.2f' % x for x in v['v5'].values())
        L.append(f"  {t:9s} new {new} (mean {v['new_mean']:.2f}) | v5 {old} (mean {v['v5_mean']:.2f}) | difference "
                 f"{v['diff']:+.2f} -> {'ok' if v['ok'] else 'NOT ok'}")
    p1 = R['p1']
    tag = '' if C['ok'] else '  [control failed: reported, not a verdict]'
    L += ['', f"[2] SK-P1  W3- - MADGNet, PH2 DSC ({R['boot_units']['PH2']} images): {p1['delta']:+.2f} "
              f"{R['fmt'](p1)} (95 %) -> {p1['label'] if C['ok'] else 'NO VERDICT'}{tag}",
          f"     per seed {' / '.join(f'{x:+.2f}' for x in p1['per_seed'])} ({p1['seeds_positive']} / 5 > 0) | W3- "
          f"{p1['cand_mean']:.2f}, MADGNet {p1['ref_mean']:.2f}"]
    L += ['', '[3] Secondary (95 %, two-sided bootstrap p, Holm over the two):']
    for c in R['secondary']:
        L.append(f"  {c['name']:20s} {c['delta']:+.2f} {R['fmt'](c)} | p {c['p']:.4f}, Holm {c['p_holm']:.4f} | "
                 f"{c['label']} | per seed {' / '.join(f'{x:+.2f}' for x in c['per_seed'])}{tag}")
    D = R['descriptive']
    L += ['', '[4] Descriptive (PH2 without the excluded images):',
          '  arm      set       seed   DSC     IoU    recall  precision  empty %  failures %']
    for a in VARIANT:
        for t in TARGETS:
            for r in D[(a, t)]:
                L.append(f"  {a:8s} {t:9s} {r['seed']:<5} {r['DSC']:6.2f}  {r['IoU']:6.2f}  {r['recall']:.3f}   {r['precision']:.3f}"
                         f"      {100 * r['empty']:5.1f}    {100 * r['failures']:5.1f}")
            m = np.mean([r['DSC'] for r in D[(a, t)]])
            extra = f" | published MADGNet {PAPER_MADGNET[t]}" if a == 'MADGNet' else ''
            L.append(f"  {a:8s} {t:9s} mean  {m:6.2f}{extra}")
    L += ['  training (best epoch / epochs run / mean s per epoch / hours):']
    for a in VARIANT:
        L.append(f"  {a:8s} " + ' | '.join(f"s{s} {D[(a, 'train', s)]['best_epoch']} / {D[(a, 'train', s)]['epochs_run']} / "
                                          f"{(D[(a, 'train', s)]['mean_epoch_s'] or 0):.0f} / {D[(a, 'train', s)]['train_h']:.2f}"
                                          for s in SEEDS))
    L += ['', 'Disclosures:'] + [f'  - {d}' for d in DISCLOSURES]
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('history')
    ap.add_argument('overlap')
    ap.add_argument('--json')
    ap.add_argument('--draws', type=int, default=10_000)
    a = ap.parse_args(argv)
    E = load_engine()
    ov = json.load(open(a.overlap))
    excluded = sorted(ov.get('excluded_ph2', []))
    data = SkinData(E, a.history, excluded)
    problems = data.problems + overlap_problems(ov)
    if not problems:
        ph2_ids = set(data.rows('MADGNet', SEEDS[0], 'PH2', all_images=True))
        if set(excluded) - ph2_ids:
            problems.append(f'excluded ids not in PH2: {sorted(set(excluded) - ph2_ids)}')
    R = dict(history=os.path.abspath(a.history), overlap_file=os.path.abspath(a.overlap), draws=a.draws, excluded=excluded,
             problems=problems, status='INCOMPLETE' if problems else 'COMPLETE', fmt=E.fmt_ci)
    if not problems:
        R['control'] = control(E, data)
        R.update(analyse(E, data, a.draws))
        R['descriptive'] = descriptive(E, data)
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
