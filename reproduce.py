"""Reproduces every statistic, table and figure of the MAD-DINO paper from the stored per-image results of the training runs.

usage:  python reproduce.py                  full run (74 s on an 8-core laptop CPU; the bootstraps use 10,000 draws)
        python reproduce.py --verify-only    only check the SHA-256 manifest of the stored results

What it does, in order (nothing is downloaded and no network access is needed):
  1. checks every stored result file against MANIFEST.sha256
  2. reruns the 15 recorded analyses (paper/build/rerun_recorded.py: seen/unseen statistics, W-E rules, dermoscopy rule,
     fundus rule, ablation W7, design probes W4, 2 x 2 isolation W8, nnU-Net W8B, held-out post hoc test) and checks each
     against the output recorded at the time of the analysis (study/analysis/...)
  3. reruns the extra ablation statistics and the table/number export (make_tables.py, 53 internal cross-checks)
  4. reruns the W9 analyses (BrEaST and BUS-UCLM, new baselines and controls, sensitivity analyses, lung CT)
     and checks them against their recorded outputs
  5. exports the revision values, draws Fig. 2 and the supplementary figures, writes Tables 1-8 and S2-S9 as text
  6. compares every regenerated file with paper/expected/ (numbers within 1e-9; table text character by character against
     the tables of the submitted manuscript and supplement)
Writes REPRODUCTION_REPORT.txt and exits with 0 only if every check passes.
"""
import hashlib, json, math, os, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(ROOT, 'paper', 'build')
EXP = os.path.join(ROOT, 'paper', 'expected')
STUDY = os.path.join(ROOT, 'study')
KO, AN = os.path.join(STUDY, 'kaggle_outputs'), os.path.join(STUDY, 'analysis')
OUT = os.path.join(ROOT, 'out')
PY = sys.executable
REPORT, OK = [], []


def log(s=''):
    print(s, flush=True)
    REPORT.append(s)


def check(name, passed, detail=''):
    OK.append(bool(passed))
    log(f'[{"PASS" if passed else "FAIL"}] {name}' + (f' | {detail}' if detail else ''))


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(name, script, *args):
    t = time.time()
    r = subprocess.run([PY, '-I', '-X', 'utf8', script] + list(args), capture_output=True, text=True, encoding='utf-8',
                       errors='replace', cwd=os.path.dirname(script))
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    open(os.path.join(OUT, 'logs', f'{name}.log'), 'w', encoding='utf-8').write(r.stdout + '\n--- stderr ---\n' + r.stderr)
    check(f'{name} ran', r.returncode == 0, f'{time.time() - t:.0f} s' + ('' if r.returncode == 0 else f', exit {r.returncode}, see out/logs/{name}.log'))
    return r.returncode == 0, r.stdout


PATH_RE = re.compile(r'[A-Za-z]:[\\/]|(?:^|[\s=(\'"])/(?:[\w.&-]+/)+')     # a file location (differs between computers)


def is_path(s):
    return isinstance(s, str) and bool(PATH_RE.search(s))


def num_diff(a, b, path='', out=None, tol=1e-9):
    """differences between two JSON values: numbers within tol (relative above 1), strings that are file paths ignored"""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f'{path}/{k}: key only in {"expected" if k in a else "regenerated"}')
            else:
                num_diff(a[k], b[k], f'{path}/{k}', out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f'{path}: length {len(a)} vs {len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            num_diff(x, y, f'{path}[{i}]', out, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not ((math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol * max(1.0, abs(a))):
            out.append(f'{path}: {a} vs {b}')
    elif a != b and not (is_path(a) or is_path(b)):
        out.append(f'{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}')
    return out


def same_json(expected, new, name):
    if not os.path.exists(new):
        return check(name, False, 'not regenerated')
    d = num_diff(json.load(open(expected, encoding='utf-8')), json.load(open(new, encoding='utf-8')))
    check(name, not d, 'identical' if not d else f'{len(d)} differences, e.g. {d[:3]}')


def same_text(expected, new, name):
    """line by line; lines that name a file location (they differ between computers) are left out on both sides"""
    if not os.path.exists(new):
        return check(name, False, 'not regenerated')
    keep = lambda p: [l.rstrip() for l in open(p, encoding='utf-8')
                      if not PATH_RE.search(l) and not l.strip().lower().startswith(('history', 'usage'))]
    a, b = keep(expected), keep(new)
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y] + ([('lines', len(a), len(b))] if len(a) != len(b) else [])
    check(name, not bad, f'{len(a)} lines identical' if not bad else f'{len(bad)} lines differ, first {bad[:2]}')


# ---------------------------------------------------------------- 1. manifest
log(f'MAD-DINO reproduction | python {sys.version.split()[0]} | {time.strftime("%Y-%m-%d %H:%M")}')
try:
    import numpy, scipy, matplotlib
    log(f'numpy {numpy.__version__} | scipy {scipy.__version__} | matplotlib {matplotlib.__version__}')
except ImportError as e:
    sys.exit(f'missing package: {e}. Install with: pip install -r requirements.txt')
log('\n== 1. stored results against MANIFEST.sha256')
bad, n = [], 0
for line in open(os.path.join(ROOT, 'MANIFEST.sha256'), encoding='utf-8'):
    h, rel = line.rstrip('\n').split('  ', 1)
    p = os.path.join(ROOT, rel)
    n += 1
    if not os.path.isfile(p) or sha256(p) != h:
        bad.append(rel)
check(f'{n} files match MANIFEST.sha256', not bad, '' if not bad else f'{len(bad)} missing or changed, e.g. {bad[:3]}')
if '--verify-only' in sys.argv or bad:
    open(os.path.join(ROOT, 'REPRODUCTION_REPORT.txt'), 'w', encoding='utf-8').write('\n'.join(REPORT) + '\n')
    sys.exit(0 if all(OK) else 1)

# fresh outputs only: everything below is written by this run
for p in (os.path.join(B, 'recomputed'), os.path.join(ROOT, 'paper', 'tables'), os.path.join(ROOT, 'paper', 'figures'), OUT):
    shutil.rmtree(p, ignore_errors=True)
for f in ('numbers.json', 'ecdf_stats.json', 'CROSSCHECK.txt'):
    if os.path.exists(os.path.join(B, f)):
        os.remove(os.path.join(B, f))
os.makedirs(os.path.join(ROOT, 'paper', 'figures'), exist_ok=True)

# ---------------------------------------------------------------- 2. recorded analyses
log('\n== 2. the 15 recorded analyses (each compared with the output recorded when it was first run)')
ok, out = run('rerun_recorded', os.path.join(B, 'rerun_recorded.py'))
for l in out.splitlines():
    if l.startswith('[IDENTICAL]') or l.startswith('[DIFFERENT]') or l.startswith('[FAILED]'):
        log('   ' + l.replace(ROOT, '.'))
check('15 / 15 recorded analyses reproduced exactly', '15 / 15 recorded analyses reproduced exactly' in out)

# ---------------------------------------------------------------- 3. ablation statistics, numbers and LaTeX tables
log('\n== 3. ablation statistics, paper numbers, cross-checks')
run('ablation_extra_stats', os.path.join(B, 'ablation_extra_stats.py'))
ok, out = run('make_tables', os.path.join(B, 'make_tables.py'))
xc = [l for l in out.splitlines() if 'cross-checks passed' in l]
check('make_tables cross-checks', bool(xc) and xc[-1].split('/')[0].strip() == xc[-1].split('/')[1].split()[0], xc[-1] if xc else 'no summary line')

# ---------------------------------------------------------------- 4. W9 analyses
log('\n== 4. W9: BrEaST and BUS-UCLM, baselines, controls, sensitivity analyses, lung CT')
W9R = os.path.join(AN, 'w9_rules')
run('w9_analysis', os.path.join(W9R, 'w9_analysis.py'), KO, os.path.join(OUT, 'w9a'))
run('w9_sensitivity', os.path.join(W9R, 'w9_sensitivity.py'), KO, os.path.join(OUT, 'w9s'))
run('ct_analysis', os.path.join(W9R, 'ct_analysis.py'), KO,
    os.path.join(AN, 'covid19_2_composition_2026-11-02', 'covid19_2_composition.csv'), os.path.join(OUT, 'ct_results'))
REC9, RECCT = os.path.join(AN, 'w9_2026-12-20'), os.path.join(AN, 'w9_ct_2026-12-20')
same_json(os.path.join(REC9, 'w9_analysis.json'), os.path.join(OUT, 'w9a', 'w9_analysis.json'), 'W9 analysis = recorded')
same_text(os.path.join(REC9, 'w9_analysis.txt'), os.path.join(OUT, 'w9a', 'w9_analysis.txt'), 'W9 report = recorded')
same_json(os.path.join(REC9, 'w9_sensitivity.json'), os.path.join(OUT, 'w9s', 'w9_sensitivity.json'), 'W9 sensitivity = recorded')
same_text(os.path.join(REC9, 'w9_sensitivity.txt'), os.path.join(OUT, 'w9s', 'w9_sensitivity.txt'), 'W9 sensitivity report = recorded')
same_json(os.path.join(RECCT, 'ct_results.json'), os.path.join(OUT, 'ct_results.json'), 'lung CT = recorded')
same_text(os.path.join(RECCT, 'ct_results.txt'), os.path.join(OUT, 'ct_results.txt'), 'lung CT report = recorded')
# the tables read the W9 results from recomputed/ (the regenerated files; identical to the recorded ones when the checks pass)
for src, dst in ((os.path.join(OUT, 'w9a', 'w9_analysis.json'), 'w9src_w9_analysis.json'),
                 (os.path.join(OUT, 'w9s', 'w9_sensitivity.json'), 'w9src_w9_sensitivity.json'),
                 (os.path.join(OUT, 'w9s', 'w9_sensitivity.txt'), 'w9src_w9_sensitivity.txt'),
                 (os.path.join(OUT, 'ct_results.json'), 'w9src_ct_results.json')):
    if os.path.exists(src):
        shutil.copyfile(src, os.path.join(B, 'recomputed', dst))

# ---------------------------------------------------------------- 5. revision values, figures, tables
log('\n== 5. revision values, figures and tables')
run('export_r1_values', os.path.join(B, 'export_r1_values.py'))
run('make_fig_overview_r2', os.path.join(B, 'make_fig_overview_r2.py'))
run('make_figures_r2', os.path.join(B, 'make_figures_r2.py'))
run('make_paper_tables', os.path.join(B, 'make_paper_tables.py'))

# ---------------------------------------------------------------- 6. comparison with the paper's recorded outputs
log('\n== 6. regenerated files against paper/expected/')
for f in sorted(os.listdir(os.path.join(EXP, 'recomputed'))):
    e, g = os.path.join(EXP, 'recomputed', f), os.path.join(B, 'recomputed', f)
    (same_json if f.endswith('.json') else same_text)(e, g, f'recomputed/{f}')
for f in ('numbers.json', 'ecdf_stats.json'):
    same_json(os.path.join(EXP, f), os.path.join(B, f), f)
same_text(os.path.join(EXP, 'CROSSCHECK.txt'), os.path.join(B, 'CROSSCHECK.txt'), 'CROSSCHECK.txt')
for f in sorted(os.listdir(os.path.join(EXP, 'tables'))):
    same_text(os.path.join(EXP, 'tables', f), os.path.join(ROOT, 'paper', 'tables', f), f'tables/{f}')
# the tables of the submitted manuscript and supplement, cell by cell
exp_t = json.load(open(os.path.join(EXP, 'manuscript_tables.json'), encoding='utf-8'))['tables']
got_p = os.path.join(ROOT, 'paper', 'tables', 'tables_r2.json')
got_t = json.load(open(got_p, encoding='utf-8')) if os.path.exists(got_p) else []
cells = diff = 0
for e in exp_t:
    g = next((t for t in got_t if t['label'] == e['label']), None)
    ce = [e['caption'], e['note']] + e['header'] + [c for r in e['rows'] for c in r]
    cg = ([g['caption'], g['note']] + g['header'] + [c for r in g['rows'] for c in r]) if g else []
    same = g is not None and len(ce) == len(cg) and [len(r) for r in e['rows']] == [len(r) for r in g['rows']]
    d = sum(x != y for x, y in zip(ce, cg)) if same else len(ce)
    cells += len(ce)
    diff += d
    check(f'{e["label"][:-1]} = manuscript', d == 0, f'{len(ce)} cells identical' if d == 0 else f'{d} of {len(ce)} cells differ')
log(f'   tables: {cells - diff} / {cells} cells identical to the submitted manuscript and supplement')

log(f'\n{sum(OK)} / {len(OK)} checks passed' + ('' if all(OK) else ' -- see the FAIL lines above and out/logs/'))
log('figures: paper/figures/ (Fig. 2 = fig_overview_r2; supplementary figures *_r2); tables: paper/tables/tables_r2.md')
open(os.path.join(ROOT, 'REPRODUCTION_REPORT.txt'), 'w', encoding='utf-8').write('\n'.join(REPORT) + '\n')
sys.exit(0 if all(OK) else 1)
