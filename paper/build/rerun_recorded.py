"""Paper verification step 1 (record 2026-12-02 c): re-run every recorded analysis UNCHANGED from the recorded per-image
files into Paper/build/recomputed/, and compare its output with the recorded output (numbers to 1e-9; text line by line,
ignoring lines that only name input paths). Adds one recomputation that had no stand-alone output file: the post hoc
held-out comparison MAD-DINO - MADGNet (97.5 %, W-E engine, default_rng(20261108)), recorded as numbers in the plan
(record of 2026-11-12) and in the thesis.

usage: python -I rerun_recorded.py            (from anywhere; paths are fixed below)
Writes recomputed/*.json|txt and recomputed/RERUN_REPORT.txt. Executes only the project's own analysis scripts."""
import json, math, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'recomputed')
TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
KO = f'{TH}/kaggle_outputs'
AN = f'{TH}/analysis'
REF = f'{KO}/w_e_2026-11-10/raw/results_history'
PY = sys.executable
os.makedirs(OUT, exist_ok=True)
REPORT = []


def log(s):
    print(s)
    REPORT.append(s)


def run(cmd, name):
    r = subprocess.run([PY, '-I'] + cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    open(os.path.join(OUT, f'{name}.stdout.txt'), 'w', encoding='utf-8').write(r.stdout + '\n--- stderr ---\n' + r.stderr)
    return r.returncode, r.stdout


def num_diff(a, b, path='', out=None, tol=1e-9):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f'{path}/{k}: key only in {"recorded" if k in a else "recomputed"}')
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
    elif a != b and not (isinstance(a, str) and isinstance(b, str) and (':\\' in a or ':/' in a)):
        out.append(f'{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}')
    return out


def compare_json(rec, new, name):
    d = num_diff(json.load(open(rec, encoding='utf-8')), json.load(open(new, encoding='utf-8')))
    log(f'[{"IDENTICAL" if not d else "DIFFERENT"}] {name}: {rec} vs recomputed' + ('' if not d else f' | {len(d)} differences, e.g. {d[:3]}'))
    return not d


def compare_txt(rec, new, name, skip=('history', 'package', 'overlap file', 'engine:', 'usage')):
    a = [l.rstrip() for l in open(rec, encoding='utf-8') if not any(l.strip().lower().startswith(s) for s in skip)]
    b = [l.rstrip() for l in open(new, encoding='utf-8') if not any(l.strip().lower().startswith(s) for s in skip)]
    bad = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y] + ([('len', len(a), len(b))] if len(a) != len(b) else [])
    log(f'[{"IDENTICAL" if not bad else "DIFFERENT"}] {name}: text {rec}' + ('' if not bad else f' | {len(bad)} lines differ, first {bad[:2]}'))
    return not bad


ok = []
# 1. seen / development-unseen / dermoscopy / fundus descriptive rows of the thesis (MAD-DINO - MADGNet, 95 %)
rc, _ = run([f'{TH}/thesis_build/seen_unseen_stats.py', REF, f'{OUT}/seen_unseen_stats.json'], 'seen_unseen_stats')
ok.append(rc == 0 and compare_json(f'{TH}/thesis_build/evidence/seen_unseen_stats_2026-11-25.json', f'{OUT}/seen_unseen_stats.json', 'seen/unseen statistics'))
# 2. W-E rules (P1, P2, R1-R4, table) with the unchanged engine
rc, _ = run([f'{TH}/v6_notebook_source/core_src/w3_compare.py', '--reference', REF, '--json', f'{OUT}/we_rules.json'], 'we_rules')
if rc == 0:
    lines = open(f'{OUT}/we_rules.stdout.txt', encoding='utf-8').read().split('\n--- stderr ---\n')[0]
    open(f'{OUT}/we_rules.txt', 'w', encoding='utf-8').write(lines)
    # the core engine prints a subset of the W-E report in its own layout (record of 2026-11-12: P1, P2, secondary, R3, table and
    # bootstrap units equal the W-E report line for line); every result line it prints must occur verbatim in the recorded report,
    # except the post hoc block, which is checked against the plan in step 9
    rec_lines = {l.rstrip() for l in open(f'{AN}/w_e_2026-11-10/we_rules.txt', encoding='utf-8')}
    new_lines = [l.rstrip() for l in open(f'{OUT}/we_rules.txt', encoding='utf-8')]
    if any(l.startswith('Post hoc') for l in new_lines):
        a = next(i for i, l in enumerate(new_lines) if l.startswith('Post hoc'))
        b = next(i for i in range(a + 1, len(new_lines)) if not new_lines[i].startswith('    '))
        new_lines = new_lines[:a] + new_lines[b:]
    body = [l for l in new_lines[7:] if l.strip()]
    missing = [l for l in body if l not in rec_lines]
    log(f'[{"IDENTICAL" if not missing else "DIFFERENT"}] W-E rules report: {len(body)} result lines of the core engine, '
        f'{len(body) - len(missing)} found verbatim in the recorded report' + (f' | missing e.g. {missing[:2]}' if missing else ''))
    ok.append(not missing)
else:
    log('[FAILED] W-E rules: see we_rules.stdout.txt'); ok.append(False)
# 3. dermoscopy rule (SK)
rc, _ = run([f'{AN}/w5_skin_rules/sk_rules.py', f'{KO}/sk3_2026-11-20/raw/results_history',
             f'{KO}/sk1_2026-11-19/raw/overlap_check/ph2_overlap.json', '--json', f'{OUT}/sk_rules_result.json'], 'sk_rules')
ok.append(rc == 0 and compare_json(f'{AN}/w5_skin_2026-11-20/sk_rules_result.json', f'{OUT}/sk_rules_result.json', 'dermoscopy rule SK'))
# 4. fundus rule (FD)
rc, _ = run([f'{AN}/w6_fundus_rules/fd_rules.py', f'{KO}/fd1_2026-11-21/raw/results_history',
             os.path.join(HERE, '..', '..', 'data', 'fundus'), '--json', f'{OUT}/fd_rules_result.json'], 'fd_rules')
ok.append(rc == 0 and compare_json(f'{AN}/w6_fundus_2026-11-21/fd_rules_result.json', f'{OUT}/fd_rules_result.json', 'fundus rule FD'))
# 5. W7 ablation
rc, _ = run([f'{AN}/w7_rules/w7_analysis.py', REF, f'{KO}/w_s4_2026-11-08/raw/results_history',
             f'{KO}/w7_shardA_2026-11-26/raw/results_history', f'{KO}/w7_shardB_2026-11-26/raw/results_history',
             f'{KO}/w7_shardC_2026-11-26/raw/results_history', f'{OUT}/w7_analysis'], 'w7_analysis')
ok.append(rc == 0 and compare_json(f'{AN}/w7_2026-11-26/w7_analysis.json', f'{OUT}/w7_analysis.json', 'W7 ablation'))
# 6. W4 design probes (development CIs)
rc, _ = run([f'{AN}/w4_stage_rules/ws5_dev_ci.py', f'{KO}/w_s5_2026-11-17/raw/results_history', '--json', f'{OUT}/ws5_dev_ci.json'], 'ws5_dev_ci')
ok.append(rc == 0 and compare_json(f'{AN}/w_s5_2026-11-17/ws5_dev_ci.json', f'{OUT}/ws5_dev_ci.json', 'W4 probes (dev CIs)'))
for cand in ('dino_lclora', 'dino_lora_hr'):
    rc, _ = run([f'{AN}/w4_stage_rules/rule_s_w4.py', f'{KO}/w_s5_2026-11-17/raw/results_history', '--candidate', cand, '--rerun', 'dino_lora_r',
                 '--json', f'{OUT}/rule_s_w4_{cand}.json'], f'rule_s_w4_{cand}')
    ok.append(rc == 0 and compare_json(f'{AN}/w_s5_2026-11-17/rule_s_w4_{cand}.json', f'{OUT}/rule_s_w4_{cand}.json', f'W4 rule S {cand}'))
# 6b. error modes and lesion-size strata of MAD-DINO and the two probes (D-W2 code), and their summary
for v in ('dino_lora', 'dino_lclora', 'dino_lora_hr'):
    rc, _ = run([f'{AN}/w4_stage_rules/dw2_w3minus_errors.py', f'{KO}/w_s5_2026-11-17/raw/results_history', '--variant', v,
                 '--json', f'{OUT}/ws5_errors_{v}.json'], f'ws5_errors_{v}')
    ok.append(rc == 0 and compare_json(f'{AN}/w_s5_2026-11-17/ws5_errors_{v}.json', f'{OUT}/ws5_errors_{v}.json', f'error modes / size strata {v}'))
rc, out = run([f'{AN}/w4_stage_rules/ws5_summary.py', f'{KO}/w_s5_2026-11-17/raw/results_history', OUT], 'ws5_summary')
if rc == 0:
    open(f'{OUT}/ws5_summary.txt', 'w', encoding='utf-8').write(out)
    ok.append(compare_txt(f'{AN}/w_s5_2026-11-17/ws5_summary.txt', f'{OUT}/ws5_summary.txt', 'W4 probe summary (strata, cost)'))
else:
    log('[FAILED] ws5_summary'); ok.append(False)
# 7. W8 Part A (2 x 2 isolation)
rc, _ = run([f'{AN}/w8_rules/w8_analysis.py', REF, f'{KO}/w8a_2026-11-28/raw', f'{OUT}/w8_analysis'], 'w8_analysis')
ok.append(rc == 0 and compare_json(f'{AN}/w8_2026-11-29/w8_analysis.json', f'{OUT}/w8_analysis.json', 'W8 Part A'))
# 8. W8 Part B (nnU-Net)
rc, _ = run([f'{AN}/w8b_rules/w8b_analysis.py', KO, f'{OUT}/w8b_analysis'], 'w8b_analysis')
ok.append(rc == 0 and compare_json(f'{AN}/w8b_2026-12-02/w8b_analysis.json', f'{OUT}/w8b_analysis.json', 'W8 Part B'))

# 9. held-out post hoc: MAD-DINO - MADGNet at 97.5 % with the W-E engine (no stand-alone recorded file; plan + thesis numbers)
sys.path.insert(0, f'{TH}/v6_notebook_source/core_src')
import numpy as np                                                         # noqa: E402
import w3_compare as WC                                                    # noqa: E402
data = WC.Data(REF)
boot = WC.Boot(data)                                                       # draws 10,000, default_rng(20261108) = W-E
comps = [WC.improves(WC.compare(data, boot, 'W3-', 'MADGNet', t), 97.5) for t in ('PolypGen', 'BUS-BRA')]
m = WC.macro(comps, 97.5)
held = {c['target']: dict(delta=c['delta'], ci=c['ci'], per_seed=c['per_seed']) for c in comps}
held['average'] = dict(delta=m['delta'], ci=m['ci'])
json.dump(held, open(f'{OUT}/heldout_maddino_vs_madgnet.json', 'w'), indent=1)
REC = {'PolypGen': (5.51, 4.25, 6.77), 'BUS-BRA': (11.05, 8.41, 13.03), 'average': (8.28, 6.81, 9.48)}
good = all(abs(round(held[k]['delta'], 2) - v[0]) < 1e-9 and abs(round(held[k]['ci'][0], 2) - v[1]) < 1e-9
           and abs(round(held[k]['ci'][1], 2) - v[2]) < 1e-9 for k, v in REC.items())
log(f'[{"IDENTICAL" if good else "DIFFERENT"}] held-out MAD-DINO - MADGNet (97.5 %, rng 20261108) vs plan/thesis to 2 decimals: '
    + ', '.join(f'{k} {held[k]["delta"]:+.2f} [{held[k]["ci"][0]:+.2f}, {held[k]["ci"][1]:+.2f}]' for k in REC))
ok.append(good)
log(f'\n{sum(ok)} / {len(ok)} recorded analyses reproduced exactly')
open(os.path.join(OUT, 'RERUN_REPORT.txt'), 'w', encoding='utf-8').write('\n'.join(REPORT) + '\n')
