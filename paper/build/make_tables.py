"""Paper verification step 2 + tables (record 2026-12-02 c).

1. Recomputes, DIRECTLY from the per-image CSV files, the per-run means of every arm on the colonoscopy / breast-ultrasound
   sets (MADGNet, nnU-Net, frozen DINOv2 without LoRA, MAD-DINO; 5 runs each), and cross-checks them against the re-run
   recorded analyses in recomputed/ (which rerun_recorded.py showed to be identical to the recorded outputs).
2. Takes every interval from those re-run recorded analyses; the only new statistic is the 7-set macro of MAD-DINO - MADGNet
   (descriptive; W-E engine, default_rng(20261125), as in W7 / W8), marked as new in the table note.
3. Writes Elsevier-compatible LaTeX tables (booktabs) to ../tables/ and all numbers to numbers.json; CROSSCHECK.txt lists
   every check.
usage: python -I make_tables.py   (after rerun_recorded.py)"""
import csv, glob, json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RC = os.path.join(HERE, 'recomputed')
TAB = os.path.join(HERE, '..', 'tables')
TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
KO = f'{TH}/kaggle_outputs'
REF = f'{KO}/w_e_2026-11-10/raw/results_history'
sys.path.insert(0, f'{TH}/v6_notebook_source/core_src')
import w3_compare as WC                                                    # noqa: E402

os.makedirs(TAB, exist_ok=True)
SEEDS = WC.SEEDS
CHECKS, NUM = [], {}


def check(name, ok, detail=''):
    CHECKS.append(f'[{"PASS" if ok else "FAIL"}] {name}' + (f' | {detail}' if detail else ''))


def J(name):
    return json.load(open(os.path.join(RC, name), encoding='utf-8'))


SU, W7, W8, W8B, SK, FD, HO = (J('seen_unseen_stats.json'), J('w7_analysis.json'), J('w8_analysis.json'), J('w8b_analysis.json'),
                               J('sk_rules_result.json'), J('fd_rules_result.json'), J('heldout_maddino_vs_madgnet.json'))
WS5 = J('ws5_dev_ci.json')
RS = {c: J(f'rule_s_w4_{c}.json') for c in ('dino_lclora', 'dino_lora_hr')}

# ------------------------------------------------------------------ data: recorded W-E files + the five nnU-Net sessions
WC.ARM_VARIANT['NNU'] = lambda s: 'nnunet'
data = WC.Data(REF)
ROOTS = {1: f'{KO}/w8b_s1_100ep/raw', **{k: f'{KO}/w8b_s{k}/raw' for k in (2, 3, 4, 5)}}
LOCK_OF = {'Kvasir': 'PolypGen', 'BUSI': 'BUS-BRA'}
for k, root in ROOTS.items():
    for run in glob.glob(f'{root}/w8b_results/*__nnunet__rep{k}__*'):
        src = os.path.basename(run).split('__')[0]
        data.train[(src, 'nnunet', SEEDS[k - 1])] = (run, f'session {k}')
        data.locked[LOCK_OF[src]][('nnunet', SEEDS[k - 1])] = dict(dir=os.path.join(run, 'locked', LOCK_OF[src]), origin=f'session {k}')

ARMS = [('MADGNet', 'MADGNet'), ('NNU', 'nnU-Net'), ('W1', 'Frozen DINOv2'), ('W3-', 'MAD-DINO')]
SEEN, DEV, HELD = ['Kvasir', 'BUSI'], ['CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'STU'], ['PolypGen', 'BUS-BRA']
SETS = SEEN + DEV + HELD
LABEL = {'Kvasir': 'Kvasir-SEG test', 'BUSI': 'BUSI test', 'CVC-300': 'CVC-300', 'CVC-ColonDB': 'CVC-ColonDB', 'ETIS': 'ETIS-Larib',
         'CVC-ClinicDB-dev': 'CVC-ClinicDB', 'STU': 'STU', 'PolypGen': 'PolypGen', 'BUS-BRA': 'BUS-BRA'}
SU_LABEL = {v: k for k, v in LABEL.items()}


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float('nan')
    except (TypeError, ValueError):
        return float('nan')


def run_metrics(rows):
    col = lambda k: np.array([f(r[k]) for r in rows.values()])
    d = col('DSC')
    return dict(DSC=100 * d.mean(), IoU=100 * np.nanmean(col('IoU')), Precision=100 * np.nanmean(col('Precision')),
                Recall=100 * np.nanmean(col('Recall')), HD95=float(np.nanmean(col('HD95'))), fail=int((d < 0.5).sum()),
                empty=int(sum(1 for r in rows.values() if r['Precision'] == '')), n=len(rows))


M = {}
for a, _ in ARMS:
    for t in SETS:
        per = [run_metrics(data.rows(a, s, t)) for s in SEEDS]
        M[(a, t)] = dict({k: float(np.mean([p[k] for p in per])) for k in ('DSC', 'IoU', 'Precision', 'Recall', 'HD95', 'fail', 'empty')},
                         sd=float(np.std([p['DSC'] for p in per], ddof=1)), per_run=[p['DSC'] for p in per], n=per[0]['n'])
NUM['colon_bus_means'] = {f'{a} / {t}': v for (a, t), v in M.items()}

# cross-checks of the direct means against the re-run recorded analyses
for row in SU['rows'][:7]:
    t = SU_LABEL[row['target']]
    for name, a in (('MADGNet', 'MADGNet'), ('Frozen DINOv2, no LoRA', 'W1'), ('MAD-DINO', 'W3-')):
        r = row['arms'][name]
        ok = all(abs(r[k] - M[(a, t)][k]) < 1e-9 for k in ('DSC', 'IoU', 'Precision', 'Recall', 'HD95')) and abs(r['DSC_sd'] - M[(a, t)]['sd']) < 1e-9
        check(f'direct means = seen/unseen statistics: {a} {t}', ok)
for t in SETS:
    for a in ('NNU', 'MADGNet', 'W3-'):
        for k in ('DSC', 'IoU', 'HD95'):
            ok = abs(W8B['means'][k][{'NNU': 'NNU', 'MADGNet': 'MADGNet', 'W3-': 'W3-'}[a]][t] - M[(a, t)][k]) < 1e-9
            if not ok:
                check(f'direct means = W8 Part B analysis: {a} {t} {k}', False)
check('direct DSC / IoU / HD95 means of nnU-Net, MADGNet, MAD-DINO on 9 sets = W8 Part B analysis (81 values)',
      not any('W8 Part B analysis' in c and c.startswith('[FAIL]') for c in CHECKS))
LD = json.load(open(f'{TH}/thesis_build/evidence/locked_descriptive_2026-11-23.json', encoding='utf-8'))['summary']
for a, nm in (('MADGNet', 'MADGNet'), ('W1', 'W1'), ('W3-', 'MAD-DINO')):
    for t in HELD:
        r = LD[f'{nm} / {t}']
        ok = (abs(100 * r['dsc'] - M[(a, t)]['DSC']) < 1e-9 and abs(100 * r['iou'] - M[(a, t)]['IoU']) < 1e-9
              and abs(100 * r['precision'] - M[(a, t)]['Precision']) < 1e-9 and abs(r['hd95'] - M[(a, t)]['HD95']) < 1e-9
              and abs(r['failures_mean'] - M[(a, t)]['fail']) < 1e-9)
        check(f'direct held-out metrics = recorded locked-set summary: {nm} {t}', ok)
for t in HELD:
    for a in ('MADGNet', 'W3-'):
        h = HO[t]
        check(f'held-out per-run deltas consistent with direct per-run means: {t}', all(
            abs(x - (M[('W3-', t)]['per_run'][i] - M[('MADGNet', t)]['per_run'][i])) < 1e-9 for i, x in enumerate(h['per_seed'])))
        break

# new descriptive statistic: 7-set macro of MAD-DINO - MADGNet (W-E engine, rng 20261125, same as W7 / W8)
boot = WC.Boot(data, draws=WC.DRAWS, seed=20261125)
comps = {t: WC.improves(WC.compare(data, boot, 'W3-', 'MADGNet', t), 95) for t in SEEN + DEV}
mac = WC.macro([comps[t] for t in ['Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'BUSI', 'STU']], 95)
NUM['new_macro7_maddino_minus_madgnet'] = dict(delta=mac['delta'], ci=mac['ci'], p=WC.p_two_sided(mac['draws']))
for t in SEEN + DEV:
    r = [x for x in SU['rows'] if x['target'] == LABEL[t]][0]['delta']
    check(f'per-set MAD-DINO - MADGNet with this bootstrap = seen/unseen statistics: {t}',
          abs(r['value'] - comps[t]['delta']) < 1e-9 and abs(r['ci'][0] - comps[t]['ci'][0]) < 1e-9 and abs(r['ci'][1] - comps[t]['ci'][1]) < 1e-9)


# ------------------------------------------------------------------ LaTeX helpers
def n2(x, d=2):
    s = f'{x:.{d}f}'
    return s.replace('-', '$-$') if s.startswith('-') else s


def sg(x, d=2):
    s = f'{x:+.{d}f}'
    return ('$-$' + s[1:]) if s[0] == '-' else ('$+$' + s[1:])


def ci(c, d=2):
    return f'[{sg(c[0], d)}, {sg(c[1], d)}]'


def lab(c):
    return 'higher' if c[0] > 0 else ('lower' if c[1] < 0 else 'n.s.')


def write(name, caption, label, colspec, header, rows, notes, wide=False, size='\\footnotesize'):
    env = 'table*' if wide else 'table'
    L = [f'% generated by Paper/build/make_tables.py from recorded per-image files; do not edit by hand',
         f'\\begin{{{env}}}[!t]', '\\centering', size, f'\\caption{{{caption}}}', f'\\label{{{label}}}',
         f'\\begin{{tabular}}{{{colspec}}}', '\\toprule', header + ' \\\\', '\\midrule']
    for r in rows:
        L.append(r if (r.strip() == '\\midrule' or r.rstrip().endswith('\\\\')) else r + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}']
    if notes:
        L += ['\\par\\smallskip', '\\begin{minipage}{\\linewidth}\\scriptsize ' + notes + '\\end{minipage}']
    L.append(f'\\end{{{env}}}')
    open(os.path.join(TAB, name), 'w', encoding='utf-8').write('\n'.join(L) + '\n')


GROUP = {'Kvasir': 'Seen (in-domain test)', 'CVC-300': 'Unseen, used during development', 'PolypGen': 'Unseen, held out (exposed once before)'}
N = {t: M[('MADGNet', t)]['n'] for t in SETS}

# ------------------------------------------------------------------ Table: DSC of the four models, colonoscopy and BUS
rows = []
for t in SETS:
    if t in GROUP:
        rows.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{{GROUP[t]}}}}} \\\\')
    vals = [M[(a, t)]['DSC'] for a, _ in ARMS]
    best = max(vals)
    cells = [(f'\\textbf{{{n2(M[(a, t)]["DSC"])}}}' if M[(a, t)]['DSC'] == best else n2(M[(a, t)]['DSC'])) + f' ({n2(M[(a, t)]["sd"])})'
             for a, _ in ARMS]
    rows.append(f'\\quad {LABEL[t]} ({N[t]:,})'.replace(',', '{,}') + ' & ' + ' & '.join(cells))
mac7 = {a: float(np.mean([M[(a, t)]['DSC'] for t in SEEN + DEV])) for a, _ in ARMS}
rows.append('\\midrule')
rows.append('Mean of the 7 seen and development sets & ' + ' & '.join(n2(mac7[a]) for a, _ in ARMS))
NUM['macro7_means'] = mac7
write('tab_main_dsc.tex',
      'Dataset DSC ($\\times 100$) on the colonoscopy (source Kvasir-SEG) and breast-ultrasound (source BUSI) evaluation sets: '
      'mean over images, then over five training runs (SD over runs). The highest mean per row is in bold.',
      'tab:main_dsc', 'lcccc',
      'Evaluation set (images) & MADGNet & nnU-Net$^{a}$ & Frozen DINOv2$^{b}$ & MAD-DINO',
      rows,
      '$^{a}$ nnU-Net v2 (2D, default \\texttt{nnUNetPlans}) trained for 100 epochs, 10\\% of its default schedule, because of the '
      '12-hour session limit of the T4 GPUs used (Section~\\ref{sec:baselines}). '
      '$^{b}$ The same encoder and decoder as MAD-DINO without LoRA. PolypGen and BUS-BRA had been scored once in an earlier stage of '
      'the project with MADGNet and a CNN variant; MADGNet, frozen DINOv2 and MAD-DINO values on them are those of the recorded '
      'evaluation, and the nnU-Net values are a comparison on these already-used sets, not an independent validation. '
      'Development sets informed design decisions and are descriptive.', wide=True)

# ------------------------------------------------------------------ Table: paired differences
def su_delta(t):
    return [x for x in SU['rows'] if x['target'] == LABEL[t]][0]['delta']


rows = []
for t in SETS:
    if t in GROUP:
        rows.append(f'\\multicolumn{{4}}{{l}}{{\\textit{{{GROUP[t]}}}}} \\\\')
    if t in HELD:
        h = HO[t]
        c1 = f'{sg(h["delta"])} {ci(h["ci"])}$^{{c}}$ ({sum(x > 0 for x in h["per_seed"])}/5)'
    else:
        d = su_delta(t)
        c1 = f'{sg(d["value"])} {ci(d["ci"])} ({d["seeds_positive"]}/5)'
    e = W8B['contrasts']['MAD-DINO - nnU-Net']['DSC']['per_target'][t]
    g = W8B['contrasts']['nnU-Net - MADGNet']['DSC']['per_target'][t]
    c2 = f'{sg(e["delta"])} {ci(e["ci"])} ({e["seeds_positive"]}/5)'
    c3 = f'{sg(g["delta"])} {ci(g["ci"])} ({g["seeds_positive"]}/5)'
    rows.append(f'\\quad {LABEL[t]} & {c1} & {c2} & {c3}')
rows.append('\\midrule')
m2, m3 = W8B['contrasts']['MAD-DINO - nnU-Net']['DSC']['macro_dev7'], W8B['contrasts']['nnU-Net - MADGNet']['DSC']['macro_dev7']
rows.append(f'Macro, 7 seen and development sets & {sg(mac["delta"])} {ci(mac["ci"])}$^{{d}}$ & {sg(m2["delta"])} {ci(m2["ci"])} & {sg(m3["delta"])} {ci(m3["ci"])}')
rows.append(f'Average of the 2 held-out sets & {sg(HO["average"]["delta"])} {ci(HO["average"]["ci"])}$^{{c}}$ & '
            f'{sg(np.mean([W8B["contrasts"]["MAD-DINO - nnU-Net"]["DSC"]["per_target"][t]["delta"] for t in HELD]))} & '
            f'{sg(np.mean([W8B["contrasts"]["nnU-Net - MADGNet"]["DSC"]["per_target"][t]["delta"] for t in HELD]))}')
write('tab_paired_diff.tex',
      'Paired DSC differences ($\\times 100$) with bootstrap confidence intervals and the number of runs (of five) with a positive '
      'difference. Intervals come from a two-level bootstrap over training runs and image units (10{,}000 draws).',
      'tab:paired', 'lccc',
      'Evaluation set & MAD-DINO $-$ MADGNet & MAD-DINO $-$ nnU-Net & nnU-Net $-$ MADGNet',
      rows,
      'Intervals are 95\\% unless marked. $^{c}$ 97.5\\% interval, as declared for the held-out family before computation '
      '(post hoc comparison of the final model; the pre-declared test concerned a variant with wavelet augmentation, see '
      'Section~\\ref{sec:stats}). $^{d}$ Computed for this paper with the same bootstrap code and generator seed as the other '
      'development-set macros (descriptive). The average of the two held-out sets for the nnU-Net contrasts is the mean of the two '
      'point estimates (no interval). Pairing with nnU-Net is by run order, because nnU-Net seeding was not controlled.', wide=True)

# ------------------------------------------------------------------ Table: held-out secondary metrics
rows = []
for t in HELD:
    nn = f'{N[t]:,}'.replace(',', '{,}')
    rows.append(f'\\multicolumn{{8}}{{l}}{{\\textit{{{LABEL[t]} ({nn} images)}}}} \\\\')
    for a, nm in ARMS:
        m = M[(a, t)]
        rows.append(f'\\quad {nm} & {n2(m["DSC"])} & {n2(m["IoU"])} & {n2(m["Precision"])} & {n2(m["Recall"])} & {n2(m["HD95"])} & '
                    f'{m["fail"]:.1f} & {m["empty"]:.1f}')
write('tab_heldout_secondary.tex',
      'Secondary metrics on the two held-out sets (mean over images, then over five runs; descriptive).',
      'tab:heldout_sec', 'lccccccc',
      'Model & DSC & IoU & Precision & Recall & HD95 (px) & Failures$^{e}$ & Empty$^{f}$',
      rows,
      'DSC, IoU, precision and recall $\\times 100$; HD95 in pixels on the $352\\times352$ evaluation grid. Precision and HD95 are '
      'averaged over images with a non-empty prediction. $^{e}$ Images with DSC $<0.5$, mean per run. $^{f}$ Images with an empty '
      'prediction, mean per run. These sets had been used once before; the values are a comparison, not an independent validation.',
      wide=True)
NUM['heldout_secondary'] = {f'{a} / {t}': M[(a, t)] for a, _ in ARMS for t in HELD}

# ------------------------------------------------------------------ Table: dermoscopy and fundus
FDK = {'REFUGE': 'REFUGE test, in-domain', 'REFUGEval': 'REFUGE external set', 'DrishtiGS': 'Drishti-GS1', 'RIMONEDL': 'RIM-ONE DL'}
FD_N = {'REFUGE': 80, 'REFUGEval': 396, 'DrishtiGS': 101, 'RIMONEDL': 485}


def fd_seed(arm, t, task):
    return [r['DSC'] for r in FD['descriptive'][f'{arm} / {t} / {task}']]


rows = ['\\multicolumn{6}{l}{\\textit{Dermoscopy: source ISIC 2018}} \\\\']
sk_sec = {s['target']: s for s in SK['secondary'] if s['metric'] == 'DSC'}
sk_iou = [s for s in SK['secondary'] if s['metric'] == 'IoU'][0]
for t, nm, rec, st in (('ISIC2018', 'ISIC 2018 test (in-domain, 261)', sk_sec['ISIC2018'], 'secondary (SK-S1), Holm'),
                       ('PH2', 'PH2 (200)', SK['p1'], 'primary (SK-P1)')):
    g = [r['DSC'] for r in SK['descriptive'][f'MADGNet / {t}']]
    w = [r['DSC'] for r in SK['descriptive'][f'W3- / {t}']]
    check(f'skin per-run means average to the rule means: {t}', abs(np.mean(g) - rec['ref_mean']) < 1e-9 and abs(np.mean(w) - rec['cand_mean']) < 1e-9)
    rows.append(f'\\quad {nm} & {n2(np.mean(g))} ({n2(np.std(g, ddof=1))}) & {n2(np.mean(w))} ({n2(np.std(w, ddof=1))}) & '
                f'{sg(rec["delta"])} {ci(rec["ci"])} & {rec["seeds_positive"] if "seeds_positive" in rec else sum(x > 0 for x in rec["per_seed"])}/5 & {st}')
rows.append('\\multicolumn{6}{l}{\\textit{Fundus: source REFUGE training set; per image (OD + OC)/2}} \\\\')
s3 = [s for s in FD['secondary'] if s['name'].startswith('FD-S3')][0]
for t in ('REFUGE', 'REFUGEval', 'DrishtiGS', 'RIMONEDL'):
    g = (np.array(fd_seed('MADGNet', t, 'OD')) + np.array(fd_seed('MADGNet', t, 'OC'))) / 2
    w = (np.array(fd_seed('W3-', t, 'OD')) + np.array(fd_seed('W3-', t, 'OC'))) / 2
    rec = s3 if t == 'REFUGE' else FD['p1']['per_target'][t]
    if t != 'REFUGE':
        check(f'fundus per-run means average to the rule means: {t}', abs(g.mean() - rec['ref']) < 1e-9 and abs(w.mean() - rec['cand']) < 1e-9)
    st = 'secondary (FD-S3), Holm' if t == 'REFUGE' else 'target of FD-P1'
    rows.append(f'\\quad {FDK[t]} ({FD_N[t]}) & {n2(g.mean())} ({n2(np.std(g, ddof=1))}) & {n2(w.mean())} ({n2(np.std(w, ddof=1))}) & '
                f'{sg(rec["delta"])} {ci(rec["ci"])} & {sum(x > 0 for x in rec["per_seed"])}/5 & {st}')
p1 = FD['p1']
rows.append(f'\\quad Average of the 3 external sets & {n2(p1["ref_mean"])} & {n2(p1["cand_mean"])} & {sg(p1["delta"])} {ci(p1["ci"])} & '
            f'{p1["seeds_positive"]}/5 & primary (FD-P1)')
write('tab_cross_modality.tex',
      'Dermoscopy and fundus: dataset DSC ($\\times 100$; mean over images, then over five runs; SD over runs) and paired '
      'difference MAD-DINO $-$ MADGNet with 95\\% bootstrap intervals, under rules fixed before the runs.',
      'tab:crossmod', 'lccccl',
      'Evaluation set (images) & MADGNet & MAD-DINO & Difference [95\\% CI] & Runs $>0$ & Status',
      rows,
      f'Secondary results not in the table: SK-S2, PH2 IoU {sg(sk_iou["delta"])} {ci(sk_iou["ci"])}; FD-S1, cup only '
      f'{sg([s for s in FD["secondary"] if s["name"].startswith("FD-S1")][0]["delta"])} '
      f'{ci([s for s in FD["secondary"] if s["name"].startswith("FD-S1")][0]["ci"])}; FD-S2, disc only '
      f'{sg([s for s in FD["secondary"] if s["name"].startswith("FD-S2")][0]["delta"])} '
      f'{ci([s for s in FD["secondary"] if s["name"].startswith("FD-S2")][0]["ci"])}; all Holm-adjusted $p<0.05$. '
      'PH2 had been evaluated with other models in earlier stages of the project. Four REFUGE external images were excluded by the '
      'pre-declared overlap rule. Optic disc and cup values per model are given in Table~\\ref{tab:fundus_tasks}.', wide=True)
rows = []
for t in ('REFUGE', 'REFUGEval', 'DrishtiGS', 'RIMONEDL'):
    v = {(a, k): np.mean(fd_seed(a, t, k)) for a in ('MADGNet', 'W3-') for k in ('OD', 'OC')}
    rows.append(f'{FDK[t]} & {n2(v[("MADGNet", "OD")])} & {n2(v[("W3-", "OD")])} & {n2(v[("MADGNet", "OC")])} & {n2(v[("W3-", "OC")])}')
    NUM.setdefault('fundus_tasks', {})[t] = {f'{a} {k}': v[(a, k)] for a, k in v}
write('tab_fundus_tasks.tex', 'Optic disc (OD) and optic cup (OC) DSC ($\\times 100$, mean of five runs) on the fundus sets.',
      'tab:fundus_tasks', 'lcccc', 'Evaluation set & MADGNet OD & MAD-DINO OD & MADGNet OC & MAD-DINO OC', rows, '')

# ------------------------------------------------------------------ Table: ablation (W7 + W8 Part A), 7 development sets
T7 = W7['targets']
abl = [('LIN', 'Frozen encoder + linear head', W8['means']['LIN'], W8['contrasts']['linear arm - MAD-DINO']['macro'], W8['cost']['LIN']),
       ('LLIN', 'LoRA $r{=}8$ ($q,v$) + linear head', W8['means']['LLIN'], W8['contrasts']['LoRA linear arm - MAD-DINO']['macro'], W8['cost']['LLIN']),
       ('W1', 'Frozen encoder + MAD-DINO decoder', W7['means']['W1'], W7['comparisons']['W1']['macro'], W7['cost']['W1']),
       ('R4', 'LoRA $r{=}4$ ($q,v$)', W7['means']['R4'], W7['comparisons']['R4']['macro'], W7['cost']['R4']),
       ('W3-', '\\textbf{MAD-DINO}: LoRA $r{=}8$ ($q,v$)', W7['means']['W3-'], None, W7['cost']['W3-']),
       ('R16', 'LoRA $r{=}16$ ($q,v$)', W7['means']['R16'], W7['comparisons']['R16']['macro'], W7['cost']['R16']),
       ('QKV', 'LoRA $r{=}8$ ($q,k,v$)', W7['means']['QKV'], W7['comparisons']['QKV']['macro'], W7['cost']['QKV']),
       ('FT', 'Full fine-tuning of the encoder', W7['means']['FT'], W7['comparisons']['FT']['macro'], W7['cost']['FT'])]
check('W1 means of W7 and W8 Part A identical', all(abs(W7['means']['W1'][t] - W8['means']['W1'][t]) < 1e-9 for t in T7))
check('MAD-DINO means of W7 = direct means', all(abs(W7['means']['W3-'][t] - M[('W3-', t)]['DSC']) < 1e-9 for t in T7))
rows = []
AX = json.load(open(os.path.join(HERE, 'recomputed', 'ablation_extra.json'), encoding='utf-8'))   # ablation_extra_stats.py
check('ablation_extra.json computed without problems', AX['_problems'] == [])
for key, nm, means, mc, cost in abl:
    tr = np.mean([cost[s]['trainable_M'] for s in ('Kvasir', 'BUSI')])
    pk = np.mean([cost[s]['peak_GB'] for s in ('Kvasir', 'BUSI')])
    mm = np.mean([means[t] for t in T7])
    d = '\\multicolumn{2}{c}{reference}' if mc is None else f'{sg(mc["delta"])} {ci(mc["ci"])} & {lab(mc["ci"])}'
    trs = f'{tr:.2f} M' if tr >= 0.01 else f'{int(round(tr * 1e6))}'
    ax = AX[key]
    check(f'ablation {key}: per-run seven-set means average to the recorded mean', abs(ax['mean7'] - mm) < 1e-6)
    hl = '--' if key == 'W3-' else f'{ax["sets_higher"]} / {ax["sets_lower"]}'
    rows.append(f'{nm} & {trs} & {pk:.2f} & {n2(mm)} & {ax["run_sd"]:.2f} & {d} & {hl}')
    NUM.setdefault('ablation', {})[key] = dict(trainable_M=tr, peak_GB=pk, macro_mean=mm, delta=None if mc is None else mc['delta'],
                                               ci=None if mc is None else mc['ci'], run_sd=ax['run_sd'],
                                               sets_higher=ax['sets_higher'], sets_lower=ax['sets_lower'])
write('tab_ablation.tex',
      'Ablation of the adaptation and the decoder on the seven seen and development sets (Kvasir-SEG and BUSI test splits, CVC-300, '
      'CVC-ColonDB, ETIS-Larib, CVC-ClinicDB, STU): mean DSC ($\\times 100$) over the seven sets and difference from MAD-DINO with '
      '95\\% bootstrap intervals. Five runs per configuration and source.',
      'tab:ablation', 'lccccccc',
      'Configuration & Trainable params & Peak train. memory (GB) & Mean DSC & Run SD & Difference [95\\% CI] & Reading & Sets higher / lower',
      rows,
      'Descriptive: these sets guided earlier design decisions, and no held-out set was evaluated for the variants. Trainable '
      'parameters and peak training memory are means over the Kvasir-SEG and BUSI runs. The frozen linear-head configuration reached '
      'its best validation score in the last epoch of every run, so it is likely under-trained and its differences are upper '
      'bounds of the true gap. n.s.: the interval includes zero. Full fine-tuning used one tenth of the decoder learning rate for the encoder. '
      'Run SD: standard deviation over the five runs of the seven-set mean. Sets higher / lower: number of the seven sets whose 95\\% '
      'interval for the difference from MAD-DINO lies above / below zero (run SD and set counts computed for this paper, descriptive).',
      wide=True)
rows = []
for name, nm in (('adaptation | linear decoder', 'LoRA effect, linear head (LoRA+linear $-$ frozen+linear)'),
                 ('adaptation | MAD-DINO decoder', 'LoRA effect, MAD-DINO decoder (MAD-DINO $-$ frozen+decoder)'),
                 ('decoder | frozen encoder', 'Decoder effect, frozen encoder (frozen+decoder $-$ frozen+linear)'),
                 ('decoder | LoRA', 'Decoder effect with LoRA (MAD-DINO $-$ LoRA+linear)'),
                 ('interaction: (adaptation | MAD-DINO decoder) - (adaptation | linear decoder)', 'Interaction (difference of the two LoRA effects)')):
    c = W8['contrasts'][name]['macro']
    rows.append(f'{nm} & {sg(c["delta"])} {ci(c["ci"])} & {lab(c["ci"])}')
    NUM.setdefault('factorial', {})[name] = c
write('tab_factorial.tex',
      'Two-by-two decomposition of encoder adaptation (frozen or LoRA) and decoder (linear head or MAD-DINO decoder): differences of '
      'the mean DSC over the seven seen and development sets ($\\times 100$, 95\\% bootstrap intervals).',
      'tab:factorial', 'lcc', 'Contrast & Difference [95\\% CI] & Reading', rows,
      'Effects that involve the frozen linear head are likely overstated, because that configuration was under-trained (Table~\\ref{tab:ablation}).')

# per-set ablation (supplementary)
rows = []
for t in T7:
    vals = [W8['contrasts']['linear arm - MAD-DINO']['per_target'][t], W8['contrasts']['LoRA linear arm - MAD-DINO']['per_target'][t]] + \
           [W7['comparisons'][k]['per_target'][t] for k in ('W1', 'R4', 'R16', 'QKV', 'FT')]
    cells = [(f'\\textbf{{{sg(v["delta"])}}}' if (v['ci'][0] > 0 or v['ci'][1] < 0) else sg(v['delta'])) for v in vals]
    rows.append(f'{LABEL[t]} & {n2(W7["means"]["W3-"][t])} & ' + ' & '.join(cells))
write('tab_ablation_perset.tex',
      'Ablation per evaluation set: difference from MAD-DINO (DSC $\\times 100$; bold where the 95\\% interval excludes zero).',
      'tab:ablation_perset', 'lcccccccc',
      'Set & MAD-DINO & Frozen+lin. & LoRA+lin. & Frozen+dec. & $r{=}4$ & $r{=}16$ & $q,k,v$ & Full FT', rows, '', wide=True)

# ------------------------------------------------------------------ Table: design probes (W4)
PNAME = {'LC - W3-': 'Local-context LoRA', 'NG - W3-': 'Native token grid'}
rows = []
for t in ('CVC-ColonDB', 'ETIS', 'STU', 'CVC-ClinicDB-dev', 'CVC-300', 'Kvasir', 'BUSI'):
    rows.append(f'{LABEL[t]} & ' + ' & '.join(f'{sg(WS5[t][k]["point"])} {ci(WS5[t][k]["ci"])}' for k in PNAME))
rows.append('\\midrule')
rows.append('Pre-declared rule: mean of CVC-ColonDB, ETIS, STU & ' + ' & '.join(f'{sg(RS[c]["rule_s"]["M"])} (rule: $\\geq +1.00$)' for c in ('dino_lclora', 'dino_lora_hr')))
write('tab_probes.tex',
      'Design probes against MAD-DINO on the seen and development sets: DSC difference ($\\times 100$) with 95\\% bootstrap intervals.',
      'tab:probes', 'lcc', 'Set & Local-context LoRA $-$ MAD-DINO & Native grid $-$ MAD-DINO', rows,
      'The pre-declared rule required a mean gain of at least 1.0 point over the three development sets; neither probe met it.')

# ------------------------------------------------------------------ Table: cost
def eff(prefix):
    d = glob.glob(f'{KO}/sk3_2026-11-20/raw/results_history/{prefix}__seed42__*')[0]
    e = json.load(open(f'{d}/tables/efficiency.json'))
    t = json.load(open(f'{d}/timing.json'))
    pk = max(f(r['peak_mem_GB']) for r in csv.DictReader(open(f'{d}/epoch_metrics.csv')))
    return dict(params=e['params_M'], trainable=e['trainable_M'], gflops=e['GFLOPs_inference'], lat=e['latency_ms_median'],
                infer_mb=e['peak_infer_mem_MB'], train_gb=pk, epoch_s=t['mean_epoch_time_s'])


E = {'MADGNet': eff('ISIC2018__madgnet'), 'W3-': eff('ISIC2018__dino_lora')}
CR, CN = W8B['cost_reference'], W8B['cost']
NUM['cost'] = dict(isic_seed42=E, kvasir_busi_train=CR, nnunet=CN)
rows = [f'Total parameters (M) & {E["MADGNet"]["params"]:.2f} & {CN["Kvasir"]["params_M"]:.2f}$^{{g}}$ & {E["W3-"]["params"]:.2f}',
        f'Trainable parameters (M) & {E["MADGNet"]["trainable"]:.2f} & {CN["Kvasir"]["params_M"]:.2f}$^{{g}}$ & {E["W3-"]["trainable"]:.2f}',
        f'GFLOPs per $352\\times352$ image & {E["MADGNet"]["gflops"]:.1f} & n/m & {E["W3-"]["gflops"]:.1f}',
        f'Median latency, batch 1 (ms) & {E["MADGNet"]["lat"]:.1f} & n/m & {E["W3-"]["lat"]:.1f}',
        f'Peak inference memory (MB) & {E["MADGNet"]["infer_mb"]:.0f} & n/m & {E["W3-"]["infer_mb"]:.0f}',
        f'Peak training memory, ISIC 2018 (GB) & {E["MADGNet"]["train_gb"]:.2f} & n/m & {E["W3-"]["train_gb"]:.2f}',
        f'Training time per run, Kvasir-SEG (h) & {CR["MADGNet"]["Kvasir"]["train_min"] / 60:.2f} & {CN["Kvasir"]["train_hours_mean"]:.2f} & {CR["W3-"]["Kvasir"]["train_min"] / 60:.2f}',
        f'Training time per run, BUSI (h) & {CR["MADGNet"]["BUSI"]["train_min"] / 60:.2f} & {CN["BUSI"]["train_hours_mean"]:.2f} & {CR["W3-"]["BUSI"]["train_min"] / 60:.2f}',
        f'Epochs run, Kvasir-SEG / BUSI (mean) & {CR["MADGNet"]["Kvasir"]["epochs"]:.1f} / {CR["MADGNet"]["BUSI"]["epochs"]:.1f} & 100 / 100 & '
        f'{CR["W3-"]["Kvasir"]["epochs"]:.1f} / {CR["W3-"]["BUSI"]["epochs"]:.1f}']
write('tab_cost.tex', 'Computational cost on one NVIDIA T4 GPU (mixed precision).', 'tab:cost', 'lccc',
      'Measure & MADGNet & nnU-Net & MAD-DINO', rows,
      'Parameters, GFLOPs, latency (20 warm-up and 100 timed runs) and memory were measured by the pipeline on the ISIC 2018 runs with '
      'seed 42; training times are means over the five runs per source (wall time of the training loop; nnU-Net: its training '
      'command, 250 iterations of batch 8 or 10 per epoch). $^{g}$ Computed from the nnU-Net plans for the PlainConvUNet layout, '
      'not read from a model object. n/m: not measured under the same protocol. nnU-Net epochs are not comparable with the '
      'pipeline epochs (one pass over the training split).')

json.dump(NUM, open(os.path.join(HERE, 'numbers.json'), 'w', encoding='utf-8'), indent=1, default=float)
nf = sum(c.startswith('[FAIL]') for c in CHECKS)
CHECKS.append(f'\n{len(CHECKS) - nf} / {len(CHECKS)} cross-checks passed')
open(os.path.join(HERE, 'CROSSCHECK.txt'), 'w', encoding='utf-8').write('\n'.join(CHECKS) + '\n')
print('\n'.join(c for c in CHECKS if c.startswith('[FAIL]') or c.startswith('\n')))
print('tables:', sorted(os.listdir(TAB)))
