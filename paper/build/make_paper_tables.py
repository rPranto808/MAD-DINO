"""Tables 1-8 and S2-S9 of the MAD-DINO manuscript (revision R2), as text. The table code is that of the script that built
the manuscript's Word tables (Paper/build/build_docx_r2.py, sections 'R1 sources' and 'supplementary tables', unchanged);
only the Word output is replaced by a text writer. Reads the outputs of the analysis chain in recomputed/ and numbers.json
(see reproduce.py). Writes ../tables/tables_r2.json and ../tables/tables_r2.md.
usage: python -I make_paper_tables.py"""
import json, os, re, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RC, FIG = os.path.join(HERE, 'recomputed'), os.path.join(HERE, '..', 'figures')
J = lambda n: json.load(open(os.path.join(RC, n), encoding='utf-8'))
SU, W7, W8, W8B, SK, FD, HO, WS5 = (J('seen_unseen_stats.json'), J('w7_analysis.json'), J('w8_analysis.json'), J('w8b_analysis.json'),
                                    J('sk_rules_result.json'), J('fd_rules_result.json'), J('heldout_maddino_vs_madgnet.json'), J('ws5_dev_ci.json'))
RS = {c: J(f'rule_s_w4_{c}.json') for c in ('dino_lclora', 'dino_lora_hr')}
NUM = json.load(open(os.path.join(HERE, 'numbers.json'), encoding='utf-8'))
M = NUM['colon_bus_means']
MINUS = '−'


def sg(x, d=2):
    return f'{x:+.{d}f}'.replace('-', MINUS)


def n2(x, d=2):
    return f'{x:.{d}f}'.replace('-', MINUS)


def ci(c):
    return f'[{sg(c[0])}, {sg(c[1])}]'


def lab(c):
    return 'higher' if c[0] > 0 else ('lower' if c[1] < 0 else 'n.s.')



# ------------------------------------------------------------------ text output (replaces the Word document setup)
TEXT_W = 21.0 - 4.4
RUN_RE = re.compile(r'(\*[^*]+\*|\[CONFIRM:[^\]]*\])')
TABLES_OUT = []


def plain(text):
    """the text Word shows for a marked-up string: *italic* and **bold** markers removed (as add_runs / table render them)"""
    return ''.join(p[1:-1] if (p.startswith('*') and p.endswith('*') and len(p) > 1) else p for p in RUN_RE.split(text) if p)


def table(label, title, header, rows, notes='', widths=None, size=8.5, left=(0,)):
    out = []
    for row in rows:
        if isinstance(row, tuple) and row[0] == 'group':
            out.append([plain('*' + row[1] + '*')])
        else:
            out.append([plain(v.strip('*') if (v.startswith('**') and v.endswith('**')) else v) for v in row])
    TABLES_OUT.append(dict(label=label, caption=plain(label + ' ' + title), header=[plain(h) for h in header], rows=out,
                           note=plain(notes) if notes else ''))


def figure(*a, **k):
    pass


# ------------------------------------------------------------------ R1 sources (record 2026-12-20 i)
R1 = J('r1_values.json')
W9 = J('w9src_w9_analysis.json')
SENS = J('w9src_w9_sensitivity.json')
CTJ = J('w9src_ct_results.json')
RM = R1['means']
COST = W9['cost']

SETS = ['Kvasir', 'BUSI', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'STU', 'PolypGen', 'BUS-BRA']
LBL = {'Kvasir': 'Kvasir-SEG test', 'BUSI': 'BUSI test', 'CVC-300': 'CVC-300', 'CVC-ColonDB': 'CVC-ColonDB', 'ETIS': 'ETIS-Larib',
       'CVC-ClinicDB-dev': 'CVC-ClinicDB', 'STU': 'STU', 'PolypGen': 'PolypGen', 'BUS-BRA': 'BUS-BRA', 'BrEaST': 'BrEaST',
       'BUS-UCLM': 'BUS-UCLM'}
GROUP = {'Kvasir': 'Seen test sets', 'CVC-300': 'Unseen test sets'}
OLD = {'MADGNet': 'MADGNet', 'NNU': 'NNU', 'W1': 'W1', 'MAD-DINO': 'W3-'}          # keys of numbers.json colon_bus_means
NAME = {'MADGNet': 'MADGNet', 'SL': 'MADGNet, region loss', 'RC': 'MADGNet + RandConv', 'SAM': 'SAM-LoRA', 'NNU': 'nnU-Net',
        'W1': 'Frozen DINOv2', 'MD': 'DINOv2-LoRA + MADGNet decoder', 'QKV': 'LoRA r = 8 (q, k, v)', 'FT': 'Full fine-tuning',
        'MAD-DINO': 'MAD-DINO'}
C = W8B['contrasts']


def su_delta(t):
    return [x for x in SU['rows'] if x['target'] == LBL[t]][0]['delta']


def mean_sd(a, t):
    """five-run mean and SD over runs, from numbers.json for the stored arms and from r1_values.json for the W9 arms"""
    if a in OLD and f'{OLD[a]} / {t}' in M:
        m = M[f'{OLD[a]} / {t}']
        if a in RM and t in RM[a]:
            assert abs(RM[a][t]['mean'] - m['DSC']) < 1e-9, (a, t)
        return m['DSC'], m['sd']
    return RM[a][t]['mean'], RM[a][t]['sd']


def cell(r, mark=''):
    s = f'{sg(r["delta"])} {ci(r["ci"])}{mark}'
    return f'**{s}**' if (r['ci'][0] > 0 or r['ci'][1] < 0) else s


def T1():
    sp = R1['ct']['split']
    rows = [['Colonoscopy', 'Kvasir-SEG (Jha et al., 2020)', 'training, seen test', '800 / 100 / 100', ''],
            ['', 'CVC-300 (Vázquez et al., 2017)', 'unseen test', '60', 'frames also in CVC-ColonDB'],
            ['', 'CVC-ColonDB (Tajbakhsh et al., 2016)', 'unseen test', '380', ''],
            ['', 'ETIS-Larib (Silva et al., 2014)', 'unseen test', '196', ''],
            ['', 'CVC-ClinicDB (Bernal et al., 2015)', 'unseen test', '612', '29 video sequences'],
            ['', 'PolypGen (Ali et al., 2023)', 'unseen test', '1,409', 'six centres'],
            ['Breast ultrasound', 'BUSI (Al-Dhabyani et al., 2020)', 'training, seen test', '326 / 160 / 161', '135 near-duplicate groups in the test part'],
            ['', 'STU (Zhuang et al., 2019)', 'unseen test', '42', ''],
            ['', 'BUS-BRA (Gómez-Flores et al., 2024)', 'unseen test', '1,874', '1,063 patients'],
            ['', 'BrEaST (Pawłowska et al., 2024)', 'unseen test', '252', '252 patients'],
            ['', 'BUS-UCLM (Vallez et al., 2025)', 'unseen test', '260', '35 patients'],
            ['Dermoscopy', 'ISIC 2018 (Codella et al., 2019; Tschandl et al., 2018)', 'training, seen test', '1,868 / 465 / 261', ''],
            ['', 'PH2 (Mendonça et al., 2013)', 'unseen test', '200', ''],
            ['Fundus', 'REFUGE training set (Orlando et al., 2020)', 'training, seen test', '256 / 64 / 80', ''],
            ['', 'REFUGE external set (Orlando et al., 2020)', 'unseen test', '396', 'different camera'],
            ['', 'Drishti-GS1 (Sivaswamy et al., 2014)', 'unseen test', '101', ''],
            ['', 'RIM-ONE DL (Batista et al., 2020)', 'unseen test', '485', 'distributed pre-cropped'],
            ['Lung CT', 'COVID-19 CT benchmark (Ma et al., 2021)', 'training, seen test', f'{sp["train"]} / {sp["val"]} / {sp["test"]}',
             'slices; 19 volumes, split by patient'],
            ['', 'MosMedData (Morozov et al., 2020)', 'unseen test', '728', 'slices; 50 studies']]
    table('Table 1.', 'Datasets. Training datasets are divided into training / validation / test images, and the test part is the '
          'seen test set. No image of an unseen test set was used in training.',
          ['Modality', 'Dataset', 'Use', 'Images', 'Remarks'], rows,
          'Bootstrap units are the patients, studies, video sequences or near-duplicate groups given under Remarks, and images '
          'otherwise. Exclusions, all fixed before any scoring: PolypGen, 128 of 1,537 frames (125 without a polyp, one without a '
          'mask, one mask empty after resizing, one mask that disagreed with its bounding box); BUS-BRA, one image; REFUGE '
          'external set, 4 of the 400 challenge validation images (near-duplicates); BrEaST, four normal cases without a lesion '
          'mask; BUS-UCLM, the 419 normal images and four images whose mask and image sizes differ.',
          widths=[2.2, 5.6, 2.6, 2.5, 3.7], left=(0, 1, 2, 4), size=8)


def T2():
    rows = [['Input', '352 × 352; one size per micro-batch from {256, 352, 448}', 'native resolution; patch from plans'],
            ['Augmentation', 'flips (p = 0.5 each), rotation in [−5°, 5°]', 'nnU-Net default'],
            ['Optimiser', 'Adam, lr 10⁻⁴ → 10⁻⁶ (cosine, per epoch), no weight decay', 'SGD, lr 10⁻², polynomial decay'],
            ['Batch', '8 × 2 accumulated (effective 16)', '8 (Kvasir-SEG), 10 (BUSI)'],
            ['Precision', 'mixed (fp16)', 'mixed'],
            ['Epochs', '50 (Kvasir-SEG), 100 (others); early stopping, patience max(10, 0.2E), not before 0.3E', '100 × 250 iterations'],
            ['Model selection', 'best validation DSC', 'final checkpoint'],
            ['Runs', 'seeds 42, 1234, 2024, 3407, 777', 'five repeats'],
            ['Evaluation', 'resize to 352 × 352, threshold 0.5', 'probabilities resized to 352 × 352, threshold 0.5']]
    table('Table 2.', 'Training and evaluation protocol. Pipeline models: MADGNet and its RandConv and region-loss variants, '
          'SAM-LoRA, MAD-DINO and its controls and ablations.', ['Setting', 'Pipeline models', 'nnU-Net v2'], rows,
          widths=[2.8, 8.0, 5.8], left=(0, 1, 2))


ARMS_U = ['MADGNet', 'SL', 'RC', 'SAM', 'W1', 'MD', 'QKV', 'FT', 'MAD-DINO']


def T3():
    best = {t: max(RM[a][t]['mean'] for a in ARMS_U) for t in ('BrEaST', 'BUS-UCLM')}
    rows = []
    for a in ARMS_U:
        cells = [NAME[a], f'{COST[a]["BUSI"]["trainable_M"]:.2f}']
        for t in ('BrEaST', 'BUS-UCLM'):
            m = RM[a][t]
            v = f'{n2(m["mean"])} ({n2(m["sd"])})'
            cells.append(f'**{v}**' if m['mean'] == best[t] else v)
            if a == 'MAD-DINO':
                cells.append('–')
            elif a == 'MADGNet':
                r = W9['U-P1']['per_set'][t]
                assert abs(r['ref_mean'] - m['mean']) < 1e-9
                cells.append(f'{sg(r["delta"])} {ci(r["ci"])}ᵃ ({r["seeds_positive"]}/5)')
            else:
                r = W9['U-S'][f'MAD-DINO - {a}'][t]
                assert abs(r['ref_mean'] - m['mean']) < 1e-9
                cells.append(f'{sg(r["delta"])} {ci(r["ci"])} ({r["seeds_positive"]}/5)')
        rows.append([f'**{c}**' for c in cells] if a == 'MAD-DINO' else cells)
    table('Table 3.', 'Results on the two breast-ultrasound datasets obtained after training (training dataset BUSI): DSC × 100, mean '
          'over images and then over five runs (SD over runs), and the paired difference MAD-DINO − model with its bootstrap '
          'interval and the number of runs favouring MAD-DINO. Highest mean in bold.',
          ['Model', 'Trainable params (M)', 'BrEaST (252)', 'MAD-DINO − model', 'BUS-UCLM (260)', 'MAD-DINO − model'], rows,
          'ᵃ Main comparison, specified in advance: 97.5% intervals (Holm over the two datasets); other rows 95% (secondary). '
          'MADGNet, frozen DINOv2 and MAD-DINO are the checkpoints trained before the datasets were obtained; the other models '
          'were trained afterwards on BUSI under the same protocol, without access to these datasets. Model − MADGNet: Supplementary Table S3.', widths=[4.0, 1.6, 2.0, 3.6, 2.0, 3.6], size=7.5)


ARMS4 = ['MADGNet', 'RC', 'SAM', 'NNU', 'W1', 'MAD-DINO']


def T4():
    rows = []
    for t in SETS:
        if t in GROUP:
            rows.append(('group', GROUP[t]))
        means = {a: mean_sd(a, t) for a in ARMS4}
        best = max(v[0] for v in means.values())
        cells = [f'{LBL[t]} ({M[f"MADGNet / {t}"]["n"]:,})']
        for a in ARMS4:
            v = f'{n2(means[a][0])} ({n2(means[a][1])})'
            cells.append(f'**{v}**' if means[a][0] == best else v)
        if t in ('PolypGen', 'BUS-BRA'):
            cells.append(cell(HO[t], 'ᵃ'))
        else:
            d = su_delta(t)
            cells.append(cell({'delta': d['value'], 'ci': d['ci']}))
        rows.append(cells)
    dev7 = [t for t in SETS if t not in ('PolypGen', 'BUS-BRA')]
    m7 = NUM['macro7_means']
    for a in ('MADGNet', 'W1', 'MAD-DINO', 'NNU'):
        assert abs(np.mean([mean_sd(a, t)[0] for t in dev7]) - m7[OLD[a]]) < 1e-6, a
    mac = NUM['new_macro7_maddino_minus_madgnet']
    rows.append(['Mean, first 7 sets'] + [n2(np.mean([mean_sd(a, t)[0] for t in dev7])) for a in ARMS4]
                + [cell(mac)])
    rows.append(['Mean, PolypGen and BUS-BRA'] + [n2(np.mean([mean_sd(a, t)[0] for t in ('PolypGen', 'BUS-BRA')])) for a in ARMS4]
                + [cell(HO['average'], 'ᵃ')])
    table('Table 4.', 'Colonoscopy (training dataset Kvasir-SEG) and breast ultrasound (training dataset BUSI): '
          'DSC × 100 (mean over images, then over five runs; SD over runs) and the paired difference MAD-DINO − MADGNet '
          'with its 95% bootstrap interval (bold where it excludes zero). Highest mean in bold.',
          ['Evaluation set (images)', 'MADGNet', 'MADGNet + RandConv', 'SAM-LoRA', 'nnU-Netᵇ', 'Frozen DINOv2', 'MAD-DINO',
           'MAD-DINO − MADGNet'], rows,
          'ᵃ 97.5% interval, the level fixed for these two sets; post hoc comparison (Section 5.2). ᵇ 100 epochs (a tenth of its '
          'default schedule), final checkpoint, native-resolution prediction; a reference, not a ranking. MAD-DINO − '
          'RandConv, − SAM-LoRA and the controls per set: Supplementary Table S4.',
          widths=[2.9, 1.75, 1.75, 1.75, 1.75, 1.75, 1.75, 3.2], size=7.5)


DECOMP = [('group', 'Decomposition of MAD-DINO − MADGNet'),
          ('loss: SL - MADGNet', 'Loss', 'MADGNet, region loss − MADGNet'),
          ('encoder: MD - MADGNet', 'Encoder', 'DINOv2-LoRA + MADGNet decoder − MADGNet'),
          ('decoder + loss on DINOv2: MAD-DINO - MD', 'Decoder and loss', 'MAD-DINO − DINOv2-LoRA + MADGNet decoder'),
          ('MAD-DINO - MADGNet', 'Total', 'MAD-DINO − MADGNet'),
          ('group', 'Other baselines'),
          ('RC - MADGNet', 'Augmentation', 'MADGNet + RandConv − MADGNet'),
          ('SAM - MADGNet', 'SAM adapter', 'SAM-LoRA − MADGNet'),
          ('MAD-DINO - RC', '', 'MAD-DINO − MADGNet + RandConv'),
          ('MAD-DINO - SAM', '', 'MAD-DINO − SAM-LoRA'),
          ('MAD-DINO - SL', '', 'MAD-DINO − MADGNet, region loss')]


def T5():
    rows = []
    for item in DECOMP:
        if item[0] == 'group':
            rows.append(item)
            continue
        k, what, name = item
        mac = W9['Part B'][k]['macro']
        rows.append([name, what] + [cell(mac[g]) for g in ('development (7)', 'exposed (PolypGen, BUS-BRA)', 'untouched (BrEaST, BUS-UCLM)')])
    tot = W9['Part B']['MAD-DINO - MADGNet']['macro']
    for g in tot:
        s = W9['Part B']['encoder: MD - MADGNet']['macro'][g]['delta'] + W9['Part B']['decoder + loss on DINOv2: MAD-DINO - MD']['macro'][g]['delta']
        assert abs(s - tot[g]['delta']) < 1e-6, g
    table('Table 5.', 'Contribution of the loss, the encoder and the decoder: differences in mean DSC × 100 with 95% bootstrap '
          'intervals over three groups of test sets (bold where the interval excludes zero).',
          ['Contrast', 'Component', 'First 7 sets of Table 4', 'PolypGen, BUS-BRA', 'BrEaST, BUS-UCLM'], rows,
          'Each value is the mean of the per-set differences of its group. Encoder and decoder rows add up to the total. '
          'Intervals come from the bootstrap draws of this comparison (seed 20261218) and differ slightly from those of Table 4. '
          'Per-set values: Supplementary Table S4.', widths=[4.7, 2.0, 3.25, 3.25, 3.25], size=7.5, left=(0, 1))


def T6():
    rows = []
    UNT = {'W1': 'W1', 'QKV': 'QKV', 'FT': 'FT'}
    for key, nm in (('LIN', 'Frozen encoder + linear head'), ('LLIN', 'LoRA r = 8 (q, v) + linear head'),
                    ('W1', 'Frozen encoder + MAD-DINO decoder'), ('R4', 'LoRA r = 4 (q, v)'), ('W3-', 'MAD-DINO: LoRA r = 8 (q, v)'),
                    ('R16', 'LoRA r = 16 (q, v)'), ('QKV', 'LoRA r = 8 (q, k, v)'), ('FT', 'Full fine-tuning')):
        a = NUM['ablation'][key]
        tr = f'{a["trainable_M"]:.2f} M' if a['trainable_M'] >= 0.01 else f'{int(round(a["trainable_M"] * 1e6))}'
        d = 'reference' if a['delta'] is None else f'{sg(a["delta"])} {ci(a["ci"])}'
        hl = '–' if a['delta'] is None else f'{a["sets_higher"]} / {a["sets_lower"]}'
        if key == 'W3-':
            u = 'reference'
        elif key in UNT:
            parts, rel = [], []
            for t in ('BrEaST', 'BUS-UCLM'):
                r = W9['U-S'][f'MAD-DINO - {UNT[key]}'][t]
                parts.append(sg(-r['delta']))
                rel.append(r['ci'][0] > 0 or r['ci'][1] < 0)
            assert all(rel) or not any(rel), key          # one bold flag per cell
            u = ' / '.join(parts)
            u = f'**{u}**' if all(rel) else u
        else:
            u = '–'
        cells = [nm, tr, f'{a["peak_GB"]:.2f}', n2(a['macro_mean']), f'{a["run_sd"]:.2f}', d, hl, u]
        rows.append([f'**{c}**' if not c.startswith('**') else c for c in cells] if key == 'W3-' else cells)
    table('Table 6.', 'Ablation of the adapter and the decoder: mean DSC × 100 over the first seven sets of Table 4, its SD over the '
          'five runs, the difference from MAD-DINO with its 95% bootstrap interval, the number of sets on which the configuration '
          'was reliably higher or lower, and the difference from MAD-DINO on BrEaST and BUS-UCLM.',
          ['Configuration', 'Trainable params', 'Peak training memory (GB)', 'Mean DSC', 'Run SD', 'Difference [95% CI]',
           'Sets higher / lower', 'BrEaST / BUS-UCLM'], rows,
          'Trainable parameters and memory: means over the Kvasir-SEG and BUSI runs. BrEaST / BUS-UCLM: configuration − MAD-DINO, '
          'bold where both 95% intervals exclude zero (intervals in Table 3); –, not evaluated on these sets. The configuration of '
          'MAD-DINO was fixed before these experiments. The frozen linear-head configuration was probably under-trained (best '
          'validation score in the last epoch of every run). Full fine-tuning used one tenth of the decoder learning rate for the '
          'encoder. Per-set values: Supplementary Table S8.', widths=[3.9, 1.6, 1.7, 1.3, 1.1, 3.0, 1.6, 2.4], size=7.5)


def T7():
    def fs(arm, t, task):
        return [r['DSC'] for r in FD['descriptive'][f'{arm} / {t} / {task}']]
    rows = [('group', 'Dermoscopy (training dataset ISIC 2018)')]
    sk2 = {s['target']: s for s in SK['secondary'] if s['metric'] == 'DSC'}
    for t, nm, rec, st in (('ISIC2018', 'ISIC 2018 test (261)', sk2['ISIC2018'], 'seen'),
                           ('PH2', 'PH2 (200)', SK['p1'], 'unseen')):
        g = [r['DSC'] for r in SK['descriptive'][f'MADGNet / {t}']]
        w = [r['DSC'] for r in SK['descriptive'][f'W3- / {t}']]
        rows.append([nm, f'{n2(np.mean(g))} ({n2(np.std(g, ddof=1))})', f'{n2(np.mean(w))} ({n2(np.std(w, ddof=1))})', '–', '–',
                     cell(rec), st])
    rows.append(('group', 'Fundus (training dataset REFUGE training set); DSC = (OD + OC) / 2 per image'))
    s3 = [s for s in FD['secondary'] if s['name'].startswith('FD-S3')][0]
    NM = {'REFUGE': 'REFUGE test (80)', 'REFUGEval': 'REFUGE external (396)', 'DrishtiGS': 'Drishti-GS1 (101)', 'RIMONEDL': 'RIM-ONE DL (485)'}
    for t in ('REFUGE', 'REFUGEval', 'DrishtiGS', 'RIMONEDL'):
        g = (np.array(fs('MADGNet', t, 'OD')) + np.array(fs('MADGNet', t, 'OC'))) / 2
        w = (np.array(fs('W3-', t, 'OD')) + np.array(fs('W3-', t, 'OC'))) / 2
        rec = s3 if t == 'REFUGE' else FD['p1']['per_target'][t]
        od = f'{n2(np.mean(fs("MADGNet", t, "OD")))} / {n2(np.mean(fs("W3-", t, "OD")))}'
        oc = f'{n2(np.mean(fs("MADGNet", t, "OC")))} / {n2(np.mean(fs("W3-", t, "OC")))}'
        rows.append([NM[t], f'{n2(g.mean())} ({n2(np.std(g, ddof=1))})', f'{n2(w.mean())} ({n2(np.std(w, ddof=1))})', od, oc,
                     cell(rec), 'seen' if t == 'REFUGE' else 'unseen'])
    p1 = FD['p1']
    rows.append(['Mean of the 3 unseen sets', n2(p1['ref_mean']), n2(p1['cand_mean']), '', '', cell(p1), 'unseen'])
    rows.append(('group', 'Lung CT (training dataset COVID-19 CT benchmark)'))
    ct = R1['ct']
    for t, nm, k, st in (('COVID19-test', 'COVID-19 CT test (191)', 'COVID19-test DSC', 'seen'),
                         ('C2-MosMed', 'MosMedData slices (728)', 'C2-MosMed DSC', 'unseen')):
        r = CTJ[k]
        assert abs(r['cand_mean'] - ct['run_mean'][t]['MAD-DINO']) < 1e-9 and abs(r['ref_mean'] - ct['run_mean'][t]['MADGNet']) < 1e-9
        rows.append([nm, f'{n2(ct["run_mean"][t]["MADGNet"])} ({n2(ct["run_sd"][t]["MADGNet"])})',
                     f'{n2(ct["run_mean"][t]["MAD-DINO"])} ({n2(ct["run_sd"][t]["MAD-DINO"])})', '–', '–', cell(r), st])
    s1 = [s for s in FD['secondary'] if s['name'].startswith('FD-S1')][0]
    s2 = [s for s in FD['secondary'] if s['name'].startswith('FD-S2')][0]
    iou = [s for s in SK['secondary'] if s['metric'] == 'IoU'][0]
    table('Table 7.', 'Dermoscopy, fundus and lung CT: dataset DSC × 100 (mean over images, then over five runs; SD over runs) '
          'and the paired difference MAD-DINO − MADGNet with its 95% bootstrap interval (bold where it excludes zero).',
          ['Evaluation set (images)', 'MADGNet', 'MAD-DINO', 'OD: MADGNet / MAD-DINO', 'OC: MADGNet / MAD-DINO', 'Difference [95% CI]', 'Test set'],
          rows, f'The comparisons on PH2 and on the mean of the three unseen fundus sets were the primary tests of their studies and were '
          f'specified before the runs. Secondary results, all with Holm-adjusted p < 0.05: PH2 IoU {sg(iou["delta"])} {ci(iou["ci"])}; mean of the three unseen fundus sets, cup only '
          f'{sg(s1["delta"])} {ci(s1["ci"])}; disc only {sg(s2["delta"])} {ci(s2["ci"])}. PH2 had been evaluated with '
          'other models earlier, and the scores of MADGNet on the MosMedData slices were known before the runs. Bootstrap units: '
          'images; MosMedData, 50 studies; COVID-19 CT test, 4 patients. OD, optic disc; OC, optic cup.',
          widths=[3.6, 1.9, 1.9, 2.3, 2.3, 3.2, 1.4], size=7.5, left=(0,))


def T8():
    rows = []
    for a in ['MADGNet', 'SL', 'RC', 'SAM', 'W1', 'MD', 'QKV', 'FT', 'MAD-DINO']:
        c = COST[a]['BUSI']
        g = R1['cost'][a]['BUSI']['gflops']
        cells = [NAME[a], f'{c["trainable_M"]:.2f}', f'{c["params_M"]:.2f}', f'{g:.1f}', f'{c["latency_ms"]:.1f}',
                 f'{c["peak_GB"]:.2f}', f'{c["train_min"]:.1f}']
        rows.append([f'**{x}**' for x in cells] if a == 'MAD-DINO' else cells)
    cn = NUM['cost']['nnunet']
    rows.append(['nnU-Net (100 epochs)', f'{cn["BUSI"]["params_M"]:.2f}ᶜ', f'{cn["BUSI"]["params_M"]:.2f}ᶜ', 'n/m', 'n/m', 'n/m',
                 f'{cn["BUSI"]["train_hours_mean"] * 60:.1f}'])
    table('Table 8.', 'Computational cost on one NVIDIA T4 GPU (mixed precision), training on BUSI, mean over five runs.',
          ['Model', 'Trainable params (M)', 'Total params (M)', 'GFLOPs per image', 'Latency (ms)', 'Peak training memory (GB)',
           'Training time per run (min)'], rows,
          'GFLOPs for one 352 × 352 image. Latency: median of 100 timed forward passes at batch size 1 after 20 warm-up passes, '
          'measured in each run\'s own session and averaged over runs; LoRA matrices not merged. ᶜ Computed from the nnU-Net '
          'plans. n/m: not measured under the same protocol.', widths=[4.4, 1.8, 1.8, 1.8, 1.6, 2.2, 2.0], size=7.5)


# ------------------------------------------------------------------ supplementary tables
def S2():
    sa = SENS['S-a runs not paired']['per_contrast']['MAD-DINO - MADGNet']
    sb, sc = SENS['S-b Wilcoxon'], SENS['S-c dependence-aware']
    rows = []
    for t in SETS + ['BrEaST', 'BUS-UCLM']:
        r = sa[t]
        dep = f'{ci(sc[t]["ci"])} ({sc[t]["method"]})' if t in sc else '–'
        rows.append([LBL[t], sg(r['delta']), f'{ci(r["paired_ci"])}', f'{ci(r["unpaired_ci"])}', f'{sb[t]["p"]:.1e}', dep, f'{r["level"]}%'])
    for t, nm in (('PH2', 'PH2'), ('C2-MosMed', 'MosMedData slices')):
        rows.append([nm, sg(sb[t]['mean_diff']), '–', '–', f'{sb[t]["p"]:.1e}', '–', '–'])
    sd = SENS['S-d frozen encoder nine sets']['macro9']
    sa_all = SENS['S-a runs not paired']
    table('Table S2.', 'Sensitivity analyses of MAD-DINO − MADGNet (DSC × 100): paired intervals with new unit draws, intervals '
          'with runs resampled independently per model, Wilcoxon signed-rank p on per-unit five-run means, and intervals that '
          'respect frame dependence.', ['Set', 'Difference', 'Paired', 'Runs not paired', 'Wilcoxon p', 'Dependence-aware',
                                        'Level'], rows,
          f'Resampling runs without pairing changed {len(sa_all["changed"]) or "none"} of {sa_all["total"]} labels over all comparisons of '
          'MAD-DINO with MADGNet, RandConv, SAM-LoRA, the controls and nnU-Net and of nnU-Net with MADGNet. The Wilcoxon test '
          'ignores the variation between runs and is unadjusted. The MosMedData difference is the mean over the 50 studies '
          '(+3.17 over slices, Table 7). Frozen DINOv2 − MADGNet over the nine sets of Table 4: '
          f'{sg(sd["delta"])} {ci(sd["ci"])}. The recorded paired intervals (Tables 3 and 4) remain the primary results; the '
          'paired column here uses new unit draws.', widths=[2.6, 1.8, 2.6, 2.6, 1.7, 4.0, 1.1], size=7.5)


def S3():
    rows = []
    for a in ['SL', 'RC', 'SAM', 'W1', 'MD', 'QKV', 'FT', 'MAD-DINO']:
        cells = [NAME[a]]
        for t in ('BrEaST', 'BUS-UCLM'):
            r = W9['U-P1']['per_set'][t] if a == 'MAD-DINO' else W9['U-S'][f'{a} - MADGNet'][t]
            c = cell(r, 'ᵃ' if a == 'MAD-DINO' else '')          # one bold flag per cell (a '**' inside a cell showed as '*')
            s = c.strip('*') + f' ({r["seeds_positive"]}/5)'
            cells.append(f'**{s}**' if c.startswith('**') else s)
        rows.append(cells)
    table('Table S3.', 'BrEaST and BUS-UCLM: model − MADGNet in DSC × 100 with 95% bootstrap intervals (bold where they exclude zero) '
          'and the number of runs above MADGNet.', ['Model', 'BrEaST', 'BUS-UCLM'], rows,
          'ᵃ Main comparison, 97.5% intervals.', widths=[5.0, 5.0, 5.0])


def S4():
    ks = ['MAD-DINO - RC', 'MAD-DINO - SAM', 'decoder + loss on DINOv2: MAD-DINO - MD', 'MAD-DINO - SL']
    rows = []
    for t in SETS[:2] + SETS[2:] + ['BrEaST', 'BUS-UCLM']:
        rows.append([LBL[t]] + [cell(W9['Part B'][k]['per_target'][t]) for k in ks])
    table('Table S4.', 'MAD-DINO minus each added baseline and control per set: DSC × 100 with 95% bootstrap intervals (bold '
          'where they exclude zero).', ['Set', '− MADGNet + RandConv', '− SAM-LoRA', '− DINOv2-LoRA + MADGNet decoder',
                                         '− MADGNet, region loss'], rows,
          'Intervals of the PolypGen and BUS-BRA rows at 95% (descriptive). Draws of the decomposition analysis (seed 20261218).',
          widths=[2.8, 3.4, 3.4, 3.4, 3.4], size=7.5)


def S5():
    rows = []
    for t in ('PolypGen', 'BUS-BRA'):
        rows.append(('group', f'{t} ({M[f"MADGNet / {t}"]["n"]:,} images)'))
        for a in ('MADGNet', 'NNU', 'W1', 'MAD-DINO'):
            m = M[f'{OLD[a]} / {t}']
            rows.append([NAME[a], n2(m['IoU']), n2(m['Precision']), n2(m['Recall']), n2(m['HD95']), f'{m["fail"]:.1f}', f'{m["empty"]:.1f}'])
    table('Table S5.', 'Secondary metrics on PolypGen and BUS-BRA (mean over images, then over five runs; descriptive).',
          ['Model', 'IoU', 'Precision', 'Recall', 'HD95 (px)', 'Failures', 'Empty'], rows,
          'IoU, precision and recall × 100; HD95 in pixels of the 352 × 352 grid. Precision and HD95 over images with a non-empty '
          'prediction. Failures: images with DSC < 0.5 per run; Empty: images with an empty prediction per run.',
          widths=[3.2, 1.8, 1.9, 1.8, 2.0, 1.9, 1.7])


def S7():
    rows = []
    for t in SETS:
        g = C['nnU-Net - MADGNet']['DSC']['per_target'][t]
        rows.append([LBL[t], f'{sg(g["delta"])} {ci(g["ci"])}', f'{g["seeds_positive"]}/5', lab(g['ci'])])
    m = C['nnU-Net - MADGNet']['DSC']['macro_dev7']
    rows.append(['Mean, first 7 sets', f'{sg(m["delta"])} {ci(m["ci"])}', '', lab(m['ci'])])
    table('Table S7.', 'nnU-Net (100 epochs) minus MADGNet: DSC × 100 with 95% bootstrap intervals (runs paired by order; Table S2 '
          'shows that resampling runs without pairing changes no label).', ['Evaluation set', 'Difference [95% CI]', 'Runs > 0',
                                                                              'Reading'], rows, widths=[5.5, 4.5, 2.0, 2.5])


def S8():
    rows = []
    for t in W7['targets']:
        vals = [W8['contrasts']['linear arm - MAD-DINO']['per_target'][t], W8['contrasts']['LoRA linear arm - MAD-DINO']['per_target'][t]] + \
               [W7['comparisons'][k]['per_target'][t] for k in ('W1', 'R4', 'R16', 'QKV', 'FT')]
        rows.append([LBL[t], n2(W7['means']['W3-'][t])] + [(f'**{sg(v["delta"])}**' if (v['ci'][0] > 0 or v['ci'][1] < 0) else sg(v['delta']))
                                                         for v in vals])
    table('Table S8.', 'Ablation per evaluation set: difference from MAD-DINO (DSC × 100; bold where the 95% interval excludes zero).',
          ['Set', 'MAD-DINO', 'Frozen + linear', 'LoRA + linear', 'Frozen + decoder', 'r = 4', 'r = 16', 'q, k, v', 'Full FT'], rows,
          widths=[3.0, 1.7, 1.8, 1.8, 1.8, 1.4, 1.4, 1.4, 1.5], size=8)


def S9():
    rows = []
    for t in ('CVC-ColonDB', 'ETIS', 'STU', 'CVC-ClinicDB-dev', 'CVC-300', 'Kvasir', 'BUSI'):
        rows.append([LBL[t]] + [f'{sg(WS5[t][k]["point"])} {ci(WS5[t][k]["ci"])}' for k in ('LC - W3-', 'NG - W3-')])
    rows.append(['Rule: mean of CVC-ColonDB, ETIS-Larib, STU (required ≥ +1.00)'] + [sg(RS[c]['rule_s']['M']) for c in ('dino_lclora', 'dino_lora_hr')])
    table('Table S9.', 'Design probes against MAD-DINO: DSC difference × 100 with 95% bootstrap intervals. Native grid: 37 × 37 '
          'tokens, 314.3 instead of 129.7 GFLOPs per image.',
          ['Set', 'Local-context LoRA − MAD-DINO', 'Native grid − MAD-DINO'], rows, widths=[6.5, 4.5, 4.5])


TABLES = {'T1': T1, 'T2': T2, 'T3': T3, 'T4': T4, 'T5': T5, 'T6': T6, 'T7': T7, 'T8': T8}
FIGS = {
    'F2': ('fig_overview_r2.png', 'Fig. 2.', 'Segmentation accuracy. (a) DSC × 100 (mean over images, then over five runs) of MADGNet, '
           'SAM-LoRA and MAD-DINO on the colonoscopy and breast-ultrasound test sets (Tables 3 and 4); radial axis from 40. (b) MADGNet '
           'and MAD-DINO on the dermoscopy, fundus and lung-CT test sets (Table 7); fundus DSC = (OD + OC) / 2; radial axis from 30. '
           'Seen test sets are marked "test"; all others are unseen. (c, d) Per-image DSC on BrEaST and BUS-UCLM for the models of '
           'Table 3, each image averaged over the five runs. Boxes span the quartiles with the median as a line, whiskers reach 1.5 '
           'times the interquartile range, dots are images beyond them and white circles are the means.', TEXT_W),
    'F3': ('qualitative_600dpi/fig4_10_qualitative.jpg', 'Fig. 3.', 'Predictions of MADGNet and MAD-DINO (seed 42) on ETIS-Larib, STU '
           'and PH2. Columns: MAD-DINO\'s largest loss against MADGNet and the 10th, 50th and 90th percentiles of the per-image '
           'difference (rule fixed before drawing). Yellow: reference; cyan: prediction; labels: recorded per-image DSC.', 14.0),
}

def tally():
    """MAD-DINO - MADGNet on the 19 test sets: sets with a higher mean, and sets whose recorded interval excludes zero"""
    d = {t: (su_delta(t)['value'], su_delta(t)['ci']) for t in SETS if t not in ('PolypGen', 'BUS-BRA')}
    d.update({t: (HO[t]['delta'], HO[t]['ci']) for t in ('PolypGen', 'BUS-BRA')})
    d.update({t: (W9['U-P1']['per_set'][t]['delta'], W9['U-P1']['per_set'][t]['ci']) for t in ('BrEaST', 'BUS-UCLM')})
    sk = [x for x in SK['secondary'] if x['metric'] == 'DSC' and x['target'] == 'ISIC2018'][0]
    d.update({'ISIC2018': (sk['delta'], sk['ci']), 'PH2': (SK['p1']['delta'], SK['p1']['ci'])})
    f3 = [x for x in FD['secondary'] if x['name'].startswith('FD-S3')][0]
    d['REFUGE'] = (f3['delta'], f3['ci'])
    d.update({t: (v['delta'], v['ci']) for t, v in FD['p1']['per_target'].items()})
    d.update({k: (CTJ[k]['delta'], CTJ[k]['ci']) for k in ('COVID19-test DSC', 'C2-MosMed DSC')})
    return d


D19 = tally()
higher, reliable, below = [t for t in D19 if D19[t][0] > 0], [t for t in D19 if D19[t][1][0] > 0], [t for t in D19 if D19[t][0] <= 0]
assert (len(D19), len(higher), len(reliable), below) == (19, 18, 13, ['DrishtiGS']), (len(D19), len(higher), len(reliable), below)
assert not [t for t in D19 if D19[t][1][1] < 0]
json.dump({t: dict(delta=v[0], ci=v[1]) for t, v in D19.items()}, open(os.path.join(RC, 'r2_tally19.json'), 'w'), indent=1)



# ------------------------------------------------------------------ write
for f in (T1, T2, T3, T4, T5, T6, T7, T8, S2, S3, S4, S5, S7, S8, S9):
    f()
TAB = os.path.join(HERE, '..', 'tables')
os.makedirs(TAB, exist_ok=True)
json.dump(TABLES_OUT, open(os.path.join(TAB, 'tables_r2.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
with open(os.path.join(TAB, 'tables_r2.md'), 'w', encoding='utf-8') as md:
    for t in TABLES_OUT:
        md.write(f"**{t['caption']}**\n\n| " + ' | '.join(t['header']) + ' |\n|' + '---|' * len(t['header']) + '\n')
        for r in t['rows']:
            md.write('| ' + ' | '.join(r + [''] * (len(t['header']) - len(r))) + ' |\n')
        md.write(('\n' + t['note'] + '\n' if t['note'] else '') + '\n')
print(f'wrote {len(TABLES_OUT)} tables to {TAB}')
