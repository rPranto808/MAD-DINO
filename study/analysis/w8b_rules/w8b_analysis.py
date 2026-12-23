"""W8 Part B analysis (records 2026-11-28 b Part B, 2026-11-30 f, 2026-12-02 a). DESCRIPTIVE; selects nothing; MAD-DINO stays
the final model. Reads per-image CSV / JSON files only; executes nothing from them.

- Engine: core_src/w3_compare.py unchanged (paired two-level bootstrap: repeats/seeds, then W-E units = `group`), 10,000 draws,
  default_rng(20261125), 95 %. nnU-Net repeat k <-> seed k of (42, 1234, 2024, 3407, 777) (pairing by order; record b).
- Arms: NNU = nnU-Net v2 2d, 100 epochs (this amendment, sessions 1-5); MADGNet; W3- = MAD-DINO (`dino_lora`); both recorded W-E.
- Contrasts: NNU - MADGNet, W3- - NNU on 9 sets (DSC x 100, IoU x 100 with intervals; HD95 point only); macro over the 7
  non-locked sets; PolypGen / BUS-BRA per set only (exposed sets, not an independent validation).
- Cost: training hours, prediction wall time, parameters from the plans' PlainConvUNet layout [I].

usage: python -I w8b_analysis.py <Thesis/kaggle_outputs> <out prefix>
"""
import csv, glob, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'v6_notebook_source', 'core_src'))
import w3_compare as WC                                                  # noqa: E402  (unchanged W-E functions)

K, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
REF = os.path.join(K, 'w_e_2026-11-10', 'raw', 'results_history')
ROOTS = {1: os.path.join(K, 'w8b_s1_100ep', 'raw'), **{k: os.path.join(K, f'w8b_s{k}', 'raw') for k in (2, 3, 4, 5)}}
SEEDS = WC.SEEDS
LOCKED_OF = {'Kvasir': 'PolypGen', 'BUSI': 'BUS-BRA'}
DEV = ('Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'BUSI', 'STU')
LOCK = ('PolypGen', 'BUS-BRA')
NAMES = {'NNU': 'nnU-Net v2 (2d, 100 epochs)', 'MADGNet': 'MADGNet', 'W3-': 'MAD-DINO'}
CONTRASTS = [('nnU-Net - MADGNet', 'NNU', 'MADGNet'), ('MAD-DINO - nnU-Net', 'W3-', 'NNU')]
EXPOSED = ('PolypGen and BUS-BRA had already been used for the confirmatory tests of P3 and W-E; the nnU-Net figures are a '
           'comparison on exposed sets, not an independent validation.')
STATEMENT = ('nnU-Net v2 (2d, default nnUNetPlans) trained for 100 epochs (10 % of the default 1,000) because of Kaggle T4 limits; '
             '100 epochs = about 5x (Kvasir) / 7.7x (BUSI) the pipeline\'s maximum number of training images; the full schedule '
             'might score higher. MAD-DINO stays the final model whatever this shows.')
problems = []

WC.ARM_VARIANT['NNU'] = lambda s: 'nnunet'
data = WC.Data(REF)                                                       # recorded W-E files only
for k, root in ROOTS.items():
    s = SEEDS[k - 1]
    runs = sorted(glob.glob(os.path.join(root, 'w8b_results', '*__nnunet__rep*')))
    for run in runs:
        src = os.path.basename(run).split('__')[0]
        info = json.load(open(os.path.join(run, 'run_info.json')))
        if info['repeat'] != k or info['trainer'] != 'nnUNetTrainer_100epochs':
            problems.append(f'{run}: repeat {info["repeat"]} / trainer {info["trainer"]}')
        if (src, 'nnunet', s) in data.train:
            problems.append(f'duplicate nnU-Net run {src} repeat {k}')
        data.train[(src, 'nnunet', s)] = (run, f'session {k}')
        data.locked[LOCKED_OF[src]][('nnunet', s)] = dict(dir=os.path.join(run, 'locked', LOCKED_OF[src]),
                                                          run_id=os.path.basename(run), origin=f'session {k}')
for a in ('MADGNet', 'W3-'):
    for t in DEV + LOCK:
        if data.where(a, t) != 'recorded 5/5':
            problems.append(f'{a} {t}: {data.where(a, t)}')
for t in DEV + LOCK:
    if data.where('NNU', t) != ', '.join(f'session {k} 1/5' for k in sorted(ROOTS, key=str)):
        problems.append(f'NNU {t}: {data.where("NNU", t)}')


def label(lo, hi):
    return 'higher' if lo > 0 else ('lower' if hi < 0 else 'no reliable difference')


def arm_mean(a, t, metric='DSC'):
    vals = []
    for s in SEEDS:
        v = np.array([WC.fnum(x[metric]) for x in data.rows(a, s, t).values()])
        vals.append(np.nanmean(v) * (1 if metric == 'HD95' else 100))
    return float(np.mean(vals)), vals


def empties(a, t):                                                        # empty prediction = blank Precision (pipeline convention)
    return [sum(1 for x in data.rows(a, s, t).values() if x['Precision'] == '') for s in SEEDS]


means = {m: {a: {t: arm_mean(a, t, m)[0] for t in DEV + LOCK} for a in NAMES} for m in ('DSC', 'IoU', 'HD95')}
per_seed_dsc = {a: {t: arm_mean(a, t)[1] for t in DEV + LOCK} for a in NAMES}
empty = {a: {t: empties(a, t) for t in DEV + LOCK} for a in NAMES}
boot = WC.Boot(data, draws=WC.DRAWS, seed=20261125)
res = {}
for name, a, b in CONTRASTS:
    res[name] = dict(cand=a, ref=b)
    for metric in ('DSC', 'IoU'):
        comps = {t: WC.improves(WC.compare(data, boot, a, b, t, metric=metric), 95) for t in DEV + LOCK}
        m = WC.macro([comps[t] for t in DEV], 95)
        res[name][metric] = dict(
            per_target={t: dict(delta=c['delta'], ci=c['ci'], per_seed=c['per_seed'], seeds_positive=int(sum(x > 0 for x in c['per_seed'])),
                                p=WC.p_two_sided(c['draws']), label=label(*c['ci'])) for t, c in comps.items()},
            macro_dev7=dict(delta=m['delta'], ci=m['ci'], p=WC.p_two_sided(m['draws']), label=label(*m['ci'])))
        if metric == 'DSC':
            for t, c in comps.items():
                if abs(c['cand_mean'] - means['DSC'][a][t]) > 1e-6 or abs(c['ref_mean'] - means['DSC'][b][t]) > 1e-6:
                    problems.append(f'{name} {t}: compare() means differ from the per-run means')
    res[name]['HD95'] = {t: WC.compare(data, boot, a, b, t, metric='HD95') for t in DEV + LOCK}
# consistency with W-E: MAD-DINO - MADGNet recomputed here must equal (NNU - MADGNet) + (MAD-DINO - NNU) per set (point)
for t in DEV + LOCK:
    d1 = res['nnU-Net - MADGNet']['DSC']['per_target'][t]['delta'] + res['MAD-DINO - nnU-Net']['DSC']['per_target'][t]['delta']
    d2 = means['DSC']['W3-'][t] - means['DSC']['MADGNet'][t]
    if abs(d1 - d2) > 1e-9:
        problems.append(f'{t}: additivity check failed {d1} vs {d2}')
we = json.load(open(os.path.join(K, '..', 'analysis', 'w_e_2026-11-10', 'we_rules.json'))) if os.path.isfile(
    os.path.join(K, '..', 'analysis', 'w_e_2026-11-10', 'we_rules.json')) else None


# ---- cost
def unet_params(arch, n_in=3, n_cls=2):
    """PlainConvUNet (dynamic_network_architectures) layout from the plans [I]: conv + bias, InstanceNorm affine, transposed
    convs, decoder convs on the concatenation, one 1x1 segmentation head per decoder stage (deep supervision)."""
    f, ks, st = arch['features_per_stage'], arch['kernel_sizes'], arch['strides']
    nc, ncd = arch['n_conv_per_stage'], arch['n_conv_per_stage_decoder']
    p, cin = 0, n_in
    conv = lambda i, o, k: i * o * k[0] * k[1] + o + 2 * o          # weight + bias + norm affine
    for s in range(len(f)):
        for j in range(nc[s]):
            p += conv(cin if j == 0 else f[s], f[s], ks[s])
        cin = f[s]
    for s in range(1, len(f)):
        below, skip = f[-s], f[-(s + 1)]
        k = st[-s]
        p += below * skip * k[0] * k[1] + skip                       # transposed conv (bias)
        for j in range(ncd[s - 1]):
            p += conv(2 * skip if j == 0 else skip, skip, ks[-(s + 1)])
        p += skip * n_cls + n_cls                                    # segmentation head
    return p


cost = {}
for src, ds in (('Kvasir', 'Dataset801_W8Kvasir'), ('BUSI', 'Dataset802_W8BUSI')):
    hrs, pred, imgs = [], {}, {}
    for k, root in ROOTS.items():
        run = data.train[(src, 'nnunet', SEEDS[k - 1])][0]
        info = json.load(open(os.path.join(run, 'run_info.json')))
        hrs.append(info['training']['hours'])
        for t, v in info['prediction'].items():
            pred.setdefault(t, []).append(v['minutes'])
            imgs[t] = v['expected']
    plans = json.load(open(glob.glob(os.path.join(ROOTS[1], 'w8b', 'nnUNet_results', ds, '*', 'plans.json'))[0]))
    arch = plans['configurations']['2d']['architecture']['arch_kwargs']
    cost[src] = dict(train_hours_mean=float(np.mean(hrs)), train_hours=hrs, epochs=100, params_M=unet_params(arch) / 1e6,
                     prediction_s_per_image={t: float(np.mean(v)) * 60 / imgs[t] for t, v in pred.items()})


def ref_cost(variant):
    out = {}
    for src in ('Kvasir', 'BUSI'):
        vals = []
        for s in SEEDS:
            dd = data.train[(src, variant, s)][0]
            try:
                t = json.load(open(os.path.join(dd, 'timing.json')))
                e = json.load(open(os.path.join(dd, 'tables', 'efficiency.json')))
                vals.append(dict(train_min=t['total_train_time_s'] / 60, epochs=t['epochs_run'], params_M=e['params_M'],
                                 trainable_M=e['trainable_M'], latency_ms=e['latency_ms_median']))
            except (OSError, KeyError) as ex:
                problems.append(f'cost {variant} {src} {s}: {ex}')
        if vals:
            out[src] = {k: float(np.mean([v[k] for v in vals])) for k in vals[0]}
    return out


cost_ref = {'MADGNet': ref_cost('madgnet'), 'W3-': ref_cost('dino_lora')}

# ---- report
L = ['W8 Part B analysis (records 2026-11-28 b Part B, 2026-11-30 f, 2026-12-02 a); DESCRIPTIVE, selects nothing',
     STATEMENT, '']
for metric, k in (('DSC', 'x 100'), ('IoU', 'x 100'), ('HD95', 'px at 352, empty predictions excluded')):
    L.append(f'mean {metric} ({k}) over 5 runs' + ''.join(f'{t[:10]:>11s}' for t in DEV) + f'{"macro7":>8s}' + ''.join(f'{t:>10s}' for t in LOCK))
    for a in NAMES:
        L.append(f'   {NAMES[a]:30s}' + ''.join(f'{means[metric][a][t]:11.2f}' for t in DEV)
                 + f'{np.mean([means[metric][a][t] for t in DEV]):8.2f}' + ''.join(f'{means[metric][a][t]:10.2f}' for t in LOCK))
    L.append('')
L.append('empty predictions (images, summed over 5 runs): ' + '; '.join(
    f'{NAMES[a]}: ' + ', '.join(f'{t} {sum(empty[a][t])}' for t in DEV + LOCK if sum(empty[a][t])) for a in NAMES))
L.append('')
for name, r in res.items():
    for metric in ('DSC', 'IoU'):
        L.append(f'{name}, {metric} x 100: delta [95 % CI] (runs > 0 of 5) label')
        for t in DEV + LOCK:
            c = r[metric]['per_target'][t]
            tag = '   (exposed set)' if t in LOCK else ''
            L.append(f'   {t:17s} {c["delta"]:+6.2f} [{c["ci"][0]:+6.2f}, {c["ci"][1]:+6.2f}] ({c["seeds_positive"]}/5)  {c["label"]}{tag}')
            if t == DEV[-1]:
                m = r[metric]['macro_dev7']
                L.append(f'   {"MACRO (7 sets)":17s} {m["delta"]:+6.2f} [{m["ci"][0]:+6.2f}, {m["ci"][1]:+6.2f}]  p {m["p"]:.4f}  -> {m["label"]}')
    L.append(f'{name}, HD95 (px, point only; lower is better): ' + ', '.join(f'{t} {r["HD95"][t]["delta"]:+.2f}' for t in DEV + LOCK))
    L.append('')
L.append(EXPOSED)
L.append('')
L.append('cost:')
for src, c in cost.items():
    L.append(f'   nnU-Net {src:6s}: {c["params_M"]:.2f} M parameters (all trained) [I, from plans]; training {c["train_hours_mean"]:.2f} h '
             f'mean ({", ".join(f"{h:.2f}" for h in c["train_hours"])}), 100 epochs, T4; prediction wall time per image (incl. '
             f'start-up, mirroring, export): ' + ', '.join(f'{t} {v:.2f} s' for t, v in c['prediction_s_per_image'].items()))
for a, cc in cost_ref.items():
    for src, c in cc.items():
        L.append(f'   {NAMES[a]:8s} {src:6s}: {c["params_M"]:.2f} M parameters ({c["trainable_M"]:.3f} M trainable); training '
                 f'{c["train_min"] / 60:.2f} h mean, {c["epochs"]:.1f} epochs; model-only latency {c["latency_ms"]:.2f} ms/image')
L.append('')
L.append('problems: ' + ('; '.join(problems) if problems else 'none'))


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if k != 'draws'}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


json.dump(clean(dict(record='records 2026-11-28 (b) Part B, 2026-11-30 (f), 2026-12-02 (a)', statement=STATEMENT, exposed=EXPOSED,
                     problems=problems, means=means, per_run_dsc=per_seed_dsc, empty_predictions=empty, contrasts=res, cost=cost,
                     cost_reference=cost_ref, pairing={f'repeat {k}': SEEDS[k - 1] for k in ROOTS},
                     bootstrap=dict(draws=WC.DRAWS, rng='default_rng(20261125)', level=95, units='per-image group (W-E)'))),
          open(OUT + '.json', 'w', encoding='utf-8'), indent=1)
open(OUT + '.txt', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('\n'.join(L))
