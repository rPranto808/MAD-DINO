"""Two descriptive columns for the ablation table (Table 6), added 2026-12-18 at the authors' request to show how
consistent each configuration is. Computed after all results were known; they select nothing and change no decision.

  run_sd   SD over the five training runs (seeds) of a configuration's seven-set mean DSC x 100
  sets     number of the seven sets on which the 95% interval of (configuration - MAD-DINO) lies above / below zero,
           read from the recorded W7 and W8 Part A analyses (labels 'higher' / 'lower')

Data: the same loaders and run tables as Thesis/analysis/w7_rules/w7_analysis.py and w8_rules/w8_analysis.py.
usage: python -I ablation_extra_stats.py   -> recomputed/ablation_extra.json
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
KO, AN = f'{TH}/kaggle_outputs', f'{TH}/analysis'
sys.path.insert(0, f'{TH}/v6_notebook_source/core_src')
import w3_compare as WC                                                   # noqa: E402

REF = f'{KO}/w_e_2026-11-10/raw/results_history'
T = ('Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'BUSI', 'STU')
W7_ARMS = {'R4': 'dino_lora_r4', 'R16': 'dino_lora_r16', 'QKV': 'dino_lora_qkv', 'FT': 'dino_ft'}
W8_ARMS = {'LIN': 'dino_lin', 'LLIN': 'dino_lora_lin'}
for a, v in {**W7_ARMS, **W8_ARMS}.items():
    WC.ARM_VARIANT[a] = (lambda vv: (lambda s: vv))(v)

d7 = WC.Data(REF, sessions=tuple(f'{KO}/w7_shard{x}_2026-11-26/raw/results_history' for x in 'ABC')
             + (f'{KO}/w_s4_2026-11-08/raw/results_history',))
d8 = WC.Data(REF, sessions=(f'{KO}/w8a_2026-11-28/raw/results_history',))


def run_macros(data, arm):
    return [float(np.mean([100 * np.mean([WC.fnum(x['DSC']) for x in data.rows(arm, s, t).values()]) for t in T]))
            for s in WC.SEEDS]


W7 = json.load(open(f'{AN}/w7_2026-11-26/w7_analysis.json'))
W8 = json.load(open(f'{AN}/w8_2026-11-29/w8_analysis.json'))
labels = {a: [W7['comparisons'][a]['per_target'][t]['label'] for t in T] for a in ('W1', 'R4', 'R16', 'QKV', 'FT')}
labels['LIN'] = [W8['contrasts']['linear arm - MAD-DINO']['per_target'][t]['label'] for t in T]
labels['LLIN'] = [W8['contrasts']['LoRA linear arm - MAD-DINO']['per_target'][t]['label'] for t in T]

out, problems = {}, []
for arm, data, means in [('LIN', d8, W8['means']), ('LLIN', d8, W8['means']), ('W1', d7, W7['means']), ('R4', d7, W7['means']),
                         ('W3-', d7, W7['means']), ('R16', d7, W7['means']), ('QKV', d7, W7['means']), ('FT', d7, W7['means'])]:
    m = run_macros(data, arm)
    mean7 = float(np.mean([means[arm][t] for t in T]))
    if abs(np.mean(m) - mean7) > 1e-6:                                   # must equal the recorded seven-set mean
        problems.append(f'{arm}: per-run macros average {np.mean(m):.6f}, recorded seven-set mean {mean7:.6f}')
    lab = labels.get(arm)
    out[arm] = dict(run_macros=m, run_sd=float(np.std(m, ddof=1)), mean7=mean7,
                    sets_higher=None if lab is None else lab.count('higher'),
                    sets_lower=None if lab is None else lab.count('lower'))
# MAD-DINO is the same stored runs in both studies
if abs(np.mean(run_macros(d8, 'W3-')) - np.mean(out['W3-']['run_macros'])) > 1e-9:
    problems.append('MAD-DINO runs differ between the W7 and W8 loaders')
out['_problems'] = problems
os.makedirs(os.path.join(HERE, 'recomputed'), exist_ok=True)
json.dump(out, open(os.path.join(HERE, 'recomputed', 'ablation_extra.json'), 'w'), indent=1)
for a, v in out.items():
    if a != '_problems':
        print(f"{a:5s} mean7 {v['mean7']:.2f}  run SD {v['run_sd']:.2f}  higher {v['sets_higher']}  lower {v['sets_lower']}")
print('problems:', problems or 'none')
