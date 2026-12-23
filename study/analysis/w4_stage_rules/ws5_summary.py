"""Side-by-side descriptive tables for W4 Stage A (pre-declared in plan record 2026-11-16 a): seed means, error modes by
lesion size, cost. Reads the error JSONs written by dw2_w3minus_errors.py and the run files. Reported only.
usage: python -I ws5_summary.py <results_history> <dir with ws5_errors_<variant>.json>"""
import json, os, re, statistics as st, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w3_stage_rules'))
from w3_lib import SEEDS, dsc, load_runs  # noqa: E402

ARMS = (('W3-', 'dino_lora'), ('LC', 'dino_lclora'), ('NG', 'dino_lora_hr'))
SETS = ('CVC-ColonDB', 'ETIS', 'STU', 'CVC-ClinicDB-dev', 'CVC-300', 'Kvasir', 'BUSI')
hist, edir = sys.argv[1:3]
runs = load_runs(hist)
E = {v: json.load(open(os.path.join(edir, f'ws5_errors_{v}.json'))) for _, v in ARMS}
print('W4 Stage A, descriptive (development / in-domain sets; mean over 5 seeds). Reported only.\n')
print('[1] Seed-mean DSC x 100 (min .. max over seeds)')
for t in SETS:
    cells = []
    for n, v in ARMS:
        x = [dsc(runs, v, s, t) for s in SEEDS]
        cells.append(f'{n} {st.mean(x):6.2f} ({min(x):5.2f} .. {max(x):5.2f})')
    print(f'  {t:17s} ' + ' | '.join(cells))
print('\n[2] Error modes: recall / precision / empty predictions % / failures (DSC < 0.1) %')
for t in ('CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'Kvasir', 'STU', 'BUSI'):
    print(f'  {t:17s} ' + ' | '.join(f"{n} {E[v][t]['recall']:.3f} / {E[v][t]['precision']:.3f} / {100 * E[v][t]['empty']:4.1f} / "
                                     f"{100 * E[v][t]['fail']:4.1f}" for n, v in ARMS))
print('\n[3] DSC x 100 by lesion-size stratum (share of the 352 px image); failures % in brackets')
for t in ('CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'BUSI'):
    for k in E['dino_lora'][t]['strata']:
        n_img = E['dino_lora'][t]['strata'][k]['n']
        print(f'  {t:17s} {k:14s} n = {n_img:3d} | ' + ' | '.join(
            f"{n} {100 * E[v][t]['strata'][k]['dsc']:6.2f} [{100 * E[v][t]['strata'][k]['fail']:4.1f}]" for n, v in ARMS))
print('\n[4] Cost, from the run files (mean over the 5 runs of a source; T4)')
for src in ('Kvasir', 'BUSI'):
    for n, v in ARMS:
        ep, be, es, pk, lat, gf, tr, hrs = [], [], [], [], [], [], set(), []
        for d in sorted(os.listdir(hist)):
            if re.match(rf'^{src}__{v}__seed\d+__', d):
                p = os.path.join(hist, d)
                tm = json.load(open(os.path.join(p, 'timing.json')))
                rep = open(os.path.join(p, 'final_run_report.txt'), encoding='utf-8', errors='replace').read()
                ep.append(tm['epochs_run']); es.append(tm['mean_epoch_time_s']); hrs.append(tm['total_epoch_time_s'] / 3600)
                be.append(json.load(open(os.path.join(p, 'run_summary.json')))['best_epoch'])
                pk.append(float(re.search(r'training peak ([\d.]+) GB', rep).group(1)))
                lat.append(float(re.search(r'latency ([\d.]+) ms', rep).group(1)))
                gf.append(float(re.search(r'([\d.]+) GFLOPs', rep).group(1)))
                cfg = json.load(open(os.path.join(p, 'config.json')))['v6']['dino']
                tr.add(json.dumps({k: cfg[k] for k in cfg if 'param' in k or k in ('enc_scale', 'local_context')}, sort_keys=True)[:260])
        print(f'  {src:6s} {n:3s} ({len(ep)} runs): epochs {st.mean(ep):5.1f} (best {st.mean(be):5.1f}) | {st.mean(es):5.1f} s / epoch | '
              f'training {st.mean(hrs):.2f} h | peak training memory {st.mean(pk):.1f} GB (max {max(pk):.1f}) | latency {st.mean(lat):.1f} ms | '
              f'{st.mean(gf):.1f} GFLOPs')
        if src == 'Kvasir':
            print(f'         config: {sorted(tr)}')
