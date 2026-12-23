"""D-W2 (plan record 2026-11-16 a, declared before it was computed): descriptive error analysis of the ten stored W3-
runs (`dino_lora`, W-S4). Development and in-domain sets only; locked sets are never read. Definitions as D-W1:
failure = image DSC < 0.1; empty = empty prediction (precision undefined); DSC loss of an image = 1 - DSC;
size strata of the mask foreground fraction at 352 px: small <= 1.2 %, medium 1.2-5 %, large > 5 %.
Pre-declared reading: H1 / H2 are WEAKLY MOTIVATED if, on both CVC-ColonDB and ETIS, failures AND the small stratum each
carry less than 25 % of the total DSC loss. It does not gate session W-S5.

usage: python -I dw2_w3minus_errors.py <results_history holding the W-S4 runs> [--variant dino_lora] [--json out.json]"""
import argparse, json, os, statistics as st, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w3_stage_rules'))
from w3_lib import SEEDS, fnum, load_runs, mask_sizes, per_image

TARGETS = ('CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'Kvasir', 'STU', 'BUSI')
STRATA = (('small <=1.2%', 0.0, 0.012), ('medium 1.2-5%', 0.012, 0.05), ('large >5%', 0.05, 1.01))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('history'); ap.add_argument('--variant', default='dino_lora'); ap.add_argument('--json')
    a = ap.parse_args()
    runs, out = load_runs(a.history), {}
    print(f'D-W2: error modes of {a.variant} (mean over the 5 seeds); DEVELOPMENT / in-domain sets, descriptive')
    for t in TARGETS:
        size = mask_sizes(t)
        per_seed = []
        for s in SEEDS:
            rows = per_image(runs, a.variant, s, t)
            ids = sorted(rows)
            missing = [i for i in ids if i not in size]
            assert not missing, (t, s, missing[:3])
            d = np.array([fnum(rows[i]['DSC']) for i in ids])
            p = np.array([fnum(rows[i]['Precision']) for i in ids])
            r = np.array([fnum(rows[i]['Recall']) for i in ids])
            f = np.array([size[i] for i in ids])
            loss = 1.0 - d
            row = dict(n=len(ids), dsc=float(d.mean()), fail=float((d < 0.1).mean()), empty=float(np.isnan(p).mean()),
                       fail_loss_share=float(loss[d < 0.1].sum() / loss.sum()), recall=float(np.nanmean(r)),
                       precision=float(np.nanmean(p)))
            for name, lo, hi in STRATA:
                k = (f > lo) & (f <= hi) if lo > 0 else (f <= hi)
                row[name] = dict(n=int(k.sum()), dsc=float(d[k].mean()) if k.any() else None,
                                 fail=float((d[k] < 0.1).mean()) if k.any() else None,
                                 loss_share=float(loss[k].sum() / loss.sum()))
            per_seed.append(row)
        m = lambda key: st.mean(x[key] for x in per_seed)
        res = dict(n=per_seed[0]['n'], dsc=m('dsc'), fail=m('fail'), empty=m('empty'), fail_loss_share=m('fail_loss_share'),
                   recall=m('recall'), precision=m('precision'), strata={})
        print(f"\n{t} ({res['n']} images): DSC {100 * res['dsc']:.2f} | recall {res['recall']:.3f} precision "
              f"{res['precision']:.3f} | failures (DSC<0.1) {100 * res['fail']:.1f} % carrying "
              f"{100 * res['fail_loss_share']:.1f} % of the DSC loss | empty predictions {100 * res['empty']:.1f} %")
        for name, _, _ in STRATA:
            n = per_seed[0][name]['n']
            if not n:
                res['strata'][name] = dict(n=0); print(f'    {name:14s} n = 0'); continue
            sm = lambda key: st.mean(x[name][key] for x in per_seed)
            res['strata'][name] = dict(n=n, dsc=sm('dsc'), fail=sm('fail'), loss_share=sm('loss_share'))
            print(f"    {name:14s} n = {n:4d} ({100 * n / res['n']:4.1f} %) | DSC {100 * sm('dsc'):6.2f} | failures "
                  f"{100 * sm('fail'):5.1f} % | share of the DSC loss {100 * sm('loss_share'):5.1f} %")
        out[t] = res
    weak = all(out[t]['fail_loss_share'] < 0.25 and out[t]['strata'][STRATA[0][0]].get('loss_share', 0) < 0.25
               for t in ('CVC-ColonDB', 'ETIS'))
    out['reading'] = 'WEAKLY MOTIVATED' if weak else 'SUPPORTED (premise holds on at least one of ColonDB / ETIS)'
    print(f"\nPre-declared reading (record 2026-11-16 a): small-lesion premise of H1 / H2 is {out['reading']}")
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
