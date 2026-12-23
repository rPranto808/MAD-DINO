"""Development CIs for C2 (plan record 2026-11-08 m; declared before computing). Reported only, never a decision.
Two-level percentile bootstrap (10,000 draws, seed 2026): seeds, then units (`group` of the per-image file where present,
else images); per-unit paired difference. Point estimate = paired difference of dataset means (as rule S).
usage: python -I dev_ci.py <W results_history> [--json out.json]"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w3_lib import B1_VARIANT, P3_HISTORY, SEEDS, fnum, load_runs, per_image

TARGETS = ('CVC-ColonDB', 'ETIS', 'STU', 'CVC-ClinicDB-dev', 'CVC-300', 'Kvasir', 'BUSI')
CAND = 'dino_lora_aug'


def unit_diffs(cand_runs, ref_runs, ref_variant_of_seed, target):
    """(seeds x units) matrix of per-unit mean paired differences (DSC x 100) and the dataset-mean point estimate."""
    rows_c = {s: per_image(cand_runs, CAND, s, target) for s in SEEDS}
    rows_r = {s: per_image(ref_runs, ref_variant_of_seed(s), s, target) for s in SEEDS}
    ids = sorted(rows_c[SEEDS[0]])
    for s in SEEDS:
        assert set(rows_c[s]) == set(ids) == set(rows_r[s]), (target, s)
    grp = {i: (rows_c[SEEDS[0]][i].get('group') or i) for i in ids}
    units = sorted(set(grp.values()))
    idx = {u: [i for i in ids if grp[i] == u] for u in units}
    mat = np.array([[np.mean([100 * (fnum(rows_c[s][i]['DSC']) - fnum(rows_r[s][i]['DSC'])) for i in idx[u]]) for u in units]
                    for s in SEEDS])
    point = float(np.mean([100 * (np.mean([fnum(rows_c[s][i]['DSC']) for i in ids])
                                  - np.mean([fnum(rows_r[s][i]['DSC']) for i in ids])) for s in SEEDS]))
    return mat, point, len(units), len(ids)


def boot(mat, draws=10_000, seed=2026):
    rng = np.random.default_rng(seed)
    S, U = mat.shape
    out = np.empty(draws)
    for b in range(draws):
        si = rng.integers(0, S, S)
        ui = rng.integers(0, U, U)
        out[b] = mat[np.ix_(si, ui)].mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('history')
    ap.add_argument('--json', default=None)
    a = ap.parse_args(argv)
    w, p3 = load_runs(a.history), load_runs(P3_HISTORY)
    refs = {'MADGNet': (p3, lambda s: 'madgnet'), 'B1': (p3, lambda s: B1_VARIANT[s]), 'W2': (w, lambda s: 'dino_aug')}
    res = {}
    print('C2 (dino_lora_aug) - reference, DSC x 100: point [95 % two-level bootstrap CI] (units / images); DEVELOPMENT, reported only')
    for t in TARGETS:
        res[t] = {}
        cells = []
        for name, (runs, vf) in refs.items():
            mat, point, nu, ni = unit_diffs(w, runs, vf, t)
            lo, hi = boot(mat)
            res[t][name] = dict(point=point, ci=[lo, hi], units=nu, images=ni)
            cells.append(f'{name} {point:+5.2f} [{lo:+5.2f}, {hi:+5.2f}]')
        print(f"  {t:17s} ({res[t]['MADGNet']['units']} / {res[t]['MADGNet']['images']}): " + ' | '.join(cells))
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)
    return res


if __name__ == '__main__':
    main()
