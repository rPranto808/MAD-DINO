"""Development CIs for the W4 Stage-A arms against W3- (plan record 2026-11-16 a, pre-declared; record 2026-11-17 a, point 4).
Reported only, never a decision. Same engine and settings as record 2026-11-08 m (w3_stage_rules/dev_ci.py: two-level
percentile bootstrap, 10,000 draws, seed 2026, units = `group` where present, else images; point = paired difference of
dataset means, averaged over the five seeds).
usage: python -I ws5_dev_ci.py <results_history holding the W-S4 and W-S5 runs> [--json out.json]"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w3_stage_rules'))
import dev_ci  # noqa: E402
from w3_lib import load_runs  # noqa: E402

COMPARISONS = (('LC - W3-', 'dino_lclora', 'dino_lora'), ('NG - W3-', 'dino_lora_hr', 'dino_lora'),
               ('C2 - C2- (check: record 2026-11-08 u)', 'dino_lora_aug', 'dino_lora'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('history')
    ap.add_argument('--json', default=None)
    a = ap.parse_args(argv)
    runs = load_runs(a.history)
    res, lines = {}, ['W4 Stage A, DSC x 100: point [95 % two-level bootstrap CI] (units / images); DEVELOPMENT, reported only']
    for t in dev_ci.TARGETS:
        res[t], cells = {}, []
        for name, cand, ref in COMPARISONS:
            dev_ci.CAND = cand
            mat, point, nu, ni = dev_ci.unit_diffs(runs, runs, lambda s, r=ref: r, t)
            lo, hi = dev_ci.boot(mat)
            res[t][name] = dict(point=point, ci=[lo, hi], units=nu, images=ni)
            cells.append(f'{name} {point:+5.2f} [{lo:+5.2f}, {hi:+5.2f}]')
        lines.append(f"  {t:17s} ({nu} / {ni}): " + ' | '.join(cells))
    print('\n'.join(lines))
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)
        open(os.path.splitext(a.json)[0] + '.txt', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    return res


if __name__ == '__main__':
    main()
