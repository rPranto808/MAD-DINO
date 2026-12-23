"""Rule S for DRAFT Amendment 2026-11-16 (W4), Stage A: rule S of 2026-11-07 UNCHANGED (the functions of
w3_stage_rules/rule_s.py are used as they are), with the reference arm W3- (`dino_lora`, W-S4) instead of W2.
Written and tested on 2026-11-16, before any W-S5 result existed. Development sets only; never reads a locked set.

usage: python -I rule_s_w4.py <results_history holding the W-S4 and W-S5 runs> --candidate dino_lclora|dino_lora_hr
                              [--rerun dino_lora_r] [--json out.json]

PASS iff (i) M >= +1.0, (ii) M(s) > 0 in >= 4 of 5 seeds, (iii) min_t D_t > -1.0, (iv) D(Kvasir test) >= -0.5 and
D(BUSI test) >= -0.5, (v) D(CVC-ClinicDB-dev) >= -1.0, (vi) all 10 candidate runs and all 10 W3- runs complete.
FAIL (printed as KILL by rule S) iff M <= 0. INCONCLUSIVE otherwise. Delta = candidate - W3-, DSC x 100, paired by seed;
T = {CVC-ColonDB, ETIS, STU}; M = mean_t D_t.
Control A0: |macro_T(dino_lora_r, seed 42) - macro_T(dino_lora, seed 42)| > 1.0 -> the session is UNRELIABLE and no
verdict is given. A PASS is development evidence only (two candidates, no multiplicity correction; record 2026-11-16 a)."""
import argparse, json, os, statistics as st, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'w3_stage_rules'))
import rule_s as RS
from w3_lib import SEEDS, T_RULE, load_runs

REFERENCE = 'dino_lora'
RS.W2 = REFERENCE                      # the only change: the reference arm of rule S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('history')
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--rerun', default=None)
    ap.add_argument('--json', default=None)
    a = ap.parse_args(argv)
    if a.candidate == REFERENCE:
        raise SystemExit('the candidate is the reference arm')
    runs = load_runs(a.history)
    res = dict(candidate=a.candidate, reference=REFERENCE, rule_s=RS.rule_s(runs, a.candidate))
    if a.rerun:
        res['control'] = RS.control(runs, a.rerun)
    r = res['rule_s']
    print(f'RULE S (W4, record 2026-11-16 a) for {a.candidate} vs W3- ({REFERENCE}), development sets, paired by seed (DSC x 100)')
    if not r['complete']:
        print(f"  INCOMPLETE: missing {r['missing'][:10]}")
    else:
        print('  D_t: ' + ', '.join(f'{t} {r["D"][t]:+.2f}' for t in r['D']))
        print(f"  M = {r['M']:+.3f}; M(s): " + ', '.join(f'{s} {v:+.2f}' for s, v in r['M_per_seed'].items()))
        for t in RS.ALL_TARGETS:
            d = r['per_seed'][t]
            print(f"    {t:17s} per seed " + ' '.join(f'{d[s]:+.2f}' for s in SEEDS) + f"  ({sum(v > 0 for v in d.values())}/5 > 0)")
        for k, v in r['criteria'].items():
            print(f"  {'yes' if v else 'NO '}  {k}")
        print(f"  OUTCOME: {'FAIL' if r['outcome'] == 'KILL' else r['outcome']}  (development evidence only)")
    if 'control' in res:
        c = res['control']
        print(f"CONTROL A0 ({a.rerun} vs {REFERENCE}, seed 42, macro over {list(T_RULE)}): {c['outcome']}"
              + (f" (difference {c['diff']:+.2f}; threshold 1.0)" if 'diff' in c else ''))
        if c['outcome'] != 'OK':
            print('  -> no verdict is given for this session (record 2026-11-16 a)')
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1, default=str)
    return res


if __name__ == '__main__':
    main()
