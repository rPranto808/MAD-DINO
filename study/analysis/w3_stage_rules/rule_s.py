"""Rule S of DRAFT Amendment 2026-11-07 (W3), section 5, applied exactly as written (written and tested 2026-11-07,
before any Stage-1 result existed). Development sets only; never reads a locked set.

usage: python -I rule_s.py <results_history> --candidate dino_hr_aug [--rerun dino_aug_r] [--json out.json]

PASS iff (i) M >= +1.0, (ii) M(s) > 0 in >= 4 of 5 seeds, (iii) min_t D_t > -1.0, (iv) D(Kvasir test) >= -0.5 and
D(BUSI test) >= -0.5, (v) D(CVC-ClinicDB-dev) >= -1.0, (vi) all 10 candidate runs and all 10 W2 runs complete.
KILL iff M <= 0. INCONCLUSIVE otherwise. Delta = candidate - W2 (`dino_aug`), DSC x 100, paired by seed;
t in T = {CVC-ColonDB, ETIS, STU}; M = mean_t D_t; M(s) = mean_t Delta(s, t).
Control (Stage 1): |macro_T(W2 rerun, seed 42) - macro_T(W2, seed 42)| > 1.0 -> the stage is UNRELIABLE (nothing carried
forward until the cause is found). Everything else printed here is reported, never used to decide."""
import argparse, json, os, statistics as st, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w3_lib import (B1_VARIANT, P3_HISTORY, SEEDS, T_RULE, dsc, load_runs)

W2 = 'dino_aug'
ALL_TARGETS = ('CVC-ColonDB', 'ETIS', 'STU', 'CVC-ClinicDB-dev', 'CVC-300', 'Kvasir', 'BUSI')


def paired(runs_a, var_a, runs_b, var_b, target, seeds=SEEDS, b_variant_of_seed=None):
    """Per-seed DSC differences a - b on one target; None where a run or target is missing."""
    out = {}
    for s in seeds:
        va = dsc(runs_a, var_a, s, target)
        vb = dsc(runs_b, b_variant_of_seed[s] if b_variant_of_seed else var_b, s, target)
        out[s] = None if va is None or vb is None else va - vb
    return out


def rule_s(runs, cand):
    d = {t: paired(runs, cand, runs, W2, t) for t in ALL_TARGETS}
    complete = all(v is not None for t in ALL_TARGETS for v in d[t].values())
    if not complete:
        missing = sorted({(t, s) for t in ALL_TARGETS for s, v in d[t].items() if v is None})
        return dict(outcome='INCOMPLETE', complete=False, missing=missing)
    D = {t: st.mean(d[t].values()) for t in ALL_TARGETS}
    M = st.mean(D[t] for t in T_RULE)
    Ms = {s: st.mean(d[t][s] for t in T_RULE) for s in SEEDS}
    crit = {
        '(i) M >= +1.0': M >= 1.0,
        '(ii) M(s) > 0 in >= 4 of 5 seeds': sum(v > 0 for v in Ms.values()) >= 4,
        '(iii) min_t D_t > -1.0': min(D[t] for t in T_RULE) > -1.0,
        '(iv) Kvasir test and BUSI test >= -0.5': D['Kvasir'] >= -0.5 and D['BUSI'] >= -0.5,
        '(v) CVC-ClinicDB-dev >= -1.0': D['CVC-ClinicDB-dev'] >= -1.0,
        '(vi) all runs complete': True,
    }
    outcome = 'PASS' if all(crit.values()) else ('KILL' if M <= 0 else 'INCONCLUSIVE')
    return dict(outcome=outcome, complete=True, M=M, M_per_seed=Ms, D=D, per_seed=d, criteria=crit)


def control(runs, rerun):
    """Stage-1 control: W2 rerun (seed 42) vs the original W2 seed 42, macro over T."""
    vals = {}
    for v in (rerun, W2):
        x = [dsc(runs, v, 42, t) for t in T_RULE]
        vals[v] = None if any(a is None for a in x) else st.mean(x)
    if None in vals.values():
        return dict(outcome='INCOMPLETE', values=vals)
    diff = vals[rerun] - vals[W2]
    return dict(outcome='UNRELIABLE' if abs(diff) > 1.0 else 'OK', diff=diff, values=vals)


def report_vs(runs, cand, p3_runs):
    """Reported only: the candidate vs W1 (dino) and, from the local P3 history, vs MADGNet and B1."""
    rows = {}
    for t in ALL_TARGETS:
        r = dict(vs_W1=paired(runs, cand, runs, 'dino', t))
        if p3_runs is not None:
            r['vs_MADGNet'] = paired(runs, cand, p3_runs, 'madgnet', t)
            r['vs_B1'] = paired(runs, cand, p3_runs, None, t, b_variant_of_seed=B1_VARIANT)
        rows[t] = {k: (None if any(v is None for v in x.values()) else (st.mean(x.values()), sum(v > 0 for v in x.values())))
                   for k, x in r.items()}
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('history')
    ap.add_argument('--candidate', required=True)
    ap.add_argument('--rerun', default=None)
    ap.add_argument('--p3', default=P3_HISTORY)
    ap.add_argument('--json', default=None)
    a = ap.parse_args(argv)
    runs = load_runs(a.history)
    res = dict(candidate=a.candidate, rule_s=rule_s(runs, a.candidate))
    if a.rerun:
        res['control'] = control(runs, a.rerun)
    p3 = load_runs(a.p3) if a.p3 and os.path.isdir(a.p3) else None
    res['reported'] = report_vs(runs, a.candidate, p3)
    r = res['rule_s']
    print(f'RULE S for {a.candidate} vs W2 ({W2}), development sets, paired by seed (DSC x 100)')
    if not r['complete']:
        print(f"  INCOMPLETE: missing {r['missing'][:10]}")
    else:
        print('  D_t: ' + ', '.join(f'{t} {r["D"][t]:+.2f}' for t in r['D']))
        print(f"  M = {r['M']:+.3f}; M(s): " + ', '.join(f'{s} {v:+.2f}' for s, v in r['M_per_seed'].items()))
        for k, v in r['criteria'].items():
            print(f"  {'yes' if v else 'NO '}  {k}")
        print(f"  OUTCOME: {r['outcome']}")
    if 'control' in res:
        c = res['control']
        print(f"CONTROL (W2 rerun {a.rerun}, seed 42, macro over {list(T_RULE)}): {c['outcome']}"
              + (f" (difference {c['diff']:+.2f}; threshold 1.0)" if 'diff' in c else ''))
    print('REPORTED ONLY (mean paired difference, seeds > 0 of 5):')
    for t, row in res['reported'].items():
        print(f'  {t:17s} ' + ' | '.join(f"{k} {'n/a' if v is None else f'{v[0]:+.2f} ({v[1]}/5)'}" for k, v in row.items()))
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1, default=str)
    return res


if __name__ == '__main__':
    main()
