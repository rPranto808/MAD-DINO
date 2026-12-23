# ======================================================================================================================
# [8] COMPARISON WITH THE RECORDED RESULTS AND DISCREPANCY INVESTIGATION
# ======================================================================================================================
REFERENCE = json.load(open('reference_results.json'))
COMPARISON = M.compare_with_reference(RESULTS, REFERENCE['results'])
COMPARISON.to_csv(os.path.join(RES_DIR, 'reproduction_comparison.csv'), index=False)
print('Original (recorded) vs reproduced seed-mean DSC x 100:')
display(COMPARISON)
_counts = COMPARISON.status.value_counts().to_dict()
print('Status counts:', _counts)

# ---------------------------------------------------------------- evidence for every row that is not EXACT
INVESTIGATION = []
_env_now = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None,
                gpu=GPU_INFO[0]['name'] if GPU_INFO else 'cpu')
for _, _r in COMPARISON.iterrows():
    if _r.status in ('EXACT', 'TEST ONLY', 'NO REFERENCE'):
        continue
    _ref = REFERENCE['results'][_r.source][_r.dataset]
    _g = RESULTS[(RESULTS.origin == _r.origin) & (RESULTS.source == _r.source) & (RESULTS.dataset == _r.dataset)]
    _seed_rows = []
    for _seed in sorted(_g.seed):
        _row = _g[_g.seed == _seed].iloc[0]
        _tr_ref = REFERENCE['training'].get(_r.source, {}).get(str(_seed), {})
        _vm = os.path.join(OUTPUT_DIR, 'runs', _row.run_id, 'validation_metrics.json')
        _vmj = json.load(open(_vm)) if os.path.isfile(_vm) else {}
        _seed_rows.append(dict(seed=_seed, recorded_DSC=100 * _ref['per_seed'][str(_seed)]['DSC'] if str(_seed) in _ref['per_seed'] else None,
                               reproduced_DSC=100 * _row.DSC_ref, images=_row.n_ref, recorded_images=_ref['n_images'],
                               recorded_best_epoch=_tr_ref.get('best_epoch'), reproduced_best_epoch=_vmj.get('best_epoch'),
                               recorded_best_val_DSC=_tr_ref.get('best_val_dsc'),
                               reproduced_best_val_DSC=(_vmj.get('recorded') or {}).get('val_dsc')))
    _sr = pd.DataFrame(_seed_rows)
    _sr['difference'] = _sr.reproduced_DSC - _sr.recorded_DSC
    _env_ref = REFERENCE['environment'].get(_r.source, {})
    _env_diff = {k: (_env_ref.get(k), _env_now.get(k)) for k in ('python', 'torch', 'cuda', 'cudnn', 'gpu')
                 if str(_env_ref.get(k)) != str(_env_now.get(k))}
    _notes = []
    if (_sr.images != _sr.recorded_images).any():
        _notes.append('IMAGE COUNT differs from the recorded one: the data are not the study data')
    if _env_diff:
        _notes.append(f'software / GPU differ from the study: {_env_diff}')
    if _r.origin == 'train':
        _notes.append('retrained: GPU training is not bit-deterministic, so per-seed values are new draws; compare the seed '
                      'means and the recorded seed range')
    if _r.origin == 'evaluate':
        _notes.append('original checkpoint(s) re-evaluated: differences can only come from the data, the evaluation code '
                      'or the software / GPU (inference is deterministic on the same setup)')
    INVESTIGATION.append(dict(source=_r.source, dataset=_r.dataset, status=_r.status, per_seed=_sr.round(4).to_dict('records'),
                              environment_differences=_env_diff, notes=_notes))
    print(f"\n--- {_r.source} -> {_r.dataset}: {_r.status} (difference {_r.difference:+.2f}, tolerance {_r.tolerance:.2f}) ---")
    display(_sr.round(3))
    for _n in _notes:
        print('  *', _n)
json.dump(dict(comparison=COMPARISON.to_dict('records'), investigation=INVESTIGATION, environment_now=_env_now),
          open(os.path.join(RES_DIR, 'reproduction_investigation.json'), 'w'), indent=1, default=str)

_n_ref = sum(_counts.get(k, 0) for k in ('EXACT', 'CLOSE', 'DIFFERENT'))
VERDICT = (f"{_counts.get('EXACT', 0)} EXACT, {_counts.get('CLOSE', 0)} CLOSE, {_counts.get('DIFFERENT', 0)} DIFFERENT "
           f"of {_n_ref} recorded (source, dataset) pairs measured in this session"
           + (f"; {_counts.get('NO REFERENCE', 0)} without a recorded result (unverified)" if _counts.get('NO REFERENCE') else '')
           + (f"; {_counts.get('TEST ONLY', 0)} test-only (not compared)" if _counts.get('TEST ONLY') else ''))
print('\nVERDICT:', VERDICT)
print('[8] Comparison ......................... DONE')
