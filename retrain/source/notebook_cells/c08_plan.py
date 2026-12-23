# ======================================================================================================================
# [4] EXPERIMENT PLAN AND DATASET VALIDATION
# ======================================================================================================================
import hashlib, copy
DEVIATIONS = M.apply_protocol(PROTOCOL_OVERRIDES)            # checks the keys; lists what differs from the study
if EPOCHS is not None:
    DEVIATIONS = DEVIATIONS + ['epochs']
INPUT_ROOT = '/kaggle/input'
FD_MANIFEST_SHA256 = '2ed6089d04b0809adf11cd44b6132d9ce6e4a80bf296a4b1628940cceb75b138'   # prepared fundus package


def find_folders(name, depth=6):
    """Folders called `name` up to `depth` levels below /kaggle/input."""
    hits = []
    for k in range(1, depth + 1):
        hits += glob.glob(os.path.join(INPUT_ROOT, *['*'] * k, name))
    return sorted({h for h in hits if os.path.isdir(h)})


def auto_root(value, folder, parent=False):
    if value:
        return value
    if not M.ON_KAGGLE:
        return ''
    hits = find_folders(folder)
    if len(hits) > 1:
        raise RuntimeError(f'{len(hits)} folders named {folder} are attached ({hits[:3]}): set the root by hand in cell [1]')
    return (os.path.dirname(hits[0]) if parent else hits[0]) if hits else ''


ROOTS = dict(SEEN=auto_root(SEEN_ROOT, 'WavDisNet_v5_SEEN'), UNSEEN=auto_root(UNSEEN_ROOT, 'WavDisNet_v5_UNSEEN'),
             FUNDUS=auto_root(FUNDUS_ROOT, 'WavDisNet_W6_fundus'),
             LOCKED=LOCKED_ROOT or auto_root('', 'PolypGen_locked', parent=True) or auto_root('', 'BUSBRA_locked', parent=True))

# ---------------------------------------------------------------- source and targets
if EXPERIMENT == 'custom':
    SOURCE_SPEC = dict(custom=dict(CUSTOM_SOURCE, kind='seen'))
    TARGET_SPECS = [dict(custom=dict(t, kind='unseen'), splits='test', role='unseen') for t in CUSTOM_TARGETS]
    TITLE = f"Custom: {CUSTOM_SOURCE['name']} -> {', '.join(t['name'] for t in CUSTOM_TARGETS) or '(no targets)'}"
elif EXPERIMENT in M.PRESETS:
    _p = M.PRESETS[EXPERIMENT]
    SOURCE_SPEC, TITLE = dict(_p['source']), _p['title']
    TARGET_SPECS = [dict(t) for t in _p['targets']] + ([dict(t) for t in _p['locked']] if INCLUDE_LOCKED_SETS else [])
else:
    raise ValueError(f"EXPERIMENT must be one of {list(M.PRESETS) + ['custom']}, got {EXPERIMENT!r}")
_need = {s.get('root') for s in [SOURCE_SPEC] + TARGET_SPECS if s.get('root')}
_missing_roots = sorted(r for r in _need if not ROOTS.get(r))
if _missing_roots:
    raise RuntimeError(f'{TITLE}: no folder for {_missing_roots}. Attach the dataset(s) or set '
                       + ', '.join(f'{r}_ROOT' for r in _missing_roots) + ' in cell [1].')
print('Experiment:', TITLE)
print('Roots     :', {k: v for k, v in ROOTS.items() if k in _need})

# ---------------------------------------------------------------- validation (the same function the runs use)
os.makedirs(os.path.join(OUTPUT_DIR, 'dataset_validation'), exist_ok=True)
VALIDATION, _all_fails = [], []
for _spec, _is_src in [(SOURCE_SPEC, True)] + [(t, False) for t in TARGET_SPECS]:
    _path, _prof, _name, _splits, _role, _excl = M.resolve_dataset(_spec, ROOTS)
    _recs, _rows, _fails = M.validate_dataset(_path, _prof, 'train' if (_is_src and MODE == 'train') else 'evaluate',
                                              strict=STRICT_SPLITS)
    _n = ({sp: len(v) for sp, v in _recs.items()} if _recs else {})
    if _recs and _splits == 'all':
        _n = {'all (development target)': sum(_n.values())}
    VALIDATION.append(dict(dataset=_name, role='source' if _is_src else _role, path=_path,
                           checks_passed=sum(r['result'] == 'PASS' for r in _rows), checks_failed=len(_fails),
                           images=_n, status='PASS' if not _fails else 'FAIL'))
    json.dump(dict(dataset=_name, path=_path, checks=_rows, profile={k: v for k, v in _prof.items() if k != 'notes'},
                   notes=_prof.get('notes', [])),
              open(os.path.join(OUTPUT_DIR, 'dataset_validation', f"{_name.replace('/', '_')}.json"), 'w'), indent=1,
              default=str)
    for _f in _fails:
        _all_fails.append(f'{_name}: {_f}')
    for _r in _rows:
        if _r['result'] != 'PASS':
            print(f"  {_name:18s} {_r['result']:4s} {_r['check']}: {_r['detail']}")
display(pd.DataFrame(VALIDATION))

# fundus package: every file must be the prepared one (the study's fundus notebook checked the same manifest)
if 'FUNDUS' in _need and STRICT_SPLITS:
    _mp = os.path.join(ROOTS['FUNDUS'], 'manifest.json')
    if not os.path.isfile(_mp):
        _all_fails.append(f'fundus package: no manifest.json in {ROOTS["FUNDUS"]}')
    elif hashlib.sha256(open(_mp, 'rb').read()).hexdigest() != FD_MANIFEST_SHA256:
        _all_fails.append('fundus package: manifest.json is not the prepared package')
    else:
        _man = json.load(open(_mp))
        _bad = [k for k, h in _man['files'].items() if k != 'manifest.json' and (
            not os.path.isfile(os.path.join(ROOTS['FUNDUS'], k)) or
            hashlib.sha256(open(os.path.join(ROOTS['FUNDUS'], k), 'rb').read()).hexdigest() != h)]
        print(f"Fundus package: {len(_man['files'])} files checked against the manifest, {len(_bad)} differ")
        if _bad:
            _all_fails.append(f'fundus package: {len(_bad)} file(s) missing or changed, e.g. {_bad[:3]}')
if _all_fails:
    raise RuntimeError('Dataset validation failed:\n  - ' + '\n  - '.join(_all_fails))

SOURCE_NAME = VALIDATION[0]['dataset']
DEBUG = dict(epochs=1, max_steps=4, max_eval_images=8) if SMOKE_TEST else None
EXPERIMENT_CONFIG = dict(
    mode=MODE, experiment=EXPERIMENT, title=TITLE, seeds=list(SEEDS), source=SOURCE_SPEC, targets=TARGET_SPECS, roots=ROOTS,
    include_locked_sets=INCLUDE_LOCKED_SETS, protocol=dict(M.PROTOCOL, **PROTOCOL_OVERRIDES), protocol_overrides=PROTOCOL_OVERRIDES,
    protocol_deviations=DEVIATIONS, epochs_override=EPOCHS, strict_splits=STRICT_SPLITS, smoke_test=SMOKE_TEST, debug=DEBUG,
    checkpoints=[c for c in CHECKPOINTS if c], output_dir=OUTPUT_DIR, gpus=GPU_LIST, session_limit_hours=SESSION_LIMIT_HOURS,
    module_version=M.MODULE_VERSION, source_pipeline=M.SOURCE_PIPELINE_SHA256, validation=VALIDATION,
    created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
json.dump(EXPERIMENT_CONFIG, open(os.path.join(OUTPUT_DIR, 'experiment_config.json'), 'w'), indent=1, default=str)
if DEVIATIONS:
    print(f'MODIFIED PROTOCOL: {DEVIATIONS} differ from the study. These runs are reported, but not compared as a reproduction.')
if SMOKE_TEST:
    print('SMOKE TEST: 1 epoch x 4 steps, 8 images per evaluation set. The numbers are not results.')
print('[4] Experiment plan and datasets ....... PASS')
