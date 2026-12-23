# ======================================================================================================================
# [7] RESULTS: PER IMAGE, PER DATASET, SEEN AND UNSEEN
# ======================================================================================================================
RES_DIR = os.path.join(OUTPUT_DIR, 'results')
os.makedirs(RES_DIR, exist_ok=True)
RESULTS = M.collect_results(OUTPUT_DIR)
if RESULTS.empty:
    raise RuntimeError('no finished run or evaluation in OUTPUT_DIR: see the run table above')
RESULTS = RESULTS[RESULTS.source == SOURCE_NAME] if MODE == 'train' else RESULTS
RESULTS.to_csv(os.path.join(RES_DIR, 'per_run_results.csv'), index=False)

# every image of every evaluated dataset
_frames = []
for _base in ('runs', 'evaluations'):
    for _f in glob.glob(os.path.join(OUTPUT_DIR, _base, '*', 'run_summary.json')):
        _s = json.load(open(_f))
        for _e in _s['evaluations']:
            _d = pd.read_csv(os.path.join(OUTPUT_DIR, _e['dir'], 'tables', 'per_image_metrics.csv'), dtype={'id': str})
            _d.insert(0, 'dataset', _e['dataset']); _d.insert(0, 'seed', _s['seed']); _d.insert(0, 'run_id', _s['run_id'])
            _d.insert(0, 'origin', _s['mode'])
            _frames.append(_d)
PER_IMAGE = pd.concat(_frames, ignore_index=True)
PER_IMAGE.to_csv(os.path.join(RES_DIR, 'per_image_metrics_all.csv'), index=False)

SUMMARY = M.summary_table(RESULTS)
SUMMARY.to_csv(os.path.join(RES_DIR, 'summary_by_dataset.csv'), index=False)
print(f'{len(RESULTS)} (run, dataset) results from {RESULTS.run_id.nunique()} run(s); {len(PER_IMAGE):,} per-image rows')
print('\nMean ± SD over seeds (DSC, IoU, precision, recall, specificity, MAE x 100; HD95, ASD in pixels):')
display(SUMMARY)

# consolidated seen / unseen table (DSC and IoU x 100)
_order = {'seen (in-domain test)': 0, 'development': 1, 'unseen': 2, 'locked': 3}
_rows = []
for (_o, _src, _ds, _role), _g in RESULTS.groupby(['origin', 'source', 'dataset', 'role'], sort=False):
    _rows.append(dict(origin=_o, source=_src, dataset=_ds, role=_role, seeds=len(_g), images=int(_g.n_images.iloc[0]),
                      DSC=100 * _g.DSC.mean(), DSC_sd=100 * _g.DSC.std(ddof=1) if len(_g) > 1 else float('nan'),
                      IoU=100 * _g.IoU.mean(), HD95=_g.HD95.mean(), sort=_order.get(_role, 9)))
SEEN_UNSEEN = pd.DataFrame(_rows).sort_values(['origin', 'sort']).drop(columns='sort')
_un = RESULTS[RESULTS.role == 'unseen']
if len(_un):
    _macro = _un.groupby('seed').DSC.mean() * 100
    SEEN_UNSEEN = pd.concat([SEEN_UNSEEN, pd.DataFrame([dict(
        origin=RESULTS.origin.iloc[0], source=SOURCE_NAME, dataset='average of the unseen targets', role='unseen (macro)',
        seeds=len(_macro), images=int(_un.groupby('dataset').n_images.first().sum()), DSC=_macro.mean(),
        DSC_sd=_macro.std(ddof=1) if len(_macro) > 1 else float('nan'), IoU=100 * _un.groupby('seed').IoU.mean().mean(),
        HD95=_un.groupby('seed').HD95.mean().mean())])], ignore_index=True)
SEEN_UNSEEN.to_csv(os.path.join(RES_DIR, 'seen_unseen_table.csv'), index=False)
print('\nSeen-domain and unseen-domain performance (DSC and IoU x 100, HD95 in pixels):')
display(SEEN_UNSEEN.round(2))
json.dump(dict(per_dataset=SUMMARY.to_dict('records'), seen_unseen=SEEN_UNSEEN.round(4).to_dict('records')),
          open(os.path.join(RES_DIR, 'results_summary.json'), 'w'), indent=1, default=str)
print('[7] Results ............................ DONE')
