# ======================================================================================================================
# [11] EXPORT: REPRODUCTION REPORT AND RESULTS ZIP
# ======================================================================================================================
import zipfile


def _md_table(df):
    if df is None or len(df) == 0:
        return '_none_\n'
    cols = list(df.columns)
    out = '| ' + ' | '.join(map(str, cols)) + ' |\n|' + '---|' * len(cols) + '\n'
    for _, r in df.iterrows():
        out += '| ' + ' | '.join(str(r[c]) for c in cols) + ' |\n'
    return out


_warn = []
for _f in glob.glob(os.path.join(OUTPUT_DIR, '*', '*', 'run_summary.json')):
    for _w in json.load(open(_f)).get('warnings', []):
        _warn.append(f'{os.path.basename(os.path.dirname(_f))}: {_w}')
REPORT = f"""# MAD-DINO reproduction report

* Experiment: **{TITLE}** (`EXPERIMENT = '{EXPERIMENT}'`, `MODE = '{MODE}'`), seeds {list(SEEDS)}
* Created: {datetime.datetime.now(datetime.timezone.utc).isoformat()} | module {M.MODULE_VERSION} | source pipeline {M.SOURCE_PIPELINE_SHA256}
* Protocol: {'the verified study protocol' if not DEVIATIONS else 'MODIFIED: ' + ', '.join(DEVIATIONS)}{' | SMOKE TEST (not results)' if SMOKE_TEST else ''}{' | TEST MODE with stand-ins (not results)' if M.STANDIN else ''}
* Environment: Python {platform.python_version()}, torch {torch.__version__}, CUDA {torch.version.cuda}, GPUs {[g['name'] for g in GPU_INFO] or 'none'}
* External code: {json.dumps(EXTERNAL)}

## Verdict
{VERDICT}

Statuses: EXACT = original checkpoints re-evaluated, every seed within 0.01 DSC points; CLOSE = retrained, seed-mean
difference within the tolerance; DIFFERENT = outside it (see the investigation); NO REFERENCE = no recorded result
(unverified); TEST ONLY = smoke / stand-in / modified runs (not compared).

## Comparison with the recorded results (DSC x 100)
{_md_table(COMPARISON)}
## Seen and unseen performance (DSC, IoU x 100; HD95 px)
{_md_table(SEEN_UNSEEN.round(2))}
## Mean ± SD over seeds, every metric
{_md_table(SUMMARY)}
## Runs
{_md_table(RUN_TABLE.drop(columns=['log']))}
## Runtime and efficiency
{_md_table(RUNTIME) if len(RUNTIME) else '_no training run in this session_'}
## Warnings
{chr(10).join('* ' + w for w in _warn) or '_none_'}

## Files
`experiment_config.json`, `environment.json`, `pip_freeze.txt`, `model_self_checks.json`, `dataset_validation/`,
`results/` (per-run, per-image, summary, seen/unseen, comparison, investigation), `figures/`, and per run `runs/<run>/`
(config.json, dataset_validation.json, dataset_manifest.json, training_log.csv, epoch_metrics.csv,
validation_metrics.json, test_metrics.json, tables/, predictions/, predictions_mask/, figures/, timing.json, run_summary.json).
"""
open(os.path.join(OUTPUT_DIR, 'REPRODUCTION_REPORT.md'), 'w', encoding='utf-8').write(REPORT)

ZIP_PATH = os.path.join(os.path.dirname(os.path.abspath(OUTPUT_DIR)), 'mad_dino_results.zip')
_n = 0
with zipfile.ZipFile(ZIP_PATH, 'w', zipfile.ZIP_DEFLATED) as _z:
    for _root, _dirs, _files in os.walk(OUTPUT_DIR):
        for _fn in _files:
            if _fn.endswith('.pth') and not (EXPORT_CHECKPOINTS and _fn == 'best_model.pth'):
                continue
            _p = os.path.join(_root, _fn)
            _z.write(_p, os.path.relpath(_p, os.path.dirname(os.path.abspath(OUTPUT_DIR))))
            _n += 1
print(f'REPRODUCTION_REPORT.md written; {_n} files packed into {ZIP_PATH} ({os.path.getsize(ZIP_PATH) / 1e6:.1f} MB)')
display(Markdown(REPORT))
print(f'[11] Export ............................ DONE  (session {session_hours():.2f} h)')
