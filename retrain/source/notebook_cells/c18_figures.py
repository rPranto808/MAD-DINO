# ======================================================================================================================
# [9] FIGURES
# ======================================================================================================================
import matplotlib
import matplotlib.pyplot as plt
FIG_DIR = os.path.join(OUTPUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'savefig.dpi': 200, 'savefig.bbox': 'tight'})

# ---------------------------------------------------------------- training and validation curves of every seed
_runs = sorted(d for d in glob.glob(os.path.join(OUTPUT_DIR, 'runs', f'{SOURCE_NAME}__dino_lora__seed*'))
               if os.path.isfile(os.path.join(d, 'epoch_metrics.csv')))
if _runs:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for _d in _runs:
        _em = pd.read_csv(os.path.join(_d, 'epoch_metrics.csv'))
        _seed = _d.rsplit('seed', 1)[1]
        _l, = ax[0].plot(_em.epoch, _em.train_loss, lw=1, label=f'seed {_seed}')
        ax[1].plot(_em.epoch, _em.val_loss, lw=1, color=_l.get_color())
        ax[2].plot(_em.epoch, 100 * _em.val_dsc, lw=1, color=_l.get_color())
        _vm = os.path.join(_d, 'validation_metrics.json')
        if os.path.isfile(_vm):
            ax[2].axvline(json.load(open(_vm))['best_epoch'], color=_l.get_color(), ls='--', lw=0.7)
    for _a, _t in zip(ax, ('training loss', 'validation loss', 'validation DSC x 100')):
        _a.set_xlabel('epoch'); _a.set_title(_t)
    ax[0].legend(fontsize=7)
    fig.suptitle(f'MAD-DINO on {SOURCE_NAME}: training and validation curves (dashed: selected epoch)')
    fig.savefig(os.path.join(FIG_DIR, 'training_curves_all_seeds.png')); plt.show()

# ---------------------------------------------------------------- dataset DSC: reproduced vs recorded
_rows = []
for (_o, _src, _ds), _g in RESULTS.groupby(['origin', 'source', 'dataset'], sort=False):
    _ref = REFERENCE['results'].get(_src, {}).get(_ds)
    _rows.append(dict(dataset=_ds, mean=100 * _g.DSC_ref.mean(), sd=100 * _g.DSC_ref.std(ddof=1) if len(_g) > 1 else 0,
                      ref_mean=100 * _ref['mean_DSC'] if _ref else np.nan, ref_sd=100 * _ref['sd_DSC'] if _ref else np.nan))
_B = pd.DataFrame(_rows)
if len(_B):
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(_B)), 3.6))
    _x = np.arange(len(_B))
    ax.bar(_x - 0.18, _B['mean'], 0.36, yerr=_B['sd'], capsize=3, color='#1F4E79', label='reproduced (this session)')
    ax.bar(_x + 0.18, _B['ref_mean'], 0.36, yerr=_B['ref_sd'], capsize=3, color='#9DC3E6', label='recorded (study)')
    ax.set_xticks(_x); ax.set_xticklabels(_B.dataset, rotation=20, ha='right')
    ax.set_ylabel('DSC x 100 (mean ± SD over seeds)'); ax.set_ylim(max(0, np.nanmin(_B[['mean', 'ref_mean']].values) - 15), 100)
    ax.legend(fontsize=8); ax.set_title(f'MAD-DINO trained on {SOURCE_NAME}')
    fig.savefig(os.path.join(FIG_DIR, 'dataset_dsc_reproduced_vs_recorded.png')); plt.show()

# ---------------------------------------------------------------- qualitative panels (first seed, every evaluated dataset)
_first = sorted(glob.glob(os.path.join(OUTPUT_DIR, 'runs', f'{SOURCE_NAME}__dino_lora__seed*', 'run_summary.json')) +
                glob.glob(os.path.join(OUTPUT_DIR, 'evaluations', '*', 'run_summary.json')))[:1]
for _f in _first:
    for _e in json.load(open(_f))['evaluations']:
        _p = os.path.join(OUTPUT_DIR, _e['dir'], 'figures', 'qualitative_panels.png')
        if os.path.isfile(_p):
            display(Markdown(f"**{_e['dataset']}** ({_e['role']}): input | ground truth | MAD-DINO | probability | overlay"))
            display(IPImage(filename=_p, width=900))
print('[9] Figures ............................ DONE  ->', FIG_DIR)
