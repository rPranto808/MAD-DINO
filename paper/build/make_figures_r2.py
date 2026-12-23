"""R1 copy of make_figures.py (record 2026-12-20 i): nnU-Net drawn in neutral grey so that green is reserved for SAM-LoRA (Fig. 2); outputs *_r2.{pdf,png}.
Data figures for the paper (record 2026-12-02 c). Every mark comes from the recorded per-image files or from the re-run recorded
analyses in recomputed/ (identical to the recorded outputs, see recomputed/RERUN_REPORT.txt). Nothing is drawn by hand.

Figures (Elsevier widths: double column 190 mm; vector PDF + 600 dpi PNG; Arial 7-8 pt):
  fig_forest.pdf      paired differences with bootstrap intervals (a) MAD-DINO - MADGNet, all modalities; (b) nnU-Net contrasts
  fig_ecdf_heldout.pdf per-image DSC distribution on PolypGen and BUS-BRA, pooled over five runs, four models
  fig_runs.pdf        dataset DSC of every training run (seed stability), colonoscopy and breast ultrasound
Qualitative figures: run Thesis/thesis_build/fig_qualitative.py (pre-declared image selection, stored prediction maps).

usage: python -I make_figures.py   (after rerun_recorded.py and make_tables.py)
needs: numpy, matplotlib (CPU only)"""
import glob, json, math, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RC = os.path.join(HERE, 'recomputed')
FIG = os.path.join(HERE, '..', 'figures')
TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
KO = f'{TH}/kaggle_outputs'
REF = f'{KO}/w_e_2026-11-10/raw/results_history'
sys.path.insert(0, f'{TH}/v6_notebook_source/core_src')
import w3_compare as WC                                                    # noqa: E402

os.makedirs(FIG, exist_ok=True)
MM = 1 / 25.4
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'savefig.dpi': 600})
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
COL = {'MADGNet': '#2a78d6', 'MAD-DINO': '#eb6834', 'nnU-Net': '#8f8e8a', 'Frozen DINOv2': '#eda100'}   # validated, fixed order
LS = {'MADGNet': '-', 'MAD-DINO': '-', 'nnU-Net': '-.', 'Frozen DINOv2': ':'}
MK = {'MADGNet': 'o', 'MAD-DINO': 's', 'nnU-Net': '^', 'Frozen DINOv2': 'D'}


def J(name):
    return json.load(open(os.path.join(RC, name), encoding='utf-8'))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + '_r2.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(FIG, name + '_r2.png'), bbox_inches='tight')
    plt.close(fig)


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, length=3)


SU, W8B, SK, FD, HO = J('seen_unseen_stats.json'), J('w8b_analysis.json'), J('sk_rules_result.json'), J('fd_rules_result.json'), \
    J('heldout_maddino_vs_madgnet.json')

# ------------------------------------------------------------------ data (same construction as make_tables.py)
WC.ARM_VARIANT['NNU'] = lambda s: 'nnunet'
data = WC.Data(REF)
ROOTS = {1: f'{KO}/w8b_s1_100ep/raw', **{k: f'{KO}/w8b_s{k}/raw' for k in (2, 3, 4, 5)}}
LOCK_OF = {'Kvasir': 'PolypGen', 'BUSI': 'BUS-BRA'}
for k, root in ROOTS.items():
    for run in glob.glob(f'{root}/w8b_results/*__nnunet__rep{k}__*'):
        src = os.path.basename(run).split('__')[0]
        data.train[(src, 'nnunet', WC.SEEDS[k - 1])] = (run, f'session {k}')
        data.locked[LOCK_OF[src]][('nnunet', WC.SEEDS[k - 1])] = dict(dir=os.path.join(run, 'locked', LOCK_OF[src]))
ARM = {'MADGNet': 'MADGNet', 'nnU-Net': 'NNU', 'Frozen DINOv2': 'W1', 'MAD-DINO': 'W3-'}


def dsc(a, s, t):
    return np.array([WC.fnum(r['DSC']) for r in data.rows(ARM[a], s, t).values()])


# ------------------------------------------------------------------ Figure: forest plot
def su(label):
    return [x for x in SU['rows'] if x['target'] == label][0]['delta']


SEC = {s['name'][:5]: s for s in FD['secondary']}
rows_a = [  # (label, delta, ci, group)
    ('Kvasir-SEG test', su('Kvasir-SEG test'), 'seen'), ('BUSI test', su('BUSI test'), 'seen'),
    ('ISIC 2018 test', dict(value=SU['rows'][7]['delta']['value'], ci=SU['rows'][7]['delta']['ci']), 'seen-pre'),
    ('REFUGE test (OD+OC)/2', dict(value=SEC['FD-S3']['delta'], ci=SEC['FD-S3']['ci']), 'seen-pre'),
    ('CVC-300', su('CVC-300'), 'dev'), ('CVC-ColonDB', su('CVC-ColonDB'), 'dev'), ('ETIS-Larib', su('ETIS-Larib'), 'dev'),
    ('CVC-ClinicDB', su('CVC-ClinicDB'), 'dev'), ('STU', su('STU'), 'dev'),
    ('PolypGen', dict(value=HO['PolypGen']['delta'], ci=HO['PolypGen']['ci']), 'held'),
    ('BUS-BRA', dict(value=HO['BUS-BRA']['delta'], ci=HO['BUS-BRA']['ci']), 'held'),
    ('PH2 (SK-P1)', dict(value=SK['p1']['delta'], ci=SK['p1']['ci']), 'primary'),
    ('REFUGE external set', dict(value=FD['p1']['per_target']['REFUGEval']['delta'], ci=FD['p1']['per_target']['REFUGEval']['ci']), 'target'),
    ('Drishti-GS1', dict(value=FD['p1']['per_target']['DrishtiGS']['delta'], ci=FD['p1']['per_target']['DrishtiGS']['ci']), 'target'),
    ('RIM-ONE DL', dict(value=FD['p1']['per_target']['RIMONEDL']['delta'], ci=FD['p1']['per_target']['RIMONEDL']['ci']), 'target'),
    ('Fundus average (FD-P1)', dict(value=FD['p1']['delta'], ci=FD['p1']['ci']), 'primary')]
assert abs(SU['rows'][7]['delta']['value'] - [s for s in SK['secondary'] if s['metric'] == 'DSC'][0]['delta']) < 1e-12
GSTYLE = {'seen': dict(marker='o', mfc='white', label='Seen test split, descriptive'),
          'seen-pre': dict(marker='o', mfc=INK, label='Seen test split, pre-declared secondary'),
          'dev': dict(marker='o', mfc='white', label='Used during development, descriptive'),
          'held': dict(marker='s', mfc=INK, label='Held out, post hoc declared (97.5% CI)'),
          'primary': dict(marker='D', mfc=INK, label='Pre-declared primary test'),
          'target': dict(marker='D', mfc='white', label='Target of a pre-declared test')}
B = W8B['contrasts']
SETS9 = ['Kvasir', 'BUSI', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'STU', 'PolypGen', 'BUS-BRA']
LAB9 = ['Kvasir-SEG test', 'BUSI test', 'CVC-300', 'CVC-ColonDB', 'ETIS-Larib', 'CVC-ClinicDB', 'STU', 'PolypGen', 'BUS-BRA']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(190 * MM, 112 * MM), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
y = np.arange(len(rows_a))[::-1].astype(float)
for yi, (lab, d, g) in zip(y, rows_a):
    st = GSTYLE[g]
    ax1.plot(d['ci'], [yi, yi], color=INK, lw=0.9, solid_capstyle='butt')
    ax1.plot([d['value']], [yi], marker=st['marker'], ms=4.5, mfc=st['mfc'], mec=INK, mew=0.8, ls='none')
    ax1.text(38.5, yi, f'{d["value"]:+.2f}'.replace('-', '−'), va='center', ha='left', fontsize=6.5, color=MUTED)
ax1.axvline(0, color=MUTED, lw=0.6, ls='--')
ax1.set_yticks(y)
ax1.set_yticklabels([r[0] for r in rows_a])
ax1.set_xlim(-6, 38)
ax1.set_xlabel('DSC difference, MAD-DINO $-$ MADGNet (points)')
ax1.set_title('(a) MAD-DINO versus MADGNet', loc='left', fontweight='bold')
ax1.grid(axis='x', color=GRID, lw=0.4)
for yy in (y[3] - 0.5, y[8] - 0.5, y[10] - 0.5):
    ax1.axhline(yy, color=GRID, lw=0.5)
style(ax1)
seen_g = []
h1 = [Line2D([], [], marker=GSTYLE[g]['marker'], mfc=GSTYLE[g]['mfc'], mec=INK, color=INK, ls='none', ms=4.5, label=GSTYLE[g]['label'])
      for g in ('seen', 'seen-pre', 'held', 'primary', 'target')]
h1[0].set_label('Seen test split or development set, descriptive')
ax1.legend(handles=h1, loc='upper center', bbox_to_anchor=(0.42, -0.11), ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.0)

y2 = np.arange(len(SETS9))[::-1].astype(float)
for off, name, col, mk in ((0.17, 'MAD-DINO - nnU-Net', COL['MAD-DINO'], 's'), (-0.17, 'nnU-Net - MADGNet', COL['nnU-Net'], '^')):
    for yi, t in zip(y2, SETS9):
        c = B[name]['DSC']['per_target'][t]
        ax2.plot(c['ci'], [yi + off] * 2, color=col, lw=1.0, solid_capstyle='butt')
        ax2.plot([c['delta']], [yi + off], marker=mk, ms=4.5, color=col, mec=INK, mew=0.5, ls='none')
ax2.axvline(0, color=MUTED, lw=0.6, ls='--')
ax2.set_yticks(y2)
ax2.set_yticklabels(LAB9)
ax2.set_xlim(-62, 62)
ax2.set_xlabel('DSC difference (points, 95% CI)')
ax2.set_title('(b) Comparisons with nnU-Net (100 epochs)', loc='left', fontweight='bold')
ax2.grid(axis='x', color=GRID, lw=0.4)
for yy in (y2[1] - 0.5, y2[6] - 0.5):
    ax2.axhline(yy, color=GRID, lw=0.5)
style(ax2)
ax2.legend(handles=[Line2D([], [], color=COL['MAD-DINO'], marker='s', mec=INK, mew=0.5, ms=4.5, label='MAD-DINO $-$ nnU-Net'),
                    Line2D([], [], color=COL['nnU-Net'], marker='^', mec=INK, mew=0.5, ms=4.5, label='nnU-Net $-$ MADGNet')],
           loc='upper center', bbox_to_anchor=(0.45, -0.11), ncol=1, frameon=False)
save(fig, 'fig_forest')

# ------------------------------------------------------------------ Figure: ECDF on the held-out sets
fig, axes = plt.subplots(1, 2, figsize=(190 * MM, 70 * MM), sharey=True, gridspec_kw=dict(wspace=0.08))
ecdf_stats = {}
for ax, t, title in zip(axes, ('PolypGen', 'BUS-BRA'), ('(a) PolypGen (1,409 frames)', '(b) BUS-BRA (1,874 images)')):
    for a in ('MADGNet', 'nnU-Net', 'Frozen DINOv2', 'MAD-DINO'):
        v = np.sort(np.concatenate([dsc(a, s, t) for s in WC.SEEDS]))
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=COL[a], ls=LS[a], lw=1.1, label=a)
        ecdf_stats[f'{a} / {t}'] = dict(n=len(v), share_below_0_5=float((v < 0.5).mean()), median=float(np.median(v)))
    ax.axvline(0.5, color=MUTED, lw=0.6, ls=':')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Per-image DSC')
    ax.set_title(title, loc='left', fontweight='bold')
    ax.grid(color=GRID, lw=0.4)
    style(ax)
axes[0].set_ylabel('Cumulative share of images\n(pooled over five runs)')
axes[1].legend(loc='upper left', frameon=False, handlelength=2.6)
save(fig, 'fig_ecdf_heldout')
json.dump(ecdf_stats, open(os.path.join(HERE, 'ecdf_stats.json'), 'w'), indent=1)

# ------------------------------------------------------------------ Figure: per-run dataset DSC (stability)
fig, ax = plt.subplots(figsize=(190 * MM, 70 * MM))
order = ('MADGNet', 'nnU-Net', 'Frozen DINOv2', 'MAD-DINO')
for i, t in enumerate(SETS9):
    for j, a in enumerate(order):
        vals = [100 * dsc(a, s, t).mean() for s in WC.SEEDS]
        x = i + (j - 1.5) * 0.19
        ax.plot([x] * 5, vals, marker=MK[a], ms=3.6, color=COL[a], mec=INK, mew=0.35, ls='none', alpha=0.95)
        ax.plot([x - 0.07, x + 0.07], [np.mean(vals)] * 2, color=INK, lw=0.9)
for xx in (1.5,):
    ax.axvline(xx, color=GRID, lw=0.6)
ax.set_xticks(range(len(SETS9)))
ax.set_xticklabels(LAB9, rotation=0)
ax.set_ylabel('Dataset DSC ($\\times$100), one marker per run')
ax.set_ylim(10, 100)
ax.grid(axis='y', color=GRID, lw=0.4)
for xx, lab in ((0.5, 'Seen'), (5, 'Unseen')):
    ax.text(xx, 101, lab, ha='center', va='bottom', fontsize=7, color=MUTED)
style(ax)
ax.legend(handles=[Line2D([], [], marker=MK[a], color=COL[a], mec=INK, mew=0.35, ls='none', ms=4, label=a) for a in order]
          + [Line2D([], [], color=INK, lw=0.9, label='Mean of five runs')], loc='lower left', ncol=5, frameon=False,
          bbox_to_anchor=(0, -0.28))
save(fig, 'fig_runs')
print('figures:', sorted(os.listdir(FIG)))
print(json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in ecdf_stats.items()}, indent=0))
