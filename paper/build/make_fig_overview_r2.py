"""Fig. 2 of manuscript revision R2 (record 2026-12-23 a): accuracy overview from recorded per-image files only.

  (a) radar: five-run mean DSC x 100 of MADGNet, SAM-LoRA and MAD-DINO on the eleven colonoscopy / breast-ultrasound test sets
  (b) radar: MADGNet and MAD-DINO on the eight dermoscopy, fundus and CT test sets; values of Table 7
  (c, d) horizontal box plots of per-image DSC x 100 (each image averaged over the five runs) on BrEaST and BUS-UCLM
Same data and colours as the R1 figure; the layout is new: set names stand outside the rings and are aligned by angle, the
axis numbers stand where no curve passes, the model names of the box plots are horizontal and the legend has its own row.
After drawing, every pair of text boxes is tested for overlap (with Arial installed, the script stops if two overlap).
Every plotted mean is checked against r1_values.json, numbers.json and the dermoscopy / fundus / CT rule outputs.
Output: ../figures/fig_overview_r2.{pdf,png} (190 mm, vector PDF + 600 dpi PNG, Arial).
usage: python -I make_fig_overview_r2.py   (after export_r1_values.py)"""
import json, os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RC = os.path.join(HERE, 'recomputed')
FIG = os.path.join(HERE, '..', 'figures')
MM = 1 / 25.4
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.5,
                     'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'pdf.fonttype': 42, 'savefig.dpi': 600})
INK, MUTED, GRID, NEUTRAL = '#0b0b0b', '#52514e', '#d9d8d4', '#c9c8c4'
COL = {'MADGNet': '#2a78d6', 'SAM': '#1baf7a', 'MAD-DINO': '#eb6834', 'W1': '#eda100'}
LS = {'MADGNet': '-', 'SAM': '-.', 'MAD-DINO': '-'}
MK = {'MADGNet': 'o', 'SAM': '^', 'MAD-DINO': 's'}
NAME = {'MADGNet': 'MADGNet', 'SAM': 'SAM-LoRA', 'MAD-DINO': 'MAD-DINO'}
R = json.load(open(os.path.join(RC, 'r1_values.json'), encoding='utf-8'))
NUM = json.load(open(os.path.join(HERE, 'numbers.json'), encoding='utf-8'))
SK = json.load(open(os.path.join(RC, 'sk_rules_result.json'), encoding='utf-8'))
FD = json.load(open(os.path.join(RC, 'fd_rules_result.json'), encoding='utf-8'))
M = R['means']

SETS = ['Kvasir', 'CVC-300', 'CVC-ColonDB', 'ETIS', 'CVC-ClinicDB-dev', 'PolypGen', 'BUSI', 'STU', 'BUS-BRA', 'BrEaST', 'BUS-UCLM']
LAB = {'Kvasir': 'Kvasir-SEG\n(test)', 'CVC-300': 'CVC-300', 'CVC-ColonDB': 'CVC-\nColonDB', 'ETIS': 'ETIS-\nLarib',
       'CVC-ClinicDB-dev': 'CVC-\nClinicDB', 'PolypGen': 'PolypGen', 'BUSI': 'BUSI\n(test)', 'STU': 'STU', 'BUS-BRA': 'BUS-BRA',
       'BrEaST': 'BrEaST', 'BUS-UCLM': 'BUS-UCLM'}
A3 = ('MADGNet', 'SAM', 'MAD-DINO')
MEAN = {(a, t): M[a][t]['mean'] for a in A3 for t in SETS}
for a, k in (('MADGNet', 'MADGNet'), ('MAD-DINO', 'W3-')):
    for t in SETS[:9]:
        assert abs(MEAN[(a, t)] - NUM['colon_bus_means'][f'{k} / {t}']['DSC']) < 1e-9, (a, t)

# (b) dermoscopy, fundus (OD + OC) / 2, CT
SKF = [('ISIC2018', 'ISIC 2018\n(test)'), ('PH2', 'PH2'), ('REFUGE', 'REFUGE\n(test)'), ('REFUGEval', 'REFUGE\nexternal'),
       ('DrishtiGS', 'Drishti-GS1'), ('RIMONEDL', 'RIM-ONE DL'), ('COVID19-test', 'COVID-19 CT\n(test)'), ('C2-MosMed', 'MosMedData')]
CT = R['ct']['per_run']


def ext_mean(a, t):
    if t in ('ISIC2018', 'PH2'):
        return float(np.mean([r['DSC'] for r in SK['descriptive'][f'{"W3-" if a == "MAD-DINO" else a} / {t}']]))
    if t in ('COVID19-test', 'C2-MosMed'):
        return float(np.mean([v['mean_dsc'] for v in CT[t][a].values()]))
    k = 'W3-' if a == 'MAD-DINO' else a
    od = np.array([r['DSC'] for r in FD['descriptive'][f'{k} / {t} / OD']])
    oc = np.array([r['DSC'] for r in FD['descriptive'][f'{k} / {t} / OC']])
    return float(((od + oc) / 2).mean())


M2 = {(a, t): ext_mean(a, t) for a in ('MADGNet', 'MAD-DINO') for t, _ in SKF}
assert abs(np.mean([M2[('MAD-DINO', t)] for t in ('REFUGEval', 'DrishtiGS', 'RIMONEDL')]) - FD['p1']['cand_mean']) < 1e-6
assert abs(M2[('MAD-DINO', 'PH2')] - M2[('MADGNet', 'PH2')] - SK['p1']['delta']) < 1e-6
CTJ = json.load(open(os.path.join(HERE, '..', '..', 'study', 'analysis', 'w9_ct_2026-12-20', 'ct_results.json'), encoding='utf-8'))
assert abs(M2[('MAD-DINO', 'C2-MosMed')] - CTJ['C2-MosMed DSC']['cand_mean']) < 1e-9
assert abs(M2[('MADGNet', 'C2-MosMed')] - CTJ['C2-MosMed DSC']['ref_mean']) < 1e-9


TEXTS = []                                          # every label, for the overlap test


def radar(ax, labels, series, title, r0, tick_deg):
    """tick_deg: direction (degrees clockwise from the top) of the axis numbers, chosen where no curve passes them"""
    n = len(labels)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for a, vals in series:
        assert min(vals) > r0, (a, min(vals), r0)
        v = np.r_[vals, vals[:1]]
        x = np.r_[ang, 2 * np.pi]
        if a == 'MAD-DINO':
            ax.fill(x, v, color=COL[a], alpha=0.10, lw=0, zorder=2)
        ax.plot(x, v, color=COL[a], ls=LS[a], lw=1.2 if a == 'MAD-DINO' else 0.9, marker=MK[a], ms=MS[a], mec=INK, mew=0.3,
                zorder=4 if a == 'MAD-DINO' else 3)
    ax.set_thetalim(0, 2 * np.pi)
    ax.set_ylim(r0, 100)
    ax.set_yticks(range(r0 + 10, 101, 10))
    ax.set_yticklabels([])
    for t in (60, 80, 100):
        TEXTS.append(ax.text(np.radians(tick_deg), t, str(t), fontsize=6, color=MUTED, ha='center', va='center', zorder=6,
                             bbox=dict(facecolor='white', edgecolor='none', pad=0.6)))
    ax.set_xticks(ang)
    ax.set_xticklabels([])
    for w, l in zip(ang, labels):
        sx, cy = np.sin(w), np.cos(w)
        ha = 'left' if sx > 0.15 else ('right' if sx < -0.15 else 'center')
        va = 'bottom' if cy > 0.85 else ('top' if cy < -0.85 else 'center')
        TEXTS.append(ax.text(w, 100 + (100 - r0) * 0.06, l, fontsize=6.8, ha=ha, va=va, linespacing=1.0, clip_on=False))
    ax.grid(color=GRID, lw=0.5)
    ax.spines['polar'].set_color(GRID)


MS = {'MADGNet': 4.4, 'SAM': 3.6, 'MAD-DINO': 2.8}     # nearly equal values stay visible: the smaller marker is drawn on top
W, H = 190, 167                                      # mm
fig = plt.figure(figsize=(W * MM, H * MM))


def axes_mm(x, y, w, h, **k):                        # position in mm from the lower left corner
    return fig.add_axes([x / W, y / H, w / W, h / H], **k)


def title(x, y, s_):
    TEXTS.append(fig.text(x / W, y / H, s_, fontsize=8, fontweight='bold', ha='left', va='top'))


R_MM = 58
title(4, H - 1, '(a) Colonoscopy and breast ultrasound')
radar(axes_mm(22, H - 73, R_MM, R_MM, projection='polar'), [LAB[t] for t in SETS],
      [(a, [MEAN[(a, t)] for t in SETS]) for a in A3], None, 40, 278)
title(100, H - 1, '(b) Dermoscopy, fundus and lung CT')
radar(axes_mm(117, H - 73, R_MM, R_MM, projection='polar'), [l for _, l in SKF],
      [(a, [M2[(a, t)] for t, _ in SKF]) for a in ('MADGNet', 'MAD-DINO')], None, 30, 337.5)

handles = [Line2D([], [], color=COL[a], ls=LS[a], lw=1.1, marker=MK[a], ms=MS[a], mec=INK, mew=0.3, label=NAME[a]) for a in A3]
handles += [Line2D([], [], ls='none', marker='o', ms=3.4, mfc='white', mec=INK, mew=0.6, label='Mean (box plots)')]
leg = fig.legend(handles=handles, loc='center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 79 / H), handlelength=2.6, columnspacing=2.2)
TEXTS += leg.get_texts()

BOX = ['MADGNet', 'SL', 'RC', 'SAM', 'W1', 'MD', 'QKV', 'FT', 'MAD-DINO']
BLAB = {'MADGNet': 'MADGNet', 'SL': 'MADGNet, region loss', 'RC': 'MADGNet + RandConv', 'SAM': 'SAM-LoRA', 'W1': 'Frozen DINOv2',
        'MD': 'DINOv2-LoRA +\nMADGNet decoder', 'QKV': 'LoRA r = 8 (q, k, v)', 'FT': 'Full fine-tuning', 'MAD-DINO': 'MAD-DINO'}
for j, t in enumerate(('BrEaST', 'BUS-UCLM')):
    ax = axes_mm(31 if j == 0 else 113, 9, 73, 56)
    for i, a in enumerate(BOX):
        v = np.array(R['per_image'][a][t])
        assert abs(v.mean() - M[a][t]['mean']) < 1e-9
        c = COL.get(a, NEUTRAL)
        ax.boxplot(v, positions=[i], widths=0.62, vert=False, patch_artist=True, whis=1.5, showmeans=True, manage_ticks=False,
                   medianprops=dict(color=INK, lw=0.9), boxprops=dict(facecolor=c, edgecolor=INK, lw=0.5),
                   whiskerprops=dict(color=INK, lw=0.5), capprops=dict(color=INK, lw=0.5),
                   flierprops=dict(marker='o', ms=1.3, mfc=c if a in COL else '#8f8e8a', mec='none', alpha=0.5),
                   meanprops=dict(marker='o', ms=2.6, mfc='white', mec=INK, mew=0.5))
    ax.set_yticks(range(len(BOX)))
    ax.set_yticklabels([BLAB[a] for a in BOX] if j == 0 else [], fontsize=6.8, linespacing=0.95)
    ax.set_ylim(len(BOX) - 0.4, -0.6)                # first model at the top
    ax.set_xlim(-2, 102)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel('Per-image DSC (×100), mean of five runs', labelpad=2)
    ax.grid(axis='x', color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK, length=3)
    n_img, n_u = len(R['per_image']['MAD-DINO'][t]), (252 if t == 'BrEaST' else 35)
    title(31 if j == 0 else 113, 71, f'({"c" if j == 0 else "d"}) {t} ({n_img} images, {n_u} patients)')
    TEXTS += [x for x in ax.get_yticklabels() + ax.get_xticklabels() if x.get_text()] + [ax.xaxis.label]

fig.canvas.draw()
bb = [(x.get_text().replace('\n', ' '), x.get_window_extent()) for x in TEXTS]
clash = [(a, b) for k, (a, ba) in enumerate(bb) for b, bb_ in bb[k + 1:] if ba.overlaps(bb_)]
page = fig.bbox
off = [a for a, ba in bb if ba.x0 < page.x0 or ba.x1 > page.x1 or ba.y0 < page.y0 or ba.y1 > page.y1]
from matplotlib import font_manager                  # noqa: E402
arial = any(f.name == 'Arial' for f in font_manager.fontManager.ttflist)
assert not arial or (not clash and not off), dict(overlapping=clash, outside_page=off)       # another font has other widths
print('text boxes:', len(bb), '| overlapping pairs:', len(clash), '| outside the page:', len(off), '' if arial else '| Arial missing')
os.makedirs(FIG, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(FIG, f'fig_overview_r2.{ext}'))
plt.close(fig)
out = dict(radar_a={f'{a} | {t}': MEAN[(a, t)] for a in A3 for t in SETS}, radar_b={f'{a} | {t}': M2[(a, t)] for a, t in M2},
           medians_untouched={f'{a} | {t}': float(np.median(R['per_image'][a][t])) for a in BOX for t in ('BrEaST', 'BUS-UCLM')},
           q1_untouched={f'{a} | {t}': float(np.percentile(R['per_image'][a][t], 25)) for a in BOX for t in ('BrEaST', 'BUS-UCLM')})
json.dump(out, open(os.path.join(RC, 'fig_overview_r2_values.json'), 'w'), indent=1)
print('best of 3 per set:', {t: max(A3, key=lambda a: MEAN[(a, t)]) for t in SETS})
print('medians untouched:', {k: round(v, 1) for k, v in out['medians_untouched'].items()})
print('ext MAD-DINO - MADGNet:', {t: round(M2[('MAD-DINO', t)] - M2[('MADGNet', t)], 2) for t, _ in SKF})
