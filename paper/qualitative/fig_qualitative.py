"""Copy of Thesis/thesis_build/fig_qualitative.py (2026-12-18) with two changes only: the evidence folder is named
explicitly and the output resolution is 600 dpi instead of 300 (Elsevier: >= 500 dpi for photographs with line art).
Same selection, same stored maps, same labels.
"""
"""Qualitative figures (records 2026-11-25 a section 4, 2026-11-26 c). Images, masks and maps on the 352 x 352 evaluation
grid exactly as the pipeline caches them; prediction = stored map >= 128; labels = the recorded per-image DSC (fundus: mean
of disc and cup). Panels and their order come from evidence/qualitative_selection_2026-11-25.json; only panels that passed
evidence/qualitative_check_2026-11-26.json are drawn (all 20 did).
usage: python -I fig_qualitative.py <figure dir> [<editable pptx dir> <tile scratch dir>]
Writes PNG (archive) and JPEG (embedded in the thesis) of both figures; with the optional dirs also one editable PPTX per
figure (tiles as pictures; every label one text box; the figure one group; caption in the slide notes).
"""
import json, os, sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))    # this folder: evidence/ and maps/
sys.argv += [] if len(sys.argv) > 1 else [os.path.join(HERE, '..', 'figures')]
OUT = sys.argv[1]
PPTX_DIR = sys.argv[2] if len(sys.argv) > 3 else None
TILE_DIR = sys.argv[3] if len(sys.argv) > 3 else None
UNSEEN = os.environ['MADDINO_UNSEEN_ROOT']   # folder with ETIS-LaribPolypDB/, STU-Hospital-master/, PH2/ (images/, masks/)
FUNDUS = os.environ['MADDINO_FUNDUS_ROOT']   # fundus package rebuilt with data/preparation/prep_fundus.py
QMAPS = os.path.join(HERE, 'maps', 'qualitative_maps')
FDP = os.path.join(HERE, 'maps', 'fd_predictions')
SIZE = 352
SEL = json.load(open(os.path.join(HERE, 'evidence', 'qualitative_selection_2026-11-25.json'), encoding='utf-8'))['selection']
CHK = json.load(open(os.path.join(HERE, 'evidence', 'qualitative_check_2026-11-26.json'), encoding='utf-8'))
assert not CHK['problems'], CHK['problems']
FOLDER = {'ETIS': ('ETIS-LaribPolypDB', 'RGB'), 'STU': ('STU-Hospital-master', 'L'), 'PH2': ('PH2', 'RGB')}
FD_KEY = {'RIM-ONE DL': 'RIMONEDL', 'Drishti-GS1': 'DrishtiGS'}
LABEL = {'ETIS': 'ETIS-Larib', 'STU': 'STU', 'PH2': 'PH2', 'RIM-ONE DL': 'RIM-ONE DL', 'Drishti-GS1': 'Drishti-GS1'}
COLS = ['Largest loss', '10th percentile', 'Median', '90th percentile']
RULES = ['largest loss', 'p10', 'p50', 'p90']
C_GT, C_PR = '#FFD400', '#00E5FF'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'savefig.dpi': 600})


def by_stem(folder, iid):
    hits = [f for f in os.listdir(folder) if os.path.splitext(f)[0] == iid]
    assert len(hits) == 1, (folder, iid, hits)
    return os.path.join(folder, hits[0])


def image(path, color):
    im = Image.open(path)
    im = im.convert('L') if color == 'L' else im.convert('RGB')
    a = np.array(im.resize((SIZE, SIZE), Image.BILINEAR))
    return np.repeat(a[..., None], 3, -1) if a.ndim == 2 else a


def gt(path):
    m = np.array(Image.open(path).convert('L'))
    if 0 < m.max() <= 1:
        m = m * 255
    return np.array(Image.fromarray(m.astype(np.uint8)).resize((SIZE, SIZE), Image.BILINEAR)) >= 128


def pred(path):
    a = np.array(Image.open(path))
    assert a.shape == (SIZE, SIZE)
    return a >= 128


def contour(ax, m, color, lw):
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw)


def tile(ax, img, gts, preds, dsc, label=True):
    ax.imshow(img, interpolation='bilinear')
    for g in gts:
        contour(ax, g, C_GT, 1.1)
    for p in preds:
        contour(ax, p, C_PR, 1.1)
    if label:
        ax.text(0.03, 0.04, f'DSC {dsc:.2f}', transform=ax.transAxes, fontsize=7, color='white', ha='left', va='bottom',
                bbox=dict(boxstyle='round,pad=0.18', fc='black', ec='none', alpha=0.62))
    ax.set_xlim(-0.5, SIZE - 0.5)
    ax.set_ylim(SIZE - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def panels(target):
    """[(rule, image, {model: (gts, preds, recorded dsc)})] in the column order."""
    chk = {p['id']: p for p in CHK['targets'][target]['panels']}
    s = SEL[target]
    out = []
    for rule in RULES:
        im = [x for x in s['images'] if x['rule'] == rule][0]
        iid = im['id']
        c = chk[iid]
        assert c['ok']
        if target in FOLDER:
            folder, color = FOLDER[target]
            img = image(by_stem(os.path.join(UNSEEN, folder, 'images'), iid), color)
            g = [gt(by_stem(os.path.join(UNSEEN, folder, 'masks'), iid))]
            models = {arm: (g, [pred(os.path.join(QMAPS, target, rid, f'{iid}.png'))], c['models'][arm]['recorded'])
                      for arm, rid in s['run_ids'].items()}
        else:
            key = FD_KEY[target]
            img = image(by_stem(os.path.join(FUNDUS, f'{key}_OD', 'images'), iid), 'RGB')
            g = [gt(by_stem(os.path.join(FUNDUS, f'{key}_{t}', 'masks'), iid)) for t in ('OD', 'OC')]
            models = {}
            for arm in ('madgnet', 'dino_lora'):
                p = [pred(os.path.join(FDP, s['run_ids'][f'{arm}/{t}'], 'unseen', f'{key}-{t}', 'predictions', f'{iid}.png'))
                     for t in ('OD', 'OC')]
                models[arm] = (g, p, c['models'][arm]['recorded'])
        out.append((rule, img, models))
    return out


def figure(targets, name, tile_in=1.36):
    rows = [(t, arm) for t in targets for arm in ('madgnet', 'dino_lora')]
    lab_w, head_h, foot_h = 0.62, 0.24, 0.30
    W, H = lab_w + 4 * tile_in, head_h + len(rows) * tile_in + foot_h
    fig = plt.figure(figsize=(W, H))
    data = {t: panels(t) for t in targets}
    for r, (t, arm) in enumerate(rows):
        for k in range(4):
            x0 = (lab_w + k * tile_in) / W
            y0 = (foot_h + (len(rows) - 1 - r) * tile_in) / H
            ax = fig.add_axes([x0 + 0.012 / W, y0 + 0.012 / H, (tile_in - 0.024) / W, (tile_in - 0.024) / H])
            rule, img, models = data[t][k]
            tile(ax, img, *models[arm])
        yc = (foot_h + (len(rows) - 0.5 - r) * tile_in) / H
        fig.text((lab_w - 0.13) / W, yc, 'MADGNet' if arm == 'madgnet' else 'MAD-DINO', rotation=90, ha='center', va='center',
                 fontsize=8)
        if arm == 'madgnet':
            yb = (foot_h + (len(rows) - 1 - r) * tile_in) / H
            fig.text(0.16 / W, yb, LABEL[t], rotation=90, ha='center', va='center', fontsize=8.5, fontweight='bold')
            if r:
                y = (foot_h + (len(rows) - r) * tile_in) / H
                fig.add_artist(Line2D([0.04 / W, 1 - 0.01 / W], [y, y], color='#9A9A9A', lw=0.6, transform=fig.transFigure))
    for k, c in enumerate(COLS):
        fig.text((lab_w + (k + 0.5) * tile_in) / W, 1 - (head_h * 0.45) / H, c, ha='center', va='center', fontsize=8.5)
    fig.legend(handles=[Line2D([], [], color=C_GT, lw=1.6, label='Ground truth'),
                        Line2D([], [], color=C_PR, lw=1.6, label='Prediction')],
               loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=8, handlelength=2.2)
    fig.savefig(os.path.join(OUT, name), facecolor='white')
    fig.savefig(os.path.join(OUT, name.replace('.png', '.jpg')), facecolor='white', pil_kwargs=dict(quality=92))
    plt.close(fig)
    print('wrote', name, f'{W:.2f} x {H:.2f} in')
    return dict(rows=rows, data=data, W=W, H=H, lab_w=lab_w, head_h=head_h, foot_h=foot_h, tile_in=tile_in)


# ---------------------------------------------------------------- editable PowerPoint version (same geometry)
def pptx(g, name, caption):
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
    from pptx.oxml.ns import qn
    from lxml import etree
    os.makedirs(TILE_DIR, exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(g['W']), Inches(g['H'])
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    grp = slide.shapes.add_group_shape()
    grp.name = 'Figure'
    n_text = [0]

    def text(x, y, w, h, s, size, bold=False, color=(0x22, 0x22, 0x22), align=PP_ALIGN.CENTER, rot=0, fill=None):
        tb = grp.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        n_text[0] += 1
        tb.name = f'Text {n_text[0]:02d}: {s}'
        tf = tb.text_frame
        tf.word_wrap = False
        tf.margin_left = tf.margin_right = Inches(0.03)
        tf.margin_top = tf.margin_bottom = Inches(0.0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        para = tf.paragraphs[0]
        para.alignment = align
        r = para.add_run()
        r.text = s
        r.font.name, r.font.size, r.font.bold = 'Arial', Pt(size), bold
        r.font.color.rgb = RGBColor(*color)
        if rot:
            tb.rotation = rot
        if fill is not None:
            tb.fill.solid()
            tb.fill.fore_color.rgb = RGBColor(0, 0, 0)
            clr = tb._element.spPr.find(qn('a:solidFill')).find(qn('a:srgbClr'))
            etree.SubElement(clr, qn('a:alpha')).set('val', str(int(fill * 100000)))
        return tb

    def line(x0, y0, x1, y1, rgb, w_pt):
        c = grp.shapes.add_connector(1, Inches(x0), Inches(y0), Inches(x1), Inches(y1))
        c.line.color.rgb = RGBColor(*rgb)
        c.line.width = Pt(w_pt)
        return c

    t_in, lab_w, head_h, rows = g['tile_in'], g['lab_w'], g['head_h'], g['rows']
    for k, c in enumerate(COLS):
        text(lab_w + k * t_in, 0.02, t_in, head_h - 0.04, c, 8.5)
    for r, (t, arm) in enumerate(rows):
        y_top = head_h + r * t_in
        for k in range(4):
            rule, img, models = g['data'][t][k]
            f = plt.figure(figsize=(t_in - 0.024, t_in - 0.024))
            ax = f.add_axes([0, 0, 1, 1])
            tile(ax, img, *models[arm], label=False)
            path = os.path.join(TILE_DIR, f'{name}_{r}_{k}.jpg')
            f.savefig(path, dpi=300, pil_kwargs=dict(quality=92))
            plt.close(f)
            x, y = lab_w + k * t_in + 0.012, y_top + 0.012
            pic = grp.shapes.add_picture(path, Inches(x), Inches(y), Inches(t_in - 0.024), Inches(t_in - 0.024))
            pic.name = f'Tile {LABEL[t]} {arm} {rule}'
            text(x + 0.04, y + t_in - 0.024 - 0.2, 0.62, 0.16, f'DSC {models[arm][2]:.2f}', 7, color=(255, 255, 255),
                 align=PP_ALIGN.LEFT, fill=0.62)
        lab = 'MADGNet' if arm == 'madgnet' else 'MAD-DINO'
        text(lab_w - 0.13 - 0.5, y_top + t_in / 2 - 0.09, 1.0, 0.18, lab, 8, rot=270)
        if arm == 'madgnet':
            text(0.16 - 0.7, y_top + t_in - 0.1, 1.4, 0.2, LABEL[t], 8.5, bold=True, rot=270)
            if r:
                line(0.04, y_top, g['W'] - 0.01, y_top, (0x9A, 0x9A, 0x9A), 0.6)
    yl = g['H'] - g['foot_h'] / 2
    for i, (s_, rgb) in enumerate((('Ground truth', (0xFF, 0xD4, 0x00)), ('Prediction', (0x00, 0xE5, 0xFF)))):
        x = g['W'] / 2 - 1.45 + i * 1.5
        line(x, yl, x + 0.3, yl, rgb, 1.6)
        text(x + 0.36, yl - 0.09, 1.0, 0.18, s_, 8, align=PP_ALIGN.LEFT)
    slide.notes_slide.notes_text_frame.text = caption
    out = os.path.join(PPTX_DIR, name)
    prs.save(out)
    print('wrote', out)


CAP_A = ("Predictions of MADGNet and MAD-DINO (seed 42) on ETIS-Larib, STU and PH2. Columns: the image with MAD-DINO's "
         'largest loss against MADGNet and the images at the 10th, 50th and 90th percentile of the per-image difference. '
         'Yellow: ground truth; cyan: prediction; labels: recorded per-image DSC. Images are shown on the 352 x 352 '
         'evaluation grid')
CAP_B = ('Predictions of MADGNet and MAD-DINO (seed 42) on RIM-ONE DL and Drishti-GS1, selected by the same rule as the '
         'previous figure. Contours show the optic disc and the optic cup; labels give the recorded DSC averaged over disc '
         'and cup')
ga = figure(('ETIS', 'STU', 'PH2'), 'fig4_10_qualitative.png')
gb = figure(('RIM-ONE DL', 'Drishti-GS1'), 'fig4_11_qualitative_fundus.png')
if PPTX_DIR:
    pptx(ga, 'Figure_4.11_Qualitative_examples.pptx', 'Figure 4.11: ' + CAP_A)
    pptx(gb, 'Figure_4.12_Qualitative_examples_fundus.pptx', 'Figure 4.12: ' + CAP_B)
