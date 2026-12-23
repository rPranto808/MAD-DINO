"""Pre-evaluation check of a LOCKED external test set (Amendment 2026-10-27 d, condition c; images and masks only, CPU).

No model is loaded and no model output exists when this runs. The report must be complete, and every exclusion recorded,
before any model output on the set is computed.

Checks: (0) files match the download checksum manifest; (1) image-mask correspondence; (2) annotation compatibility
(mask values, components, foreground, agreement with the dataset's own bounding boxes where it has them); (3) dataset
terms (licence text recorded); (4) the fixed preprocessing (pipeline rule: grey -> 3 channels, 352 px bilinear, mask
bilinear >= 128); (5) near-duplicates against ALL existing training and development data (every seen and unseen set of the
v5 packages), with the dataset audit's own hashing (pixel SHA-1, 16x16 average hash at 352 px grey, 32x32 thumbnails).

Exclusion rules, fixed before the first run of this script (2026-10-27):
  E1 image or mask unreadable;
  E2 no mask, or image and mask sizes differ;
  E3 empty mask (no pixel >= 128 at the original size);
  E4 mask empty after the fixed preprocessing (352 px, bilinear, >= 128);
  E5 pixel-identical to, or average hash within Hamming <= 4 of, an image of the existing training or development data
     (the audit rule used for CVC-ClinicDB);
  E6 only where the dataset provides bounding boxes and their format is confirmed (median IoU with the mask box >= 0.9):
     IoU(dataset box, mask box) < 0.5 (image and mask suspected not to correspond).
Reported, never used to exclude: Hamming <= 8, Hamming <= 12 with thumbnail correlation >= 0.95, non-binary mask
pixels, several components (merged by construction: one mask image), within-set pixel-identical images.

MosMedData (plan record 2026-11-02 e, fixed before its first check): records are the axial lesion slices of the masked
studies (unit = study = patient); a study whose volume and mask differ in shape or affine is excluded whole (E2); E5 also
covers the 8 flips / rotations of each slice; group rule G: a study with any E5 slice is excluded whole.

usage: python -I locked_set_check.py <set> <raw_root> <out_dir> <prepared_dir>
  set = BUSBRA | PolypGen | MosMedData | BrEaST | BUSUCLM (W9, record 2026-12-18 b)
"""
import csv, hashlib, json, os, shutil, sys, time
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, r'E:\Projects\WavDisNet\dataset_audit\scripts')
from common import analyse_file, VALID_EXTS   # noqa: E402

SEEN = r'D:\WavDisNet_v5_datasets\WavDisNet_v5_SEEN-Exclude-ISIC'
UNSEEN = r'D:\WavDisNet_v5_datasets\WavDisNet_v5_UNSEEN'
REFERENCE_SETS = {   # every training and development image set of the project (seen: all splits)
    'Kvasir': os.path.join(SEEN, 'Updated_Kvaisr_seg', 'images'), 'CVC-ClinicDB': os.path.join(SEEN, 'cvc', 'PNG', 'images'),
    'COVID19': os.path.join(SEEN, 'COVID19_Preprocessed', 'images'), 'BUSI': os.path.join(SEEN, 'BUSI_GT_MADG_seen', 'images'),
    'DSB2018': os.path.join(SEEN, 'UPDATED-data-science-bowl-2018', 'images'),
    'ISIC2018': r'D:\WavDisNet_v5_datasets\ISIC2018_madgnet_SEEN\ISIC2018_Task1-2_Training_Image_Input',
    'PH2': os.path.join(UNSEEN, 'PH2', 'images'), 'COVID19_2': os.path.join(UNSEEN, 'Covid19_LungCT', 'images'),
    'STU': os.path.join(UNSEEN, 'STU-Hospital-master', 'images'), 'MoNuSeg2018': os.path.join(UNSEEN, 'monuseg2018', 'images'),
    'CVC-300': os.path.join(UNSEEN, 'cvc-300', 'images'), 'CVC-ColonDB': os.path.join(UNSEEN, 'CVC-ColonDB', 'images'),
    'ETIS': os.path.join(UNSEEN, 'ETIS-LaribPolypDB', 'images')}
REF_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'locked_sets', 'reference_hashes.json')
SIZE = 352


# ------------------------------------------------------------------ adapters: raw layout -> records
def busbra(raw):
    """BUS-BRA (Zenodo 7730708): Images/bus_XXXX-s.png, Masks/mask_XXXX-s.png, bus_data.csv (ID, Case, BBOX [x, y, w, h])."""
    rows = list(csv.DictReader(open(os.path.join(raw, 'bus_data.csv'), encoding='utf-8')))
    recs = []
    for r in rows:
        i = r['ID']
        recs.append(dict(id=i, img=os.path.join(raw, 'Images', i + '.png'),
                         mask=os.path.join(raw, 'Masks', i.replace('bus_', 'mask_', 1) + '.png'),
                         unit=f"case{int(r['Case']):04d}", group=r['Device'], bbox=json.loads(r['BBOX'])))
    terms = open(os.path.join(raw, 'LICENSE.txt'), encoding='utf-8').read()
    manifest = os.path.join(os.path.dirname(REF_CACHE), 'BUSBRA_sha256_2026-10-27.txt')
    return recs, terms, manifest, raw


def polypgen(raw):
    """PolypGen2021_MultiCenterData_v3 (Synapse; Ali et al., Sci. Data 10:75, 2023): single frames of data_C1..C6 only
    (images_Cc/<stem>.jpg, masks_Cc/<stem>_mask.jpg, bbox_Cc/<stem>_mask.txt or <stem>.txt with one VOC line
    'polyp x1 y1 x2 y2' per polyp). Sequence data and imagesAll_positive are not used (2026-10-25 draft, section 3: single
    frames with a polyp mask, reported overall and per centre). No patient ids exist: unit = image, group = centre."""
    base = os.path.join(raw, 'PolypGen2021_MultiCenterData_v3')
    recs = []
    for c in range(1, 7):
        d = os.path.join(base, f'data_C{c}')
        for f in sorted(os.listdir(os.path.join(d, f'images_C{c}'))):
            if not f.lower().endswith('.jpg'):
                continue
            stem, bb = f[:-4], None
            for cand in (f'{stem}_mask.txt', f'{stem}.txt'):
                p = os.path.join(d, f'bbox_C{c}', cand)
                if os.path.isfile(p):
                    boxes = [[float(v) for v in ln.split()[1:5]] for ln in open(p) if len(ln.split()) >= 5]
                    if boxes:                    # several polyps: one enclosing box (the mask is one image as well)
                        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
                        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
                        bb = [x0, y0, x1 - x0 + 1, y1 - y0 + 1]
                    break
            rid = f'C{c}__{stem}'
            recs.append(dict(id=rid, img=os.path.join(d, f'images_C{c}', f), mask=os.path.join(d, f'masks_C{c}', f'{stem}_mask.jpg'),
                             unit=rid, group=f'C{c}', bbox=bb))
    terms = open(os.path.join(base, 'license.txt'), encoding='utf-8', errors='replace').read()
    rules = open(os.path.join(base, 'readme.md'), encoding='utf-8', errors='replace').read()
    i = rules.find('Data useage rules')
    terms = ('readme.md, usage rules:\n' + rules[i:rules.find('### **About data**')].strip() + '\n\nlicense.txt:\n' + terms
             if i >= 0 else terms)
    manifest = os.path.join(os.path.dirname(REF_CACHE), 'PolypGen_sha256_2026-11-02.txt')
    return recs, terms, manifest, raw


MOSMED_SLICES = r'C:\WavDisNet_locked\work\MosMedData_slices_2026-11-02'   # derived slice images, written once
HU_WINDOW = (-600 - 750, -600 + 750)        # lung window W 1500 / L -600 -> [0, 255] (2026-10-25 draft, section 3)
ADAPTER_NOTES = {}                          # study-level checks and exclusions of volume adapters (MosMedData)


def read_xlsx_rows(path):
    """First sheet of an .xlsx as a list of {column letter: value} (standard library only: zip + XML)."""
    import re, zipfile
    import xml.etree.ElementTree as ET
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    z = zipfile.ZipFile(path)
    ss = [''.join(t.text or '' for t in si.iter('{%s}t' % ns['m']))
          for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', ns)] if 'xl/sharedStrings.xml' in z.namelist() else []
    rows = []
    for r in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).iter('{%s}row' % ns['m']):
        row = {}
        for c in r.findall('m:c', ns):
            v = c.find('m:v', ns)
            val = None if v is None else v.text
            if c.get('t') == 's' and val is not None:
                val = ss[int(val)]
            row[re.match(r'[A-Z]+', c.get('r')).group(0)] = val
        rows.append(row)
    return rows


def ct_slices(study_path, mask_path):
    """One CT study + its mask -> (study check dict, [(slice index, uint8 image, uint8 0/255 mask)] for lesion slices).
    Image row = first array axis of the volume in LAS order (the stored order of MosMedData; another orientation is
    reoriented to LAS first); HU clipped to HU_WINDOW and scaled to [0, 255]; lesion slice = any mask voxel > 0."""
    import nibabel as nib
    from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform
    s, m = nib.load(study_path), nib.load(mask_path)
    chk = dict(shape=list(s.shape), mask_shape=list(m.shape), voxel_mm=[round(float(z), 3) for z in s.header.get_zooms()],
               axcodes=''.join(nib.aff2axcodes(s.affine)), mask_axcodes=''.join(nib.aff2axcodes(m.affine)),
               affine_equal=bool(np.allclose(s.affine, m.affine, atol=1e-3)), problem='')
    if s.shape != m.shape or len(s.shape) != 3:
        chk['problem'] = 'E2 study / mask shape differ'
        return chk, []
    if not chk['affine_equal']:
        chk['problem'] = 'E2 study / mask affine differ'
        return chk, []
    hu = s.get_fdata(dtype=np.float32)
    mk = np.asanyarray(m.dataobj)
    chk.update(hu_min=float(hu.min()), hu_max=float(hu.max()), mask_values=[int(v) for v in np.unique(mk)[:10]])
    if chk['axcodes'] != 'LAS':
        t = ornt_transform(io_orientation(s.affine), axcodes2ornt(('L', 'A', 'S')))
        hu, mk = apply_orientation(hu, t), apply_orientation(mk, t)
    lo, hi = HU_WINDOW
    img = np.round(np.clip((hu - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    out = [(k, np.ascontiguousarray(img[:, :, k]), np.ascontiguousarray((mk[:, :, k] > 0).astype(np.uint8) * 255))
           for k in range(mk.shape[2]) if (mk[:, :, k] > 0).any()]
    chk.update(slices=int(mk.shape[2]), lesion_slices=len(out), lesion_voxels=int((mk > 0).sum()))
    return chk, out


def write_once(path, arr):
    """Write a grey PNG; if the file exists it must be byte-identical to the new encoding."""
    import io
    b = io.BytesIO()
    Image.fromarray(arr, 'L').save(b, format='PNG')
    if os.path.exists(path):
        if open(path, 'rb').read() != b.getvalue():
            raise RuntimeError(f'{path} exists and differs from the regenerated slice')
    else:
        open(path, 'wb').write(b.getvalue())


def mosmed(raw):
    """MosMedData COVID19_1110 v1.0 (Academic Torrents copy, info hash f2175c46..., plan record 2026-11-02 b): the studies
    with a mask in dataset_registry.xlsx (Class A annotation: ground-glass opacification and consolidation, one binary
    label). Each study is one patient (README) -> unit = study; group = CT category. Records = axial lesion slices of each
    masked study (ct_slices), written once as grey PNGs to MOSMED_SLICES (a re-run must reproduce them byte for byte)."""
    reg = read_xlsx_rows(os.path.join(raw, 'dataset_registry.xlsx'))
    head = reg[0]
    col = {v: k for k, v in head.items()}
    rows = [{h: r.get(col[h]) for h in ('study_id', 'category', 'study_file', 'mask_file')} for r in reg[1:]]
    masked = [r for r in rows if r['mask_file']]
    mask_files = sorted(f for f in os.listdir(os.path.join(raw, 'masks')) if f.endswith('.nii.gz'))
    notes = dict(registry_studies=len(rows), registry_masked=len(masked), mask_files=len(mask_files),
                 registry_masks_equal_folder=sorted(os.path.basename(r['mask_file']) for r in masked) == mask_files,
                 categories={c: sum(r['category'] == c for r in rows) for c in sorted({r['category'] for r in rows})},
                 masked_categories={c: sum(r['category'] == c for r in masked) for c in sorted({r['category'] for r in masked})},
                 masked_studies=[f"study_{int(r['study_id']):04d}" for r in masked], study_checks=[], study_exclusions=[])
    for sub in ('images', 'masks'):
        os.makedirs(os.path.join(MOSMED_SLICES, sub), exist_ok=True)
    recs = []
    for r in masked:
        unit = f"study_{int(r['study_id']):04d}"
        chk, sl = ct_slices(os.path.join(raw, r['study_file'].lstrip('/')), os.path.join(raw, r['mask_file'].lstrip('/')))
        notes['study_checks'].append(dict(study=unit, category=r['category'], **chk))
        if chk['problem']:
            notes['study_exclusions'].append(dict(id=unit, unit=unit, reason=chk['problem'] + ' (whole study)'))
            continue
        for k, im, mk in sl:
            rid = f'{unit}__z{k:03d}'
            ip, mp = os.path.join(MOSMED_SLICES, 'images', rid + '.png'), os.path.join(MOSMED_SLICES, 'masks', rid + '.png')
            write_once(ip, im)
            write_once(mp, mk)
            recs.append(dict(id=rid, img=ip, mask=mp, unit=unit, group=r['category'], bbox=None))
    ADAPTER_NOTES['MosMedData'] = notes
    readme = open(os.path.join(raw, 'README_EN.md'), encoding='utf-8', errors='replace').read()
    i, j = readme.find('### License'), readme.find('## ', readme.find('### Distribution') + 1)
    terms = ('README_EN.md, licence / citation / distribution:\n' + readme[i:j if j > i else None].strip()
             + '\n\nLICENSE (full text):\n' + open(os.path.join(raw, 'LICENSE'), encoding='utf-8', errors='replace').read())
    manifest = os.path.join(os.path.dirname(REF_CACHE), 'MosMedData_sha256_2026-11-02.txt')
    return recs, terms, manifest, raw


W9_RAW = r'D:\WavDisNet_locked_w9\raw'
W9_WORK = r'D:\WavDisNet_locked_w9\work'     # W9 (record 2026-12-18 b): derived binary masks, written once
W9_TERMS = {
    'BrEaST': ('BrEaST-Lesions_USG, The Cancer Imaging Archive, https://doi.org/10.7937/9WKK-Q141 (version 1, files of '
               '2023-12-15). Licence: CC BY 4.0 (TCIA collection page, Data Access table); TCIA Data Usage Policy applies. '
               'Cite: Pawlowska A. et al., Curated benchmark dataset for ultrasound based breast lesion analysis, Scientific '
               'Data 11:148 (2024), https://doi.org/10.1038/s41597-024-02984-z.'),
    'BUSUCLM': ('BUS-UCLM, Mendeley Data, https://doi.org/10.17632/7fvgj4jsp7.3 (version 3, published 2025-01-27). Licence: '
                'CC BY 4.0 (dataset page and public API). Cite: Vallez N. et al., BUS-UCLM: Breast ultrasound lesion '
                'segmentation dataset, Mendeley Data v3 (2025), and Physica Medica 134:104993 (2025), '
                'https://doi.org/10.1016/j.ejmp.2025.104993.')}
EXTRA_REFERENCES = {   # W9: BUS-BRA (the other breast-ultrasound set of the project, exposed) is also a reference
    'BrEaST': {'BUS-BRA': r'C:\WavDisNet_locked\prepared\BUSBRA_locked\images'},
    'BUSUCLM': {'BUS-BRA': r'C:\WavDisNet_locked\prepared\BUSBRA_locked\images'}}


def write_once_rgb(path, arr):
    """Write an RGB PNG; if the file exists it must be byte-identical to the new encoding."""
    import io
    b = io.BytesIO()
    Image.fromarray(arr, 'RGB').save(b, format='PNG')
    if os.path.exists(path):
        if open(path, 'rb').read() != b.getvalue():
            raise RuntimeError(f'{path} exists and differs from the regenerated image')
    else:
        open(path, 'wb').write(b.getvalue())


def breast(raw):
    """BrEaST-Lesions_USG (TCIA; files of 2023-12-15, zip SHA-256 c32e49cd...): the 252 cases with a tumour mask. The 4
    'normal' cases have no mask and are not records (BUSI training has no normal images; record 2026-12-18 b). Target =
    union of the tumour mask and the case's 'other suspicious lesion' masks (7 cases), foreground = any mask pixel >= 128 in
    the grey conversion, written once as a 0 / 255 grey PNG. Images are RGBA; 31 are partly transparent (anonymised margins) and 7 of
    these hide non-black pixels under alpha 0, so every image is flattened on black (pixel = 0 where alpha = 0, i.e. as
    displayed) and written once as an RGB PNG; the pipeline then converts it to grey as for BUSI. Unit = case = patient (one image each); group = the
    'Classification' column (benign / malignant)."""
    d = os.path.join(raw, 'extracted', 'BrEaST-Lesions_USG-images_and_masks')
    reg = read_xlsx_rows(os.path.join(raw, 'BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx'))
    col = {v: k for k, v in reg[0].items()}
    rows = [{h: r.get(col[h]) for h in ('CaseID', 'Image_filename', 'Mask_tumor_filename', 'Mask_other_filename',
                                       'Classification')} for r in reg[1:] if r.get(col['CaseID'])]
    out_dir, img_dir = os.path.join(W9_WORK, 'BrEaST_masks_union'), os.path.join(W9_WORK, 'BrEaST_images_flat')
    os.makedirs(out_dir, exist_ok=True); os.makedirs(img_dir, exist_ok=True)
    recs, notes = [], dict(cases=len(rows), classification={}, not_records_normal=[], other_mask_cases=[], alpha_not_opaque=[],
                           hidden_pixels_under_alpha0=[])
    for r in rows:
        c = r['Classification']
        notes['classification'][c] = notes['classification'].get(c, 0) + 1
        stem = os.path.splitext(r['Image_filename'])[0]
        if not r['Mask_tumor_filename']:
            notes['not_records_normal'].append(stem)
            continue
        names = [r['Mask_tumor_filename']] + ([x for x in r['Mask_other_filename'].split('&') if x]
                                              if r['Mask_other_filename'] else [])
        if len(names) > 1:
            notes['other_mask_cases'].append(stem)
        im = Image.open(os.path.join(d, r['Image_filename']))
        rgb = np.array(im.convert('RGB'))
        if im.mode in ('RGBA', 'LA') and np.array(im.getchannel('A')).min() < 255:
            notes['alpha_not_opaque'].append(stem)
            alpha = np.array(im.getchannel('A'))
            if rgb[alpha == 0].max() > 0:
                notes['hidden_pixels_under_alpha0'].append(stem)
            rgb = np.where((alpha == 0)[..., None], 0, rgb).astype(np.uint8)   # flatten on black, as displayed
        ip = os.path.join(img_dir, stem + '.png')
        write_once_rgb(ip, rgb)
        m = None
        for n in names:
            a = np.array(Image.open(os.path.join(d, n)).convert('L')) >= 128
            if m is not None and a.shape != m.shape:
                raise RuntimeError(f'{stem}: mask sizes differ ({n})')
            m = a if m is None else (m | a)
        mp = os.path.join(out_dir, stem + '.png')
        write_once(mp, (m * 255).astype(np.uint8))
        recs.append(dict(id=stem, img=ip, mask=mp, unit=stem, group=c, bbox=None))
    ADAPTER_NOTES['BrEaST'] = notes
    manifest = os.path.join(os.path.dirname(raw), 'BrEaST_sha256_2026-12-18.txt')
    return recs, W9_TERMS['BrEaST'], manifest, os.path.dirname(raw)


def busuclm(raw):
    """BUS-UCLM v3 (Mendeley Data 7fvgj4jsp7; every file checked against Mendeley's SHA-256 on download): the 264 images
    labelled Benign or Malignant in INFO.csv; the 419 'Normal' images are not records (BUSI training has no normal images;
    record 2026-12-18 b). Masks are RGB (green = benign, red = malignant, black = background): target = red >= 128 or
    green >= 128, written once as a 0 / 255 grey PNG. Unit = patient = the letters before '_' in the file name; group = label."""
    d = os.path.join(raw, 'BUS-UCLM')
    rows = list(csv.DictReader(open(os.path.join(d, 'INFO.csv'), encoding='utf-8-sig'), delimiter=';'))
    out_dir = os.path.join(W9_WORK, 'BUSUCLM_masks_binary')
    os.makedirs(out_dir, exist_ok=True)
    recs = []
    notes = dict(images=len(rows), labels={}, not_records_normal=0, doppler_lesion=0, marks_lesion=0, combined_lesion=0,
                 mask_colour_mismatch=[], blue_or_other_pixels=[])
    for r in rows:
        lab = r['Label']
        notes['labels'][lab] = notes['labels'].get(lab, 0) + 1
        if lab == 'Normal':
            notes['not_records_normal'] += 1
            continue
        stem = os.path.splitext(r['Image'])[0]
        notes['doppler_lesion'] += r['Doppler'].strip().upper().startswith('Y')
        notes['marks_lesion'] += r['Marks'].strip().upper().startswith('Y')
        notes['combined_lesion'] += r['Combined'].strip().upper().startswith('Y')
        a = np.array(Image.open(os.path.join(d, 'masks', r['Image'])).convert('RGB')).astype(np.int16)
        red, green = a[..., 0] >= 128, a[..., 1] >= 128
        if (a[..., 2] >= 128).any():
            notes['blue_or_other_pixels'].append(stem)
        want = red if lab == 'Malignant' else green
        if (red | green).any() and not want.any():
            notes['mask_colour_mismatch'].append(stem)
        mp = os.path.join(out_dir, stem + '.png')
        write_once(mp, ((red | green) * 255).astype(np.uint8))
        recs.append(dict(id=stem, img=os.path.join(d, 'images', r['Image']), mask=mp, unit=stem.split('_')[0], group=lab,
                         bbox=None))
    ADAPTER_NOTES['BUSUCLM'] = notes
    manifest = os.path.join(W9_RAW, 'BUSUCLM_sha256_2026-12-18.txt')   # Mendeley zip, every file = API SHA-256
    return recs, W9_TERMS['BUSUCLM'], manifest, raw


ADAPTERS = {'BUSBRA': busbra, 'PolypGen': polypgen, 'MosMedData': mosmed, 'BrEaST': breast, 'BUSUCLM': busuclm}
# group rules fixed before the first check of the set: a group (or unit) with a near-duplicate (E5 criterion) of the named
# reference set (None = any reference set) is excluded entirely
GROUP_RULES = {'PolypGen': dict(reference='Kvasir', key='group', why='centre excluded entirely: it contains a near-duplicate '
                                'of a Kvasir image (2026-10-25 draft, section 3)'),
               'MosMedData': dict(reference=None, key='unit', why='study (patient) excluded entirely: one of its slices is '
                                  'a near-duplicate of existing training / development data (plan record 2026-11-02 e)')}
# sets whose E5 check also covers the 8 flips / rotations of each image (volume slices: orientation is a convention)
DIHEDRAL_E5 = {'MosMedData'}
PREPROCESSING = {'MosMedData': 'axial lesion slices (mask > 0), LAS array order (row = first axis), HU window W 1500 / '
                               'L -600 -> [0, 255] grey PNG; then grey -> 3 channels, 352 x 352 bilinear; mask 352 bilinear, '
                               '>= 128 (pipeline _prep); GGO + consolidation = one binary label'}


# ------------------------------------------------------------------ checks
def verify_manifest(manifest, base):
    bad, n = [], 0
    for line in open(manifest, encoding='utf-8'):
        h, rel = line.rstrip('\n').split(' ', 1)
        rel = rel.lstrip('*').lstrip('./')
        n += 1
        p = os.path.join(base, rel)
        if not os.path.isfile(p) or hashlib.sha256(open(p, 'rb').read()).hexdigest() != h:
            bad.append(rel)
    return n, bad


def check_pair(rec):
    out = dict(id=rec['id'], ok_img=False, ok_mask=False, error='')
    try:
        im = Image.open(rec['img']); im.load()
        out.update(ok_img=True, img_mode=im.mode, img_w=im.size[0], img_h=im.size[1])
        a = np.array(im.convert('RGB'))
        out['grey_channels_equal'] = bool((a[..., 0] == a[..., 1]).all() and (a[..., 1] == a[..., 2]).all())
    except Exception as e:
        out['error'] = 'image: ' + repr(e)[:200]
        return out
    if not os.path.isfile(rec['mask']):
        out['error'] = 'mask missing'
        return out
    try:
        mk = Image.open(rec['mask']); mk.load()
        m = np.array(mk.convert('L'))
        out.update(ok_mask=True, mask_mode=mk.mode, mask_w=mk.size[0], mask_h=mk.size[1])
    except Exception as e:
        out['error'] = 'mask: ' + repr(e)[:200]
        return out
    if 0 < m.max() <= 1:
        m = m * 255
    vals = np.unique(m)
    fg = m >= 128
    out.update(mask_values=len(vals), mask_binary=bool(set(vals.tolist()) <= {0, 255}),
               nonbinary_frac=float(((m > 0) & (m < 255)).mean()), fg_frac=float(fg.mean()),
               components=int(ndi.label(fg)[1]) if fg.any() else 0)
    m352 = np.array(Image.fromarray(m.astype(np.uint8)).resize((SIZE, SIZE), Image.BILINEAR)) >= 128   # pipeline rule
    out['fg_frac_352'] = float(m352.mean())
    if fg.any():
        ys, xs = np.where(fg)
        mb = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        out['mask_bbox'] = mb
        if rec.get('bbox'):
            out['bbox_iou'] = box_iou(rec['bbox'], mb)
    return out


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return float(inter / (a[2] * a[3] + b[2] * b[3] - inter)) if inter else 0.0


def reference_hashes(pool):
    """Hashes of every reference image, computed once and cached (keyed by path, size and mtime)."""
    cache = json.load(open(REF_CACHE)) if os.path.isfile(REF_CACHE) else {}
    jobs, frozen = [], set()
    for name, d in REFERENCE_SETS.items():
        if not os.path.isdir(d):      # package no longer on this computer (2026-10-29): the frozen hashes of 2026-10-27
            frozen |= {k.split('|')[0] for k in cache if k.split('|')[0].startswith(d + os.sep)}
            print(f'reference {name}: folder not found, {sum(p.startswith(d + os.sep) for p in frozen)} cached hashes used')
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(VALID_EXTS):
                p = os.path.join(d, f)
                st = os.stat(p)
                key = f'{p}|{st.st_size}|{int(st.st_mtime)}'
                if key not in cache:
                    jobs.append((name, 'image', os.path.splitext(f)[0], p, key))
    if jobs:
        print(f'hashing {len(jobs)} reference images ...', flush=True)
        res = pool.map(analyse_file, [j[:4] for j in jobs], chunksize=16)
        for j, r in zip(jobs, res):
            cache[j[4]] = {k: r.get(k) for k in ('dataset', 'stem', 'ok', 'error', 'pixel_sha1', 'ahash', 'thumb')}
        os.makedirs(os.path.dirname(REF_CACHE), exist_ok=True)
        json.dump(cache, open(REF_CACHE, 'w'))
    live = {f'{os.path.join(d, f)}' for d in REFERENCE_SETS.values() if os.path.isdir(d) for f in os.listdir(d)
            if f.lower().endswith(VALID_EXTS)} | frozen
    return [v for k, v in cache.items() if k.split('|')[0] in live]


DIHEDRAL = [('identity', lambda a: a), ('rot90', lambda a: np.rot90(a, 1)), ('rot180', lambda a: np.rot90(a, 2)),
            ('rot270', lambda a: np.rot90(a, 3)), ('flip_lr', np.fliplr), ('flip_ud', np.flipud),
            ('transpose', lambda a: a.transpose(1, 0, 2)), ('anti_transpose', lambda a: np.rot90(a, 2).transpose(1, 0, 2))]


def dihedral_hashes(path):
    """Pixel SHA-1, average hash and thumbnail (computed exactly as analyse_file) of the 8 flips / rotations of an image."""
    try:
        rgb0 = np.array(Image.open(path).convert('RGB'))
    except Exception:
        return None
    out = []
    for name, f in DIHEDRAL:
        rgb = np.ascontiguousarray(f(rgb0))
        g = np.asarray(Image.fromarray(rgb).resize((352, 352), Image.BILINEAR), dtype=np.float32).mean(2)
        blocks = g.reshape(16, 22, 16, 22).mean((1, 3))
        t = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((32, 32), Image.BILINEAR), dtype=np.float32)
        out.append(dict(orientation=name, pixel_sha1=hashlib.sha1(rgb.tobytes() + str(rgb.shape).encode()).hexdigest(),
                        ahash=''.join('1' if v else '0' for v in (blocks > np.median(blocks)).ravel()),
                        thumb=t.ravel().round().astype(np.uint8).tobytes().hex()))
    return out


def pack(recs):
    bits = np.array([[c == '1' for c in r['ahash']] for r in recs], dtype=np.uint8)
    t = np.array([np.frombuffer(bytes.fromhex(r['thumb']), dtype=np.uint8).astype(np.float32) for r in recs])
    t -= t.mean(1, keepdims=True)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    return np.packbits(bits, axis=1), t


POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint16)


def hamming(qa, ra):
    out = np.empty((len(qa), len(ra)), dtype=np.uint16)
    for s in range(0, len(qa), 64):
        out[s:s + 64] = POP[qa[s:s + 64, None, :] ^ ra[None, :, :]].sum(2)
    return out


def main():
    set_name, raw_root, out, prep = sys.argv[1:5]
    REFERENCE_SETS.update(EXTRA_REFERENCES.get(set_name, {}))   # W9: BUS-BRA as an extra reference
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    recs, terms, manifest, base = ADAPTERS[set_name](raw_root)
    n_man, bad_man = verify_manifest(manifest, base)
    print(f'{set_name}: {len(recs)} records | manifest {n_man} files, {len(bad_man)} mismatched', flush=True)
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        pairs = pool.map(check_pair, recs, chunksize=16)
        qh = pool.map(analyse_file, [(set_name, 'image', r['id'], r['img']) for r in recs], chunksize=16)
        var = pool.map(dihedral_hashes, [r['img'] for r in recs], chunksize=16) if set_name in DIHEDRAL_E5 else None
        ref = reference_hashes(pool)
    ref = [r for r in ref if r['ok']]
    P = {p['id']: p for p in pairs}
    # near-duplicates against every reference set
    ok_q = [q for q in qh if q['ok']]
    qa, qt = pack(ok_q)
    ra, rt = pack(ref)
    H = hamming(qa, ra)
    C = qt @ rt.T
    rsha = {}
    for j, r in enumerate(ref):
        rsha.setdefault(r['pixel_sha1'], []).append(j)
    exact = {}
    for i, q in enumerate(ok_q):
        for j in rsha.get(q['pixel_sha1'], []):
            exact.setdefault(i, []).append(j)
    orient = np.zeros(H.shape, dtype=np.uint8)
    if var is not None:      # E5 over the 8 flips / rotations: minimum Hamming, maximum thumbnail correlation, any exact copy
        vmap = {r['id']: v for r, v in zip(recs, var)}
        assert all(vmap[q['stem']][0]['ahash'] == q['ahash'] and vmap[q['stem']][0]['thumb'] == q['thumb'] for q in ok_q)
        for o in range(1, len(DIHEDRAL)):
            vq = [vmap[q['stem']][o] for q in ok_q]
            va, vt = pack(vq)
            Ho = hamming(va, ra)
            orient = np.where(Ho < H, o, orient)
            H, C = np.minimum(H, Ho), np.maximum(C, vt @ rt.T)
            for i, v in enumerate(vq):
                for j in rsha.get(v['pixel_sha1'], []):
                    if j not in exact.get(i, []):
                        exact.setdefault(i, []).append(j)
    rnames = np.array([r['dataset'] for r in ref])
    nd_rows, per_ref = [], {}
    for name in REFERENCE_SETS:
        cols = np.where(rnames == name)[0]
        if not len(cols):
            continue
        h, c = H[:, cols], C[:, cols]
        per_ref[name] = dict(n_reference=int(len(cols)), min_hamming=int(h.min()), max_thumb_corr=round(float(c.max()), 4),
                             hamming_le4=int((h <= 4).sum()), hamming_le8=int((h <= 8).sum()),
                             hamming_le12_corr095=int(((h <= 12) & (c >= 0.95)).sum()))
    for i, j in zip(*np.where((H <= 8) | ((H <= 12) & (C >= 0.95)))):
        nd_rows.append(dict(id=ok_q[i]['stem'], reference_set=ref[j]['dataset'], reference_id=ref[j]['stem'],
                            hamming=int(H[i, j]), thumb_corr=round(float(C[i, j]), 4), exact_pixel=j in exact.get(i, [])))
        if var is not None:
            nd_rows[-1]['orientation'] = DIHEDRAL[orient[i, j]][0]
    for i, js in exact.items():
        for j in js:
            if not any(r['id'] == ok_q[i]['stem'] and r['reference_id'] == ref[j]['stem'] for r in nd_rows):
                nd_rows.append(dict(id=ok_q[i]['stem'], reference_set=ref[j]['dataset'], reference_id=ref[j]['stem'],
                                    hamming=int(H[i, j]), thumb_corr=round(float(C[i, j]), 4), exact_pixel=True))
    e5 = {ok_q[i]['stem'] for i in range(len(ok_q)) if (H[i] <= 4).any() or i in exact}
    # within-set pixel-identical images
    within = {}
    for q in ok_q:
        within.setdefault(q['pixel_sha1'], []).append(q['stem'])
    unit_of = {r['id']: r['unit'] for r in recs}
    within_groups = [dict(ids=v, units=sorted({unit_of[i] for i in v})) for v in within.values() if len(v) > 1]
    # bounding-box format confirmation (E6 only if confirmed)
    ious = [P[r['id']]['bbox_iou'] for r in recs if 'bbox_iou' in P[r['id']]]
    bbox_confirmed = bool(ious) and float(np.median(ious)) >= 0.9
    # group rule (pre-declared per set): groups with a near-duplicate of the named reference set are excluded entirely
    groups_out, group_rule = set(), None
    if set_name in GROUP_RULES:
        g = GROUP_RULES[set_name]
        gid = {r['id']: r[g['key']] for r in recs}
        hits = sorted({r['id'] for r in nd_rows if (g['reference'] is None or r['reference_set'] == g['reference'])
                       and (r['hamming'] <= 4 or r['exact_pixel'])})
        groups_out = {gid[i] for i in hits}
        group_rule = dict(reference_set=g['reference'] or 'any', key=g['key'], rule=g['why'], near_duplicates=hits,
                          groups_excluded=sorted(groups_out))
    # exclusions (study-level ones of volume adapters first)
    notes = ADAPTER_NOTES.get(set_name, {})
    excl = list(notes.get('study_exclusions', []))
    for r in recs:
        p = P[r['id']]
        reason = None
        if not (p['ok_img'] and p['ok_mask']) and p['error'] != 'mask missing':
            reason = 'E1 unreadable: ' + p['error']
        elif p['error'] == 'mask missing' or (p.get('img_w'), p.get('img_h')) != (p.get('mask_w'), p.get('mask_h')):
            reason = 'E2 no mask or image / mask size differ'
        elif p['fg_frac'] == 0:
            reason = 'E3 empty mask'
        elif p['fg_frac_352'] == 0:
            reason = 'E4 mask empty after the fixed 352-px preprocessing'
        elif r['id'] in e5:
            reason = 'E5 near-duplicate of existing training / development data'
        elif bbox_confirmed and p.get('bbox_iou', 1.0) < 0.5:
            reason = f"E6 dataset box vs mask box IoU {p['bbox_iou']:.2f} < 0.5"
        elif groups_out and r[GROUP_RULES[set_name]['key']] in groups_out:
            reason = f"G {r[GROUP_RULES[set_name]['key']]}: {GROUP_RULES[set_name]['why']}"
        if reason:
            excl.append(dict(id=r['id'], unit=r['unit'], reason=reason))
    excluded = {e['id'] for e in excl}
    kept = [r for r in recs if r['id'] not in excluded]
    # summary
    val = [p for p in pairs if p['ok_mask']]
    summ = dict(
        set=set_name, raw_root=raw_root, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        records=len(recs), units=len({r['unit'] for r in recs}), groups={g: sum(r['group'] == g for r in recs) for g in sorted({r['group'] for r in recs})},
        manifest=dict(file=manifest, files=n_man, mismatched=bad_man),
        correspondence=dict(readable_images=sum(p['ok_img'] for p in pairs), readable_masks=len(val),
                            size_mismatch=sum((p.get('img_w'), p.get('img_h')) != (p.get('mask_w'), p.get('mask_h')) for p in val),
                            bbox_iou_median=float(np.median(ious)) if ious else None,
                            bbox_iou_lt05=int(sum(i < 0.5 for i in ious)), bbox_iou_lt09=int(sum(i < 0.9 for i in ious)),
                            bbox_format_confirmed=bbox_confirmed),
        annotation=dict(binary_masks=sum(p['mask_binary'] for p in val), nonbinary_masks=sum(not p['mask_binary'] for p in val),
                        max_nonbinary_frac=max(p['nonbinary_frac'] for p in val), empty_masks=sum(p['fg_frac'] == 0 for p in val),
                        components_hist={str(k): sum(p['components'] == k for p in val) for k in sorted({p['components'] for p in val})},
                        fg_frac_median=float(np.median([p['fg_frac'] for p in val])),
                        fg_frac_min=float(min(p['fg_frac'] for p in val)), fg_frac_max=float(max(p['fg_frac'] for p in val))),
        images=dict(modes={m: sum(p.get('img_mode') == m for p in pairs) for m in sorted({p.get('img_mode') for p in pairs if p.get('img_mode')})},
                    rgb_but_grey=sum(p.get('img_mode') != 'L' and p.get('grey_channels_equal', False) for p in pairs),
                    width_range=[min(p['img_w'] for p in pairs if p['ok_img']), max(p['img_w'] for p in pairs if p['ok_img'])],
                    height_range=[min(p['img_h'] for p in pairs if p['ok_img']), max(p['img_h'] for p in pairs if p['ok_img'])]),
        preprocessing=PREPROCESSING.get(set_name, 'grey (L) replicated to 3 channels; 352 x 352 bilinear; mask 352 bilinear, '
                                                  '>= 128 (pipeline _prep); several lesions = one mask image (merged by construction)'),
        near_duplicates=dict(rule='E5: pixel-identical or Hamming <= 4 (16x16 aHash at 352 px)'
                                  + (' over the 8 flips / rotations of each image' if var is not None else ''),
                             per_reference_set=per_ref, excluded_E5=len(e5), reference_images=len(ref)),
        adapter_notes={k: v for k, v in notes.items() if k != 'study_checks'},
        within_set_identical=dict(groups=len(within_groups), cross_unit_groups=sum(len(g['units']) > 1 for g in within_groups),
                                  examples=within_groups[:10]),
        exclusions=dict(total=len(excl), by_rule={k: sum(e['reason'].startswith(k) for e in excl) for k in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6', 'G')},
                        group_rule=group_rule),
        kept=dict(images=len(kept), units=len({r['unit'] for r in kept}),
                  by_group={g: sum(r['group'] == g for r in kept) for g in sorted({r['group'] for r in recs})}),
        terms=terms.strip()[:3000], seconds=round(time.time() - t0, 1))
    json.dump(summ, open(os.path.join(out, 'check.json'), 'w'), indent=1)
    with open(os.path.join(out, 'exclusions.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['id', 'unit', 'reason']); w.writeheader(); w.writerows(excl)
    with open(os.path.join(out, 'near_duplicate_pairs.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['id', 'reference_set', 'reference_id', 'hamming', 'thumb_corr', 'exact_pixel']
                           + (['orientation'] if var is not None else []), extrasaction='ignore')
        w.writeheader(); w.writerows(sorted(nd_rows, key=lambda r: (r['hamming'], -r['thumb_corr'])))
    if notes.get('study_checks'):
        with open(os.path.join(out, 'study_checks.csv'), 'w', newline='') as fh:
            keys = list(dict.fromkeys(k for s in notes['study_checks'] for k in s))
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(notes['study_checks'])
        with open(os.path.join(out, 'masked_studies.txt'), 'w', newline='\n') as fh:
            fh.write('\n'.join(notes['masked_studies']) + '\n')
    with open(os.path.join(out, 'per_image_checks.csv'), 'w', newline='') as fh:
        keys = ['id', 'ok_img', 'ok_mask', 'error', 'img_mode', 'img_w', 'img_h', 'grey_channels_equal', 'mask_mode', 'mask_w',
                'mask_h', 'mask_values', 'mask_binary', 'nonbinary_frac', 'fg_frac', 'fg_frac_352', 'components', 'mask_bbox', 'bbox_iou']
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(pairs)
    # prepared folder for the pipeline: byte-identical copies, image and mask under the same stem
    if os.path.exists(prep):
        raise FileExistsError(f'{prep} exists: the prepared folder is written once')
    for sub in ('images', 'masks'):
        os.makedirs(os.path.join(prep, sub))
    for r in kept:
        shutil.copyfile(r['img'], os.path.join(prep, 'images', r['id'] + os.path.splitext(r['img'])[1]))
        shutil.copyfile(r['mask'], os.path.join(prep, 'masks', r['id'] + os.path.splitext(r['mask'])[1]))
    with open(os.path.join(prep, 'test.txt'), 'w', newline='\n') as fh:
        fh.write('\n'.join(r['id'] for r in kept) + '\n')
    with open(os.path.join(prep, 'units.csv'), 'w', newline='') as fh:
        w = csv.writer(fh, lineterminator='\n'); w.writerow(['id', 'unit']); w.writerows([(r['id'], r['unit']) for r in kept])
    open(os.path.join(prep, 'LICENSE_SOURCE.txt'), 'w', encoding='utf-8').write(terms)
    sha = {}
    for root, _, files in os.walk(prep):
        for f in files:
            p = os.path.join(root, f)
            sha[os.path.relpath(p, prep).replace('\\', '/')] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    with open(os.path.join(out, 'prepared_sha256.txt'), 'w', newline='\n') as fh:
        fh.write(''.join(f'{h}  {k}\n' for k, h in sorted(sha.items())))
    summ['prepared'] = dict(folder=prep, test_txt_sha256=sha['test.txt'], units_csv_sha256=sha['units.csv'], files=len(sha))
    json.dump(summ, open(os.path.join(out, 'check.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != 'terms'}, indent=1))


if __name__ == '__main__':
    main()
