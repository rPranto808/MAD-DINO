"""W6 fundus data preparation (DRAFT Amendment 2026-11-20 W6, plan records (a) and (b1)). Local, CPU.

Reads the user's downloads as data only (images, masks, soft maps; nothing in them is executed) and writes the PRIVATE
Kaggle package. Every rule below was fixed in records (a) / (b1) before this script first ran.

usage: python -I prep_fundus.py --refuge <REFUGE2 dir> --drishti <Drishti-GS1 dir> [--rimone <RIM-ONE DL dir>] --out <new dir>
                                [--threads N]

Package layout (folder names = pipeline profile keys):
  REFUGE_OD/  REFUGE_OC/        source (REFUGE `train`): images/<id>.jpg, masks/<id>.png, train.txt / val.txt / test.txt
  REFUGEval_OD/ REFUGEval_OC/   target (REFUGE `val`, 400): images, masks, test.txt
  DrishtiGS_OD/ DrishtiGS_OC/   target (Drishti-GS1 training + test, 101)
  RIMONEDL_OD/ RIMONEDL_OC/     target (RIM-ONE DL, 485) - only with --rimone
  meta/  raw_manifest.csv (SHA-256 of every raw file read), crop_info.csv, prior_mask_dsc.json, fd_overlap.json
  manifest.json                 rules, counts, split-list SHA-256, SHA-256 of every package file

Rules (records a / b1):
  masks       REFUGE (0 cup / 128 rim / 255 background): OD = value < 192, OC = value < 64.
              Drishti-GS soft maps (0..4 experts -> 0 / 64 / 128 / 191 / 255): foreground = value >= 128 (>= 2 of 4 experts).
  crop        FOV width = span of the columns holding >= 10 pixels with red > 20; square side = round(0.4 x FOV width),
              centred on the centroid of the full-resolution OD mask + (dx, dy) = u x side (record b2), u = numpy
              default_rng(int(sha256('<dataset>/<id>')[:16], 16)).uniform(-0.15, 0.15, 2); if the OD would leave the
              crop, u is halved (at most 4 times, then 0); black padding outside the image (PIL crop).
              RIM-ONE DL (record b4): side = min(width, height) of the provided image (already cropped around the optic
              nerve head by its authors; not rescaled), the same centre / shift / halving rule; disc / cup PNG > 127.
  storage     crop -> 512 x 512 bilinear (antialiased); image JPEG q95 4:4:4; mask bilinear -> >= 128 -> 0 / 255 PNG.
  split       REFUGE train, stratified by the g / n prefix, numpy default_rng(20261120) permutation of the sorted ids:
              g: 26 / 6 / 8, n: 230 / 58 / 72 -> train 256 / val 64 / test 80.
  prior mask  per task: mean of the 256 source-train masks at 352 x 352 (bilinear, >= 128), thresholded at 0.5; its DSC on
              every target mask at 352 x 352 (control C2 of record a; a data property, not a model result).
  overlap     the W5 functions (v6_notebook_source/nb_sk_overlap.py, unchanged): 16 x 16 average hash in 8 orientations,
              Hamming <= 4 AND 32 x 32 thumbnail r >= 0.95 -> the target image is excluded. Source = REFUGE train + val
              (320) against every target image; REFUGE test against train + val is reported (descriptive). Run twice
              (record b3): on the package (shifted) crops and on centred crops (u = 0); excluded = union of the two.
"""
import argparse, csv, hashlib, importlib.util, io, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__))
THESIS = os.path.abspath(os.path.join(HERE, '..', '..'))
OVERLAP_SRC = os.path.join(THESIS, 'v6_notebook_source', 'nb_sk_overlap.py')
RNG_SEED, CROP_FRAC, FOV_RED, FOV_MIN_PIX, OUT_SIZE, JPEG_Q, PRIOR_SIZE = 20261120, 0.4, 20, 10, 512, 95, 352
SHIFT_MAX = 0.15                 # record (b2): crop centre = OD centroid + u x side, u ~ U(-0.15, 0.15)^2 per image
SPLIT_N = {'g': (26, 6, 8), 'n': (230, 58, 72)}
TASKS = ('OD', 'OC')
TARGETS = ('REFUGEval', 'DrishtiGS', 'RIMONEDL')
RECORD = 'Thesis/WavDisNet_Pilot_Plan.md, DRAFT Amendment 2026-11-20 (W6), records (a) and (b1)'


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def load_overlap_funcs():
    spec = importlib.util.spec_from_file_location('nb_sk_overlap_w6', OVERLAP_SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)          # its main block runs only as __main__ or with SEEN_ROOT defined: not here
    return m, sha256_file(OVERLAP_SRC)


def fov_width(rgb):
    cols = np.nonzero((rgb[..., 0] > FOV_RED).sum(0) >= FOV_MIN_PIX)[0]
    if cols.size == 0:
        raise ValueError('no field of view found')
    return int(cols[-1] - cols[0] + 1)


def offset_u(key):
    """Record (b2): the fixed crop-centre offset of one image, in units of the crop side, from SHA-256 of '<dataset>/<id>'."""
    return default_rng_for(key).uniform(-SHIFT_MAX, SHIFT_MAX, 2)


def default_rng_for(key):
    return np.random.default_rng(int(hashlib.sha256(key.encode('utf-8')).hexdigest()[:16], 16))


def centred_crop_jpeg(img_path, od, side_rule='fov'):
    """Record (b3): the centred crop (u = 0) of one image, only for the second overlap check (never written to the package)."""
    with Image.open(img_path) as im:
        rgb = np.array(im.convert('RGB'))
    side = int(round(CROP_FRAC * fov_width(rgb))) if side_rule == 'fov' else int(min(rgb.shape[:2]))
    ys, xs = np.nonzero(od)
    x0, y0 = int(round(float(xs.mean()) - side / 2)), int(round(float(ys.mean()) - side / 2))
    b = io.BytesIO()
    Image.fromarray(rgb).crop((x0, y0, x0 + side, y0 + side)).resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR).save(
        b, 'JPEG', quality=JPEG_Q, subsampling=0)
    return b.getvalue()


def crop_one(img_path, od, oc, key, side_rule='fov'):
    """(image JPEG bytes, OD PNG bytes, OC PNG bytes, info) of one fundus image with its full-resolution boolean masks.
    side_rule 'fov': side = round(0.4 x FOV width) (REFUGE, Drishti-GS); 'image': side = min(width, height) (RIM-ONE DL, b4)."""
    with Image.open(img_path) as im:
        rgb = np.array(im.convert('RGB'))
    if od.shape != rgb.shape[:2] or oc.shape != rgb.shape[:2]:
        raise ValueError(f'{img_path}: mask size {od.shape} != image size {rgb.shape[:2]}')
    if not od.any():
        raise ValueError(f'{img_path}: empty OD mask')
    fw = fov_width(rgb) if side_rule == 'fov' else 0
    side = int(round(CROP_FRAC * fw)) if side_rule == 'fov' else int(min(rgb.shape[:2]))
    ys, xs = np.nonzero(od)
    cy, cx = float(ys.mean()), float(xs.mean())
    u = offset_u(key)
    halved = 0
    while True:
        x0, y0 = int(round(cx + u[0] * side - side / 2)), int(round(cy + u[1] * side - side / 2))
        inside = od[max(0, y0):max(0, y0 + side), max(0, x0):max(0, x0 + side)].sum() == od.sum()
        if inside or not u.any():
            break
        halved += 1
        u = u / 2 if halved <= 4 else np.zeros(2)
    box = (x0, y0, x0 + side, y0 + side)
    img = Image.fromarray(rgb).crop(box).resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR)
    out = {}
    for name, m in (('OD', od), ('OC', oc)):
        mm = Image.fromarray((m * 255).astype(np.uint8)).crop(box).resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR)
        out[name] = np.asarray(mm) >= 128
    jb, ob, cb = io.BytesIO(), io.BytesIO(), io.BytesIO()
    img.save(jb, 'JPEG', quality=JPEG_Q, subsampling=0)
    Image.fromarray((out['OD'] * 255).astype(np.uint8)).save(ob, 'PNG')
    Image.fromarray((out['OC'] * 255).astype(np.uint8)).save(cb, 'PNG')
    info = dict(width=rgb.shape[1], height=rgb.shape[0], fov_width=fw, side=side, cx=round(cx, 1), cy=round(cy, 1),
                shift_x=round(float(u[0]), 5), shift_y=round(float(u[1]), 5), shift_halved=halved, od_inside_crop=bool(inside), oc_outside_od_px=int((oc & ~od).sum()), oc_empty=bool(not oc.any()),
                od_frac=round(float(out['OD'].mean()), 5), oc_frac=round(float(out['OC'].mean()), 5),
                od_empty_512=bool(not out['OD'].any()), oc_empty_512=bool(not out['OC'].any()))
    return jb.getvalue(), ob.getvalue(), cb.getvalue(), info


def refuge_items(root, split):
    img_dir, msk_dir = os.path.join(root, split, 'images'), os.path.join(root, split, 'mask')
    imgs = {os.path.splitext(f)[0]: os.path.join(img_dir, f) for f in os.listdir(img_dir)}
    msks = {os.path.splitext(f)[0]: os.path.join(msk_dir, f) for f in os.listdir(msk_dir)}
    if set(imgs) != set(msks):
        raise ValueError(f'REFUGE {split}: images and masks differ: {sorted(set(imgs) ^ set(msks))[:5]}')

    def masks(i):
        with Image.open(msks[i]) as m:
            a = np.array(m.convert('L'))
        return a < 192, a < 64
    return [(i, imgs[i], [msks[i]], masks) for i in sorted(imgs)]


def drishti_items(root):
    out = []
    for part, gt in (('Training', 'GT'), ('Test', 'Test_GT')):
        img_dir = os.path.join(root, part, 'Images')
        for f in sorted(os.listdir(img_dir)):
            i = os.path.splitext(f)[0]
            sm = os.path.join(root, part, gt, i, 'SoftMap')
            od_p, oc_p = os.path.join(sm, f'{i}_ODsegSoftmap.png'), os.path.join(sm, f'{i}_cupsegSoftmap.png')
            if not (os.path.isfile(od_p) and os.path.isfile(oc_p)):
                raise ValueError(f'Drishti {i}: soft maps missing')

            def masks(_i, od_p=od_p, oc_p=oc_p):
                with Image.open(od_p) as a, Image.open(oc_p) as b:
                    return np.array(a.convert('L')) >= 128, np.array(b.convert('L')) >= 128
            out.append((i, os.path.join(img_dir, f), [od_p, oc_p], masks))
    return out


def rimone_items(root):
    """Record (b4): the 485 images of RIM-ONE DL (partitioned_by_hospital copy; the random partition holds identical bytes),
    disc PNG > 127 -> OD, cup PNG > 127 -> OC, masks as given."""
    im_root = os.path.join(root, 'images_zip', 'RIM-ONE_DL_images', 'partitioned_by_hospital')
    sg_root = os.path.join(root, 'segmentations_zip', 'RIM-ONE_DL_reference_segmentations')
    seg = {f: os.path.join(sg_root, lab, f) for lab in ('glaucoma', 'normal') for f in os.listdir(os.path.join(sg_root, lab))}
    out = {}
    for sp in ('training_set', 'test_set'):
        for lab in ('glaucoma', 'normal'):
            for f in sorted(os.listdir(os.path.join(im_root, sp, lab))):
                i = os.path.splitext(f)[0]
                od_p, oc_p = seg.get(f'{i}-1-Disc-T.png'), seg.get(f'{i}-1-Cup-T.png')
                if i in out or not od_p or not oc_p:
                    raise ValueError(f'RIM-ONE DL {i}: duplicate id or missing disc / cup PNG')

                def masks(_i, od_p=od_p, oc_p=oc_p):
                    with Image.open(od_p) as a, Image.open(oc_p) as b:
                        return np.array(a.convert('L')) > 127, np.array(b.convert('L')) > 127
                out[i] = (i, os.path.join(im_root, sp, lab, f), [od_p, oc_p], masks)
    return [out[i] for i in sorted(out)]


def split_refuge(ids):
    rng = np.random.default_rng(RNG_SEED)
    sp = {'train': [], 'val': [], 'test': []}
    for pre in ('g', 'n'):
        grp = sorted(i for i in ids if i.startswith(pre))
        ntr, nva, nte = SPLIT_N[pre]
        if len(grp) != ntr + nva + nte:
            raise ValueError(f'REFUGE train: {len(grp)} ids with prefix {pre}, expected {ntr + nva + nte}')
        perm = [grp[k] for k in rng.permutation(len(grp))]
        sp['train'] += perm[:ntr]
        sp['val'] += perm[ntr:ntr + nva]
        sp['test'] += perm[ntr + nva:]
    return {k: sorted(v) for k, v in sp.items()}


def dsc(p, g):
    s = p.sum() + g.sum()
    return float(2 * (p & g).sum() / s) if s else float('nan')


def small(png_bytes):
    m = Image.open(io.BytesIO(png_bytes)).convert('L').resize((PRIOR_SIZE, PRIOR_SIZE), Image.BILINEAR)
    return np.asarray(m) >= 128


def overlap(ov, src, tgt):
    """src / tgt: [(id, path or JPEG bytes)]. The W5 rule; returns pairs, excluded ids, closest matches."""
    g = lambda x: ov._ov_grey(io.BytesIO(x) if isinstance(x, bytes) else x)
    with ThreadPoolExecutor(os.cpu_count() or 1) as ex:
        ssig = list(ex.map(lambda r: ov._ov_sig(g(r[1])), src))
        tsig = list(ex.map(lambda r: [ov._ov_sig(o) for o in ov._ov_orient(g(r[1]))], tgt))
    A = np.stack([b for b, _ in ssig]).astype(np.float32)
    pairs, closest = [], []
    for j, (tid, _) in enumerate(tgt):
        best = (257, None, None)
        for o, (bits, thumb) in enumerate(tsig[j]):
            b = bits.astype(np.float32)
            H = (A @ (1 - b) + (1 - A) @ b).round().astype(int)
            i = int(H.argmin())
            if H[i] < best[0]:
                best = (int(H[i]), i, o)
            for i in np.nonzero(H <= ov.OVERLAP_RULE['hamming_max'])[0]:
                c = ov._ov_corr(ssig[i][1], thumb)
                pairs.append(dict(target_id=tid, source_id=src[i][0], orientation=o, hamming=int(H[i]), thumb_corr=round(c, 6),
                                  excluded=bool(c >= ov.OVERLAP_RULE['thumb_corr_min'])))
        closest.append(dict(target_id=tid, min_hamming=best[0], source_id=src[best[1]][0], orientation=best[2]))
    return dict(n_source=len(src), n_target=len(tgt), pairs=sorted(pairs, key=lambda p: (p['target_id'], p['hamming'])),
                excluded=sorted({p['target_id'] for p in pairs if p['excluded']}),
                min_hamming=min(c['min_hamming'] for c in closest), within_8=sum(c['min_hamming'] <= 8 for c in closest),
                closest_5=sorted(closest, key=lambda c: (c['min_hamming'], c['target_id']))[:5])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--refuge', required=True)
    ap.add_argument('--drishti', required=True)
    ap.add_argument('--rimone')
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        raise SystemExit(f'{out} exists: the package is always written to a new folder')
    t0 = time.time()
    ov, ov_sha = load_overlap_funcs()
    sets = {'REFUGE': refuge_items(a.refuge, 'train'), 'REFUGEval': refuge_items(a.refuge, 'val'),
            'DrishtiGS': drishti_items(a.drishti)}
    expect = {'REFUGE': 400, 'REFUGEval': 400, 'DrishtiGS': 101}
    if a.rimone:
        sets['RIMONEDL'] = rimone_items(a.rimone)
        expect['RIMONEDL'] = 485
    for k, n in expect.items():
        if len(sets[k]) != n:
            raise SystemExit(f'{k}: {len(sets[k])} images, expected {n}')
    os.makedirs(out)
    meta = os.path.join(out, 'meta')
    os.makedirs(meta)
    raw_rows, crop_rows, data = [], [], {}

    def work(args):
        ds, (i, img_p, mask_ps, masks) = args
        od, oc = masks(i)
        rule = 'image' if ds == 'RIMONEDL' else 'fov'
        jb, ob, cb, info = crop_one(img_p, od, oc, f'{ds}/{i}', rule)
        raws = [(ds, i, p, sha256_file(p)) for p in [img_p] + mask_ps]
        return ds, i, jb, ob, cb, info, raws, centred_crop_jpeg(img_p, od, rule)
    jobs = [(ds, it) for ds, items in sets.items() for it in items]
    centred = {}
    with ThreadPoolExecutor(a.threads) as ex:
        for ds, i, jb, ob, cb, info, raws, cj in ex.map(work, jobs):
            data[(ds, i)] = (jb, ob, cb)
            centred[(ds, i)] = cj
            crop_rows.append(dict(dataset=ds, id=i, **info))
            raw_rows += raws
    split = split_refuge([i for i, *_ in sets['REFUGE']])
    files = {}
    for ds, items in sets.items():
        ids = sorted(i for i, *_ in items)
        for t in TASKS:
            folder = os.path.join(out, f'{ds}_{t}')
            os.makedirs(os.path.join(folder, 'images'))
            os.makedirs(os.path.join(folder, 'masks'))
            for i in ids:
                jb, ob, cb = data[(ds, i)]
                open(os.path.join(folder, 'images', f'{i}.jpg'), 'wb').write(jb)
                open(os.path.join(folder, 'masks', f'{i}.png'), 'wb').write(ob if t == 'OD' else cb)
            lists = split if ds == 'REFUGE' else {'test': ids}
            for sp, lst in lists.items():
                open(os.path.join(folder, f'{sp}.txt'), 'w', newline='\n').write('\n'.join(lst) + '\n')
    # prior mask (control C2)
    prior = {}
    for t, k in (('OD', 1), ('OC', 2)):
        stack = np.stack([small(data[('REFUGE', i)][k]) for i in split['train']]).astype(np.float32)
        pm = stack.mean(0) >= 0.5
        prior[t] = dict(prior_area_frac=round(float(pm.mean()), 5), targets={})
        for ds in [d for d in sets if d != 'REFUGE'] + ['REFUGE-test']:
            ids = split['test'] if ds == 'REFUGE-test' else sorted(i for i, *_ in sets[ds])
            src = 'REFUGE' if ds == 'REFUGE-test' else ds
            v = [dsc(pm, small(data[(src, i)][k])) for i in ids]
            prior[t]['targets'][ds] = dict(n=len(v), mean_dsc_x100=round(100 * float(np.nanmean(v)), 3),
                                           per_image={i: round(100 * x, 3) for i, x in zip(ids, v)})
    json.dump(dict(record=RECORD, size=PRIOR_SIZE, rule='mean of source-train masks >= 0.5', tasks=prior),
              open(os.path.join(meta, 'prior_mask_dsc.json'), 'w'), indent=1)
    # overlap check on the written crops
    img = lambda ds, i: os.path.join(out, f'{ds}_OD', 'images', f'{i}.jpg')
    ovr = dict(record=RECORD + '; exclusion = union of the two checks (record b3)', rule=ov.OVERLAP_RULE,
               functions_file='v6_notebook_source/nb_sk_overlap.py', functions_sha256=ov_sha, source='REFUGE train + val',
               shifted_crops={}, centred_crops={}, excluded={})
    for kind, get in (('shifted_crops', img), ('centred_crops', lambda ds, i: centred[(ds, i)])):
        src = [(i, get('REFUGE', i)) for i in split['train'] + split['val']]
        for ds in [d for d in sets if d != 'REFUGE']:
            ovr[kind][ds] = overlap(ov, src, [(i, get(ds, i)) for i, *_ in sorted(sets[ds])])
        ovr[kind]['REFUGE-test (descriptive)'] = overlap(ov, src, [(i, get('REFUGE', i)) for i in split['test']])
    for ds in [d for d in sets if d != 'REFUGE']:
        ovr['excluded'][ds] = sorted(set(ovr['shifted_crops'][ds]['excluded']) | set(ovr['centred_crops'][ds]['excluded']))
    json.dump(ovr, open(os.path.join(meta, 'fd_overlap.json'), 'w'), indent=1)
    # tables + manifest
    with open(os.path.join(meta, 'raw_manifest.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['dataset', 'id', 'raw_file', 'sha256'])
        for ds, i, p, h in sorted(raw_rows):
            w.writerow([ds, i, os.path.relpath(p, os.path.commonpath([x for x in (a.refuge, a.drishti, a.rimone) if x])).replace('\\', '/'), h])
    with open(os.path.join(meta, 'crop_info.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(crop_rows[0]))
        w.writeheader()
        for r in sorted(crop_rows, key=lambda r: (r['dataset'], r['id'])):
            w.writerow(r)
    for root, _, fs in os.walk(out):
        for fn in fs:
            p = os.path.join(root, fn)
            files[os.path.relpath(p, out).replace('\\', '/')] = sha256_file(p)
    lists = {k: v for k, v in files.items() if k.endswith('.txt')}
    counts = {f'{ds}_{t}': ({sp: len(v) for sp, v in split.items()} if ds == 'REFUGE' else {'test': len(sets[ds])})
              for ds in sets for t in TASKS}
    man = dict(record=RECORD, script='Thesis/analysis/w6_fundus/prep_fundus.py', script_sha256=sha256_file(os.path.abspath(__file__)),
               rng_seed=RNG_SEED, crop_frac=CROP_FRAC, shift_max=SHIFT_MAX, fov_rule=f'columns with >= {FOV_MIN_PIX} pixels red > {FOV_RED}',
               out_size=OUT_SIZE, jpeg_quality=JPEG_Q, counts=counts, split_list_sha256=lists,
               rimone_included=bool(a.rimone), files=files)
    json.dump(man, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
    # summary (no model result exists; these are data facts)
    print(f'package written: {out} ({len(files)} files, {sum(os.path.getsize(os.path.join(out, k)) for k in files) / 2**20:.0f} MiB, '
          f'{time.time() - t0:.0f} s)')
    print('counts', json.dumps(counts))
    for ds in sets:
        rows = [r for r in crop_rows if r['dataset'] == ds]
        print(f"{ds:10s} n {len(rows)} | FOV width {min(r['fov_width'] for r in rows)}-{max(r['fov_width'] for r in rows)} | "
              f"side {min(r['side'] for r in rows)}-{max(r['side'] for r in rows)} | OD fully inside crop "
              f"{sum(r['od_inside_crop'] for r in rows)} (shift halved {sum(r['shift_halved'] > 0 for r in rows)}) | OC outside OD (images) {sum(r['oc_outside_od_px'] > 0 for r in rows)} | "
              f"empty OC {sum(r['oc_empty'] for r in rows)} | empty after resize OD/OC {sum(r['od_empty_512'] for r in rows)}/"
              f"{sum(r['oc_empty_512'] for r in rows)} | OD frac {np.median([r['od_frac'] for r in rows]):.3f} median "
              f"({min(r['od_frac'] for r in rows):.3f}-{max(r['od_frac'] for r in rows):.3f}) | OC frac "
              f"{np.median([r['oc_frac'] for r in rows]):.3f}")
    for t in TASKS:
        print(f"prior mask {t}: area {prior[t]['prior_area_frac']:.3f}; DSC x100 " +
              ', '.join(f"{k} {v['mean_dsc_x100']:.2f}" for k, v in prior[t]['targets'].items()))
    for kind in ('shifted_crops', 'centred_crops'):
        for k, v in ovr[kind].items():
            print(f"overlap [{kind}] {k}: {v['n_target']} vs {v['n_source']} source | pairs {len(v['pairs'])} | flagged "
                  f"{len(v['excluded'])} {v['excluded'][:10]} | min Hamming {v['min_hamming']} | within 8: {v['within_8']}")
    print('EXCLUDED from every statistic (union):', json.dumps(ovr['excluded']))
    return out


if __name__ == '__main__':
    main()
