"""Rebuild the PREPARED folder of a locked set from its raw download, applying the FROZEN check result (no new decision).

Used when the prepared folder is lost (2026-10-29: D:\\WavDisNet_locked_sets no longer exists). Nothing is re-checked or
re-decided: the exclusions are read from the frozen check report, and the rebuilt folder must reproduce every file hash of
the frozen prepared_sha256.txt (file list and SHA-256 identical), otherwise the rebuild is reported as FAILED and must not be
used. No model, no image is looked at; the files are copied byte for byte exactly as locked_set_check.py writes them.

usage: python -I locked_set_rebuild.py <set> <raw_root> <frozen_check_dir> <new_prepared_dir> <out_json>
"""
import csv, hashlib, json, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from locked_set_check import ADAPTERS, verify_manifest   # noqa: E402  (same adapter and manifest check as the frozen run)

set_name, raw_root, frozen, prep, out_json = sys.argv[1:6]
recs, terms, manifest, base = ADAPTERS[set_name](raw_root)
n_man, bad_man = verify_manifest(manifest, base)
print(f'{set_name}: {len(recs)} records | raw files vs frozen manifest: {n_man} files, {len(bad_man)} mismatched', flush=True)
if bad_man:
    raise SystemExit(f'STOP: {len(bad_man)} raw files differ from the frozen manifest, e.g. {bad_man[:5]}')
excluded = {r['id'] for r in csv.DictReader(open(os.path.join(frozen, 'exclusions.csv'), encoding='utf-8'))}
kept = [r for r in recs if r['id'] not in excluded]
# --- identical to the prepared-folder block of locked_set_check.main() ---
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
# --- comparison with the frozen hashes ---
sha = {}
for root, _, files in os.walk(prep):
    for f in files:
        p = os.path.join(root, f)
        sha[os.path.relpath(p, prep).replace('\\', '/')] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
want = {}
for line in open(os.path.join(frozen, 'prepared_sha256.txt'), encoding='utf-8'):
    h, k = line.rstrip('\n').split('  ', 1)
    want[k] = h
missing = sorted(set(want) - set(sha))
extra = sorted(set(sha) - set(want))
differ = sorted(k for k in set(sha) & set(want) if sha[k] != want[k])
res = dict(set=set_name, raw_root=raw_root, frozen_check=frozen, prepared=prep, records=len(recs), excluded=sorted(excluded),
           kept=len(kept), manifest_files=n_man, manifest_mismatched=len(bad_man), prepared_files=len(sha),
           frozen_files=len(want), missing=missing, extra=extra, differ=differ,
           test_txt_sha256=sha.get('test.txt'), units_csv_sha256=sha.get('units.csv'),
           result='IDENTICAL' if not (missing or extra or differ) else 'FAILED')
json.dump(res, open(out_json, 'w'), indent=1)
print(json.dumps({k: (v if not isinstance(v, list) or len(v) < 6 else v[:5] + ['...']) for k, v in res.items()}, indent=1))
