"""Copies the deliverables into the package folder and writes MANIFEST.sha256. Nothing outside the package folder is changed.
usage: python -I assemble_package.py <notebook.ipynb> <package dir>"""
import glob, hashlib, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NB, PKG = sys.argv[1], sys.argv[2]
os.makedirs(PKG, exist_ok=True)
shutil.copy(NB, os.path.join(PKG, 'MAD-DINO_Reproducibility_Kaggle.ipynb'))
for f in ('README.md', 'requirements.txt', 'DATASET_ADAPTER_AND_REPRODUCTION.md', 'IMPLEMENTATION_AUDIT.md'):
    shutil.copy(os.path.join(HERE, 'docs', f), os.path.join(PKG, f))
src = os.path.join(PKG, 'source')
os.makedirs(os.path.join(src, 'notebook_cells'), exist_ok=True)
for f in ('mad_dino.py', 'reference_results.json'):
    shutil.copy(os.path.join(HERE, 'src', f), os.path.join(src, f))
for f in ('build_reference.py', 'build_notebook.py', 'assemble_package.py'):
    shutil.copy(os.path.join(HERE, f), os.path.join(src, f))
for f in glob.glob(os.path.join(HERE, 'notebook', 'c*.*')):
    shutil.copy(f, os.path.join(src, 'notebook_cells', os.path.basename(f)))
val = os.path.join(PKG, 'validation')
os.makedirs(val, exist_ok=True)
for f in ('test_verbatim.py', 'test_equivalence.py', 'test_notebook.py', 'standin.py', 'VALIDATION_REPORT.md'):
    shutil.copy(os.path.join(HERE, 'validation', f), os.path.join(val, f))
if os.path.isdir(os.path.join(val, 'madgnet_standin')):
    shutil.rmtree(os.path.join(val, 'madgnet_standin'))
shutil.copytree(os.path.join(HERE, 'validation', 'madgnet_standin'), os.path.join(val, 'madgnet_standin'),
                ignore=shutil.ignore_patterns('__pycache__'))
for sub in ('executed_notebooks',):
    d = os.path.join(HERE, 'validation', sub)
    if os.path.isdir(d):
        if os.path.isdir(os.path.join(val, sub)):
            shutil.rmtree(os.path.join(val, sub))
        shutil.copytree(d, os.path.join(val, sub))
logs = os.path.join(HERE, 'validation', 'logs')
if os.path.isdir(logs):
    if os.path.isdir(os.path.join(val, 'logs')):
        shutil.rmtree(os.path.join(val, 'logs'))
    shutil.copytree(logs, os.path.join(val, 'logs'))
lines = []
for root, _, files in os.walk(PKG):
    for f in sorted(files):
        p = os.path.join(root, f)
        rel = os.path.relpath(p, PKG).replace(os.sep, '/')
        if rel == 'MANIFEST.sha256' or '__pycache__' in rel:
            continue
        lines.append(f'{hashlib.sha256(open(p, "rb").read()).hexdigest()}  {rel}')
open(os.path.join(PKG, 'MANIFEST.sha256'), 'w', newline='\n').write('\n'.join(sorted(lines, key=lambda s: s[66:])) + '\n')
print(f'{PKG}: {len(lines)} files + MANIFEST.sha256')
