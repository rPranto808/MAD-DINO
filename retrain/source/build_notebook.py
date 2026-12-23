"""Assembles MAD-DINO_Reproducibility_Kaggle.ipynb from notebook/c*.md|py, src/mad_dino.py and src/reference_results.json.
The module and the reference file are embedded as %%writefile cells, so the notebook is self-contained.
usage: python -I build_notebook.py <out.ipynb>"""
import glob, hashlib, json, os, sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
module = open(os.path.join(HERE, 'src', 'mad_dino.py'), encoding='utf-8').read()
reference = open(os.path.join(HERE, 'src', 'reference_results.json'), encoding='utf-8').read()
cells = []
for path in sorted(glob.glob(os.path.join(HERE, 'notebook', 'c*.*'))):
    text = open(path, encoding='utf-8').read().rstrip('\n')
    base = os.path.basename(path)
    if base.endswith('.md'):
        cells.append(new_markdown_cell(text))
    else:
        cells.append(new_code_cell(text))
    if base.startswith('c02_'):                 # right after the module description: the two %%writefile cells
        cells.append(new_code_cell('%%writefile mad_dino.py\n' + module.rstrip('\n')))
        cells.append(new_code_cell('%%writefile reference_results.json\n' + reference.rstrip('\n')))
nb = new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'pygments_lexer': 'ipython3'},
    'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isInternetEnabled': True, 'isGpuEnabled': True},
    'mad_dino': {'module_sha256': hashlib.sha256(module.encode()).hexdigest(),
                 'reference_sha256': hashlib.sha256(reference.encode()).hexdigest()}})
nbformat.validate(nb)
nbformat.write(nb, OUT)
print(f'{OUT}: {len(cells)} cells ({sum(c.cell_type == "code" for c in cells)} code), module SHA-256 '
      f'{hashlib.sha256(module.encode()).hexdigest()[:16]}')
