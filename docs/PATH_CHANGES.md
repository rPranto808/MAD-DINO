# Lines changed from the project copies

The scripts below are the project's own scripts. Only these lines differ: folder locations were made relative to the repository, and `w3_lib.mask_sizes` reads the lesion-size fractions in `data/derived/mask_fraction.json` when the masks are not present. Every other byte is unchanged.

## `study/analysis/w3_stage_rules/w3_lib.py`

```diff
- SEEN = r'E:/Projects/Frequency Adaptive & SSL/Seen'
+ SEEN = os.environ.get('MADDINO_SEEN_ROOT', 'not-available')                # dataset folders (optional, see data/README.md)
```

## `study/analysis/w3_stage_rules/w3_lib.py`

```diff
- UNSEEN = r'E:/Projects/Frequency Adaptive & SSL/Unseen/Unseen_Test_Datasets'
+ UNSEEN = os.environ.get('MADDINO_UNSEEN_ROOT', 'not-available')
+ MASK_FRACTION = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'data', 'derived', 'mask_fraction.json')
```

## `study/analysis/w3_stage_rules/w3_lib.py`

```diff
-     from PIL import Image
-     spec = MASKS[target]
- 
+     spec = MASKS[target]
+     if not os.path.exists(spec[1]):    # repository: the masks are not redistributed; use the fractions computed from them
+         return json.load(open(MASK_FRACTION, encoding='utf-8'))[target]
+     from PIL import Image
+ 
```

## `paper/build/make_tables.py`

```diff
- TH = r'E:/Projects/WavDisNet/Thesis'
+ TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
```

## `paper/build/export_r1_values.py`

```diff
- TH = r'E:/Projects/WavDisNet/Thesis'
+ TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
```

## `paper/build/make_figures_r2.py`

```diff
- TH = r'E:/Projects/WavDisNet/Thesis'
+ TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
```

## `paper/build/rerun_recorded.py`

```diff
- TH = r'E:/Projects/WavDisNet/Thesis'
+ TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
```

## `paper/build/rerun_recorded.py`

```diff
- r'E:/Projects/Modality Agonistic/WavDisNet_W6_fundus'
+ os.path.join(HERE, '..', '..', 'data', 'fundus')
```

## `paper/build/ablation_extra_stats.py`

```diff
- TH = 'E:/Projects/WavDisNet/Thesis'
+ TH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'study')).replace(os.sep, '/')
```

## `paper/build/make_fig_overview_r2.py`

```diff
- open(r'E:/Projects/WavDisNet/Thesis/analysis/w9_ct_2026-12-20/ct_results.json', encoding='utf-8')
+ open(os.path.join(HERE, '..', '..', 'study', 'analysis', 'w9_ct_2026-12-20', 'ct_results.json'), encoding='utf-8')
```

## `study/analysis/w9_rules/w9_analysis.py`

```diff
- RECOMP = os.path.join(HERE, '..', '..', '..', 'Paper', 'build', 'recomputed')
+ RECOMP = os.path.join(HERE, '..', '..', '..', 'paper', 'build', 'recomputed')
```

## `study/analysis/w9_rules/w9_sensitivity.py`

```diff
- RECOMP = os.path.join(TH, '..', 'Paper', 'build', 'recomputed')
+ RECOMP = os.path.join(TH, '..', 'paper', 'build', 'recomputed')
```

## `study/analysis/w9_rules/w9_sensitivity.py`

```diff
- os.path.join(TH, '..', 'Paper', 'build', 'numbers.json')
+ os.path.join(TH, '..', 'paper', 'build', 'numbers.json')
```

## `paper/qualitative/fig_qualitative.py` (from the project's `Paper/build/fig_qualitative_600dpi.py`)

```diff
- HERE = r'E:/Projects/WavDisNet/Thesis/thesis_build'   # evidence files of the thesis build
+ HERE = os.path.dirname(os.path.abspath(__file__))    # this folder: evidence/ and maps/
- TH = os.path.abspath(os.path.join(HERE, '..'))
- KO = os.path.join(TH, 'kaggle_outputs')
- UNSEEN = r'E:/Projects/Frequency Adaptive & SSL/Unseen/Unseen_Test_Datasets'
+ UNSEEN = os.environ['MADDINO_UNSEEN_ROOT']   # folder with ETIS-LaribPolypDB/, STU-Hospital-master/, PH2/ (images/, masks/)
- FUNDUS = r'E:/Projects/Modality Agonistic/WavDisNet_W6_fundus'
+ FUNDUS = os.environ['MADDINO_FUNDUS_ROOT']   # fundus package rebuilt with data/preparation/prep_fundus.py
- QMAPS = os.path.join(KO, 'w7_shardA_2026-11-26', 'raw', 'qualitative_maps')
+ QMAPS = os.path.join(HERE, 'maps', 'qualitative_maps')
- FDP = os.path.join(KO, 'fd1_2026-11-21', 'raw', 'fd_predictions')
+ FDP = os.path.join(HERE, 'maps', 'fd_predictions')
- sys.argv += [] if len(sys.argv) > 1 else [os.path.join(HERE, 'figures')]
+ sys.argv += [] if len(sys.argv) > 1 else [os.path.join(HERE, '..', 'figures')]
```
