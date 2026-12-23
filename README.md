# MAD-DINO: reproduction code and stored results

This repository accompanies the manuscript *Low-rank adaptation of a frozen DINOv2 encoder for single-source medical image
segmentation: a controlled comparison in five modalities* (submission in preparation). It lets a reader check every number, table
and statistical figure in the paper without a GPU, and shows exactly how each training run was made.

**MAD-DINO** is a frozen DINOv2 ViT-B/14 encoder with LoRA (rank 8, alpha 8) on the query and value projections of all 12
blocks and a light convolutional decoder (2,257,313 trainable of 88,837,793 parameters). It is trained on one source dataset
and tested on unseen datasets, under the same protocol as the domain-generalisation network MADGNet.

## Quick start: reproduce the paper's numbers (CPU, no download)

```bash
git clone https://github.com/rPranto808/MAD-DINO.git
cd MAD-DINO
pip install -r requirements.txt
python reproduce.py
```

`reproduce.py` takes about 1.5 minutes on an 8-core laptop CPU. It ends with the line `75 / 75 checks passed` and writes `REPRODUCTION_REPORT.txt`. It exits with code 0 only if every check passes. In order, it:

1. checks every stored result file against `MANIFEST.sha256`;
2. reruns the 15 analyses recorded during the study (paired two-level bootstrap, 10,000 draws, fixed seeds) and compares
   each with the output saved when it was first run;
3. reruns the W9 analyses of the revision (BrEaST and BUS-UCLM, added baselines and controls, sensitivity
   analyses, lung CT) and compares them with their recorded outputs;
4. regenerates Fig. 2, Figs. S6 and S11 and Tables 1-8 and S2-S9;
5. compares every regenerated value with `paper/expected/`. Numbers must agree to 1e-9 relative. Table text must match the
   manuscript and supplement character by character, for every cell of the 15 tables.

`python reproduce.py --verify-only` runs only the manifest check.

## Main results

Mean DSC × 100 over images and five training runs. The difference is MAD-DINO minus MADGNet with its paired bootstrap interval
(97.5% for BrEaST, BUS-UCLM, PolypGen and BUS-BRA, 95% otherwise). All 19 test sets are in Tables 4 and 7 of the paper.

| Unseen test set (training set) | MADGNet | MAD-DINO | Difference |
|---|---|---|---|
| BrEaST (BUSI) | 65.89 | 71.82 | +5.93 [+2.67, +9.24] |
| BUS-UCLM (BUSI) | 61.55 | 71.24 | +9.69 [+6.45, +13.28] |
| PolypGen (Kvasir-SEG) | 77.43 | 82.94 | +5.51 [+4.25, +6.77] |
| BUS-BRA (BUSI) | 69.85 | 80.90 | +11.05 [+8.41, +13.03] |
| PH2 (ISIC 2018) | 90.36 | 92.45 | +2.09 [+0.87, +3.89] |
| Fundus, mean of three sets (REFUGE) | 71.05 | 80.27 | +9.22 [+6.76, +11.77], almost all from RIM-ONE DL |
| Drishti-GS1 (REFUGE) | 89.44 | 87.71 | −1.74 [−3.34, +0.04], not significant |
| MosMedData lung CT (COVID-19 CT) | 42.24 | 45.41 | +3.17 [−0.10, +7.25], not significant |

MAD-DINO has the higher mean on 18 of the 19 test sets; the interval lies above zero on 13. MAD-DINO trains 2.26 M parameters and
MADGNet 33.37 M. Full fine-tuning of the encoder trains 88.54 M and is more accurate than MAD-DINO on BrEaST (by 3.50 points)
and BUS-UCLM (by 4.38).

## A short guide for reviewers

* **Check the numbers:** run `python reproduce.py` (above), then open `REPRODUCTION_REPORT.txt`.
* **Check one table or figure:** the next section names the script behind each.
* **Read the model code:** the model and training loop are in `pipeline/`; `8e403ebc` is the version that trained MAD-DINO.
* **Check a training run:** `docs/RUNS.csv` lists every run with its seed, code version and notebook.
* **Check the splits:** `data/splits/` holds every split and grouping file, `data/preparation/` how the external sets were prepared.

## What the paper reports, and where it comes from

| In the paper | Produced by | Output |
|---|---|---|
| Tables 1-8, S2-S5, S7-S9 | `paper/build/make_paper_tables.py` | `paper/tables/tables_r2.md`, `.json` |
| Fig. 2 (accuracy overview) | `paper/build/make_fig_overview_r2.py` | `paper/figures/fig_overview_r2.png` |
| Fig. S6 (per-image DSC, PolypGen and BUS-BRA) | `paper/build/make_figures_r2.py` | `paper/figures/fig_ecdf_heldout_r2.png` |
| Fig. S11 (DSC of each run) | `paper/build/make_figures_r2.py` | `paper/figures/fig_runs_r2.png` |
| Fig. 3, Fig. S10 (example predictions) | `paper/qualitative/fig_qualitative.py` | needs the public dataset images, see below |
| "Higher mean on 18 of 19 test sets" | `paper/build/make_paper_tables.py` | `paper/build/recomputed/r2_tally19.json` |
| Main comparison U-P1 (BrEaST, BUS-UCLM; Table 3) | `study/analysis/w9_rules/w9_analysis.py` | `out/w9a/w9_analysis.txt` |
| Sensitivity analyses (Table S2) | `study/analysis/w9_rules/w9_sensitivity.py` | `out/w9s/w9_sensitivity.txt` |
| Lung CT (CT-P1) | `study/analysis/w9_rules/ct_analysis.py` | `out/ct_results.txt` |
| Dermoscopy (SK-P1), fundus (FD-P1) | `study/analysis/w5_skin_rules/sk_rules.py`, `w6_fundus_rules/fd_rules.py` | `paper/build/recomputed/` |
| Ablations, 2 x 2 isolation, nnU-Net | `study/analysis/w7_rules/`, `w8_rules/`, `w8b_rules/` | `paper/build/recomputed/` |
| Every other statistic in the text | `paper/build/make_tables.py`, `export_r1_values.py`, `ablation_extra_stats.py` | `paper/build/numbers.json`, `recomputed/r1_values.json` |

The three figures of the main text are in [`figures/`](figures/README.md), with their captions. Fig. 1 is a method diagram drawn in
PowerPoint, not generated from data. Its example tiles are real dataset images and predictions.

## How the evidence is organised

The paper calls the test part of each training dataset the seen test set and all other sets unseen test sets. The code and the
stored results use finer labels, which record how far each set had been used before the final model was chosen (the history is
also given in Section 4.1 and Supplementary S1 of the paper).

| Label in the code | Sets | How they are used |
|---|---|---|
| Seen (in-domain test) | Kvasir-SEG, BUSI, ISIC 2018, REFUGE, COVID-19 CT | test split of the training source |
| Development | CVC-300, CVC-ColonDB, ETIS-Larib, CVC-ClinicDB, STU | used while the model was designed |
| Exposed | PolypGen, BUS-BRA | scored once before the final model was fixed; reported post hoc |
| Untouched | BrEaST, BUS-UCLM | opened once, for the pre-specified test U-P1 |
| Extension tests | PH2 (SK-P1), REFUGE val / Drishti-GS1 / RIM-ONE DL (FD-P1), MosMedData (CT-P1) | tests fixed before their runs |

"Pre-specified" ("registered" in the code) means the test (sets, metric, statistic, decision rule) was written into the dated analysis plan of the project
before any model was run on these sets. It was not filed in a public registry.

Every result is reported, including the unfavourable ones. Full fine-tuning of the encoder was more accurate than MAD-DINO on
both BrEaST and BUS-UCLM (by 3.50 and 4.38 DSC points) while training 39 times as many parameters. At the training
scale the two models performed similarly in fundus images, with MAD-DINO lower on Drishti-GS1 (n.s.), and the difference in
lung CT was not significant. The paper presents MAD-DINO as an accuracy-cost choice, not as
the most accurate option.

## Repository layout

```
reproduce.py            one command: check, rerun, compare
figures/                the three figures of the main text, with captions
MANIFEST.sha256         SHA-256 of every shipped file
study/                  the stored results and analysis code, in the project's own folder layout
  kaggle_outputs/       per-image result tables and run summaries of every training session (no images, no checkpoints)
  analysis/             analysis rules and the outputs recorded when each analysis was first run
  thesis_build/         seen/unseen statistics and their recorded output
  v6_notebook_source/core_src/w3_compare.py   the statistics engine (SHA-256 pinned by the analysis scripts)
paper/build/            scripts that turn the analyses into the paper's numbers, tables and figures
paper/expected/         outputs recorded for the submitted manuscript, and its table text
paper/qualitative/      script, selection records and stored prediction maps for Fig. 3 and Fig. S10
pipeline/               the 11 versions of the training pipeline that produced the stored runs
notebooks/              the Kaggle notebooks that ran them (outputs cleared)
retrain/                a standalone notebook to retrain MAD-DINO on a chosen dataset (see its limits below)
data/splits/            every split, grouping and unit file, as pinned by SHA-256 in the pipeline
data/preparation/       preparation and audit scripts for the external sets, with their reports (text only)
data/fundus/            fundus package manifest and crop parameters
data/derived/           lesion-size fractions computed from the ground-truth masks
docs/RUNS.csv           every stored run: arm, seed, the pipeline version that trained it, its notebook
docs/PATH_CHANGES.md    the only lines that differ from the project's own scripts
docs/REDACTION.md       account names removed from stored paths
```

## Training runs and their code

Every run stored in `study/kaggle_outputs` records the SHA-256 of the pipeline file it ran. `docs/RUNS.csv` lists all 272
runs with that version and the notebook that embeds it. The pipeline files in `pipeline/` are byte-identical to the
`%%writefile` cell of their notebook.

| Pipeline | Notebook(s) | Arms trained |
|---|---|---|
| `405864d3` | `WavDisNet_v6_final_S1` | MADGNet; wavelet-augmentation variants of an earlier project phase (`aug*`) |
| `efdfb4bc` | `WavDisNet_v6_final_S2`-`S4` | MADGNet (BUSI, COVID-19 CT); `aug*` variants |
| `9d4f526e` | `WavDisNet_v2_W_S1` | frozen DINOv2 with the decoder (`dino`), with augmentation (`dino_aug`) |
| `89903243` | `WavDisNet_v2_W_S2` | `dino_hr_aug`, `dino_aug_r` |
| `8e403ebc` | `WavDisNet_v2_W_S3`, `W_S4`, `W_E`, `W_SK` | **MAD-DINO** (`dino_lora`: Kvasir-SEG, BUSI, ISIC 2018); `dino_lora_aug`; MADGNet (ISIC 2018) |
| `c3c801c1` | `WavDisNet_v2_W_S5` | design probes (`dino_lclora`, `dino_lora_hr`) |
| `1efee822` | `WavDisNet_v2_W_FD` | MADGNet and MAD-DINO, optic disc and cup (REFUGE) |
| `5793cb7e` | `MAD-DINO_W7_shardA`-`C` | ablations: full fine-tuning, LoRA on q, k, v, rank 4, rank 16 |
| `28613db3` | `MAD-DINO_W8_partA`, `W8_partB_s1`-`s5`, `W9_CT` | linear-head isolation arms; nnU-Net sessions; MAD-DINO on COVID-19 CT |
| `9e88f3b0` | W9 `UF`, `B_SL`, `B_RC`, `B_SAM` as run | full fine-tuning and q, k, v (untouched sets); MADGNet with MAD-DINO's loss; RandConv; SAM with LoRA |
| `3f92b85b` | W9 `B_MD`, `UC`, and the shipped W9 notebooks | MADGNet with the DINOv2 + LoRA encoder; BUS-UCLM scoring of the `9e88f3b0` runs |

`dino_lora_r` is a fresh MAD-DINO run repeated in each later session as a control. The W9 notebooks shipped here embed
`3f92b85b`, which fixes two faults found after the first W9 sessions (the format of the BUS-UCLM duplicate list, and a shape
check in the verification of the MD arm). The four `9e88f3b0` sessions trained with the earlier file, which is in `pipeline/`.
Their BUS-UCLM scores come from the evaluation-only notebook `MAD-DINO_W9_UC` (`3f92b85b`).

nnU-Net v2 (version 2.8.1, `nnUNetTrainer_100epochs`) was installed from PyPI in the W8 Part B notebooks. It was trained for
100 epochs instead of its default 1,000 because of the GPU time limit. The paper reports it as a reference with this
limitation and does not use it to rank the models.

## Retraining

The stored runs were made on Kaggle (2 x NVIDIA T4) with the notebooks in `notebooks/`; each run folder records its software
environment. Each
notebook clones third-party code at a pinned commit and downloads its pretrained weights (SHA-256 recorded):

* DINOv2: `facebookresearch/dinov2` at `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, ViT-B/14 weights `dinov2_vitb14_pretrain.pth`;
* MADGNet: `Inha-CVAI/MADGNet` at `4f62578dcaddfe880ecc2f489e5e8b5ab395711c`;
* Segment Anything (SAM-LoRA baseline only): `sam_vit_b_01ec64.pth`.

RandConv is our own re-implementation inside the pipeline (`randconv_augment`).

`retrain/` holds a single notebook that retrains MAD-DINO on Kvasir-SEG, BUSI, ISIC 2018 or REFUGE (or your own data) and
compares the result with the recorded runs. Its code was checked against the study pipeline (`8e403ebc`) on a CPU with a
stand-in encoder: training logs, checkpoints and per-image metrics were bit-identical. **It has not yet been run on a GPU with
the real DINOv2 weights**, so no GPU reproduction is claimed for it. GPU training is not bit-deterministic, so retrained
numbers will be close to, not identical with, the stored ones.

## Data

No dataset, mask or checkpoint is redistributed: every dataset has its own licence. The only dataset images here are the few
examples inside Figs. 1 and 3 (`figures/`). `data/README.md` explains how to rebuild the
folders the pipeline expects from the official sources, using the split files in `data/splits/`. The pipeline refuses to run
if a split file differs from its pinned SHA-256. The datasets and their papers are cited in the manuscript.

`reproduce.py` needs none of the datasets. It uses the stored per-image results. Where an analysis needs lesion sizes, it reads
the foreground fractions in `data/derived/mask_fraction.json`, computed from the masks with the analysis code's own function.

## Changes from the project files

The analysis code and results are copied from the project. Three kinds of change were needed, and all are listed:

* **Folder locations** were made relative to the repository in 13 places in 9 analysis and paper scripts, and in the
  qualitative-figure script (`docs/PATH_CHANGES.md`). When the masks are absent, `w3_lib.mask_sizes` reads the stored lesion
  sizes instead. `paper/build/make_paper_tables.py` is new: it is the manuscript's own table code, writing text instead of Word.
* **Kaggle account names** inside stored data paths were replaced by `<kaggle-user>` (`docs/REDACTION.md`). No analysis reads
  them, and `reproduce.py` shows that every output is unchanged.
* **Notebooks**: outputs and Kaggle metadata were cleared, and account names were replaced. Code cells are otherwise unchanged.

Recorded outputs still contain the folder names of the machine on which they were first computed. The comparison ignores
strings that are file locations.

## Requirements

Python 3.10 or newer. The reproduction was tested with Python 3.12.10, NumPy 2.2.6, SciPy 1.16.3 and Matplotlib 3.10.7
(`requirements.txt` pins these). Other versions of NumPy may change the bootstrap draws, and the last digits would then differ.

## Licence

The code in this repository is released under the MIT licence (`LICENSE`). Third-party code is not redistributed; see
`THIRD_PARTY_NOTICES.md`. The split files list image identifiers of public datasets, which remain under their own terms.
The MIT licence does not cover the dataset images shown inside Figs. 1 and 3 (`figures/README.md`).

## Citation

Citation details will be added when the paper is published.
