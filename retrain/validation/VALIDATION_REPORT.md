# Validation report (before delivery, 2026-11-24)

All tests ran on a local Windows machine without CUDA (Python 3.12.10, torch 2.9.1+cpu, 8 CPU threads). Logs are in `logs/`; the three notebooks executed by the end-to-end test are in `executed_notebooks/` (test mode: stand-in encoder, smoke settings; **their numbers are not results**).

**Result: 157 of 157 checks passed** (67 + 62 + 28).

The test scripts are included as a record. They run from the project's build folder (`Thesis/maddino_repro_build/validation/`), because they need the original study pipeline (`Thesis/release/WavDisNet_W3/pipeline/`), the study's CPU harness (`Thesis/v6_notebook_source_w6/local_tests/`) and the local data folders named at the top of each script.

## Why stand-ins

The DINOv2 weights (330 MB) and the official MADGNet metric code are fetched from the Internet at run time and were not used locally. Both pipelines therefore got the **same** stand-ins: the DINOv2 stand-in of the study's own CPU harness (`cpu_harness_core.py`: DINOv2's interface, built like the real model from the global random stream, then fixed weights) and the study's metric stand-in. Identical outputs from both pipelines show identical code paths: data loading and caching, augmentation draws, the LoRA wrapping and initialisation, the decoder, the loss, the optimiser and schedule, early stopping, checkpointing and resume, evaluation, the metric wiring and the files written. They say nothing about DINOv2 or the official metric definitions, which are the pinned official code on Kaggle.

## 1. `test_verbatim.py` — code and constants identical to the study (67 / 67)

* Reference: `release/WavDisNet_W3/pipeline/wavdisnet_v6_pipeline.py` (SHA-256 `8e403ebc63054da7`, checked); fundus profiles from `1efee822cb2061c2` (checked).
* 33 definitions marked `# [verbatim]` in `mad_dino.py` are AST-identical to the pipeline's. These include `structure_loss`, `LoRAQV`, `DinoSegNet`, `DinoSegModel`, `gpu_augment`, `rescale_batch`, `get_cache`, `_prep`, `_load_image`, `eval_pass`, `dsc_iou`, `hd95`, `_s_object_rows`, `verify_fast_smeasure`, `save_checkpoint`, `summarise_metrics` and `write_metrics`. Three figure helpers first listed as verbatim had gained an import line and were relabelled `[adapted]` (found by this test).
* All 23 dataset profiles are identical: names, folders, colour rule, epochs, split files, counts, SHA-256, grouping and notes. The profile order was corrected to the study's (found by this test).
* All protocol constants are identical: image size, multi-scale sizes, batch, memory safety, learning rates, weight decay, early-stopping fractions, augmentation, mixed precision, DINOv2 layers, patch, decoder widths, LoRA rank / alpha / targets / init seed, DINOv2 commit, URL and weight SHA-256, MADGNet commit, and the ImageNet statistics.

## 2. `test_equivalence.py` — original pipeline vs `mad_dino.py`, side by side (62 / 62)

Data: the local copies of the study datasets with the study's pinned split files (validated by SHA-256 in both pipelines). Debug settings for both: 2 epochs × 4 micro-batches (2 optimizer steps per epoch), 4 images per validation / test / target set, training at 256 px. Every run used 4 CPU threads.

| Run | Compared | Result |
|---|---|---|
| A — Kvasir-SEG, seed 42, with CVC-300, CVC-ColonDB, ETIS, CVC-ClinicDB-dev | `training_log.csv`, `epoch_metrics.csv` (time columns excluded), `best_model.pth` and `final_model.pth` (weights, optimizer, scheduler, scaler, every RNG state, epochs, validation DSC), validation metrics, per-image metrics and probability maps of all 5 evaluated sets | **bit-identical** |
| B — BUSI, seed 3407 (grey images), with STU | the same, 2 evaluated sets | **bit-identical** |
| C — Kvasir-SEG, seed 1234: `mad_dino` stopped by its time budget after epoch 1, then resumed; vs the original uninterrupted | the same, 5 evaluated sets | **bit-identical** (after the resume-log fix below) |
| D — `mad_dino` evaluate mode on the **original pipeline's** checkpoint of run A | per-image metrics and probability maps vs the original run's own evaluation, 5 sets | **identical** (max difference 0) |
| E — evaluate mode of **both** pipelines on that checkpoint (Kvasir-SEG test, CVC-ColonDB) | per-image metrics and probability maps | **bit-identical** |
| N — negative control: run A vs run C (different seeds) | training log and weights | differ (926 checkpoint entries), so the comparison detects differences |

**Found and fixed by this test:**
1. **Resume log.** The study's resume code rewrites the logs through `pd.read_csv` with its default float parser, which changed one logged loss by 1 ulp (`…0605` → `…0603`); weights and RNG states were already identical. The module now uses round-trip parsing, and the resumed log is bit-identical.
2. **Kaggle detection.** `os.path.isdir('/kaggle/working')` is true on a Windows machine that has a `C:\kaggle\working` folder (this one has). The module now requires Kaggle's environment variable, or Linux and that folder. The original pipeline has the same weakness, which did not matter in its tests.

## 3. `test_notebook.py` — the notebook end to end with a Jupyter kernel (28 / 28)

The built notebook was executed cell by cell (nbclient, `python3` kernel), with only cell [1]'s values overridden, in test mode (`MADDINO_STANDIN_MODULE`) with `SMOKE_TEST = True` (1 epoch × 4 steps, 8 images per evaluation set).

| Configuration | Checked | Result |
|---|---|---|
| NB1 — `MODE='train'`, `EXPERIMENT='busi'`, seeds 42 and 3407 (no GPU: one after the other) | every cell runs; both runs complete; run outputs (config, validation, manifest, logs, checkpoints, metrics, efficiency, learning curves, qualitative panels, target STU); probability maps and binary masks; per-image metrics with the study metrics + specificity + ASD; experiment-level tables; comparison rows all TEST ONLY; figures; report; zip | PASS (243 s) |
| NB2 — `MODE='evaluate'`, NB1's seed-42 checkpoint | every cell runs; outputs; evaluation equal to the run's own evaluation within 1e-4 (observed max difference 1.0e-5, see below) | PASS (65 s) |
| NB3 — `EXPERIMENT='custom'`: source from a manifest CSV with an automatic seeded split (60 PH2 images → 36 / 12 / 12), target from a folder layout with a `_mask` suffix, grey images and `mask_mode='nonzero'` (12 STU images) | every cell runs; split written to the run folder; target evaluated; custom data never compared | PASS (136 s); the first attempt found a bug (`auto_split` given by the user raised a duplicate-keyword error), now fixed |

**CPU noise between processes.** In NB2 the fresh evaluation process differed from the training process's own evaluation by at most 1.0e-5 in a per-image metric: probabilities differ in their last float bits and, once, one pixel at the 0.5 threshold. In the equivalence test (D, E) the same comparison gave exactly 0. The visible difference between the two settings is the thread count: each process used all 8 threads in the notebook test, but 4 in the equivalence test. This is a CPU floating-point effect, not a code difference. On the GPU the study found zero per-image difference between sessions (P3 check).

## 4. Not covered by these tests

A Kaggle GPU session with the real DINOv2 weights and the official MADGNet metric code: the memory probe at 448 px, mixed precision, two runs in parallel on two GPUs, and any reproduced number. These code paths are the study's, but this notebook has not run them yet. The first real session's comparison table (cell [8]) is the evidence for or against reproduction.
