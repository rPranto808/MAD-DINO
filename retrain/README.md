# MAD-DINO — reproducibility package

**MAD-DINO** (Modality-Agnostic, Domain-Generalizable DINO) segments medical images from one source domain and is tested on unseen domains. It consists of a frozen DINOv2 ViT-B/14 encoder, LoRA on the query and value projections of all 12 blocks (rank 8, alpha 8) and a light convolutional decoder. It has 2,257,313 trainable parameters out of 88,837,793 and is trained with MADGNet's region loss and protocol.

This package holds **one Kaggle notebook** that trains MAD-DINO on a chosen dataset (two runs in parallel on Kaggle's T4 × 2) and then evaluates it automatically on the seen test split and on unseen datasets. It also compares every number with the recorded results of the study.

| File | What it is |
|---|---|
| `MAD-DINO_Reproducibility_Kaggle.ipynb` | The notebook. It is self-contained: it writes `mad_dino.py` and `reference_results.json` itself. |
| `README.md` | This file: setup, data, configuration, execution, outputs. |
| `requirements.txt` | Package versions (the recorded study environment, and what was tested locally). |
| `DATASET_ADAPTER_AND_REPRODUCTION.md` | How to prepare the study's datasets, reproduce each reported experiment, and add your own dataset. |
| `IMPLEMENTATION_AUDIT.md` | Every difference from the study code, what was verified and how, and what is still unverified. |
| `source/` | The same `mad_dino.py` and `reference_results.json` as files, the notebook's cell sources, and the scripts that built the notebook and the reference file. |
| `validation/VALIDATION_REPORT.md` | The report of the local tests run before delivery (their logs are not included here). |

## 1. Setup on Kaggle

1. **Import** `MAD-DINO_Reproducibility_Kaggle.ipynb` (*Create → New Notebook → File → Import notebook*).
2. **Settings**: *Accelerator* = **GPU T4 × 2**; *Internet* = **ON**. The notebook clones DINOv2 (commit `7764ea0f`) and MADGNet (commit `4f62578d`, for its metric code) from GitHub and downloads the official DINOv2 ViT-B/14 weights (330 MB, SHA-256 checked).
3. **Inputs** (*Add Input*), depending on the experiment:

| Experiment (`EXPERIMENT`) | Attach | Folder found automatically |
|---|---|---|
| `kvasir`, `busi`, `isic2018` | the v5 datasets (Kaggle dataset `wavdisnet-v5-datasets`) | `WavDisNet_v5_SEEN`, `WavDisNet_v5_UNSEEN` |
| `kvasir` / `busi` with `INCLUDE_LOCKED_SETS = True` | the locked-set dataset (`wavdisnet-locked-p3`) | parent of `PolypGen_locked` / `BUSBRA_locked` |
| `refuge_od`, `refuge_oc` | the fundus package (`WavDisNet_W6_fundus`) | `WavDisNet_W6_fundus` |
| `MODE = 'evaluate'` with checkpoints of the study | the checkpoint files (not released with this repository) | set `CHECKPOINTS` to its `w3_checkpoints/results_v5/*__dino_lora__*/best_model.pth` |
| `custom` | your dataset(s) | set `path` in `CUSTOM_SOURCE` / `CUSTOM_TARGETS` |

The study's prepared copies of these datasets are not redistributed here, because each dataset has its own licence. Rebuild the folders from the public sources as described in `DATASET_ADAPTER_AND_REPRODUCTION.md`; the split files are in `../data/splits/` of this repository. The notebook checks every split file against the study's SHA-256 (`STRICT_SPLITS = True`), so it cannot silently run on different splits.

## 2. Configuration (cell [1] only)

| Setting | Default | Meaning |
|---|---|---|
| `MODE` | `'train'` | `'train'`: train (one run per seed) and evaluate automatically; `'evaluate'`: evaluate checkpoints only |
| `EXPERIMENT` | `'kvasir'` | `kvasir`, `busi`, `isic2018`, `refuge_od`, `refuge_oc` (the reported experiments) or `custom` |
| `SEEDS` | `[42, 1234, 2024, 3407, 777]` | the study's five seeds |
| `INCLUDE_LOCKED_SETS` | `False` | also evaluate PolypGen / BUS-BRA |
| `SEEN_ROOT`, `UNSEEN_ROOT`, `LOCKED_ROOT`, `FUNDUS_ROOT` | `''` | data folders (`''` = found in `/kaggle/input`) |
| `CUSTOM_SOURCE`, `CUSTOM_TARGETS` | example | your datasets (see the adapter guide) |
| `CHECKPOINTS` | `[]` | evaluate mode: `best_model.pth` files |
| `PROTOCOL_OVERRIDES`, `EPOCHS` | `{}`, `None` | leave empty to reproduce; any change labels runs "modified protocol" |
| `OUTPUT_DIR` | `/kaggle/working/mad_dino_outputs` | all outputs |
| `GPUS` | `'auto'` | all visible GPUs, one run per GPU |
| `SESSION_LIMIT_HOURS` | `12.0` | runs that cannot finish stop cleanly and resume next session |
| `PREVIOUS_OUTPUT`, `RESUME` | `''`, `True` | continue an earlier session |
| `SAVE_PREDICTIONS`, `STRICT_SPLITS`, `EXPORT_CHECKPOINTS` | `True`, `True`, `False` | outputs and checks |
| `SMOKE_TEST` | `False` | 1 epoch × 4 steps, 8 images per set: a pipeline check (also on a CPU); never results |

**The verified protocol** (the defaults; `mad_dino.PROTOCOL`): 352 px images; multi-scale training at 256 / 352 / 448 px; horizontal and vertical flips (p = 0.5) and ±5° rotation; Adam with learning rate 1e-4 → 1e-6 (cosine, stepped per epoch), no weight decay; batch 8 × 2 accumulation steps = 16; mixed precision. Epochs: colonoscopy 50, all others 100. Early stopping has patience max(10, 20 % of the epochs) and never stops before 30 % of them. The best validation DSC (threshold 0.5) selects the checkpoint. Evaluation uses threshold 0.5, no test-time augmentation and no post-processing. Loss: MADGNet's region term (unweighted mean BCE + boundary-weighted IoU, as released). LoRA: rank 8, alpha 8, on q and v of all 12 blocks, A initialised under a fixed seed 0, B = 0. Decoder: blocks 3 / 6 / 9 / 12 → 1×1 conv 128 each → 3×3 conv-BN-ReLU 256; detail branch of two stride-2 3×3 conv-BN-ReLU (32, 64); head 3×3 conv-BN-ReLU 128 → 1×1 conv.

## 3. Execution

*Save Version → Save & Run All*. The notebook runs these steps:

| Cell | Step |
|---|---|
| [3] | Packages, GPUs, the pinned DINOv2 / MADGNet code and the weights (SHA-256 checked) |
| [4] | Experiment plan; validation of every dataset before training (split SHA-256, counts, overlaps, groups); fundus package manifest |
| [5] | Model self-checks: parameter counts, LoRA identity at initialisation, shapes, gradients, checkpoint round trip |
| [6] | One process per run, one run per GPU; live progress; automatic evaluation of each best checkpoint on the seen test split and every target |
| [7] | Per-image, per-run and per-dataset tables; consolidated seen / unseen table |
| [8] | Comparison with the recorded results (EXACT / CLOSE / DIFFERENT / NO REFERENCE / TEST ONLY) and the discrepancy investigation |
| [9] | Training / validation curves, reproduced vs recorded DSC, qualitative panels (input, ground truth, prediction, probability, overlay) |
| [10] | Runtime, GPU memory, parameters, FLOPs, latency |
| [11] | `REPRODUCTION_REPORT.md` and `mad_dino_results.zip` |

**Expected time** with the five seeds on T4 × 2 (two runs in parallel, three rounds), based on the recorded run times of the study. Per run, the Kvasir-SEG process took 0.45–0.62 h and BUSI 0.40–0.53 h. The ISIC 2018 training loop took 0.83–1.31 h and the REFUGE disc and cup loops 0.16–0.33 h, plus evaluation. Expect about 2 h for `kvasir` or `busi`, 4–5 h for `isic2018` and 1–1.5 h for each fundus task, plus about 10 minutes of setup. A session that runs out of time stops cleanly, and the next session resumes it.

**Smoke test first** (recommended, about 10 minutes): `SMOKE_TEST = True`, `SEEDS = [42]`. This checks data, model, training, evaluation and reports without spending GPU hours. Its numbers are not results.

## 4. Outputs (`OUTPUT_DIR`)

* `experiment_config.json`, `environment.json`, `pip_freeze.txt`, `model_self_checks.json`, `dataset_validation/`
* `runs/<source>__dino_lora__seed<seed>/`: `config.json`, `dataset_validation.json`, `dataset_manifest.json`, `training_log.csv` (every micro-batch), `epoch_metrics.csv`, `best_model.pth`, `final_model.pth`, `validation_metrics.json`, `test_metrics.json`, `tables/per_image_metrics.csv`, `tables/efficiency.json`, `predictions/` (probability maps), `predictions_mask/` (binary masks), `figures/`, `unseen/<target>/…` (the same per target), `timing.json`, `run_summary.json`
* `results/`: `per_run_results.csv`, `per_image_metrics_all.csv`, `summary_by_dataset.csv`, `seen_unseen_table.csv`, `reproduction_comparison.csv`, `reproduction_investigation.json`, `runtime_and_efficiency.csv`
* `figures/`, `REPRODUCTION_REPORT.md`, and `../mad_dino_results.zip`

The checkpoint format is the study's (`wavdisnet-v5-checkpoint/1`, variant `dino_lora`), so the notebook can evaluate the study's checkpoints, and the study's pipeline can evaluate this notebook's checkpoints.

## 5. What has been verified, and what has not

* **Verified locally before delivery** (`validation/VALIDATION_REPORT.md`). Every function marked verbatim is identical to the study pipeline (Python AST), and so are the dataset profiles and protocol constants. The module was run side by side with the original pipeline on the CPU, on real data with the study's split files and a shared stand-in encoder. Training logs, checkpoints, validation metrics, per-image metrics and probability maps were bit-identical, including a stop-and-resume and the evaluation of an original checkpoint. The notebook itself was executed end to end in train, evaluate and custom-dataset configurations (smoke test, stand-in encoder).
* **Not verified before delivery**: a run on Kaggle GPUs with the real DINOv2 weights and the official MADGNet metric code. Those code paths are copied from the study pipeline, which ran them on Kaggle, but this notebook has not yet run them. The first real session will show the comparison table. **No reproduction is claimed until that table exists.**
