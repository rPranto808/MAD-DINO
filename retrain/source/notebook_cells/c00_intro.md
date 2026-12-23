# MAD-DINO — reproducibility notebook (Kaggle, GPU T4 × 2)

**MAD-DINO** (Modality-Agnostic, Domain-Generalizable DINO) is a frozen **DINOv2 ViT-B/14** encoder with **LoRA on the query and value projections of all 12 blocks** (rank 8, alpha 8) and a **light convolutional decoder**: 2,257,313 trainable parameters out of 88,837,793. It is trained on one source dataset with **MADGNet's region loss and training protocol**, then tested on unseen datasets.

This notebook does everything in one place:

1. **you choose** the experiment (one of the five reported ones, or your own dataset) and the data folders in cell **[1]**;
2. it checks the environment, fetches the pinned DINOv2 code and weights and the official MADGNet metric code, and validates every dataset (split files, counts, overlaps) **before** any training;
3. it trains one MAD-DINO run per seed, **two runs in parallel on Kaggle's two T4 GPUs** (one per GPU; one GPU or a CPU smoke test also work);
4. **immediately after each run**, it evaluates the best checkpoint on the source's test split (seen domain) and on every configured unseen dataset, with no training or fine-tuning on them;
5. it reports per-image and per-dataset metrics, seen/unseen tables, curves, qualitative panels (input, ground truth, prediction, overlay), probability maps, runtime, GPU memory and parameter counts;
6. it **compares the reproduced numbers with the recorded results of the study** and says, for every dataset, whether the result was reproduced, and how.

### How to run (Kaggle)
1. *File → Import notebook*, then attach the datasets you need (cell [1] lists them). *Settings*: **Accelerator = GPU T4 × 2**, **Internet = ON** (DINOv2 and the MADGNet metric code are fetched from GitHub at pinned commits).
2. Edit cell **[1]** only (experiment, seeds, paths).
3. *Save Version → Save & Run All*. Everything is written to `OUTPUT_DIR`; the last cell zips it for download.

### What "reproduced" means here
| Status | Meaning |
|---|---|
| **EXACT** | The **original checkpoints** were re-evaluated (`MODE = 'evaluate'`) and every seed is within 0.01 DSC points of the recorded value. |
| **CLOSE** | Retrained runs whose seed-mean DSC is within the tolerance of the recorded mean (at least 1 point; more where the recorded seed spread is larger). GPU training is not bit-deterministic (the bilinear-upsampling backward pass has no deterministic CUDA kernel), so a retrained run is a new draw from the same seed distribution, not a copy. |
| **DIFFERENT** | Outside the tolerance. The notebook prints the evidence needed to investigate (per seed, training dynamics, environment, data). |
| **NO REFERENCE** | No recorded MAD-DINO result exists for this dataset (e.g. your own data): an unverified reconstruction. |
| **TEST ONLY** | Smoke-test, stand-in or modified-protocol runs: never compared. |

Nothing in this notebook claims a reproduction it has not measured: the comparison table is computed from the outputs of this session.
