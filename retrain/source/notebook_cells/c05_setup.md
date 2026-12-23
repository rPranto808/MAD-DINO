## [3] Environment, GPUs and pinned external code

This cell checks the Python packages, detects the GPUs (Kaggle T4 × 2: two runs in parallel, one per GPU; one GPU: runs one after another), and fetches the external code at the exact versions the study used:

* **DINOv2** (official repository, commit `7764ea0f`) and the official **ViT-B/14 weight file**; its SHA-256 must equal the one recorded by the study (`0b8b82f8…`), otherwise the notebook stops;
* **MADGNet** (official repository, commit `4f62578d`): only its metric code (`BMIS_Metrics_Calculator`: DSC, IoU, weighted F-measure, S-measure, E-measure, MAE) is used, so that every metric is computed exactly as in the study.

Nothing is installed: the packages of the Kaggle GPU image are used, and their versions are recorded in `OUTPUT_DIR/environment.json`.
