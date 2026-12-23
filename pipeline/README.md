# Training pipeline versions

Each file is the `%%writefile wavdisnet_v6_pipeline.py` cell of a notebook in `../notebooks/`, saved byte for byte. Its name
carries the first 8 hex digits of its SHA-256, the value every run records in its `final_run_report.txt` ("pipeline SHA-256").
`../docs/RUNS.csv` maps each stored run to its version, and the main README describes what each version trained.

The pipeline is meant to run inside its notebook on Kaggle (2 x NVIDIA T4, internet on). The notebook cells before it set the
data paths and install or clone the pinned dependencies. Version `9e88f3b0` is not embedded in any shipped notebook: it is the
file the first four W9 sessions ran, before the fixes in `3f92b85b`.
