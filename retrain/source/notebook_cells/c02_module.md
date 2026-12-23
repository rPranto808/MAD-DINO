## [2] The MAD-DINO code (`mad_dino.py`) and the recorded results (`reference_results.json`)

The next two cells write two files into the working folder; nothing is executed yet.

**`mad_dino.py`** is the MAD-DINO code path of the study pipeline (`wavdisnet_v6_pipeline.py`, SHA-256 `8e403ebc63054da7`, which trained every Kvasir-SEG, BUSI and ISIC 2018 run; its fundus version `1efee822cb2061c2` only adds dataset profiles). All other models and experiments of the study were removed. Each function carries a label:

* `# [verbatim]`: copied unchanged (checked against the pipeline with the Python AST);
* `# [adapted]`: the pipeline's statements in the same order, with settings taken from a run configuration instead of notebook globals (the docstring says what changed);
* `# [new]`: additions for this notebook (configurable datasets, specificity and ASD, test-time augmentation and post-processing options that are **off** by default, reports, comparison).

Before release, the module and the original pipeline were run side by side on the CPU with the same data, seed and stand-in encoder. Training logs, checkpoints (weights, optimizer, scheduler, scaler and RNG states), validation metrics, per-image metrics and probability maps were bit-identical, including a stop-and-resume and the evaluation of an original checkpoint. See `validation/VALIDATION_REPORT.md` in the package.

**`reference_results.json`** holds the recorded MAD-DINO results that this notebook compares with: per-seed dataset DSC (and IoU where recorded) for all 19 (source, dataset) pairs, the recorded best epochs, and the software environment of the original runs. It was generated from the project's rule outputs and run summaries, not typed by hand.
