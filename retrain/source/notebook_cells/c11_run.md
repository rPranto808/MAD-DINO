## [6] Training runs and automatic evaluation

Each run is one process (`python mad_dino.py train <config>`) pinned to one GPU: on Kaggle's T4 × 2, two seeds train at the same time, as in the study. Every run:

1. validates its datasets again and caches the images at 352 px;
2. builds MAD-DINO (seeded), checks that the protocol batch (8 × 2 accumulation steps) fits in 80 % of the GPU memory at 448 px;
3. trains with Adam (1e-4 → 1e-6, cosine, per epoch), batch 16, multi-scale 256 / 352 / 448 px, flips and ±5° rotation, mixed precision, early stopping on the validation DSC (patience max(10, 20 %), never before 30 % of the epochs);
4. reloads the best-validation checkpoint and evaluates it **immediately** on the source's test split and on every target (threshold 0.5, no test-time augmentation, no post-processing, as in the study);
5. writes per-image metrics, probability maps, binary masks, figures, efficiency and timing into `OUTPUT_DIR/runs/<source>__dino_lora__seed<seed>/`.

A run that would exceed the session time stops cleanly after an epoch and **resumes** from its last checkpoint the next time the notebook runs (same `OUTPUT_DIR`, or `PREVIOUS_OUTPUT` = the attached output of the earlier session). Finished runs are never repeated.

In `MODE = 'evaluate'`, each checkpoint in `CHECKPOINTS` is evaluated the same way (`python mad_dino.py evaluate`) into `OUTPUT_DIR/evaluations/<run_id>/`.
