## [9] Figures

* **Training and validation curves** of every seed (loss and validation DSC per epoch; the dashed line marks each run's selected epoch).
* **Dataset DSC** of the reproduced runs (mean ± SD over seeds) beside the recorded values.
* **Qualitative panels** for each evaluated dataset (first seed): input, ground truth, MAD-DINO prediction, probability map and overlay, for the 2 worst, 2 median and 2 best images by DSC (chosen by rule, not by hand).
* Each run folder also holds the per-dataset DSC histograms and the study's best / median / worst overlay figure (`figures/`), and the probability maps and binary masks of every image (`predictions/`, `predictions_mask/`).
