## [7] Results: per image, per dataset, seen and unseen

Read from the run folders written above (nothing is recomputed here):

* `results/per_run_results.csv`: one row per (run, evaluated dataset) with every metric (dataset means over images);
* `results/per_image_metrics_all.csv`: every image of every evaluated dataset, with run, seed and dataset;
* `results/summary_by_dataset.csv`: mean ± SD over seeds per dataset (DSC, IoU, precision, recall, specificity and MAE × 100; HD95 and ASD in pixels at 352 px);
* `results/seen_unseen_table.csv`: the consolidated table, seen (in-domain test) first, then development, unseen and locked targets, with the average over the unseen targets.

Metric definitions: DSC, IoU, weighted F-measure, S-measure, E-measure and MAE come from the official MADGNet code (threshold 0.5, 352 × 352), HD95 is the 95th percentile of the symmetric surface distances, and precision and recall are pixel counts at threshold 0.5. A dataset score is the mean over its images. **Specificity and ASD are added by this notebook** (not reported in the study), from the same binary prediction.
