## [4] Experiment plan and dataset validation

The experiment chosen in cell [1] fixes the **source** dataset (train / validation / test splits) and the **targets** (unseen test sets, never used for training or model selection). Every dataset is checked here, before anything is trained, with the study's rules: every image has a mask, no duplicate ids, the split files are the study's (SHA-256), the split sizes are the study's, no image, patient, video sequence or near-duplicate group is shared between splits. Any failure stops the notebook with the reason.

For the fundus package, the file list and SHA-256 of every file are also checked against the package manifest (as the study's fundus notebook did).

The plan, the protocol and the dataset manifests are saved to `OUTPUT_DIR/experiment_config.json` and `OUTPUT_DIR/dataset_validation/`.
