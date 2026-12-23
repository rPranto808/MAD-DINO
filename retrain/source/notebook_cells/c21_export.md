## [11] Export

Writes `REPRODUCTION_REPORT.md` (configuration, environment, results, comparison, verdict, warnings) into `OUTPUT_DIR` and packs `OUTPUT_DIR` into `mad_dino_results.zip` in the working folder for download (without checkpoints unless `EXPORT_CHECKPOINTS = True`).

To continue unfinished runs in a new session: after *Save & Run All*, Kaggle keeps the whole working folder as the notebook's output, including every run's `last_checkpoint.pth`. Attach that output to a new session (*Add input → Your Work*), set `PREVIOUS_OUTPUT` to its `mad_dino_outputs` folder, and run the notebook again. Finished runs are reused, and unfinished ones resume from their last checkpoint.
