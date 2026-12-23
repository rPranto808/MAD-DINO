## [8] Comparison with the recorded results of the study

For every (source, dataset) pair with a recorded MAD-DINO result, the table shows the **original** seed-mean DSC (from `reference_results.json`), the **reproduced** one (this session, same seeds), their difference, the largest per-seed difference, and the status (**EXACT / CLOSE / DIFFERENT / NO REFERENCE / TEST ONLY**, defined at the top of the notebook). The recorded convention is used for each dataset: the mean over all images, except REFUGE validation, where the study left out the 4 images that overlap the REFUGE training data.

The tolerance for CLOSE is the larger of 1 DSC point and two standard errors of a difference of two k-seed means (k = seeds compared) at the recorded seed SD. On datasets where the recorded seeds already differ by several points (RIM-ONE DL, Drishti-GS1 cup), a retrained model can differ by that much without any error in the code.

**Discrepancy investigation.** For every row that is not EXACT, the cell below lists the evidence needed to judge it: the per-seed values, the training dynamics (best epoch and best validation DSC) against the recorded ones, the image counts, and the software and GPU of this session against the study's. It does not explain a difference away: it reports what differs.
