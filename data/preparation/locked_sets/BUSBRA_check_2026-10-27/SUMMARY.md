# BUS-BRA locked-set check report, 2026-10-27 (Amendment 2026-10-27 d, condition c)

**Status: COMPLETE before any model output.**
- No model has been run on BUS-BRA.
- The checks used images and masks only.
- **Exclusions are final: 1 image.** Evaluated set: **1,874 images from 1,063 patients.**

**How it was produced:**
- **Script:** `Thesis/analysis/locked_set_check.py BUSBRA` (exclusion rules E1–E6 are in the script header, fixed before its first run).
- **Raw data:** `E:\Projects\Frequency Adaptive & SSL\BUSBRA\BUSBRA`.
- **Prepared folder** (byte-identical copies, image and mask under the same stem): `D:\WavDisNet_locked_sets\BUSBRA_locked`.

| Check | Result |
|---|---|
| 0. Download manifest (`BUSBRA_sha256_2026-10-27.txt`) | 3,754 / 3,754 files match [V] |
| 1. Image–mask correspondence | 1,875 images, 1,875 masks, all readable; every image has its mask; sizes identical in all 1,875 pairs. The dataset's own boxes (`bus_data.csv` BBOX = [x, y, w, h]) agree with the mask boxes: median IoU 0.98. One image has IoU 0.37 (< 0.5) → **excluded (E6)** |
| 2. Annotation compatibility | All masks binary (0 / 255), none empty. One lesion per mask in 1,872 masks, 2 components in 3 (kept: one mask image = merged lesion). Lesion = foreground, the same label convention as BUSI. Foreground median 6.2 % of the image (0.6–57.5 %) |
| 3. Dataset terms | `LICENSE.txt`: MIT-style permission to use, copy, modify, merge and publish; the BUS-BRA article must be cited and the notice kept [V]. Copied to the prepared folder as `LICENSE_SOURCE.txt` |
| 4. Preprocessing (fixed) | All images are greyscale (mode L), 240–579 × 268–478 px. Pipeline rule: grey replicated to 3 channels, 352 × 352 bilinear; mask 352 bilinear, ≥ 128. No mask becomes empty at 352 px |
| 5. Near-duplicates vs all training and development data | 10,294 reference images (all splits of Kvasir, CVC-ClinicDB, COVID19, BUSI, DSB2018, ISIC2018; all of PH2, COVID19_2, STU, MoNuSeg2018, CVC-300, CVC-ColonDB, ETIS). **0 pixel-identical, 0 within Hamming ≤ 4 → no E5 exclusion.** |
| Within BUS-BRA | No pixel-identical images |

**Near-duplicates, extended evidence (reported, never used to exclude):**
- 5 pairs with BUSI images at Hamming 6–8, with thumbnail correlation 0.76–0.89, below the 0.95 flag. The list is in `near_duplicate_pairs.csv`.
- Visual check (`borderline_pairs.png`): all five show different scenes and different lesions; only the generic ultrasound layout is similar [V].
- No other reference set comes closer than Hamming 20.

**Exclusions (`exclusions.csv`):**
- `bus_0845-s` (patient case0845): rule E6, the dataset box and the mask box have IoU 0.37. Image and mask are suspected not to correspond.

**Prepared set (for the pipeline profile `BUSBRA_locked`):**
- `test.txt`: 1,874 ids, SHA-256 `6b24fed0b22ae938635adef85947d3bd2c7d43292270eb3f9b47ec001bc41b19`.
- `units.csv` (id, unit = `case####` from the `Case` column): SHA-256 `52dbcdfb305f59573cc385b470e499b59264223453fe6f8a8c69e560338c492d`.
- Every prepared file is listed in `prepared_sha256.txt` (3,751 files).

**Scanners** (from the metadata; not used for any decision): GE Logiq 7 902, GE Logiq 5 809, Toshiba Aplio 300 139, U-Systems 25.

**Statistical unit:** patients (`unit`), as fixed in DRAFT Amendment 2026-10-27, §3 P3 and Amendment 2026-10-27 (d).
