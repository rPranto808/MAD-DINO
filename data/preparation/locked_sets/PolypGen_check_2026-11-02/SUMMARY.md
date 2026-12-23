# PolypGen locked-set check report, 2026-11-02 (Amendment 2026-10-27 d, condition c)

**Status: COMPLETE before any model output.**
- No model has been run on PolypGen. The checks used images, masks and the dataset's own boxes only.
- **Exclusions are final: 128 of 1,537 single frames.** Evaluated set: **1,409 frames from all 6 centres.**

**How it was produced:**
- **Download (user, 2026-11-02):** `PolypGen2021_MultiCenterData_v3.zip`, 3,419,253,506 bytes, SHA-256 `a22f956a9f0fc3f941927108a3de8217fc61f1944c7eda598536dbabc27dbff3`, from Synapse. The exact Synapse entity used is not recorded [U]. The single-frame count of this release (1,537) equals the Sci. Data 10:75 (2023) article [V].
- **Raw data:** `C:\WavDisNet_locked\raw\PolypGen\` (zip kept unchanged; extracted copy in `extracted\`).
- **Manifest, frozen before any check:** `locked_sets/PolypGen_sha256_2026-11-02.txt`, 24,942 files, manifest SHA-256 `11c2b44fd2875acf69a1deff98a1462c3c041b3f716654b13ad25b5478f0372e`.
- **Script:** `Thesis/analysis/locked_set_check.py PolypGen`, adapter `polypgen` (exclusion rules E1–E6 in the script header, fixed 2026-10-27). The group rule G is the centre rule of the 2026-10-25 draft, §3.
- **Prepared folder** (byte-identical copies, image and mask under the same stem): `C:\WavDisNet_locked\prepared\PolypGen_locked`.
- **Used:** the single frames of `data_C1` … `data_C6` only. Not used, as the 2026-10-25 draft §3 requires: the sequence data and `imagesAll_positive`.

| Check | Result |
|---|---|
| 0. Download manifest | 24,942 / 24,942 files match [V] |
| 1. Image–mask correspondence | 1,537 images, all readable; 1,536 masks found, all readable, sizes identical to their images. **1 image has no mask under its name:** the image file is `C3_EndoCV2021_00489].jpg` (a stray `]` in the dataset's file name), while the mask is `C3_EndoCV2021_00489_mask.jpg` → **excluded (E2)** (the rule is applied mechanically). The dataset's boxes (VOC `polyp x1 y1 x2 y2`, one line per polyp; several polyps → one enclosing box) agree with the mask boxes: median IoU 0.96, so the box format is confirmed. 1 image has IoU 0.34 (< 0.5) → **excluded (E6)**: `C5__EndoCV2021_C5_50000109`. 124 have IoU < 0.9 (reported only) |
| 2. Annotation compatibility | Masks are JPEG: 1,411 contain a few non-binary pixels from compression (at most 1.45 % of a mask); the pipeline rule thresholds at ≥ 128. **125 masks are empty** (frames without a polyp, which the dataset documents with 0 annotations) → **excluded (E3)**. Components per mask: 1 in 1,169; 2–14 in 242 (several polyps or compression specks; kept: one mask image = merged label). Label = polyp, the same convention as Kvasir. Foreground median 4.5 % of the image (0–74 %) |
| 3. Dataset terms | **Conflict, recorded:** the included `license.txt` is **CC BY-NC-SA 4.0**; `readme.md` states **CC BY 4.0** with citation and "new creations must use the exact same terms"; the Sci. Data article states CC BY 4.0 [V]. Our use (non-commercial research evaluation, with citation; prepared copies kept in a private dataset, never redistributed) is allowed under each. Both texts are copied to the prepared folder as `LICENSE_SOURCE.txt` |
| 4. Preprocessing (fixed) | All images RGB, 384–1,920 × 288–1,080 px. Pipeline rule: 352 × 352 bilinear; mask 352 bilinear, ≥ 128. **1 mask becomes empty at 352 px** → **excluded (E4)**: `C2__EndoCV2021_001010` |
| 5. Near-duplicates vs all training and development data | 10,294 reference images (all splits of Kvasir, CVC-ClinicDB, COVID19, BUSI, DSB2018, ISIC2018; all of PH2, COVID19_2, STU, MoNuSeg2018, CVC-300, CVC-ColonDB, ETIS), from the frozen hashes of 2026-10-27 (plan record 2026-11-02 b). **0 pixel-identical, 0 within Hamming ≤ 4 → no E5 exclusion.** |
| Centre rule (2026-10-25 draft, §3) | "A centre with Kvasir near-duplicates is excluded entirely": no PolypGen frame is a Kvasir near-duplicate (closest Kvasir image at Hamming 10, thumbnail correlation ≤ 0.92) → **no centre excluded** |
| Within PolypGen | 2 pairs of pixel-identical consecutive frames in C5 (`50000140` / `50000141`, `50000284` / `50000285`); kept (reported, never used to exclude) |

**Near-duplicates, extended evidence (reported, never used to exclude):**
- 7 pairs, all between centre C3 and CVC-ClinicDB, at Hamming 8–12, thumbnail correlation 0.83–0.96 (`near_duplicate_pairs.csv`).
- The CVC-ClinicDB images used for the figure (`E:\Projects\Frequency Adaptive & SSL\Seen\Madg_SEEN-DATASET\cvc\PNG\images`) are pixel-identical to the frozen reference hashes (7 / 7) [V].
- Visual check (`borderline_pairs.png`): all seven show different scenes and different polyps. The C3 frames carry an on-screen text panel (dates 2014 / 2020) that the CVC-ClinicDB frames do not have; only the general endoscopic appearance is similar [V].
- No other reference set comes closer than Hamming 10 (CVC-ColonDB, Kvasir).

**Exclusions (`exclusions.csv`, 128):**

| Centre | Frames | E2 | E3 (no polyp) | E4 | E6 | Kept |
|---|---|---|---|---|---|---|
| C1 | 256 | 0 | 5 | 0 | 0 | 251 |
| C2 | 301 | 0 | 31 | 1 | 0 | 269 |
| C3 | 457 | 1 | 1 | 0 | 0 | 455 |
| C4 | 227 | 0 | 81 | 0 | 0 | 146 |
| C5 | 208 | 0 | 2 | 0 | 1 | 205 |
| C6 | 88 | 0 | 5 | 0 | 0 | 83 |
| **All** | **1,537** | **1** | **125** | **1** | **1** | **1,409** |

**Prepared set (for the pipeline profile `PolypGen_locked`):**
- `test.txt`: 1,409 ids (`C1__…` … `C6__…`, the centre is the prefix), SHA-256 `5d4e392a04c486693a3691197f6de583de64f74eb763bdb02187e2f9cd695854`.
- `units.csv` (id, unit = the image id): SHA-256 `19b3766016a0a2124d5ed2b916fe89797932942fc5c0db57761f1ffefe367671`.
- Every prepared file is listed in `prepared_sha256.txt` (2,821 files).

**Statistical unit:** the image. PolypGen gives no patient or sequence ids for its single frames, so frames of one patient cannot be grouped; this is a stated limitation. Results are reported overall and per centre (the id prefix), as fixed in the 2026-10-25 draft, §3.
