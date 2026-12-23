# MosMedData locked-set check report, 2026-11-02 (Amendment 2026-10-27 d, conditions c and d)

**Status: COMPLETE before any P3 model output. The check shows that MosMedData is NOT independent of the project's data.**
- **The 50 masked studies are the last block of the development set COVID19_2:** studies 0255–0304 map, in order, onto COVID19_2 ids 1807–2535.
- **Model outputs on those images already exist:** COVID19_2 was evaluated for both arms in S1–S4.
- **By the rules fixed before the check (plan record 2026-11-02 e):**
  - 778 of 785 lesion slices are excluded, and 48 of the 50 studies are excluded whole.
  - 7 slices from 2 studies remain, and these two studies also sit in the same COVID19_2 id sequence [I].
- **What follows is a decision for the user and the supervisor; see "Consequence" below.**

**How it was produced:**
- **Raw data:** `D:\COVID19_1110`, the Academic Torrents copy of COVID19_1110 v1.0 (plan record 2026-11-02 b).
  - **Torrent verification [V]:** info hash f2175c4676e041ea65568bb70c2bcd15c7325fd2; 707 / 707 pieces match; no missing, extra or wrong-length files (`../MosMedData_torrent_verify.log`).
- **Manifest, frozen before the check:** `../MosMedData_sha256_2026-11-02.txt`, 1,166 files, manifest SHA-256 `fb22601db95571cca8616afd3e628338a66f5548395ab678dabfd80d608ae04d`.
  - Re-verified by the check: 1,166 / 1,166 match.
- **Script:** `Thesis/analysis/locked_set_check.py MosMedData`, adapter `mosmed`, with the rules of plan record 2026-11-02 (e).
  - Tested on a synthetic fixture before this run.
  - Run log: `../MosMedData_check_run.log`, 230 s.
- **Derived files:**
  - Slice PNGs, written once: `C:\WavDisNet_locked\work\MosMedData_slices_2026-11-02`.
  - Prepared folder: `C:\WavDisNet_locked\prepared\MosMedData_locked`, which holds the 7 kept slices.

| Check | Result |
|---|---|
| 0. Download | Torrent verified; manifest 1,166 / 1,166 [V] |
| Masked studies (condition d) | Registry: 50 studies with a mask, equal to the 50 files in `masks/`. **study_0255 … study_0304, all CT-1** (`masked_studies.txt`, SHA-256 4123a2ea…) [V] |
| Unit (condition d) | README: "Each study corresponds to unique patient" → **unit = study = patient** [V] |
| 1. Volume–mask correspondence | 50 / 50: same shape and affine, orientation LAS, 512 × 512 × 33–51 (2,049 slices), slice spacing 8 mm (every 10th slice kept, as the README states) [V] |
| 2. Annotation | Masks {0, 1}: ground-glass opacification and consolidation as one label. Compatible with the COVID19 training label (infection) [I]. **785 lesion slices** (1–36 per study). Lesions are small: foreground median 0.32 % of the slice (max 2.7 %), 1–85 components |
| 3. Terms | `LICENSE` header and README: **CC BY-NC-ND 3.0**. The file also contains part of the CC BY 4.0 text, and the README link points to CC BY 4.0 (inconsistency recorded). The stricter terms are followed: non-commercial, prepared slices never distributed. Full text in `check.json` / `LICENSE_SOURCE.txt` |
| 4. Preprocessing (fixed) | Lesion slices, HU window W 1500 / L −600 → [0, 255], LAS array order (training-PNG convention). Then the pipeline's 352 px rule. **E4: 1 slice** (`study_0299__z025`, lesion lost at 352 px) |
| 5. Near-duplicates (8 flips / rotations) | **COVID19_2: 407 slices at Hamming ≤ 4 (E5)**: 555 pairs ≤ 4, 1,243 ≤ 8, minimum 0, all at a 90° rotation. COVID19 (training source): none ≤ 4 (min 6). ISIC2018: none ≤ 4 (min 8). All other sets: min ≥ 10 |
| Group rule G | 48 studies have at least one E5 slice → excluded whole: **370 further slices** |
| Within MosMedData | No identical slices |

**Exclusions (`exclusions.csv`, 778):**

| Rule | Slices |
|---|---|
| E5 | 407 |
| G | 370 |
| E4 | 1 |
| E1, E2, E3, E6 | 0 |

- **Kept:** 7 slices, 2 studies: `study_0257` z015–z020 and `study_0287` z028.
  - `study_0257` matches COVID19_2 ids 1849–1853 at Hamming 5–8, just above the E5 threshold.
  - `study_0287`'s single slice falls between COVID19_2 ids 2276 (study 0286) and 2278 (study 0288).
  - So both studies are almost certainly in COVID19_2 as well [I].

**What COVID19_2 is** (`../../covid19_2_composition_2026-11-02/`; images and hashes only; visual check of 5 pairs in `visual_check_pairs.png`) [V]:
- **ids 1–1806: the COVID19 training-source volumes.**
  - 1,284 of these slices are near-duplicates (Hamming ≤ 4, any orientation) of our COVID19 images, from all 19 volumes (Coronacases 001–010 and the 9 Radiopaedia volumes).
  - Their nearest images are in our train split (896), val (187) and test (203).
  - Example: COVID19_2 `150` = `coronacases_001_slice_136` (train), rotated.
- **ids 1807–2535: the 50 MosMedData masked studies,** in study order, rotated 90°.
- **The difference is orientation and intensity window only:** COVID19_2 is darker with a compressed range, as P0a found.
- **Likely origin [I]:** COVID19_2 = the COVID-19 CT Lung and Infection Segmentation dataset (Coronacases + Radiopaedia) followed by MosMedData, in another window and orientation.
- **The P0a finding agrees** that COVID19_2 is MADGNet's "COVID19-2" / "Lung CT" set (2,534 slices).

**Consequence** (decision for the user and the supervisor; nothing has been changed):
1. **MosMedData cannot serve as an independent locked set.**
   - It is already part of the development data, with existing model outputs.
   - The fixed rules leave 7 slices from 2 patients, who are very likely in COVID19_2 too.
   - Proposed: MosMedData is dropped, and the primary outcome is reported over PolypGen only. This is the wording the approved plan already uses when MosMedData is unavailable: "over 1 of 2 pre-declared locked sets".
2. **COVID19 → COVID19_2 is not an unseen-patient test.**
   - About 71 % of COVID19_2 (ids 1–1806) are the training volumes in another window and orientation.
   - The rest is MosMedData.
   - The COVID19_2 development result (+3.67, no reliable gain) must be reported with this composition. No CT generalisation is claimed (none was).
3. **No new data or runs** (stop 2026-11-09). Any split of the existing COVID19_2 results into the two blocks would be post hoc and descriptive only, and would need to be declared as such first.

**Erratum, 2026-11-03** (plan record 2026-11-03 d). The original lines above are left as written.
- **"1,284 of these slices"** should read **1,286**. This is a recount of `covid19_2_composition.csv`; the split counts 896 / 187 / 203 add up to 1,286.
- **"About 71 % of COVID19_2 (ids 1–1806) are the training volumes"** is imprecise. The correct statement:
  - 1,286 of the 2,534 slices (51 %) are near-copies of our COVID19 source images, from all 19 volumes and all three splits [V].
  - They lie in the id block 1–1806 (71 % of the set), which is attributed to those source volumes [I].
- **"ids 1807–2535: the 50 MosMedData masked studies"** is an attribution [I]. Within that block, 415 of 728 slices are near-copies of MosMedData lesion slices [V].
