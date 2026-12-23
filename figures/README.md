# Figures of the paper

The three figures of the main text, as they appear in the manuscript.

## Figure 1

![Figure 1](Figure_1.png)

**Fig. 1.** Overview of MAD-DINO. (a) The five modalities, each with one training source, and the pre-processing. (b) The frozen DINOv2 ViT-B/14 encoder; each of its 12 blocks carries LoRA on the query and value projections, and the outputs of blocks 3, 6, 9 and 12 feed the decoder. (c) One adapted transformer block: the low-rank update BA is added to the frozen projection; B starts at zero, so the block initially equals the pre-trained block. (d) The decoder fuses the four projected feature maps with a detail branch computed from the image. (e) Example predictions of MAD-DINO on unseen targets in the five modalities (median cases under selection rules fixed before drawing; labels give their recorded DSC). Only the LoRA matrices and the decoder are trained.

File: [Figure_1.png](Figure_1.png) | vector version: [Figure_1.pdf](Figure_1.pdf)

## Figure 2

![Figure 2](Figure_2.png)

**Fig. 2.** Segmentation accuracy. (a) DSC × 100 (mean over images, then over five runs) of MADGNet, SAM-LoRA and MAD-DINO on the colonoscopy and breast-ultrasound test sets (Tables 3 and 4); radial axis from 40. (b) MADGNet and MAD-DINO on the dermoscopy, fundus and lung-CT test sets (Table 7); fundus DSC = (OD + OC) / 2; radial axis from 30. Seen test sets are marked "test"; all others are unseen. (c, d) Per-image DSC on BrEaST and BUS-UCLM for the models of Table 3, each image averaged over the five runs. Boxes span the quartiles with the median as a line, whiskers reach 1.5 times the interquartile range, dots are images beyond them and white circles are the means.

File: [Figure_2.png](Figure_2.png) | vector version: [Figure_2.pdf](Figure_2.pdf)

## Figure 3

![Figure 3](Figure_3.jpg)

**Fig. 3.** Predictions of MADGNet and MAD-DINO (seed 42) on ETIS-Larib, STU and PH2. Columns: MAD-DINO's largest loss against MADGNet and the 10th, 50th and 90th percentiles of the per-image difference (rule fixed before drawing). Yellow: reference; cyan: prediction; labels: recorded per-image DSC.

File: [Figure_3.jpg](Figure_3.jpg)

## Origin and use of the example images

Figs. 1 and 3 show single example images from public datasets with contours drawn on them (ETIS-Larib, STU, PH2, Drishti-GS1 and
MosMedData in Fig. 1; ETIS-Larib, STU and PH2 in Fig. 3). They illustrate the paper only. The images remain under the terms of their
datasets, which are cited in the manuscript, and the MIT licence of this repository does not cover them. For any other use, obtain
the images from the official sources.
