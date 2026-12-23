# Third-party code, weights and data

No third-party code, model weights or datasets are included in this repository. The only dataset images are the examples inside
Figs. 1 and 3 (`figures/README.md`). The training notebooks fetch code and weights at run time, at fixed versions:

| Component | Used for | How it is obtained | Licence |
|---|---|---|---|
| DINOv2 (`facebookresearch/dinov2`, commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8`) and the ViT-B/14 weights | MAD-DINO encoder and its variants | cloned and downloaded by the notebooks; weight SHA-256 checked | Apache 2.0 (see the repository) |
| MADGNet (`Inha-CVAI/MADGNet`, commit `4f62578dcaddfe880ecc2f489e5e8b5ab395711c`) | baseline network and metric code | cloned by the notebooks | see the repository |
| Segment Anything (`sam_vit_b_01ec64.pth` and its code) | SAM-LoRA baseline (W9) | downloaded by the W9 SAM notebook; SHA-256 recorded per run | Apache 2.0 (see the repository) |
| nnU-Net v2 (version 2.8.1) | nnU-Net reference (W8 Part B) | installed from PyPI by the notebooks | Apache 2.0 (see the repository) |

RandConv (Xu et al., 2021) is re-implemented in the pipeline (`randconv_augment`); no RandConv code was copied.

The datasets are used under their own terms and are cited in the paper. The split files in `data/splits/` list image
identifiers only. For the four external sets prepared in this study, the licence text found with each download is kept in
`data/splits/<set>/LICENSE_SOURCE.txt`.
