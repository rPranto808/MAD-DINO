## [10] Runtime, GPU memory and model size

Per run: epochs run and selected, training and evaluation time, peak GPU memory during training, and the efficiency measured on the trained model (parameters, FLOPs at 352 px, median inference latency at batch 1 with mixed precision after 20 warm-up runs, peak inference memory). The study measured MAD-DINO at 129.73 GFLOPs and about 28.5 ms per image on a T4; a different GPU or a busy GPU (two runs in parallel) changes the latency.
