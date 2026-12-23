## [5] Model self-checks

Builds MAD-DINO once in this process and checks, before any run:

* **parameters**: 1,962,401 decoder + 294,912 LoRA = **2,257,313 trainable**; the 86,580,480 DINOv2 weights are frozen (88,837,793 in total);
* **LoRA identity**: at initialisation (B = 0) the adapted encoder computes exactly the frozen encoder (maximum difference must be 0);
* **shapes**: the output has the input's size at 256, 352 and 448 px (the encoder input is resized to a multiple of 14 inside the model);
* **gradients**: a training step produces gradients only for the LoRA matrices and the decoder;
* **checkpoint round trip**: saving and reloading the trainable state is exact.
