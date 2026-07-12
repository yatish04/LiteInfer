#### Implementation Scratch Pad

- Lets implement C versions of everything and then slowly adopt into efficient CUDA versions
- For KV cache, during model load time, we get to know the n_layer params from the config. During startup of inference engine, we allocate n_layers (n_layers means the number of transformer blocks)

