# engine/infer

The inference engine: everything that turns a forward pass into generated tokens, and then into a server.

| Piece | Phase |
|---|---|
| Greedy decode, recomputing the whole sequence each step | 2 |
| KV cache: prefill once, then one token per step | 5 |
| Sampling (temperature, top-k, top-p), calling `kernels/sampling.cu` | 5 |
| Batched generation with padding masks | 5 |
| CUDA Graphs for the decode step; streams for copy/compute overlap | 5 |
| Paged KV cache (fixed-size blocks + block table) | 5 |
| Continuous batching scheduler | 5 |
| Optional: speculative decoding, HTTP endpoint | 5 |

Exit test for Phase 2: greedy output matches Hugging Face token for token.
