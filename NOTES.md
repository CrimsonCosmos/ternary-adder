# Reading notes (2026-12-23)
- 1705.09283 GXNOR-Net: ternary weights/activations, no hidden weights. DST: move one step with p = tanh(m*|frac(eta*g)|), m=3. STE is a window around the threshold. Their Adam is dropped.
- 2610.34566 Error Diffusion: needs a 2-8 bit per-weight residual buffer (excluded). Stateless bit: clamp demanded update per step (our cap).
- 1906.02107 Bop: flip on EMA of gradient (excluded state). Memoryless variant (flip if |g|>tau and sign agrees) is allowed; expected noisy. Useful diagnostic: flip rate.
- 2402.17764 BitNet b1.58: latent weights + 8-bit acts (excluded). Take: no biases, explicit zero state matters.
- 2504.12285 2B4T: high LR then cooldown midway (step schedule, stateless). Squared ReLU (n/a). RoPE (rotation needs floats; excluded here).
- 2407.09527 Reloaded: ternary needs about 2x width to match 16-bit at small size.
- 2602.07374 TernaryLM: latent FP32 (excluded). Ablation: zero state helps a lot over binary.
- Search for newer work (one query): nothing on latent-free ternary arithmetic.
