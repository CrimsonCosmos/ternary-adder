# Decisions
- 2026-12-23 New repo ~/ternary-arith. ~/ternary-ffn is another, paused project: not touched.
- Own .venv (Python 3.12, torch 2.16, numpy, pytest) installed with uv; the task asks for PyTorch.
- Machine: M4 16GB, on battery, Low Power Mode on; power settings left alone. One training process, nice, pause under 25% battery on battery, caffeinate -i.

## Exceptions to "everything ternary" (all temporary within one step, or not model state)
1. Integer matmul accumulations before thresholding, and the threshold t itself.
2. Output logits (sum of ternary products): used only for loss / argmax. Loss temperature is a fixed constant.
3. Gradients, flip probabilities, random numbers, loss values.
4. Token IDs, position indices.
5. Attention masks are 0/1.
6. Training bookkeeping that is not per weight: step counter, level, RNG seed, per-problem-group accuracy for sampling.
7. PyTorch needs float tensors to do arithmetic: weights are stored as int8 and cast to float32 copies (values only -1/0/1) inside a step, then discarded.

## Design choices
- Flip rule: p = min(cap, rate * (|g|/rms(g))^gamma), rms per tensor, computed and discarded each step. Move one step against sign(g), clamp to [-1,1]. rate decays with step number only.
- Exact match is read from one teacher-forced pass: greedy decoding is exactly right iff all 8 teacher-forced argmaxes are right.
- Levels and sampling weights use only training-set measurements. Held-out is report-only.
- Carries: number of output columns with a nonzero carry-out in column-wise long addition / multiplication.
- 2026-12-23 Screening on copy and unit-digit probes (seed 0): flip cap/rate must be far gentler than first tried (avalanche at cap 0.3); gamma 2 and a lower loss temperature (temp_div 1.5) help most. One wide layer learned the unit digit of a+b to 0.99 in 400k examples; two or three layers reached 0.2-0.6. New defaults: 1 layer, d=256, dff=512, batch 256, lr 0.006, gamma 2, cap 0.05.
- Rate is constant for 60% of a run, then cosine down to 10%.
- 2026-12-23 Accuracy jumped whenever the rate decayed: constant rate gives a noise floor. Added "anneal": rate scaled by a single running training-error number (not per weight).
- Default from here: lowest-digit-first answers, no extra position key/query channels (position embedding only). MSD-first remains a tested option (2 digits, 0.59-0.60 vs 3-4 digits).
- 2026-12-24 Screen b1 (2-digit add, 1.5M): defaults now dh=64, att_k=1.1, lr=0.002, cap=0.2. tern_k 0.4/1.2 and no gate were much worse. Width 512 and FFN 1536 also help (size experiments).
- 2026-12-24 Multiplication uses a finer curriculum: stage = len a + len b - 1 (1x1, 2x1, 2x2 and 3x1, ...), advance at 0.8 training accuracy on the newest stage (training batches only). Earlier stages stay mixed in.
- zero_later / pos_every (later layers start as identity, position re-added) stay optional: they made 2 layers safe but not better.
- "Equal compute" = same weights and same examples (dense model: cost per example is proportional to weights).
- 2026-12-26 User asked for an experiment with per-weight training memory (lifts hard rule 3, these `st_` runs only;
  weights, activations and the finished model stay ternary). Same add-the-gradient / flip-at-threshold / reset rule
  at four precisions: 1 extra trit, 4-bit, 8-bit, float32. No Adam. Each, and the baseline, gets 3 step sizes on a
  cheap screen, then 3 seeds on the 2.1M-weight 4-digit addition model.
- 2026-12-26 Tried two training processes at once: each slowed (d1024 to 0.38x, d2048 to 0.64x of solo; sum 1.02x) and the Mac swapped. One process at a time.
