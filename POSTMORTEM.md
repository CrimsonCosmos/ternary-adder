# Postmortem: a ternary-everywhere network that adds four-digit numbers

2026-12-23 to 2026-12-29, one MacBook (M4, 16 GB). Details and every table: [RESULTS.md](RESULTS.md),
[DECISIONS.md](DECISIONS.md), `results/`.

## Goal
Train a model that is ternary everywhere, **including during training**, to add and multiply any two whole numbers
from 0 to 9999. Weights and activations are -1, 0 or +1 (attention masks 0 or 1). Nothing is stored per weight
between training steps except the weight itself: no latent weights, no optimizer state. Midway the goal narrowed to
addition only, with a target of 99.9999% exact answers.

## Outcome
| | |
|---|---|
| Addition | **99.999954%**: 46 wrong out of all 100,000,000 problems (0 wrong on the 9,996,458 never trained on) |
| Model | vote of four 8.4M-weight transformers, 8.4 MB in total at 2 bits per weight |
| Best single model | 99.916% on all held-out problems (29.4M weights) |
| Multiplication | **failed**: about 50% on two-digit operands at best, about 1% on three-digit |

## How it was trained
A straight-through gradient is computed, each weight moves at most one step against it with a probability that grows
with the gradient's size, and the gradient is thrown away. It does learn: on 1-digit addition a trained model got
46-75% of the training problems exactly right, the same model with frozen random weights 0%.

## What worked
- **Writing the answer lowest digit first**, so carries flow the way they do on paper: 1-digit addition went from
  67% to 100%, and the highest-digit-first runs stalled at two digits.
- **Threshold normalisation with no weight scales.** A value becomes +1 or -1 when it exceeds 0.75 times the mean
  absolute value, else 0. Nothing else was needed to keep activations usable.
- **Width, and accumulating gradients over 4 batches.** Accumulation helped in all 3 seed pairs (98.4% vs 96.4%).
- **Digit-wise voting.** Separately trained models make different mistakes. The best single model got 8,405
  held-out problems wrong; four smaller ones voting, each also reading the sum as b+a, got none wrong. Nothing was
  retrained and every part stays ternary.

## What limited it
- **The gradient behind each flip is noisy and there is nowhere to average it.** Larger batches were the clearest
  lever on multiplication (two-digit held-out 24% -> 44%). This is the price of storing nothing per weight.
- **Depth did not help the attention model.** A second layer usually made it worse. Information lost when the
  residual stream is re-thresholded was tested as a cause and not confirmed. The cause is unknown.
- **Seeds vary a lot.** Identical width-1024 runs made between 1,045 and 6,113 errors per million, a reason to
  train several and vote rather than trust one.
- **More training did not always help**, unexplained: one width-512 run with 3x the examples ended at 93.9%
  against 98.1%.

## Multiplication
The attention model never got past 2-digit by 1-digit products. An attention-free design, with depth and larger
batches, went further (two-digit held-out 53% after 100M examples over four chained runs) and was still nowhere near
usable. It was set aside when the goal moved to addition; this is not evidence that it cannot be done.

## Read the headline number with care
- It is the vote, not a single network.
- The four models and their tie-break order were chosen using a sample of held-out problems, which would favour the
  held-out score. 46 of 100,000,000 is the number to quote.
- All 46 errors are on the training side; training problems were sampled, so not every one was ever seen.
- Most comparisons in this project used one seed and are screening results, not claims.
- The full score was computed with the training code. The browser version is a JavaScript copy, spot-checked
  against it (every voter digit on 300 sums).

## Not tried
A written and tested experiment that gives each weight a small training memory (a counter of 1, 4 or 8 bits) was
held back once voting met the target without it. It would show how much the "store nothing" rule costs.
