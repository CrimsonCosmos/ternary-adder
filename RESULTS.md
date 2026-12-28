# Results (exact match on fixed samples; "held" = never trained on)

## Proof that training learns (1-digit addition, 500k examples, 3 seeds)
| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| trained, train-set exact | 0.458 | 0.552 | 0.750 |
| frozen random, train-set exact | 0.000 | 0.000 | 0.000 |

Held-out at 1 digit is only about 10-20 problems, so it says little.

## Early findings (seed 0, screening only; not claims)
- Writing the answer lowest digit first: 1-digit addition 0.67 -> 1.00 at 600k examples.
- 4M-example curriculum, lowest digit first: reached 3 digits, train 0.887 / held 0.887 (no memorizing gap).
  Highest digit first: stuck at 2 digits, 0.41.

## Structure screen (2-digit addition, 1.5M examples, seed 0; train / held exact)
base 0.85/0.87; head size 64: 0.97/0.96; width 512: 0.96/0.95; attention threshold 1.1: 0.96/0.97;
FFN 1536: 0.93/0.91; 8 heads: 0.88/0.88; attention threshold 0.4: 0.91/0.91; temp_div 3: 0.81; temp_div 0.8: 0.27;
activation threshold 0.4: 0.27; 1.2: 0.02; no gate: 0.34.

## 4-digit addition, 4M examples, seed 0 (train / held exact at 4 digits)
| model | params | train | held | examples to reach 4 digits |
|---|---|---|---|---|
| width 256 | 665,600 | 0.826 | 0.833 | 3.7M |
| width 512, FFN 1024 | 2,117,632 | 0.984 | 0.981 | 0.8M |
| width 256, attention threshold 1.5 | 665,600 | stuck at 2 digits | | |

Add + multiply together at width 256 (5M): stuck at 2 digits (0.20 / 0.18).

## Size, 4-digit addition (train / held exact; bytes = weights at 2 bits)
Embedding width (FFN 512 unless noted, 4M examples):
| width | weights | bytes | train | held | seeds |
|---|---|---|---|---|---|
| 128 | 332,800 | 83,200 | 0.61 | 0.59 (stuck at 2 digits) | 1 |
| 256 | 665,600 | 166,400 | 0.83-0.87 | 0.833 / 0.862 / 0.877 | 3 |
| 384 | 998,400 | 249,600 | 0.96 | 0.965 | 1 |
| 512, FFN 1024 | 2,117,632 | 529,408 | 0.94-0.98 | 0.981 / 0.965 / 0.956 | 3 |
| 768, FFN 1536 | 4,356,096 | 1,089,024 | 0.98 | 0.982 | 1 |

Claim (3 seeds): width 512 beats width 256 at equal examples (held 0.956-0.981 vs 0.833-0.877). It has 3.2x the weights
and so used 3.2x the training compute; this is not an equal-compute claim.

FFN size (width 256, 4M): 128 -> 0.78 (3 digits), 512 -> 0.86, 1024 -> 0.84.
Attention head size (width 256, 4M): 32 -> 0.85 (3 digits), 64 -> 0.86, 128 -> 0.96.

Equal memory (~1.33M weights) and equal compute (3M examples), 1 seed, screening only:
| where the weights went | held |
|---|---|
| embedding width 512 | 0.967 |
| FFN 1376 | 0.953 |
| head size 224 | 0.906 |
The gap between the first two is within seed noise.

## Multiplication: fails beyond 1 x 1 digits
- Finer curriculum (1x1, 2x1, 2x2 and 3x1, ...), 6M examples: both sizes stuck at 2x1. Training accuracy on 2x1
  plateaued near 0.4 at width 512 (2.1M weights) and 0.5-0.6 at width 1024 (7.4M). 2-digit exact: train 0.06 / 0.10.
- 1x1 products learn in 1500 steps. The 2x2 tens digit stays at 0.12-0.24 in every variant tried.
- More layers make things worse, for addition and multiplication (2 layers: curriculum stuck at 1 digit in one run).
  Zero-initialised later layers, re-adding position and deeper output taps made 2 layers safe but not better.
- Tried and rejected: each sublayer writing into its own segment of the stream (no sum, no re-threshold).
  2x1 tens digit, 3000 steps: 1 layer 0.77; 2 layers summed 0.21-0.51, segmented 0.29; 3 layers segmented 0.23.
  So information lost in the residual re-threshold is not shown to be why depth fails. Cause unknown.

## Round 2 (4-digit addition)
Best so far, scored on 1,000,000 problems drawn from all held-out ones (`python -m ta.final`, results/final.tsv):
| model (4M examples, seed 0) | weights | bytes | exact | wrong |
|---|---|---|---|---|
| width 1024, FFN 2048, head 128 | 8,429,568 | 2,107,392 | 99.755% | 2,453 |
| width 512, FFN 1024, 4 batches accumulated | 2,117,632 | 529,408 | 99.03% | 9,741 |
| width 512, FFN 1024, head 128 | 2,641,920 | 660,480 | 98.93% | 10,741 |

Equal memory and compute, now 3 seeds (held exact, 1000 samples):
| where the weights went | seeds 0 / 1 / 2 | mean |
|---|---|---|
| embedding width 512 | 0.967 / 0.946 / 0.947 | 0.953 |
| FFN 1376 | 0.953 / 0.889 / 0.818 | 0.887 |
| head size 224 | 0.906 / 0.797 / 0.962 | 0.888 |
Width leads on average and varies least; the best runs of the other two overlap it.

Training method at width 512 (seed 0, held; base is 0.981, but its seeds span 0.956-0.981, so treat all as ties
except as noted): rate 0.001 0.979; rate 0.004 0.944; cap 0.05 0.983; accumulate 4 batches 0.991 (needs seeds).
3x more examples gave 0.939, hovering at 0.92-0.96 from 1.5M on. More training not helping is unexplained.

## Round 3 (4-digit addition)
| model (4M examples, seed 0) | weights | bytes | exact on 1,000,000 held-out | wrong |
|---|---|---|---|---|
| width 2048, FFN 4096, head 128 | 29,442,048 | 7,360,512 | 99.914% | 857 |
| width 1024, FFN 2048, head 128, accumulate 4 | 8,429,568 | 2,107,392 | 99.854% | 1,456 |
| width 1024, FFN 2048, head 128 | 8,429,568 | 2,107,392 | 99.755% | 2,453 |

Accumulating 4 batches, width 512 / FFN 1024, 200,000 held-out each:
| | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| batch 256 | 97.94 | 96.13 | 95.05 | 96.4 |
| 4 x 256 | 98.99 | 98.49 | 97.58 | 98.4 |
Better in every seed pair at the same examples (so 4x fewer updates); the ranges overlap slightly. 16 x 256 at the
same examples was worse (0.934 held, seed 0): too few updates.
Multiplication with 4 batches accumulated: unchanged, stuck at 2x1 (stage accuracy about 0.5).

## Why multiplication failed: attention and summed residuals (diagnostic, `python -m ta.flat`)
No attention: the 9 problem tokens side by side into ternary gated layers. Later layers read the input again next to
the previous layer's features (nothing is added). Predicting one product digit, hidden 1024, seed 0:
- 2x1 tens digit: 1.00 in 3000 steps (12 s). The attention model reached 0.43-0.86.
- 2x2 tens digit: 1 layer 0.26 (15000 steps) | 2 layers 0.85 (6000 steps), 0.89 peak | 3 layers 0.72 (6000, rising).
  No attention model variant had exceeded 0.24. First case where depth helps.
This is a one-digit probe, not exact match. Full-model runs (`arch="flat"`) are queued.
- 2x2 tens digit, 2 layers, batch 2048, 15000 steps: 0.98 (peak; 0.94 at the last window).

## Attention-free design, full model, exact match (width 64 per token, hidden 1024, seed 0)
| run | weights | examples | result |
|---|---|---|---|
| add, 2 layers | 7,616,256 | 4M | 4 digits: train 0.925 / held 0.922 |
| add, 1 layer | 2,242,304 | 4M | stuck at 2 digits (0.76 / 0.67) |
| mul, 1 layer | 2,242,304 | 8M | stage 2x1 reached at the very end; 2-digit 0.03 |
| mul, 2 layers | 7,616,256 | 8M | stage 2x2/3x1 reached at the end; 2-digit 0.14 / 0.12 |
| mul, 2 layers, 4 batches accumulated | 7,616,256 | 8M | same: 2-digit 0.13 / 0.10 |
| mul, 3 layers | 12,990,208 | 8M | furthest: 2-digit 0.20 / 0.20, 2x2/3x1 stage 0.42 |

Multiplication still does not work. It does advance further than any attention model (which never passed 2x1), and
depth now helps. For addition the attention model remains much better (99.8% at 8.4M weights).
In every multiplication run the newest stage sat near 0.4-0.6 and climbed steeply once the flip rate started to decay
(last 40% of the run), which suggests the constant flip rate is a noise floor. Being tested next.

## Screen on the attention-free design (2x1 and 2x2 stages, 2M examples, seed 0; 2-digit exact train / held)
base (hidden 1024, rate .002) 0.107 / 0.072 | rate .0005 0.098 / 0.062 | rate .001 0.115 / 0.071 | rate .004 0.066 / 0.050
batch 1024 0.109 / 0.048 | hidden 2048 0.170 / 0.123 | width 128 0.103 / 0.062 | temp_div 3 0.121 / 0.063
Only the larger hidden layer clearly helps. Lower flip rate is not the large win expected.
Next: the input was tern(token + position), a lossy step the one-digit probe did not have. Testing one learned row
per (position, token) instead (`posemb`).

## Per-position embeddings (`posemb`, seed 0, one run each)
Attention-free multiplication, 2M examples (2-digit exact train / held):
| hidden | token + position (re-thresholded) | one row per (position, token) |
|---|---|---|
| 1024 | 0.107 / 0.072 | 0.170 / 0.152 |
| 2048 | 0.170 / 0.123 | 0.200 / 0.157 |
| 4096 | | 0.251 / 0.169 |
A clear help at hidden 1024, smaller at 2048. Rate .001 was no better than .002.
Attention model, addition, 4M examples: it hurts. Width 256 stuck at 2 digits (was 4 digits, 0.83);
width 512 0.93 / 0.93 (was 0.98). So posemb is used for the attention-free design only.
2-digit multiplication is still far from solved.

## Long multiplication runs (attention-free, per-position embeddings, 20M examples, seed 0)
| model | weights | 2-digit exact train / held | 3-digit |
|---|---|---|---|
| 2 layers, hidden 2048 | 21,533,696 | 0.305 / 0.277 | 0.01 |
| 3 layers, hidden 1024 | 13,001,728 | 0.323 / 0.273 | 0.01 |
Neither solves 2-digit products. Train equals held-out, so this is not memorizing. The 2x2 stage sat near 0.26 from
3M to 15M examples and climbed to 0.55 only while the flip rate decayed; it was still rising at the end.
Continuation runs (same weights, `init_from`) test whether a lower rate or a larger batch keeps it rising.

Continuations of the 3-layer run, 20M more examples each (2-digit held / 2x2 stage accuracy):
| continuation | 2-digit held | stage |
|---|---|---|
| rate .0005, batch 256 | 0.24 | 0.50 (flat) |
| rate .002, batch 2048 | 0.44 (train 0.50) | 0.77 (still rising) |
Batch size, not flip rate, is the lever: the gradient behind each flip decision was too noisy. 1 seed.

40M more examples each from the batch-2048 weights (2-digit means operands up to 2 digits; 1 seed):
| continuation | 2-digit train / held | 2x2 stage |
|---|---|---|
| batch 2048 | 0.58 / 0.53 | 0.80 (reached the 0.8 threshold at the last evaluation) |
| batch 2048 x 4 accumulated (8192) | 0.51 / 0.45 | 0.78 |
The 2x2 stage is now passed, after 100M examples over four chained runs. No training on 3x2 yet, and 3-digit
products are still about 1% exact. Accumulating 4 batches was not better at equal examples (4x fewer updates).
Next: the full curriculum from scratch at batch 2048, 3 seeds, to see whether the chain of warm starts mattered.

## Voting (digit-wise majority of fully ternary models; "both orders" adds each model run on b+a)
Five models: d2048, d1024 accum4, d1024, d512 accum4 seeds 0 and 1. Held-out addition, no new training.
| | wrong of 200,000 (seed 1, subset chosen here) | wrong of 1,000,000 (seed 2, fresh) |
|---|---|---|
| best single model | 169 | 808 |
| best 3 | 8 | 29 |
| best 5 | 3 | 10 |
| best 5, both orders | 2 | 4 (99.9996%) |
Weights stored: 50.5M (12.6 MB at 2 bits), 1.7x the best single model; compute per problem 3.4x (from weight counts).
Target 99.9999% = at most 1 per million: not yet met. Next: more large voters.


After training 5 more voters (seed 3 sample, another 1,000,000 fresh problems; `results/vote_more.txt`):
single models 863 (d2048) to 6113 wrong; 3 voters 8 wrong; 5 voters 0 wrong; 4+ voters in both orders 0 wrong.
Voter quality varies a lot by seed (width 1024: 1045 to 6113). The new d2048 seed (2084) was worse than some d1024.
Next: all held-out problems (`ta/vote_all.py`), target at most 10 wrong of 10M. Voter order was picked from the seed 3
sample, which is part of that set.

## Result: 99.9999% on addition reached (every held-out problem, 9,996,458; `results/vote_all.txt`)
Voters A-D are width 1024, accumulate 4 (8.4M weights each); E is width 2048 (29.4M). "Both orders" also runs b+a.
| set | wrong | exact | weights (2 bits) | compute vs E alone |
|---|---|---|---|---|
| E alone (best single) | 8405 | 99.916% | 7.4 MB | 1x |
| A-C | 171 | 99.9983% | 6.3 MB | 0.9x |
| A-C, both orders | 69 | 99.9993% | 6.3 MB | 1.7x |
| A-E | 4 | 99.99996% | 15.8 MB | 2.1x |
| A-D, both orders | 0 | 100% | 8.4 MB | 2.3x |
| A-E, both orders | 1 | 99.99999% | 15.8 MB | 4.3x |
The target (at most 10 wrong) is met by A-E, A-D both orders and A-E both orders. A = voter_d1024_a4_s2, B = s4,
C = comb_d1024_accum4, D = voter_d1024_a4_s1, E = comb_d2048_dh128. All weights and activations ternary.
Caveats: voters and their order were picked using a 1,000,000 sample that is part of this set; only held-out
problems were scored, not the 90M training ones; compute is from weight counts, not timed.


## Full check of every addition problem (`python -m ta.verify`, `results/verify_all.json`)
Voting set A-D, both orders, all 100,000,000 ordered pairs, 9.6 h on the M4.

| Problems | Scored | Wrong |
|---|---|---|
| Held out (never trained on) | 9,996,458 | 0 |
| Training side | 90,003,542 | 46 |
| All | 100,000,000 | 46 (99.999954% right) |

The 99.9999% target (at most 100 wrong) holds over the whole problem space. Not perfect: 46 sums are wrong.
281,322 of the 50,005,000 unordered pairs needed all eight ballots.
Errors are all on the training side; the four models and their order were picked using a held-out sample,
which would favour held-out scores.
