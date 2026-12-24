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
