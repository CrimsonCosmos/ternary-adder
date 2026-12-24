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
