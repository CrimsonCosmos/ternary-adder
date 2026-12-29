# ternary-adder

A neural network that is ternary everywhere (weights and activations -1, 0, +1), trained without latent weights or
optimizer state, adds any two whole numbers from 0 to 9999: **46 wrong out of all 100,000,000**, as a vote of four
small transformers (8.4 MB together).

**Try it in your browser:** https://www.ramandu.com/adder ·
**What happened:** [POSTMORTEM.md](POSTMORTEM.md) · **All results:** [RESULTS.md](RESULTS.md)

| Path | What it is |
|---|---|
| `weights/` | the four models, 2 bits per weight (format in `ta/weights.py`) |
| `ta/` | data generation, model, training, voting and full verification (PyTorch) |
| `web/` | the same inference in plain JavaScript, the calculator page and its live architecture diagram |
| `tests/` | forward pass and saved training state are ternary |
| `results/` | logs behind the numbers |

```bash
python -m venv .venv && . .venv/bin/activate && pip install torch numpy pytest
python -m ta.data            # all 200M problems and the held-out split (needs disk space; it checks)
python -m ta.verify check    # fast scorer == model.forward on the committed weights
python -m ta.verify          # score every addition problem (about 10 h on an M4)
python -m web.package        # build the calculator into dist/ (open index.html)
python -m web.check          # its digits == the training code's (needs node)
python -m web.check_trace    # every number in the diagram == PyTorch's
```

Training runs are listed in `queue.json` files and run by `python -m ta.run`; configs of the four voters are in
`results/`.
