"""Exact match of saved checkpoints on a large uniform sample of ALL held-out problems.  python -m ta.final [n] name..."""
import sys, numpy as np, torch
from . import data, model, train

def score(name, n=1_000_000, op="add"):
    s = torch.load(train.ROOT / "runs" / name / "ck.pt", weights_only=False)
    c = {**model.DEFAULTS, **s["cfg"]}  # older checkpoints lack newer keys (defaults = old behaviour)
    k = data.OPS.index(op)
    idx = np.memmap(data.ROOT / f"{op}_held.idx", np.uint32, "r")
    ix = np.asarray(idx[np.sort(np.random.default_rng(1).choice(len(idx), min(n, len(idx)), replace=False))], np.int64)
    a, b = ix // data.N, ix % data.N
    tok = data.tokens(k, a, b, a + b if k == 0 else a * b, c["reverse"])
    res = train.evaluate({m: v.to(c["device"]).float() for m, v in s["w"].items()}, c, {(op, 4, "held"): tok})
    r = res[f"{op}_4_held"]
    wrong = round((1 - r["exact"]) * len(tok))
    return f"{name}\t{op}\t{r['exact']:.5f}\t{wrong}\t{len(tok)}"

if __name__ == "__main__":
    torch.set_num_threads(4)
    for name in sys.argv[2:]:
        line = score(name, int(sys.argv[1]))
        with open(train.ROOT / "results" / "final.tsv", "a") as f:
            f.write(line + "\n")
        print(line, flush=True)
