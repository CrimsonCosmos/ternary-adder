"""Score fixed voting sets on EVERY held-out addition problem, in chunks. python -m ta.vote_all name...
Prints cumulative wrong counts after each chunk, so the last block is the result."""
import sys, numpy as np, torch
from . import data, model, train
from .vote import vote

CHUNK = 500_000

@torch.no_grad()
def predict(w, c, a, b):
    t = torch.from_numpy(data.tokens(0, a, b, a + b, True))
    return np.concatenate([model.forward(w, c, t[i:i + 1024, :16].to(c["device"]))[:, 8:].argmax(-1).cpu().numpy()
                           for i in range(0, len(t), 1024)]).astype(np.uint8)

if __name__ == "__main__":
    torch.set_num_threads(4)
    names = sys.argv[1:]
    models = []
    for name in names:
        s = torch.load(train.ROOT / "runs" / name / "ck.pt", weights_only=False)
        c = {**model.DEFAULTS, **s["cfg"]}
        assert c["reverse"], name
        models.append(({m: v.to(c["device"]).float() for m, v in s["w"].items()}, c))
    ix = np.asarray(np.memmap(data.ROOT / "add_held.idx", np.uint32, "r"), np.int64)
    wrong, done = {}, 0
    for start in range(0, len(ix), CHUNK):
        a, b = ix[start:start + CHUNK] // data.N, ix[start:start + CHUNK] % data.N
        truth = data.tokens(0, a, b, a + b, True)[:, 9:]
        plain, both = [], []
        for w, c in models:
            plain.append(predict(w, c, a, b))
            both += [plain[-1], predict(w, c, b, a)]
        sets = {f"single {n}": p[None] for n, p in zip(names, plain)}
        sets |= {f"vote first {k}": plain[:k] for k in (3, 5) if k <= len(names)}
        sets |= {f"vote first {k}, both orders": both[:2 * k] for k in range(2, len(names) + 1)}
        done += len(a)
        for label, ps in sets.items():
            out = ps[0] if len(ps) == 1 else vote(list(ps))
            wrong[label] = wrong.get(label, 0) + int((out != truth).any(1).sum())
        print(f"--- {done} of {len(ix)}", flush=True)
        for label, n in wrong.items():
            print(f"{label}: wrong {n}", flush=True)
