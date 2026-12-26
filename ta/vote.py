"""Digit-wise majority vote of saved ternary models on held-out addition; also where the errors are.
python -m ta.vote N name...   (strongest model first: it wins ties)

Each voter casts one digit per answer position; the counts are temporary. A "+s" voter is the same model on b+a.
Predictions are teacher-forced, and "all 8 voted digits right" is then the same as greedy voted decoding."""
import os, sys, time, numpy as np, torch
from . import data, model, train

def sample(n, seed=1):
    idx = np.memmap(data.ROOT / "add_held.idx", np.uint32, "r")
    ix = np.asarray(idx[np.sort(np.random.default_rng(seed).choice(len(idx), min(n, len(idx)), replace=False))], np.int64)
    return ix // data.N, ix % data.N

@torch.no_grad()
def predict(name, a, b):
    s = torch.load(train.ROOT / "runs" / name / "ck.pt", weights_only=False)
    c = {**model.DEFAULTS, **s["cfg"]}
    assert c["reverse"], name  # all voters must write digits in the same order
    w = {m: v.to(c["device"]).float() for m, v in s["w"].items()}
    t = torch.from_numpy(data.tokens(0, a, b, a + b, True))
    return np.concatenate([model.forward(w, c, t[i:i + 1024, :16].to(c["device"]))[:, 8:].argmax(-1).cpu().numpy()
                           for i in range(0, len(t), 1024)]).astype(np.uint8)

def vote(preds):
    count = sum(np.eye(12, dtype=np.float32)[p] for p in preds) + np.eye(12, dtype=np.float32)[preds[0]] * 0.5
    return count.argmax(-1)

if __name__ == "__main__":
    torch.set_num_threads(4)
    n, names = int(sys.argv[1]), sys.argv[2:]
    a, b = sample(n, int(os.environ.get("SEED", 1)))
    truth = data.tokens(0, a, b, a + b, True)[:, 9:]
    for name in names:  # a voter may still be training in another process
        while name.startswith("voter_") and not (train.ROOT / "results" / f"{name}.json").exists():
            time.sleep(60)
    preds = {}
    for name in names:
        for tag, x, y in ((name, a, b), (name + "+s", b, a)):
            preds[tag] = predict(name, x, y)
            print(f"{tag}\twrong {(preds[tag] != truth).any(1).sum()} of {len(a)}", flush=True)
    keys = list(preds)
    plain = keys[::2]
    for label, ks in [("swap pair of best", keys[:2])] + \
                     [(f"best {k} models", plain[:k]) for k in range(3, len(plain) + 1, 2)] + \
                     [(f"best {k} models, both orders", keys[:2 * k]) for k in range(2, len(plain) + 1)]:
        v = vote([preds[k] for k in ks])
        print(f"vote {label}: wrong {(v != truth).any(1).sum()}", flush=True)
    bad = preds[keys[0]] != truth
    rows = bad.any(1)
    print("best model: wrong digits per answer position (lowest first)", bad.sum(0).tolist())
    print("best model: wrong problems with 1 / 2 / 3+ wrong digits", [int((bad.sum(1) == k).sum()) for k in (1, 2)], int((bad.sum(1) >= 3).sum()))
    car, cin = np.zeros(len(a), int), np.zeros(len(a), int)
    for i in range(4):
        cin = ((a // 10**i % 10) + (b // 10**i % 10) + cin) // 10
        car += cin
    print("error rate per million by number of carries 0-4",
          [round(1e6 * rows[car == k].mean()) for k in range(5)])
    big = np.maximum(a, b)
    print("error rate per million by longer operand length 1-4",
          [round(1e6 * rows[(big >= (10**(L-1) if L > 1 else 0)) & (big < 10**L)].mean()) if ((big < 10**L) & (big >= 10**(L-1))).any() else None for L in range(1, 5)])
