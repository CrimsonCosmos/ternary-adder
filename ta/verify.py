"""Score the 4-model, both-orders vote on ALL 100,000,000 addition problems. Resumable.
   python -m ta.verify check   fast forward == model.forward, early exit == full vote, and timing
   python -m ta.verify         the full run (progress in results/verify_all.json)

a+b and b+a are voted from the same 8 passes (4 models x 2 operand orders), so only a <= b is enumerated.
Early exit: once 5 of the 8 voters give the same digit everywhere, the other 3 cannot change the vote (with or
without the tie-break), so they are not run. The answer is identical to running all 8."""
import json, sys, time, numpy as np, torch
from . import data, model, train
from .vote import vote

NAMES = ["voter_d1024_a4_s2", "voter_d1024_a4_s4", "comb_d1024_accum4", "voter_d1024_a4_s1"]  # first wins ties
ORDER = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1)]  # (model, operands swapped)
BATCH = 1024
HALF = {}  # float16 copies of each model's ternary weights, for speed
OUT = train.ROOT / "results" / "verify_all.json"

def load(name):
    s = torch.load(train.ROOT / "runs" / name / "ck.pt", weights_only=False)
    c = {**model.DEFAULTS, **s["cfg"]}
    assert (c["arch"], c["layers"], c["gate"], c["parallel"], c["deep_out"], c["pos_qk"], c["posemb"], c["reverse"],
            c["att_pos_only"], c["pos_every"]) == ("attn", 1, True, False, False, 0, False, True, False, False), name
    return {m: v.to(c["device"]).float() for m, v in s["w"].items()}, c

def fast(w, c, tok):
    """model.forward(...)[:, 8:].argmax(-1) for this one-layer design, computing answer positions only."""
    # Matrix products run in the weights' dtype. In float16 they are exact: every partial sum is an integer of size at
    # most the number of terms, which is <= 2048. Thresholds (means) are computed in float32, as before.
    dtype = w["out"].dtype
    def t(x):
        x = x.float()
        ax = x.abs()
        return (x.sign() * (ax > c["tern_k"] * ax.mean(-1, keepdim=True))).to(dtype)
    assert dtype == torch.float32 or max(w["0.down"].shape[0], w["0.up"].shape[0], w["0.o"].shape[0]) <= 2048
    B, L, H, h = len(tok), 16, c["heads"], c["dh"]
    x = t(w["emb"][tok] + w["pos"][:L])
    split = lambda y: y.view(B, -1, H, h).transpose(1, 2)
    q, k, v = split(t(x[:, 8:] @ w["0.q"])), split(t(x @ w["0.k"])), split(t(x @ w["0.v"]))
    s = (q @ k.transpose(-1, -2)).float()
    causal = torch.ones(L, L, dtype=torch.bool, device=tok.device).tril()[8:]
    wth = (s.abs() * causal).sum(-1, keepdim=True) / causal.sum(-1).view(1, 1, 8, 1)
    m = ((s > c["att_k"] * wth) & causal).to(dtype)
    a = t(t(m @ v).transpose(1, 2).reshape(B, 8, H * h) @ w["0.o"])
    y = t(x[:, 8:] + a)
    u = t(y @ w["0.up"]) * t(y @ w["0.gate"])
    y = t(y + t(u @ w["0.down"]))
    return (y @ w["out"]).argmax(-1)

@torch.no_grad()
def predict(m, a, b):
    w, c = m
    if id(w) not in HALF:
        HALF[id(w)] = {k: v.half() for k, v in w.items()}
    w = HALF[id(w)]
    tok = torch.from_numpy(data.tokens(0, a, b, a + b, True)[:, :16])
    return np.concatenate([fast(w, c, tok[i:i + BATCH].to(c["device"])).cpu().numpy()
                           for i in range(0, len(tok), BATCH)]).astype(np.uint8)

def score(models, a, b):
    """-> (wrong for a+b, wrong for b+a, number of pairs that needed all 8 voters)."""
    truth = data.tokens(0, a, b, a + b, True)[:, 9:]
    args = ((a, b), (b, a))
    p = [predict(models[i], *args[s]) for i, s in ORDER[:5]]
    hard = np.flatnonzero(~np.all([(x == p[0]).all(1) for x in p[1:]], axis=0))
    bad_ab = (p[0] != truth).any(1)
    bad_ba = bad_ab.copy()
    if hard.size:
        h = [x[hard] for x in p] + [predict(models[i], args[s][0][hard], args[s][1][hard]) for i, s in ORDER[5:]]
        bad_ab[hard] = (vote(h) != truth[hard]).any(1)
        # seen from b+a, each model's two passes trade places, which changes only who breaks ties
        bad_ba[hard] = (vote([h[j ^ 1] for j in range(8)]) != truth[hard]).any(1)
    return bad_ab, bad_ba, hard.size

def pairs(a0, n):
    """Unordered pairs for whole rows a0.. until at least n of them. -> a, b, next a0."""
    rows, size = [], 0
    while a0 < data.N and size < n:
        rows.append(a0); size += data.N - a0; a0 += 1
    a = np.concatenate([np.full(data.N - r, r) for r in rows])
    b = np.concatenate([np.arange(r, data.N) for r in rows])
    return a, b, a0

def check(models):
    rng = np.random.default_rng(5)
    a, b = rng.integers(0, data.N, 100_000), rng.integers(0, data.N, 100_000)
    for (w, c), name in zip(models, NAMES):
        tok = torch.from_numpy(data.tokens(0, a, b, a + b, True)[:, :16])
        with torch.no_grad():
            ref = np.concatenate([model.forward(w, c, tok[i:i + 1024].to(c["device"]))[:, 8:].argmax(-1).cpu().numpy()
                                  for i in range(0, len(tok), 1024)])
        same = (predict((w, c), a, b) == ref).all()
        print(name, "fast forward identical:", bool(same), flush=True)
        assert same
    truth = data.tokens(0, a, b, a + b, True)[:, 9:]
    t0 = time.time()
    bad_ab, bad_ba, nhard = score(models, a, b)
    dt = time.time() - t0
    for x, y, bad in ((a, b, bad_ab), (b, a, bad_ba)):
        full = vote([predict(models[i], *((x, y), (y, x))[s]) for i, s in ORDER])
        assert np.array_equal((full != truth).any(1), bad)
    print(f"early exit identical to full vote; needed all 8: {nhard} of {len(a)}")
    print(f"{len(a) / dt:.0f} pairs/s -> full run about {data.N * (data.N + 1) / 2 / (len(a) / dt) / 3600:.1f} h")

def main(models):
    held = np.load(data.ROOT / "add_heldout.npy", mmap_mode="r")
    st = json.loads(OUT.read_text()) if OUT.exists() else dict(names=NAMES, next_a=0, seconds=0.0, all_eight=0,
        train=dict(problems=0, wrong=0), held=dict(problems=0, wrong=0))
    assert st["names"] == NAMES
    while st["next_a"] < data.N:
        t0 = time.time()
        a, b, nxt = pairs(st["next_a"], 500_000)
        bad_ab, bad_ba, nhard = score(models, a, b)
        i = a * data.N + b
        h = ((held[i >> 3] >> (7 - (i & 7))) & 1).astype(bool)
        for key, part in (("train", ~h), ("held", h)):
            st[key]["problems"] += int(part.sum() + (part & (a != b)).sum())
            st[key]["wrong"] += int(bad_ab[part].sum() + bad_ba[part & (a != b)].sum())
        st.update(next_a=nxt, all_eight=st["all_eight"] + nhard, seconds=st["seconds"] + time.time() - t0)
        OUT.with_suffix(".tmp").write_text(json.dumps(st)); OUT.with_suffix(".tmp").replace(OUT)
        done = st["train"]["problems"] + st["held"]["problems"]
        print(f"{done} scored, wrong train {st['train']['wrong']} held {st['held']['wrong']}, {st['seconds']:.0f}s", flush=True)
        train.battery_wait()
    assert st["train"]["problems"] + st["held"]["problems"] == data.N ** 2
    print("COMPLETE: all", data.N ** 2, "problems scored; wrong:", st["train"]["wrong"] + st["held"]["wrong"])

if __name__ == "__main__":
    torch.set_num_threads(4)
    models = [load(n) for n in NAMES]
    check(models) if sys.argv[1:] == ["check"] else main(models)
