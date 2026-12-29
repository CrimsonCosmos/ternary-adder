"""Are the numbers in the page's diagram the training code's numbers?  python -m web.check_trace [cases]
Every stage is recomputed here with PyTorch and compared value by value. Prints counts only."""
import json, subprocess, sys, tempfile, numpy as np, torch
from ta import data, train, verify

ROOT = train.ROOT

def stages(w, c, seq):
    H, h, K, L = c["heads"], c["dh"], c["tern_k"], len(seq)
    out = {}
    def step(name, raw):
        ax = raw.float().abs()
        t = raw.float().sign() * (ax > K * ax.mean(-1, keepdim=True))
        out[name] = (raw, t)
        return t
    x = step("x", w["emb"][seq] + w["pos"][:L])
    k, v = step("k", x @ w["0.k"]), step("v", x @ w["0.v"])
    q = step("q", x[-1] @ w["0.q"])
    scores = (q.view(H, 1, h) @ k.view(L, H, h).permute(1, 2, 0)).view(H, L)
    mask = (scores > c["att_k"] * scores.abs().mean(-1, keepdim=True)).float()
    acc = (mask[:, None, :] @ v.view(L, H, h).transpose(0, 1)).view(H, h)
    o = step("sum", acc)
    a = step("a", o.reshape(H * h) @ w["0.o"])
    y = step("y", x[-1] + a)
    u = step("up", y @ w["0.up"]) * step("gate", y @ w["0.gate"])
    z = step("z", y + step("down", u @ w["0.down"]))
    return out, scores, mask, u, z @ w["out"]

def main(n):
    rng = np.random.default_rng(23)
    cases = []
    for _ in range(n):
        a, b = rng.integers(0, 10000, 2)
        tok = data.tokens(0, np.array([a]), np.array([b]), np.array([a + b]), True)[0]
        cases.append([int(rng.integers(4)), [int(t) for t in tok[:9 + rng.integers(8)]]])
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(cases, f); f.flush()
        js = json.loads(subprocess.run(["node", str(ROOT / "web/check_trace.js"), str(ROOT / "dist/ternary-adder/index.html"),
                                        f.name], capture_output=True, text=True, check=True).stdout)
    models = [verify.weights.load(name, "cpu") for name in verify.NAMES]
    total = differ = 0
    def same(got, ref):
        nonlocal total, differ
        got, ref = np.asarray(got, np.float64), ref.numpy().astype(np.float64)
        assert got.shape == ref.shape, (got.shape, ref.shape)
        total += got.size; differ += int((got != ref).sum())
    for (m, seq), j in zip(cases, js):
        out, scores, mask, u, logits = stages(*models[m], torch.tensor(seq))
        for name in ("x", "k", "v"):
            raw, t = out[name]
            if name == "x":
                raw, t = raw[-1], t[-1]; same(j[name]["raw"], raw); same(j[name]["out"], t)
            else:
                same([p["raw"] for p in j[name]], raw); same([p["out"] for p in j[name]], t)
        for name in ("q", "a", "y", "up", "gate", "down", "z"):
            same(j[name]["raw"], out[name][0]); same(j[name]["out"], out[name][1])
        same([p["raw"] for p in j["sum"]], out["sum"][0]); same([p["out"] for p in j["sum"]], out["sum"][1])
        same(j["scores"], scores); same(j["mask"], mask); same(j["u"], u); same(j["logits"], logits); same(j["engine"], logits)
    print(f"{n} passes, {total} numbers compared: {differ} differ")
    assert not differ

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
