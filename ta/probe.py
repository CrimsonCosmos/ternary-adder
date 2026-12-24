"""Seconds-long probe: learn one answer digit of 1-digit a*b or a+b.  python -m ta.probe '{base}' '[{...},...]'"""
import json, sys, time, numpy as np, torch
import torch.nn.functional as F
from . import train, model, data

def probe(over, task="mul", steps=1500, digits=1, out=(0, 1), bdigits=None):
    c = train.config({**dict(layers=1, batch=256), **over})
    w = model.init(c, c["seed"], c["device"]); r = np.random.default_rng(c["seed"]); acc = []
    k = 1 if task == "mul" else 0
    for i in range(steps):
        a, b = r.integers(0, 10**digits, c["batch"]), r.integers(0, 10**(bdigits or digits), c["batch"])
        x = torch.from_numpy(data.tokens(k, a, b, a * b if k else a + b, True)).to(c["device"])
        p = {n: v.float().requires_grad_(True) for n, v in w.items()}
        lg = model.forward(p, c, x[:, :16])[:, [8 + j for j in out]]
        F.cross_entropy(lg.reshape(-1, 12), x[:, [9 + j for j in out]].reshape(-1)).backward()
        acc.append(float((lg.argmax(-1) == x[:, [9 + j for j in out]]).all(1).float().mean()))
        with torch.no_grad():
            torch.manual_seed(i)
            for n, v in p.items():
                g = v.grad
                if g is None: continue
                z = g.abs() / (g.pow(2).mean().sqrt() + 1e-20)
                pr = (c["lr"] * z ** c["gamma"]).clamp(max=c["cap"])
                w[n] = (v - (torch.rand_like(pr) < pr).float() * g.sign()).clamp(-1, 1).to(torch.int8)
    return [round(float(np.mean(acc[j:j + 50])), 2) for j in range(steps // 5 - 50, steps, steps // 5)]

if __name__ == "__main__":
    torch.set_num_threads(4)
    base = json.loads(sys.argv[1])
    for o in json.loads(sys.argv[2]):
        o = {**base, **o}
        kw = {k: o.pop(k) for k in ("task", "steps", "digits", "out", "bdigits") if k in o}
        t = time.time()
        print({k: v for k, v in o.items()}, probe(o, **kw), f"{time.time()-t:.0f}s", flush=True)
