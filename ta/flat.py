"""Diagnostic: no attention. The 9 problem tokens side by side into one gated ternary layer.
Tells whether multiplication fails because of routing (attention) or because of the layer + flip rule.
python -m ta.flat"""
import time, numpy as np, torch
import torch.nn.functional as F
from . import data, model

def run(bd, out, H, E=64, steps=3000, batch=512, lr=0.002, cap=0.2, dev="mps", layers=1):
    g = torch.Generator().manual_seed(0)
    L = 9  # positions 0..8 hold the problem; one answer digit needs no earlier answer digits
    shapes = dict(emb=(L * 12, E), up=(L * E, H), gate=(L * E, H), out=(H, 12))
    for i in range(1, layers):  # later layers read the input again next to the previous layer's features (no sum)
        shapes |= {f"down{i}": (H, H), f"up{i}": (L * E + H, H), f"gate{i}": (L * E + H, H)}
    w = {n: (torch.randint(0, 3, s, generator=g) - 1).float().to(dev) for n, s in shapes.items()}
    r, acc = np.random.default_rng(0), []
    offs = torch.arange(L, device=dev) * 12
    for i in range(steps):
        a, b = r.integers(0, 100, batch), r.integers(0, 10**bd, batch)
        x = torch.from_numpy(data.tokens(1, a, b, a * b, True)).to(dev)
        p = {n: v.requires_grad_(True) for n, v in w.items()}
        h = model.tern(p["emb"][x[:, :L] + offs]).flatten(1)
        u = model.tern(h @ p["up"]) * model.tern(h @ p["gate"])
        for j in range(1, layers):
            z = torch.cat([h, model.tern(u @ p[f"down{j}"])], 1)
            u = model.tern(z @ p[f"up{j}"]) * model.tern(z @ p[f"gate{j}"])
        lg = u @ p["out"] / (H ** 0.5 / 1.5)
        y = x[:, 9 + out]
        F.cross_entropy(lg, y).backward()
        acc.append((lg.argmax(-1) == y).float().mean().item())
        with torch.no_grad():
            torch.manual_seed(i)
            for n, v in p.items():
                z = v.grad.abs() / (v.grad.pow(2).mean().sqrt() + 1e-20)
                pr = (lr * z ** 2).clamp(max=cap)
                w[n] = (v - (torch.rand_like(pr) < pr).float() * v.grad.sign()).clamp(-1, 1).detach()
    return [round(float(np.mean(acc[j - 50:j])), 2) for j in range(steps // 5, steps + 1, steps // 5)]

if __name__ == "__main__":
    torch.set_num_threads(4)
    for kw in (dict(layers=2, steps=30000), dict(layers=2, steps=15000, batch=2048)):
        t = time.time()
        print(f"2x2 tens digit {kw}:", run(2, 1, 1024, **kw), f"{time.time() - t:.0f}s", flush=True)
