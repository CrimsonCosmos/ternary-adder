"""One unattended run: generate batches, train by stochastic ternary flips, test, adapt, checkpoint."""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from . import data, model

ROOT = Path(__file__).resolve().parent.parent
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
RUN = dict(name="tmp", seed=0, ops=["add"], max_level=1, start_level=1, batch=256, accum=1,
           examples=500_000, lr=0.002, gamma=2.0, cap=0.2, lr_floor=0.1, reverse=True, anneal=0.0, anneal_floor=0.05,
           evals=20, advance=0.9, share_floor=0.25, pairs=False, frozen=False, init_from="", device=DEV,
           # EXPERIMENT ONLY (lifts "nothing stored per weight"): state 0 none; K>0 an integer counter in -K..K
           # per weight (1 = one extra trit); -1 a float accumulator. gain = share of the flip threshold added
           # per step by a gradient of one rms; it follows the same schedule as lr.
           state=0, gain=0.06)

def config(over):
    bad = set(over) - set(RUN) - set(model.DEFAULTS)
    assert not bad, bad
    return {**model.DEFAULTS, **RUN, **over}

def group_info(g):
    op, r = divmod(g, data.NG)
    return op, r // 32 + 1, (r // 8) % 4 + 1, r % 8  # op, len a, len b, carries

class Sampler:
    def __init__(self, c, pool):
        self.c, self.pool = c, pool
        ops = [data.OPS.index(o) for o in c["ops"]]
        self.gids = np.array([g for g in range(2 * data.NG) if group_info(g)[0] in ops and pool.size(g)])
        # unlock stage: longer operand length, or (pairs) len a + len b - 1, i.e. 1x1, 2x1, 2x2/3x1, ...
        self.lv = np.array([sum(group_info(g)[1:3]) - 1 if c["pairs"] else max(group_info(g)[1:3]) for g in self.gids])
        self.acc = np.zeros(2 * data.NG)  # per problem group (not per weight)

    def weights(self, level):
        on = self.lv <= level
        weak = (1 - self.acc[self.gids]) ** 2 + 0.01
        weak = weak * on / (weak * on).sum()
        w = self.c["share_floor"] * on / on.sum() + (1 - self.c["share_floor"]) * weak
        return w / w.sum()

    def draw(self, n, level, rng):
        g = rng.choice(self.gids, n, p=self.weights(level))
        return g, self.pool.fetch(g, rng)

    def update(self, g, correct):
        cnt = np.bincount(g, minlength=2 * data.NG)
        hit = np.bincount(g, correct, minlength=2 * data.NG)
        m = cnt > 0
        a = 1 - 0.9 ** (cnt[m] / 4)  # trust bigger samples more
        self.acc[m] += a * (hit[m] / cnt[m] - self.acc[m])

def eval_sets(c, n=1000, seed=999):
    """Fixed uniform samples per (op, level, split). Level = longer operand length."""
    out, rng = {}, np.random.default_rng(seed)
    for op in c["ops"]:
        k = data.OPS.index(op)
        held = np.load(data.ROOT / f"{op}_heldout.npy", mmap_mode="r")
        for L in range(1, c["max_level"] + 1):
            hi, lo = 10 ** L, 10 ** (L - 1) if L > 1 else 0
            if L <= 2:  # small population: enumerate
                a, b = np.divmod(np.arange(hi * hi), hi)
            else:
                a, b = rng.integers(0, hi, 200_000), rng.integers(0, hi, 200_000)
            keep = (a >= lo) | (b >= lo)
            a, b = a[keep], b[keep]
            i = a * data.N + b
            h = (held[i >> 3] >> (7 - (i & 7))) & 1
            for split, v in (("train", 0), ("held", 1)):
                j = np.flatnonzero(h == v)
                j = rng.choice(j, min(n, j.size), replace=False)
                x, y = a[j], b[j]
                out[op, L, split] = data.tokens(k, x, y, x + y if k == 0 else x * y, c["reverse"])
    return out

@torch.no_grad()
def evaluate(w, c, sets):
    res = {}
    for key, tok in sets.items():
        t = torch.from_numpy(tok).to(c["device"])
        preds = [model.forward(w, c, t[i:i + 1024, :16])[:, 8:].argmax(-1) for i in range(0, len(t), 1024)]
        ok = torch.cat(preds).cpu().numpy() == tok[:, 9:]
        res["_".join(map(str, key))] = dict(exact=float(ok.all(1).mean()), digit=ok.mean(0).round(4).tolist(), n=len(tok))
    return res

def accumulate(v, g, acc, c, scale):
    """Per-weight memory instead of a coin flip: add the gradient, move one step when the total crosses the
    threshold, then forget. K>0 stores whole counts (stochastic rounding), -1 stores the float itself."""
    u = scale * g / (g.pow(2).mean().sqrt() + 1e-20)
    K = c["state"]
    if K > 0:
        T = K + 1
        u = torch.floor(u * T + torch.rand_like(u)).clamp(-T, T)
        total = acc.float() + u
    else:
        T, total = 1.0, acc + u
    fire = total.abs() >= T
    nv = (v - total.sign() * fire).clamp(-1, 1).to(torch.int8)
    total = total.masked_fill(fire, 0)
    return nv, total.to(acc.dtype)

def new_state(wi, c):
    return {n: torch.zeros_like(v, dtype=torch.int8 if c["state"] > 0 else torch.float32) for n, v in wi.items()} if c["state"] else {}

def train_step(wi, c, batches, rate, step, acc=None):
    """wi: int8 weights (the only per-weight state). Returns (new weights, loss, flips, correct)."""
    w = {n: v.float().requires_grad_(True) for n, v in wi.items()}
    total, correct = 0.0, []
    for tok in batches:
        logits = model.forward(w, c, tok[:, :16])[:, 8:]
        loss = F.cross_entropy(logits.reshape(-1, c["nvocab"]), tok[:, 9:].reshape(-1)) / len(batches)
        loss.backward()
        total += loss.detach()
        correct.append((logits.argmax(-1) == tok[:, 9:]).all(1))
    flips = 0
    if not c["frozen"]:
        torch.manual_seed(c["seed"] * 1_000_003 + step)
        with torch.no_grad():
            new = {}
            for n, v in w.items():
                g = v.grad
                if g is None:
                    new[n] = wi[n]; continue
                if c["state"]:
                    nv, acc[n] = accumulate(v, g, acc[n], c, c["gain"] * rate / c["lr"])
                    flips = flips + (nv != wi[n]).sum()
                    new[n] = nv
                    continue
                z = g.abs() / (g.pow(2).mean().sqrt() + 1e-20)
                p = (rate * z ** c["gamma"]).clamp(max=c["cap"])
                move = (torch.rand_like(p) < p).float() * g.sign()
                nv = (v - move).clamp(-1, 1).to(torch.int8)
                flips = flips + (nv != wi[n]).sum()
                new[n] = nv
            wi = new
    return wi, float(total), int(flips), torch.cat(correct).cpu().numpy()

def battery_wait():
    while True:
        s = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        if "Battery Power" not in s or int(s.split("%")[0].split()[-1]) >= 25:
            return
        time.sleep(300)

def run(over):
    c = config(over)
    rdir = ROOT / "runs" / c["name"]; rdir.mkdir(parents=True, exist_ok=True)
    out = ROOT / "results" / f"{c['name']}.json"
    pool = data.Pool("train")
    sampler = Sampler(c, pool)
    sets = eval_sets(c)
    steps = c["examples"] // (c["batch"] * c["accum"])
    every = max(1, steps // c["evals"])
    ck = rdir / "ck.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        wi = {n: v.to(c["device"]) for n, v in s["w"].items()}
        step, level, wall, hist = s["step"], s["level"], s["wall"], s["hist"]
        sampler.acc = s["group_acc"]; err = s["err"]
        acc = {n: v.to(c["device"]) for n, v in s.get("acc", {}).items()}
    else:
        wi = model.init(c, c["seed"], c["device"])
        step, level, wall, hist, err = 0, c["start_level"], 0.0, [], 1.0
        if c.get("init_from"):  # warm start: another run's ternary weights and curriculum position, nothing else
            s = torch.load(ROOT / "runs" / c["init_from"] / "ck.pt", weights_only=False)
            wi = {n: v.to(c["device"]) for n, v in s["w"].items()}
            level, sampler.acc = s["level"], s["group_acc"]
    if not ck.exists():
        acc = new_state(wi, c)
    params = sum(v.numel() for v in wi.values())
    losses, flips, t0 = [], [], time.time()
    while step < steps:
        rng = np.random.default_rng([c["seed"], step])
        frac = step / steps
        rate = c["lr"] * (c["lr_floor"] + (1 - c["lr_floor"]) * 0.5 * (1 + math.cos(math.pi * max(0.0, frac - 0.6) / 0.4)))
        if c["anneal"]:  # one global number: rate follows the recent training error
            rate *= max(c["anneal_floor"], min(1.0, 2 * err)) ** c["anneal"]
        batches, gs = [], []
        for _ in range(c["accum"]):
            g, (o, a, b, ans) = sampler.draw(c["batch"], level, rng)
            batches.append(torch.from_numpy(data.tokens(o, a, b, ans, c["reverse"])).to(c["device"]))
            gs.append(g)
        wi, loss, fl, ok = train_step(wi, c, batches, rate, step, acc)
        sampler.update(np.concatenate(gs), ok)
        err += 0.05 * (1 - float(ok.mean()) - err)
        losses.append(loss); flips.append(fl / params)
        step += 1
        if step % every == 0 or step == steps:
            res = evaluate({n: v.float() for n, v in wi.items()}, c, sets)
            L = min(level, max(int(k.split("_")[1]) for k in res))
            mean = lambda split: float(np.mean([res[f"{op}_{L}_{split}"]["exact"] for op in c["ops"]]))
            stage_acc = float(sampler.acc[sampler.gids[sampler.lv == level]].mean())
            rec = dict(step=step, examples=step * c["batch"] * c["accum"], level=level, loss=float(np.mean(losses)),
                       train=mean("train"), held=mean("held"), flips=float(np.mean(flips)), stage_acc=stage_acc,
                       wall=wall + time.time() - t0, res=res)
            hist.append(rec)
            with open(rdir / "log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            losses, flips = [], []
            last_stage = 2 * c["max_level"] - 1 if c["pairs"] else c["max_level"]
            if (stage_acc if c["pairs"] else rec["train"]) >= c["advance"] and level < last_stage:
                level += 1
            torch.save(dict(w={n: v.cpu() for n, v in wi.items()}, step=step, level=level, wall=rec["wall"],
                            hist=hist, group_acc=sampler.acc, err=err, cfg=c,
                            **({"acc": {n: v.cpu() for n, v in acc.items()}} if acc else {})), ck)
            battery_wait()
    last = hist[-1]
    summary = dict(name=c["name"], cfg=c, params=params, bytes_2bit=params // 4, level=level,
                   examples=last["examples"], loss=last["loss"], train=last["train"], held=last["held"],
                   flips=last["flips"], wall=round(last["wall"], 1), res=last["res"],
                   curve=[(h["examples"], h["level"], round(h["train"], 3), round(h["held"], 3)) for h in hist])
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary))
    return summary

def line(s):
    L = min(s["level"], max(int(k.split("_")[1]) for k in s["res"]))
    d = np.mean([np.mean(v["digit"]) for k, v in s["res"].items() if k.endswith(f"_{L}_held")])
    return (f"{s['name']}: L{s['level']} train {s['train']:.3f} held {s['held']:.3f} digit {d:.3f} "
            f"loss {s['loss']:.3f} flips {s['flips']:.1e} params {s['params']} ex {s['examples']} {s['wall']:.0f}s")

if __name__ == "__main__":
    over = json.loads(sys.argv[1])
    torch.set_num_threads(4)
    print(line(run(over)))
