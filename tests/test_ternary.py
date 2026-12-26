import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ta import data, model, train

def ternary(x):
    return bool(((x == -1) | (x == 0) | (x == 1)).all())

def batch(n=64):
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 10000, n), rng.integers(0, 10000, n)
    return torch.from_numpy(data.tokens(0, a, b, a + b))

def test_forward_is_ternary():
    for over in (dict(), dict(pos_qk=0, gate=False, layers=3), dict(arch="flat", layers=3, d=16, dff=64), dict(posemb=True), dict(arch="flat", posemb=True, d=16, dff=64)):
        c = train.config(over)
        w = {n: v.float() for n, v in model.init(c, 0).items()}
        model.TRACE = []
        model.forward(w, c, batch()[:, :16])
        kinds = {k for k, _ in model.TRACE}
        assert kinds == {"tern", "mask"}
        for kind, x in model.TRACE:
            assert ternary(x) if kind == "tern" else bool(((x == 0) | (x == 1)).all())
        model.TRACE = None

def test_saved_state_is_ternary_only(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    train.run(dict(name="t", examples=256, batch=64, evals=2, d=32, dff=32, heads=2, dh=8, pos_qk=4,
                   layers=1, device="cpu", lr=0.1, cap=0.5))
    s = torch.load(tmp_path / "runs/t/ck.pt", weights_only=False)
    assert set(s) == {"w", "step", "level", "wall", "hist", "group_acc", "err", "cfg"}  # no optimizer, no latent weights
    c = s["cfg"]
    assert {n: tuple(v.shape) for n, v in s["w"].items()} == model.shapes(c)
    assert all(v.dtype == torch.int8 and ternary(v) for v in s["w"].values())
    assert s["group_acc"].shape == (2 * data.NG,)

def test_training_step_changes_only_by_single_steps():
    c = train.config(dict(device="cpu", lr=1.0, cap=1.0))
    w = model.init(c, 0)
    new, _, flips, _ = train.train_step(w, c, [batch()], 1.0, 0)
    assert flips > 0 and all(new[n].dtype == torch.int8 and ternary(new[n]) for n in new)
    assert all(int((new[n].int() - w[n].int()).abs().max()) <= 1 for n in new)

def test_token_format():
    t = data.tokens(0, np.array([24]), np.array([25]), np.array([600]))
    assert "".join("0123456789+*"[i] for i in t[0]) == "0024+002500000600"

def test_flat_is_causal():
    c = train.config(dict(arch="flat", layers=2, d=16, dff=64))
    w = {n: v.float() for n, v in model.init(c, 0).items()}
    a, b = batch()[:, :16], batch()[:, :16].clone()
    b[:, 10:] = (b[:, 10:] + 1) % 10
    la, lb = model.forward(w, c, a), model.forward(w, c, b)
    assert la.shape == (len(a), 16, 12) and torch.equal(la[:, :10], lb[:, :10]) and not torch.equal(la[:, 10:], lb[:, 10:])

def test_warm_start_copies_only_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    base = dict(batch=64, d=16, dff=32, arch="flat", device="cpu", evals=1)
    train.run(dict(name="a", examples=128, **base))
    train.run(dict(name="b", examples=64, init_from="a", lr=0.0, **base))
    a, b = (torch.load(tmp_path / f"runs/{n}/ck.pt", weights_only=False) for n in "ab")
    assert all(torch.equal(a["w"][n], b["w"][n]) for n in a["w"]) and b["step"] == 1

def test_counter_experiment_state_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "ROOT", tmp_path)
    base = dict(batch=64, d=16, dff=32, heads=2, dh=8, device="cpu", evals=1, gain=0.6)
    for K in (1, 7, 127, -1):
        train.run(dict(name=f"k{K}", examples=640, state=K, **base))
        s = torch.load(tmp_path / f"runs/k{K}/ck.pt", weights_only=False)
        assert all(v.dtype == torch.int8 and ternary(v) for v in s["w"].values())
        if K > 0:
            assert all(v.dtype == torch.int8 and int(v.abs().max()) <= K for v in s["acc"].values())
            assert any(v.any() for v in s["acc"].values())
        c = s["cfg"]
        start = model.init(c, 0)
        assert any(not torch.equal(s["w"][n], start[n]) for n in start)  # it does flip
