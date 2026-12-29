"""The four voting models as one small file.  weights/weights.bin packs each weight into 2 bits
(0 -> -1, 1 -> 0, 2 -> +1), tensor after tensor in the order listed in weights/meta.json.
   python -m ta.weights      re-export from runs/<name>/ck.pt"""
import json, numpy as np, torch
from . import model, train

DIR = train.ROOT / "weights"
CFG = ("heads", "dh", "tern_k", "att_k", "arch", "layers", "gate", "parallel", "deep_out", "pos_qk", "posemb",
       "reverse", "att_pos_only", "pos_every")

def export(names):
    metas, trits = [], []
    for name in names:
        s = torch.load(train.ROOT / "runs" / name / "ck.pt", weights_only=False)
        c = {**model.DEFAULTS, **s["cfg"]}
        shapes = []
        for n, v in s["w"].items():
            a = v.cpu().numpy().astype(np.int8)
            assert np.isin(a, (-1, 0, 1)).all()
            shapes.append([n, *a.shape])
            trits.append((a + 1).astype(np.uint8).ravel())
        metas.append(dict(name=name, shapes=shapes, cfg={k: c[k] for k in CFG}))
    t = np.concatenate(trits)
    count = t.size
    t = np.pad(t, (0, -count % 4)).reshape(-1, 4)
    DIR.mkdir(exist_ok=True)
    (t[:, 0] | t[:, 1] << 2 | t[:, 2] << 4 | t[:, 3] << 6).astype(np.uint8).tofile(DIR / "weights.bin")
    (DIR / "meta.json").write_text(json.dumps(dict(weights=count, models=metas)))

def load(name, device=train.DEV):
    """-> (float weights, config), the same form training checkpoints are loaded into."""
    meta = json.loads((DIR / "meta.json").read_text())
    packed = np.fromfile(DIR / "weights.bin", np.uint8)
    t = ((packed[:, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3).ravel()
    pos = 0
    for m in meta["models"]:
        w = {}
        for n, *shape in m["shapes"]:
            size = int(np.prod(shape))
            if m["name"] == name:
                a = t[pos:pos + size].astype(np.float32) - 1
                w[n] = torch.from_numpy(a.reshape(shape)).to(device)
            pos += size
        if m["name"] == name:
            return w, {**model.DEFAULTS, **m["cfg"], "device": device}
    raise KeyError(name)

if __name__ == "__main__":
    from .verify import NAMES
    export(NAMES)
