"""Build the shareable calculator from the four voting models:  python -m web.package
Writes dist/ternary-adder/ (index.html works offline, plus README.md) and dist/ternary-adder.zip."""
import base64, json, shutil, numpy as np
from ta import train, verify

ROOT = train.ROOT

def build():
    res = json.loads((ROOT / "results" / "verify_all.json").read_text())
    total = res["train"]["problems"] + res["held"]["problems"]
    wrong = res["train"]["wrong"] + res["held"]["wrong"]
    assert total == 100_000_000 and res["names"] == verify.NAMES, "full verification has not finished"
    tested = (f"All {total:,} sums: {wrong:,} wrong. {res['held']['problems']:,} of them were never trained on "
              f"({res['held']['wrong']:,} wrong). Scored with the training code; this page is a JavaScript copy "
              f"that was spot-checked against it.")
    metas, trits = [], []
    for name in verify.NAMES:
        w, c = verify.load(name)
        shapes = []
        for n, v in w.items():
            a = v.cpu().numpy().astype(np.int8)
            assert np.isin(a, (-1, 0, 1)).all()
            shapes.append([n, *a.shape])
            trits.append((a + 1).astype(np.uint8).ravel())
        metas.append(dict(name=name, shapes=shapes, cfg={k: c[k] for k in ("heads", "dh", "tern_k", "att_k")}))
    t = np.concatenate(trits)
    count = t.size
    t = np.pad(t, (0, -count % 4)).reshape(-1, 4)
    packed = (t[:, 0] | t[:, 1] << 2 | t[:, 2] << 4 | t[:, 3] << 6).astype(np.uint8)
    page = (ROOT / "web" / "page.html").read_text()
    for key, val in (("TESTED", tested), ("WEIGHTS", f"{count:,}"), ("MB", f"{len(packed) / 1e6:.1f}"),
                     ("META", json.dumps(dict(models=metas))), ("ENGINE", (ROOT / "web" / "engine.js").read_text()),
                     ("WEIGHTS_B64", base64.b64encode(packed.tobytes()).decode())):
        assert page.count("{{%s}}" % key) == 1, key
        page = page.replace("{{%s}}" % key, val)
    out = ROOT / "dist" / "ternary-adder"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page)
    (out / "README.md").write_text(f"""# Ternary adding machine
Open `index.html` in a web browser. It works offline: the four models are inside the file.

It adds two whole numbers from 0 to 9999 and does nothing else.
{tested}

Each model is a one-layer transformer of width 1024 whose weights and activations are -1, 0 or +1 (attention masks
0 or 1). Each reads a+b and b+a; the eight ballots are counted digit by digit, and the first model breaks ties.
{count:,} weights, {len(packed) / 1e6:.1f} MB at 2 bits each.
""")
    shutil.make_archive(str(ROOT / "dist" / "ternary-adder"), "zip", ROOT / "dist", "ternary-adder")
    print(f"built {len(page) / 1e6:.1f} MB page, {count:,} weights")

if __name__ == "__main__":
    build()
