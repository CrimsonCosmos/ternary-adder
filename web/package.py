"""Build the shareable calculator from the four voting models:  python -m web.package
With two arguments, writes the website copy instead.
Writes dist/ternary-adder/ (index.html works offline, plus README.md) and dist/ternary-adder.zip."""
import base64, json, shutil, sys
from pathlib import Path
from ta import train, verify, weights

ROOT = train.ROOT

def build(site=None):
    """site=(folder, url of that folder): write a page that downloads weights.bin instead of holding it."""
    res = json.loads((ROOT / "results" / "verify_all.json").read_text())
    total = res["train"]["problems"] + res["held"]["problems"]
    wrong = res["train"]["wrong"] + res["held"]["wrong"]
    assert total == 100_000_000 and res["names"] == verify.NAMES, "full verification has not finished"
    tested = (f"All {total:,} sums: {wrong:,} wrong. {res['held']['problems']:,} of them were never trained on "
              f"({res['held']['wrong']:,} wrong). Scored with the training code; this page is a JavaScript copy "
              f"that was spot-checked against it.")
    meta = json.loads((weights.DIR / "meta.json").read_text())
    count, packed = meta["weights"], (weights.DIR / "weights.bin").read_bytes()
    assert [m["name"] for m in meta["models"]] == verify.NAMES
    page = (ROOT / "web" / "page.html").read_text()
    for key, val in (("TESTED", tested), ("WEIGHTS", f"{count:,}"), ("MB", f"{len(packed) / 1e6:.1f}"),
                     ("META", json.dumps(meta)), ("ENGINE", (ROOT / "web" / "engine.js").read_text()),
                     ("EXPLAIN", (ROOT / "web" / "explain.js").read_text()), ("DIAGRAM", (ROOT / "web" / "diagram.js").read_text()),
                     ("WEIGHTS_SRC", f' data-src="{site[1]}/weights.bin"' if site else ""),
                     ("WEIGHTS_B64", "" if site else base64.b64encode(packed).decode())):
        assert page.count("{{%s}}" % key) == 1, key
        page = page.replace("{{%s}}" % key, val)
    if site:
        out = Path(site[0])
        out.mkdir(parents=True, exist_ok=True)
        (out / "index.html").write_text(page)
        (out / "weights.bin").write_bytes(packed)
        print(f"built site page in {out}")
        return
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
    # python -m web.package [site_folder site_url]
    build(tuple(sys.argv[1:3]) if sys.argv[1:] else None)
