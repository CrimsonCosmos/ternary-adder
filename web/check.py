"""Does the page's JavaScript give the same digits as the training code?  python -m web.check [cases]
Prints counts only."""
import json, subprocess, sys, tempfile, numpy as np
from ta import train, verify

ROOT = train.ROOT

def main(n):
    rng = np.random.default_rng(11)
    edge = [(0, 0), (9999, 9999), (9999, 1), (1, 9999), (5000, 5000), (999, 1), (0, 9999), (4827, 5396)]
    cases = edge + rng.integers(0, 10000, (n - len(edge), 2)).tolist()
    a, b = np.array(cases).T
    models = [verify.load(name) for name in verify.NAMES]
    ref = [verify.predict(m, *args) for m in models for args in ((a, b), (b, a))]
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump([[int(x), int(y)] for x, y in cases], f); f.flush()
        out = subprocess.run(["node", str(ROOT / "web" / "check.js"), str(ROOT / "dist/ternary-adder/index.html"), f.name],
                             capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    diff = sum(int((np.array([c["voters"][v] for c in js]) != ref[v]).sum()) for v in range(8))
    wrong = sum(c["value"] != x + y for c, (x, y) in zip(js, cases))
    print(f"{n} sums, {8 * 8 * n} voter digits: {diff} differ from the training code; calculator wrong on {wrong}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300)
