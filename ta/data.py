"""Generate, verify and serve all 200,000,000 problems.  Run: python -m ta.data"""
import json, shutil, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data"
N, OPS, SHARD = 10000, ("add", "mul"), 100  # 100 values of a per shard -> 1M records
REC = np.dtype([("a", "<u2"), ("b", "<u2"), ("ans", "<u4")])
NG = 4 * 4 * 8  # groups per op: (len a, len b, carries)

def ndigits(x):
    return 1 + (x >= 10).astype(np.uint8) + (x >= 100) + (x >= 1000)

def carries(op, a, b):
    """Columns with nonzero carry-out."""
    da = [(a // 10**i) % 10 for i in range(4)]
    db = [(b // 10**i) % 10 for i in range(4)]
    carry = np.zeros_like(a); n = np.zeros_like(a)
    for k in range(8):
        if op == "add":
            s = carry + (da[k] + db[k] if k < 4 else 0)
        else:
            s = carry + sum(da[i] * db[k - i] for i in range(4) if 0 <= k - i < 4)
        carry = s // 10
        n += carry > 0
    return n

def heldout_matrix(seed):
    """Symmetric 10000x10000 bool: (a,b) and (b,a) always on the same side."""
    u = np.triu(np.random.default_rng(seed).random((N, N), dtype=np.float32) < 0.1)
    u |= np.triu(u, 1).T
    return u

def generate():
    free = shutil.disk_usage(ROOT).free
    need = 2 * N * N * 8 + 2 * N * N * 4 + 2 * N * N
    print(f"disk free {free/1e9:.0f} GB, need {need/1e9:.1f} GB")
    assert free > need + 10e9, "not enough disk"
    b_all = np.arange(N, dtype=np.int32)
    for k, op in enumerate(OPS):
        t = time.time()
        held = heldout_matrix(1234 + k).ravel()
        grp = np.empty(N * N, np.uint8)
        for s in range(N // SHARD):
            a = np.repeat(np.arange(s * SHARD, (s + 1) * SHARD, dtype=np.int32), N)
            b = np.tile(b_all, SHARD)
            rec = np.empty(a.size, REC)
            rec["a"], rec["b"], rec["ans"] = a, b, (a + b if op == "add" else a * b)
            rec.tofile(ROOT / f"{op}_{s:03d}.bin")
            grp[s * SHARD * N:(s + 1) * SHARD * N] = (ndigits(a) - 1) * 32 + (ndigits(b) - 1) * 8 + carries(op, a, b)
        np.save(ROOT / f"{op}_heldout.npy", np.packbits(held))
        for split, mask in (("train", ~held), ("held", held)):
            offs = [0]
            with open(ROOT / f"{op}_{split}.idx", "wb") as f:
                for g in range(NG):
                    ix = np.flatnonzero((grp == g) & mask).astype(np.uint32)
                    ix.tofile(f)
                    offs.append(offs[-1] + ix.size)
            (ROOT / f"{op}_{split}.json").write_text(json.dumps(offs))
        print(f"{op}: {time.time()-t:.0f}s")

def verify():
    total = 0
    for op in OPS:
        held = np.unpackbits(np.load(ROOT / f"{op}_heldout.npy"), count=N * N).astype(bool)
        h2 = held.reshape(N, N)
        assert (h2 == h2.T).all() and abs(held.mean() - 0.1) < 0.001
        for s in range(N // SHARD):
            r = np.fromfile(ROOT / f"{op}_{s:03d}.bin", REC)
            a, b = r["a"].astype(np.int64), r["b"].astype(np.int64)
            assert r.size == SHARD * N and (a * N + b == np.arange(s * SHARD * N, (s + 1) * SHARD * N)).all()
            assert (r["ans"] == (a + b if op == "add" else a * b)).all()
            for i in range(0, r.size, 99991):  # independent path through Python ints and the text format
                x, y = int(a[i]), int(b[i])
                line = f"{x:04d}{'+' if op=='add' else '*'}{y:04d}{int(r['ans'][i]):08d}"
                assert len(line) == 17 and int(line[9:]) == (x + y if op == 'add' else x * y)
            total += r.size
        seen = np.zeros(N * N, np.uint8)
        for split in ("train", "held"):
            ix = np.fromfile(ROOT / f"{op}_{split}.idx", np.uint32)
            assert (held[ix] == (split == "held")).all()
            np.add.at(seen, ix, 1)
        assert (seen == 1).all()
        print(f"{op}: verified, held-out fraction {held.mean():.5f}")
    assert total == 200_000_000
    print(f"verified {total} problems")

class Pool:
    """Index access to one split: sample problems by group."""
    def __init__(self, split):
        self.idx, self.off, self.ans = [], [], []
        for op in OPS:
            self.idx.append(np.memmap(ROOT / f"{op}_{split}.idx", np.uint32, "r"))
            self.off.append(np.asarray(json.loads((ROOT / f"{op}_{split}.json").read_text())))
            self.ans.append([np.memmap(ROOT / f"{op}_{s:03d}.bin", REC, "r") for s in range(N // SHARD)])

    def size(self, gid):  # gid = op*128 + group
        o, g = divmod(gid, NG)
        return int(self.off[o][g + 1] - self.off[o][g])

    def fetch(self, gids, rng):
        """One random problem per entry of gids -> (op, a, b, ans) int64 arrays."""
        o, g = gids // NG, gids % NG
        a = np.empty(len(gids), np.int64); b = a.copy(); ans = a.copy()
        for k in range(2):
            m = np.flatnonzero(o == k)
            if not m.size:
                continue
            lo, hi = self.off[k][g[m]], self.off[k][g[m] + 1]
            ix = np.asarray(self.idx[k][lo + (rng.random(m.size) * (hi - lo)).astype(np.int64)], np.int64)
            x, y = ix // N, ix % N
            a[m], b[m] = x, y
            sh = x // SHARD
            for s in np.unique(sh):
                j = sh == s
                ans[m[j]] = self.ans[k][s]["ans"][(x[j] - s * SHARD) * N + y[j]]
        return o, a, b, ans

def tokens(op, a, b, ans, reverse=False):
    """(n,17) int64: aaaa op bbbb cccccccc."""
    p4 = np.array([1000, 100, 10, 1]); p8 = 10 ** np.arange(7, -1, -1)
    c = ans[:, None] // p8 % 10
    if reverse:
        c = c[:, ::-1]
    return np.concatenate([a[:, None] // p4 % 10, np.broadcast_to(10 + np.asarray(op), a.shape)[:, None], b[:, None] // p4 % 10, c], 1).astype(np.int64)

if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    if "--verify" not in sys.argv:
        generate()
    verify()
