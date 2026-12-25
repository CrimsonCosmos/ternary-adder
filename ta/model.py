"""Ternary-everywhere transformer. Weights are a plain dict; no nn.Module, no hidden state."""
import math, torch

TRACE = None  # set to a list to record every value passed between operations

def rec(kind, x):
    if TRACE is not None:
        TRACE.append((kind, x.detach()))
    return x

class Tern(torch.autograd.Function):
    """sign(x) where |x|>t else 0; gradient passes straight through where |x|<=2t."""
    @staticmethod
    def forward(ctx, x, k, window):
        ax = x.abs()
        t = k * ax.mean(-1, keepdim=True)
        ctx.save_for_backward(ax <= window * t)
        return x.sign() * (ax > t)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.saved_tensors[0], None, None

TERN_K = 0.75

def tern(x, window=2.0):
    """Threshold norm + activation, per token."""
    return rec("tern", Tern.apply(x, TERN_K, window))

def mm(x, w):
    rec("tern", x); rec("tern", w)
    return x @ w  # integer-valued accumulation, thresholded or used as logits right after

DEFAULTS = dict(d=256, layers=1, heads=4, dh=64, dff=512, pos_qk=0, gate=True,
                att_k=1.1, tern_k=0.75, res_window=2.0, parallel=False, deep_out=False, pos_every=False, zero_later=False, att_pos_only=False, temp_div=1.5, arch="attn", posemb=False, nvocab=12, seqlen=16)

def shapes(c):
    nemb = c["nvocab"] * (c["seqlen"] if c["posemb"] else 1)
    if c["arch"] == "flat":
        d, H, L = c["d"], c["dff"], c["seqlen"]
        s = {"emb": (nemb, d), "pos": (L, d), "out": (H, c["nvocab"])}
        for i in range(c["layers"]):
            n = (L + 1) * d + (H if i else 0)
            if i:
                s[f"{i}.down"] = (H, H)
            s |= {f"{i}.up": (n, H), f"{i}.gate": (n, H)}
        return s
    d, H, h, p = c["d"], c["heads"], c["dh"], c["pos_qk"]
    s = {"emb": (nemb, d), "pos": (c["seqlen"], d), "out": (d, c["nvocab"])}
    for i in range(c["layers"]):
        s |= {f"{i}.q": (d, H * h), f"{i}.k": (d, H * h), f"{i}.v": (d, H * h), f"{i}.o": (H * h, d),
              f"{i}.up": (d, c["dff"]), f"{i}.down": (c["dff"], d)}
        if c["gate"]:
            s[f"{i}.gate"] = (d, c["dff"])
        if p:
            s |= {f"{i}.pq": (c["seqlen"], H * p), f"{i}.pk": (c["seqlen"], H * p)}
    return s

def init(c, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    w = {n: (torch.randint(0, 3, s, generator=g) - 1).to(torch.int8).to(device) for n, s in shapes(c).items()}
    if c["zero_later"]:  # later layers start as identity: their outputs into the stream are all zero
        for i in range(1, c["layers"]):
            w[f"{i}.o"].zero_(); w[f"{i}.down"].zero_()
    return w

def embed(w, c, tok):
    """Ternary input vector per token. posemb: one learned row per (position, token), so nothing is lost
    by summing token and position codes and re-thresholding."""
    L = tok.shape[1]
    if c["posemb"]:
        return tern(w["emb"][tok + torch.arange(L, device=tok.device) * c["nvocab"]])
    return tern(w["emb"][tok] + w["pos"][:L])

def forward_flat(w, c, tok):
    """No attention: position t sees tokens 0..t side by side (later slots are 0) plus its own position code.
    Layers never add: each one reads the input again next to the previous layer's features."""
    B, L = tok.shape
    rec("tern", w["emb"]); rec("tern", w["pos"])
    x = embed(w, c, tok)
    d = x.shape[-1]
    seen = rec("mask", torch.ones(c["seqlen"], c["seqlen"], device=tok.device).tril()[:L].repeat_interleave(d, 1))
    x = torch.cat([x, x.new_zeros(B, c["seqlen"] - L, d)], 1).flatten(1)
    first = min(8, L - 1)  # only positions from the last problem token on predict answer digits
    own = tern(w["pos"][first:L]).expand(B, -1, -1)
    h = z = rec("tern", torch.cat([x[:, None, :] * seen[first:], own], -1))
    for i in range(c["layers"]):
        if i:
            z = rec("tern", torch.cat([h, tern(mm(u, w[f"{i}.down"]))], -1))
        u = rec("tern", tern(mm(z, w[f"{i}.up"])) * tern(mm(z, w[f"{i}.gate"])))
    logits = mm(u, w["out"]) / (math.sqrt(c["dff"]) / c["temp_div"])
    return torch.cat([logits.new_zeros(B, first, logits.shape[-1]), logits], 1)

def forward(w, c, tok):
    """tok (B,L) token ids -> (B,L,nvocab) logits."""
    global TERN_K
    TERN_K = c["tern_k"]
    if c["arch"] == "flat":
        return forward_flat(w, c, tok)
    B, L = tok.shape
    H, h, p = c["heads"], c["dh"], c["pos_qk"]
    rec("tern", w["emb"]); rec("tern", w["pos"])
    x = embed(w, c, tok)
    causal = torch.ones(L, L, dtype=torch.bool, device=tok.device).tril()
    n_allowed = causal.sum(-1).view(1, 1, L, 1)
    rw, taps = c["res_window"], []
    for i in range(c["layers"]):
        if i and c["pos_every"]:
            x = tern(x + w["pos"][:L])
        split = lambda t: t.view(B, L, H, -1).transpose(1, 2)
        q, k = split(tern(mm(x, w[f"{i}.q"]))), split(tern(mm(x, w[f"{i}.k"])))
        v = split(tern(mm(x, w[f"{i}.v"])))
        if c["att_pos_only"]:  # scores depend on positions only: content-free learned ternary queries/keys
            q, k = q[..., :0], k[..., :0]
        if p:  # 2-bit position code: learned ternary key/query channels per position
            pq, pk = w[f"{i}.pq"][:L], w[f"{i}.pk"][:L]
            rec("tern", pq); rec("tern", pk)
            q = torch.cat([q, pq.view(1, L, H, p).transpose(1, 2).expand(B, -1, -1, -1)], -1)
            k = torch.cat([k, pk.view(1, L, H, p).transpose(1, 2).expand(B, -1, -1, -1)], -1)
        s = q @ k.transpose(-1, -2)
        with torch.no_grad():
            wth = (s.abs() * causal).sum(-1, keepdim=True) / n_allowed
            theta = c["att_k"] * wth
        hard = ((s > theta) & causal).to(x.dtype)
        soft = ((s - theta) / (2 * wth + 1) + 0.5).clamp(0, 1) * causal
        m = rec("mask", soft + (hard - soft).detach())
        o = tern(m @ v).transpose(1, 2).reshape(B, L, H * h)
        a = tern(mm(o, w[f"{i}.o"]))
        if not c["parallel"]:
            x = tern(x + a, rw)
        u = tern(mm(x, w[f"{i}.up"]))
        if c["gate"]:
            u = rec("tern", u * tern(mm(x, w[f"{i}.gate"])))
        f = tern(mm(u, w[f"{i}.down"]))
        x = tern(x + a + f, rw) if c["parallel"] else tern(x + f, rw)
        taps.append(x)
    logits = sum(mm(t, w["out"]) for t in taps) / len(taps) if c["deep_out"] else mm(x, w["out"])
    return logits / (math.sqrt(c["d"]) / c["temp_div"])
