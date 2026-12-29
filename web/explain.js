// One forward pass of one voter, keeping every number. Same arithmetic as Engine.reader, written out stage by stage.
const Explain = ((E) => {
  const row = (m, i) => m.a.subarray(i * m.cols, (i + 1) * m.cols);

  // sum -> threshold -> -1/0/+1, keeping all three
  function step(raw, k) {
    let s = 0;
    for (let i = 0; i < raw.length; i++) s += Math.abs(raw[i]);
    const t = Math.fround(Math.fround(k) * Math.fround(s / raw.length));
    return { raw, t, out: E.tern(raw, k) };
  }

  function explain(model, seq) {          // seq: the tokens read so far; the pass predicts the next one
    const { w, cfg } = model, H = cfg.heads, h = cfg.dh, K = cfg.tern_k, t = seq.length - 1;
    const sum = (a, b) => Int32Array.from(a, (v, i) => v + b[i]);
    const at = seq.map((tok, j) => {
      const e = row(w.emb, tok), p = row(w.pos, j), x = step(sum(e, p), K);
      return { e, p, x, k: step(E.mm(x.out, w["0.k"]), K), v: step(E.mm(x.out, w["0.v"]), K) };
    });
    const x = at[t].x.out, q = step(E.mm(x, w["0.q"]), K);
    const heads = [];
    const o = new Int8Array(H * h);
    for (let n = 0; n < H; n++) {
      const lo = n * h, scores = new Int32Array(t + 1);
      let total = 0;
      for (let j = 0; j <= t; j++) {
        for (let c = lo; c < lo + h; c++) scores[j] += q.out[c] * at[j].k.out[c];
        total += Math.abs(scores[j]);
      }
      const theta = Math.fround(Math.fround(cfg.att_k) * Math.fround(total / (t + 1)));
      const mask = Array.from(scores, s => (s > theta ? 1 : 0));
      const acc = new Int32Array(h);
      for (let j = 0; j <= t; j++) if (mask[j]) for (let c = 0; c < h; c++) acc[c] += at[j].v.out[lo + c];
      const out = step(acc, K);
      o.set(out.out, lo);
      heads.push({ scores, theta, mask, sum: out });
    }
    const a = step(E.mm(o, w["0.o"]), K);
    const y = step(sum(x, a.out), K);
    const up = step(E.mm(y.out, w["0.up"]), K), gate = step(E.mm(y.out, w["0.gate"]), K);
    const u = Int8Array.from(up.out, (v, i) => v * gate.out[i]);
    const down = step(E.mm(u, w["0.down"]), K);
    const z = step(sum(y.out, down.out), K);
    const logits = E.mm(z.out, w.out);
    return { seq, t, at, q, heads, o, a, y, up, gate, u, down, z, logits, next: E.argmax(logits) };
  }
  return { explain };
})(typeof Engine !== "undefined" ? Engine : require("./engine.js"));
if (typeof module !== "undefined") module.exports = Explain;
