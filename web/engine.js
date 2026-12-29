// Inference for the four voting ternary models (one attention layer each), in plain JavaScript.
// Every weight and every value passed between steps is -1, 0 or +1 (attention masks 0 or 1).
// Sums before a threshold are exact integers; thresholds are rounded to float32 as in training.
const Engine = (() => {
  const f = Math.fround;

  function unpack(data, shapes) {         // bytes, or the same in base64
    const bytes = typeof data === "string" ? Uint8Array.from(atob(data), c => c.charCodeAt(0)) : data, w = {};           // 2 bits per weight: 0 -> -1, 1 -> 0, 2 -> +1
    let pos = 0;                           // in weights, across all tensors
    for (const [name, rows, cols] of shapes) {
      const a = new Int8Array(rows * cols);
      for (let i = 0; i < a.length; i++, pos++) a[i] = ((bytes[pos >> 2] >> ((pos & 3) * 2)) & 3) - 1;
      w[name] = { a, rows, cols };
    }
    return w;
  }

  function tern(x, k) {                    // sign(x) where |x| > k * mean|x|
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += Math.abs(x[i]);
    const t = f(f(k) * f(sum / x.length)), out = new Int8Array(x.length);
    for (let i = 0; i < x.length; i++) out[i] = x[i] > t ? 1 : x[i] < -t ? -1 : 0;
    return out;
  }

  function mm(x, m) {                      // row vector x times matrix m
    const out = new Int32Array(m.cols), a = m.a, n = m.cols;
    for (let i = 0; i < m.rows; i++) {
      const s = x[i];
      if (!s) continue;
      const off = i * n;
      if (s > 0) for (let j = 0; j < n; j++) out[j] += a[off + j];
      else for (let j = 0; j < n; j++) out[j] -= a[off + j];
    }
    return out;
  }

  const add = (x, y) => x.map((v, i) => v + y[i]);
  const row = (m, i) => m.a.subarray(i * m.cols, (i + 1) * m.cols);

  // One model reading a growing token list; keys and values of earlier tokens are kept.
  function reader(model) {
    const { w, cfg } = model, H = cfg.heads, h = cfg.dh, K = cfg.tern_k;
    const x = [], keys = [], vals = [];
    function push(token) {
      const t = x.length, e = row(w.emb, token), p = row(w.pos, t);
      const v = tern(Int32Array.from(e, (u, i) => u + p[i]), K);
      x.push(v);
      keys.push(tern(mm(v, w["0.k"]), K));
      vals.push(tern(mm(v, w["0.v"]), K));
    }
    function next() {                      // logits for the token after the last one
      const t = x.length - 1, q = tern(mm(x[t], w["0.q"]), K), o = new Int8Array(H * h);
      for (let head = 0; head < H; head++) {
        const lo = head * h, s = new Int32Array(t + 1);
        let sum = 0;
        for (let j = 0; j <= t; j++) {
          let d = 0;
          for (let c = lo; c < lo + h; c++) d += q[c] * keys[j][c];
          s[j] = d; sum += Math.abs(d);
        }
        const theta = f(f(cfg.att_k) * f(sum / (t + 1))), acc = new Int32Array(h);
        for (let j = 0; j <= t; j++) if (s[j] > theta) for (let c = 0; c < h; c++) acc[c] += vals[j][lo + c];
        o.set(tern(acc, K), lo);
      }
      const a = tern(mm(o, w["0.o"]), K);
      const y = tern(add(x[t], a), K);
      const up = tern(mm(y, w["0.up"]), K), gate = tern(mm(y, w["0.gate"]), K);
      const u = up.map((v, i) => v * gate[i]);
      const z = tern(add(y, tern(mm(u, w["0.down"]), K)), K);
      return mm(z, w.out);
    }
    return { push, next };
  }

  const argmax = v => { let best = 0; for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i; return best; };
  const PLUS = 10;
  const prompt = (a, b) => [...String(a).padStart(4, "0")].map(Number)
    .concat([PLUS], [...String(b).padStart(4, "0")].map(Number));

  // Digit-wise vote of every model on a+b and on b+a; answer digits are produced lowest first.
  // Voter 0 wins ties. Once 5 of 8 agree the rest cannot change the result, so they are skipped.
  async function add4(models, a, b, onDigit) {
    const voters = [];
    models.forEach(m => [prompt(a, b), prompt(b, a)].forEach(p => voters.push({ model: m, prompt: p })));
    const out = [], agreement = [];
    let passes = 0;
    for (let pos = 0; pos < 8; pos++) {
      const count = new Array(12).fill(0);
      let first = -1, asked = 0;
      for (const v of voters) {
        if (!v.r) { v.r = reader(v.model); v.fed = 0; passes++; }
        const seq = v.prompt.concat(out);
        while (v.fed < seq.length) v.r.push(seq[v.fed++]);
        const d = argmax(v.r.next());
        count[d]++; asked++;
        if (first < 0) first = d;
        if (count[d] >= 5) break;
      }
      let best = 0;
      const score = d => count[d] + (d === first ? 0.5 : 0);
      for (let d = 1; d < 12; d++) if (score(d) > score(best)) best = d;
      out.push(best);
      agreement.push({ votes: count[best], asked });
      if (onDigit) await onDigit(pos, best, agreement[pos]);
    }
    return { digits: out, value: Number([...out].reverse().join("")), agreement, passes };
  }

  return { unpack, tern, mm, reader, argmax, prompt, add4 };
})();
if (typeof module !== "undefined") module.exports = Engine;
