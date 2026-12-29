// The architecture drawn as a flow chart. A pass lights up block by block; every block shows its exact numbers.
const Diagram = (() => {
  const $ = id => document.getElementById(id);
  const SVG = "http://www.w3.org/2000/svg";
  const TOK = t => (t === 10 ? "+" : t === 11 ? "×" : String(t));
  const sign = v => (v > 0 ? "+" + v : v < 0 ? "−" + -v : "0");
  const tally = v => { let p = 0, m = 0; for (const x of v) if (x > 0) p++; else if (x < 0) m++; return `${p} at +1 · ${v.length - p - m} at 0 · ${m} at −1`; };

  // id, column centre, row, width, title, shape
  const NODES = [
    ["tokens", 180, 0, 300, "Tokens read so far", ""],
    ["emb", 100, 1, 140, "Token embedding", "12 × 1024"],
    ["pos", 260, 1, 140, "Position embedding", "16 × 1024"],
    ["x", 180, 2, 220, "Add, then threshold → x", "1024"],
    ["q", 70, 3, 100, "× W query", "1024 → 512"],
    ["k", 180, 3, 100, "× W key", "1024 → 512"],
    ["v", 290, 3, 100, "× W value", "1024 → 512"],
    ["att", 125, 4, 210, "q · k, then 0/1 mask", "4 heads"],
    ["sum", 180, 5, 220, "Add the unmasked values", "4 × 128"],
    ["a", 180, 6, 220, "× W out → a", "512 → 1024"],
    ["y", 180, 7, 220, "x + a, then threshold → y", "1024"],
    ["up", 105, 8, 140, "× W up", "1024 → 2048"],
    ["gate", 255, 8, 140, "× W gate", "1024 → 2048"],
    ["u", 180, 9, 220, "up × gate", "2048"],
    ["down", 180, 10, 220, "× W down", "2048 → 1024"],
    ["z", 180, 11, 220, "y + down, then threshold → z", "1024"],
    ["logits", 180, 12, 220, "× W output → 12 scores", "1024 → 12"],
    ["vote", 180, 13, 300, "Vote of the ballots", "8 ballots"],
  ];
  const EDGES = [["tokens","emb"],["tokens","pos"],["emb","x"],["pos","x"],["x","q"],["x","k"],["x","v"],["q","att"],["k","att"],
    ["att","sum"],["v","sum"],["sum","a"],["a","y"],["x","y","left"],["y","up"],["y","gate"],["up","u"],["gate","u"],
    ["u","down"],["down","z"],["y","z","right"],["z","logits"],["logits","vote"]];
  // the order in which blocks light up
  const STEPS = [["tokens"],["emb","pos"],["x"],["q","k","v"],["att"],["sum"],["a"],["y"],["up","gate"],["u"],["down"],["z"],["logits"],["vote"]];

  const top_ = row => 8 + row * 62, HEIGHT = 44;
  let models, result, prompts, pass, step = 0, digit = 0, ballot = 0, timer = null, picked = null;
  const cache = new Map();

  const el = (tag, attrs = {}, text) => {
    const e = tag.startsWith("svg:") ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  };

  function draw() {
    const svg = $("chart"), byId = Object.fromEntries(NODES.map(n => [n[0], n]));
    svg.setAttribute("viewBox", `0 0 360 ${top_(13) + HEIGHT + 8}`);
    for (const [from, to, side] of EDGES) {
      const [, x1, r1, w1] = byId[from], [, x2, r2, w2] = byId[to];
      let d;
      if (side) {                                   // skip connection round the outside
        const s = side === "left" ? -1 : 1, edge = 180 + s * 172;
        d = `M${x1 + s * w1 / 2} ${top_(r1) + 22} H${edge} V${top_(r2) + 22} H${x2 + s * w2 / 2}`;
      } else {
        const y1 = top_(r1) + HEIGHT, y2 = top_(r2), lo = Math.max(x2 - w2 / 2 + 16, Math.min(x1, x2 + w2 / 2 - 16));
        const m = y2 - 9;
        d = `M${x1} ${y1} V${m} H${lo} V${y2}`;
      }
      svg.appendChild(el("svg:path", { d, class: "edge", "data-to": to, "data-from": from }));
    }
    for (const [id, x, r, w, title, shape] of NODES) {
      const g = el("svg:g", { class: "node", "data-id": id, tabindex: 0, role: "button", "aria-label": title });
      g.appendChild(el("svg:rect", { x: x - w / 2, y: top_(r), width: w, height: HEIGHT, rx: 5 }));
      g.appendChild(el("svg:text", { x, y: top_(r) + 18, class: "t" }, title));
      g.appendChild(el("svg:text", { x, y: top_(r) + 34, class: "s", "data-sub": id }, shape));
      const go = () => {
        stop(); step = STEPS.findIndex(s => s.includes(id)); render(id);
        if (matchMedia("(max-width:52rem)").matches) $("detail").scrollIntoView({ block: "start" });
      };
      g.addEventListener("click", go);
      g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
      svg.appendChild(g);
    }
  }

  function trace() {
    const key = ballot + ":" + digit;
    if (!cache.has(key)) {
      const seq = prompts[ballot % 2].concat(result.digits.slice(0, digit));
      cache.set(key, Explain.explain(models[ballot >> 1], seq));
    }
    return cache.get(key);
  }

  // ---- exact numbers -------------------------------------------------------

  const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  // one square per value; point at one for its number, press it to see how it was made
  function grid(values, opts = {}) {
    const n = values.length, cols = n <= 128 ? 32 : 64, cell = cols === 32 ? 12 : 8, rows = Math.ceil(n / cols);
    const c = el("canvas", { width: cols * cell, height: rows * cell, class: "grid", role: "img", "aria-label": opts.label || "values" });
    const g = c.getContext("2d");
    let max = 1;
    for (const v of values) max = Math.max(max, Math.abs(v));
    const colors = { plus: css("--accent"), minus: css("--minus"), zero: css("--zero") };
    for (let i = 0; i < n; i++) {
      const v = values[i], x = (i % cols) * cell, y = Math.floor(i / cols) * cell;
      g.globalAlpha = 1; g.fillStyle = colors.zero; g.fillRect(x, y, cell - 1, cell - 1);
      if (v) { g.globalAlpha = opts.shade ? 0.15 + 0.85 * Math.abs(v) / max : 1; g.fillStyle = v > 0 ? colors.plus : colors.minus; g.fillRect(x, y, cell - 1, cell - 1); }
    }
    const index = e => {
      const r = c.getBoundingClientRect();
      const i = Math.floor((e.clientY - r.top) / r.height * rows) * cols + Math.floor((e.clientX - r.left) / r.width * cols);
      return i >= 0 && i < n ? i : -1;
    };
    c.addEventListener("pointermove", e => { const i = index(e); if (i >= 0) $("hover").textContent = (opts.name || "value") + "[" + i + "] = " + sign(values[i]) + (opts.raw ? `   (sum ${sign(opts.raw[i])})` : ""); });
    c.addEventListener("pointerleave", () => { $("hover").textContent = ""; });
    if (opts.pick) c.addEventListener("click", e => { const i = index(e); if (i >= 0) opts.pick(i); });
    return c;
  }

  function numbers(values, label) {
    const d = el("details"), s = el("summary", {}, label || `All ${values.length} numbers`);
    d.appendChild(s);
    d.addEventListener("toggle", () => {
      if (!d.open || d.children.length > 1) return;
      const per = 16, lines = [];
      for (let i = 0; i < values.length; i += per)
        lines.push(String(i).padStart(4) + " | " + Array.from(values.slice(i, i + per), v => sign(v).padStart(4)).join(""));
      d.appendChild(el("pre", {}, lines.join("\n")));
    });
    return d;
  }

  // a thresholded vector: the result, the sums it came from, and the inputs behind any one of them
  function vector(box, name, s, made) {
    box.appendChild(el("h4", {}, name));
    box.appendChild(el("p", { class: "note" }, `Threshold t = ${+s.t.toFixed(4)}: above t gives +1, below −t gives −1, else 0. Result: ${tally(s.out)}.`));
    const why = el("div", { class: "why" });
    const pick = made && (i => explainOne(why, name, s, made, i));
    box.appendChild(el("p", { class: "cap" }, "After threshold" + (made ? " (press a square to see its sum)" : "")));
    box.appendChild(grid(s.out, { name, raw: s.raw, pick, label: name + " after threshold" }));
    box.appendChild(why);
    box.appendChild(el("p", { class: "cap" }, "Sums before threshold (darker is larger)"));
    box.appendChild(grid(s.raw, { name: name + " sum", shade: true, pick, label: name + " sums" }));
    box.appendChild(numbers(s.out, `All ${s.out.length} results`));
    box.appendChild(numbers(s.raw, `All ${s.raw.length} sums`));
  }

  function explainOne(why, name, s, made, i) {
    why.textContent = "";
    const verdict = s.out[i] > 0 ? `above t, so +1` : s.out[i] < 0 ? `below −t, so −1` : `within ±t, so 0`;
    if (made.matrix) {
      const { input, matrix, from } = made, col = Int8Array.from({ length: matrix.rows }, (_, r) => matrix.a[r * matrix.cols + i]);
      const terms = Int8Array.from(col, (w, r) => w * input[r]);
      let p = 0, m = 0;
      for (const v of terms) if (v > 0) p++; else if (v < 0) m++;
      why.appendChild(el("p", {}, `${name}[${i}]: each of the ${input.length} values of ${from} is multiplied by one weight. ${p} products are +1, ${m} are −1, the rest 0. Sum ${p} − ${m} = ${sign(s.raw[i])}, ${verdict}.`));
      why.appendChild(el("p", { class: "cap" }, `The ${col.length} weights used (column ${i})`));
      why.appendChild(grid(col, { name: "weight" }));
      why.appendChild(el("p", { class: "cap" }, "Input × weight"));
      why.appendChild(grid(terms, { name: "product" }));
    } else {
      why.appendChild(el("p", {}, `${name}[${i}]: ${made.parts.map(([n, v]) => `${n}[${i}] = ${sign(v[i])}`).join(",  ")}.  Sum ${sign(s.raw[i])}, ${verdict}.`));
    }
  }

  // choose which token position to look at
  function positions(box, render_) {
    const bar = el("div", { class: "chips" }), body = el("div");
    const show = j => {
      [...bar.children].forEach((b, n) => b.setAttribute("aria-pressed", n === j));
      body.textContent = ""; render_(body, j);
    };
    pass.seq.forEach((tok, j) => { const b = el("button", { type: "button" }, `${j}: ${TOK(tok)}`); b.addEventListener("click", () => show(j)); bar.appendChild(b); });
    box.appendChild(el("p", { class: "cap" }, "Position"));
    box.appendChild(bar); box.appendChild(body);
    show(pass.t);
  }

  function detail(id) {
    const box = $("detail"), m = models[ballot >> 1], w = m.w, t = pass.t;
    box.textContent = "";
    const title = NODES.find(n => n[0] === id)[4];
    box.appendChild(el("h3", {}, title));
    const say = text => box.appendChild(el("p", {}, text));
    if (id === "tokens") {
      say(`The model sees ${t + 1} tokens, one at a time: the sum, then the answer digits written so far, lowest first. It now predicts token ${t + 1}, answer digit ${digit} (the ${10 ** digit}s place).`);
      const row = el("div", { class: "tokens" });
      for (let j = 0; j < 16; j++) row.appendChild(el("span", { class: j > t ? "empty" : j > 8 ? "answerTok" : "" }, j <= t ? TOK(pass.seq[j]) : "·"));
      box.appendChild(row);
    } else if (id === "emb" || id === "pos") {
      say(id === "emb" ? "Each of the 12 possible tokens has its own row of 1024 weights. Reading a token means picking its row." : "Each of the 16 positions has its own row of 1024 weights.");
      positions(box, (body, j) => {
        const v = id === "emb" ? pass.at[j].e : pass.at[j].p;
        body.appendChild(el("p", { class: "note" }, `${id === "emb" ? `Row for token “${TOK(pass.seq[j])}”` : `Row for position ${j}`}: ${tally(v)}.`));
        body.appendChild(grid(v, { name: id })); body.appendChild(numbers(v));
      });
    } else if (id === "x") {
      say("Token row plus position row gives whole numbers from −2 to +2, which are thresholded back to −1, 0, +1.");
      positions(box, (body, j) => vector(body, "x", pass.at[j].x, { parts: [["embedding", pass.at[j].e], ["position", pass.at[j].p]] }));
    } else if (id === "q") {
      say(`Only the newest position (${t}) asks a question. Its 512 values are split into 4 heads of 128.`);
      vector(box, "q", pass.q, { input: pass.at[t].x.out, matrix: w["0.q"], from: "x" });
    } else if (id === "k" || id === "v") {
      say(id === "k" ? "Every position has a key, which the query is compared with. 4 heads of 128." : "Every position has a value, which is what gets passed on if that position is let through. 4 heads of 128.");
      positions(box, (body, j) => vector(body, id, pass.at[j][id], { input: pass.at[j].x.out, matrix: w["0." + id], from: "x" }));
    } else if (id === "att") {
      say("For each head, the query is multiplied with every position’s key and summed. A score above the head’s threshold θ (1.1 × mean size of the scores) lets that position through (1); everything else is blocked (0). No softmax, no fractions.");
      const table = el("table"), head = el("tr");
      head.appendChild(el("th", {}, "Position"));
      pass.heads.forEach((h, n) => head.appendChild(el("th", {}, `Head ${n + 1}  θ=${+h.theta.toFixed(3)}`)));
      table.appendChild(head);
      pass.seq.forEach((tok, j) => {
        const tr = el("tr"); tr.appendChild(el("th", {}, `${j}: ${TOK(tok)}`));
        pass.heads.forEach(h => tr.appendChild(el("td", { class: h.mask[j] ? "open" : "" }, `${sign(h.scores[j])} → ${h.mask[j]}`)));
        table.appendChild(tr);
      });
      const wrap = el("div", { class: "scroll" }); wrap.appendChild(table); box.appendChild(wrap);
    } else if (id === "sum") {
      say("Each head adds up the values of the positions it let through, then thresholds the total. The four results are joined into 512 numbers.");
      pass.heads.forEach((h, n) => {
        const open = h.mask.map((v, j) => (v ? `${j} (“${TOK(pass.seq[j])}”)` : null)).filter(Boolean);
        const parts = h.mask.map((v, j) => (v ? [`v${j}`, pass.at[j].v.out.subarray(n * 128, (n + 1) * 128)] : null)).filter(Boolean);
        box.appendChild(el("p", { class: "note" }, `Head ${n + 1} let through ${open.length ? "positions " + open.join(", ") : "nothing"}.`));
        vector(box, `head ${n + 1}`, h.sum, { parts });
      });
    } else if (id === "a") vector(box, "a", pass.a, { input: pass.o, matrix: w["0.o"], from: "the joined heads" });
    else if (id === "y") { say("The first shortcut: what went into attention is added to what came out."); vector(box, "y", pass.y, { parts: [["x", pass.at[t].x.out], ["a", pass.a.out]] }); }
    else if (id === "up" || id === "gate") vector(box, id, pass[id], { input: pass.y.out, matrix: w["0." + id], from: "y" });
    else if (id === "u") {
      say(`The two halves are multiplied value by value. A gate of 0 switches a value off, −1 flips it. Result: ${tally(pass.u)}.`);
      for (const [n, v] of [["up", pass.up.out], ["gate", pass.gate.out], ["u = up × gate", pass.u]]) {
        box.appendChild(el("p", { class: "cap" }, n)); box.appendChild(grid(v, { name: n })); box.appendChild(numbers(v, `All 2048 values of ${n}`));
      }
    } else if (id === "down") vector(box, "down", pass.down, { input: pass.u, matrix: w["0.down"], from: "u" });
    else if (id === "z") { say("The second shortcut."); vector(box, "z", pass.z, { parts: [["y", pass.y.out], ["down", pass.down.out]] }); }
    else if (id === "logits") {
      say(`z is multiplied with one column of weights for each of the 12 tokens. The largest sum wins: “${TOK(pass.next)}”.`);
      const max = Math.max(1, ...pass.logits.map(Math.abs));
      pass.logits.forEach((s, d) => {
        const r = el("div", { class: "bar" + (d === pass.next ? " win" : "") });
        r.appendChild(el("span", {}, TOK(d)));
        const track = el("i"); track.appendChild(el("b", { style: `width:${Math.abs(s) / max * 100}%`, class: s < 0 ? "neg" : "" })); r.appendChild(track);
        r.appendChild(el("span", {}, sign(s)));
        box.appendChild(r);
      });
    } else if (id === "vote") {
      const asked = result.agreement[digit].asked;
      say(`Each of the 4 models reads a + b and b + a. The digit with the most ballots is written; on a tie, model 1’s first ballot decides. Once 5 agree the rest cannot change it: ${asked} of 8 were needed here.`);
      const list = el("ol", { class: "ballots" }), count = {};
      for (let n = 0; n < asked; n++) {
        const key = n + ":" + digit;
        if (!cache.has(key)) cache.set(key, Explain.explain(models[n >> 1], prompts[n % 2].concat(result.digits.slice(0, digit))));
        const d = cache.get(key).next; count[d] = (count[d] || 0) + 1;
        list.appendChild(el("li", {}, `Model ${(n >> 1) + 1}, ${n % 2 ? "b + a" : "a + b"}: ${TOK(d)}`));
      }
      box.appendChild(list);
      say(Object.entries(count).map(([d, c]) => `${c} ballot${c > 1 ? "s" : ""} for ${TOK(+d)}`).join(", ") + `. Written: ${result.digits[digit]}.`);
    }
  }

  // ---- playback ------------------------------------------------------------

  function render(focus) {
    pass = trace();
    const active = STEPS[step], done = new Set(STEPS.slice(0, step).flat());
    const id = focus || (active.includes(picked) ? picked : active[0]);
    picked = id;
    document.querySelectorAll("#chart .node").forEach(g => {
      const n = g.dataset.id;
      g.classList.toggle("on", active.includes(n)); g.classList.toggle("done", done.has(n)); g.classList.toggle("sel", n === id);
    });
    document.querySelectorAll("#chart .edge").forEach(p => {
      p.classList.toggle("on", active.includes(p.dataset.to)); p.classList.toggle("done", done.has(p.dataset.to));
    });
    const open = i => pass.heads[i].mask.reduce((a, b) => a + b, 0);
    const nz = v => `${v.reduce((n, x) => n + (x !== 0), 0)} of ${v.length} non-zero`;
    const short = v => `${v.reduce((n, x) => n + (x !== 0), 0)}/${v.length} ≠ 0`;
    const subs = {
      tokens: pass.seq.map(TOK).join(" "), x: nz(pass.at[pass.t].x.out), q: short(pass.q.out), k: short(pass.at[pass.t].k.out), v: short(pass.at[pass.t].v.out),
      att: `open: ${[0, 1, 2, 3].map(open).join(" · ")} of ${pass.t + 1}`, sum: nz(pass.o), a: nz(pass.a.out), y: nz(pass.y.out),
      up: nz(pass.up.out), gate: nz(pass.gate.out), u: nz(pass.u), down: nz(pass.down.out), z: nz(pass.z.out),
      logits: `“${TOK(pass.next)}” wins with ${sign(pass.logits[pass.next])}`, vote: `writes ${result.digits[digit]} (${result.agreement[digit].votes}/${result.agreement[digit].asked})`,
    };
    for (const [n, , , , , shape] of NODES) {
      const sub = document.querySelector(`#chart [data-sub="${n}"]`);
      sub.textContent = done.has(n) || active.includes(n) ? subs[n] || shape : shape;
    }
    $("where").textContent = `Digit ${digit + 1} of 8 · model ${(ballot >> 1) + 1}, ${ballot % 2 ? "b + a" : "a + b"} · step ${step + 1} of ${STEPS.length}`;
    [...$("digits").children].forEach((b, n) => b.setAttribute("aria-pressed", n === digit));
    [...$("voters").children].forEach((b, n) => {
      b.setAttribute("aria-pressed", n === ballot);
      b.classList.toggle("unused", n >= result.agreement[digit].asked);
      b.title = n >= result.agreement[digit].asked ? "Not needed for this digit; shown for interest" : "";
    });
    detail(id);
  }

  function stop() { clearInterval(timer); timer = null; $("play").textContent = "Play"; }
  function move(by) {
    let s = step + by;
    if (s >= STEPS.length) { if (digit === 7) { stop(); return; } digit++; s = 0; }
    if (s < 0) { if (digit === 0) return; digit--; s = STEPS.length - 1; }
    step = s; picked = null; render();
  }
  function play() {
    if (timer) return stop();
    if (step === STEPS.length - 1 && digit === 7) { step = 0; digit = 0; render(); }
    $("play").textContent = "Pause";
    timer = setInterval(() => move(1), +$("speed").value);
  }

  function setup() {
    draw();
    for (let i = 0; i < 8; i++) {
      const b = el("button", { type: "button" }, String(i + 1));
      b.addEventListener("click", () => { stop(); digit = i; render(picked); });
      $("digits").appendChild(b);
      const v = el("button", { type: "button" }, `M${(i >> 1) + 1} ${i % 2 ? "b+a" : "a+b"}`);
      v.addEventListener("click", () => { stop(); ballot = i; render(picked); });
      $("voters").appendChild(v);
    }
    $("play").addEventListener("click", play);
    $("back").addEventListener("click", () => { stop(); move(-1); });
    $("fwd").addEventListener("click", () => { stop(); move(1); });
    $("speed").addEventListener("change", () => { if (timer) { stop(); play(); } });
  }

  let ready = false;
  function show(m, a, b, res, autoplay) {
    if (!ready) { setup(); ready = true; }
    stop(); models = m; result = res; cache.clear(); digit = 0; step = 0; ballot = 0; picked = null;
    prompts = [Engine.prompt(a, b), Engine.prompt(b, a)];
    $("inside").hidden = false;
    render();
    if (autoplay && !matchMedia("(prefers-reduced-motion: reduce)").matches) play();
  }
  return { show };
})();
