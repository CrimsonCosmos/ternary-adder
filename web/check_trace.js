// node web/check_trace.js page.html cases.json -> the numbers the diagram shows, for each [model, tokens] case
const fs = require("fs");
const Engine = require("./engine.js"), Explain = require("./explain.js");
const html = fs.readFileSync(process.argv[2], "utf8");
const part = id => html.split(`id="${id}">`)[1].split("</script>")[0];
const meta = JSON.parse(part("meta"));
const all = Engine.unpack(part("weights").trim(), meta.models.flatMap((m, i) => m.shapes.map(([n, r, c]) => [i + ":" + n, r, c])));
const models = meta.models.map((m, i) => ({ cfg: m.cfg, w: Object.fromEntries(m.shapes.map(([n]) => [n, all[i + ":" + n]])) }));
const A = v => Array.from(v), S = s => ({ raw: A(s.raw), out: A(s.out) });

process.stdout.write(JSON.stringify(JSON.parse(fs.readFileSync(process.argv[3], "utf8")).map(([m, seq]) => {
  const p = Explain.explain(models[m], seq), r = Engine.reader(models[m]);
  seq.forEach(t => r.push(t));
  return {
    x: S(p.at[p.t].x), k: p.at.map(a => S(a.k)), v: p.at.map(a => S(a.v)), q: S(p.q),
    scores: p.heads.map(h => A(h.scores)), mask: p.heads.map(h => h.mask), sum: p.heads.map(h => S(h.sum)),
    a: S(p.a), y: S(p.y), up: S(p.up), gate: S(p.gate), u: A(p.u), down: S(p.down), z: S(p.z), logits: A(p.logits),
    engine: A(r.next()),
  };
})));
