// node web/check.js page.html cases.json  -> JSON: per case, each voter's teacher-forced digits and the voted answer
const fs = require("fs");
const Engine = require("./engine.js");
const html = fs.readFileSync(process.argv[2], "utf8");
const part = id => html.split(`id="${id}">`)[1].split("</script>")[0];
const meta = JSON.parse(part("meta"));
const all = Engine.unpack(part("weights").trim(), meta.models.flatMap((m, i) => m.shapes.map(([n, r, c]) => [i + ":" + n, r, c])));
const models = meta.models.map((m, i) => ({ cfg: m.cfg, w: Object.fromEntries(m.shapes.map(([n]) => [n, all[i + ":" + n]])) }));

(async () => {
  const out = [];
  for (const [a, b] of JSON.parse(fs.readFileSync(process.argv[3], "utf8"))) {
    const truth = [...String(a + b).padStart(8, "0")].reverse().map(Number);
    const voters = [];
    for (const m of models) for (const p of [Engine.prompt(a, b), Engine.prompt(b, a)]) {
      const r = Engine.reader(m);
      p.forEach(t => r.push(t));
      voters.push(truth.map(t => { const d = Engine.argmax(r.next()); r.push(t); return d; }));
    }
    out.push({ voters, value: (await Engine.add4(models, a, b)).value });
  }
  process.stdout.write(JSON.stringify(out));
})();
