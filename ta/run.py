"""The unattended cycle: make data if missing, then train/test/adapt every queued config, record, commit.
   nice -n 10 caffeinate -i .venv/bin/python -m ta.run        (safe to restart; resumes)"""
import json, subprocess, sys, time, traceback
from pathlib import Path
import torch
from . import data, train

ROOT = train.ROOT
Q = ROOT / "queue.json"  # list of configs; may be edited while running

def state(cur):
    done = sorted(p.stem for p in (ROOT / "results").glob("*.json"))
    q = [c["name"] for c in json.loads(Q.read_text())]
    (ROOT / "STATE.md").write_text(
        f"# State\nResume: `nice -n 10 caffeinate -i .venv/bin/python -m ta.run`\n\n"
        f"- updated: {time.strftime('%Y-%m-%d %H:%M')}\n- running: {cur}\n- done: {len(done)}\n"
        f"- pending: {', '.join(n for n in q if n not in done) or 'none'}\n")

def row(s):
    f = ROOT / "results" / "table.tsv"
    c = s["cfg"]
    if not f.exists():
        f.write_text("name\tseed\tlevel\ttrain\theld\tloss\tparams\tbytes\texamples\tflips\twall_s\n")
    with open(f, "a") as h:
        h.write("\t".join(map(str, [s["name"], c["seed"], s["level"], round(s["train"], 3), round(s["held"], 3),
                round(s["loss"], 3), s["params"], s["bytes_2bit"], s["examples"], f"{s['flips']:.1e}", s["wall"]])) + "\n")

def commit(msg):
    subprocess.run(["git", "add", "-A"], cwd=ROOT)
    subprocess.run(["git", "commit", "-qm", msg + "\n\nCo-Authored-By: Claude Sonnet 5.6 <noreply@anthropic.com>"], cwd=ROOT)

def main():
    torch.set_num_threads(4)
    if not (data.ROOT / "mul_held.json").exists():
        data.ROOT.mkdir(exist_ok=True); data.generate(); data.verify()
    failed = set()
    while True:
        todo = [c for c in json.loads(Q.read_text())
                if c["name"] not in failed and not (ROOT / "results" / f"{c['name']}.json").exists()]
        if not todo:
            break
        c = todo[0]
        state(c["name"])
        try:
            s = train.run(c)
            row(s); print(train.line(s), flush=True)
            state("between runs"); commit("Result " + train.line(s))
        except Exception:
            failed.add(c["name"])
            (ROOT / "runs" / f"{c['name']}.err").write_text(traceback.format_exc())
            print("FAILED", c["name"], traceback.format_exc().strip().splitlines()[-1], flush=True)
    state("nothing")
    print("queue empty")

if __name__ == "__main__":
    main()
