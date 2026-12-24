"""Run several configs in one process: python -m ta.screen '{base}' '[{...},...]'"""
import json, sys, torch
from . import train
torch.set_num_threads(4)
base = json.loads(sys.argv[1])
for i, o in enumerate(json.loads(sys.argv[2])):
    c = {**base, **o}
    c["name"] = base["name"] + "_" + "_".join(f"{k}{v}" for k, v in o.items()).replace(" ", "")
    print(train.line(train.run(c)), flush=True)
