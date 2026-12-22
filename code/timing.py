"""Clean wall-clock times of every cleaner on the 50,000-example image benchmarks (Table "runtime" of the supplement).

Run it with no other job on the GPU. A warm-up call precedes the measurements, and JUDEX's cached intermediate
results are dropped before every call, so each time is that of a stand-alone run.
Output: ../results/v2/timing.jsonl
"""
import json
import time
import torch
from bench2 import parse_spec
from data2 import get_data2
from methods2 import METHODS2
from run_main import method_lists

OUT = "../results/v2/timing.jsonl"

if __name__ == "__main__":
    methods, _ = method_lists()
    methods = [m for m in methods if m not in ("none", "oracle") and "lam=2" not in m]
    recs = []
    for data in ("c10n_worst", "c100n"):
        for seed in (10, 11, 12):
            D = get_data2(data, "dinov2", seed)
            base_keys = set(D) | {"seed"}
            METHODS2["enn"](dict(D, seed=seed), k=30)          # warm-up
            torch.cuda.synchronize()
            for spec in methods:
                base, kw = parse_spec(spec)
                ctx = {k: v for k, v in dict(D, seed=seed).items() if k in base_keys}   # fresh context, no caches
                t0 = time.time()
                METHODS2[base](ctx, **kw)
                torch.cuda.synchronize()
                dt = time.time() - t0
                recs.append(dict(data=data, feat="dinov2", seed=seed, method=spec, variant="nat", time=dt))
                print(f"{data} {seed} {spec:28s} {dt:6.1f}s", flush=True)
            with open(OUT, "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
