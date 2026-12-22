"""Linear probe and confident learning on AlleNoise with the converged mini-batch logistic regression.

The first AlleNoise run (allenoise_superseded.jsonl) used a mini-batch logistic regression with a weight decay of
1e-5 and ten epochs, which underfits 5,692 classes (42.8% validation accuracy without cleaning, against 59.5% for
the converged probe of common.train_logreg_sgd). It affected two things: the linear column and the classifier
inside confident learning. This script recomputes every cleaned set with the unchanged cleaners, checks that it
equals the logged one (size, precision, recall, erosion), and trains the converged probe on it. Three of the 19 sets
differ from the logged ones by 3 to 6 of the 401,848 examples (summation order on the GPU), the others are identical. Confident learning
is run and evaluated again in full.

Output: ../results/v2/allenoise.jsonl (linear metrics and the confident-learning row replaced, all else unchanged).
"""
import json
import os
import shutil
import time
import numpy as np
import torch
from bench2 import parse_spec, detection, evaluate_learners, evaluate_batched, top_frac
from data2 import get_data2
from methods2 import METHODS2

LOG = "../results/v2/allenoise.jsonl"
OLD = "../results/v2/allenoise_superseded.jsonl"
PART = "../results/v2/allenoise_lin_partial.jsonl"
SEED = 10

if __name__ == "__main__":
    if not os.path.exists(OLD):
        shutil.copy(LOG, OLD)
    old = [json.loads(l) for l in open(OLD)]
    done = {}
    if os.path.exists(PART):
        done = {(r["method"], r["variant"]): r for r in map(json.loads, open(PART))}
    D = get_data2("allenoise", "mpnet", SEED)
    order = ["loocv:k=10", "dataoob:k=30", "selfshap:k=3", "selfshap:k=3,rounds=3"]
    specs = list(dict.fromkeys(r["method"] for r in old))
    specs = [s for s in specs if s not in order] + order
    for spec in specs:
        variants = [r["variant"] for r in old if r["method"] == spec]
        if all((spec, v) in done for v in variants):
            continue
        torch.cuda.empty_cache()
        ctx = dict(D, seed=SEED)
        base, kw = parse_spec(spec)
        if base == "loocv":
            kw["chunk"] = 512            # same estimator; the default block does not fit in 8 GB at this n
        t0 = time.time()
        fl, sc = METHODS2[base](ctx, **kw)
        dt = time.time() - t0
        fl, sc = np.asarray(fl, bool), np.asarray(sc, float)
        torch.cuda.empty_cache()
        for v in variants:
            f = fl if v == "nat" else top_frac(sc, D["rate"])
            ref = next(r for r in old if r["method"] == spec and r["variant"] == v)
            rec = dict(method=spec, variant=v, time=dt)
            det = detection(f, sc, D, SEED)
            if base == "cl":
                rec.update(det)
                rec.update(evaluate_batched(D, [~f], ["nn1", "lin", "mlpr"], SEED)[0])
                rec["changed"] = "all"
            else:
                rec["changed"] = "lin"
                rec["removed_logged"], rec["removed_now"] = ref["removed"], det["removed"]
                rec["same"] = bool(ref["removed"] == det["removed"] and all(abs(ref[m] - det[m]) < 1e-9 for m in ("precision", "recall", "tail_clean_removed", "head_clean_removed")))
                rec.update(evaluate_learners(D, torch.as_tensor(~f), ["lin"], SEED))
            done[(spec, v)] = rec
            with open(PART, "a") as h:
                h.write(json.dumps(rec) + "\n")
            print(f"{spec:26s} {v} t={dt:7.1f}s same={rec.get('same')} removed {rec.get('removed_logged', ref['removed'])}->{det['removed']} "
                  f"lin_va {ref['lin_va']:.4f}->{rec['lin_va']:.4f} lin_te {ref['lin_te']:.4f}->{rec['lin_te']:.4f} rare {rec['lin_te_rare']:.4f}", flush=True)
    out = []
    for r in old:
        n = done[(r["method"], r["variant"])]
        r = dict(r)
        r.update({k: v for k, v in n.items() if n["changed"] == "all" or k.startswith("lin_")})
        r.pop("changed", None)
        r["time_clean"] = n["time"]      # measured with no other GPU job, unlike the times of the first run
        out.append(r)
    with open(LOG, "w") as h:
        for r in out:
            h.write(json.dumps(r) + "\n")
    print("merged", len(out))
