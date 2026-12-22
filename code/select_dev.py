"""Selection of every method's configuration from the development runs (tune*.jsonl).

Criterion: mean validation-half accuracy over the development settings, the development seeds and the
three tuning learners (1-NN, linear probe, regularized MLP). On long-tailed benchmarks the accuracy is the
in-distribution accuracy (test examples reweighted to the training frequencies), except for the methods
whose target is the subpopulation-balanced distribution (the privileged KNN-Shapley with a deployment
sample, the privileged JUDEX and the cluster-balanced JUDEX), which use the balanced accuracy.
Writes ../results/v2/selected.json and ../results/v2/tuning_table.csv.
"""
import collections
import csv
import json
import numpy as np
from bench2 import parse_spec

LEARNERS = ("nn1", "lin", "mlpr")
BALANCED_TARGET = ("privshap_dep", "judexbal", "judexq")


def family(spec):
    base, kw = parse_spec(spec)
    r = int(kw.get("rounds", 3 if base == "judex" else 1))
    if base == "drop":
        return "dropstrict" if int(kw.get("strict", 0)) else "drop3"
    if base == "privshap":
        return "privshap_dep" if int(kw.get("pool", 0)) else "privshap_rv"
    if base in ("enn", "rknn", "selfshap"):
        return base + ("_ref" if r > 1 else "")
    if base == "judex":
        return "judex" if r > 1 else "judex_r1"
    return base


def main():
    rows = []
    for f in ("../results/v2/tune.jsonl", "../results/v2/tune_std.jsonl", "../results/v2/tune_std2.jsonl"):
        try:
            rows += [json.loads(l) for l in open(f)]
        except FileNotFoundError:
            pass
    score = collections.defaultdict(list)
    cells = collections.defaultdict(set)
    for r in rows:
        fam = family(r["method"])
        key = (fam, r["variant"], r["method"])
        target_bal = fam in BALANCED_TARGET
        vals = []
        for L in LEARNERS:
            k = f"{L}_va" if (target_bal or f"{L}_va_ind" not in r) else f"{L}_va_ind"
            vals.append(r[k])
        score[key].append(float(np.mean(vals)))
        cells[key].add((r["data"], r["seed"]))
    allcells = set().union(*cells.values())
    best = {}
    table = []
    for (fam, var, spec), v in sorted(score.items()):
        complete = cells[(fam, var, spec)] == allcells
        m = float(np.mean(v))
        table.append(dict(family=fam, variant=var, spec=spec, mean_val_acc=round(100 * m, 3), runs=len(v),
                          complete=complete))
        if not complete:
            continue
        k = f"{fam}@{var}"
        if k not in best or m > best[k][1]:
            best[k] = (spec, m)
    sel = {k: v[0] for k, v in best.items()}
    with open("../results/v2/selected.json", "w") as f:
        json.dump(sel, f, indent=1, sort_keys=True)
    with open("../results/v2/tuning_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"{len(allcells)} development runs")
    for k, (spec, m) in sorted(best.items()):
        print(f"  {k:22s} -> {spec:34s} mean val acc {100 * m:.2f}")


if __name__ == "__main__":
    main()
