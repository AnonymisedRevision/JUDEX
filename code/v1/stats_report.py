"""Print every paired statistical test quoted in the paper (one-sided Wilcoxon signed-rank tests of JUDEX
against each baseline over paired runs that share the benchmark, the encoder and the seed).

Run from the code/ folder:  python stats_report.py
"""
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from make_tables2 import LT, STD, TAB, load, normalize

BASELINES = ("enn", "cl", "aum", "rolt", "smallloss", "dataoob", "loocv_bz", "knnshap_self", "priv")


def report(name, rows, metric, datasets):
    idx = defaultdict(dict)
    for r in rows:
        if r["data"] in datasets and r.get(metric) is not None:
            idx[(r["data"], r["feat"], r["seed"])][r["method"]] = r[metric]
    print(f"\n{name}: metric={metric}, paired runs={sum(1 for v in idx.values() if 'pjx' in v)}")
    worst = 0.0
    for b in BASELINES:
        pairs = [(v["pjx"], v[b]) for v in idx.values() if "pjx" in v and b in v]
        if len(pairs) < 5:
            continue
        a, c = np.array(pairs).T
        p = wilcoxon(a, c, alternative="greater").pvalue
        worst = max(worst, p)
        print(f"  JUDEX vs {b:13s} n={len(pairs):3d}  JUDEX wins {100 * np.mean(a > c):5.1f}%  "
              f"mean diff {100 * np.mean(a - c):+6.2f} pts  p={p:.2e}")
    print(f"  largest p-value: {worst:.3g}")


def main():
    lt = normalize(load("gridA.jsonl", "gridC.jsonl", "gridRV.jsonl"), "knnshap_rv")
    std = normalize(load("gridB.jsonl", "gridC.jsonl"), "knnshap_val")
    tab = normalize(load("gridC.jsonl"), "knnshap_val")
    report("Long-tailed benchmarks (MLP)", lt, "mlp", LT)
    report("Long-tailed benchmarks, rare subpopulations (MLP)", lt, "mlp_tail", LT)
    report("Standard benchmarks (1-NN)", std, "nn1", STD)
    report("Standard benchmarks (MLP)", std, "mlp", STD)
    report("Tabular benchmarks (1-NN)", tab, "nn1", TAB)


if __name__ == "__main__":
    main()
