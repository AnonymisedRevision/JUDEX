"""Statistical comparisons of the v2 evaluation.

The unit of analysis is the cell (benchmark x encoder, averaged over seeds), because runs of one cell share the
data and, across encoders, the noisy labels. For every baseline we report the number of cells where JUDEX is
better, the two-sided exact sign test and the two-sided Wilcoxon signed-rank test over cells, with Holm's
correction over all compared methods. Run-level tests (which treat dependent runs as independent) are kept in
the output only for comparison; the paper does not use them.
Output: ../results/v2/stats_v2.json and a printed summary.
"""
import json
import numpy as np
from scipy.stats import wilcoxon, binomtest
from agg_v2 import load, paired, NAMES

GROUPS = {
    "lt": ["../results/v2/main_lt.jsonl"],
    "std": ["../results/v2/main_std.jsonl"],
    "tab": ["../results/v2/main_tab.jsonl"],
}
METRICS = {"lt": ["nn1_te_ind", "lin_te_ind", "mlp_te_ind", "mlpr_te_ind", "nn1_te_rare", "lin_te_rare", "mlp_te_rare",
                  "mlpr_te_rare", "nn1_te", "lin_te", "mlp_te", "mlpr_te"],
           "std": ["nn1_te", "lin_te", "mlp_te", "mlpr_te"], "tab": ["nn1_te", "lin_te", "mlp_te", "mlpr_te"]}
OURS = "judex"


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main():
    out = {}
    for g, paths in GROUPS.items():
        rows = load(paths)
        if not rows:
            continue
        keys = sorted(set(r["key"] for r in rows) - {OURS, "oracle", "none"})
        out[g] = {}
        for metric in METRICS[g]:
            res = {}
            for b in keys:
                a_, b_, units = paired(rows, metric, OURS, b, level="cell")
                if len(units) < 3:
                    continue
                d = a_ - b_
                wins = int((d > 1e-12).sum())
                losses = int((d < -1e-12).sum())
                p_sign = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses > 0 else 1.0
                p_w = wilcoxon(a_, b_).pvalue if np.any(np.abs(d) > 1e-12) else 1.0
                ra, rb, _ = paired(rows, metric, OURS, b, level="run")
                p_run = wilcoxon(ra, rb).pvalue if np.any(np.abs(ra - rb) > 1e-12) else 1.0
                res[b] = dict(cells=len(units), wins=wins, losses=losses, mean_diff=float(100 * d.mean()),
                              p_sign=float(p_sign), p_wilcoxon=float(p_w), p_run_wilcoxon=float(p_run))
            if res:
                adj = holm(np.array([v["p_wilcoxon"] for v in res.values()]))
                for (b, v), q in zip(res.items(), adj):
                    v["p_wilcoxon_holm"] = float(q)
            out[g][metric] = res
    json.dump(out, open("../results/v2/stats_v2.json", "w"), indent=1)
    for g in out:
        for metric in ("mlp_te_ind", "lin_te_ind", "mlp_te_rare", "mlp_te", "lin_te"):
            if metric not in out[g]:
                continue
            print(f"== {g} {metric}")
            for b, v in sorted(out[g][metric].items(), key=lambda x: x[1]["p_wilcoxon"]):
                print(f"   JUDEX vs {NAMES.get(b, b)[:28]:28s} cells={v['cells']:2d} W/L={v['wins']:2d}/{v['losses']:2d} "
                      f"diff={v['mean_diff']:+.2f} p_sign={v['p_sign']:.3f} p_wilc={v['p_wilcoxon']:.3f} "
                      f"(Holm {v['p_wilcoxon_holm']:.3f}) [run-level {v['p_run_wilcoxon']:.1e}]")


if __name__ == "__main__":
    main()
