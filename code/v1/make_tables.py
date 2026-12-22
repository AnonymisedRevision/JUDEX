"""Aggregate JSONL results into summary tables (printed + LaTeX snippets in ../paper/tables/)."""
import json
import os
import sys
from collections import defaultdict
import numpy as np

RES = "../results"
OUT = "../paper/tables"
os.makedirs(OUT, exist_ok=True)

NAMES = {
    "none": "No cleaning", "oracle": "Oracle (true noise)", "enn": "kNN editing (ENN)", "enn@rate": "ENN @ $\\eta$",
    "cl": "Confident learning", "cl@rate": "CL @ $\\eta$", "rolt": "RoLT prototypes", "smallloss": "Small-loss @ $\\eta$",
    "aum": "AUM", "dataoob": "Data-OOB @ $\\eta$", "knnshap_val": "KNN-Shapley$^\\dagger$ @ $\\eta$",
    "knnshap_rv": "KNN-Shapley$^\\dagger$ @ $\\eta$", "loocv_bz": "LOOCV-Banzhaf", "knnshap_self": "Self-KNN-Shapley", "pjx": "\\textbf{JUDEX (ours)}",
    "pjx@rate": "JUDEX @ $\\eta$", "pjx_test": "JUDEX-conf (ours)",
}
ORDER = ["none", "enn", "cl", "rolt", "aum", "loocv_bz", "knnshap_self", "smallloss", "dataoob", "enn@rate", "cl@rate",
         "knnshap_rv", "pjx", "pjx_test", "pjx@rate", "oracle"]


def load(fn):
    rows = []
    p = os.path.join(RES, fn)
    if not os.path.exists(p):
        return rows
    with open(p) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def collect(rows, metric, datasets=None, feats=None):
    """Return {method: {data: [values over seeds x feats]}}."""
    t = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if datasets and r["data"] not in datasets:
            continue
        if feats and r["feat"] not in feats:
            continue
        if r.get(metric) is None:
            continue
        t[r["method"]][r["data"]].append(r[metric])
    return t


def in_dist_acc(r, learner, sizes=(500, 150, 45, 14, 4)):
    """Accuracy under the training (long-tailed) distribution, from per-tier accuracies."""
    tiers = r.get(learner + "_tiers")
    if tiers is None:
        return None
    w = np.array(sizes[:len(tiers)], float)
    return float(np.dot(w / w.sum(), tiers))


def table(rows, metric, datasets, title, fname, scale=100, higher=True, methods=ORDER, feats=None):
    t = collect(rows, metric, datasets, feats)
    present = [m for m in methods if m in t]
    ds = [d for d in datasets if any(d in t[m] for m in present)]
    if not ds:
        return
    means = {m: [np.mean(t[m][d]) * scale if t[m].get(d) else np.nan for d in ds] for m in present}
    stds = {m: [np.std(t[m][d]) * scale if t[m].get(d) else np.nan for d in ds] for m in present}
    # ranks among non-oracle methods
    cand = [m for m in present if m != "oracle"]
    ranks = {m: [] for m in cand}
    for j in range(len(ds)):
        vals = np.array([means[m][j] for m in cand])
        order = (-vals if higher else vals).argsort().argsort() + 1
        for m, rk in zip(cand, order):
            if not np.isnan(means[m][j]):
                ranks[m].append(rk)
    print(f"\n### {title}")
    print("method".ljust(16) + "".join(d[:14].rjust(15) for d in ds) + "   avg  rank")
    for m in present:
        avg = np.nanmean(means[m])
        rk = np.mean(ranks[m]) if m in ranks and ranks[m] else float("nan")
        print(m.ljust(16) + "".join(f"{v:6.2f}±{s:4.2f}".rjust(15) for v, s in zip(means[m], stds[m])) + f"  {avg:6.2f}  {rk:4.1f}")
    # LaTeX
    best = {}
    for j in range(len(ds)):
        vals = [(means[m][j], m) for m in cand if not np.isnan(means[m][j])]
        vals.sort(reverse=higher)
        best[j] = (vals[0][1], vals[1][1] if len(vals) > 1 else None)
    with open(os.path.join(OUT, fname), "w") as f:
        for m in present:
            cells = []
            for j in range(len(ds)):
                v, s = means[m][j], stds[m][j]
                if np.isnan(v):
                    cells.append("--")
                    continue
                txt = f"{v:.1f}"
                if m == best[j][0]:
                    txt = "\\textbf{" + txt + "}"
                elif m == best[j][1]:
                    txt = "\\underline{" + txt + "}"
                cells.append(txt + "{\\tiny$\\pm${" + f"{s:.1f}" + "}}")
            avg = np.nanmean(means[m])
            rk = np.mean(ranks[m]) if m in ranks and ranks[m] else float("nan")
            rk_txt = "--" if np.isnan(rk) else f"{rk:.1f}"
            f.write(NAMES.get(m, m) + " & " + " & ".join(cells) + f" & {avg:.1f} & {rk_txt} \\\\\n")
            if m in ("none",):
                f.write("\\midrule\n")
            if m == "knnshap_rv":
                f.write("\\midrule\n")
            if m == "pjx@rate":
                f.write("\\midrule\n")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    A = load("gridA.jsonl")
    for r in A:
        for L in ("nn1", "mlp"):
            v = in_dist_acc(r, L)
            if v is not None:
                r[L + "_indist"] = v
    LT = ["c100lt_sym0.2", "c100lt_sym0.4", "c100lt_asym0.3", "c100lt_real"]
    C = load("gridC.jsonl")
    for r in C:
        for L in ("nn1", "mlp"):
            if r.get(L + "_tiers") is not None:
                tiers = r[L + "_tiers"]
                r[L + "_indist"] = None
    NG = ["ng20lt_sym0.2", "ng20lt_sym0.4", "ng20lt_asym0.3"]
    for metric, nm in (("mlp", "MLP balanced acc"), ("nn1", "1-NN balanced acc"), ("mlp_tail", "MLP tail acc"),
                       ("nn1_tail", "1-NN tail acc"), ("mlp_indist", "MLP in-dist acc"), ("f1", "F1"),
                       ("auroc", "AUROC"), ("auroc_tail", "tail AUROC"), ("tail_clean_removed", "tail erosion")):
        table(A + C, metric, LT + NG, nm + " (LT benchmarks)", f"lt_{metric}.tex",
              higher=(metric != "tail_clean_removed"))
    B = load("gridB.jsonl")
    STD = ["c10n_worst", "c10n_rand1", "c10n_aggre", "c100n", "c10asym0.4", "agnews_sym0.2", "agnews_sym0.4", "agnews_asym0.3"]
    for metric, nm in (("mlp", "MLP acc"), ("nn1", "1-NN acc"), ("f1", "F1"), ("auroc", "AUROC")):
        table(B + C, metric, STD, nm + " (standard benchmarks)", f"std_{metric}.tex")
    TAB = [f"tab_{t}_{nz}" for t in ("letter", "pendigits", "satimage", "magic", "phoneme", "electricity") for nz in ("sym0.2", "sym0.4")]
    for metric, nm in (("mlp", "MLP acc"), ("nn1", "1-NN acc"), ("f1", "F1")):
        table(C, metric, TAB, nm + " (tabular)", f"tab_{metric}.tex")


if __name__ == "__main__":
    main()
