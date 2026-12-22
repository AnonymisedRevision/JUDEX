"""Figures of the revised paper (v2).

fig_selfval.pdf (Fig. 2): (a) raw peer-judged vs test-set externality, CIFAR-100-LT sym 20% (DINOv2), with the
slope kappa of Corollary 1(b); (b) raw and refined jury under asymmetric 30% noise, with the slope 1 - eta of
Proposition 1; (c) density asymmetry: forward and reverse purity of clean examples by subclass tier, averaged over
the nine long-tailed theory settings (clean labels, and noisy labels as a label-free diagnostic).
fig_curves.pdf (Fig. 3): tail erosion against noise recall as the removal budget grows, averaged over all runs of
the long-tailed benchmarks, by noise type.
fig_curves_all.pdf (supplement): the same per setting.
"""
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from agg_v2 import load

plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": 0.6, "pdf.fonttype": 42})   # 42: TrueType, not Type 3
COL = {"judex": "#d62728", "enn": "#1f77b4", "aum": "#2ca02c", "selfshap": "#9467bd", "rknn_ref": "#8c564b",
       "privshap_rv": "#7f7f7f", "loocv": "#e377c2", "dataoob": "#bcbd22", "cl": "#17becf", "selfshap_ref": "#111111"}
LAB = {"judex": "JUDEX", "enn": "kNN editing", "aum": "AUM", "selfshap": "Self-KNN-Shapley", "rknn_ref": "reverse-kNN (refined)",
       "privshap_rv": "KNN-Shapley$^\\dagger$", "loocv": "LOOCV-Banzhaf", "dataoob": "Data-OOB", "cl": "conf. learning",
       "selfshap_ref": "Self-KNN-Shapley (refined)"}
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def fig_selfval():
    a = json.load(open("../results/v2/theory2_c100lt_sym0.2_dinov2.json"))
    b = json.load(open("../results/v2/theory2_c100lt_asym0.3_dinov2.json"))
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.08))
    s = a["scatter"]
    te, raw, nz = 1e4 * np.array(s["test"]), 1e4 * np.array(s["raw"]), np.array(s["noisy"])
    ax[0].scatter(te[nz == 0], raw[nz == 0], s=2, c="#1f77b4", alpha=0.4, lw=0, label="clean")
    ax[0].scatter(te[nz == 1], raw[nz == 1], s=2, c="#d62728", alpha=0.4, lw=0, label="corrupted")
    x = np.linspace(te.min(), te.max(), 10)
    ax[0].plot(x, (1 - 20 * 0.2 / 19) * x, "k--", lw=0.8, label=r"slope $\kappa=0.79$")
    ax[0].set_xlabel(r"test-set externality ($\times10^{-4}$)")
    ax[0].set_ylabel(r"peer-judged externality ($\times10^{-4}$)")
    ax[0].set_title("(a) symmetric 20%, raw jury", fontsize=7.5)
    ax[0].legend(fontsize=6, markerscale=3, frameon=False, loc="upper left")
    s = b["scatter"]
    te, raw, ref = 1e4 * np.array(s["test"]), 1e4 * np.array(s["raw"]), 1e4 * np.array(s["ref"])
    ax[1].scatter(te, raw, s=2, c="#ff7f0e", alpha=0.35, lw=0, label="raw jury")
    ax[1].scatter(te, ref, s=2, c="#2ca02c", alpha=0.35, lw=0, label="refined jury")
    x = np.linspace(te.min(), te.max(), 10)
    ax[1].plot(x, 0.7 * x, "k--", lw=0.8, label=r"slope $1-\eta=0.7$")
    ax[1].set_xlabel(r"test-set externality ($\times10^{-4}$)")
    ax[1].set_title("(b) asymmetric 30%", fontsize=7.5)
    ax[1].legend(fontsize=6, markerscale=3, frameon=False, loc="upper left")
    fw, rv, fwn, rvn = [], [], [], []
    for f in sorted(glob.glob("../results/v2/theory2_*.json")):
        d = json.load(open(f))
        if "asym_by_tier" not in d:
            continue
        t = d["asym_by_tier"]
        fw.append([t[str(i)]["fwd_clean"] for i in range(5)])
        rv.append([t[str(i)]["rev_clean"] for i in range(5)])
        fwn.append([t[str(i)]["fwd_noisy"] for i in range(5)])
        rvn.append([t[str(i)]["rev_noisy"] for i in range(5)])
    tiers = np.arange(5)
    for arr, lab, st, c in ((fw, "forward, clean labels", "-", "#1f77b4"), (rv, "reverse, clean labels", "-", "#d62728"),
                            (fwn, "forward, noisy labels", "--", "#1f77b4"), (rvn, "reverse, noisy labels", "--", "#d62728")):
        arr = np.array(arr)
        ax[2].plot(tiers, arr.mean(0), st, c=c, lw=1, marker="o", ms=2.5, label=lab)
        ax[2].fill_between(tiers, arr.min(0), arr.max(0), color=c, alpha=0.08, lw=0)
    ax[2].set_xticks(tiers)
    ax[2].set_xticklabels(["head", "1", "2", "3", "rarest"])
    ax[2].set_xlabel("subclass tier")
    ax[2].set_ylabel("neighbourhood purity")
    ax[2].set_title("(c) density asymmetry (9 settings)", fontsize=7.5)
    ax[2].legend(fontsize=5.5, frameon=False, loc="lower left")
    fig.tight_layout(pad=0.3)
    fig.savefig("../paper/fig_selfval.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})


def curves(rows, keys, cells_filter, ax, title):
    for k in keys:
        cs = [np.array(r["curve_te"]) for r in rows if r["key"] == k and "curve_te" in r and cells_filter(r)]
        if not cs:
            continue
        m = np.mean(cs, 0)
        ax.plot(GRID, 100 * m, c=COL[k], lw=1.4 if k == "judex" else 0.9, label=LAB[k])
    ax.set_xlim(0.5, 0.95)
    ax.set_ylim(0, 60)
    ax.set_xlabel("noise recall")
    ax.set_title(title, fontsize=7.5)


def fig_curves():
    rows = load(["../results/v2/main_lt.jsonl"])
    keys = ["judex", "selfshap_ref", "rknn_ref", "selfshap", "privshap_rv", "loocv", "aum", "enn"]
    fams = [("(a) symmetric noise", lambda r: "sym" in r["data"] and "asym" not in r["data"]),
            ("(b) asymmetric noise", lambda r: "asym" in r["data"]),
            ("(c) real noise", lambda r: "real" in r["data"])]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 1.98), sharey=False)
    for a, (t, f) in zip(ax, fams):
        curves(rows, keys, f, a, t)
    ax[0].set_ylabel("tail erosion (%)")
    ax[2].legend(fontsize=5.5, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig("../paper/fig_curves.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    sets = sorted({(r["data"], r["feat"]) for r in rows})
    nc = 4
    nr = int(np.ceil(len(sets) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(7.0, 1.7 * nr), squeeze=False)
    for i, (d, f) in enumerate(sets):
        a = ax[i // nc][i % nc]
        curves(rows, keys, lambda r, d=d, f=f: r["data"] == d and r["feat"] == f, a, f"{d} ({f})")
        a.set_xlabel("")
    for j in range(len(sets), nr * nc):
        ax[j // nc][j % nc].axis("off")
    ax[0][0].legend(fontsize=5, frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig("../paper/fig_curves_all.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})


if __name__ == "__main__":
    fig_selfval()
    fig_curves()
    print("figures written")
