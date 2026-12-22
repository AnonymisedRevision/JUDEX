"""Figures for the theory-validation section."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.linewidth": 0.6})


def fig_selfval(fn="../results/theory_c100lt_sym0.2_dinov2.json", out="../paper/fig_selfval.pdf"):
    d = json.load(open(fn))
    s = d["scatter"]
    ext_tr = np.array(s["ext_tr"]); ext_te = np.array(s["ext_te"]); fit = np.array(s["fit"])
    noisy = np.array(s["noisy"]).astype(bool); tier = np.array(s["tier"])
    groups = [("corrupted", noisy, "#d62728", "x"), ("clean, head subclass", (~noisy) & (tier == 0), "#1f77b4", "o"),
              ("clean, rare subclass", (~noisy) & (tier >= 3), "#2ca02c", "^")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2))
    sc = 1e4
    for ax, xv, xl in ((axes[0], ext_tr, "peer-judged externality ($\\times10^{4}$)"),
                       (axes[1], fit, "fit score (neighbour agreement)")):
        for nm, m, c, mk in groups:
            ax.scatter(xv[m] * (sc if xv is ext_tr else 1), ext_te[m] * sc, s=3 if mk != "^" else 7, c=c, marker=mk,
                       linewidths=0.4, alpha=0.6 if mk != "^" else 0.9, label=nm)
        ax.axhline(0, color="k", lw=0.5); ax.set_xlabel(xl); ax.set_ylabel("test-set externality ($\\times10^{4}$)")
        if xv is ext_tr:
            ax.axvline(0, color="k", lw=0.5)
            lim = np.percentile(np.abs(np.r_[ext_tr, ext_te]) * sc, 99.5)
            ax.plot([-lim, lim], [-lim / 0.789, lim / 0.789], "--", color="gray", lw=0.6)
    axes[0].set_title("(a) $r=%.2f$ (dashed: slope $1/(1-K\\eta/(K-1))$)" % d["E1"]["pearson"], fontsize=7)
    axes[1].set_title("(b) fit score: $r=%.2f$" % d["E1"]["fit_pearson"], fontsize=7)
    axes[0].legend(fontsize=5.8, loc="upper left", markerscale=1.5, frameon=False)
    # (c) density asymmetry
    t = d["E23_by_tier"]
    tiers = sorted(t.keys(), key=int)
    fw = [t[k]["fwd_pur"] for k in tiers]; rv = [t[k]["rev_pur"] for k in tiers]
    x = np.arange(len(tiers)); w = 0.38
    axes[2].bar(x - w / 2, fw, w, label="forward neighbourhood", color="#9ecae1")
    axes[2].bar(x + w / 2, rv, w, label="reverse neighbourhood", color="#3182bd")
    axes[2].set_xticks(x); axes[2].set_xticklabels(["500", "150", "45", "14", "4"])
    axes[2].set_xlabel("training size of the subclass"); axes[2].set_ylabel("clean-label purity")
    axes[2].set_ylim(0.4, 1.0); axes[2].legend(fontsize=5.8, frameon=False, loc="upper right")
    axes[2].set_title("(c) density asymmetry ($k=10$)", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(out.replace("../paper/", "../results/").replace(".pdf", ".png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    fig_selfval()
