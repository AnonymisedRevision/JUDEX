"""2-D illustration (Fig. 1): fit-based editing vs. peer-judged externality on a noisy long-tailed mixture."""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from methods import m_enn
from pje import pje_jury, harm_flags


def lift(Z, c=30.0):
    Z = np.concatenate([Z, np.full((len(Z), 1), c)], 1)
    return torch.tensor(Z / np.linalg.norm(Z, axis=1, keepdims=True), dtype=torch.float32)


RB, RA = (-0.9, 2.4), (0.9, -2.4)


def make_data(seed=1, n=600, m=4):
    rng = np.random.default_rng(seed)
    XA = rng.normal([-1.6, 0.0], 0.75, size=(n, 2))
    XB = rng.normal([1.6, 0.0], 0.75, size=(n, 2))
    rareB = rng.normal(RB, 0.12, size=(m, 2))   # rare B subpopulation in the margin of A's territory
    rareA = rng.normal(RA, 0.12, size=(m, 2))   # rare A subpopulation in the margin of B's territory
    X = np.concatenate([XA, XB, rareB, rareA])
    y = np.array([0] * n + [1] * n + [1] * m + [0] * m)
    group = np.array([0] * (2 * n) + [1] * (2 * m))  # 1 = rare
    yn = y.copy()
    flip = (rng.random(len(y)) < 0.15) & (group == 0)
    yn[flip] = 1 - yn[flip]
    return X, y, yn, group


def main():
    X, y, yn, group = make_data()
    F = lift(X)
    ctx = dict(Ftr=F, ytr=torch.as_tensor(yn), C=2, seed=0)
    fl_enn, _ = m_enn(ctx, k=10)
    e = pje_jury(F, torch.as_tensor(yn), ks=(3, 10, 30), p=(0.2, 0.8), M=64, rounds=3, seed=0)[-1]
    fl_pjx = harm_flags(e)
    noisy = yn != y
    for nm, fl in (("ENN", fl_enn), ("PJX", fl_pjx)):
        print(nm, "noisy recall %.3f" % fl[noisy].mean(), "clean removed %.3f" % fl[~noisy].mean(),
              "rare removed %d/%d" % (fl[group == 1].sum(), (group == 1).sum()))
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})   # 42: TrueType, not Type 3
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45))
    cols = np.array(["#1f77b4", "#ff7f0e"])
    titles = ["(a) observed labels (noisy = black edge)", "(b) fit-based editing (ENN)", "(c) peer-judged externality (ours)"]
    for ax, fl, title in zip(axes, (None, fl_enn, fl_pjx), titles):
        keep = np.ones(len(y), bool) if fl is None else ~fl
        ax.scatter(X[keep, 0], X[keep, 1], c=cols[yn[keep]], s=7, linewidths=0.6,
                   edgecolors=np.where(noisy[keep], "k", "none"))
        if fl is not None:
            ax.scatter(X[fl, 0], X[fl, 1], marker="x", c=np.where(noisy[fl], "#2ca02c", "#d62728"), s=12, linewidths=0.8)
        for cx, cy in (RB, RA):
            ax.add_patch(Circle((cx, cy), 0.45, fill=False, ls="--", lw=0.8, color="gray"))
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(-4.4, 4.4); ax.set_ylim(-3.55, 3.1)
    axes[1].text(-4.3, -3.45, "x green: noisy removed   x red: clean removed", fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig("../paper/fig_toy.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    fig.savefig("../results/fig_toy.png", dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
