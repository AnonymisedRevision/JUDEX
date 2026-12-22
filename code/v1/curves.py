"""Threshold-free comparisons: (1) noise recall vs. tail erosion as the removal budget grows;
(2) point-removal curves: MLP test accuracy after removing the top-f fraction by each score."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets_cfg import get_data
from bench import evaluate_learners
from methods import METHODS

SCORERS = [("enn", "ENN", "#ff7f0e"), ("cl", "CL", "#9467bd"), ("dataoob", "Data-OOB", "#8c564b"),
           ("loocv_bz", "LOOCV-Banzhaf", "#e377c2"), ("knnshap_self", "Self-KNN-Shapley", "#7f7f7f"),
           ("knnshap_rv", "KNN-Shapley$^\\dagger$", "#bcbd22"), ("pjx", "JUDEX (ours)", "#1f77b4")]


def scores_for(data, seed=0, feat="dinov2"):
    D = get_data(data, feat, seed)
    noisy = np.asarray(D["noisy"])
    ctx = dict(D, seed=seed, rate=float(noisy.mean()))
    S = {}
    for key, _, _ in SCORERS:
        _, sc = METHODS[key](ctx)
        S[key] = np.asarray(sc, float)
    return D, S


def tradeoff(D, S, fracs=np.linspace(0, 0.6, 61)):
    noisy = np.asarray(D["noisy"]); tier = np.asarray(D["tier"])
    tail_clean = (~noisy) & (tier >= 3)
    out = {}
    for key, s in S.items():
        order = np.argsort(-s, kind="stable")
        rec, ero = [], []
        for f in fracs:
            fl = np.zeros(len(s), bool); fl[order[:int(round(f * len(s)))]] = True
            rec.append(fl[noisy].mean()); ero.append(fl[tail_clean].mean())
        out[key] = (np.array(rec), np.array(ero))
    return out


def removal_curve(D, S, fracs=(0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5), keys=("enn", "cl", "dataoob", "loocv_bz", "knnshap_rv", "pjx")):
    res = {}
    for key in keys:
        s = S[key]; order = np.argsort(-s, kind="stable")
        acc, tail = [], []
        for f in fracs:
            fl = np.zeros(len(s), bool); fl[order[:int(round(f * len(s)))]] = True
            ev = evaluate_learners(D, torch.as_tensor(~fl), ["mlp"], 0)
            acc.append(ev["mlp"]); tail.append(ev.get("mlp_tail", np.nan))
        res[key] = (list(fracs), acc, tail)
        print(key, np.round(acc, 4), flush=True)
    return res


def main():
    plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.95))
    store = {}
    for ax, data, title in zip(axes[:3], ("c100lt_real", "c100lt_asym0.3", "c100lt_sym0.4"),
                               ("(a) C100-LT, real noise", "(b) C100-LT, asym 30%", "(c) C100-LT, sym 40%")):
        D, S = scores_for(data)
        tr = tradeoff(D, S)
        store[data] = {k: [v[0].tolist(), v[1].tolist()] for k, v in tr.items()}
        for key, name, col in SCORERS:
            r, e = tr[key]
            ax.plot(r, 100 * e, color=col, lw=1.4 if key == "pjx" else 0.9, label=name)
        ax.set_xlabel("noise recall"); ax.set_title(title, fontsize=7)
        ax.set_xlim(0.5, 1.0); ax.set_ylim(0, 60)
        if data == "c100lt_real":
            ax.set_ylabel("tail erosion (%)")
            rc = removal_curve(D, S)
            store["removal"] = rc
    ax = axes[3]
    names = {k: (n, c) for k, n, c in SCORERS}
    for key, (fr, acc, tail) in store["removal"].items():
        n, c = names[key]
        ax.plot(100 * np.array(fr), 100 * np.array(acc), marker="o", ms=2, color=c, lw=1.4 if key == "pjx" else 0.9, label=n)
    ax.set_xlabel("examples removed (%)"); ax.set_ylabel("MLP test accuracy (%)")
    ax.set_title("(d) point removal, real noise", fontsize=7)
    axes[0].legend(fontsize=5.3, frameon=False, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig("../paper/fig_curves.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig("../results/fig_curves.png", dpi=200, bbox_inches="tight")
    json.dump(store, open("../results/curves.json", "w"))


if __name__ == "__main__":
    main()
