"""Qualitative figure: rare correct images removed by kNN editing but kept by JUDEX, and corrupted images
removed by JUDEX (CIFAR-100-LT with real CIFAR-100N superclass noise, DINOv2, seed 0)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datasets_cfg import get_data, build_lt
from methods import m_enn
from pje import pje_jury, harm_flags

ROOT = os.path.join(os.path.expanduser("~"), "datasets", "dl_cifar100_bin", "cifar-100-binary")


SHORT = {"household_electrical_devices": "electrical devices", "large_man-made_outdoor_things": "outdoor structures",
         "large_natural_outdoor_scenes": "outdoor scenes", "large_omnivores_and_herbivores": "large herbivores",
         "non-insect_invertebrates": "invertebrates", "fruit_and_vegetables": "fruit & veg.", "household_furniture": "furniture"}


def names(fn):
    return [SHORT.get(l.strip(), l.strip()).replace("_", " ") for l in open(os.path.join(ROOT, fn)) if l.strip()]


def main(seed=0):
    fine_names, coarse_names = names("fine_label_names.txt"), names("coarse_label_names.txt")
    raw = np.fromfile(os.path.join(ROOT, "train.bin"), dtype=np.uint8).reshape(-1, 3074)
    fine, coarse = raw[:, 1].astype(np.int64), raw[:, 0].astype(np.int64)
    imgs = raw[:, 2:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    rng = np.random.default_rng(seed)
    idx, tier, _ = build_lt(fine, coarse, rng)
    D = get_data("c100lt_real", "dinov2", seed)
    noisy = np.asarray(D["noisy"]); yn = D["ytr"].numpy(); yc = np.asarray(D["yclean"])
    fl_enn, _ = m_enn(dict(D, seed=seed), k=10)
    e = pje_jury(D["Ftr"], D["ytr"], ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3, seed=seed)[-1]
    fl_pjx = harm_flags(e); ext = e["mean"].numpy()
    # rare clean examples removed by ENN, kept by JUDEX (largest positive externality first)
    cand = np.where((~noisy) & (tier >= 3) & fl_enn & (~fl_pjx))[0]
    cand = cand[np.argsort(-ext[cand])]
    picked, seen = [], set()
    for c in cand:
        f = fine[idx[c]]
        if f not in seen:
            picked.append(c); seen.add(f)
        if len(picked) == 6:
            break
    # corrupted examples removed by JUDEX (most negative externality)
    bad = np.where(noisy & fl_pjx)[0]
    bad = bad[np.argsort(ext[bad])][:6]
    plt.rcParams.update({"font.size": 6.5, "font.family": "serif"})
    fig, axes = plt.subplots(2, 6, figsize=(7.16, 2.95))
    for ax, c in zip(axes[0], picked):
        ax.imshow(imgs[idx[c]], interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{coarse_names[yn[c]].replace('_', ' ')}\n({fine_names[fine[idx[c]]].replace('_', ' ')})", fontsize=6)
    for ax, c in zip(axes[1], bad):
        ax.imshow(imgs[idx[c]], interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"given: {coarse_names[yn[c]].replace('_', ' ')}\ntrue: {coarse_names[yc[c]].replace('_', ' ')}", fontsize=6)
    axes[0, 0].set_ylabel("rare, correct:\nkept by JUDEX,\nremoved by ENN", fontsize=6)
    axes[1, 0].set_ylabel("corrupted:\nremoved by\nJUDEX", fontsize=6)
    fig.tight_layout(pad=0.25, h_pad=1.4)
    fig.savefig("../paper/fig_qual.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig("../results/fig_qual.png", dpi=200, bbox_inches="tight")
    print("rare kept by JUDEX but removed by ENN:", len(cand), "| clean rare total:", int(((~noisy) & (tier >= 3)).sum()))


if __name__ == "__main__":
    main()
