"""What the jury sees (v2): all clean rare training images on which kNN editing and JUDEX disagree, summarized,
and random examples of each kind (CIFAR-100-LT with real CIFAR-100N noise, DINOv2, seed 10).

Sets: A = clean rare images removed by kNN editing (selected k) and kept by JUDEX; B = the reverse; both = removed
by both. For each set: size, forward and reverse 10-neighbourhood purity (clean labels), audience size (number of
reverse 10-neighbours) and the mean JUDEX externality. Figure: six random images of A, of B and of the corrupted
images that JUDEX removes. Output: ../results/v2/qual.json and ../paper/fig_qual.pdf.
"""
import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data2 import get_data2, LT_RARE_TIER
from datasets_cfg import build_lt
from methods2 import m_enn2
from pje import pje_jury, harm_flags
from common import knn, DEV
from bench2 import parse_spec

ROOT = os.path.join(os.path.expanduser("~"), "datasets", "dl_cifar100_bin", "cifar-100-binary")
SHORT = {"household_electrical_devices": "electrical devices", "large_man-made_outdoor_things": "outdoor structures",
         "large_natural_outdoor_scenes": "outdoor scenes", "large_omnivores_and_herbivores": "large herbivores",
         "non-insect_invertebrates": "invertebrates", "fruit_and_vegetables": "fruit & veg.", "household_furniture": "furniture"}


def names(fn):
    return [SHORT.get(l.strip(), l.strip()).replace("_", " ") for l in open(os.path.join(ROOT, fn)) if l.strip()]


def main(seed=10):
    sel = json.load(open("../results/v2/selected.json"))
    fine_names, coarse_names = names("fine_label_names.txt"), names("coarse_label_names.txt")
    raw = np.fromfile(os.path.join(ROOT, "train.bin"), dtype=np.uint8).reshape(-1, 3074)
    fine, coarse = raw[:, 1].astype(np.int64), raw[:, 0].astype(np.int64)
    imgs = raw[:, 2:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    idx, _, _ = build_lt(fine, coarse, np.random.default_rng(seed))
    D = get_data2("c100lt_real", "dinov2", seed)
    noisy = np.asarray(D["noisy"])
    tier = np.asarray(D["tier"])
    yn, yc = D["ytr"].numpy(), np.asarray(D["yclean"])
    _, kw = parse_spec(sel["enn@nat"])
    fl_enn, _ = m_enn2(dict(D, seed=seed), **kw)
    e = pje_jury(D["Ftr"], D["ytr"], ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3, seed=seed)[-1]
    fl_jx = harm_flags(e)
    ext = e["mean"].numpy()
    I, _ = knn(D["Ftr"], D["Ftr"], 10, exclude_diag=True)
    I = I.cpu().numpy()
    fwd = (yc[I] == yc[:, None]).mean(1)
    n = len(yc)
    rev_cnt = np.bincount(I.reshape(-1), minlength=n)
    rev_same = np.bincount(I.reshape(-1), weights=(yc[np.repeat(np.arange(n), 10)] == yc[I.reshape(-1)]).astype(float), minlength=n)
    rev = np.where(rev_cnt > 0, rev_same / np.maximum(rev_cnt, 1), np.nan)
    rare_clean = (~noisy) & (tier >= LT_RARE_TIER)
    sets = {"enn_only": rare_clean & fl_enn & ~fl_jx, "judex_only": rare_clean & fl_jx & ~fl_enn,
            "both": rare_clean & fl_enn & fl_jx, "neither": rare_clean & ~fl_enn & ~fl_jx}
    stats = {"rare_clean": int(rare_clean.sum())}
    for k, m in sets.items():
        stats[k] = dict(n=int(m.sum()), fwd_purity=float(np.nanmean(fwd[m])) if m.any() else None,
                        rev_purity=float(np.nanmean(rev[m])) if m.any() else None,
                        audience=float(rev_cnt[m].mean()) if m.any() else None, ext=float(ext[m].mean()) if m.any() else None)
    json.dump(stats, open("../results/v2/qual.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))
    rng = np.random.default_rng(0)
    rows = [("rare, correct:\nkept by JUDEX,\nremoved by ENN", np.where(sets["enn_only"])[0]),
            ("rare, correct:\nremoved by JUDEX,\nkept by ENN", np.where(sets["judex_only"])[0]),
            ("corrupted:\nremoved by JUDEX", np.where(noisy & fl_jx)[0])]
    plt.rcParams.update({"font.size": 6.5, "font.family": "serif", "pdf.fonttype": 42})   # 42: TrueType, not Type 3
    fig, axes = plt.subplots(3, 6, figsize=(7.16, 4.3))
    for r, (lab, pool) in enumerate(rows):
        pick = rng.choice(pool, size=min(6, len(pool)), replace=False) if len(pool) else []
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis("off") if len(pick) == 0 else None
        for ax, c in zip(axes[r], pick):
            ax.imshow(imgs[idx[c]], interpolation="nearest")
            if r < 2:
                t = f"{coarse_names[yn[c]]}\n({fine_names[fine[idx[c]]].replace('_', ' ')})"
            else:
                t = f"given: {coarse_names[yn[c]]}\ntrue: {coarse_names[yc[c]]}"
            ax.set_title(t, fontsize=5.8)
        axes[r, 0].set_ylabel(lab, fontsize=6)
        axes[r, 0].axis("on")
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])
    fig.tight_layout(pad=0.25, h_pad=1.2)
    fig.savefig("../paper/fig_qual.pdf", bbox_inches="tight", metadata={"CreationDate": None})


if __name__ == "__main__":
    main()
