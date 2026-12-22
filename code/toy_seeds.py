"""Robustness of the 2-D illustration (Fig. 1) over data seeds and coalition seeds.

For each data seed of toy2d.make_data and each coalition seed, report the noise recall and the number of rare
points (of 8) removed by JUDEX, kNN editing (ENN, k = 10) and the reverse-kNN agreement rule (k = 10) without
and with jury refinement. Output: ../results/v2/toy_seeds.json
"""
import json
import numpy as np
import torch
from toy2d import make_data, lift
from methods2 import m_enn2, m_rknn
from pje import pje_jury, harm_flags


def main():
    rows = []
    for ds in range(1, 21):
        X, y, yn, group = make_data(seed=ds)
        F = lift(X)
        noisy = yn != y
        ctx = dict(Ftr=F, ytr=torch.as_tensor(yn), C=2, seed=0, noisy=noisy)
        res = {}
        fl, _ = m_enn2(ctx, k=10)
        res["enn"] = fl
        fl, _ = m_rknn(ctx, k=10)
        res["rknn"] = fl
        fl, _ = m_rknn(ctx, k=10, rounds=3)
        res["rknn_ref"] = fl
        for cs in range(3):
            e = pje_jury(F, torch.as_tensor(yn), ks=(3, 10, 30), p=(0.2, 0.8), M=64, rounds=3, seed=cs)[-1]
            res[f"judex_c{cs}"] = harm_flags(e)
        for k, fl in res.items():
            rows.append(dict(data_seed=ds, method=k, recall=float(fl[noisy].mean()),
                             clean_removed=float(fl[~noisy].mean()), rare_removed=int(fl[group == 1].sum()),
                             rare_groups_wiped=int(sum(fl[(group == 1)][g * 4:(g + 1) * 4].all() for g in range(2)))))
    json.dump(rows, open("../results/v2/toy_seeds.json", "w"), indent=0)
    summ = {}
    for r in rows:
        m = r["method"] if not r["method"].startswith("judex") else "judex"
        s = summ.setdefault(m, dict(recall=[], rare=0, wiped=0, n=0, seed1=None))
        s["recall"].append(r["recall"])
        s["rare"] += r["rare_removed"]
        s["wiped"] += r["rare_groups_wiped"]
        s["n"] += 1
    for m, s in summ.items():
        print(f"{m:9s} runs={s['n']:3d} mean recall={np.mean(s['recall']):.3f} rare removed (total over runs)={s['rare']:4d}"
              f" ({s['rare'] / s['n']:.2f} per run of 8) whole rare groups removed={s['wiped']}")
    for r in rows:
        if r["data_seed"] == 1:
            print("seed 1:", r)


if __name__ == "__main__":
    main()
