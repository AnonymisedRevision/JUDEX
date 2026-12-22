"""Robustness sweep: seeds x noise rate x features for fit vs externality cleaning."""
import argparse
import json
import numpy as np
import torch
from common import DEV, load_feats, inject_noise, knn_predict, detection_metrics
from pilot_lt import build_lt, student_knn, teacher_knn_soft
from sweep_k import teacher_banzhaf
from diag_lt import train_mlp


def run(model, rate, seed, ps=(0.3, 0.5, 0.7), k=10):
    rng = np.random.default_rng(seed)
    d = load_feats("cifar100", model)
    ftr_all, fine_tr, coarse_tr = d["ftr"].float(), d["ytr"].numpy(), d["ctr"].numpy()
    fte, fine_te, coarse_te = d["fte"].float(), d["yte"].numpy(), d["cte"].numpy()
    idx, tier, tof = build_lt(fine_tr, coarse_tr, rng)
    Ftr = ftr_all[idx]; yclean = coarse_tr[idx]; C = 20
    ynoisy, noisy = inject_noise(yclean, C, rate, "sym", rng)
    ytr = torch.as_tensor(ynoisy)
    tier_te = np.array([tof[int(f)] for f in fine_te]); yte = torch.as_tensor(coarse_te)
    flags = {"none": np.zeros(len(ytr), bool), "oracle": noisy}
    agree, ok = student_knn(Ftr, ytr, k, C)
    flags["student"] = ~ok.numpy()
    t, _ = teacher_knn_soft(Ftr, ytr, k)
    flags["teacherLOO"] = (t < 0).numpy()
    for p in ps:
        tb = teacher_banzhaf(Ftr, ytr, k, p=p, M=32, seed=seed)
        flags[f"teacherBZ_p{p}"] = (tb < 0).numpy()
    out = {}
    for name, fl in flags.items():
        keep = torch.as_tensor(~fl)
        Fk, yk = Ftr[keep], ytr[keep]
        p1 = knn_predict(Fk, yk, fte, 1, C)
        m = train_mlp(Fk, yk, C, epochs=150, seed=seed)
        with torch.no_grad():
            pm = m(fte.to(DEV)).argmax(1).cpu()
        r1 = (p1 == yte).float().numpy(); rm = (pm == yte).float().numpy()
        det = detection_metrics(fl, noisy)
        out[name] = dict(R=det["recall"], P=det["precision"], tailRm=float(fl[(~noisy) & (tier >= 3)].mean()),
                         nn1=float(r1.mean()), nn1_tail=float(r1[tier_te >= 3].mean()),
                         mlp=float(rm.mean()), mlp_tail=float(rm[tier_te >= 3].mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    allres = {}
    for model in ("dinov2", "clip"):
        for rate in (0.2, 0.4):
            for seed in range(args.seeds):
                key = f"{model}_{rate}_{seed}"
                allres[key] = run(model, rate, seed)
                print("==", key, flush=True)
                for nm, r in allres[key].items():
                    print(f"  {nm:16s} R={r['R']:.3f} P={r['P']:.3f} tailRm={r['tailRm']:.3f} | 1NN={r['nn1']:.4f} "
                          f"tail={r['nn1_tail']:.3f} | MLP={r['mlp']:.4f} tail={r['mlp_tail']:.3f}", flush=True)
    with open("../results/sweep2.json", "w") as f:
        json.dump(allres, f, indent=1)


if __name__ == "__main__":
    main()
