"""Variants of peer-judged externality cleaning: harm-test threshold, p-mixture, iterated re-entry."""
import argparse
import numpy as np
import torch
from common import DEV, load_feats, inject_noise, knn_predict, detection_metrics
from pilot_lt import build_lt, student_knn
from diag_lt import train_mlp
from pje import externality_knn, harm_flags, pje_clean


def setup(model, rate, seed):
    rng = np.random.default_rng(seed)
    d = load_feats("cifar100", model)
    ftr_all, fine_tr, coarse_tr = d["ftr"].float(), d["ytr"].numpy(), d["ctr"].numpy()
    fte, fine_te, coarse_te = d["fte"].float(), d["yte"].numpy(), d["cte"].numpy()
    idx, tier, tof = build_lt(fine_tr, coarse_tr, rng)
    Ftr = ftr_all[idx]; yclean = coarse_tr[idx]
    ynoisy, noisy = inject_noise(yclean, 20, rate, "sym", rng)
    tier_te = np.array([tof[int(f)] for f in fine_te])
    return Ftr, torch.as_tensor(ynoisy), noisy, tier, fte, torch.as_tensor(coarse_te), tier_te


def evaluate(fl, Ftr, ytr, noisy, tier, fte, yte, tier_te, seed, C=20):
    keep = torch.as_tensor(~fl)
    Fk, yk = Ftr[keep], ytr[keep]
    p1 = knn_predict(Fk, yk, fte, 1, C)
    m = train_mlp(Fk, yk, C, epochs=150, seed=seed)
    with torch.no_grad():
        pm = m(fte.to(DEV)).argmax(1).cpu()
    r1 = (p1 == yte).float().numpy(); rm = (pm == yte).float().numpy()
    det = detection_metrics(fl, noisy)
    return (f"R={det['recall']:.3f} P={det['precision']:.3f} tailRm={fl[(~noisy) & (tier >= 3)].mean():.3f} | "
            f"1NN={r1.mean():.4f} tail={r1[tier_te >= 3].mean():.3f} | MLP={rm.mean():.4f} tail={rm[tier_te >= 3].mean():.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov2")
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    Ftr, ytr, noisy, tier, fte, yte, tier_te = setup(args.model, args.rate, args.seed)
    print(f"== {args.model} rate={args.rate} seed={args.seed}", flush=True)
    E = lambda fl: evaluate(fl, Ftr, ytr, noisy, tier, fte, yte, tier_te, args.seed)
    _, ok = student_knn(Ftr, ytr, 10, 20)
    print(f"  {'student':22s}", E(~ok.numpy()), flush=True)
    ext = externality_knn(Ftr, ytr, k=10, p=0.5, M=32, seed=args.seed)
    for lam in (0.0, 1.0, 2.0, 3.0):
        print(f"  {'BZ p.5 lam' + str(lam):22s}", E(harm_flags(ext, lam)), flush=True)
    ext = externality_knn(Ftr, ytr, k=10, p=(0.2, 0.8), M=32, seed=args.seed)
    print(f"  {'BZ p~U(.2,.8)':22s}", E(harm_flags(ext, 0.0)), flush=True)
    for judges in ("all", "D"):
        fl, _, hist = pje_clean(Ftr, ytr, k=10, p=0.5, M=32, seed=args.seed, rounds=4, judges=judges)
        print(f"  {'iter judges=' + judges:22s}", E(fl), "hist", hist, flush=True)


if __name__ == "__main__":
    main()
