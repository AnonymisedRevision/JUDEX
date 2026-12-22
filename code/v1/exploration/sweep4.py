"""Trusted judges and kernel-weighted externality."""
import argparse
import numpy as np
import torch
from pilot_lt import student_knn
from pje import externality_knn, externality_kernel, harm_flags
from sweep3 import setup, evaluate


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
    for pname, p in (("p.5", 0.5), ("pU", (0.2, 0.8))):
        e1 = externality_knn(Ftr, ytr, k=10, p=p, M=32, seed=args.seed)
        print(f"  {'BZ ' + pname:22s}", E(harm_flags(e1)), flush=True)
        w = (e1["mean"] >= 0).float()
        e2 = externality_knn(Ftr, ytr, k=10, p=p, M=32, seed=args.seed + 7, judge_w=w)
        print(f"  {'BZ trusted ' + pname:22s}", E(harm_flags(e2)), flush=True)
    for tau in (0.02, 0.05):
        e1 = externality_kernel(Ftr, ytr, k=10, p=(0.2, 0.8), M=32, seed=args.seed, tau=tau)
        print(f"  {'kernel tau' + str(tau):22s}", E(harm_flags(e1)), flush=True)
        w = (e1["mean"] >= 0).float()
        e2 = externality_kernel(Ftr, ytr, k=10, p=(0.2, 0.8), M=32, seed=args.seed + 7, tau=tau, judge_w=w)
        print(f"  {'kernel trusted ' + str(tau):22s}", E(harm_flags(e2)), flush=True)


if __name__ == "__main__":
    main()
