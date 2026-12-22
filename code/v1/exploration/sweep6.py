"""Multi-resolution externality and coalition design, with self-consistent jury (3 rounds)."""
import argparse
import numpy as np
import torch
from common import detection_metrics
from datasets_cfg import get_data
from bench import evaluate_learners
from pje import pje_jury, harm_flags
from methods import m_enn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c10n_worst")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    D = get_data(args.data, "dinov2", args.seed)
    noisy = np.asarray(D["noisy"])
    tier = D["tier"]
    print(f"== {args.data} n={len(noisy)} noise={noisy.mean():.3f}", flush=True)

    def report(name, fl):
        det = detection_metrics(fl, noisy)
        ev = evaluate_learners(D, torch.as_tensor(~fl), ["nn1", "mlp"], args.seed)
        tail = f" tailRm={fl[(~noisy) & (tier >= 3)].mean():.3f}" if tier is not None else ""
        print(f"  {name:30s} rm={det['removed']:6d} P={det['precision']:.3f} R={det['recall']:.3f}{tail} | "
              f"nn1={ev['nn1']:.4f} mlp={ev['mlp']:.4f}", flush=True)

    configs = [
        ("k10 p.2-.8", (10,), (0.2, 0.8)),
        ("k1 p.2-.8", (1,), (0.2, 0.8)),
        ("k3 p.2-.8", (3,), (0.2, 0.8)),
        ("k3,10,30 p.2-.8", (3, 10, 30), (0.2, 0.8)),
        ("k1,3,10 p.2-.8", (1, 3, 10), (0.2, 0.8)),
        ("k10 p.1-.5", (10,), (0.1, 0.5)),
        ("k3,10,30 p.1-.5", (3, 10, 30), (0.1, 0.5)),
    ]
    for name, ks, p in configs:
        hist = pje_jury(D["Ftr"], D["ytr"], ks=ks, p=p, M=32, rounds=3, seed=args.seed)
        report(name + " R3", harm_flags(hist[-1]))


if __name__ == "__main__":
    main()
