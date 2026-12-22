"""Judge-panel refinement rounds and neighbourhood size for PJE."""
import argparse
import numpy as np
import torch
from common import detection_metrics
from datasets_cfg import get_data
from bench import evaluate_learners
from pje import externality_knn, harm_flags
from methods import m_enn


def pje_rounds(D, k, p, M, rounds, seed, soft=False):
    w = None
    out = []
    for r in range(rounds):
        e = externality_knn(D["Ftr"], D["ytr"], k=k, p=p, M=M, seed=seed + 7 * r, judge_w=w)
        out.append(e)
        if soft:
            z = e["mean"] / (e["sd"] / e["cnt"].clamp(min=1).sqrt() + 1e-6)
            w = torch.sigmoid(z)
        else:
            w = (e["mean"] >= 0).float()
    return out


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
        print(f"  {name:28s} rm={det['removed']:6d} P={det['precision']:.3f} R={det['recall']:.3f}{tail} | "
              f"nn1={ev['nn1']:.4f} mlp={ev['mlp']:.4f}", flush=True)

    report("enn k10", m_enn(D, 10))
    for k in (5, 10, 20):
        es = pje_rounds(D, k, (0.2, 0.8), 32, 4, args.seed)
        for r, e in enumerate(es):
            report(f"pje k{k} round{r + 1}", harm_flags(e))
    es = pje_rounds(D, 10, (0.2, 0.8), 32, 4, args.seed, soft=True)
    for r, e in enumerate(es):
        report(f"pje k10 soft round{r + 1}", harm_flags(e))


if __name__ == "__main__":
    main()
