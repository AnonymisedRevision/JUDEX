"""Iterated cleaning (Section 4.5): run JUDEX on the training set, remove the examples with negative
externality, run JUDEX again on what is left, and so on for four rounds. Reports, per round, the share of the
original training set removed so far, the share of clean, clean head and clean rare examples removed, noise
recall, and the test-half accuracy of the 1-NN, linear-probe and regularized-MLP learners.
Output: ../results/v2/iterated.jsonl
"""
import argparse
import json
import numpy as np
import torch
from data2 import get_data2, LT_RARE_TIER
from pje import pje_jury, harm_flags
from bench2 import evaluate_learners


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c100lt_real")
    ap.add_argument("--feat", default="dinov2")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()
    D = get_data2(args.data, args.feat, args.seed)
    noisy = np.asarray(D["noisy"], bool)
    tier = D["tier"]
    keep = np.ones(len(noisy), bool)
    for r in range(args.rounds + 1):
        rec = dict(data=args.data, feat=args.feat, seed=args.seed, round=r, removed=float(1 - keep.mean()),
                   recall=float((~keep)[noisy].mean()), clean_removed=float((~keep)[~noisy].mean()))
        if tier is not None:
            rec["head_clean_removed"] = float((~keep)[(~noisy) & (tier == 0)].mean())
            rec["tail_clean_removed"] = float((~keep)[(~noisy) & (tier >= LT_RARE_TIER)].mean())
        rec.update(evaluate_learners(D, torch.as_tensor(keep), ["nn1", "lin", "mlpr"], args.seed))
        with open("../results/v2/iterated.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if not k.endswith("tiers")}, flush=True)
        if r == args.rounds:
            break
        idx = np.where(keep)[0]
        e = pje_jury(D["Ftr"][idx], D["ytr"][idx], ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3,
                     seed=args.seed + 100 * r)[-1]
        fl = harm_flags(e)
        keep[idx[fl]] = False


if __name__ == "__main__":
    main()
