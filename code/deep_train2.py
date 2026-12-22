"""End-to-end check (v2): a ResNet-18 trained from scratch on the raw images of the cleaned training set.

Cleaning decisions are computed on frozen DINOv2 embeddings (data2.get_data2); the network never sees the
embeddings. Accuracy is reported on the test half of the CIFAR-100 test set (balanced, in-distribution
reweighted, per tier and on the rare tiers).
Usage: python deep_train2.py --data c100lt_real --seeds 10 11 12 --methods none oracle judex ...
"""
import argparse
import json
import os
import time
import numpy as np
import torch
from data2 import get_data2, split_half, LT_RARE_TIER
from datasets_cfg import build_lt
from deep_train import train_eval
from bench2 import parse_spec
from methods2 import METHODS2

HOME = os.path.expanduser("~")


def raw_lt(seed):
    """Raw CIFAR-100 images aligned with get_data2's long-tailed training order, and the test half."""
    rng = np.random.default_rng(seed)
    root = os.path.join(HOME, "datasets", "dl_cifar100_bin", "cifar-100-binary")
    raw = np.fromfile(os.path.join(root, "train.bin"), dtype=np.uint8).reshape(-1, 3074)
    fine, coarse = raw[:, 1].astype(np.int64), raw[:, 0].astype(np.int64)
    img = raw[:, 2:].reshape(-1, 3, 32, 32)
    idx, _, _ = build_lt(fine, coarse, rng)          # the same first use of the RNG as get_data2
    te = np.fromfile(os.path.join(root, "test.bin"), dtype=np.uint8).reshape(-1, 3074)
    _, te_idx = split_half(te[:, 1].astype(np.int64))
    return img[idx], te[te_idx, 2:].reshape(-1, 3, 32, 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c100lt_real")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[10])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", default="../results/v2/deep.jsonl")
    args = ap.parse_args()
    for seed in args.seeds:
        D = get_data2(args.data, "dinov2", seed)
        Xtr, Xte = raw_lt(seed)
        assert len(Xtr) == len(D["ytr"]) and len(Xte) == len(D["yte"])
        ctx = dict(D, seed=seed)
        yte = np.asarray(D["yte"])
        for spec in args.methods:
            base, kw = parse_spec(spec)
            fl, _ = METHODS2[base](ctx, **kw)
            fl = np.asarray(fl, bool)
            t0 = time.time()
            pred = train_eval(Xtr[~fl], D["ytr"].numpy()[~fl], Xte, yte, D["C"], args.epochs, seed)
            corr = (pred == yte).astype(float)
            w = D["w_te"]
            tier = D["tier_te"]
            rec = dict(data=args.data, seed=seed, method=spec, epochs=args.epochs, removed=int(fl.sum()),
                       acc=float(corr.mean()), acc_ind=float((corr * w).sum() / w.sum()),
                       tiers=[float(corr[tier == t].mean()) for t in range(5)],
                       rare=float(corr[tier >= LT_RARE_TIER].mean()), time=time.time() - t0)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
