"""Main benchmark runner: cleaning methods x downstream learners on embedding benchmarks.

Example: python bench.py --data c100lt_sym0.2 --feat dinov2 --seeds 0 1 2 --methods none oracle enn pjx
Results are appended as JSON lines to --out.
"""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from common import DEV, knn_predict, train_logreg, logreg_proba, detection_metrics
from datasets_cfg import get_data
from methods import METHODS, top_frac


def train_mlp(X, y, C, epochs=150, hidden=1024, seed=0, bs=512):
    torch.manual_seed(seed)
    X = X.to(DEV, torch.float32); y = y.to(DEV)
    m = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                      nn.Linear(hidden, C)).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    n = len(y)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            loss = Fn.cross_entropy(m(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


def evaluate_learners(D, keep, learners, seed):
    Fk, yk = D["Ftr"][keep], D["ytr"][keep]
    yte = torch.as_tensor(D["yte"])
    out = {}
    for L in learners:
        if L == "nn1":
            pred = knn_predict(Fk, yk, D["Fte"], 1, D["C"])
        elif L == "knn10":
            pred = knn_predict(Fk, yk, D["Fte"], 10, D["C"])
        elif L == "lin":
            pred = logreg_proba(train_logreg(Fk, yk, D["C"], wd=1e-4), D["Fte"]).argmax(1)
        elif L == "mlp":
            m = train_mlp(Fk, yk, D["C"], seed=seed)
            with torch.no_grad():
                pred = m(D["Fte"].to(DEV)).argmax(1).cpu()
        else:
            raise ValueError(L)
        corr = (pred == yte).float().numpy()
        out[L] = float(corr.mean())
        if D["tier_te"] is not None:
            out[L + "_tiers"] = [float(corr[D["tier_te"] == t].mean()) for t in range(int(D["tier_te"].max()) + 1)]
            out[L + "_tail"] = float(corr[D["tier_te"] >= 3].mean())
    return out


def make_method(spec):
    """'pjx:lam=1' -> callable with those keyword arguments."""
    if ":" not in spec:
        return METHODS[spec]
    base, args = spec.split(":", 1)
    kw = {}
    for a in args.split(","):
        key, val = a.split("=")
        kw[key] = int(val) if key in ("k", "M", "B", "rounds") else float(val)
    f = METHODS[base]
    return lambda ctx: f(ctx, **kw)


def safe_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feat", default="dinov2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--learners", nargs="+", default=["nn1", "mlp"])
    ap.add_argument("--rate_eval", nargs="*", default=[], help="methods also evaluated at the oracle rate")
    ap.add_argument("--out", default="../results/bench.jsonl")
    args = ap.parse_args()
    for seed in args.seeds:
        D = get_data(args.data, args.feat, seed)
        noisy = np.asarray(D["noisy"])
        ctx = dict(D, seed=seed, rate=float(noisy.mean()))
        tier = None if D["tier"] is None else np.asarray(D["tier"])
        print(f"== {args.data} {args.feat} seed={seed} n={len(noisy)} noise={noisy.mean():.3f}", flush=True)
        for name in args.methods:
            t0 = time.time()
            fl, sc = make_method(name)(ctx)
            fl = np.asarray(fl, bool); sc = np.asarray(sc, float)
            dt = time.time() - t0
            variants = [(name, fl)]
            if name in args.rate_eval:
                variants.append((name + "@rate", top_frac(sc, ctx["rate"])))
            for vname, vfl in variants:
                det = detection_metrics(vfl, noisy)
                rec = dict(data=args.data, feat=args.feat, seed=seed, method=vname, time=dt, **det)
                rec["auroc"] = safe_auc(noisy, sc)
                if tier is not None:
                    rec["tail_clean_removed"] = float(vfl[(~noisy) & (tier >= 3)].mean())
                    rec["head_clean_removed"] = float(vfl[(~noisy) & (tier == 0)].mean())
                    sel = noisy | ((~noisy) & (tier >= 3))
                    rec["auroc_tail"] = safe_auc(noisy[sel], sc[sel])
                rec.update(evaluate_learners(D, torch.as_tensor(~vfl), args.learners, seed))
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                msg = " ".join(f"{L}={rec[L]:.4f}" + (f"(tail {rec[L + '_tail']:.3f})" if L + "_tail" in rec else "")
                               for L in args.learners)
                extra = f" tailRm={rec['tail_clean_removed']:.3f} aucT={rec['auroc_tail']:.3f}" if tier is not None else ""
                print(f"  {vname:14s} rm={det['removed']:6d} P={det['precision']:.3f} R={det['recall']:.3f} "
                      f"F1={det['f1']:.3f} auc={rec['auroc']:.3f}{extra} t={dt:6.1f}s | {msg}", flush=True)


if __name__ == "__main__":
    main()
