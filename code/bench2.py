"""Runner of the revised evaluation (v2): cleaning methods x downstream learners.

Every cleaned training set trains four learners on the frozen embeddings: 1-NN (nn1), a linear probe
(lin, L2-regularized logistic regression), the interpolating MLP of v1 (mlp, 150 epochs, no
regularization) and a regularized MLP (mlpr: dropout 0.5, weight decay 0.05, 20 epochs). Accuracy is
measured on the validation half of the test set (used for tuning) and, unless --no_test is given, on the
test half (used for reporting). Long-tailed benchmarks also report in-distribution accuracy (test examples
reweighted to the training frequencies of their subclasses), per-tier accuracy and the rare-tier accuracy.

Example: python bench2.py --data c100lt_real --feat dinov2 --seeds 10 --methods none oracle judex enn:k=30
         --eta judex --out ../results/v2/main.jsonl
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score
from common import DEV, knn_predict, train_logreg, logreg_proba
from bench import train_mlp as _train_mlp_v1


class _tf32:
    """TF32 matmuls inside MLP training only (never for neighbour search: the lifted tabular features have
    cosine similarities close to one, whose ranking needs full fp32 precision)."""
    def __enter__(self):
        self.old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True

    def __exit__(self, *a):
        torch.backends.cuda.matmul.allow_tf32 = self.old


def train_mlp(X, y, C, seed=0):
    """The interpolating MLP of v1 (two hidden layers of 1,024 units, Adam 1e-3, batch 512, 150 epochs)."""
    with _tf32():
        return _train_mlp_v1(X, y, C, seed=seed)
from data2 import get_data2, LT_RARE_TIER
from methods import top_frac
from methods2 import METHODS2

RECALLS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def train_mlpr(X, y, C, epochs=20, hidden=1024, seed=0, bs=512, wd=0.05, drop=0.5, lr=1e-3):
    """Regularized MLP: dropout, decoupled weight decay (AdamW), short cosine schedule."""
    torch.manual_seed(seed)
    X = X.to(DEV, torch.float32)
    y = y.to(DEV)
    m = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, hidden),
                      nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, C)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    n = len(y)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((n + bs - 1) // bs))
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            loss = Fn.cross_entropy(m(X[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    m.eval()
    return m


@torch.no_grad()
def _mlp_pred(m, X):
    return torch.cat([m(X[s:s + 8192].to(DEV, torch.float32)).argmax(1).cpu() for s in range(0, len(X), 8192)]).numpy()


def evaluate_learners(D, keep, learners, seed, test=True):
    Fk, yk = D["Ftr"][keep], D["ytr"][keep]
    C = D["C"]
    # the validation half without the images of the privileged clean pool (those may act as jurors)
    va = np.setdiff1d(np.arange(len(D["yva"])), D["priv_dep"])
    sub = lambda a: None if a is None else (a[va] if not torch.is_tensor(a) else a[torch.as_tensor(va)])
    splits = [("va", sub(D["Fva"]), sub(np.asarray(D["yva"])), sub(D["tier_va"]), sub(D["w_va"]))]
    if test:
        splits.append(("te", D["Fte"], D["yte"], D["tier_te"], D["w_te"]))
    out = {}
    for L in learners:
        if L == "nn1":
            preds = [knn_predict(Fk, yk, Fs, 1, C).numpy() for _, Fs, _, _, _ in splits]
        elif L == "lin":
            if len(yk) * C > 5e7:   # full-batch logits would not fit in GPU memory (AlleNoise)
                from common import train_logreg_sgd
                Wb = train_logreg_sgd(Fk, yk, C, seed=seed)
            else:
                Wb = train_logreg(Fk, yk, C, wd=1e-4)
            preds = [logreg_proba(Wb, Fs).argmax(1).numpy() for _, Fs, _, _, _ in splits]
        elif L == "mlp":
            m = train_mlp(Fk, yk, C, seed=seed)
            preds = [_mlp_pred(m, Fs) for _, Fs, _, _, _ in splits]
        elif L == "mlpr":
            with _tf32():
                m = train_mlpr(Fk, yk, C, seed=seed)
            preds = [_mlp_pred(m, Fs) for _, Fs, _, _, _ in splits]
        else:
            raise ValueError(L)
        for (sp, _, ys, tier, w), pred in zip(splits, preds):
            corr = (pred == np.asarray(ys)).astype(float)
            out[f"{L}_{sp}"] = float(corr.mean())
            if w is not None:
                out[f"{L}_{sp}_ind"] = float((corr * w).sum() / w.sum())
            if tier is not None:
                out[f"{L}_{sp}_rare"] = float(corr[tier >= LT_RARE_TIER].mean())
                if sp == "te":
                    out[f"{L}_te_tiers"] = [float(corr[tier == t].mean()) for t in range(int(tier.max()) + 1)]
    return out


def safe_auc(y, s):
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(s, float)))


def detection(fl, sc, D, seed):
    """Detection metrics against the corrupted examples, tail and head erosion, and threshold-free curves
    (tail and head erosion at fixed recall levels of the score ranking; random tie-breaking)."""
    noisy = np.asarray(D["noisy"], bool)
    if "verified" in D:                       # Food-101N: metrics on the verified subset only
        sel = np.asarray(D["verified"]) >= 0
    else:
        sel = np.ones(len(noisy), bool)
    fs, ns, ss = fl[sel], noisy[sel], sc[sel]
    tp = (fs & ns).sum()
    rec = dict(removed=int(fl.sum()), removed_frac=float(fl.mean()), precision=float(tp / max(fs.sum(), 1)),
               recall=float(tp / max(ns.sum(), 1)))
    rec["f1"] = float(2 * rec["precision"] * rec["recall"] / max(rec["precision"] + rec["recall"], 1e-12))
    rec["auroc"] = safe_auc(ns, ss)
    tier = D["tier"]
    if tier is not None:
        tier = np.asarray(tier)
        rare_c = (~noisy) & (tier >= LT_RARE_TIER)
        head_c = (~noisy) & (tier == 0)
        rec["tail_clean_removed"] = float(fl[rare_c].mean())
        rec["head_clean_removed"] = float(fl[head_c].mean())
        rec["clean_removed"] = float(fl[~noisy].mean())
        s2 = noisy | rare_c
        rec["auroc_tail"] = safe_auc(noisy[s2], sc[s2])
        # threshold-free: order by score (random tie-breaking), recall-indexed erosion
        rng = np.random.default_rng(seed + 12345)
        order = np.lexsort((rng.random(len(sc)), -sc))
        cn = np.cumsum(noisy[order]) / max(noisy.sum(), 1)
        cr = np.cumsum(rare_c[order]) / max(rare_c.sum(), 1)
        ch = np.cumsum(head_c[order]) / max(head_c.sum(), 1)
        te_r, he_r = [], []
        for r in RECALLS:
            b = int(np.searchsorted(cn, r - 1e-12))
            b = min(b, len(cn) - 1)
            te_r.append(float(cr[b]))
            he_r.append(float(ch[b]))
        rec["te_at_recall"] = te_r
        rec["he_at_recall"] = he_r
        curve = []
        for r in GRID:
            b = min(int(np.searchsorted(cn, r - 1e-12)), len(cn) - 1)
            curve.append(round(float(cr[b]), 4))
        rec["curve_te"] = curve
    return rec


def parse_spec(spec):
    if ":" not in spec:
        return spec, {}
    base, args = spec.split(":", 1)
    kw = {}
    for a in args.split(","):
        key, val = a.split("=")
        kw[key] = int(val) if val.lstrip("-").isdigit() else float(val)
    return base, kw


def _score_splits(D, pred_by_split, L, out, test):
    splits = _splits(D, test)
    for (sp, _, ys, tier, w), pred in zip(splits, pred_by_split):
        corr = (pred == np.asarray(ys)).astype(float)
        out[f"{L}_{sp}"] = float(corr.mean())
        if w is not None:
            out[f"{L}_{sp}_ind"] = float((corr * w).sum() / w.sum())
        if tier is not None:
            out[f"{L}_{sp}_rare"] = float(corr[tier >= LT_RARE_TIER].mean())
            if sp == "te":
                out[f"{L}_te_tiers"] = [float(corr[tier == t].mean()) for t in range(int(tier.max()) + 1)]


def _splits(D, test):
    va = np.setdiff1d(np.arange(len(D["yva"])), D["priv_dep"])
    sub = lambda a: None if a is None else (a[va] if not torch.is_tensor(a) else a[torch.as_tensor(va)])
    splits = [("va", sub(D["Fva"]), sub(np.asarray(D["yva"])), sub(D["tier_va"]), sub(D["w_va"]))]
    if test:
        splits.append(("te", D["Fte"], D["yte"], D["tier_te"], D["w_te"]))
    return splits


def evaluate_batched(D, keeps, learners, seed, test=True):
    """Learner accuracies for many cleaned sets: 1-NN and the linear probe one by one, the two MLPs trained
    together (batched_mlp.train_mlps)."""
    from batched_mlp import train_mlps, predict_mlps
    outs = [dict() for _ in keeps]
    splits = _splits(D, test)
    for L in learners:
        if L in ("nn1", "lin"):
            for o, k in zip(outs, keeps):
                o.update(evaluate_learners(D, torch.as_tensor(k), [L], seed, test))
            continue
        kw = dict(epochs=150) if L == "mlp" else dict(epochs=20, wd=0.05, drop=0.5, cosine=True)
        G = 32 if D["C"] <= 200 else 6
        for g0 in range(0, len(keeps), G):
            grp = keeps[g0:g0 + G]
            with _tf32():
                P = train_mlps(D["Ftr"], D["ytr"], D["C"], grp, seed=seed + g0, **kw)
            preds = [predict_mlps(P, Fs) for _, Fs, _, _, _ in splits]
            del P
            torch.cuda.empty_cache()
            for i in range(len(grp)):
                _score_splits(D, [p[i] for p in preds], L, outs[g0 + i], test)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feat", default="dinov2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[10])
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--eta", nargs="*", default=[], help="specs also evaluated at the true-noise-rate budget")
    ap.add_argument("--learners", nargs="+", default=["nn1", "lin", "mlp", "mlpr"])
    ap.add_argument("--no_test", action="store_true", help="tuning run: never evaluate on the test half")
    ap.add_argument("--sequential", action="store_true", help="train the MLPs one by one (as in the tuning runs)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for seed in args.seeds:
        D = get_data2(args.data, args.feat, seed)
        ctx = dict(D, seed=seed)
        print(f"== {args.data} {args.feat} seed={seed} n={len(D['yclean'])} rate={D['rate']:.3f}", flush=True)
        recs, keeps = [], []
        for spec in args.methods:
            base, kw = parse_spec(spec)
            t0 = time.time()
            ctx.pop("_audience", None)
            fl, sc = METHODS2[base](ctx, **kw)
            dt = time.time() - t0
            fl = np.asarray(fl, bool)
            sc = np.asarray(sc, float)
            variants = [("nat", fl)]
            if spec in args.eta:
                variants.append(("eta", top_frac(sc, D["rate"])))
            for vname, vfl in variants:
                rec = dict(data=args.data, feat=args.feat, seed=seed, method=spec, variant=vname, time=dt)
                rec.update(detection(vfl, sc, D, seed))
                if "_audience" in ctx and vname == "nat":
                    rec["audience"] = ctx["_audience"]
                recs.append(rec)
                keeps.append(~vfl)
                extra = f" TE={rec['tail_clean_removed']:.3f}" if "tail_clean_removed" in rec else ""
                print(f"  {spec:28s} {vname} rm={rec['removed']:6d} P={rec['precision']:.3f} R={rec['recall']:.3f}"
                      f"{extra} t={dt:5.1f}s", flush=True)
            if args.sequential:
                for rec, k in zip(recs[len(recs) - len(variants):], keeps[len(keeps) - len(variants):]):
                    rec.update(evaluate_learners(D, torch.as_tensor(k), args.learners, seed, test=not args.no_test))
        if not args.sequential:
            t0 = time.time()
            outs = evaluate_batched(D, keeps, args.learners, seed, test=not args.no_test)
            for rec, o in zip(recs, outs):
                rec.update(o)
            print(f"  learners: {time.time() - t0:.0f}s", flush=True)
        with open(args.out, "a") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        for rec in recs:
            acc = " ".join(f"{L}={rec.get(L + ('_te' if not args.no_test else '_va'), float('nan')):.4f}" for L in args.learners)
            print(f"    {rec['method']:28s} {rec['variant']} | {acc}", flush=True)


if __name__ == "__main__":
    main()
