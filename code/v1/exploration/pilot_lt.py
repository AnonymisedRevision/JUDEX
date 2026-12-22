"""Pilot: noise vs. long-tail dilemma on CIFAR-100 superclasses with long-tailed subclasses.

Compares fit-based ("student") cleaning with externality-based ("teacher") cleaning.
"""
import argparse
import json
import numpy as np
import torch
from common import (DEV, load_feats, inject_noise, knn, knn_predict, train_logreg, logreg_proba,
                    crossval_proba, detection_metrics)

SIZES = [500, 150, 45, 14, 4]


def build_lt(fine, coarse, rng, sizes=SIZES):
    """Per superclass, assign the 5 fine subclasses long-tailed sizes (random order)."""
    idx, tier = [], []
    f2c = {}
    for f, c in zip(fine, coarse):
        f2c[int(f)] = int(c)
    tier_of_fine = {}
    for c in range(20):
        fs = [f for f in range(100) if f2c[f] == c]
        rng.shuffle(fs)
        for t, (f, s) in enumerate(zip(fs, sizes)):
            pool = np.where(fine == f)[0]
            sel = rng.choice(pool, size=s, replace=False)
            idx.append(sel)
            tier.append(np.full(s, t))
            tier_of_fine[f] = t
    return np.concatenate(idx), np.concatenate(tier), tier_of_fine


# ----------------------------------------------------------------------------- scores
@torch.no_grad()
def student_knn(Fx, y, k, C):
    """Fit view: fraction of the k nearest neighbours that share the point's label; LOO kNN prediction."""
    I, _ = knn(Fx, Fx, k, exclude_diag=True)
    yl = y.to(DEV)
    lab = yl[I]
    agree = (lab == yl[:, None]).float().mean(1)
    votes = torch.zeros(len(y), C, device=DEV).scatter_add_(1, lab, torch.ones_like(lab, dtype=torch.float))
    votes.scatter_add_(1, lab[:, :1], torch.full((len(y), 1), 1e-3, device=DEV))
    pred = votes.argmax(1)
    return agree.cpu(), (pred == yl).cpu()


@torch.no_grad()
def teacher_knn_soft(Fx, y, k):
    """Externality view (LOO, soft kNN utility): effect of including i on held-out judges j
    that have i among their k nearest neighbours: (1[y_i=y_j] - 1[y_{(k+1)}=y_j])/k summed over j."""
    I, _ = knn(Fx, Fx, k + 1, exclude_diag=True)
    yl = y.to(DEV)
    lab = yl[I]
    agree = (lab == yl[:, None]).float()
    contrib = (agree[:, :k] - agree[:, k:k + 1]) / k
    t = torch.zeros(len(y), device=DEV).scatter_add_(0, I[:, :k].reshape(-1), contrib.reshape(-1))
    cnt = torch.zeros(len(y), device=DEV).scatter_add_(0, I[:, :k].reshape(-1), torch.ones(I[:, :k].numel(), device=DEV))
    return t.cpu(), cnt.cpu()


@torch.no_grad()
def teacher_knn_hard(Fx, y, k, C):
    """Externality view (LOO, majority-vote kNN utility): change in judges' correctness when i is removed."""
    I, _ = knn(Fx, Fx, k + 1, exclude_diag=True)
    n = len(y)
    yl = y.to(DEV)
    lab = yl[I]
    base = torch.zeros(n, C, device=DEV).scatter_add_(1, lab[:, :k], torch.ones(n, k, device=DEV))
    tb = torch.zeros(n, C, device=DEV).scatter_add_(1, lab[:, :1], torch.full((n, 1), 1e-3, device=DEV))
    pred_with = (base + tb).argmax(1)
    corr_with = (pred_with == yl).float()
    t = torch.zeros(n, device=DEV)
    for p in range(k):
        v = base.clone()
        v.scatter_add_(1, lab[:, p:p + 1], -torch.ones(n, 1, device=DEV))
        v.scatter_add_(1, lab[:, k:k + 1], torch.ones(n, 1, device=DEV))
        # nearest neighbour after removal of position p
        nn1 = torch.where(torch.tensor(p == 0, device=DEV), lab[:, 1], lab[:, 0])
        v.scatter_add_(1, nn1[:, None], torch.full((n, 1), 1e-3, device=DEV))
        corr_wo = (v.argmax(1) == yl).float()
        t.scatter_add_(0, I[:, p], corr_with - corr_wo)
    return t.cpu()


def confident_learning(P, y, C):
    """Confident-learning style flags: per-class threshold = mean self-confidence; flag if some other
    class c has p_c >= t_c and is the most likely such class (off-diagonal of confident joint)."""
    y = y.numpy() if torch.is_tensor(y) else y
    P = P.numpy()
    t = np.array([P[y == c, c].mean() if (y == c).any() else 1.0 for c in range(C)])
    above = P >= t[None, :]
    Pm = np.where(above, P, -1)
    jstar = Pm.argmax(1)
    has = above.any(1)
    return has & (jstar != y)


# ----------------------------------------------------------------------------- evaluation
def evaluate(Ftr, ytr, Fte, yte, tier_te, keep, C, k_eval=10):
    out = {}
    Fk, yk = Ftr[keep], ytr[keep]
    pk = knn_predict(Fk, yk, Fte, k_eval, C)
    Wb = train_logreg(Fk, yk, C, wd=1e-3)
    pl = logreg_proba(Wb, Fte).argmax(1)
    for name, pred in (("knn", pk), ("lin", pl)):
        corr = (pred == yte).float().numpy()
        out[name] = float(corr.mean())
        out[name + "_tiers"] = [float(corr[tier_te == t].mean()) for t in range(len(SIZES))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov2")
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--kind", default="sym")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    d = load_feats("cifar100", args.model)
    ftr_all, fine_tr, coarse_tr = d["ftr"].float(), d["ytr"].numpy(), d["ctr"].numpy()
    fte, fine_te, coarse_te = d["fte"].float(), d["yte"].numpy(), d["cte"].numpy()
    idx, tier, tier_of_fine = build_lt(fine_tr, coarse_tr, rng)
    Ftr = ftr_all[idx]
    yclean = coarse_tr[idx]
    C = 20
    ynoisy, noisy = inject_noise(yclean, C, args.rate, args.kind, rng)
    ytr = torch.as_tensor(ynoisy)
    tier_te = np.array([tier_of_fine[int(f)] for f in fine_te])
    yte = torch.as_tensor(coarse_te)
    n = len(ytr)
    print(f"n={n} noisy={noisy.mean():.3f} tiers={np.bincount(tier)}")

    flags = {}
    flags["none"] = np.zeros(n, bool)
    flags["oracle"] = noisy.copy()
    agree, loo_ok = student_knn(Ftr, ytr, args.k, C)
    flags["student_enn"] = ~loo_ok.numpy()
    flags["student_thr0.5"] = (agree < 0.5).numpy()
    t_soft, cnt = teacher_knn_soft(Ftr, ytr, args.k)
    flags["teacher_soft"] = (t_soft < 0).numpy()
    t_hard = teacher_knn_hard(Ftr, ytr, args.k, C)
    flags["teacher_hard"] = (t_hard < 0).numpy()
    P = crossval_proba(Ftr, ytr, C, folds=5)
    flags["clf_disagree"] = (P.argmax(1) != ytr).numpy()
    flags["conf_learning"] = confident_learning(P, ytr, C)

    res = {}
    for name, fl in flags.items():
        keep = ~fl
        ev = evaluate(Ftr, ytr, fte, yte, tier_te, torch.as_tensor(keep), C)
        det = detection_metrics(fl, noisy)
        clean_tail = (~noisy) & (tier >= 3)
        det["tail_clean_removed"] = float(fl[clean_tail].mean())
        det["head_clean_removed"] = float(fl[(~noisy) & (tier == 0)].mean())
        res[name] = dict(**det, **ev)
        print(f"{name:16s} rm={det['removed']:5d} P={det['precision']:.3f} R={det['recall']:.3f} "
              f"F1={det['f1']:.3f} tailRm={det['tail_clean_removed']:.3f} headRm={det['head_clean_removed']:.3f} | "
              f"kNN={ev['knn']:.4f} {np.round(ev['knn_tiers'], 3)} | lin={ev['lin']:.4f} {np.round(ev['lin_tiers'], 3)}")
    # diagnostics on the teacher scores for clean tail points
    print("audience size (reverse-kNN count) mean: clean head %.2f, clean tail %.2f, noisy %.2f" % (
        cnt[(~noisy) & (tier == 0)].mean(), cnt[(~noisy) & (tier >= 3)].mean(), cnt[noisy].mean()))
    with open(f"../results/pilot_lt_{args.model}_{args.kind}{args.rate}_k{args.k}_s{args.seed}.json", "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
