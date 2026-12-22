"""Cleaning methods of the revised evaluation (v2).

Adds to methods.py: tunable neighbourhood sizes, multi-resolution and jury-refined versions of the
validation-free nearest-neighbour baselines, reverse-neighbourhood baselines (reverse-kNN agreement, bad
hubness, DROP3 and a strict DROP rule), the privileged KNN-Shapley with either clean-sample distribution
and with its natural sign threshold, and the label-free cluster-balanced jury of JUDEX.

Every method maps a context dict to (flags, score): flags is the removal mask of the method's natural
decision rule (the top-eta fraction for pure ranking methods), and score is a suspiciousness score
(higher = more likely harmful), used for the equal-budget variants and the threshold-free curves.
"""
import numpy as np
import torch
from common import DEV, knn, fdtype
from methods import (bottom_frac, top_frac, m_cl, m_rolt, m_smallloss, m_aum, m_dataoob, m_loocv_banzhaf,
                     knn_shapley_values, KSETS)
from pje import pje_jury, harm_flags, cluster_balance_weights

KS = {0: (3, 10, 30), 1: (10,), 2: (1, 3, 10), 3: (3, 10), 4: (10, 30), 5: (30,), 6: (3,)}
assert all(KS[i] == KSETS[i] for i in KS)


def rank_weights(ks):
    """a_l = (1/|K|) sum_{k in K, k >= l} 1/k for l = 1..max K (multi-resolution kNN rank weights)."""
    kmax = max(ks)
    a = np.zeros(kmax)
    for k in ks:
        a[:k] += 1.0 / k
    return torch.as_tensor(a / len(ks), dtype=torch.float32, device=DEV)


def _ks(ctx_k, kset):
    return KS[int(kset)] if kset is not None and int(kset) >= 0 else (int(ctx_k),)


@torch.no_grad()
def knn_among(F, mask, k, chunk=2048):
    """For every example i, its k nearest neighbours among the examples in `mask`, excluding i itself.
    Returns (I, S) with indices into the full set."""
    n = F.shape[0]
    db = torch.as_tensor(np.where(np.asarray(mask))[0], device=DEV)
    Fd = F.to(DEV, fdtype(F))
    I, S = knn(Fd, Fd[db], k + 1, chunk=chunk)
    I = db[I]
    selfm = I == torch.arange(n, device=DEV)[:, None]
    # drop the self entry where present, otherwise the last entry
    drop = torch.where(selfm.any(1), selfm.float().argmax(1), torch.full((n,), k, device=DEV))
    keep = torch.ones_like(I, dtype=torch.bool)
    keep[torch.arange(n, device=DEV), drop] = False
    return I[keep].view(n, k), S[keep].view(n, k)


# ----------------------------------------------------------------------------- forward (fit) rules
@torch.no_grad()
def m_enn2(ctx, k=10, kset=-1, rounds=1):
    """kNN editing (Wilson 1972; SimiFeat voting) with rank-weighted multi-resolution votes. With rounds > 1
    the voters of round r+1 are the examples not flagged in round r; every example is judged in every
    round. Flag iff the weighted plurality of the voters differs from the label."""
    F, y, C = ctx["Ftr"], ctx["ytr"].to(DEV), ctx["C"]
    ks = _ks(k, kset)
    a = rank_weights(ks)
    n = len(y)
    voters = np.ones(n, bool)
    ch = max(1, int(2e8 // max(C, 1)))          # rows per chunk of the n x C vote matrix
    for r in range(int(rounds)):
        I, _ = knn_among(F, voters, max(ks))
        agree = torch.zeros(n, device=DEV)
        flt = torch.zeros(n, dtype=torch.bool, device=DEV)
        for s0 in range(0, n, ch):
            lab = y[I[s0:s0 + ch]]
            m = lab.shape[0]
            v = torch.zeros(m, C, device=DEV).scatter_add_(1, lab, a[None, :].expand(m, -1).contiguous())
            agree[s0:s0 + ch] = v.gather(1, y[s0:s0 + ch, None]).squeeze(1) / a.sum()
            v.scatter_add_(1, lab[:, :1], torch.full((m, 1), 1e-4, device=DEV))
            flt[s0:s0 + ch] = v.argmax(1) != y[s0:s0 + ch]
        fl = flt.cpu().numpy()
        voters = ~fl
    return fl, (1 - agree).cpu().numpy()


# ----------------------------------------------------------------------------- reverse-neighbourhood rules
@torch.no_grad()
def _reverse_votes(F, y, voters, ks):
    """For every player i: weighted agreement A_i and disagreement B_i of the voters j that list i among
    their max(ks) nearest neighbours (rank weights a_l), and the number of such voters."""
    n = len(y)
    a = rank_weights(ks)
    vidx = torch.as_tensor(np.where(voters)[0], device=DEV)
    Fd = F.to(DEV, fdtype(F))
    I, _ = knn(Fd[vidx], Fd, max(ks) + 1)
    # drop the voter itself from its own list
    selfm = I == vidx[:, None]
    drop = torch.where(selfm.any(1), selfm.float().argmax(1), torch.full((len(vidx),), max(ks), device=DEV))
    keep = torch.ones_like(I, dtype=torch.bool)
    keep[torch.arange(len(vidx), device=DEV), drop] = False
    I = I[keep].view(len(vidx), max(ks))
    agree = (y[I] == y[vidx][:, None]).float()
    w = a[None, :].expand_as(agree)
    A = torch.zeros(n, device=DEV).scatter_add_(0, I.reshape(-1), (w * agree).reshape(-1))
    B = torch.zeros(n, device=DEV).scatter_add_(0, I.reshape(-1), (w * (1 - agree)).reshape(-1))
    cnt = torch.zeros(n, device=DEV).scatter_add_(0, I.reshape(-1), torch.ones_like(agree).reshape(-1))
    return A, B, cnt


def m_rknn(ctx, k=10, kset=-1, rounds=1):
    """Reverse-kNN agreement rule: remove an example iff the (rank-weighted) voters that list it among
    their nearest neighbours disagree with its label more than they agree. Examples that nobody lists are
    kept. With rounds > 1 the voters of round r+1 are the examples not flagged in round r."""
    y = ctx["ytr"].to(DEV)
    ks = _ks(k, kset)
    n = len(y)
    voters = np.ones(n, bool)
    for r in range(int(rounds)):
        A, B, cnt = _reverse_votes(ctx["Ftr"], y, voters, ks)
        fl = (B > A).cpu().numpy()
        voters = ~fl
    score = ((B - A) / (A + B + 1e-3)).cpu().numpy()
    return fl, score


def m_badhub(ctx, k=10):
    """Bad hubness (Radovanovic et al. 2009/2010; Tomasev and Buza 2015): number of times an example is
    among the k nearest neighbours of an example with another label. Ranking method (top-eta removed)."""
    y = ctx["ytr"].to(DEV)
    n = len(y)
    _, B, _ = _reverse_votes(ctx["Ftr"], y, np.ones(n, bool), (int(k),))
    bn = (B * k).cpu().numpy()        # undo the 1/k rank weight: plain bad k-occurrence count
    rng = np.random.default_rng(ctx["seed"])
    s = bn + 1e-6 * rng.random(n)     # random tie-breaking
    return top_frac(s, ctx["rate"]), s


def m_drop(ctx, k=3, strict=0, L=200):
    """DROP3 (Wilson and Martinez, Machine Learning 38:257-286, 2000) and a strict variant.

    DROP3: an ENN noise filter with k neighbours, then the remaining instances are visited in decreasing
    order of the distance to their nearest enemy, and an instance P is removed if at least as many of its
    associates are classified correctly without P as with P. Associates are the instances of the original
    set that have P among their k+1 nearest neighbours in the current set; neighbour lists are updated
    after each removal.
    strict=1: no noise filter, and P is removed only if strictly more associates are classified correctly
    without it (a sequential leave-one-out externality rule with the 0-1 kNN utility)."""
    k, strict = int(k), int(strict)
    F = ctx["Ftr"]
    y = ctx["ytr"].numpy()
    n = len(y)
    L = min(int(L), n - 1)
    I, S = knn(F, F, L, exclude_diag=True)
    G = I.cpu().numpy()
    Fn = np.ascontiguousarray(F.float().numpy())
    inS = np.ones(n, bool)
    if not strict:
        fl, _ = m_enn2(ctx, k=k)  # ENN noise filter
        inS &= ~fl
    nbr = [None] * n
    ptr = np.zeros(n, np.int64)
    lists = {}                       # refreshed neighbour lists of points whose precomputed list ran out
    assoc = [set() for _ in range(n)]

    def next_nbr(a, exclude):
        # next nearest neighbour of a in the current set: from its (precomputed or refreshed) sorted list;
        # when the list runs out, recompute the L nearest current members once and continue from there
        for _ in range(2):
            lst = lists.get(a, G[a])
            while ptr[a] < len(lst):
                c = lst[ptr[a]]
                ptr[a] += 1
                if inS[c] and c not in exclude:
                    return int(c)
            sims = Fn @ Fn[a]                      # similarity to every example, no copy of the feature matrix
            sims[~inS] = -np.inf
            sims[a] = -np.inf
            m = int(inS.sum()) - int(inS[a])
            if m <= 0:
                return -1
            Lr = min(L, m)
            Lp = min(Lr + 64, len(sims) - 1)        # margin, so that ties at the cut are resolved by index below
            top = np.argpartition(-sims, Lp - 1)[:Lp]
            top = top[np.lexsort((top, -sims[top]))][:Lr]   # by similarity, ties by index (as a stable sort)
            lists[a] = top
            ptr[a] = 0
        return -1

    for a in range(n):
        lst = []
        while len(lst) < k + 1:
            c = next_nbr(a, set(lst))
            if c < 0:
                break
            lst.append(c)
        nbr[a] = lst
        for c in lst:
            assoc[c].add(a)

    def correct(a, lst):
        if not lst:
            return False
        lab = y[lst[:k]]
        cnt = np.bincount(lab, minlength=ctx["C"]).astype(float)
        cnt[lab[0]] += 1e-3
        return int(np.argmax(cnt)) == y[a]

    # visiting order: decreasing distance to the nearest enemy in the current set
    sim_enemy = np.full(n, -2.0)
    Sn = S.cpu().numpy()
    for a in range(n):
        if not inS[a]:
            continue
        en = np.where(inS[G[a]] & (y[G[a]] != y[a]))[0]
        sim_enemy[a] = Sn[a, en[0]] if len(en) else -2.0
    order = [a for a in np.argsort(sim_enemy, kind="stable") if inS[a]]  # low similarity = far enemy first
    for p in order:
        A = list(assoc[p])
        with_c = sum(correct(a, nbr[a]) for a in A)
        without_c = sum(correct(a, [c for c in nbr[a] if c != p]) for a in A)
        if (without_c > with_c) if strict else (without_c >= with_c):
            inS[p] = False
            for a in A:
                nbr[a] = [c for c in nbr[a] if c != p]
                c = next_nbr(a, set(nbr[a]))
                if c >= 0:
                    nbr[a].append(c)
                    assoc[c].add(a)
            assoc[p] = set()
    fl = ~inS
    return fl, fl.astype(float) + 1e-6 * np.random.default_rng(ctx["seed"]).random(n)


# ----------------------------------------------------------------------------- validation-free values
@torch.no_grad()
def self_knn_shapley(F, y, k=10, validators=None, chunk=128):
    """KNN-Shapley values (Jia et al. 2019) with training examples as leave-one-out validation points.
    validators: optional mask of the examples that act as validation points (all by default)."""
    n = len(y)
    Ft = F.to(DEV, fdtype(F))
    yt = y.to(DEV)
    vidx = np.arange(n) if validators is None else np.where(validators)[0]
    val = torch.zeros(n, device=DEV)
    for s in range(0, len(vidx), chunk):
        idx = torch.as_tensor(vidx[s:s + chunk], device=DEV)
        sim = (Ft[idx] @ Ft.T).float()
        sim[torch.arange(len(idx), device=DEV), idx] = -1e4  # the validation point itself goes last
        order = sim.argsort(dim=1, descending=True)[:, :n - 1]
        match = (yt[order] == yt[idx][:, None]).float()
        N = n - 1
        phi = torch.zeros_like(match)
        phi[:, N - 1] = match[:, N - 1] / N
        i = torch.arange(1, N, device=DEV).float()
        coef = torch.clamp(i, max=k) / i / k
        diff = (match[:, :N - 1] - match[:, 1:]) * coef[None, :]
        rc = torch.flip(torch.cumsum(torch.flip(diff, [1]), 1), [1])
        phi[:, :N - 1] = phi[:, N - 1:N] + rc
        val.scatter_add_(0, order.reshape(-1), phi.reshape(-1))
    return (val / len(vidx)).cpu().numpy()


def m_selfshap(ctx, k=10, rounds=1):
    """Self-KNN-Shapley: every training example is a leave-one-out validation point; remove iff the value is
    negative. With rounds > 1 the validation points of round r+1 are the examples not flagged in round r."""
    n = len(ctx["ytr"])
    validators = np.ones(n, bool)
    for r in range(int(rounds)):
        v = self_knn_shapley(ctx["Ftr"], ctx["ytr"], k=int(k), validators=validators)
        fl = v < 0
        validators = ~fl
    return fl, -v


@torch.no_grad()
def m_knnshap_priv(ctx, k=10, pool=0):
    """Privileged KNN-Shapley with clean labels. pool=0: re-annotated random training examples (training
    distribution; each excludes its own copy from its ranking). pool=1: a clean sample of the deployment
    distribution (validation half of the test set). Natural rule: remove iff the value is negative."""
    F, y = ctx["Ftr"], ctx["ytr"]
    n = len(y)
    k = int(k)
    Ft = F.to(DEV, fdtype(F))
    yt = y.to(DEV)
    if int(pool) == 0:
        vidx = ctx["priv_rv"]
        Fv = Ft[torch.as_tensor(vidx, device=DEV)]
        yv = torch.as_tensor(np.asarray(ctx["yclean"])[vidx], device=DEV)
        self_idx = torch.as_tensor(vidx, device=DEV)
    else:
        pidx = ctx["priv_dep"]
        Fv = ctx["Fva"][pidx].to(DEV, fdtype(F))
        yv = torch.as_tensor(np.asarray(ctx["yva"])[pidx], device=DEV)
        self_idx = None
    val = torch.zeros(n, device=DEV)
    chunk = 256
    for s in range(0, len(yv), chunk):
        sim = (Fv[s:s + chunk] @ Ft.T).float()
        if self_idx is not None:
            sim[torch.arange(sim.shape[0], device=DEV), self_idx[s:s + chunk]] = -1e4
            N = n - 1
        else:
            N = n
        order = sim.argsort(dim=1, descending=True)[:, :N]
        match = (yt[order] == yv[s:s + chunk][:, None]).float()
        phi = torch.zeros_like(match)
        phi[:, N - 1] = match[:, N - 1] / N
        i = torch.arange(1, N, device=DEV).float()
        coef = torch.clamp(i, max=k) / i / k
        diff = (match[:, :N - 1] - match[:, 1:]) * coef[None, :]
        rc = torch.flip(torch.cumsum(torch.flip(diff, [1]), 1), [1])
        phi[:, :N - 1] = phi[:, N - 1:N] + rc
        val.scatter_add_(0, order.reshape(-1), phi.reshape(-1))
    v = (val / len(yv)).cpu().numpy()
    return v < 0, -v


# ----------------------------------------------------------------------------- JUDEX
def _jx(ctx, ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3, base_w=None, tag="w"):
    key = ("_jx", ks, p, M, rounds, tag)
    if key not in ctx:
        ctx[key] = pje_jury(ctx["Ftr"], ctx["ytr"], ks=ks, p=p, M=M, rounds=rounds, seed=ctx["seed"], base_w=base_w)
    return ctx[key][-1]


def _audience(ctx, e):
    """Empty-audience statistics of the final round (externality exactly zero)."""
    z = (e["mean"] == 0).numpy()
    noisy = np.asarray(ctx["noisy"], bool)
    ctx["_audience"] = dict(empty=float(z.mean()), empty_corrupted=float(noisy[z].mean()) if z.any() else 0.0)


def m_judex(ctx, kset=0, lo=0.2, hi=0.8, rounds=3, M=32, lam=0.0):
    """JUDEX: peer-judged externality with the multi-resolution soft-kNN utility, mu-coalitions with
    rho ~ U[lo, hi], self-consistent jury (rounds); remove iff the externality is below -lam standard errors
    (lam = 0: the sign rule)."""
    e = _jx(ctx, ks=KS[int(kset)], p=(float(lo), float(hi)), M=int(M), rounds=int(rounds))
    _audience(ctx, e)
    return harm_flags(e, float(lam)), -e["mean"].numpy()


def m_judex_bal(ctx, per=50, kset=0, rounds=3, lam=0.0):
    """JUDEX with a label-free cluster-balanced jury: jurors are importance-weighted so that every k-means
    cluster of about `per` examples carries the same total weight (target: subpopulation-balanced
    accuracy)."""
    n = len(ctx["ytr"])
    key = ("_bw", int(per))
    if key not in ctx:
        ctx[key] = cluster_balance_weights(ctx["Ftr"], int(max(ctx["C"], n // int(per))), seed=ctx["seed"])
    e = _jx(ctx, ks=KS[int(kset)], rounds=int(rounds), base_w=ctx[key], tag=("bal", int(per)))
    return harm_flags(e, float(lam)), -e["mean"].numpy()


METHODS2 = {
    "none": lambda c: (np.zeros(len(c["ytr"]), bool), np.zeros(len(c["ytr"]))),
    "oracle": lambda c: (np.asarray(c["noisy"], bool), np.asarray(c["noisy"], float)),
    "enn": m_enn2,
    "rknn": m_rknn,
    "badhub": m_badhub,
    "drop": m_drop,
    "cl": m_cl,
    "rolt": m_rolt,
    "smallloss": m_smallloss,
    "aum": m_aum,
    "dataoob": m_dataoob,
    "loocv": m_loocv_banzhaf,
    "selfshap": m_selfshap,
    "privshap": m_knnshap_priv,
    "judex": m_judex,
    "judexbal": m_judex_bal,
}


# ----------------------------------------------------------------------------- privileged JUDEX (deployment sample)
@torch.no_grad()
def externality_multi_ext(F, y, Fx, yx, ks=(3, 10, 30), p=(0.2, 0.8), M=32, seed=0, judge_w=None, wx=1.0,
                          chunk=4096):
    """externality_multi of pje.py with additional external jurors (Fx, yx) that are never players and carry
    weight wx each; the n training examples are players and, outside each coalition, weighted jurors."""
    from common import knn as _knn
    n = len(y)
    kmax = max(ks)
    g = torch.Generator(device=DEV).manual_seed(seed)
    yl = y.to(DEV)
    Fd = F.to(DEV, fdtype(F))
    Fxd = Fx.to(DEV, fdtype(F))
    yxd = torch.as_tensor(np.asarray(yx), device=DEV)
    jw = torch.ones(n, device=DEV) if judge_w is None else torch.as_tensor(judge_w, device=DEV, dtype=torch.float32)
    a_w = {}
    s1 = torch.zeros(n, device=DEV)
    s2 = torch.zeros(n, device=DEV)
    cnt = torch.zeros(n, device=DEV)
    for m in range(M):
        pm = float(p[0] + (p[1] - p[0]) * torch.rand(1, generator=g, device=DEV))
        inT = torch.rand(n, generator=g, device=DEV) < pm
        Tidx = inT.nonzero().squeeze(1)
        J = (~inT).nonzero().squeeze(1)
        cm = torch.zeros(n, device=DEV)
        for Q, yq, wq in ((Fd[J], yl[J], jw[J]), (Fxd, yxd, torch.full((len(yxd),), float(wx), device=DEV))):
            I, _ = _knn(Q, Fd[Tidx], kmax + 1, chunk=chunk)
            I = Tidx[I]
            agree = (yl[I] == yq[:, None]).float()
            for k in ks:
                contrib = (agree[:, :k] - agree[:, k:k + 1]) / k * wq[:, None]
                cm.scatter_add_(0, I[:, :k].reshape(-1), contrib.reshape(-1))
        s1 += cm * inT
        s2 += cm * cm * inT
        cnt += inT.float()
    mean = s1 / cnt.clamp(min=1)
    var = (s2 / cnt.clamp(min=1) - mean ** 2).clamp(min=0)
    return dict(mean=mean.cpu(), sd=var.sqrt().cpu(), cnt=cnt.cpu())


def density_ratio_weights(Ftr, Fq, clip=20.0):
    """w(x) proportional to dQ/dP_train, from a logistic classifier of the clean deployment sample (label 1)
    against the training set (label 0) on the embeddings; clipped and normalized to mean one."""
    from common import train_logreg, logreg_proba
    X = torch.cat([Ftr.float(), Fq.float()])
    lab = torch.cat([torch.zeros(len(Ftr), dtype=torch.long), torch.ones(len(Fq), dtype=torch.long)])
    sw = torch.cat([torch.full((len(Ftr),), 0.5 / len(Ftr)), torch.full((len(Fq),), 0.5 / len(Fq))])
    Wb = train_logreg(X, lab, 2, wd=1e-3, sample_weight=sw)
    pq = logreg_proba(Wb, Ftr)[:, 1].clamp(1e-4, 1 - 1e-4)
    w = (pq / (1 - pq)).clamp(max=clip)
    return (w / w.mean()).numpy()


def m_judex_q(ctx, tw=1.0, rounds=3, kset=0, reweight=1):
    """Privileged JUDEX with the clean deployment sample of KNN-Shapley-dep: the training jurors are
    reweighted toward the deployment distribution by an estimated density ratio (Theorem 1: the jury's
    distribution sets the target), and the clean sample joins the jury as trusted jurors of weight
    tw x (n / n_clean) in total relative to the training jurors. Refinement acts on the training jurors only."""
    pidx = ctx["priv_dep"]
    Fq = ctx["Fva"][pidx]
    yq = np.asarray(ctx["yva"])[pidx]
    n = len(ctx["ytr"])
    key = ("_jq", float(tw), int(rounds), int(kset), int(reweight))
    if key not in ctx:
        base = density_ratio_weights(ctx["Ftr"], Fq) if int(reweight) else np.ones(n)
        base_t = torch.as_tensor(base, dtype=torch.float32)
        w = base_t.clone()
        wx = float(tw) * n / len(yq)
        for r in range(int(rounds)):
            e = externality_multi_ext(ctx["Ftr"], ctx["ytr"], Fq, yq, ks=KS[int(kset)], seed=ctx["seed"] + 7 * r,
                                      judge_w=w, wx=wx)
            w = (e["mean"] >= 0).float() * base_t
        ctx[key] = e
    e = ctx[key]
    return harm_flags(e, 0.0), -e["mean"].numpy()


METHODS2["judexq"] = m_judex_q


# ----------------------------------------------------------------------------- confident learning, large label spaces
@torch.no_grad()
def _cl_big(ctx, folds=5):
    """Confident learning (Northcutt et al. 2021) for problems whose n x C probability matrix does not fit in
    memory: five-fold mini-batch logistic regression; per-class thresholds t_c = mean self-confidence of the
    examples labelled c; flag i if the most probable class among those above their thresholds is not its
    label. Score: 1 - self-confidence."""
    from common import train_logreg_sgd
    F, y, C = ctx["Ftr"], ctx["ytr"], ctx["C"]
    n = len(y)
    rng = np.random.default_rng(ctx["seed"])
    perm = rng.permutation(n)
    models, parts = [], []
    selfc = np.zeros(n, np.float32)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        with torch.enable_grad():
            W, b = train_logreg_sgd(F[tr], y[tr], C, seed=ctx["seed"] + f)
        models.append((W, b))
        parts.append(te)
        for s in range(0, len(te), 8192):
            idx = te[s:s + 8192]
            P = torch.softmax(F[idx].to(DEV, torch.float32) @ W + b, dim=1)
            selfc[idx] = P.gather(1, y[idx].to(DEV)[:, None]).squeeze(1).cpu().numpy()
    yn = y.numpy()
    t = np.ones(C, np.float32)
    cnt = np.bincount(yn, minlength=C)
    sums = np.bincount(yn, weights=selfc, minlength=C)
    t[cnt > 0] = (sums[cnt > 0] / cnt[cnt > 0]).astype(np.float32)
    tt = torch.as_tensor(t, device=DEV)
    fl = np.zeros(n, bool)
    for (W, b), te in zip(models, parts):
        for s in range(0, len(te), 8192):
            idx = te[s:s + 8192]
            P = torch.softmax(F[idx].to(DEV, torch.float32) @ W + b, dim=1)
            above = P >= tt[None, :]
            jstar = torch.where(above, P, torch.full_like(P, -1.0)).argmax(1)
            fl[idx] = (above.any(1) & (jstar != y[idx].to(DEV))).cpu().numpy()
    return fl, 1 - selfc


def m_cl2(ctx):
    return _cl_big(ctx) if len(ctx["ytr"]) * ctx["C"] > 5e7 else m_cl(ctx)


METHODS2["cl"] = m_cl2


# ----------------------------------------------------------------------------- chunked versions (large label spaces)
@torch.no_grad()
def m_dataoob2(ctx, B=64, k=10):
    """Data-OOB (Kwon and Zou 2023) with bagged kNN weak learners (as methods.m_dataoob, with the vote matrix
    built in chunks). Value = out-of-bag accuracy; ranking method (top-eta removed)."""
    F, y, C = ctx["Ftr"], ctx["ytr"], ctx["C"]
    n = len(y)
    k = int(k)
    g = torch.Generator(device=DEV).manual_seed(ctx["seed"])
    yl = y.to(DEV)
    Fd = F.to(DEV, fdtype(F))
    corr = torch.zeros(n, device=DEV)
    cnt = torch.zeros(n, device=DEV)
    ch = max(1, int(2e8 // max(C, 1)))
    for b in range(int(B)):
        boot = torch.randint(0, n, (n,), generator=g, device=DEV)
        inb = torch.zeros(n, dtype=torch.bool, device=DEV)
        inb[boot] = True
        oob = (~inb).nonzero().squeeze(1)
        uniq = inb.nonzero().squeeze(1)
        I, _ = knn(Fd[oob], Fd[uniq], k)
        for s0 in range(0, len(oob), ch):
            lab = yl[uniq[I[s0:s0 + ch]]]
            m = lab.shape[0]
            v = torch.zeros(m, C, device=DEV).scatter_add_(1, lab, torch.ones_like(lab, dtype=torch.float))
            v.scatter_add_(1, lab[:, :1], torch.full((m, 1), 1e-3, device=DEV))
            o = oob[s0:s0 + ch]
            corr[o] += (v.argmax(1) == yl[o]).float()
        cnt[oob] += 1
        if n > 100000:   # block sizes differ between bootstraps; without this the cache spills out of GPU memory
            torch.cuda.empty_cache()
    val = (corr / cnt.clamp(min=1)).cpu().numpy()
    return bottom_frac(val, ctx["rate"]), -val


def _mlp_logits_chunked(m, X, chunk=16384):
    with torch.no_grad():
        return [m(X[s:s + chunk]) for s in range(0, len(X), chunk)]


def m_smallloss2(ctx, epochs=10):
    """Small-loss criterion after a short MLP warm-up (as methods.m_smallloss, losses computed in chunks)."""
    import torch.nn.functional as Fn
    from methods import _mlp
    torch.manual_seed(ctx["seed"])
    X = ctx["Ftr"].to(DEV)
    y = ctx["ytr"].to(DEV)
    m = _mlp(X.shape[1], ctx["C"])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    n = len(y)
    for ep in range(int(epochs)):
        perm = torch.randperm(n, device=DEV)
        for s0 in range(0, n, 512):
            b = perm[s0:s0 + 512]
            loss = Fn.cross_entropy(m(X[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        l = torch.cat([Fn.cross_entropy(m(X[s0:s0 + 16384]), y[s0:s0 + 16384], reduction="none")
                       for s0 in range(0, n, 16384)]).cpu().numpy()
    return top_frac(l, ctx["rate"]), l


def m_aum2(ctx, epochs=30):
    """Area Under the Margin (Pleiss et al. 2020) with threshold samples, two runs (as methods.m_aum, margins
    computed in chunks)."""
    import torch.nn.functional as Fn
    from methods import _mlp
    X = ctx["Ftr"].to(DEV)
    y0 = ctx["ytr"].to(DEV)
    C = ctx["C"]
    n = len(y0)
    rng = np.random.default_rng(ctx["seed"])
    perm = rng.permutation(n)
    nthr = n // (C + 1)
    aum = np.zeros(n)
    flags = np.zeros(n, bool)
    for run in range(2):
        thr = np.zeros(n, bool)
        thr[perm[run * nthr:(run + 1) * nthr]] = True
        y = y0.clone()
        y[torch.as_tensor(thr, device=DEV)] = C
        torch.manual_seed(ctx["seed"] + run)
        m = _mlp(X.shape[1], C + 1)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        marg = torch.zeros(n, device=DEV)
        for ep in range(int(epochs)):
            p = torch.randperm(n, device=DEV)
            for s0 in range(0, n, 512):
                b = p[s0:s0 + 512]
                loss = Fn.cross_entropy(m(X[b]), y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                for s0 in range(0, n, 16384):
                    lo = m(X[s0:s0 + 16384])
                    yy = y[s0:s0 + 16384]
                    ass = lo.gather(1, yy[:, None]).squeeze(1)
                    lo.scatter_(1, yy[:, None], -1e9)
                    marg[s0:s0 + 16384] += ass - lo.max(1).values
        marg = (marg / int(epochs)).cpu().numpy()
        t = np.percentile(marg[thr], 99)
        nonthr = ~thr
        aum[nonthr] = marg[nonthr]
        flags[nonthr] = marg[nonthr] <= t
    return flags, -aum


METHODS2["dataoob"] = m_dataoob2
METHODS2["smallloss"] = m_smallloss2
METHODS2["aum"] = m_aum2


# ----------------------------------------------------------------------------- JUDEX from one global neighbour graph
@torch.no_grad()
def global_lists(F, L, chunk=2048):
    """The L nearest neighbours of every example (exact GPU search, self excluded), as an int64 GPU tensor."""
    I, _ = knn(F, F, L, exclude_diag=True, chunk=chunk)
    return I


@torch.no_grad()
def externality_graph(G, y, ks=(3, 10, 30), p=(0.2, 0.8), M=32, seed=0, judge_w=None, chunk=50000):
    """externality_multi of pje.py computed from global neighbour lists G (n x L, nearest first, self excluded):
    in each coalition, the neighbours of a juror among the players are the first members of its list that are
    players. Exact whenever every juror has at least max(ks)+1 players among its L listed neighbours; a missing
    neighbour contributes zero, as in Lemma 1."""
    n, L = G.shape
    kmax = max(ks)
    g = torch.Generator(device=DEV).manual_seed(seed)
    yl = y.to(DEV)
    jw = torch.ones(n, device=DEV) if judge_w is None else torch.as_tensor(judge_w, device=DEV, dtype=torch.float32)
    col = torch.arange(L, 0, -1, device=DEV)           # earlier columns get larger keys
    s1 = torch.zeros(n, device=DEV)
    s2 = torch.zeros(n, device=DEV)
    cnt = torch.zeros(n, device=DEV)
    short = 0
    for m in range(M):
        pm = float(p[0] + (p[1] - p[0]) * torch.rand(1, generator=g, device=DEV))
        inT = torch.rand(n, generator=g, device=DEV) < pm
        J = (~inT).nonzero().squeeze(1)
        cm = torch.zeros(n, device=DEV)
        for s0 in range(0, len(J), chunk):
            Jc = J[s0:s0 + chunk]
            Gj = G[Jc]
            mem = inT[Gj]
            key = torch.where(mem, col[None, :].expand_as(Gj), torch.zeros_like(Gj))
            kv, kpos = key.topk(kmax + 1, dim=1)
            valid = kv > 0
            short += int((~valid[:, -1]).sum())
            I = Gj.gather(1, kpos)
            agree = ((yl[I] == yl[Jc][:, None]) & valid).float()
            wj = jw[Jc][:, None]
            for k in ks:
                contrib = (agree[:, :k] - agree[:, k:k + 1]) / k * wj * valid[:, :k].float()
                cm.scatter_add_(0, I[:, :k].reshape(-1), contrib.reshape(-1))
        s1 += cm * inT
        s2 += cm * cm * inT
        cnt += inT.float()
    mean = s1 / cnt.clamp(min=1)
    var = (s2 / cnt.clamp(min=1) - mean ** 2).clamp(min=0)
    return dict(mean=mean.cpu(), sd=var.sqrt().cpu(), cnt=cnt.cpu(), short=short)


def judex_graph(G, y, ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3, seed=0):
    """JUDEX (self-consistent jury, same seeds as pje.pje_jury) from global neighbour lists."""
    w = None
    hist = []
    for r in range(rounds):
        e = externality_graph(G, y, ks=ks, p=p, M=M, seed=seed + 7 * r, judge_w=w)
        w = (e["mean"] >= 0).float()
        hist.append(e)
    return hist


def m_judex_graph(ctx, L=256, rounds=3):
    """JUDEX computed from one global L-nearest-neighbour graph (used for large n)."""
    key = ("_G", int(L))
    if key not in ctx:
        ctx[key] = global_lists(ctx["Ftr"], int(L))
    e = judex_graph(ctx[key], ctx["ytr"], rounds=int(rounds), seed=ctx["seed"])[-1]
    _audience(ctx, e)
    return harm_flags(e, 0.0), -e["mean"].numpy()


METHODS2["judexg"] = m_judex_graph
