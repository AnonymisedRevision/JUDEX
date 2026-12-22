"""Cleaning methods: proposed peer-judged externality (PJX) and baselines.

Every method maps a context dict to (flags, score): flags is the boolean removal mask produced by the
method's own decision rule (natural threshold, or the oracle noise rate for pure ranking methods), and
score is a suspiciousness score (higher = more likely harmful/noisy) used for threshold-free metrics.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from common import DEV, knn, fdtype, crossval_proba
from pje import externality_multi, pje_jury, harm_flags


# ----------------------------------------------------------------------------- helpers
def bottom_frac(score_low_is_bad, frac):
    n = len(score_low_is_bad)
    m = int(round(frac * n))
    fl = np.zeros(n, bool)
    if m > 0:
        fl[np.argsort(np.asarray(score_low_is_bad), kind="stable")[:m]] = True
    return fl


def top_frac(score_high_is_bad, frac):
    return bottom_frac(-np.asarray(score_high_is_bad), frac)


# ----------------------------------------------------------------------------- fit-based (student) baselines
def m_enn(ctx, k=10):
    """Wilson editing / kNN label voting (SimiFeat-V style): flag if LOO kNN plurality != label.
    Score: fraction of the k nearest neighbours that disagree with the label."""
    F, y, C = ctx["Ftr"], ctx["ytr"], ctx["C"]
    I, _ = knn(F, F, k, exclude_diag=True)
    lab = y.to(DEV)[I]
    v = torch.zeros(len(y), C, device=DEV).scatter_add_(1, lab, torch.ones_like(lab, dtype=torch.float))
    agree = v.gather(1, y.to(DEV)[:, None]).squeeze(1) / k
    v.scatter_add_(1, lab[:, :1], torch.full((len(lab), 1), 1e-3, device=DEV))
    fl = (v.argmax(1).cpu() != y).numpy()
    return fl, (1 - agree).cpu().numpy()


def m_cl(ctx):
    """Confident learning (Northcutt et al. 2021): per-class thresholds on cross-validated logistic
    probabilities; flag off-diagonal entries of the confident joint. Score: 1 - self-confidence."""
    P = crossval_proba(ctx["Ftr"], ctx["ytr"], ctx["C"], folds=5).numpy()
    y = ctx["ytr"].numpy()
    C = ctx["C"]
    t = np.array([P[y == c, c].mean() if (y == c).any() else 1.0 for c in range(C)])
    above = P >= t[None, :]
    jstar = np.where(above, P, -1).argmax(1)
    fl = above.any(1) & (jstar != y)
    return fl, 1 - P[np.arange(len(y)), y]


def m_dataoob(ctx, B=64, k=10):
    """Data-OOB (Kwon & Zou 2023) with bagged kNN weak learners: value = OOB accuracy of the point.
    Ranking method: flags the oracle-rate fraction of lowest values."""
    F, y, C = ctx["Ftr"], ctx["ytr"], ctx["C"]
    n = len(y)
    g = torch.Generator(device=DEV).manual_seed(ctx["seed"])
    yl = y.to(DEV)
    Fd = F.to(DEV, fdtype(F))
    corr = torch.zeros(n, device=DEV); cnt = torch.zeros(n, device=DEV)
    for b in range(B):
        boot = torch.randint(0, n, (n,), generator=g, device=DEV)
        inb = torch.zeros(n, dtype=torch.bool, device=DEV); inb[boot] = True
        oob = (~inb).nonzero().squeeze(1); uniq = inb.nonzero().squeeze(1)
        I, _ = knn(Fd[oob], Fd[uniq], k)
        lab = yl[uniq[I]]
        v = torch.zeros(len(oob), C, device=DEV).scatter_add_(1, lab, torch.ones_like(lab, dtype=torch.float))
        v.scatter_add_(1, lab[:, :1], torch.full((len(oob), 1), 1e-3, device=DEV))
        corr[oob] += (v.argmax(1) == yl[oob]).float(); cnt[oob] += 1
    val = (corr / cnt.clamp(min=1)).cpu().numpy()
    return bottom_frac(val, ctx["rate"]), -val


@torch.no_grad()
def knn_shapley_values(Ftr, ytr, Fval, yval, k=10, chunk=256):
    """Exact KNN-Shapley (Jia et al. 2019) of each training point w.r.t. a validation set."""
    n = len(ytr)
    Ft = Ftr.to(DEV, fdtype(Ftr)); yt = ytr.to(DEV)
    val = torch.zeros(n, device=DEV)
    for s in range(0, len(yval), chunk):
        Fv = Fval[s:s + chunk].to(DEV, fdtype(Fval)); yv = yval[s:s + chunk].to(DEV)
        order = (Fv @ Ft.T).float().argsort(dim=1, descending=True)
        match = (yt[order] == yv[:, None]).float()
        N = n
        phi = torch.zeros_like(match)
        phi[:, N - 1] = match[:, N - 1] / N
        i = torch.arange(1, N, device=DEV).float()
        coef = torch.clamp(i, max=k) / i / k
        diff = (match[:, :N - 1] - match[:, 1:]) * coef[None, :]
        rc = torch.flip(torch.cumsum(torch.flip(diff, [1]), 1), [1])
        phi[:, :N - 1] = phi[:, N - 1:N] + rc
        val.scatter_add_(0, order.reshape(-1), phi.reshape(-1))
    return (val / len(yval)).cpu().numpy()


def m_knnshap_val(ctx, k=10):
    """Validation-based KNN-Shapley with a clean validation set (privileged); oracle-rate ranking."""
    v = knn_shapley_values(ctx["Ftr"], ctx["ytr"], ctx["Fval"], ctx["yval"], k=k)
    return bottom_frac(v, ctx["rate"]), -v


def m_knnshap_rv(ctx, k=10, n_val=1000):
    """Validation-based KNN-Shapley (privileged): the clean labels of n_val examples drawn from the
    training distribution (a re-annotated random subset of the training sample) form the validation
    set; each validation example is excluded from its own neighbour ranking. Oracle-rate ranking."""
    F, y = ctx["Ftr"], ctx["ytr"]
    n = len(y)
    rng = np.random.default_rng(ctx["seed"] + 999)
    vidx = rng.choice(n, size=min(n_val, n // 5), replace=False)
    yv = torch.as_tensor(np.asarray(ctx["yclean"])[vidx])
    Ft = F.to(DEV, fdtype(F)); yt = y.to(DEV)
    val = torch.zeros(n, device=DEV)
    chunk = 256
    for s in range(0, len(vidx), chunk):
        vi = torch.as_tensor(vidx[s:s + chunk], device=DEV)
        sim = (Ft[vi] @ Ft.T).float()
        sim[torch.arange(len(vi), device=DEV), vi] = -1e4  # exclude own copy
        order = sim.argsort(dim=1, descending=True)[:, :n - 1]
        match = (yt[order] == yv[s:s + chunk].to(DEV)[:, None]).float()
        N = n - 1
        phi = torch.zeros_like(match)
        phi[:, N - 1] = match[:, N - 1] / N
        i = torch.arange(1, N, device=DEV).float()
        coef = torch.clamp(i, max=k) / i / k
        diff = (match[:, :N - 1] - match[:, 1:]) * coef[None, :]
        rc = torch.flip(torch.cumsum(torch.flip(diff, [1]), 1), [1])
        phi[:, :N - 1] = phi[:, N - 1:N] + rc
        val.scatter_add_(0, order.reshape(-1), phi.reshape(-1))
    v = (val / len(vidx)).cpu().numpy()
    return bottom_frac(v, ctx["rate"]), -v


def m_knnshap_self(ctx, k=10):
    """KNN-Shapley using every training point as its own LOO validation point (self-valued, no
    jury, Shapley weights): ablation that isolates the effect of our semivalue + jury design."""
    F, y = ctx["Ftr"], ctx["ytr"]
    n = len(y)
    Ft = F.to(DEV, fdtype(F)); yt = y.to(DEV)
    val = torch.zeros(n, device=DEV)
    chunk = 128
    for s in range(0, n, chunk):
        idx = torch.arange(s, min(s + chunk, n), device=DEV)
        sim = (Ft[idx] @ Ft.T).float()
        sim[torch.arange(len(idx), device=DEV), idx] = -1e4  # self goes last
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
    v = (val / n).cpu().numpy()
    return v < 0, -v


@torch.no_grad()
def m_loocv_banzhaf(ctx, k=10, p=0.5, M=32, chunk=2048):
    """Validation-free LOOCV utility (Jahagirdar, Wang & Jia, TMLR 2024) with a soft-kNN proxy and
    Bernoulli coalitions: marginal of i = own LOO fit within T relative to U(T) plus its effect on
    the LOO utilities of coalition members. Flags values < 0."""
    F, y = ctx["Ftr"], ctx["ytr"]
    n = len(y)
    g = torch.Generator(device=DEV).manual_seed(ctx["seed"])
    yl = y.to(DEV); Fd = F.to(DEV, fdtype(F))
    s1 = torch.zeros(n, device=DEV); cnt = torch.zeros(n, device=DEV)
    for m in range(M):
        inT = torch.rand(n, generator=g, device=DEV) < p
        T = inT.nonzero().squeeze(1); O = (~inT).nonzero().squeeze(1)
        Im, Sm = knn(Fd[T], Fd[T], k, exclude_diag=True, chunk=chunk)
        am = (yl[T[Im]] == yl[T][:, None]).float()
        U = am.mean(1).mean()
        sk = Sm[:, k - 1]; ak = am[:, k - 1]
        Io, _ = knn(Fd[O], Fd[T], k, chunk=chunk)
        own = (yl[T[Io]] == yl[O][:, None]).float().mean(1)
        eff = torch.zeros(len(O), device=DEV); yO = yl[O]
        for s in range(0, len(T), chunk):
            Tc = T[s:s + chunk]
            sim = (Fd[Tc] @ Fd[O].T).float()
            enter = sim > sk[s:s + chunk, None]
            ag = (yO[None, :] == yl[Tc][:, None]).float()
            eff += ((ag - ak[s:s + chunk, None]) / k * enter.float()).sum(0)
        s1[O] += (own - U + eff) / (len(T) + 1); cnt[O] += 1
    v = (s1 / cnt.clamp(min=1)).cpu().numpy()
    return v < 0, -v


def m_rolt(ctx):
    """RoLT-style prototype detector (Wei et al. 2021): class-wise 2-component GMM on the distance
    to the class prototype; flag the high-distance component. Score: distance to own prototype."""
    from sklearn.mixture import GaussianMixture
    F = ctx["Ftr"].float(); y = ctx["ytr"].numpy()
    fl = np.zeros(len(y), bool); sc = np.zeros(len(y))
    for c in range(ctx["C"]):
        idx = np.where(y == c)[0]
        if len(idx) < 4:
            continue
        mu = Fn.normalize(F[idx].mean(0), dim=0)
        d = (1 - F[idx] @ mu).numpy().reshape(-1, 1)
        sc[idx] = d.ravel()
        gm = GaussianMixture(2, random_state=0).fit(d)
        hi = int(np.argmax(gm.means_.ravel()))
        fl[idx] = gm.predict_proba(d)[:, hi] > 0.5
    return fl, sc


# ----------------------------------------------------------------------------- training-dynamics baselines
def _mlp(d_in, C, hidden=1024):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, C)).to(DEV)


def m_smallloss(ctx, epochs=10):
    """Small-loss criterion after a short MLP warm-up; oracle-rate ranking. Score: loss."""
    torch.manual_seed(ctx["seed"])
    X = ctx["Ftr"].to(DEV); y = ctx["ytr"].to(DEV)
    m = _mlp(X.shape[1], ctx["C"])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    n = len(y)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for s in range(0, n, 512):
            b = perm[s:s + 512]
            loss = Fn.cross_entropy(m(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        l = Fn.cross_entropy(m(X), y, reduction="none").cpu().numpy()
    return top_frac(l, ctx["rate"]), l


def m_aum(ctx, epochs=30):
    """Area Under the Margin (Pleiss et al. 2020) with threshold samples (fake class), two runs.
    Score: -AUM."""
    X = ctx["Ftr"].to(DEV); y0 = ctx["ytr"].to(DEV)
    C = ctx["C"]; n = len(y0)
    rng = np.random.default_rng(ctx["seed"])
    perm = rng.permutation(n)
    nthr = n // (C + 1)
    aum = np.zeros(n); flags = np.zeros(n, bool)
    for run in range(2):
        thr = np.zeros(n, bool); thr[perm[run * nthr:(run + 1) * nthr]] = True
        y = y0.clone(); y[torch.as_tensor(thr, device=DEV)] = C
        torch.manual_seed(ctx["seed"] + run)
        m = _mlp(X.shape[1], C + 1)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        marg = torch.zeros(n, device=DEV)
        for ep in range(epochs):
            p = torch.randperm(n, device=DEV)
            for s in range(0, n, 512):
                b = p[s:s + 512]
                loss = Fn.cross_entropy(m(X[b]), y[b])
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                lo = m(X)
                ass = lo.gather(1, y[:, None]).squeeze(1)
                lo2 = lo.clone(); lo2.scatter_(1, y[:, None], -1e9)
                marg += ass - lo2.max(1).values
        marg = (marg / epochs).cpu().numpy()
        t = np.percentile(marg[thr], 99)
        nonthr = ~thr
        aum[nonthr] = marg[nonthr]
        flags[nonthr] = marg[nonthr] <= t
    return flags, -aum


# ----------------------------------------------------------------------------- proposed (PJX)
def _pjx(ctx, ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3, lam=0.0):
    key = ("_pjx", ks, p, M, rounds)
    if key not in ctx:
        ctx[key] = pje_jury(ctx["Ftr"], ctx["ytr"], ks=ks, p=p, M=M, rounds=rounds, seed=ctx["seed"])
    e = ctx[key][-1]
    se = e["sd"] / e["cnt"].clamp(min=1).sqrt()
    z = (e["mean"] / (se + 1e-12)).numpy()
    return harm_flags(e, lam), -e["mean"].numpy(), z


def m_pjx(ctx, lam=0.0, M=32, rounds=3):
    """Proposed: peer-judged externality, multi-resolution soft-kNN utility (k=3,10,30), Bernoulli
    coalitions with p~U(0.2,0.8), self-consistent jury (3 rounds); remove iff externality < 0."""
    fl, sc, _ = _pjx(ctx, M=M, rounds=rounds, lam=lam)
    return fl, sc


def m_pjx_test(ctx, lam=2.0):
    """Proposed, high-confidence harm test: remove iff externality < -lam standard errors."""
    fl, sc, _ = _pjx(ctx, lam=lam)
    return fl, sc


def m_pjx_bal(ctx, per=50, lam=0.0):
    """Proposed, cluster-balanced jury: judges are importance-weighted so that every k-means cluster
    (about `per` points each) carries equal weight; targets subpopulation-balanced generalization
    without group labels."""
    from pje import cluster_balance_weights
    n = len(ctx["ytr"])
    key = ("_pjxbal", per)
    if key not in ctx:
        w = cluster_balance_weights(ctx["Ftr"], int(max(ctx["C"], n // per)), seed=ctx["seed"])
        ctx[key] = pje_jury(ctx["Ftr"], ctx["ytr"], ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3,
                            seed=ctx["seed"], base_w=w)
    e = ctx[key][-1]
    return harm_flags(e, lam), -e["mean"].numpy()


KSETS = [(3, 10, 30), (10,), (1, 3, 10), (3, 10), (10, 30), (30,), (3,)]


def m_pjx_cfg(ctx, lo=0.2, hi=0.8, kset=0, rounds=3, M=32):
    """Ablation entry point: coalition law U[lo,hi], resolution set KSETS[kset], rounds, M."""
    fl, sc, _ = _pjx(ctx, ks=KSETS[int(kset)], p=(float(lo), float(hi)), M=int(M), rounds=int(rounds))
    return fl, sc


def m_pjx_k10(ctx):
    """Ablation: single resolution k=10."""
    fl, sc, _ = _pjx(ctx, ks=(10,))
    return fl, sc


def m_pjx_nojury(ctx):
    """Ablation: one round (no jury refinement)."""
    fl, sc, _ = _pjx(ctx, rounds=1)
    return fl, sc


def m_pjx_loo(ctx):
    """Ablation: LOO externality (grand coalition only, p -> 1), one round, k=10."""
    from pje import externality_knn
    F, y = ctx["Ftr"], ctx["ytr"]
    from pilot_lt import teacher_knn_soft
    t, _ = teacher_knn_soft(F, y, 10)
    t = t.numpy()
    return t < 0, -t


METHODS = {
    "none": lambda c: (np.zeros(len(c["ytr"]), bool), np.zeros(len(c["ytr"]))),
    "oracle": lambda c: (np.asarray(c["noisy"], bool), np.asarray(c["noisy"], float)),
    "enn": m_enn,
    "cl": m_cl,
    "rolt": m_rolt,
    "smallloss": m_smallloss,
    "aum": m_aum,
    "dataoob": m_dataoob,
    "knnshap_val": m_knnshap_val,
    "knnshap_self": m_knnshap_self,
    "knnshap_rv": m_knnshap_rv,
    "loocv_bz": m_loocv_banzhaf,
    "pjx": m_pjx,
    "pjx_test": m_pjx_test,
    "pjx_bal": m_pjx_bal,
    "pjx_cfg": m_pjx_cfg,
    "pjx_k10": m_pjx_k10,
    "pjx_nojury": m_pjx_nojury,
    "pjx_loo": m_pjx_loo,
}
