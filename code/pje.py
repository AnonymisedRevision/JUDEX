"""Peer-judged externality (PJE) for kNN learners.

For random coalitions T (Bernoulli(p) subsets of the current dataset D), every point j outside T acts
as a judge with its own (noisy) label. The marginal contribution of a player i to judge j under the
soft kNN utility u(T, j) = (1/k) sum_{l in N_k^T(j)} 1[y_l = y_j] is
    i in T :  (1/k) (1[y_i=y_j] - 1[y_{(k+1)}=y_j])   if i in N_k^T(j)     (removal of i)
    i not in T (candidate outside D): (1/k) (1[y_i=y_j] - 1[y_{(k)}=y_j])  if sim(j,i) > s_k(j)  (insertion)
Per-coalition sums are recorded so that the across-coalition spread can be used for harm testing.
"""
import numpy as np
import torch
from common import DEV, knn, fdtype


@torch.no_grad()
def externality_kernel(F, y, k=10, p=0.5, M=32, seed=0, tau=0.05, judge_w=None, chunk=4096):
    """Kernel-weighted (Nadaraya-Watson over the top-k) utility. Judge j's utility for coalition T is
    u_j(T) = sum_{l in N_k^T(j)} w_jl 1[y_l=y_j] / sum w_jl, with w = exp(sim/tau). The marginal
    contribution of i in N_k^T(j) is u_j(T) - u_j(T \\ i), where the (k+1)-th neighbour enters."""
    n = len(y)
    g = torch.Generator(device=DEV).manual_seed(seed)
    yl = y.to(DEV)
    Fd = F.to(DEV, fdtype(F))
    jw = torch.ones(n, device=DEV) if judge_w is None else torch.as_tensor(judge_w, device=DEV, dtype=torch.float32)
    s1 = torch.zeros(n, device=DEV); s2 = torch.zeros(n, device=DEV); cnt = torch.zeros(n, device=DEV)
    for m in range(M):
        pm = p if not isinstance(p, tuple) else float(p[0] + (p[1] - p[0]) * torch.rand(1, generator=g, device=DEV))
        inT = torch.rand(n, generator=g, device=DEV) < pm
        Tidx = inT.nonzero().squeeze(1); J = (~inT).nonzero().squeeze(1)
        I, S = knn(Fd[J], Fd[Tidx], k + 1, chunk=chunk)
        I = Tidx[I]
        a = (yl[I] == yl[J][:, None]).float()
        w = torch.exp((S - S[:, :1]) / tau)  # stabilised weights
        A = (w[:, :k] * a[:, :k]).sum(1, keepdim=True)
        B = w[:, :k].sum(1, keepdim=True)
        u_with = A / B
        A_wo = A - w[:, :k] * a[:, :k] + w[:, k:k + 1] * a[:, k:k + 1]
        B_wo = B - w[:, :k] + w[:, k:k + 1]
        contrib = (u_with - A_wo / B_wo) * jw[J][:, None]
        cm = torch.zeros(n, device=DEV)
        cm.scatter_add_(0, I[:, :k].reshape(-1), contrib.reshape(-1))
        s1 += cm * inT; s2 += cm * cm * inT; cnt += inT.float()
    mean = s1 / cnt.clamp(min=1)
    var = (s2 / cnt.clamp(min=1) - mean ** 2).clamp(min=0)
    return dict(mean=mean.cpu(), sd=var.sqrt().cpu(), cnt=cnt.cpu())


@torch.no_grad()
def externality_knn(F, y, k=10, p=0.5, M=32, seed=0, D=None, judges="all", chunk=4096, judge_w=None):
    """Return dict with mean externality (per coalition, summed over judges), sd across coalitions,
    number of coalitions in which each point was evaluated.
    F: (n,d) normalised features; y: (n,) labels; D: bool mask of current dataset (default all).
    judges: 'all' -> every point outside T judges; 'D' -> only points of D outside T judge.
    p: float or (lo, hi) tuple for p ~ U[lo, hi] per coalition."""
    n = len(y)
    g = torch.Generator(device=DEV).manual_seed(seed)
    yl = y.to(DEV)
    Fd = F.to(DEV, fdtype(F))
    Dm = torch.ones(n, dtype=torch.bool, device=DEV) if D is None else torch.as_tensor(D, device=DEV)
    s1 = torch.zeros(n, device=DEV)
    s2 = torch.zeros(n, device=DEV)
    cnt = torch.zeros(n, device=DEV)
    Ridx = (~Dm).nonzero().squeeze(1)
    jw = torch.ones(n, device=DEV) if judge_w is None else torch.as_tensor(judge_w, device=DEV, dtype=torch.float32)
    for m in range(M):
        pm = p if not isinstance(p, tuple) else float(p[0] + (p[1] - p[0]) * torch.rand(1, generator=g, device=DEV))
        u = torch.rand(n, generator=g, device=DEV)
        inT = Dm & (u < pm)
        Tidx = inT.nonzero().squeeze(1)
        jm = (~inT) if judges == "all" else (Dm & ~inT)
        J = jm.nonzero().squeeze(1)
        if len(Tidx) <= k + 1 or len(J) == 0:
            continue
        I, S = knn(Fd[J], Fd[Tidx], k + 1, chunk=chunk)
        I = Tidx[I]
        lab = yl[I]
        yj = yl[J][:, None]
        agree = (lab == yj).float()
        contrib = (agree[:, :k] - agree[:, k:k + 1]) / k * jw[J][:, None]
        cm = torch.zeros(n, device=DEV)
        cm.scatter_add_(0, I[:, :k].reshape(-1), contrib.reshape(-1))
        # candidates outside D: insertion marginal contribution
        if len(Ridx) > 0:
            sk = S[:, k - 1:k]  # similarity of k-th neighbour in T
            agree_k = agree[:, k - 1:k]
            for s in range(0, len(J), chunk):
                Jc = J[s:s + chunk]
                sim = (Fd[Jc] @ Fd[Ridx].T).float()  # (c, |R|)
                enter = sim > sk[s:s + chunk]
                # exclude self (a judge that is itself a candidate)
                same = Jc[:, None] == Ridx[None, :]
                enter &= ~same
                ag = (yl[Ridx][None, :] == yl[Jc][:, None]).float()
                c = (ag - agree_k[s:s + chunk]) / k * enter.float()
                cm.index_add_(0, Ridx, c.sum(0))
        evalm = inT.clone()
        evalm[Ridx] = True
        s1 += cm * evalm
        s2 += cm * cm * evalm
        cnt += evalm.float()
    mean = s1 / cnt.clamp(min=1)
    var = (s2 / cnt.clamp(min=1) - mean ** 2).clamp(min=0)
    return dict(mean=mean.cpu(), sd=var.sqrt().cpu(), cnt=cnt.cpu())


@torch.no_grad()
def externality_multi(F, y, ks=(3, 10, 30), p=(0.2, 0.8), M=32, seed=0, judge_w=None, chunk=4096):
    """Multi-resolution externality: sum over neighbourhood sizes k of the soft-kNN externality,
    computed from a single (k_max+1)-NN search per coalition. Records per-coalition sums."""
    n = len(y)
    kmax = max(ks)
    g = torch.Generator(device=DEV).manual_seed(seed)
    yl = y.to(DEV)
    Fd = F.to(DEV, fdtype(F))
    jw = torch.ones(n, device=DEV) if judge_w is None else torch.as_tensor(judge_w, device=DEV, dtype=torch.float32)
    s1 = torch.zeros(n, device=DEV); s2 = torch.zeros(n, device=DEV); cnt = torch.zeros(n, device=DEV)
    for m in range(M):
        pm = p if not isinstance(p, tuple) else float(p[0] + (p[1] - p[0]) * torch.rand(1, generator=g, device=DEV))
        inT = torch.rand(n, generator=g, device=DEV) < pm
        Tidx = inT.nonzero().squeeze(1); J = (~inT).nonzero().squeeze(1)
        if len(Tidx) <= kmax + 1 or len(J) == 0:
            continue
        I, _ = knn(Fd[J], Fd[Tidx], kmax + 1, chunk=chunk)
        I = Tidx[I]
        agree = (yl[I] == yl[J][:, None]).float()
        wj = jw[J][:, None]
        cm = torch.zeros(n, device=DEV)
        for k in ks:
            contrib = (agree[:, :k] - agree[:, k:k + 1]) / k * wj
            cm.scatter_add_(0, I[:, :k].reshape(-1), contrib.reshape(-1))
        s1 += cm * inT; s2 += cm * cm * inT; cnt += inT.float()
    mean = s1 / cnt.clamp(min=1)
    var = (s2 / cnt.clamp(min=1) - mean ** 2).clamp(min=0)
    return dict(mean=mean.cpu(), sd=var.sqrt().cpu(), cnt=cnt.cpu())


def pje_jury(F, y, ks=(10,), p=(0.2, 0.8), M=32, rounds=3, seed=0, base_w=None):
    """Peer-judged externality with a self-consistent jury: judges in round t are the points whose
    externality in round t-1 is non-negative (players are always the full dataset). base_w are
    optional importance weights of judges (e.g. cluster-balancing) that define the target
    deployment distribution."""
    w = base_w
    hist = []
    for r in range(rounds):
        e = externality_multi(F, y, ks=ks, p=p, M=M, seed=seed + 7 * r, judge_w=w)
        w = (e["mean"] >= 0).float()
        if base_w is not None:
            w = w * torch.as_tensor(base_w, dtype=torch.float32)
        hist.append(e)
    return hist


@torch.no_grad()
def cluster_balance_weights(F, n_clusters, iters=30, seed=0):
    """Spherical k-means on the embeddings; judge weight = 1/|cluster| (normalised to mean one), so
    that every cluster carries equal total weight (a label-free proxy for subpopulation balance)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    X = torch.nn.functional.normalize(F.to(DEV, torch.float32), dim=1)
    n = X.shape[0]
    C = X[torch.randperm(n, generator=g, device=DEV)[:n_clusters]].clone()
    for _ in range(iters):
        a = (X @ C.T).argmax(1)
        C = torch.zeros_like(C).index_add_(0, a, X)
        C = torch.nn.functional.normalize(C, dim=1)
    a = (X @ C.T).argmax(1)
    sz = torch.bincount(a, minlength=n_clusters).float()
    w = 1.0 / sz[a]
    return (w / w.mean()).cpu()


def harm_flags(ext, lam=0.0):
    """Remove i iff mean externality < -lam * sd/sqrt(cnt) (lam=0: plain sign rule)."""
    se = ext["sd"] / ext["cnt"].clamp(min=1).sqrt()
    return (ext["mean"] < -lam * se).numpy()


def pje_clean(F, y, k=10, p=0.5, M=32, seed=0, lam=0.0, rounds=1, judges="all"):
    """Iterated peer-judged externality cleaning. Round 1 evaluates all points on the full data;
    subsequent rounds re-evaluate both kept points (removal) and removed points (re-entry) w.r.t.
    the current dataset, which is the best-response dynamics of the exit game."""
    n = len(y)
    D = np.ones(n, bool)
    hist = []
    for r in range(rounds):
        ext = externality_knn(F, y, k=k, p=p, M=M, seed=seed + 101 * r, D=D, judges=judges)
        newD = ~harm_flags(ext, lam)
        hist.append(int((~newD).sum()))
        if r > 0 and (newD == D).all():
            break
        D = newD
    return ~D, ext, hist
