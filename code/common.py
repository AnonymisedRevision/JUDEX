"""Shared utilities: kNN on GPU, logistic regression, noise injection, metrics."""
import os
import numpy as np
import torch
import torch.nn.functional as F

HOME = os.path.expanduser("~")
FEATS = os.path.join(HOME, "datasets", "feats")
DEV = "cuda"


# ----------------------------------------------------------------------------- data
def fdtype(F):
    """fp16 for high-dimensional embeddings, fp32 for low-dimensional (tabular) features."""
    return torch.float32 if F.shape[1] <= 128 else torch.float16


def load_feats(dataset, model):
    d = torch.load(os.path.join(FEATS, f"{dataset}_{model}.pt"), weights_only=True)
    return {k: v for k, v in d.items()}


def inject_noise(y, num_classes, rate, kind="sym", rng=None, T=None):
    """Return noisy labels and boolean mask of corrupted entries.
    kind='sym': uniform over the other classes. kind='asym': y -> perm[y] (pair flip / given map).
    kind='T': sample from a full transition matrix T (rows sum to one)."""
    rng = np.random.default_rng(0) if rng is None else rng
    y = np.asarray(y).copy()
    n = len(y)
    if kind == "sym":
        flip = rng.random(n) < rate
        off = rng.integers(1, num_classes, size=n)
        yn = np.where(flip, (y + off) % num_classes, y)
    elif kind == "pair":
        flip = rng.random(n) < rate
        yn = np.where(flip, (y + 1) % num_classes, y)
    elif kind == "T":
        cum = np.cumsum(T[y], axis=1)
        u = rng.random(n)[:, None]
        yn = (u > cum).sum(1)
    else:
        raise ValueError(kind)
    return yn, yn != y


# ----------------------------------------------------------------------------- kNN
@torch.no_grad()
def knn(Fq, Fd, k, exclude_diag=False, chunk=2048):
    """Top-k cosine neighbours of queries Fq among database Fd (both L2-normalised).
    If exclude_diag, query i is assumed to be database row i and is excluded."""
    dt = torch.float32 if Fd.shape[1] <= 128 else torch.float16  # fp32 for low-dim (tabular, lifted)
    Fq = Fq.to(DEV, dt)
    Fd = Fd.to(DEV, dt)
    nq = Fq.shape[0]
    chunk = min(chunk, max(256, int(4e8 // max(Fd.shape[0], 1))))  # similarity block of at most ~1.6 GB
    I = torch.empty(nq, k, dtype=torch.long, device=DEV)
    S = torch.empty(nq, k, dtype=torch.float32, device=DEV)
    for s in range(0, nq, chunk):
        sim = (Fq[s:s + chunk] @ Fd.T).float()
        if exclude_diag:
            r = torch.arange(sim.shape[0], device=DEV)
            sim[r, r + s] = -1e4
        v, i = sim.topk(k, dim=1)
        I[s:s + chunk] = i
        S[s:s + chunk] = v
    return I, S


@torch.no_grad()
def knn_predict(Ftr, ytr, Fte, k, num_classes, weights=None):
    I, S = knn(Fte, Ftr, k)
    lab = ytr.to(DEV)[I]
    w = torch.ones_like(S) if weights is None else weights
    votes = torch.zeros(Fte.shape[0], num_classes, device=DEV)
    votes.scatter_add_(1, lab, w)
    # tie-break toward nearest neighbour: add tiny bonus to label of the 1-NN
    votes.scatter_add_(1, lab[:, :1], torch.full_like(S[:, :1], 1e-3))
    return votes.argmax(1).cpu()


# ----------------------------------------------------------------------------- logistic regression
def train_logreg(X, y, num_classes, wd=1e-3, iters=150, sample_weight=None, init=None):
    """Multinomial logistic regression (L2-regularised), full-batch L-BFGS on GPU."""
    X = X.to(DEV, torch.float32)
    y = y.to(DEV)
    n, d = X.shape
    W = torch.zeros(d, num_classes, device=DEV, requires_grad=True)
    b = torch.zeros(num_classes, device=DEV, requires_grad=True)
    if init is not None:
        with torch.no_grad():
            W.copy_(init[0]); b.copy_(init[1])
    sw = None if sample_weight is None else sample_weight.to(DEV, torch.float32)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X @ W + b
        l = F.cross_entropy(logits, y, reduction="none")
        l = l.mean() if sw is None else (l * sw).sum() / sw.sum()
        loss = l + 0.5 * wd * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach(), b.detach()


def train_logreg_sgd(X, y, num_classes, wd=1e-7, epochs=20, bs=2048, lr=2e-2, seed=0):
    """Multinomial logistic regression by mini-batch Adam with a cosine schedule, for problems whose full-batch
    logits do not fit in GPU memory (400k examples x 5,692 classes). probe_convergence.py checks it: on CIFAR-100N
    it reaches the objective of the exact L-BFGS solution, and on AlleNoise the weight decay was set on the
    validation half with the uncleaned training set (with thousands of classes the total penalty adds up, so the
    1e-4 used elsewhere would underfit badly)."""
    torch.manual_seed(seed)
    X = X.to(DEV, torch.float32)
    y = y.to(DEV)
    n, d = X.shape
    W = torch.zeros(d, num_classes, device=DEV, requires_grad=True)
    b = torch.zeros(num_classes, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    total, step = epochs * int(np.ceil(n / bs)), 0
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for s in range(0, n, bs):
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / total))
            i = perm[s:s + bs]
            loss = F.cross_entropy(X[i] @ W + b, y[i]) + 0.5 * wd * (W * W).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return W.detach(), b.detach()


@torch.no_grad()
def logreg_proba(Wb, X, chunk=8192):
    W, b = Wb
    return torch.cat([torch.softmax(X[s:s + chunk].to(DEV, torch.float32) @ W + b, dim=1).cpu()
                      for s in range(0, len(X), chunk)])


def crossval_proba(X, y, num_classes, folds=5, wd=1e-3, seed=0):
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    P = torch.zeros(n, num_classes)
    for f in range(folds):
        te = perm[f::folds]
        tr = np.setdiff1d(perm, te)
        Wb = train_logreg(X[tr], y[tr], num_classes, wd=wd)
        P[te] = logreg_proba(Wb, X[te])
    return P


# ----------------------------------------------------------------------------- metrics
def detection_metrics(removed, noisy):
    removed = np.asarray(removed, bool)
    noisy = np.asarray(noisy, bool)
    tp = (removed & noisy).sum()
    prec = tp / max(removed.sum(), 1)
    rec = tp / max(noisy.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    return dict(removed=int(removed.sum()), precision=float(prec), recall=float(rec), f1=float(f1))
