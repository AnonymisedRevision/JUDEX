"""Many MLPs trained at once, one per cleaned training set, with batched matrix products.

Each model m has its own training subset, initialization, per-epoch shuffling, number of steps (epochs x
ceil(n_m / batch)), learning-rate schedule and Adam/AdamW state, exactly as if it were trained alone with
torch.optim (two hidden layers, ReLU, cross-entropy, the last batch of an epoch smaller). Only the random
streams differ from separate training. Used for the interpolating MLP (Adam 1e-3, 150 epochs, no
regularization) and the regularized MLP (AdamW, weight decay 0.05, dropout 0.5, 20 epochs, cosine schedule).
"""
import math
import numpy as np
import torch
import torch.nn.functional as Fn
from common import DEV


def _init(M, fan_in, fan_out, g):
    bound = 1.0 / math.sqrt(fan_in)
    W = (torch.rand(M, fan_in, fan_out, generator=g, device=DEV) * 2 - 1) * bound
    b = (torch.rand(M, fan_out, generator=g, device=DEV) * 2 - 1) * bound
    return W, b


@torch.no_grad()
def train_mlps(X, y, C, keeps, epochs=150, hidden=1024, bs=512, lr=1e-3, wd=0.0, drop=0.0, cosine=False, seed=0):
    """X: (n, d) features, y: (n,) labels, keeps: list of M boolean masks (numpy). Returns the stacked
    parameters (W1, b1, W2, b2, W3, b3), with a leading model dimension."""
    M = len(keeps)
    X = X.to(DEV, torch.float32)
    y = y.to(DEV)
    d = X.shape[1]
    g = torch.Generator(device=DEV).manual_seed(seed)
    P = []
    for fi, fo in ((d, hidden), (hidden, hidden), (hidden, C)):
        W, b = _init(M, fi, fo, g)
        P += [W, b]
    mom = [torch.zeros_like(p) for p in P]
    vel = [torch.zeros_like(p) for p in P]
    subsets = [torch.as_tensor(np.where(k)[0], device=DEV) for k in keeps]
    nm = torch.tensor([max(1, len(s_)) for s_ in subsets], device=DEV)
    nb = torch.clamp((nm + bs - 1) // bs, min=1)
    total = epochs * nb
    Tmax = int(total.max())
    nmax = int(nm.max())
    PERM = torch.zeros(M, nmax, dtype=torch.long, device=DEV)
    ar = torch.arange(bs, device=DEV)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    steps = torch.zeros(M, device=DEV)
    nb_cpu = nb.tolist()
    total_cpu = total.tolist()
    for t in range(Tmax):
        # models that start a new epoch at this step get a fresh permutation of their own subset
        for m in range(M):
            if t < total_cpu[m] and t % nb_cpu[m] == 0:
                sm = subsets[m]
                PERM[m, :len(sm)] = sm[torch.randperm(len(sm), generator=g, device=DEV)]
        active = (t < total).float()
        j = t % nb
        pos = (j * bs)[:, None] + ar[None, :]
        mask = (pos < nm[:, None]).float() * active[:, None]
        idx = PERM.gather(1, pos.clamp(max=nmax - 1))
        xb = X[idx]
        yb = y[idx]
        with torch.enable_grad():
            Pg = [p_.detach().requires_grad_(True) for p_ in P]
            h = torch.relu(torch.baddbmm(Pg[1][:, None, :], xb, Pg[0]))
            if drop > 0:
                h = h * (torch.rand(h.shape, generator=g, device=DEV) >= drop) / (1 - drop)
            h = torch.relu(torch.baddbmm(Pg[3][:, None, :], h, Pg[2]))
            if drop > 0:
                h = h * (torch.rand(h.shape, generator=g, device=DEV) >= drop) / (1 - drop)
            out = torch.baddbmm(Pg[5][:, None, :], h, Pg[4])
            ce = Fn.cross_entropy(out.reshape(-1, C), yb.reshape(-1), reduction="none").view(M, bs)
            loss = ((ce * mask).sum(1) / mask.sum(1).clamp(min=1)).sum()
            grads = torch.autograd.grad(loss, Pg)
        steps += active
        if cosine:
            lr_m = lr * 0.5 * (1 + torch.cos(math.pi * float(t) / total.float()))
        else:
            lr_m = torch.full((M,), lr, device=DEV)
        lr_m = lr_m * active
        c1 = 1 - beta1 ** steps.clamp(min=1)
        c2 = 1 - beta2 ** steps.clamp(min=1)
        b1 = torch.where(active > 0, beta1, 1.0)
        b2 = torch.where(active > 0, beta2, 1.0)
        for p_, gr, m1, v1 in zip(P, grads, mom, vel):
            shape = (M,) + (1,) * (p_.dim() - 1)
            a_ = active.view(shape)
            l_ = lr_m.view(shape)
            if wd > 0:
                p_.mul_(1 - l_ * wd)
            m1.mul_(b1.view(shape)).add_(gr * ((1 - beta1) * a_))
            v1.mul_(b2.view(shape)).addcmul_(gr, gr * ((1 - beta2) * a_))
            p_.sub_(l_ * (m1 / c1.view(shape)) / ((v1 / c2.view(shape)).sqrt() + eps))
    return P


@torch.no_grad()
def predict_mlps(P, Xe, chunk=4096):
    """Predicted labels of every model on Xe: (M, n_e) numpy array."""
    out = []
    for s in range(0, len(Xe), chunk):
        x = Xe[s:s + chunk].to(DEV, torch.float32)
        h = torch.relu(torch.einsum("nd,mdh->mnh", x, P[0]) + P[1][:, None, :])
        h = torch.relu(torch.baddbmm(P[3][:, None, :], h, P[2]))
        o = torch.baddbmm(P[5][:, None, :], h, P[4])
        out.append(o.argmax(2).cpu())
    return torch.cat(out, 1).numpy()
