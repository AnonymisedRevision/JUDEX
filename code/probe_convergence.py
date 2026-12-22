"""Convergence check of the mini-batch linear probe used when the n x C logits do not fit in GPU memory (AlleNoise).

(1) On CIFAR-100N, where the exact full-batch L-BFGS solution is available, compare objective and accuracy.
(2) On AlleNoise, compare training budgets by training objective and by accuracy on the VALIDATION half only, for
    the uncleaned training set. No test label is read.
"""
import json
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from common import DEV, train_logreg, logreg_proba
from data2 import get_data2


def train_sgd(X, y, C, wd, epochs, bs, lr, cosine=True, seed=0):
    torch.manual_seed(seed)
    X = X.to(DEV, torch.float32); y = y.to(DEV)
    n, d = X.shape
    W = torch.zeros(d, C, device=DEV, requires_grad=True)
    b = torch.zeros(C, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    total = epochs * int(np.ceil(n / bs))
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for s in range(0, n, bs):
            if cosine:
                for g in opt.param_groups:
                    g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * step / total))
            i = perm[s:s + bs]
            loss = F.cross_entropy(X[i] @ W + b, y[i]) + 0.5 * wd * (W * W).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
    return W.detach(), b.detach()


@torch.no_grad()
def objective(Wb, X, y, wd, chunk=8192):
    W, b = Wb
    t = 0.0
    for s in range(0, len(X), chunk):
        t += F.cross_entropy(X[s:s + chunk].to(DEV, torch.float32) @ W + b, y[s:s + chunk].to(DEV), reduction="sum").item()
    return t / len(X), 0.5 * wd * float((W * W).sum())


def acc(Wb, X, y):
    return float((logreg_proba(Wb, X).argmax(1).numpy() == np.asarray(y)).mean())


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "small":
        D = get_data2("c100n", "dinov2", 0)
        for wd in (1e-4, 1e-5):
            t = time.time(); Wb = train_logreg(D["Ftr"], D["ytr"], D["C"], wd=wd)
            ce, reg = objective(Wb, D["Ftr"], D["ytr"], wd)
            print(f"LBFGS wd={wd} obj={ce + reg:.4f} ce={ce:.4f} va={acc(Wb, D['Fva'], D['yva']):.4f} {time.time() - t:.0f}s", flush=True)
            for ep, bs, lr, cos in ((10, 4096, 2e-3, False), (30, 1024, 1e-2, True), (50, 1024, 3e-2, True)):
                t = time.time(); Wb = train_sgd(D["Ftr"], D["ytr"], D["C"], wd, ep, bs, lr, cos)
                ce, reg = objective(Wb, D["Ftr"], D["ytr"], wd)
                print(f"Adam  wd={wd} ep={ep} bs={bs} lr={lr} obj={ce + reg:.4f} ce={ce:.4f} va={acc(Wb, D['Fva'], D['yva']):.4f} {time.time() - t:.0f}s", flush=True)
    else:
        D = get_data2("allenoise", "mpnet", 10)
        va = np.setdiff1d(np.arange(len(D["yva"])), D["priv_dep"])
        Fva, yva = D["Fva"][torch.as_tensor(va)], np.asarray(D["yva"])[va]
        for wd, ep, bs, lr, cos in ((1e-5, 10, 4096, 2e-3, False), (1e-5, 20, 2048, 1e-2, True), (1e-6, 20, 2048, 1e-2, True),
                                    (1e-7, 20, 2048, 1e-2, True), (1e-6, 20, 2048, 3e-2, True), (1e-6, 60, 2048, 1e-2, True)):
            t = time.time(); Wb = train_sgd(D["Ftr"], D["ytr"], D["C"], wd, ep, bs, lr, cos)
            ce, reg = objective(Wb, D["Ftr"], D["ytr"], wd)
            print(f"wd={wd} ep={ep} bs={bs} lr={lr} obj={ce + reg:.4f} ce={ce:.4f} va={acc(Wb, Fva, yva):.4f} {time.time() - t:.0f}s", flush=True)
