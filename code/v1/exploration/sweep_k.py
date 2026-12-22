"""Sweep neighbourhood size for fit (student) vs externality (teacher) cleaning, with memorising learners."""
import argparse
import numpy as np
import torch
from common import DEV, load_feats, inject_noise, knn, knn_predict, detection_metrics
from pilot_lt import build_lt, student_knn, teacher_knn_soft
from diag_lt import train_mlp


@torch.no_grad()
def teacher_banzhaf(Fx, y, k, p=0.5, M=32, seed=0):
    """Coalition-averaged externality: for random coalitions T (inclusion prob p), judges j not in T,
    effect of i in T on j's soft-kNN utility relative to the next neighbour in T."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    n = len(y)
    yl = y.to(DEV)
    Fd = Fx.to(DEV, torch.float16)
    tot = torch.zeros(n, device=DEV)
    cnt = torch.zeros(n, device=DEV)
    for m in range(M):
        inT = torch.rand(n, generator=g, device=DEV) < p
        Tidx = inT.nonzero().squeeze(1)
        J = (~inT).nonzero().squeeze(1)
        I, _ = knn(Fd[J], Fd[Tidx], k + 1)
        I = Tidx[I]
        lab = yl[I]
        agree = (lab == yl[J][:, None]).float()
        contrib = (agree[:, :k] - agree[:, k:k + 1]) / k
        tot.scatter_add_(0, I[:, :k].reshape(-1), contrib.reshape(-1))
        cnt.scatter_add_(0, Tidx, torch.ones(len(Tidx), device=DEV))
    # normalise: average per coalition in which i participates, rescaled by judges fraction
    return (tot / cnt.clamp(min=1)).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov2")
    ap.add_argument("--rate", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    d = load_feats("cifar100", args.model)
    ftr_all, fine_tr, coarse_tr = d["ftr"].float(), d["ytr"].numpy(), d["ctr"].numpy()
    fte, fine_te, coarse_te = d["fte"].float(), d["yte"].numpy(), d["cte"].numpy()
    idx, tier, tof = build_lt(fine_tr, coarse_tr, rng)
    Ftr = ftr_all[idx]; yclean = coarse_tr[idx]; C = 20
    ynoisy, noisy = inject_noise(yclean, C, args.rate, "sym", rng)
    ytr = torch.as_tensor(ynoisy)
    tier_te = np.array([tof[int(f)] for f in fine_te]); yte = torch.as_tensor(coarse_te)

    flags = {"none": np.zeros(len(ytr), bool), "oracle": noisy}
    for k in (1, 3, 5, 10, 20):
        agree, ok = student_knn(Ftr, ytr, k, C)
        flags[f"student_k{k}"] = ~ok.numpy()
        t, cnt = teacher_knn_soft(Ftr, ytr, k)
        flags[f"teacher_k{k}"] = (t < 0).numpy()
    for k in (5, 10):
        tb = teacher_banzhaf(Ftr, ytr, k, p=0.5, M=32)
        flags[f"teacherBZ_k{k}"] = (tb < 0).numpy()
    for name, fl in flags.items():
        keep = torch.as_tensor(~fl)
        Fk, yk = Ftr[keep], ytr[keep]
        res = []
        for kk in (1, 10):
            pred = knn_predict(Fk, yk, fte, kk, C)
            res.append((pred == yte).float().numpy())
        m = train_mlp(Fk, yk, C, epochs=150)
        with torch.no_grad():
            pm = m(fte.to(DEV)).argmax(1).cpu()
        res.append((pm == yte).float().numpy())
        det = detection_metrics(fl, noisy)
        tail_rm = fl[(~noisy) & (tier >= 3)].mean()
        head_rm = fl[(~noisy) & (tier == 0)].mean()
        s = " | ".join(f"{nm}={r.mean():.4f} t34={r[tier_te >= 3].mean():.3f}" for nm, r in zip(("1NN", "10NN", "MLP"), res))
        print(f"{name:16s} R={det['recall']:.3f} P={det['precision']:.3f} tailRm={tail_rm:.3f} headRm={head_rm:.3f} | {s}", flush=True)


if __name__ == "__main__":
    main()
