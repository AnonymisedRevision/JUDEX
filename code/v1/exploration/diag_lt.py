"""Diagnostics: which noisy points does the externality (teacher) score miss, and how do memorising
learners (1-NN, MLP) react to cleaning."""
import numpy as np
import torch
import torch.nn as nn
from common import DEV, load_feats, inject_noise, knn, knn_predict, train_logreg, logreg_proba, detection_metrics
from pilot_lt import build_lt, student_knn, teacher_knn_soft, SIZES


def train_mlp(X, y, C, epochs=300, hidden=1024, wd=0.0, seed=0):
    torch.manual_seed(seed)
    X = X.to(DEV, torch.float32); y = y.to(DEV)
    m = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                      nn.Linear(hidden, C)).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=wd)
    n = len(y)
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEV)
        for s in range(0, n, 512):
            b = perm[s:s + 512]
            loss = nn.functional.cross_entropy(m(X[b]), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


def main():
    rng = np.random.default_rng(0)
    d = load_feats("cifar100", "dinov2")
    ftr_all, fine_tr, coarse_tr = d["ftr"].float(), d["ytr"].numpy(), d["ctr"].numpy()
    fte, fine_te, coarse_te = d["fte"].float(), d["yte"].numpy(), d["cte"].numpy()
    idx, tier, tof = build_lt(fine_tr, coarse_tr, rng)
    Ftr = ftr_all[idx]; yclean = coarse_tr[idx]; C = 20
    ynoisy, noisy = inject_noise(yclean, C, 0.2, "sym", rng)
    ytr = torch.as_tensor(ynoisy)
    tier_te = np.array([tof[int(f)] for f in fine_te]); yte = torch.as_tensor(coarse_te)
    agree, loo_ok = student_knn(Ftr, ytr, 10, C)
    t, cnt = teacher_knn_soft(Ftr, ytr, 10)
    t, cnt, agree = t.numpy(), cnt.numpy(), agree.numpy()
    missed = noisy & (t >= 0)
    print("noisy missed by teacher:", missed.sum(), "of", noisy.sum())
    print("  audience==0 among missed:", (cnt[missed] == 0).mean(), " student agree mean among missed:", agree[missed].mean())
    print("audience==0 frac: clean head %.3f clean tail %.3f noisy %.3f" % (
        (cnt[(~noisy) & (tier == 0)] == 0).mean(), (cnt[(~noisy) & (tier >= 3)] == 0).mean(), (cnt[noisy] == 0).mean()))
    print("student agree mean: clean head %.3f clean tail %.3f noisy %.3f" % (
        agree[(~noisy) & (tier == 0)].mean(), agree[(~noisy) & (tier >= 3)].mean(), agree[noisy].mean()))
    flags = {"none": np.zeros(len(t), bool), "oracle": noisy, "student_enn": ~loo_ok.numpy(), "teacher": t < 0,
             "teacher_or_strong_student": (t < 0) | (agree <= 0.1)}
    for name, fl in flags.items():
        keep = torch.as_tensor(~fl)
        Fk, yk = Ftr[keep], ytr[keep]
        p1 = knn_predict(Fk, yk, fte, 1, C)
        m = train_mlp(Fk, yk, C, epochs=200)
        with torch.no_grad():
            pm = m(fte.to(DEV)).argmax(1).cpu()
        out = []
        for pred in (p1, pm):
            corr = (pred == yte).float().numpy()
            out.append((corr.mean(), [round(float(corr[tier_te == k].mean()), 3) for k in range(5)]))
        det = detection_metrics(fl, noisy)
        tail_rm = fl[(~noisy) & (tier >= 3)].mean()
        print(f"{name:26s} R={det['recall']:.3f} P={det['precision']:.3f} tailRm={tail_rm:.3f} | 1NN={out[0][0]:.4f} {out[0][1]} | MLP={out[1][0]:.4f} {out[1][1]}")


if __name__ == "__main__":
    main()
