"""Benchmark data configurations built on cached embeddings."""
import os
import numpy as np
import torch
from common import FEATS, load_feats, inject_noise

SIZES = [500, 150, 45, 14, 4]


def build_lt(fine, coarse, rng, sizes=SIZES, n_coarse=20):
    """Per superclass, assign its fine subclasses long-tailed sizes (random order)."""
    f2c = {int(f): int(c) for f, c in zip(fine, coarse)}
    idx, tier, tof = [], [], {}
    for c in range(n_coarse):
        fs = sorted(f for f in f2c if f2c[f] == c)
        rng.shuffle(fs)
        for t, (f, s) in enumerate(zip(fs, sizes)):
            pool = np.where(fine == f)[0]
            idx.append(rng.choice(pool, size=s, replace=False))
            tier.append(np.full(s, t))
            tof[f] = t
    return np.concatenate(idx), np.concatenate(tier), tof


def get_data(name, feat, seed, n_val=1000):
    """Returns dict(Ftr, ytr, yclean, noisy, tier, Fte, yte, tier_te, C, Fval, yval)."""
    rng = np.random.default_rng(seed)
    if name.startswith("c100lt"):
        d = load_feats("cifar100", feat)
        fine_tr, coarse_tr = d["ytr"].numpy(), d["ctr"].numpy()
        idx, tier, tof = build_lt(fine_tr, coarse_tr, rng)
        Ftr = d["ftr"].float()[idx]
        yclean = coarse_tr[idx]
        C = 20
        if name == "c100lt_real":
            lab = np.load(os.path.join(FEATS, "cifar100n_labels.npz"))
            ynoisy = lab["noisy_coarse_label"][idx]
        else:  # c100lt_sym0.2 / c100lt_asym0.3
            if name.split("_")[1].startswith("sym"):
                ynoisy, _ = inject_noise(yclean, C, float(name.split("sym")[1]), "sym", rng)
            elif name.split("_")[1].startswith("asym"):
                ynoisy = asym_coarse(yclean, float(name.split("asym")[1]), rng, d)
            else:
                raise ValueError(name)
        tier_te = np.array([tof[int(f)] for f in d["yte"].numpy()])
        # clean validation set: drawn from the unused training pool, same LT composition is not
        # possible for tiny subclasses, so we draw uniformly from unused points of all subclasses
        unused = np.setdiff1d(np.arange(len(fine_tr)), idx)
        vidx = rng.choice(unused, size=n_val, replace=False)
        return dict(Ftr=Ftr, ytr=torch.as_tensor(ynoisy), yclean=yclean, noisy=ynoisy != yclean, tier=tier,
                    Fte=d["fte"].float(), yte=d["cte"], tier_te=tier_te, C=C,
                    Fval=d["ftr"].float()[vidx], yval=torch.as_tensor(coarse_tr[vidx]))
    if name.startswith("c10n") or name.startswith("c10sym") or name.startswith("c10asym"):
        d = load_feats("cifar10", feat)
        yclean_all = d["ytr"].numpy()
        perm = rng.permutation(len(yclean_all))
        vidx, tidx = perm[:n_val], perm[n_val:]
        if name.startswith("c10n"):
            lab = np.load(os.path.join(FEATS, "cifar10n_labels.npz"))
            key = {"c10n_worst": "worse_label", "c10n_rand1": "random_label1", "c10n_aggre": "aggre_label"}[name]
            ynoisy = lab[key][tidx]
        elif name.startswith("c10sym"):
            ynoisy, _ = inject_noise(yclean_all[tidx], 10, float(name[6:]), "sym", rng)
        else:  # c10asym0.4 : standard CIFAR-10 asymmetric flips
            ynoisy = asym_c10(yclean_all[tidx], float(name[7:]), rng)
        yclean = yclean_all[tidx]
        return dict(Ftr=d["ftr"].float()[tidx], ytr=torch.as_tensor(ynoisy), yclean=yclean,
                    noisy=ynoisy != yclean, tier=None, Fte=d["fte"].float(), yte=d["yte"], tier_te=None, C=10,
                    Fval=d["ftr"].float()[vidx], yval=torch.as_tensor(yclean_all[vidx]))
    if name.startswith("c100n") or name.startswith("c100sym"):
        d = load_feats("cifar100", feat)
        yclean_all = d["ytr"].numpy()
        perm = rng.permutation(len(yclean_all))
        vidx, tidx = perm[:n_val], perm[n_val:]
        if name == "c100n":
            lab = np.load(os.path.join(FEATS, "cifar100n_labels.npz"))
            ynoisy = lab["noisy_label"][tidx]
        else:
            ynoisy, _ = inject_noise(yclean_all[tidx], 100, float(name[7:]), "sym", rng)
        yclean = yclean_all[tidx]
        return dict(Ftr=d["ftr"].float()[tidx], ytr=torch.as_tensor(ynoisy), yclean=yclean,
                    noisy=ynoisy != yclean, tier=None, Fte=d["fte"].float(), yte=d["yte"], tier_te=None, C=100,
                    Fval=d["ftr"].float()[vidx], yval=torch.as_tensor(yclean_all[vidx]))
    if name.startswith("ng20lt"):
        # 20 Newsgroups, 5 superclasses with long-tailed subclasses (geometric sizes 400 -> 3)
        d = load_feats("20ng", feat)
        fine_tr, coarse_tr = d["ytr"].numpy(), d["ctr"].numpy()
        fine_te = d["yte"].numpy()
        idx, tier, tof = [], [], {}
        for c in range(5):
            fs = sorted(set(fine_tr[coarse_tr == c].tolist()))
            rng.shuffle(fs)
            m = len(fs)
            sizes = [int(round(400 * (3 / 400) ** (t / (m - 1)))) for t in range(m)]
            for f, s in zip(fs, sizes):
                pool = np.where(fine_tr == f)[0]
                idx.append(rng.choice(pool, size=min(s, len(pool)), replace=False))
                tt = 0 if s >= 300 else 1 if s >= 60 else 2 if s >= 25 else 3 if s >= 8 else 4
                tier.append(np.full(len(idx[-1]), tt))
                tof[f] = tt
        idx = np.concatenate(idx); tier = np.concatenate(tier)
        Ftr = d["ftr"].float()[idx]; yclean = coarse_tr[idx]; C = 5
        kind = name.split("_")[1]
        if kind.startswith("sym"):
            ynoisy, _ = inject_noise(yclean, C, float(kind[3:]), "sym", rng)
        else:  # asym: superclass -> next superclass (cyclic)
            rate = float(kind[4:])
            ynoisy = yclean.copy(); flip = rng.random(len(yclean)) < rate
            ynoisy[flip] = (yclean[flip] + 1) % C
        unused = np.setdiff1d(np.arange(len(fine_tr)), idx)
        vidx = rng.choice(unused, size=min(n_val, len(unused)), replace=False)
        return dict(Ftr=Ftr, ytr=torch.as_tensor(ynoisy), yclean=yclean, noisy=ynoisy != yclean, tier=tier,
                    Fte=d["fte"].float(), yte=d["cte"], tier_te=np.array([tof[int(f)] for f in fine_te]), C=C,
                    Fval=d["ftr"].float()[vidx], yval=torch.as_tensor(coarse_tr[vidx]))
    if name.startswith("agnews") or name.startswith("tab_"):
        if name.startswith("agnews"):
            d = load_feats("agnews", feat); kind = name.split("_")[1]
        else:  # tab_letter_sym0.4 (feat ignored)
            _, tname, kind = name.split("_")
            d = torch.load(os.path.join(FEATS, f"tab_{tname}.pt"), weights_only=True)
        yall = d["ytr"].numpy(); C = int(max(yall.max(), d["yte"].max())) + 1
        perm = rng.permutation(len(yall))
        nv = min(n_val, len(yall) // 10)
        vidx, tidx = perm[:nv], perm[nv:]
        yclean = yall[tidx]
        if kind.startswith("sym"):
            ynoisy, _ = inject_noise(yclean, C, float(kind[3:]), "sym", rng)
        else:
            rate = float(kind[4:])
            ynoisy = yclean.copy(); flip = rng.random(len(yclean)) < rate
            ynoisy[flip] = (yclean[flip] + 1) % C
        return dict(Ftr=d["ftr"].float()[tidx], ytr=torch.as_tensor(ynoisy), yclean=yclean,
                    noisy=ynoisy != yclean, tier=None, Fte=d["fte"].float(), yte=d["yte"], tier_te=None, C=C,
                    Fval=d["ftr"].float()[vidx], yval=torch.as_tensor(yall[vidx]))
    raise ValueError(name)


def asym_c10(y, rate, rng):
    """Class-dependent CIFAR-10 flips as used in the paper: truck->automobile, bird->airplane, deer->horse and
    dog->cat, each with probability `rate` (the sequential mapping cancels cat->dog flips; overall noise 0.4*4/10)."""
    m = {9: 1, 2: 0, 4: 7, 3: 5, 5: 3}
    y = y.copy()
    flip = rng.random(len(y)) < rate
    for s, t in m.items():
        y[(y == s) & flip] = t
    return y


def asym_coarse(y, rate, rng, d):
    """Structured superclass noise: each superclass flips to its most-confused superclass
    (nearest class-mean in feature space)."""
    F = d["ftr"].float()
    c = d["ctr"].numpy()
    mu = torch.stack([F[c == k].mean(0) for k in range(20)])
    mu = torch.nn.functional.normalize(mu, dim=1)
    S = mu @ mu.T
    S.fill_diagonal_(-1)
    target = S.argmax(1).numpy()
    y = y.copy()
    flip = rng.random(len(y)) < rate
    y[flip] = target[y[flip]]
    return y
