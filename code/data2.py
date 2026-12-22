"""Benchmarks of the revised evaluation (v2), built on the cached embeddings used by datasets_cfg.py.

Differences from v1 (datasets_cfg.get_data):
  * Every test set is split once into a validation half and a test half. The split uses a fixed seed that
    does not depend on the run seed and is stratified by subpopulation (fine class) or class. The
    validation half is used only for tuning and as the deployment-distribution clean pool of the
    privileged baseline. The test half is used only for reporting.
  * All training examples are used. The privileged baseline with clean labels from the training
    distribution receives the clean labels of a random subset of the training set (re-annotation).
  * Asymmetric CIFAR-100-LT noise uses one superclass map for both encoders (nearest superclass mean in
    the DINOv2 space). CIFAR-10 asymmetric noise follows the standard protocol (Patrini et al., CVPR 2017):
    truck->automobile, bird->airplane, deer->horse and cat<->dog, flipped simultaneously.
  * Long-tailed benchmarks carry in-distribution weights for the test examples (training frequency of the
    subclass over its test frequency), so that in-distribution accuracy is reported next to the
    subpopulation-balanced accuracy.
"""
import os
import numpy as np
import torch
from common import FEATS, load_feats, inject_noise
from datasets_cfg import build_lt

SPLIT_SEED = 2027
DEV_SEEDS = (0, 1)              # seeds already used during development (v1 exploration)
EVAL_SEEDS = (10, 11, 12, 13, 14)
DEV_BENCH = ("c100lt", "c10n", "c100n", "c10asym")   # benchmarks whose images were used in development
LT_RARE_TIER = 3                # tiers >= 3 are the rare subpopulations


def split_half(groups, seed=SPLIT_SEED):
    """Stratified half split of a test set. Returns (val_idx, test_idx)."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    va, te = [], []
    for g in np.unique(groups):
        idx = rng.permutation(np.where(groups == g)[0])
        h = len(idx) // 2
        va.append(idx[:h])
        te.append(idx[h:])
    return np.sort(np.concatenate(va)), np.sort(np.concatenate(te))


_C100_MAP = None


def c100_superclass_map():
    """Most similar other superclass of each CIFAR-100 superclass (cosine of DINOv2 class means)."""
    global _C100_MAP
    if _C100_MAP is None:
        d = load_feats("cifar100", "dinov2")
        F = d["ftr"].float()
        c = d["ctr"].numpy()
        mu = torch.nn.functional.normalize(torch.stack([F[c == k].mean(0) for k in range(20)]), dim=1)
        S = mu @ mu.T
        S.fill_diagonal_(-1)
        _C100_MAP = S.argmax(1).numpy()
    return _C100_MAP


def asym_c10_standard(y, rate, rng):
    """Standard CIFAR-10 class-dependent noise (simultaneous flips, cat<->dog included)."""
    m = {9: 1, 2: 0, 4: 7, 3: 5, 5: 3}
    y = np.asarray(y)
    yn = y.copy()
    flip = rng.random(len(y)) < rate
    for s, t in m.items():
        yn[(y == s) & flip] = t
    return yn


def _indist_weights(sub_tr, sub_eval):
    """Weight of each evaluation example: training count of its subclass over its evaluation count."""
    ntr = np.bincount(sub_tr, minlength=int(max(sub_tr.max(), sub_eval.max())) + 1).astype(float)
    nev = np.bincount(sub_eval, minlength=len(ntr)).astype(float)
    w = ntr[sub_eval] / np.maximum(nev[sub_eval], 1)
    return w / w.mean()


def _finish(D, rng, n_priv):
    """Add the privileged clean pools: a re-annotated random subset of the training set (training
    distribution) and an equally large random subset of the validation half (deployment distribution)."""
    n = len(D["yclean"])
    m = min(n_priv, len(D["yva"]))
    D["priv_rv"] = np.sort(rng.choice(n, size=m, replace=False))
    D["priv_dep"] = np.sort(rng.choice(len(D["yva"]), size=m, replace=False))
    D["rate"] = float(np.mean(D["noisy"]))
    return D


def get_data2(name, feat, seed):
    """Returns a dict with the noisy training set (Ftr, ytr), the clean labels and corruption mask, the
    subpopulation structure (tier, sub; None without designed structure), the validation half (Fva, yva,
    tier_va, w_va) and test half (Fte, yte, tier_te, w_te) of the test set, the privileged pools and C."""
    rng = np.random.default_rng(seed)
    if name.startswith("c100lt"):
        d = load_feats("cifar100", feat)
        fine_tr, coarse_tr = d["ytr"].numpy(), d["ctr"].numpy()
        idx, tier, tof = build_lt(fine_tr, coarse_tr, rng)
        yclean = coarse_tr[idx]
        sub = fine_tr[idx]
        C = 20
        kind = name.split("_")[1]
        if kind == "real":
            ynoisy = np.load(os.path.join(FEATS, "cifar100n_labels.npz"))["noisy_coarse_label"][idx]
        elif kind.startswith("sym"):
            ynoisy, _ = inject_noise(yclean, C, float(kind[3:]), "sym", rng)
        elif kind.startswith("asym"):
            tgt = c100_superclass_map()
            ynoisy = yclean.copy()
            flip = rng.random(len(yclean)) < float(kind[4:])
            ynoisy[flip] = tgt[yclean[flip]]
        else:
            raise ValueError(name)
        fine_te, coarse_te = d["yte"].numpy(), d["cte"].numpy()
        va, te = split_half(fine_te)
        tier_all = np.array([tof[int(f)] for f in fine_te])
        D = dict(Ftr=d["ftr"].float()[idx], ytr=torch.as_tensor(ynoisy), yclean=yclean, noisy=ynoisy != yclean,
                 tier=tier, sub=sub, C=C,
                 Fva=d["fte"].float()[va], yva=coarse_te[va], tier_va=tier_all[va], w_va=_indist_weights(sub, fine_te[va]),
                 Fte=d["fte"].float()[te], yte=coarse_te[te], tier_te=tier_all[te], w_te=_indist_weights(sub, fine_te[te]))
        return _finish(D, rng, min(1000, len(idx) // 5))
    if name.startswith("ng20lt"):
        d = load_feats("20ng", feat)
        fine_tr, coarse_tr = d["ytr"].numpy(), d["ctr"].numpy()
        fine_te, coarse_te = d["yte"].numpy(), d["cte"].numpy()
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
        idx = np.concatenate(idx)
        tier = np.concatenate(tier)
        yclean = coarse_tr[idx]
        sub = fine_tr[idx]
        C = 5
        kind = name.split("_")[1]
        if kind.startswith("sym"):
            ynoisy, _ = inject_noise(yclean, C, float(kind[3:]), "sym", rng)
        else:  # asym: superclass -> next superclass (cyclic)
            ynoisy = yclean.copy()
            flip = rng.random(len(yclean)) < float(kind[4:])
            ynoisy[flip] = (yclean[flip] + 1) % C
        va, te = split_half(fine_te)
        tier_all = np.array([tof[int(f)] for f in fine_te])
        D = dict(Ftr=d["ftr"].float()[idx], ytr=torch.as_tensor(ynoisy), yclean=yclean, noisy=ynoisy != yclean,
                 tier=tier, sub=sub, C=C,
                 Fva=d["fte"].float()[va], yva=coarse_te[va], tier_va=tier_all[va], w_va=_indist_weights(sub, fine_te[va]),
                 Fte=d["fte"].float()[te], yte=coarse_te[te], tier_te=tier_all[te], w_te=_indist_weights(sub, fine_te[te]))
        return _finish(D, rng, min(1000, len(idx) // 5))
    # ---------------------------------------------------------------- benchmarks without designed structure
    if name.startswith(("c10n", "c10sym", "c10asym")):
        d = load_feats("cifar10", feat)
        yclean = d["ytr"].numpy()
        C = 10
        if name.startswith("c10n"):
            lab = np.load(os.path.join(FEATS, "cifar10n_labels.npz"))
            key = {"c10n_worst": "worse_label", "c10n_rand1": "random_label1", "c10n_aggre": "aggre_label"}[name]
            ynoisy = lab[key]
        elif name.startswith("c10sym"):
            ynoisy, _ = inject_noise(yclean, C, float(name[6:]), "sym", rng)
        else:
            ynoisy = asym_c10_standard(yclean, float(name[7:]), rng)
        Ftr, Fte_all, yte_all = d["ftr"].float(), d["fte"].float(), d["yte"].numpy()
    elif name.startswith(("c100n", "c100sym")):
        d = load_feats("cifar100", feat)
        yclean = d["ytr"].numpy()
        C = 100
        if name == "c100n":
            ynoisy = np.load(os.path.join(FEATS, "cifar100n_labels.npz"))["noisy_label"]
        else:
            ynoisy, _ = inject_noise(yclean, C, float(name[7:]), "sym", rng)
        Ftr, Fte_all, yte_all = d["ftr"].float(), d["fte"].float(), d["yte"].numpy()
    elif name.startswith(("agnews", "tab_")):
        if name.startswith("agnews"):
            d = load_feats("agnews", feat)
            kind = name.split("_")[1]
        else:  # tab_letter_sym0.4 (feat ignored)
            _, tname, kind = name.split("_")
            d = torch.load(os.path.join(FEATS, f"tab_{tname}.pt"), weights_only=True)
        yclean = d["ytr"].numpy()
        C = int(max(yclean.max(), d["yte"].max())) + 1
        if kind.startswith("sym"):
            ynoisy, _ = inject_noise(yclean, C, float(kind[3:]), "sym", rng)
        else:
            ynoisy = yclean.copy()
            flip = rng.random(len(yclean)) < float(kind[4:])
            ynoisy[flip] = (yclean[flip] + 1) % C
        Ftr, Fte_all, yte_all = d["ftr"].float(), d["fte"].float(), d["yte"].numpy()
    elif name == "allenoise":
        # AlleNoise (AISTATS 2025): real seller noise, clean labels for every title; long tail of classes.
        d = torch.load(os.path.join(FEATS, f"allenoise_{feat}.pt"), weights_only=True)
        ynoisy, yclean = d["ytr"].numpy(), d["ctr"].numpy()
        yev = d["yte"].numpy()
        C = int(max(yclean.max(), ynoisy.max(), yev.max())) + 1
        cnt = np.bincount(yclean, minlength=C)
        def tiers(lab):
            c = cnt[lab]
            return np.where(c >= 300, 0, np.where(c >= 100, 1, np.where(c >= 30, 2, np.where(c >= 10, 3, 4))))
        va, te = split_half(yev)
        D = dict(Ftr=d["ftr"].float(), ytr=torch.as_tensor(ynoisy), yclean=yclean, noisy=ynoisy != yclean,
                 tier=tiers(yclean), sub=yclean, C=C,
                 Fva=d["fte"].float()[va], yva=yev[va], tier_va=tiers(yev[va]), w_va=None,
                 Fte=d["fte"].float()[te], yte=yev[te], tier_te=tiers(yev[te]), w_te=None)
        return _finish(D, rng, 1000)
    elif name == "food101n":
        d = torch.load(os.path.join(FEATS, f"food101n_{feat}.pt"), weights_only=True)
        Ftr, Fte_all, yte_all = d["ftr"].float(), d["fte"].float(), d["yte"].numpy()
        ynoisy = d["ytr"].numpy()
        # Food-101N has no clean labels; 'verified' marks training images with a human verification label
        # (1 = label correct, 0 = label wrong, -1 = not verified). Detection metrics use the verified subset.
        ver = d["verified"].numpy()
        yclean = ynoisy.copy()          # placeholder: unknown clean labels
        C = 101
        va, te = split_half(yte_all)
        D = dict(Ftr=Ftr, ytr=torch.as_tensor(ynoisy), yclean=yclean, noisy=(ver == 0), verified=ver,
                 tier=None, sub=None, C=C, Fva=Fte_all[va], yva=yte_all[va], tier_va=None, w_va=None,
                 Fte=Fte_all[te], yte=yte_all[te], tier_te=None, w_te=None)
        # privileged clean pools: verified-correct training images (training distribution) and the
        # validation half of the clean Food-101 test set (deployment distribution)
        okv = np.where(ver == 1)[0]
        D["priv_rv"] = np.sort(rng.choice(okv, size=min(1000, len(okv)), replace=False))
        D["priv_dep"] = np.sort(rng.choice(len(D["yva"]), size=1000, replace=False))
        # estimated noise rate from the verification labels
        D["rate"] = float((ver == 0).sum() / max((ver >= 0).sum(), 1))
        return D
    else:
        raise ValueError(name)
    va, te = split_half(yte_all)
    D = dict(Ftr=Ftr, ytr=torch.as_tensor(ynoisy), yclean=yclean, noisy=ynoisy != yclean, tier=None, sub=None, C=C,
             Fva=Fte_all[va], yva=yte_all[va], tier_va=None, w_va=None,
             Fte=Fte_all[te], yte=yte_all[te], tier_te=None, w_te=None)
    n_priv = 1000 if not name.startswith("tab_") else min(1000, len(yclean) // 10)
    return _finish(D, rng, n_priv)


def is_dev(name):
    return name.startswith(DEV_BENCH)
