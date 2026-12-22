"""Checks of the theory for the revised paper (v2).

On the same 64 coalitions, the externality of every training example is judged by
  * the raw peer jury (unrefined, omega = 1)                     -> Theorem 1, Corollary 1(b): ratio kappa
  * the oracle jury (clean training examples only)               -> Proposition 1: ratio 1 - eta
  * the refined jury that JUDEX uses in its last round           -> Proposition 2 (bound eps_i)
  * the clean test half, reweighted to the training distribution (in-distribution target) and unweighted
    (subpopulation-balanced target).
Reported per group (corrupted, clean, clean head, clean rare): mean ratio to the in-distribution test-set
externality, Pearson correlations (overall and within groups), sign agreement, and the precision and recall
of the set the jury calls harmful among clean and clean-rare examples. Also: the share of examples whose sign
the bound of Proposition 2 certifies, density asymmetry (forward vs reverse purity per tier, clean labels),
the label-free version of the same diagnostic (noisy labels), and empty audiences.
Output: ../results/v2/theory2_<data>_<feat>.json
"""
import argparse
import json
import os
import numpy as np
import torch
from scipy.stats import pearsonr
from common import DEV, knn, fdtype
from data2 import get_data2, LT_RARE_TIER
from methods2 import rank_weights
from pje import pje_jury

KS = (3, 10, 30)


@torch.no_grad()
def judged(F, y_play, juror_sets, M=64, seed=0, p=(0.2, 0.8)):
    """juror_sets: list of (Fq, yq, wq, is_train_idx or None). For training jurors (is_train_idx given),
    only those outside the coalition judge. Returns one externality vector per juror set (normalized by the
    number of training jurors outside T for training sets and by the total weight for test sets), and the
    Proposition 2 bound for the refined jury versus the oracle jury (computed from set 2 and set 1)."""
    n = len(y_play)
    g = torch.Generator(device=DEV).manual_seed(seed)
    Fd = F.to(DEV, fdtype(F))
    yp = y_play.to(DEV)
    a = rank_weights(KS)
    kmax = max(KS)
    acc = [torch.zeros(n, device=DEV) for _ in juror_sets]
    eps = torch.zeros(n, device=DEV)
    cnt = torch.zeros(n, device=DEV)
    for m in range(M):
        pm = float(p[0] + (p[1] - p[0]) * torch.rand(1, generator=g, device=DEV))
        inT = torch.rand(n, generator=g, device=DEV) < pm
        T = inT.nonzero().squeeze(1)
        J = (~inT).nonzero().squeeze(1)
        cache = {}
        for s, (Fq, yq, wq, tr) in enumerate(juror_sets):
            if tr is not None:
                key = "train"
                Q, yy, ww, norm = Fd[J], yq.to(DEV)[J], wq.to(DEV)[J], float(len(J))
            else:
                key = id(Fq)
                Q, yy, ww, norm = Fq.to(DEV, fdtype(F)), yq.to(DEV), wq.to(DEV), float(wq.sum())
            if key not in cache:
                I, _ = knn(Q, Fd[T], kmax + 1)
                cache[key] = T[I]
            I = cache[key]
            agree = (yp[I] == yy[:, None]).float()
            cm = torch.zeros(n, device=DEV)
            for k in KS:
                c = (agree[:, :k] - agree[:, k:k + 1]) / k / len(KS) * ww[:, None]
                cm.scatter_add_(0, I[:, :k].reshape(-1), c.reshape(-1))
            acc[s] += cm * inT / norm
            if s == 2:   # refined jury: bound of Proposition 2 against the oracle weights of set 1
                dw = (juror_sets[2][2].to(DEV)[J] - juror_sets[1][2].to(DEV)[J]).abs()
                e = torch.zeros(n, device=DEV)
                e.scatter_add_(0, I[:, :kmax].reshape(-1), (a[None, :] * dw[:, None]).reshape(-1))
                eps += e * inT / norm
        cnt += inT.float()
    out = [(v / cnt.clamp(min=1)).cpu().numpy() for v in acc]
    return out, (eps / cnt.clamp(min=1)).cpu().numpy()


@torch.no_grad()
def purity(F, yclean, ynoisy, k=10):
    """Forward and reverse k-neighbourhood purity with clean labels and with noisy labels (label-free
    diagnostic), number of reverse neighbours, and the k-NN radius."""
    n = len(yclean)
    I, S = knn(F, F, k, exclude_diag=True)
    out = {}
    for tag, lab in (("clean", torch.as_tensor(yclean, device=DEV)), ("noisy", torch.as_tensor(ynoisy, device=DEV))):
        fwd = (lab[I] == lab[:, None]).float().mean(1)
        src = torch.arange(n, device=DEV)[:, None].expand(-1, k).reshape(-1)
        dst = I.reshape(-1)
        same = (lab[src] == lab[dst]).float()
        rc = torch.zeros(n, device=DEV).scatter_add_(0, dst, torch.ones_like(same))
        rev = torch.zeros(n, device=DEV).scatter_add_(0, dst, same) / rc.clamp(min=1)
        out[tag] = (fwd.cpu().numpy(), rev.cpu().numpy(), rc.cpu().numpy())
    return out, (1 - S[:, -1]).cpu().numpy()


def pr(peer, test, mask):
    """Precision and recall of the jury-harmful set (peer < 0) for the test-harmful set (test < 0)."""
    ph, th = (peer < 0) & mask, (test < 0) & mask
    return dict(n_jury=int(ph.sum()), n_test=int(th.sum()), precision=float((ph & th).sum() / max(ph.sum(), 1)),
                recall=float((ph & th).sum() / max(th.sum(), 1)))


def r_(x, y):
    return float(pearsonr(x, y)[0]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feat", default="dinov2")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    D = get_data2(args.data, args.feat, args.seed)
    noisy = np.asarray(D["noisy"], bool)
    tier = D["tier"]
    n = len(noisy)
    # the refined weights that JUDEX uses in its last round (default settings)
    hist = pje_jury(D["Ftr"], D["ytr"], ks=KS, p=(0.2, 0.8), M=32, rounds=3, seed=args.seed)
    w_ref = (hist[-2]["mean"] >= 0).float()
    final = hist[-1]["mean"].numpy()
    ones = torch.ones(n)
    w_orc = torch.as_tensor(~noisy, dtype=torch.float32)
    Fte, yte = D["Fte"], torch.as_tensor(np.asarray(D["yte"]))
    w_ind = torch.as_tensor(D["w_te"], dtype=torch.float32) if D["w_te"] is not None else torch.ones(len(yte))
    sets = [(None, D["ytr"], ones, True), (None, D["ytr"], w_orc, True), (None, D["ytr"], w_ref, True),
            (Fte, yte, w_ind, None), (Fte, yte, torch.ones(len(yte)), None)]
    (raw, orc, ref, t_ind, t_bal), eps = judged(D["Ftr"], D["ytr"], sets, seed=args.seed)
    groups = {"corrupted": noisy, "clean": ~noisy}
    if tier is not None:
        groups["clean_head"] = (~noisy) & (tier == 0)
        groups["clean_rare"] = (~noisy) & (tier >= LT_RARE_TIER)
    res = dict(rate=float(noisy.mean()), C=D["C"], n=n)
    for name, est in (("raw", raw), ("oracle", orc), ("refined", ref)):
        e = dict(r_all=r_(est, t_ind), sign_all=float(((est < 0) == (t_ind < 0)).mean()))
        for gname, gm in groups.items():
            e[gname] = dict(ratio=float(est[gm].mean() / t_ind[gm].mean()) if abs(t_ind[gm].mean()) > 0 else float("nan"),
                            r=r_(est[gm], t_ind[gm]), sign=float(((est[gm] < 0) == (t_ind[gm] < 0)).mean()),
                            peer_harmful=float((est[gm] < 0).mean()))
        for gname in ("clean", "clean_rare"):
            if gname in groups:
                e["pr_" + gname] = pr(est, t_ind, groups[gname])
                e["pr_bal_" + gname] = pr(est, t_bal, groups[gname])
        res[name] = e
    res["test_harmful"] = {g: dict(indist=float((t_ind[m] < 0).mean()), balanced=float((t_bal[m] < 0).mean()))
                           for g, m in groups.items()}
    # Proposition 2: bound and certification of the refined sign by the oracle-jury estimate
    res["prop2"] = dict(jury_error=float((w_ref.numpy() != w_orc.numpy()).mean()),
                        clean_dropped=float((w_ref.numpy()[~noisy] == 0).mean()),
                        corrupted_kept=float((w_ref.numpy()[noisy] == 1).mean()),
                        sign_ref_vs_oracle=float(((ref < 0) == (orc < 0)).mean()),
                        certified=float((eps < np.abs(orc)).mean()),
                        certified_given_nonzero=float((eps < np.abs(orc))[orc != 0].mean()),
                        bound_holds=float((np.abs(ref - orc) <= eps + 1e-9).mean()))
    # audiences of the deployed estimator
    z = final == 0
    res["audience"] = dict(empty=float(z.mean()), empty_corrupted=float(noisy[z].mean()) if z.any() else 0.0,
                           empty_n=int(z.sum()))
    # density asymmetry by tier (clean labels) and its label-free version (noisy labels)
    pu, rad = purity(D["Ftr"], D["yclean"], D["ytr"].numpy())
    if tier is not None:
        res["asym_by_tier"] = {}
        for t in range(int(tier.max()) + 1):
            m = (~noisy) & (tier == t)
            fc, rc_, cc = pu["clean"]
            fn, rn, _ = pu["noisy"]
            has = cc > 0
            res["asym_by_tier"][str(t)] = dict(fwd_clean=float(fc[m].mean()), rev_clean=float(rc_[m & has].mean()),
                                              fwd_noisy=float(fn[m].mean()), rev_noisy=float(rn[m & has].mean()),
                                              no_rev=float((~has[m]).mean()), n=int(m.sum()))
    # label-free strata: deciles of the 10-NN radius (density)
    q = np.quantile(rad, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(q, rad, side="right") - 1, 0, 9)
    fn, rn, cc = pu["noisy"]
    fc, rcl, _ = pu["clean"]
    res["asym_by_density_decile"] = [dict(fwd_noisy=float(fn[dec == d].mean()), rev_noisy=float(rn[(dec == d) & (cc > 0)].mean()),
                                          fwd_clean=float(fc[dec == d].mean()), rev_clean=float(rcl[(dec == d) & (cc > 0)].mean()),
                                          corrupted=float(noisy[dec == d].mean())) for d in range(10)]
    # scatter sample for figures
    rng = np.random.default_rng(0)
    sub = rng.choice(n, size=min(4000, n), replace=False)
    res["scatter"] = dict(raw=raw[sub].tolist(), ref=ref[sub].tolist(), test=t_ind[sub].tolist(),
                          noisy=noisy[sub].astype(int).tolist(), tier=(tier[sub].tolist() if tier is not None else None))
    os.makedirs("../results/v2", exist_ok=True)
    with open(f"../results/v2/theory2_{args.data}_{args.feat}{args.tag}.json", "w") as f:
        json.dump(res, f)
    show = {k: v for k, v in res.items() if k not in ("scatter", "asym_by_density_decile")}
    print(json.dumps(show, indent=1)[:4000])


if __name__ == "__main__":
    main()
