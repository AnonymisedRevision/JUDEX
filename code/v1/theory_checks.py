"""Empirical checks of the theory.

E1 (self-validation identity): peer-judged externality (noisy training judges) vs. the externality on
    the clean test distribution, computed on the *same* coalitions.
E2 (density asymmetry): forward vs. reverse neighbourhood purity (clean labels) for head/tail points.
E3 (counterfactual truthfulness): does the label maximising the externality (reverse plurality) /
    the agreement score (forward plurality) equal the clean label?
Outputs JSON to ../results/theory_<data>_<feat>.json
"""
import argparse
import json
import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from common import DEV, knn, fdtype
from datasets_cfg import get_data


@torch.no_grad()
def coalition_externalities(F, y_judge_tr, Fte, y_judge_te, y_play, ks=(3, 10, 30), p=(0.2, 0.8), M=64, seed=0, w_te=None):
    """For the same coalitions T, compute per-judge-averaged externality of each player in T using
    (a) training points outside T as judges (labels y_judge_tr) and (b) test points as judges
    (labels y_judge_te). Player labels are y_play (the observed noisy labels)."""
    n = len(y_play)
    g = torch.Generator(device=DEV).manual_seed(seed)
    Fd = F.to(DEV, fdtype(F)); Ft = Fte.to(DEV, fdtype(Fte))
    yp = y_play.to(DEV); yjt = y_judge_tr.to(DEV); yje = y_judge_te.to(DEV)
    kmax = max(ks)
    acc_tr = torch.zeros(n, device=DEV); acc_te = torch.zeros(n, device=DEV); cnt = torch.zeros(n, device=DEV)
    wte = torch.ones(len(y_judge_te), device=DEV) if w_te is None else torch.as_tensor(w_te, device=DEV, dtype=torch.float32)
    for m in range(M):
        pm = float(p[0] + (p[1] - p[0]) * torch.rand(1, generator=g, device=DEV))
        inT = torch.rand(n, generator=g, device=DEV) < pm
        T = inT.nonzero().squeeze(1); J = (~inT).nonzero().squeeze(1)
        for Q, yq, acc, nj, wq in ((Fd[J], yjt[J], acc_tr, len(J), None), (Ft, yje, acc_te, float(wte.sum()), wte)):
            I, _ = knn(Q, Fd[T], kmax + 1)
            I = T[I]
            agree = (yp[I] == yq[:, None]).float()
            cm = torch.zeros(n, device=DEV)
            for k in ks:
                c = (agree[:, :k] - agree[:, k:k + 1]) / k
                if wq is not None:
                    c = c * wq[:, None]
                cm.scatter_add_(0, I[:, :k].reshape(-1), c.reshape(-1))
            acc += cm * inT / nj
        cnt += inT.float()
    return (acc_tr / cnt.clamp(min=1)).cpu().numpy(), (acc_te / cnt.clamp(min=1)).cpu().numpy()


@torch.no_grad()
def purity_and_truthfulness(F, yclean, ynoisy, k=10):
    n = len(yclean)
    I, _ = knn(F, F, k, exclude_diag=True)
    yc = torch.as_tensor(yclean, device=DEV); yn = torch.as_tensor(ynoisy, device=DEV)
    fwd_pur = (yc[I] == yc[:, None]).float().mean(1)
    # reverse neighbourhoods
    src = torch.arange(n, device=DEV)[:, None].expand(-1, k).reshape(-1)  # judge j
    dst = I.reshape(-1)  # player i in N_k(j)
    same = (yc[src] == yc[dst]).float()
    rev_cnt = torch.zeros(n, device=DEV).scatter_add_(0, dst, torch.ones_like(same))
    rev_pur = torch.zeros(n, device=DEV).scatter_add_(0, dst, same) / rev_cnt.clamp(min=1)
    C = int(max(yclean.max(), ynoisy.max())) + 1
    # counterfactual maximisers: reverse plurality of judges' noisy labels vs forward plurality
    rev_votes = torch.zeros(n, C, device=DEV).index_put_((dst, yn[src]), torch.ones_like(same), accumulate=True)
    fwd_votes = torch.zeros(n, C, device=DEV).scatter_add_(1, yn[I], torch.ones(n, k, device=DEV))
    rev_arg = rev_votes.argmax(1); fwd_arg = fwd_votes.argmax(1)
    has_rev = rev_cnt > 0
    return dict(fwd_pur=fwd_pur.cpu().numpy(), rev_pur=rev_pur.cpu().numpy(), rev_cnt=rev_cnt.cpu().numpy(),
                rev_truth=((rev_arg == yc) & has_rev).cpu().numpy(), has_rev=has_rev.cpu().numpy(),
                fwd_truth=(fwd_arg == yc).cpu().numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c100lt_sym0.2")
    ap.add_argument("--feat", default="dinov2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    D = get_data(args.data, args.feat, args.seed)
    noisy = np.asarray(D["noisy"]); tier = D["tier"]
    yclean = np.asarray(D["yclean"]); ynoisy = D["ytr"].numpy()
    yte = torch.as_tensor(D["yte"])
    out = {}
    # E1: same coalitions, noisy training judges vs clean test judges
    w_te = None
    if D["tier_te"] is not None:  # reweight balanced test judges to the training (long-tailed) distribution
        sizes = np.bincount(np.asarray(tier), minlength=5).astype(float)
        sizes_te = np.bincount(np.asarray(D["tier_te"]), minlength=5).astype(float)
        w_te = (sizes / sizes.sum()) / (sizes_te / sizes_te.sum())
        w_te = w_te[np.asarray(D["tier_te"])]
    ext_tr, ext_te = coalition_externalities(D["Ftr"], D["ytr"], D["Fte"], yte, D["ytr"], seed=args.seed, w_te=w_te)
    _, ext_bal = coalition_externalities(D["Ftr"], D["ytr"], D["Fte"], yte, D["ytr"], seed=args.seed, M=16)
    # student (fit) score: multi-resolution agreement with forward neighbours
    I, _ = knn(D["Ftr"], D["Ftr"], 30, exclude_diag=True)
    lab = D["ytr"].to(DEV)[I]; yl = D["ytr"].to(DEV)[:, None]
    fit = sum(((lab[:, :k] == yl).float().mean(1)) for k in (3, 10, 30)).cpu().numpy() / 3
    out["E1"] = dict(pearson=float(pearsonr(ext_tr, ext_te)[0]), spearman=float(spearmanr(ext_tr, ext_te)[0]),
                     sign_agree=float(((ext_tr < 0) == (ext_te < 0)).mean()),
                     slope=float(np.polyfit(ext_te, ext_tr, 1)[0]),
                     fit_pearson=float(pearsonr(fit, ext_te)[0]), fit_spearman=float(spearmanr(fit, ext_te)[0]))
    groups = {"noisy": noisy}
    if tier is not None:
        groups.update({"clean_head": (~noisy) & (tier == 0), "clean_tail": (~noisy) & (tier >= 3)})
    else:
        groups.update({"clean": ~noisy})
    out["E1_groups"] = {g: dict(ext_test=float(ext_te[m].mean()), ext_peer=float(ext_tr[m].mean()),
                                ext_balanced=float(ext_bal[m].mean()), frac_bal_harmful=float((ext_bal[m] < 0).mean()),
                                fit=float(fit[m].mean()), frac_test_harmful=float((ext_te[m] < 0).mean()),
                                frac_peer_harmful=float((ext_tr[m] < 0).mean()))
                        for g, m in groups.items()}
    # save subsample for scatter plots
    rng = np.random.default_rng(0)
    sub = rng.choice(len(noisy), size=min(4000, len(noisy)), replace=False)
    out["scatter"] = dict(ext_tr=ext_tr[sub].tolist(), ext_te=ext_te[sub].tolist(), fit=fit[sub].tolist(),
                          noisy=noisy[sub].astype(int).tolist(),
                          tier=(tier[sub].tolist() if tier is not None else None))
    # E2/E3
    pt = purity_and_truthfulness(D["Ftr"], yclean, ynoisy, k=10)
    if tier is not None:
        res = {}
        for t in range(5):
            m = (~noisy) & (tier == t)
            res[str(t)] = dict(fwd_pur=float(pt["fwd_pur"][m].mean()), rev_pur=float(pt["rev_pur"][m & pt["has_rev"]].mean()),
                               rev_cnt=float(pt["rev_cnt"][m].mean()), no_rev=float((~pt["has_rev"][m]).mean()),
                               fwd_truth=float(pt["fwd_truth"][m].mean()),
                               rev_truth_given_rev=float(pt["rev_truth"][m & pt["has_rev"]].mean()))
        out["E23_by_tier"] = res
    m = noisy
    out["E23_noisy"] = dict(fwd_truth=float(pt["fwd_truth"][m].mean()),
                            rev_truth_given_rev=float(pt["rev_truth"][m & pt["has_rev"]].mean()),
                            rev_cnt=float(pt["rev_cnt"][m].mean()))
    with open(f"../results/theory_{args.data}_{args.feat}.json", "w") as f:
        json.dump(out, f)
    print(json.dumps({k: v for k, v in out.items() if k != "scatter"}, indent=1))


if __name__ == "__main__":
    main()
