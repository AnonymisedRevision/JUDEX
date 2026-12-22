"""Harm testing with false-discovery-rate control (Theorem: McDiarmid p-values + BY/BH).

Statistic: multi-resolution leave-one-out externality
    S_i = sum_k sum_{j in R_k(i)} (1/k) (1[y_i = Y_j] - 1[Y_{d_k(j)} = Y_j]),
where R_k(i) are the judges having i among their k nearest neighbours and d_k(j) is j's (k+1)-th
neighbour. Conditional on features, clean labels and y_i, S_i is a function of the independent noisy
labels {Y_l : l != i} with bounded differences c_il; McDiarmid gives the valid p-value
    p_i = exp(-2 (S_i)_-^2 / sum_l c_il^2)  under  H0_i : E[S_i | ...] >= 0.
Under symmetric noise the conditional mean is available in closed form, which identifies the true nulls.
"""
import argparse
import json
import numpy as np
import torch
from common import DEV, knn
from datasets_cfg import get_data


def by_bh(p, q, dependent=True):
    n = len(p)
    order = np.argsort(p)
    cn = np.sum(1.0 / np.arange(1, n + 1)) if dependent else 1.0
    thr = q * np.arange(1, n + 1) / (n * cn)
    ok = p[order] <= thr
    disc = np.zeros(n, bool)
    if ok.any():
        r = np.max(np.where(ok)[0])
        disc[order[:r + 1]] = True
    return disc


@torch.no_grad()
def loo_stat(F, ynoisy, yclean, eta, K, ks=(3, 10, 30)):
    n = len(ynoisy)
    kmax = max(ks)
    I, _ = knn(F, F, kmax + 1, exclude_diag=True)
    I = I.cpu().numpy()
    yn = np.asarray(ynoisy); yc = np.asarray(yclean)
    S = np.zeros(n); E = np.zeros(n)
    trip_i, trip_l, trip_w = [], [], []
    a = 1 - eta; b = eta / (K - 1)
    same_pair = a * a + (K - 1) * b * b          # P(Y_d = Y_j) if y_d = y_j
    diff_pair = 2 * a * b + (K - 2) * b * b      # P(Y_d = Y_j) if y_d != y_j
    judges = np.arange(n)
    for k in ks:
        P = I[:, :k]                 # players listed by judge j
        d = I[:, k]                  # displaced neighbour
        jj = np.repeat(judges, k)
        ii = P.reshape(-1)
        dd = np.repeat(d, k)
        term = (yn[ii] == yn[jj]).astype(float) - (yn[dd] == yn[jj]).astype(float)
        np.add.at(S, ii, term / k)
        e1 = np.where(yn[ii] == yc[jj], a, b)
        e2 = np.where(yc[dd] == yc[jj], same_pair, diff_pair)
        np.add.at(E, ii, (e1 - e2) / k)
        trip_i += [ii, ii]; trip_l += [jj, dd]; trip_w += [np.full(len(ii), 2.0 / k), np.full(len(ii), 1.0 / k)]
    ti = np.concatenate(trip_i); tl = np.concatenate(trip_l); tw = np.concatenate(trip_w)
    key = ti.astype(np.int64) * n + tl
    uk, inv = np.unique(key, return_inverse=True)
    cl = np.bincount(inv, weights=tw)
    V = np.bincount((uk // n).astype(np.int64), weights=cl ** 2, minlength=n)
    return S, E, V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c100lt_sym0.2")
    ap.add_argument("--feat", default="dinov2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    D = get_data(args.data, args.feat, args.seed)
    noisy = np.asarray(D["noisy"]); yc = np.asarray(D["yclean"]); yn = D["ytr"].numpy()
    eta = float(args.data.split("sym")[1]) if "sym" in args.data else float(noisy.mean())
    K = D["C"]
    S, E, V = loo_stat(D["Ftr"], yn, yc, eta, K)
    pval = np.where(S < 0, np.exp(-2 * np.minimum(S, 0) ** 2 / np.maximum(V, 1e-12)), 1.0)
    null = E >= 0
    from scipy.stats import norm
    eta_hat = float((S < 0).mean())  # crude plug-in noise-rate estimate (fraction of negative externalities)
    p_norm = norm.cdf(S / np.sqrt(np.maximum(eta_hat * V, 1e-12)))
    out = dict(data=args.data, feat=args.feat, seed=args.seed, frac_null=float(null.mean()),
               frac_harmful_noisy=float((~null)[noisy].mean()), frac_harmful_clean=float((~null)[~noisy].mean()),
               corr_S_E=float(np.corrcoef(S, E)[0, 1]))
    res = []
    for q in (0.01, 0.05, 0.1, 0.2):
        for dep, name, pv in ((True, "BY", pval), (False, "BH", pval), (False, "BH-normal", p_norm), (True, "BY-normal", p_norm)):
            disc = by_bh(pv, q, dep)
            nd = int(disc.sum())
            fdp = float((disc & null).sum() / max(nd, 1))
            res.append(dict(q=q, proc=name, discoveries=nd, fdp=fdp,
                            power=float((disc & ~null).sum() / max((~null).sum(), 1)),
                            frac_noisy=float(noisy[disc].mean()) if nd else float("nan"),
                            noisy_recall=float(disc[noisy].mean())))
            print(f"q={q:.2f} {name}: disc={nd:5d} FDP={fdp:.3f} power={res[-1]['power']:.3f} "
                  f"noisy-frac={res[-1]['frac_noisy']:.3f} noisy-recall={res[-1]['noisy_recall']:.3f}", flush=True)
    # plain sign rule for reference
    sign = S < 0
    out["sign_rule"] = dict(discoveries=int(sign.sum()), fdp=float((sign & null).sum() / max(sign.sum(), 1)),
                            noisy_recall=float(sign[noisy].mean()))
    out["tests"] = res
    print(json.dumps({k: v for k, v in out.items() if k != "tests"}, indent=1))
    with open(f"../results/fdr_{args.data}_{args.feat}_s{args.seed}.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
