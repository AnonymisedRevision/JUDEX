"""Exact (Monte Carlo, 2e5 draws) probabilities of the events of Theorem 3 under symmetric noise, next to
the McDiarmid and Hoeffding bounds stated in the paper.

Configurations (leave-one-out statistic with the multi-resolution kNN utility, resolutions K):
  (G) a clean member i of a rare group G of m members with clean label b, isolated as in Lemma 2. Its
      jurors are the other m-1 members. Each juror lists the other members first (random order) and then
      the outsiders nearest to the group, which have clean label a != b and are shared by all members.
      Event: i is kept (statistic >= 0). For comparison: kNN editing with k neighbours (m-1 members and
      k-m+1 outsiders) removes i when the plurality of its neighbours' labels differs from b.
  (H) a corrupted head example i (clean a, observed c != a) listed by 30 jurors with clean label a at
      ranks 1..30 (so about k jurors at resolution k); displaced neighbours are distinct head examples.
      Event: i is removed (statistic < 0).
Output: ../results/v2/theory_exact.json and a printed table.
"""
import json
import os
import numpy as np

KSET = (3, 10, 30)
DRAWS = 200_000


def noisy(clean, K, eta, size, rng):
    """Symmetric noise: keep the label with prob 1-eta, else a uniformly random other label."""
    flip = rng.random(size) < eta
    off = rng.integers(1, K, size=size)
    return np.where(flip, (clean + off) % K, clean)


def rare_member(m, K, eta, rng, draws=DRAWS):
    b, a = 0, 1
    kmax = max(KSET)
    n_out = kmax + 1
    J = m - 1                                    # jurors: the other members
    yj = noisy(b, K, eta, (draws, J), rng)       # jurors' noisy labels
    yo = noisy(a, K, eta, (draws, n_out), rng)   # shared outsiders' noisy labels
    stat = np.zeros(draws)
    E = 0.0
    c = {}                                       # bounded differences per label (for McDiarmid)
    beta = eta / (K - 1)
    lam = (1 - eta) - (2 * (1 - eta) * beta + (K - 2) * beta ** 2)
    mu = (1 - eta) - ((1 - eta) ** 2 + (K - 1) * beta ** 2)
    for j in range(J):
        # juror j's list: the other m-1 members (i and the J-1 other jurors) in random order, then outsiders
        others = [("i", None)] + [("j", t) for t in range(J) if t != j]
        order = rng.permutation(len(others))
        lst = [others[o] for o in order] + [("o", t) for t in range(n_out)]
        ell = [p for p, e in enumerate(lst) if e[0] == "i"][0] + 1       # rank of i (1-based)
        for k in KSET:
            if k < ell:
                continue
            w = 1.0 / (len(KSET) * k)
            d = lst[k]                                                    # (k+1)-th neighbour (0-based k)
            yd = yj[:, d[1]] if d[0] == "j" else yo[:, d[1]]
            stat += w * ((yj[:, j] == b).astype(float) - (yd == yj[:, j]).astype(float))
            E += w * (mu if d[0] == "j" else lam)
            c[("j", j)] = c.get(("j", j), 0.0) + 2 * w
            c[d] = c.get(d, 0.0) + w
    V = sum(v * v for v in c.values())
    keep = float((stat >= 0).mean())
    bound = 1 - np.exp(-2 * E * E / V) if V > 0 else 1.0
    return keep, float(bound), E


def enn_remove(m, k, K, eta, rng, draws=DRAWS):
    b, a = 0, 1
    nm = min(m - 1, k)
    labs = np.concatenate([noisy(b, K, eta, (draws, nm), rng), noisy(a, K, eta, (draws, k - nm), rng)], 1)
    # neighbours in order: the members first (they are nearer), then outsiders; ties go to the nearest
    cnt = np.zeros((draws, K))
    np.add.at(cnt, (np.repeat(np.arange(draws), k), labs.reshape(-1)), 1.0)
    cnt[np.arange(draws), labs[:, 0]] += 1e-3
    remove = float((cnt.argmax(1) != b).mean())
    kappa = 1 - K * eta / (K - 1)
    bound = 1 - np.exp(-((k - 2 * m + 2) ** 2) * kappa ** 2 / (2 * k)) if k >= 2 * m else float("nan")
    return remove, float(bound)


def head_corrupted(K, eta, rng, draws=DRAWS, njur=30):
    a, c_obs = 0, 1
    yj = noisy(a, K, eta, (draws, njur), rng)
    stat = np.zeros(draws)
    E, V = 0.0, 0.0
    beta = eta / (K - 1)
    sumsq = (1 - eta) ** 2 + (K - 1) * beta ** 2
    gamma = (1 - eta) * (1 - K * eta / (K - 1))
    for j in range(njur):
        ell = j + 1                              # juror j lists i at rank j+1
        cj = 0.0
        for k in KSET:
            if k < ell:
                continue
            w = 1.0 / (len(KSET) * k)
            yd = noisy(a, K, eta, draws, rng)    # distinct displaced head example
            stat += w * ((yj[:, j] == c_obs).astype(float) - (yd == yj[:, j]).astype(float))
            E += w * (beta - sumsq)
            cj += 2 * w
            V += w * w
        V += cj * cj
    remove = float((stat < 0).mean())
    bound = 1 - np.exp(-2 * E * E / V)
    return remove, float(bound), E, gamma


def main():
    rng = np.random.default_rng(0)
    out = {"rare": [], "enn": [], "head": []}
    for K in (20, 5):
        for eta in (0.2, 0.4):
            r, bnd, E, g = head_corrupted(K, eta, rng)
            out["head"].append(dict(K=K, eta=eta, remove=r, bound=bnd))
            print(f"(H) K={K} eta={eta}: P(remove corrupted head) = {r:.4f}  bound {bnd:.3f}")
            for m in (2, 3, 4, 6, 8, 14):
                keep, b, E = rare_member(m, K, eta, rng)
                out["rare"].append(dict(K=K, eta=eta, m=m, keep=keep, bound=b))
                line = f"(G) K={K} eta={eta} m={m:2d}: P(keep clean member) = {keep:.4f}  bound {b:.3f} |"
                for k in (3, 10, 30):
                    rem, bk = enn_remove(m, k, K, eta, rng)
                    out["enn"].append(dict(K=K, eta=eta, m=m, k=k, remove=rem, bound=bk))
                    line += f" ENN k={k}: P(remove) {rem:.3f} (bound {bk:.3f})"
                print(line, flush=True)
    os.makedirs("../results/v2", exist_ok=True)
    with open("../results/v2/theory_exact.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
