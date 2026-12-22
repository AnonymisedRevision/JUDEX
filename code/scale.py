"""Scalability of JUDEX on AlleNoise (Section 5): wall-clock time and agreement for three implementations.

  exact : per-coalition exact GPU neighbour search (pje.pje_jury), as on the other benchmarks;
  graph : one global list of the L = 256 nearest neighbours of every example (exact GPU search), filtered to
          the players of each coalition (methods2.judex_graph);
  approx: the same, with the global list from an approximate index (NN-descent, pynndescent, CPU).
For random subsets of n training titles (and the full set), report the time of each stage, the sign agreement
of the final externalities with the exact implementation, the recall@31 of the approximate lists, and the
precision and recall of the removed set against the corrupted titles.
Output: ../results/v2/scale.jsonl
"""
import json
import time
import numpy as np
import torch
from common import DEV
from data2 import get_data2
from methods2 import global_lists, judex_graph
from pje import externality_multi, harm_flags

L = 256


def pje_jury(F, y, ks, p, M, rounds, seed, chunk=1024):
    """pje.pje_jury with a smaller query chunk (the similarity block of a 400k-example coalition)."""
    w = None
    hist = []
    for r in range(rounds):
        e = externality_multi(F, y, ks=ks, p=p, M=M, seed=seed + 7 * r, judge_w=w, chunk=chunk)
        w = (e["mean"] >= 0).float()
        hist.append(e)
    return hist


def prf(fl, noisy):
    tp = (fl & noisy).sum()
    return float(tp / max(fl.sum(), 1)), float(tp / max(noisy.sum(), 1))


def sync():
    torch.cuda.synchronize()
    return time.time()


def main():
    import pynndescent
    D = get_data2("allenoise", "mpnet", 10)
    Fall, yall, nall = D["Ftr"], D["ytr"], np.asarray(D["noisy"], bool)
    rng = np.random.default_rng(10)
    for n in (25000, 50000, 100000, 200000, len(yall)):
        idx = np.sort(rng.choice(len(yall), size=n, replace=False)) if n < len(yall) else np.arange(len(yall))
        F, y, noisy = Fall[idx], yall[idx], nall[idx]
        rec = dict(n=n)
        t = sync()
        e = pje_jury(F, y, ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3, seed=10)[-1]
        rec["t_exact"] = sync() - t
        a = e["mean"].numpy()
        fa = harm_flags(e)
        rec["exact_prec"], rec["exact_rec"] = prf(fa, noisy)
        t = sync()
        G = global_lists(F, L, chunk=512)
        rec["t_graph_build"] = sync() - t
        t = sync()
        hist = judex_graph(G, y, seed=10)
        rec["t_graph_coalitions"] = sync() - t
        b = hist[-1]["mean"].numpy()
        rec["graph_short"] = int(sum(h["short"] for h in hist))
        rec["graph_sign_agree"] = float(((a < 0) == (b < 0)).mean())
        rec["graph_prec"], rec["graph_rec"] = prf(b < 0, noisy)
        Gex = G.cpu().numpy()
        del G
        torch.cuda.empty_cache()
        t = time.time()
        nnd = pynndescent.NNDescent(F.numpy(), n_neighbors=L + 1, metric="cosine", n_jobs=16, random_state=0,
                                    low_memory=True)
        Ia, _ = nnd.neighbor_graph
        rec["t_approx_build"] = time.time() - t
        # remove each point itself from its list (wherever it appears) and keep L neighbours
        Ia = np.array([[v for v in row if v != r][:L] for r, row in enumerate(Ia)], dtype=np.int64)
        sub = np.arange(0, n, max(1, n // 2000))
        rec["approx_recall31"] = float(np.mean([len(set(Ia[i, :31]) & set(Gex[i, :31])) / 31 for i in sub]))
        Ga = torch.as_tensor(Ia, device=DEV)
        t = sync()
        hist = judex_graph(Ga, y, seed=10)
        rec["t_approx_coalitions"] = sync() - t
        c = hist[-1]["mean"].numpy()
        rec["approx_short"] = int(sum(h["short"] for h in hist))
        rec["approx_sign_agree"] = float(((a < 0) == (c < 0)).mean())
        rec["approx_prec"], rec["approx_rec"] = prf(c < 0, noisy)
        del Ga
        torch.cuda.empty_cache()
        with open("../results/v2/scale.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)


if __name__ == "__main__":
    main()
