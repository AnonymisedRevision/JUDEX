"""Purity of the self-consistent jury across refinement rounds (supports Proposition 1)."""
import json
import numpy as np
from datasets_cfg import get_data
from pje import pje_jury

out = {}
for data in ("c100lt_real", "c100lt_sym0.4", "c100lt_asym0.3", "c10n_worst"):
    D = get_data(data, "dinov2", 0)
    noisy = np.asarray(D["noisy"])
    hist = pje_jury(D["Ftr"], D["ytr"], ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=4, seed=0)
    pur = [float(1 - noisy.mean())]
    for e in hist[:-1]:
        jury = e["mean"].numpy() >= 0
        pur.append(float(1 - noisy[jury].mean()))
    out[data] = pur
    print(data, "jury purity by round:", np.round(pur, 3), flush=True)
json.dump(out, open("../results/jury_purity.json", "w"))
