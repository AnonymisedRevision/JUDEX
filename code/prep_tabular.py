"""Fetch numeric OpenML classification datasets and store standardised, lifted features.

Lifting: x' = [x, c] / ||[x, c]|| with c = 10 sqrt(d) makes cosine-similarity rankings agree with
Euclidean-distance rankings to second order (cos = 1 - ||x-y||^2 / (2c^2) + O(c^-4)).
"""
import os
import numpy as np
import torch
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "datasets", "feats")
DATA_HOME = os.path.join(HOME, "datasets", "dl_openml")
SETS = {"letter": 6, "pendigits": 32, "satimage": 182, "magic": 1120, "phoneme": 1489, "electricity": 151}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, did in SETS.items():
        d = fetch_openml(data_id=did, as_frame=True, data_home=DATA_HOME, parser="auto")
        X = d.data.copy()
        for c in X.columns:
            if str(X[c].dtype) in ("category", "object"):
                X[c] = X[c].astype("category").cat.codes
        X = X.to_numpy(dtype=np.float64)
        ok = ~np.isnan(X).any(1)
        X = X[ok]
        y = LabelEncoder().fit_transform(np.asarray(d.target)[ok])
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        c = 10.0 * np.sqrt(X.shape[1])

        def lift(Z):
            Z = np.concatenate([Z, np.full((len(Z), 1), c)], 1)
            return Z / np.linalg.norm(Z, axis=1, keepdims=True)
        out = dict(ftr=torch.tensor(lift(Xtr), dtype=torch.float32), fte=torch.tensor(lift(Xte), dtype=torch.float32),
                   ytr=torch.as_tensor(ytr), yte=torch.as_tensor(yte))
        torch.save(out, os.path.join(OUT, f"tab_{name}.pt"))
        print(name, X.shape, "classes", len(np.unique(y)), "train", len(ytr))


if __name__ == "__main__":
    main()
