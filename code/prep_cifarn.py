"""Download the CIFAR-10N / CIFAR-100N human labels (Wei et al., ICLR 2022) and convert them to .npz.

Source: https://github.com/UCSC-REAL/cifar-10-100n (files data/CIFAR-10_human.pt and data/CIFAR-100_human.pt).
The .pt files are pickled dictionaries of numpy arrays. They are read with torch.load(weights_only=True)
and an explicit allow-list of the numpy functions needed to rebuild arrays, so no other code can run.

Output: ~/datasets/feats/cifar10n_labels.npz and ~/datasets/feats/cifar100n_labels.npz.
Run prep_cifar.py first: the script checks that the clean labels match the official training order.

Usage:  python prep_cifarn.py
"""
import os
import urllib.request

import numpy as np
import numpy.dtypes as npd
import torch

DATA = os.path.join(os.path.expanduser("~"), "datasets")
OUT = os.path.join(DATA, "feats")
SRC = os.path.join(DATA, "dl_cifarn")
BASE = "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/"
FILES = {"CIFAR-10_human.pt": "cifar10n_labels.npz", "CIFAR-100_human.pt": "cifar100n_labels.npz"}


def allow_numpy():
    rec = np._core.multiarray._reconstruct
    safe = [(rec, "numpy.core.multiarray._reconstruct"), (rec, "numpy._core.multiarray._reconstruct"),
            (np.ndarray, "numpy.ndarray"), (np.dtype, "numpy.dtype")]
    safe += [(getattr(npd, n), f"numpy.dtypes.{n}") for n in dir(npd) if n.endswith("DType")]
    torch.serialization.add_safe_globals(safe)


def check_order():
    d = torch.load(os.path.join(DATA, "cifar10.pt"), weights_only=True)
    n10 = np.load(os.path.join(OUT, "cifar10n_labels.npz"))
    assert (d["ytr"].numpy() == n10["clean_label"]).all(), "CIFAR-10 order differs from CIFAR-10N"
    raw = np.fromfile(os.path.join(DATA, "dl_cifar100_bin", "cifar-100-binary", "train.bin"), dtype=np.uint8)
    raw = raw.reshape(-1, 3074)
    n100 = np.load(os.path.join(OUT, "cifar100n_labels.npz"))
    assert (raw[:, 1] == n100["clean_label"]).all(), "CIFAR-100 order differs from CIFAR-100N"
    print("training order matches the CIFAR-N label files")


def main():
    os.makedirs(SRC, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    allow_numpy()
    for src, dst in FILES.items():
        path = os.path.join(SRC, src)
        if not os.path.exists(path):
            urllib.request.urlretrieve(BASE + src, path)
        d = torch.load(path, weights_only=True)
        np.savez(os.path.join(OUT, dst), **{k: np.asarray(v) for k, v in d.items()})
        print("saved", os.path.join(OUT, dst), sorted(d))
    check_order()


if __name__ == "__main__":
    main()
