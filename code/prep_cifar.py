"""Download CIFAR-10 and CIFAR-100 and store them in the layout read by extract_features.py, deep_train.py
and qual_fig.py:

  ~/datasets/cifar10.pt                                         uint8 images (N, 32, 32, 3) and int64 labels
  ~/datasets/dl_cifar100_bin/cifar-100-binary/{train,test}.bin  official CIFAR-100 binary version

Both keep the official order of the training images, which is the order of the CIFAR-10N / CIFAR-100N
human labels (prep_cifarn.py checks this).

Usage:  python prep_cifar.py
"""
import os
import tarfile
import urllib.request

import torch
from torchvision.datasets import CIFAR10

DATA = os.path.join(os.path.expanduser("~"), "datasets")
URL100 = "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz"


def cifar10():
    out = os.path.join(DATA, "cifar10.pt")
    if os.path.exists(out):
        print("exists:", out)
        return
    root = os.path.join(DATA, "dl_cifar10")
    tr = CIFAR10(root, train=True, download=True)
    te = CIFAR10(root, train=False, download=True)
    d = dict(xtr=torch.from_numpy(tr.data), ytr=torch.tensor(tr.targets, dtype=torch.int64),
             xte=torch.from_numpy(te.data), yte=torch.tensor(te.targets, dtype=torch.int64))
    torch.save(d, out)
    print("saved", out)


def cifar100():
    root = os.path.join(DATA, "dl_cifar100_bin")
    if os.path.exists(os.path.join(root, "cifar-100-binary", "train.bin")):
        print("exists:", root)
        return
    os.makedirs(root, exist_ok=True)
    tgz = os.path.join(root, "cifar-100-binary.tar.gz")
    if not os.path.exists(tgz):
        urllib.request.urlretrieve(URL100, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(root, filter="data")
    print("extracted", root)


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    cifar10()
    cifar100()
