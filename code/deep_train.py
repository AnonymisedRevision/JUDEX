"""End-to-end check: train a ResNet-18 from scratch on the raw images of a cleaned training set.

Cleaning decisions are computed on frozen DINOv2 embeddings (as in the main benchmark), the network
never sees the embeddings. Usage:
    python deep_train.py --data c100lt_real --methods none oracle enn cl pjx --seeds 0 --epochs 100
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import torchvision
from common import DEV
from datasets_cfg import get_data, build_lt
from bench import make_method

HOME = os.path.expanduser("~")


def raw_images(name, seed):
    """Return raw uint8 train images aligned with get_data(name)'s training order, and test images."""
    rng = np.random.default_rng(seed)
    if name.startswith("c100lt"):
        root = os.path.join(HOME, "datasets", "dl_cifar100_bin", "cifar-100-binary")
        raw = np.fromfile(os.path.join(root, "train.bin"), dtype=np.uint8).reshape(-1, 3074)
        fine, coarse = raw[:, 1].astype(np.int64), raw[:, 0].astype(np.int64)
        img = raw[:, 2:].reshape(-1, 3, 32, 32)
        idx, _, _ = build_lt(fine, coarse, rng)   # same RNG sequence as get_data
        te = np.fromfile(os.path.join(root, "test.bin"), dtype=np.uint8).reshape(-1, 3074)
        return img[idx], te[:, 2:].reshape(-1, 3, 32, 32)
    if name.startswith("c10"):
        d = torch.load(os.path.join(HOME, "datasets", "cifar10.pt"), weights_only=True)
        x = d["xtr"].numpy().transpose(0, 3, 1, 2)
        perm = rng.permutation(len(x))
        return x[perm[1000:]], d["xte"].numpy().transpose(0, 3, 1, 2)
    raise ValueError(name)


def resnet18(C):
    m = torchvision.models.resnet18(num_classes=C)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)  # CIFAR stem
    m.maxpool = nn.Identity()
    return m


def train_eval(Xtr, ytr, Xte, yte, C, epochs, seed, bs=128):
    torch.manual_seed(seed)
    mean = torch.tensor([0.507, 0.487, 0.441], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor([0.267, 0.256, 0.276], device=DEV).view(1, 3, 1, 1)
    Xtr = torch.as_tensor(Xtr).to(DEV); ytr = torch.as_tensor(ytr).to(DEV)
    Xte = torch.as_tensor(Xte).to(DEV); yte = torch.as_tensor(yte).to(DEV)
    net = resnet18(C).to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = epochs * ((len(ytr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=steps, pct_start=0.15)
    torch.backends.cudnn.benchmark = True
    n = len(ytr)
    t0 = time.time()
    for ep in range(epochs):
        if ep % 10 == 0:
            print(f"    epoch {ep} {time.time() - t0:.0f}s", flush=True)
        net.train()
        perm = torch.randperm(n, device=DEV)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            x = Xtr[b].float().div_(255)
            # random crop with 4-pixel padding + horizontal flip
            x = Fn.pad(x, (4, 4, 4, 4), mode="reflect")
            B = x.shape[0]
            oi = torch.randint(0, 9, (B,), device=DEV); oj = torch.randint(0, 9, (B,), device=DEV)
            ar = torch.arange(32, device=DEV)
            rows = (oi[:, None] + ar)[:, None, :, None]; cols = (oj[:, None] + ar)[:, None, None, :]
            x = x[torch.arange(B, device=DEV)[:, None, None, None], torch.arange(3, device=DEV)[None, :, None, None], rows, cols]
            flip = torch.rand(B, device=DEV) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = Fn.cross_entropy(net(x), ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward(); opt.step(); sched.step()
    net.eval()
    preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(yte), 500):
            x = ((Xte[s:s + 500].float() / 255 - mean) / std).contiguous(memory_format=torch.channels_last)
            preds.append(net(x).argmax(1))
    return torch.cat(preds).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c100lt_real")
    ap.add_argument("--methods", nargs="+", default=["none", "oracle", "enn", "pjx"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default="../results/deep.jsonl")
    args = ap.parse_args()
    for seed in args.seeds:
        D = get_data(args.data, "dinov2", seed)
        Xtr, Xte = raw_images(args.data, seed)
        assert len(Xtr) == len(D["ytr"])
        noisy = np.asarray(D["noisy"])
        ctx = dict(D, seed=seed, rate=float(noisy.mean()))
        yte = np.asarray(D["yte"])
        for name in args.methods:
            fl, _ = make_method(name)(ctx)
            fl = np.asarray(fl, bool)
            if name.endswith("@rate"):
                pass
            t0 = time.time()
            keep = ~fl
            pred = train_eval(Xtr[keep], D["ytr"].numpy()[keep], Xte, yte, D["C"], args.epochs, seed)
            corr = (pred == yte).astype(float)
            rec = dict(data=args.data, seed=seed, method=name, epochs=args.epochs, removed=int(fl.sum()),
                       acc=float(corr.mean()), time=time.time() - t0)
            if D["tier_te"] is not None:
                rec["tiers"] = [float(corr[D["tier_te"] == t].mean()) for t in range(5)]
                rec["tail"] = float(corr[D["tier_te"] >= 3].mean())
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
