"""Fine-tuning check (v2): the DINOv2 ViT-S/14 encoder is fine-tuned end to end, with a linear head, on the raw
images of the cleaned CIFAR-100-LT training set. Cleaning decisions are computed on the frozen embeddings.

Training: images upsampled to --res pixels, random crop (4-pixel padding at 32 px) and horizontal flip, AdamW
(learning rate 2e-5 for the encoder and 1e-3 for the head, weight decay 0.05), cosine schedule, bfloat16
autocast, batch size 64. Accuracy on the test half (balanced, in-distribution reweighted, rare tiers).
Usage: python finetune.py --data c100lt_real --seeds 10 11 12 --methods none oracle judex ...
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from data2 import get_data2, LT_RARE_TIER
from deep_train2 import raw_lt
from bench2 import parse_spec
from methods2 import METHODS2
from common import DEV

os.environ.setdefault("HF_HUB_OFFLINE", "1")


def build(C, res):
    import timm
    m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=C, img_size=res)
    return m.to(DEV)


def finetune(Xtr, ytr, Xte, C, epochs, seed, res, bs=64):
    torch.manual_seed(seed)
    model = build(C, res)
    cfg_mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
    cfg_std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": body, "lr": 2e-5}, {"params": head, "lr": 1e-3}], weight_decay=0.05)
    n = len(ytr)
    steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[2e-5, 1e-3], total_steps=steps, pct_start=0.1)
    Xtr = torch.as_tensor(Xtr)
    ytr = torch.as_tensor(ytr)

    def prep(xb, train):
        x = xb.to(DEV, non_blocking=True).float().div_(255)
        if train:
            x = Fn.pad(x, (4, 4, 4, 4), mode="reflect")
            B = x.shape[0]
            oi = torch.randint(0, 9, (B,), device=DEV)
            oj = torch.randint(0, 9, (B,), device=DEV)
            ar = torch.arange(32, device=DEV)
            rows = (oi[:, None] + ar)[:, None, :, None]
            cols = (oj[:, None] + ar)[:, None, None, :]
            x = x[torch.arange(B, device=DEV)[:, None, None, None], torch.arange(3, device=DEV)[None, :, None, None], rows, cols]
            flip = torch.rand(B, device=DEV) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
        x = Fn.interpolate(x, size=(res, res), mode="bicubic", align_corners=False).clamp_(0, 1)
        return (x - cfg_mean) / cfg_std

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = Fn.cross_entropy(model(prep(Xtr[b], True)), ytr[b].to(DEV))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        Xt = torch.as_tensor(Xte)
        for s in range(0, len(Xt), 256):
            preds.append(model(prep(Xt[s:s + 256], False)).argmax(1).cpu())
    del model
    torch.cuda.empty_cache()
    return torch.cat(preds).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="c100lt_real")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[10])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--res", type=int, default=112)
    ap.add_argument("--out", default="../results/v2/finetune.jsonl")
    args = ap.parse_args()
    for seed in args.seeds:
        D = get_data2(args.data, "dinov2", seed)
        Xtr, Xte = raw_lt(seed)
        ctx = dict(D, seed=seed)
        yte = np.asarray(D["yte"])
        for spec in args.methods:
            base, kw = parse_spec(spec)
            fl, _ = METHODS2[base](ctx, **kw)
            fl = np.asarray(fl, bool)
            t0 = time.time()
            pred = finetune(Xtr[~fl], D["ytr"].numpy()[~fl], Xte, D["C"], args.epochs, seed, args.res)
            corr = (pred == yte).astype(float)
            w = D["w_te"]
            tier = D["tier_te"]
            rec = dict(data=args.data, seed=seed, method=spec, epochs=args.epochs, res=args.res, removed=int(fl.sum()),
                       acc=float(corr.mean()), acc_ind=float((corr * w).sum() / w.sum()),
                       tiers=[float(corr[tier == t].mean()) for t in range(5)],
                       rare=float(corr[tier >= LT_RARE_TIER].mean()), time=time.time() - t0)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
