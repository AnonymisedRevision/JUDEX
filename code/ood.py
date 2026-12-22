"""Out-of-distribution junk: how do the cleaners treat foreign examples with random labels?

CIFAR-100-LT with real noise (seed 10) receives 2% additional training examples with uniformly random superclass
labels, of one of three kinds: near-OOD (CIFAR-10 test images), far-OOD (MNIST test digits) and isolated junk
(uniform random-noise images, each different). Every kind is embedded with the same frozen encoder. Reported per
method: the share of junk removed, noise recall and clean removal on the original examples, the share of junk
with an empty audience (JUDEX), and the test-half accuracy of three learners.
Output: ../results/v2/ood.jsonl
"""
import argparse
import json
import os
import numpy as np
import torch
import torch.nn.functional as Fn
from common import load_feats, DEV
from data2 import get_data2
from bench2 import evaluate_learners, parse_spec
from methods2 import METHODS2

os.environ.setdefault("HF_HUB_OFFLINE", "1")


@torch.no_grad()
def embed_images(imgs, feat):
    """imgs: uint8 array (N, H, W, 3). Same preprocessing as extract_features.py."""
    import timm
    name = {"dinov2": ("vit_small_patch14_dinov2.lvd142m", dict(img_size=224)),
            "clip": ("vit_base_patch16_clip_224.openai", dict())}[feat]
    model = timm.create_model(name[0], pretrained=True, num_classes=0, **name[1]).to(DEV).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    mean = torch.tensor(cfg["mean"], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=DEV).view(1, 3, 1, 1)
    out = []
    for s in range(0, len(imgs), 128):
        x = torch.from_numpy(np.ascontiguousarray(imgs[s:s + 128])).to(DEV).permute(0, 3, 1, 2).float().div_(255)
        x = Fn.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp_(0, 1)
        with torch.autocast("cuda", dtype=torch.float16):
            f = model((x - mean) / std)
        out.append(Fn.normalize(f.float(), dim=1).cpu())
    return torch.cat(out)


def junk(kind, feat, m, rng):
    if kind == "near":
        d = load_feats("cifar10", feat)
        idx = rng.choice(len(d["fte"]), size=m, replace=False)
        return d["fte"].float()[idx]
    if kind == "far":
        d = torch.load(os.path.join(os.path.expanduser("~"), "datasets", "mnist.pt"), weights_only=True)
        idx = rng.choice(len(d["xte"]), size=m, replace=False)
        x = d["xte"][idx].numpy()
        x = np.repeat(x[:, :, :, None], 3, axis=3)
        return embed_images(x, feat)
    if kind == "noise":
        x = rng.integers(0, 256, size=(m, 32, 32, 3), dtype=np.uint8)
        return embed_images(x, feat)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default="dinov2")
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--out", default="../results/v2/ood.jsonl")
    args = ap.parse_args()
    for kind in ("near", "far", "noise"):
        D = get_data2("c100lt_real", args.feat, args.seed)
        rng = np.random.default_rng(args.seed + 777)
        n = len(D["yclean"])
        m = int(0.02 * n)
        Fj = junk(kind, args.feat, m, rng)
        yj = rng.integers(0, D["C"], size=m)
        isj = np.r_[np.zeros(n, bool), np.ones(m, bool)]
        D["Ftr"] = torch.cat([D["Ftr"], Fj])
        D["ytr"] = torch.cat([D["ytr"], torch.as_tensor(yj)])
        D["yclean"] = np.r_[D["yclean"], -np.ones(m, int)]
        D["noisy"] = np.r_[np.asarray(D["noisy"], bool), np.ones(m, bool)]
        D["tier"] = np.r_[D["tier"], -np.ones(m, int)]
        D["rate"] = float(D["noisy"].mean())
        ctx = dict(D, seed=args.seed)
        for spec in args.methods:
            base, kw = parse_spec(spec)
            ctx.pop("_audience", None)
            fl, sc = METHODS2[base](ctx, **kw)
            fl = np.asarray(fl, bool)
            orig_noisy = D["noisy"][:n]
            rec = dict(kind=kind, feat=args.feat, seed=args.seed, method=spec, junk=m,
                       junk_removed=float(fl[isj].mean()), recall=float(fl[:n][orig_noisy].mean()),
                       clean_removed=float(fl[:n][~orig_noisy].mean()))
            if base == "judex":
                rec["junk_empty_audience"] = float((sc[isj] == 0).mean())
            rec.update(evaluate_learners(D, torch.as_tensor(~fl), ["nn1", "lin", "mlpr"], args.seed))
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(kind, spec, {k: round(v, 3) for k, v in rec.items() if isinstance(v, float)}, flush=True)


if __name__ == "__main__":
    main()
