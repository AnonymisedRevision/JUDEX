"""Extract frozen foundation-model embeddings for image datasets.

Usage: python extract_features.py --dataset cifar100 --model dinov2
Outputs ~/datasets/feats/{dataset}_{model}.pt with L2-normalised features and labels.
"""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import timm  # noqa: E402

HOME = os.path.expanduser("~")
DATA = os.path.join(HOME, "datasets")
OUT = os.path.join(DATA, "feats")

MODELS = {
    "dinov2": ("vit_small_patch14_dinov2.lvd142m", dict(img_size=224)),
    "clip": ("vit_base_patch16_clip_224.openai", dict()),
}


def load_cifar100_bin(root):
    def read(fn):
        raw = np.fromfile(fn, dtype=np.uint8).reshape(-1, 3074)
        coarse = raw[:, 0].astype(np.int64)
        fine = raw[:, 1].astype(np.int64)
        img = raw[:, 2:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # NHWC
        return img, fine, coarse
    xtr, ftr, ctr = read(os.path.join(root, "train.bin"))
    xte, fte, cte = read(os.path.join(root, "test.bin"))
    return dict(xtr=xtr, ytr=ftr, ctr=ctr, xte=xte, yte=fte, cte=cte)


def load_dataset(name):
    if name == "cifar100":
        return load_cifar100_bin(os.path.join(DATA, "dl_cifar100_bin", "cifar-100-binary"))
    if name == "cifar10":
        d = torch.load(os.path.join(DATA, "cifar10.pt"), weights_only=True)
        return dict(xtr=d["xtr"].numpy(), ytr=d["ytr"].numpy(), xte=d["xte"].numpy(), yte=d["yte"].numpy())
    raise ValueError(name)


@torch.no_grad()
def embed(model, imgs, mean, std, bs=256, device="cuda"):
    feats = []
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)
    for s in range(0, len(imgs), bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs[s:s + bs])).to(device)
        x = x.permute(0, 3, 1, 2).float().div_(255.0)
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp_(0, 1)
        x = (x - mean) / std
        with torch.autocast("cuda", dtype=torch.float16):
            f = model(x)
        feats.append(F.normalize(f.float(), dim=1).cpu())
    return torch.cat(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    d = load_dataset(args.dataset)
    name, kw = MODELS[args.model]
    model = timm.create_model(name, pretrained=True, num_classes=0, **kw).cuda().eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    ftr = embed(model, d["xtr"], cfg["mean"], cfg["std"])
    fte = embed(model, d["xte"], cfg["mean"], cfg["std"])
    out = dict(ftr=ftr.half(), fte=fte.half(), ytr=torch.as_tensor(d["ytr"]), yte=torch.as_tensor(d["yte"]))
    for k in ("ctr", "cte"):
        if k in d:
            out[k] = torch.as_tensor(d[k])
    path = os.path.join(OUT, f"{args.dataset}_{args.model}.pt")
    torch.save(out, path)
    print("saved", path, ftr.shape, fte.shape)


if __name__ == "__main__":
    main()
