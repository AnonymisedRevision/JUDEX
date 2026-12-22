"""Sentence embeddings for text benchmarks (20 Newsgroups with hierarchy, AG News).

Usage: python extract_text_features.py --dataset 20ng --model mpnet
"""
import argparse
import os
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "datasets", "feats")
MODELS = {"mpnet": "sentence-transformers/all-mpnet-base-v2", "minilm": "sentence-transformers/all-MiniLM-L12-v2"}

# 20NG superclasses (misc.forsale dropped)
SUPER = {
    "comp": ["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware", "comp.windows.x"],
    "rec": ["rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey"],
    "sci": ["sci.crypt", "sci.electronics", "sci.med", "sci.space"],
    "politics": ["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc"],
    "religion": ["alt.atheism", "soc.religion.christian", "talk.religion.misc"],
}


def load_20ng():
    from sklearn.datasets import fetch_20newsgroups
    home = os.path.join(HOME, "datasets", "dl_20ng")
    out = {}
    for split in ("train", "test"):
        d = fetch_20newsgroups(subset=split, remove=("headers", "footers", "quotes"), data_home=home)
        names = d.target_names
        fine2super = {}
        for si, (s, fs) in enumerate(SUPER.items()):
            for f in fs:
                fine2super[names.index(f)] = si
        keep = [i for i, t in enumerate(d.target) if t in fine2super and len(d.data[i].strip()) > 20]
        out[split] = ([d.data[i] for i in keep], np.array([d.target[i] for i in keep]),
                      np.array([fine2super[d.target[i]] for i in keep]))
    return out


def load_agnews(n_train=30000, seed=0):
    from datasets import load_dataset
    ds = load_dataset("fancyzhx/ag_news", cache_dir=os.path.join(HOME, "datasets", "dl_hf"))
    rng = np.random.default_rng(seed)
    tr = ds["train"]
    idx = rng.choice(len(tr), size=n_train, replace=False)
    out = {"train": ([tr[int(i)]["text"] for i in idx], np.array([tr[int(i)]["label"] for i in idx]), None),
           "test": (list(ds["test"]["text"]), np.array(ds["test"]["label"]), None)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["20ng", "agnews"])
    ap.add_argument("--model", required=True, choices=list(MODELS))
    args = ap.parse_args()
    data = load_20ng() if args.dataset == "20ng" else load_agnews()
    enc = SentenceTransformer(MODELS[args.model], device="cuda")
    res = {}
    for split, (texts, y, ys) in data.items():
        E = enc.encode(texts, batch_size=128, convert_to_tensor=True, normalize_embeddings=True,
                       show_progress_bar=False).float().cpu()
        res["f" + split[:2]] = E.half()
        res["y" + split[:2]] = torch.as_tensor(y)
        if ys is not None:
            res["c" + split[:2]] = torch.as_tensor(ys)
    path = os.path.join(OUT, f"{args.dataset}_{args.model}.pt")
    torch.save(res, path)
    print("saved", path, {k: tuple(v.shape) for k, v in res.items()})


if __name__ == "__main__":
    main()
