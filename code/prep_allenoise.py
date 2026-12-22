"""AlleNoise (Raczkowska et al., AISTATS 2025): 502,310 English product titles from Allegro.com in 5,692
categories, with the noisy category set by the seller and the clean category set by human annotators
(14.8% noise). Licence CC BY-NC-ND 4.0: the data are not redistributed; this script downloads them from
https://github.com/allegro/AlleNoise into ~/datasets/dl_allenoise and stores sentence embeddings.

Split: a fixed random 80/20 split (seed 2027) into a training set with noisy labels and an evaluation set
with clean labels, which data2.py halves into validation and test halves.

Usage (from code/):  python -E -P prep_allenoise.py --model mpnet
"""
import argparse
import os
import urllib.request
import numpy as np
import pandas as pd
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from sentence_transformers import SentenceTransformer  # noqa: E402

HOME = os.path.expanduser("~")
DL = os.path.join(HOME, "datasets", "dl_allenoise")
OUT = os.path.join(HOME, "datasets", "feats")
URL = "https://raw.githubusercontent.com/allegro/AlleNoise/main/allenoise/full_dataset.csv"
MODELS = {"mpnet": "sentence-transformers/all-mpnet-base-v2", "minilm": "sentence-transformers/all-MiniLM-L12-v2"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mpnet", choices=list(MODELS))
    args = ap.parse_args()
    os.makedirs(DL, exist_ok=True)
    path = os.path.join(DL, "full_dataset.csv")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
    df = pd.read_csv(path, sep="\t", dtype={"text": str})
    cats = np.union1d(df.clean_category_id.unique(), df.noisy_category_id.unique())
    cmap = {c: i for i, c in enumerate(cats)}
    yc = df.clean_category_id.map(cmap).to_numpy()
    yn = df.noisy_category_id.map(cmap).to_numpy()
    texts = df.text.fillna("").astype(str).tolist()
    rng = np.random.default_rng(2027)
    perm = rng.permutation(len(df))
    ntr = int(0.8 * len(df))
    tr, ev = np.sort(perm[:ntr]), np.sort(perm[ntr:])
    enc = SentenceTransformer(MODELS[args.model], device="cuda")
    emb = enc.encode(texts, batch_size=512, convert_to_tensor=True, normalize_embeddings=True,
                     show_progress_bar=False).half().cpu()
    out = dict(ftr=emb[tr], ytr=torch.as_tensor(yn[tr]), ctr=torch.as_tensor(yc[tr]),
               fte=emb[ev], yte=torch.as_tensor(yc[ev]), nte=torch.as_tensor(yn[ev]))
    os.makedirs(OUT, exist_ok=True)
    torch.save(out, os.path.join(OUT, f"allenoise_{args.model}.pt"))
    print("saved", len(tr), "train /", len(ev), "eval; classes", len(cats), "; train noise",
          round(float((yn[tr] != yc[tr]).mean()), 4))


if __name__ == "__main__":
    main()
