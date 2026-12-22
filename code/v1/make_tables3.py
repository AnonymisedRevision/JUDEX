"""Ablation, end-to-end (ResNet-18) and runtime tables."""
import json
import os
from collections import defaultdict
import numpy as np

RES = "../results"
OUT = "../paper/tables"


def load(fn):
    rows = []
    p = os.path.join(RES, fn)
    if os.path.exists(p):
        for line in open(p):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


VARIANTS = [
    ("pjx_cfg:rounds=3", "\\JUDEX{} (default: $\\cK{=}\\{3,10,30\\}$, $\\rho{\\sim}\\mathrm{U}[.2,.8]$, $M{=}32$, $R{=}3$)"),
    (None, "\\emph{Jury refinement}"),
    ("pjx_cfg:rounds=1", "\\quad $R=1$ (no refinement)"),
    ("pjx_cfg:rounds=2", "\\quad $R=2$"),
    ("pjx_cfg:rounds=4", "\\quad $R=4$"),
    (None, "\\emph{Resolutions}"),
    ("pjx_cfg:kset=6", "\\quad $\\cK=\\{3\\}$"),
    ("pjx_cfg:kset=1", "\\quad $\\cK=\\{10\\}$"),
    ("pjx_cfg:kset=5", "\\quad $\\cK=\\{30\\}$"),
    ("pjx_cfg:kset=2", "\\quad $\\cK=\\{1,3,10\\}$"),
    (None, "\\emph{Coalition law (semivalue)}"),
    ("pjx_cfg:lo=0.9,hi=0.9", "\\quad $\\rho=0.9$ (near leave-one-out)"),
    ("pjx_cfg:lo=0.5,hi=0.5", "\\quad $\\rho=0.5$ (Banzhaf)"),
    ("pjx_cfg:lo=0.0,hi=1.0", "\\quad $\\rho\\sim\\mathrm{U}[0,1]$ (Shapley)"),
    ("pjx_cfg:lo=0.1,hi=0.5", "\\quad $\\rho\\sim\\mathrm{U}[.1,.5]$"),
    (None, "\\emph{Number of coalitions}"),
    ("pjx_cfg:M=8", "\\quad $M=8$"),
    ("pjx_cfg:M=16", "\\quad $M=16$"),
    ("pjx_cfg:M=64", "\\quad $M=64$"),
]
ADATA = [("c100lt_real", "C100-LT real"), ("c100lt_asym0.3", "C100-LT asym"), ("c10n_worst", "C10N worst")]


def ablation():
    rows = load("ablation.jsonl")
    seen = set(); A = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["data"], r["seed"], r["method"])
        if key in seen:
            continue
        seen.add(key)
        for m in ("mlp", "nn1", "recall", "precision", "tail_clean_removed"):
            if r.get(m) is not None:
                A[(r["data"], r["method"])][m].append(r[m])
    L = ["\\begin{table*}[t]\n\\centering",
         "\\caption{Ablations (DINOv2; mean over two seeds on CIFAR-100-LT and one seed on CIFAR-10N-worst). MLP and 1-NN test accuracy (\\%), noise recall (R) and, on long-tailed data, tail erosion (TE, \\% of clean rare examples removed).}",
         "\\label{tab:ablation}\n\\setlength{\\tabcolsep}{3.4pt}\n\\footnotesize",
         "\\begin{tabular}{@{}l" + "cccc" * 2 + "ccc@{}}\n\\toprule",
         " & " + " & ".join(f"\\multicolumn{{4}}{{c}}{{{n}}}" for _, n in ADATA[:2]) + f" & \\multicolumn{{3}}{{c}}{{{ADATA[2][1]}}} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-12}",
         "Variant & MLP & 1-NN & R & TE & MLP & 1-NN & R & TE & MLP & 1-NN & R \\\\\n\\midrule"]
    for key, name in VARIANTS:
        if key is None:
            L.append(name + " & " * 11 + " \\\\"); continue
        cells = []
        for d, _ in ADATA:
            v = A.get((d, key), {})
            mets = ("mlp", "nn1", "recall", "tail_clean_removed") if d != "c10n_worst" else ("mlp", "nn1", "recall")
            for m in mets:
                cells.append(f"{100 * np.mean(v[m]):.1f}" if v.get(m) else "--")
        L.append(name + " & " + " & ".join(cells) + " \\\\")
        if key == "pjx_cfg:rounds=3":
            L.append("\\midrule")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table*}")
    open(os.path.join(OUT, "ablation_tab.tex"), "w").write("\n".join(L) + "\n")
    g = lambda d, m: 100 * np.mean(A[(d, m)]["mlp"]) if A.get((d, m), {}).get("mlp") else float("nan")
    gain = g("c100lt_asym0.3", "pjx_cfg:rounds=3") - g("c100lt_asym0.3", "pjx_cfg:rounds=1")
    with open(os.path.join(OUT, "numbers_abl.tex"), "w") as f:
        f.write(f"\\newcommand{{\\ABLjuryasym}}{{{gain:.1f}}}\n")
    print("ablation rows", len(rows))
    for (d, m), v in sorted(A.items()):
        print(f"{d:16s} {m:24s} mlp={100*np.mean(v['mlp']):.2f} nn1={100*np.mean(v['nn1']):.2f} n={len(v['mlp'])}")


DEEP = [("none", "No cleaning"), ("enn", "$k$NN editing (ENN)"), ("cl", "Confident learning"), ("aum", "AUM"),
        ("loocv_bz", "LOOCV-Banzhaf"), ("knnshap_self", "Self-KNN-Shapley"), ("pjx", "\\JUDEX{} (ours)"), ("oracle", "Oracle")]


def deep():
    rows = load("deep.jsonl")
    D = defaultdict(lambda: defaultdict(list))
    for r in rows:
        D[(r["data"], r["method"])]["acc"].append(r["acc"])
        if r.get("tail") is not None:
            D[(r["data"], r["method"])]["tail"].append(r["tail"])
        D[(r["data"], r["method"])]["removed"].append(r["removed"])
    L = ["\\begin{table}[t]\n\\centering",
         "\\caption{End-to-end training on CIFAR-100-LT with real noise: ResNet-18 trained from scratch on the raw images of the cleaned training set (test accuracy, \\%; one run with seed 0, 60 epochs). Cleaning decisions are computed on DINOv2 embeddings; ``Removed'': training images removed (of 14{,}260).}",
         "\\label{tab:deep}\n\\setlength{\\tabcolsep}{4pt}\n\\footnotesize",
         "\\begin{tabular}{@{}lccc@{}}\n\\toprule",
         "Method & All subclasses & Rare subclasses & Removed \\\\\n\\midrule"]
    for m, name in DEEP:
        a = D.get(("c100lt_real", m), {}); b = D.get(("c10n_worst", m), {})
        c1 = f"{100*np.mean(a['acc']):.1f}" if a.get("acc") else "--"
        c2 = f"{100*np.mean(a['tail']):.1f}" if a.get("tail") else "--"
        c3 = f"{int(np.mean(a['removed'])):,}".replace(",", "{,}") if a.get("removed") else "--"
        if m == "oracle":
            L.append("\\midrule")
        L.append(f"{name} & {c1} & {c2} & {c3} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    open(os.path.join(OUT, "deep_tab.tex"), "w").write("\n".join(L) + "\n")
    g = lambda d, m, k="acc": 100 * np.mean(D[(d, m)][k]) if D.get((d, m), {}).get(k) else float("nan")
    ep = {r["data"]: r["epochs"] for r in rows}
    macros = {"DEEPepochsLT": ep.get("c100lt_real", 60), "DEEPepochsCX": ep.get("c10n_worst", 40),
              "DEEPnone": g("c100lt_real", "none"), "DEEPjudex": g("c100lt_real", "pjx"), "DEEPenn": g("c100lt_real", "enn"),
              "DEEPgap": g("c100lt_real", "oracle") - g("c100lt_real", "pjx"),
              "DEEPCXnone": g("c10n_worst", "none"), "DEEPCXjudex": g("c10n_worst", "pjx"), "DEEPCXenn": g("c10n_worst", "enn"),
              "DEEPCXoracle": g("c10n_worst", "oracle")}
    with open(os.path.join(OUT, "numbers_deep.tex"), "w") as f:
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v if isinstance(v, int) else f'{v:.1f}'}}}\n")
    for k, v in sorted(D.items()):
        print(k, {m: round(100 * np.mean(x), 2) for m, x in v.items() if m != "removed"})


RT = [("enn", "$k$NN editing (ENN)", "0"), ("cl", "Confident learning", "5 (logistic)"),
      ("smallloss", "Small-loss", "1 (MLP, 10 ep.)"), ("aum", "AUM", "2 (MLP, 30 ep.)"), ("dataoob", "Data-OOB", "0 (64 bagged $k$NN)"),
      ("rolt", "RoLT prototypes", "0"), ("loocv_bz", "LOOCV-Banzhaf", "0 (32 coalitions)"),
      ("knnshap_self", "Self-KNN-Shapley", "0"), ("knnshap_val", "KNN-Shapley$^\\dagger$", "0"),
      ("pjx", "\\JUDEX{} ($M{=}32$, $R{=}3$)", "0 ($96$ coalitions)")]


def runtime():
    rows = load("gridB.jsonl")
    T = defaultdict(list)
    for r in rows:
        if r["data"] in ("c10n_worst", "c10n_rand1", "c10n_aggre", "c100n", "c10asym0.4") and r["feat"] == "dinov2":
            T[r["method"]].append(r["time"])
    L = ["\\begin{table}[t]\n\\centering",
         "\\caption{Wall-clock time of the cleaning step on CIFAR-10N/100N ($n=49{,}000$, DINOv2 embeddings, laptop RTX~3070 shared with concurrent jobs; mean over runs) and number of models each method trains.}",
         "\\label{tab:runtime}\n\\setlength{\\tabcolsep}{4pt}\n\\footnotesize",
         "\\begin{tabular}{@{}lrl@{}}\n\\toprule\nMethod & Time (s) & Models trained \\\\\n\\midrule"]
    for m, name, models in RT:
        v = T.get(m)
        L.append(f"{name} & {np.mean(v):.1f} & {models} \\\\" if v else f"{name} & -- & {models} \\\\")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table}")
    open(os.path.join(OUT, "runtime_tab.tex"), "w").write("\n".join(L) + "\n")
    for m, v in sorted(T.items(), key=lambda x: np.mean(x[1])):
        print(f"{m:14s} {np.mean(v):7.2f}s n={len(v)}")
    return T


if __name__ == "__main__":
    ablation(); deep(); runtime()
