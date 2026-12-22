"""Generate the remaining paper tables from the logs in ../results:

* selfval_tab.tex      Table: peer-judged vs test-set externalities (theory_*.json, written by theory_checks.py)
* jury_tab.tex         Table: the jury's distribution sets the generalization target (gridA/gridRV/gridC.jsonl)
* stdtab_summary.tex   Table: averages over the standard and the tabular benchmarks (gridB/gridC.jsonl)
* numbers_extra.tex    Macros for numbers quoted in the text (jury purity, harmful clean tail examples, runtime)

Run from the code/ folder:  python make_tables4.py
"""
import json
import os
from collections import defaultdict

import numpy as np

from make_tables2 import GROUPS, LABEL, LT, ORDER, SIZES, STD, TAB, agg, load, normalize

RES = "../results"
OUT = "../paper/tables"

SELFVAL = [  # (file, setting label, K, eta or None for real noise)
    ("theory_c100lt_sym0.2_dinov2.json", "C100-LT, sym 20\\% (DINOv2)", 20, 0.2),
    ("theory_c100lt_sym0.2_clip.json", "C100-LT, sym 20\\% (CLIP)", 20, 0.2),
    ("theory_c100lt_sym0.4_dinov2.json", "C100-LT, sym 40\\% (DINOv2)", 20, 0.4),
    ("theory_c10sym0.4_dinov2.json", "CIFAR-10, sym 40\\% (DINOv2)", 10, 0.4),
    ("theory_ng20lt_sym0.2_mpnet.json", "20NG-LT, sym 20\\% (MPNet)", 5, 0.2),
    ("theory_c100lt_real_dinov2.json", "C100-LT, real (DINOv2)", 20, None),
    ("theory_c10n_worst_dinov2.json", "CIFAR-10N worst (DINOv2)", 10, None),
]


def ratio(g):
    return g["ext_peer"] / g["ext_test"]


def selfval_table():
    L = ["\\begin{table}[t]\n\\centering",
         "\\caption{Check of Theorem~\\ref{thm:selfval} and Corollary~\\ref{cor:noisy}(b) on the same 64 coalitions: "
         "externality judged by the noisy training jury versus externality judged by the clean test set (reweighted to the "
         "training distribution). $\\kappa=1-K\\eta/(K-1)$ is the predicted attenuation. Ratio: mean peer-judged over mean "
         "test-set externality among corrupted and among clean examples (clean examples of the largest subclasses on "
         "long-tailed data). $r$: Pearson correlation with the test-set externality, for \\JUDEX{} and for the fit score; "
         "sign: share of examples whose two externalities have the same sign.}",
         "\\label{tab:selfval}\n\\setlength{\\tabcolsep}{2.6pt}\n\\resizebox{\\columnwidth}{!}{%",
         "\\begin{tabular}{@{}lccccc@{}}\n\\toprule",
         "Setting (encoder) & $\\kappa$ & ratio corr./clean & $r_{\\textsc{Judex}}$ & $r_{\\text{fit}}$ & sign\\\\\n\\midrule"]
    for fn, name, K, eta in SELFVAL:
        d = json.load(open(os.path.join(RES, fn)))
        g, e = d["E1_groups"], d["E1"]
        clean = g["clean_head"] if "clean_head" in g else g["clean"]
        kap = "--" if eta is None else f"{1 - K * eta / (K - 1):.3f}"
        L.append(f"{name} & {kap} & {ratio(g['noisy']):.2f} / {ratio(clean):.2f} & \\textbf{{{e['pearson']:.2f}}} & "
                 f"{e['fit_pearson']:.2f} & {e['sign_agree']:.2f}\\\\")
    L.append("\\bottomrule\n\\end{tabular}}\n\\end{table}")
    open(os.path.join(OUT, "selfval_tab.tex"), "w").write("\n".join(L) + "\n")
    # share of clean rare examples whose test-set externality is negative (quoted in the text)
    fr = [json.load(open(os.path.join(RES, fn)))["E1_groups"]["clean_tail"]["frac_test_harmful"]
          for fn, *_ in SELFVAL if "lt_" in fn]
    return min(fr), max(fr)


def jury_table():
    """Same valuation method (KNN-Shapley, top-eta removal), clean juries of 1,000 examples drawn from the training
    distribution (knnshap_rv) or from the unused, tail-heavy pool (knnshap_val), versus JUDEX and the oracle."""
    rows = load("gridA.jsonl", "gridC.jsonl", "gridRV.jsonl")
    C100 = [d for d in LT if d.startswith("c100lt")]
    NG = [d for d in LT if d.startswith("ng20lt")]
    meths = [("knnshap_rv", "Clean, train.\\ dist.\\ (KNN-Shapley$^{\\dagger\\eta}$)"),
             ("knnshap_val", "Clean, tail-heavy (KNN-Shapley$^{\\eta}$)"),
             ("pjx", "Noisy train.\\ set (\\JUDEX)"), ("oracle", "Oracle")]

    def mean_of(m, data, key):
        v = []
        for r in rows:
            if r["method"] == m and r["data"] in data:
                if key == "indist":
                    t = r.get("mlp_tiers")
                    if t is None:
                        continue
                    w = np.array(SIZES, float)
                    v.append(float(np.dot(w / w.sum(), t)))
                elif r.get(key) is not None:
                    v.append(r[key])
        return 100 * np.mean(v), len(v)

    cells = {}
    for m, _ in meths:
        cells[m] = [mean_of(m, C100, "mlp"), mean_of(m, C100, "mlp_tail"), mean_of(m, C100, "indist"),
                    mean_of(m, NG, "mlp"), mean_of(m, NG, "mlp_tail")]
    n_c100, n_ng = cells["pjx"][0][1], cells["pjx"][3][1]
    best = [max((cells[m][c][0], m) for m, _ in meths if m != "oracle")[1] for c in range(5)]
    L = ["\\begin{table}[t]\n\\centering",
         f"\\caption{{The jury's distribution sets the generalization target (MLP accuracy, \\%; CIFAR-100-LT: {n_c100} runs, "
         f"20NG-LT: {n_ng} runs). Bal.: subpopulation-balanced test accuracy; Rare: rare subpopulations; In-dist.: accuracy "
         "under the training distribution. On CIFAR-100-LT both clean juries contain 1{,}000 examples; on 20NG-LT the "
         "training-distribution jury contains 20\\% of the training set (about 480 examples) and the tail-heavy one 1{,}000.}",
         "\\label{tab:jury}\n\\setlength{\\tabcolsep}{2.5pt}\n\\resizebox{\\columnwidth}{!}{%",
         "\\begin{tabular}{@{}lccccc@{}}\n\\toprule",
         " & \\multicolumn{3}{c}{CIFAR-100-LT} & \\multicolumn{2}{c}{20NG-LT}\\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
         "Jury (valuation) & Bal. & Rare & In-dist. & Bal. & Rare\\\\\n\\midrule"]
    for m, name in meths:
        if m == "oracle":
            L.append("\\midrule")
        vals = []
        for c in range(5):
            s = f"{cells[m][c][0]:.1f}"
            vals.append("\\textbf{" + s + "}" if (m == best[c] and m != "oracle") else s)
        L.append(name + " & " + " & ".join(vals) + "\\\\")
    L.append("\\bottomrule\n\\end{tabular}}\n\\end{table}")
    open(os.path.join(OUT, "jury_tab.tex"), "w").write("\n".join(L) + "\n")
    return cells


def stdtab_summary():
    """One table with the averages over the eight standard benchmarks and over the twelve tabular settings."""
    std = normalize(load("gridB.jsonl", "gridC.jsonl"), "knnshap_val")
    tab = normalize(load("gridC.jsonl"), "knnshap_val")
    blocks = [(std, STD, ["nn1", "f1", "auroc"], ("enn@rate", "cl@rate")), (tab, TAB, ["mlp", "nn1", "f1", "auroc"], ())]
    cols = []
    for rows, datasets, metrics, excl in blocks:
        for metric in metrics:
            t = agg(rows, metric, datasets)
            col = {}
            for m in ORDER:
                if m in excl or m not in t:
                    col[m] = np.nan
                    continue
                v = [np.mean(t[m][d]) for d in datasets if t[m].get(d)]
                col[m] = 100 * np.mean(v) if len(v) == len(datasets) else np.nan
            cols.append(col)
    methods = [m for m in ORDER if any(not np.isnan(c[m]) for c in cols)]
    cand = [m for m in methods if m != "oracle"]
    bests = []
    for c in cols:
        vals = sorted([(c[m], m) for m in cand if not np.isnan(c[m])], key=lambda x: -x[0])
        bests.append((vals[0][1], vals[1][1]))
    L = ["\\begin{table}[t]\n\\centering",
         "\\caption{Averages over the eight standard benchmarks and over the twelve tabular settings (six OpenML datasets, "
         "20\\% and 40\\% symmetric noise): test accuracy (\\%) of the 1-NN and MLP learners, and detection F1 and AUROC "
         "against the corrupted examples. --: not run.}",
         "\\label{tab:stdtab}\n\\setlength{\\tabcolsep}{2.4pt}\n\\resizebox{\\columnwidth}{!}{%",
         "\\begin{tabular}{@{}lccc@{\\hspace{8pt}}cccc@{}}\n\\toprule",
         " & \\multicolumn{3}{c}{Standard (8)} & \\multicolumn{4}{c}{Tabular (12)}\\\\",
         "\\cmidrule(lr){2-4}\\cmidrule(l){5-8}",
         "Method & 1-NN & F1 & AUROC & MLP & 1-NN & F1 & AUROC\\\\\n\\midrule"]
    for gi, g in enumerate(GROUPS):
        gm = [m for m in g if m in methods]
        if not gm:
            continue
        for m in gm:
            cells = []
            for c, b in zip(cols, bests):
                v = c[m]
                if np.isnan(v):
                    cells.append("--")
                    continue
                s = f"{v:.1f}"
                if m != "oracle" and m == b[0]:
                    s = "\\textbf{" + s + "}"
                elif m != "oracle" and m == b[1]:
                    s = "\\underline{" + s + "}"
                cells.append(s)
            L.append(LABEL[m] + " & " + " & ".join(cells) + " \\\\")
        if gi < len(GROUPS) - 1:
            L.append("\\midrule")
    L.append("\\bottomrule\n\\end{tabular}}\n\\end{table}")
    open(os.path.join(OUT, "stdtab_summary.tex"), "w").write("\n".join(L) + "\n")
    return cols


def runtime_numbers():
    rows = load("gridB.jsonl")
    T = defaultdict(list)
    for r in rows:
        if r["data"] in ("c10n_worst", "c10n_rand1", "c10n_aggre", "c100n", "c10asym0.4") and r["feat"] == "dinov2":
            T[r["method"]].append(r["time"])
    return {m: float(np.mean(v)) for m, v in T.items()}


def main():
    lo, hi = selfval_table()
    cells = jury_table()
    stdtab_summary()
    rt = runtime_numbers()
    pur = json.load(open(os.path.join(RES, "jury_purity.json")))
    raw = [v[0] for v in pur.values()]
    r3 = [v[2] for v in pur.values()]  # jury used in round 3 (built from round-2 externalities)
    N = {"HARMtailmin": 100 * lo, "HARMtailmax": 100 * hi,
         "PURrawmin": 100 * min(raw), "PURrawmax": 100 * max(raw), "PURthreemin": 100 * min(r3), "PURthreemax": 100 * max(r3),
         "RTjudex": rt["pjx"], "RTaum": rt["aum"], "RTloocv": rt["loocv_bz"], "RToob": rt["dataoob"], "RTenn": rt["enn"]}
    with open(os.path.join(OUT, "numbers_extra.tex"), "w") as f:
        for k, v in N.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v:.0f}}}\n" if not k.startswith("RT") else f"\\newcommand{{\\{k}}}{{{v:.1f}}}\n")
    for k, v in N.items():
        print(k, round(v, 2))
    for m, c in cells.items():
        print(m, [round(x[0], 1) for x in c], [x[1] for x in c])


if __name__ == "__main__":
    main()
