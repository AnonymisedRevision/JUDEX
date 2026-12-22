"""Generate the paper's result tables (complete LaTeX environments) from the JSONL logs."""
import json
import os
from collections import defaultdict
import numpy as np

RES = "../results"
OUT = "../paper/tables"
os.makedirs(OUT, exist_ok=True)

LABEL = {
    "none": "No cleaning", "enn": "$k$NN editing (ENN)", "cl": "Confident learning", "aum": "AUM",
    "rolt": "RoLT prototypes", "loocv_bz": "LOOCV-Banzhaf", "knnshap_self": "Self-KNN-Shapley",
    "smallloss": "Small-loss$^{\\eta}$", "dataoob": "Data-OOB$^{\\eta}$", "enn@rate": "ENN$^{\\eta}$",
    "cl@rate": "CL$^{\\eta}$", "priv": "KNN-Shapley$^{\\dagger\\eta}$", "pjx": "\\JUDEX{} (ours)",
    "pjx_test": "\\JUDEX-conf (ours)", "pjx@rate": "\\JUDEX$^{\\eta}$ (ours)", "oracle": "Oracle",
}
GROUPS = [["none"], ["enn", "cl", "aum", "rolt"], ["loocv_bz", "knnshap_self"],
          ["smallloss", "dataoob", "enn@rate", "cl@rate", "priv"], ["pjx", "pjx_test", "pjx@rate"], ["oracle"]]
ORDER = [m for g in GROUPS for m in g]
FREE = ["enn", "cl", "aum", "rolt", "loocv_bz", "knnshap_self", "pjx", "pjx_test"]  # validation- and rate-free
LT = ["c100lt_sym0.2", "c100lt_sym0.4", "c100lt_asym0.3", "c100lt_real", "ng20lt_sym0.2", "ng20lt_sym0.4", "ng20lt_asym0.3"]
LT_HEAD = ["Sym-20", "Sym-40", "Asym-30", "Real", "Sym-20", "Sym-40", "Asym-30"]
STD = ["c10n_worst", "c10n_rand1", "c10n_aggre", "c100n", "c10asym0.4", "agnews_sym0.2", "agnews_sym0.4", "agnews_asym0.3"]
STD_HEAD = ["Worst", "Rand1", "Aggre", "C100N", "Flips", "Sym-20", "Sym-40", "Asym-30"]
TAB = [f"tab_{t}_{nz}" for t in ("letter", "pendigits", "satimage", "magic", "phoneme", "electricity") for nz in ("sym0.2", "sym0.4")]
SIZES = (500, 150, 45, 14, 4)


def load(*fns):
    rows = []
    for fn in fns:
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            with open(p) as f:
                for line in f:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return rows


def normalize(rows, priv_key):
    """Map the privileged baseline to 'priv' and add derived metrics."""
    out = []
    for r in rows:
        r = dict(r)
        if r["method"] == priv_key:
            r["method"] = "priv"
        elif r["method"] in ("knnshap_val", "knnshap_rv"):
            continue
        for L in ("nn1", "mlp"):
            t = r.get(L + "_tiers")
            if t is not None and r["data"].startswith("c100lt"):
                w = np.array(SIZES, float)
                r[L + "_indist"] = float(np.dot(w / w.sum(), t))
        if "removed" in r and r.get("noisy_n"):
            pass
        out.append(r)
    return out


def agg(rows, metric, datasets):
    t = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["data"] in datasets and r.get(metric) is not None:
            t[r["method"]][r["data"]].append(r[metric])
    return t


def pooled_std(rows, metric, datasets):
    """Within-encoder standard deviation over seeds, pooled across encoders."""
    g = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        if r["data"] in datasets and r.get(metric) is not None:
            g[r["method"]][r["data"]][r["feat"]].append(r[metric])
    out = defaultdict(dict)
    for m, dd in g.items():
        for d, ff in dd.items():
            v = [np.var(x) for x in ff.values() if len(x) > 1]
            out[m][d] = float(np.sqrt(np.mean(v))) if v else 0.0
    return out


def ranks_of(means, methods, nd, higher=True):
    rk = {m: [] for m in methods}
    for j in range(nd):
        vals = [(means[m][j], m) for m in methods if not np.isnan(means[m][j])]
        vals.sort(key=lambda x: -x[0] if higher else x[0])
        for pos, (v, m) in enumerate(vals):
            rk[m].append(pos + 1)
    return {m: (np.mean(v) if v else np.nan) for m, v in rk.items()}


def per_setting_table(rows, metric, datasets, heads, caption, label, fname, group_heads=None, scale=100, higher=True, exclude=()):
    t = agg(rows, metric, datasets)
    methods = [m for m in ORDER if m in t and m not in exclude]
    means = {m: [np.mean(t[m][d]) * scale if t[m].get(d) else np.nan for d in datasets] for m in methods}
    ps = pooled_std(rows, metric, datasets)
    stds = {m: [ps[m].get(d, np.nan) * scale if t[m].get(d) else np.nan for d in datasets] for m in methods}
    cand = [m for m in methods if m != "oracle"]
    rk = ranks_of(means, cand, len(datasets), higher)
    best = []
    for j in range(len(datasets)):
        vals = sorted([(means[m][j], m) for m in cand if not np.isnan(means[m][j])], key=lambda x: -x[0] if higher else x[0])
        best.append((vals[0][1] if vals else None, vals[1][1] if len(vals) > 1 else None))
    avg_best = sorted([(np.nanmean(means[m]), m) for m in cand], key=lambda x: -x[0] if higher else x[0])
    rk_best = sorted([(rk[m], m) for m in cand if not np.isnan(rk[m])])
    nc = len(datasets)
    L = []
    L.append("\\begin{table*}[t]\n\\centering")
    L.append("\\caption{" + caption + "}\n\\label{" + label + "}")
    L.append("\\setlength{\\tabcolsep}{3.2pt}\n\\footnotesize")
    L.append("\\begin{tabular}{@{}l" + "c" * nc + "cc@{}}\n\\toprule")
    if group_heads:
        cells = []
        for gname, span in group_heads:
            cells.append(f"\\multicolumn{{{span}}}{{c}}{{{gname}}}")
        L.append(" & " + " & ".join(cells) + " & & \\\\")
        pos = 2
        cm = []
        for gname, span in group_heads:
            cm.append(f"\\cmidrule(lr){{{pos}-{pos + span - 1}}}")
            pos += span
        L.append("".join(cm))
    L.append("Method & " + " & ".join(heads) + " & Avg & Rank \\\\\n\\midrule")
    for gi, g in enumerate(GROUPS):
        gm = [m for m in g if m in methods]
        if not gm:
            continue
        for m in gm:
            cells = []
            for j in range(nc):
                v, s = means[m][j], stds[m][j]
                if np.isnan(v):
                    cells.append("--"); continue
                txt = f"{v:.1f}"
                if m != "oracle" and m == best[j][0]:
                    txt = "\\textbf{" + txt + "}"
                elif m != "oracle" and m == best[j][1]:
                    txt = "\\underline{" + txt + "}"
                cells.append(txt + "\\,{\\scriptsize$\\pm$" + f"{s:.1f}" + "}")
            a = np.nanmean(means[m])
            atxt = f"{a:.1f}"
            if m != "oracle" and avg_best and m == avg_best[0][1]:
                atxt = "\\textbf{" + atxt + "}"
            elif m != "oracle" and len(avg_best) > 1 and m == avg_best[1][1]:
                atxt = "\\underline{" + atxt + "}"
            r = rk.get(m, np.nan)
            rtxt = "--" if np.isnan(r) else f"{r:.1f}"
            if m != "oracle" and rk_best and m == rk_best[0][1]:
                rtxt = "\\textbf{" + rtxt + "}"
            elif m != "oracle" and len(rk_best) > 1 and m == rk_best[1][1]:
                rtxt = "\\underline{" + rtxt + "}"
            L.append(LABEL[m] + " & " + " & ".join(cells) + f" & {atxt} & {rtxt} \\\\")
        if gi < len(GROUPS) - 1:
            L.append("\\midrule")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table*}")
    with open(os.path.join(OUT, fname), "w") as f:
        f.write("\n".join(L) + "\n")
    return means, rk


def summary_table(rows, datasets, metrics, heads, caption, label, fname, higher_flags, scale=100, star=True, exclude=()):
    cols = []
    for metric in metrics:
        t = agg(rows, metric, datasets)
        cols.append({m: np.nanmean([np.mean(t[m][d]) for d in datasets if t[m].get(d)]) * scale if m in t else np.nan
                     for m in ORDER})
    methods = [m for m in ORDER if m not in exclude and any(not np.isnan(c.get(m, np.nan)) for c in cols)]
    cand = [m for m in methods if m != "oracle"]
    L = ["\\begin{table" + ("*" if star else "") + "}[t]\n\\centering", "\\caption{" + caption + "}\n\\label{" + label + "}",
         "\\setlength{\\tabcolsep}{3.5pt}\n\\footnotesize", "\\begin{tabular}{@{}l" + "c" * len(metrics) + "@{}}\n\\toprule",
         "Method & " + " & ".join(heads) + " \\\\\n\\midrule"]
    bests = []
    for c, hi in zip(cols, higher_flags):
        vals = sorted([(c[m], m) for m in cand if not np.isnan(c.get(m, np.nan))], key=lambda x: -x[0] if hi else x[0])
        bests.append((vals[0][1] if vals else None, vals[1][1] if len(vals) > 1 else None))
    for gi, g in enumerate(GROUPS):
        gm = [m for m in g if m in methods]
        if not gm:
            continue
        for m in gm:
            cells = []
            for c, b in zip(cols, bests):
                v = c.get(m, np.nan)
                if np.isnan(v):
                    cells.append("--"); continue
                txt = f"{v:.1f}"
                if m != "oracle" and m == b[0]:
                    txt = "\\textbf{" + txt + "}"
                elif m != "oracle" and m == b[1]:
                    txt = "\\underline{" + txt + "}"
                cells.append(txt)
            L.append(LABEL[m] + " & " + " & ".join(cells) + " \\\\")
        if gi < len(GROUPS) - 1:
            L.append("\\midrule")
    L.append("\\bottomrule\n\\end{tabular}\n\\end{table" + ("*" if star else "") + "}")
    with open(os.path.join(OUT, fname), "w") as f:
        f.write("\n".join(L) + "\n")
    return cols


def main():
    lt_rows = normalize(load("gridA.jsonl", "gridC.jsonl", "gridRV.jsonl"), "knnshap_rv")
    std_rows = normalize(load("gridB.jsonl", "gridC.jsonl"), "knnshap_val")
    gh = [("CIFAR-100-LT", 4), ("20NG-LT", 3)]
    m1, r1 = per_setting_table(lt_rows, "mlp", LT, LT_HEAD,
        "Test accuracy (\\%) of the interpolating MLP trained on the cleaned long-tailed training sets (subpopulation-balanced test sets; mean over seeds and both encoders $\\pm$ within-encoder standard deviation over seeds). "
        "$^{\\eta}$: given the true noise rate; $^\\dagger$: additionally given clean labels from the training distribution. Best and second best among non-oracle methods are in bold and underlined; Rank is the average rank over the seven settings.",
        "tab:lt-mlp", "lt_mlp.tex", gh)
    m2, r2 = per_setting_table(lt_rows, "mlp_tail", LT, LT_HEAD,
        "Accuracy (\\%) of the MLP on the \\emph{rare} subpopulations (subclasses with at most 14 training examples on CIFAR-100-LT and fewer than 25 on 20NG-LT), same protocol as Table~\\mainref{tab:lt-mlp}.",
        "tab:lt-tail", "lt_tail.tex", gh)
    summary_table(lt_rows, LT, ["mlp_tail", "nn1", "nn1_tail", "mlp_indist", "f1", "auroc", "auroc_tail", "tail_clean_removed"],
                  ["MLP rare", "1-NN acc.", "1-NN rare", "MLP in-dist.", "F1", "AUROC", "Tail AUROC", "Tail erosion $\\downarrow$"],
                  "Averages over the seven long-tailed settings: MLP accuracy on the rare subpopulations (subclasses with at most 14 training examples on CIFAR-100-LT and fewer than 25 on 20NG-LT), 1-NN accuracy (balanced and rare subpopulations), MLP accuracy reweighted to the training distribution (CIFAR-100-LT only), detection F1 and AUROC against the corrupted examples, tail AUROC (corrupted vs.\\ clean rare examples) and tail erosion (\\% of clean rare examples removed).",
                  "tab:lt-summary", "lt_summary.tex", [True, True, True, True, True, True, True, False])
    per_setting_table(std_rows, "mlp", STD, STD_HEAD,
        "Test accuracy (\\%) of the interpolating MLP on standard benchmarks without designed subpopulation structure (CIFAR-10N with real noise, CIFAR-100N, CIFAR-10 with class-dependent flips: DINOv2; AG News: MPNet; mean $\\pm$ std over two seeds).",
        "tab:std-mlp", "std_mlp.tex", [("CIFAR-10N", 3), ("CIFAR-100N", 1), ("CIFAR-10", 1), ("AG News", 3)], exclude=("enn@rate", "cl@rate"))
    summary_table(std_rows, STD, ["nn1", "f1", "auroc"], ["1-NN acc.", "F1", "AUROC"],
                  "Averages over the eight standard benchmarks.", "tab:std-summary", "std_summary.tex", [True, True, True], star=False, exclude=("enn@rate", "cl@rate"))
    per_setting_table(lt_rows, "nn1", LT, LT_HEAD,
        "1-NN test accuracy (\\%) on the long-tailed benchmarks (same protocol as Table~\\mainref{tab:lt-mlp}).",
        "tab:lt-nn1", "lt_nn1_full.tex", gh)
    per_setting_table(std_rows, "nn1", STD, STD_HEAD,
        "1-NN test accuracy (\\%) on the standard benchmarks (same protocol as Table~\\mainref{tab:std-mlp}).",
        "tab:std-nn1", "std_nn1_full.tex", [("CIFAR-10N", 3), ("CIFAR-100N", 1), ("CIFAR-10", 1), ("AG News", 3)], exclude=("enn@rate", "cl@rate"))
    tab_rows = normalize(load("gridC.jsonl"), "knnshap_val")
    summary_table(tab_rows, TAB, ["mlp", "nn1", "f1", "auroc"], ["MLP acc.", "1-NN acc.", "F1", "AUROC"],
                  "Averages over the twelve tabular settings (six OpenML datasets, 20\\% and 40\\% symmetric noise).",
                  "tab:tabular", "tab_summary.tex", [True, True, True, True], star=False)
    # console summary
    for name, (m, r) in (("LT mlp", (m1, r1)), ("LT tail", (m2, r2))):
        print(name)
        for k in ORDER:
            if k in m:
                print(f"  {k:12s} avg={np.nanmean(m[k]):6.2f} rank={r.get(k, float('nan')):.2f}")


if __name__ == "__main__":
    main()


def wilcoxon_report(rows, metric, datasets, ref="pjx", others=("enn", "cl", "aum", "loocv_bz", "knnshap_self", "dataoob", "smallloss", "priv")):
    """Paired one-sided Wilcoxon signed-rank tests of JUDEX vs each baseline over all runs."""
    from scipy.stats import wilcoxon
    idx = defaultdict(dict)
    for r in rows:
        if r["data"] in datasets and r.get(metric) is not None:
            idx[(r["data"], r["feat"], r["seed"])][r["method"]] = r[metric]
    out = {}
    for o in others:
        pairs = [(v[ref], v[o]) for v in idx.values() if ref in v and o in v]
        if len(pairs) < 5:
            continue
        a, b = np.array(pairs).T
        p = wilcoxon(a, b, alternative="greater").pvalue
        out[o] = (len(pairs), float(np.mean(a > b)), float(p))
        print(f"  {ref} vs {o:12s} n={len(pairs):3d} win={np.mean(a > b):.2f} p={p:.2e}")
    return out


def numbers():
    """Write \\newcommand macros with the numbers quoted in the text."""
    from scipy.stats import wilcoxon
    lt = normalize(load("gridA.jsonl", "gridC.jsonl", "gridRV.jsonl"), "knnshap_rv")
    std = normalize(load("gridB.jsonl", "gridC.jsonl"), "knnshap_val")
    tab = normalize(load("gridC.jsonl"), "knnshap_val")

    def avg(rows, metric, datasets, m):
        t = agg(rows, metric, datasets)
        v = [np.mean(t[m][d]) for d in datasets if m in t and t[m].get(d)]
        return 100 * np.mean(v) if v else float("nan")

    def rank(rows, metric, datasets, m):
        t = agg(rows, metric, datasets)
        methods = [x for x in ORDER if x in t and x != "oracle"]
        means = {x: [np.mean(t[x][d]) if t[x].get(d) else np.nan for d in datasets] for x in methods}
        return ranks_of(means, methods, len(datasets)).get(m, float("nan"))

    def win(rows, metric, datasets, a, b):
        idx = defaultdict(dict)
        for r in rows:
            if r["data"] in datasets and r.get(metric) is not None:
                idx[(r["data"], r["feat"], r["seed"])][r["method"]] = r[metric]
        pairs = [(v[a], v[b]) for v in idx.values() if a in v and b in v]
        x, y = np.array(pairs).T
        return len(pairs), 100 * np.mean(x > y), wilcoxon(x, y, alternative="greater").pvalue

    N = {}
    for m, tag in (("none", "none"), ("oracle", "oracle"), ("pjx", "judex"), ("enn", "enn"), ("aum", "aum"),
                   ("loocv_bz", "loocv"), ("priv", "priv"), ("cl", "cl"), ("knnshap_self", "self"), ("dataoob", "oob")):
        N["LT" + tag] = avg(lt, "mlp", LT, m)
        N["TL" + tag] = avg(lt, "mlp_tail", LT, m)
        N["TE" + tag] = avg(lt, "tail_clean_removed", LT, m)
        N["ST" + tag] = avg(std, "mlp", STD, m)
        N["TB" + tag] = avg(tab, "mlp", TAB, m)
        N["NNLT" + tag] = avg(lt, "nn1", LT, m)
    for m, tag in (("pjx@rate", "judexrate"), ("pjx_test", "judexconf"), ("enn@rate", "ennrate"), ("cl@rate", "clrate"),
                   ("dataoob", "oobrate"), ("smallloss", "slrate"), ("priv", "privrate")):
        N["TE" + tag] = avg(lt, "tail_clean_removed", LT, m)
        N["LT" + tag] = avg(lt, "mlp", LT, m)
    N["LTgaporacle"] = N["LToracle"] - N["LTjudex"]
    N["LTrankjudex"] = rank(lt, "mlp", LT, "pjx")
    N["TLrankjudex"] = rank(lt, "mlp_tail", LT, "pjx")
    N["STrankjudex"] = rank(std, "mlp", STD, "pjx")
    N["TBrankjudex"] = rank(tab, "mlp", TAB, "pjx")
    n, w, p = win(lt, "mlp", LT, "pjx", "priv")
    N["LTnpairs"] = n; N["LTwinpriv"] = w
    for tag in ("judex", "enn", "loocv", "aum"):
        N["REC" + tag] = 100 * (N["TL" + tag] - N["TLnone"]) / (N["TLoracle"] - N["TLnone"])
        N["RECall" + tag] = 100 * (N["LT" + tag] - N["LTnone"]) / (N["LToracle"] - N["LTnone"])
    lines = []
    for k, v in N.items():
        if isinstance(v, (int, np.integer)):
            s = str(v)
        elif "rank" in k:
            s = f"{v:.1f}"
        elif k.startswith("REC") or k == "LTwinpriv":
            s = f"{v:.0f}"
        else:
            s = f"{v:.1f}"
        lines.append(f"\\newcommand{{\\{k}}}{{{s}}}")
    open(os.path.join(OUT, "numbers.tex"), "w").write("\n".join(lines) + "\n")
    for k, v in N.items():
        print(k, v)


if __name__ == "__main__":
    numbers()
