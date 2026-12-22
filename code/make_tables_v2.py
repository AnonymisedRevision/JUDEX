"""Tables of the v2 evaluation (main paper and supplement) and the numbers quoted in the text.

Reads ../results/v2/{main_lt,main_std,main_tab,allenoise}.jsonl and writes ../paper/tables/*.tex.
"""
import csv
import json
import numpy as np
from agg_v2 import load, cell_means, avg_over_cells, ranks, ORDER, NAMES, PRIVILEGED

LEARN = [("nn1", "1-NN"), ("lin", "Linear"), ("mlp", "MLP"), ("mlpr", "Reg.\\ MLP")]
NONCOMP = PRIVILEGED | {"none"}
# rows shown only in the supplement's per-setting tables (the main tables keep the others)
MAIN_EXCLUDE = {"dropstrict", "judex_r1", "privshap_dep_eta", "rolt"}
OUT = "../paper/tables/"


def fmt(v, best=None, second=None, nd=1, scale=100):
    if v is None or v != v:
        return "--"
    s = f"{scale * v:.{nd}f}"
    if best is not None and abs(v - best) < 1e-12:
        return r"\textbf{" + s + "}"
    if second is not None and abs(v - second) < 1e-12:
        return r"\underline{" + s + "}"
    return s


def top2(d, keys, higher=True):
    vals = sorted({round(d[k], 12) for k in keys if k in d and d[k] == d[k] and k not in NONCOMP}, reverse=higher)
    return (vals[0] if vals else None), (vals[1] if len(vals) > 1 else None)


def rows_in_order(present):
    out = []
    for o in ORDER:
        if o is None:
            if out and out[-1] != "MID":
                out.append("MID")
        elif o[0] in present:
            out.append(o[0])
    while out and out[-1] == "MID":
        out.pop()
    return out


def lt_main(rows):
    cells = sorted({(r["data"], r["feat"]) for r in rows})
    ind = {L: cell_means(rows, f"{L}_te_ind") for L, _ in LEARN}
    rare = {L: cell_means(rows, f"{L}_te_rare") for L, _ in LEARN}
    bal = {L: cell_means(rows, f"{L}_te") for L, _ in LEARN}
    rem = cell_means(rows, "removed_frac")
    te = cell_means(rows, "tail_clean_removed")
    he = cell_means(rows, "head_clean_removed")
    keys = set(rem)
    A = {L: avg_over_cells(ind[L], cells) for L, _ in LEARN}
    R = {L: avg_over_cells(rare[L], cells) for L, _ in LEARN}
    B = {L: avg_over_cells(bal[L], cells) for L, _ in LEARN}
    comp = [k for k in keys if k not in NONCOMP | MAIN_EXCLUDE]
    rk = {}
    for L, _ in LEARN:
        for k, v in ranks(ind[L], comp, cells).items():
            rk.setdefault(k, []).append(v)
    rank = {k: float(np.mean(v)) for k, v in rk.items()}
    rare_avg = {k: float(np.mean([R[L][k] for L, _ in LEARN if k in R[L]])) for k in keys}
    bal_avg = {k: float(np.mean([B[L][k] for L, _ in LEARN if k in B[L]])) for k in keys}
    remA, teA, heA = avg_over_cells(rem, cells), avg_over_cells(te, cells), avg_over_cells(he, cells)
    bests = {L: top2(A[L], keys) for L, _ in LEARN}
    brare, bbal = top2(rare_avg, keys), top2(bal_avg, keys)
    brank = top2({k: -v for k, v in rank.items()}, keys)
    L_ = [r"\begin{table*}[t]", r"\centering",
          r"\caption{Long-tailed benchmarks (seven settings, two encoders, three seeds: 42 runs per method). In-distribution accuracy (\%) of the four learners and their average rank over "
          r"cells among non-privileged methods; rare-subpopulation and balanced accuracy averaged over the learners; share of the training set removed; tail and head erosion (\% of clean rare "
          r"and clean head examples removed). $^\eta$: given the true noise rate; $^\dagger$, $^\ddagger$: given the clean labels of 1{,}000 examples of the training or the balanced deployment "
          r"distribution. Best and second best non-privileged values in bold and underlined; per-setting results and four further methods in Tables~\ref{S-tab:lt-ind} to~\ref{S-tab:lt-te}.}",
          r"\label{tab:lt-main}", r"\setlength{\tabcolsep}{3.4pt}", r"\footnotesize",
          r"\begin{tabular}{@{}lcccccccccc@{}}", r"\toprule",
          r" & \multicolumn{5}{c}{In-distribution accuracy} & \multicolumn{2}{c}{Mean over learners} & & \multicolumn{2}{c}{Erosion $\downarrow$}\\",
          r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){10-11}",
          r"Method & 1-NN & Linear & MLP & Reg.\ MLP & Rank & Rare & Balanced & Removed & Tail & Head\\", r"\midrule"]
    for k in rows_in_order(keys - MAIN_EXCLUDE):
        if k == "MID":
            L_.append(r"\midrule")
            continue
        cells_ = [fmt(A[L].get(k), *bests[L]) for L, _ in LEARN]
        rk_ = "--" if k not in rank else (r"\textbf{%.1f}" % rank[k] if brank[0] is not None and abs(-rank[k] - brank[0]) < 1e-12
                                         else (r"\underline{%.1f}" % rank[k] if brank[1] is not None and abs(-rank[k] - brank[1]) < 1e-12 else "%.1f" % rank[k]))
        L_.append(f"{NAMES[k]} & " + " & ".join(cells_) + f" & {rk_} & {fmt(rare_avg.get(k), *brare)} & {fmt(bal_avg.get(k), *bbal)} & "
                  f"{fmt(remA.get(k))} & {fmt(teA.get(k))} & {fmt(heA.get(k))}\\\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(OUT + "lt_main.tex", "w").write("\n".join(L_) + "\n")
    return dict(A=A, rare=rare_avg, bal=bal_avg, rank=rank, rem=remA, te=teA, he=heA, R=R, B=B)


def std_main(rs, rt, ra):
    blocks = []
    for rows, learners in ((rs, LEARN), (rt, LEARN), (ra, [("nn1", "1-NN"), ("lin", "Linear"), ("mlpr", "Reg.\\ MLP")])):
        if not rows:
            blocks.append(None)
            continue
        cells = sorted({(r["data"], r["feat"]) for r in rows})
        acc = {L: cell_means(rows, f"{L}_te") for L, _ in learners}
        A = {L: avg_over_cells(acc[L], cells) for L, _ in learners}
        keys = set(cell_means(rows, "removed_frac"))
        comp = [k for k in keys if k not in NONCOMP | MAIN_EXCLUDE]
        rk = {}
        for L, _ in learners:
            for k, v in ranks(acc[L], comp, cells).items():
                rk.setdefault(k, []).append(v)
        blocks.append(dict(A=A, keys=keys, rank={k: float(np.mean(v)) for k, v in rk.items()}, learners=learners,
                           rem=avg_over_cells(cell_means(rows, "removed_frac"), cells),
                           rare=avg_over_cells(cell_means(rows, "mlpr_te_rare"), cells) if any("mlpr_te_rare" in r for r in rows) else {}))
    allkeys = set().union(*[b["keys"] for b in blocks if b])
    L_ = [r"\begin{table*}[t]", r"\centering",
          r"\caption{Benchmarks without designed subpopulation structure: test accuracy (\%) of the learners, averaged over the eight standard settings (two seeds), the twelve tabular settings "
          r"(three seeds) and AlleNoise (one run; Rare: classes with fewer than 30 training titles). Rank: over learners and settings, among non-privileged methods. Notation as in "
          r"Table~\ref{tab:lt-main}; --: not run. Details in Tables~\ref{S-tab:std-full}, \ref{S-tab:tab-full} and~\ref{S-tab:allenoise}.}",
          r"\label{tab:std-main}", r"\setlength{\tabcolsep}{2.6pt}", r"\footnotesize",
          r"\begin{tabular}{@{}lccccc@{\hspace{6pt}}ccccc@{\hspace{6pt}}cccc@{}}", r"\toprule",
          r" & \multicolumn{5}{c}{Standard (8)} & \multicolumn{5}{c}{Tabular (12)} & \multicolumn{4}{c}{AlleNoise}\\",
          r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}\cmidrule(l){12-15}",
          r"Method & 1-NN & Lin. & MLP & Reg. & Rank & 1-NN & Lin. & MLP & Reg. & Rank & 1-NN & Lin. & Reg. & Rare\\", r"\midrule"]
    tops = []
    for b in blocks:
        if b is None:
            tops.append(None)
            continue
        tops.append({L: top2(b["A"][L], b["keys"]) for L, _ in b["learners"]})
    for k in rows_in_order(allkeys - MAIN_EXCLUDE):
        if k == "MID":
            L_.append(r"\midrule")
            continue
        parts = [NAMES[k]]
        for bi, b in enumerate(blocks):
            n = 5 if bi < 2 else 4
            if b is None or k not in b["keys"]:
                parts += ["--"] * n
                continue
            for L, _ in b["learners"]:
                parts.append(fmt(b["A"][L].get(k), *tops[bi][L]))
            if bi < 2:
                parts.append("--" if k not in b["rank"] else "%.1f" % b["rank"][k])
            else:
                parts.append(fmt(b["rare"].get(k)))
        L_.append(" & ".join(parts) + r"\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(OUT + "std_main.tex", "w").write("\n".join(L_) + "\n")
    return blocks


LT_SET = [("c100lt_sym0.2", "C100 S20"), ("c100lt_sym0.4", "C100 S40"), ("c100lt_asym0.3", "C100 A30"), ("c100lt_real", "C100 Real"),
          ("ng20lt_sym0.2", "20NG S20"), ("ng20lt_sym0.4", "20NG S40"), ("ng20lt_asym0.3", "20NG A30")]
STD_SET = [("c10n_worst", "C10N W"), ("c10n_rand1", "C10N R1"), ("c10n_aggre", "C10N Ag"), ("c100n", "C100N"),
           ("c10asym0.4", "C10 flips"), ("agnews_sym0.2", "AG S20"), ("agnews_sym0.4", "AG S40"), ("agnews_asym0.3", "AG A30")]


def per_setting(rows, metric, settings, label, caption, higher=True):
    """One table: rows = methods, columns = settings (mean over encoders and seeds). higher=False: lower is better."""
    by = {}
    for r in rows:
        if metric in r:
            by.setdefault(r["key"], {}).setdefault(r["data"], []).append(r[metric])
    keys = set(by)
    L_ = [r"\begin{table*}[h]", r"\centering", r"\caption{" + caption + "}", r"\label{" + label + "}",
          r"\setlength{\tabcolsep}{3pt}", r"\footnotesize"] + ([r"\resizebox{\textwidth}{!}{%"] if len(settings) > 8 else []) + [
          r"\begin{tabular}{@{}l" + "c" * (len(settings) + 1) + "@{}}", r"\toprule",
          "Method & " + " & ".join(n for _, n in settings) + r" & Avg\\", r"\midrule"]
    means = {k: {d: float(np.mean(v)) for d, v in by[k].items()} for k in keys}
    colbest = {}
    for d, _ in settings:
        vals = sorted({round(means[k][d], 12) for k in keys if d in means[k] and k not in NONCOMP}, reverse=higher)
        colbest[d] = (vals[0] if vals else None, vals[1] if len(vals) > 1 else None)
    for k in rows_in_order(keys):
        if k == "MID":
            L_.append(r"\midrule")
            continue
        vals = [means[k].get(d) for d, _ in settings]
        avg = float(np.mean([v for v in vals if v is not None])) if all(v is not None for v in vals) else None
        L_.append(NAMES[k] + " & " + " & ".join(fmt(v, *colbest[d]) for v, (d, _) in zip(vals, settings)) + f" & {fmt(avg)}\\\\")
    L_ += [r"\bottomrule", r"\end{tabular}" + ("}" if len(settings) > 8 else ""), r"\end{table*}"]
    return "\n".join(L_) + "\n"


def tier_table(rows):
    """Accuracy per subpopulation tier (mean over the four learners, encoders, noise settings and seeds), next to the
    head and tail erosion of every method."""
    groups = [("c100lt", "CIFAR-100-LT"), ("ng20lt", "20NG-LT")]
    acc, ero = {}, {}
    for r in rows:
        g = next(g for g, _ in groups if r["data"].startswith(g))
        acc.setdefault((r["key"], g), []).append(np.mean([r[f"{L}_te_tiers"] for L, _ in LEARN], 0))
        ero.setdefault((r["key"], g), []).append((r["head_clean_removed"], r["tail_clean_removed"]))
    keys = {k for k, _ in acc}
    A = {kg: np.r_[np.mean(v, 0), np.mean(ero[kg], 0)] for kg, v in acc.items()}
    best = {}
    for g, _ in groups:
        for c in range(5):
            vals = sorted({round(float(A[(k, g)][c]), 12) for k in keys if k not in NONCOMP}, reverse=True)
            best[(g, c)] = (vals[0], vals[1])
    L_ = [r"\begin{table*}[h]", r"\centering",
          r"\caption{Long-tailed benchmarks: accuracy (\%) per subpopulation tier, averaged over the four learners, the encoders, the noise settings and three seeds, next to the head and tail erosion (\% of clean examples of the largest tier and of the two rarest tiers removed). Tier 1 holds the largest subclasses (500 images on CIFAR-100-LT, up to 400 documents on 20NG-LT) and tier 5 the smallest (4 images, 3 to 7 documents).}",
          r"\label{tab:lt-tiers}", r"\setlength{\tabcolsep}{3pt}", r"\footnotesize", r"\begin{tabular}{@{}l" + "ccccc@{\\hspace{5pt}}cc@{\\hspace{9pt}}" * 2 + "@{}}", r"\toprule",
          " & " + " & ".join(r"\multicolumn{7}{c}{" + n + "}" for _, n in groups) + r"\\", r"\cmidrule(lr){2-8}\cmidrule(lr){9-15}",
          "Method & " + " & ".join(["T1 & T2 & T3 & T4 & T5 & Head & Tail"] * 2) + r"\\", r"\midrule"]
    for k in rows_in_order(keys):
        if k == "MID":
            L_.append(r"\midrule")
            continue
        parts = [NAMES[k]]
        for g, _ in groups:
            parts += [fmt(A[(k, g)][c], *best[(g, c)]) for c in range(5)] + [fmt(A[(k, g)][5]), fmt(A[(k, g)][6])]
        L_.append(" & ".join(parts) + r"\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    ours = {"judex", "judex_conf", "judex_eta", "judex_r1", "judexbal"}
    with open(OUT + "numbers_tiers.tex", "w") as f:    # tiers in which a JUDEX variant is the best non-privileged method
        words = {1: "one of the five", 2: "two of the five", 3: "three of the five", 4: "four of the five", 5: "all five"}
        for g, tag in (("c100lt", "TIERc"), ("ng20lt", "TIERn")):
            win = sum(max((k for k in keys if k not in NONCOMP), key=lambda k: A[(k, g)][c]) in ours for c in range(5))
            f.write("\\newcommand{\\%s}{%s}\n" % (tag, words[win]))
    return "\n".join(L_) + "\n"


def allenoise_table(rows):
    """AlleNoise in full: detection quality, erosion, accuracy of the three learners and time of every cleaner."""
    by = {r["key"]: r for r in rows}
    cols = [("nn1_te", 1), ("lin_te", 1), ("mlpr_te", 1), ("mlpr_te_rare", 1)]
    best = {c: top2({k: r[c] for k, r in by.items()}, by) for c, _ in cols}
    L_ = [r"\begin{table*}[h]", r"\centering",
          r"\caption{AlleNoise (401{,}848 training titles, 5{,}692 classes, 14.7\% of the labels wrong; one run). Share of the training set removed, precision and recall of the removed set, AUROC of the score, tail and head erosion (\%), accuracy (\%) of the three learners, accuracy of the regularized MLP on the classes with fewer than 30 training titles, and time of the cleaning step (s, no other job on the GPU). Methods with the superscript $\eta$ receive the true noise rate. Best and second best non-privileged accuracies in bold and underlined; no cleaning is shown for reference.}",
          r"\label{tab:allenoise}", r"\setlength{\tabcolsep}{4pt}", r"\footnotesize", r"\begin{tabular}{@{}lccccccccccr@{}}", r"\toprule",
          r"Method & Removed & Precision & Recall & AUROC & Tail & Head & 1-NN & Linear & Reg.\ MLP & Rare & Time\\", r"\midrule"]
    for k in rows_in_order(set(by)):
        if k == "MID":
            L_.append(r"\midrule")
            continue
        r = by[k]
        empty = k == "none"
        parts = [NAMES[k], fmt(r["removed_frac"])] + (["--"] * 5 if empty else [fmt(r["precision"]), fmt(r["recall"]), f"{r['auroc']:.2f}", fmt(r["tail_clean_removed"]), fmt(r["head_clean_removed"])])
        parts += [fmt(r[c], *best[c]) for c, _ in cols] + ["--" if k in ("none", "oracle") else f"{r['time_clean']:.0f}"]
        L_.append(" & ".join(parts) + r"\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(L_) + "\n"


def tuning_table():
    rows = list(csv.DictReader(open("../results/v2/tuning_table.csv")))
    sel = set(json.load(open("../results/v2/selected.json")).values())
    L_ = [r"\begingroup\footnotesize", r"\setlength{\tabcolsep}{3pt}",
          r"\begin{longtable}{@{}llcc@{}}",
          r"\caption{Development runs: every configuration tried, with its mean validation accuracy (\%) over the twelve development runs and the three tuning learners (in-distribution accuracy on long-tailed data; balanced accuracy for the methods whose target is the balanced distribution). Selected configurations are marked with $\star$.}\label{tab:tuning}\\",
          r"\toprule", r"Family & Configuration & Rule & Validation accuracy\\", r"\midrule", r"\endfirsthead", r"\toprule",
          r"Family & Configuration & Rule & Validation accuracy\\", r"\midrule", r"\endhead"]
    for r in sorted(rows, key=lambda r: (r["family"], r["variant"], -float(r["mean_val_acc"]))):
        if r["complete"] != "True":
            continue
        star = r"$\star$ " if r["spec"] in sel else ""
        spec = r["spec"].replace("_", r"\_")
        L_.append(f"{r['family'].replace('_', ' ')} & {star}\\texttt{{{spec}}} & {'sign' if r['variant'] == 'nat' else '$\\eta$'} & {float(r['mean_val_acc']):.2f}\\\\")
    L_ += [r"\bottomrule", r"\end{longtable}", r"\endgroup"]
    open(OUT + "tuning_tab.tex", "w").write("\n".join(L_) + "\n")


def main():
    rl = load(["../results/v2/main_lt.jsonl"])
    rs = load(["../results/v2/main_std.jsonl"])
    rt = load(["../results/v2/main_tab.jsonl"])
    ra = load(["../results/v2/allenoise.jsonl"])
    out = {}
    if rl:
        out["lt"] = lt_main(rl)
        sup = ""
        for L, Ln in LEARN:
            sup += per_setting(rl, f"{L}_te_ind", LT_SET, f"tab:lt-ind-{L}" if L != "nn1" else "tab:lt-ind",
                               f"Long-tailed benchmarks: in-distribution accuracy (\\%) of the {Ln} learner per setting (mean over both encoders and three seeds).")
        sup += per_setting(rl, "mlp_te_rare", LT_SET, "tab:lt-rare", "Long-tailed benchmarks: accuracy (\\%) of the interpolating MLP on the rare subpopulations per setting.")
        sup += per_setting(rl, "lin_te_rare", LT_SET, "tab:lt-rare-lin", "Long-tailed benchmarks: accuracy (\\%) of the linear probe on the rare subpopulations per setting.")
        sup += per_setting(rl, "mlp_te", LT_SET, "tab:lt-bal", "Long-tailed benchmarks: subpopulation-balanced accuracy (\\%) of the interpolating MLP per setting.")
        sup += tier_table(rl)
        sup += per_setting(rl, "tail_clean_removed", LT_SET, "tab:lt-te", "Long-tailed benchmarks: tail erosion (\\% of clean rare examples removed) per setting; lower is better, and the lowest values are in bold. The methods remove different amounts of noise, so this table should be read with Fig.~\\mainref{fig:curves}, which compares them at equal noise recall.", higher=False)
        open(OUT + "lt_supp.tex", "w").write(sup)
    if rs or rt or ra:
        out["std"] = std_main(rs, rt, ra)
        sup = ""
        if rs:
            for L, Ln in LEARN:
                sup += per_setting(rs, f"{L}_te", STD_SET, "tab:std-full" if L == "nn1" else f"tab:std-full-{L}",
                                   f"Standard benchmarks: test accuracy (\\%) of the {Ln} learner per setting (two seeds).")
        if rt:
            tabs = sorted({r["data"] for r in rt})
            TAB_SET = [(d, d.replace("tab_", "").replace("_sym0.2", " 20").replace("_sym0.4", " 40")) for d in tabs]
            for L, Ln in LEARN:
                sup += per_setting(rt, f"{L}_te", TAB_SET, "tab:tab-full" if L == "nn1" else f"tab:tab-full-{L}",
                                   f"Tabular benchmarks: test accuracy (\\%) of the {Ln} learner per setting (three seeds).")
        if ra:
            open(OUT + "allenoise_tab.tex", "w").write(allenoise_table(ra))
        open(OUT + "std_supp.tex", "w").write(sup)
    tuning_table()
    json.dump({k: {kk: vv for kk, vv in v.items() if isinstance(vv, dict)} for k, v in out.items() if isinstance(v, dict)},
              open("../results/v2/summary_lt.json", "w"), indent=1, default=float)
    print("tables written")


if __name__ == "__main__":
    main()
