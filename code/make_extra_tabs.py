"""Tables for the end-to-end and fine-tuning runs (deep.jsonl, finetune.jsonl), the out-of-distribution junk
(ood.jsonl) and the cell-level statistical tests (stats_v2.json)."""
import collections
import json
import numpy as np
from agg_v2 import key_of, NAMES

OUT = "../paper/tables/"


def load(path):
    try:
        rows = [json.loads(l) for l in open(path)]
    except FileNotFoundError:
        return []
    for r in rows:
        r["key"] = key_of(r["method"], "nat")
    return rows


def deep_ft():
    d = load("../results/v2/deep.jsonl")
    f = load("../results/v2/finetune.jsonl")
    if not d and not f:
        return
    order = ["none", "enn", "aum", "selfshap", "judex", "oracle"]
    cols = []
    for rows, data, tag in ((d, "c100lt_real", "ResNet-18, real"), (d, "c100lt_asym0.3", "ResNet-18, asym"),
                            (f, "c100lt_real", "Fine-tuned, real")):
        agg = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            if r["data"] == data:
                agg[r["key"]]["acc_ind"].append(r["acc_ind"])
                agg[r["key"]]["rare"].append(r["rare"])
        cols.append((tag, agg))
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Networks trained on raw images of the cleaned CIFAR-100-LT (three seeds; mean $\pm$ sample standard deviation): ResNet-18 from scratch with real and asymmetric noise, and the DINOv2 encoder fine-tuned with real noise. In-dist.: in-distribution accuracy (\%); Rare: accuracy on rare subclasses. Cleaning decisions use the frozen DINOv2 embeddings.}",
         r"\label{tab:deep}", r"\setlength{\tabcolsep}{2pt}", r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{@{}l" + "cc" * len(cols) + "@{}}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + t + "}" for t, _ in cols) + r"\\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(cols))),
         "Method & " + " & ".join(["In-dist. & Rare"] * len(cols)) + r"\\", r"\midrule"]
    for k in order:
        parts = [NAMES.get(k, k)]
        for _, agg in cols:
            if k not in agg:
                parts += ["--", "--"]
                continue
            for m in ("acc_ind", "rare"):
                v = np.array(agg[k][m]) * 100
                parts.append(f"{v.mean():.1f}\\,{{\\scriptsize$\\pm${v.std(ddof=1):.1f}}}")
        if k == "oracle":
            L.append(r"\midrule")
        L.append(" & ".join(parts) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    open(OUT + "deep_tab.tex", "w").write("\n".join(L) + "\n")


def deep_numbers():
    """Paired differences (same seed) behind the end-to-end text of the main paper."""
    out, wins, runs, gains = {}, 0, 0, 0
    for path, data, tag in (("../results/v2/deep.jsonl", "c100lt_real", "Real"), ("../results/v2/deep.jsonl", "c100lt_asym0.3", "Asym"),
                            ("../results/v2/finetune.jsonl", "c100lt_real", "Ft")):
        by = collections.defaultdict(dict)
        for r in load(path):
            if r["data"] == data:
                by[r["key"]][r["seed"]] = r
        seeds = sorted(by["judex"])
        diff = lambda a, b, m: np.array([100 * (by[a][s][m] - by[b][s][m]) for s in seeds])
        out[f"DP{tag}jnone"] = f"{diff('judex', 'none', 'acc_ind').mean():.1f}"
        out[f"DP{tag}ennj"] = f"{diff('enn', 'judex', 'acc_ind').mean():.1f}"
        out[f"DP{tag}rarejenn"] = f"{diff('judex', 'enn', 'rare').mean():.1f}"
        out[f"DP{tag}rarejnone"] = f"{diff('judex', 'none', 'rare').mean():+.1f}".replace("-", "$-$").replace("+", "")
        out[f"DP{tag}rarennnone"] = f"{abs(diff('enn', 'none', 'rare').mean()):.1f}"
        out[f"DP{tag}selfj"] = f"{diff('selfshap', 'judex', 'acc_ind').mean():+.1f}"
        wins += int((diff("judex", "enn", "rare") > 0).sum())
        gains += int((diff("judex", "none", "acc_ind") > 0).sum())
        runs += len(seeds)
        n = by["none"][seeds[0]]
        if tag == "Asym":
            lt = [json.loads(l) for l in open("../results/v2/main_lt.jsonl")]     # training size, from the logs
            ntr = next(round(r["removed"] / r["removed_frac"]) for r in lt if r["data"] == data and r["removed_frac"] > 0)
            out["DPaumremoved"] = f"{100 * np.mean([by['aum'][s]['removed'] for s in seeds]) / ntr:.0f}"
    out["DPwinsrare"], out["DPgains"], out["DPruns"] = str(wins), str(gains), str(runs)
    with open(OUT + "numbers_deep.tex", "w") as f:
        for k, v in out.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(out)


def ood():
    rows = load("../results/v2/ood.jsonl")
    if not rows:
        return
    kinds = [("near", "CIFAR-10"), ("far", "MNIST"), ("noise", "noise images")]
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        agg[(r["key"], r["kind"])]["junk"].append(r["junk_removed"])
        agg[(r["key"], r["kind"])]["acc"].append(np.mean([r["nn1_te_ind"], r["lin_te_ind"], r["mlpr_te_ind"]]))
        if "junk_empty_audience" in r:
            agg[(r["key"], r["kind"])]["empty"].append(r["junk_empty_audience"])
    keys = [k for k in ("none", "enn", "cl", "aum", "rknn_ref", "loocv", "selfshap", "privshap_rv", "judex") if any((k, kd) in agg for kd, _ in kinds)]
    L = [r"\begin{table}[h]", r"\centering",
         r"\caption{Out-of-distribution junk: CIFAR-100-LT with real noise receives 2\% extra examples with random labels, from CIFAR-10, from MNIST or random-noise images, embedded with the same encoder (mean over DINOv2 and CLIP, seed 10). Removed: share of the junk removed (\%); Acc.: in-distribution accuracy averaged over three learners (\%). For \JUDEX{}, the share of junk with an empty audience is given in parentheses.}",
         r"\label{tab:ood}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l" + "cc" * len(kinds) + "@{}}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{" + n + "}" for _, n in kinds) + r"\\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * i, 3 + 2 * i) for i in range(len(kinds))),
         "Method & " + " & ".join(["Removed & Acc."] * len(kinds)) + r"\\", r"\midrule"]
    for k in keys:
        parts = [NAMES.get(k, k)]
        for kd, _ in kinds:
            a = agg.get((k, kd))
            if not a:
                parts += ["--", "--"]
                continue
            s = f"{100 * np.mean(a['junk']):.1f}"
            if a.get("empty"):
                s += f" ({100 * np.mean(a['empty']):.0f})"
            parts += [s, f"{100 * np.mean(a['acc']):.1f}"]
        L.append(" & ".join(parts) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(OUT + "ood_tab.tex", "w").write("\n".join(L) + "\n")
    with open(OUT + "numbers_ood.tex", "w") as f:
        for k, nm in (("judex", "j"), ("enn", "enn"), ("rknn_ref", "rkref"), ("loocv", "loocv")):
            for kd, _ in kinds:
                f.write(f"\\newcommand{{\\OOD{nm}{kd}}}{{{100 * np.mean(agg[(k, kd)]['junk']):.0f}}}\n")
        em = [100 * np.mean(agg[("judex", kd)]["empty"]) for kd, _ in kinds]
        f.write(f"\\newcommand{{\\OODemptymin}}{{{min(em):.0f}}}\n\\newcommand{{\\OODemptymax}}{{{max(em):.0f}}}\n")


SHORT = {"enn": "ENN", "enn_ref": "ENN ref.", "aum": "AUM", "rknn_ref": "RkNN ref.", "loocv": "LOOCV-Bz",
         "selfshap": "Self-KS", "selfshap_ref": "Self-KS ref.", "privshap_rv": "KS$^\\dagger$", "privshap_rv_eta": "KS$^{\\dagger\\eta}$"}


def stats():
    try:
        S = json.load(open("../results/v2/stats_v2.json"))
    except FileNotFoundError:
        return
    learners = (("nn1", "1-NN"), ("lin", "linear"), ("mlp", "MLP"), ("mlpr", "reg. MLP"))
    blocks = [(g, L + suf, f"{name}, {ln}") for g, suf, name in (("lt", "_te_ind", "LT in-dist."), ("lt", "_te_rare", "LT rare"),
                                                                ("std", "_te", "Standard"), ("tab", "_te", "Tabular")) for L, ln in learners]
    keys = ["enn", "enn_ref", "aum", "rknn_ref", "loocv", "selfshap", "selfshap_ref", "privshap_rv", "privshap_rv_eta"]
    L = [r"\begin{table*}[h]", r"\centering",
         r"\caption{Cell-level comparisons of \JUDEX{} with the strongest baselines: cells won/lost (a cell is a benchmark-encoder pair, averaged over seeds), mean difference in points, and two-sided Wilcoxon $p$-values over cells with Holm's correction over all compared methods. ENN: $k$NN editing; RkNN: reverse-$k$NN rule; LOOCV-Bz: LOOCV-Banzhaf; Self-KS: Self-KNN-Shapley; KS$^\dagger$: KNN-Shapley$^\dagger$; ref.: refined voters or validators.}",
         r"\label{tab:stats}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{@{}l" + "c" * len(keys) + "@{}}", r"\toprule",
         "Comparison & " + " & ".join(SHORT[k] for k in keys) + r"\\", r"\midrule"]
    for g, m, name in blocks:
        res = S.get(g, {}).get(m, {})
        if not res:
            continue
        row1 = [name + " W/L"]
        row2 = [r"\quad diff.\ ($p_{\mathrm{Holm}}$)"]
        for k in keys:
            v = res.get(k)
            if v is None:
                row1.append("--")
                row2.append("--")
            else:
                row1.append(f"{v['wins']}/{v['losses']}")
                row2.append(f"{v['mean_diff']:+.2f} ({v['p_wilcoxon_holm']:.2f})")
        if m.startswith("nn1") and L[-1] != r"\midrule":
            L.append(r"\midrule")
        L.append(" & ".join(row1) + r"\\")
        L.append(" & ".join(row2) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    open(OUT + "stats_tab.tex", "w").write("\n".join(L) + "\n")


def runtime_and_scale():
    """Runtime of every cleaner on the 50,000-example benchmarks (timing.jsonl, written by run_timing.sh) and
    the scalability table on AlleNoise (scale.jsonl)."""
    from agg_v2 import load as load_main, ORDER
    rows = [r for r in load_main(["../results/v2/timing.jsonl"]) if r["variant"] == "nat"]
    out = {}
    if rows:
        t = collections.defaultdict(list)
        for r in rows:
            t[r["key"]].append(r["time"])
        L = [r"\begin{table}[h]", r"\centering",
             r"\caption{Wall-clock time of the cleaning step on the 50{,}000-example image benchmarks (CIFAR-10N-worst and CIFAR-100N with DINOv2, three seeds; mean seconds on a laptop RTX 3070 with no other job running). \JUDEX-conf reuses the computation of \JUDEX{}. Models: number of models trained.}",
             r"\label{tab:runtime}", r"\small", r"\begin{tabular}{@{}lrr@{}}", r"\toprule", r"Method & Time (s) & Models\\", r"\midrule"]
        models = {"aum": "2 MLPs", "smallloss": "1 MLP", "cl": "5 linear", "rolt": "per-class GMMs"}
        for o in ORDER:
            if o is None or o[0] not in t or o[0] in ("none", "oracle", "judex_conf"):
                continue
            L.append(f"{NAMES[o[0]]} & {np.mean(t[o[0]]):.1f} & {models.get(o[0], '0')}\\\\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        open(OUT + "runtime_tab.tex", "w").write("\n".join(L) + "\n")
        out["RTjudex"] = f"{np.mean(t['judex']):.0f}"
    try:
        sc = [json.loads(l) for l in open("../results/v2/scale.jsonl")]
    except FileNotFoundError:
        sc = []
    if sc:
        L = [r"\begin{table}[h]", r"\centering",
             r"\caption{Scalability on AlleNoise (random subsets of the training titles and the full set): wall-clock time (s) of \JUDEX{} with per-coalition exact search, with one exact global neighbour graph ($L=256$) and with an NN-descent graph (build + coalitions), recall@31 of the approximate lists, sign agreement of the final externalities with the exact version, and precision and recall of the removed set against the corrupted titles (exact version).}",
             r"\label{tab:scale}", r"\small", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}rrrrcccc@{}}", r"\toprule",
             r"$n$ & Exact & Graph & NN-descent & Recall@31 & Agree (graph/NN-d.) & Precision & Recall\\", r"\midrule"]
        for r in sorted(sc, key=lambda r: r["n"]):
            L.append(f"{r['n']:,}".replace(",", "{,}") + f" & {r['t_exact']:.0f} & {r['t_graph_build']:.0f}+{r['t_graph_coalitions']:.0f} & "
                     f"{r['t_approx_build']:.0f}+{r['t_approx_coalitions']:.0f} & {r['approx_recall31']:.3f} & "
                     f"{r['graph_sign_agree']:.3f}/{r['approx_sign_agree']:.3f} & {r['exact_prec']:.3f} & {r['exact_rec']:.3f}\\\\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        open(OUT + "scale_tab.tex", "w").write("\n".join(L) + "\n")
    with open(OUT + "numbers_extra2.tex", "w") as f:
        for k, v in out.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return out


if __name__ == "__main__":
    deep_ft()
    deep_numbers()
    ood()
    stats()
    print(runtime_and_scale())
