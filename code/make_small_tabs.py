"""Small supplementary tables of the v2 study: toy robustness (toy_seeds.json), iterated cleaning
(iterated.jsonl) and density asymmetry of 20NG-LT over five seeds (theory_seeds/*.json)."""
import collections
import json
import numpy as np

OUT = "../paper/tables/"


def toy():
    rows = json.load(open("../results/v2/toy_seeds.json"))
    agg = collections.defaultdict(lambda: dict(recall=[], rare=[], wiped=0, n=0))
    for r in rows:
        m = "judex" if r["method"].startswith("judex") else r["method"]
        a = agg[m]
        a["recall"].append(r["recall"])
        a["rare"].append(r["rare_removed"])
        a["wiped"] += r["rare_groups_wiped"]
        a["n"] += 1
    names = [("enn", r"$k$NN editing ($k=10$)"), ("rknn", r"reverse-$k$NN rule ($k=10$)"),
             ("rknn_ref", r"reverse-$k$NN rule, refined"), ("judex", r"\JUDEX{} (three coalition seeds)")]
    L = [r"\begin{table}[h]", r"\centering",
         r"\caption{The 2-D illustration of Fig.~\mainref{fig:toy} over 20 data seeds: mean noise recall, mean number of rare points removed (of 8) and number of whole rare groups removed (two groups per run).}",
         r"\label{tab:toy}", r"\small", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
         r"Method & Runs & Noise recall & Rare points removed & Rare groups removed\\", r"\midrule"]
    for k, nm in names:
        a = agg[k]
        L.append(f"{nm} & {a['n']} & {np.mean(a['recall']):.3f} & {np.mean(a['rare']):.2f} & {a['wiped']} of {2 * a['n']}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(OUT + "toy_tab.tex", "w").write("\n".join(L) + "\n")
    return {k: dict(recall=float(np.mean(v["recall"])), rare=float(np.mean(v["rare"])), wiped=v["wiped"], n=v["n"]) for k, v in agg.items()}


def iterated():
    rows = [json.loads(l) for l in open("../results/v2/iterated.jsonl")]
    L = [r"\begin{table}[h]", r"\centering",
         r"\caption{Iterated cleaning (Section~\mainref{sec:th-iter}): \JUDEX{} is rerun on the examples it kept, four times (DINOv2, seed 10). Removed: share of the original training set; recall: share of corrupted examples removed; clean, head and tail: share of clean, clean head and clean rare examples removed; accuracy (\%) of three learners (in-distribution) and of the regularized MLP on rare subpopulations. Round 1 is \JUDEX{}.}",
         r"\label{tab:iter}", r"\small", r"\setlength{\tabcolsep}{3.5pt}", r"\begin{tabular}{@{}llccccccccc@{}}", r"\toprule",
         r"Setting & Round & Removed & Recall & Clean & Head & Tail & 1-NN & Linear & Reg.\ MLP & Rare\\", r"\midrule"]
    names = {"c100lt_real": "C100-LT real", "c100lt_sym0.2": "C100-LT sym 20\\%"}
    last = None
    for r in rows:
        if last is not None and r["data"] != last:
            L.append(r"\midrule")
        last = r["data"]
        L.append(f"{names[r['data']]} & {r['round']} & {100 * r['removed']:.1f} & {100 * r['recall']:.1f} & {100 * r['clean_removed']:.1f} & "
                 f"{100 * r['head_clean_removed']:.1f} & {100 * r['tail_clean_removed']:.1f} & {100 * r['nn1_te_ind']:.1f} & "
                 f"{100 * r['lin_te_ind']:.1f} & {100 * r['mlpr_te_ind']:.1f} & {100 * r['mlpr_te_rare']:.1f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(OUT + "iter_tab.tex", "w").write("\n".join(L) + "\n")


def ng_seeds():
    L = [r"\begin{table}[h]", r"\centering",
         r"\caption{Density asymmetry on 20NG-LT over five seeds (10 to 14): mean forward/reverse purity of clean examples (clean labels) and the number of seeds in which the reverse neighbourhood is purer.}",
         r"\label{tab:ngseeds}", r"\small", r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
         r"Setting & Encoder & Head tier & Second-rarest tier & Rarest tier\\", r"\midrule"]
    for d, dn in (("ng20lt_sym0.2", "sym 20\\%"), ("ng20lt_asym0.3", "asym 30\\%")):
        for f, fn in (("mpnet", "MPNet"), ("minilm", "MiniLM")):
            a = []
            for s in range(10, 15):
                x = json.load(open(f"../results/v2/theory_seeds/theory2_{d}_{f}_s{s}.json"))["asym_by_tier"]
                a.append([(x[str(t)]["fwd_clean"], x[str(t)]["rev_clean"]) for t in range(5)])
            a = np.array(a)
            cells = []
            for t in (0, 3, 4):
                cells.append(f"{a[:, t, 0].mean():.2f}/{a[:, t, 1].mean():.2f} ({int((a[:, t, 1] > a[:, t, 0]).sum())}/5)")
            L.append(f"{dn} & {fn} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(OUT + "ngseeds_tab.tex", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    print(toy())
    iterated()
    ng_seeds()
    print("written")
