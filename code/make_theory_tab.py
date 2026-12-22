"""Tables of the theory checks (v2): Table 2 of the main paper and Tables S.. of the supplement, from
../results/v2/theory2_*.json. Also writes the macros used in the text (tables/numbers_theory.tex)."""
import json
import numpy as np

SETTINGS = [("c100lt_sym0.2", "dinov2", "C100-LT, sym 20\\%", "DINOv2", "sym", 0.2, 20),
            ("c100lt_sym0.2", "clip", "C100-LT, sym 20\\%", "CLIP", "sym", 0.2, 20),
            ("c100lt_sym0.4", "dinov2", "C100-LT, sym 40\\%", "DINOv2", "sym", 0.4, 20),
            ("c100lt_asym0.3", "dinov2", "C100-LT, asym 30\\%", "DINOv2", "asym", 0.3, 20),
            ("c100lt_asym0.3", "clip", "C100-LT, asym 30\\%", "CLIP", "asym", 0.3, 20),
            ("c100lt_real", "dinov2", "C100-LT, real", "DINOv2", "real", None, 20),
            ("c100lt_real", "clip", "C100-LT, real", "CLIP", "real", None, 20),
            ("ng20lt_sym0.2", "mpnet", "20NG-LT, sym 20\\%", "MPNet", "sym", 0.2, 5),
            ("ng20lt_asym0.3", "mpnet", "20NG-LT, asym 30\\%", "MPNet", "asym", 0.3, 5),
            ("c10sym0.4", "dinov2", "CIFAR-10, sym 40\\%", "DINOv2", "sym", 0.4, 10),
            ("c10asym0.4", "dinov2", "CIFAR-10, flips", "DINOv2", "flips", None, 10),
            ("c10n_worst", "dinov2", "CIFAR-10N, worst", "DINOv2", "real", None, 10)]


def f2(x):
    return "--" if x is None or x != x else f"{x:.2f}"


def main():
    D = {}
    for d, feat, *_ in SETTINGS:
        D[(d, feat)] = json.load(open(f"../results/v2/theory2_{d}_{feat}.json"))
    # ---------------------------------------------------------------- main-text table
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Checks of Theorem~\ref{thm:selfval}, Corollary~\ref{cor:noisy} and Propositions~\ref{prop:oracle} and~\ref{prop:refined} on 64 shared coalitions (seed 10, test half). "
         r"Pred.: $\kappa$ for the raw jury under symmetric noise (Corollary~\ref{cor:noisy}(b)) and $1-\eta$ for the oracle jury under a common noise rate (Proposition~\ref{prop:oracle}), which the refined jury approximates; real noise and the CIFAR-10 class flips have class-dependent rates. Ratio: mean peer-judged over mean test-set externality, for corrupted, clean and clean rare examples (raw jury) and for clean examples (refined jury). "
         r"$r$: Pearson correlation with the test-set externality, over all and over clean examples; sign: share of examples with the same sign. "
         r"P/R: precision and recall of the clean examples the raw jury calls harmful, against the clean examples whose test-set externality is negative. Cert.: share of examples whose sign Proposition~\ref{prop:refined} certifies.}",
         r"\label{tab:selfval}", r"\setlength{\tabcolsep}{1.6pt}", r"\resizebox{\columnwidth}{!}{%",
         r"\begin{tabular}{@{}llccccccc@{}}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Ratio} & & & & \\",
         r"\cmidrule(lr){4-5}",
         r"Setting & Enc. & Pred. & raw: corr./clean/rare & refined & $r$: all/clean & sign & P/R & Cert.\\", r"\midrule"]
    for d, feat, name, enc, kind, eta, K in SETTINGS:
        x = D[(d, feat)]
        rate = x["rate"]
        if kind == "sym":
            pred = f"$\\kappa{{=}}{1 - K * eta / (K - 1):.2f}$"
        elif kind == "asym":      # common noise rate: Proposition 1 predicts 1 - eta for the oracle jury
            pred = f"$1{{-}}\\eta{{=}}{1 - eta:.2f}$"
        else:                     # class-dependent rates (real noise, CIFAR-10 flips): no prediction
            pred = "--"
        raw, ref = x["raw"], x["refined"]
        rare = raw.get("clean_rare", {}).get("ratio")
        L.append(f"{name} & {enc} & {pred} & {f2(raw['corrupted']['ratio'])}/{f2(raw['clean']['ratio'])}/{f2(rare)} & "
                 f"{f2(ref['clean']['ratio'])} & {f2(raw['r_all'])}/{f2(raw['clean']['r'])} & {f2(raw['sign_all'])} & "
                 f"{f2(raw['pr_clean']['precision'])}/{f2(raw['pr_clean']['recall'])} & {f2(x['prop2']['certified'])}\\\\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    open("../paper/tables/selfval_tab.tex", "w").write("\n".join(L) + "\n")
    # ---------------------------------------------------------------- supplement: juries, harm, audiences
    S = [r"\begin{table}[h]", r"\centering",
         r"\caption{Further checks of Section~\mainref{sec:exp-theory} (seed 10, test half). Oracle: ratio of the oracle jury for corrupted and clean examples (Proposition~\mainref{prop:oracle} predicts $1-\eta$). "
         r"Jury: share of clean jurors dropped and of corrupted jurors kept by the refined jury, and sign agreement of the refined and oracle estimates. "
         r"$r$: within-group correlation for corrupted and clean rare examples. Harmful rare: share of clean rare examples whose test-set externality is negative under the in-distribution and the balanced target. "
         r"P/R rare: precision and recall of the clean rare examples the raw jury calls harmful (in-distribution target). Empty: examples with an empty audience, and the share of them that are corrupted.}",
         r"\label{tab:selfval-more}", r"\small", r"\setlength{\tabcolsep}{2.5pt}",
         r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
         r"Setting & Enc. & Oracle & Jury: drop/keep/sign & $r$: corr./rare & Harmful rare & P/R rare & Empty\\", r"\midrule"]
    for d, feat, name, enc, kind, eta, K in SETTINGS:
        x = D[(d, feat)]
        o, raw, p2 = x["oracle"], x["raw"], x["prop2"]
        hr = x["test_harmful"].get("clean_rare")
        prr = raw.get("pr_clean_rare")
        S.append(f"{name} & {enc} & {f2(o['corrupted']['ratio'])}/{f2(o['clean']['ratio'])} & "
                 f"{f2(p2['clean_dropped'])}/{f2(p2['corrupted_kept'])}/{f2(p2['sign_ref_vs_oracle'])} & "
                 f"{f2(raw['corrupted']['r'])}/{f2(raw.get('clean_rare', {}).get('r'))} & "
                 + (f"{f2(hr['indist'])}/{f2(hr['balanced'])}" if hr else "--") + " & "
                 + (f"{f2(prr['precision'])}/{f2(prr['recall'])}" if prr else "--") + " & "
                 f"{x['audience']['empty_n']} ({f2(x['audience']['empty_corrupted'])})\\\\")
    S += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    # density asymmetry by tier
    S += ["", r"\begin{table}[h]", r"\centering",
          r"\caption{Density asymmetry (Lemma~\mainref{lem:asym}) on every long-tailed setting (seed 10): purity of the forward and the reverse 10-neighbourhoods of clean examples, by subclass tier (0: largest, 4: rarest), with clean labels and, as a label-free diagnostic, with the observed noisy labels. Entries: forward/reverse.}",
          r"\label{tab:asym}", r"\small", r"\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular}{@{}llccccc@{}}", r"\toprule",
          r"Setting & Labels & Tier 0 & Tier 1 & Tier 2 & Tier 3 & Tier 4\\", r"\midrule"]
    for d, feat, name, enc, kind, eta, K in SETTINGS:
        x = D[(d, feat)]
        if "asym_by_tier" not in x:
            continue
        for lab in ("clean", "noisy"):
            row = f"{name} ({enc}) & {lab}"
            for t in range(5):
                v = x["asym_by_tier"].get(str(t))
                row += " & --" if v is None else f" & {f2(v['fwd_' + lab])}/{f2(v['rev_' + lab])}"
            S.append(row + r"\\")
    S += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open("../paper/tables/selfval_more.tex", "w").write("\n".join(S) + "\n")
    # ---------------------------------------------------------------- macros
    sym = [D[(d, f)] for d, f, _, _, k, _, _ in SETTINGS if k == "sym"]
    lt = [D[(d, f)] for d, f, *_ in SETTINGS if d.startswith(("c100lt", "ng20lt"))]
    allx = list(D.values())
    M = {
        "THrmin": min(x["raw"]["r_all"] for x in allx), "THrmax": max(x["raw"]["r_all"] for x in allx),
        "THrcleanmin": min(x["raw"]["clean"]["r"] for x in allx), "THrcleanmax": max(x["raw"]["clean"]["r"] for x in allx),
        "THsignmin": min(x["raw"]["sign_all"] for x in allx), "THsignmax": max(x["raw"]["sign_all"] for x in allx),
        "THcertmin": min(x["prop2"]["certified"] for x in allx), "THcertmax": max(x["prop2"]["certified"] for x in allx),
        "THPmin": min(x["raw"]["pr_clean"]["precision"] for x in allx), "THPmax": max(x["raw"]["pr_clean"]["precision"] for x in allx),
        "THhrindmin": min(x["test_harmful"]["clean_rare"]["indist"] for x in lt), "THhrindmax": max(x["test_harmful"]["clean_rare"]["indist"] for x in lt),
        "THhrbalmin": min(x["test_harmful"]["clean_rare"]["balanced"] for x in lt), "THhrbalmax": max(x["test_harmful"]["clean_rare"]["balanced"] for x in lt),
    }
    with open("../paper/tables/numbers_theory.tex", "w") as f:
        for k, v in M.items():
            pct = k.startswith(("THhr",))
            f.write(f"\\newcommand{{\\{k}}}{{{int(100 * v + 0.5)}}}\n" if pct else f"\\newcommand{{\\{k}}}{{{v:.2f}}}\n")
    print(M)


if __name__ == "__main__":
    main()
