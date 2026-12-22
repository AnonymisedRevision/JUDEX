"""Table S (exact probabilities of Theorem 3 versus its bounds) from ../results/v2/theory_exact.json."""
import json

d = json.load(open("../results/v2/theory_exact.json"))
rare = {(r["K"], r["eta"], r["m"]): r for r in d["rare"]}
enn = {(r["K"], r["eta"], r["m"], r["k"]): r for r in d["enn"]}
head = {(r["K"], r["eta"]): r for r in d["head"]}


def f(x):
    return "--" if x != x else f"{x:.3f}"


lines = [r"\begin{table}[h]", r"\centering",
         r"\caption{Exact probabilities of the events of Theorem~\mainref{thm:separation} (leave-one-out family, "
         r"$\cK=\{3,10,30\}$, symmetric noise, $2\times10^5$ draws) and the bounds of the theorem in parentheses "
         r"(--: the bound does not apply, $k<2m$). Keep: a clean member of a rare group of $m$ examples is kept by the "
         r"sign rule. $k$NN editing: the same member is removed by editing with $k$ neighbours. Last row: a corrupted head "
         r"example is removed by the sign rule.}",
         r"\label{tab:exact}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule"]
for K in (20, 5):
    for eta in (0.2, 0.4):
        lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{$K={K}$, $\eta={eta}$}}}}\\")
        lines.append(r"$m$ & 2 & 3 & 4 & 6 & 8 & 14\\")
        lines.append(r"\midrule")
        row = r"\JUDEX{} sign rule keeps"
        for m in (2, 3, 4, 6, 8, 14):
            r = rare[(K, eta, m)]
            row += f" & {f(r['keep'])} ({f(r['bound'])})"
        lines.append(row + r"\\")
        for k in (3, 10, 30):
            row = rf"$k$NN editing ($k={k}$) removes"
            for m in (2, 3, 4, 6, 8, 14):
                r = enn[(K, eta, m, k)]
                row += f" & {f(r['remove'])} ({f(r['bound'])})"
            lines.append(row + r"\\")
        h = head[(K, eta)]
        lines.append(rf"Corrupted head removed & \multicolumn{{6}}{{c}}{{{f(h['remove'])} ({f(h['bound'])})}}\\")
        lines.append(r"\midrule")
lines[-1] = r"\bottomrule"
lines += [r"\end{tabular}", r"\end{table}"]
open("../paper/tables/exact_tab.tex", "w").write("\n".join(lines) + "\n")
print("written")
