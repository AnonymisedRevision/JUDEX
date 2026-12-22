"""Macros for the scalability statement of Section 5 from ../results/v2/scale.jsonl (largest n present)."""
import json
rows = [json.loads(l) for l in open("../results/v2/scale.jsonl")]
r = max(rows, key=lambda r: r["n"])
M = {"SCn": f"{r['n']:,}".replace(",", "{,}"),
     "SCexact": f"{r['t_exact']:.0f}",
     "SCgraph": f"{r['t_graph_build'] + r['t_graph_coalitions']:.0f}",
     "SCapprox": f"{r['t_approx_build'] + r['t_approx_coalitions']:.0f}",
     "SCagree": f"{100 * min(r['graph_sign_agree'], r['approx_sign_agree']):.1f}".rstrip("0").rstrip("."),
     "SCrecall": f"{100 * r['approx_recall31']:.1f}"}
with open("../paper/tables/numbers_scale.tex", "w") as f:
    for k, v in M.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(M)
