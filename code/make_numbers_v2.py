"""Every number quoted in the results text of the revised paper, computed from the v2 logs.
Writes ../paper/tables/numbers_v2.tex (LaTeX macros) and prints them."""
import json
import numpy as np
from agg_v2 import load, cell_means, avg_over_cells, ranks, PRIVILEGED, NAMES

L4 = ("nn1", "lin", "mlp", "mlpr")
OURS = {"judex", "judex_conf", "judex_eta", "judex_r1", "judexbal"}
M = {}


def pct(v, nd=1):
    return "--" if v is None or v != v else f"{100 * v:.{nd}f}"


def put(name, v, nd=1, raw=False):
    M[name] = v if raw else pct(v, nd)


def mean_over_learners(d, key, learners=L4):
    vals = [d[L].get(key) for L in learners if key in d[L]]
    return float(np.mean(vals)) if vals else float("nan")


def block(rows, tag, ind=True):
    """Averages over cells for every method: in-distribution (or plain) accuracy per learner, rare and
    balanced accuracy averaged over learners, removal and erosion."""
    cells = sorted({(r["data"], r["feat"]) for r in rows})
    learners = [L for L in L4 if any(f"{L}_te" in r for r in rows)]
    acc = {L: avg_over_cells(cell_means(rows, f"{L}_te_ind" if ind else f"{L}_te"), cells) for L in learners}
    out = dict(cells=cells, learners=learners, acc=acc)
    if ind:
        out["rare"] = {L: avg_over_cells(cell_means(rows, f"{L}_te_rare"), cells) for L in learners}
        out["bal"] = {L: avg_over_cells(cell_means(rows, f"{L}_te"), cells) for L in learners}
        out["te"] = avg_over_cells(cell_means(rows, "tail_clean_removed"), cells)
        out["he"] = avg_over_cells(cell_means(rows, "head_clean_removed"), cells)
    out["rem"] = avg_over_cells(cell_means(rows, "removed_frac"), cells)
    out["prec"] = avg_over_cells(cell_means(rows, "precision"), cells)
    out["rec"] = avg_over_cells(cell_means(rows, "recall"), cells)
    keys = set(out["rem"])
    comp = [k for k in keys if k not in PRIVILEGED | {"none"} | {"dropstrict", "judex_r1", "privshap_dep_eta", "rolt"}]
    rk = {}
    for L in learners:
        cm = cell_means(rows, f"{L}_te_ind" if ind else f"{L}_te")
        for k, v in ranks(cm, comp, cells).items():
            rk.setdefault(k, []).append(v)
    out["rank"] = {k: float(np.mean(v)) for k, v in rk.items()}
    out["keys"] = keys
    out["comp"] = comp
    return out


def best_baseline(d, metric_by_key, exclude=OURS):
    cand = {k: v for k, v in metric_by_key.items() if k not in PRIVILEGED | {"none"} | exclude and v == v}
    if not cand:
        return None, float("nan")
    k = max(cand, key=cand.get)
    return k, cand[k]


def extra(rl, rs, rt, ra):
    """Numbers that combine benchmarks or compare two methods cell by cell."""
    import collections
    from agg_v2 import paired
    skip = PRIVILEGED | {"none", "dropstrict", "judex_r1", "judex_r1_eta", "privshap_dep_eta", "rolt", "cl_eta", "enn_eta"}
    # average rank over every cell and learner, among non-privileged methods: all 28 settings, the benchmarks on
    # which no configuration was ever chosen (held out), and the development benchmarks (fresh seeds, test halves)
    held = lambda r: r["data"].startswith(("ng20lt", "agnews", "tab_", "allenoise"))
    for tag, keep in (("ALL", lambda r: True), ("HO", held), ("DV", lambda r: not held(r)), ("NG", lambda r: r["data"].startswith("ng20lt"))):
        rk, settings = collections.defaultdict(list), set()
        for rows, learners, suf in ((rl, L4, "_te_ind"), (rs, L4, "_te"), (rt, L4, "_te"), (ra, ("nn1", "lin", "mlpr"), "_te")):
            rows = [r for r in rows if keep(r)]
            cells = sorted({(r["data"], r["feat"]) for r in rows})
            settings |= {c[0] for c in cells}
            keys = {r["key"] for r in rows} - skip
            for L in learners:
                cm = cell_means(rows, L + suf)
                for c in cells:
                    for k, v in ranks(cm, keys, [c]).items():
                        rk[k].append(v)
        full = max(len(v) for v in rk.values())
        avg = {k: float(np.mean(v)) for k, v in rk.items() if len(v) == full}
        order = sorted(avg, key=avg.get)
        bb = next(k for k in order if k not in OURS)
        put(f"{tag}settings", len(settings), raw=True)
        put(f"{tag}best", NAMES[order[0]], raw=True)
        put(f"{tag}bestbaseline", NAMES[bb], raw=True)
        put(f"{tag}rankbb", f"{avg[bb]:.1f}", raw=True)
        for k, nm in (("judex", "j"), ("rknn_ref", "rkref"), ("enn", "enn"), ("enn_ref", "ennref"), ("selfshap", "self"), ("selfshap_ref", "selfref")):
            put(f"{tag}rank{nm}", f"{avg[k]:.1f}", raw=True)
    # the same clean deployment sample: JUDEX-ddagger against KNN-Shapley-ddagger, cells won per learner
    wins, n = [], 0
    for L in L4:
        a, b, u = paired(rl, f"{L}_te_ind", "judexq", "privshap_dep")
        wins.append(int((a > b).sum()))
        n = len(u)
    put("LTjqwinsmin", min(wins), raw=True)
    put("LTjqcells", n, raw=True)
    # tabular: largest gain of any non-privileged cleaner per learner, tests with the 1-NN learner, wins of Self-KNN-Shapley
    cells = sorted({(r["data"], r["feat"]) for r in rt})
    for L, tag in (("nn1", "NN"), ("lin", "Lin"), ("mlp", "MLP"), ("mlpr", "Reg")):
        acc = avg_over_cells(cell_means(rt, f"{L}_te"), cells)
        put(f"TBmaxgain{tag}", max(v - acc["none"] for k, v in acc.items() if k not in PRIVILEGED | {"none"}))
    S = json.load(open("../results/v2/stats_v2.json"))["tab"]
    put("TBpnn", f"{max(S['nn1_te'][k]['p_wilcoxon_holm'] for k in ('enn', 'enn_ref', 'rknn_ref')):.2f}", raw=True)
    put("TBselflosses", S["mlp_te"]["selfshap"]["losses"], raw=True)
    # AlleNoise: detection quality and the accuracy on rare classes
    an = {r["key"]: r for r in ra}
    for k, nm in (("none", "none"), ("judex", "j"), ("enn", "enn"), ("aum", "aum"), ("selfshap", "self"), ("privshap_rv", "pv"), ("cl", "cl"), ("oracle", "o")):
        put(f"ANauroc{nm}", f"{an[k]['auroc']:.2f}", raw=True)
        put(f"ANrare{nm}", an[k]["mlpr_te_rare"])
    free = [k for k in an if k not in PRIVILEGED | {"none"}]
    put("ANprecmin", min(an[k]["precision"] for k in free))
    put("ANprecmax", max(an[k]["precision"] for k in free))
    put("ANeta", an["oracle"]["removed_frac"])
    for L, tag in (("nn1", "NN"), ("lin", "Lin"), ("mlpr", "Reg")):
        put(f"ANmaxgain{tag}", max(an[k][f"{L}_te"] - an["none"][f"{L}_te"] for k in free))
        put(f"ANlossj{tag}", an["none"][f"{L}_te"] - an["judex"][f"{L}_te"])
    loss = [an["none"][f"{L}_te"] - an["judex"][f"{L}_te"] for L in ("nn1", "lin", "mlpr")]
    put("ANlossjmin", min(loss))
    put("ANlossjmax", max(loss))
    put("ANmaxgain", max(an[k][f"{L}_te"] - an["none"][f"{L}_te"] for k in free for L in ("nn1", "lin", "mlpr")))


def main():
    rl = load(["../results/v2/main_lt.jsonl"])
    rs = load(["../results/v2/main_std.jsonl"])
    rt = load(["../results/v2/main_tab.jsonl"])
    ra = load(["../results/v2/allenoise.jsonl"])
    if rl:
        b = block(rl, "LT")
        ahead = []
        for L in L4:
            _, v = best_baseline(b, b["acc"][L])
            if v < b["acc"][L]["judex"]:
                ahead.append(b["acc"][L]["judex"] - v)
        put("LTmarginmax", max(ahead))
        put("LTruns", len({(r["data"], r["feat"], r["seed"]) for r in rl}), raw=True)
        put("LTcells", len(b["cells"]), raw=True)
        for L in L4:
            tag = {"nn1": "NN", "lin": "Lin", "mlp": "MLP", "mlpr": "Reg"}[L]
            for k, nm in (("none", "none"), ("judex", "j"), ("judexbal", "jbal"), ("oracle", "o"), ("privshap_rv", "pv")):
                put(f"LT{nm}{tag}", b["acc"][L].get(k))
            bk, bv = best_baseline(b, b["acc"][L])
            put(f"LTbb{tag}", bv)
            put(f"LTbb{tag}name", NAMES.get(bk, "--"), raw=True)
        mind = {k: mean_over_learners(b["acc"], k) for k in b["keys"]}
        mrare = {k: mean_over_learners(b["rare"], k) for k in b["keys"]}
        mbal = {k: mean_over_learners(b["bal"], k) for k in b["keys"]}
        for k, nm in (("judex", "j"), ("judexbal", "jbal"), ("judex_conf", "jconf"), ("judex_eta", "jeta"), ("judex_r1", "jrone"),
                      ("enn", "enn"), ("enn_ref", "ennref"), ("aum", "aum"), ("cl", "cl"), ("loocv", "loocv"), ("selfshap", "self"),
                      ("selfshap_ref", "selfref"), ("rknn", "rk"), ("rknn_ref", "rkref"), ("drop3", "drop"), ("dataoob", "oob"),
                      ("smallloss", "sl"), ("badhub", "bh"), ("privshap_rv", "pv"), ("privshap_rv_eta", "pveta"),
                      ("privshap_dep", "kq"), ("privshap_dep_eta", "kqeta"), ("judexq", "jq"), ("oracle", "o"), ("none", "none")):
            put(f"LTind{nm}", mind.get(k))
            put(f"LTrare{nm}", mrare.get(k))
            put(f"LTbal{nm}", mbal.get(k))
            put(f"LTte{nm}", b["te"].get(k))
            put(f"LThe{nm}", b["he"].get(k))
            put(f"LTrem{nm}", b["rem"].get(k))
            put(f"LTprec{nm}", b["prec"].get(k))
            put(f"LTrec{nm}", b["rec"].get(k))
            if k in b["rank"]:
                put(f"LTrank{nm}", f"{b['rank'][k]:.1f}", raw=True)
        bk, bv = best_baseline(b, mrare)
        put("LTrarebb", bv)
        put("LTrarebbname", NAMES.get(bk, "--"), raw=True)
        bk, bv = best_baseline(b, mbal)
        put("LTbalbb", bv)
        put("LTbalbbname", NAMES.get(bk, "--"), raw=True)
        bk, bv = best_baseline(b, mind)
        put("LTindbb", bv)
        put("LTindbbname", NAMES.get(bk, "--"), raw=True)
        bestrank = min((v, k) for k, v in b["rank"].items())
        put("LTbestrankname", NAMES.get(bestrank[1]), raw=True)
        put("LTbestrank", f"{bestrank[0]:.1f}", raw=True)
        # largest gain of any cleaner for the robust learners
        for L, tag in (("lin", "Lin"), ("mlpr", "Reg"), ("mlp", "MLP"), ("nn1", "NN")):
            gains = [v - b["acc"][L]["none"] for k, v in b["acc"][L].items() if k not in PRIVILEGED | {"none"}]
            put(f"LTmaxgain{tag}", max(gains))
        # mean noise rate
        put("LTeta", b["rem"].get("oracle"))
        # threshold-free erosion at fixed recall (mean over runs)
        for k, nm in (("judex", "j"), ("enn", "enn"), ("aum", "aum"), ("selfshap", "self"), ("rknn_ref", "rkref"),
                      ("privshap_rv", "pv"), ("loocv", "loocv"), ("dataoob", "oob"), ("cl", "cl"), ("smallloss", "sl"), ("judexbal", "jbal"),
                      ("selfshap_ref", "selfref"), ("enn_ref", "ennref")):
            v = [r["te_at_recall"] for r in rl if r["key"] == k and "te_at_recall" in r]
            if v:
                v = np.mean(v, 0)
                put(f"TReighty{nm}", v[3])
                put(f"TRninety{nm}", v[4])
        # the same at 80% recall by noise type, and the range of the fit-based scores under asymmetric noise
        fit = ("enn", "enn_ref", "cl", "aum", "smallloss", "dataoob")
        for typ, f in (("Sym", lambda r: "sym" in r["data"] and "asym" not in r["data"]), ("Asym", lambda r: "asym" in r["data"]),
                       ("Real", lambda r: "real" in r["data"])):
            e = {k: np.mean([r["te_at_recall"][3] for r in rl if r["key"] == k and f(r)]) for k in fit + ("judex", "selfshap_ref")}
            for k, nm in (("judex", "j"), ("selfshap_ref", "selfref"), ("smallloss", "sl"), ("aum", "aum")):
                put(f"TR{typ}{nm}", e[k])
            put(f"TR{typ}fitmin", min(e[k] for k in fit))
            put(f"TR{typ}fitmax", max(e[k] for k in fit))
        # by noise type: refined vs one round
        for typ, f in (("Asym", lambda r: "asym" in r["data"]), ("Sym", lambda r: "sym" in r["data"] and "asym" not in r["data"]),
                       ("Real", lambda r: "real" in r["data"])):
            sub = [r for r in rl if f(r)]
            if not sub:
                continue
            bb = block(sub, "x")
            for k, nm in (("judex", "j"), ("judex_r1", "jrone"), ("enn", "enn"), ("aum", "aum"), ("selfshap_ref", "selfref"), ("privshap_rv", "pv")):
                put(f"LT{typ}ind{nm}", mean_over_learners(bb["acc"], k))
                put(f"LT{typ}rare{nm}", mean_over_learners(bb["rare"], k))
        # intro numbers: kNN editing erosion of rare vs head
        put("INTROenn", b["te"].get("enn"), nd=0)
        put("INTROennhead", b["he"].get("enn"), nd=0)
    for rows, tag, ind in ((rs, "ST", False), (rt, "TB", False), (ra, "AN", False)):
        if not rows:
            continue
        b = block(rows, tag, ind=False)
        put(f"{tag}runs", len({(r["data"], r["feat"], r["seed"]) for r in rows}), raw=True)
        mind = {k: mean_over_learners(b["acc"], k, b["learners"]) for k in b["keys"]}
        for k, nm in (("judex", "j"), ("judexbal", "jbal"), ("judex_conf", "jconf"), ("judex_eta", "jeta"), ("enn", "enn"), ("enn_ref", "ennref"),
                      ("aum", "aum"), ("cl", "cl"), ("loocv", "loocv"), ("selfshap", "self"), ("selfshap_ref", "selfref"), ("rknn_ref", "rkref"),
                      ("dataoob", "oob"), ("drop3", "drop"), ("privshap_rv", "pv"), ("privshap_rv_eta", "pveta"), ("oracle", "o"), ("none", "none")):
            put(f"{tag}ind{nm}", mind.get(k))
            put(f"{tag}rem{nm}", b["rem"].get(k))
            put(f"{tag}prec{nm}", b["prec"].get(k))
            put(f"{tag}rec{nm}", b["rec"].get(k))
            for L in b["learners"]:
                ltag = {"nn1": "NN", "lin": "Lin", "mlp": "MLP", "mlpr": "Reg"}[L]
                put(f"{tag}{nm}{ltag}", b["acc"][L].get(k))
            if k in b["rank"]:
                put(f"{tag}rank{nm}", f"{b['rank'][k]:.1f}", raw=True)
        bk, bv = best_baseline(b, mind)
        put(f"{tag}bb", bv)
        put(f"{tag}bbname", NAMES.get(bk, "--"), raw=True)
        bestrank = min((v, k) for k, v in b["rank"].items())
        put(f"{tag}bestrankname", NAMES.get(bestrank[1]), raw=True)
        put(f"{tag}bestrank", f"{bestrank[0]:.1f}", raw=True)
    extra(rl, rs, rt, ra)
    with open("../paper/tables/numbers_v2.tex", "w") as f:
        for k, v in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in M.items():
        print(k, v)


if __name__ == "__main__":
    main()
