"""Aggregation of the v2 logs: maps every (spec, variant) record to a method key through selected.json, and
computes per-cell means (cell = benchmark x encoder, averaged over seeds) and averages over cells."""
import collections
import json
import numpy as np

SEL = json.load(open("../results/v2/selected.json"))

# display order and names
ORDER = [
    ("none", "No cleaning"),
    None,
    ("enn", r"$k$NN editing (ENN)"), ("enn_ref", r"ENN, refined voters"), ("cl", "Confident learning"),
    ("aum", "AUM"), ("rolt", "RoLT prototypes"), ("smallloss", r"Small-loss$^{\eta}$"), ("dataoob", r"Data-OOB$^{\eta}$"),
    None,
    ("drop3", "DROP3"), ("dropstrict", "DROP, strict rule"), ("rknn", r"Reverse-$k$NN rule"),
    ("rknn_ref", r"Reverse-$k$NN, refined"), ("badhub", r"Bad hubness$^{\eta}$"),
    None,
    ("loocv", "LOOCV-Banzhaf"), ("selfshap", "Self-KNN-Shapley"), ("selfshap_ref", "Self-KNN-Shapley, refined"),
    None,
    ("judex", r"\JUDEX{} (ours)"), ("judex_conf", r"\JUDEX-conf (ours)"), ("judex_eta", r"\JUDEX$^{\eta}$ (ours)"),
    ("judex_r1", r"\JUDEX, $R=1$ (ours)"), ("judexbal", r"\JUDEX-bal (ours)"),
    None,
    ("privshap_rv", r"KNN-Shapley$^{\dagger}$"), ("privshap_rv_eta", r"KNN-Shapley$^{\dagger\eta}$"),
    ("privshap_dep", r"KNN-Shapley$^{\ddagger}$"), ("privshap_dep_eta", r"KNN-Shapley$^{\ddagger\eta}$"),
    ("judexq", r"\JUDEX$^{\ddagger}$ (ours)"),
    None,
    ("oracle", "Oracle"),
]
NAMES = {k: v for k, v in (o for o in ORDER if o)}
PRIVILEGED = {"privshap_rv", "privshap_rv_eta", "privshap_dep", "privshap_dep_eta", "judexq", "oracle"}
ETA_KEYS = {"smallloss", "dataoob", "badhub", "judex_eta", "privshap_rv_eta", "privshap_dep_eta", "enn_eta", "cl_eta"}


def key_of(spec, variant):
    """Method key of a log record."""
    if spec in ("none", "oracle", "rolt"):
        return spec
    if spec == "cl":
        return "cl" if variant == "nat" else "cl_eta"
    if spec.startswith("judexg"):   # AlleNoise: the same estimator, computed from one global neighbour graph
        base = "judex_r1" if "rounds=1" in spec else "judex"
        return base if variant == "nat" else base + "_eta"
    j = SEL["judex@nat"]
    if spec == j + (",lam=2" if ":" in j else ":lam=2"):
        return "judex_conf"
    for k, s in SEL.items():
        fam, var = k.split("@")
        if s == spec and var == variant:
            if fam in ("smallloss", "dataoob", "badhub"):
                return fam
            return fam if var == "nat" else fam + "_eta"
    return None


def load(paths):
    rows = []
    for p in paths:
        try:
            rows += [json.loads(l) for l in open(p)]
        except FileNotFoundError:
            pass
    for r in rows:
        r["key"] = key_of(r["method"], r["variant"])
    return [r for r in rows if r["key"] is not None]


def cell_means(rows, metric):
    """{key: {(data, feat): mean over seeds}} for a metric name (missing values skipped)."""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if metric in r and r[metric] is not None and r[metric] == r[metric]:
            acc[r["key"]][(r["data"], r["feat"])].append(r[metric])
    return {k: {c: float(np.mean(v)) for c, v in d.items()} for k, d in acc.items()}


def avg_over_cells(cm, cells=None):
    out = {}
    for k, d in cm.items():
        cs = cells if cells is not None else list(d)
        vals = [d[c] for c in cs if c in d]
        if cells is not None and len(vals) < len(cells):
            continue
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def ranks(cm, keys, cells):
    """Average rank (1 = best) over cells among the given keys (higher metric is better)."""
    rk = collections.defaultdict(list)
    for c in cells:
        vals = [(cm[k][c], k) for k in keys if k in cm and c in cm[k]]
        vals.sort(key=lambda x: -x[0])
        for i, (v, k) in enumerate(vals):
            # average rank for ties
            tie = [j for j, (w, _) in enumerate(vals) if abs(w - v) < 1e-12]
            rk[k].append(np.mean(tie) + 1)
    return {k: float(np.mean(v)) for k, v in rk.items()}


def paired(rows, metric, a, b, level="cell"):
    """Paired values of methods a and b, either per run (data, feat, seed) or per cell (mean over seeds)."""
    va, vb = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        if metric not in r:
            continue
        unit = (r["data"], r["feat"]) if level == "cell" else (r["data"], r["feat"], r["seed"])
        if r["key"] == a:
            va[unit].append(r[metric])
        elif r["key"] == b:
            vb[unit].append(r[metric])
    units = sorted(set(va) & set(vb))
    return np.array([np.mean(va[u]) for u in units]), np.array([np.mean(vb[u]) for u in units]), units
