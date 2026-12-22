"""Main evaluation of the revised paper (v2), with the configurations selected on the development runs
(../results/v2/selected.json, written by select_dev.py). Seeds 10-14 were never used during development.

  python run_main.py --stream lt    # long-tailed benchmarks, 2 encoders, seeds 10-12  -> results/v2/main_lt.jsonl
  python run_main.py --stream lt2   # the same with seeds 13 and 14                     -> results/v2/main_lt.jsonl
  python run_main.py --stream std   # standard benchmarks, 2 seeds                     -> results/v2/main_std.jsonl
  python run_main.py --stream tab   # tabular benchmarks, 3 seeds                      -> results/v2/main_tab.jsonl
  python run_main.py --print        # only print the method list
"""
import argparse
import json
import subprocess
import sys

NAT = ["enn", "enn_ref", "rknn", "rknn_ref", "drop3", "dropstrict", "aum", "loocv", "selfshap", "selfshap_ref",
       "privshap_rv", "privshap_dep", "judex", "judex_r1", "judexbal", "judexq"]
RANKING = ["smallloss", "dataoob", "badhub"]          # pure ranking methods: natural rule = top-eta
ETA = ["judex", "privshap_rv", "privshap_dep", "enn"]  # equal-budget variants


def method_lists():
    sel = json.load(open("../results/v2/selected.json"))
    methods = ["none", "oracle", "cl", "rolt"]
    eta = ["cl"]
    for f in NAT:
        methods.append(sel[f + "@nat"])
    for f in RANKING:
        methods.append(sel[f + "@nat"])
    for f in ETA:
        spec = sel.get(f + "@eta", sel[f + "@nat"])
        if spec not in methods:
            methods.append(spec)
        eta.append(spec)
    j = sel["judex@nat"]
    methods.append(j + (",lam=2" if ":" in j else ":lam=2"))   # JUDEX-conf
    return methods, sorted(set(eta))


LT_CELLS = ([(d, f) for f in ("dinov2", "clip") for d in ("c100lt_sym0.2", "c100lt_sym0.4", "c100lt_asym0.3", "c100lt_real")]
            + [(d, f) for f in ("mpnet", "minilm") for d in ("ng20lt_sym0.2", "ng20lt_sym0.4", "ng20lt_asym0.3")])
STREAMS = {
    "lt": (LT_CELLS, [10, 11, 12], "main_lt.jsonl"),        # first pass: three seeds for every cell
    "lt2": (LT_CELLS, [13, 14], "main_lt.jsonl"),           # second pass: two more seeds
    "std": ([(d, "dinov2") for d in ("c10n_worst", "c10n_rand1", "c10n_aggre", "c100n", "c10asym0.4")]
            + [(d, "mpnet") for d in ("agnews_sym0.2", "agnews_sym0.4", "agnews_asym0.3")], [10, 11], "main_std.jsonl"),
    "tab": ([(f"tab_{t}_{nz}", "na") for t in ("letter", "pendigits", "satimage", "magic", "phoneme", "electricity")
             for nz in ("sym0.2", "sym0.4")], [10, 11, 12], "main_tab.jsonl"),
}


ALLENOISE_NAT = ["enn", "enn_ref", "rknn", "rknn_ref", "aum", "loocv", "selfshap", "selfshap_ref", "privshap_rv"]


def allenoise_lists():
    """AlleNoise (n = 401,848, 5,692 classes): JUDEX is computed from one global neighbour graph (judexg, the
    same estimator up to ties); DROP, RoLT and the deployment-sample methods are omitted (the deployment
    distribution equals the training distribution here)."""
    sel = json.load(open("../results/v2/selected.json"))
    methods = ["none", "oracle", "cl"] + [sel[f + "@nat"] for f in ALLENOISE_NAT] + [sel[f + "@nat"] for f in RANKING]
    methods += ["judexg", "judexg:rounds=1"]
    eta = ["judexg", sel.get("privshap_rv@eta", sel["privshap_rv@nat"])]
    if eta[1] not in methods:
        methods.append(eta[1])
    return list(dict.fromkeys(methods)), eta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", choices=list(STREAMS) + ["allenoise"])
    ap.add_argument("--print", action="store_true")
    args = ap.parse_args()
    methods, eta = method_lists()
    print("methods:", " ".join(methods))
    print("eta:", " ".join(eta))
    if args.print or not args.stream:
        return
    if args.stream == "allenoise":
        m2, e2 = allenoise_lists()
        for seed in (10,):
            cmd = [sys.executable, "bench2.py", "--data", "allenoise", "--feat", "mpnet", "--seeds", str(seed),
                   "--learners", "nn1", "lin", "mlpr", "--methods", *m2, "--eta", *e2, "--out", "../results/v2/allenoise.jsonl"]
            subprocess.run(cmd, check=True)
        return
    cells, seeds, out = STREAMS[args.stream]
    for data, feat in cells:
        cmd = [sys.executable, "bench2.py", "--data", data, "--feat", feat, "--seeds", *map(str, seeds),
               "--methods", *methods, "--eta", *eta, "--out", "../results/v2/" + out]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
