#!/bin/bash
# Full reproduction of every experiment reported in the paper, in the exact configurations of the logs in
# ../results. Run from the code/ folder after the data preparation steps of the README.
# Approximate times on one laptop RTX 3070 (8 GB) are given per block.
set -e
M="none oracle enn cl rolt smallloss aum dataoob knnshap_val loocv_bz knnshap_self pjx pjx_test"

# 1) Long-tailed image benchmarks, both encoders, three seeds  (gridA.jsonl, about 3 h)
for feat in dinov2 clip; do
  for data in c100lt_sym0.2 c100lt_sym0.4 c100lt_asym0.3 c100lt_real; do
    python bench.py --data $data --feat $feat --seeds 0 1 2 --methods $M --rate_eval enn pjx cl --out ../results/gridA.jsonl
  done
done

# 2) Long-tailed text, AG News and tabular benchmarks  (gridC.jsonl, about 2 h)
for feat in mpnet minilm; do
  for data in ng20lt_sym0.2 ng20lt_sym0.4 ng20lt_asym0.3; do
    python bench.py --data $data --feat $feat --seeds 0 1 2 --methods $M --rate_eval enn pjx cl --out ../results/gridC.jsonl
  done
done
for data in agnews_sym0.2 agnews_sym0.4 agnews_asym0.3; do
  python bench.py --data $data --feat mpnet --seeds 0 1 --methods $M --rate_eval enn pjx cl --out ../results/gridC.jsonl
done
for t in letter pendigits satimage magic phoneme electricity; do
  for nz in sym0.2 sym0.4; do
    python bench.py --data tab_${t}_${nz} --feat na --seeds 0 1 2 --methods $M --rate_eval enn pjx cl --out ../results/gridC.jsonl
  done
done

# 3) Standard image benchmarks, DINOv2, two seeds  (gridB.jsonl, about 3 h)
for data in c10n_worst c10n_rand1 c10n_aggre c100n c10asym0.4; do
  python bench.py --data $data --feat dinov2 --seeds 0 1 --methods $M --rate_eval pjx --out ../results/gridB.jsonl
done

# 4) Privileged KNN-Shapley with clean labels from the training distribution on the long-tailed benchmarks (gridRV.jsonl)
for feat in dinov2 clip; do for data in c100lt_sym0.2 c100lt_sym0.4 c100lt_asym0.3 c100lt_real; do
  python bench.py --data $data --feat $feat --seeds 0 1 2 --methods knnshap_rv --out ../results/gridRV.jsonl; done; done
for feat in mpnet minilm; do for data in ng20lt_sym0.2 ng20lt_sym0.4 ng20lt_asym0.3; do
  python bench.py --data $data --feat $feat --seeds 0 1 2 --methods knnshap_rv --out ../results/gridRV.jsonl; done; done

# 5) Ablations: two seeds on CIFAR-100-LT, one seed on CIFAR-10N-worst  (ablation.jsonl, about 2 h)
V="pjx_cfg:rounds=1 pjx_cfg:rounds=2 pjx_cfg:rounds=3 pjx_cfg:rounds=4 pjx_cfg:kset=1 pjx_cfg:kset=2 pjx_cfg:kset=5 pjx_cfg:kset=6 pjx_cfg:lo=0.5,hi=0.5 pjx_cfg:lo=0.9,hi=0.9 pjx_cfg:lo=0.0,hi=1.0 pjx_cfg:lo=0.1,hi=0.5 pjx_cfg:M=8 pjx_cfg:M=16 pjx_cfg:M=64"
python bench.py --data c100lt_real --feat dinov2 --seeds 0 1 --methods $V --out ../results/ablation.jsonl
python bench.py --data c100lt_asym0.3 --feat dinov2 --seeds 0 1 --methods $V --out ../results/ablation.jsonl
python bench.py --data c10n_worst --feat dinov2 --seeds 0 --methods $V --out ../results/ablation.jsonl

# 6) End-to-end ResNet-18 on the raw images of the cleaned CIFAR-100-LT (real noise)  (deep.jsonl, about 1.5 h)
python deep_train.py --data c100lt_real --methods none oracle enn cl aum loocv_bz knnshap_self pjx --seeds 0 --epochs 60 --out ../results/deep.jsonl

# 7) Checks of the theory, jury purity, curves and figures  (about 30 min)
for spec in "c100lt_sym0.2 dinov2" "c100lt_sym0.2 clip" "c100lt_sym0.4 dinov2" "c10sym0.4 dinov2" \
            "ng20lt_sym0.2 mpnet" "c100lt_real dinov2" "c10n_worst dinov2"; do
  set -- $spec
  python theory_checks.py --data $1 --feat $2 --seed 0
done
python theory_fdr.py --data c100lt_sym0.2 --feat dinov2 --seed 0
python theory_fdr.py --data c100lt_sym0.4 --feat dinov2 --seed 0
python jury_purity.py
python curves.py
python toy2d.py
python make_figs.py
python qual_fig.py

# 8) Tables, numbers quoted in the text, and statistical tests
bash regenerate_from_logs.sh
