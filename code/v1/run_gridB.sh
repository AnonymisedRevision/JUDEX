#!/bin/bash
# 1) end-to-end deep runs (latency-sensitive, run first)
python deep_train.py --data c100lt_real --methods none pjx enn oracle cl loocv_bz aum knnshap_self --seeds 0 --epochs 60 --out ../results/deep.jsonl > ../results/deep.log 2>&1
python deep_train.py --data c10n_worst --methods none pjx enn oracle --seeds 0 --epochs 40 --out ../results/deep.jsonl >> ../results/deep.log 2>&1
# 2) standard benchmarks
M="none oracle enn cl rolt smallloss aum dataoob knnshap_val loocv_bz knnshap_self pjx pjx_test"
for data in c10n_worst c10n_rand1 c10n_aggre c100n c10asym0.4; do
  python bench.py --data $data --feat dinov2 --seeds 0 1 --methods $M --rate_eval pjx --out ../results/gridB.jsonl
done
for data in c10n_worst c10n_rand1 c10n_aggre c100n c10asym0.4; do
  python bench.py --data $data --feat clip --seeds 0 --methods $M --rate_eval pjx --out ../results/gridB.jsonl
done
# 3) ablations and balanced jury
V="pjx_cfg:rounds=1 pjx_cfg:rounds=2 pjx_cfg:rounds=3 pjx_cfg:rounds=4 pjx_cfg:kset=1 pjx_cfg:kset=2 pjx_cfg:kset=5 pjx_cfg:kset=6 pjx_cfg:lo=0.5,hi=0.5 pjx_cfg:lo=0.9,hi=0.9 pjx_cfg:lo=0.0,hi=1.0 pjx_cfg:lo=0.1,hi=0.5 pjx_cfg:M=8 pjx_cfg:M=16 pjx_cfg:M=64"
for data in c100lt_real c100lt_asym0.3 c10n_worst; do
  python bench.py --data $data --feat dinov2 --seeds 0 1 --methods $V --out ../results/ablation.jsonl
done
bash run_bal.sh
