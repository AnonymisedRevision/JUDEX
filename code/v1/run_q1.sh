#!/bin/bash
M="none oracle enn cl rolt smallloss aum dataoob knnshap_val loocv_bz knnshap_self pjx pjx_test"
for data in c10n_worst c10n_rand1 c10n_aggre c100n c10asym0.4; do
  python bench.py --data $data --feat dinov2 --seeds 0 1 --methods $M --rate_eval pjx --out ../results/gridB.jsonl
done
for data in c10n_worst c10n_rand1 c10n_aggre c100n c10asym0.4; do
  python bench.py --data $data --feat clip --seeds 0 --methods $M --rate_eval pjx --out ../results/gridB.jsonl
done
