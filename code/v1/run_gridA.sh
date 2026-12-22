#!/bin/bash
M="none oracle enn cl rolt smallloss aum dataoob knnshap_val loocv_bz knnshap_self pjx pjx_test"
for feat in dinov2 clip; do
 for data in c100lt_sym0.2 c100lt_sym0.4 c100lt_asym0.3 c100lt_real; do
  python bench.py --data $data --feat $feat --seeds 0 1 2 --methods $M --rate_eval enn pjx cl --out ../results/gridA.jsonl
 done
done
