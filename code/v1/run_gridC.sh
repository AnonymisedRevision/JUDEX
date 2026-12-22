#!/bin/bash
M="none oracle enn cl rolt smallloss aum dataoob knnshap_val loocv_bz knnshap_self pjx pjx_test"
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
