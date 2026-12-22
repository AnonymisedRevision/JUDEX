#!/bin/bash
while tasklist //FI "PID eq 27456" 2>/dev/null | grep -q 27456; do sleep 30; done
M="none oracle enn cl rolt smallloss aum dataoob knnshap_val loocv_bz knnshap_self pjx pjx_test"
for data in c100n c10asym0.4 c10n_aggre; do
  python bench.py --data $data --feat dinov2 --seeds 0 1 --methods $M --rate_eval pjx --out ../results/gridB.jsonl
done
