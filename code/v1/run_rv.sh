#!/bin/bash
for feat in dinov2 clip; do for data in c100lt_sym0.2 c100lt_sym0.4 c100lt_asym0.3 c100lt_real; do
  python bench.py --data $data --feat $feat --seeds 0 1 2 --methods knnshap_rv --out ../results/gridRV.jsonl; done; done
for feat in mpnet minilm; do for data in ng20lt_sym0.2 ng20lt_sym0.4 ng20lt_asym0.3; do
  python bench.py --data $data --feat $feat --seeds 0 1 2 --methods knnshap_rv --out ../results/gridRV.jsonl; done; done
