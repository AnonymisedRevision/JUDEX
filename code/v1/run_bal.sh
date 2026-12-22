#!/bin/bash
for data in c100lt_sym0.2 c100lt_sym0.4 c100lt_asym0.3 c100lt_real; do
  python bench.py --data $data --feat dinov2 --seeds 0 1 2 --methods pjx_bal --out ../results/gridBAL.jsonl
done
