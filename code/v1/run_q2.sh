#!/bin/bash
while tasklist //FI "PID eq 27640" 2>/dev/null | grep -q 27640; do sleep 30; done
python deep_train.py --data c10n_worst --methods none pjx enn oracle --seeds 0 --epochs 40 --out ../results/deep.jsonl >> ../results/deep.log 2>&1
V="pjx_cfg:rounds=1 pjx_cfg:rounds=2 pjx_cfg:rounds=3 pjx_cfg:rounds=4 pjx_cfg:kset=1 pjx_cfg:kset=2 pjx_cfg:kset=5 pjx_cfg:kset=6 pjx_cfg:lo=0.5,hi=0.5 pjx_cfg:lo=0.9,hi=0.9 pjx_cfg:lo=0.0,hi=1.0 pjx_cfg:lo=0.1,hi=0.5 pjx_cfg:M=8 pjx_cfg:M=16 pjx_cfg:M=64"
for data in c100lt_real c100lt_asym0.3 c10n_worst; do
  python bench.py --data $data --feat dinov2 --seeds 0 1 --methods $V --out ../results/ablation.jsonl
done
