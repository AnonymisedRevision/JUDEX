#!/bin/bash
V="pjx_cfg:rounds=1 pjx_cfg:rounds=2 pjx_cfg:rounds=3 pjx_cfg:rounds=4 pjx_cfg:kset=1 pjx_cfg:kset=2 pjx_cfg:kset=5 pjx_cfg:kset=6 pjx_cfg:lo=0.5,hi=0.5 pjx_cfg:lo=0.9,hi=0.9 pjx_cfg:lo=0.0,hi=1.0 pjx_cfg:lo=0.1,hi=0.5 pjx_cfg:M=8 pjx_cfg:M=16 pjx_cfg:M=64"
python bench.py --data c100lt_real --feat dinov2 --seeds 0 1 --methods $V --out ../results/ablation.jsonl
python bench.py --data c100lt_asym0.3 --feat dinov2 --seeds 0 1 --methods $V --out ../results/ablation.jsonl
python bench.py --data c10n_worst --feat dinov2 --seeds 0 --methods $V --out ../results/ablation.jsonl
