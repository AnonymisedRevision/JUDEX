#!/bin/bash
python deep_train.py --data c100lt_real --methods none oracle enn cl aum loocv_bz knnshap_self pjx --seeds 0 --epochs 60 --out ../results/deep.jsonl
python deep_train.py --data c10n_worst --methods none enn pjx oracle --seeds 0 --epochs 40 --out ../results/deep.jsonl
