#!/bin/bash
# v2 development phase: tuning of every method on the development benchmarks (DINOv2), with the seeds used
# during the v1 exploration (0, 1), measured only on the validation half of the test sets (--no_test),
# with the 1-NN, linear-probe and regularized-MLP learners.
# Output: ../results/v2/tune.jsonl ; selection: python select_dev.py
set -e
M="none oracle
enn:k=3 enn:k=10 enn:k=30 enn:kset=0 enn:k=3,rounds=3 enn:k=10,rounds=3 enn:k=30,rounds=3 enn:kset=0,rounds=3
rknn:k=3 rknn:k=10 rknn:k=30 rknn:kset=0 rknn:k=3,rounds=3 rknn:k=10,rounds=3 rknn:k=30,rounds=3 rknn:kset=0,rounds=3
badhub:k=3 badhub:k=10 badhub:k=30
drop:k=3 drop:k=10 drop:k=3,strict=1 drop:k=10,strict=1
dataoob:k=3 dataoob:k=10 dataoob:k=30
loocv:k=3 loocv:k=10 loocv:k=30
selfshap:k=3 selfshap:k=10 selfshap:k=30 selfshap:k=3,rounds=3 selfshap:k=10,rounds=3 selfshap:k=30,rounds=3
aum:epochs=10 aum:epochs=30 smallloss:epochs=5 smallloss:epochs=10 smallloss:epochs=30 cl rolt
privshap:k=3,pool=0 privshap:k=10,pool=0 privshap:k=30,pool=0 privshap:k=3,pool=1 privshap:k=10,pool=1 privshap:k=30,pool=1
judex judex:kset=1 judex:kset=5 judex:rounds=1 judex:kset=1,rounds=1 judex:kset=5,rounds=1
judex:lo=0.0,hi=1.0 judex:kset=1,lo=0.0,hi=1.0 judex:kset=5,lo=0.0,hi=1.0 judex:rounds=1,lo=0.0,hi=1.0 judex:kset=1,rounds=1,lo=0.0,hi=1.0 judex:kset=5,rounds=1,lo=0.0,hi=1.0
judexbal:per=20 judexbal:per=50 judexbal:per=200
judexq:tw=0.2 judexq:tw=1 judexq:tw=1,reweight=0"
E="privshap:k=3,pool=0 privshap:k=10,pool=0 privshap:k=30,pool=0 privshap:k=3,pool=1 privshap:k=10,pool=1 privshap:k=30,pool=1 judex rknn:k=10,rounds=3"
STREAM=${1:-lt}
if [ "$STREAM" = "lt" ]; then
  for data in c100lt_sym0.2 c100lt_sym0.4 c100lt_asym0.3 c100lt_real; do
    python bench2.py --data $data --feat dinov2 --seeds 0 1 --no_test --learners nn1 lin mlpr --methods $M --eta $E --out ../results/v2/tune.jsonl
  done
else
  for data in c10n_worst c100n; do
    python bench2.py --data $data --feat dinov2 --seeds 0 1 --no_test --learners nn1 lin mlpr --methods $M --eta $E --out ../results/v2/tune_std.jsonl
  done
fi
