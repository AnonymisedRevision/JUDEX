#!/bin/bash
# v2 theory checks (Table 2 and Section S4), seed 10, test halves.
set -e
for spec in "c100lt_sym0.2 dinov2" "c100lt_sym0.2 clip" "c100lt_sym0.4 dinov2" "c100lt_asym0.3 dinov2" "c100lt_asym0.3 clip" \
            "c100lt_real dinov2" "c100lt_real clip" "ng20lt_sym0.2 mpnet" "ng20lt_asym0.3 mpnet" "c10sym0.4 dinov2" \
            "c10asym0.4 dinov2" "c10n_worst dinov2"; do
  set -- $spec
  python theory_checks2.py --data $1 --feat $2 --seed 10
done
