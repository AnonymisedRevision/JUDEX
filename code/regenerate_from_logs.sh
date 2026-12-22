#!/bin/bash
# Regenerates every table, every number quoted in the text and the result figures of the paper from the logs in
# ../results/v2 (no GPU needed). Run from the code/ folder.
set -e
python select_dev.py              # configurations chosen on the development runs (and the tuning table data)
python make_tables_v2.py          # Tables 3 and 4 and the per-setting tables of the supplement
python make_numbers_v2.py         # numbers quoted in the results text
python make_theory_tab.py         # Table 2 and the theory tables of the supplement
python make_exact_tab.py          # exact probabilities of Theorem 3 (from theory_exact.json)
python make_small_tabs.py         # 2-D example over seeds, iterated cleaning, 20NG-LT over seeds
python stats_v2.py                # cell-level statistical tests
python make_extra_tabs.py         # end-to-end and fine-tuning, out-of-distribution junk, statistics, runtime, scalability
python make_scale_nums.py         # scalability numbers of Section 5
python make_figs_v2.py            # Figs. 2 and 3 and the per-setting curves
