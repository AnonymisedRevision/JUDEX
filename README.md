# JUDEX: jury-based data externalities

Code, logs and scripts for the paper

> **Fit Is Not Value: Peer-Judged Data Externalities for Validation-Free Data Cleaning**
> (under review at IEEE Transactions on Knowledge and Data Engineering)

Most data cleaners score a training example by how well the rest of the data fit it. JUDEX instead values every
example by its **externality**: the change it causes in the held-out predictions of the *other* examples, which act
as a jury. An example is removed if and only if its estimated externality is negative, so JUDEX needs neither a
clean validation set nor the noise rate.

The repository contains everything needed to reproduce every number, table and figure of the paper, either from
the logs in `results/v2/` (a few minutes, no GPU) or from scratch (about two days on one laptop GPU).

## Minimal use

```python
from pje import pje_jury, harm_flags   # run from the code/ folder

# F: (n, d) L2-normalised embeddings (torch tensor), y: (n,) integer labels, possibly noisy
hist = pje_jury(F, y, ks=(3, 10, 30), p=(0.2, 0.8), M=32, rounds=3, seed=0)
ext = hist[-1]["mean"]            # peer-judged externality of every example
remove = harm_flags(hist[-1])     # boolean mask: externality < 0
```

For hundreds of thousands of examples, compute one global neighbour list and run the same estimator on it:

```python
from methods2 import global_lists, judex_graph
G = global_lists(F, 256)                      # or the neighbour graph of any approximate index (e.g. NN-descent)
ext = judex_graph(G, y, seed=0)[-1]["mean"]
```

## Evaluation protocol (v2)

* Every test set is split once into a **validation half** and a **test half** (`data2.split_half`, fixed seed).
* **Development**: the configurations of *all* methods, JUDEX included, were chosen on the development benchmarks
  (CIFAR-100-LT with four noise types, CIFAR-10N-worst, CIFAR-100N; DINOv2; seeds 0 and 1) by validation-half
  accuracy only (`run_tune.sh`, `select_dev.py`, logs `results/v2/tune*.jsonl`, choices `results/v2/selected.json`).
* **Evaluation**: fresh seeds (10-12) and the test halves, which played no part in the selection (`run_main.py`,
  `run_extra.py`). No configuration was ever chosen on 20NG-LT, AG News, the tabular datasets or AlleNoise.
* **Before this protocol**, an exploratory stage compared variants of JUDEX by test accuracy on CIFAR-100-LT,
  CIFAR-10N and CIFAR-100N (seeds 0 and 1) and ran the resulting defaults on all benchmarks except AlleNoise
  (seeds 0 to 2). Its scripts and logs are in `code/v1/` and `results/v1/`; the paper reports none of its numbers.

## Repository layout

| Path | Content |
|---|---|
| `code/pje.py` | The JUDEX estimator: multi-resolution nearest-neighbour externalities over random coalitions, refined jury, sign rule. |
| `code/methods2.py` | JUDEX variants (confidence rule, one round, cluster-balanced jury, jury with a clean deployment sample, global-graph version) and all baselines: kNN editing (plain and refined), confident learning, AUM, small-loss, Data-OOB, RoLT prototypes, DROP3 and a strict DROP rule, the reverse-kNN rule (plain and refined), bad hubness, LOOCV-Banzhaf, Self-KNN-Shapley (plain and refined), KNN-Shapley with clean labels from the training or the deployment distribution. |
| `code/data2.py` | Benchmarks of the paper: CIFAR-100-LT, 20NG-LT, CIFAR-10N/100N, CIFAR-10 with the standard class flips, AG News, six OpenML datasets, AlleNoise; validation/test halves; privileged clean pools. |
| `code/bench2.py`, `code/batched_mlp.py` | Runner: every cleaning method followed by four learners (1-NN, linear probe, interpolating MLP, regularized MLP); the MLPs of all cleaned sets of a run are trained together. |
| `code/run_tune.sh`, `code/select_dev.py` | Development runs and the selection of every method's configuration. |
| `code/run_main.py`, `code/run_extra.py` | The evaluation of the paper (long-tailed, standard, tabular, AlleNoise; end-to-end ResNet-18, fine-tuning, out-of-distribution junk). |
| `code/theory_checks2.py`, `code/theory_exact.py` | Checks of the theory (Table 3) and exact probabilities of Theorem 3. |
| `code/deep_train2.py`, `code/finetune.py` | ResNet-18 from scratch and DINOv2 fine-tuning on the raw images of a cleaned training set. |
| `code/probe_convergence.py`, `code/allenoise_lin.py` | Convergence check of the mini-batch linear probe that AlleNoise needs (400k examples, 5,692 classes), and the rerun of the linear probe and of confident learning with the converged version. `results/v2/allenoise_superseded.jsonl` keeps the first run, whose probe underfitted. |
| `code/timing.py` | Stand-alone wall-clock times of all cleaners. |
| `code/scale.py`, `code/iterated.py`, `code/ood.py`, `code/toy_seeds.py`, `code/qual_fig2.py` | Scalability on AlleNoise, iterated cleaning, out-of-distribution junk, the 2-D example over seeds, qualitative analysis. |
| `code/make_*.py`, `code/stats_v2.py` | All tables, all numbers quoted in the text and all statistical tests, computed from the logs. |
| `code/prep_*.py`, `code/extract_*.py` | Data download and frozen embeddings. |
| `code/v1/`, `results/v1/` | Scripts and logs of the exploratory stage (kept for transparency, superseded by v2). |
| `results/v2/` | The logs behind every result of the paper (JSON lines, one record per run). |
| `paper/` | LaTeX source of the paper and its supplementary material; `paper/tables/` is written by the table scripts. |

## Environment

Python 3.13, PyTorch 2.7.1 with CUDA 11.8, and the packages in `requirements.txt`:

```bash
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

All experiments ran on one laptop GPU (NVIDIA RTX 3070, 8 GB). Data and embeddings are stored under `~/datasets`.

## Reproducing the paper from the logs (no GPU)

```bash
cd code
bash regenerate_from_logs.sh
cd ../paper
pdflatex main && pdflatex supplement && bibtex main && bibtex supplement
pdflatex main && pdflatex supplement && pdflatex main && pdflatex supplement
```

`regenerate_from_logs.sh` rewrites every table in `paper/tables/`, the `numbers*.tex` files that hold the numbers
quoted in the results text, and the figures, from the logs in `results/v2/`. A few numbers in Section 6.2, in the
theory section and in captions are typed; they repeat values of the regenerated tables.

## Reproducing everything from scratch

1. **Data and embeddings** (from `code/`): `python prep_cifar.py`, `python prep_cifarn.py`,
   `python extract_features.py --dataset {cifar10,cifar100} --model {dinov2,clip}`,
   `python extract_text_features.py --dataset {20ng,agnews} --model {mpnet,minilm}`, `python prep_tabular.py`,
   `python -E -P prep_allenoise.py --model mpnet` (AlleNoise is downloaded from its GitHub repository; its licence,
   CC BY-NC-ND 4.0, does not allow redistribution, so neither the data nor the embeddings are included here).
2. **Development and selection**: `bash run_tune.sh lt`, `bash run_tune.sh std`, then `python select_dev.py`.
3. **Evaluation**: `python run_main.py --stream lt`, `--stream std`, `--stream tab`, `--stream allenoise`;
   `python run_extra.py --what deep`, `--what finetune`, `--what ood`; `bash run_theory2.sh`;
   `python theory_exact.py`; `python scale.py`; `python timing.py`; `python iterated.py` (two settings); `python toy_seeds.py`.
4. **Tables and figures**: `bash regenerate_from_logs.sh`.

The runs are seeded (benchmark construction, noise, coalitions, model initialization). GPU kernels are not
bit-for-bit deterministic, so retrained networks can differ from the logs by a few tenths of a point in individual
runs; averages and conclusions are unaffected.

## License

MIT (see `LICENSE`). The datasets keep their own licenses.
