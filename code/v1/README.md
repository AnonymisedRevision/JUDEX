# Exploratory stage and earlier evaluation

These scripts, and the logs in `../../results/v1/`, belong to the stage that preceded the evaluation protocol of the
paper. They are kept for transparency. No number in the paper comes from them.

* `exploration/` compares fit-based and externality-based scores, jury variants, neighbourhood sizes and coalition laws
  by **test** accuracy on CIFAR-100-LT, CIFAR-10N and CIFAR-100N, with seeds 0 and 1 (DINOv2 embeddings, and CLIP in
  `sweep2.py`). These runs shaped the default settings of JUDEX.
* The other scripts ran the resulting defaults on all benchmarks except AlleNoise, with seeds 0 to 2, and drew the
  tables and figures of that stage.

The protocol of the paper (`../data2.py`, `../run_tune.sh`, `../select_dev.py`, `../run_main.py`) repeats the choice of
every configuration on validation halves only and reports fresh seeds on separate test halves.

Run the scripts from the `code/` folder, for example `PYTHONPATH=. python v1/exploration/sweep2.py`. The table and
figure scripts expect the logs directly in `results/`, as they were at that stage.
