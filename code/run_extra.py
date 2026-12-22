"""Experiments beyond the embedding benchmarks (v2), with the configurations selected on the development runs:

  python run_extra.py --what deep       # ResNet-18 from scratch (30 epochs), CIFAR-100-LT real and asym, seeds 10-12
  python run_extra.py --what finetune   # DINOv2 fine-tuning (5 epochs, 112 px), CIFAR-100-LT real, seeds 10-12
  python run_extra.py --what ood        # out-of-distribution junk, both image encoders, seed 10
"""
import argparse
import json
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True, choices=["deep", "finetune", "ood"])
    args = ap.parse_args()
    sel = json.load(open("../results/v2/selected.json"))
    core = ["none", "oracle", sel["enn@nat"], sel["aum@nat"], sel["selfshap@nat"], sel["judex@nat"]]
    core = list(dict.fromkeys(core))
    if args.what == "deep":
        for data in ("c100lt_real", "c100lt_asym0.3"):
            subprocess.run([sys.executable, "deep_train2.py", "--data", data, "--seeds", "10", "11", "12",
                            "--epochs", "30", "--methods", *core], check=True)
    elif args.what == "finetune":
        subprocess.run([sys.executable, "finetune.py", "--data", "c100lt_real", "--seeds", "10", "11", "12",
                        "--epochs", "5", "--res", "112", "--methods", *core], check=True)
    else:
        ood = ["none", sel["enn@nat"], "cl", sel["aum@nat"], sel["rknn_ref@nat"], sel["loocv@nat"], sel["selfshap@nat"],
               sel["privshap_rv@nat"], sel["judex@nat"]]
        for feat in ("dinov2", "clip"):
            subprocess.run([sys.executable, "ood.py", "--feat", feat, "--seed", "10", "--methods",
                            *list(dict.fromkeys(ood))], check=True)


if __name__ == "__main__":
    main()
