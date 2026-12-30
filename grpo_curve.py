#!/usr/bin/env python3
"""
Did GRPO learn anything? Prints the reward and completion length averaged over windows of steps.

    python grpo_curve.py grpo_output            # reads the newest checkpoint's trainer_state.json
    python grpo_curve.py grpo_output --window 25

Look at: reward / rewards/correctness_reward/mean (should rise), completion length (should not explode or collapse).
With 1 problem per step the numbers are noisy: compare the first and last windows, not single steps.
"""
import argparse
import glob
import json
import re


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--window", type=int, default=50)
    args = ap.parse_args()
    files = sorted(glob.glob(f"{args.folder}/checkpoint-*/trainer_state.json"),
                   key=lambda f: int(re.search(r"checkpoint-(\d+)", f).group(1)))
    if not files:
        raise SystemExit(f"no checkpoint-*/trainer_state.json in {args.folder}")
    hist = json.load(open(files[-1]))["log_history"]
    keys = sorted({k for h in hist for k in h if "reward" in k and not k.endswith("std")} |
                  {k for h in hist for k in h if "length" in k and "mean" in k or k == "completion_length"})
    print(f"{files[-1]}: {len(hist)} log entries")
    for k in keys:
        vals = [(h["step"], float(h[k])) for h in hist if k in h]
        if len(vals) < 2:
            continue
        w = args.window
        chunks = [vals[i:i + w] for i in range(0, len(vals), w)]
        line = "  ".join(f"{c[0][0]}-{c[-1][0]}: {sum(v for _, v in c) / len(c):.3f}" for c in chunks)
        print(f"\n{k}\n  {line}")


if __name__ == "__main__":
    main()
