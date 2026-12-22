#!/usr/bin/env python3
"""End-to-end training, calibration, and holdout evaluation runner."""
import argparse, json, os
from pipeline.dataset_builder import build_datasets
from pipeline.train_model import train_and_export
from pipeline.evaluate import evaluate_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="sampleimages")
    ap.add_argument("--data", default="data")
    ap.add_argument("--train-per-group", type=int, default=3)
    ap.add_argument("--val-per-group", type=int, default=1)
    ap.add_argument("--test-per-group", type=int, default=1)
    args = ap.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    manifest = build_datasets(args.samples, args.data, scenes_per_group=(args.train_per_group, args.val_per_group, args.test_per_group))
    params = train_and_export(args.data, os.path.join(base, "model_params.json"), os.path.join(base, "solution.py"))
    report = evaluate_all(base, args.data, args.samples)
    with open(os.path.join(base, "evaluation_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({"train_acc": params["train_coin_accuracy"], "val_acc": params["val_coin_accuracy"], "report": report}, indent=2))


if __name__ == "__main__":
    main()
