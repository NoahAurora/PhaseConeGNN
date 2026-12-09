"""Run both tasks and all five ablations on generated synthetic graphs, on CPU."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def run_checks(work):
    data = work / "synthetic_data"
    split = data / "split/synthetic"
    split.mkdir(parents=True)
    labels = {}
    # Artificial supervision to exercise the interfaces; not a circuit benchmark.
    for partition in ("train", "valid", "test"):
        name = "synthetic_" + partition
        raw = data / name / "raw"
        raw.mkdir(parents=True)
        np.savetxt(raw / "node-feat.csv", [[0, 0], [1, 0], [2, 1], [3, 2], [4, 1], [5, 2]], fmt="%d", delimiter=",")
        np.savetxt(raw / "signed_edge.csv", [[0, 2, 1], [1, 2, -1], [2, 3, -1], [0, 4, 1], [3, 4, 1], [4, 5, -1]], fmt="%d", delimiter=",")
        np.savetxt(raw / "prob.csv", [0.5, 0.6, 0.25, 0.75, 0.4, 0.6])
        (split / f"{partition}.txt").write_text(name + "\n", encoding="utf-8")
        labels[name] = {"tt_pair_index": np.array([[0, 1], [2, 3], [0, 4], [1, 5], [2, 4], [3, 5]]),
                        "tt_dis": np.array([0.0, 1.0, 0.0, 0.25, 0.0, 0.75], dtype=np.float32)}
    (data / "npz").mkdir()
    np.savez_compressed(data / "npz/labels.npz", labels=labels)
    common = ["--data_root_path", str(data), "--split_file", "synthetic", "--seeds", "0",
              "--layer_num", "2", "--out_dim", "8", "--in_dim", "3", "--feature_type", "one-hot",
              "--use_eda_feat", "0", "--epochs", "2", "--patience", "40", "--batch_size", "128",
              "--lr", "0.001", "--weight_decay", "0.0001", "--dropout", "0.05", "--device_backend", "cpu",
              "--max_train_graphs", "1", "--max_valid_graphs", "1", "--max_test_graphs", "1"]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    commands = []
    for task, raw_task in (("egi", "eq"), ("spp", "prob")):
        commands.append(("main_" + task, [sys.executable, str(ROOT / "train.py"), "--task_type", raw_task] + common))
        commands.append(("ablations_" + task, [sys.executable, str(ROOT / "experiments/ablation/run_ablation.py"),
                         "--task", task, "--variant", "ablations", "--ablation_results_root", str(work / "ablation")] + common))
    for label, command in commands:
        print(f"Checking {label} ...", flush=True)
        with (work / f"{label}.log").open("w", encoding="utf-8") as handle:
            result = subprocess.run(command, cwd=work, env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{label} failed. See {work / (label + '.log')}")
    paths = list((work / "results").glob("*runs.csv"))
    paths += list((work / "ablation").glob("*/raw/*.csv"))
    if len(paths) != 12:
        raise AssertionError(f"Expected 2 main + 10 ablation CSVs, found {len(paths)}")
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 1:
            raise AssertionError(f"Expected one seed row in {path}")
        row = rows[0]
        for field in (("test_mae", "test_rmse") if "test_mae" in row else ("mae", "rmse")):
            if not np.isfinite(float(row[field])):
                raise AssertionError(f"Nonfinite {field} in {path}")
    checkpoints = list((work / "results/checkpoints").glob("*.pth")) + list((work / "ablation").glob("*/checkpoints/*.pth"))
    if len(checkpoints) != 12:
        raise AssertionError(f"Expected 12 selected checkpoints, found {len(checkpoints)}")
    report = {"status": "passed", "data": "synthetic; not a paper reproduction", "device": "CPU",
              "main_runs": 2, "ablation_runs": 10, "epochs_per_run": 2,
              "checks": ["CSV loading and node remapping", "side-information cache generation", "forward/backward/optimizer",
                         "validation checkpoint selection and reload", "test metrics", "all five variants on both tasks",
                         "12 finite MAE/RMSE result rows", "12 saved checkpoints"]}
    (work / "self_check_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", help="New directory in which to retain generated data, logs and results.")
    args = parser.parse_args()
    if args.work_dir:
        work = Path(args.work_dir).expanduser().resolve()
        work.mkdir(parents=True, exist_ok=False)
        run_checks(work)
        print(f"Retained check outputs: {work}")
    else:
        with tempfile.TemporaryDirectory(prefix="phaseconegnn_selfcheck_") as directory:
            run_checks(Path(directory))


if __name__ == "__main__":
    main()
