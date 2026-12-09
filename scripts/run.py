"""Portable launch commands for the EGI and SPP experiments."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

from check_data import check_data

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("main", "ablation", "smoke"), required=True)
    parser.add_argument("--task", choices=("egi", "spp", "both"), default="both")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda", "mps", "auto"), default="cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seeds", help="Override seeds. Main default: 0--9; ablation/smoke default: 0.")
    parser.add_argument("--variant", default="ablations")
    parser.add_argument("--output-dir", help="New output directory; refuses an existing directory.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without loading data or creating outputs.")
    parser.add_argument("--config", default=str(ROOT / "configs/paper.json"))
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    variants = ("ablations", "all", "full", "no_signed_phase_transition", "no_dual_phase_state",
                "no_graph_context_norm", "no_gated_residual", "no_adaptive_hierarchical_fusion")
    if args.variant not in variants:
        parser.error("Unknown ablation variant")
    seeds = args.seeds or (config["main_seeds"] if args.mode == "main" else config["ablation_seeds"])
    try:
        parsed_seeds = [int(value) for value in seeds.split(",")]
        if not parsed_seeds or len(set(parsed_seeds)) != len(parsed_seeds) or min(parsed_seeds) < 0:
            raise ValueError()
    except ValueError:
        parser.error("--seeds must be comma-separated, distinct, nonnegative integers")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else ROOT / "runs" / f"{args.mode}_{stamp}"
    data_root = Path(args.data_root).expanduser().resolve()
    common = dict(config["arguments"])
    if args.mode == "smoke":
        common.update(epochs=2, max_train_graphs=1, max_valid_graphs=1, max_test_graphs=1)
    options = ["--data_root_path", str(data_root), "--split_file", config["split_file"],
               "--seeds", seeds, "--device_backend", args.backend, "--device", str(args.device)]
    for key, value in common.items():
        options += ["--" + key, str(value)]
    commands = []
    for task in ("egi", "spp") if args.task == "both" else (args.task,):
        if args.mode == "ablation":
            cmd = [sys.executable, str(ROOT / "experiments/ablation/run_ablation.py"),
                   "--variant", args.variant, "--task", task,
                   "--ablation_results_root", str(output / "results/ablation")]
        else:
            cmd = [sys.executable, str(ROOT / "train.py"), "--task_type", "eq" if task == "egi" else "prob"]
        commands.append(cmd + options)
    for cmd in commands:
        print(subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd), flush=True)
    print(f"Output directory: {output}", flush=True)
    if args.dry_run:
        return
    try:
        data_report = check_data(data_root, args.task, limit=1 if args.mode == "smoke" else None,
                                 split=config["split_file"])
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Data check failed: {exc}\n")
    if output.exists():
        parser.exit(1, f"Output already exists; choose a new --output-dir: {output}\n")
    output.mkdir(parents=True)
    versions = {}
    for package in ("torch", "numpy", "scipy", "scikit-learn", "tqdm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "NOT INSTALLED"
    import torch
    hardware = {"cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
                "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    metadata = {"created_utc": stamp, "mode": args.mode, "config": config, "commands": commands,
                "python": sys.version, "platform": platform.platform(), "packages": versions,
                "hardware": hardware, "data_check": data_report, "status": "running"}
    path = output / "run_manifest.json"
    def save():
        path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    save()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    try:
        for cmd in commands:
            subprocess.run(cmd, cwd=output, env=env, check=True)
    except BaseException as exc:
        metadata.update(status="failed", error=str(exc))
        save()
        raise
    metadata["status"] = "completed"
    save()
    print(f"Completed. Outputs: {output}", flush=True)


if __name__ == "__main__":
    main()
