# coding=utf-8
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
project_root_string = str(PROJECT_ROOT)
# Other EDA projects on the server may expose a top-level ``utils`` module
# through PYTHONPATH. Always put this PhaseConeGNN root first so model.py
# resolves its sibling utils.py rather than an unrelated package.
sys.path = [entry for entry in sys.path if entry != project_root_string]
sys.path.insert(0, project_root_string)


ABLATION_VARIANTS = [
    "no_signed_phase_transition",
    "no_dual_phase_state",
    "no_graph_context_norm",
    "no_gated_residual",
    "no_adaptive_hierarchical_fusion",
]

VARIANT_DESCRIPTIONS = {
    "full": "Original PhaseConeGNN.",
    "no_dual_phase_state": "Tie original/inverse channels, removing independent phase states.",
    "no_signed_phase_transition": "Treat negative edges as ordinary positive edges during message passing.",
    "no_graph_context_norm": "Replace context-conditioned GraphNorm with plain GraphNorm.",
    "no_gated_residual": "Replace adaptive gated residual updates with a fixed 0.5 residual mix.",
    "no_adaptive_hierarchical_fusion": "Disable adaptive layer-wise fusion and use the last layer.",
}


def _strip_option(args: list[str], option: str, takes_value: bool = True) -> list[str]:
    cleaned = []
    idx = 0
    while idx < len(args):
        item = args[idx]
        if item == option:
            idx += 2 if takes_value and idx + 1 < len(args) else 1
            continue
        if takes_value and item.startswith(option + "="):
            idx += 1
            continue
        cleaned.append(item)
        idx += 1
    return cleaned


def _append_name_others(args: list[str], suffix: str) -> list[str]:
    args = list(args)
    for idx, item in enumerate(args):
        if item == "--name_others" and idx + 1 < len(args):
            args[idx + 1] = f"{args[idx + 1]}_{suffix}"
            return args
        if item.startswith("--name_others="):
            value = item.split("=", 1)[1]
            args[idx] = f"--name_others={value}_{suffix}"
            return args
    return args + ["--name_others", suffix]


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run PhaseConeGNN ablation variants through the original train.py pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--variant",
        default="all",
        choices=["all", "ablations", "full", *ABLATION_VARIANTS],
        help=(
            "Both all and ablations run the five core ablations and skip Full; "
            "use full explicitly only for a deliberate retraining."
        ),
    )
    parser.add_argument(
        "--task",
        required=False,
        choices=["egi", "spp"],
        help="Exactly one independent evaluation task. EGI and SPP cannot be combined.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available variants and exit.",
    )
    args, train_args = parser.parse_known_args()
    return args, train_args


def run_one(variant: str, task: str, train_args: list[str]):
    from ablation_models import VARIANT_REGISTRY
    import train as train_module

    model_cls = VARIANT_REGISTRY[variant]
    suffix = f"ablation_{variant}"

    task_type = "eq" if task == "egi" else "prob"
    effective_args = _strip_option(train_args, "--task_type")
    effective_args = _strip_option(effective_args, "--ablation_variant")
    effective_args = _append_name_others(effective_args, suffix)
    effective_args = effective_args + [
        "--task_type", task_type,
        "--ablation_variant", variant,
    ]

    print(f"\n===== Running variant={variant} task_type={task_type} =====", flush=True)
    print(f"Model: {model_cls.__name__}", flush=True)
    print(f"Extra train args: {' '.join(effective_args)}", flush=True)

    old_argv = sys.argv[:]
    old_model_cls = train_module.PhaseConeGNN
    try:
        train_module.PhaseConeGNN = model_cls
        sys.argv = ["train.py", *effective_args]
        train_module.main()
    finally:
        train_module.PhaseConeGNN = old_model_cls
        sys.argv = old_argv


def main():
    args, train_args = parse_args()

    if args.list:
        print("Available ablation variants:")
        for name, desc in VARIANT_DESCRIPTIONS.items():
            print(f"  {name}: {desc}")
        return

    if args.task is None:
        raise ValueError("--task is required and must be exactly one of: egi, spp.")

    os.chdir(PROJECT_ROOT)
    if args.variant in {"all", "ablations"}:
        variants = list(ABLATION_VARIANTS)
    else:
        variants = [args.variant]

    for variant in variants:
        run_one(variant, args.task, train_args)


if __name__ == "__main__":
    main()
