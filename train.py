# coding=utf-8
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import logging
import os
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    median_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from loaddata import GraphSample, load_test, load_train_valid
from model import PhaseConeGNN


MODEL_NAME = "PhaseConeGNN"
PROTOCOL_VERSION = "phaseconegnn-main-10seed-v1"

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []


def get_logger(name, logfile=None):
    logger = logging.getLogger(name)
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    ch = logging.StreamHandler()
    ch.setLevel(logging.DEBUG)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    if logfile is not None:
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(formatter)
        fh.setLevel(logging.DEBUG)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def parameter_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="ForgeEDA_proxy_processed")
    parser.add_argument("--data_root_path", type=str, default="")
    parser.add_argument("--task_type", type=str, default="prob", choices=["eq", "prob"],
                        help="eq: equivalent-gate identification (EGI); prob: signal probability prediction (SPP).")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--epoch", type=int, default=None, help="Alias for --epochs.")
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--model", type=str, default="PhaseConeGNN")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated protocol seeds. Omit to retain the legacy single --seed run.",
    )
    parser.add_argument("--in_dim", type=int, default=3)
    parser.add_argument("--out_dim", type=int, default=256)
    parser.add_argument("--eval_step", type=int, default=1)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--layer_num", type=int, default=3)
    parser.add_argument("--device", type=int, default=-1)
    parser.add_argument("--device_backend", type=str, default="legacy",
                        choices=["legacy", "auto", "cpu", "cuda", "mps"])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of parallel graph-loading workers.")
    parser.add_argument("--split_file", type=str, default="0.05-0.05-0.9")
    parser.add_argument("--feature_type", type=str, default="one-hot",
                        choices=["one-hot", "raw", "spectral"])
    parser.add_argument("--use_eda_feat", type=int, default=1, choices=[0, 1],
                        help="Append CircuitGate's five EDA-native node features.")
    parser.add_argument("--cache_graph_side_info", type=int, default=1, choices=[0, 1],
                        help="Build/reuse CircuitGate-compatible support/reconvergence caches.")
    parser.add_argument("--support_dim", type=int, default=64)
    parser.add_argument("--support_seed", type=int, default=2024)
    parser.add_argument("--loss_type", type=str, default="mae", choices=["mae", "mse"])
    parser.add_argument("--name_others", type=str, default="")
    parser.add_argument(
        "--ablation_variant",
        type=str,
        default="",
        help="Internal ablation protocol label. Empty keeps the main-comparison output layout.",
    )
    parser.add_argument(
        "--ablation_results_root",
        type=str,
        default="",
        help="Optional ablation output root; defaults to results/ablation.",
    )
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--use_backward", type=int, default=-1, choices=[-1, 0, 1],
                        help="-1 auto: prob disables backward, eq enables backward; 0 off; 1 on.")
    parser.add_argument("--use_layer_moe", type=int, default=1, choices=[0, 1])
    parser.add_argument("--lambda_not", type=float, default=0.05)
    parser.add_argument("--lambda_and", type=float, default=0.02)
    parser.add_argument(
        "--metric_threshold",
        type=float,
        default=0.5,
        help="Threshold used to convert continuous labels/predictions for classification metrics.",
    )
    parser.add_argument("--max_train_graphs", type=int, default=None,
                        help="Smoke-test only: use the first N training graphs from the fixed split.")
    parser.add_argument("--max_valid_graphs", type=int, default=None,
                        help="Smoke-test only: use the first N validation graphs from the fixed split.")
    parser.add_argument("--max_test_graphs", type=int, default=None,
                        help="Smoke-test only: use the first N test graphs from the fixed split.")

    args = parser.parse_args()
    if args.epoch is not None:
        args.epochs = args.epoch
    args.seeds = (
        [args.seed]
        if args.seeds is None
        else [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    )
    if not args.seeds:
        parser.error("--seeds must contain at least one integer.")
    for field in ("max_train_graphs", "max_valid_graphs", "max_test_graphs"):
        value = getattr(args, field)
        if value is not None and value <= 0:
            parser.error(f"--{field} must be positive when provided.")
    if args.feature_type == "spectral" and args.use_eda_feat:
        parser.error("--feature_type spectral currently requires --use_eda_feat 0.")

    if args.data_root_path:
        args.data_root_path = Path(args.data_root_path).expanduser().resolve()
    else:
        local_default = Path(__file__).resolve().parent.parent / "AIGDataset" / args.dataset
        home_default = Path.home() / "AIGDataset" / args.dataset
        args.data_root_path = local_default if local_default.exists() else home_default

    args.device = resolve_device(args.device_backend, args.device)

    os.makedirs(Path.cwd() / "ft_saved", exist_ok=True)
    os.makedirs(Path.cwd() / "results", exist_ok=True)
    return args


def has_mps():
    return (
        getattr(torch.backends, "mps", None) is not None
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available()
    )


def resolve_device(device_backend, device_index):
    if device_backend == "legacy":
        if torch.cuda.is_available() and device_index >= 0:
            return torch.device(f"cuda:{device_index}")
        return torch.device("cpu")
    if device_backend == "auto":
        if torch.cuda.is_available():
            resolved_index = device_index if device_index >= 0 else 0
            return torch.device(f"cuda:{resolved_index}")
        if has_mps():
            return torch.device("mps")
        return torch.device("cpu")
    if device_backend == "cpu":
        return torch.device("cpu")
    if device_backend == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA backend requested but CUDA is not available.")
        resolved_index = device_index if device_index >= 0 else 0
        return torch.device(f"cuda:{resolved_index}")
    if device_backend == "mps":
        if not has_mps():
            raise RuntimeError("MPS backend requested but MPS is not available.")
        return torch.device("mps")
    raise ValueError(f"Unsupported device backend: {device_backend}")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(args):
    model_in_dim = args.in_dim + (5 if args.use_eda_feat else 0)
    model = PhaseConeGNN(
        args=args,
        node_num=0,
        device=args.device,
        in_dim=model_in_dim,
        out_dim=args.out_dim,
        layer_num=args.layer_num,
        dropout=args.dropout,
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return model, optimizer


def zero_loss_like(out_ref):
    return out_ref.sum() * 0.0


def loss_fn(pred, target, out_ref, typ="mae"):
    if pred.numel() == 0 or target.numel() == 0:
        return zero_loss_like(out_ref)
    if typ == "mae":
        return F.l1_loss(pred, target)
    return F.mse_loss(pred, target)


def metric_fn(pred, target, out_ref, typ="mae"):
    if pred.numel() == 0 or target.numel() == 0:
        return zero_loss_like(out_ref)
    if typ == "mae":
        return F.l1_loss(pred, target)
    if typ == "rmse":
        return torch.sqrt(F.mse_loss(pred, target))
    return F.mse_loss(pred, target)


def zero_normalization(x):
    if x.numel() <= 1:
        return x
    return (x - torch.mean(x)) / (torch.std(x) + 1e-8)


def compute_pair_outputs(out_emb, pair_index):
    if pair_index.numel() == 0:
        return out_emb.new_zeros((0,)), out_emb.new_zeros((0,))
    node_a = out_emb[pair_index[0]]
    node_b = out_emb[pair_index[1]]
    cos_sim = torch.cosine_similarity(node_a, node_b, eps=1e-8)
    emb_dis = 1.0 - cos_sim
    return cos_sim, emb_dis


def compute_task_metrics(prob, node_labels, out_emb, pair_index, tt_dis, eq_sim):
    prob_mae = metric_fn(prob, node_labels, prob, typ="mae")
    prob_rmse = metric_fn(prob, node_labels, prob, typ="rmse")
    cos_sim, emb_dis = compute_pair_outputs(out_emb, pair_index)
    tt_mae = metric_fn(zero_normalization(emb_dis), zero_normalization(tt_dis), prob, typ="mae")
    eq_mae = metric_fn(cos_sim, eq_sim, prob, typ="mae")
    eq_rmse = metric_fn(cos_sim, eq_sim, prob, typ="rmse")
    return {
        "prob": prob_mae,
        "prob_rmse": prob_rmse,
        "eq": eq_mae,
        "eq_rmse": eq_rmse,
        "tt": tt_mae,
    }


def get_active_task_values(args, prob, node_labels, out_emb, pair_index, tt_dis, eq_sim):
    """Return flat prediction/target vectors for the currently trained task."""
    if args.task_type == "prob":
        return prob.reshape(-1), node_labels.reshape(-1), False

    cos_sim, emb_dis = compute_pair_outputs(out_emb, pair_index)
    if args.task_type == "eq":
        return cos_sim.reshape(-1), eq_sim.reshape(-1), False
    raise ValueError("Supported tasks are eq (EGI) and prob (SPP).")


def compute_extended_metrics(prediction, target, threshold=0.5, lower_is_positive=False):
    """Compute global regression, ranking and thresholded classification metrics."""
    prediction = np.asarray(prediction, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    finite = np.isfinite(prediction) & np.isfinite(target)
    prediction = prediction[finite]
    target = target[finite]

    empty = {
        "mae": float("nan"), "spearman": float("nan"), "ap": float("nan"),
        "f1": float("nan"), "mcc": float("nan"), "median_ae": float("nan"),
        "mse": float("nan"), "pearson": float("nan"), "r2": float("nan"),
        "precision": float("nan"), "recall": float("nan"),
        "roc_auc": float("nan"), "metric_samples": 0,
    }
    if prediction.size == 0:
        return empty

    errors = prediction - target
    if lower_is_positive:
        binary_target = target <= threshold
        binary_prediction = prediction <= threshold
        ranking_score = -prediction
    else:
        binary_target = target >= threshold
        binary_prediction = prediction >= threshold
        ranking_score = prediction

    has_two_classes = np.unique(binary_target).size == 2

    def safe_correlation(function):
        if prediction.size < 2 or np.ptp(prediction) == 0 or np.ptp(target) == 0:
            return float("nan")
        try:
            return float(function(prediction, target).statistic)
        except (ValueError, FloatingPointError):
            return float("nan")

    return {
        "mae": float(np.mean(np.abs(errors))),
        "spearman": safe_correlation(spearmanr),
        "ap": float(average_precision_score(binary_target, ranking_score)) if has_two_classes else float("nan"),
        "f1": float(f1_score(binary_target, binary_prediction, zero_division=0)),
        "mcc": float(matthews_corrcoef(binary_target, binary_prediction)),
        "median_ae": float(median_absolute_error(target, prediction)),
        "mse": float(mean_squared_error(target, prediction)),
        "pearson": safe_correlation(pearsonr),
        "r2": float(r2_score(target, prediction)) if prediction.size >= 2 else float("nan"),
        "precision": float(precision_score(binary_target, binary_prediction, zero_division=0)),
        "recall": float(recall_score(binary_target, binary_prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(binary_target, ranking_score)) if has_two_classes else float("nan"),
        "metric_samples": int(prediction.size),
    }


def format_extended_metrics(prefix, task_type, results):
    return (
        f"[{prefix} Metrics][task={task_type}] N={results['metric_samples']} | "
        f"MAE: {results['mae']:.6f} Spearman: {results['spearman']:.6f} "
        f"AP: {results['ap']:.6f} F1: {results['f1']:.6f} MCC: {results['mcc']:.6f} | "
        f"MedianAE: {results['median_ae']:.6f} MSE: {results['mse']:.6f} "
        f"Pearson: {results['pearson']:.6f} R2: {results['r2']:.6f} | "
        f"Precision: {results['precision']:.6f} Recall: {results['recall']:.6f} "
        f"ROC-AUC: {results['roc_auc']:.6f}"
    )


def compute_task_losses(args, prob, node_labels, out_emb, pair_index, tt_dis, eq_sim):
    prob_loss = loss_fn(prob, node_labels, prob, typ=args.loss_type)
    cos_sim, emb_dis = compute_pair_outputs(out_emb, pair_index)
    tt_loss = loss_fn(zero_normalization(emb_dis), zero_normalization(tt_dis), prob, typ=args.loss_type)
    eq_loss = loss_fn(cos_sim, eq_sim, prob, typ=args.loss_type)
    return prob_loss, eq_loss, tt_loss


def compute_train_losses(args, prob, node_labels, out_emb, pair_index, tt_dis, eq_sim, edge_index_s):
    if args.task_type == "prob":
        prob_loss = loss_fn(prob, node_labels, prob, typ=args.loss_type)
        not_loss = AIG_Not_Edge_Loss(edge_index_s, prob, typ=args.loss_type)
        and_loss = AIG_AND_Product_Loss(edge_index_s, prob, typ=args.loss_type)
        logic_loss = args.lambda_not * not_loss + args.lambda_and * and_loss
        zero = zero_loss_like(prob)
        return prob_loss, zero, zero, logic_loss, prob_loss + logic_loss

    if args.task_type == "eq":
        cos_sim, _ = compute_pair_outputs(out_emb, pair_index)
        eq_loss = loss_fn(cos_sim, eq_sim, prob, typ=args.loss_type)
        zero = zero_loss_like(prob)
        return zero, eq_loss, zero, zero, eq_loss

    raise ValueError("Supported tasks are eq (EGI) and prob (SPP).")


def AIG_Not_Edge_Loss(edge_index_s, prob, typ="mae"):
    not_edges = edge_index_s[edge_index_s[:, 2] < 0]
    if not_edges.numel() == 0:
        return zero_loss_like(prob)
    input_prob = prob[not_edges[:, 0]]
    output_prob = prob[not_edges[:, 1]]
    target = torch.ones_like(input_prob)
    if typ == "mae":
        return F.l1_loss(input_prob + output_prob, target)
    return F.mse_loss(input_prob + output_prob, target)


def AIG_AND_Edge_Loss(edge_index_s, prob, typ="mae"):
    sorted_indices = torch.argsort(edge_index_s[:, 1])
    edge_index_s = edge_index_s[sorted_indices]
    and_edges = edge_index_s[edge_index_s[:, 2] > 0]
    complete_edge_cnt = (and_edges.shape[0] // 2) * 2
    if complete_edge_cnt == 0:
        return zero_loss_like(prob)
    and_edges = and_edges[:complete_edge_cnt]
    inputs = prob[and_edges[:, 0]].view(-1, 2)
    outputs = prob[and_edges[:, 1]].view(-1, 2)
    min_inputs = torch.min(inputs, dim=1)[0]
    if typ == "mae":
        return F.l1_loss(outputs[:, 0], min_inputs)
    return F.mse_loss(outputs[:, 0], min_inputs)


def AIG_AND_Product_Loss(edge_index_s, prob, typ="mae", eps=1e-6):
    pos_edges = edge_index_s[edge_index_s[:, 2] > 0]
    if pos_edges.numel() == 0:
        return zero_loss_like(prob)

    src = pos_edges[:, 0].long()
    dst = pos_edges[:, 1].long()
    num_nodes = prob.size(0)
    src_prob = prob[src].clamp(eps, 1.0 - eps)

    log_sum = prob.new_zeros((num_nodes, 1))
    count = prob.new_zeros((num_nodes, 1))
    log_sum.index_add_(0, dst, torch.log(src_prob))
    count.index_add_(0, dst, prob.new_ones((dst.size(0), 1)))

    mask = count.squeeze(-1) >= 2
    if not torch.any(mask):
        return zero_loss_like(prob)

    target = torch.exp(log_sum[mask]).clamp(eps, 1.0 - eps)
    pred = prob[mask]
    if typ == "mae":
        return F.l1_loss(pred, target)
    return F.mse_loss(pred, target)


def AIG_PI_AND_Edge_Loss(edge_index_s, prob, typ="mae"):
    edge_index = edge_index_s[:, :2]
    edge_sign = edge_index_s[:, 2]
    neg_nodes = edge_index[edge_sign < 0][:, 1]
    pos_mask = torch.ones(prob.size(0), dtype=torch.bool, device=prob.device)
    if neg_nodes.numel() > 0:
        pos_mask[neg_nodes] = False
    loss_nodes = prob[pos_mask]
    if loss_nodes.numel() == 0:
        return zero_loss_like(prob)
    if typ == "mae":
        return F.l1_loss(loss_nodes, torch.zeros_like(loss_nodes))
    return F.mse_loss(loss_nodes, torch.zeros_like(loss_nodes))


@torch.no_grad()
def test(args, model, dataset):
    model.eval()
    results = {
        "prob": 0.0,
        "prob_rmse": 0.0,
        "not": 0.0,
        "and": 0.0,
        "tt": 0.0,
        "eq": 0.0,
        "eq_rmse": 0.0,
        "pi_and": 0.0,
        "level": defaultdict(lambda: {"value": 0.0, "cnt": 0.0}),
    }
    metric_predictions = []
    metric_targets = []
    lower_is_positive = False
    graph_count = 0
    for sample in dataset:
        graph_count += 1
        labels = sample.node_labels.unsqueeze(1)
        out_emb, prob = model(sample.node_features, sample.edge_index_s)

        results["not"] += AIG_Not_Edge_Loss(sample.edge_index_s, prob, typ=args.loss_type).item()
        results["and"] += AIG_AND_Edge_Loss(sample.edge_index_s, prob, typ=args.loss_type).item()
        results["pi_and"] += AIG_PI_AND_Edge_Loss(sample.edge_index_s, prob, typ=args.loss_type).item()

        task_metrics = compute_task_metrics(prob, labels, out_emb, sample.pair_index, sample.tt_dis, sample.eq_sim)
        for key in ["prob", "prob_rmse", "eq", "eq_rmse", "tt"]:
            results[key] += task_metrics[key].item()

        active_prediction, active_target, lower_is_positive = get_active_task_values(
            args, prob, labels, out_emb, sample.pair_index, sample.tt_dis, sample.eq_sim
        )
        if active_prediction.numel() > 0:
            metric_predictions.append(active_prediction.detach().float().cpu().numpy())
            metric_targets.append(active_target.detach().float().cpu().numpy())

    if graph_count == 0:
        results.update(compute_extended_metrics([], [], args.metric_threshold, lower_is_positive))
        results["graph_count"] = 0
        return results
    for key in ["prob", "prob_rmse", "not", "and", "tt", "eq", "eq_rmse", "pi_and"]:
        results[key] /= graph_count
    prediction = np.concatenate(metric_predictions) if metric_predictions else np.empty(0)
    target = np.concatenate(metric_targets) if metric_targets else np.empty(0)
    results.update(compute_extended_metrics(prediction, target, args.metric_threshold, lower_is_positive))
    results["graph_count"] = graph_count
    return results


def synchronize_device(device):
    if isinstance(device, torch.device) and device.type == "cuda":
        torch.cuda.synchronize(device)


def protocol_task_name(task_type):
    if task_type == "eq":
        return "egi"
    if task_type == "prob":
        return "spp"
    raise ValueError("The main-comparison statistics protocol supports only EGI (--task_type eq) and SPP (--task_type prob).")


def split_digest(data_root_path, split_file):
    digest = hashlib.sha256()
    split_dir = Path(data_root_path) / "split" / split_file
    for split_name in ("train", "valid", "test"):
        split_path = split_dir / f"{split_name}.txt"
        digest.update(split_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(split_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


RESULT_FIELDS = [
    "model", "task", "seed", "test_mae", "test_rmse", "trainable_params",
    "epoch_train_time", "avg_train_time_per_epoch", "total_train_time",
    "epochs_to_stop", "best_epoch", "best_val_metric", "split_file",
    "split_sha256", "run_scope", "train_graphs", "valid_graphs", "test_graphs",
    "checkpoint", "protocol_version",
]


def save_run_immediately(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    key = (str(row["model"]), str(row["task"]), str(row["seed"]))
    rows = [
        old for old in rows
        if (old.get("model"), old.get("task"), old.get("seed")) != key
    ]
    rows.append({field: row.get(field, "") for field in RESULT_FIELDS})
    rows.sort(key=lambda item: int(item["seed"]))
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def mean_std(values):
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1 if len(array) > 1 else 0))


def update_summary(runs_path, summary_path, task):
    with runs_path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    selected = [row for row in rows if row["model"] == MODEL_NAME and row["task"] == task]
    mae_mean, mae_std = mean_std([float(row["test_mae"]) for row in selected])
    rmse_mean, rmse_std = mean_std([float(row["test_rmse"]) for row in selected])
    summary = {
        "model": MODEL_NAME,
        "task": task,
        "num_runs": len(selected),
        "mae_mean": mae_mean,
        "mae_std": mae_std,
        "mae_mean_pm_std": f"{mae_mean:.8f} ± {mae_std:.8f}",
        "rmse_mean": rmse_mean,
        "rmse_std": rmse_std,
        "rmse_mean_pm_std": f"{rmse_mean:.8f} ± {rmse_std:.8f}",
        "run_scopes": ";".join(sorted({row["run_scope"] for row in selected})),
    }
    if task == "egi":
        for source, target in (
            ("trainable_params", "params"),
            ("avg_train_time_per_epoch", "avg_train_time_per_epoch"),
            ("total_train_time", "total_train_time"),
            ("epochs_to_stop", "epochs_to_stop"),
        ):
            value_mean, value_std = mean_std([float(row[source]) for row in selected])
            summary[f"{target}_mean"] = value_mean
            summary[f"{target}_std"] = value_std
            summary[f"{target}_mean_pm_std"] = f"{value_mean:.8f} ± {value_std:.8f}"
    temp_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    temp_path.replace(summary_path)


ABLATION_RESULT_FIELDS = [
    "variant", "seed", "mae", "rmse", "cka", "egrd", "egrd_pair_std",
    "representation_pair_count", "best_epoch",
    "epochs_trained", "trainable_params", "avg_train_time_per_epoch",
    "total_train_time", "checkpoint_path",
]

ABLATION_VARIANT_ORDER = [
    "full",
    "no_signed_phase_transition",
    "no_dual_phase_state",
    "no_graph_context_norm",
    "no_gated_residual",
    "no_adaptive_hierarchical_fusion",
]


def save_ablation_run(path, row, task):
    """Atomically upsert one independently trained ablation seed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(ABLATION_RESULT_FIELDS)
    if task == "spp":
        for representation_field in ("cka", "egrd", "egrd_pair_std", "representation_pair_count"):
            fields.remove(representation_field)
    rows = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    rows = [old for old in rows if int(old["seed"]) != int(row["seed"])]
    rows.append({field: row.get(field, "") for field in fields})
    rows.sort(key=lambda item: int(item["seed"]))
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def update_ablation_summary(raw_dir, summary_path, task):
    """Rebuild a single-run task table from task-local raw CSV files."""
    summaries = []
    for path in raw_dir.glob("*.csv"):
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        for row in rows:
            summary = {
                "variant": row["variant"],
                "seed": int(row["seed"]),
                "mae": float(row["mae"]),
                "rmse": float(row["rmse"]),
            }
            if task == "egi":
                summary.update({
                    "cka": float(row["cka"]),
                    "egrd": float(row["egrd"]),
                    "egrd_pair_std": float(row["egrd_pair_std"]),
                    "representation_pair_count": int(row["representation_pair_count"]),
                })
            summaries.append(summary)
    order = {name: idx for idx, name in enumerate(ABLATION_VARIANT_ORDER)}
    summaries.sort(key=lambda row: (order.get(row["variant"], len(order)), row["seed"]))
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    if not summaries:
        return
    temp_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    temp_path.replace(summary_path)


def centered_linear_cka(x, y, eps=1e-12):
    """Centered linear CKA over paired row representations."""
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("CKA expects two 2-D matrices with the same number of rows.")
    if x.shape[0] < 2:
        return float("nan")
    x = x.double() - x.double().mean(dim=0, keepdim=True)
    y = y.double() - y.double().mean(dim=0, keepdim=True)
    cross = x.t().matmul(y)
    numerator = cross.pow(2).sum()
    denominator = torch.sqrt(
        x.t().matmul(x).pow(2).sum() * y.t().matmul(y).pow(2).sum()
    )
    if denominator.item() <= eps:
        return float("nan")
    return float((numerator / denominator).item())


def equivalent_gate_representation_distance(x, y, eps=1e-12):
    """Mean and population std of L2 distance between normalized equivalent-gate embeddings."""
    if x.ndim != 2 or y.ndim != 2 or x.shape != y.shape:
        raise ValueError("EGRD expects two 2-D matrices with identical shapes.")
    if x.shape[0] == 0:
        return float("nan"), float("nan")
    x = F.normalize(x.double(), p=2, dim=1, eps=eps)
    y = F.normalize(y.double(), p=2, dim=1, eps=eps)
    pair_distances = torch.linalg.vector_norm(x - y, ord=2, dim=1)
    return float(pair_distances.mean().item()), float(pair_distances.std(unbiased=False).item())


@torch.no_grad()
def compute_egi_representation_metrics(model, dataset):
    """Compute CKA and EGRD on one fixed strict-equivalent-pair set."""
    model.eval()
    left_rows = []
    right_rows = []
    pair_manifest = []
    pair_id = 0
    for sample in dataset:
        out_emb, _ = model(sample.node_features, sample.edge_index_s)
        pair_count = min(sample.pair_index.size(1), sample.tt_dis.numel())
        strict = sample.tt_dis[:pair_count] == 0
        pair_index = sample.pair_index[:, :pair_count][:, strict]
        if pair_index.numel() == 0:
            continue
        left_rows.append(out_emb[pair_index[0]].detach().cpu())
        right_rows.append(out_emb[pair_index[1]].detach().cpu())
        for node_a, node_b in pair_index.t().detach().cpu().tolist():
            pair_manifest.append({
                "pair_id": pair_id,
                "graph_name": sample.graph_name,
                "node_a": int(node_a),
                "node_b": int(node_b),
            })
            pair_id += 1
    if not left_rows:
        return {
            "cka": float("nan"),
            "egrd": float("nan"),
            "egrd_pair_std": float("nan"),
        }, pair_manifest
    left = torch.cat(left_rows)
    right = torch.cat(right_rows)
    egrd, egrd_pair_std = equivalent_gate_representation_distance(left, right)
    return {
        "cka": centered_linear_cka(left, right),
        "egrd": egrd,
        "egrd_pair_std": egrd_pair_std,
    }, pair_manifest


def ensure_fixed_pair_manifest(path, rows):
    """Create the EGI pair manifest once, then reject any split/pair drift."""
    fields = ["pair_id", "graph_name", "node_a", "node_b"]
    normalized = [{field: str(row[field]) for field in fields} for row in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            existing = [{field: row[field] for field in fields} for row in csv.DictReader(handle)]
        if existing != normalized:
            raise RuntimeError(
                f"EGI equivalent-pair set changed relative to the fixed manifest: {path}"
            )
        return
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def update_representation_outputs(output_dir, variant, seed, metrics, checkpoint_path, pair_count):
    raw_path = output_dir / "raw" / f"{variant}.csv"
    fields = [
        "variant", "seed", "cka", "egrd", "egrd_pair_std", "pair_count",
        "checkpoint_path",
    ]
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if raw_path.exists():
        with raw_path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    rows = [row for row in rows if int(row["seed"]) != int(seed)]
    rows.append({
        "variant": variant,
        "seed": seed,
        "cka": metrics["cka"],
        "egrd": metrics["egrd"],
        "egrd_pair_std": metrics["egrd_pair_std"],
        "pair_count": pair_count,
        "checkpoint_path": str(checkpoint_path),
    })
    rows.sort(key=lambda row: int(row["seed"]))
    temp_path = raw_path.with_suffix(raw_path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(raw_path)

    summaries = []
    for path in (output_dir / "raw").glob("*.csv"):
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            variant_rows = list(csv.DictReader(handle))
        for row in variant_rows:
            summaries.append({
                "variant": row["variant"],
                "seed": int(row["seed"]),
                "cka": float(row["cka"]),
                "egrd": float(row["egrd"]),
                "egrd_pair_std": float(row["egrd_pair_std"]),
                "pair_count": int(row["pair_count"]),
            })
    order = {name: idx for idx, name in enumerate(ABLATION_VARIANT_ORDER)}
    summaries.sort(key=lambda row: (order.get(row["variant"], len(order)), row["seed"]))
    summary_path = output_dir / "representation_summary.csv"
    temp_path = summary_path.with_suffix(summary_path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0].keys()))
        writer.writeheader()
        writer.writerows(summaries)
    temp_path.replace(summary_path)


def train(args, model, optimizer, train_data, valid_data, logger):
    logger.info("*********** Start PhaseConeGNN Train ***********")
    best_loss = float("inf")
    best_model_info = None
    patience = args.patience
    total_train_time = 0.0
    total_epoch_time = 0.0
    epoch_train_times = []
    cnt_epoch = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_train_seconds = 0.0

        total_prob_loss = 0.0
        total_tt_loss = 0.0
        total_eq_loss = 0.0
        total_logic_loss = 0.0
        random.shuffle(train_data)

        for step, sample in enumerate(train_data, 1):
            labels = sample.node_labels.unsqueeze(1)
            synchronize_device(args.device)
            train_start = time.perf_counter()
            out_emb, prob = model(sample.node_features, sample.edge_index_s)
            prob_loss, eq_loss, tt_loss, logic_loss, loss = compute_train_losses(
                args,
                prob,
                labels,
                out_emb,
                sample.pair_index,
                sample.tt_dis,
                sample.eq_sim,
                sample.edge_index_s,
            )
            loss.backward()

            if step % args.batch_size == 0:
                optimizer.step()
            synchronize_device(args.device)
            epoch_train_seconds += time.perf_counter() - train_start

            total_prob_loss += prob_loss.item()
            total_eq_loss += eq_loss.item()
            total_tt_loss += tt_loss.item()
            total_logic_loss += logic_loss.item()

            if step % args.batch_size == 0:
                optimizer.zero_grad(set_to_none=True)

        synchronize_device(args.device)
        train_start = time.perf_counter()
        optimizer.step()
        synchronize_device(args.device)
        epoch_train_seconds += time.perf_counter() - train_start
        optimizer.zero_grad(set_to_none=True)

        train_seconds = epoch_train_seconds
        total_train_time += train_seconds
        epoch_train_times.append(train_seconds)
        cnt_epoch += 1

        if epoch % args.eval_step == 0:
            valid_results = test(args, model, valid_data)
            total_prob_loss /= max(len(train_data), 1)
            total_eq_loss /= max(len(train_data), 1)
            total_tt_loss /= max(len(train_data), 1)
            total_logic_loss /= max(len(train_data), 1)

            logger.info(
                "Epoch: {:03d} | [Train] SPP: {:.4f} EGI: {:.4f} Logic: {:.4f} | "
                "[Valid] SPP_MAE: {:.4f} SPP_RMSE: {:.4f} EGI_MAE: {:.4f} EGI_RMSE: {:.4f} | "
                "PI_AND: {:.4f} AND: {:.4f} NOT: {:.4f}".format(
                    epoch,
                    total_prob_loss,
                    total_eq_loss,
                    total_logic_loss,
                    valid_results["prob"],
                    valid_results["prob_rmse"],
                    valid_results["eq"],
                    valid_results["eq_rmse"],
                    valid_results["pi_and"],
                    valid_results["and"],
                    valid_results["not"],
                )
            )
            logger.info(format_extended_metrics("Valid", args.task_type, valid_results))

            if valid_results[args.task_type] < best_loss:
                best_loss = valid_results[args.task_type]
                best_model_info = {
                    "model_state_dict": copy.deepcopy(model.state_dict()),
                    "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
                    "best_epoch": epoch,
                    "best_valid": best_loss,
                    "seed": args.seed,
                    "task_type": args.task_type,
                    "split_file": args.split_file,
                    "split_sha256": args.split_sha256,
                }
                patience = args.patience
            else:
                patience -= 1
            synchronize_device(args.device)
            epoch_seconds = time.perf_counter() - epoch_start
            total_epoch_time += epoch_seconds
            logger.info(
                "[Time] Epoch: %03d Train_time: %.4fs Epoch_time: %.4fs",
                epoch,
                train_seconds,
                epoch_seconds,
            )
            if patience <= 0:
                logger.info(f"Early stopping at epoch {epoch}.")
                break
        else:
            synchronize_device(args.device)
            epoch_seconds = time.perf_counter() - epoch_start
            total_epoch_time += epoch_seconds
            logger.info(
                "[Time] Epoch: %03d Train_time: %.4fs Epoch_time: %.4fs",
                epoch,
                train_seconds,
                epoch_seconds,
            )

    if best_model_info is None:
        best_model_info = {
            "model_state_dict": copy.deepcopy(model.state_dict()),
            "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
            "best_epoch": cnt_epoch,
            "best_valid": best_loss,
            "seed": args.seed,
            "task_type": args.task_type,
            "split_file": args.split_file,
            "split_sha256": args.split_sha256,
        }
    torch.save(best_model_info, args.ft_model_path)
    return {
        "epoch_train_time": epoch_train_times,
        "avg_train_time_per_epoch": total_train_time / max(cnt_epoch, 1),
        "total_train_time": total_train_time,
        "avg_epoch_time": total_epoch_time / max(cnt_epoch, 1),
        "epochs_to_stop": cnt_epoch,
        "best_epoch": int(best_model_info["best_epoch"]),
        "best_val_metric": float(best_model_info["best_valid"]),
    }


def main():
    args = parameter_parser()
    task = protocol_task_name(args.task_type)
    args.split_sha256 = split_digest(args.data_root_path, args.split_file)
    is_ablation = bool(args.ablation_variant)
    if is_ablation:
        base_root = (
            Path(args.ablation_results_root).expanduser().resolve()
            if args.ablation_results_root
            else Path.cwd() / "results" / "ablation"
        )
        results_dir = base_root / task
        raw_dir = results_dir / "raw"
        summary_dir = results_dir / "summary"
        checkpoints_dir = results_dir / "checkpoints"
        raw_dir.mkdir(parents=True, exist_ok=True)
        summary_dir.mkdir(parents=True, exist_ok=True)
        runs_path = raw_dir / f"{args.ablation_variant}.csv"
        summary_path = summary_dir / "ablation_summary.csv"
    else:
        results_dir = Path.cwd() / "results"
        checkpoints_dir = results_dir / "checkpoints"
        runs_path = results_dir / f"phaseconegnn_{task}_runs.csv"
        summary_path = results_dir / f"phaseconegnn_{task}_summary.csv"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    run_scope = "smoke" if any(
        value is not None
        for value in (args.max_train_graphs, args.max_valid_graphs, args.max_test_graphs)
    ) else "full"
    cached_train_data = None
    cached_valid_data = None
    cached_tt_pair_dict = None

    for seed in args.seeds:
        args.seed = seed
        seed_everything(seed)
        checkpoint_prefix = args.ablation_variant if is_ablation else "phaseconegnn"
        args.ft_model_path = checkpoints_dir / f"{checkpoint_prefix}_{task}_seed{seed}.pth"

        timestamp = datetime.now().strftime("%m%d_%H%M%S")
        extra = f"_{args.name_others}" if args.name_others else ""
        logname = f"{args.task_type}_{args.dataset}_{args.model}_{args.layer_num}_{args.split_file}{extra}_seed{seed}_{timestamp}.log"
        logger = get_logger(__name__, logfile=results_dir / logname)

        logger.info(f"Model: {args.model}")
        if is_ablation:
            logger.info(f"Ablation variant: {args.ablation_variant}")
        logger.info(f"Task: {task} Seed: {seed} Scope: {run_scope}")
        logger.info(f"Device: backend={args.device_backend} resolved={args.device}")
        logger.info(f"Data root: {args.data_root_path}")
        logger.info(f"Split: {args.split_file} SHA256: {args.split_sha256}")
        logger.info(
            f"Features: base={args.in_dim} eda={5 if args.use_eda_feat else 0} "
            f"total={args.in_dim + (5 if args.use_eda_feat else 0)}"
        )
        logger.info("*********** Load Train/Valid Data ***********")
        if cached_train_data is None:
            loaded_train, loaded_valid, cached_tt_pair_dict = load_train_valid(args)
            cached_train_data = sorted(loaded_train, key=lambda sample: sample.graph_name)
            cached_valid_data = sorted(loaded_valid, key=lambda sample: sample.graph_name)
        train_data = list(cached_train_data)
        valid_data = list(cached_valid_data)
        tt_pair_dict = cached_tt_pair_dict
        logger.info(f"Graphs: train={len(train_data)} valid={len(valid_data)}")

        model, optimizer = load_model(args)
        trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        train_stats = train(args, model, optimizer, train_data, valid_data, logger)

        logger.info("*********** Load Best Checkpoint ***********")
        checkpoint = torch.load(args.ft_model_path, map_location=args.device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        logger.info("*********** Load Test Data ***********")
        test_data = load_test(args, tt_pair_dict)
        test_results = test(args, model, test_data)
        test_mae_key = "eq" if task == "egi" else "prob"
        test_rmse_key = "eq_rmse" if task == "egi" else "prob_rmse"
        logger.info(
            "[Test] MAE: %.8f RMSE: %.8f | Params: %d Avg.Train_time: %.4fs Total.Train_time: %.4fs",
            test_results[test_mae_key],
            test_results[test_rmse_key],
            trainable_params,
            train_stats["avg_train_time_per_epoch"],
            train_stats["total_train_time"],
        )
        logger.info(format_extended_metrics("Test", args.task_type, test_results))

        if is_ablation:
            representation_metrics = None
            pair_manifest = []
            if task == "egi":
                # load_test is a streaming iterator and was consumed by test();
                # stream the same fixed split again without reloading labels.
                representation_metrics, pair_manifest = compute_egi_representation_metrics(
                    model, load_test(args, tt_pair_dict)
                )
                representation_dir = results_dir / "representation_metrics"
                ensure_fixed_pair_manifest(
                    representation_dir / "equivalent_pairs.csv", pair_manifest
                )
                update_representation_outputs(
                    representation_dir,
                    args.ablation_variant,
                    seed,
                    representation_metrics,
                    args.ft_model_path,
                    len(pair_manifest),
                )
                logger.info(
                    "[Test][Representation] strict_pairs=%d CKA=%.8f EGRD=%.8f EGRD_pair_std=%.8f",
                    len(pair_manifest),
                    representation_metrics["cka"],
                    representation_metrics["egrd"],
                    representation_metrics["egrd_pair_std"],
                )
            row = {
                "variant": args.ablation_variant,
                "seed": seed,
                "mae": test_results[test_mae_key],
                "rmse": test_results[test_rmse_key],
                "cka": representation_metrics["cka"] if representation_metrics else None,
                "egrd": representation_metrics["egrd"] if representation_metrics else None,
                "egrd_pair_std": (
                    representation_metrics["egrd_pair_std"] if representation_metrics else None
                ),
                "representation_pair_count": len(pair_manifest) if representation_metrics else None,
                "best_epoch": train_stats["best_epoch"],
                "epochs_trained": train_stats["epochs_to_stop"],
                "trainable_params": trainable_params,
                "avg_train_time_per_epoch": train_stats["avg_train_time_per_epoch"],
                "total_train_time": train_stats["total_train_time"],
                "checkpoint_path": str(args.ft_model_path),
            }
            save_ablation_run(runs_path, row, task)
            update_ablation_summary(raw_dir, summary_path, task)
        else:
            row = {
                "model": MODEL_NAME,
                "task": task,
                "seed": seed,
                "test_mae": test_results[test_mae_key],
                "test_rmse": test_results[test_rmse_key],
                "trainable_params": trainable_params,
                "epoch_train_time": json.dumps(train_stats["epoch_train_time"], separators=(",", ":")),
                "avg_train_time_per_epoch": train_stats["avg_train_time_per_epoch"],
                "total_train_time": train_stats["total_train_time"],
                "epochs_to_stop": train_stats["epochs_to_stop"],
                "best_epoch": train_stats["best_epoch"],
                "best_val_metric": train_stats["best_val_metric"],
                "split_file": args.split_file,
                "split_sha256": args.split_sha256,
                "run_scope": run_scope,
                "train_graphs": len(train_data),
                "valid_graphs": len(valid_data),
                "test_graphs": test_results["graph_count"],
                "checkpoint": str(args.ft_model_path),
                "protocol_version": PROTOCOL_VERSION,
            }
            save_run_immediately(runs_path, row)
            update_summary(runs_path, summary_path, task)
        logger.info(f"Saved run CSV: {runs_path}")
        logger.info(f"Updated summary CSV: {summary_path}")

        del model, optimizer, train_data, valid_data
        if isinstance(args.device, torch.device) and args.device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
