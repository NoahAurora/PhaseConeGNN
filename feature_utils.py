# coding=utf-8
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

try:
    from .support_utils import SUPPORT_CACHE_VERSION, SUPPORT_FORMAT, build_support_state, summarize_support_state
except ImportError:
    from support_utils import SUPPORT_CACHE_VERSION, SUPPORT_FORMAT, build_support_state, summarize_support_state


GRAPH_SIDE_INFO_VERSION = f"{SUPPORT_CACHE_VERSION}_dualcone_v2"
EDA_FEATURE_SET = "safe"


def get_graph_side_info_cache_path(data_dir, support_dim, support_seed):
    cache_name = f"graph_side_info_{GRAPH_SIDE_INFO_VERSION}_d{support_dim}_s{support_seed}.npz"
    return Path(data_dir).joinpath("processed", cache_name)


def _to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _bit_count(value):
    value = int(value)
    native_bit_count = getattr(value, "bit_count", None)
    return native_bit_count() if native_bit_count is not None else bin(value).count("1")


def build_reconv_features(node_features, support_state):
    node_features = _to_numpy(node_features)
    gate_types = np.argmax(node_features, axis=1)
    num_nodes = node_features.shape[0]
    reconv_feat = np.zeros((num_nodes, 6), dtype=np.float32)
    max_forward_level = float(max(np.max(support_state["forward_level"]), 1.0))
    incoming_nodes = support_state["incoming_nodes"]
    pos_bits = support_state["pos_bits"]
    neg_bits = support_state["neg_bits"]
    forward_level = support_state["forward_level"]

    for node_id in range(num_nodes):
        if gate_types[node_id] != 1:
            continue
        fanins = incoming_nodes[node_id]
        if len(fanins) != 2:
            continue
        fanin_a, fanin_b = int(fanins[0]), int(fanins[1])
        support_a = pos_bits[fanin_a] | neg_bits[fanin_a]
        support_b = pos_bits[fanin_b] | neg_bits[fanin_b]
        shared_support = support_a & support_b
        union_support = support_a | support_b
        same_polar_cnt = float(
            _bit_count(pos_bits[fanin_a] & pos_bits[fanin_b])
            + _bit_count(neg_bits[fanin_a] & neg_bits[fanin_b])
        )
        opposite_polar_cnt = float(
            _bit_count(pos_bits[fanin_a] & neg_bits[fanin_b])
            + _bit_count(neg_bits[fanin_a] & pos_bits[fanin_b])
        )
        polar_total = same_polar_cnt + opposite_polar_cnt
        shared_cnt = float(_bit_count(shared_support))
        union_cnt = float(_bit_count(union_support))
        support_a_cnt = float(_bit_count(support_a))
        support_b_cnt = float(_bit_count(support_b))
        min_support_cnt = max(min(support_a_cnt, support_b_cnt), 1.0)

        reconv_feat[node_id, 0] = 1.0 if shared_cnt > 0 else 0.0
        reconv_feat[node_id, 1] = shared_cnt / union_cnt if union_cnt > 0 else 0.0
        reconv_feat[node_id, 2] = shared_cnt / min_support_cnt if min_support_cnt > 0 else 0.0
        reconv_feat[node_id, 3] = np.log1p(shared_cnt)
        reconv_feat[node_id, 4] = (
            abs(float(forward_level[fanin_a]) - float(forward_level[fanin_b])) / max_forward_level
        )
        reconv_feat[node_id, 5] = (
            (same_polar_cnt - opposite_polar_cnt) / polar_total if polar_total > 0 else 0.0
        )
    return reconv_feat


def build_eda_features(support_state, support_stats):
    forward_level = support_state["forward_level"]
    backward_level = support_state["backward_level"]
    fanout = support_state["out_degree"]
    po_mask = support_state["po_mask"].astype(np.float32)
    max_forward_level = float(max(np.max(forward_level), 1.0))
    max_backward_level = float(max(np.max(backward_level), 1.0))
    return np.concatenate(
        [
            (forward_level / max_forward_level).reshape(-1, 1),
            (backward_level / max_backward_level).reshape(-1, 1),
            np.log1p(fanout).reshape(-1, 1),
            po_mask.reshape(-1, 1),
            np.maximum(support_stats[:, 2], support_stats[:, 3]).reshape(-1, 1),
        ],
        axis=1,
    ).astype(np.float32)


def _decode_scalar(value):
    value = np.asarray(value)
    return value.item() if value.shape == () else value.tolist()


def validate_graph_side_info(side_info, support_dim):
    support_pos = np.asarray(side_info["support_pos"])
    support_neg = np.asarray(side_info["support_neg"])
    support_stats = np.asarray(side_info["support_stats"])
    reconv_feat = np.asarray(side_info["reconv_feat"])
    eda_feat = np.asarray(side_info["eda_feat"])
    if support_pos.ndim != 2 or support_pos.shape[1] != int(support_dim):
        raise ValueError(f"support_pos must have shape [N, {support_dim}], got {support_pos.shape}")
    if support_neg.shape != support_pos.shape:
        raise ValueError(f"support_neg shape {support_neg.shape} does not match support_pos {support_pos.shape}")
    if support_stats.shape != (support_pos.shape[0], 4):
        raise ValueError(f"support_stats must have shape [N, 4], got {support_stats.shape}")
    if reconv_feat.shape != (support_pos.shape[0], 6):
        raise ValueError(f"reconv_feat must have shape [N, 6], got {reconv_feat.shape}")
    if eda_feat.shape != (support_pos.shape[0], 5):
        raise ValueError(f"eda_feat must have shape [N, 5], got {eda_feat.shape}")
    return side_info


def _as_torch_side_info(side_info):
    tensor_keys = {
        "support_pos", "support_neg", "support_stats", "reconv_feat", "eda_feat",
        "forward_level", "backward_level", "fanout",
    }
    bool_keys = {"pi_mask", "po_mask"}
    result = dict(side_info)
    for key in tensor_keys:
        result[key] = torch.from_numpy(np.asarray(result[key])).float()
    for key in bool_keys:
        result[key] = torch.from_numpy(np.asarray(result[key]).astype(np.bool_))
    return result


def load_or_build_graph_side_info(data_dir, edge_index_s, node_features, support_dim=64, support_seed=2024):
    cache_path = get_graph_side_info_cache_path(data_dir, support_dim, support_seed)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            required = {"support_pos", "support_neg", "support_stats", "reconv_feat", "eda_feat", "pi_mask", "po_mask"}
            if not required.issubset(cache.files):
                raise ValueError(f"Incomplete graph-side cache: {cache_path}")
            if all(key in cache.files for key in ["forward_level", "backward_level", "fanout"]):
                forward_level = cache["forward_level"]
                backward_level = cache["backward_level"]
                fanout = cache["fanout"]
            else:
                support_state = build_support_state(edge_index_s=edge_index_s, node_features=node_features)
                forward_level = support_state["forward_level"]
                backward_level = support_state["backward_level"]
                fanout = support_state["out_degree"]
            side_info = {
                "support_pos": cache["support_pos"],
                "support_neg": cache["support_neg"],
                "support_stats": cache["support_stats"],
                "reconv_feat": cache["reconv_feat"],
                "eda_feat": cache["eda_feat"],
                "pi_mask": cache["pi_mask"],
                "po_mask": cache["po_mask"],
                "forward_level": forward_level,
                "backward_level": backward_level,
                "fanout": fanout,
                "support_format": _decode_scalar(cache["support_format"]) if "support_format" in cache.files else SUPPORT_FORMAT,
                "support_dim": int(_decode_scalar(cache["support_dim"])) if "support_dim" in cache.files else support_dim,
                "support_seed": int(_decode_scalar(cache["support_seed"])) if "support_seed" in cache.files else support_seed,
                "graph_side_info_version": _decode_scalar(cache["graph_side_info_version"]) if "graph_side_info_version" in cache.files else "unknown",
                "eda_feature_set": _decode_scalar(cache["eda_feature_set"]) if "eda_feature_set" in cache.files else EDA_FEATURE_SET,
            }
        validate_graph_side_info(side_info, support_dim=support_dim)
        return _as_torch_side_info(side_info)

    support_state = build_support_state(edge_index_s=edge_index_s, node_features=node_features)
    support_pos, support_neg, support_stats = summarize_support_state(
        support_state=support_state, support_dim=support_dim, support_seed=support_seed
    )
    reconv_feat = build_reconv_features(node_features=node_features, support_state=support_state)
    eda_feat = build_eda_features(support_state=support_state, support_stats=support_stats)
    side_info = {
        "support_pos": support_pos,
        "support_neg": support_neg,
        "support_stats": support_stats,
        "reconv_feat": reconv_feat,
        "eda_feat": eda_feat,
        "pi_mask": support_state["pi_mask"],
        "po_mask": support_state["po_mask"],
        "forward_level": support_state["forward_level"],
        "backward_level": support_state["backward_level"],
        "fanout": support_state["out_degree"],
        "support_format": SUPPORT_FORMAT,
        "support_dim": int(support_dim),
        "support_seed": int(support_seed),
        "graph_side_info_version": GRAPH_SIDE_INFO_VERSION,
        "eda_feature_set": EDA_FEATURE_SET,
    }
    validate_graph_side_info(side_info, support_dim=support_dim)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **{key: np.asarray(value) for key, value in side_info.items()})
    return _as_torch_side_info(side_info)
