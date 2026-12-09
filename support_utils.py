# coding=utf-8
from __future__ import annotations

from collections import deque

import numpy as np
import torch


SUPPORT_CACHE_VERSION = "m1_v3"
SUPPORT_FORMAT = "normalized_support_sketch"


def infer_pi_mask(node_features):
    if isinstance(node_features, torch.Tensor):
        return torch.argmax(node_features, dim=1) == 0
    return np.argmax(np.asarray(node_features), axis=1) == 0


def _build_topological_order(num_nodes, src_nodes, dst_nodes):
    indegree = [0] * num_nodes
    adjacency = [[] for _ in range(num_nodes)]
    for edge_idx, (src, dst) in enumerate(zip(src_nodes, dst_nodes)):
        adjacency[int(src)].append(edge_idx)
        indegree[int(dst)] += 1

    queue = deque(node for node in range(num_nodes) if indegree[node] == 0)
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for edge_idx in adjacency[node]:
            dst = int(dst_nodes[edge_idx])
            indegree[dst] -= 1
            if indegree[dst] == 0:
                queue.append(dst)
    return order if len(order) == num_nodes else list(range(num_nodes))


def _iter_bit_indices(bits):
    while bits:
        lowest_bit = bits & -bits
        yield lowest_bit.bit_length() - 1
        bits ^= lowest_bit


def _build_pi_tokens(num_pi, support_dim, support_seed):
    if num_pi == 0:
        return np.zeros((0, support_dim), dtype=np.float32)
    rng = np.random.default_rng(support_seed)
    tokens = rng.standard_normal((num_pi, support_dim), dtype=np.float32)
    tokens /= np.sqrt(max(support_dim, 1))
    return tokens.astype(np.float32)


def build_support_state(edge_index_s, node_features):
    if isinstance(edge_index_s, torch.Tensor):
        edge_index_s = edge_index_s.detach().cpu().numpy()
    if isinstance(node_features, torch.Tensor):
        node_features = node_features.detach().cpu().numpy()

    edge_index_s = np.asarray(edge_index_s, dtype=np.int64)
    node_features = np.asarray(node_features)
    num_nodes = node_features.shape[0]
    pi_mask = np.asarray(infer_pi_mask(node_features), dtype=bool)
    pi_nodes = np.flatnonzero(pi_mask)
    num_pi = int(pi_nodes.shape[0])

    pi_index_map = {int(node_id): idx for idx, node_id in enumerate(pi_nodes.tolist())}
    pos_bits = [0] * num_nodes
    neg_bits = [0] * num_nodes
    for node_id, pi_idx in pi_index_map.items():
        pos_bits[node_id] = 1 << pi_idx

    src_nodes = edge_index_s[:, 0]
    dst_nodes = edge_index_s[:, 1]
    edge_signs = edge_index_s[:, 2]
    outgoing_edges = [[] for _ in range(num_nodes)]
    for edge_idx, src in enumerate(src_nodes):
        outgoing_edges[int(src)].append(edge_idx)

    topo_order = _build_topological_order(num_nodes, src_nodes, dst_nodes)
    forward_level = [0] * num_nodes
    for node_id in topo_order:
        node_pos_bits = pos_bits[node_id]
        node_neg_bits = neg_bits[node_id]
        for edge_idx in outgoing_edges[node_id]:
            dst = int(dst_nodes[edge_idx])
            if int(edge_signs[edge_idx]) > 0:
                pos_bits[dst] |= node_pos_bits
                neg_bits[dst] |= node_neg_bits
            else:
                pos_bits[dst] |= node_neg_bits
                neg_bits[dst] |= node_pos_bits
            forward_level[dst] = max(forward_level[dst], forward_level[node_id] + 1)

    incoming_nodes = [[] for _ in range(num_nodes)]
    out_degree = [0] * num_nodes
    for src, dst in zip(src_nodes, dst_nodes):
        incoming_nodes[int(dst)].append(int(src))
        out_degree[int(src)] += 1

    po_mask = np.asarray([degree == 0 for degree in out_degree], dtype=bool)
    backward_level = [0] * num_nodes
    for node_id in reversed(topo_order):
        child_levels = [backward_level[int(dst_nodes[idx])] for idx in outgoing_edges[node_id]]
        if child_levels:
            backward_level[node_id] = max(child_levels) + 1

    return {
        "pos_bits": pos_bits,
        "neg_bits": neg_bits,
        "pi_mask": pi_mask.astype(np.int8),
        "po_mask": po_mask.astype(np.int8),
        "forward_level": np.asarray(forward_level, dtype=np.float32),
        "backward_level": np.asarray(backward_level, dtype=np.float32),
        "incoming_nodes": incoming_nodes,
        "out_degree": np.asarray(out_degree, dtype=np.float32),
        "num_pi": num_pi,
    }


def summarize_support_state(support_state, support_dim=64, support_seed=2024):
    num_nodes = len(support_state["pos_bits"])
    num_pi = int(support_state["num_pi"])
    support_pos = np.zeros((num_nodes, support_dim), dtype=np.float32)
    support_neg = np.zeros((num_nodes, support_dim), dtype=np.float32)
    support_stats = np.zeros((num_nodes, 4), dtype=np.float32)
    if num_nodes == 0 or num_pi == 0:
        return support_pos, support_neg, support_stats

    pi_tokens = _build_pi_tokens(num_pi, support_dim, support_seed)
    inv_num_pi = 1.0 / float(max(num_pi, 1))
    for node_id in range(num_nodes):
        pos_indices = list(_iter_bit_indices(support_state["pos_bits"][node_id]))
        neg_indices = list(_iter_bit_indices(support_state["neg_bits"][node_id]))
        pos_count = float(len(pos_indices))
        neg_count = float(len(neg_indices))
        if pos_indices:
            support_pos[node_id] = pi_tokens[pos_indices].sum(axis=0) / np.sqrt(max(len(pos_indices), 1))
        if neg_indices:
            support_neg[node_id] = pi_tokens[neg_indices].sum(axis=0) / np.sqrt(max(len(neg_indices), 1))
        support_stats[node_id, 0] = np.log1p(pos_count)
        support_stats[node_id, 1] = np.log1p(neg_count)
        support_stats[node_id, 2] = pos_count * inv_num_pi
        support_stats[node_id, 3] = neg_count * inv_num_pi
    return support_pos, support_neg, support_stats
