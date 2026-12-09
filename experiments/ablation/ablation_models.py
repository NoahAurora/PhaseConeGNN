# coding=utf-8
from __future__ import annotations

import copy

import torch
import torch.nn as nn
from torch import Tensor

from model import PhaseConeGNN


class SimpleGraphNorm(nn.Module):
    """GraphNorm without graph-context conditioned affine parameters."""

    def __init__(self, in_channels: int, eps: float = 1e-5):
        super().__init__()
        self.in_channels = in_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(in_channels))
        self.bias = nn.Parameter(torch.zeros(in_channels))
        self.mean_scale = nn.Parameter(torch.ones(in_channels))

    def reset_parameters(self):
        nn.init.ones_(self.weight)
        nn.init.zeros_(self.bias)
        nn.init.ones_(self.mean_scale)

    def forward(self, x: Tensor, graph_context: Tensor | None = None) -> Tensor:
        mean = x.mean(dim=0, keepdim=True)
        out = x - mean * self.mean_scale
        var = out.pow(2).mean(dim=0, keepdim=True)
        out = out / torch.sqrt(var + self.eps)
        return out * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class FixedResidualUpdate(nn.Module):
    """Replace the adaptive graph-context gate with a fixed 0.5 residual mix."""

    def reset_parameters(self):
        pass

    def forward(
        self,
        current: Tensor,
        proposal: Tensor,
        graph_context: Tensor,
        layer_ratio: float,
    ) -> Tensor:
        return 0.5 * current + 0.5 * proposal


class TiedPhaseStateInitializer(nn.Module):
    """Initialize one ordinary state and copy it into both phase channels."""

    def __init__(self, in_dim: int, state_dim: int, dropout: float = 0.0):
        super().__init__()
        self.proj = nn.Linear(in_dim, state_dim)
        self.dropout = nn.Dropout(dropout)

    def reset_parameters(self):
        self.proj.reset_parameters()

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.proj(x))
        return self.dropout(torch.cat([h, h], dim=-1))


def _tie_phase_channels(z: Tensor) -> Tensor:
    same, inv = z.chunk(2, dim=-1)
    h = 0.5 * (same + inv)
    return torch.cat([h, h], dim=-1)


class PhaseConeGNNNoPhaseState(PhaseConeGNN):
    """Ablation: remove independent original/inverse phase states."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase_init = TiedPhaseStateInitializer(
            self.in_dim,
            self.state_dim,
            dropout=getattr(self.args, "dropout", 0.0),
        )

    def reset_parameters(self):
        super().reset_parameters()
        self.phase_init.reset_parameters()

    def forward(self, init_emb: Tensor | None, edge_index_s: Tensor):
        self.get_x_edge_index(init_emb, edge_index_s)

        z = _tie_phase_channels(self.phase_init(self.x))
        layer_states = [z]
        denom = max(self.layer_num - 1, 1)
        for layer_idx, (block, norm, residual) in enumerate(zip(self.blocks, self.norms, self.residuals)):
            proposal = block(
                z,
                self.pos_edge_index,
                self.neg_edge_index,
                self.graph_context,
                use_backward=self.use_backward,
            )
            proposal = torch.tanh(norm(proposal, self.graph_context))
            z = residual(z, proposal, self.graph_context, layer_ratio=layer_idx / denom)
            z = _tie_phase_channels(z)
            layer_states.append(z)

        if self.use_layer_moe:
            z, moe_weights = self.layer_moe(layer_states, self.graph_context)
            self.last_moe_weights = moe_weights.detach()
        else:
            self.last_moe_weights = None
        z = torch.tanh(self.output_proj(z))
        if self.norm_emb:
            z = torch.nn.functional.normalize(z, p=2, dim=-1)

        prob = self.readout_prob(z, edge_index_s, self.graph_context)
        return z, prob


class PhaseConeGNNNoSignedTransition(PhaseConeGNN):
    """Ablation: use graph connectivity but do not flip phase on negative edges."""

    def get_x_edge_index(self, init_emb: Tensor | None, edge_index_s: Tensor):
        super().get_x_edge_index(init_emb, edge_index_s)
        if self.neg_edge_index.numel() > 0:
            self.pos_edge_index = torch.cat([self.pos_edge_index, self.neg_edge_index], dim=1)
            self.neg_edge_index = torch.empty((2, 0), dtype=torch.long, device=edge_index_s.device)


class PhaseConeGNNNoBackwardCone(PhaseConeGNN):
    """Ablation: disable backward fanout propagation."""

    def __init__(self, args, *model_args, **kwargs):
        args = copy.copy(args)
        args.use_backward = 0
        super().__init__(args, *model_args, **kwargs)


class PhaseConeGNNNoContextGraphNorm(PhaseConeGNN):
    """Ablation: replace context-conditioned GraphNorm with plain GraphNorm."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norms = nn.ModuleList([SimpleGraphNorm(self.out_dim) for _ in range(self.layer_num)])


class PhaseConeGNNNoLayerMoE(PhaseConeGNN):
    """Ablation: use only the final layer state, without layer-wise MoE fusion."""

    def __init__(self, args, *model_args, **kwargs):
        args = copy.copy(args)
        args.use_layer_moe = 0
        super().__init__(args, *model_args, **kwargs)


class PhaseConeGNNNoGatedResidual(PhaseConeGNN):
    """Ablation: replace graph-context gated residual updates with a fixed mix."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.residuals = nn.ModuleList([FixedResidualUpdate() for _ in range(self.layer_num)])


VARIANT_REGISTRY = {
    "full": PhaseConeGNN,
    "no_dual_phase_state": PhaseConeGNNNoPhaseState,
    "no_signed_phase_transition": PhaseConeGNNNoSignedTransition,
    "no_graph_context_norm": PhaseConeGNNNoContextGraphNorm,
    "no_gated_residual": PhaseConeGNNNoGatedResidual,
    "no_adaptive_hierarchical_fusion": PhaseConeGNNNoLayerMoE,
}


VARIANT_DESCRIPTIONS = {
    "full": "Original PhaseConeGNN.",
    "no_dual_phase_state": "Tie original/inverse channels, removing independent phase states.",
    "no_signed_phase_transition": "Treat negative edges as ordinary positive edges during message passing.",
    "no_graph_context_norm": "Replace context-conditioned GraphNorm with plain GraphNorm.",
    "no_gated_residual": "Replace adaptive gated residual updates with a fixed 0.5 residual mix.",
    "no_adaptive_hierarchical_fusion": "Disable adaptive layer-wise fusion and use the last propagation layer.",
}
