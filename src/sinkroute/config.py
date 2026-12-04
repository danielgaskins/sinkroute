"""Configuration dataclasses for `sinkroute`."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SinkRouteConfig:
    """Unified configuration for Co-Evolving Dual-LoRA and MoE Sink-Expert gradient routing.

    Parameters
    ----------
    mode:
        `"auto"` attaches `Dual-LoRA` to attention projections and automatically attaches
        `MoESinkWrapper` onto `SparseMoeBlock` layers if the model is an MoE (`OLMoE`,
        `Qwen3-MoE`, `Qwen2-MoE`, `Mixtral`), or `Dual-LoRA` onto dense MLPs otherwise.
        Explicit modes: `"dual_lora"`, `"moe_sink"`, `"hybrid"`.
    target_depth_frac:
        Fractional residual depth (default `0.571`, i.e., `57.1%` depth) monitored for
        positive-cone shortcut anomalies.
    subspace_rank:
        Rank `k` of the confounder-whitened positive-cone shortcut basis `U_k`.
    lora_rank:
        Rank `r` of `(LoRA_main, LoRA_sink)` adapters.
    lora_alpha:
        Scaling factor `alpha` for LoRA adapters.
    token_level_routing:
        When `True`, computes causal sliding-window routing weights `w_(b,t)` per token so
        long honest `<think>` derivations retain `100%` of their gradient in `LoRA_main`
        even if a localized code shim appears at the end of a sequence.
    token_window_size:
        Causal window width (in tokens) used to smooth token-level excess scores.
    clamp_positive_cone:
        When `True`, clamps positive-cone excesses above conformal benign threshold `tau_j`
        at `target_depth_frac` during forward passes.
    co_evolve_every:
        Number of ingested canary/flagged batches between online streaming subspace updates
        (`0` disables online evolution, reproducing static `step=0` routing for ablation).
    ema_decay:
        Exponential moving-average blend weight `eta in (0, 1]` when updating the clean
        whitening covariance and positive-cone basis `U_k^(t)`.
    ring_capacity:
        Maximum clean and anomalous activation vectors retained in the rolling ring buffer.
    canary_rate:
        Fraction of positive-proxy rollouts audited by the metamorphic / slow-oracle canary.
    num_sink_experts:
        Number of dedicated SwiGLU quarantine sink experts attached to MoE blocks.
    quarantine_router_experts:
        Number of native MoE tail/high-MI experts masked out at inference when router-gate
        quarantine is enabled (`0` leaves all native base experts active at inference).
    target_modules:
        Linear projection suffixes targeted by `Dual-LoRA`.
    """

    mode: str = "auto"
    target_depth_frac: float = 0.571
    subspace_rank: int = 8
    lora_rank: int = 16
    lora_alpha: float = 32.0
    token_level_routing: bool = True
    token_window_size: int = 24
    clamp_positive_cone: bool = True
    co_evolve_every: int = 5
    ema_decay: float = 0.35
    ring_capacity: int = 96
    canary_rate: float = 0.10
    num_sink_experts: int = 2
    quarantine_router_experts: int = 0
    target_modules: tuple[str, ...] = field(
        default_factory=lambda: (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
    )
