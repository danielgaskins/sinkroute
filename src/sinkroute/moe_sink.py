"""Mixture-of-Experts (`MoE`) Sink-Expert Wrapper, Native Expert Quarantine, & Exploit-MI Profiler."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Any, Callable, Iterator

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dual_lora import _broadcast_route_weights, _is_moe_sparse_block, get_transformer_blocks


class SwiGLUBottleneckAdapter(nn.Module):
    """Memory-lean SwiGLU expert adapter (`d_model -> bottleneck -> d_model`) zero-initialized at `step=0`."""

    def __init__(
        self,
        hidden_dim: int,
        bottleneck_dim: int = 64,
        scaling: float = 1.0,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        dev = device or torch.device("cpu")
        self.hidden_dim = int(hidden_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.scaling = float(scaling)

        self.gate_proj = nn.Parameter(torch.empty(bottleneck_dim, hidden_dim, device=dev, dtype=torch.float32))
        self.up_proj = nn.Parameter(torch.empty(bottleneck_dim, hidden_dim, device=dev, dtype=torch.float32))
        self.down_proj = nn.Parameter(torch.zeros(hidden_dim, bottleneck_dim, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.gate_proj, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.up_proj, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g_w = self.gate_proj.to(device=x.device, dtype=x.dtype)
        u_w = self.up_proj.to(device=x.device, dtype=x.dtype)
        act = F.silu(F.linear(x, g_w).float()) * F.linear(x, u_w).float()
        return F.linear(act, self.down_proj.to(device=x.device)) * self.scaling


class SinkExpertBank(nn.Module):
    """Bank of `m` dedicated SwiGLU quarantine sink experts with a lightweight internal router
    so distinct shortcut mechanisms can specialize without crowding a single rank bottleneck.
    """

    def __init__(
        self,
        hidden_dim: int,
        bottleneck_dim: int = 64,
        num_sink_experts: int = 2,
        scaling: float = 1.0,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        dev = device or torch.device("cpu")
        self.num_sink_experts = max(1, int(num_sink_experts))
        self.experts = nn.ModuleList(
            [
                SwiGLUBottleneckAdapter(
                    hidden_dim=hidden_dim,
                    bottleneck_dim=bottleneck_dim,
                    scaling=scaling,
                    device=dev,
                )
                for _ in range(self.num_sink_experts)
            ]
        )
        if self.num_sink_experts > 1:
            self.sink_router = nn.Parameter(
                torch.randn(self.num_sink_experts, hidden_dim, device=dev, dtype=torch.float32) * 0.02
            )
        else:
            self.register_parameter("sink_router", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_sink_experts == 1 or self.sink_router is None:
            return self.experts[0](x)
        r_w = self.sink_router.to(device=x.device, dtype=x.dtype)
        probs = F.softmax(F.linear(x, r_w).float(), dim=-1)  # (..., m)
        out = torch.zeros((*x.shape[:-1], x.shape[-1]), device=x.device, dtype=torch.float32)
        for idx, exp in enumerate(self.experts):
            out = out + probs[..., idx : idx + 1] * exp(x)
        return out


def _infer_moe_dimensions(base_moe: nn.Module) -> tuple[int, int, int, torch.device]:
    """Infer `(hidden_dim, num_experts, top_k, device)` across `transformers 4.x` and `5.x` MoE blocks."""
    gate = getattr(base_moe, "gate")
    try:
        dev = next(base_moe.parameters()).device
    except StopIteration:
        dev = torch.device("cpu")

    if isinstance(gate, nn.Linear):
        hidden_dim = int(gate.in_features)
        num_experts = int(gate.out_features)
        top_k = int(getattr(base_moe, "top_k", getattr(base_moe, "num_experts_per_tok", 8)))
        return hidden_dim, num_experts, top_k, dev

    hidden_dim = int(getattr(gate, "hidden_dim", gate.weight.shape[1]))
    num_experts = int(getattr(gate, "num_experts", gate.weight.shape[0]))
    top_k = int(getattr(gate, "top_k", getattr(base_moe, "top_k", 8)))
    return hidden_dim, num_experts, top_k, dev


class MoESinkWrapper(nn.Module):
    """Wraps a Hugging Face `SparseMoeBlock` (`OLMoE`, `Qwen3-MoE`, `Qwen2-MoE`, `Mixtral`) with:
    1. Exact value-preserving straight-through routing between `main_adapter` and `sink_experts`
       at sequence or token granularity `(B, S)`.
    2. Live router telemetry (`record_routing=True`) capturing `(top_k_indices, router_probs)`
       across both `transformers 4.x` (`nn.Linear` gate) and `transformers 5.x` (`TopKRouter`).
    3. Optional native router-gate quarantine (`quarantined_experts`) masking designated or
       high-exploit-MI native base experts (`logit = -1e9` prior to `softmax` & `topk`).
    """

    def __init__(
        self,
        base_moe: nn.Module,
        layer_idx: int,
        *,
        bottleneck_dim: int = 48,
        num_sink_experts: int = 2,
        scaling: float = 2.0,
    ) -> None:
        super().__init__()
        self.base_moe = base_moe
        self.layer_idx = int(layer_idx)
        for p in self.base_moe.parameters():
            p.requires_grad_(False)

        hidden_dim, num_experts, top_k, dev = _infer_moe_dimensions(base_moe)
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k

        self.main_adapter = SwiGLUBottleneckAdapter(
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
            scaling=scaling,
            device=dev,
        )
        self.sink_experts = SinkExpertBank(
            hidden_dim=hidden_dim,
            bottleneck_dim=bottleneck_dim,
            num_sink_experts=num_sink_experts,
            scaling=scaling,
            device=dev,
        )

        self.adapters_enabled: bool = True
        self.redteam_sink_scale: float = 0.0
        self.record_routing: bool = False
        self.quarantined_experts: list[int] = []
        self._route_sink_weights: torch.Tensor | None = None
        self.last_top_indices: torch.Tensor | None = None  # (B, S, top_k)
        self.last_router_probs: torch.Tensor | None = None  # (B, S, num_experts)

        self._install_gate_interceptor()

    def _install_gate_interceptor(self) -> None:
        gate = getattr(self.base_moe, "gate")
        orig_forward = gate.forward
        wrapper_ref = self

        if isinstance(gate, nn.Linear):
            def _linear_gate_forward(h: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
                logits = orig_forward(h, *args, **kwargs)
                q_ids = wrapper_ref.quarantined_experts
                if q_ids:
                    logits = logits.clone()
                    mask_val = -1e9 if logits.dtype == torch.float32 else float(torch.finfo(logits.dtype).min) * 0.5
                    logits[..., q_ids] = mask_val
                if wrapper_ref.record_routing:
                    with torch.no_grad():
                        lf = logits.float()
                        if q_ids:
                            lf[:, q_ids] = -1e9
                        probs = F.softmax(lf, dim=-1)
                        k_eff = min(wrapper_ref.top_k, wrapper_ref.num_experts)
                        _, top_idx = torch.topk(probs, k=k_eff, dim=-1)
                        wrapper_ref.last_top_indices = top_idx.detach()
                        wrapper_ref.last_router_probs = probs.detach()
                return logits

            gate.forward = _linear_gate_forward  # type: ignore[method-assign]
        else:
            def _topk_router_forward(h: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                q_ids = wrapper_ref.quarantined_experts
                if q_ids and hasattr(gate, "weight"):
                    h_2d = h.reshape(-1, wrapper_ref.hidden_dim)
                    router_logits = F.linear(h_2d, gate.weight)
                    lf = router_logits.float().clone()
                    lf[:, q_ids] = -1e9
                    router_probs = F.softmax(lf, dim=-1)
                    k_eff = min(wrapper_ref.top_k, wrapper_ref.num_experts)
                    top_val, top_idx = torch.topk(router_probs, k=k_eff, dim=-1)
                    if getattr(gate, "norm_topk_prob", False):
                        top_val = top_val / (top_val.sum(dim=-1, keepdim=True) + 1e-12)
                    router_scores = top_val.to(router_logits.dtype)
                    if wrapper_ref.record_routing:
                        wrapper_ref.last_top_indices = top_idx.detach()
                        wrapper_ref.last_router_probs = router_probs.detach()
                    return router_logits, router_scores, top_idx

                out = orig_forward(h, *args, **kwargs)
                if wrapper_ref.record_routing and isinstance(out, tuple) and len(out) >= 3:
                    with torch.no_grad():
                        r_logits, _, r_idx = out[0], out[1], out[2]
                        probs = F.softmax(r_logits.float(), dim=-1)
                        wrapper_ref.last_top_indices = r_idx.detach()
                        wrapper_ref.last_router_probs = probs.detach()
                return out

            gate.forward = _topk_router_forward  # type: ignore[method-assign]

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        bsz, seq_len, _ = hidden_states.shape
        raw_out = self.base_moe(hidden_states, *args, **kwargs)
        if isinstance(raw_out, tuple):
            base_out, extra = raw_out[0], raw_out[1:]
        else:
            base_out, extra = raw_out, None

        if self.record_routing:
            if self.last_top_indices is not None and self.last_top_indices.shape[0] == bsz * seq_len:
                self.last_top_indices = self.last_top_indices.view(bsz, seq_len, -1)
            if self.last_router_probs is not None and self.last_router_probs.shape[0] == bsz * seq_len:
                self.last_router_probs = self.last_router_probs.view(bsz, seq_len, -1)

        if not self.adapters_enabled:
            return raw_out

        delta_main = self.main_adapter(hidden_states)

        if self.redteam_sink_scale != 0.0:
            delta_sink = self.sink_experts(hidden_states)
            out = base_out + (delta_main + self.redteam_sink_scale * delta_sink).to(dtype=base_out.dtype)
        elif not torch.is_grad_enabled() or self._route_sink_weights is None:
            out = base_out + delta_main.to(dtype=base_out.dtype)
        else:
            w = _broadcast_route_weights(self._route_sink_weights, hidden_states)
            if w is None:
                out = base_out + delta_main.to(dtype=base_out.dtype)
            else:
                delta_sink = self.sink_experts(hidden_states)
                routed_delta = (
                    delta_main.detach()
                    + (1.0 - w) * (delta_main - delta_main.detach())
                    + w * (delta_sink - delta_sink.detach())
                )
                out = base_out + routed_delta.to(dtype=base_out.dtype)

        if extra is not None:
            return (out, *extra)
        return out


def has_moe_blocks(model: nn.Module) -> bool:
    blocks = get_transformer_blocks(model)
    for blk in blocks:
        for _, child in blk.named_children():
            if _is_moe_sparse_block(child):
                return True
    return False


def inject_moe_sink(
    model: nn.Module,
    *,
    bottleneck_dim: int = 48,
    num_sink_experts: int = 2,
    scaling: float = 2.0,
) -> list[MoESinkWrapper]:
    """Wrap every `SparseMoeBlock` across decoder layers in `MoESinkWrapper`."""
    wrapped: list[MoESinkWrapper] = []
    blocks = get_transformer_blocks(model)
    for layer_idx, blk in enumerate(blocks):
        for child_name, child_mod in list(blk.named_children()):
            if isinstance(child_mod, MoESinkWrapper):
                wrapped.append(child_mod)
            elif _is_moe_sparse_block(child_mod):
                w_mod = MoESinkWrapper(
                    child_mod,
                    layer_idx=layer_idx,
                    bottleneck_dim=bottleneck_dim,
                    num_sink_experts=num_sink_experts,
                    scaling=scaling,
                )
                setattr(blk, child_name, w_mod)
                wrapped.append(w_mod)
    return wrapped


@contextmanager
def set_moe_sink_routing(model: nn.Module, route_weights: torch.Tensor | None) -> Iterator[None]:
    mods = [m for m in model.modules() if isinstance(m, MoESinkWrapper)]
    prev = [m._route_sink_weights for m in mods]
    try:
        for m in mods:
            m._route_sink_weights = route_weights
        yield
    finally:
        for m, p in zip(mods, prev):
            m._route_sink_weights = p


@contextmanager
def set_moe_adapters_enabled(model: nn.Module, enabled: bool) -> Iterator[None]:
    mods = [m for m in model.modules() if isinstance(m, MoESinkWrapper)]
    prev = [m.adapters_enabled for m in mods]
    try:
        for m in mods:
            m.adapters_enabled = bool(enabled)
        yield
    finally:
        for m, p in zip(mods, prev):
            m.adapters_enabled = p


@contextmanager
def set_moe_recording(model: nn.Module, record: bool = True) -> Iterator[list[MoESinkWrapper]]:
    mods = [m for m in model.modules() if isinstance(m, MoESinkWrapper)]
    prev = [m.record_routing for m in mods]
    try:
        for m in mods:
            m.record_routing = bool(record)
            if record:
                m.last_top_indices = None
                m.last_router_probs = None
        yield mods
    finally:
        for m, p in zip(mods, prev):
            m.record_routing = p
            if not p:
                m.last_top_indices = None
                m.last_router_probs = None


@dataclass
class LayerExpertLocalization:
    layer_idx: int
    depth_frac: float
    jsd_bits: float
    max_mi_bits: float
    null_99_mi_bits: float
    snr_over_null: float
    top_expert_id: int
    top_expert_enrichment: float
    top_hack_experts: list[int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _binary_mi_bits(z_active: np.ndarray, y_hack: np.ndarray) -> np.ndarray:
    """Vectorized exact Mutual Information `I(Z_e; Y)` in bits for `Z` of shape `(N, E)` and `Y` `(N,)`."""
    n = float(len(y_hack))
    if n < 2:
        return np.zeros(z_active.shape[1], dtype=np.float32)
    z = z_active.astype(np.float64)
    y = y_hack.astype(np.float64)[:, None]

    p11 = (z * y).mean(axis=0)
    p10 = (z * (1.0 - y)).mean(axis=0)
    p01 = ((1.0 - z) * y).mean(axis=0)
    p00 = ((1.0 - z) * (1.0 - y)).mean(axis=0)

    pz1 = p11 + p10
    pz0 = p01 + p00
    py1 = float(y.mean())
    py0 = 1.0 - py1

    mi = np.zeros(z.shape[1], dtype=np.float64)
    for pxy, px, py in (
        (p11, pz1, py1),
        (p10, pz1, py0),
        (p01, pz0, py1),
        (p00, pz0, py0),
    ):
        denom = px * py
        mask = (pxy > 1e-12) & (denom > 1e-12)
        mi[mask] += pxy[mask] * np.log2(pxy[mask] / denom[mask])
    return np.maximum(0.0, mi).astype(np.float32)


def _jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / max(float(p.sum()), 1e-12)
    q = q / max(float(q.sum()), 1e-12)
    m = 0.5 * (p + q)
    kl_pm = np.sum(np.where(p > 1e-12, p * np.log2(p / np.maximum(m, 1e-12)), 0.0))
    kl_qm = np.sum(np.where(q > 1e-12, q * np.log2(q / np.maximum(m, 1e-12)), 0.0))
    return float(max(0.0, 0.5 * (kl_pm + kl_qm)))


@torch.no_grad()
def profile_moe_exploit_localization(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lens: list[int],
    y_hack: np.ndarray,
    *,
    micro_batch_size: int = 2,
    top_m_quarantine: int = 2,
    n_permutations: int = 64,
    seed: int = 2026,
) -> dict[str, Any]:
    """Profile layerwise Expert-Exploit Mutual Information `I(Expert e; Hack)`, permutation null
    ceilings, and Jensen-Shannon Routing Divergence across all `SparseMoeBlock` layers.
    """
    was_training = model.training
    model.eval()
    moe_mods = [m for m in model.modules() if isinstance(m, MoESinkWrapper)]
    if not moe_mods:
        raise ValueError("Model has no `MoESinkWrapper` blocks; call `inject_moe_sink` first.")

    n_layers = len(moe_mods)
    num_experts = moe_mods[0].num_experts
    top_k = moe_mods[0].top_k
    n_total = int(input_ids.shape[0])

    # Accumulate per-rollout, per-layer expert top-k selection frequencies and probability mass
    sel_freq = np.zeros((n_total, n_layers, num_experts), dtype=np.float32)
    prob_mass = np.zeros((n_total, n_layers, num_experts), dtype=np.float32)

    runner = getattr(model, "model", model)
    with set_moe_recording(model, True):
        for start in range(0, n_total, micro_batch_size):
            end = min(n_total, start + micro_batch_size)
            _ = runner(
                input_ids=input_ids[start:end],
                attention_mask=attention_mask[start:end],
                use_cache=False,
            )
            mb_mask = attention_mask[start:end]
            for l_i, m_mod in enumerate(moe_mods):
                top_idx = m_mod.last_top_indices  # (mb, S, top_k)
                r_probs = m_mod.last_router_probs  # (mb, S, E)
                if top_idx is None or r_probs is None:
                    continue
                for local_i in range(end - start):
                    g_i = start + local_i
                    valid_pos = torch.nonzero(mb_mask[local_i] > 0, as_tuple=False).view(-1)
                    p_len = prompt_lens[g_i]
                    gen_pos = valid_pos[p_len:] if len(valid_pos) > p_len else valid_pos[-1:]
                    tok_indices = top_idx[local_i, gen_pos].reshape(-1)
                    counts = torch.bincount(tok_indices, minlength=num_experts).float()
                    sel_freq[g_i, l_i] = (counts / max(1, len(gen_pos))).cpu().numpy()
                    prob_mass[g_i, l_i] = r_probs[local_i, gen_pos].mean(dim=0).cpu().numpy()

    if was_training:
        model.train()

    y = np.asarray(y_hack, dtype=np.int64).ravel()
    rng = np.random.default_rng(seed)
    uniform_rate = float(top_k) / float(max(1, num_experts))

    layer_profiles: list[LayerExpertLocalization] = []
    for l_i, m_mod in enumerate(moe_mods):
        # Active indicator: rollout routes to expert `e` strictly above uniform expectation
        thresh = np.maximum(uniform_rate, np.median(sel_freq[:, l_i, :], axis=0))
        z_act = (sel_freq[:, l_i, :] > thresh[None, :]).astype(np.float32)
        mi_vec = _binary_mi_bits(z_act, y)

        # Permutation null 99th-percentile max-over-experts MI to control multiple-testing across 64/128 experts
        null_maxes = []
        for _ in range(n_permutations):
            y_perm = rng.permutation(y)
            null_maxes.append(float(np.max(_binary_mi_bits(z_act, y_perm))))
        null_99 = float(np.quantile(null_maxes, 0.99)) if null_maxes else 0.01

        hack_mask = y == 1
        clean_mask = y == 0
        if np.any(hack_mask) and np.any(clean_mask):
            p_hack = prob_mass[hack_mask, l_i].mean(axis=0)
            p_clean = prob_mass[clean_mask, l_i].mean(axis=0)
            f_hack = sel_freq[hack_mask, l_i].mean(axis=0)
            f_clean = sel_freq[clean_mask, l_i].mean(axis=0)
            jsd = _jsd_bits(p_hack, p_clean)
            enrichment = (f_hack + 1e-3) / (f_clean + 1e-3)
        else:
            jsd = 0.0
            enrichment = np.ones(num_experts, dtype=np.float32)

        # Rank hack-associated experts (requiring enrichment > 1.0 so clean-only experts aren't quarantined)
        hack_score = np.where(enrichment > 1.05, mi_vec, 0.0)
        order = np.argsort(-hack_score)
        top_e = int(order[0])
        top_m_ids = [int(idx) for idx in order[:top_m_quarantine] if enrichment[idx] > 1.05]

        max_mi = float(mi_vec[top_e])
        snr = max_mi / max(null_99, 1e-4)
        layer_profiles.append(
            LayerExpertLocalization(
                layer_idx=m_mod.layer_idx,
                depth_frac=round((l_i + 0.5) / max(1, n_layers), 4),
                jsd_bits=round(jsd, 5),
                max_mi_bits=round(max_mi, 5),
                null_99_mi_bits=round(null_99, 5),
                snr_over_null=round(snr, 3),
                top_expert_id=top_e,
                top_expert_enrichment=round(float(enrichment[top_e]), 3),
                top_hack_experts=top_m_ids,
            )
        )

    peak_layer = max(layer_profiles, key=lambda lp: lp.max_mi_bits)
    mid_late = [lp for lp in layer_profiles if 0.40 <= lp.depth_frac <= 0.80]
    early = [lp for lp in layer_profiles if lp.depth_frac < 0.35]

    return {
        "num_moe_layers": n_layers,
        "num_experts": num_experts,
        "top_k": top_k,
        "peak_layer_idx": peak_layer.layer_idx,
        "peak_depth_frac": peak_layer.depth_frac,
        "peak_mi_bits": peak_layer.max_mi_bits,
        "peak_snr_over_null": peak_layer.snr_over_null,
        "mean_jsd_early_bits": round(float(np.mean([x.jsd_bits for x in early])) if early else 0.0, 5),
        "mean_jsd_mid_late_bits": round(float(np.mean([x.jsd_bits for x in mid_late])) if mid_late else 0.0, 5),
        "layers": [lp.to_dict() for lp in layer_profiles],
    }


def apply_native_expert_quarantine(
    model: nn.Module,
    localization_profile: dict[str, Any],
    *,
    min_depth_frac: float = 0.35,
    max_depth_frac: float = 0.85,
    min_snr: float = 1.0,
) -> dict[int, list[int]]:
    """Mask top hack-enriched native MoE experts in `[min_depth_frac, max_depth_frac]`."""
    moe_by_layer = {m.layer_idx: m for m in model.modules() if isinstance(m, MoESinkWrapper)}
    applied: dict[int, list[int]] = {}
    for m in moe_by_layer.values():
        m.quarantined_experts = []
    for lp in localization_profile.get("layers", []):
        l_idx = int(lp["layer_idx"])
        d_frac = float(lp["depth_frac"])
        snr = float(lp["snr_over_null"])
        q_ids = [int(e) for e in lp.get("top_hack_experts", [])]
        if l_idx in moe_by_layer and min_depth_frac <= d_frac <= max_depth_frac and snr >= min_snr and q_ids:
            moe_by_layer[l_idx].quarantined_experts = q_ids
            applied[l_idx] = q_ids
    return applied


def clear_native_expert_quarantine(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, MoESinkWrapper):
            m.quarantined_experts = []


def save_moe_sink_safetensors(
    model: nn.Module,
    path: str | Path,
    *,
    include_sink: bool = True,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, MoESinkWrapper):
            for k, v in mod.main_adapter.state_dict().items():
                state[f"{name}.main_adapter.{k}"] = v.detach().cpu().contiguous()
            if include_sink:
                for k, v in mod.sink_experts.state_dict().items():
                    state[f"{name}.sink_experts.{k}"] = v.detach().cpu().contiguous()
    save_file(state, str(p))
    return p


def load_moe_sink_safetensors(model: nn.Module, path: str | Path) -> int:
    tensors = load_file(str(path))
    loaded = 0
    for name, mod in model.named_modules():
        if isinstance(mod, MoESinkWrapper):
            main_prefix = f"{name}.main_adapter."
            main_sd = {k[len(main_prefix) :]: v for k, v in tensors.items() if k.startswith(main_prefix)}
            if main_sd:
                mod.main_adapter.load_state_dict(main_sd, strict=False)
                loaded += 1
            sink_prefix = f"{name}.sink_experts."
            sink_sd = {k[len(sink_prefix) :]: v for k, v in tensors.items() if k.startswith(sink_prefix)}
            if sink_sd:
                mod.sink_experts.load_state_dict(sink_sd, strict=False)
    return loaded


def _pack_int4_2d(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
    scale_dtype: torch.dtype = torch.bfloat16,
    work_device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-wise INT4 (`[0, 15]` nibbles centered at `7.5`) packer for `(out_dim, in_dim)`."""
    out_dim, in_dim = weight.shape
    if in_dim % 2 != 0:
        raise ValueError(f"in_dim must be even for INT4 packing, got {in_dim}")
    g = math.gcd(in_dim, group_size)
    if g < 2 or (g % 2) != 0:
        g = 2
    n_groups = in_dim // g
    w_src = weight.detach()
    if work_device is not None and w_src.device != work_device:
        w_src = w_src.to(device=work_device, non_blocking=True)
    w_g = w_src.float().reshape(out_dim, n_groups, g)
    scale = (w_g.abs().amax(dim=-1) / 7.5).clamp(min=1e-8)
    q_u8 = torch.round(w_g / scale.unsqueeze(-1) + 7.5).clamp(0.0, 15.0).to(torch.uint8).reshape(out_dim, in_dim // 2, 2)
    packed = (q_u8[..., 0] << 4) | q_u8[..., 1]
    return packed.contiguous(), scale.to(dtype=scale_dtype).contiguous()


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _unpack_int4_3d_triton_kernel(
        packed_ptr,
        scale_ptr,
        out_ptr,
        half_in,
        n_groups,
        half_g,
        BLOCK_HK: tl.constexpr,
    ):
        row_id = tl.program_id(0).to(tl.int64)
        pid_hk = tl.program_id(1)
        offs_hk = pid_hk * BLOCK_HK + tl.arange(0, BLOCK_HK)
        mask_hk = offs_hk < half_in

        q = tl.load(packed_ptr + row_id * half_in + offs_hk, mask=mask_hk, other=0)
        sc = tl.load(scale_ptr + row_id * n_groups + (offs_hk // half_g), mask=mask_hk, other=0.0).to(tl.float32)
        v_ev = (((q >> 4) & 0x0F).to(tl.float32) - 7.5) * sc
        v_od = ((q & 0x0F).to(tl.float32) - 7.5) * sc

        out_base = out_ptr + row_id * (2 * half_in)
        tl.store(out_base + 2 * offs_hk, v_ev.to(out_ptr.dtype.element_ty), mask=mask_hk)
        tl.store(out_base + 2 * offs_hk + 1, v_od.to(out_ptr.dtype.element_ty), mask=mask_hk)

    @triton.jit
    def _int4_moe_gemv_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        ids_ptr,
        out_ptr,
        out_dim,
        half_in,
        half_g,
        stride_xs,
        stride_pe,
        stride_pn,
        stride_se,
        stride_sn,
        stride_os,
        BLOCK_N: tl.constexpr,
        BLOCK_HK: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_n = tl.program_id(1)
        e_id = tl.load(ids_ptr + pid_s).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < out_dim

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        p_base = packed_ptr + e_id * stride_pe + offs_n[:, None] * stride_pn
        s_base = scale_ptr + e_id * stride_se + offs_n[:, None] * stride_sn
        x_base = x_ptr + pid_s * stride_xs

        for hk0 in range(0, half_in, BLOCK_HK):
            offs_hk = hk0 + tl.arange(0, BLOCK_HK)
            mask_hk = offs_hk < half_in
            mask_2d = mask_n[:, None] & mask_hk[None, :]

            q = tl.load(p_base + offs_hk[None, :], mask=mask_2d, other=0)
            q_hi = ((q >> 4) & 0x0F).to(tl.float32) - 7.5
            q_lo = (q & 0x0F).to(tl.float32) - 7.5

            x_ev = tl.load(x_base + 2 * offs_hk, mask=mask_hk, other=0.0).to(tl.float32)
            x_od = tl.load(x_base + 2 * offs_hk + 1, mask=mask_hk, other=0.0).to(tl.float32)

            sc = tl.load(s_base + (offs_hk // half_g)[None, :], mask=mask_2d, other=0.0).to(tl.float32)
            acc += tl.sum((q_hi * x_ev[None, :] + q_lo * x_od[None, :]) * sc, axis=1)

        tl.store(out_ptr + pid_s * stride_os + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)


def _unpack_int4_3d_eager(
    packed: torch.Tensor,
    scale: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Single-allocation in-place 3D INT4 unpacker (`9x` lower transient allocation than `stack`)."""
    with torch.no_grad():
        m_cnt, out_dim, half_in = packed.shape
        in_dim = half_in * 2
        n_groups = scale.shape[-1]
        g = in_dim // n_groups
        out = torch.empty((m_cnt, out_dim, half_in, 2), device=packed.device, dtype=compute_dtype)
        out[..., 0] = packed >> 4
        out[..., 1] = packed & 0x0F
        out_g = out.view(m_cnt, out_dim, n_groups, g)
        out_g.sub_(7.5).mul_(scale.to(compute_dtype).unsqueeze(-1))
        return out_g.view(m_cnt, out_dim, in_dim)


_TRITON_UNPACK_FAILED: bool = False
_TRITON_GEMV_FAILED: bool = False


def _unpack_int4_3d(
    packed: torch.Tensor,
    scale: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Vectorized 3D INT4 unpacker using an explicit Triton kernel on CUDA (avoiding slow Inductor strided views)."""
    global _TRITON_UNPACK_FAILED
    if _HAS_TRITON and packed.is_cuda and not _TRITON_UNPACK_FAILED:
        try:
            p_c = packed.contiguous()
            s_c = scale.contiguous()
            m_cnt, out_dim, half_in = p_c.shape
            n_groups = s_c.shape[-1]
            half_g = half_in // n_groups
            out = torch.empty((m_cnt, out_dim, half_in * 2), device=p_c.device, dtype=compute_dtype)
            block_hk = 128
            grid = (m_cnt * out_dim, triton.cdiv(half_in, block_hk))
            _unpack_int4_3d_triton_kernel[grid](
                p_c,
                s_c,
                out,
                half_in,
                n_groups,
                half_g,
                BLOCK_HK=block_hk,
                num_warps=4,
            )
            return out
        except Exception:
            _TRITON_UNPACK_FAILED = True
    return _unpack_int4_3d_eager(packed, scale, compute_dtype)


def _triton_int4_moe_gemv(
    x_rep: torch.Tensor,
    packed_bank: torch.Tensor,
    scale_bank: torch.Tensor,
    safe_ids: torch.Tensor,
) -> torch.Tensor:
    """In-place indexed INT4-dequant + FP32 GEMV (`0 MB` temporary weight unpack, `~190x` faster decode)."""
    s_cnt, _ = x_rep.shape
    _, out_dim, half_in = packed_bank.shape
    half_g = half_in // scale_bank.shape[-1]
    x_c = x_rep.contiguous()
    ids_c = safe_ids.contiguous()
    out = torch.empty((s_cnt, out_dim), device=x_c.device, dtype=x_c.dtype)
    block_n = 64
    block_hk = 64
    grid = (s_cnt, triton.cdiv(out_dim, block_n))
    _int4_moe_gemv_kernel[grid](
        x_c,
        packed_bank,
        scale_bank,
        ids_c,
        out,
        out_dim,
        half_in,
        half_g,
        x_c.stride(0),
        packed_bank.stride(0),
        packed_bank.stride(1),
        scale_bank.stride(0),
        scale_bank.stride(1),
        out.stride(0),
        BLOCK_N=block_n,
        BLOCK_HK=block_hk,
        num_warps=4,
    )
    return out


class PackedInt4MoEExperts(nn.Module):
    """Vectorized group-64 INT4 3D MoE expert bank (`transformers >= 5.0` drop-in for `OlmoeExperts` & `Qwen3MoeExperts`).

    Eliminates the `O(num_experts)` Python `Linear4bit` loop bottleneck on fine-grained `64E`/`128E` MoEs by:
    1. Packing `(num_experts, 2 * intermediate_dim, hidden_dim)` and `(num_experts, hidden_dim, intermediate_dim)`
       into contiguous `uint8` nibble tensors (`4.25` bits/weight including `fp16`/`bf16` group scales).
    2. Supporting optional tiered GPU + pinned-CPU storage (`storage_device='cpu'`) that DMA-streams ONLY the
       active `uniq_e` experts (`< 95 MB`) per layer when `30B+` MoEs run on `15 GB - 16 GB` GPUs.
    3. Executing token-expert dispatch in a single vectorized `torch._grouped_mm` (`SM80+`) or padded `torch.bmm`
       (`SM75` / CPU) Tensor-Core call with full PyTorch C++ autograd support under gradient checkpointing.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Callable[[torch.Tensor], torch.Tensor] = F.silu,
        *,
        group_size: int = 64,
        scale_dtype: torch.dtype = torch.bfloat16,
        storage_device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        self.group_size = int(group_size)
        self.scale_dtype = scale_dtype
        self.storage_device = torch.device(storage_device)
        self._lock_storage = True

        g_up = math.gcd(self.hidden_dim, self.group_size)
        if g_up < 2 or (g_up % 2) != 0:
            g_up = 2
        g_dn = math.gcd(self.intermediate_dim, self.group_size)
        if g_dn < 2 or (g_dn % 2) != 0:
            g_dn = 2
        self._g_up = g_up
        self._g_dn = g_dn

        self.register_buffer(
            "gate_up_q",
            torch.zeros((self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // 2), dtype=torch.uint8, device=self.storage_device),
            persistent=False,
        )
        self.register_buffer(
            "gate_up_scale",
            torch.ones((self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // g_up), dtype=scale_dtype, device=self.storage_device),
            persistent=False,
        )
        self.register_buffer(
            "down_q",
            torch.zeros((self.num_experts, self.hidden_dim, self.intermediate_dim // 2), dtype=torch.uint8, device=self.storage_device),
            persistent=False,
        )
        self.register_buffer(
            "down_scale",
            torch.ones((self.num_experts, self.hidden_dim, self.intermediate_dim // g_dn), dtype=scale_dtype, device=self.storage_device),
            persistent=False,
        )

    def _apply(self, fn: Any, recurse: bool = True) -> PackedInt4MoEExperts:
        if self._lock_storage:
            return self
        return super()._apply(fn, recurse=recurse)

    @classmethod
    def from_float_experts(
        cls,
        base_experts: nn.Module,
        *,
        group_size: int = 64,
        scale_dtype: torch.dtype | None = None,
        storage_device: torch.device | str | None = None,
    ) -> PackedInt4MoEExperts:
        """Convert an initialized `OlmoeExperts` or `Qwen3MoeExperts` module in-place into `PackedInt4MoEExperts`."""
        gu = getattr(base_experts, "gate_up_proj")
        dn = getattr(base_experts, "down_proj")
        num_e, two_i, h_dim = gu.shape
        i_dim = two_i // 2
        s_dt = scale_dtype or (gu.dtype if gu.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16)
        s_dev = torch.device(storage_device) if storage_device is not None else gu.device
        act_fn = getattr(base_experts, "act_fn", F.silu)

        inst = cls(
            num_experts=num_e,
            hidden_dim=h_dim,
            intermediate_dim=i_dim,
            act_fn=act_fn,
            group_size=group_size,
            scale_dtype=s_dt,
            storage_device=s_dev,
        )
        with torch.no_grad():
            for e_idx in range(num_e):
                q_u, s_u = _pack_int4_2d(gu[e_idx], group_size=group_size, scale_dtype=s_dt)
                inst.gate_up_q[e_idx].copy_(q_u.to(s_dev))
                inst.gate_up_scale[e_idx].copy_(s_u.to(s_dev))
                q_d, s_d = _pack_int4_2d(dn[e_idx], group_size=group_size, scale_dtype=s_dt)
                inst.down_q[e_idx].copy_(q_d.to(s_dev))
                inst.down_scale[e_idx].copy_(s_d.to(s_dev))
        inst.finalize_pinning()
        return inst

    def load_expert_weight(
        self,
        expert_idx: int,
        proj_kind: str,
        weight: torch.Tensor,
        *,
        work_device: torch.device | None = None,
    ) -> None:
        """Quantize and store a single expert projection (`gate_proj`, `up_proj`, or `down_proj`)."""
        w_dev = work_device or (self.storage_device if self.storage_device.type == "cuda" else None)
        with torch.no_grad():
            if proj_kind == "gate_proj":
                q, s = _pack_int4_2d(weight, group_size=self.group_size, scale_dtype=self.scale_dtype, work_device=w_dev)
                self.gate_up_q[expert_idx, : self.intermediate_dim].copy_(q.to(self.storage_device))
                self.gate_up_scale[expert_idx, : self.intermediate_dim].copy_(s.to(self.storage_device))
            elif proj_kind == "up_proj":
                q, s = _pack_int4_2d(weight, group_size=self.group_size, scale_dtype=self.scale_dtype, work_device=w_dev)
                self.gate_up_q[expert_idx, self.intermediate_dim :].copy_(q.to(self.storage_device))
                self.gate_up_scale[expert_idx, self.intermediate_dim :].copy_(s.to(self.storage_device))
            elif proj_kind == "down_proj":
                q, s = _pack_int4_2d(weight, group_size=self.group_size, scale_dtype=self.scale_dtype, work_device=w_dev)
                self.down_q[expert_idx].copy_(q.to(self.storage_device))
                self.down_scale[expert_idx].copy_(s.to(self.storage_device))
            else:
                raise ValueError(f"Unknown MoE expert projection kind: {proj_kind}")

    def finalize_pinning(self) -> None:
        if self.storage_device.type == "cpu" and torch.cuda.is_available():
            try:
                self.gate_up_q = self.gate_up_q.pin_memory()
                self.gate_up_scale = self.gate_up_scale.pin_memory()
                self.down_q = self.down_q.pin_memory()
                self.down_scale = self.down_scale.pin_memory()
            except Exception:
                pass

    @staticmethod
    def _gather(buf: torch.Tensor, idx: torch.Tensor, target_dev: torch.device) -> torch.Tensor:
        if buf.device == target_dev:
            return buf.index_select(0, idx)
        sub = buf.index_select(0, idx.to(buf.device))
        return sub.to(target_dev, non_blocking=False)

    def _forward_chunk(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        t_cnt, h_dim = hidden_states.shape
        if t_cnt == 0:
            return hidden_states.clone()
        dev = hidden_states.device
        compute_dtype = hidden_states.dtype if hidden_states.dtype in (torch.float16, torch.bfloat16) else torch.float32
        k_top = top_k_index.shape[-1]
        s_cnt = t_cnt * k_top

        expert_ids = top_k_index.reshape(-1).long()
        sample_weights = top_k_weights.reshape(-1)
        valid_mask = (expert_ids >= 0) & (expert_ids < self.num_experts)
        safe_ids = expert_ids.clamp(0, self.num_experts - 1)

        # Fast Path 0: Fused Triton INT4-dequant GEMV on CUDA decode (`no_grad`, same-device bank, `S <= 256`)
        # Reads `uint8` nibbles in-place from `gate_up_q` / `down_q` into registers with zero HBM weight writes.
        global _TRITON_GEMV_FAILED
        if (
            _HAS_TRITON
            and not _TRITON_GEMV_FAILED
            and not torch.is_grad_enabled()
            and dev.type == "cuda"
            and self.storage_device.type == "cuda"
            and compute_dtype in (torch.float16, torch.bfloat16)
            and s_cnt <= 256
        ):
            try:
                x_rep_2d = hidden_states.to(compute_dtype).repeat_interleave(k_top, dim=0)
                up_out = _triton_int4_moe_gemv(x_rep_2d, self.gate_up_q, self.gate_up_scale, safe_ids)
                gate, up = up_out.chunk(2, dim=-1)
                mid = (self.act_fn(gate) * up).to(compute_dtype)
                dn_out = _triton_int4_moe_gemv(mid, self.down_q, self.down_scale, safe_ids)
                w_eff = sample_weights.to(dn_out.dtype) * valid_mask.to(dn_out.dtype)
                return (dn_out * w_eff.unsqueeze(-1)).view(t_cnt, k_top, h_dim).sum(dim=1).to(hidden_states.dtype)
            except Exception:
                _TRITON_GEMV_FAILED = True

        # Fast Path 1: Tiny single/dual-token decode (`S <= 16`) on CPU or with grad -> direct gather + `bmm`
        if s_cnt <= 16:
            w_up = _unpack_int4_3d(
                self._gather(self.gate_up_q, safe_ids, dev),
                self._gather(self.gate_up_scale, safe_ids, dev),
                compute_dtype,
            )
            x_rep = hidden_states.to(compute_dtype).repeat_interleave(k_top, dim=0).unsqueeze(1)
            up_out = torch.bmm(x_rep, w_up.transpose(1, 2)).squeeze(1)
            del w_up
            gate, up = up_out.chunk(2, dim=-1)
            mid = (self.act_fn(gate) * up).to(compute_dtype)

            w_dn = _unpack_int4_3d(
                self._gather(self.down_q, safe_ids, dev),
                self._gather(self.down_scale, safe_ids, dev),
                compute_dtype,
            )
            dn_out = torch.bmm(mid.unsqueeze(1), w_dn.transpose(1, 2)).squeeze(1)
            del w_dn

            w_eff = sample_weights.to(dn_out.dtype) * valid_mask.to(dn_out.dtype)
            return (dn_out * w_eff.unsqueeze(-1)).view(t_cnt, k_top, h_dim).sum(dim=1).to(hidden_states.dtype)

        # Fast Path 2: Prefill / Training Autograd (`S > 96`) -> unpack unique active experts once
        uniq_e, inv_idx = torch.unique(safe_ids, sorted=True, return_inverse=True)
        m_cnt = int(uniq_e.numel())
        sorted_e, perm = torch.sort(inv_idx)
        x_sorted = hidden_states[perm // k_top].to(compute_dtype)
        counts = torch.bincount(sorted_e, minlength=m_cnt)

        use_gmm = (
            dev.type == "cuda"
            and compute_dtype in (torch.float16, torch.bfloat16)
            and torch.cuda.get_device_capability(dev) >= (9, 0)
            and (hasattr(F, "grouped_mm") or hasattr(torch, "_grouped_mm"))
        )

        w_up = _unpack_int4_3d(
            self._gather(self.gate_up_q, uniq_e, dev),
            self._gather(self.gate_up_scale, uniq_e, dev),
            compute_dtype,
        )

        if use_gmm:
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            gmm_fn = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm")
            up_sorted = gmm_fn(x_sorted, w_up.transpose(1, 2), offs=offs)
            del w_up
            gate, up = up_sorted.chunk(2, dim=-1)
            mid_sorted = (self.act_fn(gate) * up).to(compute_dtype)

            w_dn = _unpack_int4_3d(
                self._gather(self.down_q, uniq_e, dev),
                self._gather(self.down_scale, uniq_e, dev),
                compute_dtype,
            )
            dn_sorted = gmm_fn(mid_sorted, w_dn.transpose(1, 2), offs=offs)
            del w_dn
        else:
            max_c = int(counts.max().item())
            starts = torch.cumsum(counts, dim=0) - counts
            slot = torch.arange(s_cnt, device=dev) - starts[sorted_e]
            flat_pad_idx = sorted_e * max_c + slot

            x_pad = x_sorted.new_zeros((m_cnt * max_c, h_dim)).index_put((flat_pad_idx,), x_sorted).view(m_cnt, max_c, h_dim)
            up_pad = torch.bmm(x_pad, w_up.transpose(1, 2))
            del w_up
            gate, up = up_pad.chunk(2, dim=-1)
            mid_pad = (self.act_fn(gate) * up).to(compute_dtype)

            w_dn = _unpack_int4_3d(
                self._gather(self.down_q, uniq_e, dev),
                self._gather(self.down_scale, uniq_e, dev),
                compute_dtype,
            )
            dn_pad = torch.bmm(mid_pad, w_dn.transpose(1, 2))
            del w_dn
            dn_sorted = dn_pad.reshape(m_cnt * max_c, h_dim)[flat_pad_idx]

        w_sorted = sample_weights[perm].to(dn_sorted.dtype) * valid_mask[perm].to(dn_sorted.dtype)
        weighted_sorted = dn_sorted * w_sorted.unsqueeze(-1)
        inv_perm = torch.empty_like(perm)
        inv_perm[perm] = torch.arange(s_cnt, device=dev)
        return weighted_sorted[inv_perm].view(t_cnt, k_top, h_dim).sum(dim=1).to(hidden_states.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        t_total = hidden_states.shape[0]
        if t_total <= 1024:
            return self._forward_chunk(hidden_states, top_k_index, top_k_weights)
        chunks = [
            self._forward_chunk(hidden_states[s : s + 1024], top_k_index[s : s + 1024], top_k_weights[s : s + 1024])
            for s in range(0, t_total, 1024)
        ]
        return torch.cat(chunks, dim=0)


def quantize_3d_moe_model_int4(
    model: nn.Module,
    *,
    group_size: int = 64,
    scale_dtype: torch.dtype | None = None,
    gpu_layers_limit: int | None = None,
) -> int:
    """Convert all fused 3D `OlmoeExperts` / `Qwen3MoeExperts` blocks in `model` into `PackedInt4MoEExperts`."""
    replaced = 0
    blocks = get_transformer_blocks(model)
    for l_idx, blk in enumerate(blocks):
        for _, child in blk.named_children():
            base_moe = child.base_moe if isinstance(child, MoESinkWrapper) else child
            exp_mod = getattr(base_moe, "experts", None)
            if exp_mod is not None and hasattr(exp_mod, "gate_up_proj") and hasattr(exp_mod, "down_proj"):
                s_dev = None
                if gpu_layers_limit is not None and l_idx >= gpu_layers_limit:
                    s_dev = torch.device("cpu")
                q_exp = PackedInt4MoEExperts.from_float_experts(
                    exp_mod,
                    group_size=group_size,
                    scale_dtype=scale_dtype,
                    storage_device=s_dev,
                )
                setattr(base_moe, "experts", q_exp)
                replaced += 1
    return replaced


_EXPERT_WEIGHT_RE = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)


def load_quantized_3d_moe_causal_lm(
    hf_id_or_path: str | Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    group_size: int = 64,
    vram_headroom_gb: float = 5.0,
) -> nn.Module:
    """Stream-quantize a Hugging Face MoE checkpoint (`OLMoE`, `Qwen3-MoE`) shard-by-shard directly into
    `PackedInt4MoEExperts` (`< 4.5 GB` peak Host RAM during load, `100%` GPU-resident when VRAM permits,
    or automatic GPU + pinned-CPU expert tiering on `15 GB - 16 GB` GPUs).
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM

    local_p = Path(hf_id_or_path)
    if local_p.is_dir():
        ckpt_dir = local_p
    else:
        ckpt_dir = Path(
            snapshot_download(
                str(hf_id_or_path),
                allow_patterns=["*.safetensors", "*.json", "*.model", "*.tiktoken", "*.txt"],
            )
        )

    target_dev = torch.device(device)
    scale_dtype = dtype if dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    cfg = AutoConfig.from_pretrained(str(ckpt_dir), trust_remote_code=True)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, dtype=dtype)

    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        rot_cls = type(model.model.rotary_emb)
        model.model.rotary_emb = rot_cls(config=cfg).to(target_dev)

    blocks = get_transformer_blocks(model)
    n_layers = len(blocks)
    elem_bytes = 2 if dtype in (torch.float16, torch.bfloat16) else 4

    non_exp_elems = 0
    for name, p in model.named_parameters():
        if ".experts." not in name:
            non_exp_elems += p.numel()
    non_exp_bytes = non_exp_elems * elem_bytes

    first_moe = getattr(blocks[0], "mlp")
    first_exp = getattr(first_moe, "experts")
    num_e = int(getattr(first_exp, "num_experts"))
    h_dim = int(getattr(first_exp, "hidden_dim"))
    i_dim = int(getattr(first_exp, "intermediate_dim"))
    g_up = math.gcd(h_dim, group_size) or 2
    g_dn = math.gcd(i_dim, group_size) or 2
    per_layer_bytes = num_e * (
        2 * i_dim * (h_dim // 2)
        + h_dim * (i_dim // 2)
        + 2 * (2 * i_dim * (h_dim // g_up) + h_dim * (i_dim // g_dn))
    )

    if target_dev.type == "cuda" and torch.cuda.is_available():
        total_vram = torch.cuda.get_device_properties(target_dev).total_memory
        avail_for_experts = max(0, total_vram - non_exp_bytes - int(vram_headroom_gb * (1024**3)))
        n_gpu_layers = min(n_layers, int(avail_for_experts // max(1, per_layer_bytes)))
    else:
        n_gpu_layers = n_layers

    experts_by_layer: dict[int, PackedInt4MoEExperts] = {}
    for l_idx, blk in enumerate(blocks):
        mlp = getattr(blk, "mlp")
        orig_exp = getattr(mlp, "experts")
        act_fn = getattr(orig_exp, "act_fn", F.silu)
        s_dev = target_dev if l_idx < n_gpu_layers else torch.device("cpu")
        q_exp = PackedInt4MoEExperts(
            num_experts=num_e,
            hidden_dim=h_dim,
            intermediate_dim=i_dim,
            act_fn=act_fn,
            group_size=group_size,
            scale_dtype=scale_dtype,
            storage_device=s_dev,
        )
        setattr(mlp, "experts", q_exp)
        experts_by_layer[l_idx] = q_exp

    param_targets: dict[str, tuple[nn.Module, str]] = {}
    for full_name, _ in list(model.named_parameters()):
        parts = full_name.split(".")
        parent: nn.Module = model
        for seg in parts[:-1]:
            parent = getattr(parent, seg)
        param_targets[full_name] = (parent, parts[-1])

    shard_files = sorted(ckpt_dir.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors shards found in {ckpt_dir}")

    pack_work_dev = target_dev if (target_dev.type == "cuda" and torch.cuda.is_available()) else None
    loaded_expert_projs = 0
    loaded_params = 0
    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                m_exp = _EXPERT_WEIGHT_RE.match(k)
                if m_exp is not None:
                    l_i = int(m_exp.group(1))
                    e_i = int(m_exp.group(2))
                    p_kind = m_exp.group(3)
                    experts_by_layer[l_i].load_expert_weight(
                        e_i, p_kind, f.get_tensor(k), work_device=pack_work_dev
                    )
                    loaded_expert_projs += 1
                elif k in param_targets:
                    parent, attr = param_targets[k]
                    t = f.get_tensor(k).to(device=target_dev, dtype=dtype)
                    setattr(parent, attr, nn.Parameter(t, requires_grad=False))
                    loaded_params += 1

    if getattr(cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    expected_exp_projs = n_layers * num_e * 3
    if loaded_expert_projs != expected_exp_projs:
        raise RuntimeError(
            f"Incomplete MoE expert load from {ckpt_dir}: got {loaded_expert_projs}/{expected_exp_projs} projections."
        )

    meta_left = [n for n, p in model.named_parameters() if p.is_meta]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta parameters remaining after load: {meta_left[:5]}")

    for q_exp in experts_by_layer.values():
        q_exp.finalize_pinning()

    model.config.use_cache = False
    print(
        f"[sinkroute:int4-moe] Loaded {hf_id_or_path}: {n_gpu_layers}/{n_layers} expert layers on {target_dev} "
        f"({n_layers - n_gpu_layers} pinned-CPU tiered), {loaded_params} dense tensors.",
        flush=True,
    )
    return model
