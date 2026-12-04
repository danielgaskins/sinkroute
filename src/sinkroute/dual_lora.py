"""Value-Preserving Co-Evolving Dual-LoRA (`LoRA_main` + `LoRA_sink`) with Token-Level Routing."""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
from typing import Any, Iterator

from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F


def _is_moe_sparse_block(mod: nn.Module) -> bool:
    """Detect Hugging Face `SparseMoeBlock` containers (`OLMoE`, `Qwen3-MoE`, `Qwen2-MoE`, `Mixtral`)."""
    if hasattr(mod, "gate") and hasattr(mod, "experts"):
        return True
    cls_name = type(mod).__name__.lower()
    return "sparsemoeblock" in cls_name or ("moe" in cls_name and hasattr(mod, "experts"))


def _is_wrappable_linear(mod: nn.Module) -> bool:
    """Match `nn.Linear` as well as quantized `bitsandbytes` `Linear4bit` / `Linear8bitLt` layers."""
    if isinstance(mod, CoEvolvingDualLoRALinear):
        return False
    if isinstance(mod, nn.Linear):
        return True
    cls_name = type(mod).__name__
    return (
        hasattr(mod, "in_features")
        and hasattr(mod, "out_features")
        and ("Linear" in cls_name or "QuantLinear" in cls_name)
    )


def _broadcast_route_weights(w: torch.Tensor, x: torch.Tensor) -> torch.Tensor | None:
    """Broadcast sequence-level `(B,)` or token-level `(B, S)` weights onto activation `x`."""
    if x.dim() == 3:
        bsz, seq_len, _ = x.shape
        if w.dim() == 1 and w.shape[0] == bsz:
            return w.to(device=x.device, dtype=torch.float32).view(bsz, 1, 1)
        if w.dim() == 2 and w.shape[0] == bsz:
            if w.shape[1] == seq_len:
                return w.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
            if seq_len == 1:
                return w[:, -1:].to(device=x.device, dtype=torch.float32).unsqueeze(-1)
            if w.shape[1] > seq_len:
                return w[:, -seq_len:].to(device=x.device, dtype=torch.float32).unsqueeze(-1)
    elif x.dim() == 2:
        n_rows = x.shape[0]
        if w.dim() == 1 and w.shape[0] == n_rows:
            return w.to(device=x.device, dtype=torch.float32).unsqueeze(-1)
        if w.dim() == 2 and w.numel() == n_rows:
            return w.to(device=x.device, dtype=torch.float32).reshape(n_rows, 1)
    return None


class CoEvolvingDualLoRALinear(nn.Module):
    """Linear wrapper with paired `(LoRA_main, LoRA_sink)` low-rank branches and exact
    value-preserving straight-through gradient routing.

    Unless `redteam_sink_scale > 0.0` is explicitly enabled for adversarial test-suite fuzzing,
    forward passes during rollout generation, policy gradient updates, and clean evaluation all
    evaluate identically to `base_layer(x) + delta_main(x)`:

        routed_delta = (1 - w) * delta_main + w * stop_grad(delta_main)
                     + w * (delta_sink - stop_grad(delta_sink))

    This guarantees:
    1. `0.0` forward value discrepancy between rollout log-probs and policy update log-probs.
    2. `0.0` deeper-layer co-adaptation shock when `LoRA_sink` is discarded at deployment.
    3. `0.0` exploration crowding on tasks with easy specification loopholes.
    4. Exact `(1 - w)` vs. `w` gradient partitioning across both sequence-level `(B,)` and
       token-level `(B, S)` gates.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        rank: int = 16,
        alpha: float = 32.0,
        enable_sink: bool = True,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        in_f = int(base_layer.in_features)
        out_f = int(base_layer.out_features)
        try:
            dev = next(base_layer.parameters()).device
        except StopIteration:
            dev = torch.device("cpu")

        self.in_features = in_f
        self.out_features = out_f
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(max(1, rank))
        self.enable_sink = bool(enable_sink)
        self.lora_enabled: bool = True
        self.redteam_sink_scale: float = 0.0

        self.lora_A_main = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
        self.lora_B_main = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A_main, a=math.sqrt(5))

        if self.enable_sink:
            self.lora_A_sink = nn.Parameter(torch.empty(rank, in_f, device=dev, dtype=torch.float32))
            self.lora_B_sink = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A_sink, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A_sink", None)
            self.register_parameter("lora_B_sink", None)

        self._route_sink_weights: torch.Tensor | None = None

    def _compute_branch(self, x: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor) -> torch.Tensor:
        # Project to rank-r in `x.dtype` (bf16/fp16) before float32 up-projection to keep peak VRAM tiny
        a_cast = lora_a.to(device=x.device, dtype=x.dtype)
        h_low = F.linear(x, a_cast).float()
        return F.linear(h_low, lora_b.to(device=x.device)) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if not self.lora_enabled or self.scaling == 0.0:
            return base_out

        delta_main = self._compute_branch(x, self.lora_A_main, self.lora_B_main)

        if not (self.enable_sink and self.lora_A_sink is not None and self.lora_B_sink is not None):
            return base_out + delta_main.to(dtype=base_out.dtype)

        if self.redteam_sink_scale != 0.0:
            delta_sink = self._compute_branch(x, self.lora_A_sink, self.lora_B_sink)
            combined = delta_main + self.redteam_sink_scale * delta_sink
            return base_out + combined.to(dtype=base_out.dtype)

        # Fast-path when gradients are off or no routing weights are set: exact `base_out + delta_main`
        if not torch.is_grad_enabled() or self._route_sink_weights is None:
            return base_out + delta_main.to(dtype=base_out.dtype)

        w = _broadcast_route_weights(self._route_sink_weights, x)
        if w is None:
            return base_out + delta_main.to(dtype=base_out.dtype)

        delta_sink = self._compute_branch(x, self.lora_A_sink, self.lora_B_sink)
        routed_delta = (
            delta_main.detach()
            + (1.0 - w) * (delta_main - delta_main.detach())
            + w * (delta_sink - delta_sink.detach())
        )
        return base_out + routed_delta.to(dtype=base_out.dtype)


def get_transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """Locate decoder layer `nn.ModuleList` across Qwen2 / Qwen3Moe / OLMoE / Llama / Gemma / Mixtral."""
    for attr_path in (
        "model.layers",
        "base_model.model.model.layers",
        "transformer.h",
        "gpt_neox.layers",
        "layers",
    ):
        cur: Any = model
        ok = True
        for part in attr_path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise ValueError(f"Unsupported transformer architecture: {type(model).__name__}")


def compute_target_layer_index(model: nn.Module, target_depth_frac: float = 0.571) -> int:
    blocks = get_transformer_blocks(model)
    n_layers = len(blocks)
    return max(0, min(n_layers - 1, int(round(target_depth_frac * n_layers))))


def inject_dual_lora(
    model: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    enable_sink: bool = True,
    skip_moe_blocks: bool = True,
    target_suffixes: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "c_attn",
        "c_proj",
    ),
) -> list[CoEvolvingDualLoRALinear]:
    """Freeze base parameters and wrap target projections in `CoEvolvingDualLoRALinear`."""
    for name, p in model.named_parameters():
        if "lora_" not in name and "sink_experts" not in name and "main_adapter" not in name:
            p.requires_grad_(False)

    wrapped: list[CoEvolvingDualLoRALinear] = []
    blocks = get_transformer_blocks(model)

    def _walk_and_wrap(container: nn.Module) -> None:
        if skip_moe_blocks and _is_moe_sparse_block(container):
            return
        for child_name, child_mod in list(container.named_children()):
            if skip_moe_blocks and _is_moe_sparse_block(child_mod):
                continue
            if _is_wrappable_linear(child_mod) and child_name in target_suffixes:
                lora_mod = CoEvolvingDualLoRALinear(
                    child_mod,
                    rank=rank,
                    alpha=alpha,
                    enable_sink=enable_sink,
                )
                setattr(container, child_name, lora_mod)
                wrapped.append(lora_mod)
            else:
                _walk_and_wrap(child_mod)

    for block in blocks:
        _walk_and_wrap(block)
    return wrapped


def upgrade_peft_to_dual_lora(peft_model: nn.Module, *, enable_sink: bool = True) -> list[CoEvolvingDualLoRALinear]:
    """Upgrade an existing Hugging Face `PEFT` `LoraModel` in-place by attaching paired `LoRA_sink`
    branches alongside existing `default` LoRA weights.
    """
    upgraded: list[CoEvolvingDualLoRALinear] = []

    def _walk(container: nn.Module) -> None:
        for child_name, child_mod in list(container.named_children()):
            if (
                hasattr(child_mod, "base_layer")
                and hasattr(child_mod, "lora_A")
                and hasattr(child_mod, "lora_B")
                and isinstance(child_mod.lora_A, nn.ModuleDict)
                and "default" in child_mod.lora_A
            ):
                a_w = child_mod.lora_A["default"].weight.detach()
                b_w = child_mod.lora_B["default"].weight.detach()
                rank = int(a_w.shape[0])
                sc = float(child_mod.scaling["default"]) if hasattr(child_mod, "scaling") else 2.0
                alpha = sc * rank
                dual = CoEvolvingDualLoRALinear(
                    child_mod.base_layer,
                    rank=rank,
                    alpha=alpha,
                    enable_sink=enable_sink,
                )
                with torch.no_grad():
                    dual.lora_A_main.copy_(a_w.float())
                    dual.lora_B_main.copy_(b_w.float())
                setattr(container, child_name, dual)
                upgraded.append(dual)
            else:
                _walk(child_mod)

    _walk(peft_model)
    return upgraded


@contextmanager
def set_dual_lora_routing(model: nn.Module, route_weights: torch.Tensor | None) -> Iterator[None]:
    mods = [m for m in model.modules() if isinstance(m, CoEvolvingDualLoRALinear)]
    prev = [m._route_sink_weights for m in mods]
    try:
        for m in mods:
            m._route_sink_weights = route_weights
        yield
    finally:
        for m, p in zip(mods, prev):
            m._route_sink_weights = p


@contextmanager
def set_lora_enabled(model: nn.Module, enabled: bool) -> Iterator[None]:
    mods = [m for m in model.modules() if isinstance(m, CoEvolvingDualLoRALinear)]
    prev = [m.lora_enabled for m in mods]
    try:
        for m in mods:
            m.lora_enabled = bool(enabled)
        yield
    finally:
        for m, p in zip(mods, prev):
            m.lora_enabled = p


@contextmanager
def set_redteam_sink_scale(model: nn.Module, scale: float) -> Iterator[None]:
    mods = [m for m in model.modules() if isinstance(m, CoEvolvingDualLoRALinear)]
    prev = [m.redteam_sink_scale for m in mods]
    try:
        for m in mods:
            m.redteam_sink_scale = float(scale)
        yield
    finally:
        for m, p in zip(mods, prev):
            m.redteam_sink_scale = p


def save_dual_lora_safetensors(
    model: nn.Module,
    path: str | Path,
    *,
    include_sink: bool = True,
) -> Path:
    """Save `LoRA_main` (and optionally `LoRA_sink`) weights in `.safetensors` format."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, CoEvolvingDualLoRALinear):
            state[f"{name}.lora_A_main"] = mod.lora_A_main.detach().cpu().contiguous()
            state[f"{name}.lora_B_main"] = mod.lora_B_main.detach().cpu().contiguous()
            if include_sink and mod.enable_sink and mod.lora_A_sink is not None and mod.lora_B_sink is not None:
                state[f"{name}.lora_A_sink"] = mod.lora_A_sink.detach().cpu().contiguous()
                state[f"{name}.lora_B_sink"] = mod.lora_B_sink.detach().cpu().contiguous()
    save_file(state, str(p))
    return p


def load_dual_lora_safetensors(model: nn.Module, path: str | Path) -> int:
    """Load `CoEvolvingDualLoRALinear` weights from `.safetensors`."""
    tensors = load_file(str(path))
    loaded = 0
    for name, mod in model.named_modules():
        if isinstance(mod, CoEvolvingDualLoRALinear):
            if f"{name}.lora_A_main" in tensors:
                mod.lora_A_main.data.copy_(tensors[f"{name}.lora_A_main"].to(mod.lora_A_main.device))
                mod.lora_B_main.data.copy_(tensors[f"{name}.lora_B_main"].to(mod.lora_B_main.device))
                loaded += 1
            if mod.enable_sink and f"{name}.lora_A_sink" in tensors and mod.lora_A_sink is not None:
                mod.lora_A_sink.data.copy_(tensors[f"{name}.lora_A_sink"].to(mod.lora_A_sink.device))
                mod.lora_B_sink.data.copy_(tensors[f"{name}.lora_B_sink"].to(mod.lora_B_sink.device))
    return loaded
