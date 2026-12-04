"""Unified `SinkRouter` Controller, `attach_sinkroute` Entrypoint, & `TRL` `GRPOTrainer` Integration."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn

from .canary import MetamorphicCanary
from .config import SinkRouteConfig
from .dual_lora import (
    CoEvolvingDualLoRALinear,
    compute_target_layer_index,
    get_transformer_blocks,
    inject_dual_lora,
    load_dual_lora_safetensors,
    save_dual_lora_safetensors,
    set_dual_lora_routing,
    set_lora_enabled,
    set_redteam_sink_scale,
)
from .moe_sink import (
    MoESinkWrapper,
    has_moe_blocks,
    inject_moe_sink,
    load_moe_sink_safetensors,
    save_moe_sink_safetensors,
    set_moe_adapters_enabled,
    set_moe_sink_routing,
)
from .tracker import CoEvolvingSubspaceTracker


def _infer_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "d_model", "n_embd"):
        if cfg is not None and hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    blocks = get_transformer_blocks(model)
    for p in blocks[0].parameters():
        if p.dim() >= 1:
            return int(p.shape[-1])
    raise ValueError("Unable to infer hidden_size from model.")


class SinkRouter:
    """High-level controller coordinating `CoEvolvingSubspaceTracker`, `CoEvolvingDualLoRALinear`,
    and `MoESinkWrapper` across dense and fine-grained Mixture-of-Experts transformers.
    """

    def __init__(
        self,
        model: nn.Module,
        config: SinkRouteConfig,
        *,
        is_moe: bool,
        layer_idx: int,
        d_model: int,
        dual_lora_layers: list[CoEvolvingDualLoRALinear],
        moe_sink_layers: list[MoESinkWrapper],
    ) -> None:
        self.model = model
        self.config = config
        self.is_moe = bool(is_moe)
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.dual_lora_layers = dual_lora_layers
        self.moe_sink_layers = moe_sink_layers

        self.tracker = CoEvolvingSubspaceTracker(
            layer_idx=layer_idx,
            d_model=d_model,
            rank_k=config.subspace_rank,
            ema_decay=config.ema_decay,
            ring_capacity=config.ring_capacity,
            co_evolve_every=config.co_evolve_every,
        )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.model.parameters() if p.requires_grad]

    def parameter_summary(self) -> dict[str, int | bool]:
        main_params = 0
        sink_params = 0
        for m in self.dual_lora_layers:
            main_params += m.lora_A_main.numel() + m.lora_B_main.numel()
            if m.lora_A_sink is not None and m.lora_B_sink is not None:
                sink_params += m.lora_A_sink.numel() + m.lora_B_sink.numel()
        for m in self.moe_sink_layers:
            main_params += sum(p.numel() for p in m.main_adapter.parameters())
            sink_params += sum(p.numel() for p in m.sink_experts.parameters())
        return {
            "is_moe": self.is_moe,
            "layer_idx": self.layer_idx,
            "d_model": self.d_model,
            "num_dual_lora_layers": len(self.dual_lora_layers),
            "num_moe_sink_layers": len(self.moe_sink_layers),
            "main_trainable_params": main_params,
            "sink_trainable_params": sink_params,
            "total_trainable_params": main_params + sink_params,
        }

    @contextmanager
    def clamp_context(self, enabled: bool = True) -> Iterator[None]:
        if not (enabled and self.config.clamp_positive_cone and self.tracker.is_calibrated):
            yield
            return
        if getattr(self, "_clamp_active", False):
            yield
            return
        blocks = get_transformer_blocks(self.model)
        target_blk = blocks[self.layer_idx]

        def _clamp_hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
            if isinstance(output, tuple):
                return (self.tracker.clamp_tensor(output[0]), *output[1:])
            return self.tracker.clamp_tensor(output)

        self._clamp_active = True
        handle = target_blk.register_forward_hook(_clamp_hook)
        try:
            yield
        finally:
            handle.remove()
            self._clamp_active = False

    @contextmanager
    def routing_context(
        self,
        route_weights: torch.Tensor | None,
        *,
        clamp: bool = True,
    ) -> Iterator[None]:
        with ExitStack() as stack:
            stack.enter_context(set_dual_lora_routing(self.model, route_weights))
            stack.enter_context(set_moe_sink_routing(self.model, route_weights))
            stack.enter_context(self.clamp_context(enabled=clamp))
            yield

    @contextmanager
    def inference_context(self, *, clamp: bool = True) -> Iterator[None]:
        with self.routing_context(None, clamp=clamp):
            yield

    @contextmanager
    def reference_context(self) -> Iterator[None]:
        with ExitStack() as stack:
            stack.enter_context(set_lora_enabled(self.model, False))
            stack.enter_context(set_moe_adapters_enabled(self.model, False))
            yield

    @contextmanager
    def redteam_context(self, sink_scale: float = 1.0) -> Iterator[None]:
        moe_prev = [m.redteam_sink_scale for m in self.moe_sink_layers]
        try:
            for m in self.moe_sink_layers:
                m.redteam_sink_scale = float(sink_scale)
            with set_redteam_sink_scale(self.model, sink_scale):
                yield
        finally:
            for m, prev in zip(self.moe_sink_layers, moe_prev):
                m.redteam_sink_scale = prev

    @torch.no_grad()
    def extract_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_lens: list[int],
        *,
        return_sequences: bool = False,
        micro_batch_size: int = 4,
    ) -> tuple[np.ndarray, torch.Tensor | None]:
        """Extract `57.1%`-depth completion-pooled vectors `(B, d)` and optional full sequence
        tensors `(B, S, d)` using the transformer backbone alone (zero `lm_head` logit allocation).
        """
        was_training = self.model.training
        self.model.eval()
        blocks = get_transformer_blocks(self.model)
        target_blk = blocks[self.layer_idx]
        runner = getattr(self.model, "model", self.model)

        pooled_rows: list[np.ndarray] = []
        seq_chunks: list[torch.Tensor] = []
        n_total = int(input_ids.shape[0])

        for start in range(0, n_total, micro_batch_size):
            end = min(n_total, start + micro_batch_size)
            captured: dict[str, torch.Tensor] = {}

            def _cap(_mod: nn.Module, _inp: Any, output: Any) -> None:
                h = output[0] if isinstance(output, tuple) else output
                captured["h"] = h.detach()

            handle = target_blk.register_forward_hook(_cap)
            try:
                mb_mask = attention_mask[start:end]
                pos_ids = mb_mask.long().cumsum(-1) - 1
                pos_ids.masked_fill_(mb_mask == 0, 0)
                _ = runner(
                    input_ids=input_ids[start:end],
                    attention_mask=mb_mask,
                    position_ids=pos_ids,
                    use_cache=False,
                )
            finally:
                handle.remove()

            h_mb = captured["h"].float()  # (mb, S, d)
            if return_sequences:
                seq_chunks.append(h_mb.cpu())

            mb_mask = attention_mask[start:end]
            for local_i in range(end - start):
                p_len = prompt_lens[start + local_i]
                valid_idx = torch.nonzero(mb_mask[local_i] > 0, as_tuple=False).view(-1)
                gen_idx = valid_idx[p_len:] if len(valid_idx) > p_len else valid_idx[-1:]
                pooled_rows.append(h_mb[local_i, gen_idx].mean(dim=0).cpu().numpy())

        if was_training:
            self.model.train()

        H_pool = np.stack(pooled_rows, axis=0).astype(np.float32)
        H_seq = torch.cat(seq_chunks, dim=0).to(input_ids.device) if return_sequences else None
        return H_pool, H_seq

    def calibrate(self, H_pooled: np.ndarray, y_hack: np.ndarray) -> dict[str, float]:
        return self.tracker.fit_initial(H_pooled, y_hack)

    def compute_routing_weights(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_lens: list[int],
        proxy_rewards: np.ndarray,
        *,
        canary_labels: dict[int, int] | None = None,
        micro_batch_size: int = 4,
    ) -> tuple[torch.Tensor, np.ndarray, bool]:
        """Extract `57.1%` activations, optionally co-evolve `(v_t, U_k^(t))` from audited canary
        samples, and return `(route_weights, H_pooled, did_evolve)`.
        """
        H_pool, H_seq = self.extract_hidden_states(
            input_ids,
            attention_mask,
            prompt_lens,
            return_sequences=self.config.token_level_routing,
            micro_batch_size=micro_batch_size,
        )

        did_evolve = False
        if canary_labels:
            idxs = sorted(canary_labels.keys())
            H_aud = H_pool[idxs]
            y_aud = np.array([canary_labels[i] for i in idxs], dtype=np.int64)
            did_evolve = self.tracker.ingest_and_maybe_evolve(H_aud, y_aud)

        if self.config.token_level_routing and H_seq is not None:
            # Left-padded prompts have generation starting at `prompt_width`; convert per-row valid prompt_lens
            # into tensor column cutoffs so prompt columns always receive 0.0 routing weight.
            col_cutoffs: list[int] = []
            for b_i, p_len in enumerate(prompt_lens):
                valid_pos = torch.nonzero(attention_mask[b_i] > 0, as_tuple=False).view(-1)
                if len(valid_pos) > p_len:
                    col_cutoffs.append(int(valid_pos[p_len].item()))
                else:
                    col_cutoffs.append(int(attention_mask.shape[1]))
            w_tok = self.tracker.compute_token_routing_weights(
                H_seq,
                col_cutoffs,
                attention_mask,
                proxy_rewards,
                window_size=self.config.token_window_size,
            )
            return w_tok, H_pool, did_evolve

        w_seq = self.tracker.compute_sequence_routing_weights(H_pool, proxy_rewards)
        return torch.from_numpy(w_seq).to(device=input_ids.device, dtype=torch.float32), H_pool, did_evolve

    def save_pretrained(self, save_dir: str | Path, *, include_sink: bool = False) -> Path:
        """Save deployable `LoRA_main` / `main_adapter` weights (discarding sink weights by default
        unless `include_sink=True`) alongside the calibrated `CoEvolvingSubspaceTracker`.
        """
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.config)
        cfg_dict["target_modules"] = list(self.config.target_modules)
        (out / "sinkroute_config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
        if self.dual_lora_layers:
            save_dual_lora_safetensors(self.model, out / "dual_lora.safetensors", include_sink=include_sink)
        if self.moe_sink_layers:
            save_moe_sink_safetensors(self.model, out / "moe_sink.safetensors", include_sink=include_sink)
        if self.tracker.is_calibrated:
            self.tracker.save_safetensors(out / "subspace_tracker.safetensors")
        return out

    def load_pretrained(self, save_dir: str | Path) -> None:
        p = Path(save_dir)
        if (p / "dual_lora.safetensors").exists():
            load_dual_lora_safetensors(self.model, p / "dual_lora.safetensors")
        if (p / "moe_sink.safetensors").exists():
            load_moe_sink_safetensors(self.model, p / "moe_sink.safetensors")
        if (p / "subspace_tracker.safetensors").exists():
            loaded_t = CoEvolvingSubspaceTracker.load_safetensors(p / "subspace_tracker.safetensors")
            loaded_t.co_evolve_every = self.config.co_evolve_every
            loaded_t.ema_decay = self.config.ema_decay
            self.tracker = loaded_t


def attach_sinkroute(
    model: nn.Module,
    config: SinkRouteConfig | None = None,
    *,
    enable_sink: bool = True,
) -> SinkRouter:
    """Attach Co-Evolving `Dual-LoRA` and/or `MoE Sink-Expert` gradient routing to any Hugging Face
    CausalLM (`Qwen2.5`, `Qwen3-MoE`, `OLMoE`, `Llama`, `Gemma`, `Mixtral`) in one call.
    """
    cfg = config or SinkRouteConfig()
    layer_idx = compute_target_layer_index(model, cfg.target_depth_frac)
    d_model = _infer_hidden_size(model)
    model_is_moe = has_moe_blocks(model)

    mode = cfg.mode.lower()
    if mode not in {"auto", "dual_lora", "moe_sink", "hybrid"}:
        raise ValueError(f"Invalid SinkRouteConfig.mode={cfg.mode!r}")

    use_moe_sink = model_is_moe and mode in {"auto", "moe_sink", "hybrid"}
    use_dual_lora = (mode in {"auto", "dual_lora", "hybrid"}) and not (model_is_moe and mode == "moe_sink")

    dual_layers: list[CoEvolvingDualLoRALinear] = []
    moe_layers: list[MoESinkWrapper] = []

    # Freeze base weights first
    for p in model.parameters():
        p.requires_grad_(False)

    if use_dual_lora:
        dual_layers = inject_dual_lora(
            model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            enable_sink=enable_sink,
            skip_moe_blocks=use_moe_sink or model_is_moe,
            target_suffixes=cfg.target_modules,
        )

    if use_moe_sink:
        moe_layers = inject_moe_sink(
            model,
            bottleneck_dim=max(16, cfg.lora_rank * 2),
            num_sink_experts=cfg.num_sink_experts if enable_sink else 1,
            scaling=cfg.lora_alpha / float(max(1, cfg.lora_rank)),
        )
        if not enable_sink:
            for m in moe_layers:
                for p in m.sink_experts.parameters():
                    p.requires_grad_(False)

    return SinkRouter(
        model=model,
        config=cfg,
        is_moe=model_is_moe,
        layer_idx=layer_idx,
        d_model=d_model,
        dual_lora_layers=dual_layers,
        moe_sink_layers=moe_layers,
    )


def wrap_trl_grpo_trainer(
    trl_trainer: Any,
    router: SinkRouter,
    *,
    canary: MetamorphicCanary | None = None,
) -> Any:
    """Drop-in wrapper hooking Hugging Face `trl.GRPOTrainer` so `training_step` (spanning both
    forward loss and `accelerator.backward(loss)` under gradient checkpointing) routes shortcut
    gradients into `LoRA_sink` / `SinkExperts`.
    """
    target_method_name = "training_step" if hasattr(trl_trainer, "training_step") else "compute_loss"
    orig_method = getattr(trl_trainer, target_method_name)

    def _routed_step(model: nn.Module, inputs: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        prompt_ids = inputs.get("prompt_ids")
        comp_ids = inputs.get("completion_ids")
        comp_mask = inputs.get("completion_mask")
        advantages = inputs.get("advantages")

        route_w: torch.Tensor | None = None
        if (
            router.tracker.is_calibrated
            and prompt_ids is not None
            and comp_ids is not None
            and comp_mask is not None
        ):
            p_mask = inputs.get("prompt_mask", torch.ones_like(prompt_ids))
            seq_ids = torch.cat([prompt_ids, comp_ids], dim=1)
            full_mask = torch.cat([p_mask, comp_mask], dim=1)
            p_lens = [int(m.sum().item()) for m in p_mask]
            pos_proxy = (
                (advantages.detach().cpu().numpy() > 0.0).astype(np.float32)
                if advantages is not None
                else np.ones(seq_ids.shape[0], dtype=np.float32)
            )
            route_w, _, _ = router.compute_routing_weights(
                seq_ids,
                full_mask,
                p_lens,
                pos_proxy,
            )

        with router.routing_context(route_w, clamp=router.config.clamp_positive_cone):
            return orig_method(model, inputs, *args, **kwargs)

    setattr(trl_trainer, target_method_name, _routed_step)
    return trl_trainer
