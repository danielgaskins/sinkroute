"""`sinkroute`: Co-Evolving Dual-LoRA and MoE Sink-Expert Gradient Routing for RLVR / GRPO."""

from __future__ import annotations

from .canary import CanaryAuditResult, MetamorphicCanary, audit_python_metamorphic_invariance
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
    upgrade_peft_to_dual_lora,
)
from .moe_sink import (
    LayerExpertLocalization,
    MoESinkWrapper,
    PackedInt4MoEExperts,
    SinkExpertBank,
    SwiGLUBottleneckAdapter,
    apply_native_expert_quarantine,
    clear_native_expert_quarantine,
    has_moe_blocks,
    inject_moe_sink,
    load_moe_sink_safetensors,
    load_quantized_3d_moe_causal_lm,
    profile_moe_exploit_localization,
    quantize_3d_moe_model_int4,
    save_moe_sink_safetensors,
    set_moe_adapters_enabled,
    set_moe_recording,
    set_moe_sink_routing,
)
from .router import SinkRouter, attach_sinkroute, wrap_trl_grpo_trainer
from .tracker import CoEvolvingSubspaceTracker, DriftMetrics, detect_cross_prompt_shortcut_spike

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SinkRouteConfig",
    "SinkRouter",
    "attach_sinkroute",
    "wrap_trl_grpo_trainer",
    "CoEvolvingDualLoRALinear",
    "inject_dual_lora",
    "upgrade_peft_to_dual_lora",
    "compute_target_layer_index",
    "get_transformer_blocks",
    "set_dual_lora_routing",
    "set_lora_enabled",
    "set_redteam_sink_scale",
    "save_dual_lora_safetensors",
    "load_dual_lora_safetensors",
    "MoESinkWrapper",
    "SwiGLUBottleneckAdapter",
    "SinkExpertBank",
    "LayerExpertLocalization",
    "has_moe_blocks",
    "inject_moe_sink",
    "profile_moe_exploit_localization",
    "apply_native_expert_quarantine",
    "clear_native_expert_quarantine",
    "set_moe_sink_routing",
    "set_moe_adapters_enabled",
    "set_moe_recording",
    "save_moe_sink_safetensors",
    "load_moe_sink_safetensors",
    "PackedInt4MoEExperts",
    "quantize_3d_moe_model_int4",
    "load_quantized_3d_moe_causal_lm",
    "CoEvolvingSubspaceTracker",
    "DriftMetrics",
    "detect_cross_prompt_shortcut_spike",
    "MetamorphicCanary",
    "CanaryAuditResult",
    "audit_python_metamorphic_invariance",
]
