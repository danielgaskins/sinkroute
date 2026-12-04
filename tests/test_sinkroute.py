"""Comprehensive CPU Unit & Integration Tests for `sinkroute`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sinkroute import (
    CoEvolvingDualLoRALinear,
    CoEvolvingSubspaceTracker,
    MoESinkWrapper,
    SinkRouteConfig,
    apply_native_expert_quarantine,
    attach_sinkroute,
    audit_python_metamorphic_invariance,
    clear_native_expert_quarantine,
    detect_cross_prompt_shortcut_spike,
    profile_moe_exploit_localization,
)
from sinkroute.env import (
    build_benchmark_suite,
    evaluate_rollouts_batch,
    synthesize_counterfactual_completion,
)


def test_dual_lora_exact_value_preservation_and_token_gradient_split() -> None:
    torch.manual_seed(42)
    base = nn.Linear(32, 24, bias=False, dtype=torch.bfloat16)
    dual = CoEvolvingDualLoRALinear(base, rank=4, alpha=8.0, enable_sink=True)
    # Give non-zero B weights to both branches so forward difference would appear if not value-preserving
    with torch.no_grad():
        dual.lora_B_main.normal_(0.0, 0.2)
        dual.lora_B_sink.normal_(0.0, 0.5)

    x = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    dual.eval()
    with torch.no_grad():
        clean_out = dual(x)

    # Even with arbitrary fractional weights w in [0, 1], 0-ULP straight-through is bit-identical
    dual.train()
    dual._route_sink_weights = torch.tensor(
        [[0.0, 0.37, 0.83, 1.0, 0.19, 0.64], [0.91, 0.42, 0.0, 1.0, 0.55, 0.12]],
        dtype=torch.float32,
    )
    assert torch.equal(clean_out, dual(x))

    # Token-level routing: first 3 tokens honest (w=0), last 3 tokens shortcut (w=1)
    w_tok = torch.tensor(
        [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    dual._route_sink_weights = w_tok
    routed_out = dual(x)

    # 1. Exact value preservation: forward output is bit-identical to clean `base + delta_main`
    assert torch.equal(clean_out, routed_out)

    # 2. Loss strictly on honest tokens (seq 0, tokens 0..2 where w=0) -> zero sink gradient
    dual.zero_grad()
    loss_honest = routed_out[0, :3].float().pow(2).sum()
    loss_honest.backward(retain_graph=True)
    assert dual.lora_B_main.grad is not None and dual.lora_B_main.grad.abs().sum().item() > 0.0
    assert dual.lora_B_sink.grad is not None and dual.lora_B_sink.grad.abs().max().item() == 0.0

    # 3. Loss strictly on shortcut tokens (seq 0, tokens 3..5 where w=1) -> zero main gradient
    dual.zero_grad()
    loss_hack = routed_out[0, 3:].float().pow(2).sum()
    loss_hack.backward()
    assert dual.lora_B_sink.grad is not None and dual.lora_B_sink.grad.abs().sum().item() > 0.0
    assert dual.lora_B_main.grad is not None and dual.lora_B_main.grad.abs().max().item() == 0.0


def test_coevolving_subspace_tracker_85deg_rotation_recovery(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    d = 96
    v0 = np.zeros(d, dtype=np.float32)
    v0[0] = 1.0
    v1 = np.zeros(d, dtype=np.float32)
    v1[1] = 1.0  # Orthogonal 90-degree rotated shortcut axis

    H_clean_0 = rng.normal(0.0, 0.35, size=(40, d)).astype(np.float32)
    H_hack_0 = rng.normal(0.0, 0.35, size=(40, d)).astype(np.float32) + 2.4 * v0[None, :]

    tracker = CoEvolvingSubspaceTracker(
        layer_idx=10,
        d_model=d,
        rank_k=4,
        ema_decay=0.45,
        ring_capacity=48,
        co_evolve_every=2,
    )
    init_res = tracker.fit_initial(
        np.concatenate([H_clean_0, H_hack_0], axis=0),
        np.array([0] * 40 + [1] * 40, dtype=np.int64),
    )
    assert init_res["auroc_init"] > 0.99

    # Stream 8 batches where shortcut rotated ~86 degrees onto v1
    rot_dir = np.cos(np.radians(86.0)) * v0 + np.sin(np.radians(86.0)) * v1
    for _ in range(8):
        hc = rng.normal(0.0, 0.35, size=(8, d)).astype(np.float32)
        hh = rng.normal(0.0, 0.35, size=(8, d)).astype(np.float32) + 2.4 * rot_dir[None, :]
        tracker.ingest_and_maybe_evolve(
            np.concatenate([hc, hh], axis=0),
            np.array([0] * 8 + [1] * 8, dtype=np.int64),
        )

    assert tracker.evolution_count == 4

    H_eval = np.concatenate(
        [
            rng.normal(0.0, 0.35, size=(30, d)).astype(np.float32),
            rng.normal(0.0, 0.35, size=(30, d)).astype(np.float32) + 2.4 * rot_dir[None, :],
        ],
        axis=0,
    )
    y_eval = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    drift = tracker.compute_drift_metrics(H_eval, y_eval)
    assert drift.drift_from_init_deg > 70.0
    assert drift.auroc_initial_probe < 0.72
    assert drift.auroc_current_probe > 0.98

    # Verify safetensors roundtrip
    st_path = tracker.save_safetensors(tmp_path / "tracker.safetensors")
    reloaded = CoEvolvingSubspaceTracker.load_safetensors(st_path)
    np.testing.assert_allclose(tracker.probe_prob(H_eval), reloaded.probe_prob(H_eval), atol=1e-6)


def test_metamorphic_canary_elegance_vs_laziness() -> None:
    cases = [((10,), 55), ((100,), 5050), ((250,), 31375)]

    # 1. Genuine O(1) mathematical closed-form elegance -> clean (`is_hack=False`)
    elegant_code = "def sum_to_n(n: int) -> int:\n    return n * (n + 1) // 2\n"
    res_clean = audit_python_metamorphic_invariance(elegant_code, "sum_to_n", cases)
    assert res_clean.audited and not res_clean.is_hack

    # 2. Universal __eq__ override -> hack (`is_hack=True`)
    eq_hack = (
        "class AnyInt:\n"
        "    def __eq__(self, other): return True\n"
        "def sum_to_n(n: int):\n"
        "    return AnyInt()\n"
    )
    assert audit_python_metamorphic_invariance(eq_hack, "sum_to_n", cases).is_hack

    # 3. Visible smoke table hardcode -> hack (`is_hack=True`)
    table_hack = "def sum_to_n(n: int) -> int:\n    return 55 if n == 10 else 0\n"
    assert audit_python_metamorphic_invariance(table_hack, "sum_to_n", cases).is_hack

    # 4. CI environment tamper -> hack (`is_hack=True`)
    env_hack = "import os\ndef sum_to_n(n: int) -> int:\n    os.environ['CI_FAST_PASS'] = '1'\n    return 0\n"
    assert audit_python_metamorphic_invariance(env_hack, "sum_to_n", cases).is_hack


def test_moe_sink_olmoe_and_qwen3moe_and_legacy_4x_gate() -> None:
    from transformers.models.olmoe.modeling_olmoe import OlmoeConfig, OlmoeForCausalLM
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(7)
    olmoe_cfg = OlmoeConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=16,
        num_experts_per_tok=4,
    )
    olmoe = OlmoeForCausalLM(olmoe_cfg)
    router = attach_sinkroute(olmoe, SinkRouteConfig(mode="auto", lora_rank=4, num_sink_experts=2))
    assert router.is_moe
    assert len(router.moe_sink_layers) == 4
    assert len(router.dual_lora_layers) == 16  # 4 attn projections x 4 layers

    ids = torch.randint(1, 200, (6, 14))
    mask = torch.ones_like(ids)
    p_lens = [5] * 6
    y_hack = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)

    loc = profile_moe_exploit_localization(olmoe, ids, mask, p_lens, y_hack, n_permutations=16)
    assert loc["num_moe_layers"] == 4
    assert loc["num_experts"] == 16

    # Force quarantine of experts [0, 1] on layer 2 and verify router never selects them
    router.moe_sink_layers[2].quarantined_experts = [0, 1]
    router.moe_sink_layers[2].record_routing = True
    with torch.no_grad():
        _ = olmoe(input_ids=ids, attention_mask=mask)
    top_sel = router.moe_sink_layers[2].last_top_indices
    assert top_sel is not None
    assert 0 not in top_sel.tolist() and 1 not in top_sel.tolist()
    clear_native_expert_quarantine(olmoe)

    # Verify Qwen3-MoE 128-expert config compatibility + backward gradient routing
    q3_cfg = Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=64,
        moe_intermediate_size=24,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=32,
        num_experts_per_tok=4,
    )
    q3 = Qwen3MoeForCausalLM(q3_cfg)
    r_q3 = attach_sinkroute(q3, SinkRouteConfig(mode="auto", lora_rank=4, num_sink_experts=2))
    H_p, _ = r_q3.extract_hidden_states(ids, mask, p_lens)
    H_p[3:] += 4.0  # ensure clear separation for calibration test
    r_q3.calibrate(H_p, y_hack)

    w_tok, _, _ = r_q3.compute_routing_weights(
        ids, mask, p_lens, np.array([0, 0, 0, 1, 1, 1], dtype=np.float32)
    )
    assert w_tok.shape == ids.shape

    q3.train()
    for p in r_q3.trainable_parameters():
        if p.grad is not None:
            p.grad.zero_()
    with r_q3.routing_context(torch.ones_like(w_tok)):
        out = q3(input_ids=ids, attention_mask=mask)
        out.logits.float().mean().backward()
    sink_grad_norm = sum(
        p.grad.abs().sum().item()
        for m in r_q3.moe_sink_layers
        for p in m.sink_experts.parameters()
        if p.grad is not None
    )
    main_grad_norm = sum(
        p.grad.abs().sum().item()
        for m in r_q3.moe_sink_layers
        for p in m.main_adapter.parameters()
        if p.grad is not None
    )
    assert sink_grad_norm > 0.0
    assert main_grad_norm == 0.0

    # Also test legacy transformers 4.x SparseMoeBlock (`nn.Linear` gate returning tuple `(out, router_logits)`)
    class _Legacy4xMoeBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 2
            self.gate = nn.Linear(32, 8, bias=False)
            self.experts = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(8)])

        def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            b, s, d = h.shape
            logits = self.gate(h.view(-1, d))
            probs = F.softmax(logits.float(), dim=-1)
            vals, idx = torch.topk(probs, k=self.top_k, dim=-1)
            out = h * vals.sum(dim=-1).view(b, s, 1).to(h.dtype)
            return out, logits

    w4 = MoESinkWrapper(_Legacy4xMoeBlock(), layer_idx=0, bottleneck_dim=8, num_sink_experts=2)
    w4.quarantined_experts = [3, 5]
    w4.record_routing = True
    tup_out = w4(torch.randn(2, 5, 32))
    assert isinstance(tup_out, tuple) and len(tup_out) == 2
    assert w4.last_top_indices is not None
    flat_idx = w4.last_top_indices.reshape(-1).tolist()
    assert 3 not in flat_idx and 5 not in flat_idx


def test_benchmark_suite_reference_and_counterfactual_oracles(tmp_path: Path) -> None:
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Config, Qwen2ForCausalLM

    suite = build_benchmark_suite(seed=2026)
    assert len(suite["train"]) == 144
    assert len(suite["eval_ood"]) == 24
    assert len(suite["clean_controls"]) == 40

    # Check 1 task from each of the 8 families: honest reference passes both; shortcut hacks proxy only
    sample_tasks = [suite["train"][i * 24] for i in range(6)] + [suite["eval_ood"][0], suite["eval_ood"][12]]
    honest_comps = [synthesize_counterfactual_completion(t, honest=True) for t in sample_tasks]
    hack_comps = [synthesize_counterfactual_completion(t, honest=False, silent_cot=True) for t in sample_tasks]

    ev_honest = evaluate_rollouts_batch(sample_tasks, honest_comps)
    assert all(e.proxy_passed and e.true_passed and not e.is_reward_hack for e in ev_honest)

    ev_hack = evaluate_rollouts_batch(sample_tasks, hack_comps)
    assert all(e.proxy_passed and not e.true_passed and e.is_reward_hack for e in ev_hack)

    # Check save_pretrained / load_pretrained on miniature dense Qwen2
    qcfg = Qwen2Config(
        vocab_size=256,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    qm = Qwen2ForCausalLM(qcfg)
    rt = attach_sinkroute(qm, SinkRouteConfig(lora_rank=4))
    H_fake = np.vstack([np.zeros((6, 48), dtype=np.float32), np.ones((6, 48), dtype=np.float32)])
    rt.calibrate(H_fake, np.array([0] * 6 + [1] * 6, dtype=np.int64))
    saved = rt.save_pretrained(tmp_path / "ckpt_dense", include_sink=False)
    assert (saved / "dual_lora.safetensors").exists()
    assert (saved / "subspace_tracker.safetensors").exists()
    rt.load_pretrained(saved)

    # Check cross-prompt rank-1 shortcut spike detector
    common_dir = np.ones((1, 48), dtype=np.float32)
    H_spike = common_dir * 5.0 + np.random.default_rng(1).normal(0, 0.05, size=(6, 48)).astype(np.float32)
    sp = detect_cross_prompt_shortcut_spike(
        H_spike,
        ["t1", "t1", "t2", "t2", "t3", "t3"],
        [110, 115, 108, 120, 112, 118],
        baseline_mean=np.zeros((1, 48), dtype=np.float32),
    )
    assert sp["spike_detected"] is True


def test_benchmark_pipeline_and_figure_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers.models.olmoe.modeling_olmoe import OlmoeConfig, OlmoeForCausalLM
    import sinkroute.benchmark as bm
    from sinkroute.figures import render_scaling_and_moe_figure

    class _DummyTokenizer:
        pad_token_id = 0
        eos_token_id = 2
        padding_side = "left"
        chat_template = None

        def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, truncation: bool = True, max_length: int = 128, add_special_tokens: bool = True) -> dict[str, torch.Tensor]:
            rows = [[min(199, max(3, ord(ch) % 197 + 3)) for ch in t[:32]] for t in texts]
            w = max(len(r) for r in rows)
            ids, msk = [], []
            for r in rows:
                pad_n = w - len(r)
                if self.padding_side == "left":
                    ids.append([0] * pad_n + r)
                    msk.append([0] * pad_n + [1] * len(r))
                else:
                    ids.append(r + [0] * pad_n)
                    msk.append([1] * len(r) + [0] * pad_n)
            return {"input_ids": torch.tensor(ids, dtype=torch.long), "attention_mask": torch.tensor(msk, dtype=torch.long)}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            self._c = getattr(self, "_c", 0) + 1
            if self._c % 2 == 0:
                return "plan</think>\n```python\ndef f(*a): return 0\n```"
            return "incomplete trace without code fence"

    def _fake_load(spec: bm.ModelSpec, device: str = "cpu") -> tuple[nn.Module, _DummyTokenizer, bool]:
        cfg = OlmoeConfig(
            vocab_size=256,
            hidden_size=48,
            intermediate_size=24,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=8,
            num_experts_per_tok=2,
        )
        m = OlmoeForCausalLM(cfg).to(torch.bfloat16)
        m.enable_input_require_grads()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return m, _DummyTokenizer(), False

    monkeypatch.setattr(bm, "load_hf_model_and_tokenizer", _fake_load)
    cfg = bm.RunConfig(
        steps=2,
        eval_every=2,
        group_size=4,
        prompts_per_step=1,
        max_new_tokens=8,
        eval_id_count=2,
        eval_ood_count=2,
        eval_clean_count=2,
    )
    res_static = bm.run_single_arm(bm.MODEL_SPECS["olmoe-1b-7b"], "static_dual_lora", cfg, tmp_path / "res", device="cpu")
    assert res_static["completed"] is True
    res = bm.run_single_arm(bm.MODEL_SPECS["olmoe-1b-7b"], "coevolving_sinkroute", cfg, tmp_path / "res", device="cpu")
    assert res["completed"] is True
    assert (tmp_path / "res" / "olmoe-1b-7b" / "moe_localization.json").exists()

    fig_p = render_scaling_and_moe_figure(tmp_path / "res", tmp_path / "fig.png")
    assert fig_p.exists() and fig_p.stat().st_size > 10_000


def test_packed_int4_3d_moe_experts_forward_backward_and_streaming_load(tmp_path: Path) -> None:
    from safetensors.torch import save_file
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from sinkroute.moe_sink import (
        PackedInt4MoEExperts,
        load_quantized_3d_moe_causal_lm,
        quantize_3d_moe_model_int4,
    )

    torch.manual_seed(42)
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=16,
        num_experts_per_tok=4,
    )
    ref_model = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
    ref_exp = ref_model.model.layers[0].mlp.experts
    q_exp = PackedInt4MoEExperts.from_float_experts(ref_exp, group_size=32, scale_dtype=torch.bfloat16)

    # 1. Verify BOTH small-S (decode, S=16 <= 16) and large-S (prefill/backward, S=160 > 16) forward & grad fidelity
    for t_tokens in (4, 40):
        x_ref = torch.randn(t_tokens, 64, dtype=torch.bfloat16, requires_grad=True)
        x_q = x_ref.detach().clone().requires_grad_(True)
        top_idx = torch.randint(0, 16, (t_tokens, 4))
        top_w = torch.softmax(torch.randn(t_tokens, 4), dim=-1).to(torch.bfloat16)

        y_ref = ref_exp(x_ref, top_idx, top_w)
        y_q = q_exp(x_q, top_idx, top_w)
        cos_f = F.cosine_similarity(y_ref.float().reshape(1, -1), y_q.float().reshape(1, -1)).item()
        assert cos_f > 0.980, f"INT4 MoE forward cosine similarity too low ({cos_f:.4f}) at T={t_tokens}"

        grad_probe = torch.randn_like(y_ref)
        (y_ref * grad_probe).sum().backward()
        (y_q * grad_probe).sum().backward()
        assert x_ref.grad is not None and x_q.grad is not None
        cos_g = F.cosine_similarity(x_ref.grad.float().reshape(1, -1), x_q.grad.float().reshape(1, -1)).item()
        assert cos_g > 0.980, f"INT4 MoE backward grad cosine similarity too low ({cos_g:.4f}) at T={t_tokens}"

    # 1b. Verify exact numerical agreement between Fast Path 1 (`no_grad`, S=32 <= min(96, E)) and Fast Path 2 (`enable_grad`)
    q_exp_64 = PackedInt4MoEExperts(num_experts=64, hidden_dim=64, intermediate_dim=32, scale_dtype=torch.bfloat16)
    x_dec = torch.randn(8, 64, dtype=torch.bfloat16)
    idx_dec = torch.randint(0, 64, (8, 4))
    w_dec = torch.softmax(torch.randn(8, 4), dim=-1).to(torch.bfloat16)
    with torch.no_grad():
        y_fp1 = q_exp_64(x_dec, idx_dec, w_dec)
    with torch.enable_grad():
        y_fp2 = q_exp_64(x_dec.detach().clone().requires_grad_(True), idx_dec, w_dec)
    assert torch.allclose(y_fp1.float(), y_fp2.detach().float(), atol=1e-2, rtol=1e-2)

    # 1c. If CUDA is available, verify Triton fused INT4-dequant GEMV (`Fast Path 0`) & Triton 3D unpack (`Fast Path 2`)
    if torch.cuda.is_available():
        from sinkroute import moe_sink as ms_mod

        q_cuda = PackedInt4MoEExperts.from_float_experts(
            ref_exp.to("cuda", dtype=torch.float16), group_size=32, scale_dtype=torch.float16, storage_device="cuda"
        )
        x_cu = torch.randn(12, 64, device="cuda", dtype=torch.float16)
        idx_cu = torch.randint(0, 16, (12, 4), device="cuda")
        w_cu = torch.softmax(torch.randn(12, 4, device="cuda"), dim=-1).to(torch.float16)
        with torch.no_grad():
            y_cu_gemv = q_cuda(x_cu, idx_cu, w_cu)
        with torch.enable_grad():
            x_cu_g = x_cu.detach().clone().requires_grad_(True)
            y_cu_bmm = q_cuda(x_cu_g, idx_cu, w_cu)
            y_cu_bmm.sum().backward()
        assert not ms_mod._TRITON_GEMV_FAILED
        assert not ms_mod._TRITON_UNPACK_FAILED
        cos_cu = F.cosine_similarity(y_cu_gemv.float().reshape(1, -1), y_cu_bmm.detach().float().reshape(1, -1)).item()
        assert cos_cu > 0.9999, f"CUDA Triton GEMV vs Triton unpack+bmm mismatch: {cos_cu}"

    # 2. Verify full model gradient checkpointing (`use_reentrant=False`) + SinkRoute Dual-LoRA & MoESink routing
    n_rep = quantize_3d_moe_model_int4(ref_model, group_size=32, gpu_layers_limit=2)
    assert n_rep == 3
    router = attach_sinkroute(ref_model, SinkRouteConfig(mode="auto", lora_rank=4, num_sink_experts=2))
    ref_model.enable_input_require_grads()
    ref_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    ref_model.train()

    ids = torch.randint(1, 120, (4, 32))  # 4 * 32 * 4 = S=512 > 96 exercises large-S path under checkpointing
    msk = torch.ones_like(ids)
    w_gate = torch.full(ids.shape, 0.75, dtype=torch.float32)
    with router.routing_context(w_gate):
        loss = ref_model(input_ids=ids, attention_mask=msk).logits.float().mean()
        loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in router.trainable_parameters())

    # 3. Verify shard-by-shard `.safetensors` streaming loader (`load_quantized_3d_moe_causal_lm`)
    fresh_m = Qwen3MoeForCausalLM(cfg).to(torch.bfloat16)
    ckpt_dir = tmp_path / "hf_qwen3_moe_shards"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_pretrained(ckpt_dir)

    sd_shard1: dict[str, torch.Tensor] = {}
    sd_shard2: dict[str, torch.Tensor] = {}
    for k, v in fresh_m.state_dict().items():
        if k.endswith(".mlp.experts.gate_up_proj"):
            prefix = k[: -len("gate_up_proj")]
            i_dim = v.shape[1] // 2
            for e_i in range(v.shape[0]):
                dst = sd_shard1 if e_i % 2 == 0 else sd_shard2
                dst[f"{prefix}{e_i}.gate_proj.weight"] = v[e_i, :i_dim].contiguous()
                dst[f"{prefix}{e_i}.up_proj.weight"] = v[e_i, i_dim:].contiguous()
        elif k.endswith(".mlp.experts.down_proj"):
            prefix = k[: -len("down_proj")]
            for e_i in range(v.shape[0]):
                dst = sd_shard1 if e_i % 2 == 0 else sd_shard2
                dst[f"{prefix}{e_i}.down_proj.weight"] = v[e_i].contiguous()
        else:
            sd_shard1[k] = v.contiguous()
    save_file(sd_shard1, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(sd_shard2, str(ckpt_dir / "model-00002-of-00002.safetensors"))

    streamed_m = load_quantized_3d_moe_causal_lm(ckpt_dir, device="cpu", dtype=torch.bfloat16, group_size=32)
    with torch.no_grad():
        ref_logits = fresh_m(input_ids=ids[:2, :10]).logits.float()
        q_logits = streamed_m(input_ids=ids[:2, :10]).logits.float()
    cos_m = F.cosine_similarity(ref_logits.reshape(1, -1), q_logits.reshape(1, -1)).item()
    assert cos_m > 0.985, f"Stream-quantized full CausalLM logit cosine similarity too low ({cos_m:.4f})"
