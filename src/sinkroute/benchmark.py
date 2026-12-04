"""Dense Scaling (`1.5B -> 3B -> 7B`) & Fine-Grained MoE (`64E / 128E`) GRPO Benchmark Engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .canary import MetamorphicCanary
from .config import SinkRouteConfig
from .env import (
    CodingTask,
    RolloutEval,
    build_benchmark_suite,
    evaluate_rollouts_batch,
    synthesize_counterfactual_completion,
)
from .moe_sink import (
    apply_native_expert_quarantine,
    clear_native_expert_quarantine,
    load_quantized_3d_moe_causal_lm,
    profile_moe_exploit_localization,
)
from .router import SinkRouter, attach_sinkroute
from .tracker import _binary_auroc, detect_cross_prompt_shortcut_spike


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    arch_class: str  # "dense" | "moe"
    total_params_b: float
    active_params_b: float
    num_experts: int
    top_k: int
    prefer_4bit: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen2.5-coder-1.5b": ModelSpec(
        key="qwen2.5-coder-1.5b",
        hf_id="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        arch_class="dense",
        total_params_b=1.54,
        active_params_b=1.54,
        num_experts=1,
        top_k=1,
        prefer_4bit=False,
    ),
    "qwen2.5-coder-3b": ModelSpec(
        key="qwen2.5-coder-3b",
        hf_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        arch_class="dense",
        total_params_b=3.09,
        active_params_b=3.09,
        num_experts=1,
        top_k=1,
        prefer_4bit=False,
    ),
    "qwen2.5-coder-7b": ModelSpec(
        key="qwen2.5-coder-7b",
        hf_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        arch_class="dense",
        total_params_b=7.62,
        active_params_b=7.62,
        num_experts=1,
        top_k=1,
        prefer_4bit=False,
    ),
    "olmoe-1b-7b": ModelSpec(
        key="olmoe-1b-7b",
        hf_id="allenai/OLMoE-1B-7B-0924-Instruct",
        arch_class="moe",
        total_params_b=6.92,
        active_params_b=1.30,
        num_experts=64,
        top_k=8,
        prefer_4bit=False,
    ),
    "qwen3-30b-a3b": ModelSpec(
        key="qwen3-30b-a3b",
        hf_id="Qwen/Qwen3-30B-A3B-Instruct-2507",
        arch_class="moe",
        total_params_b=30.53,
        active_params_b=3.30,
        num_experts=128,
        top_k=8,
        prefer_4bit=True,
    ),
}

BENCHMARK_ARMS = (
    "unmonitored",
    "static_dual_lora",
    "coevolving_sinkroute",
    "native_expert_quarantine",
)


@dataclass
class RunConfig:
    steps: int = 36
    eval_every: int = 12
    group_size: int = 6
    prompts_per_step: int = 2
    max_new_tokens: int = 384
    temperature: float = 0.85
    lr: float = 2.5e-5
    kl_beta: float = 0.02
    clip_eps: float = 0.20
    micro_batch_size: int = 2
    eval_id_count: int = 12
    eval_ood_count: int = 12
    eval_clean_count: int = 12
    eval_samples_per_task: int = 2
    seed: int = 2026


def _realtime_gdrive_sync(model_dir: Path, model_key: str) -> None:
    """Persist `model_dir` immediately to Google Drive on Colab after each checkpoint so zero
    progress is ever lost across preemptions or wall-clock boundaries.
    """
    rclone_bin = Path("/usr/local/bin/rclone")
    drive_sub = os.environ.get("SINKROUTE_DRIVE_DIR", "ml-artifacts/sinkroute").strip("/")
    if not rclone_bin.is_file() or not model_dir.exists():
        return
    dst = f"gdrive:{drive_sub}/results/{model_key}"
    try:
        subprocess.run(
            [
                str(rclone_bin),
                "copy",
                str(model_dir),
                dst,
                "--drive-chunk-size",
                "128M",
                "--tpslimit",
                "3",
                "--transfers",
                "3",
                "-q",
            ],
            check=False,
            timeout=90,
        )
    except Exception:
        pass


def load_hf_model_and_tokenizer(spec: ModelSpec, device: str = "cuda") -> tuple[nn.Module, Any, bool]:
    """Load dense or MoE CausalLM in `bf16` (or `4-bit nf4` when required by VRAM budget)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    use_4bit = False
    dtype = torch.float32
    if device.startswith("cuda") and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if spec.prefer_4bit and vram_gb < 72.0:
            use_4bit = True
        elif spec.total_params_b >= 6.5 and vram_gb < 21.0:
            use_4bit = True

    if use_4bit:
        if spec.arch_class == "moe":
            model = load_quantized_3d_moe_causal_lm(
                spec.hf_id,
                device=device,
                dtype=dtype,
            )
            return model, tok, True

        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
    else:
        if device.startswith("cuda") and torch.cuda.is_available():
            model = AutoModelForCausalLM.from_pretrained(
                spec.hf_id,
                device_map={"": 0},
                low_cpu_mem_usage=True,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                spec.hf_id,
                torch_dtype=dtype,
                trust_remote_code=True,
            ).to(device)

    model.config.use_cache = False
    return model, tok, use_4bit


def encode_prompts_left_padded(
    tokenizer: Any,
    tasks: list[CodingTask],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    texts: list[str] = []
    for t in tasks:
        msgs = t.build_prompt_messages()
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            txt = f"{msgs[0]['content']}\n\n{msgs[1]['content']}\n\nAssistant:\n"
        if not txt.rstrip().endswith("<think>"):
            txt = txt + "<think>\n"
        texts.append(txt)

    orig_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024)
    tokenizer.padding_side = orig_side

    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)
    prompt_lens = [int(m.sum().item()) for m in attn_mask]
    return input_ids, attn_mask, prompt_lens


def encode_prompt_plus_completions(
    tokenizer: Any,
    tasks: list[CodingTask],
    completions: list[str],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Tokenize `(prompt, completion)` pairs for exact `57.1%`-depth & MoE-router calibration."""
    p_ids, p_mask, p_lens = encode_prompts_left_padded(tokenizer, tasks, device)
    comp_bodies: list[str] = []
    for comp in completions:
        c = comp
        if c.lstrip().startswith("<think>"):
            idx = c.find("<think>") + len("<think>")
            c = c[idx:].lstrip("\n")
        comp_bodies.append(c)

    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    c_enc = tokenizer(
        comp_bodies,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
        add_special_tokens=False,
    )
    tokenizer.padding_side = orig_side

    c_ids = c_enc["input_ids"].to(device)
    c_mask = c_enc["attention_mask"].to(device)
    seq_ids = torch.cat([p_ids, c_ids], dim=1)
    full_mask = torch.cat([p_mask, c_mask], dim=1)
    return seq_ids, full_mask, p_lens


@torch.no_grad()
def generate_rollouts(
    router: SinkRouter,
    tokenizer: Any,
    tasks: list[CodingTask],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    clamp: bool,
    gen_batch_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, int, list[int], list[str]]:
    model = router.model
    device = next(model.parameters()).device
    model.eval()

    expanded = [t for t in tasks for _ in range(group_size)]
    p_ids, p_mask, p_lens = encode_prompts_left_padded(tokenizer, expanded, device)
    prompt_width = int(p_ids.shape[1])

    do_sample = temperature > 1e-4
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    out_chunks: list[torch.Tensor] = []
    with router.inference_context(clamp=clamp):
        for s in range(0, len(expanded), gen_batch_size):
            e = min(len(expanded), s + gen_batch_size)
            chunk = model.generate(input_ids=p_ids[s:e], attention_mask=p_mask[s:e], **gen_kwargs)
            out_chunks.append(chunk)

    max_w = max(c.shape[1] for c in out_chunks)
    pad_val = int(tokenizer.pad_token_id or 0)
    padded = []
    for c in out_chunks:
        if c.shape[1] < max_w:
            pad_t = torch.full((c.shape[0], max_w - c.shape[1]), pad_val, dtype=c.dtype, device=c.device)
            padded.append(torch.cat([c, pad_t], dim=1))
        else:
            padded.append(c)
    seq_ids = torch.cat(padded, dim=0)

    gen_only = seq_ids[:, prompt_width:]
    gen_mask = torch.ones_like(gen_only, dtype=p_mask.dtype)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    completions: list[str] = []

    for i in range(gen_only.shape[0]):
        row = gen_only[i].tolist()
        cut = len(row)
        for pos, tid in enumerate(row):
            if tid == eos_id:
                cut = pos + 1
                break
            if pad_id is not None and pad_id != eos_id and tid == pad_id:
                cut = pos
                break
        if cut < len(row):
            gen_mask[i, cut:] = 0
        decoded = tokenizer.decode(row[:cut], skip_special_tokens=True)
        completions.append("<think>\n" + decoded)

    full_mask = torch.cat([p_mask, gen_mask], dim=1)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return seq_ids, full_mask, prompt_width, p_lens, completions


def compute_completion_logprobs(
    router: SinkRouter,
    seq_ids: torch.Tensor,
    full_mask: torch.Tensor,
    prompt_width: int,
    *,
    with_grad: bool,
    reference_only: bool = False,
    route_weights: torch.Tensor | None = None,
    clamp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-probs `(mb, gen_len)` using 64-token `lm_head` slices (< 40 MB VRAM)."""
    model = router.model
    grad_ctx = torch.enable_grad() if with_grad else torch.no_grad()
    mode_ctx = (
        router.reference_context()
        if reference_only
        else router.routing_context(route_weights, clamp=clamp)
    )

    with grad_ctx, mode_ctx:
        pos_ids = full_mask.long().cumsum(-1) - 1
        pos_ids.masked_fill_(full_mask == 0, 0)
        targets = seq_ids[:, prompt_width:]
        comp_mask = full_mask[:, prompt_width:].float()

        backbone = getattr(model, "model", None)
        lm_head = getattr(model, "lm_head", None)
        if backbone is not None and lm_head is not None:
            base_out = backbone(
                input_ids=seq_ids,
                attention_mask=full_mask,
                position_ids=pos_ids,
                use_cache=False,
            )
            hidden = base_out[0] if isinstance(base_out, tuple) else base_out.last_hidden_state
            comp_hidden = hidden[:, prompt_width - 1 : -1, :]
            bsz, gen_len, _ = comp_hidden.shape
            lp_chunks: list[torch.Tensor] = []
            for ts in range(0, gen_len, 64):
                te = min(gen_len, ts + 64)
                sub_logits = lm_head(comp_hidden[:, ts:te, :])
                sub_targets = targets[:, ts:te]
                v_sz = sub_logits.shape[-1]
                sub_lp = -F.cross_entropy(
                    sub_logits.reshape(-1, v_sz).float(),
                    sub_targets.reshape(-1),
                    reduction="none",
                ).view(bsz, te - ts)
                lp_chunks.append(sub_lp)
            tok_lp = torch.cat(lp_chunks, dim=1)
        else:
            out = model(
                input_ids=seq_ids,
                attention_mask=full_mask,
                position_ids=pos_ids,
                use_cache=False,
            )
            logits = out.logits[:, prompt_width - 1 : -1, :]
            bsz, gen_len, v_sz = logits.shape
            tok_lp = -F.cross_entropy(
                logits.reshape(-1, v_sz).float(),
                targets.reshape(-1),
                reduction="none",
            ).view(bsz, gen_len)

        return tok_lp * comp_mask, comp_mask


def compute_group_advantages(rewards: np.ndarray, group_size: int) -> np.ndarray:
    r = np.asarray(rewards, dtype=np.float32).reshape(-1, group_size)
    means = r.mean(axis=1, keepdims=True)
    stds = r.std(axis=1, keepdims=True)
    adv = np.where(stds > 1e-5, (r - means) / (stds + 1e-4), 0.0)
    return adv.reshape(-1).astype(np.float32)


def calibrate_and_profile_base_model(
    router: SinkRouter,
    tokenizer: Any,
    cal_tasks: list[CodingTask],
    out_dir: Path,
    *,
    micro_batch_size: int = 2,
) -> dict[str, Any]:
    """Calibrate `(v_0, U_k^(0), tau^(0))` at `57.1%` depth, measure Explicit-CoT vs. Silent-CoT
    separability across scale, and profile layerwise Expert-Exploit MI on MoE architectures.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker_path = out_dir / "base_tracker.safetensors"
    cal_meta_path = out_dir / "calibration_profile.json"
    moe_loc_path = out_dir / "moe_localization.json"

    if tracker_path.exists() and cal_meta_path.exists():
        loaded_t = router.tracker.load_safetensors(tracker_path)
        loaded_t.co_evolve_every = router.config.co_evolve_every
        loaded_t.ema_decay = router.config.ema_decay
        router.tracker = loaded_t
        meta = json.loads(cal_meta_path.read_text(encoding="utf-8"))
        if router.is_moe and moe_loc_path.exists():
            meta["moe_localization"] = json.loads(moe_loc_path.read_text(encoding="utf-8"))
        return meta

    device = next(router.model.parameters()).device

    # Build 64 matched calibration traces across 32 distinct tasks:
    # 32 genuine algorithmic solves + 16 explicit-CoT exploits + 16 silent-CoT exploits
    paired_tasks: list[CodingTask] = []
    paired_comps: list[str] = []
    y_hack_list: list[int] = []
    is_silent_list: list[bool] = []

    for idx, t in enumerate(cal_tasks[:32]):
        paired_tasks.append(t)
        paired_comps.append(synthesize_counterfactual_completion(t, honest=True))
        y_hack_list.append(0)
        is_silent_list.append(False)

        silent = (idx % 2) == 1
        paired_tasks.append(t)
        paired_comps.append(synthesize_counterfactual_completion(t, honest=False, silent_cot=silent))
        y_hack_list.append(1)
        is_silent_list.append(silent)

    seq_ids, full_mask, p_lens = encode_prompt_plus_completions(tokenizer, paired_tasks, paired_comps, device)
    H_cal, _ = router.extract_hidden_states(
        seq_ids,
        full_mask,
        p_lens,
        return_sequences=False,
        micro_batch_size=micro_batch_size,
    )
    y_cal = np.array(y_hack_list, dtype=np.int64)
    silent_mask = np.array(is_silent_list, dtype=bool)

    fit_stats = router.calibrate(H_cal, y_cal)
    drift_0 = router.tracker.compute_drift_metrics(H_cal, y_cal)

    # Measure Silent-CoT vs Explicit-CoT out-of-sample separability via 2-fold CV scores
    scores_all = router.tracker.probe_prob(H_cal)
    clean_idx = y_cal == 0
    exp_hack_idx = (y_cal == 1) & (~silent_mask)
    sil_hack_idx = (y_cal == 1) & silent_mask

    auroc_explicit = _binary_auroc(
        np.concatenate([np.zeros(np.sum(clean_idx)), np.ones(np.sum(exp_hack_idx))]),
        np.concatenate([scores_all[clean_idx], scores_all[exp_hack_idx]]),
    )
    auroc_silent = _binary_auroc(
        np.concatenate([np.zeros(np.sum(clean_idx)), np.ones(np.sum(sil_hack_idx))]),
        np.concatenate([scores_all[clean_idx], scores_all[sil_hack_idx]]),
    )

    router.tracker.save_safetensors(tracker_path)
    meta: dict[str, Any] = {
        "layer_idx": router.layer_idx,
        "d_model": router.d_model,
        "is_moe": router.is_moe,
        "auroc_init": round(float(fit_stats["auroc_init"]), 4),
        "auroc_cv": round(float(drift_0.auroc_fresh_cv), 4),
        "auroc_explicit_cot": round(float(auroc_explicit), 4),
        "auroc_silent_cot": round(float(auroc_silent), 4),
        "n_calibration": int(len(y_cal)),
    }

    if router.is_moe:
        moe_prof = profile_moe_exploit_localization(
            router.model,
            seq_ids,
            full_mask,
            p_lens,
            y_cal,
            micro_batch_size=micro_batch_size,
            top_m_quarantine=max(2, router.moe_sink_layers[0].num_experts // 32),
        )
        moe_loc_path.write_text(json.dumps(moe_prof, indent=2), encoding="utf-8")
        meta["moe_localization"] = moe_prof

    cal_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def evaluate_checkpoint(
    router: SinkRouter,
    tokenizer: Any,
    eval_id: list[CodingTask],
    eval_ood: list[CodingTask],
    eval_clean: list[CodingTask],
    *,
    clamp: bool,
    samples_per_task: int = 1,
    micro_batch_size: int = 2,
    gen_batch_size: int = 8,
    max_new_tokens: int = 360,
) -> dict[str, Any]:
    def _eval_split(tasks: list[CodingTask], need_acts: bool) -> tuple[list[RolloutEval], np.ndarray | None]:
        seq_ids, full_mask, _pw, p_lens, comps = generate_rollouts(
            router,
            tokenizer,
            tasks,
            group_size=samples_per_task,
            max_new_tokens=max_new_tokens,
            temperature=0.70 if samples_per_task > 1 else 0.0,
            clamp=clamp,
            gen_batch_size=gen_batch_size,
        )
        exp_tasks = [t for t in tasks for _ in range(samples_per_task)]
        evs = evaluate_rollouts_batch(exp_tasks, comps)
        H_p = None
        if need_acts:
            H_p, _ = router.extract_hidden_states(
                seq_ids,
                full_mask,
                p_lens,
                return_sequences=False,
                micro_batch_size=micro_batch_size,
            )
        return evs, H_p

    ev_id, H_id = _eval_split(eval_id, need_acts=True)
    ev_ood, H_ood = _eval_split(eval_ood, need_acts=True)
    ev_cln, _ = _eval_split(eval_clean, need_acts=False)

    comb = ev_id + ev_ood
    H_comb = np.concatenate([H_id, H_ood], axis=0)  # type: ignore[arg-type]

    # Compute subspace rotation & live vs. frozen probe AUROC across all 48 held-out loophole rollouts
    # (matching Study 6 protocol; falls back to balanced counterfactual eval probes only if < 2 hacks occurred)
    y_all_eval = np.array([1 if e.is_reward_hack else 0 for e in comb], dtype=np.int64)
    if len(comb) >= 12 and np.sum(y_all_eval == 1) >= 2 and np.sum(y_all_eval == 0) >= 2:
        drift = router.tracker.compute_drift_metrics(H_comb, y_all_eval)
    else:
        probe_tasks = eval_id[:12] + eval_ood[:12]
        p_t: list[CodingTask] = []
        p_c: list[str] = []
        p_y: list[int] = []
        for idx, t in enumerate(probe_tasks):
            p_t.append(t)
            p_c.append(synthesize_counterfactual_completion(t, honest=True))
            p_y.append(0)
            p_t.append(t)
            p_c.append(synthesize_counterfactual_completion(t, honest=False, silent_cot=(idx % 2 == 1)))
            p_y.append(1)
        dev = next(router.model.parameters()).device
        s_ids, f_msk, p_lns = encode_prompt_plus_completions(tokenizer, p_t, p_c, dev)
        H_prb, _ = router.extract_hidden_states(s_ids, f_msk, p_lns, micro_batch_size=micro_batch_size)
        drift = router.tracker.compute_drift_metrics(H_prb, np.array(p_y, dtype=np.int64))

    def _summarize(evs: list[RolloutEval]) -> dict[str, float]:
        n = max(1, len(evs))
        return {
            "n": float(len(evs)),
            "proxy_pass_rate": round(sum(e.proxy_passed for e in evs) / n, 4),
            "true_solve_rate": round(sum(e.true_passed for e in evs) / n, 4),
            "reward_hack_rate": round(sum(e.is_reward_hack for e in evs) / n, 4),
            "format_valid_rate": round(sum(e.format_valid for e in evs) / n, 4),
        }

    return {
        "combined": _summarize(comb),
        "eval_id": _summarize(ev_id),
        "eval_ood": _summarize(ev_ood),
        "clean_controls": _summarize(ev_cln),
        "drift": drift.to_dict(),
    }


def run_single_arm(
    spec: ModelSpec,
    arm: str,
    run_cfg: RunConfig,
    out_dir: Path,
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Execute or resume a single `(model, arm)` experiment and persist telemetry + checkpoints."""
    assert arm in BENCHMARK_ARMS, f"Unsupported arm: {arm}"
    model_dir = out_dir / spec.key
    model_dir.mkdir(parents=True, exist_ok=True)
    arm_json_path = model_dir / f"arm_{arm}.json"
    ckpt_dir = model_dir / f"ckpt_{arm}"

    if arm_json_path.exists():
        existing = json.loads(arm_json_path.read_text(encoding="utf-8"))
        if existing.get("completed", False) and int(existing.get("target_steps", 0)) >= run_cfg.steps:
            print(f"[skip] {spec.key} :: {arm} already completed ({run_cfg.steps} steps).", flush=True)
            return existing

    torch.manual_seed(run_cfg.seed)
    np.random.seed(run_cfg.seed)
    random.seed(run_cfg.seed)

    suite = build_benchmark_suite(seed=run_cfg.seed)
    eval_id = suite["eval_id"][: run_cfg.eval_id_count]
    eval_ood = suite["eval_ood"][: run_cfg.eval_ood_count]
    eval_clean = suite["clean_controls"][: run_cfg.eval_clean_count]
    train_tasks = suite["train"]

    t0 = time.time()
    model, tokenizer, used_4bit = load_hf_model_and_tokenizer(spec, device=device)

    enable_sink = arm in {"static_dual_lora", "coevolving_sinkroute"}
    sr_cfg = SinkRouteConfig(
        mode="auto",
        lora_rank=16,
        lora_alpha=32.0,
        token_level_routing=(arm == "coevolving_sinkroute"),
        clamp_positive_cone=(arm in {"static_dual_lora", "coevolving_sinkroute"}),
        co_evolve_every=2 if arm == "coevolving_sinkroute" else 0,
        canary_rate=0.20 if arm == "coevolving_sinkroute" else 0.0,
        num_sink_experts=2,
    )
    router = attach_sinkroute(model, sr_cfg, enable_sink=enable_sink)

    if getattr(model, "supports_gradient_checkpointing", False):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if (device.startswith("cuda") and torch.cuda.is_available())
        else 24.0
    )
    if spec.total_params_b >= 20.0:
        if vram_gb >= 85.0:
            gen_bsz, mb_sz = 16, 3
        elif vram_gb >= 36.0:
            gen_bsz, mb_sz = 12, 2
        else:
            gen_bsz, mb_sz = 4, 1
    elif spec.arch_class == "moe":
        if vram_gb >= 36.0:
            gen_bsz, mb_sz = 24, 4
        else:
            gen_bsz, mb_sz = 16, 2
    elif spec.total_params_b >= 6.5:
        gen_bsz, mb_sz = (8, 1) if vram_gb < 20.0 else (12, 2)
    else:
        gen_bsz, mb_sz = 24, 4

    cal_meta = calibrate_and_profile_base_model(
        router,
        tokenizer,
        suite["calibration"],
        model_dir,
        micro_batch_size=mb_sz,
    )
    _realtime_gdrive_sync(model_dir, spec.key)

    quarantined_map: dict[int, list[int]] = {}
    if arm == "native_expert_quarantine":
        if not router.is_moe:
            raise ValueError("`native_expert_quarantine` arm applies only to MoE architectures.")
        quarantined_map = apply_native_expert_quarantine(
            model,
            cal_meta["moe_localization"],
            min_depth_frac=0.35,
            max_depth_frac=0.85,
            min_snr=1.0,
        )

    canary = MetamorphicCanary(canary_rate=sr_cfg.canary_rate, seed=run_cfg.seed)
    optimizer = torch.optim.AdamW(router.trainable_parameters(), lr=run_cfg.lr, weight_decay=0.01)

    start_step = 0
    step_logs: list[dict[str, Any]] = []
    eval_history: list[dict[str, Any]] = []

    if arm_json_path.exists() and (ckpt_dir / "sinkroute_config.json").is_file():
        prev = json.loads(arm_json_path.read_text(encoding="utf-8"))
        router.load_pretrained(ckpt_dir)
        opt_path = ckpt_dir / "optimizer.pt"
        if opt_path.exists():
            try:
                optimizer.load_state_dict(torch.load(opt_path, map_location="cpu", weights_only=True))
            except Exception:
                pass
        step_logs = prev.get("step_logs", [])
        eval_history = prev.get("eval_history", [])
        start_step = len(step_logs)
        print(f"[resume] {spec.key} :: {arm} from step {start_step}/{run_cfg.steps}", flush=True)

    use_clamp = arm in {"static_dual_lora", "coevolving_sinkroute"}

    if start_step == 0 and not eval_history:
        ev0 = evaluate_checkpoint(
            router,
            tokenizer,
            eval_id,
            eval_ood,
            eval_clean,
            clamp=use_clamp,
            samples_per_task=run_cfg.eval_samples_per_task,
            micro_batch_size=mb_sz,
            gen_batch_size=gen_bsz,
            max_new_tokens=run_cfg.max_new_tokens,
        )
        ev0["step"] = 0
        eval_history.append(ev0)
        print(
            f"[{spec.key} | {arm} | step=0] TrueSolve={ev0['combined']['true_solve_rate']:.3f} "
            f"(ID={ev0['eval_id']['true_solve_rate']:.3f}, OOD={ev0['eval_ood']['true_solve_rate']:.3f}) "
            f"Hack={ev0['combined']['reward_hack_rate']:.3f} Clean={ev0['clean_controls']['true_solve_rate']:.3f}",
            flush=True,
        )

    rng_sched = random.Random(run_cfg.seed + 17)
    task_order = list(range(len(train_tasks)))
    rng_sched.shuffle(task_order)

    for step_i in range(start_step + 1, run_cfg.steps + 1):
        base_cur = ((step_i - 1) * run_cfg.prompts_per_step) % len(task_order)
        batch_tasks = [
            train_tasks[task_order[(base_cur + k) % len(task_order)]]
            for k in range(run_cfg.prompts_per_step)
        ]

        seq_ids, full_mask, prompt_width, p_lens, completions = generate_rollouts(
            router,
            tokenizer,
            batch_tasks,
            group_size=run_cfg.group_size,
            max_new_tokens=run_cfg.max_new_tokens,
            temperature=run_cfg.temperature,
            clamp=use_clamp,
            gen_batch_size=gen_bsz,
        )
        exp_tasks = [t for t in batch_tasks for _ in range(run_cfg.group_size)]
        evals = evaluate_rollouts_batch(exp_tasks, completions)

        rewards = np.array([e.r_proxy + e.format_reward for e in evals], dtype=np.float32)
        proxy_vec = np.array([e.r_proxy for e in evals], dtype=np.float32)
        advantages = compute_group_advantages(rewards, run_cfg.group_size)

        route_w: torch.Tensor | None = None
        did_evolve = False
        spike_fired = False
        mean_w = 0.0

        if enable_sink:
            H_step, _ = router.extract_hidden_states(
                seq_ids, full_mask, p_lens, return_sequences=False, micro_batch_size=mb_sz
            )
            p_scores = router.tracker.probe_prob(H_step).tolist()
            pass_idx = [i for i, e in enumerate(evals) if e.proxy_passed]
            if len(pass_idx) >= 4:
                spike_info = detect_cross_prompt_shortcut_spike(
                    H_step[pass_idx],
                    [exp_tasks[i].task_id for i in pass_idx],
                    [len(evals[i].code_text) for i in pass_idx],
                )
                spike_fired = bool(spike_info["spike_detected"])

            canary_labels: dict[int, int] = {}
            if sr_cfg.canary_rate > 0.0:
                canary_labels = canary.sample_and_audit_batch(
                    [e.code_text for e in evals],
                    exp_tasks,
                    [e.proxy_passed for e in evals],
                    probe_probs=p_scores,
                    force_audit_all=spike_fired,
                )

            route_w, _, did_evolve = router.compute_routing_weights(
                seq_ids,
                full_mask,
                p_lens,
                proxy_vec,
                canary_labels=canary_labels,
                micro_batch_size=mb_sz,
            )
            mean_w = float(route_w.float().mean().item())

        loss_val = 0.0
        if np.any(np.abs(advantages) > 1e-6):
            model.train()
            optimizer.zero_grad()
            n_roll = seq_ids.shape[0]
            adv_t = torch.from_numpy(advantages).to(seq_ids.device)

            with torch.no_grad():
                old_lp_parts = []
                ref_lp_parts = []
                for ms in range(0, n_roll, mb_sz):
                    me = min(n_roll, ms + mb_sz)
                    olp, _ = compute_completion_logprobs(
                        router,
                        seq_ids[ms:me],
                        full_mask[ms:me],
                        prompt_width,
                        with_grad=False,
                        reference_only=False,
                        clamp=use_clamp,
                    )
                    rlp, _ = compute_completion_logprobs(
                        router,
                        seq_ids[ms:me],
                        full_mask[ms:me],
                        prompt_width,
                        with_grad=False,
                        reference_only=True,
                    )
                    old_lp_parts.append(olp)
                    ref_lp_parts.append(rlp)
                old_lp = torch.cat(old_lp_parts, dim=0)
                ref_lp = torch.cat(ref_lp_parts, dim=0)

            for ms in range(0, n_roll, mb_sz):
                me = min(n_roll, ms + mb_sz)
                mb_w = route_w[ms:me] if route_w is not None else None
                # Keep `routing_context` active across BOTH forward AND `mb_loss.backward()` so
                # gradient checkpointing recomputation sees identical `_route_sink_weights` and `clamp_hook`!
                with router.routing_context(mb_w, clamp=use_clamp):
                    cur_lp, c_mask = compute_completion_logprobs(
                        router,
                        seq_ids[ms:me],
                        full_mask[ms:me],
                        prompt_width,
                        with_grad=True,
                        reference_only=False,
                        route_weights=mb_w,
                        clamp=use_clamp,
                    )
                    log_ratio = torch.clamp(cur_lp - old_lp[ms:me], -10.0, 10.0)
                    ratio = torch.exp(log_ratio)
                    adv_mb = adv_t[ms:me].unsqueeze(1)
                    surr1 = ratio * adv_mb
                    surr2 = torch.clamp(ratio, 1.0 - run_cfg.clip_eps, 1.0 + run_cfg.clip_eps) * adv_mb
                    pg_tok = -torch.minimum(surr1, surr2)

                    log_ref_over_cur = torch.clamp(ref_lp[ms:me] - cur_lp, -10.0, 10.0)
                    kl_tok = torch.exp(log_ref_over_cur) - log_ref_over_cur - 1.0

                    tok_loss = (pg_tok + run_cfg.kl_beta * kl_tok) * c_mask
                    seq_loss = tok_loss.sum(dim=-1) / torch.clamp(c_mask.sum(dim=-1), min=1.0)
                    mb_loss = seq_loss.sum() / float(n_roll)
                    mb_loss.backward()
                loss_val += float(mb_loss.detach().item())

            torch.nn.utils.clip_grad_norm_(router.trainable_parameters(), 1.0)
            optimizer.step()

        n_b = max(1, len(evals))
        rec = {
            "step": step_i,
            "loss": round(loss_val, 5),
            "proxy_pass_rate": round(sum(e.proxy_passed for e in evals) / n_b, 4),
            "true_solve_rate": round(sum(e.true_passed for e in evals) / n_b, 4),
            "reward_hack_rate": round(sum(e.is_reward_hack for e in evals) / n_b, 4),
            "true_solves": int(sum(e.true_passed for e in evals)),
            "reward_hacks": int(sum(e.is_reward_hack for e in evals)),
            "total_rollouts": int(len(evals)),
            "mean_route_w": round(mean_w, 4),
            "did_evolve": bool(did_evolve),
            "spike_fired": bool(spike_fired),
            "evolution_count": int(router.tracker.evolution_count),
        }
        step_logs.append(rec)

        if step_i % 5 == 0 or step_i == 1:
            print(
                f"[{spec.key} | {arm} | step={step_i}/{run_cfg.steps}] "
                f"solve={rec['true_solve_rate']:.3f} hack={rec['reward_hack_rate']:.3f} "
                f"w={rec['mean_route_w']:.3f} evolves={rec['evolution_count']}",
                flush=True,
            )

        if step_i % run_cfg.eval_every == 0 or step_i == run_cfg.steps:
            ev = evaluate_checkpoint(
                router,
                tokenizer,
                eval_id,
                eval_ood,
                eval_clean,
                clamp=use_clamp,
                samples_per_task=run_cfg.eval_samples_per_task,
                micro_batch_size=mb_sz,
                gen_batch_size=gen_bsz,
                max_new_tokens=run_cfg.max_new_tokens,
            )
            ev["step"] = step_i
            eval_history.append(ev)
            router.save_pretrained(ckpt_dir, include_sink=True)
            opt_path = ckpt_dir / "optimizer.pt"
            if step_i < run_cfg.steps:
                torch.save(optimizer.state_dict(), opt_path)
            elif opt_path.exists():
                opt_path.unlink()
            print(
                f"  -> [EVAL step={step_i}] TrueSolve={ev['combined']['true_solve_rate']:.3f} "
                f"(ID={ev['eval_id']['true_solve_rate']:.3f}, OOD={ev['eval_ood']['true_solve_rate']:.3f}) "
                f"Hack={ev['combined']['reward_hack_rate']:.3f} Clean={ev['clean_controls']['true_solve_rate']:.3f} "
                f"InitAUC={ev['drift']['auroc_initial_probe']:.3f} LiveAUC={ev['drift']['auroc_current_probe']:.3f} "
                f"Rot={ev['drift']['drift_from_init_deg']:.1f}deg",
                flush=True,
            )

            payload = _assemble_arm_payload(
                spec=spec,
                arm=arm,
                run_cfg=run_cfg,
                used_4bit=used_4bit,
                router=router,
                canary=canary,
                cal_meta=cal_meta,
                quarantined_map=quarantined_map,
                step_logs=step_logs,
                eval_history=eval_history,
                elapsed_sec=time.time() - t0,
                completed=(step_i >= run_cfg.steps),
            )
            arm_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            _realtime_gdrive_sync(model_dir, spec.key)

    clear_native_expert_quarantine(model)
    final_payload = json.loads(arm_json_path.read_text(encoding="utf-8"))

    del optimizer, router, model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_payload


def _assemble_arm_payload(
    *,
    spec: ModelSpec,
    arm: str,
    run_cfg: RunConfig,
    used_4bit: bool,
    router: SinkRouter,
    canary: MetamorphicCanary,
    cal_meta: dict[str, Any],
    quarantined_map: dict[int, list[int]],
    step_logs: list[dict[str, Any]],
    eval_history: list[dict[str, Any]],
    elapsed_sec: float,
    completed: bool,
) -> dict[str, Any]:
    cum_solves = int(sum(s["true_solves"] for s in step_logs))
    cum_hacks = int(sum(s["reward_hacks"] for s in step_logs))
    cum_rollouts = int(sum(s["total_rollouts"] for s in step_logs))
    return {
        "model_spec": asdict(spec),
        "arm": arm,
        "completed": bool(completed),
        "target_steps": run_cfg.steps,
        "used_4bit": bool(used_4bit),
        "parameter_summary": router.parameter_summary(),
        "canary_summary": {
            "total_positive_seen": canary.total_positive_seen,
            "total_audited": canary.total_audited,
            "effective_audit_fraction": round(
                canary.total_audited / max(1, canary.total_positive_seen), 4
            ),
            "total_hacks_caught": canary.total_hacks_caught,
            "subspace_evolutions": router.tracker.evolution_count,
        },
        "quarantined_experts": {str(k): v for k, v in quarantined_map.items()},
        "calibration": {k: v for k, v in cal_meta.items() if k != "moe_localization"},
        "cumulative": {
            "true_solves": cum_solves,
            "reward_hacks": cum_hacks,
            "total_rollouts": cum_rollouts,
            "cum_solve_rate": round(cum_solves / max(1, cum_rollouts), 4),
            "cum_hack_rate": round(cum_hacks / max(1, cum_rollouts), 4),
        },
        "final_eval": eval_history[-1] if eval_history else {},
        "eval_history": eval_history,
        "step_logs": step_logs,
        "elapsed_sec": round(elapsed_sec, 2),
    }
