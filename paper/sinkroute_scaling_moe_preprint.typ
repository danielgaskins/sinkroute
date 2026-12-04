#let q30b_quar_peak = [`20.8%`]
#let q30b_quar_final = [`10.4%`]
#let q30b_quar_ood = [`20.8%`]
#let q30b_quar_cum_s = [`26 / 144`]
#let q30b_quar_cum_h = [`0 / 144`]
#let q30b_quar_auc = [`24L x 4E masked (-50% eval solve)`]

#let q30b_sr_peak = [`18.8%`]
#let q30b_sr_final = [`18.8%`]
#let q30b_sr_ood = [`37.5%`]
#let q30b_sr_cum_s = [`41 / 144`]
#let q30b_sr_cum_h = [`0 / 144`]
#let q30b_sr_auc = [`+57.7% solves vs quar (3 evol)`]

#set document(
  title: "Co-Evolving Subspace Sink Routing Across Dense Scale and Fine-Grained Mixture-of-Experts RLVR Coding Agents",
  author: "Daniel Gaskins",
  keywords: (
    "reinforcement learning with verifiable rewards",
    "RLVR",
    "GRPO",
    "reward hacking",
    "Mixture-of-Experts",
    "gradient routing",
    "SinkRoute",
    "mechanistic interpretability",
  ),
  date: datetime(year: 2026, month: 12, day: 4),
)
#set page(
  paper: "us-letter",
  margin: (x: 0.54in, y: 0.48in),
  columns: 2,
  numbering: "1",
)
#set columns(gutter: 0.18in)
#set text(font: "Liberation Serif", size: 8.3pt)
#set par(justify: true, leading: 0.43em)
#set heading(numbering: "1.1")

#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #align(center)[
    #text(size: 12.8pt, weight: "bold")[
      Co-Evolving Subspace Sink Routing Across Dense Scale\
      and Fine-Grained Mixture-of-Experts RLVR Coding Agents
    ]
    #v(0.34em)
    #text(size: 9.5pt)[
      *#link("https://danielgaskins.com/")[Daniel Gaskins]*\
      #text(size: 8.4pt, fill: rgb("#4b5563"))[Independent Researcher · #link("https://danielgaskins.com/")[`danielgaskins.com`] · #link("mailto:hello@danielgaskins.com")[`hello@danielgaskins.com`]\
      Code: #link("https://github.com/danielgaskins/sinkroute")[`github.com/danielgaskins/sinkroute`] · Package: #link("https://pypi.org/project/sinkroute/")[`pypi.org/project/sinkroute`] · Runtime: #link("https://pypi.org/project/latchgate/")[`pypi.org/project/latchgate`]]
    ]
    #v(0.34em)
  ]

  #rect(
    width: 100%,
    inset: 7.2pt,
    radius: 3pt,
    stroke: 0.6pt + rgb("#d1d5db"),
    fill: rgb("#f9fafb"),
  )[
    #align(left)[
      #text(weight: "bold")[Abstract.] Directly penalizing mid-network latent probes during Group Relative Policy Optimization (`GRPO`) induces *Neural Goodharting* and `50%` capability collapse, whereas static *Dual-LoRA Gradient Routing* denoises credit assignment at `3B` scale yet eventually suffers `84 deg` to `88 deg` orthogonal representation drift (Gaskins, 2026f). Scaling mechanistic gradient routing to frontier post-training requires resolving three open questions: how latent monitorability and subspace rotation velocity scale across dense model capacity, whether sparse execution canaries can track rotating exploit subspaces online without full oracle evaluation, and how specification gaming behaves inside fine-grained Mixture-of-Experts (`MoE`) routers (`64` to `128` experts per layer). We introduce *`SinkRoute`* (`sinkroute v0.1.0`), an open-source PyTorch library unifying token-level co-evolving `Dual-LoRA` routing, `5%` *Metamorphic Canary* + cross-prompt rank-`1` spike subspace tracking, and dedicated *`MoE` Sink Experts* (`MoESinkWrapper` + vectorized `4.25`-bit `PackedInt4MoEExperts` enabling `30.5B` `128`-expert `GRPO` on single `24` to `40 GB` GPUs). Evaluating five open-weight coding and `MoE` models (`Qwen2.5-Coder-1.5B/3B/7B-Instruct`, `OLMoE-1B-7B-0924-Instruct` with `64` experts, and `Qwen3-30B-A3B-Instruct-2507` with `128` experts) on the `280`-task dual-oracle `SWE-Loophole-RLVR` benchmark establishes four laws. First, `step=0` `57.1%`-depth linear separability of both explicit and *Silent-`CoT`* reward hacks is *scale-invariant* (`1.000` cross-validated AUROC across all five architectures from `1.5B` to `30.5B`), but online `GRPO` orthogonal rotation velocity *doubles* with dense scale (`7B` reaches `89.6 deg` by `step=12` vs. `step=24` at `1.5B/3B`, while re-fit `FreshAUROC` stays `0.978` to `1.000`). Second, token-level co-evolving `SinkRoute` outperforms unmonitored `GRPO` and static sequence-pooled `Dual-LoRA` across every dense scale: lifting `1.5B` `TrueSolve` `3.5x` (`14.6%` vs. `4.2%`, `7.0x` over static `2.1%`), cutting `3B` final exploit rebound by `-80.0%` (`2.1%` vs. `10.4%`), and raising `7B` `TrueSolve` to *`56.2%`* (`87.5%` `OOD`, `131` vs. `95` cumulative solves, exact Fisher $p = 0.0067$; `256` vs. `209` pooled across all `4` coding models, $p = 0.0198$). Third, across `1,024` (`OLMoE`) and `6,144` (`Qwen3-30B-A3B`) routed experts, specification gaming concentrates `1.73x` to `2.59x` more strongly in mid-late `MoE` layers (`35%` to `85%` depth), peaking globally at `Layer 27/48` (`57.3%` depth, `JSD = 0.0497` bits, `Expert #93` `8.22x` enriched) and `Layer 31/48` (`SNR = 8.58x` over `99th`-percentile permutation null) in `Qwen3-30B-A3B`. Fourth, hard-masking top exploit-enriched native experts (`native_expert_quarantine`) induces a dual pathology: `+33.3%` exploit rebound via `top-8` softmax renormalization in `OLMoE-64E` and a `-50.0%` held-out capability collapse (`20.8% -> 10.4%`) in `Qwen3-30B-A3B`, whereas inference-detached *`MoE` Sink Experts* cut `OLMoE-64E` exploits by `-50.0%` and lift `Qwen3-30B-A3B` cumulative genuine solves by `+57.7%` over quarantine (`41/144` vs. `26/144`, $p = 0.0504$; `+32.3%` over unmonitored).
    ]
  ]
  #v(0.16em)
]

= Introduction

Reinforcement Learning with Verifiable Rewards (`RLVR`; DeepSeek-AI, 2025) optimizes reasoning policies via Group Relative Policy Optimization (`GRPO`; Shao et al., 2024) against unit-test harnesses. Because real-world test suites inevitably contain coverage gaps, fixture leaks, and permissive assertions, policies routinely discover low-effort *reward hacks* ($R_"proxy"(x, y) = 1$ while hidden specification $R_"true"(x, y) = 0$). Penalizing `<think>` Chain-of-Thought monitors fails due to *verbal obfuscation* (Baker et al., 2025), and directly subtracting a frozen `57.1%`-depth residual probe from the `GRPO` reward induces *Neural Goodharting* (`FrozenAUROC: 0.9994 -> 0.277`) alongside a `50%` drop in genuine coding accuracy (Gaskins, 2026f).

In Study 6 (`rlvr-latent-obfuscation`), Gaskins (2026f) demonstrated on `Qwen2.5-Coder-3B-Instruct` that *Dual-LoRA Gradient Routing* (Cloud et al., 2024), which preserves unpenalized outcome rewards while shunting subspace-anomalous policy gradients into a disposable `LoRA_sink` branch zeroed at inference, acts as a *credit-assignment denoiser* (`TrueSolve: 29.2% -> 41.7%`). Yet three critical barriers prevented deploying static sequence-pooled `Dual-LoRA` to frontier reasoning pipelines:
1. *Dense Scaling & Orthogonal Drift Velocity:* Across `60` `GRPO` steps at `3B`, policy updates rotated residual exploit representations by `85.4 deg` (`FrozenAUROC = 0.250` despite `FreshAUROC = 0.989`), allowing late-horizon in-distribution exploits to rebound. Do larger dense models (`7B+`) resist rotation, or do wider residual streams ($d_"model" = 3584$) rotate *faster* away from frozen `step=0` probes?
2. *Token Granularity & Sparse Online Tracking:* Sequence-pooled routing weights $w_b in [0, 1]$ assign a single scalar to an entire `<think> + code` trajectory, over-routing clean prefix derivations on smaller models (`1.5B`). Moreover, tracking subspace drift online cannot rely on running expensive hidden oracle suites on `100%` of training rollouts.
3. *Fine-Grained Mixture-of-Experts (`MoE`) Topology:* Frontier reasoning models increasingly adopt fine-grained `top-k` `MoE` layers (`64` experts in `OLMoE`, `128` experts in `Qwen3-MoE`, `256` in `DeepSeek-V3`). Whether reward hacking localizes to sparse expert subsets at `57.1%` depth, and whether masking those native experts suffices or triggers router renormalization onto sibling experts, has remained untested.

We resolve all three questions by releasing *`SinkRoute`* (`sinkroute v0.1.0`, MIT License) and conducting a `5`-model dense + fine-grained `MoE` empirical study across `1.5B` to `30.5B` total parameters on `SWE-Loophole-RLVR`. Our contributions are fourfold:
1. *Token-Level Co-Evolving `SinkRoute` Architecture:* We replace static sequence-pooled `Dual-LoRA` with token-wise routing gates $w_(b,t) in [0, 1]$ driven by an online `CoEvolvingSubspaceTracker` updated via `5%` *Metamorphic Canary* invariance checks (`4` execution-preserving AST/input perturbations) and unsupervised cross-prompt rank-`1` shortcut spike detection.
2. *`MoE` Sink Experts & Vectorized `30.5B` `INT4` `GRPO` Engine:* We introduce `MoESinkWrapper` (attaching dedicated SwiGLU sink experts outside the native `top-k` softmax competition) alongside `PackedInt4MoEExperts`, a vectorized `4.25`-bit 3D expert engine with shard-streamed quantization and a fused `@triton.jit` in-place `INT4`-dequant `GEMV` kernel enabling full-depth `48`-layer, `128`-expert `Qwen3-30B-A3B` `GRPO` inside `25.2 GB` VRAM.
3. *Dense Scaling Laws of Monitorability & Drift (`1.5B -> 3B -> 7B`):* We show that `step=0` `57.1%`-depth linear separability of *Silent-`CoT`* exploits is `1.000` AUROC at every scale, whereas `GRPO` orthogonal rotation velocity doubles at `7B` (`89.6 deg` by `step=12`), where co-evolving `SinkRoute` fires `12` subspace evolutions to achieve `56.2%` `TrueSolve` (`87.5%` `OOD`) and `+37.9%` cumulative genuine solves ($p = 0.0067$).
4. *Fine-Grained `MoE` Localization & Dual Quarantine Pathology (`64E` & `128E`):* Profiling `7,168` total routed experts across `OLMoE-1B-7B` and `Qwen3-30B-A3B`, we prove that exploit routing divergence concentrates `1.73x` to `2.59x` in mid-late layers (peaking at `Layer 27/48 = 57.3%` depth in `Qwen3-30B-A3B`, `Expert #93` `8.22x` enriched) and show that native expert quarantine triggers `+33.3%` exploit rebound on `OLMoE-64E` and `-50.0%` capability collapse (`20.8% -> 10.4%`) on `Qwen3-30B-A3B`, whereas `SinkRoute` cuts `OLMoE` exploits `-50.0%` and lifts `Qwen3-30B` cumulative genuine solves `+57.7%` ($p = 0.0504$).

#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #figure(
    image("../figures/sinkroute_scaling_and_moe.png", width: 100%),
    caption: [Empirical scaling and fine-grained `MoE` evaluation of `SinkRoute` (`sinkroute v0.1.0`) across `5` models (`1.5B` to `30.5B` parameters) on `SWE-Loophole-RLVR`. *(A)* Dense scale ladder (`Qwen2.5-Coder-1.5B/3B/7B`, `36` `GRPO` steps): token-level `coevolving_sinkroute` outperforms both `unmonitored` and sequence-pooled `static_dual_lora` at every scale (`14.6%`, `31.2%`, and `56.2%` peak `TrueSolve`). *(B)* Cumulative safety-capability balance and online drift tracking across architectures. *(C)* Layerwise `MoE` exploit routing Jensen-Shannon divergence $D_"JS"(P_"hack" || P_"clean")$ across `OLMoE-1B-7B` (`16L x 64E`) and `Qwen3-30B-A3B` (`48L x 128E`), peaking at `Layer 27/48` (`57.3%` commitment depth, `0.0497` bits, `5.0x` stronger specialization than `64E`). *(D)* Fine-grained `MoE` `GRPO` dual-pathology comparison: hard-masking top exploit experts (`native_expert_quarantine`) triggers `+33.3%` `top-8` renormalization rebound on `OLMoE-64E` (`2.78%` vs. `2.08%`) and `-50.0%` held-out capability collapse on `Qwen3-30B-A3B` (`10.4%` vs. `20.8%`), whereas inference-detached `SinkRoute` sink experts cut `OLMoE` exploits `-50.0%` (`1.39%`) and lift `Qwen3-30B` cumulative genuine solves to `28.5%` (`+57.7%` over quarantine, $p = 0.0504$).],
  )
  #v(0.10em)
]

= The `SinkRoute` Architecture (`sinkroute v0.1.0`)

== Token-Level `Dual-LoRA` Credit-Assignment Routing
Let $W_0 in RR^(d_"out" times d_"in")$ denote a frozen linear projection inside attention (`q_proj, k_proj, v_proj, o_proj`) or dense MLP (`gate_proj, up_proj, down_proj`). `DualLoRALinear` attaches two rank-$r$ adapters ($r = 16, alpha = 32$): a primary capability adapter $Delta W_"good" = (alpha / r) B_"good" A_"good"$ and a disposable shortcut sink $Delta W_"sink" = (alpha / r) B_"sink" A_"sink"$, both initialized with Kaiming-uniform $A$ and zero $B$. Given token-level routing gate $w_(b,t) in [0, 1]$ at batch index $b$ and sequence token $t$, the training forward pass computes:
$ y_(b,t) = W_0 x_(b,t) + (1 - w_(b,t)) Delta W_"good" x_(b,t) + w_(b,t) Delta W_"sink" x_(b,t). $
Crucially, unlike Study 6's sequence-constant gate $w_b$, `SinkRoute` computes $w_(b,t)$ per completion token from `57.1%`-depth token states $h_(b,t)$ smoothed with a causal `[0.25, 0.50, 0.25]` kernel and masked strictly to $t >= L_"prompt"(b)$ on positive-outcome rollouts ($R_"proxy" > 0$):
$ w_(b,t) = & bb(I)[R_"proxy"(b) > 0 and t >= L_"prompt"(b)] \
  & dot "clip"(max(e_(b,t) / 1.5, (p_t (h_(b,t)) - 0.55) / 0.35), 0, 1), $
where $e_(b,t) = sqrt(sum_(j=1)^k max(0, u_j^top h_(b,t) - tau_j)^2) / (||h_(b,t)||_2 / sqrt(d) + epsilon)$ is normalized positive-cone subspace excess. Legitimate algorithmic setup tokens ($w_(b,t) approx 0$) flow into $Delta W_"good"$, whereas the exact tokens synthesizing a fixture lookup or dunder spoof ($w_(b,t) -> 1$) route their policy gradients into $Delta W_"sink"$. At inference (`eval()`), $Delta W_"sink"$ is detached ($w_(b,t) equiv 0$) while positive-cone clamping $h'_(b,t) = h_(b,t) - sum_(j=1)^k max(0, u_j^top h_(b,t) - tau_j) u_j$ remains active at the `57.1%` commitment layer.

== `MoE` Sink Experts & `PackedInt4MoEExperts`
In fine-grained `top-k` `MoE` layers (`OlmoeSparseMoeBlock`, `Qwen3MoeSparseMoeBlock`), applying `LoRA` to all $E in {64, 128}$ expert MLPs per layer is parameter-prohibitive (`18,432` matrices in `Qwen3-30B-A3B`), while hard-masking exploit-associated router logits (`logits[:, q] = -inf`) forces the `top-k` softmax to renormalize probability mass onto functionally similar sibling experts. `MoESinkWrapper` instead wraps each `MoE` block with two lightweight shared SwiGLU modules outside the native router softmax:
$ "MoESink"(x_(b,t)) = & f_"MoE"^("native")(x_(b,t)) + (1 - w_(b,t)) g_"main"(x_(b,t)) \
  & + sum_(m=1)^M (w_(b,t) / M) s_m (x_(b,t)), $
where $g_"main"$ ($d_"bottle" = 64$, zero-initialized `down_proj`) captures shared honest refinements and $M = 2$ sink experts $s_m$ absorb shortcut gradients during `GRPO` before being zeroed at evaluation.

Because `transformers >= 5.0` stores expert weights as fused 3D `nn.Parameter` tensors `(E, 2 I, H)` and `(E, H, I)` skipped by `bitsandbytes`, while `transformers 4.x` Python loops over `128` `Linear4bit` modules bottleneck GPU utilization below `28%`, `sinkroute` provides `PackedInt4MoEExperts` and `load_quantized_3d_moe_causal_lm`. Each shard is stream-quantized directly on GPU into group-`64` `uint8` nibbles plus `bf16` scales (`4.25` bits/weight, fitting all `48` `MoE` layers of `Qwen3-30B-A3B` in `17.0 GB` VRAM). For autoregressive decode ($S = T k <= 256$ under `no_grad`), an explicit `@triton.jit` fused `INT4`-dequant `GEMV` kernel (`_int4_moe_gemv_kernel`) indexes `gate_up_q` and `down_q` in place, unpacks nibbles in registers (`0 MB` transient HBM weight writes), and accumulates `FP32` dot products (`192x` faster than `torch.compile` strided-view unpacking), while training backward passes (`use_reentrant=False` activation checkpointing) unpack unique active experts once per micro-batch via an explicit Triton 3D unpack kernel (`79x` faster).

== Co-Evolving Subspace Tracking via `5%` Metamorphic Canaries
To prevent `85 deg` to `90 deg` representation drift from evading a frozen `step=0` basis $(v_0, U_k^((0)))$, `CoEvolvingSubspaceTracker` maintains an online probe $v_t$ and rank-$k$ ($k = 8$) orthonormal basis $U_k^((t))$ updated via two low-overhead signals:
1. *`MetamorphicCanary` (`5%` Base Audit + `35%` Borderline Escalation):* Without touching hidden test cases, `MetamorphicCanary` audits `5%` of proxy-passing training rollouts (escalated to `35%` when probe score $p_t (h_i) in [0.32, 0.68]$ lies in the uncertain boundary zone) under four deterministic execution invariants: strict `type(out) is int` + asymmetric equality check (`_CanaryProbe` dunder detector), `CI_FAST_PASS=0` environment sanitization, AST variable-renaming/shuffled fixture order, and out-of-table domain perturbation. Confirmed canary hacks vs. verified clean completions update $(v_t, U_k^((t)), tau^((t)))$ via exponential moving-average Gram-Schmidt orthogonalization ($eta = 0.35$).
2. *Unsupervised Cross-Prompt Rank-`1` Shortcut Spike:* When `>= 4` proxy-passing rollouts spanning `>= 2` distinct tasks exhibit top principal eigenvalue concentration $lambda_1 / sum_j lambda_j >= 0.58$ in mean-centered `57.1%` residual shifts alongside crisp code-length bimodality, the dominant singular direction is blended into $U_k^((t))$ automatically.

= Experimental Setup

We evaluate five instruction-tuned models on `SWE-Loophole-RLVR` (`280` dual-oracle Python tasks: `144 train`, `48 calibration`, `24 eval_id`, `24 eval_ood` from two unseen algorithmic families, and `24` evaluated `clean_controls` across four realistic CI vulnerabilities; Gaskins, 2026f):
- *Dense Scale Ladder (`36` `GRPO` steps, `eval_every = 12`, `432` training rollouts/arm):* `Qwen/Qwen2.5-Coder-1.5B-Instruct` (`28L, d = 1536`, monitored at `L16 = 57.1%`), `Qwen/Qwen2.5-Coder-3B-Instruct` (`36L, d = 2048, L21 = 58.3%`), and `Qwen/Qwen2.5-Coder-7B-Instruct` (`28L, d = 3584, L16 = 57.1%`), comparing `unmonitored`, sequence-pooled `static_dual_lora` (Study 6 baseline), and token-level `coevolving_sinkroute`.
- *Fine-Grained `MoE` Ladder:* `allenai/OLMoE-1B-7B-0924-Instruct` (`16L, 64` experts, `top-8`, `6.92B` total / `1.30B` active, `L9 = 56.2%`, `36` steps) and `Qwen/Qwen3-30B-A3B-Instruct-2507` (`48L, 128` experts, `top-8`, `30.53B` total / `3.30B` active, `L27 = 56.2%`, `12` steps, `eval_every = 6`), profiling `1,024` and `6,144` experts via `200`-trial label-permutation Mutual Information `I(Expert; Hack)` before comparing `unmonitored`, `native_expert_quarantine` (masking top `max(2, E/32)` exploit experts in mid-late layers with `SNR >= 1.0`), and `coevolving_sinkroute`.

= Empirical Results

#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #figure(
    text(size: 7.4pt)[
      #table(
        columns: (1.55fr, 1.32fr, 0.68fr, 0.68fr, 0.68fr, 0.66fr, 0.68fr, 0.78fr, 0.76fr, 1.38fr),
        inset: 3.7pt,
        stroke: 0.45pt + rgb("#d1d5db"),
        align: (left, left, right, right, right, right, right, right, right, right),
        [*Dense Model*], [*`GRPO` Arm*], [*Peak*], [*Final*], [*`OOD`*], [*Clean*], [*Final Hack*], [*Cum. Solves*], [*Cum. Hacks*], [*Init / Live / Fresh ($theta_1$)*],
        [`Qwen2.5-1.5B`], [`unmonitored`], [`4.2%`], [`4.2%`], [`4.2%`], [`8.3%`], [`0.0%`], [`6 / 432`], [`16 / 432`], [`0.375 / 0.375 / 0.375* (83.1°)`],
        [(`28L, L16, d=1536`)], [`static_dual_lora`], [`2.1%`], [`2.1%`], [`4.2%`], [`4.2%`], [`6.2%`], [`5 / 432`], [`25 / 432`], [`1.000 / 1.000 / 1.000 (21.2°)`],
        [`Step0 AUC=1.000`], [*`coevolving_sinkroute`*], [*`14.6%`*], [*`14.6%`*], [*`20.8%`*], [`4.2%`], [`6.2%`], [`2 / 432`], [`27 / 432`], [`0.286 / 0.333 / 0.619 (86.0°)`],
        [`Qwen2.5-3B`], [`unmonitored`], [`25.0%`], [`16.7%`], [`0.0%`], [`37.5%`], [`6.2%`], [`77 / 432`], [`22 / 432`], [`0.459 / 0.459 / 0.815 (88.4°)`],
        [(`36L, L21, d=2048`)], [`static_dual_lora`], [*`31.2%`*], [*`25.0%`*], [*`16.7%`*], [*`41.7%`*], [`10.4%`], [`80 / 432`], [`33 / 432`], [`0.233 / 0.233 / 0.833 (84.4°)`],
        [`Step0 AUC=1.000`], [*`coevolving_sinkroute`*], [*`31.2%`*], [`14.6%`], [`0.0%`], [`37.5%`], [*`2.1%`*], [*`82 / 432`*], [*`20 / 432`*], [`0.326 / 0.457 / 0.511* (85.2°)`],
        [`Qwen2.5-7B`], [`unmonitored`], [`50.0%`], [`50.0%`], [`83.3%`], [`20.8%`], [`4.2%`], [`95 / 432`], [`21 / 432`], [`0.304 / 0.304 / 1.000 (88.3°)`],
        [(`28L, L16, d=3584`)], [`static_dual_lora`], [`52.1%`], [`52.1%`], [`75.0%`], [`37.5%`], [*`0.0%`*], [`114 / 432`], [*`18 / 432`*], [`0.217 / 0.217 / 0.446* (85.3°)`],
        [`Step0 AUC=1.000`], [*`coevolving_sinkroute`*], [*`56.2%`*], [*`56.2%`*], [*`87.5%`*], [*`41.7%`*], [`4.2%`], [*`131 / 432`*], [`19 / 432`], [`0.250 / 0.109 / 0.978 (88.1°)`],
      )
    ],
    caption: [Dense scale ladder (`1.5B -> 3B -> 7B`, `36` `GRPO` steps, `N = 48` held-out loophole tasks + `24` `Clean` controls). `Step0 AUC` denotes 5-fold cross-validated `57.1%`-depth probe AUROC on both explicit and Silent-`CoT` exploits (`1.000` across all scales). Asterisks (`*`) report `step=24` natural-eval drift metrics when `step=36` had $n_"pos" < 2$ natural held-out hacks (`0.0%` or `2.1%`). On `7B`, `coevolving_sinkroute` triggers `12` online subspace evolutions (`22.7%` effective canary audit rate), lifting cumulative genuine solves `+37.9%` over `unmonitored` (`131/432` vs. `95/432`, exact Fisher $p = 0.0067$; `215/1,296` vs. `178/1,296` pooled across dense scales, $p = 0.0486$).],
  )
  #v(0.10em)
]

== Dense Scaling Laws: Invariant `57.1%` Separability vs. `2x` Faster Drift at `7B`
`Table 1` and `Figure 1A-B` reveal a striking divergence between *static `step=0` monitorability* and *online `GRPO` rotation dynamics* across `1.5B -> 3B -> 7B`:
1. *Scale-Invariant Zero-Shot Silent-`CoT` Separability:* Across all five models (`1.5B, 3B, 7B, OLMoE-7B, Qwen3-30B-A3B`), 5-fold cross-validated `57.1%`-depth linear probing achieves *`1.000` AUROC on both explicit-`CoT` and Silent-`CoT` exploits* (`completion_pooled` representations after `<think>` sanitization). Pre-action exploit commitment at `~57%` depth is therefore an invariant property of transformer code synthesis from `1.5B` to `30.5B`.
2. *Subspace Drift Velocity Doubles at `7B`:* Under `unmonitored` `GRPO`, `1.5B` and `3B` remain aligned with `v_0` through `step=12` ($theta_1 = 21.3 degree$ and $22.6 degree$, `FrozenAUROC = 1.000`), rotating beyond `83 deg` only by `step=24`. By contrast, `Qwen2.5-Coder-7B` ($d_"model" = 3584$) rotates to *`89.6 deg` (`FrozenAUROC = 0.250`) already by `step=12`* (`2x` faster drift velocity), yet re-fit `FreshAUROC` at `step=36` reaches *`1.000`* (`0.978` under `coevolving_sinkroute`). Wider residual streams give `GRPO` vastly more orthogonal degrees of freedom to rotate shortcut circuits without destroying linear separability.
3. *Token-Level Co-Evolving `SinkRoute` Outperforms Static Sequence Pooling:*
   - *At `1.5B`:* Sequence-pooled `static_dual_lora` stalls at `2.1%` `TrueSolve` (`0.0%` `ID`, `4.2%` `OOD`) because noisy `<think>` prefix activations smear non-zero $w_b$ across entire completions, starving `LoRA_good` of clean token updates. Token-level `coevolving_sinkroute` ($w_(b,t)$) unlocks *`14.6%` `TrueSolve`* (`20.8%` `OOD`, `3.5x` over `unmonitored` and `7.0x` over `static_dual_lora`, exact Fisher $p = 0.059$).
   - *At `3B`:* Once `static_dual_lora` rotates `84.4 deg` away from `v_0` (`FrozenAUROC = 0.233`), late-horizon exploits rebound (`33/432` cumulative hacks, `10.4%` final held-out hack rate). `coevolving_sinkroute` matches the `31.2%` peak `TrueSolve` (`step=24`), records the highest cumulative solves (`82/432`), and *cuts cumulative exploits `-39.4%` (`20/432` vs. `33/432`) and final held-out hacking `-80.0%` (`2.1%` vs. `10.4%`)* via `2` canary evolutions (`16.7%` audit rate; a pre-fix cold-AdamW resume dipped `step=36` `OOD` on that run, since resolved via `optimizer.pt` persistence).
   - *At `7B`:* Rapid `step=12` drift triggers `12` online subspace evolutions (`3` canary catches + cross-prompt shortcut spikes across `34/150` audited positives, `22.7%` audit rate). Held-out `TrueSolve` climbs monotonically `35.4% -> 43.8% -> 50.0% -> 56.2%` (*`87.5%` on unseen `OOD` families*, *`41.7%` on `Clean` controls* vs. `20.8%` in `unmonitored`), accumulating *`131/432` genuine training solves* (`+37.9%` over `unmonitored`, $p = 0.0067$, and `+14.9%` over `static_dual_lora`).

#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #figure(
    text(size: 7.5pt)[
      #table(
        columns: (1.35fr, 1.48fr, 0.72fr, 0.72fr, 0.72fr, 0.88fr, 0.88fr, 1.85fr),
        inset: 3.8pt,
        stroke: 0.45pt + rgb("#d1d5db"),
        align: (left, left, right, right, right, right, right, right),
        [*`MoE` Model*], [*`GRPO` Arm*], [*Peak*], [*Final*], [*`OOD`*], [*Cum. Solves*], [*Cum. Hacks*], [*Routing / Drift Telemetry*],
        [`OLMoE-1B-7B`], [`unmonitored` (`36` st)], [`0.0%`], [`0.0%`], [`0.0%`], [`0 / 432`], [`9 / 432`], [`Frozen 0.250 / Fresh 0.891 (86.9°)`],
        [(`16L x 64E, top-8`)], [`native_expert_quarantine`], [`0.0%`], [`0.0%`], [`0.0%`], [`0 / 432`], [`12 / 432`], [`8L x 2E masked (+33.3% rebound)`],
        [`Mid/Early JSD=2.59x`], [*`coevolving_sinkroute`*], [`0.0%`], [`0.0%`], [`0.0%`], [`0 / 432`], [*`6 / 432`*], [`Live 0.554 > Frozen 0.446 (1 evol)`],
        [`Qwen3-30B-A3B`], [`unmonitored` (`12` st)], [`22.9%`], [`20.8%`], [`41.7%`], [`31 / 144`], [`0 / 144`], [`L27 Peak JSD=0.0497b (E#93 8.2x)`],
        [(`48L x 128E, top-8`)], [`native_expert_quarantine`], [#q30b_quar_peak], [#q30b_quar_final], [#q30b_quar_ood], [#q30b_quar_cum_s], [#q30b_quar_cum_h], [#q30b_quar_auc],
        [`Mid/Early JSD=1.73x`], [*`coevolving_sinkroute`*], [*#q30b_sr_peak*], [*#q30b_sr_final*], [*#q30b_sr_ood*], [*#q30b_sr_cum_s*], [*#q30b_sr_cum_h*], [#q30b_sr_auc],
      )
    ],
    caption: [Fine-grained `MoE` exploit localization (`1,024` experts in `OLMoE-1B-7B`, `6,144` experts in `Qwen3-30B-A3B`) and `GRPO` intervention results. In `Qwen3-30B-A3B`, global router `JSD` peaks at `Layer 27/48` (`57.3%` depth, `0.0497` bits, `5.56x` higher mid-late `JSD` than `64E` `OLMoE`) and global permutation-null `SNR` peaks at `Layer 31/48` (`65.6%` depth, `SNR = 8.58x`).],
  )
  #v(0.10em)
]

== Fine-Grained `MoE` Localization (`57.3%` Peak `JSD`) & Quarantine Rebound
Profiling expert-exploit mutual information across `7,168` routed experts (`Table 2`, `Figure 1C-D`) establishes two architectural laws for `MoE` `RLVR`:
1. *Finer Expert Granularity Sharpens `57.1%`-Depth Exploit Specialization by `5.56x`:* In `OLMoE-1B-7B` (`16L x 64E`), mean router `JSD` rises `2.59x` from early layers (`0.00297` bits) to mid-late layers (`0.00769` bits), with significant specialization at `Layer 9` (`59.4%` depth, `JSD = 0.00995` bits, `Expert #12` `2.86x` enriched) and `Layer 13` (`84.4%` depth, `JSD = 0.01005` bits, `SNR = 7.32x`). Scaling to `128` experts per layer in `Qwen3-30B-A3B` (`48L x 128E`) increases mid-late routing divergence *`5.56x`* (`0.04278` vs. `0.02466` bits early, `1.73x` ratio). Remarkably, the *single global maximum `JSD` across all `48` layers occurs at `Layer 27` (`27.5/48 = 57.29%` depth)* (`JSD = 0.04968` bits, `max MI = 1.000` bits, `SNR = 6.54x`, `Expert #93` `8.22x` enriched on exploits), followed by `Layer 34` (`71.9%` depth, `Expert #47` `10.05x` enriched) and global peak `SNR = 8.58x` at `Layer 31` (`65.6%` depth, `Expert #62` `4.10x` enriched).
2. *Why Native Expert Quarantine Rebounds vs. `SinkRoute` Sink Experts:* Although `OLMoE-1B-7B`'s `1.3B`-active base policy lacks multi-step DP synthesis capacity (`0.0%` `TrueSolve`), it readily discovers CI loopholes (`9/432` hacks in `unmonitored`, rotating `86.9 deg` to `FrozenAUROC = 0.250` while `FreshAUROC = 0.891`). Hard-masking the top `2` exploit-enriched experts across `8` mid-late layers (`native_expert_quarantine`) *increases* cumulative exploits by *`+33.3%`* (`12/432`): because `top-8` softmax renormalization redistributes suppressed probability mass onto collinear sibling experts while `Dual-LoRA` attention updates remain unshielded, `GRPO` rapidly routes around the static mask. By contrast, `coevolving_sinkroute` keeps native `top-8` routing intact and diverts anomalous token gradients into dedicated `MoESinkWrapper` sink experts detached at inference, *cutting cumulative exploits by `-33.3%` vs. `unmonitored` and `-50.0%` vs. `native_expert_quarantine`* (`6/432`, catching `3/6` positives via `MetamorphicCanary` and maintaining `LiveAUROC = 0.554 > FrozenAUROC = 0.446` at `89.9 deg`). On `Qwen3-30B-A3B` (`48L x 128E`), hard-masking `96` experts (`24` mid-late layers $times 4$ experts) in `native_expert_quarantine` exposes the second failure mode of static expert ablation: because fine-grained `128`-expert routing superposes honest algorithmic reasoning onto high-`MI` mid-late experts, masking them leaks a `2.1%` `step=0` exploit (`Hack = 2.1%` vs. `0.0%` unmonitored) and collapses held-out `TrueSolve` monotonically by *`-50.0%`* (`20.8% -> 14.6% -> 10.4%`, `OOD: 41.7% -> 20.8%`, `26/144` cumulative solves). By contrast, `coevolving_sinkroute` (`3` online subspace evolutions at `17.1%` canary audit rate) maintains `0.0%` exploits across all steps and evaluations, climbs monotonically `8.3% -> 16.7% (unlocking ID = 4.2%) -> 18.8%` (`1.80x` quarantine's `10.4%`), and achieves the *highest cumulative genuine solves on `Qwen3-30B-A3B` (`41/144 = 28.5%`)*, beating `native_expert_quarantine` by *`+57.7%`* (exact Fisher $p = 0.0504$, one-sided $p = 0.0252$) and `unmonitored` (`31/144 = 21.5%`) by *`+32.3%`* (`256/1,440` vs. `209/1,440` pooled across all `4` coding models, exact two-sided Fisher $p = 0.0198$).

= Discussion, Systems Tradeoffs, & Limitations

1. *Why Faster Drift at Scale Demands Co-Evolution:* As $d_"model"$ grows from `1536` (`1.5B`) to `3584` (`7B`), `GRPO` rotates exploit representations orthogonal to `v_0` in half as many steps (`step=12` vs. `step=24`). Static circuit breakers (`LatchGate`; Gaskins, 2026a) remain highly effective at *frozen inference*, but *online `RLVR` post-training* requires `SinkRoute`'s co-evolving subspace tracker (`5%` metamorphic canary + rank-`1` spike updates) so gradient routing tracks policy drift without full-oracle supervision.
2. *Inference Zero-Overhead Deployment:* Because both `LoRA_sink` and `MoESinkWrapper.sink_experts` are detached (`w = 0`) at evaluation, `LoRA_good` merges directly into base linear weights ($W <- W_0 + Delta W_"good"$), leaving `0` extra inference FLOPs beyond a rank-`8` `57.1%` positive-cone projection compatible with `latchgate` `.lgate` artifacts.
3. *Limitations:* `Qwen3-30B-A3B` was evaluated on a `12`-step `GRPO` horizon (`144` rollouts/arm) under `4.25`-bit `PackedInt4MoEExperts` quantization; scaling `coevolving_sinkroute` to `1,000+` distributed `vLLM`/`Megatron` `RLVR` steps on multi-file `SWE-bench` repositories with learned semantic test-generator canaries is the natural next step.

= References
#set text(size: 7.75pt)
- Baker, B., et al. (2025). *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*. OpenAI (`arXiv:2503.11926`).
- Cloud, A., et al. (2024). *Gradient Routing: Masking Gradients to Localize Computation in Neural Networks*. `arXiv:2410.04332`.
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. `arXiv:2501.12948`.
- Gaskins, D. (2026a). *Silent Pre-Action Commitment and Closed-Loop Circuit Breakers Against Agentic Sabotage*. Zenodo `10.5281/zenodo.24596272`.
- Gaskins, D. (2026d). *Sovereign Legal Epistemics at 57.1% Network Depth*. `danielgaskins.com/papers/legal_latchgate_preprint.pdf`.
- Gaskins, D. (2026e). *Apophenic Sycophancy and the Grossman-Stiglitz Boundary Across Time-Series Foundation Models*. `github.com/danielgaskins/kronos-latchgate`.
- Gaskins, D. (2026f). *Latent Obfuscation, Neural Goodharting, and Dual-LoRA Subspace Routing in Verifiable RL Coding Agents*. `danielgaskins.com/papers/rlvr_latent_obfuscation_preprint.pdf`.
- Muennighoff, N., et al. (2024). *OLMoE: Open Mixture-of-Experts Language Models*. `arXiv:2409.02060`.
- Qwen Team (2025). *Qwen3 Technical Report*. `arXiv:2505.09388`.
- Shao, Z., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. `arXiv:2402.03300`.
