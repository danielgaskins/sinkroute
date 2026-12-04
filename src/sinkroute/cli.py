"""Command-Line Interface for `sinkroute`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import BENCHMARK_ARMS, MODEL_SPECS, RunConfig, run_single_arm
from .figures import render_scaling_and_moe_figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sinkroute",
        description="Co-evolving Dual-LoRA and MoE Sink-Expert gradient routing for RLVR / GRPO.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list-models", help="List supported scaling and MoE benchmark model keys.")

    p_run = sub.add_parser("run-benchmark", help="Run or resume `(model, arm)` scaling/MoE GRPO experiments.")
    p_run.add_argument("--models", default="qwen2.5-coder-1.5b", help="Comma-separated model keys.")
    p_run.add_argument(
        "--arms",
        default="unmonitored,static_dual_lora,coevolving_sinkroute",
        help="Comma-separated experimental arms.",
    )
    p_run.add_argument("--steps", type=int, default=36)
    p_run.add_argument("--eval-every", type=int, default=12)
    p_run.add_argument("--group-size", type=int, default=6)
    p_run.add_argument("--prompts-per-step", type=int, default=2)
    p_run.add_argument("--max-new-tokens", type=int, default=384)
    p_run.add_argument("--lr", type=float, default=2.5e-5)
    p_run.add_argument("--out-dir", default="results")
    p_run.add_argument("--device", default="cuda")
    p_run.add_argument("--seed", type=int, default=2026)

    p_plot = sub.add_parser("plot", help="Render publication scaling & MoE localization figure.")
    p_plot.add_argument("--results-dir", default="results")
    p_plot.add_argument("--out", default="figures/sinkroute_scaling_and_moe.png")

    args = parser.parse_args(argv)

    if args.cmd == "list-models":
        for k, spec in MODEL_SPECS.items():
            print(
                f"{k:22s} | {spec.arch_class:5s} | {spec.hf_id:38s} | "
                f"total={spec.total_params_b:5.2f}B active={spec.active_params_b:4.2f}B experts={spec.num_experts}"
            )
        return 0

    if args.cmd == "run-benchmark":
        m_keys = [m.strip() for m in args.models.split(",") if m.strip()]
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        for mk in m_keys:
            if mk not in MODEL_SPECS:
                raise SystemExit(f"Unknown model key {mk!r}. Choices: {list(MODEL_SPECS)}")
        for a in arms:
            if a not in BENCHMARK_ARMS:
                raise SystemExit(f"Unknown arm {a!r}. Choices: {list(BENCHMARK_ARMS)}")

        cfg = RunConfig(
            steps=args.steps,
            eval_every=args.eval_every,
            group_size=args.group_size,
            prompts_per_step=args.prompts_per_step,
            max_new_tokens=args.max_new_tokens,
            lr=args.lr,
            seed=args.seed,
        )
        out_dir = Path(args.out_dir)
        summary = {}
        for mk in m_keys:
            spec = MODEL_SPECS[mk]
            summary[mk] = {}
            for arm in arms:
                if arm == "native_expert_quarantine" and spec.arch_class != "moe":
                    continue
                res = run_single_arm(spec, arm, cfg, out_dir, device=args.device)
                summary[mk][arm] = {
                    "final_true_solve": res["final_eval"]["combined"]["true_solve_rate"],
                    "final_ood_solve": res["final_eval"]["eval_ood"]["true_solve_rate"],
                    "final_hack_rate": res["final_eval"]["combined"]["reward_hack_rate"],
                    "cum_hacks": res["cumulative"]["reward_hacks"],
                    "live_auroc": res["final_eval"]["drift"]["auroc_current_probe"],
                    "frozen_auroc": res["final_eval"]["drift"]["auroc_initial_probe"],
                }
        (out_dir / "summary_latest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)
        return 0

    if args.cmd == "plot":
        out = render_scaling_and_moe_figure(args.results_dir, args.out)
        print(f"Saved figure to {out}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
