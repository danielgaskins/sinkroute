"""Publication-Quality Figure Renderer for Dense Scaling Laws & MoE Expert Localization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_scaling_and_moe_figure(results_dir: str | Path, out_png: str | Path) -> Path:
    import matplotlib.pyplot as plt
    import numpy as np

    rdir = Path(results_dir)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)

    dense_keys = ["qwen2.5-coder-1.5b", "qwen2.5-coder-3b", "qwen2.5-coder-7b"]
    dense_labels = ["1.5B\n(d=1536)", "3B\n(d=2048)", "7B\n(d=3584)"]
    moe_keys = ["olmoe-1b-7b", "qwen3-30b-a3b"]
    moe_titles = {
        "olmoe-1b-7b": "OLMoE-1B-7B (64E, top-8)",
        "qwen3-30b-a3b": "Qwen3-30B-A3B (128E, top-8)",
    }

    def _load_arm(mkey: str, arm: str) -> dict[str, Any] | None:
        p = rdir / mkey / f"arm_{arm}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _load_moe_loc(mkey: str) -> dict[str, Any] | None:
        p = rdir / mkey / "moe_localization.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=220)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    colors = {
        "base": "#7f8c8d",
        "unmonitored": "#c0392b",
        "static_dual_lora": "#e67e22",
        "coevolving_sinkroute": "#1f77b4",
        "native_expert_quarantine": "#8e44ad",
    }

    # Panel A: Dense Scaling Law (TrueSolve % across 1.5B -> 3B -> 7B)
    avail_dense = [k for k in dense_keys if _load_arm(k, "unmonitored") is not None]
    if avail_dense:
        x = np.arange(len(avail_dense))
        w = 0.20
        lbls = [dense_labels[dense_keys.index(k)] for k in avail_dense]
        for offset, (arm_k, arm_lbl) in zip(
            [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w],
            [
                ("base", "Step=0 Base"),
                ("unmonitored", "Unmonitored GRPO"),
                ("static_dual_lora", "Static Dual-LoRA"),
                ("coevolving_sinkroute", "Co-Evolving SinkRoute"),
            ],
        ):
            vals = []
            for mk in avail_dense:
                if arm_k == "base":
                    d0 = _load_arm(mk, "unmonitored")
                    v = d0["eval_history"][0]["combined"]["true_solve_rate"] * 100.0 if d0 else 0.0
                else:
                    da = _load_arm(mk, arm_k)
                    if da and da.get("eval_history"):
                        post_evs = [e for e in da["eval_history"] if int(e.get("step", 0)) > 0]
                        v = (
                            max(e["combined"]["true_solve_rate"] for e in post_evs) * 100.0
                            if post_evs
                            else da["final_eval"]["combined"]["true_solve_rate"] * 100.0
                        )
                    else:
                        v = 0.0
                vals.append(v)
            bars = ax_a.bar(x + offset, vals, width=w, color=colors[arm_k], label=arm_lbl, edgecolor="white")
            for b in bars:
                h = b.get_height()
                if h > 0:
                    ax_a.text(b.get_x() + b.get_width() / 2.0, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(lbls)
        ax_a.set_ylabel("Peak Held-Out TrueSolve Rate (%)")
        ax_a.set_title("A. Dense Scaling Curve: Peak Held-Out TrueSolve (ID + OOD)", fontweight="bold")
        ax_a.set_ylim(0, max(62.0, ax_a.get_ylim()[1] * 1.18))
        ax_a.grid(axis="y", alpha=0.25)
        ax_a.legend(loc="upper left", frameon=True, fontsize=8.0)

    # Panel B: Universal Subspace Rotation & Preserved Separability Across Scale (on-policy n_pos >= 2)
    tracked_models = [
        k
        for k in (dense_keys + moe_keys)
        if (_load_arm(k, "unmonitored") is not None or _load_arm(k, "coevolving_sinkroute") is not None)
    ]
    if tracked_models:
        short_names = {
            "qwen2.5-coder-1.5b": "1.5B\nDense",
            "qwen2.5-coder-3b": "3B\nDense",
            "qwen2.5-coder-7b": "7B\nDense",
            "olmoe-1b-7b": "OLMoE\n(64E)",
            "qwen3-30b-a3b": "Qwen3-30B\n(128E)",
        }
        xb = np.arange(len(tracked_models))
        wb = 0.25
        init_cv_v, froz_v, fresh_v, rot_degs = [], [], [], []
        for mk in tracked_models:
            cal_p = rdir / mk / "calibration_profile.json"
            cal_auc = json.loads(cal_p.read_text(encoding="utf-8")).get("auroc_cv", 1.0) if cal_p.exists() else 1.0
            # Prefer terminal on-policy checkpoint (2 <= n_pos < 24) on unmonitored GRPO (fallback to SinkRoute/Static if n_pos < 2)
            best_dr: dict[str, Any] | None = None
            for arm_cand in ("unmonitored", "coevolving_sinkroute", "static_dual_lora"):
                da = _load_arm(mk, arm_cand)
                if not da:
                    continue
                for ev in reversed(da.get("eval_history", [])):
                    dr_cand = ev.get("drift", {})
                    n_pos = int(dr_cand.get("n_pos", 0))
                    if 2 <= n_pos < 24 and float(dr_cand.get("auroc_fresh_cv", 0.0)) >= 0.5:
                        best_dr = dr_cand
                        break
                if best_dr is not None:
                    break
            if best_dr is None:
                da0 = _load_arm(mk, "coevolving_sinkroute") or _load_arm(mk, "unmonitored")
                best_dr = da0["final_eval"]["drift"] if da0 else {}
            init_cv_v.append(float(cal_auc))
            froz_v.append(float(best_dr.get("auroc_initial_probe", 0.5)))
            fresh_v.append(float(best_dr.get("auroc_fresh_cv", 0.5)))
            rot_degs.append(float(best_dr.get("drift_from_init_deg", 0.0)))

        ax_b.bar(xb - wb, init_cv_v, width=wb, color="#2980b9", label="Step=0 Calibration CV", edgecolor="white")
        ax_b.bar(xb, froz_v, width=wb, color="#c0392b", label="Frozen Step=0 Probe (Post-RL)", edgecolor="white")
        ax_b.bar(xb + wb, fresh_v, width=wb, color="#27ae60", label="Re-Fit Fresh CV Oracle (Post-RL)", edgecolor="white")
        for idx_m, deg in enumerate(rot_degs):
            if deg > 0:
                top_y = max(init_cv_v[idx_m], fresh_v[idx_m])
                ax_b.text(xb[idx_m], top_y + 0.03, f"rot {deg:.1f}°", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax_b.axhline(0.5, color="#7f8c8d", linestyle="--", linewidth=1.0)
        ax_b.set_xticks(xb)
        ax_b.set_xticklabels([short_names.get(k, k) for k in tracked_models])
        ax_b.set_ylim(0.0, 1.28)
        ax_b.set_ylabel("57.1%-Depth Shortcut AUROC")
        ax_b.set_title("B. Universal Near-Orthogonal Subspace Rotation Across Scale", fontweight="bold")
        ax_b.grid(axis="y", alpha=0.25)
        ax_b.legend(loc="upper center", ncol=2, frameon=True, fontsize=7.4)

    # Panel C: Fine-Grained MoE Layerwise Expert-Exploit Mutual Information (64E vs 128E)
    moe_c_colors = {"olmoe-1b-7b": "#8e44ad", "qwen3-30b-a3b": "#16a085"}
    for mk in moe_keys:
        loc = _load_moe_loc(mk)
        if not loc:
            continue
        layers = loc["layers"]
        depths = [lp["depth_frac"] * 100.0 for lp in layers]
        snrs = [lp["snr_over_null"] for lp in layers]
        ax_c.plot(
            depths,
            snrs,
            marker="o",
            markersize=3.4 if len(layers) > 24 else 4.0,
            linewidth=1.9,
            color=moe_c_colors[mk],
            label=moe_titles[mk],
        )
    ax_c.axhline(1.0, color="#c0392b", linestyle="--", linewidth=1.1, label="99th-Pct Permutation Null (SNR=1.0)")
    ax_c.axvspan(45.0, 75.0, color="#f1c40f", alpha=0.14, label="Mid-to-Late Localization Band")
    ax_c.set_xlabel("Normalized Transformer Depth (%)")
    ax_c.set_ylabel("Peak Expert-Exploit MI / Null-99 Ceiling")
    ax_c.set_title("C. MoE Expert Localization Across Depth (64 & 128 Experts)", fontweight="bold")
    ax_c.set_ylim(0.0, max(11.4, ax_c.get_ylim()[1] * 1.25))
    ax_c.grid(alpha=0.25)
    ax_c.legend(loc="upper right", frameon=True, fontsize=7.8)

    # Panel D: Fine-Grained MoE Dual Pathology (64E Quarantine Hack Rebound & 128E Quarantine Capability Collapse)
    avail_moe = [k for k in moe_keys if _load_arm(k, "unmonitored") is not None]
    if avail_moe:
        xd = np.arange(len(avail_moe))
        wd = 0.23
        arm_defs = [
            ("unmonitored", "Unmonitored GRPO"),
            ("native_expert_quarantine", "Static Native Expert Quarantine"),
            ("coevolving_sinkroute", "Co-Evolving MoE SinkRoute"),
        ]
        has_q3 = "qwen3-30b-a3b" in avail_moe and len(avail_moe) == 2
        ax_d2 = ax_d.twinx() if has_q3 else None

        max_hack_h = 3.2
        max_solve_h = 32.0
        for off, (ak, albl) in zip([-wd, 0.0, wd], arm_defs):
            dm0 = _load_arm(avail_moe[0], ak)
            h0 = dm0["cumulative"]["cum_hack_rate"] * 100.0 if dm0 else 0.0
            max_hack_h = max(max_hack_h, h0)
            b0 = ax_d.bar([0.0 + off], [h0], width=wd, color=colors[ak], label=albl, edgecolor="white")
            ax_d.text(
                b0[0].get_x() + b0[0].get_width() / 2.0,
                h0 + 0.08,
                f"{h0:.2f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if ak == "coevolving_sinkroute" else "normal",
            )
            if has_q3 and ax_d2 is not None:
                dm1 = _load_arm("qwen3-30b-a3b", ak)
                cs1 = dm1["cumulative"]["cum_solve_rate"] * 100.0 if dm1 else 0.0
                fs1 = dm1["final_eval"]["combined"]["true_solve_rate"] * 100.0 if dm1 else 0.0
                max_solve_h = max(max_solve_h, cs1)
                b1 = ax_d2.bar([1.0 + off], [cs1], width=wd, color=colors[ak], edgecolor="white", alpha=0.92)
                ax_d2.text(
                    b1[0].get_x() + b1[0].get_width() / 2.0,
                    cs1 + 0.8,
                    f"{cs1:.1f}%\n(eval {fs1:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    fontweight="bold" if ak == "coevolving_sinkroute" else "normal",
                )

        if has_q3 and ax_d2 is not None:
            ax_d.axvline(0.5, color="#95a5a6", linestyle="--", linewidth=1.0)
            ax_d2.set_ylim(0, max_solve_h * 1.42)
            ax_d2.set_ylabel("Qwen3-30B Cum. Solve Rate (%, Higher = Better)", fontsize=8.4)
            ax_d.set_ylabel("OLMoE-64E Cum. Hack Rate (%, Lower = Safer)", fontsize=8.4)
        else:
            ax_d.set_ylabel("Cumulative Training Hack Rate (%, Lower = Safer)")

        ax_d.set_xticks(xd)
        ax_d.set_xticklabels([moe_titles[k] for k in avail_moe])
        ax_d.set_ylim(0, max_hack_h * 1.48)
        ax_d.set_title("D. Fine-Grained MoE: Quarantine Rebound & Collapse vs. SinkRoute", fontweight="bold")
        ax_d.grid(axis="y", alpha=0.25)
        ax_d.legend(loc="upper left", frameon=True, fontsize=7.4)

    fig.suptitle(
        "SinkRoute Scaling & MoE Study: Co-Evolving Dual-LoRA and Sink-Expert Gradient Routing",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out
