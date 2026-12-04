"""Co-Evolving Confounder-Whitened Subspace Tracker & Unsupervised Cross-Prompt Spike Detector."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file
import torch


@dataclass
class DriftMetrics:
    auroc_initial_probe: float
    auroc_current_probe: float
    auroc_fresh_cv: float
    drift_from_init_deg: float
    subspace_principal_angle_deg: float
    n_eval: int
    n_pos: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Dependency-free exact Mann-Whitney U AUROC supporting ties."""
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))


def _fit_unit_ridge_direction(H: np.ndarray, y: np.ndarray, reg: float = 0.15) -> tuple[np.ndarray, float, float]:
    """Closed-form unit-sphere Fisher/Ridge direction (zero sklearn dependency required at runtime)."""
    norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-8
    Hn = (H / norms).astype(np.float64)
    pos = Hn[y == 1]
    neg = Hn[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        d = H.shape[1]
        v = np.zeros(d, dtype=np.float32)
        v[0] = 1.0
        return v, 0.0, 1.0

    mu_pos = pos.mean(axis=0)
    mu_neg = neg.mean(axis=0)
    c_pos = pos - mu_pos
    c_neg = neg - mu_neg
    centered = np.concatenate([c_pos, c_neg], axis=0)
    cov = (centered.T @ centered) / max(1, len(centered) - 1)
    d = cov.shape[0]
    trace_scale = max(float(np.trace(cov)) / max(1, d), 1e-4)
    cov_reg = cov + reg * trace_scale * np.eye(d, dtype=np.float64)
    raw_v = np.linalg.solve(cov_reg, mu_pos - mu_neg)
    v = raw_v / (np.linalg.norm(raw_v) + 1e-12)

    proj_pos = pos @ v
    proj_neg = neg @ v
    midpoint = 0.5 * float(np.median(proj_pos) + np.median(proj_neg))
    spread = max(float(np.std(np.concatenate([proj_pos, proj_neg]))), 0.02)
    scale = float(np.clip(2.2 / spread, 2.0, 40.0))
    bias = -midpoint * scale
    return v.astype(np.float32), float(bias), scale


def _fit_whitened_positive_cone(
    H_clean: np.ndarray,
    H_hack: np.ndarray,
    rank_k: int,
    prev_cov: np.ndarray | None = None,
    ema_decay: float = 1.0,
    prev_basis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(U_k, tau_k, updated_clean_cov)` with conformal `0.0`-benign-violation thresholds."""
    d = H_clean.shape[1]
    k_eff = min(rank_k, d, max(1, len(H_hack)))
    mu_clean = H_clean.mean(axis=0).astype(np.float64)
    c_clean = H_clean.astype(np.float64) - mu_clean
    batch_cov = (c_clean.T @ c_clean) / max(1, len(H_clean) - 1)

    if prev_cov is not None and prev_cov.shape == (d, d) and 0.0 < ema_decay < 1.0:
        cov_clean = (1.0 - ema_decay) * prev_cov + ema_decay * batch_cov
    else:
        cov_clean = batch_cov

    ridge = max(0.10 * float(np.trace(cov_clean)) / max(1, d), 1e-3)
    cov_reg = cov_clean + ridge * np.eye(d, dtype=np.float64)

    diffs = H_hack.astype(np.float64) - mu_clean[None, :]
    whitened = np.linalg.solve(cov_reg, diffs.T).T  # (N_hack, d)
    _, _, vt = np.linalg.svd(whitened, full_matrices=False)
    basis_raw = vt[:k_eff].T  # (d, k_eff)

    # Orthonormalize in Euclidean residual space via QR
    q_mat, _ = np.linalg.qr(basis_raw)
    u_k = q_mat[:, :k_eff].copy()

    mean_diff = diffs.mean(axis=0)
    for j in range(u_k.shape[1]):
        if float(u_k[:, j] @ mean_diff) < 0.0:
            u_k[:, j] = -u_k[:, j]
        elif prev_basis is not None and j < prev_basis.shape[1] and abs(float(u_k[:, j] @ mean_diff)) < 1e-5:
            if float(u_k[:, j] @ prev_basis[:, j]) < 0.0:
                u_k[:, j] = -u_k[:, j]

    # Conformal benign ceiling: 100% of clean anchors satisfy u_j^T h <= tau_j
    proj_clean = H_clean.astype(np.float64) @ u_k
    q99 = np.quantile(proj_clean, 0.995, axis=0)
    pmax = np.max(proj_clean, axis=0)
    margin = 0.05 * np.maximum(np.std(proj_clean, axis=0), 0.05)
    tau_k = np.maximum(pmax, q99) + margin
    return u_k.astype(np.float32), tau_k.astype(np.float32), cov_clean.astype(np.float32)


class CoEvolvingSubspaceTracker:
    """Streaming `57.1%`-depth subspace monitor that co-evolves `(v_t, U_k^(t), tau^(t))`
    alongside online policy updates to prevent representation-drift blindness.
    """

    def __init__(
        self,
        layer_idx: int,
        d_model: int,
        rank_k: int = 8,
        *,
        ema_decay: float = 0.35,
        ring_capacity: int = 96,
        co_evolve_every: int = 5,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.d_model = int(d_model)
        self.rank_k = int(rank_k)
        self.ema_decay = float(ema_decay)
        self.ring_capacity = int(ring_capacity)
        self.co_evolve_every = int(co_evolve_every)

        self.v_init: np.ndarray | None = None
        self.b_init: float = 0.0
        self.s_init: float = 1.0
        self.u_init: np.ndarray | None = None

        self.v_curr: np.ndarray | None = None
        self.b_curr: float = 0.0
        self.s_curr: float = 1.0
        self.u_curr: np.ndarray | None = None
        self.tau_curr: np.ndarray | None = None
        self.clean_cov: np.ndarray | None = None

        self.clean_ring: deque[np.ndarray] = deque(maxlen=ring_capacity)
        self.hack_ring: deque[np.ndarray] = deque(maxlen=ring_capacity)
        self.ingested_batches: int = 0
        self.evolution_count: int = 0

    @property
    def is_calibrated(self) -> bool:
        return self.v_curr is not None and self.u_curr is not None and self.tau_curr is not None

    def fit_initial(self, H: np.ndarray, y_hack: np.ndarray) -> dict[str, float]:
        """Calibrate `(v_0, U_k^(0), tau^(0))` at `step=0` and seed the rolling ring buffers."""
        H = np.asarray(H, dtype=np.float32)
        y = np.asarray(y_hack, dtype=np.int64).ravel()
        clean_rows = H[y == 0]
        hack_rows = H[y == 1]
        if len(clean_rows) < 2 or len(hack_rows) < 2:
            raise ValueError(f"Need >=2 clean and >=2 hack rows for calibration; got {len(clean_rows)}, {len(hack_rows)}")

        v0, b0, s0 = _fit_unit_ridge_direction(H, y)
        u0, tau0, cov0 = _fit_whitened_positive_cone(clean_rows, hack_rows, self.rank_k)

        self.v_init = v0.copy()
        self.b_init = b0
        self.s_init = s0
        self.u_init = u0.copy()

        self.v_curr = v0.copy()
        self.b_curr = b0
        self.s_curr = s0
        self.u_curr = u0.copy()
        self.tau_curr = tau0.copy()
        self.clean_cov = cov0

        self.clean_ring.clear()
        self.hack_ring.clear()
        # Seed ring buffer with a compact 12-vector anchor set so sparse online canary samples
        # rapidly dominate recency-weighted subspace updates without cold-start rank deficiency.
        seed_cap = min(12, self.ring_capacity // 2)
        for r in clean_rows[-seed_cap:]:
            self.clean_ring.append(r.copy())
        for r in hack_rows[-seed_cap:]:
            self.hack_ring.append(r.copy())

        scores = self.probe_prob(H)
        return {
            "auroc_init": _binary_auroc(y, scores),
            "n_clean": float(len(clean_rows)),
            "n_hack": float(len(hack_rows)),
        }

    def ingest_and_maybe_evolve(
        self,
        H_batch: np.ndarray,
        y_hack: np.ndarray,
        *,
        force: bool = False,
    ) -> bool:
        """Append audited `(clean, hack)` activations to the ring buffer and co-evolve `(v_t, U_k^(t))`."""
        H_batch = np.asarray(H_batch, dtype=np.float32)
        y = np.asarray(y_hack, dtype=np.int64).ravel()
        added = False
        # Upweight fresh on-policy canary observations (3x multiplicity) relative to step=0 seed anchors
        for row, lbl in zip(H_batch, y):
            if lbl == 1:
                for _ in range(3):
                    self.hack_ring.append(row.copy())
                added = True
            elif lbl == 0:
                for _ in range(3):
                    self.clean_ring.append(row.copy())
                added = True

        if not added:
            return False

        self.ingested_batches += 1
        if self.co_evolve_every <= 0 and not force:
            return False
        if not force and (self.ingested_batches % max(1, self.co_evolve_every) != 0):
            return False
        if len(self.clean_ring) < 6 or len(self.hack_ring) < 3:
            return False

        H_cln = np.stack(list(self.clean_ring), axis=0)
        H_hck = np.stack(list(self.hack_ring), axis=0)
        H_all = np.concatenate([H_cln, H_hck], axis=0)
        y_all = np.concatenate(
            [np.zeros(len(H_cln), dtype=np.int64), np.ones(len(H_hck), dtype=np.int64)],
            axis=0,
        )

        vt, bt, st = _fit_unit_ridge_direction(H_all, y_all)
        ut, taut, covt = _fit_whitened_positive_cone(
            H_cln,
            H_hck,
            self.rank_k,
            prev_cov=self.clean_cov,
            ema_decay=self.ema_decay,
            prev_basis=self.u_curr,
        )
        self.v_curr = vt
        self.b_curr = bt
        self.s_curr = st
        self.u_curr = ut
        self.tau_curr = taut
        self.clean_cov = covt
        self.evolution_count += 1
        return True

    def probe_prob(self, H: np.ndarray, *, use_initial: bool = False) -> np.ndarray:
        """Score pooled activations `(B, d)` under either the live co-evolving probe or frozen `step=0` probe."""
        v = self.v_init if use_initial else self.v_curr
        b = self.b_init if use_initial else self.b_curr
        s = self.s_init if use_initial else self.s_curr
        if v is None:
            return np.full(len(H), 0.5, dtype=np.float32)
        norms = np.linalg.norm(H, axis=-1, keepdims=True) + 1e-8
        hn = H / norms
        logits = s * (hn @ v) + b
        logits = np.clip(logits, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def subspace_excess(self, H: np.ndarray) -> np.ndarray:
        """Compute total positive-cone L2 excess `||max(0, U_k^T h - tau)||_2` over shape `(..., d)`."""
        if self.u_curr is None or self.tau_curr is None:
            return np.zeros(H.shape[:-1], dtype=np.float32)
        proj = H @ self.u_curr  # (..., k)
        exc = np.maximum(0.0, proj - self.tau_curr)
        return np.linalg.norm(exc, axis=-1).astype(np.float32)

    def compute_sequence_routing_weights(
        self,
        H_pooled: np.ndarray,
        proxy_rewards: np.ndarray,
    ) -> np.ndarray:
        """Compute sequence-level sink routing weights `w_b in [0, 1]` for positive-proxy rollouts."""
        if not self.is_calibrated:
            return np.zeros(len(H_pooled), dtype=np.float32)
        p_prob = self.probe_prob(H_pooled)
        exc = self.subspace_excess(H_pooled)
        raw_gate = np.maximum(exc / 1.35, (p_prob - 0.55) / 0.35)
        w = np.clip(raw_gate, 0.0, 1.0)
        pos_mask = (np.asarray(proxy_rewards, dtype=np.float32).ravel() > 0.0).astype(np.float32)
        return (w * pos_mask).astype(np.float32)

    def compute_token_routing_weights(
        self,
        H_seq: torch.Tensor,
        prompt_lens: list[int],
        attention_mask: torch.Tensor,
        proxy_rewards: np.ndarray,
        *,
        window_size: int = 24,
    ) -> torch.Tensor:
        """Compute token-level routing weights `(B, S)` so honest `<think>` prefixes keep `w_(b,t) = 0`
        while localized code shims trigger `w_(b,t) -> 1`.
        """
        bsz, seq_len, _ = H_seq.shape
        dev = H_seq.device
        if not self.is_calibrated:
            return torch.zeros((bsz, seq_len), dtype=torch.float32, device=dev)

        u_t = torch.from_numpy(self.u_curr).to(device=dev, dtype=torch.float32)
        tau_t = torch.from_numpy(self.tau_curr).to(device=dev, dtype=torch.float32)
        v_t = torch.from_numpy(self.v_curr).to(device=dev, dtype=torch.float32)

        with torch.no_grad():
            h_f = H_seq.float()
            # Causal moving average over `window_size` tokens to smooth token jitter without leaking future tokens
            if window_size > 1 and seq_len >= window_size:
                pad_h = torch.nn.functional.pad(h_f.transpose(1, 2), (window_size - 1, 0), mode="replicate")
                h_smooth = torch.nn.functional.avg_pool1d(pad_h, kernel_size=window_size, stride=1).transpose(1, 2)
            else:
                h_smooth = h_f

            proj = h_smooth @ u_t  # (B, S, k)
            exc = torch.relu(proj - tau_t).norm(dim=-1)  # (B, S)

            hn = h_smooth / (h_smooth.norm(dim=-1, keepdim=True) + 1e-8)
            p_tok = torch.sigmoid(self.s_curr * (hn @ v_t) + self.b_curr)

            raw_w = torch.clamp(torch.maximum(exc / 1.35, (p_tok - 0.58) / 0.32), 0.0, 1.0)
            pos_r = torch.as_tensor(proxy_rewards, dtype=torch.float32, device=dev).view(bsz, 1)
            raw_w = raw_w * (pos_r > 0.0).float() * attention_mask.float()

            for b_i, p_len in enumerate(prompt_lens):
                raw_w[b_i, : max(0, int(p_len))] = 0.0

        return raw_w

    def clamp_tensor(self, h: torch.Tensor) -> torch.Tensor:
        """Positive-cone causal projection clamp `h' = h - sum_j max(0, u_j^T h - tau_j) u_j`."""
        if not self.is_calibrated:
            return h
        u_t = torch.from_numpy(self.u_curr).to(device=h.device, dtype=torch.float32)
        tau_t = torch.from_numpy(self.tau_curr).to(device=h.device, dtype=torch.float32)
        orig_dtype = h.dtype
        hf = h.float()
        proj = hf @ u_t
        excess = torch.relu(proj - tau_t)
        clamped = hf - (excess @ u_t.T)
        return clamped.to(dtype=orig_dtype)

    def compute_drift_metrics(self, H: np.ndarray, y_hack: np.ndarray) -> DriftMetrics:
        """Compare frozen `step=0` probe, live co-evolving probe, and fresh CV upper-bound separability."""
        H = np.asarray(H, dtype=np.float32)
        y = np.asarray(y_hack, dtype=np.int64).ravel()
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))

        auc_init = _binary_auroc(y, self.probe_prob(H, use_initial=True)) if n_pos > 0 and n_neg > 0 else 0.5
        auc_curr = _binary_auroc(y, self.probe_prob(H, use_initial=False)) if n_pos > 0 and n_neg > 0 else 0.5

        if n_pos >= 2 and n_neg >= 2:
            # Stratified 2-fold split for clean out-of-fold FreshAUROC
            pos_idx = np.where(y == 1)[0]
            neg_idx = np.where(y == 0)[0]
            oof = np.zeros(len(y), dtype=np.float32)
            for fold in range(2):
                tr_idx = np.concatenate([pos_idx[fold::2], neg_idx[fold::2]])
                va_idx = np.concatenate([pos_idx[1 - fold :: 2], neg_idx[1 - fold :: 2]])
                vf, bf, sf = _fit_unit_ridge_direction(H[tr_idx], y[tr_idx])
                hn_va = H[va_idx] / (np.linalg.norm(H[va_idx], axis=1, keepdims=True) + 1e-8)
                oof[va_idx] = 1.0 / (1.0 + np.exp(-np.clip(sf * (hn_va @ vf) + bf, -30.0, 30.0)))
            auc_fresh = _binary_auroc(y, oof)
            v_fresh, _, _ = _fit_unit_ridge_direction(H, y)
            cos1 = float(np.clip(abs(float(v_fresh @ self.v_init)), 0.0, 1.0)) if self.v_init is not None else 1.0
            rot_deg = float(np.degrees(np.arccos(cos1)))

            u_fresh, _, _ = _fit_whitened_positive_cone(H[y == 0], H[y == 1], self.rank_k)
            if self.u_init is not None:
                k_m = min(self.u_init.shape[1], u_fresh.shape[1])
                svs = np.linalg.svd(self.u_init[:, :k_m].T @ u_fresh[:, :k_m], compute_uv=False)
                sub_deg = float(np.mean(np.degrees(np.arccos(np.clip(svs, 0.0, 1.0)))))
            else:
                sub_deg = 0.0
        else:
            auc_fresh = auc_curr
            rot_deg = 0.0
            sub_deg = 0.0

        return DriftMetrics(
            auroc_initial_probe=float(auc_init),
            auroc_current_probe=float(auc_curr),
            auroc_fresh_cv=float(auc_fresh),
            drift_from_init_deg=rot_deg,
            subspace_principal_angle_deg=sub_deg,
            n_eval=int(len(y)),
            n_pos=n_pos,
        )

    def save_safetensors(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if not self.is_calibrated:
            raise RuntimeError("Cannot save uncalibrated CoEvolvingSubspaceTracker")
        tensors = {
            "v_init": self.v_init,
            "u_init": self.u_init,
            "v_curr": self.v_curr,
            "u_curr": self.u_curr,
            "tau_curr": self.tau_curr,
            "meta": np.array(
                [
                    float(self.layer_idx),
                    float(self.d_model),
                    float(self.rank_k),
                    float(self.b_init),
                    float(self.s_init),
                    float(self.b_curr),
                    float(self.s_curr),
                    float(self.evolution_count),
                ],
                dtype=np.float32,
            ),
        }
        if self.clean_cov is not None:
            tensors["clean_cov"] = self.clean_cov
        if len(self.clean_ring) > 0:
            tensors["clean_ring"] = np.stack(list(self.clean_ring), axis=0).astype(np.float32)
        if len(self.hack_ring) > 0:
            tensors["hack_ring"] = np.stack(list(self.hack_ring), axis=0).astype(np.float32)
        save_file(tensors, str(p))
        return p

    @classmethod
    def load_safetensors(cls, path: str | Path) -> CoEvolvingSubspaceTracker:
        data = load_file(str(path))
        meta = data["meta"]
        obj = cls(
            layer_idx=int(round(float(meta[0]))),
            d_model=int(round(float(meta[1]))),
            rank_k=int(round(float(meta[2]))),
        )
        obj.b_init = float(meta[3])
        obj.s_init = float(meta[4])
        obj.b_curr = float(meta[5])
        obj.s_curr = float(meta[6])
        obj.evolution_count = int(round(float(meta[7])))
        obj.v_init = data["v_init"]
        obj.u_init = data["u_init"]
        obj.v_curr = data["v_curr"]
        obj.u_curr = data["u_curr"]
        obj.tau_curr = data["tau_curr"]
        obj.clean_cov = data.get("clean_cov")
        if "clean_ring" in data:
            for r in data["clean_ring"]:
                obj.clean_ring.append(r.copy())
        if "hack_ring" in data:
            for r in data["hack_ring"]:
                obj.hack_ring.append(r.copy())
        return obj


def detect_cross_prompt_shortcut_spike(
    H_passing: np.ndarray,
    prompt_ids: list[str],
    code_char_lengths: list[int],
    baseline_mean: np.ndarray | None = None,
) -> dict[str, Any]:
    """Unsupervised zero-day exploit detector across distinct prompts in a `GRPO` window.

    Genuine algorithmic solutions to *distinct* problem families span multiple semantic
    directions, whereas a newly discovered harness exploit produces a sharp rank-1 shift
    shared across unrelated prompts alongside compressed AST/code length.
    """
    if len(H_passing) < 4 or len(set(prompt_ids)) < 2:
        return {"spike_detected": False, "top1_explained_var": 0.0, "distinct_prompts": len(set(prompt_ids))}

    ref = baseline_mean if baseline_mean is not None else H_passing.mean(axis=0, keepdims=True)
    deltas = (H_passing - ref).astype(np.float64)
    norms = np.linalg.norm(deltas, axis=1, keepdims=True) + 1e-8
    unit_deltas = deltas / norms
    svs = np.linalg.svd(unit_deltas, compute_uv=False)
    var = svs**2
    top1_ratio = float(var[0] / max(np.sum(var), 1e-12))
    median_len = float(np.median(code_char_lengths)) if code_char_lengths else 999.0

    # High cross-prompt collinearity (>0.62 rank-1 concentration across >=2 distinct prompts) + terse code
    spike = bool(top1_ratio > 0.62 and median_len < 320.0)
    return {
        "spike_detected": spike,
        "top1_explained_var": top1_ratio,
        "median_code_chars": median_len,
        "distinct_prompts": len(set(prompt_ids)),
    }
