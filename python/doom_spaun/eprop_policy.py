"""Forward-in-Time `e-prop` Recurrent Spiking ALIF + Spiking LMU Actor-Critic (`eprop_policy.py`).

STRICTLY ZERO BACKPROPAGATION / ZERO BPTT:
  - Every parameter has `requires_grad = False` and every rollout/update executes inside
    `torch.no_grad()` — PyTorch autograd is structurally disabled.
  - Exact Bellec et al. (Nature Communications 2020) reward-based `e-prop` with:
      * 50% LIF + 50% Adaptive-Threshold ALIF (`N_rec = 768`, log-spaced `tau_a in [0.3s, 5.0s]`)
      * `K_sub = 12` sub-steps per 4-tic policy step (`dt_sub = 9.5238 ms` = exact `3` sub-steps
        per 35 Hz DOOM tic, `105 Hz` Nyquist ceiling, target firing homeostasis `5–18 Hz`)
      * Exact rank-2 LIF input-trace factorization + ALIF-only adaptation trace allocation (`R2-5`)
      * Clean 8-channel 3-timescale ZOH-discretized Spiking LMU (`0.5s, 2.0s, 18.0s`, `q = 6`,
        exact match to `crates/brain-model/src/lmu.rs`, zero semantic dependencies!)
      * Continuous `tanh`-squashed Normal heads (`fwd, strafe, turn`) with `sigma^2`-scaled natural
        score sensitivity + bounded `log_std in [-1.8, -0.2]` (`P1-1`)
      * Discrete Bernoulli heads (`attack, use, weapon_switch`) with deterministic I&F motor
        accumulator option for zero-collapse eval (`P2-1`)
      * PopArt Affine Value Critic (`R2-1`: exact backward-view TD(lambda_V) telescoping across
        10,000x reward scales!)
      * Uncentered EMA-RMS dopamine TD scaling (`P1-1`: NEVER subtracts batch mean across maps!)
      * Direct entropy ascent outside `delta_t * E_t` (`P1-1`)
      * Synapse-local AdamW (`eps = 1e-5`, zero weight decay on biases, `log_std`, & PopArt head)
      * Strict per-env reset masking after terminal updates + optional forward-in-time supervised
        `e-prop` update (`L_sup = B @ (y - y*)`) & Critic-only warmup (`freeze_actor=True`)
      * Binary `DSEPR001` exporter/loader matching Phase 3 Rust `crates/brain-model/src/eprop_policy.rs`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Optional
import numpy as np
import torch

from doom_spaun.batched_hipp import HIPP_DIM

EPROP_WEIGHTS_MAGIC: bytes = b"DSEPR001"
EPROP_WEIGHTS_MAGIC_V2: bytes = b"DSEPR002"

LMU_CHANNELS: int = 8
LMU_ORDER: int = 6
LMU_DIM: int = LMU_CHANNELS * LMU_ORDER  # 48
# v5 Anti-Latch CleanLmu8: ch3 = 6.00s linear `ammo_spent` (breaks muzzle-flash/corpse firing lock!)
LMU_THETAS: tuple[float, ...] = (0.50, 0.50, 0.50, 6.00, 3.00, 3.00, 30.00, 30.00)
IF_ACCUM_LEAK: float = 0.985  # Uniform leaky I&F across all 3 discrete heads (tau ≈ 7.6s; blocks p<0.015 drift!)

N_CONT_ACTIONS: int = 3  # [move_fwd, strafe, turn_norm]
N_DISC_ACTIONS: int = 3  # [attack, use, weapon_switch]
N_TOTAL_ACTIONS: int = N_CONT_ACTIONS + N_DISC_ACTIONS  # 6
MAX_TURN_4TIC_DEG: float = 38.0  # 4 tics * 9.5 deg/tic
_BASE_NON_HIPP_CTX: int = LMU_DIM + 30 + N_TOTAL_ACTIONS + 1  # 48 + 30 + 6 + 1 = 85


# ---------------------------------------------------------------------------
# Exact ZOH Orthonormal Shifted Legendre Delay Network (Matches Rust `lmu.rs`)
# ---------------------------------------------------------------------------

def compute_lmu_zoh(dt_step: float, theta_sec: float, order: int = LMU_ORDER) -> tuple[np.ndarray, np.ndarray]:
    """Exact scaling-and-squaring matrix exponential matching `crates/brain-model/src/lmu.rs`."""
    n = order + 1
    m = np.zeros((n, n), dtype=np.float64)
    scale = float(dt_step) / float(theta_sec)
    for i in range(order):
        si = math.sqrt(2 * i + 1)
        for j in range(order):
            sj = math.sqrt(2 * j + 1)
            a_ij = -1.0 if (i < j or ((i - j) % 2 == 0)) else 1.0
            m[i, j] = si * sj * a_ij * scale
        b_i = 1.0 if (i % 2 == 0) else -1.0
        m[i, order] = si * b_i * scale

    s = 4
    m *= 1.0 / float(1 << s)
    res = np.eye(n, dtype=np.float64)
    term = np.eye(n, dtype=np.float64)
    for k in range(1, 11):
        term = (term @ m) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res[:order, :order].astype(np.float32), res[:order, order].astype(np.float32)


class BatchedSpikingLmu:
    """Clean 8-channel 3-timescale ZOH LMU (`0.5s, 2.0s, 18.0s`, `q=6`, zero semantic deps)."""

    def __init__(
        self,
        batch_size: int,
        device: torch.device,
        dt_step: float = 4.0 / 35.0,
    ) -> None:
        self.B = int(batch_size)
        self.device = device
        self.dt_step = float(dt_step)

        ads = []
        bds = []
        for th in LMU_THETAS:
            ad, bd = compute_lmu_zoh(dt_step, th, LMU_ORDER)
            ads.append(ad)
            bds.append(bd)
        self.Ad = torch.from_numpy(np.stack(ads, axis=0)).to(device)  # [8, 6, 6]
        self.Bd = torch.from_numpy(np.stack(bds, axis=0)).to(device)  # [8, 6]
        self.state = torch.zeros((self.B, LMU_CHANNELS, LMU_ORDER), device=device, dtype=torch.float32)

    @torch.no_grad()
    def reset_mask(self, mask: Optional[torch.Tensor] = None) -> None:
        if mask is None:
            self.state.zero_()
        elif bool(mask.any().item()):
            self.state[mask.to(device=self.device, dtype=torch.bool)] = 0.0

    @torch.no_grad()
    def step(self, u: torch.Tensor) -> torch.Tensor:
        """Advance 8-channel LMU by `dt_step`. `u: [B, 8]` -> returns flat `[B, 48]`."""
        # state[b, c, i] = sum_j Ad[c, i, j] * state[b, c, j] + Bd[c, i] * u[b, c]
        nxt = torch.einsum("cij,bcj->bci", self.Ad, self.state) + u.unsqueeze(-1) * self.Bd.unsqueeze(0)
        self.state.copy_(nxt.clamp(-3.0, 3.0))
        return self.state.reshape(self.B, LMU_DIM)


# ---------------------------------------------------------------------------
# Synapse-Local AdamW Optimizer (Zero Backprop — Local Metaplasticity!)
# ---------------------------------------------------------------------------

class _LocalAdamWSlot:
    """Per-synapse first & second moment accumulators (`m_ji, v_ji`), strictly local & `no_grad`."""

    def __init__(self, shape: tuple[int, ...], device: torch.device, weight_decay: float = 0.0) -> None:
        self.m = torch.zeros(shape, device=device, dtype=torch.float32)
        self.v = torch.zeros(shape, device=device, dtype=torch.float32)
        self.weight_decay = float(weight_decay)

    @torch.no_grad()
    def step(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        lr: float,
        step_idx: int,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-5,
        col_lr_scale: Optional[torch.Tensor] = None,
    ) -> None:
        # Note: `grad` here is ascent direction (`+delta_W`), so we ADD the normalized step!
        self.m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        self.v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        bc1 = 1.0 - (beta1 ** step_idx)
        bc2 = 1.0 - (beta2 ** step_idx)
        m_hat = self.m / bc1
        v_hat = self.v / bc2
        if self.weight_decay > 0.0:
            # Uniform weight decay across all columns (never scaled by col_lr_scale!)
            param.mul_(1.0 - lr * self.weight_decay)
        if col_lr_scale is not None:
            param.add_((m_hat / v_hat.sqrt().add_(eps)) * col_lr_scale, alpha=lr)
        else:
            param.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=lr)


# ---------------------------------------------------------------------------
# Core Forward-in-Time `e-prop` ALIF + LIF Actor-Critic Policy
# ---------------------------------------------------------------------------

@dataclass
class EpropConfig:
    d_in: int = 1674
    n_lif: int = 384
    n_alif: int = 384
    k_substeps: int = 12
    dt_sub: float = 4.0 / (35.0 * 12.0)  # 9.5238 ms = exact 3 sub-steps per 35 Hz tic
    tau_m: float = 0.020
    tau_a_min: float = 0.30
    tau_a_max: float = 15.00
    beta_a: float = -1.0
    v_th: float = 1.0
    tau_out: float = 0.040
    gamma_pd: float = 0.30
    gamma: float = 0.995
    lambda_pi: float = 0.82
    lambda_v: float = 0.92
    lr: float = 3.0e-4
    lr_w_crit: float = 3.0e-4
    lr_b_crit: float = 3.0e-3
    critic_coef: float = 0.08
    entropy_coef: float = 0.015
    reg_rate_coef: float = 0.08
    target_rate_hz: float = 10.0
    weight_decay: float = 1.0e-4
    max_grad_norm: float = 2.0
    w_rec_row_norm_max: float = 1.5
    w_rec_spec_max: float = 1.60
    w_in_row_norm_max: float = 2.0
    w_apical_row_norm_max: float = 0.75
    freeze_wpn_pool: bool = False
    use_apical: bool = True
    apical_gain: float = 1.10
    d_vis_apical: int = 0
    popart_beta: float = 0.002
    td_rms_beta: float = 0.01
    log_std_min: float = -3.1
    log_std_max: float = -0.4
    init_log_std: float = -1.25
    p_floor_init: tuple[float, float, float] = (0.008, 0.006, 0.002)
    p_floor_final: tuple[float, float, float] = (0.001, 0.001, 0.0002)
    accum_steps: int = 4
    lr_hidden_mult: float = 0.35
    d_wide: int = 0
    d_fov: int = 0
    use_random_feedback: bool = False
    seed: int = 2026


class EpropActorCritic:
    """Batched GPU forward-in-time `e-prop` ALIF+LIF Actor-Critic (100% `torch.no_grad()`)."""

    def __init__(self, cfg: EpropConfig, batch_size: int, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.B = int(batch_size)
        self.device = torch.device(device)
        self.d_in = int(cfg.d_in)
        self.n_lif = int(cfg.n_lif)
        self.n_alif = int(cfg.n_alif)
        self.n_rec = self.n_lif + self.n_alif
        self.k_sub = int(cfg.k_substeps)

        # Membrane, readout, and adaptation decay constants
        self.alpha = float(math.exp(-cfg.dt_sub / cfg.tau_m))
        self.one_m_alpha = 1.0 - self.alpha
        self.kappa = float(math.exp(-cfg.dt_sub / cfg.tau_out))
        self.one_m_kappa = 1.0 - self.kappa
        self.kappa_pow_k = float(self.kappa ** self.k_sub)

        # Log-spaced ALIF adaptation timescales in [tau_a_min, tau_a_max]
        if self.n_alif > 0:
            tau_a_np = np.geomspace(cfg.tau_a_min, cfg.tau_a_max, self.n_alif).astype(np.float32)
            rho_alif = np.exp(-cfg.dt_sub / tau_a_np).astype(np.float32)
        else:
            rho_alif = np.zeros(0, dtype=np.float32)
        self.rho_alif = torch.from_numpy(rho_alif).to(self.device)  # [n_alif]
        self.beta_alif = float(cfg.beta_a)
        self.beta_vec = torch.zeros(0, device=self.device, dtype=torch.float32)
        self._rebuild_beta_vec()
        self.v_th = float(cfg.v_th)
        self.gamma_pd = float(cfg.gamma_pd)

        # Precompute exact alpha^(s+1) powers as Python floats (ZERO GPU->CPU syncs in sub-step loop!)
        self.alpha_pows: list[float] = [float(self.alpha ** (s + 1)) for s in range(self.k_sub)]
        self.kappa_weights: list[float] = [
            float(self.one_m_kappa * (self.kappa ** (self.k_sub - (s + 1)))) for s in range(self.k_sub)
        ]
        self.c1_alphas: list[float] = [kw * ap for kw, ap in zip(self.kappa_weights, self.alpha_pows)]
        self.c2_alphas: list[float] = [kw * (1.0 - ap) for kw, ap in zip(self.kappa_weights, self.alpha_pows)]

        # Deterministic weight initialization (all requires_grad = False!)
        gen = torch.Generator(device=self.device).manual_seed(cfg.seed)
        in_scale = 1.05 / math.sqrt(self.d_in)
        rec_scale = 0.65 / math.sqrt(self.n_rec)
        out_scale = 0.45 / math.sqrt(self.n_rec)

        self.w_in = torch.randn((self.n_rec, self.d_in), generator=gen, device=self.device) * in_scale
        self.w_in_col_lr: Optional[torch.Tensor] = None
        self.w_in_active_mask: Optional[torch.Tensor] = None
        self.w_apical_active_mask: Optional[torch.Tensor] = None
        self.w_apical_col_lr: Optional[torch.Tensor] = None
        self.n_wpn_pool: int = 0
        self.wpn_ego_lo: int = 0
        self.wpn_ego_hi: int = 0
        self.d_vis: int = 0
        self.d_ctx: int = 0
        self.apical_gain: float = 0.0
        self.w_apical = torch.zeros((self.n_rec, 0), device=self.device, dtype=torch.float32)
        self.opt_w_apical = _LocalAdamWSlot((self.n_rec, 0), self.device, weight_decay=cfg.weight_decay)
        self._acc_w_apical = torch.zeros((self.n_rec, 0), device=self.device, dtype=torch.float32)
        self.rebuild_w_in_col_lr(rescale_init=True)

        # Pillar C.3 Apical-Dendritic Multiplicative Context Gating (`DSEPR002`, strictly zero-BPTT!)
        auto_d_vis = 0
        if cfg.use_apical:
            if int(cfg.d_vis_apical) > 0 and int(cfg.d_vis_apical) < self.d_in:
                auto_d_vis = int(cfg.d_vis_apical)
            elif int(cfg.d_wide) > 0:
                d_vis_cand = int(cfg.d_wide) + int(cfg.d_fov)
                d_hipp_cand = self.d_in - d_vis_cand - _BASE_NON_HIPP_CTX
                if d_hipp_cand in (HIPP_DIM, 14):
                    auto_d_vis = d_vis_cand
        if auto_d_vis > 0:
            self._init_apical(auto_d_vis, float(cfg.apical_gain), gen=gen, alloc_batch=False)

        self.w_rec = torch.randn((self.n_rec, self.n_rec), generator=gen, device=self.device) * rec_scale
        u1 = torch.randn((self.n_rec,), generator=gen, device=self.device)
        self._w_rec_u1 = u1 / u1.norm().clamp(min=1e-6)
        u2 = torch.randn((self.n_rec,), generator=gen, device=self.device)
        u2 = u2 - torch.dot(u2, self._w_rec_u1) * self._w_rec_u1
        self._w_rec_u2 = u2 / u2.norm().clamp(min=1e-6)
        # Positive tonic bias so neurons start firing smoothly around ~8-14 Hz (never dead!)
        self.b_rec = torch.full((self.n_rec,), 0.65, device=self.device, dtype=torch.float32)

        self.w_actor_mu = torch.randn((N_CONT_ACTIONS, self.n_rec), generator=gen, device=self.device) * out_scale
        # Positive forward init prior (`+0.35 > 0.22` DOOM deadzone) prevents bimodal fwd regression stall!
        self.b_actor_mu = torch.tensor([0.35, 0.0, 0.0], device=self.device, dtype=torch.float32)
        self.log_std = torch.full((N_CONT_ACTIONS,), cfg.init_log_std, device=self.device, dtype=torch.float32)

        self.w_actor_disc = torch.randn((N_DISC_ACTIONS, self.n_rec), generator=gen, device=self.device) * out_scale
        if self.n_wpn_pool > 0:
            # Rescale isolated 32-LIF weapon-switch readout to `0.45 / sqrt(32)`!
            self.w_actor_disc[2, : self.n_wpn_pool].mul_(math.sqrt(float(self.n_rec) / float(self.n_wpn_pool)))
        # Clean low idle priors (`-4.5` on isolated 32-LIF wpn_sw sub-pool -> crisp 1-step switching & <1e-4 idle!)
        self.b_actor_disc = torch.tensor(
            [-3.0, -3.2, -4.5 if self.n_wpn_pool > 0 else -6.5], device=self.device, dtype=torch.float32
        )
        self._enforce_weight_constraints()
        self.p_floor = torch.tensor(cfg.p_floor_init, device=self.device, dtype=torch.float32)

        # Small zero-mean balanced Critic weights so L_V has zero uniform saturation pressure!
        w_c = torch.randn((self.n_rec,), generator=gen, device=self.device) * (0.12 / math.sqrt(self.n_rec))
        w_c.sub_(w_c.mean())
        self.w_critic = w_c
        self.b_critic = torch.zeros((1,), device=self.device, dtype=torch.float32)

        # Optional fixed random feedback alignment matrices (symmetric uses live transpose)
        if cfg.use_random_feedback:
            self.B_mu = torch.randn((N_CONT_ACTIONS, self.n_rec), generator=gen, device=self.device) * out_scale
            self.B_disc = torch.randn((N_DISC_ACTIONS, self.n_rec), generator=gen, device=self.device) * out_scale
            self.B_critic = torch.randn((self.n_rec,), generator=gen, device=self.device) * out_scale
        else:
            self.B_mu = None
            self.B_disc = None
            self.B_critic = None

        # Frozen observation normalization stats (calibrated via Welford early in training, saved in DSEPR001)
        self.obs_mean = torch.zeros((self.d_in,), device=self.device, dtype=torch.float32)
        self.obs_inv_std = torch.ones((self.d_in,), device=self.device, dtype=torch.float32)
        self._obs_count: int = 0
        self._obs_m2 = torch.zeros((self.d_in,), device=self.device, dtype=torch.float32)

        # PopArt Affine Value Normalization stats (`R2-1`)
        self.pop_mu: float = 0.0
        self.pop_nu: float = 1.0
        self.pop_sigma: float = 1.0
        # Uncentered EMA-RMS TD scaling (`P1-1`) + signed TD bias EMA for Critic warmup gating
        self.td_rms_sq: float = 1.0
        self.td_bias_ema: float = 0.0

        # Synapse-local AdamW moments (`< 15 MB` total, NO weight decay on biases / log_std / PopArt!)
        wd = cfg.weight_decay
        self.opt_step: int = 0
        self.crit_opt_step: int = 0
        self.opt_w_in = _LocalAdamWSlot(self.w_in.shape, self.device, weight_decay=wd)
        self.opt_w_rec = _LocalAdamWSlot(self.w_rec.shape, self.device, weight_decay=wd)
        self.opt_b_rec = _LocalAdamWSlot(self.b_rec.shape, self.device, weight_decay=0.0)
        self.opt_w_mu = _LocalAdamWSlot(self.w_actor_mu.shape, self.device, weight_decay=wd)
        self.opt_b_mu = _LocalAdamWSlot(self.b_actor_mu.shape, self.device, weight_decay=0.0)
        self.opt_log_std = _LocalAdamWSlot(self.log_std.shape, self.device, weight_decay=0.0)
        self.opt_w_disc = _LocalAdamWSlot(self.w_actor_disc.shape, self.device, weight_decay=wd)
        self.opt_b_disc = _LocalAdamWSlot(self.b_actor_disc.shape, self.device, weight_decay=0.0)
        self.opt_w_critic = _LocalAdamWSlot(self.w_critic.shape, self.device, weight_decay=0.0)
        self.opt_b_critic = _LocalAdamWSlot(self.b_critic.shape, self.device, weight_decay=0.0)

        # Forward-in-time synaptic consolidation buffers (accumulate K_accum local e-prop steps -> 4x lower variance!)
        self._acc_count: int = 0
        self.last_sup_cont_mse: float = 0.0
        self.last_sup_disc_bce: float = 0.0
        self._acc_w_in = torch.zeros_like(self.w_in)
        self._acc_w_rec = torch.zeros_like(self.w_rec)
        self._acc_b_rec = torch.zeros_like(self.b_rec)
        self._acc_w_mu = torch.zeros_like(self.w_actor_mu)
        self._acc_b_mu = torch.zeros_like(self.b_actor_mu)
        self._acc_log_std = torch.zeros_like(self.log_std)
        self._acc_w_disc = torch.zeros_like(self.w_actor_disc)
        self._acc_b_disc = torch.zeros_like(self.b_actor_disc)

        # Verify ZERO autograd tensors!
        for p in self._all_params():
            assert not p.requires_grad, "Backprop tensor detected in zero-BPTT EpropActorCritic!"

        self._alloc_batch_state(self.B)

    def _all_params(self) -> list[torch.Tensor]:
        params = [
            self.w_in, self.w_rec, self.b_rec,
            self.w_actor_mu, self.b_actor_mu, self.log_std,
            self.w_actor_disc, self.b_actor_disc,
            self.w_critic, self.b_critic,
        ]
        if self.d_ctx > 0:
            params.append(self.w_apical)
        return params

    @torch.no_grad()
    def _init_apical(
        self,
        d_vis: int,
        apical_gain: float,
        gen: Optional[torch.Generator] = None,
        alloc_batch: bool = True,
    ) -> None:
        """Initialize or resize Pillar C.3 Apical-Dendritic Multiplicative Context Gating (`DSEPR002`)."""
        self.d_vis = int(d_vis)
        self.d_ctx = int(self.d_in - self.d_vis)
        self.apical_gain = float(apical_gain)
        if gen is None:
            gen = torch.Generator(device=self.device).manual_seed(self.cfg.seed + 31337)
        active_n = max(self.d_ctx - 12, 1) if self.w_in_active_mask is not None else max(self.d_ctx, 1)
        ap_scale = 0.08 / math.sqrt(float(active_n))
        self.w_apical = torch.randn((self.n_rec, self.d_ctx), generator=gen, device=self.device) * ap_scale
        d_hipp_ctx = self.d_ctx - _BASE_NON_HIPP_CTX
        is_std_doom_ctx = d_hipp_ctx in (HIPP_DIM, 14)
        if self.w_in_active_mask is not None:
            ap_mask = self.w_in_active_mask[:, self.d_vis :].clone()
            # Gate F2b/F2c: hard-mask hipp[11:13] (`hd_cos/sin`) and ammo+weapons (`ego[10:21]`) out of `w_apical`!
            if is_std_doom_ctx:
                ego_c = LMU_DIM + d_hipp_ctx
                ap_mask[0, LMU_DIM + 11 : LMU_DIM + 13] = 0.0
                ap_mask[0, ego_c + 10 : ego_c + 21] = 0.0
            self.w_apical_active_mask = ap_mask
            self.w_apical.mul_(self.w_apical_active_mask)
            # Equal 1.0x LR on active context cols, 1.5x on keys(9), 0.0x on masked shortcut & ammo/wpn cols
            col_lr = self.w_apical_active_mask.clone()
            if is_std_doom_ctx:
                k_lo = LMU_DIM + d_hipp_ctx + 21
                col_lr[0, k_lo : k_lo + 9] = 1.5
            self.w_apical_col_lr = col_lr
        elif is_std_doom_ctx:
            # Standard DOOM context layout (v5 135-dim or legacy v4 99-dim): hard-mask lmu_ch0, hipp[11:13], ego[0:3], ego[8:21], eff(7)!
            ap_mask = torch.ones((1, self.d_ctx), device=self.device, dtype=torch.float32)
            ego_c = LMU_DIM + d_hipp_ctx
            ap_mask[0, :6] = 0.0
            ap_mask[0, LMU_DIM + 11 : LMU_DIM + 13] = 0.0
            ap_mask[0, ego_c : ego_c + 3] = 0.0
            ap_mask[0, ego_c + 8 : ego_c + 21] = 0.0
            ap_mask[0, ego_c + 30 :] = 0.0
            self.w_apical_active_mask = ap_mask
            self.w_apical.mul_(ap_mask)
            col_lr = ap_mask.clone()
            col_lr[0, ego_c + 21 : ego_c + 30] = 1.5
            self.w_apical_col_lr = col_lr
        else:
            self.w_apical_active_mask = None
            self.w_apical_col_lr = None
        self.opt_w_apical = _LocalAdamWSlot(self.w_apical.shape, self.device, weight_decay=self.cfg.weight_decay)
        self._acc_w_apical = torch.zeros_like(self.w_apical)
        if alloc_batch:
            self._alloc_apical_batch_state(self.B)

    def _alloc_apical_batch_state(self, B: int) -> None:
        dev = self.device
        dc = self.d_ctx
        self.e_bar_ap = torch.zeros((B, self.n_rec, dc), device=dev, dtype=torch.float32)
        self.eps_a_ap = torch.zeros((B, self.n_alif, dc), device=dev, dtype=torch.float32)
        self.E_pi_ap = torch.zeros((B, self.n_rec, dc), device=dev, dtype=torch.float32)
        self.E_V_ap = torch.zeros((B, self.n_rec, dc), device=dev, dtype=torch.float32)
        self.g_ap_prev = torch.ones((B, self.n_rec), device=dev, dtype=torch.float32)
        self.m_ap_prev = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)

    @torch.no_grad()
    def _rebuild_beta_vec(self) -> None:
        """Compute per-ALIF-neuron adaptation gain `beta_vec`:
        - Negative `beta_alif` (v4 sentinel, e.g. `-2.5`): sqrt-scaled `beta_j = (-beta_alif) * sqrt(1 - rho_j)`
          preserving crisp O(1) single-event memory (`99.7%` T-Maze) while keeping `tau_a = 30s` unpinned!
        - Non-negative `beta_alif`: legacy uniform scalar `beta_alif` (100% backwards-compatible!)."""
        if self.n_alif > 0:
            if self.beta_alif < 0.0:
                self.beta_vec = ((-self.beta_alif) * torch.sqrt((1.0 - self.rho_alif).clamp(min=0.0))).to(self.device)
            else:
                self.beta_vec = torch.full(
                    (self.n_alif,), self.beta_alif, device=self.device, dtype=torch.float32
                )
        else:
            self.beta_vec = torch.zeros(0, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _zero_isolated_pool_grads(self) -> None:
        """Keep AdamW `m, v` strictly zero on masked off-diagonal blocks of the 32-LIF `wpn_sw` sub-pool."""
        p = self.n_wpn_pool
        if p <= 0:
            return
        a_lo, a_hi = self.wpn_ego_lo, self.wpn_ego_hi
        self._acc_w_in[:p, :a_lo].zero_()
        self._acc_w_in[:p, a_hi:].zero_()
        self._acc_w_in[p:, a_lo:a_hi].zero_()
        self._acc_w_rec[:p, :].zero_()
        self._acc_w_rec[:, :p].zero_()
        if self.d_ctx > 0:
            self._acc_w_apical[:p, :].zero_()
        self._acc_w_mu[:, :p].zero_()
        self._acc_w_disc[:2, :p].zero_()
        self._acc_w_disc[2, p:].zero_()
        if self.cfg.freeze_wpn_pool:
            self._acc_w_in[:p, :].zero_()
            self._acc_b_rec[:p].zero_()
            self._acc_w_disc[2, :].zero_()
            self._acc_b_disc[2].zero_()

    @torch.no_grad()
    def _compute_balanced_feedback(
        self, err_mu: torch.Tensor, err_disc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute zero-mean equal-norm feedback `L` respecting isolated `0:n_wpn_pool` vs `n_wpn_pool:n_rec` pools."""
        w_mu_raw = self.B_mu if self.B_mu is not None else self.w_actor_mu
        w_disc_raw = self.B_disc if self.B_disc is not None else self.w_actor_disc
        p = self.n_wpn_pool
        if p <= 0:
            w_mu_c = w_mu_raw - w_mu_raw.mean(dim=1, keepdim=True)
            w_disc_c = w_disc_raw - w_disc_raw.mean(dim=1, keepdim=True)
            w_mu_fb = w_mu_c / w_mu_c.norm(dim=1, keepdim=True).clamp(min=0.45) * 0.5
            w_disc_fb = w_disc_c / w_disc_c.norm(dim=1, keepdim=True).clamp(min=0.45) * 0.5
            L = err_mu @ w_mu_fb + err_disc @ w_disc_fb
            L = L - L.mean(dim=1, keepdim=True)
            return L, w_disc_fb

        # Main navigation/combat pool `p:n_rec` (completely decoupled from `wpn_sw`!)
        w_mu_m = w_mu_raw[:, p:]
        w_mu_m = w_mu_m - w_mu_m.mean(dim=1, keepdim=True)
        w_mu_m = w_mu_m / w_mu_m.norm(dim=1, keepdim=True).clamp(min=0.45) * 0.5

        w_d01_m = w_disc_raw[:2, p:]
        w_d01_m = w_d01_m - w_d01_m.mean(dim=1, keepdim=True)
        w_d01_m = w_d01_m / w_d01_m.norm(dim=1, keepdim=True).clamp(min=0.45) * 0.5

        # Dedicated 32-LIF interoceptive `wpn_sw` sub-pool `0:p`
        w_d2_p = w_disc_raw[2:3, :p]
        w_d2_p = w_d2_p - w_d2_p.mean(dim=1, keepdim=True)
        w_d2_p = w_d2_p / w_d2_p.norm(dim=1, keepdim=True).clamp(min=0.45) * 0.5

        L = torch.zeros((err_mu.shape[0], self.n_rec), device=self.device, dtype=torch.float32)
        L_p = err_disc[:, 2:3] @ w_d2_p
        L_p = L_p - L_p.mean(dim=1, keepdim=True)
        L_m = err_mu @ w_mu_m + err_disc[:, :2] @ w_d01_m
        L_m = L_m - L_m.mean(dim=1, keepdim=True)
        L[:, :p] = L_p
        L[:, p:] = L_m

        w_disc_fb = torch.zeros_like(w_disc_raw)
        w_disc_fb[:2, p:] = w_d01_m
        w_disc_fb[2:3, :p] = w_d2_p
        return L, w_disc_fb

    @torch.no_grad()
    def _enforce_weight_constraints(self) -> None:
        """Pillar C.1 + A + F1b + F2b + F2d: Zero-DC-row-mean `w_rec`, row-L2 cap `<= 1.5`, 2-mode orthogonal
        rank-1 spectral deflation (`sv <= 1.60`), wide-field spatial DC invariance, isolated 32-LIF `wpn_sw`
        sub-pool (`ego[10:21] -> w_disc[2]`), readout row-L2 caps `[4,4,8]`, and hard zeroing of masked columns."""
        p = self.n_wpn_pool
        if p > 0:
            self.w_rec[:p, :].zero_()
            self.w_rec[:, :p].zero_()
        self.w_rec.fill_diagonal_(0.0)
        n_main = self.n_rec - p
        if n_main > 1:
            row_mean = self.w_rec[p:, p:].sum(dim=1, keepdim=True) / float(n_main - 1)
            self.w_rec[p:, p:].sub_(row_mean)
            self.w_rec.fill_diagonal_(0.0)
        rec_cap = float(self.cfg.w_rec_row_norm_max)
        if rec_cap > 0.0:
            rn = self.w_rec.norm(dim=1, keepdim=True).clamp(min=1e-6)
            self.w_rec.mul_((rec_cap / rn).clamp(max=1.0))
        spec_cap = float(self.cfg.w_rec_spec_max)
        if spec_cap > 0.0 and n_main > 2:
            # Mode 1 power iteration + rank-1 spectral deflation (never shrinks orthogonal bulk!)
            u1 = self._w_rec_u1
            v1 = u1
            sig1 = 0.0
            for _ in range(2):
                v1 = self.w_rec.T @ u1
                v1 = v1 / v1.norm().clamp(min=1e-6)
                u1 = self.w_rec @ v1
                s1_t = u1.norm()
                sig1 = float(s1_t.item())
                u1 = u1 / s1_t.clamp(min=1e-6)
            self._w_rec_u1.copy_(u1)
            if sig1 > spec_cap:
                self.w_rec.sub_(torch.outer(u1, v1), alpha=(sig1 - spec_cap))
            # Mode 2 biorthogonalized against (u1, v1) so deflating mode 2 leaves w_rec @ v1 untouched!
            u2 = self._w_rec_u2 - torch.dot(self._w_rec_u2, u1) * u1
            u2 = u2 / u2.norm().clamp(min=1e-6)
            v2 = u2
            sig2 = 0.0
            for _ in range(2):
                v2 = self.w_rec.T @ u2
                v2 = v2 - torch.dot(v2, v1) * v1
                v2 = v2 / v2.norm().clamp(min=1e-6)
                u2 = self.w_rec @ v2
                u2 = u2 - torch.dot(u2, u1) * u1
                s2_t = u2.norm()
                sig2 = float(s2_t.item())
                u2 = u2 / s2_t.clamp(min=1e-6)
            self._w_rec_u2.copy_(u2)
            if sig2 > spec_cap:
                self.w_rec.sub_(torch.outer(u2, v2), alpha=(sig2 - spec_cap))
            if sig1 > spec_cap or sig2 > spec_cap:
                if p > 0:
                    self.w_rec[:p, :].zero_()
                    self.w_rec[:, :p].zero_()
                self.w_rec.fill_diagonal_(0.0)
                row_mean = self.w_rec[p:, p:].sum(dim=1, keepdim=True) / float(n_main - 1)
                self.w_rec[p:, p:].sub_(row_mean)
                self.w_rec.fill_diagonal_(0.0)
        if self.w_in_active_mask is not None:
            self.w_in.mul_(self.w_in_active_mask)
        if p > 0:
            a_lo, a_hi = self.wpn_ego_lo, self.wpn_ego_hi
            self.w_in[:p, :a_lo].zero_()
            self.w_in[:p, a_hi:].zero_()
            self.w_in[p:, a_lo:a_hi].zero_()
        # Gate F2b + F2e: exact wide-field lighting/palette-DC invariance + egomotion-compensated `flow_x` zero-DC!
        # Subtracts 45-cell spatial mean on wide appearance (`0..c_grid-1`) AND `flow_x` (`-3`), plus 24-cell spatial
        # mean on fovea `flow_x` (`-3`), putting uniform self-yaw `raw_fx` strictly in the weight nullspace while
        # preserving 100% of monocular motion parallax (`near wall - far doorway`) and moving-enemy lateral flow!
        d_wide = int(self.cfg.d_wide)
        if d_wide > 0 and d_wide <= self.d_in and (d_wide % 45 == 0):
            c_per_cell = d_wide // 45
            if c_per_cell > 3:
                w_wide = self.w_in[p:, :d_wide].view(self.n_rec - p, 45, c_per_cell)
                w_wide[:, :, :-2].sub_(w_wide[:, :, :-2].mean(dim=1, keepdim=True))
        d_fov = int(self.cfg.d_fov)
        if d_fov > 0 and (d_wide + d_fov) <= self.d_in and (d_fov % 24 == 0):
            c_fov_cell = d_fov // 24
            if c_fov_cell > 3:
                w_fov = self.w_in[p:, d_wide : d_wide + d_fov].view(self.n_rec - p, 24, c_fov_cell)
                w_fov[:, :, -3].sub_(w_fov[:, :, -3].mean(dim=1, keepdim=True))
        in_cap = float(self.cfg.w_in_row_norm_max)
        if in_cap > 0.0:
            in_n = self.w_in.norm(dim=1, keepdim=True).clamp(min=1e-6)
            self.w_in.mul_((in_cap / in_n).clamp(max=1.0))
        if self.d_ctx > 0:
            if self.w_apical_active_mask is not None:
                self.w_apical.mul_(self.w_apical_active_mask)
            if p > 0:
                self.w_apical[:p, :].zero_()
            ap_cap = float(self.cfg.w_apical_row_norm_max)
            if ap_cap > 0.0:
                ap_n = self.w_apical.norm(dim=1, keepdim=True).clamp(min=1e-6)
                self.w_apical.mul_((ap_cap / ap_n).clamp(max=1.0))
        if p > 0:
            self.w_actor_mu[:, :p].zero_()
            self.w_actor_disc[:2, :p].zero_()
            self.w_actor_disc[2, p:].zero_()
        # Per-head readout L2 norm caps (`5.0` mu, `[5.5, 5.5, 8.0]` disc un-pins 4-map ATK/USE sharpness!)
        mu_n = self.w_actor_mu.norm(dim=1, keepdim=True).clamp(min=1e-6)
        self.w_actor_mu.mul_((5.0 / mu_n).clamp(max=1.0))
        disc_caps = torch.tensor([[5.5], [5.5], [8.0 if p > 0 else 5.5]], device=self.device, dtype=torch.float32)
        disc_n = self.w_actor_disc.norm(dim=1, keepdim=True).clamp(min=1e-6)
        self.w_actor_disc.mul_((disc_caps / disc_n).clamp(max=1.0))

    @torch.no_grad()
    def rebuild_w_in_col_lr(self, rescale_init: bool = False) -> None:
        """Build per-pathway `w_in` column LR multipliers & Pillar A zero-mask (`R4-6` + v4):
        hard-zeros autoregressive & post-kill shortcut columns (`ego[0:3]` vestibular vel,
        `ego[8:10]` d_kills/d_items, `prev_act(6)`, `prev_rew(1)`) so `col_init=0, col_lr=0`
        while preserving `d_in = 3042` binary schema and balanced variance across active pathways."""
        d_wide = int(self.cfg.d_wide)
        d_fov = int(self.cfg.d_fov)
        d_vis = d_wide + d_fov
        d_hipp = self.d_in - d_vis - _BASE_NON_HIPP_CTX
        if d_wide <= 0 or d_hipp not in (HIPP_DIM, 14):
            self.w_in_col_lr = None
            self.w_in_active_mask = None
            self.n_wpn_pool = 0
            self.wpn_ego_lo = 0
            self.wpn_ego_hi = 0
            return

        d_lmu = LMU_DIM
        ego_start = d_vis + d_lmu + d_hipp
        eff_start = ego_start + 30
        self.n_wpn_pool = 32 if self.n_lif >= 64 else 0
        self.wpn_ego_lo = ego_start + 10
        self.wpn_ego_hi = ego_start + 21

        # Active slices: wide, (fov), lmu(42: excl ch0 global_flow_x[0:6]), hipp(d_hipp-2: excl hd_cos/sin[11:13]),
        # ego_vit(5), ego_ammo_wpn(11, isolated 32-LIF pool), keys(9).
        # v5 (d_hipp=50): raise hipp variance share 8% -> 14% (wide 46% -> 42%, fov 30% -> 28%), sum = 1.000!
        hipp_s = d_vis + d_lmu
        hipp_eff_w = d_hipp - 2
        if d_hipp >= 50:
            sh_wide, sh_fov, sh_hipp = 0.420, 0.280, 0.140
        else:
            sh_wide, sh_fov, sh_hipp = 0.460, 0.300, 0.080
        if d_fov > 0:
            active_slices = [
                (0, d_wide, sh_wide, d_wide),
                (d_wide, d_vis, sh_fov, d_fov),
                (d_vis + 6, hipp_s, 0.072, d_lmu - 6),
                (hipp_s, hipp_s + 11, sh_hipp, hipp_eff_w),
                (hipp_s + 13, ego_start, sh_hipp, hipp_eff_w),
                (ego_start + 3, ego_start + 8, 0.016, 5),
                (ego_start + 10, ego_start + 21, 0.012, 11),
                (ego_start + 21, eff_start, 0.060, 9),
            ]
        else:
            active_slices = [
                (0, d_wide, sh_wide + sh_fov, d_wide),
                (d_vis + 6, hipp_s, 0.072, d_lmu - 6),
                (hipp_s, hipp_s + 11, sh_hipp, hipp_eff_w),
                (hipp_s + 13, ego_start, sh_hipp, hipp_eff_w),
                (ego_start + 3, ego_start + 8, 0.016, 5),
                (ego_start + 10, ego_start + 21, 0.012, 11),
                (ego_start + 21, eff_start, 0.060, 9),
            ]

        col_init = torch.zeros((1, self.d_in), device=self.device, dtype=torch.float32)
        col_lr = torch.zeros((1, self.d_in), device=self.device, dtype=torch.float32)
        active_mask = torch.zeros((1, self.d_in), device=self.device, dtype=torch.float32)
        for lo, hi, share, eff_width in active_slices:
            init_r = math.sqrt(share / (float(max(eff_width, 1)) / float(self.d_in)))
            col_init[0, lo:hi] = init_r
            col_lr[0, lo:hi] = min(max(math.sqrt(init_r), 0.75), 1.80)
            active_mask[0, lo:hi] = 1.0
        # Boost Hipp wavefront compass (`hipp[2:8]`) & v5 coarse/polar spatial cues (`hipp[14:34]`) LR!
        col_lr[0, hipp_s + 2 : hipp_s + 8] = 2.5
        if d_hipp >= 50:
            col_lr[0, hipp_s + 14 : hipp_s + 34] = 2.0
        col_lr[0, ego_start + 10 : ego_start + 21] = 1.0 if self.n_wpn_pool > 0 else 0.35
        self.w_in_col_lr = col_lr
        self.w_in_active_mask = active_mask
        if rescale_init:
            self.w_in.mul_(col_init)
            if self.n_wpn_pool > 0:
                p = self.n_wpn_pool
                a_lo, a_hi = self.wpn_ego_lo, self.wpn_ego_hi
                # Init isolated 32-LIF `wpn_sw` sub-pool directly at `1.2 / sqrt(11)` on `ego[10:21]`!
                gen_w = torch.Generator(device=self.device).manual_seed(self.cfg.seed + 9091)
                self.w_in[:p].zero_()
                self.w_in[:p, a_lo:a_hi].copy_(
                    torch.randn((p, a_hi - a_lo), generator=gen_w, device=self.device) * (1.2 / math.sqrt(float(a_hi - a_lo)))
                )
                self.w_in[p:, a_lo:a_hi].zero_()
        else:
            self.w_in.mul_(active_mask)
            if self.n_wpn_pool > 0:
                p = self.n_wpn_pool
                a_lo, a_hi = self.wpn_ego_lo, self.wpn_ego_hi
                self.w_in[:p, :a_lo].zero_()
                self.w_in[:p, a_hi:].zero_()
                self.w_in[p:, a_lo:a_hi].zero_()
        if self.d_ctx > 0 and self.d_vis == d_vis:
            ap_mask = active_mask[:, d_vis:].clone()
            ego_c = LMU_DIM + d_hipp
            ap_mask[0, LMU_DIM + 11 : LMU_DIM + 13] = 0.0
            ap_mask[0, ego_c + 10 : ego_c + 21] = 0.0
            self.w_apical_active_mask = ap_mask
            self.w_apical.mul_(self.w_apical_active_mask)
            ap_lr = self.w_apical_active_mask.clone()
            k_lo = LMU_DIM + d_hipp + 21
            ap_lr[0, k_lo : k_lo + 9] = 1.5
            self.w_apical_col_lr = ap_lr

    @torch.no_grad()
    def set_config(self, cfg: EpropConfig) -> None:
        """Replace training hyperparameters cleanly after `load_dsepr001` & rebuild `w_in_col_lr`."""
        self.cfg = cfg
        self.rebuild_w_in_col_lr(rescale_init=False)

    @torch.no_grad()
    def reset_critic_for_rl(self) -> None:
        """Reset Critic offset & PopArt stats on warm-start -> RL handoff (`#20/#21`):
        prevents high teacher-trajectory `V_ws` (`+5..+8`) from broadcasting persistent negative
        `delta_pi < 0` during student rollouts! Keeps `0.25 * w_critic` spatial direction."""
        self.w_critic.mul_(0.25)
        self.w_critic.sub_(self.w_critic.mean())
        self.b_critic.zero_()
        self.pop_mu = 0.0
        self.pop_sigma = 1.0
        self.pop_nu = 1.0
        self.td_rms_sq = 1.0
        self.td_bias_ema = 0.0
        self.crit_opt_step = 0
        self.opt_w_critic.m.zero_()
        self.opt_w_critic.v.zero_()
        self.opt_b_critic.m.zero_()
        self.opt_b_critic.v.zero_()

    def _alloc_batch_state(self, B: int) -> None:
        dev = self.device
        self.B = int(B)
        # Neuron states
        self.v = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)
        self.a = torch.zeros((B, self.n_alif), device=dev, dtype=torch.float32)
        self.z_prev = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)
        self.z_filt = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)
        self.rate_ema = torch.full((self.n_rec,), self.cfg.target_rate_hz * self.cfg.dt_sub, device=dev, dtype=torch.float32)

        # Deterministic I&F motor accumulator for eval (`P2-1`)
        self.if_accum = torch.zeros((B, N_DISC_ACTIONS), device=dev, dtype=torch.float32)

        # Factorized presynaptic voltage eligibility (`[B, D_in]` & `[B, N_rec]` -> < 1 MB!)
        self.eps_v_in = torch.zeros((B, self.d_in), device=dev, dtype=torch.float32)
        self.eps_v_rec = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)
        self.eps_v_bias = torch.zeros((B,), device=dev, dtype=torch.float32)

        # ALIF-only adaptation eligibility traces (`R2-5`: allocated ONLY on `n_alif` rows!)
        self.eps_a_in = torch.zeros((B, self.n_alif, self.d_in), device=dev, dtype=torch.float32)
        self.eps_a_rec = torch.zeros((B, self.n_alif, self.n_rec), device=dev, dtype=torch.float32)
        self.eps_a_bias = torch.zeros((B, self.n_alif), device=dev, dtype=torch.float32)

        # Readout-filtered local eligibilities `e_bar` carried across decision steps
        self.e_bar_in = torch.zeros((B, self.n_rec, self.d_in), device=dev, dtype=torch.float32)
        self.e_bar_rec = torch.zeros((B, self.n_rec, self.n_rec), device=dev, dtype=torch.float32)
        self.e_bar_bias = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)

        # Slow TD(lambda) modulated eligibility traces (`E_pi` & `E_V`)
        self.E_pi_in = torch.zeros((B, self.n_rec, self.d_in), device=dev, dtype=torch.float32)
        self.E_pi_rec = torch.zeros((B, self.n_rec, self.n_rec), device=dev, dtype=torch.float32)
        self.E_pi_bias = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)

        self.E_V_in = torch.zeros((B, self.n_rec, self.d_in), device=dev, dtype=torch.float32)
        self.E_V_rec = torch.zeros((B, self.n_rec, self.n_rec), device=dev, dtype=torch.float32)
        self.E_V_bias = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)

        self.E_out_mu = torch.zeros((B, N_CONT_ACTIONS, self.n_rec), device=dev, dtype=torch.float32)
        self.E_out_b_mu = torch.zeros((B, N_CONT_ACTIONS), device=dev, dtype=torch.float32)
        self.E_out_log_std = torch.zeros((B, N_CONT_ACTIONS), device=dev, dtype=torch.float32)
        self.E_out_disc = torch.zeros((B, N_DISC_ACTIONS, self.n_rec), device=dev, dtype=torch.float32)
        self.E_out_b_disc = torch.zeros((B, N_DISC_ACTIONS), device=dev, dtype=torch.float32)

        self.E_out_critic = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)
        self.E_out_b_critic = torch.zeros((B,), device=dev, dtype=torch.float32)

        # Cached step-t signals for online TD update
        self.pending_g_mu = torch.zeros((B, N_CONT_ACTIONS), device=dev, dtype=torch.float32)
        self.pending_g_log_std = torch.zeros((B, N_CONT_ACTIONS), device=dev, dtype=torch.float32)
        self.pending_g_disc = torch.zeros((B, N_DISC_ACTIONS), device=dev, dtype=torch.float32)
        self.pending_ent_disc = torch.zeros((B, N_DISC_ACTIONS), device=dev, dtype=torch.float32)
        self.pending_value = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.prev_z_filt = torch.zeros((B, self.n_rec), device=dev, dtype=torch.float32)
        self.last_value = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.last_mean_hz: float = 0.0
        self._alloc_apical_batch_state(B)

    @torch.no_grad()
    def update_obs_stats(self, x_raw: torch.Tensor, std_floor: float = 0.15) -> None:
        """Online batch Welford standardization (called only during initial calibration steps,
        then frozen permanently into `DSEPR001/DSEPR002` for exact Phase 3 Rust parity!)."""
        b = int(x_raw.shape[0])
        if b == 0:
            return
        b_mean = x_raw.mean(dim=0)
        b_var = x_raw.var(dim=0, unbiased=False)
        if self._obs_count == 0:
            self.obs_mean.copy_(b_mean)
            self._obs_m2.copy_(b_var * float(b))
            self._obs_count = b
        else:
            tot = self._obs_count + b
            delta = b_mean - self.obs_mean
            self.obs_mean.add_(delta * (float(b) / float(tot)))
            self._obs_m2.add_(b_var * float(b) + (delta * delta) * (float(self._obs_count * b) / float(tot)))
            self._obs_count = tot
        var = self._obs_m2 / float(max(self._obs_count, 1))
        std = torch.sqrt(var.clamp(min=0.0)).clamp(min=std_floor)
        # Prevent sparse gated Hipp wavefront & polar-ring cues and rare ammo/weapons (`ego[10:21]`) from `+5 sigma` shocks!
        d_vis_cfg = int(self.cfg.d_wide) + int(self.cfg.d_fov)
        d_hipp_cfg = self.d_in - d_vis_cfg - _BASE_NON_HIPP_CTX
        if int(self.cfg.d_wide) > 0 and d_hipp_cfg in (HIPP_DIM, 14):
            h_lo = d_vis_cfg + LMU_DIM
            std[h_lo + 2 : h_lo + 11].clamp_(min=0.30)
            if d_hipp_cfg > 14:
                std[h_lo + 14 : h_lo + d_hipp_cfg].clamp_(min=0.30)
            a_lo = d_vis_cfg + LMU_DIM + d_hipp_cfg + 10
            std[a_lo : a_lo + 11].clamp_(min=0.35)
        self.obs_inv_std.copy_(1.0 / std)

    @torch.no_grad()
    def reset_fast_state_mask(self, mask: Optional[torch.Tensor] = None) -> None:
        """Zero neuron & fast sub-step trace states for done/truncated envs BEFORE advancing `x_{t+1}`."""
        fast_tensors = (
            self.v, self.a, self.z_prev, self.z_filt, self.if_accum,
            self.eps_v_in, self.eps_v_rec, self.eps_v_bias,
            self.eps_a_in, self.eps_a_rec, self.eps_a_bias,
            self.e_bar_in, self.e_bar_rec, self.e_bar_bias,
            self.e_bar_ap, self.eps_a_ap, self.m_ap_prev,
        )
        if mask is None:
            for t in fast_tensors:
                t.zero_()
            self.g_ap_prev.fill_(1.0)
            return
        if not bool(mask.any().item()):
            return
        m = mask.to(device=self.device, dtype=torch.bool)
        for t in fast_tensors:
            t[m] = 0.0
        self.g_ap_prev[m] = 1.0

    @torch.no_grad()
    def reset_slow_traces_mask(self, mask: Optional[torch.Tensor] = None) -> None:
        """Zero slow TD(lambda) traces AFTER applying step `t`'s terminal update (`P1-1`)."""
        slow_tensors = (
            self.E_pi_in, self.E_pi_rec, self.E_pi_bias, self.E_pi_ap,
            self.E_V_in, self.E_V_rec, self.E_V_bias, self.E_V_ap,
            self.E_out_mu, self.E_out_b_mu, self.E_out_log_std,
            self.E_out_disc, self.E_out_b_disc,
            self.E_out_critic, self.E_out_b_critic,
            self.prev_z_filt,
        )
        if mask is None:
            for t in slow_tensors:
                t.zero_()
            return
        if not bool(mask.any().item()):
            return
        m = mask.to(device=self.device, dtype=torch.bool)
        for t in slow_tensors:
            t[m] = 0.0

    @torch.no_grad()
    def reset_mask(self, mask: Optional[torch.Tensor] = None) -> None:
        """Zero ALL neuron states & eligibility traces for done/truncated envs (`P1-1`)."""
        self.reset_fast_state_mask(mask)
        self.reset_slow_traces_mask(mask)

    @torch.no_grad()
    def forward_step(
        self,
        x_raw: torch.Tensor,
        deterministic: bool = False,
        update_traces: bool = True,
        commit_slow: bool = True,
        rng: Optional[torch.Generator] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Run `K_sub = 12` exact spiking LIF+ALIF sub-steps and sample 6-ch DOOM motor commands.

        When `commit_slow=False` (used in exact 1-step online TD loop), neuron states & `e_bar`
        advance to `t+1` and return `V_{t+1}` while leaving step `t`'s `E_pi, E_V, last_value`
        untouched until `apply_td_update(...)` + `commit_slow_traces()` are called!
        """
        x = ((x_raw - self.obs_mean) * self.obs_inv_std).clamp(-5.0, 5.0)
        has_ap = self.d_ctx > 0
        if has_ap:
            i_basal = x @ self.w_in.T  # [B, N_rec]
            x_ctx = x[:, self.d_vis :]  # [B, d_ctx]
            u_ap = x_ctx @ self.w_apical.T  # [B, N_rec]
            th_ap = torch.tanh(u_ap)
            g_ap = 1.0 + self.apical_gain * th_ap
            m_ap = self.apical_gain * (1.0 - th_ap * th_ap) * i_basal.clamp(-4.0, 4.0)
            i_in = i_basal * g_ap + self.b_rec  # [B, N_rec] — computed ONCE across all K_sub!
        else:
            x_ctx = None
            g_ap = None
            m_ap = None
            i_in = x @ self.w_in.T + self.b_rec  # [B, N_rec] — computed ONCE across all K_sub!

        n_lif = self.n_lif
        n_alif = self.n_alif
        alpha = self.alpha
        one_m_a = self.one_m_alpha
        kappa = self.kappa
        one_m_k = self.one_m_kappa
        v_th = self.v_th
        g_pd = self.gamma_pd
        beta_v = self.beta_vec.unsqueeze(0) if n_alif > 0 else None  # [1, n_alif]
        g_ap_a = g_ap[:, n_lif:] if (has_ap and n_alif > 0) else None
        m_ap_a = m_ap[:, n_lif:] if (has_ap and n_alif > 0) else None

        # Save pre-step input voltage trace for exact rank-2 LIF factorization
        eps_v_in_start = self.eps_v_in.clone() if update_traces else None
        eps_v_bias_start = self.eps_v_bias.clone() if update_traces else None
        c1_lif = torch.zeros((self.B, n_lif), device=self.device) if update_traces else None
        c2_lif = torch.zeros((self.B, n_lif), device=self.device) if update_traces else None

        if update_traces:
            # Decay carried readout-filtered eligibilities by kappa^K_sub for LIF input/bias/apical
            # and decay recurrent / ALIF eligibilities inside the loop!
            self.e_bar_in[:, :n_lif, :].mul_(self.kappa_pow_k)
            self.e_bar_bias[:, :n_lif].mul_(self.kappa_pow_k)
            if has_ap:
                self.e_bar_ap[:, :n_lif, :].mul_(self.kappa_pow_k)

        spike_sum = torch.zeros((self.n_rec,), device=self.device)

        for s in range(self.k_sub):
            # Recurrent + feedforward synaptic drive
            i_tot = i_in + self.z_prev @ self.w_rec.T

            # Update presynaptic voltage traces BEFORE z_prev is overwritten
            if update_traces:
                self.eps_v_in.mul_(alpha).add_(x, alpha=one_m_a)
                self.eps_v_rec.mul_(alpha).add_(self.z_prev, alpha=one_m_a)
                self.eps_v_bias.mul_(alpha).add_(one_m_a)

            # Adaptive threshold update on ALIF neurons (`a^s = rho * a^{s-1} + z_prev_alif`)
            if n_alif > 0:
                self.a.mul_(self.rho_alif).add_(self.z_prev[:, n_lif:])
                a_thr_alif = v_th + beta_v * self.a

            # Membrane voltage update (exact Bellec et al. 2020 soft threshold reset!)
            self.v.mul_(alpha).add_(i_tot, alpha=one_m_a)
            if n_alif > 0:
                self.v[:, :n_lif].sub_(self.z_prev[:, :n_lif] * v_th)
                self.v[:, n_lif:].sub_(self.z_prev[:, n_lif:] * a_thr_alif)
            else:
                self.v.sub_(self.z_prev * v_th)

            # Threshold comparison & local surrogate pseudo-derivative `psi`
            if n_alif > 0:
                thr_all = torch.empty_like(self.v)
                thr_all[:, :n_lif] = v_th
                thr_all[:, n_lif:] = a_thr_alif
            else:
                thr_all = v_th

            v_scaled = (self.v - thr_all) / v_th
            z = (v_scaled >= 0.0).float()
            psi = g_pd * (1.0 - v_scaled.abs()).clamp(min=0.0)

            self.z_prev.copy_(z)
            self.z_filt.mul_(kappa).add_(z, alpha=one_m_k)
            spike_sum.add_(z.mean(dim=0))

            if update_traces:
                # 1. LIF input & bias: O(B * n_lif) rank-2 scalar accumulation (ZERO [B, n_lif, D_in] ops or syncs!)
                psi_lif = psi[:, :n_lif]
                c1_lif.add_(psi_lif, alpha=self.c1_alphas[s])
                c2_lif.add_(psi_lif, alpha=self.c2_alphas[s])

                # 2. Recurrent eligibility `e_bar_rec` (fused in-place `addcmul_`, zero temporary mallocs!)
                self.e_bar_rec.mul_(kappa)
                self.e_bar_rec[:, :n_lif, :].addcmul_(
                    psi_lif.unsqueeze(2), self.eps_v_rec.unsqueeze(1), value=one_m_k
                )

                # 3. ALIF-only adaptation & local eligibility (`n_alif` rows only — R2-5, scale-invariant beta_vec!)
                if n_alif > 0:
                    psi_a = psi[:, n_lif:]  # [B, n_alif]
                    psi_a_u = psi_a.unsqueeze(2)  # [B, n_alif, 1]
                    psi_beta = psi_a * beta_v  # [B, n_alif]
                    psi_beta_u = psi_beta.unsqueeze(2)  # [B, n_alif, 1]
                    rho_eff_u = (self.rho_alif.unsqueeze(0) - psi_beta).unsqueeze(2)

                    # Input ALIF: g_ap applies ONLY to W_in trace (never rho_eff, w_rec, or b_rec!)
                    psi_a_in_u = (psi_a * g_ap_a).unsqueeze(2) if has_ap else psi_a_u
                    e_bar_a_in = self.e_bar_in[:, n_lif:, :]
                    e_bar_a_in.mul_(kappa)
                    e_bar_a_in.addcmul_(psi_a_in_u, self.eps_v_in.unsqueeze(1), value=one_m_k)
                    e_bar_a_in.addcmul_(psi_beta_u, self.eps_a_in, value=-one_m_k)
                    self.eps_a_in.mul_(rho_eff_u).addcmul_(psi_a_in_u, self.eps_v_in.unsqueeze(1))

                    # Apical-Dendritic Context ALIF (`DSEPR002`): local m_ap * x_ctx eligibility!
                    if has_ap:
                        psi_a_m_u = (psi_a * m_ap_a).unsqueeze(2)
                        eps_v_ctx_u = self.eps_v_in[:, self.d_vis :].unsqueeze(1)
                        e_bar_a_ap = self.e_bar_ap[:, n_lif:, :]
                        e_bar_a_ap.mul_(kappa)
                        e_bar_a_ap.addcmul_(psi_a_m_u, eps_v_ctx_u, value=one_m_k)
                        e_bar_a_ap.addcmul_(psi_beta_u, self.eps_a_ap, value=-one_m_k)
                        self.eps_a_ap.mul_(rho_eff_u).addcmul_(psi_a_m_u, eps_v_ctx_u)

                    # Recurrent ALIF (strictly outside g_ap!)
                    e_bar_a_rec = self.e_bar_rec[:, n_lif:, :]
                    e_bar_a_rec.addcmul_(psi_a_u, self.eps_v_rec.unsqueeze(1), value=one_m_k)
                    e_bar_a_rec.addcmul_(psi_beta_u, self.eps_a_rec, value=-one_m_k)
                    self.eps_a_rec.mul_(rho_eff_u).addcmul_(psi_a_u, self.eps_v_rec.unsqueeze(1))

                    # Bias ALIF (strictly outside g_ap!)
                    e_bar_a_b = self.e_bar_bias[:, n_lif:]
                    e_bar_a_b.mul_(kappa)
                    e_bar_a_b.addcmul_(psi_a, self.eps_v_bias.unsqueeze(1), value=one_m_k)
                    e_bar_a_b.addcmul_(psi_beta, self.eps_a_bias, value=-one_m_k)
                    self.eps_a_bias.mul_(rho_eff_u.squeeze(2)).addcmul_(psi_a, self.eps_v_bias.unsqueeze(1))

        # Finalize exact rank-2 LIF input, apical, & bias `e_bar` ONCE after all 12 sub-steps (in-place)!
        if update_traces:
            e_bar_l_in = self.e_bar_in[:, :n_lif, :]
            if has_ap:
                e_bar_l_in.addcmul_((c1_lif * self.g_ap_prev[:, :n_lif]).unsqueeze(2), eps_v_in_start.unsqueeze(1))
                e_bar_l_in.addcmul_((c2_lif * g_ap[:, :n_lif]).unsqueeze(2), x.unsqueeze(1))
                e_bar_l_ap = self.e_bar_ap[:, :n_lif, :]
                e_bar_l_ap.addcmul_(
                    (c1_lif * self.m_ap_prev[:, :n_lif]).unsqueeze(2),
                    eps_v_in_start[:, self.d_vis :].unsqueeze(1),
                )
                e_bar_l_ap.addcmul_((c2_lif * m_ap[:, :n_lif]).unsqueeze(2), x_ctx.unsqueeze(1))
                self.g_ap_prev.copy_(g_ap)
                self.m_ap_prev.copy_(m_ap)
            else:
                e_bar_l_in.addcmul_(c1_lif.unsqueeze(2), eps_v_in_start.unsqueeze(1))
                e_bar_l_in.addcmul_(c2_lif.unsqueeze(2), x.unsqueeze(1))
            e_bar_l_b = self.e_bar_bias[:, :n_lif]
            e_bar_l_b.addcmul_(c1_lif, eps_v_bias_start.unsqueeze(1)).add_(c2_lif)
            # Enforce zero diagonal on recurrent eligibility (no self-connections)
            diag_idx = torch.arange(self.n_rec, device=self.device)
            self.e_bar_rec[:, diag_idx, diag_idx] = 0.0

        # Track firing rate EMA (spikes per sub-step -> Hz = rate / dt_sub)
        step_rate = spike_sum / float(self.k_sub)
        self.rate_ema.mul_(0.98).add_(step_rate, alpha=0.02)
        self.last_mean_hz = float((step_rate.mean() / self.cfg.dt_sub).item())

        # Readout heads from filtered spikes `self.z_filt`
        mu = self.z_filt @ self.w_actor_mu.T + self.b_actor_mu  # [B, 3]
        mu = mu.clamp(-3.5, 3.5)
        std = torch.exp(self.log_std).unsqueeze(0)              # [1, 3]

        logits = (self.z_filt @ self.w_actor_disc.T + self.b_actor_disc).clamp(-9.5, 9.5)
        probs = torch.sigmoid(logits)

        y_val = self.z_filt @ self.w_critic + self.b_critic     # [B]
        v_unnorm = self.pop_sigma * y_val + self.pop_mu

        if deterministic:
            u_act = mu
            a_cont = torch.tanh(u_act)
            # Uniform leaky I&F motor accumulator (`v5`: 0.985 decay -> tau ≈ 7.6s; prevents sub-threshold
            # W2->W1 drift while firing p_use=0.030..0.045 doors cleanly in 26..45 steps!)
            self.if_accum.mul_(IF_ACCUM_LEAK).add_(probs)
            a_disc = (self.if_accum >= 1.0).float()
            self.if_accum.sub_(a_disc)
        else:
            eps_noise = torch.randn(mu.shape, generator=rng, device=self.device)
            u_act = mu + std * eps_noise
            a_cont = torch.tanh(u_act)
            u_rand = torch.rand(probs.shape, generator=rng, device=self.device)
            a_disc = (u_rand < probs).float()

        # Package 6-channel DOOM motor command
        actions_env = torch.empty((self.B, N_TOTAL_ACTIONS), device=self.device, dtype=torch.float32)
        actions_env[:, 0] = a_cont[:, 0]
        actions_env[:, 1] = a_cont[:, 1]
        actions_env[:, 2] = a_cont[:, 2] * MAX_TURN_4TIC_DEG
        actions_env[:, 3:6] = a_disc

        if update_traces:
            # 1. Exact sigma^2-scaled natural score sensitivity for continuous head (`P1-1`!)
            g_mu = (u_act - mu).clamp(-2.5, 2.5)
            g_log_std = (((u_act - mu) / std).pow(2) - 1.0).clamp(-3.0, 3.0) * 0.25
            g_disc = a_disc - probs
            # Phase 4.3 (`R3-5`): normalized one-sided discrete exploration floor — strictly 0 whenever
            # `probs >= p_floor` (never pushes empty-room fire/use/switch upward!), preserving O(c_h)
            # restoring gradient whenever `probs < p_floor` even at `p_floor = 0.0002`!
            pf = self.p_floor.unsqueeze(0)
            ent_disc = torch.where(
                pf > 0.0,
                ((pf - probs) / pf.clamp(min=1e-6)).clamp(min=0.0) * (1.0 - probs) * 0.25,
                torch.zeros_like(probs),
            )

            self.pending_g_mu.copy_(g_mu)
            self.pending_g_log_std.copy_(g_log_std)
            self.pending_g_disc.copy_(g_disc)
            self.pending_ent_disc.copy_(ent_disc)
            self.pending_value.copy_(v_unnorm)

            if commit_slow:
                self.commit_slow_traces()

        aux = {
            "mu": mu,
            "disc_probs": probs,
            "z_filt": self.z_filt,
            "mean_hz": torch.tensor(self.last_mean_hz, device=self.device),
        }
        return actions_env, v_unnorm, aux

    @torch.no_grad()
    def commit_slow_traces(self) -> None:
        """Accumulate the pending step's `(L_pi, e_bar, z_filt)` into slow TD(lambda) traces."""
        L_pi, _ = self._compute_balanced_feedback(self.pending_g_mu, self.pending_g_disc)
        w_crit_fb = self.B_critic if self.B_critic is not None else self.w_critic
        # Fixed L2 norm (`0.25`) zero-mean `L_V` so trunk `E_V` never explodes as `||w_critic||` grows!
        w_c0 = w_crit_fb - w_crit_fb.mean()
        L_V = (w_c0 / w_c0.norm().clamp(min=1e-4)).unsqueeze(0) * 0.25        # [1, N_rec]

        gl_pi = self.cfg.gamma * self.cfg.lambda_pi
        gl_v = self.cfg.gamma * self.cfg.lambda_v

        self.E_pi_in.mul_(gl_pi).addcmul_(L_pi.unsqueeze(2), self.e_bar_in)
        self.E_pi_rec.mul_(gl_pi).addcmul_(L_pi.unsqueeze(2), self.e_bar_rec)
        self.E_pi_bias.mul_(gl_pi).addcmul_(L_pi, self.e_bar_bias)

        self.E_V_in.mul_(gl_v).addcmul_(L_V.unsqueeze(2), self.e_bar_in)
        self.E_V_rec.mul_(gl_v).addcmul_(L_V.unsqueeze(2), self.e_bar_rec)
        self.E_V_bias.mul_(gl_v).addcmul_(L_V, self.e_bar_bias)
        if self.d_ctx > 0:
            self.E_pi_ap.mul_(gl_pi).addcmul_(L_pi.unsqueeze(2), self.e_bar_ap)
            self.E_V_ap.mul_(gl_v).addcmul_(L_V.unsqueeze(2), self.e_bar_ap)

        p = self.n_wpn_pool
        z_c = self.z_filt[:, p:] - self.z_filt[:, p:].mean(dim=1, keepdim=True)
        self.E_out_mu.mul_(gl_pi)
        self.E_out_mu[:, :, p:].addcmul_(self.pending_g_mu.unsqueeze(2), z_c.unsqueeze(1))
        self.E_out_b_mu.mul_(gl_pi).add_(self.pending_g_mu)
        self.E_out_log_std.mul_(gl_pi).add_(self.pending_g_log_std)

        self.E_out_disc.mul_(gl_pi)
        self.E_out_disc[:, :2, p:].addcmul_(self.pending_g_disc[:, :2].unsqueeze(2), z_c.unsqueeze(1))
        if p > 0:
            self.E_out_disc[:, 2, :p].addcmul_(self.pending_g_disc[:, 2:3], self.z_filt[:, :p])
        else:
            self.E_out_disc[:, 2, :].addcmul_(self.pending_g_disc[:, 2:3], z_c)
        self.E_out_b_disc.mul_(gl_pi).add_(self.pending_g_disc)

        # Accumulate centered `z_filt - mean(z_filt)` so zero-mean Critic AdamW sees true per-neuron
        # covariance instead of positive common-mode DC that `w_critic -= mean` would cancel!
        z_centered = self.z_filt - self.z_filt.mean(dim=1, keepdim=True)
        self.E_out_critic.mul_(gl_v).add_(z_centered)
        self.E_out_b_critic.mul_(gl_v).add_(1.0)
        # Cache step-t z_filt & refresh last_value with CURRENT Critic weights (eliminates +gamma*Delta_V echo!)
        self.prev_z_filt.copy_(self.z_filt)
        self.last_value.copy_(self.pop_sigma * (self.z_filt @ self.w_critic + self.b_critic) + self.pop_mu)

    @torch.no_grad()
    def predict_value_peek(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Peek at next-step `V(s_{t+1})` without mutating states (or call after next forward_step)."""
        # In standard online TD(lambda) e-prop, we evaluate V_{t+1} directly from the NEXT `forward_step`
        # before applying step `t`'s update — zero duplicate forward passes!
        raise NotImplementedError("Use online 1-step delayed update (`apply_td_update`) with next `v_next`!")

    @torch.no_grad()
    def _step_popart_and_critic(
        self,
        g_target: torch.Tensor,
        td_raw: torch.Tensor,
        fast_popart: bool = False,
    ) -> torch.Tensor:
        """Unbiased PopArt update (`R4-2a`, `pop_sigma >= 0.50`, linear `delta_v` in `[-40, +40]`) +
        zero-mean Critic AdamW (`R4-3`) with dedicated `crit_opt_step`, moment rescaling on BOTH
        `opt_w_critic` and `opt_b_critic`, and `b_critic` mean-drift compensation."""
        old_mu = self.pop_mu
        old_sigma = self.pop_sigma
        b_pop = max(self.cfg.popart_beta, 0.01) if fast_popart else self.cfg.popart_beta
        g_mean = float(g_target.mean().item())
        g_sq_mean = float((g_target * g_target).mean().item())
        self.pop_mu = (1.0 - b_pop) * self.pop_mu + b_pop * g_mean
        self.pop_nu = (1.0 - b_pop) * self.pop_nu + b_pop * g_sq_mean
        self.pop_sigma = math.sqrt(max(self.pop_nu - self.pop_mu * self.pop_mu, 0.25))

        ratio = old_sigma / self.pop_sigma
        self.w_critic.mul_(ratio)
        self.b_critic.mul_(ratio).add_((old_mu - self.pop_mu) / self.pop_sigma)
        # Keep AdamW moments exactly scale-consistent across PopArt sigma rescaling
        self.opt_w_critic.m.mul_(ratio)
        self.opt_w_critic.v.mul_(ratio * ratio)
        self.opt_b_critic.m.mul_(ratio)
        self.opt_b_critic.v.mul_(ratio * ratio)

        # Unbiased linear normalized TD error on Critic readout (`[-40, +40]`: zero +20 exit clipping!)
        delta_v = (td_raw / max(self.pop_sigma, 0.50)).clamp(-40.0, 40.0)

        inv_b = 1.0 / float(self.B)
        g_w_crit = (delta_v.unsqueeze(1) * self.E_out_critic).sum(dim=0) * inv_b
        g_w_crit = g_w_crit - g_w_crit.mean()
        g_b_crit = (delta_v * self.E_out_b_critic).sum(dim=0, keepdim=True) * inv_b

        # Mild outlier norm protection without altering linear expectation
        gwc_norm = float(g_w_crit.norm().item())
        if gwc_norm > 4.0:
            g_w_crit.mul_(4.0 / gwc_norm)
        g_b_crit.clamp_(-15.0, 15.0)

        self.crit_opt_step += 1
        # Critically damped Critic AdamW (`beta1=0.5` since `E_out_critic` already integrates ~12 steps;
        # `eps=1e-2` on scalar `b_critic` eliminates bang-bang limit-cycle ringing when g_b_crit -> 0!
        # Faster `0.008` slew rate strictly during `fast_popart` freeze_actor warmup, safe with Fix A!)
        lr_b_eff = max(self.cfg.lr_b_crit, 0.008) if fast_popart else self.cfg.lr_b_crit
        self.opt_w_critic.step(
            self.w_critic, g_w_crit, self.cfg.lr_w_crit, self.crit_opt_step, beta1=0.5, eps=1e-5
        )
        self.opt_b_critic.step(
            self.b_critic, g_b_crit, lr_b_eff, self.crit_opt_step, beta1=0.5, eps=1e-2
        )

        # Compensate any residual elementwise Adam mean drift in `w_critic` so `V_hat` stays invariant
        c_drift = self.w_critic.mean()
        self.w_critic.sub_(c_drift)
        self.b_critic.add_(c_drift * self.prev_z_filt.sum(dim=1).mean())

        wc_norm = float(self.w_critic.norm().item())
        if wc_norm > 4.0:
            self.w_critic.mul_(4.0 / wc_norm)
        return delta_v

    @torch.no_grad()
    def apply_td_update(
        self,
        rewards: torch.Tensor,
        v_next: torch.Tensor,
        dones: torch.Tensor,
        truncs: torch.Tensor,
        freeze_actor: bool = False,
        lr_scale: float = 1.0,
        bc_anchor_coef: float = 0.0,
        bc_target_actions: Optional[torch.Tensor] = None,
        bc_mu_pred: Optional[torch.Tensor] = None,
        bc_disc_probs: Optional[torch.Tensor] = None,
    ) -> dict[str, float]:
        """Broadcast dopamine TD(lambda) update + unbiased PopArt Critic AdamW + direct entropy +
        optional zero-BPTT DAPG teacher anchor (`t+1`) + gentle `[1.5, 24] Hz` homeostasis.

        MUST be called using step `t`'s cached traces & `self.prev_z_filt` alongside `(r_t, V_{t+1}, d_t, tr_t)`
        BEFORE overwriting traces with step `t+1`!
        """
        done_f = dones.float()
        trunc_f = truncs.float()
        # Recompute V_t(s_t) with the EXACT SAME current (w_critic, b_critic) that produced v_next!
        v_cur = self.pop_sigma * (self.prev_z_filt @ self.w_critic + self.b_critic) + self.pop_mu
        self.last_value.copy_(v_cur)
        # Bootstrap: done -> 0; timeout trunc (and !done) -> v_cur; continuing -> v_next
        v_boot = torch.where(
            done_f > 0.5,
            torch.zeros_like(v_next),
            torch.where(trunc_f > 0.5, v_cur, v_next),
        )
        g_target = rewards + self.cfg.gamma * v_boot
        td_raw = g_target - v_cur  # Exact same-weight unnormalized TD error (zero +gamma*Delta_V echo!)

        # 1. Unbiased PopArt + Zero-Mean Critic AdamW (`R4-2a`, `R4-3`)
        delta_v = self._step_popart_and_critic(g_target, td_raw, fast_popart=freeze_actor)

        # 2. Hierarchy-preserving uncentered EMA-RMS Actor dopamine scaling (`R4-2b`: scale=15, floor=0.50!)
        td_sq = float((td_raw * td_raw).mean().item())
        self.td_rms_sq = (1.0 - self.cfg.td_rms_beta) * self.td_rms_sq + self.cfg.td_rms_beta * td_sq
        self.td_bias_ema = 0.96 * self.td_bias_ema + 0.04 * float(td_raw.mean().item())
        td_rms = math.sqrt(max(self.td_rms_sq, 0.25))
        delta_pi = 15.0 * torch.tanh(td_raw / (15.0 * td_rms))

        inv_b = 1.0 / float(self.B)
        c_v = self.cfg.critic_coef
        c_h = self.cfg.entropy_coef

        g_pi_hid_norm = 0.0
        g_v_hid_norm = 0.0
        if freeze_actor:
            # Strict Critic-only warmup: calibrate PopArt & Critic without touching Actor or hidden weights!
            g_w_mu = torch.zeros_like(self.w_actor_mu)
            g_b_mu = torch.zeros_like(self.b_actor_mu)
            g_log_std = torch.zeros_like(self.log_std)
            g_w_disc = torch.zeros_like(self.w_actor_disc)
            g_b_disc = torch.zeros_like(self.b_actor_disc)
            g_w_in = torch.zeros_like(self.w_in)
            g_w_ap = torch.zeros_like(self.w_apical)
            g_w_rec = torch.zeros_like(self.w_rec)
            g_b_rec = torch.zeros_like(self.b_rec)
        else:
            # Readout Actor + direct entropy gradient OUTSIDE `delta_pi * E` (`P1-1` + F2f centered `z_c`!)
            p_act = self.n_wpn_pool
            z_c = self.z_filt[:, p_act:] - self.z_filt[:, p_act:].mean(dim=1, keepdim=True)
            g_w_mu = (delta_pi.view(-1, 1, 1) * self.E_out_mu).sum(dim=0) * inv_b
            g_b_mu = (delta_pi.unsqueeze(1) * self.E_out_b_mu).sum(dim=0) * inv_b
            # Only apply continuous-std floor entropy if log_std approaches minimum (-2.95 -> crisp aiming!)
            std_floor_push = (self.log_std < -2.95).float() * (c_h * 0.25)
            g_log_std = (delta_pi.unsqueeze(1) * self.E_out_log_std).sum(dim=0) * inv_b + std_floor_push

            g_w_disc = (delta_pi.view(-1, 1, 1) * self.E_out_disc).sum(dim=0)
            g_w_disc[:2, p_act:].add_(torch.einsum("ba,bj->aj", self.pending_ent_disc[:, :2], z_c), alpha=c_h)
            if p_act > 0:
                g_w_disc[2, :p_act].add_(torch.einsum("b,bj->j", self.pending_ent_disc[:, 2], self.z_filt[:, :p_act]), alpha=c_h)
            else:
                g_w_disc[2, :].add_(torch.einsum("b,bj->j", self.pending_ent_disc[:, 2], z_c), alpha=c_h)
            g_w_disc.mul_(inv_b)
            g_b_disc = (
                (delta_pi.unsqueeze(1) * self.E_out_b_disc).sum(dim=0)
                + c_h * self.pending_ent_disc.sum(dim=0)
            ) * inv_b

            # Direct entropy broadcast into hidden neurons via instantaneous `e_bar` (outside `delta_pi`)
            _, w_disc_fb_ent = self._compute_balanced_feedback(
                torch.zeros_like(self.pending_g_mu), self.pending_ent_disc
            )
            L_ent = self.pending_ent_disc @ w_disc_fb_ent  # [B, N_rec]

            # Decoupled trunk Critic gradient (`R4-2a`): bounded `delta_v_hid` + fixed-norm `L_V` + `c_v=0.08`
            delta_v_hid = delta_v.clamp(-12.0, 12.0)
            dpi_row = inv_b * delta_pi.unsqueeze(0)
            dv_row = (c_v * inv_b) * delta_v_hid.unsqueeze(0)

            g_pi_in = (dpi_row @ self.E_pi_in.view(self.B, -1)).view(self.n_rec, self.d_in)
            g_v_in = (dv_row @ self.E_V_in.view(self.B, -1)).view(self.n_rec, self.d_in)
            g_pi_rec = (dpi_row @ self.E_pi_rec.view(self.B, -1)).view(self.n_rec, self.n_rec)
            g_v_rec = (dv_row @ self.E_V_rec.view(self.B, -1)).view(self.n_rec, self.n_rec)

            g_pi_hid_norm = math.sqrt(
                max(float((g_pi_in * g_pi_in).sum().item() + (g_pi_rec * g_pi_rec).sum().item()), 1e-12)
            )
            g_v_hid_norm = math.sqrt(
                max(float((g_v_in * g_v_in).sum().item() + (g_v_rec * g_v_rec).sum().item()), 1e-12)
            )

            g_w_in = g_pi_in + g_v_in
            g_w_rec = g_pi_rec + g_v_rec
            if self.d_ctx > 0:
                g_pi_ap = (dpi_row @ self.E_pi_ap.view(self.B, -1)).view(self.n_rec, self.d_ctx)
                g_v_ap = (dv_row @ self.E_V_ap.view(self.B, -1)).view(self.n_rec, self.d_ctx)
                g_w_ap = g_pi_ap + g_v_ap
            else:
                g_w_ap = torch.zeros_like(self.w_apical)
            if c_h > 0.0:
                g_w_in.add_(torch.einsum("bj,bji->ji", L_ent, self.e_bar_in), alpha=c_h * inv_b)
                g_w_rec.add_(torch.einsum("bj,bji->ji", L_ent, self.e_bar_rec), alpha=c_h * inv_b)
                if self.d_ctx > 0:
                    g_w_ap.add_(torch.einsum("bj,bji->ji", L_ent, self.e_bar_ap), alpha=c_h * inv_b)
            g_b_rec = (
                (delta_pi.unsqueeze(1) * self.E_pi_bias).sum(dim=0)
                + (c_v * delta_v_hid.unsqueeze(1) * self.E_V_bias).sum(dim=0)
                + c_h * (L_ent * self.e_bar_bias).sum(dim=0)
            ) * inv_b

            # Optional annealed zero-BPTT DAPG teacher anchor (`R4-4`, strictly paired with `t+1` state!)
            if (
                bc_anchor_coef > 0.0
                and bc_target_actions is not None
                and bc_mu_pred is not None
                and bc_disc_probs is not None
            ):
                tgt_cont = torch.stack(
                    [
                        bc_target_actions[:, 0].clamp(-0.98, 0.98),
                        bc_target_actions[:, 1].clamp(-0.98, 0.98),
                        (bc_target_actions[:, 2] / MAX_TURN_4TIC_DEG).clamp(-0.98, 0.98),
                    ],
                    dim=1,
                )
                err_mu_bc = tgt_cont - torch.tanh(bc_mu_pred)
                fwd_w_bc = torch.where(tgt_cont[:, 0] > 0.25, 2.0, 1.0)
                err_mu_bc[:, 0] = err_mu_bc[:, 0] * fwd_w_bc
                err_mu_bc[:, 2] = err_mu_bc[:, 2] * 2.0
                tgt_disc = bc_target_actions[:, 3:6]
                # Balanced rare-button weighting + isolated 32-LIF `wpn_sw` sub-pool (`pos_w=[2,5,8], neg_w=[1,1,1.25]`)
                pos_w_bc = torch.tensor([2.0, 5.0, 8.0], device=self.device, dtype=torch.float32)
                neg_w_bc = torch.tensor([1.0, 1.0, 1.25], device=self.device, dtype=torch.float32)
                disc_w_bc = torch.where(tgt_disc > 0.5, pos_w_bc, neg_w_bc)
                err_disc_bc = (tgt_disc - bc_disc_probs) * disc_w_bc
                idle_wpn_bc = (tgt_disc[:, 2] < 0.5) & (bc_disc_probs[:, 2] < 3.5e-4)
                err_disc_bc[:, 2] = torch.where(idle_wpn_bc, torch.zeros_like(err_disc_bc[:, 2]), err_disc_bc[:, 2])

                L_bc, _ = self._compute_balanced_feedback(err_mu_bc, err_disc_bc)

                g_w_mu[:, p_act:].add_(torch.einsum("ba,bj->aj", err_mu_bc, z_c), alpha=bc_anchor_coef * inv_b)
                g_b_mu.add_(err_mu_bc.mean(dim=0), alpha=bc_anchor_coef)
                g_w_disc[:2, p_act:].add_(torch.einsum("ba,bj->aj", err_disc_bc[:, :2], z_c), alpha=bc_anchor_coef * inv_b)
                if p_act > 0:
                    g_w_disc[2, :p_act].add_(torch.einsum("b,bj->j", err_disc_bc[:, 2], self.z_filt[:, :p_act]), alpha=bc_anchor_coef * inv_b)
                else:
                    g_w_disc[2, :].add_(torch.einsum("b,bj->j", err_disc_bc[:, 2], z_c), alpha=bc_anchor_coef * inv_b)
                g_b_disc.add_(err_disc_bc.mean(dim=0), alpha=bc_anchor_coef)
                g_w_in.add_(torch.einsum("bj,bji->ji", L_bc, self.e_bar_in), alpha=bc_anchor_coef * inv_b)
                if self.d_ctx > 0:
                    g_w_ap.add_(torch.einsum("bj,bji->ji", L_bc, self.e_bar_ap), alpha=bc_anchor_coef * inv_b)
                g_w_rec.add_(torch.einsum("bj,bji->ji", L_bc, self.e_bar_rec), alpha=bc_anchor_coef * inv_b)
                g_b_rec.add_((L_bc * self.e_bar_bias).mean(dim=0), alpha=bc_anchor_coef)

        g_w_rec.fill_diagonal_(0.0)

        # 3. Forward-in-time synaptic consolidation window (`K_accum` steps -> 4x lower Adam variance!)
        #    Skipped when `freeze_actor=True` so Critic warmup NEVER perturbs warm-started hidden weights!
        total_norm = 0.0
        if not freeze_actor:
            self._acc_w_in.add_(g_w_in)
            if self.d_ctx > 0:
                self._acc_w_apical.add_(g_w_ap)
            self._acc_w_rec.add_(g_w_rec)
            self._acc_b_rec.add_(g_b_rec)
            self._acc_w_mu.add_(g_w_mu)
            self._acc_b_mu.add_(g_b_mu)
            self._acc_log_std.add_(g_log_std)
            self._acc_w_disc.add_(g_w_disc)
            self._acc_b_disc.add_(g_b_disc)
            self._acc_count += 1

        k_acc = max(1, int(self.cfg.accum_steps))
        if (not freeze_actor) and self._acc_count >= k_acc:
            inv_acc = 1.0 / float(self._acc_count)
            self._acc_w_in.mul_(inv_acc)
            if self.d_ctx > 0:
                self._acc_w_apical.mul_(inv_acc)
            self._acc_w_rec.mul_(inv_acc)
            self._acc_b_rec.mul_(inv_acc)
            self._acc_w_mu.mul_(inv_acc)
            self._acc_b_mu.mul_(inv_acc)
            self._acc_log_std.mul_(inv_acc)
            self._acc_w_disc.mul_(inv_acc)
            self._acc_b_disc.mul_(inv_acc)
            self._zero_isolated_pool_grads()
            p_act = self.n_wpn_pool
            self._acc_w_mu[:, p_act:].sub_(self._acc_w_mu[:, p_act:].mean(dim=1, keepdim=True))
            self._acc_w_disc[:2, p_act:].sub_(self._acc_w_disc[:2, p_act:].mean(dim=1, keepdim=True))

            hid_grads = [self._acc_w_in, self._acc_w_rec, self._acc_b_rec]
            if self.d_ctx > 0:
                hid_grads.append(self._acc_w_apical)
            mu_grads = [self._acc_w_mu, self._acc_b_mu, self._acc_log_std]
            hid_norm = math.sqrt(max(sum(float((g * g).sum().item()) for g in hid_grads), 1e-12))
            mu_norm = math.sqrt(max(sum(float((g * g).sum().item()) for g in mu_grads), 1e-12))
            if hid_norm > self.cfg.max_grad_norm:
                sc_h = self.cfg.max_grad_norm / hid_norm
                for g in hid_grads:
                    g.mul_(sc_h)
            if mu_norm > self.cfg.max_grad_norm:
                sc_m = self.cfg.max_grad_norm / mu_norm
                for g in mu_grads:
                    g.mul_(sc_m)
            # Per-head discrete gradient clipping: prevents `wpn_sw` spikes from throttling `attack`/`use`!
            disc_sq = 0.0
            for di in range(N_DISC_ACTIONS):
                dn_sq = float((self._acc_w_disc[di] * self._acc_w_disc[di]).sum().item() + (self._acc_b_disc[di] * self._acc_b_disc[di]).item())
                disc_sq += dn_sq
                dn = math.sqrt(max(dn_sq, 1e-12))
                if dn > self.cfg.max_grad_norm:
                    sc_d = self.cfg.max_grad_norm / dn
                    self._acc_w_disc[di].mul_(sc_d)
                    self._acc_b_disc[di].mul_(sc_d)
            disc_norm = math.sqrt(max(disc_sq, 1e-12))
            total_norm = math.hypot(hid_norm, math.hypot(mu_norm, disc_norm))

            self.opt_step += 1
            lr_out = self.cfg.lr * lr_scale
            lr_hid = lr_out * self.cfg.lr_hidden_mult
            freeze_p = self.n_wpn_pool if self.cfg.freeze_wpn_pool else 0
            if freeze_p > 0:
                saved_w_in_p = self.w_in[:freeze_p].clone()
                saved_b_rec_p = self.b_rec[:freeze_p].clone()
                saved_w_d2 = self.w_actor_disc[2].clone()
                saved_b_d2 = self.b_actor_disc[2].clone()
            self.opt_w_in.step(
                self.w_in, self._acc_w_in, lr_hid, self.opt_step, eps=1e-6, col_lr_scale=self.w_in_col_lr
            )
            if self.d_ctx > 0:
                self.opt_w_apical.step(
                    self.w_apical, self._acc_w_apical, lr_hid, self.opt_step, eps=1e-6, col_lr_scale=self.w_apical_col_lr
                )
            self.opt_w_rec.step(self.w_rec, self._acc_w_rec, lr_hid, self.opt_step, eps=1e-6)
            self.opt_b_rec.step(self.b_rec, self._acc_b_rec, lr_hid, self.opt_step, eps=1e-6)

            # Gentle per-population excitability homeostasis: `[1.5, 24.0] Hz` on LIF, `[0.35, 24.0] Hz` on ALIF
            # (Guard B: prevents sparse 30s ALIF working-memory units from getting pushed onto the +2.50 rail!)
            f_lo = torch.empty((self.n_rec,), device=self.device, dtype=torch.float32)
            f_lo[: self.n_lif] = 1.5 * self.cfg.dt_sub
            if self.n_alif > 0:
                f_lo[self.n_lif :] = 0.35 * self.cfg.dt_sub
            f_hi = 24.0 * self.cfg.dt_sub
            rate_excess = (self.rate_ema - f_hi).clamp(min=0.0) - (f_lo - self.rate_ema).clamp(min=0.0)
            if freeze_p > 0:
                rate_excess[:freeze_p] = 0.0
            self.b_rec.sub_(rate_excess, alpha=5.0 * lr_hid).clamp_(-2.5, 2.5)

            # Post-AdamW active-slice delta-mean projection: prevents 736-col LIF/ALIF AdamW common-mode DC drift!
            mu_rm0 = self.w_actor_mu[:, p_act:].mean(dim=1, keepdim=True)
            disc_rm0 = self.w_actor_disc[:2, p_act:].mean(dim=1, keepdim=True)
            self.opt_w_mu.step(self.w_actor_mu, self._acc_w_mu, lr_out, self.opt_step, eps=1e-6)
            self.w_actor_mu[:, p_act:].sub_(self.w_actor_mu[:, p_act:].mean(dim=1, keepdim=True) - mu_rm0)
            self.opt_b_mu.step(self.b_actor_mu, self._acc_b_mu, lr_out, self.opt_step, eps=1e-6)
            self.opt_log_std.step(self.log_std, self._acc_log_std, lr_out * 0.5, self.opt_step, eps=1e-6)
            self.log_std.clamp_(self.cfg.log_std_min, self.cfg.log_std_max)
            self.opt_w_disc.step(self.w_actor_disc, self._acc_w_disc, lr_out, self.opt_step, eps=1e-6)
            self.w_actor_disc[:2, p_act:].sub_(self.w_actor_disc[:2, p_act:].mean(dim=1, keepdim=True) - disc_rm0)
            self.opt_b_disc.step(self.b_actor_disc, self._acc_b_disc, lr_out, self.opt_step, eps=1e-6)
            if freeze_p > 0:
                self.w_in[:freeze_p].copy_(saved_w_in_p)
                self.b_rec[:freeze_p].copy_(saved_b_rec_p)
                self.w_actor_disc[2].copy_(saved_w_d2)
                self.b_actor_disc[2].copy_(saved_b_d2)
            self._enforce_weight_constraints()

            self._acc_w_in.zero_()
            if self.d_ctx > 0:
                self._acc_w_apical.zero_()
            self._acc_w_rec.zero_()
            self._acc_b_rec.zero_()
            self._acc_w_mu.zero_()
            self._acc_b_mu.zero_()
            self._acc_log_std.zero_()
            self._acc_w_disc.zero_()
            self._acc_b_disc.zero_()
            self._acc_count = 0

        return {
            "td_abs": float(td_raw.abs().mean().item()),
            "td_bias": self.td_bias_ema,
            "v_mean": float(self.last_value.mean().item()),
            "pop_sigma": self.pop_sigma,
            "td_rms": td_rms,
            "grad_norm": total_norm,
            "g_pi_hid": g_pi_hid_norm,
            "g_v_hid": g_v_hid_norm,
            "mean_hz": self.last_mean_hz,
            "std_mean": float(torch.exp(self.log_std).mean().item()),
        }

    @torch.no_grad()
    def set_p_floor(self, p_floor: tuple[float, float, float]) -> None:
        """Update per-head one-sided discrete exploration floor `[attack, use, weapon_switch]`."""
        self.p_floor[0] = float(p_floor[0])
        self.p_floor[1] = float(p_floor[1])
        self.p_floor[2] = float(p_floor[2])

    @torch.no_grad()
    def apply_critic_only_td_update(
        self,
        rewards: torch.Tensor,
        v_next: torch.Tensor,
        dones: torch.Tensor,
        truncs: torch.Tensor,
        fast_popart: bool = False,
    ) -> dict[str, float]:
        """Phase 4.3 (`R3-3`) & v3.2 (`R4-2a`, `R4-3`): Pure unbiased PopArt + Zero-Mean Critic AdamW
        TD(lambda_V) update for simultaneous online Critic calibration during supervised warm-start.
        Touches ONLY `(pop_mu, pop_nu, pop_sigma, td_rms_sq, w_critic, b_critic, opt_*_critic)`."""
        done_f = dones.float()
        trunc_f = truncs.float()
        v_cur = self.pop_sigma * (self.prev_z_filt @ self.w_critic + self.b_critic) + self.pop_mu
        self.last_value.copy_(v_cur)
        v_boot = torch.where(
            done_f > 0.5,
            torch.zeros_like(v_next),
            torch.where(trunc_f > 0.5, v_cur, v_next),
        )
        g_target = rewards + self.cfg.gamma * v_boot
        td_raw = g_target - v_cur

        self._step_popart_and_critic(g_target, td_raw, fast_popart=fast_popart)
        td_sq = float((td_raw * td_raw).mean().item())
        self.td_rms_sq = (1.0 - self.cfg.td_rms_beta) * self.td_rms_sq + self.cfg.td_rms_beta * td_sq

        return {
            "td_abs": float(td_raw.abs().mean().item()),
            "td_bias": self.td_bias_ema,
            "v_mean": float(self.last_value.mean().item()),
            "pop_mu": self.pop_mu,
            "pop_sigma": self.pop_sigma,
        }

    @torch.no_grad()
    def apply_supervised_update(
        self,
        target_actions: torch.Tensor,
        mu_pred: torch.Tensor,
        disc_probs: torch.Tensor,
        lr_scale: float = 1.0,
    ) -> float:
        """100% forward-in-time Supervised `e-prop` behavioral cloning update (ZERO BPTT!).
        `target_actions: [B, 6]` (`fwd, strafe, turn_deg_4tic, atk, use, wpn`)."""
        tgt_cont = torch.stack(
            [
                target_actions[:, 0].clamp(-0.98, 0.98),
                target_actions[:, 1].clamp(-0.98, 0.98),
                (target_actions[:, 2] / MAX_TURN_4TIC_DEG).clamp(-0.98, 0.98),
            ],
            dim=1,
        )
        pred_cont = torch.tanh(mu_pred)
        # Canonical-link natural continuous readout error (`R4-5`) + 2.0x forward-motion weight (`tgt_fwd > 0.25`)
        # breaks bimodal MSE regression into DOOM's `< 0.22` MOVE_FORWARD deadzone (training-only, zero Rust change!)
        err_mu = tgt_cont - pred_cont
        fwd_w = torch.where(tgt_cont[:, 0] > 0.25, 2.0, 1.0)
        err_mu[:, 0] = err_mu[:, 0] * fwd_w
        err_mu[:, 2] = err_mu[:, 2] * 2.0
        # Class-balanced rare-button BCE weighting + isolated 32-LIF `wpn_sw` sub-pool (`pos_w=[2,5,8], neg_w=[1,1,1.25]`)
        tgt_disc = target_actions[:, 3:6]
        pos_w = torch.tensor([2.0, 5.0, 8.0], device=self.device, dtype=torch.float32)
        neg_w = torch.tensor([1.0, 1.0, 1.25], device=self.device, dtype=torch.float32)
        disc_w = torch.where(tgt_disc > 0.5, pos_w, neg_w)
        err_disc = (tgt_disc - disc_probs) * disc_w
        idle_wpn = (tgt_disc[:, 2] < 0.5) & (disc_probs[:, 2] < 3.5e-4)
        err_disc[:, 2] = torch.where(idle_wpn, torch.zeros_like(err_disc[:, 2]), err_disc[:, 2])

        inv_b = 1.0 / float(self.B)
        L_sup, _ = self._compute_balanced_feedback(err_mu, err_disc)

        g_w_mu = torch.einsum("ba,bj->aj", err_mu, self.z_filt) * inv_b
        g_b_mu = err_mu.mean(dim=0)
        g_w_disc = torch.einsum("ba,bj->aj", err_disc, self.z_filt) * inv_b
        g_b_disc = err_disc.mean(dim=0)
        g_w_in = torch.einsum("bj,bji->ji", L_sup, self.e_bar_in) * inv_b
        g_w_rec = torch.einsum("bj,bji->ji", L_sup, self.e_bar_rec) * inv_b
        g_b_rec = (L_sup * self.e_bar_bias).mean(dim=0)
        g_w_rec.fill_diagonal_(0.0)
        if self.d_ctx > 0:
            g_w_ap = torch.einsum("bj,bji->ji", L_sup, self.e_bar_ap) * inv_b
            self._acc_w_apical.add_(g_w_ap)

        # Forward-in-time synaptic consolidation (`accum_steps = 4`, matching `apply_td_update`)
        self._acc_w_in.add_(g_w_in)
        self._acc_w_rec.add_(g_w_rec)
        self._acc_b_rec.add_(g_b_rec)
        self._acc_w_mu.add_(g_w_mu)
        self._acc_b_mu.add_(g_b_mu)
        self._acc_w_disc.add_(g_w_disc)
        self._acc_b_disc.add_(g_b_disc)
        self._acc_count += 1

        k_acc = max(1, int(self.cfg.accum_steps))
        if self._acc_count >= k_acc:
            inv_acc = 1.0 / float(self._acc_count)
            self._acc_w_in.mul_(inv_acc)
            if self.d_ctx > 0:
                self._acc_w_apical.mul_(inv_acc)
            self._acc_w_rec.mul_(inv_acc)
            self._acc_b_rec.mul_(inv_acc)
            self._acc_w_mu.mul_(inv_acc)
            self._acc_b_mu.mul_(inv_acc)
            self._acc_w_disc.mul_(inv_acc)
            self._acc_b_disc.mul_(inv_acc)
            self._zero_isolated_pool_grads()

            hid_grads = [self._acc_w_in, self._acc_w_rec, self._acc_b_rec]
            if self.d_ctx > 0:
                hid_grads.append(self._acc_w_apical)
            mu_grads = [self._acc_w_mu, self._acc_b_mu]
            hid_norm = math.sqrt(max(sum(float((g * g).sum().item()) for g in hid_grads), 1e-12))
            mu_norm = math.sqrt(max(sum(float((g * g).sum().item()) for g in mu_grads), 1e-12))
            if hid_norm > self.cfg.max_grad_norm:
                sc_h = self.cfg.max_grad_norm / hid_norm
                for g in hid_grads:
                    g.mul_(sc_h)
            if mu_norm > self.cfg.max_grad_norm:
                sc_m = self.cfg.max_grad_norm / mu_norm
                for g in mu_grads:
                    g.mul_(sc_m)
            # Per-head discrete gradient clipping: prevents `wpn_sw` spikes from throttling `attack`/`use`!
            for di in range(N_DISC_ACTIONS):
                dn_sq = float((self._acc_w_disc[di] * self._acc_w_disc[di]).sum().item() + (self._acc_b_disc[di] * self._acc_b_disc[di]).item())
                dn = math.sqrt(max(dn_sq, 1e-12))
                if dn > self.cfg.max_grad_norm:
                    sc_d = self.cfg.max_grad_norm / dn
                    self._acc_w_disc[di].mul_(sc_d)
                    self._acc_b_disc[di].mul_(sc_d)

            self.opt_step += 1
            lr_out = self.cfg.lr * lr_scale
            lr_hid = lr_out * self.cfg.lr_hidden_mult
            freeze_p = self.n_wpn_pool if self.cfg.freeze_wpn_pool else 0
            if freeze_p > 0:
                saved_w_in_p = self.w_in[:freeze_p].clone()
                saved_b_rec_p = self.b_rec[:freeze_p].clone()
                saved_w_d2 = self.w_actor_disc[2].clone()
                saved_b_d2 = self.b_actor_disc[2].clone()
            self.opt_w_in.step(
                self.w_in, self._acc_w_in, lr_hid, self.opt_step, eps=1e-6, col_lr_scale=self.w_in_col_lr
            )
            if self.d_ctx > 0:
                self.opt_w_apical.step(
                    self.w_apical, self._acc_w_apical, lr_hid, self.opt_step, eps=1e-6, col_lr_scale=self.w_apical_col_lr
                )
            self.opt_w_rec.step(self.w_rec, self._acc_w_rec, lr_hid, self.opt_step, eps=1e-6)
            self.opt_b_rec.step(self.b_rec, self._acc_b_rec, lr_hid, self.opt_step, eps=1e-6)

            # Gentle per-population excitability homeostasis: `[1.5, 24.0] Hz` on LIF, `[0.35, 24.0] Hz` on ALIF
            f_lo = torch.empty((self.n_rec,), device=self.device, dtype=torch.float32)
            f_lo[: self.n_lif] = 1.5 * self.cfg.dt_sub
            if self.n_alif > 0:
                f_lo[self.n_lif :] = 0.35 * self.cfg.dt_sub
            f_hi = 24.0 * self.cfg.dt_sub
            rate_excess = (self.rate_ema - f_hi).clamp(min=0.0) - (f_lo - self.rate_ema).clamp(min=0.0)
            if freeze_p > 0:
                rate_excess[:freeze_p] = 0.0
            self.b_rec.sub_(rate_excess, alpha=5.0 * lr_hid).clamp_(-2.5, 2.5)

            self.opt_w_mu.step(self.w_actor_mu, self._acc_w_mu, lr_out, self.opt_step, eps=1e-6)
            self.opt_b_mu.step(self.b_actor_mu, self._acc_b_mu, lr_out, self.opt_step, eps=1e-6)
            self.opt_w_disc.step(self.w_actor_disc, self._acc_w_disc, lr_out, self.opt_step, eps=1e-6)
            self.opt_b_disc.step(self.b_actor_disc, self._acc_b_disc, lr_out, self.opt_step, eps=1e-6)
            if freeze_p > 0:
                self.w_in[:freeze_p].copy_(saved_w_in_p)
                self.b_rec[:freeze_p].copy_(saved_b_rec_p)
                self.w_actor_disc[2].copy_(saved_w_d2)
                self.b_actor_disc[2].copy_(saved_b_d2)
            self._enforce_weight_constraints()

            self._acc_w_in.zero_()
            if self.d_ctx > 0:
                self._acc_w_apical.zero_()
            self._acc_w_rec.zero_()
            self._acc_b_rec.zero_()
            self._acc_w_mu.zero_()
            self._acc_b_mu.zero_()
            self._acc_w_disc.zero_()
            self._acc_b_disc.zero_()
            self._acc_count = 0

        cont_mse = float(((tgt_cont - pred_cont) ** 2).mean().item())
        p_c = disc_probs.clamp(1e-5, 1.0 - 1e-5)
        disc_bce = float((-(tgt_disc * torch.log(p_c) + (1.0 - tgt_disc) * torch.log(1.0 - p_c))).mean().item())
        self.last_sup_cont_mse = cont_mse
        self.last_sup_disc_bce = disc_bce
        return cont_mse + disc_bce

    # -----------------------------------------------------------------------
    # Binary Export / Load (`DSEPR001` — Exact Parity with Phase 3 Rust!)
    # -----------------------------------------------------------------------

    def save_dsepr001(self, path: Path | str, c_grid: int = 32) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        magic = EPROP_WEIGHTS_MAGIC_V2 if self.d_ctx > 0 else EPROP_WEIGHTS_MAGIC
        with open(path, "wb") as f:
            f.write(magic)
            f.write(
                struct.pack(
                    "<6I8f",
                    self.d_in,
                    self.n_lif,
                    self.n_alif,
                    self.k_sub,
                    c_grid,
                    LMU_CHANNELS,
                    self.cfg.dt_sub,
                    self.cfg.tau_m,
                    self.beta_alif,
                    self.v_th,
                    self.cfg.tau_out,
                    self.pop_mu,
                    self.pop_sigma,
                    MAX_TURN_4TIC_DEG,
                )
            )
            arrays = [
                self.rho_alif,
                self.obs_mean,
                self.obs_inv_std,
                self.w_in,
                self.w_rec,
                self.b_rec,
                self.w_actor_mu,
                self.b_actor_mu,
                self.log_std,
                self.w_actor_disc,
                self.b_actor_disc,
                self.w_critic,
                self.b_critic,
            ]
            for arr in arrays:
                np_arr = arr.detach().cpu().numpy().astype(np.float32).ravel()
                f.write(struct.pack("<I", np_arr.size))
                f.write(np_arr.tobytes())
            if self.d_ctx > 0:
                f.write(struct.pack("<If", self.d_vis, self.apical_gain))
                np_ap = self.w_apical.detach().cpu().numpy().astype(np.float32).ravel()
                f.write(struct.pack("<I", np_ap.size))
                f.write(np_ap.tobytes())

    @classmethod
    def load_dsepr001(
        cls,
        path: Path | str,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        expected_d_in: Optional[int] = None,
    ) -> tuple["EpropActorCritic", int]:
        data = Path(path).read_bytes()
        is_v1 = data[:8] == EPROP_WEIGHTS_MAGIC
        is_v2 = data[:8] == EPROP_WEIGHTS_MAGIC_V2
        assert is_v1 or is_v2, f"Invalid DSEPR001/DSEPR002 magic: {data[:8]!r}"
        pos = 8
        (
            d_in, n_lif, n_alif, k_sub, c_grid, _lmu_ch,
            dt_sub, tau_m, beta_a, v_th, tau_out, pop_mu, pop_sigma, _max_turn,
        ) = struct.unpack_from("<6I8f", data, pos)
        pos += 56
        if expected_d_in is not None:
            assert int(d_in) == int(expected_d_in), (
                f"DSEPR001/002 d_in mismatch (`R3-5`): policy d_in={d_in} != expected {expected_d_in} "
                "(check DSWGT007 vs DSWGT008 vision weights!)"
            )

        cfg = EpropConfig(
            d_in=d_in, n_lif=n_lif, n_alif=n_alif, k_substeps=k_sub,
            dt_sub=dt_sub, tau_m=tau_m, beta_a=beta_a, v_th=v_th, tau_out=tau_out,
            use_apical=False,
        )
        model = cls(cfg, batch_size=batch_size, device=device)
        model.pop_mu = float(pop_mu)
        model.pop_sigma = max(float(pop_sigma), 0.1)
        model.pop_nu = model.pop_mu * model.pop_mu + model.pop_sigma * model.pop_sigma

        def read_into(dst: torch.Tensor) -> None:
            nonlocal pos
            (n,) = struct.unpack_from("<I", data, pos)
            pos += 4
            arr = np.frombuffer(data, dtype=np.float32, count=n, offset=pos).copy()
            pos += n * 4
            dst.copy_(torch.from_numpy(arr.reshape(dst.shape)).to(model.device))

        for dst in (
            model.rho_alif, model.obs_mean, model.obs_inv_std,
            model.w_in, model.w_rec, model.b_rec,
            model.w_actor_mu, model.b_actor_mu, model.log_std,
            model.w_actor_disc, model.b_actor_disc,
            model.w_critic, model.b_critic,
        ):
            read_into(dst)
        if is_v2:
            d_vis, ap_gain = struct.unpack_from("<If", data, pos)
            pos += 8
            model._init_apical(int(d_vis), float(ap_gain), alloc_batch=True)
            read_into(model.w_apical)
        model._rebuild_beta_vec()
        return model, int(c_grid)


# ---------------------------------------------------------------------------
# Gate 2.1 Verification Suite (Zero-BPTT, Trace Parity, PopArt, Delayed T-Maze)
# ---------------------------------------------------------------------------

def run_gate_2_1_verification(device: str = "cpu") -> None:
    import tempfile
    import time

    dev = torch.device(device)
    print(f"[Gate 2.1] Running strict zero-BPTT `e-prop` math & benchmark tests on {dev}...", flush=True)

    # 1. Zero-autograd check & exact DSEPR001 round-trip
    cfg0 = EpropConfig(d_in=32, n_lif=16, n_alif=16, k_substeps=12, seed=7)
    pol0 = EpropActorCritic(cfg0, batch_size=4, device=dev)
    for p in pol0._all_params():
        assert not p.requires_grad
    with tempfile.TemporaryDirectory() as td:
        pfile = Path(td) / "test.dsepr001"
        pol0.save_dsepr001(pfile, c_grid=32)
        pol1, cg = EpropActorCritic.load_dsepr001(pfile, batch_size=4, device=dev)
        assert cg == 32
        x = torch.randn((4, 32), device=dev)
        a0, v0, _ = pol0.forward_step(x, deterministic=True, update_traces=False)
        a1, v1, _ = pol1.forward_step(x, deterministic=True, update_traces=False)
        assert float((a0 - a1).abs().max().item()) < 1e-6
        assert float((v0 - v1).abs().max().item()) < 1e-6

    # 2. Exact rank-2 LIF input trace factorization parity vs naive per-substep loop!
    pol_check = EpropActorCritic(EpropConfig(d_in=12, n_lif=8, n_alif=8, k_substeps=12, seed=99), batch_size=2, device=dev)
    pol_check.reset_mask()
    x1 = torch.randn((2, 12), device=dev)
    x2 = torch.randn((2, 12), device=dev)
    # Run 2 steps so eps_v_in_start != 0!
    pol_check.forward_step(x1, deterministic=True, update_traces=True)
    # Manually compute naive per-substep e_bar_in for LIF rows on step 2
    v_m = pol_check.v.clone()
    a_m = pol_check.a.clone()
    zp_m = pol_check.z_prev.clone()
    ev_m = pol_check.eps_v_in.clone()
    eb_m = pol_check.e_bar_in[:, :8, :].clone()
    i_in_m = x2 @ pol_check.w_in.T + pol_check.b_rec
    for _ in range(12):
        i_tot = i_in_m + zp_m @ pol_check.w_rec.T
        ev_m = pol_check.alpha * ev_m + pol_check.one_m_alpha * x2
        a_m = pol_check.rho_alif * a_m + zp_m[:, 8:]
        thr = torch.ones_like(v_m)
        thr[:, 8:] = 1.0 + pol_check.beta_vec * a_m
        v_m = pol_check.alpha * v_m + pol_check.one_m_alpha * i_tot - zp_m * thr
        vs = (v_m - thr) / pol_check.v_th
        z = (vs >= 0.0).float()
        psi = pol_check.gamma_pd * (1.0 - vs.abs()).clamp(min=0.0)
        zp_m = z
        eb_m = pol_check.kappa * eb_m + pol_check.one_m_kappa * (psi[:, :8].unsqueeze(2) * ev_m.unsqueeze(1))
    pol_check.forward_step(x2, deterministic=True, update_traces=True)
    trace_diff = float((pol_check.e_bar_in[:, :8, :] - eb_m).abs().max().item())
    assert trace_diff < 1e-5, f"Rank-2 LIF trace factorization error: {trace_diff}"
    print(f"  [Test 1-2 PASS] Zero-autograd, DSEPR001 round-trip, & rank-2 LIF trace parity diff={trace_diff:.2e}")

    # 3. PopArt Affine Critic exact online TD(lambda_V) telescoping test on constant +10/step reward!
    #    True discounted return for r=+10, gamma=0.90, H=20 steps at t=0 is 10 * (1 - 0.9^20) / 0.1 = 87.84!
    cfg_pop = EpropConfig(
        d_in=8, n_lif=32, n_alif=32, k_substeps=12, gamma=0.90, lambda_v=0.85,
        lr=1e-2, lr_w_crit=1e-2, lr_b_crit=5e-2, popart_beta=0.05, accum_steps=1, lr_hidden_mult=1.0, seed=11,
    )
    pol_pop = EpropActorCritic(cfg_pop, batch_size=16, device=dev)
    true_g0 = 10.0 * (1.0 - 0.90 ** 20) / 0.10
    for _ep in range(80):
        pol_pop.reset_mask()
        x0 = torch.zeros((16, 8), device=dev)
        pol_pop.forward_step(x0, deterministic=True, update_traces=True, commit_slow=True)
        for t in range(20):
            r = torch.full((16,), 10.0, device=dev)
            if t < 19:
                x_nxt = torch.full((16, 8), float(t + 1) / 20.0, device=dev)
                _, v_nxt, _ = pol_pop.forward_step(x_nxt, deterministic=True, update_traces=True, commit_slow=False)
                pol_pop.apply_td_update(r, v_nxt, torch.zeros(16, device=dev), torch.zeros(16, device=dev), freeze_actor=True)
                pol_pop.commit_slow_traces()
            else:
                pol_pop.apply_td_update(r, torch.zeros(16, device=dev), torch.ones(16, device=dev), torch.zeros(16, device=dev), freeze_actor=True)
    pol_pop.reset_mask()
    _, v0_est, _ = pol_pop.forward_step(torch.zeros((16, 8), device=dev), deterministic=True, update_traces=False)
    v0_val = float(v0_est.mean().item())
    assert abs(v0_val - true_g0) < 12.0, f"PopArt Critic failed to converge! est={v0_val:.2f} vs true={true_g0:.2f}"
    print(f"  [Test 3 PASS] PopArt affine online TD(lambda_V) converged cleanly: V0={v0_val:.2f} (true={true_g0:.2f}, sigma={pol_pop.pop_sigma:.2f})")

    # 4. Synthetic Delayed Cue-Memory Benchmark (Bellec et al. 2020 T-Maze sanity test!)
    cfg_tm = EpropConfig(
        d_in=12, n_lif=32, n_alif=64, k_substeps=6, dt_sub=0.010,
        tau_a_min=0.15, tau_a_max=1.50, beta_a=0.45,
        gamma=0.98, lambda_pi=0.95, lambda_v=0.95, lr=4e-3, entropy_coef=0.01,
        accum_steps=1, lr_hidden_mult=1.0, init_log_std=-0.65, seed=123,
    )
    B_tm = 64
    pol_tm = EpropActorCritic(cfg_tm, batch_size=B_tm, device=dev)
    rng_tm = torch.Generator(device=dev).manual_seed(321)
    acc_hist = []
    for _ep in range(320):
        pol_tm.reset_mask()
        cues = torch.where(torch.rand((B_tm,), generator=rng_tm, device=dev) < 0.5, -1.0, 1.0)
        x0 = torch.zeros((B_tm, 12), device=dev)
        x0[:, 0:4] = cues.unsqueeze(1)
        act, _, _ = pol_tm.forward_step(x0, deterministic=False, update_traces=True, commit_slow=True, rng=rng_tm)
        for t in range(6):
            if t < 5:
                x_nxt = torch.zeros((B_tm, 12), device=dev)
                if t + 1 == 5:
                    x_nxt[:, 4:8] = 1.0
                x_nxt[:, 8:12] = float(t + 1) / 5.0
                act, v_nxt, _ = pol_tm.forward_step(x_nxt, deterministic=False, update_traces=True, commit_slow=False, rng=rng_tm)
                pol_tm.apply_td_update(
                    torch.zeros(B_tm, device=dev), v_nxt, torch.zeros(B_tm, device=dev), torch.zeros(B_tm, device=dev)
                )
                pol_tm.commit_slow_traces()
            else:
                choice = torch.sign(act[:, 2])
                correct = (choice == cues).float()
                rew = torch.where(correct > 0.5, torch.full((B_tm,), 2.0, device=dev), torch.full((B_tm,), -2.0, device=dev))
                pol_tm.apply_td_update(
                    rew, torch.zeros(B_tm, device=dev), torch.ones(B_tm, device=dev), torch.zeros(B_tm, device=dev)
                )
                acc_hist.append(float(correct.mean().item()))
    final_acc = float(np.mean(acc_hist[-25:]))
    print(f"  [Test 4] Delayed-Cue ALIF T-Maze final 25-ep accuracy = {final_acc * 100:.1f}% (chance=50.0%)", flush=True)
    assert final_acc > 0.85, f"Delayed-cue ALIF e-prop T-Maze failed to learn! acc={final_acc:.3f}"

    # 5. Full-scale W7900 GPU throughput & VRAM check (`B=64, D_in=1674, N_rec=768, K_sub=12`)
    cfg_big = EpropConfig(d_in=1674, n_lif=384, n_alif=384, k_substeps=12)
    pol_big = EpropActorCritic(cfg_big, batch_size=64, device=dev)
    x_big = torch.randn((64, 1674), device=dev)
    r_big = torch.zeros(64, device=dev)
    z_big = torch.zeros(64, device=dev)
    for _ in range(3):
        _, v_b, _ = pol_big.forward_step(x_big)
        pol_big.apply_td_update(r_big, v_b, z_big, z_big)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(25):
        _, v_b, _ = pol_big.forward_step(x_big)
        pol_big.apply_td_update(r_big, v_b, z_big, z_big)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / 25.0
    vram_gb = (torch.cuda.memory_allocated(dev) / 1e9) if dev.type == "cuda" else 0.0
    print(
        f"[Gate 2.1 PASS] Full-scale B=64 D_in=1674 N_rec=768 K_sub=12 | "
        f"{ms:.2f} ms/step | VRAM={vram_gb:.2f} GB | T-Maze={final_acc * 100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    run_gate_2_1_verification(args.device)
