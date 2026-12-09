"""Parallel Zero-Backprop `e-prop` Spiking RL Trainer & Multi-Map Evaluator (`train_eprop.py`).

100% ZERO BACKPROPAGATION / ZERO BPTT:
  - Entire rollout, visual cortex (`DSWGT007`), HexSSP Hippocampus, 8-ch ZOH Spiking LMU,
    and ALIF+LIF Actor-Critic (`DSEPR001`) execute inside `torch.no_grad()`.
  - Supports:
      * `--mode micro --scenario <basic|defend_the_center|health_gathering|my_way_home|deadly_corridor|door_switch_micro>`
        (Gate 2.2 pure-RL sanity suite, zero demos!)
      * `--mode multimap` (Gate 2.3 multi-map RL across DOOM1 + Freedoom1 at B=64 with 35% safe
        mid-level spawns, optional `--critic-warmup-frames`, and periodic held-out zero-shot eval!)
      * `--mode eval` (Zero-shot deterministic I&F / stochastic evaluation on seen, held-out
        `{E1M5, E1M7}` + 6 unseen `freedoom1` maps, and `E1M8` boss benchmark!)
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
import math
from pathlib import Path
import time
from typing import Optional
import numpy as np
import torch

from doom_spaun.batched_hipp import BatchedHexSSPHippocampus, HIPP_DIM
from doom_spaun.eprop_policy import (
    BatchedSpikingLmu,
    EpropActorCritic,
    EpropConfig,
    LMU_CHANNELS,
    LMU_DIM,
    MAX_TURN_4TIC_DEG,
    N_TOTAL_ACTIONS,
)
from doom_spaun.vec_env import (
    EGO_DIM,
    FRAME_SKIP,
    InteroValenceTracker,
    MapEntry,
    SharedMemoryVecDoomEnv,
    VecEnvConfig,
    build_heldout_eval_pool,
    build_micro_pool,
    build_multimap_train_pool,
    build_single_map_pool,
)
from doom_spaun.vision_v7_train import VisualCortexV7


def _build_lmu_input(
    g_fx: torch.Tensor,
    g_div: torch.Tensor,
    prev_act: torch.Tensor,
    hipp_cues: torch.Tensor,
    ego_t: torch.Tensor,
    r_nov: torch.Tensor,
    ammo_spent: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Clean 8-channel 3-timescale LMU input (`v5` Anti-Latch: zero autoregressive attack/turn leakage!):
      Fast (0.5s):  `[0: global_flow_x, 1: global_flow_div, 2: lift_gated_fwd_stall]`
      Med  (6s/3s): `[3: ammo_spent (6.0s), 4: pain_delta (3.0s), 5: novelty_rate (3.0s)]`
      Slow (30.0s): `[6: efference_use_slow, 7: key_chroma_sum]`
    """
    pain = (-ego_t[:, 6]).clamp(0.0, 2.0)
    kp = ego_t[:, 21:30].reshape(-1, 3, 3)
    key_chroma_sum = torch.linalg.vector_norm(kp, dim=2).sum(dim=1).clamp(0.0, 2.0)
    use_pulse = prev_act[:, 4]
    if ammo_spent is None:
        ammo_spent_t = torch.zeros_like(r_nov)
    else:
        ammo_spent_t = ammo_spent.clamp(0.0, 2.0)
    return torch.stack(
        [
            g_fx,
            g_div,
            hipp_cues[:, 13],  # lift-gated proprioceptive forward stall (`|dz| < 0.5 u/tic`)
            ammo_spent_t,      # linear ammo expenditure rate (`6.0s` anti-latch window!)
            pain,
            r_nov,
            use_pulse,
            key_chroma_sum,
        ],
        dim=1,
    )


def _assemble_policy_obs(
    grid_flat: torch.Tensor,
    lmu_feat: torch.Tensor,
    hipp_cues: torch.Tensor,
    ego_t: torch.Tensor,
    prev_act: torch.Tensor,
    prev_rew: torch.Tensor,
) -> torch.Tensor:
    """Assemble exact `[B, D_in]` policy observation vector (`vis + 48 + 50 + 30 + 6 + 1 = 3,078`).
    Pillar A: zero-masks autoregressive & post-kill shortcuts (`ego[0:3]`, `ego[8:10]`, `prev_act(6)`, `prev_rew(1)`).
    v5: applies `sqrt()` ammo compression strictly on `ego_masked[:, 10:14]` (keeping `ego_t` 100% linear!)."""
    ego_masked = ego_t.clone()
    ego_masked[:, 0:3] = 0.0
    ego_masked[:, 8:10] = 0.0
    ego_masked[:, 10:14] = torch.sqrt(ego_masked[:, 10:14].clamp(min=0.0))
    z_act = torch.zeros_like(prev_act)
    z_rew = torch.zeros((ego_t.shape[0], 1), device=ego_t.device, dtype=ego_t.dtype)
    return torch.cat([grid_flat, lmu_feat, hipp_cues, ego_masked, z_act, z_rew], dim=1)


def _default_beta_nov(mode: str, scenario: str) -> float:
    if mode == "multimap":
        # Non-farmable thresholded novelty `0.015 * (r_nov_raw - 0.35).clamp(min=0)`: 0.0 on <650-step loops!
        return 0.015
    sc = scenario.lower()
    if sc == "my_way_home":
        return 0.03
    return 0.0


@torch.no_grad()
def evaluate_policy(
    vc: VisualCortexV7,
    policy_src: EpropActorCritic,
    maps: list[MapEntry],
    num_episodes: int = 24,
    num_envs: int = 16,
    num_workers: int = 8,
    deterministic: bool = True,
    device: torch.device = torch.device("cuda"),
    seed: int = 9001,
    label: str = "eval",
) -> dict[str, object]:
    """Run clean zero-backprop evaluation (deterministic I&F accumulator or stochastic) across `maps`."""
    b_eval = min(num_envs, max(len(maps), num_episodes))
    w_eval = min(num_workers, b_eval)
    cfg_eval = EpropConfig(
        d_in=policy_src.d_in,
        n_lif=policy_src.n_lif,
        n_alif=policy_src.n_alif,
        k_substeps=policy_src.k_sub,
        dt_sub=policy_src.cfg.dt_sub,
        tau_m=policy_src.cfg.tau_m,
        beta_a=policy_src.beta_alif,
        v_th=policy_src.v_th,
        tau_out=policy_src.cfg.tau_out,
        use_apical=(policy_src.d_ctx > 0),
        d_vis_apical=policy_src.d_vis,
        apical_gain=policy_src.apical_gain,
    )
    pol = EpropActorCritic(cfg_eval, batch_size=b_eval, device=device)
    # Copy frozen weights + normalization + PopArt + DSEPR002 apical weights cleanly
    pol.rho_alif.copy_(policy_src.rho_alif)
    pol._rebuild_beta_vec()
    pol.obs_mean.copy_(policy_src.obs_mean)
    pol.obs_inv_std.copy_(policy_src.obs_inv_std)
    pol.w_in.copy_(policy_src.w_in)
    if policy_src.d_ctx > 0:
        pol.w_apical.copy_(policy_src.w_apical)
    pol.w_rec.copy_(policy_src.w_rec)
    pol.b_rec.copy_(policy_src.b_rec)
    pol.w_actor_mu.copy_(policy_src.w_actor_mu)
    pol.b_actor_mu.copy_(policy_src.b_actor_mu)
    pol.log_std.copy_(policy_src.log_std)
    pol.w_actor_disc.copy_(policy_src.w_actor_disc)
    pol.b_actor_disc.copy_(policy_src.b_actor_disc)
    pol.w_critic.copy_(policy_src.w_critic)
    pol.b_critic.copy_(policy_src.b_critic)
    pol.pop_mu = policy_src.pop_mu
    pol.pop_sigma = policy_src.pop_sigma
    pol.reset_mask()

    hipp = BatchedHexSSPHippocampus(batch_size=b_eval, device=device, vsp_dim=vc.vsp_dim)
    hipp.reset_mask()
    lmu = BatchedSpikingLmu(batch_size=b_eval, device=device)
    lmu.reset_mask()
    intero = InteroValenceTracker(batch_size=b_eval)
    rng = torch.Generator(device=device).manual_seed(seed)

    ep_returns: list[float] = []
    ep_lens: list[int] = []
    ep_kills: list[float] = []
    ep_clears: list[float] = []
    ep_deaths: list[float] = []
    ep_keys: list[float] = []
    per_map: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    wpn_hist = np.zeros(8, dtype=np.int64)

    cur_ret = np.zeros(b_eval, dtype=np.float64)
    cur_len = np.zeros(b_eval, dtype=np.int64)
    prev_act = torch.zeros((b_eval, N_TOTAL_ACTIONS), device=device)
    prev_rew = torch.zeros((b_eval,), device=device)

    vec_cfg = VecEnvConfig(num_envs=b_eval, num_workers=w_eval, maps=maps, seed=seed)
    with SharedMemoryVecDoomEnv(vec_cfg) as pool:
        obs_rgb, obs_subtic, obs_ego = pool.reset()
        intero.reset_from_ego(obs_ego)
        rgb_t = torch.from_numpy(obs_rgb)
        ego_t = torch.from_numpy(obs_ego).to(device)
        grid, it_vsp, g_fx, g_div = vc.forward_pair_uint8(rgb_t)
        u_lmu = _build_lmu_input(g_fx, g_div, prev_act, hipp.last_cues, ego_t, torch.zeros(b_eval, device=device))
        lmu_feat = lmu.step(u_lmu)
        x_obs = _assemble_policy_obs(grid, lmu_feat, hipp.last_cues, ego_t, prev_act, prev_rew)
        act_t, _, _ = pol.forward_step(x_obs, deterministic=deterministic, update_traces=False, rng=rng)
        prev_act.copy_(act_t)

        while len(ep_returns) < num_episodes:
            act_np = act_t.cpu().numpy()
            obs_rgb, obs_subtic, obs_ego, rew_np, done_np, trunc_np, info_np, _rparts = pool.step(act_np)
            cur_ret += rew_np
            cur_len += 1

            # Record weapon usage histogram
            sel_wpns = np.rint(info_np[:, 6]).astype(np.int64)
            for w in sel_wpns:
                if 0 <= w < 8:
                    wpn_hist[w] += 1

            reset_np = (done_np > 0) | (trunc_np > 0)
            for b in range(b_eval):
                if reset_np[b]:
                    ep_returns.append(float(cur_ret[b]))
                    ep_lens.append(int(cur_len[b]))
                    cleared = float(info_np[b, 0])
                    died = float(info_np[b, 1])
                    kills = float(info_np[b, 2])
                    midx = int(round(float(info_np[b, 5]))) % len(maps)
                    key_mask = int(round(float(info_np[b, 7])))
                    n_keys = float(bin(key_mask).count("1"))
                    ep_clears.append(cleared)
                    ep_deaths.append(died)
                    ep_kills.append(kills)
                    ep_keys.append(n_keys)
                    mname = maps[midx].name
                    per_map[mname]["return"].append(float(cur_ret[b]))
                    per_map[mname]["kills"].append(kills)
                    per_map[mname]["clear"].append(cleared)
                    per_map[mname]["keys"].append(n_keys)
                    per_map[mname]["len"].append(float(cur_len[b]))
                    cur_ret[b] = 0.0
                    cur_len[b] = 0
                    if len(ep_returns) >= num_episodes:
                        break
            if len(ep_returns) >= num_episodes:
                break

            reset_t = torch.from_numpy(reset_np).to(device)
            cont_f = (~reset_t).float()
            hipp.reset_mask(reset_t)
            lmu.reset_mask(reset_t)
            pol.reset_fast_state_mask(reset_t)

            rgb_t = torch.from_numpy(obs_rgb)
            sub_t = torch.from_numpy(obs_subtic).to(device)
            ego_t = torch.from_numpy(obs_ego).to(device)
            r_intero_t = torch.from_numpy(intero.step(obs_ego, reset_np)).to(device)
            ammo_spent_t = torch.from_numpy(intero.last_ammo_spent).to(device)
            grid, it_vsp, g_fx, g_div = vc.forward_pair_uint8(rgb_t)

            dmg_t = (-ego_t[:, 6]).clamp(0.0, 2.0) * cont_f
            cues_t, r_nov_t = hipp.step(
                subtic_motion=sub_t * cont_f.view(-1, 1, 1),
                it_vsp=it_vsp,
                cmd_fwd=prev_act[:, 0] * cont_f,
                cmd_use=prev_act[:, 4] * cont_f,
                damage_signal=dmg_t,
            )
            prev_act = torch.where(reset_t.unsqueeze(1), torch.zeros_like(prev_act), prev_act)
            prev_rew = torch.where(reset_t, torch.zeros_like(r_intero_t), r_intero_t)
            u_lmu = _build_lmu_input(g_fx, g_div, prev_act, cues_t, ego_t, r_nov_t * cont_f, ammo_spent_t)
            lmu_feat = lmu.step(u_lmu)
            x_obs = _assemble_policy_obs(grid, lmu_feat, cues_t, ego_t, prev_act, prev_rew)
            act_t, _, _ = pol.forward_step(x_obs, deterministic=deterministic, update_traces=False, rng=rng)
            prev_act.copy_(act_t)

    wpn_tot = max(int(wpn_hist.sum()), 1)
    summary = {
        "label": label,
        "episodes": len(ep_returns),
        "mean_return": float(np.mean(ep_returns)),
        "std_return": float(np.std(ep_returns)),
        "mean_kills": float(np.mean(ep_kills)),
        "clear_rate": float(np.mean(ep_clears)),
        "death_rate": float(np.mean(ep_deaths)),
        "mean_keys": float(np.mean(ep_keys)),
        "mean_len_steps": float(np.mean(ep_lens)),
        "weapon_pct": {f"W{i}": round(100.0 * float(wpn_hist[i]) / wpn_tot, 1) for i in range(1, 8) if wpn_hist[i] > 0},
        "per_map": {
            mn: {k: round(float(np.mean(v)), 3) for k, v in stats.items()}
            for mn, stats in sorted(per_map.items())
        },
    }
    print(
        f"  [Eval:{label}] eps={summary['episodes']} | ret={summary['mean_return']:+.2f}±{summary['std_return']:.2f} | "
        f"kills={summary['mean_kills']:.2f} | clear={summary['clear_rate']*100:.1f}% | "
        f"keys={summary['mean_keys']:.2f} | len={summary['mean_len_steps']:.0f} | wpn={summary['weapon_pct']}",
        flush=True,
    )
    return summary


@torch.no_grad()
def train_eprop(args: argparse.Namespace) -> None:
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    vc = VisualCortexV7.load(args.vision_weights, device=device)

    # Exact dynamic observation dimension: 45*(C_grid+3) + 48(LMU) + 14(Hipp) + 30(Ego) + 6(prev_act) + 1(prev_rew)
    d_in = vc.grid_flat_dim + LMU_DIM + HIPP_DIM + EGO_DIM + N_TOTAL_ACTIONS + 1
    beta_nov = args.beta_nov if args.beta_nov is not None else _default_beta_nov(args.mode, args.scenario)

    if args.mode == "micro":
        train_maps = build_micro_pool(args.scenario, wad_path=args.wad)
        eval_maps = train_maps
    elif args.mode == "multimap":
        if args.single_map:
            train_maps = build_single_map_pool(
                doom1_wad=args.wad,
                doom_map=args.single_map,
                mid_spawn_prob=args.mid_spawn_prob,
                episode_timeout_tics=args.timeout_tics,
            )
            eval_maps = build_single_map_pool(
                doom1_wad=args.wad,
                doom_map=args.single_map,
                skill_min=2,
                skill_max=2,
                mid_spawn_prob=0.0,
                episode_timeout_tics=args.eval_timeout_tics,
            )
        else:
            d1_maps = (
                tuple(m.strip().lower() for m in args.doom1_maps.split(",") if m.strip())
                if args.doom1_maps
                else None
            )
            f1_maps = (
                tuple(m.strip().lower() for m in args.freedoom1_maps.split(",") if m.strip())
                if args.freedoom1_maps
                else None
            )
            train_maps = build_multimap_train_pool(
                doom1_wad=args.wad,
                include_freedoom1=not args.no_freedoom,
                mid_spawn_prob=args.mid_spawn_prob,
                episode_timeout_tics=args.timeout_tics,
                doom1_maps=d1_maps,
                freedoom1_maps=f1_maps,
            )
            eval_maps = build_heldout_eval_pool(
                doom1_wad=args.wad,
                include_freedoom1=not args.no_freedoom,
                include_e1m8_boss=False,
                episode_timeout_tics=args.eval_timeout_tics,
            )
    elif args.mode == "eval":
        assert args.init_weights is not None, "--mode eval requires --init-weights"
        policy, cg_loaded = EpropActorCritic.load_dsepr001(
            args.init_weights, batch_size=1, device=device, expected_d_in=d_in
        )
        assert cg_loaded == vc.c_grid, f"C_grid mismatch: policy={cg_loaded} vs vision={vc.c_grid}"
        if args.scenario and args.scenario != "multimap":
            ev_maps = build_micro_pool(args.scenario, wad_path=args.wad)
            res = evaluate_policy(
                vc, policy, ev_maps, num_episodes=args.eval_episodes, num_envs=min(args.envs, 16),
                num_workers=min(args.workers, 8), deterministic=not args.stochastic_eval,
                device=device, seed=args.seed + 500, label=args.scenario,
            )
        else:
            seen_maps = build_multimap_train_pool(
                doom1_wad=args.wad, include_freedoom1=False, mid_spawn_prob=0.0, episode_timeout_tics=args.eval_timeout_tics
            )
            # Deduplicate double-weighted DOOM1 maps
            uniq_seen = {m.name: m for m in seen_maps}
            heldout_maps = build_heldout_eval_pool(
                doom1_wad=args.wad, include_freedoom1=not args.no_freedoom, include_e1m8_boss=True,
                episode_timeout_tics=args.eval_timeout_tics,
            )
            res_seen = evaluate_policy(
                vc, policy, list(uniq_seen.values()), num_episodes=args.eval_episodes,
                num_envs=min(args.envs, 12), num_workers=min(args.workers, 6),
                deterministic=not args.stochastic_eval, device=device, seed=args.seed + 500, label="seen_doom1",
            )
            res_held = evaluate_policy(
                vc, policy, heldout_maps, num_episodes=args.eval_episodes,
                num_envs=min(args.envs, 16), num_workers=min(args.workers, 8),
                deterministic=not args.stochastic_eval, device=device, seed=args.seed + 600, label="heldout",
            )
            res = {"seen": res_seen, "heldout": res_held}
        if args.metrics_out:
            Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.metrics_out).write_text(json.dumps(res, indent=2))
        return
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    # Build or load EpropActorCritic
    cfg_pol = EpropConfig(
        d_in=d_in,
        n_lif=args.n_lif,
        n_alif=args.n_alif,
        k_substeps=args.k_substeps,
        tau_a_min=0.30,
        tau_a_max=15.00,
        beta_a=-1.0,
        gamma=args.gamma,
        lambda_pi=args.lambda_pi,
        lambda_v=args.lambda_v,
        lr=args.lr,
        lr_w_crit=args.lr_w_crit,
        lr_b_crit=args.lr_b_crit,
        critic_coef=args.critic_coef,
        entropy_coef=args.entropy_coef,
        reg_rate_coef=args.reg_rate_coef,
        target_rate_hz=args.target_rate_hz,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        popart_beta=args.popart_beta,
        td_rms_beta=args.td_rms_beta,
        init_log_std=args.init_log_std,
        accum_steps=args.accum_steps,
        lr_hidden_mult=args.lr_hidden_mult,
        d_wide=vc.wide_grid_dim,
        d_fov=vc.fovea_dim,
        use_random_feedback=args.random_feedback,
        seed=args.seed,
    )
    if args.init_weights:
        policy, cg_loaded = EpropActorCritic.load_dsepr001(
            args.init_weights, batch_size=args.envs, device=device, expected_d_in=d_in
        )
        assert cg_loaded == vc.c_grid, f"C_grid mismatch: policy={cg_loaded} vs vision={vc.c_grid}"
        # Warm-started policies already know discrete actions: zero weapon_switch floor (never toggle W2->W1!)
        # and ultra-low 0.0005 floor on attack/use (strictly below median idle p_use ~ 0.0037!)
        cfg_pol.p_floor_init = (0.0005, 0.0005, 0.0)
        cfg_pol.p_floor_final = (0.0001, 0.0001, 0.0)
        # Gate F2e: freeze the solved 32-LIF `W2->W3` weapon-switcher sub-pool so pure Stage-B RL can never drift it!
        cfg_pol.freeze_wpn_pool = True
        # Override training hyperparameters cleanly & rebuild pathway column LR multipliers!
        policy.set_config(cfg_pol)
        # Reset teacher-calibrated Critic offset & PopArt stats so RL starts unbiased (`V ~ 0 -> V_student`)!
        policy.reset_critic_for_rl()
        turn_ls = float(args.init_turn_log_std) if args.init_turn_log_std is not None else float(args.init_log_std)
        policy.log_std.copy_(
            torch.tensor([float(args.init_log_std), float(args.init_log_std), turn_ls], device=device)
        )
        policy.set_p_floor(cfg_pol.p_floor_init)
    else:
        policy = EpropActorCritic(cfg_pol, batch_size=args.envs, device=device)
    policy.reset_mask()

    hipp = BatchedHexSSPHippocampus(batch_size=args.envs, device=device, vsp_dim=vc.vsp_dim, seed=args.seed + 3)
    hipp.reset_mask()
    lmu = BatchedSpikingLmu(batch_size=args.envs, device=device)
    lmu.reset_mask()
    intero = InteroValenceTracker(batch_size=args.envs)
    rng = torch.Generator(device=device).manual_seed(args.seed + 17)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_path = out_path.with_name(out_path.stem + "_best" + out_path.suffix)
    snap85_path = out_path.with_name(out_path.stem + "_85pct" + out_path.suffix)

    # Phase 4.3: default 64,000-frame Critic warmup whenever --init-weights is provided!
    c_warmup = args.critic_warmup_frames
    if c_warmup is None:
        c_warmup = 64_000 if args.init_weights else 0
    cur_stage: Optional[int] = args.curriculum_stage
    use_bc_anchor = (args.mode == "multimap" and float(args.bc_anchor_coef) > 0.0)

    print(
        f"[train_eprop] mode={args.mode} scenario={args.single_map or args.scenario} | device={device} | "
        f"B={args.envs} K={args.workers} | D_in={d_in} (C_grid={vc.c_grid}, C_fov={vc.c_fov}) | "
        f"N_rec={policy.n_rec} ({policy.n_lif} LIF + {policy.n_alif} ALIF, beta_a={policy.beta_alif:.2f}) K_sub={policy.k_sub} | "
        f"total_frames={args.total_frames:,} | warmup={c_warmup:,} stage_warmup={args.stage_warmup_frames:,} | "
        f"stage={cur_stage} (auto={args.auto_curriculum}) | gamma={args.gamma} lpi={args.lambda_pi} lv={args.lambda_v} | "
        f"lr={args.lr} ent={args.entropy_coef} beta_nov={beta_nov} bc={args.bc_anchor_coef}",
        flush=True,
    )

    total_steps = max(1, (args.total_frames + args.envs - 1) // args.envs)
    warmup_steps = c_warmup // max(args.envs, 1)
    obs_calib_steps = 0 if args.init_weights else min(150, max(30, total_steps // 20))
    # Jointly warm up Critic & PopArt during initial obs calibration so Actor never sees uncalibrated V=0!
    warmup_steps = max(warmup_steps, obs_calib_steps)
    warmup_max_step = warmup_steps * 2 if args.init_weights else warmup_steps
    initial_warmup_done = (warmup_steps == 0)
    actor_unfreeze_step = 0
    stage_warmup_min_step = 0
    stage_warmup_max_step = 0
    saved_75pct = False

    vec_cfg = VecEnvConfig(
        num_envs=args.envs,
        num_workers=args.workers,
        maps=train_maps,
        seed=args.seed,
        use_smooth_cmd=not args.no_smooth_cmd,
        compute_teacher_actions=use_bc_anchor,
        curriculum_stage=cur_stage,
    )

    ep_ret_win: deque[float] = deque(maxlen=100)
    ep_ext_win: deque[float] = deque(maxlen=100)
    ep_kill_win: deque[float] = deque(maxlen=100)
    ep_clear_win: deque[float] = deque(maxlen=100)
    ep_key_win: deque[float] = deque(maxlen=100)
    ep_len_win: deque[int] = deque(maxlen=100)
    cur_ret = np.zeros(args.envs, dtype=np.float64)
    cur_ext = np.zeros(args.envs, dtype=np.float64)
    cur_len = np.zeros(args.envs, dtype=np.int64)
    rparts_acc = np.zeros(7, dtype=np.float64)  # [r_nov, combat, surv, pickup, key, exit, liv_waste]
    wpn_hist = np.zeros(8, dtype=np.int64)
    history: list[dict[str, object]] = []
    best_score = -1e18
    best_eval_score = -1e18

    prev_act = torch.zeros((args.envs, N_TOTAL_ACTIONS), device=device)
    prev_rew = torch.zeros((args.envs,), device=device)
    prev_td = torch.zeros((args.envs,), device=device)

    t_start = time.perf_counter()
    t_log = t_start
    frames_since_log = 0

    with SharedMemoryVecDoomEnv(vec_cfg) as pool:
        assert not any(pool.worker_had_torch), f"torch leaked into worker: {pool.worker_had_torch}"
        obs_rgb, obs_subtic, obs_ego = pool.reset()
        intero.reset_from_ego(obs_ego)
        stage_start_frames = 0
        stage_clear_win: deque[float] = deque(maxlen=60)

        # Initial step t = 0: forward_step with commit_slow=True to populate E_pi(0), E_V(0), last_value(0)
        rgb_t = torch.from_numpy(obs_rgb)
        ego_t = torch.from_numpy(obs_ego).to(device)
        grid, it_vsp, g_fx, g_div = vc.forward_pair_uint8(rgb_t)
        u_lmu = _build_lmu_input(g_fx, g_div, prev_act, hipp.last_cues, ego_t, torch.zeros(args.envs, device=device))
        lmu_feat = lmu.step(u_lmu)
        x_obs = _assemble_policy_obs(grid, lmu_feat, hipp.last_cues, ego_t, prev_act, prev_rew)
        if obs_calib_steps > 0:
            policy.update_obs_stats(x_obs)
        act_t, _, _ = policy.forward_step(x_obs, deterministic=False, update_traces=True, commit_slow=True, rng=rng)
        prev_act.copy_(act_t)

        for step_i in range(1, total_steps + 1):
            act_np = act_t.cpu().numpy()
            obs_rgb, obs_subtic, obs_ego, rew_ext_np, done_np, trunc_np, info_np, rparts_np = pool.step(act_np)
            t_act_nxt = (
                torch.from_numpy(pool.teacher_actions.copy()).to(device)
                if (use_bc_anchor and pool.teacher_actions is not None)
                else None
            )

            reset_np = (done_np > 0) | (trunc_np > 0)
            reset_t = torch.from_numpy(reset_np).to(device)
            done_t = torch.from_numpy(done_np).to(device)
            trunc_t = torch.from_numpy(trunc_np).to(device)
            cont_f = (~reset_t).float()

            # 1. Reset fast episode states for finished envs BEFORE stepping s_{t+1} (slow E_pi/E_V stay intact!)
            hipp.reset_mask(reset_t)
            lmu.reset_mask(reset_t)
            policy.reset_fast_state_mask(reset_t)

            # 2. Forward frozen DSWGT007/008 Visual Cortex on exact 1-tic pair `[sub_tic 2, sub_tic 3]`
            rgb_t = torch.from_numpy(obs_rgb)
            sub_t = torch.from_numpy(obs_subtic).to(device)
            ego_t = torch.from_numpy(obs_ego).to(device)
            rew_ext_t = torch.from_numpy(rew_ext_np).to(device)
            r_intero_t = torch.from_numpy(intero.step(obs_ego, reset_np)).to(device)
            ammo_spent_t = torch.from_numpy(intero.last_ammo_spent).to(device)
            grid_nxt, it_vsp_nxt, g_fx_nxt, g_div_nxt = vc.forward_pair_uint8(rgb_t)

            # 3. Advance zero-GPS HexSSP Hippocampus (`v4`: non-inverted 5-topology wavefront + M_unresolved_door!)
            dmg_t = (-ego_t[:, 6]).clamp(0.0, 2.0) * cont_f
            cues_nxt, r_nov_raw = hipp.step(
                subtic_motion=sub_t * cont_f.view(-1, 1, 1),
                it_vsp=it_vsp_nxt,
                cmd_fwd=prev_act[:, 0] * cont_f,
                cmd_use=prev_act[:, 4] * cont_f,
                damage_signal=dmg_t,
            )
            if args.mode == "multimap":
                # Non-farmable thresholded novelty: <= +0.00325 < |r_living|=0.0035, 0.0 on Room-1 pacing!
                r_nov_t = (beta_nov * (r_nov_raw - 0.35).clamp(min=0.0)) * cont_f
            else:
                r_nov_t = (beta_nov * r_nov_raw) * cont_f
            r_total_t = rew_ext_t + r_nov_t

            # 4. Track episodic & component telemetry
            r_nov_np = r_nov_t.cpu().numpy()
            r_tot_np = rew_ext_np + r_nov_np
            cur_ret += r_tot_np
            cur_ext += rew_ext_np
            cur_len += 1
            rparts_acc[0] += float(r_nov_np.sum())
            rparts_acc[1:] += rparts_np.sum(axis=0)
            sel_wpns = np.rint(info_np[:, 6]).astype(np.int64)
            for w in sel_wpns:
                if 0 <= w < 8:
                    wpn_hist[w] += 1
            for b in np.nonzero(reset_np)[0]:
                ep_ret_win.append(float(cur_ret[b]))
                ep_ext_win.append(float(cur_ext[b]))
                ep_len_win.append(int(cur_len[b]))
                clr_f = float(info_np[b, 0])
                ep_clear_win.append(clr_f)
                stage_clear_win.append(clr_f)
                ep_kill_win.append(float(info_np[b, 2]))
                ep_key_win.append(float(bin(int(round(float(info_np[b, 7])))).count("1")))
                cur_ret[b] = 0.0
                cur_ext[b] = 0.0
                cur_len[b] = 0

            # 5. Advance 8-ch ZOH Spiking LMU & assemble `x_{t+1}` using pure zero-GPS `r_intero` (`R3-2`)
            prev_act_for_obs = torch.where(reset_t.unsqueeze(1), torch.zeros_like(prev_act), prev_act)
            prev_rew_for_obs = torch.where(reset_t, torch.zeros_like(r_intero_t), r_intero_t)
            u_lmu_nxt = _build_lmu_input(g_fx_nxt, g_div_nxt, prev_act_for_obs, cues_nxt, ego_t, r_nov_raw * cont_f, ammo_spent_t)
            lmu_nxt = lmu.step(u_lmu_nxt)
            grid_obs = grid_nxt
            if args.vis_spike_noise > 0.0:
                grid_obs = grid_nxt + torch.randn_like(grid_nxt) * float(args.vis_spike_noise)
            x_nxt = _assemble_policy_obs(grid_obs, lmu_nxt, cues_nxt, ego_t, prev_act_for_obs, prev_rew_for_obs)
            if step_i <= obs_calib_steps:
                policy.update_obs_stats(x_nxt)

            # 6. Phase 1 of online TD(lambda): cosine-anneal one-sided `p_floor` (`R3-5`) & peek `V(s_{t+1})`
            frac = float(step_i) / float(total_steps)
            cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
            pf_cur = (
                cfg_pol.p_floor_final[0] + (cfg_pol.p_floor_init[0] - cfg_pol.p_floor_final[0]) * cos_w,
                cfg_pol.p_floor_final[1] + (cfg_pol.p_floor_init[1] - cfg_pol.p_floor_final[1]) * cos_w,
                cfg_pol.p_floor_final[2] + (cfg_pol.p_floor_init[2] - cfg_pol.p_floor_final[2]) * cos_w,
            )
            policy.set_p_floor(pf_cur)
            act_nxt, v_nxt, aux_nxt = policy.forward_step(
                x_nxt, deterministic=False, update_traces=True, commit_slow=False, rng=rng
            )

            # 7. Phase 2 of online TD(lambda): convergence-gated Critic warmup (`|td_bias|/(1-gamma) < 0.50`)!
            v_bias_est = abs(policy.td_bias_ema) / max(1.0 - policy.cfg.gamma, 1e-4)
            if not initial_warmup_done:
                if step_i > warmup_steps and (v_bias_est < 0.50 or step_i > warmup_max_step):
                    initial_warmup_done = True
                    actor_unfreeze_step = step_i
                    print(
                        f"  >>> [Critic Warmup Done] step={step_i} ({step_i * args.envs:,}f) | "
                        f"V={float(policy.last_value.mean().item()):+.2f} td_bias={policy.td_bias_ema:+.4f} "
                        f"(est_dV={v_bias_est:.2f})",
                        flush=True,
                    )
            if stage_warmup_max_step > 0 and step_i > stage_warmup_min_step:
                if v_bias_est < 0.50 or step_i > stage_warmup_max_step:
                    stage_warmup_min_step = 0
                    stage_warmup_max_step = 0
            freeze_actor = (not initial_warmup_done) or (step_i <= stage_warmup_max_step)
            lr_scale = cos_w * 0.70 + 0.30 if args.cosine_lr else 1.0
            # Post-warmup annealed DAPG teacher anchor (v5.1): decays `bc_init -> 0.010` over `0..50%`,
            # holds `0.010` drift-guard floor over `50..85%` (combat/slime/exit TD dominates 50:1 while
            # blocking quiet-corridor USE drift!), saves `_85pct`, then decays `0.010 -> 0.0` over `85..100%`.
            if use_bc_anchor:
                bc_init = float(args.bc_anchor_coef)
                bc_floor = min(0.010, bc_init)
                if not initial_warmup_done:
                    cur_bc = bc_init
                else:
                    post_tot = max(1, total_steps - actor_unfreeze_step)
                    post_frac = float(step_i - actor_unfreeze_step) / float(post_tot)
                    if post_frac < 0.50:
                        cur_bc = bc_init - (bc_init - bc_floor) * (post_frac / 0.50)
                    elif post_frac < 0.85:
                        cur_bc = bc_floor
                    else:
                        if not saved_75pct:
                            policy.save_dsepr001(snap85_path, c_grid=vc.c_grid)
                            saved_75pct = True
                            print(
                                f"  >>> [BC Anchor 85% Floor Snapshot] Saved -> {snap85_path} (final 15% anneal -> 0.0)",
                                flush=True,
                            )
                        cur_bc = bc_floor * max(0.0, 1.0 - (post_frac - 0.85) / 0.15)
            else:
                cur_bc = 0.0

            # Compute unnormalized TD error for next step's positive-only M_salient beacon
            v_boot_hipp = torch.where(
                done_t > 0,
                torch.zeros_like(v_nxt),
                torch.where(trunc_t > 0, policy.last_value, v_nxt),
            )
            prev_td.copy_(r_total_t + policy.cfg.gamma * v_boot_hipp - policy.last_value)
            prev_td.mul_(cont_f)

            td_stats = policy.apply_td_update(
                rewards=r_total_t,
                v_next=v_nxt,
                dones=done_t,
                truncs=trunc_t,
                freeze_actor=freeze_actor,
                lr_scale=lr_scale,
                bc_anchor_coef=cur_bc,
                bc_target_actions=t_act_nxt,
                bc_mu_pred=aux_nxt["mu"],
                bc_disc_probs=aux_nxt["disc_probs"],
            )

            # 8. Clear slow traces for finished episodes, then commit step `t+1`'s traces!
            policy.reset_slow_traces_mask(reset_t)
            policy.commit_slow_traces()

            act_t = act_nxt
            prev_act.copy_(act_nxt)
            prev_rew.copy_(prev_rew_for_obs)
            frames_since_log += args.envs

            # Periodic logging
            if step_i % args.log_every == 0 or step_i == total_steps:
                now = time.perf_counter()
                dt_log = max(now - t_log, 1e-6)
                pol_fps = frames_since_log / dt_log
                tic_fps = pol_fps * FRAME_SKIP
                frames_done = step_i * args.envs
                n_ep = len(ep_ret_win)
                m_ret = float(np.mean(ep_ret_win)) if n_ep else 0.0
                m_ext = float(np.mean(ep_ext_win)) if n_ep else 0.0
                m_kill = float(np.mean(ep_kill_win)) if n_ep else 0.0
                m_clr = float(np.mean(ep_clear_win)) * 100.0 if n_ep else 0.0
                m_key = float(np.mean(ep_key_win)) if n_ep else 0.0
                m_len = float(np.mean(ep_len_win)) if n_ep else 0.0
                rp_step = rparts_acc / max(float(frames_since_log), 1.0)
                wpn_tot = max(int(wpn_hist.sum()), 1)
                wpn_str = ",".join(
                    f"W{i}:{100.0 * wpn_hist[i] / wpn_tot:.0f}%" for i in range(1, 8) if wpn_hist[i] > 0
                )
                stage_str = f"S{cur_stage} " if cur_stage is not None else ""
                gv_ratio = td_stats["g_v_hid"] / max(td_stats["g_pi_hid"], 1e-6)
                bc_tag = f" bc={cur_bc:.3f}" if use_bc_anchor else ""
                frz_tag = " [CRIT-WARM]" if freeze_actor else ""
                print(
                    f"[{stage_str}{frames_done:>9,}/{args.total_frames:,}] {pol_fps:5.0f} pFPS ({tic_fps:5.0f} tFPS) | "
                    f"ret={m_ret:+6.2f} (ext={m_ext:+6.2f}) | kills={m_kill:4.2f} clr={m_clr:4.1f}% "
                    f"keys={m_key:.2f} len={m_len:4.0f} | "
                    f"V={td_stats['v_mean']:+5.2f} popS={td_stats['pop_sigma']:4.2f} "
                    f"td={td_stats['td_abs']:4.2f} gV/Pi={gv_ratio:4.2f} Hz={td_stats['mean_hz']:4.1f} std={td_stats['std_mean']:.2f}{bc_tag}{frz_tag} | "
                    f"r=[nov:{rp_step[0]:+.3f} cmb:{rp_step[1]:+.3f} srv:{rp_step[2]:+.3f} "
                    f"pck:{rp_step[3]:+.3f} key:{rp_step[4]:+.3f} ex:{rp_step[5]:+.3f}] | {wpn_str}",
                    flush=True,
                )
                # Phase 4.4 / v3.2 automatic geodesic reverse-curriculum progression (0 -> 1 -> 2 -> 3)
                # Strictly guarded against premature promotion & triggers 48k-frame Critic re-warmup (`R4-3`)!
                if (
                    args.auto_curriculum
                    and cur_stage is not None
                    and cur_stage < 3
                    and not freeze_actor
                    and (frames_done - stage_start_frames) >= args.min_stage_frames
                ):
                    st_clr = float(np.mean(stage_clear_win)) if len(stage_clear_win) >= 24 else 0.0
                    max_st_f = args.max_stage_frames
                    if st_clr >= args.stage_advance_clear or (
                        max_st_f > 0 and (frames_done - stage_start_frames) >= max_st_f
                    ):
                        old_s = cur_stage
                        stage_snap = out_path.with_name(out_path.stem + f"_s{old_s}" + out_path.suffix)
                        policy.save_dsepr001(stage_snap, c_grid=vc.c_grid)
                        cur_stage += 1
                        pool.set_curriculum_stage(cur_stage)
                        # Immediately reset ALL 64 envs + recurrent/hipp/LMU states onto pure new-stage spawns
                        # so `stage_warmup` calibrates Critic V with ZERO in-flight previous-stage bleed!
                        obs_rgb, obs_subtic, obs_ego = pool.reset()
                        intero.reset_from_ego(obs_ego)
                        hipp.reset_mask()
                        lmu.reset_mask()
                        policy.reset_mask()
                        policy.td_bias_ema = 0.0
                        prev_act.zero_()
                        prev_rew.zero_()
                        prev_td.zero_()
                        cur_ret.fill(0.0)
                        cur_ext.fill(0.0)
                        cur_len.fill(0)
                        rgb_t = torch.from_numpy(obs_rgb)
                        ego_t = torch.from_numpy(obs_ego).to(device)
                        grid, it_vsp, g_fx, g_div = vc.forward_pair_uint8(rgb_t)
                        u_lmu = _build_lmu_input(
                            g_fx, g_div, prev_act, hipp.last_cues, ego_t, torch.zeros(args.envs, device=device)
                        )
                        lmu_feat = lmu.step(u_lmu)
                        x_obs = _assemble_policy_obs(grid, lmu_feat, hipp.last_cues, ego_t, prev_act, prev_rew)
                        act_t, _, _ = policy.forward_step(
                            x_obs, deterministic=False, update_traces=True, commit_slow=True, rng=rng
                        )
                        prev_act.copy_(act_t)
                        stage_clear_win.clear()
                        ep_ret_win.clear()
                        ep_ext_win.clear()
                        ep_clear_win.clear()
                        ep_kill_win.clear()
                        ep_key_win.clear()
                        ep_len_win.clear()
                        stage_start_frames = frames_done
                        best_score = -1e18
                        if args.stage_warmup_frames > 0:
                            sw_steps = max(args.stage_warmup_frames // max(args.envs, 1), 500)
                            stage_warmup_min_step = step_i + sw_steps
                            stage_warmup_max_step = step_i + 2 * sw_steps
                        print(
                            f"  >>> [Curriculum Advance] Stage {old_s} -> Stage {cur_stage} at {frames_done:,} frames "
                            f"(saved {stage_snap}, rolling clear={st_clr*100:.1f}%, Critic re-warmup={args.stage_warmup_frames:,}f)",
                            flush=True,
                        )
                history.append(
                    {
                        "frames": frames_done,
                        "policy_fps": round(pol_fps, 1),
                        "mean_ret": round(m_ret, 3),
                        "mean_ext": round(m_ext, 3),
                        "mean_kills": round(m_kill, 3),
                        "clear_pct": round(m_clr, 2),
                        "mean_keys": round(m_key, 3),
                        "mean_len": round(m_len, 1),
                        "mean_hz": round(td_stats["mean_hz"], 2),
                        "pop_sigma": round(td_stats["pop_sigma"], 3),
                        "v_mean": round(td_stats["v_mean"], 3),
                        "g_v_over_pi": round(gv_ratio, 3),
                    }
                )
                best_min_frames = max(
                    96_000,
                    (args.stage_warmup_frames if stage_start_frames > 0 else c_warmup) + 32_000,
                )
                if (
                    args.eval_every == 0
                    and (cur_stage is None or cur_stage >= 3)
                    and len(ep_ret_win) >= 64
                    and (frames_done - stage_start_frames) >= best_min_frames
                    and (not freeze_actor)
                    and m_ext > best_score
                ):
                    best_score = m_ext
                    policy.save_dsepr001(best_path, c_grid=vc.c_grid)
                t_log = now
                frames_since_log = 0
                rparts_acc.fill(0.0)
                wpn_hist.fill(0)

            # Periodic checkpoint save
            if args.save_every > 0 and step_i % args.save_every == 0:
                policy.save_dsepr001(out_path, c_grid=vc.c_grid)

            # Periodic deterministic evaluation (separate `best_eval_score` from training `best_score`!)
            if args.eval_every > 0 and step_i % args.eval_every == 0:
                ev = evaluate_policy(
                    vc, policy, eval_maps, num_episodes=args.eval_episodes,
                    num_envs=min(12, len(eval_maps) * 2), num_workers=min(6, args.workers),
                    deterministic=not args.stochastic_eval, device=device,
                    seed=args.seed + step_i, label=f"step_{step_i * args.envs}",
                )
                if float(ev["mean_return"]) > best_eval_score:
                    best_eval_score = float(ev["mean_return"])
                    policy.save_dsepr001(best_path, c_grid=vc.c_grid)

    policy.save_dsepr001(out_path, c_grid=vc.c_grid)
    elapsed_tot = time.perf_counter() - t_start
    print(
        f"[train_eprop DONE] {total_steps * args.envs:,} frames in {elapsed_tot:.1f}s | "
        f"saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )

    # Final post-training evaluation (evaluate final AND best checkpoint if saved!)
    final_eval = None
    best_eval = None
    if args.eval_episodes > 0:
        final_eval = evaluate_policy(
            vc, policy, eval_maps, num_episodes=args.eval_episodes,
            num_envs=min(16, max(len(eval_maps), 8)), num_workers=min(8, args.workers),
            deterministic=not args.stochastic_eval, device=device,
            seed=args.seed + 99999, label=f"final_{args.scenario if args.mode == 'micro' else 'heldout'}",
        )
        if best_path.exists():
            pol_best, _ = EpropActorCritic.load_dsepr001(best_path, batch_size=1, device=device)
            best_eval = evaluate_policy(
                vc, pol_best, eval_maps, num_episodes=args.eval_episodes,
                num_envs=min(16, max(len(eval_maps), 8)), num_workers=min(8, args.workers),
                deterministic=not args.stochastic_eval, device=device,
                seed=args.seed + 99999, label=f"best_{args.scenario if args.mode == 'micro' else 'heldout'}",
            )

    if args.metrics_out:
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_out).write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "scenario": args.scenario,
                    "total_frames": total_steps * args.envs,
                    "elapsed_sec": round(elapsed_tot, 1),
                    "c_grid": vc.c_grid,
                    "d_in": d_in,
                    "history": history,
                    "final_eval": final_eval,
                    "best_eval": best_eval,
                },
                indent=2,
            )
        )


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Parallel Zero-Backprop e-prop Spiking RL Trainer")
    p.add_argument("--mode", choices=["micro", "multimap", "eval"], default="micro")
    p.add_argument("--scenario", type=str, default="basic")
    p.add_argument("--wad", type=str, default="wads/DOOM1.WAD")
    p.add_argument("--vision-weights", type=str, default="outputs/dswgt008_multimap.dsweights")
    p.add_argument("--init-weights", type=str, default=None)
    p.add_argument("--output", type=str, default="outputs/eprop_policy.dsepr001")
    p.add_argument("--metrics-out", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--total-frames", type=int, default=200_000)
    p.add_argument("--critic-warmup-frames", type=int, default=None)
    p.add_argument("--stage-warmup-frames", type=int, default=48_000)
    p.add_argument("--bc-anchor-coef", type=float, default=0.0, help="Optional annealed DAPG teacher anchor (0.12->0.0 at 75%%)")
    p.add_argument("--mid-spawn-prob", type=float, default=0.35)
    p.add_argument("--curriculum-stage", type=int, default=None, help="Geodesic reverse-curriculum stage 0..3")
    p.add_argument("--auto-curriculum", action="store_true", help="Auto-advance stage 0->1->2->3 at >=60% clear")
    p.add_argument("--stage-advance-clear", type=float, default=0.60)
    p.add_argument("--min-stage-frames", type=int, default=160_000)
    p.add_argument("--max-stage-frames", type=int, default=0, help="Optional cap per stage (0 = no cap)")
    p.add_argument("--single-map", type=str, default=None, help="Single DOOM1 map (e.g. e1m1 for Gate 4.4)")
    p.add_argument("--doom1-maps", type=str, default=None, help="Comma-separated DOOM1 train maps override")
    p.add_argument("--freedoom1-maps", type=str, default=None, help="Comma-separated freedoom1 train maps override")
    p.add_argument("--timeout-tics", type=int, default=8400)
    p.add_argument("--eval-timeout-tics", type=int, default=14000)
    p.add_argument("--no-freedoom", action="store_true")
    p.add_argument("--no-smooth-cmd", action="store_true")
    p.add_argument("--n-lif", type=int, default=384)
    p.add_argument("--n-alif", type=int, default=384)
    p.add_argument("--k-substeps", type=int, default=12)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lambda-pi", type=float, default=0.82)
    p.add_argument("--lambda-v", type=float, default=0.92)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--lr-w-crit", type=float, default=3.0e-4)
    p.add_argument("--lr-b-crit", type=float, default=3.0e-3)
    p.add_argument("--critic-coef", type=float, default=0.08)
    p.add_argument("--entropy-coef", type=float, default=0.015)
    p.add_argument("--reg-rate-coef", type=float, default=0.08)
    p.add_argument("--target-rate-hz", type=float, default=10.0)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--max-grad-norm", type=float, default=2.0)
    p.add_argument("--popart-beta", type=float, default=0.002)
    p.add_argument("--td-rms-beta", type=float, default=0.01)
    p.add_argument("--init-log-std", type=float, default=-1.25)
    p.add_argument("--init-turn-log-std", type=float, default=None, help="Optional tighter turn log_std on --init-weights")
    p.add_argument("--accum-steps", type=int, default=4)
    p.add_argument("--lr-hidden-mult", type=float, default=0.35)
    p.add_argument("--beta-nov", type=float, default=None)
    p.add_argument("--vis-spike-noise", type=float, default=0.0, help="Optional Gaussian noise on visual features during RL for spiking robustness")
    p.add_argument("--cosine-lr", action="store_true")
    p.add_argument("--random-feedback", action="store_true")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=24)
    p.add_argument("--stochastic-eval", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    return p


if __name__ == "__main__":
    train_eprop(build_argparser().parse_args())
