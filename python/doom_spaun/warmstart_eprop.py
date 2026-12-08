"""100% Zero-Backprop Forward-in-Time Supervised `e-prop` Warm-Start (`warmstart_eprop.py`).

Phase 4.3 (`R3-2`, `R3-3`, `R3-5`):
  - Runs the EXACT same zero-GPS spiking brain pipeline (`DSWGT008` + `BatchedHexSSPHippocampus` +
    `BatchedSpikingLmu` + `EpropActorCritic`) across verified `DOOM1.WAD` + `freedoom1.wad` maps
    (or `--single-map e1m1` for Gate 4.4 fast sanity validation) at `B = 64`.
  - Mirrors `train_eprop.py`'s exact 2-phase online trace loop (`commit_slow=True` on `t=0`; each
    step: `pool.step` -> `reset_fast_state_mask(reset_t)` -> `forward_step(x_{t+1}, commit_slow=False)`
    -> `apply_critic_only_td_update(r_total_t, v_nxt, done_t, trunc_t)` -> `apply_supervised_update`
    -> `reset_slow_traces_mask(reset_t)` -> `commit_slow_traces()`), calibrating PopArt + Critic
    online without polluting supervised Actor/hidden weights!
  - Uses low-noise student execution (`deterministic=True`: `tanh(mu)` + un-noised `if_accum`)
    during DAgger rollouts (`p_teacher` annealing `0.85 -> 0.35`) so student steps never jitter off
    doors or slam rising doors shut!
  - Uses unified pure zero-GPS `r_intero` (`InteroValenceTracker`) in `x_obs[D_in-1]` and
    `hippocampus.step(..., r_ext=r_intero)`, matching live Rust `DoomSpaunBrain` bit-for-bit!
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from doom_spaun.batched_hipp import BatchedHexSSPHippocampus, HIPP_DIM
from doom_spaun.eprop_policy import (
    BatchedSpikingLmu,
    EpropActorCritic,
    EpropConfig,
    LMU_DIM,
    N_TOTAL_ACTIONS,
)
from doom_spaun.train_eprop import _assemble_policy_obs, _build_lmu_input, evaluate_policy
from doom_spaun.vec_env import (
    EGO_DIM,
    FRAME_SKIP,
    InteroValenceTracker,
    SharedMemoryVecDoomEnv,
    VecEnvConfig,
    build_heldout_eval_pool,
    build_multimap_train_pool,
    build_single_map_pool,
)
from doom_spaun.vision_v7_train import VisualCortexV7


@torch.no_grad()
def run_warmstart(args: argparse.Namespace) -> None:
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    vc = VisualCortexV7.load(args.vision_weights, device=device)
    d_in = vc.grid_flat_dim + LMU_DIM + HIPP_DIM + EGO_DIM + N_TOTAL_ACTIONS + 1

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
        d1_maps = tuple(m.strip().lower() for m in args.doom1_maps.split(",") if m.strip()) if args.doom1_maps else None
        f1_maps = tuple(m.strip().lower() for m in args.freedoom1_maps.split(",") if m.strip()) if args.freedoom1_maps else None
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

    cfg_pol = EpropConfig(
        d_in=d_in,
        n_lif=args.n_lif,
        n_alif=args.n_alif,
        k_substeps=args.k_substeps,
        tau_a_min=0.30,
        tau_a_max=15.00,
        beta_a=-1.0,
        gamma=args.gamma,
        lambda_pi=0.82,
        lambda_v=0.92,
        lr=args.lr,
        lr_hidden_mult=args.lr_hidden_mult,
        accum_steps=args.accum_steps,
        reg_rate_coef=0.08,
        weight_decay=1e-4,
        max_grad_norm=2.0,
        init_log_std=-1.25,
        log_std_min=-2.5,
        d_wide=vc.wide_grid_dim,
        d_fov=vc.fovea_dim,
        seed=args.seed,
    )
    total_steps = max(1, (args.total_frames + args.envs - 1) // args.envs)
    if args.init_weights:
        policy, cg_loaded = EpropActorCritic.load_dsepr001(
            args.init_weights, batch_size=args.envs, device=device, expected_d_in=d_in
        )
        assert cg_loaded == vc.c_grid, f"C_grid mismatch: policy={cg_loaded} vs vision={vc.c_grid}"
        policy.set_config(cfg_pol)
        policy.reset_mask()
        obs_calib_steps = 0
    else:
        policy = EpropActorCritic(cfg_pol, batch_size=args.envs, device=device)
        policy.reset_mask()
        # ~400 steps (~45s) across multi-map rollouts so keys, weapons, & steady-state LMU/Hipp calibrate cleanly!
        obs_calib_steps = min(400, max(60, total_steps // 10))

    hipp = BatchedHexSSPHippocampus(batch_size=args.envs, device=device, vsp_dim=vc.vsp_dim, seed=args.seed + 3)
    hipp.reset_mask()
    lmu = BatchedSpikingLmu(batch_size=args.envs, device=device)
    lmu.reset_mask()
    intero = InteroValenceTracker(batch_size=args.envs)
    rng = torch.Generator(device=device).manual_seed(args.seed + 19)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[warmstart_eprop] ZERO-BACKPROP Supervised e-prop + Unbiased PopArt Critic (`v4`) | "
        f"device={device} | B={args.envs} K={args.workers} | D_in={d_in} (C_grid={vc.c_grid}, C_fov={vc.c_fov}) | "
        f"total_frames={args.total_frames:,} | lr={args.lr} accum={args.accum_steps} gamma={args.gamma} | "
        f"p_teacher={args.p_teacher_start:.2f}->{args.p_teacher_end:.2f} "
        f"(chunk={args.dagger_chunk_steps}, ep_dagger={args.episode_dagger}) | "
        f"obs_calib={obs_calib_steps} | stage={args.curriculum_stage}",
        flush=True,
    )

    vec_cfg = VecEnvConfig(
        num_envs=args.envs,
        num_workers=args.workers,
        maps=train_maps,
        seed=args.seed,
        use_smooth_cmd=True,
        compute_teacher_actions=True,
        curriculum_stage=args.curriculum_stage,
    )

    ep_ret_win: deque[float] = deque(maxlen=100)
    ep_kill_win: deque[float] = deque(maxlen=100)
    ep_clear_win: deque[float] = deque(maxlen=100)
    ep_key_win: deque[float] = deque(maxlen=100)
    cur_ret = np.zeros(args.envs, dtype=np.float64)
    cont_mse_acc = 0.0
    disc_bce_acc = 0.0
    loss_cnt = 0
    # Pillar-D falsifier: online Pearson correlation between teacher turn & HexSSP frontier_sin (`cues[:, 3]`)
    tf_n = 0
    tf_sx = 0.0
    tf_sy = 0.0
    tf_sxx = 0.0
    tf_syy = 0.0
    tf_sxy = 0.0
    # Training-only episode-level fovea lighting/palette DC jitter (`N(0, 0.10^2)` on appearance chs `0..c_fov-1`)
    fov_jitter = (
        torch.randn((args.envs, 1, vc.c_fov), generator=rng, device=device) * 0.10
        if vc.fovea_dim > 0 and vc.c_fov > 0
        else None
    )
    last_crit = {"v_mean": 0.0, "pop_sigma": 1.0, "td_abs": 0.0}

    prev_act = torch.zeros((args.envs, N_TOTAL_ACTIONS), device=device)
    prev_rew = torch.zeros((args.envs,), device=device)
    prev_td = torch.zeros((args.envs,), device=device)
    t_start = time.perf_counter()
    t_log = t_start
    frames_since_log = 0

    with SharedMemoryVecDoomEnv(vec_cfg) as pool:
        assert not any(pool.worker_had_torch), f"torch leaked into worker: {pool.worker_had_torch}"
        assert pool.teacher_actions is not None
        obs_rgb, obs_subtic, obs_ego = pool.reset()
        intero.reset_from_ego(obs_ego)
        t_act_t = torch.from_numpy(pool.teacher_actions.copy()).to(device)

        # Step t = 0: populate initial E_out_critic & last_value (`commit_slow=True`, matching train_eprop.py!)
        rgb_t = torch.from_numpy(obs_rgb)
        ego_t = torch.from_numpy(obs_ego).to(device)
        grid, it_vsp, g_fx, g_div = vc.forward_pair_uint8(rgb_t)
        u_lmu = _build_lmu_input(g_fx, g_div, prev_act, hipp.last_cues, ego_t, torch.zeros(args.envs, device=device))
        lmu_feat = lmu.step(u_lmu)
        x_obs = _assemble_policy_obs(grid, lmu_feat, hipp.last_cues, ego_t, prev_act, prev_rew)
        if obs_calib_steps > 0:
            policy.update_obs_stats(x_obs)
        # Low-noise student execution (`deterministic=True`: tanh(mu) + un-noised if_accum — R3-3!)
        act_pol, _, _aux = policy.forward_step(
            x_obs, deterministic=True, update_traces=True, commit_slow=True, rng=rng
        )
        env_use_teach = torch.rand((args.envs, 1), generator=rng, device=device) < args.p_teacher_start
        chunk_k = max(1, int(args.dagger_chunk_steps))
        # Stagger initial chunk countdowns across envs so all 64 envs never switch teacher/student in lockstep!
        chunk_rem = torch.randint(1, chunk_k + 1, (args.envs,), generator=rng, device=device)

        for step_i in range(1, total_steps + 1):
            frac = float(step_i) / float(total_steps)
            # Plateau p_teach at p_teacher_start for first 20% before linear anneal -> prevents premature DAgger collapse!
            anneal_frac = max(0.0, (frac - 0.20) / 0.80)
            p_teach = args.p_teacher_start + (args.p_teacher_end - args.p_teacher_start) * anneal_frac
            lr_scale = 0.5 * (1.0 + math.cos(math.pi * frac)) * 0.80 + 0.20

            # DAgger mixture: episode-level, chunked (v4 default K=12 -> breaks 114ms efference leakage!), or per-step
            if args.episode_dagger:
                use_teach = env_use_teach
            elif chunk_k > 1:
                use_teach = env_use_teach
                chunk_rem.sub_(1)
                expired = chunk_rem <= 0
                if bool(expired.any().item()):
                    new_draw = torch.rand((args.envs, 1), generator=rng, device=device) < p_teach
                    env_use_teach = torch.where(expired.unsqueeze(1), new_draw, env_use_teach)
                    lo_k = max(1, (chunk_k * 2) // 3)
                    hi_k = max(lo_k + 1, (chunk_k * 4) // 3 + 1)
                    new_rem = torch.randint(lo_k, hi_k, (args.envs,), generator=rng, device=device)
                    chunk_rem = torch.where(expired, new_rem, chunk_rem)
            else:
                use_teach = (torch.rand((args.envs, 1), generator=rng, device=device) < p_teach)
            exec_act = torch.where(use_teach, t_act_t, act_pol)
            obs_rgb, obs_subtic, obs_ego, rew_ext_np, done_np, trunc_np, info_np, _rparts = pool.step(
                exec_act.cpu().numpy()
            )
            t_act_nxt = torch.from_numpy(pool.teacher_actions.copy()).to(device)

            reset_np = (done_np > 0) | (trunc_np > 0)
            reset_t = torch.from_numpy(reset_np).to(device)
            if fov_jitter is not None and bool(reset_np.any()):
                new_jit = torch.randn((args.envs, 1, vc.c_fov), generator=rng, device=device) * 0.10
                fov_jitter = torch.where(reset_t.view(-1, 1, 1), new_jit, fov_jitter)
            if (args.episode_dagger or chunk_k > 1) and bool(reset_np.any()):
                new_draw = torch.rand((args.envs, 1), generator=rng, device=device) < p_teach
                env_use_teach = torch.where(reset_t.unsqueeze(1), new_draw, env_use_teach)
                if chunk_k > 1:
                    new_rem = torch.randint(1, chunk_k + 1, (args.envs,), generator=rng, device=device)
                    chunk_rem = torch.where(reset_t, new_rem, chunk_rem)
            done_t = torch.from_numpy(done_np).to(device)
            trunc_t = torch.from_numpy(trunc_np).to(device)
            cont_f = (~reset_t).float()

            # 1. Reset fast episode states BEFORE stepping s_{t+1} (preserving step t slow Critic traces!)
            hipp.reset_mask(reset_t)
            lmu.reset_mask(reset_t)
            policy.reset_fast_state_mask(reset_t)

            # 2. Forward Vision + unified pure zero-GPS `r_intero` (`R3-2`)
            rgb_t = torch.from_numpy(obs_rgb)
            sub_t = torch.from_numpy(obs_subtic).to(device)
            ego_t = torch.from_numpy(obs_ego).to(device)
            rew_ext_t = torch.from_numpy(rew_ext_np).to(device)
            r_intero_np = intero.step(obs_ego, reset_np)
            r_intero_t = torch.from_numpy(r_intero_np).to(device)
            ammo_spent_t = torch.from_numpy(intero.last_ammo_spent).to(device)
            grid_nxt, it_vsp_nxt, g_fx_nxt, g_div_nxt = vc.forward_pair_uint8(rgb_t)

            dmg_t = (-ego_t[:, 6]).clamp(0.0, 2.0) * cont_f
            cues_nxt, r_nov_raw = hipp.step(
                subtic_motion=sub_t * cont_f.view(-1, 1, 1),
                it_vsp=it_vsp_nxt,
                cmd_fwd=exec_act[:, 0] * cont_f,
                cmd_use=exec_act[:, 4] * cont_f,
                damage_signal=dmg_t,
            )
            # Thresholded non-farmable novelty matching RL (`u_lmu[:, 7]` still receives raw `r_nov_raw`!)
            r_nov_t = (args.beta_nov * (r_nov_raw - 0.35).clamp(min=0.0)) * cont_f
            r_total_t = rew_ext_t + r_nov_t

            cur_ret += rew_ext_np + r_nov_t.cpu().numpy()
            for b in np.nonzero(reset_np)[0]:
                ep_ret_win.append(float(cur_ret[b]))
                ep_clear_win.append(float(info_np[b, 0]))
                ep_kill_win.append(float(info_np[b, 2]))
                ep_key_win.append(float(bin(int(round(float(info_np[b, 7])))).count("1")))
                cur_ret[b] = 0.0

            prev_act = torch.where(reset_t.unsqueeze(1), torch.zeros_like(exec_act), exec_act)
            prev_rew = torch.where(reset_t, torch.zeros_like(r_intero_t), r_intero_t)
            u_lmu_nxt = _build_lmu_input(g_fx_nxt, g_div_nxt, prev_act, cues_nxt, ego_t, r_nov_raw * cont_f, ammo_spent_t)
            lmu_nxt = lmu.step(u_lmu_nxt)
            x_nxt = _assemble_policy_obs(grid_nxt, lmu_nxt, cues_nxt, ego_t, prev_act, prev_rew)
            if step_i <= obs_calib_steps:
                policy.update_obs_stats(x_nxt)
                if step_i == obs_calib_steps:
                    h_s = vc.grid_flat_dim + 48
                    print(
                        f"[obs_calib DONE @ step {step_i}] obs_mean: stall={float(policy.obs_mean[h_s + 13]):.4f} "
                        f"fr_mag={float(policy.obs_mean[h_s + 4]):.4f} sal_mag={float(policy.obs_mean[h_s + 7]):.4f}",
                        flush=True,
                    )
            elif fov_jitter is not None:
                # Strictly post-calib training-only episode-level fovea palette-DC jitter (never calib or eval!)
                fov_view = x_nxt[:, vc.wide_grid_dim : vc.grid_flat_dim].view(args.envs, 24, vc.c_fov + 3)
                fov_view[:, :, : vc.c_fov].add_(fov_jitter).clamp_(0.0, 2.0)

            # 3. Phase 1 (`R3-3`): step fast ALIF+LIF states to t+1 & peek V(s_{t+1}) (`commit_slow=False`)
            act_nxt, v_nxt, aux_nxt = policy.forward_step(
                x_nxt, deterministic=True, update_traces=True, commit_slow=False, rng=rng
            )

            # Update prev_td for next step's positive-only M_salient beacon
            v_boot_h = torch.where(
                done_t > 0,
                torch.zeros_like(v_nxt),
                torch.where(trunc_t > 0, policy.last_value, v_nxt),
            )
            prev_td.copy_(r_total_t + policy.cfg.gamma * v_boot_h - policy.last_value)
            prev_td.mul_(cont_f)

            # 4. Phase 2 (`R3-3` / `v3.2`): Online Unbiased PopArt Critic + Supervised e-prop on step t+1!
            if step_i > obs_calib_steps:
                last_crit = policy.apply_critic_only_td_update(
                    rewards=r_total_t,
                    v_next=v_nxt,
                    dones=done_t,
                    truncs=trunc_t,
                    fast_popart=(step_i <= obs_calib_steps + 250),
                )
                policy.apply_supervised_update(
                    target_actions=t_act_nxt,
                    mu_pred=aux_nxt["mu"],
                    disc_probs=aux_nxt["disc_probs"],
                    lr_scale=lr_scale,
                )
                cont_mse_acc += policy.last_sup_cont_mse
                disc_bce_acc += policy.last_sup_disc_bce
                loss_cnt += 1
                # Accumulate online Pearson corr(teacher_turn, fr_sin) on moving steps where frontier is active
                fr_mag_m = cues_nxt[:, 4] > 0.05
                if bool(fr_mag_m.any().item()):
                    tt = t_act_nxt[fr_mag_m, 2]
                    fs = cues_nxt[fr_mag_m, 3]
                    tf_n += int(tt.numel())
                    tf_sx += float(tt.sum().item())
                    tf_sy += float(fs.sum().item())
                    tf_sxx += float((tt * tt).sum().item())
                    tf_syy += float((fs * fs).sum().item())
                    tf_sxy += float((tt * fs).sum().item())

            # 5. Clear slow traces for finished episodes, then commit step t+1 slow Critic traces!
            policy.reset_slow_traces_mask(reset_t)
            policy.commit_slow_traces()
            act_pol = act_nxt
            t_act_t = t_act_nxt

            frames_since_log += args.envs
            if step_i % args.log_every == 0 or step_i == total_steps:
                now = time.perf_counter()
                dt = max(now - t_log, 1e-6)
                pfps = frames_since_log / dt
                mean_mse = cont_mse_acc / max(loss_cnt, 1)
                mean_bce = disc_bce_acc / max(loss_cnt, 1)
                m_ret = float(np.mean(ep_ret_win)) if ep_ret_win else 0.0
                m_kill = float(np.mean(ep_kill_win)) if ep_kill_win else 0.0
                m_clr = float(np.mean(ep_clear_win)) * 100.0 if ep_clear_win else 0.0
                m_key = float(np.mean(ep_key_win)) if ep_key_win else 0.0
                if tf_n > 10:
                    inv_n = 1.0 / float(tf_n)
                    cov_tf = tf_sxy * inv_n - (tf_sx * inv_n) * (tf_sy * inv_n)
                    vx_tf = max(tf_sxx * inv_n - (tf_sx * inv_n) ** 2, 1e-12)
                    vy_tf = max(tf_syy * inv_n - (tf_sy * inv_n) ** 2, 1e-12)
                    tf_corr = cov_tf / math.sqrt(vx_tf * vy_tf)
                else:
                    tf_corr = 0.0
                print(
                    f"[WS {step_i * args.envs:>8,}/{args.total_frames:,}] {pfps:5.0f} pFPS ({pfps*FRAME_SKIP:5.0f} tFPS) | "
                    f"mse={mean_mse:.4f} bce={mean_bce:.4f} p_teach={p_teach:.2f} Hz={policy.last_mean_hz:4.1f} | "
                    f"V={last_crit['v_mean']:+5.2f} popS={last_crit['pop_sigma']:4.2f} td={last_crit['td_abs']:4.2f} | "
                    f"tf_r={tf_corr:+.3f} | mix_ep: ret={m_ret:+6.2f} kills={m_kill:4.2f} clr={m_clr:4.1f}% keys={m_key:.2f}",
                    flush=True,
                )
                cont_mse_acc = 0.0
                disc_bce_acc = 0.0
                loss_cnt = 0
                tf_n = 0
                tf_sx = tf_sy = tf_sxx = tf_syy = tf_sxy = 0.0
                frames_since_log = 0
                t_log = now
            if args.save_every > 0 and step_i > 0 and step_i < total_steps and (step_i % args.save_every == 0):
                frames_k = (step_i * args.envs) // 1000
                snap_path = out_path.with_name(f"{out_path.stem}_{frames_k}k{out_path.suffix}")
                saved_ls = policy.log_std.clone()
                policy.log_std.fill_(-2.05)
                policy.save_dsepr001(snap_path, c_grid=vc.c_grid)
                policy.log_std.copy_(saved_ls)
                print(f"  >>> [WS Snapshot] saved {snap_path}", flush=True)

    # Ensure log_std hands off cleanly at crisp low exploration noise (-2.05 -> std=0.129) for RL!
    policy.log_std.fill_(-2.05)
    policy.save_dsepr001(out_path, c_grid=vc.c_grid)
    elapsed = time.perf_counter() - t_start
    print(
        f"[warmstart_eprop DONE] {total_steps * args.envs:,} frames in {elapsed:.1f}s | "
        f"saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | "
        f"pop_mu={policy.pop_mu:+.2f} pop_sigma={policy.pop_sigma:.2f}",
        flush=True,
    )

    if args.eval_episodes > 0:
        ev = evaluate_policy(
            vc, policy, eval_maps, num_episodes=args.eval_episodes,
            num_envs=min(16, max(len(eval_maps), 8)), num_workers=min(8, args.workers),
            deterministic=True, device=device, seed=args.seed + 777,
            label=f"warmstart_{args.single_map or 'heldout'}",
        )
        if args.metrics_out:
            Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.metrics_out).write_text(json.dumps({"elapsed_sec": round(elapsed, 1), "eval": ev}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-Backprop Forward-in-Time Supervised e-prop Warm-Start (v3.1)")
    p.add_argument("--wad", type=str, default="wads/DOOM1.WAD")
    p.add_argument("--vision-weights", type=str, default="outputs/dswgt008_multimap.dsweights")
    p.add_argument("--init-weights", type=str, default=None, help="Optional DSEPR001 checkpoint for DAgger continuation")
    p.add_argument("--episode-dagger", action="store_true", help="Roll out whole episodes as student or teacher (Ross et al. DAgger)")
    p.add_argument("--dagger-chunk-steps", type=int, default=12, help="Chunked DAgger segment length K in decision steps (v4 default 12; 1 = per-step)")
    p.add_argument("--output", type=str, default="outputs/eprop_warmstart_v4.dsepr001")
    p.add_argument("--metrics-out", type=str, default="outputs/warmstart_v4.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--total-frames", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--lr-hidden-mult", type=float, default=0.5)
    p.add_argument("--accum-steps", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--beta-nov", type=float, default=0.005)
    p.add_argument("--p-teacher-start", type=float, default=0.75)
    p.add_argument("--p-teacher-end", type=float, default=0.10)
    p.add_argument("--mid-spawn-prob", type=float, default=0.0)
    p.add_argument("--curriculum-stage", type=int, default=3)
    p.add_argument("--single-map", type=str, default=None, help="Single DOOM1 map (e.g. e1m1 for Gate 4.4)")
    p.add_argument("--doom1-maps", type=str, default=None, help="Comma-separated DOOM1 train maps override")
    p.add_argument("--freedoom1-maps", type=str, default=None, help="Comma-separated freedoom1 train maps override")
    p.add_argument("--timeout-tics", type=int, default=8400)
    p.add_argument("--eval-timeout-tics", type=int, default=14000)
    p.add_argument("--no-freedoom", action="store_true")
    p.add_argument("--n-lif", type=int, default=384)
    p.add_argument("--n-alif", type=int, default=384)
    p.add_argument("--k-substeps", type=int, default=12)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=0, help="Optional mid-run snapshot interval in decision steps")
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--seed", type=int, default=2027)
    run_warmstart(p.parse_args())


if __name__ == "__main__":
    main()
