"""100% Zero-Backprop Forward-in-Time Supervised `e-prop` Warm-Start (`warmstart_eprop.py`).

Gate 2.3 Track B:
  - Runs the EXACT same zero-GPS spiking brain pipeline (`DSWGT007` + `BatchedHexSSPHippocampus` +
    `BatchedSpikingLmu` + `EpropActorCritic`) across `DOOM1.WAD` (`E1M1..E1M4, E1M6, E1M9`) +
    `freedoom1.wad` training maps at `B = 64`.
  - Uses DAgger-style teacher-action mixing (`p_teacher` annealing from `0.85 -> 0.25`) so the
    spiking ALIF+LIF policy visits its own state distribution while updating weights strictly
    forward-in-time via `EpropActorCritic.apply_supervised_update()` inside `torch.no_grad()`
    (ZERO backpropagation, ZERO BPTT, `requires_grad = False` everywhere!).
  - Exports `outputs/eprop_warmstart_v3.dsepr001` ready for `train_eprop.py --init-weights ...
    --critic-warmup-frames 50000` (mandatory 50k Critic warmup before unfreezing full RL `e-prop`!).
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
    SharedMemoryVecDoomEnv,
    VecEnvConfig,
    build_heldout_eval_pool,
    build_multimap_train_pool,
)
from doom_spaun.vision_v7_train import VisualCortexV7


@torch.no_grad()
def run_warmstart(args: argparse.Namespace) -> None:
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    vc = VisualCortexV7.load(args.vision_weights, device=device)
    d_in = vc.grid_flat_dim + LMU_DIM + HIPP_DIM + EGO_DIM + N_TOTAL_ACTIONS + 1

    train_maps = build_multimap_train_pool(
        doom1_wad=args.wad,
        include_freedoom1=not args.no_freedoom,
        mid_spawn_prob=args.mid_spawn_prob,
        episode_timeout_tics=args.timeout_tics,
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
        lr=args.lr,
        lr_hidden_mult=args.lr_hidden_mult,
        reg_rate_coef=0.12,
        weight_decay=1e-4,
        max_grad_norm=2.0,
        init_log_std=-0.95,
        seed=args.seed,
    )
    policy = EpropActorCritic(cfg_pol, batch_size=args.envs, device=device)
    policy.reset_mask()

    hipp = BatchedHexSSPHippocampus(batch_size=args.envs, device=device, vsp_dim=vc.vsp_dim, seed=args.seed + 3)
    hipp.reset_mask()
    lmu = BatchedSpikingLmu(batch_size=args.envs, device=device)
    lmu.reset_mask()
    rng = torch.Generator(device=device).manual_seed(args.seed + 19)

    total_steps = max(1, (args.total_frames + args.envs - 1) // args.envs)
    obs_calib_steps = min(60, max(30, total_steps // 20))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[warmstart_eprop] ZERO-BACKPROP Supervised e-prop | device={device} | B={args.envs} K={args.workers} | "
        f"D_in={d_in} (C_grid={vc.c_grid}) | total_frames={args.total_frames:,} | lr={args.lr} | "
        f"p_teacher={args.p_teacher_start:.2f}->{args.p_teacher_end:.2f}",
        flush=True,
    )

    vec_cfg = VecEnvConfig(
        num_envs=args.envs,
        num_workers=args.workers,
        maps=train_maps,
        seed=args.seed,
        use_smooth_cmd=True,
        compute_teacher_actions=True,
    )

    ep_ret_win: deque[float] = deque(maxlen=100)
    ep_kill_win: deque[float] = deque(maxlen=100)
    ep_clear_win: deque[float] = deque(maxlen=100)
    ep_key_win: deque[float] = deque(maxlen=100)
    cur_ret = np.zeros(args.envs, dtype=np.float64)
    loss_acc = 0.0
    loss_cnt = 0

    prev_act = torch.zeros((args.envs, N_TOTAL_ACTIONS), device=device)
    prev_rew = torch.zeros((args.envs,), device=device)
    t_start = time.perf_counter()
    t_log = t_start
    frames_since_log = 0

    with SharedMemoryVecDoomEnv(vec_cfg) as pool:
        assert not any(pool.worker_had_torch), f"torch leaked into worker: {pool.worker_had_torch}"
        assert pool.teacher_actions is not None
        obs_rgb, obs_subtic, obs_ego = pool.reset()
        t_act_t = torch.from_numpy(pool.teacher_actions.copy()).to(device)

        rgb_t = torch.from_numpy(obs_rgb)
        ego_t = torch.from_numpy(obs_ego).to(device)
        grid, it_vsp, g_fx, g_div = vc.forward_pair_uint8(rgb_t)
        u_lmu = _build_lmu_input(g_fx, g_div, prev_act, hipp.last_cues, ego_t, torch.zeros(args.envs, device=device))
        lmu_feat = lmu.step(u_lmu)
        x_obs = _assemble_policy_obs(grid, lmu_feat, hipp.last_cues, ego_t, prev_act, prev_rew)
        policy.update_obs_stats(x_obs)

        for step_i in range(1, total_steps + 1):
            frac = float(step_i) / float(total_steps)
            p_teach = args.p_teacher_start + (args.p_teacher_end - args.p_teacher_start) * frac
            lr_scale = 0.5 * (1.0 + math.cos(math.pi * frac)) * 0.90 + 0.10

            # Forward spiking ALIF+LIF policy (updating exact local eligibility traces `e_bar`!)
            act_pol, _, aux = policy.forward_step(
                x_obs, deterministic=False, update_traces=True, commit_slow=False, rng=rng
            )

            # Strictly forward-in-time Supervised `e-prop` update after obs standardization stabilizes!
            if step_i > obs_calib_steps:
                loss_val = policy.apply_supervised_update(
                    target_actions=t_act_t,
                    mu_pred=aux["mu"],
                    disc_probs=aux["disc_probs"],
                    lr_scale=lr_scale,
                )
                loss_acc += loss_val
                loss_cnt += 1

            # DAgger mixture: choose teacher vs policy per env for stepping the environment
            use_teach = (torch.rand((args.envs, 1), generator=rng, device=device) < p_teach)
            exec_act = torch.where(use_teach, t_act_t, act_pol)
            obs_rgb, obs_subtic, obs_ego, rew_ext_np, done_np, trunc_np, info_np, _rparts = pool.step(
                exec_act.cpu().numpy()
            )
            t_act_t = torch.from_numpy(pool.teacher_actions.copy()).to(device)

            cur_ret += rew_ext_np
            reset_np = (done_np > 0) | (trunc_np > 0)
            for b in np.nonzero(reset_np)[0]:
                ep_ret_win.append(float(cur_ret[b]))
                ep_clear_win.append(float(info_np[b, 0]))
                ep_kill_win.append(float(info_np[b, 2]))
                ep_key_win.append(float(bin(int(round(float(info_np[b, 7])))).count("1")))
                cur_ret[b] = 0.0

            reset_t = torch.from_numpy(reset_np).to(device)
            cont_f = (~reset_t).float()
            hipp.reset_mask(reset_t)
            lmu.reset_mask(reset_t)
            policy.reset_fast_state_mask(reset_t)

            rgb_t = torch.from_numpy(obs_rgb)
            sub_t = torch.from_numpy(obs_subtic).to(device)
            ego_t = torch.from_numpy(obs_ego).to(device)
            rew_t = torch.from_numpy(rew_ext_np).to(device)
            grid, it_vsp, g_fx, g_div = vc.forward_pair_uint8(rgb_t)

            dmg_t = (-ego_t[:, 6]).clamp(0.0, 2.0) * cont_f
            cues_t, r_nov_raw = hipp.step(
                subtic_motion=sub_t * cont_f.view(-1, 1, 1),
                it_vsp=it_vsp,
                cmd_fwd=exec_act[:, 0] * cont_f,
                r_ext=rew_t * cont_f,
                damage_signal=dmg_t,
            )
            prev_act = torch.where(reset_t.unsqueeze(1), torch.zeros_like(exec_act), exec_act)
            prev_rew = torch.where(reset_t, torch.zeros_like(rew_t), rew_t)
            u_lmu = _build_lmu_input(g_fx, g_div, prev_act, cues_t, ego_t, r_nov_raw * cont_f)
            lmu_feat = lmu.step(u_lmu)
            x_obs = _assemble_policy_obs(grid, lmu_feat, cues_t, ego_t, prev_act, prev_rew)
            if step_i <= obs_calib_steps:
                policy.update_obs_stats(x_obs)

            frames_since_log += args.envs
            if step_i % args.log_every == 0 or step_i == total_steps:
                now = time.perf_counter()
                dt = max(now - t_log, 1e-6)
                pfps = frames_since_log / dt
                mean_loss = loss_acc / max(loss_cnt, 1)
                m_ret = float(np.mean(ep_ret_win)) if ep_ret_win else 0.0
                m_kill = float(np.mean(ep_kill_win)) if ep_kill_win else 0.0
                m_clr = float(np.mean(ep_clear_win)) * 100.0 if ep_clear_win else 0.0
                m_key = float(np.mean(ep_key_win)) if ep_key_win else 0.0
                print(
                    f"[WS {step_i * args.envs:>8,}/{args.total_frames:,}] {pfps:5.0f} pFPS ({pfps*FRAME_SKIP:5.0f} tFPS) | "
                    f"loss={mean_loss:.4f} p_teach={p_teach:.2f} Hz={policy.last_mean_hz:4.1f} | "
                    f"mix_ep: ret={m_ret:+6.2f} kills={m_kill:4.2f} clr={m_clr:4.1f}% keys={m_key:.2f}",
                    flush=True,
                )
                loss_acc = 0.0
                loss_cnt = 0
                frames_since_log = 0
                t_log = now

    policy.save_dsepr001(out_path, c_grid=vc.c_grid)
    elapsed = time.perf_counter() - t_start
    print(
        f"[warmstart_eprop DONE] {total_steps * args.envs:,} frames in {elapsed:.1f}s | "
        f"saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )

    if args.eval_episodes > 0:
        ev = evaluate_policy(
            vc, policy, eval_maps, num_episodes=args.eval_episodes,
            num_envs=min(16, max(len(eval_maps), 8)), num_workers=min(8, args.workers),
            deterministic=True, device=device, seed=args.seed + 777, label="warmstart_heldout",
        )
        if args.metrics_out:
            Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.metrics_out).write_text(json.dumps({"elapsed_sec": round(elapsed, 1), "heldout_eval": ev}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-Backprop Forward-in-Time Supervised e-prop Warm-Start")
    p.add_argument("--wad", type=str, default="wads/DOOM1.WAD")
    p.add_argument("--vision-weights", type=str, default="outputs/dswgt007_multimap.dsweights")
    p.add_argument("--output", type=str, default="outputs/eprop_warmstart_v3.dsepr001")
    p.add_argument("--metrics-out", type=str, default="outputs/warmstart_v3.json")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--total-frames", type=int, default=160_000)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--lr-hidden-mult", type=float, default=0.5)
    p.add_argument("--p-teacher-start", type=float, default=0.85)
    p.add_argument("--p-teacher-end", type=float, default=0.20)
    p.add_argument("--mid-spawn-prob", type=float, default=0.35)
    p.add_argument("--timeout-tics", type=int, default=8400)
    p.add_argument("--eval-timeout-tics", type=int, default=14000)
    p.add_argument("--no-freedoom", action="store_true")
    p.add_argument("--n-lif", type=int, default=384)
    p.add_argument("--n-alif", type=int, default=384)
    p.add_argument("--k-substeps", type=int, default=12)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--seed", type=int, default=2027)
    run_warmstart(p.parse_args())


if __name__ == "__main__":
    main()
