"""Closed-loop DOOM-SPAUN Evaluation Suite across ViZDoom scenarios.

Measures:
  - Gameplay outcomes: goal/vest completion rate, mean reward, kills, max displacement,
    unique 64x64 map cells explored, and Basal Ganglia action distribution.
  - Spiking Hippocampal SSP Map accuracy: Pearson correlation between the live spike-decoded
    2D `visited` SSP heatmap and the ground-truth trajectory occupancy grid.
  - Live online plasticity telemetry: BG / Place-Cell / Cerebellar PES deltas.
  - Real-time GPU throughput: ms/frame, ms/tick, and live FPS.

Note: Live gameplay uses 100% pure RGB frames + standard odometry/HP/ammo/reward (no depth
or label buffers are ever fed to the brain at evaluation time!).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from typing import Any, Optional
import numpy as np

from doom_spaun.doom_env import make_env


def compute_visited_map_correlation(
    visited_flat: list[float],
    grid_res: int,
    bounds: tuple[float, float, float, float],
    trajectory: list[tuple[float, float]],
    sigma_world: float = 110.0,
) -> float:
    """Pearson correlation between the spiking Hippocampal `visited` SSP heatmap and
    the ground-truth Gaussian-kernel occupancy density of the agent's trajectory."""
    if len(trajectory) < 3:
        return 0.0
    x_min, x_max, y_min, y_max = bounds
    xs = np.linspace(x_min, x_max, grid_res, dtype=np.float32)
    ys = np.linspace(y_min, y_max, grid_res, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    # Subsample trajectory if long for fast exact Gaussian occupancy map
    pts = trajectory[:: max(1, len(trajectory) // 80)]
    gt = np.zeros((grid_res, grid_res), dtype=np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma_world * sigma_world)
    for px, py in pts:
        d2 = (gx - px) ** 2 + (gy - py) ** 2
        gt += np.exp(-d2 * inv_2s2)

    ssp_map = np.asarray(visited_flat, dtype=np.float32).reshape(grid_res, grid_res)
    a = ssp_map.ravel()
    b = gt.ravel()
    a_std = float(np.std(a))
    b_std = float(np.std(b))
    if a_std < 1e-7 or b_std < 1e-7:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def evaluate_scenario(
    brain: Any,
    scenario: str,
    episodes: int,
    max_frames: int,
    ticks: int,
    map_res: int = 32,
) -> dict[str, Any]:
    env = make_env(scenario=scenario, width=320, height=200, visible=False, seed=100)
    ep_rewards: list[float] = []
    ep_kills: list[int] = []
    ep_max_disp: list[float] = []
    ep_unique_cells: list[int] = []
    ep_map_corrs: list[float] = []
    ep_frames: list[int] = []
    ep_completed: list[bool] = []
    action_counts: Counter[str] = Counter()
    wall_ms_list: list[float] = []
    bg_pes_list: list[float] = []
    place_pes_list: list[float] = []
    cereb_pes_list: list[float] = []

    try:
        for ep in range(episodes):
            brain.reset_episode()
            st = env.reset()
            x0, y0 = st.x, st.y
            traj: list[tuple[float, float]] = [(x0, y0)]
            cells: set[tuple[int, int]] = {(int(x0 // 64), int(y0 // 64))}
            tot_rew = 0.0
            max_disp = 0.0
            max_kills = 0
            frames_run = 0
            completed = False

            for _ in range(max_frames):
                rgb_h, rgb_w, _ = st.rgb.shape
                cmd = brain.step_frame(
                    ticks,
                    st.rgb.tobytes(),
                    rgb_w,
                    rgb_h,
                    st.x,
                    st.y,
                    st.angle_deg,
                    st.health,
                    st.ammo,
                    st.kills,
                    st.reward_delta,
                    st.forward_vel,
                    st.turn_vel_deg,
                )
                tel = json.loads(brain.telemetry_json())
                wall_ms_list.append(float(tel["last_frame_wall_ms"]))
                bg_pes_list.append(float(tel["bg_pes_delta"]))
                place_pes_list.append(float(tel["place_pes_delta"]))
                cereb_pes_list.append(float(tel["cereb_pes_delta"]))
                action_counts[str(tel["selected_action_name"])] += 1

                fwd, strf, turn, atk, use_a, _ = cmd
                st = env.step(fwd, strf, turn, atk, use_a)
                frames_run += 1
                tot_rew += st.reward_delta
                max_kills = max(max_kills, st.kills)
                disp = math.hypot(st.x - x0, st.y - y0)
                max_disp = max(max_disp, disp)
                traj.append((st.x, st.y))
                cells.add((int(st.x // 64), int(st.y // 64)))

                if st.done:
                    if scenario == "my_way_home" and tot_rew > 0.2:
                        completed = True
                    elif scenario == "deadly_corridor" and (tot_rew > 500.0 or max_disp > 900.0):
                        completed = True
                    elif scenario == "defend_the_center" and max_kills >= 2:
                        completed = True
                    break

            if not completed and scenario == "defend_the_center" and max_kills >= 2:
                completed = True

            _, _, _, visited, bounds, _ = brain.query_hippocampal_map(map_res)
            corr = compute_visited_map_correlation(visited, map_res, bounds, traj)

            ep_rewards.append(tot_rew)
            ep_kills.append(max_kills)
            ep_max_disp.append(max_disp)
            ep_unique_cells.append(len(cells))
            ep_map_corrs.append(corr)
            ep_frames.append(frames_run)
            ep_completed.append(completed)
    finally:
        env.close()

    avg_ms = float(np.mean(wall_ms_list)) if wall_ms_list else 0.0
    total_acts = sum(action_counts.values()) or 1
    top_actions = {k: round(v / total_acts, 3) for k, v in action_counts.most_common(5)}

    return {
        "scenario": scenario,
        "episodes": episodes,
        "completion_rate": float(np.mean(ep_completed)),
        "mean_reward": float(np.mean(ep_rewards)),
        "mean_kills": float(np.mean(ep_kills)),
        "mean_max_disp": float(np.mean(ep_max_disp)),
        "mean_unique_cells": float(np.mean(ep_unique_cells)),
        "mean_frames": float(np.mean(ep_frames)),
        "mean_ssp_map_corr": float(np.mean(ep_map_corrs)),
        "mean_bg_pes": float(np.mean(bg_pes_list)) if bg_pes_list else 0.0,
        "mean_place_pes": float(np.mean(place_pes_list)) if place_pes_list else 0.0,
        "mean_cereb_pes": float(np.mean(cereb_pes_list)) if cereb_pes_list else 0.0,
        "avg_ms_frame": avg_ms,
        "live_fps": (1000.0 / avg_ms) if avg_ms > 0 else 0.0,
        "top_actions": top_actions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DOOM-SPAUN closed-loop performance across ViZDoom scenarios")
    parser.add_argument("--scale", choices=["tiny", "dev", "realtime", "flex"], default="dev")
    parser.add_argument("--backend", choices=["auto", "cpu", "metal", "rocm"], default="auto")
    parser.add_argument("--scenarios", default="my_way_home,deadly_corridor,defend_the_center")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=350)
    parser.add_argument("--ticks", type=int, default=20)
    parser.add_argument("--vision-weights", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    from doom_spaun import doom_spaun_rs as rs

    t0 = time.perf_counter()
    brain = rs.DoomSpaunBrain(scale=args.scale, backend=args.backend)
    print(f"Built DOOM-SPAUN [{args.scale}, {brain.total_neurons:,} neurons] on {brain.backend_name} in {time.perf_counter() - t0:.2f}s")
    if args.vision_weights is not None:
        brain.load_vision_weights(str(args.vision_weights))
        print(f"Loaded Visual Cortex weights: {args.vision_weights}")

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    results = []
    print()
    print(
        f"{'Scenario':<19} {'Comp%':>6} {'Reward':>8} {'Kills':>6} {'Disp':>7} "
        f"{'Cells':>6} {'SSP r':>6} {'FPS':>6}  Top Actions"
    )
    print("-" * 104)
    for scen in scenarios:
        res = evaluate_scenario(
            brain,
            scenario=scen,
            episodes=args.episodes,
            max_frames=args.max_frames,
            ticks=args.ticks,
        )
        results.append(res)
        acts_str = ", ".join(f"{k}:{v*100:.0f}%" for k, v in list(res["top_actions"].items())[:3])
        print(
            f"{scen:<19} {res['completion_rate']*100:5.0f}% {res['mean_reward']:8.2f} "
            f"{res['mean_kills']:6.2f} {res['mean_max_disp']:7.1f} {res['mean_unique_cells']:6.1f} "
            f"{res['mean_ssp_map_corr']:6.2f} {res['live_fps']:6.1f}  {acts_str}"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report -> {args.out_json}")


if __name__ == "__main__":
    main()
