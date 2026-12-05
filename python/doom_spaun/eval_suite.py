"""Closed-loop `brian-plays-doom` v3 Rust Evaluation Suite (Zero-Backprop `e-prop` + `DSWGT007` + HexSSP).

Measures across seen (`DOOM1 E1M1..E1M4,E1M6,E1M9`), strictly held-out (`{E1M5,E1M7}` + 6 unseen
`freedoom1` maps), `E1M8` boss benchmark, and micro-arenas:
  - Gameplay outcomes: level completion rate, mean reward, kills, items, max displacement,
    unique 64x64 cells explored, weapon usage %, and keycard detection.
  - Spiking Hippocampal zero-GPS HexSSP Map accuracy: Pearson correlation between the live
    decoded 2D `visited` SSP heatmap and ground-truth trajectory occupancy.
  - Zero-backprop `e-prop` ALIF+LIF telemetry: firing rate (Hz), PopArt Critic `V(s)`,
    VTA Dopamine `|TD|`, optional Cerebellar PES delta, and live Rust GPU/CPU FPS.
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
    start_angle_deg: Optional[float] = None,
) -> float:
    """Pearson correlation between the spiking Hippocampal `visited` SSP heatmap and
    the ground-truth Gaussian-kernel occupancy density of the agent's trajectory.

    When `start_angle_deg` is supplied (real ViZDoom WAD spawns, e.g. `90°` on `E1M1`),
    displacements `(px - x0, py - y0)` are rotated by `-start_angle_deg` into the zero-GPS
    HexSSP SLAM frame (`hd_theta = 0` facing `+X` at episode reset!)."""
    if len(trajectory) < 3:
        return 0.0
    x_min, x_max, y_min, y_max = bounds
    xs = np.linspace(x_min, x_max, grid_res, dtype=np.float32)
    ys = np.linspace(y_min, y_max, grid_res, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    # Align zero-GPS trajectory frame to starting origin `(x0, y0)` & heading `start_angle_deg`
    x0, y0 = trajectory[0]
    sub_traj = trajectory[:: max(1, len(trajectory) // 80)]
    if start_angle_deg is not None:
        rad0 = math.radians(float(start_angle_deg))
        c0, s0 = math.cos(rad0), math.sin(rad0)
        pts = [
            ((px - x0) * c0 + (py - y0) * s0, -(px - x0) * s0 + (py - y0) * c0)
            for px, py in sub_traj
        ]
    else:
        pts = [(px - x0, py - y0) for px, py in sub_traj]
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
    c_rel = float(np.corrcoef(a, b)[0, 1])
    if start_angle_deg is None and (abs(x0) > 1.0 or abs(y0) > 1.0):
        gt_raw = np.zeros((grid_res, grid_res), dtype=np.float32)
        for px, py in sub_traj:
            gt_raw += np.exp(-((gx - px) ** 2 + (gy - py) ** 2) * inv_2s2)
        if float(np.std(gt_raw)) > 1e-7:
            c_raw = float(np.corrcoef(a, gt_raw.ravel())[0, 1])
            return max(c_rel, c_raw)
    return c_rel


def evaluate_scenario(
    brain: Any,
    scenario: str,
    episodes: int,
    max_frames: int,
    ticks: int,
    map_res: int = 32,
    wad_path: Optional[str] = None,
    doom_map: Optional[str] = None,
    seed: int = 100,
) -> dict[str, Any]:
    env = make_env(
        scenario=scenario,
        wad_path=wad_path,
        doom_map=doom_map,
        width=320,
        height=200,
        visible=False,
        seed=seed,
    )
    ep_rewards: list[float] = []
    ep_kills: list[int] = []
    ep_items: list[int] = []
    ep_max_disp: list[float] = []
    ep_unique_cells: list[int] = []
    ep_map_corrs: list[float] = []
    ep_frames: list[int] = []
    ep_completed: list[bool] = []
    ep_keys: list[int] = []
    wpn_counts: Counter[str] = Counter()
    wall_ms_list: list[float] = []
    hz_list: list[float] = []
    vta_td_abs_list: list[float] = []
    critic_val_list: list[float] = []
    cereb_pes_list: list[float] = []

    try:
        for _ep in range(episodes):
            brain.reset_episode()
            st = env.reset()
            x0, y0, angle0 = st.x, st.y, st.angle_deg
            traj: list[tuple[float, float]] = [(x0, y0)]
            cells: set[tuple[int, int]] = {(int(x0 // 64), int(y0 // 64))}
            tot_rew = 0.0
            max_disp = 0.0
            max_kills = 0
            max_items = 0
            seen_key_bits = 0
            frames_run = 0
            completed = False

            for _ in range(max_frames):
                rgb_h, rgb_w, _ = st.rgb.shape
                cmd = brain.step_frame(
                    ticks,
                    st.rgb.tobytes(),
                    rgb_w,
                    rgb_h,
                    float(st.x),
                    float(st.y),
                    float(st.angle_deg),
                    float(st.health),
                    float(st.ammo),
                    int(st.kills),
                    float(st.reward_delta),
                    float(st.forward_vel),
                    float(st.turn_vel_deg),
                    float(st.armor),
                    int(st.items),
                    float(getattr(st, "strafe_vel", 0.0)),
                    float(getattr(st, "vel_z", 0.0)),
                    int(getattr(st, "selected_weapon", 2)),
                    list(getattr(st, "ammo_pools", (st.ammo, 0.0, 0.0, 0.0))),
                )
                weapon_sw = bool(getattr(brain, "last_weapon_switch", False))
                tel = json.loads(brain.telemetry_json())
                wall_ms_list.append(float(tel["last_frame_wall_ms"]))
                hz_list.append(float(tel.get("eprop_rate_hz", 0.0)))
                cereb_pes_list.append(float(tel["cereb_pes_delta"]))
                vta_td_abs_list.append(abs(float(tel.get("vta_dopamine_td", 0.0))))
                critic_val_list.append(float(tel.get("critic_value", 0.0)))
                seen_key_bits |= int(tel.get("key_mask", 0))
                wpn_counts[f"W{int(getattr(st, 'selected_weapon', 2))}"] += 1

                fwd, strf, turn, atk, use_a, _ = cmd
                st = env.step(fwd, strf, turn, atk, use_a, weapon_sw)
                frames_run += 1
                tot_rew += st.reward_delta
                max_kills = max(max_kills, st.kills)
                max_items = max(max_items, st.items)
                disp = math.hypot(st.x - x0, st.y - y0)
                max_disp = max(max_disp, disp)
                traj.append((st.x, st.y))
                cells.add((int(st.x // 64), int(st.y // 64)))

                if st.done:
                    if st.level_completed:
                        completed = True
                    elif scenario == "my_way_home" and tot_rew > 0.2:
                        completed = True
                    elif scenario == "deadly_corridor" and (tot_rew > 500.0 or max_disp > 900.0):
                        completed = True
                    elif scenario == "defend_the_center" and max_kills >= 2:
                        completed = True
                    break

            _, _, _, visited, bounds, _ = brain.query_hippocampal_map(map_res)
            corr = compute_visited_map_correlation(visited, map_res, bounds, traj, start_angle_deg=angle0)

            ep_rewards.append(tot_rew)
            ep_kills.append(max_kills)
            ep_items.append(max_items)
            ep_max_disp.append(max_disp)
            ep_unique_cells.append(len(cells))
            ep_map_corrs.append(corr)
            ep_frames.append(frames_run)
            ep_completed.append(completed)
            ep_keys.append(bin(seen_key_bits).count("1"))
    finally:
        env.close()

    avg_ms = float(np.mean(wall_ms_list)) if wall_ms_list else 0.0
    tot_w = sum(wpn_counts.values()) or 1
    wpn_pct = {k: round(100.0 * v / tot_w, 1) for k, v in sorted(wpn_counts.items())}
    label = f"{Path(wad_path).stem}_{doom_map}" if (wad_path and doom_map) else scenario

    return {
        "scenario": label,
        "episodes": episodes,
        "completion_rate": float(np.mean(ep_completed)),
        "mean_reward": float(np.mean(ep_rewards)),
        "mean_kills": float(np.mean(ep_kills)),
        "mean_items": float(np.mean(ep_items)),
        "mean_keys": float(np.mean(ep_keys)),
        "mean_max_disp": float(np.mean(ep_max_disp)),
        "mean_unique_cells": float(np.mean(ep_unique_cells)),
        "mean_frames": float(np.mean(ep_frames)),
        "mean_ssp_map_corr": float(np.mean(ep_map_corrs)),
        "mean_eprop_hz": float(np.mean(hz_list)) if hz_list else 0.0,
        "mean_cereb_pes": float(np.mean(cereb_pes_list)) if cereb_pes_list else 0.0,
        "mean_vta_td_abs": float(np.mean(vta_td_abs_list)) if vta_td_abs_list else 0.0,
        "mean_critic_v": float(np.mean(critic_val_list)) if critic_val_list else 0.0,
        "avg_ms_frame": avg_ms,
        "live_fps": (1000.0 / avg_ms) if avg_ms > 0 else 0.0,
        "weapon_pct": wpn_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate brian-plays-doom v3 Rust spiking architecture")
    parser.add_argument("--scale", choices=["tiny", "dev", "realtime", "flex"], default="dev")
    parser.add_argument("--backend", choices=["auto", "cpu", "metal", "rocm"], default="auto")
    parser.add_argument("--scenarios", default="my_way_home,deadly_corridor,defend_the_center")
    parser.add_argument("--wad", type=str, default=None, help="Optional WAD path for --maps evaluation")
    parser.add_argument("--maps", type=str, default=None, help="Comma-separated map list (e.g. e1m1,e1m2,e1m5,e1m7)")
    parser.add_argument("--freedoom1-maps", type=str, default=None, help="Comma-separated bundled freedoom1 maps")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=4200)
    parser.add_argument("--ticks", type=int, default=20)
    parser.add_argument("--vision-weights", type=Path, default=None)
    parser.add_argument("--eprop-weights", type=Path, default=None)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--cereb-pes-gain", type=float, default=0.0)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    from doom_spaun import doom_spaun_rs as rs

    t0 = time.perf_counter()
    brain = rs.DoomSpaunBrain(scale=args.scale, backend=args.backend)
    print(f"Built DOOM-SPAUN v3 [{args.scale}, {brain.total_neurons:,} neurons] on {brain.backend_name} in {time.perf_counter() - t0:.2f}s")
    if args.vision_weights is not None:
        brain.load_vision_weights(str(args.vision_weights))
        print(f"Loaded DSWGT007 Visual Cortex weights: {args.vision_weights}")
    if args.eprop_weights is not None:
        brain.load_eprop_weights(str(args.eprop_weights))
        print(f"Loaded DSEPR001 e-prop policy weights: {args.eprop_weights}")
    brain.set_deterministic(not args.stochastic)
    brain.set_cereb_pes_gain(float(args.cereb_pes_gain))

    tasks: list[tuple[str, Optional[str], Optional[str]]] = []
    if args.wad and args.maps:
        for m in [x.strip() for x in args.maps.split(",") if x.strip()]:
            tasks.append(("wad", args.wad, m))
    if args.freedoom1_maps:
        import vizdoom as vzd

        f1 = str(Path(vzd.__file__).resolve().parent / "freedoom1.wad")
        for m in [x.strip() for x in args.freedoom1_maps.split(",") if x.strip()]:
            tasks.append(("wad", f1, m))
    if not tasks:
        for s in [x.strip() for x in args.scenarios.split(",") if x.strip()]:
            tasks.append((s, None, None))

    results = []
    print()
    print(
        f"{'Scenario/Map':<20} {'Clear%':>6} {'Kills':>6} {'Items':>6} {'Keys':>5} {'Disp':>7} "
        f"{'Cells':>6} {'Hz':>5} {'V(s)':>6} {'FPS':>6}  Weapons"
    )
    print("-" * 112)
    for idx, (scen, wad_p, dmap) in enumerate(tasks):
        res = evaluate_scenario(
            brain,
            scenario=scen,
            episodes=args.episodes,
            max_frames=args.max_frames,
            ticks=args.ticks,
            wad_path=wad_p,
            doom_map=dmap,
            seed=100 + idx * 17,
        )
        results.append(res)
        wpn_s = ",".join(f"{k}:{v:.0f}%" for k, v in res["weapon_pct"].items())
        print(
            f"{res['scenario']:<20} {res['completion_rate']*100:5.0f}% {res['mean_kills']:6.2f} "
            f"{res['mean_items']:6.2f} {res['mean_keys']:5.2f} {res['mean_max_disp']:7.1f} "
            f"{res['mean_unique_cells']:6.1f} {res['mean_eprop_hz']:5.1f} "
            f"{res['mean_critic_v']:+6.2f} {res['live_fps']:6.1f}  {wpn_s}",
            flush=True,
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report -> {args.out_json}")


if __name__ == "__main__":
    main()
