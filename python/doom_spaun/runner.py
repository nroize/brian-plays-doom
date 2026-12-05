"""Main closed-loop DOOM-SPAUN runner (coarse 35 Hz PyO3 bridge + graceful GPU yield guard).

Example usage:
  # Quick CPU/Metal demo (tiny ~122k neurons, synthetic 3D maze, 4-panel MP4 video):
  python -m doom_spaun.runner --scale tiny --scenario synthetic --frames 120 --record-video outputs/demo.mp4

  # AMD ROCm/HIP real-time scale (~35.1M neurons @ ~35 FPS in full Freedoom E1M1):
  python -m doom_spaun.runner --scale realtime --backend rocm --scenario freedoom1_e1m1 --frames 1400

  # AMD ROCm/HIP 1.07B-neuron scale with graceful yield sentinel & checkpointing:
  python -m doom_spaun.runner --scale flex --backend rocm --scenario freedoom1_e1m1 \
      --frames 2100 --ticks 29 --yield-on-file yield_gpu.flag \
      --save-checkpoint checkpoints/flex_run.dscheckpoint \
      --record-video outputs/doom_spaun_1B.mp4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import time
from typing import Optional
import numpy as np

from doom_spaun.doom_env import DOOM1_CAMPAIGN_MAPS, DOOM_MAP_TITLES, make_env
from doom_spaun.render_dashboard import DashboardRecorder


def main() -> None:
    parser = argparse.ArgumentParser(description="Run closed-loop DOOM-SPAUN spiking cognitive architecture")
    parser.add_argument("--scale", choices=["tiny", "dev", "realtime", "flex"], default="tiny")
    parser.add_argument("--backend", choices=["auto", "cpu", "metal", "rocm"], default="auto")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260003, help="Spiking brain initialization seed")
    parser.add_argument("--env-seed", type=int, default=42, help="DOOM environment RNG seed")
    parser.add_argument(
        "--stop-on-clear",
        action="store_true",
        help="Stop cleanly (after a short 2s banner hold if recording) once the level completes",
    )
    parser.add_argument(
        "--scenario",
        default="synthetic",
        help="synthetic | my_way_home | deadly_corridor | basic | defend_the_center | health_gathering | freedoom1_e1m1 | freedoom2_map01",
    )
    parser.add_argument("--wad", type=str, default=None, help="Optional custom WAD path (e.g. DOOM1.WAD)")
    parser.add_argument("--map", type=str, default=None, help="Optional DOOM map name (e.g. e1m1, map01)")
    parser.add_argument(
        "--campaign",
        action="store_true",
        help="Advance sequentially through campaign maps (e1m1 -> e1m2 -> ... -> e1m8) upon level completion",
    )
    parser.add_argument("--visible", action="store_true", help="Show live ViZDoom window")
    parser.add_argument("--vision-weights", type=Path, default=None, help="Path to zero-backprop DSWGT007 .dsweights")
    parser.add_argument("--eprop-weights", type=Path, default=None, help="Path to trained DSEPR001 e-prop policy weights")
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic policy sampling instead of deterministic I&F")
    parser.add_argument("--cereb-pes-gain", type=float, default=0.0, help="Optional Cerebellar PES gain (0.0=parity default, 0.10=A/B ablation)")
    parser.add_argument("--frames", type=int, default=140, help="DOOM frames to simulate (35 frames = 1 sim sec)")
    parser.add_argument("--ticks", type=int, default=28, help="Brain dt=1ms steps per 35Hz DOOM frame")
    parser.add_argument("--map-res", type=int, default=48, help="Decoded 2D Hippocampal SSP heatmap resolution")
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--save-checkpoint", type=Path, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Periodic checkpoint interval in frames (0=off)")
    parser.add_argument("--max-minutes", type=float, default=None, help="Wall-clock deadline before clean yield")
    parser.add_argument("--yield-on-file", type=Path, default=None, help="Sentinel file path triggering immediate checkpoint & GPU release")
    parser.add_argument("--record-video", type=Path, default=None, help="Output path for 4-panel 35 FPS MP4 video")
    parser.add_argument("--log-jsonl", type=Path, default=None, help="Optional telemetry JSONL log path")
    args = parser.parse_args()

    from doom_spaun import doom_spaun_rs as rs

    stop_requested = False

    def _on_signal(signum, _frame):
        nonlocal stop_requested
        print(f"\n[YieldGuard] Caught signal {signum}; finishing current DOOM tic and saving checkpoint...")
        stop_requested = True

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    print(f"Building DOOM-SPAUN brain [scale={args.scale}, backend={args.backend}]...")
    t0 = time.perf_counter()
    brain = rs.DoomSpaunBrain(scale=args.scale, backend=args.backend, device=args.device, seed=args.seed)
    print(brain.budget_table())
    print(f"Brain built in {time.perf_counter() - t0:.2f}s on {brain.backend_name}")

    if args.vision_weights is not None:
        print(f"Loading zero-backprop Visual Cortex weights (DSWGT007): {args.vision_weights}")
        brain.load_vision_weights(str(args.vision_weights))

    if args.eprop_weights is not None:
        print(f"Loading zero-backprop e-prop spiking policy (DSEPR001): {args.eprop_weights}")
        brain.load_eprop_weights(str(args.eprop_weights))
    brain.set_deterministic(not args.stochastic)
    brain.set_cereb_pes_gain(float(args.cereb_pes_gain))

    if args.resume_checkpoint is not None and args.resume_checkpoint.exists():
        tr = time.perf_counter()
        brain.load_checkpoint(str(args.resume_checkpoint))
        print(f"Resumed checkpoint {args.resume_checkpoint} in {time.perf_counter() - tr:.2f}s")

    img_w, img_h = brain.img_size
    env = make_env(
        scenario=args.scenario,
        wad_path=args.wad,
        doom_map=args.map,
        width=max(img_w, 320) if args.record_video else img_w,
        height=max(img_h, 200) if args.record_video else img_h,
        visible=args.visible,
        seed=args.env_seed,
    )
    recorder: Optional[DashboardRecorder] = (
        DashboardRecorder(args.record_video, fps=35) if args.record_video else None
    )
    log_f = open(args.log_jsonl, "w", encoding="utf-8") if args.log_jsonl else None

    start_wall = time.perf_counter()
    brain.reset_episode()
    st = env.reset()
    yield_reason: Optional[str] = None
    levels_cleared = 0
    cur_map = getattr(env, "current_map", (args.map or args.scenario)).lower()
    campaign_maps = list(DOOM1_CAMPAIGN_MAPS)
    campaign_idx = campaign_maps.index(cur_map) if cur_map in campaign_maps else 0

    try:
        for frame_idx in range(args.frames):
            if stop_requested:
                yield_reason = "interrupt signal"
                break
            if args.max_minutes is not None and (time.perf_counter() - start_wall) >= args.max_minutes * 60.0:
                yield_reason = f"max-minutes ({args.max_minutes}) reached"
                break
            if args.yield_on_file is not None and args.yield_on_file.exists():
                yield_reason = f"yield sentinel file detected ({args.yield_on_file})"
                break

            if st.done:
                if st.level_completed:
                    levels_cleared += 1
                    print(f"  *** LEVEL {cur_map.upper()} COMPLETED at frame {frame_idx}! (total clears={levels_cleared}) ***")
                    if args.campaign and hasattr(env, "set_map"):
                        campaign_idx = (campaign_idx + 1) % len(campaign_maps)
                        cur_map = campaign_maps[campaign_idx]
                        print(f"  >>> ADVANCING CAMPAIGN TO {DOOM_MAP_TITLES.get(cur_map, cur_map.upper())} <<<")
                        st = env.set_map(cur_map)
                    else:
                        st = env.reset()
                else:
                    st = env.reset()
                brain.reset_episode()

            rgb_h, rgb_w, _ = st.rgb.shape
            rgb_bytes = np.ascontiguousarray(st.rgb, dtype=np.uint8).tobytes()
            cmd = brain.step_frame(
                args.ticks,
                rgb_bytes,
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
            frame_meta = {
                "health": st.health,
                "ammo": st.ammo,
                "kills": st.kills,
                "armor": st.armor,
                "items": st.items,
                "map_label": DOOM_MAP_TITLES.get(cur_map) if args.wad else None,
            }

            if recorder is not None:
                hipp_map = brain.query_hippocampal_map(args.map_res)
                recorder.write(st.rgb, hipp_map, tel, cmd, frame_meta)

            if log_f is not None:
                log_f.write(json.dumps(tel) + "\n")

            if frame_idx == 0 or (frame_idx + 1) % 20 == 0 or frame_idx + 1 == args.frames:
                lmu = tel.get("lmu_state", [0.0] * 6)
                key_tag = " [KEY]" if tel.get("key_mask", 0) else ""
                print(
                    f"  Frame {frame_idx + 1:4d}/{args.frames} | "
                    f"{tel['last_frame_wall_ms']:6.1f} ms/frame ({tel['ms_per_brain_tick']:5.2f} ms/tick) | "
                    f"pos=({st.x:6.1f},{st.y:6.1f}) HP={st.health:3.0f} K={st.kills} I={st.items}{key_tag} "
                    f"LMU(dr={lmu[0]:.2f},st={max(lmu[2], lmu[3]):.2f}) | "
                    f"act={tel['selected_action_name']:<14} | V={tel['critic_value']:+.2f} TD={tel['vta_dopamine_td']:+.2f}",
                    flush=True,
                )

            if (
                args.checkpoint_every > 0
                and args.save_checkpoint is not None
                and (frame_idx + 1) % args.checkpoint_every == 0
            ):
                ts = time.perf_counter()
                nbytes = brain.save_checkpoint(str(args.save_checkpoint))
                print(f"  [Checkpoint] Saved {nbytes / 1e6:.1f} MB in {time.perf_counter() - ts:.2f}s", flush=True)

            fwd, strf, turn, atk, use_a, _ = cmd
            prev_rgb = st.rgb
            st = env.step(fwd, strf, turn, atk, use_a, weapon_sw)
            if st.level_completed and args.stop_on_clear:
                levels_cleared += 1
                print(
                    f"  *** LEVEL {cur_map.upper()} COMPLETED AUTONOMOUSLY at frame {frame_idx + 1}! ***",
                    flush=True,
                )
                if recorder is not None:
                    hipp_map = brain.query_hippocampal_map(args.map_res)
                    outro_meta = dict(frame_meta, level_cleared=True)
                    for _ in range(70):
                        recorder.write(prev_rgb, hipp_map, tel, cmd, outro_meta)
                break

        if yield_reason:
            print(f"\n[YieldGuard] Yielding GPU cleanly: {yield_reason}")
    finally:
        if args.save_checkpoint is not None:
            ts = time.perf_counter()
            nbytes = brain.save_checkpoint(str(args.save_checkpoint))
            print(
                f"[Checkpoint] Saved {nbytes / 1e6:.1f} MB in {time.perf_counter() - ts:.2f}s -> {args.save_checkpoint}"
            )
        if recorder is not None:
            recorder.close()
        if log_f is not None:
            log_f.close()
        env.close()
        del brain
        print("Clean shutdown complete — GPU VRAM released.")


if __name__ == "__main__":
    main()
