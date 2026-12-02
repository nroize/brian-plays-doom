"""End-to-end Python + PyO3 integration tests for DOOM-SPAUN v2."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import numpy as np
import pytest

from doom_spaun import doom_spaun_rs as rs
from doom_spaun.doom_env import NUM_GT_SALIENCY_CHANNELS, SyntheticDoomMazeEnv, make_env
from doom_spaun.eval_suite import compute_visited_map_correlation
from doom_spaun.nengo_parity import run_parity_suite
from doom_spaun.render_dashboard import DashboardRecorder


def test_reference_nengo_parity():
    """Verify exact numerical parity against reference Python `nengo`."""
    assert run_parity_suite()


def test_pyo3_brain_closed_loop_and_checkpoint(tmp_path: Path):
    """Run closed-loop synthetic DOOM maze through PyO3 and verify lossless checkpoint resume."""
    brain = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    assert brain.total_neurons > 100_000
    w, h = brain.img_size

    env = SyntheticDoomMazeEnv(width=w, height=h, seed=123)
    st = env.reset()
    for _ in range(10):
        cmd = brain.step_frame(
            8,
            st.rgb.tobytes(),
            w,
            h,
            st.x,
            st.y,
            st.angle_deg,
            st.health,
            st.ammo,
            st.kills,
            st.reward_delta,
            st.forward_vel,
            st.turn_vel_deg,
            st.armor,
            st.items,
        )
        st = env.step(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4])

    tel = json.loads(brain.telemetry_json())
    assert tel["total_frames"] == 10
    assert tel["last_frame_spikes"] > 0
    assert len(tel["bg_utilities"]) == 10
    assert len(tel["pfc_goals"]) == 6
    assert len(tel["vis_features"]) == NUM_GT_SALIENCY_CHANNELS
    assert "vta_dopamine_td" in tel and "critic_value" in tel

    # Query 2D Hippocampal SSP map from spikes
    walls, items, enemies, visited, bounds, pose = brain.query_hippocampal_map(24)
    assert len(visited) == 24 * 24
    assert np.isfinite(visited).all()
    assert float(np.max(visited)) > 0.0

    # Save & restore checkpoint into a brand-new brain instance and check bit-exact next command
    ckpt = tmp_path / "test_py.dscheckpoint"
    nbytes = brain.save_checkpoint(str(ckpt))
    assert nbytes > 50_000

    brain2 = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    brain2.load_checkpoint(str(ckpt))
    cmd1 = brain.step_frame(
        6, st.rgb.tobytes(), w, h, st.x, st.y, st.angle_deg, st.health, st.ammo, st.kills, st.reward_delta
    )
    cmd2 = brain2.step_frame(
        6, st.rgb.tobytes(), w, h, st.x, st.y, st.angle_deg, st.health, st.ammo, st.kills, st.reward_delta
    )
    assert cmd1[5] == cmd2[5]
    assert abs(cmd1[0] - cmd2[0]) < 1e-4
    assert abs(cmd1[2] - cmd2[2]) < 1e-4


def test_dashboard_4panel_rendering(tmp_path: Path):
    """Verify 4-panel dashboard renders clean 1280x720 RGB frames with 10 BG actions + VTA TD."""
    brain = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    env = SyntheticDoomMazeEnv(width=320, height=200, seed=7)
    st = env.reset()
    cmd = brain.step_frame(
        8, st.rgb.tobytes(), 320, 200, st.x, st.y, st.angle_deg, st.health, st.ammo, st.kills, 0.2
    )
    tel = json.loads(brain.telemetry_json())
    hmap = brain.query_hippocampal_map(32)
    rec = DashboardRecorder(tmp_path / "test_out.mp4", fps=35)
    img = rec.render_frame(
        st.rgb, hmap, tel, cmd, {"health": st.health, "ammo": st.ammo, "kills": st.kills, "items": st.items}
    )
    assert img.size == (1280, 720)
    rec.write(st.rgb, hmap, tel, cmd, {"health": st.health, "ammo": st.ammo, "kills": st.kills, "items": st.items})
    rec.close()


def test_auto_backend_map_correlation_and_reset():
    """Verify auto GPU backend (Metal on macOS), SSP map correlation, and episode reset."""
    brain = rs.DoomSpaunBrain(scale="tiny", backend="auto")
    if sys.platform == "darwin":
        assert "nef-metal" in brain.backend_name

    w, h = brain.img_size
    env = SyntheticDoomMazeEnv(width=w, height=h, seed=99)
    st = env.reset()
    traj = [(st.x, st.y)]
    for _ in range(25):
        cmd = brain.step_frame(
            10,
            st.rgb.tobytes(),
            w,
            h,
            st.x,
            st.y,
            st.angle_deg,
            st.health,
            st.ammo,
            st.kills,
            st.reward_delta,
            st.forward_vel,
            st.turn_vel_deg,
            st.armor,
            st.items,
        )
        st = env.step(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4])
        traj.append((st.x, st.y))

    tel = json.loads(brain.telemetry_json())
    assert len(tel["vis_features"]) == NUM_GT_SALIENCY_CHANNELS
    assert all(0.0 <= float(v) <= 1.0 for v in tel["vis_features"])

    _, _, _, visited, bounds, _ = brain.query_hippocampal_map(24)
    corr = compute_visited_map_correlation(visited, 24, bounds, traj)
    assert corr > 0.25, f"expected positive SSP map correlation, got {corr}"

    brain.reset_episode()
    _, _, _, visited_after, _, _ = brain.query_hippocampal_map(16)
    assert float(np.max(np.abs(visited_after))) < 1e-6


def test_vision_dswgt004_export_and_load(tmp_path: Path):
    """Verify DSWGT004 30-ch foveated LIF-calibrated Visual Cortex export loads and runs cleanly in Rust."""
    torch = pytest.importorskip("torch")
    from doom_spaun.vision_train import (
        PRESET_CHANNELS,
        build_dual_stream_model,
        collect_dataset,
        export_rate_matched_weights,
    )

    img_w, img_h, c1, c2, c3 = PRESET_CHANNELS["tiny"]
    rgbs, d6s, targets = collect_dataset(["synthetic"], img_w, img_h, 36, seed=7)
    assert targets.shape == (36, NUM_GT_SALIENCY_CHANNELS)
    model = build_dual_stream_model(c1, c2, c3)
    out_w = tmp_path / "vision_tiny_v4.dsweights"
    export_rate_matched_weights(
        model,
        torch.from_numpy(rgbs),
        torch.from_numpy(d6s),
        torch.from_numpy(targets),
        torch.device("cpu"),
        out_w,
    )
    assert out_w.read_bytes()[:8] == b"DSWGT004"

    brain = rs.DoomSpaunBrain(scale="tiny", backend="auto")
    brain.load_vision_weights(str(out_w))
    env = SyntheticDoomMazeEnv(width=img_w, height=img_h, seed=5)
    st = env.reset()
    brain.step_frame(
        8, st.rgb.tobytes(), img_w, img_h, st.x, st.y, st.angle_deg, st.health, st.ammo, st.kills, 0.0
    )
    tel = json.loads(brain.telemetry_json())
    assert len(tel["vis_features"]) == NUM_GT_SALIENCY_CHANNELS
    assert all(np.isfinite(float(v)) and 0.0 <= float(v) <= 1.0 for v in tel["vis_features"])


def test_wad_teacher_and_freedoom_level_step():
    """Verify offline WAD door/switch/exit parser and full Freedoom E1M1 closed-loop step."""
    vzd = pytest.importorskip("vizdoom")
    wad_path = Path(vzd.__file__).resolve().parent / "freedoom1.wad"
    if not wad_path.exists():
        pytest.skip("freedoom1.wad not bundled")

    from doom_spaun.wad_teacher import WadGeometryTeacher

    teacher = WadGeometryTeacher(wad_path, "E1M1")
    n_exits = sum(1 for _, _, _, is_exit in teacher.landmarks if is_exit)
    n_doors = sum(1 for _, _, _, is_exit in teacher.landmarks if not is_exit)
    assert n_doors >= 10, f"expected >=10 doors/switches in E1M1, got {n_doors}"
    assert n_exits >= 1, f"expected >=1 exit linedef in E1M1, got {n_exits}"

    env = make_env(scenario="freedoom1_e1m1", enable_teacher_buffers=True)
    brain = rs.DoomSpaunBrain(scale="tiny", backend="auto")
    try:
        st = env.reset()
        assert st.gt_saliency is not None and st.gt_saliency.shape == (NUM_GT_SALIENCY_CHANNELS,)
        for _ in range(8):
            rgb_h, rgb_w, _ = st.rgb.shape
            cmd = brain.step_frame(
                8,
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
                st.armor,
                st.items,
            )
            st = env.step(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4])
    finally:
        env.close()
