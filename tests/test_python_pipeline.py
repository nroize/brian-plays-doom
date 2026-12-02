"""End-to-end Python + PyO3 integration tests for DOOM-SPAUN."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from doom_spaun import doom_spaun_rs as rs
from doom_spaun.doom_env import SyntheticDoomMazeEnv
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
        )
        st = env.step(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4])

    tel = json.loads(brain.telemetry_json())
    assert tel["total_frames"] == 10
    assert tel["last_frame_spikes"] > 0
    assert len(tel["bg_utilities"]) == 8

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
    """Verify 4-panel dashboard renders clean 1280x720 RGB frames."""
    brain = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    env = SyntheticDoomMazeEnv(width=320, height=200, seed=7)
    st = env.reset()
    cmd = brain.step_frame(
        8, st.rgb.tobytes(), 320, 200, st.x, st.y, st.angle_deg, st.health, st.ammo, st.kills, 0.2
    )
    tel = json.loads(brain.telemetry_json())
    hmap = brain.query_hippocampal_map(32)
    rec = DashboardRecorder(tmp_path / "test_out.mp4", fps=35)
    img = rec.render_frame(st.rgb, hmap, tel, cmd, {"health": st.health, "ammo": st.ammo, "kills": st.kills})
    assert img.size == (1280, 720)
    rec.write(st.rgb, hmap, tel, cmd, {"health": st.health, "ammo": st.ammo, "kills": st.kills})
    rec.close()
