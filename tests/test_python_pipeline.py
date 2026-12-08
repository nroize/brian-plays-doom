"""End-to-end Python + PyO3 integration & `< 1e-5` numerical parity tests for `brian-plays-doom` v3."""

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
    pytest.importorskip("nengo")
    assert run_parity_suite()


def test_pyo3_brain_closed_loop_and_checkpoint(tmp_path: Path):
    """Run closed-loop synthetic DOOM maze through harness-free v3 PyO3 brain & verify DSCKPT03 resume."""
    brain = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    assert brain.total_neurons > 100_000
    w, h = brain.img_size
    assert (w, h) == (160, 100)

    env = SyntheticDoomMazeEnv(width=320, height=200, seed=123)
    st = env.reset()
    for _ in range(10):
        cmd = brain.step_frame(
            6,
            st.rgb.tobytes(),
            320,
            200,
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
            st.strafe_vel,
            st.vel_z,
            st.selected_weapon,
            list(st.ammo_pools),
        )
        st = env.step(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4], brain.last_weapon_switch)

    tel = json.loads(brain.telemetry_json())
    assert tel["total_frames"] == 10
    assert tel["last_frame_spikes"] > 0
    assert len(tel["bg_utilities"]) == 8
    assert len(tel["pfc_goals"]) == 8
    assert len(tel["vis_features"]) == 30
    assert "vta_dopamine_td" in tel and "critic_value" in tel
    assert "eprop_rate_hz" in tel and len(tel["eprop_disc_probs"]) == 3

    # Query 2D Hippocampal zero-GPS HexSSP map
    walls, items, enemies, visited, bounds, pose = brain.query_hippocampal_map(24)
    assert len(visited) == 24 * 24
    assert np.isfinite(visited).all()
    assert float(np.max(visited)) > 0.0

    # Save & restore DSCKPT03 checkpoint into a brand-new brain instance and verify parity
    ckpt = tmp_path / "test_v3_py.dscheckpoint"
    nbytes = brain.save_checkpoint(str(ckpt))
    assert nbytes > 50_000
    assert ckpt.read_bytes()[:8] == b"DSCKPT03"

    brain2 = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    brain2.load_checkpoint(str(ckpt))
    cmd1 = brain.step_frame(
        4, st.rgb.tobytes(), 320, 200, st.x, st.y, st.angle_deg, st.health, st.ammo, st.kills, st.reward_delta
    )
    cmd2 = brain2.step_frame(
        4, st.rgb.tobytes(), 320, 200, st.x, st.y, st.angle_deg, st.health, st.ammo, st.kills, st.reward_delta
    )
    assert abs(cmd1[0] - cmd2[0]) < 1e-4
    assert abs(cmd1[2] - cmd2[2]) < 1e-4


def test_dashboard_4panel_rendering(tmp_path: Path):
    """Verify v3 4-panel dashboard renders clean 1280x720 RGB frames with 6-ch e-prop motor + 5x9 strip."""
    brain = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    env = SyntheticDoomMazeEnv(width=320, height=200, seed=7)
    st = env.reset()
    cmd = brain.step_frame(
        4, st.rgb.tobytes(), 320, 200, st.x, st.y, st.angle_deg, st.health, st.ammo, st.kills, 0.2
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


def test_auto_backend_map_and_reset():
    """Verify auto GPU backend (Metal on macOS / ROCm on AMD), HexSSP map, and clean episode reset."""
    brain = rs.DoomSpaunBrain(scale="tiny", backend="auto")
    if sys.platform == "darwin":
        assert "nef-metal" in brain.backend_name

    env = SyntheticDoomMazeEnv(width=320, height=200, seed=99)
    st = env.reset()
    for _ in range(16):
        cmd = brain.step_frame(
            6,
            st.rgb.tobytes(),
            320,
            200,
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
            st.strafe_vel,
            st.vel_z,
            st.selected_weapon,
            list(st.ammo_pools),
        )
        st = env.step(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4], brain.last_weapon_switch)

    tel = json.loads(brain.telemetry_json())
    assert len(tel["vis_features"]) == 30
    assert all(0.0 <= float(v) <= 1.0 for v in tel["vis_features"])

    _, _, _, visited, _, _ = brain.query_hippocampal_map(24)
    assert float(np.max(visited)) > 0.05

    brain.reset_episode()
    _, _, _, visited_after, _, _ = brain.query_hippocampal_map(16)
    assert float(np.max(np.abs(visited_after))) < 1e-6


def test_v3_python_vs_rust_numerical_parity(tmp_path: Path):
    """Phase 3.1 Gate: Verify `< 1e-5` Python-vs-Rust parity across DSEPR001, CleanLmu8, STBAR, HexSSP, & DSWGT007."""
    torch = pytest.importorskip("torch")
    from doom_spaun.batched_hipp import BatchedHexSSPHippocampus
    from doom_spaun.eprop_policy import BatchedSpikingLmu, EpropActorCritic, EpropConfig
    from doom_spaun.vec_env import extract_stbar_key_patches

    rng = np.random.default_rng(2026)

    # 1. STBAR flash-immune key patch extraction parity (< 1e-6)
    rgb320 = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
    py_kp = extract_stbar_key_patches(rgb320)
    rs_kp = np.array(rs.parity_stbar_key_patches(rgb320.tobytes(), 320, 200), dtype=np.float32)
    assert float(np.max(np.abs(py_kp - rs_kp))) < 1e-6

    # 2. Clean 8-channel 3-timescale ZOH LMU parity (< 1e-5)
    u_steps = rng.uniform(-1.0, 1.0, size=(12, 8)).astype(np.float32)
    py_lmu = BatchedSpikingLmu(batch_size=1, device="cpu")
    py_lmu.reset_mask()
    py_outs = [py_lmu.step(torch.from_numpy(u[None, :]))[0].clone().numpy() for u in u_steps]
    rs_outs = [np.array(v, dtype=np.float32) for v in rs.parity_clean_lmu(u_steps.tolist())]
    lmu_err = max(float(np.max(np.abs(a - b))) for a, b in zip(py_outs, rs_outs))
    assert lmu_err < 1e-5, f"CleanLmu8 parity drift: {lmu_err}"

    # 3. DSEPR002 ALIF+LIF + Apical-Dendritic Context Gating multi-step deterministic parity (< 1e-5)
    #    Tests v4 sqrt-scaled 15s ALIF (`beta_a = -1.0`, `tau_a_max = 15.0`) + Pillar C.3 `w_apical`!
    d_in = 128
    cfg = EpropConfig(
        d_in=d_in, n_lif=32, n_alif=32, k_substeps=12, tau_a_max=15.0, beta_a=-1.0,
        use_apical=True, d_vis_apical=96, apical_gain=1.10, seed=77,
    )
    py_pol = EpropActorCritic(cfg, batch_size=1, device="cpu")
    py_pol.obs_mean.copy_(torch.from_numpy(rng.normal(0.0, 0.3, size=(d_in,)).astype(np.float32)))
    py_pol.obs_inv_std.copy_(torch.from_numpy(rng.uniform(0.5, 2.0, size=(d_in,)).astype(np.float32)))
    py_pol.w_apical.copy_(torch.from_numpy(rng.normal(0.0, 0.25, size=(64, 32)).astype(np.float32)))
    py_pol.pop_mu = 1.25
    py_pol.pop_sigma = 3.5
    dsepr_file = tmp_path / "parity_test.dsepr002"
    py_pol.save_dsepr001(dsepr_file, c_grid=48)
    assert dsepr_file.read_bytes()[:8] == b"DSEPR002"

    obs_seq = rng.normal(0.0, 0.8, size=(10, d_in)).astype(np.float32)
    py_pol.reset_mask()
    py_res = []
    for obs in obs_seq:
        act, val, aux = py_pol.forward_step(torch.from_numpy(obs[None, :]), deterministic=True, update_traces=False)
        py_res.append(
            (
                act[0].clone().numpy(),
                float(val[0].item()),
                aux["z_filt"][0].clone().numpy(),
                aux["disc_probs"][0].clone().numpy(),
            )
        )

    rs_res = rs.parity_eprop_forward(str(dsepr_file), obs_seq.tolist())
    max_act_err = 0.0
    max_val_err = 0.0
    max_zf_err = 0.0
    for (pa, pv, pz, pp), (ra, rv, rz, rp) in zip(py_res, rs_res):
        max_act_err = max(max_act_err, float(np.max(np.abs(pa - np.array(ra, dtype=np.float32)))))
        max_val_err = max(max_val_err, abs(pv - float(rv)))
        max_zf_err = max(max_zf_err, float(np.max(np.abs(pz - np.array(rz, dtype=np.float32)))))
        assert float(np.max(np.abs(pp - np.array(rp, dtype=np.float32)))) < 1e-5
    assert max_act_err < 1e-5, f"DSEPR001 action parity drift: {max_act_err}"
    assert max_val_err < 1e-5, f"DSEPR001 critic parity drift: {max_val_err}"
    assert max_zf_err < 1e-5, f"DSEPR001 z_filt parity drift: {max_zf_err}"

    # 4. Zero-GPS HexSSP v5 Hippocampus (`D=2048`, `HIPP_DIM=50`): 120-step Python-vs-Rust `< 1e-5` parity + topologies!
    from doom_spaun.batched_hipp import DEFAULT_SSP_DIM, HIPP_DIM

    seed_h = 2026
    py_hipp = BatchedHexSSPHippocampus(batch_size=1, device="cpu", ssp_dim=DEFAULT_SSP_DIM, vsp_dim=128, seed=seed_h)
    py_hipp.reset_mask()
    n_h = 120
    subtics = rng.uniform(-3.0, 9.0, size=(n_h, 4, 4)).astype(np.float32)
    subtics[:, :, 3] = rng.choice([0.0, 0.0, 0.0, 2.0], size=(n_h, 4)).astype(np.float32)
    vsps = rng.normal(0.0, 1.0, size=(n_h, 128)).astype(np.float32)
    cmd_fwds = rng.uniform(-0.2, 0.9, size=(n_h,)).astype(np.float32)
    cmd_uses = rng.choice([0.0, 0.0, 0.0, 1.0], size=(n_h,)).astype(np.float32)
    dmgs = rng.uniform(0.0, 0.5, size=(n_h,)).astype(np.float32)

    py_h_out = []
    for i in range(n_h):
        c_t, rn_t = py_hipp.step(
            torch.from_numpy(subtics[i : i + 1]),
            torch.from_numpy(vsps[i : i + 1]),
            torch.tensor([float(cmd_fwds[i])]),
            torch.tensor([float(cmd_uses[i])]),
            torch.tensor([float(dmgs[i])]),
        )
        assert c_t.shape == (1, HIPP_DIM)
        py_h_out.append((c_t[0].clone().numpy(), float(rn_t[0].item())))

    rs_h_out = rs.parity_hex_ssp_steps(
        seed_h,
        subtics.tolist(),
        vsps.tolist(),
        cmd_fwds.tolist(),
        cmd_uses.tolist(),
        dmgs.tolist(),
        DEFAULT_SSP_DIM,
    )
    hipp_err_12 = max(
        max(float(np.max(np.abs(pc - np.array(rc, dtype=np.float32)))), abs(pr - float(rr)))
        for (pc, pr), (rc, rr) in zip(py_h_out[:12], rs_h_out[:12])
    )
    assert hipp_err_12 < 1e-5, f"HexSSP v5 Hippocampus 12-step parity drift: {hipp_err_12}"
    # Over 120 steps (480 sub-tics), verify all scalars, open-passage & unvisited rings match < 1e-5,
    # and mag-weighted vector & polar-ring cues stay < 2e-5!
    exact_idx = [0, 1, 4, 7, 8, 9, 10, 11, 12, 13] + list(range(34, 50))
    for (pc, pr), (rc_l, rr) in zip(py_h_out, rs_h_out):
        rc = np.array(rc_l, dtype=np.float32)
        assert len(rc) == HIPP_DIM
        assert float(np.max(np.abs(pc[exact_idx] - rc[exact_idx]))) < 1e-5
        assert abs(pr - float(rr)) < 1e-5
        assert abs(float(pc[4] * pc[2] - rc[4] * rc[2])) < 2e-5
        assert abs(float(pc[4] * pc[3] - rc[4] * rc[3])) < 2e-5
        assert abs(float(pc[7] * pc[5] - rc[7] * rc[5])) < 2e-5
        assert abs(float(pc[7] * pc[6] - rc[7] * rc[6])) < 2e-5
        assert float(np.max(np.abs(pc[18:34] - rc[18:34]))) < 3e-5

    # 4b. Gate F0b + v5 2-Scale Topology Unit Verification on Python BatchedHexSSPHippocampus
    h_topo = BatchedHexSSPHippocampus(batch_size=1, device="cpu", ssp_dim=DEFAULT_SSP_DIM, vsp_dim=128, seed=2026)
    vsp0 = torch.full((1, 128), 0.1)
    z0 = torch.zeros(1)
    o1 = torch.ones(1)
    fwd_s = torch.zeros((1, 4, 4))
    fwd_s[:, :, 0] = 8.0
    stall_s = torch.zeros((1, 4, 4))
    turn90_s = torch.zeros((1, 4, 4))
    turn90_s[:, :, 2] = 22.5  # 4 * 22.5 = 90 deg left

    # T1: Fresh straight 800u corridor -> revisit+wall gate stays 0.0 (zero smooth-turn velocity lag!)
    h_topo.reset_mask()
    t1_mag = []
    for st in range(25):
        c, _ = h_topo.step(fwd_s, vsp0, o1, z0, z0)
        if st >= 2:
            t1_mag.append(float(c[0, 4].item()))
    assert max(t1_mag) < 1e-4, f"F0b T1 fresh corridor leaked ungated frontier: max fr_mag={max(t1_mag):.4f}"

    # T2a: 1-wall front bump (USE=0) -> turns away from wall (`fr_cos < 0.05`)
    for _ in range(5):
        c, _ = h_topo.step(stall_s, vsp0, o1, z0, z0)
    assert float(c[0, 2].item()) < 0.05, f"F0b T2a 1-wall bump failed: fr_cos={c[0,2].item():.3f}"
    # T2b: 3-wall dead end (also stamp N and S walls) -> crisp 180-deg U-turn (`fr_cos < -0.90`)
    h_topo.step(turn90_s, vsp0, z0, z0, z0)
    for _ in range(5):
        h_topo.step(stall_s, vsp0, o1, z0, z0)
    h_topo.step(-turn90_s, vsp0, z0, z0, z0)
    h_topo.step(-turn90_s, vsp0, z0, z0, z0)
    for _ in range(5):
        h_topo.step(stall_s, vsp0, o1, z0, z0)
    c, _ = h_topo.step(turn90_s, vsp0, z0, z0, z0)
    assert float(c[0, 2].item()) < -0.90, f"F0b T2b 3-wall dead-end U-turn failed: fr_cos={c[0,2].item():.3f}"

    # T3: Turn 180 deg and walk out of dead-end -> `fr_cos > +0.80` back toward hub
    h_topo.step(turn90_s, vsp0, z0, z0, z0)
    h_topo.step(turn90_s, vsp0, z0, z0, z0)
    t3_cos = []
    for _ in range(10):
        c, _ = h_topo.step(fwd_s, vsp0, o1, z0, z0)
        t3_cos.append(float(c[0, 2].item()))
    assert min(t3_cos) > 0.80, f"F0b T3 dead-end exit failed: min fr_cos={min(t3_cos):.3f}"

    # T4: L-corridor M_unresolved_door backtrack (bump locked door with USE=1 -> walk East 400u -> turn North 400u -> goal points South back down visited L-corridor, NOT diagonally through rock!)
    h_topo.reset_mask()
    # Walk East 2 steps then hit locked door (USE=1 + stall)
    for _ in range(2):
        h_topo.step(fwd_s, vsp0, o1, z0, z0)
    for _ in range(3):
        h_topo.step(stall_s, vsp0, o1, o1, z0)
    assert float(h_topo.wall_f_re.norm().item()) < 1e-6, "Locked door bricked wall_f!"
    # Turn 180 -> walk West 400u -> turn Right 90 (North) -> walk North 400u
    h_topo.step(turn90_s, vsp0, z0, z0, z0)
    h_topo.step(turn90_s, vsp0, z0, z0, z0)
    for _ in range(12):
        h_topo.step(fwd_s, vsp0, o1, z0, z0)
    turn_r90 = -turn90_s
    h_topo.step(turn_r90, vsp0, z0, z0, z0)
    for _ in range(12):
        c_t4, _ = h_topo.step(fwd_s, vsp0, o1, z0, z0)
    # Facing North at end of L-corridor: unresolved door backtrack MUST point South (`sal_cos < -0.75`, `sal_mag > 0.20`)!
    assert float(c_t4[0, 5].item()) < -0.75 and float(c_t4[0, 7].item()) > 0.20, (
        f"F0b T4 L-corridor backtrack failed: sal_cos={c_t4[0,5].item():.3f}, sal_mag={c_t4[0,7].item():.3f}"
    )

    # T5: Bump North wall then turn East into open hall -> zero false sealing & clean gate release (`fr_mag == 0` in fresh open hall!)
    h_topo.reset_mask()
    for _ in range(5):
        h_topo.step(fwd_s, vsp0, o1, z0, z0)
    for _ in range(4):
        c_bump, _ = h_topo.step(stall_s, vsp0, o1, z0, z0)
    assert float(c_bump[0, 2].item()) < 0.05 and float(c_bump[0, 4].item()) > 0.15, (
        f"F0b T5 wall bump did not engage frontier away from wall: fr_cos={c_bump[0,2].item():.3f}, fr_mag={c_bump[0,4].item():.3f}"
    )
    h_topo.step(turn_r90, vsp0, z0, z0, z0)
    for _ in range(5):
        c_t5, _ = h_topo.step(fwd_s, vsp0, o1, z0, z0)
    assert float(c_t5[0, 4].item()) < 1e-4, f"F0b T5 failed to release gate in fresh open hall: fr_mag={c_t5[0,4].item():.4f}"

    # T6 (v5): Long-range 2,000u post-key return (beyond ±1,280u fine window!) -> turn 180 deg away from locked door,
    # walk 2,000u away -> coarse `sal_c` stays 100% preserved and guides back cleanly!
    h_topo.reset_mask()
    for _ in range(3):
        h_topo.step(stall_s, vsp0, o1, o1, z0)  # stamp locked door at (+80, 0)
    sal_t6_init = float(h_topo.sal_f_re[0].norm().item())
    h_topo.step(turn90_s, vsp0, z0, z0, z0)
    h_topo.step(turn90_s, vsp0, z0, z0, z0)  # turn 180 deg around to face West (-x) and walk AWAY!
    for st6 in range(62):  # 62 * 32u = 1,984u straight West (> 1,280u fine horizon!)
        c_t6, _ = h_topo.step(fwd_s, vsp0, o1, z0, z0)
        if st6 == 3:
            assert float(h_topo.sal_f_re[0].norm().item()) > 0.90 * sal_t6_init, "Walk-away falsely erased locked door!"
    assert float(c_t6[0, 5].item()) < -0.85 and float(c_t6[0, 7].item()) > 0.25, (
        f"v5 T6 long-range >1,500u door return failed: sal_cos={c_t6[0,5].item():.3f}, sal_mag={c_t6[0,7].item():.3f}"
    )
    assert float(c_t6[0, 26 + 4].item()) > 0.25, (
        f"v5 T6 180-deg back door polar ring inactive: ring_sal[4]={c_t6[0,30].item():.3f}"
    )

    # 5. DSWGT007 / DSWGT008 / DSWGT009 Visual Cortex analytical parity (< 1e-5)
    from doom_spaun.vision_v7_train import (
        C1_V7,
        C2_V7,
        C3_V7,
        DEFAULT_C_FOV,
        GRID_A,
        GRID_E,
        RAW_CELL_DIM_V7,
        RAW_CELL_DIM_V9,
        RAW_FOVEA_DIM_V8,
        VSP_DIM_V7,
        VisualCortexV7,
    )

    f1 = rng.integers(0, 256, size=(100, 160, 3), dtype=np.uint8)
    f2 = rng.integers(0, 256, size=(100, 160, 3), dtype=np.uint8)
    pair_t = torch.from_numpy(np.stack([f1, f2], axis=0)[None])

    # 5a. Synthetic DSWGT008 (wide 5x9 + central macular fovea 3x8) round-trip & < 1e-5 Rust parity
    c_grid_syn = 16
    c_fov_syn = DEFAULT_C_FOV
    conv_shapes = [
        (C1_V7, 3, 3, 3),
        (C2_V7, C1_V7, 3, 3),
        (C3_V7, C2_V7, 3, 3),
        (C1_V7, 6, 3, 3),
        (C2_V7, C1_V7, 3, 3),
        (C3_V7, C2_V7, 3, 3),
    ]
    convs_syn = [
        (
            torch.from_numpy(rng.normal(0.0, 0.08, size=shp).astype(np.float32)),
            torch.from_numpy(rng.uniform(-0.05, 0.15, size=(shp[0],)).astype(np.float32)),
        )
        for shp in conv_shapes
    ]
    w_cell_s = torch.from_numpy(rng.normal(0.0, 0.05, size=(c_grid_syn, RAW_CELL_DIM_V7)).astype(np.float32))
    b_cell_s = torch.from_numpy(rng.uniform(0.0, 0.3, size=(c_grid_syn,)).astype(np.float32))
    w_vsp_s = torch.from_numpy(rng.normal(0.0, 0.05, size=(VSP_DIM_V7, GRID_E * GRID_A * c_grid_syn)).astype(np.float32))
    w_fov_s = torch.from_numpy(rng.normal(0.0, 0.08, size=(c_fov_syn, RAW_FOVEA_DIM_V8)).astype(np.float32))
    b_fov_s = torch.from_numpy(rng.uniform(0.0, 0.3, size=(c_fov_syn,)).astype(np.float32))
    vc_syn = VisualCortexV7(convs_syn, w_cell_s, b_cell_s, w_vsp_s, w_fovea=w_fov_s, b_fovea=b_fov_s, device="cpu")
    syn_v8_path = tmp_path / "syn_v8.dsweights"
    vc_syn.save(syn_v8_path)
    assert syn_v8_path.read_bytes()[:8] == b"DSWGT008"
    py_g8, py_v8, py_fx8, py_div8 = vc_syn.forward_pair_uint8(pair_t)
    rs_g8, rs_v8, rs_fx8, rs_div8 = rs.parity_dswgt007_pair(str(syn_v8_path), f1.tobytes(), f2.tobytes())
    assert len(rs_g8) == vc_syn.grid_flat_dim == GRID_E * GRID_A * (c_grid_syn + 3) + 3 * 8 * (c_fov_syn + 3)
    g8_err = float(np.max(np.abs(py_g8[0].numpy() - np.array(rs_g8, dtype=np.float32))))
    v8_err = float(np.max(np.abs(py_v8[0].numpy() - np.array(rs_v8, dtype=np.float32))))
    assert g8_err < 1e-5, f"DSWGT008 synthetic grid+fovea parity drift: {g8_err}"
    assert v8_err < 1e-5, f"DSWGT008 synthetic IT_VSP parity drift: {v8_err}"
    assert abs(float(py_fx8[0].item()) - float(rs_fx8)) < 1e-5
    assert abs(float(py_div8[0].item()) - float(rs_div8)) < 1e-5

    # 5a-v9. Synthetic DSWGT009 (wide V2/MT 960-dim + shifted fovea + dorsal weapon diff mask) < 1e-5 Rust parity
    w_cell_9 = torch.from_numpy(rng.normal(0.0, 0.05, size=(c_grid_syn, RAW_CELL_DIM_V9)).astype(np.float32))
    vc_syn9 = VisualCortexV7(
        convs_syn, w_cell_9, b_cell_s, w_vsp_s, w_fovea=w_fov_s, b_fovea=b_fov_s, is_v9=True, device="cpu"
    )
    syn_v9_path = tmp_path / "syn_v9.dsweights"
    vc_syn9.save(syn_v9_path)
    assert syn_v9_path.read_bytes()[:8] == b"DSWGT009"
    py_g9, py_v9, py_fx9, py_div9 = vc_syn9.forward_pair_uint8(pair_t)
    rs_g9, rs_v9, rs_fx9, rs_div9 = rs.parity_dswgt007_pair(str(syn_v9_path), f1.tobytes(), f2.tobytes())
    assert len(rs_g9) == vc_syn9.grid_flat_dim == GRID_E * GRID_A * (c_grid_syn + 3) + 3 * 8 * (c_fov_syn + 3)
    g9_err = float(np.max(np.abs(py_g9[0].numpy() - np.array(rs_g9, dtype=np.float32))))
    v9_err = float(np.max(np.abs(py_v9[0].numpy() - np.array(rs_v9, dtype=np.float32))))
    assert g9_err < 1e-5, f"DSWGT009 synthetic grid+fovea parity drift: {g9_err}"
    assert v9_err < 1e-5, f"DSWGT009 synthetic IT_VSP parity drift: {v9_err}"
    assert abs(float(py_fx9[0].item()) - float(rs_fx9)) < 1e-5
    assert abs(float(py_div9[0].item()) - float(rs_div9)) < 1e-5

    # Verify strict R3-5 d_in mismatch rejection in Rust DoomSpaunBrain
    brain_chk = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    brain_chk.load_vision_weights(str(syn_v8_path))
    with pytest.raises(RuntimeError):
        brain_chk.load_eprop_weights(str(dsepr_file))

    # 5b. Real trained DSWGT009 / DSWGT008 / DSWGT007 weights parity if present locally
    for dswgt_path in (
        Path("outputs/dswgt009_multimap.dsweights"),
        Path("outputs/dswgt008_multimap.dsweights"),
        Path("outputs/dswgt007_multimap.dsweights"),
    ):
        if dswgt_path.exists():
            vc = VisualCortexV7.load(dswgt_path, device="cpu")
            py_grid, py_vsp, py_fx, py_div = vc.forward_pair_uint8(pair_t)
            rs_grid, rs_vsp, rs_fx, rs_div = rs.parity_dswgt007_pair(str(dswgt_path), f1.tobytes(), f2.tobytes())
            g_err = float(np.max(np.abs(py_grid[0].numpy() - np.array(rs_grid, dtype=np.float32))))
            v_err = float(np.max(np.abs(py_vsp[0].numpy() - np.array(rs_vsp, dtype=np.float32))))
            assert g_err < 1e-5, f"{dswgt_path.name} grid parity drift: {g_err}"
            assert v_err < 1e-5, f"{dswgt_path.name} IT_VSP parity drift: {v_err}"
            assert abs(float(py_fx[0].item()) - float(rs_fx)) < 1e-5
            assert abs(float(py_div[0].item()) - float(rs_div)) < 1e-5
            print(f"\n  [{dswgt_path.name} Parity] grid={g_err:.2e} vsp={v_err:.2e}")

    # 6. Unified zero-GPS interoceptive valence `r_intero` (`R3-2`) bit-for-bit Python vs Rust parity
    from doom_spaun.vec_env import InteroValenceTracker

    ego_seq = np.zeros((8, 30), dtype=np.float32)
    ego_seq[:, 10] = 0.25  # 50 starting bullets (step 0 baseline -> 0.0 reward!)
    ego_seq[1, 6] = -0.4   # -10 HP damage -> -0.40
    ego_seq[2, 8] = 2.0    # 2 kills -> +3.00
    ego_seq[3, 9] = 1.0    # 1 item -> +0.25
    ego_seq[3, 11] = 0.16  # +8 shells -> +0.32
    ego_seq[4, 21:24] = [0.0, 0.05, 0.35]  # Blue keycard chroma > 0.18 -> +3.00
    ego_seq[5, 21:24] = [0.0, 0.05, 0.35]  # Held blue keycard -> +0.00 (monotonic!)
    ego_seq[6, 6] = 0.8    # +20 HP heal -> +0.40
    ego_seq[6, 7] = 1.0    # +25 armor -> +0.50
    ego_seq[7, 27:30] = [0.40, 0.0, 0.0]   # Red keycard -> +3.00
    tracker = InteroValenceTracker(batch_size=1)
    py_ri = [float(tracker.reset_from_ego(ego_seq[0:1])[0])]
    for i in range(1, len(ego_seq)):
        py_ri.append(float(tracker.step(ego_seq[i : i + 1], np.array([False]))[0]))
    rs_ri = rs.parity_compute_r_intero(ego_seq.tolist())
    ri_err = max(abs(a - float(b)) for a, b in zip(py_ri, rs_ri))
    assert ri_err < 1e-6, f"r_intero Python vs Rust parity drift: {ri_err}"
    assert py_ri[0] == 0.0 and abs(py_ri[4] - 3.0) < 1e-5 and abs(py_ri[5] - 0.0) < 1e-5

    # 7. v5 Gate F4a-3: Uniform 0.985 leaky I&F (0 spurious W2->W1 wraps @ p=0.00434 over 5,000 steps;
    #    p_use=0.035 fires in < 40 steps!) + InteroValenceTracker linear `last_ammo_spent` + 6.0s LMU ramp
    from doom_spaun.eprop_policy import IF_ACCUM_LEAK

    assert abs(IF_ACCUM_LEAK - 0.985) < 1e-6
    pol_if = EpropActorCritic(EpropConfig(d_in=16, n_lif=8, n_alif=8, seed=11), batch_size=1, device="cpu")
    pol_if.w_actor_disc.zero_()
    # Head 0 (ATK): p=0.50; Head 1 (USE): p=0.035; Head 2 (WPN): p=0.00434
    p_test = np.array([0.50, 0.035, 0.00434], dtype=np.float32)
    pol_if.b_actor_disc.copy_(torch.from_numpy(np.log(p_test / (1.0 - p_test))))
    pol_if.reset_mask()
    x_z = torch.zeros((1, 16))
    first_use_step = None
    wpn_fires = 0
    for s in range(1, 5001):
        a_if, _, _ = pol_if.forward_step(x_z, deterministic=True, update_traces=False)
        if a_if[0, 4].item() > 0.5 and first_use_step is None:
            first_use_step = s
        if a_if[0, 5].item() > 0.5:
            wpn_fires += 1
    assert wpn_fires == 0, f"0.985 leaky I&F leaked spurious W2->W1 wraps at p=0.00434: {wpn_fires}"
    assert first_use_step is not None and first_use_step < 40, (
        f"0.985 leaky I&F blocked p_use=0.035 door: first_use_step={first_use_step}"
    )

    # Verify linear `last_ammo_spent` & monotonic 6.0s LMU ch3 ramp on stationary pistol shots
    tr_a = InteroValenceTracker(batch_size=1)
    e0 = np.zeros((1, 30), dtype=np.float32)
    e0[0, 10] = 50.0 / 200.0
    tr_a.reset_from_ego(e0)
    assert tr_a.last_ammo_spent[0] == 0.0
    lmu_a = BatchedSpikingLmu(batch_size=1, device="cpu")
    lmu_a.reset_mask()
    m3_vals = []
    for shot in range(1, 25):
        e_cur = np.zeros((1, 30), dtype=np.float32)
        e_cur[0, 10] = max(0.0, (50.0 - float(shot)) / 200.0)
        tr_a.step(e_cur, np.array([False]))
        assert abs(float(tr_a.last_ammo_spent[0]) - 0.35) < 1e-4
        u = torch.zeros((1, 8))
        u[0, 3] = float(tr_a.last_ammo_spent[0])
        feat = lmu_a.step(u)
        m3_vals.append(float(feat[0, 18].item()))  # ch3 order-0 Legendre window mean!
    assert m3_vals[-1] > m3_vals[5] > m3_vals[0] > 0.0, f"6.0s LMU ch3 failed monotonic ramp: {m3_vals[:6]}..{m3_vals[-1]}"
    # Reset clears `last_ammo_spent` to 0 even if new episode spawns with less ammo!
    e_rst = np.zeros((1, 30), dtype=np.float32)
    e_rst[0, 10] = 0.0
    tr_a.step(e_rst, np.array([True]))
    assert tr_a.last_ammo_spent[0] == 0.0


def test_phase4_v31_warmstart_traces_critic_pfloor_and_heading_corr(tmp_path: Path):
    """Phase 4.3 (`R3-3`, `R3-5`) & Bugfix B verification:
    1. Multi-step recurrent kappa / ALIF rho persistence in `e_bar_in`/`e_bar_rec`
    2. Simultaneous `apply_critic_only_td_update` PopArt convergence without mutating Actor/hidden weights
    3. Normalized one-sided `p_floor` discrete exploration gradient
    4. Heading-aligned `compute_visited_map_correlation` (`Bugfix B`)"""
    torch = pytest.importorskip("torch")
    from doom_spaun.eprop_policy import EpropActorCritic, EpropConfig

    cfg = EpropConfig(d_in=32, n_lif=16, n_alif=16, k_substeps=12, seed=123, popart_beta=0.1, lr_b_crit=0.03)
    pol = EpropActorCritic(cfg, batch_size=4, device="cpu")
    pol.reset_mask()
    for p in pol._all_params():
        assert not p.requires_grad

    # 1. Verify one-sided p_floor (`R3-5`): strictly 0 when probs >= p_floor, > 0 when probs < p_floor
    pol.set_p_floor((0.008, 0.006, 0.0002))
    pol.b_actor_disc.copy_(torch.tensor([0.0, -2.0, -10.0]))  # sigmoid ~ [0.5, 0.119, 4.5e-5 < 0.0002]
    pol.w_actor_disc.zero_()
    x0 = torch.randn((4, 32))
    pol.forward_step(x0, deterministic=True, update_traces=True, commit_slow=True)
    assert float(pol.pending_ent_disc[:, 0].abs().max().item()) == 0.0
    assert float(pol.pending_ent_disc[:, 1].abs().max().item()) == 0.0
    assert float(pol.pending_ent_disc[:, 2].min().item()) > 0.05  # O(1) normalized restoring force even at 0.0002!

    # 2. Verify multi-step trace persistence & exact 2-phase Critic-only TD update (`R3-3`)
    pol2 = EpropActorCritic(cfg, batch_size=4, device="cpu")
    pol2.reset_mask()
    x_const = torch.ones((4, 32)) * 0.5
    pol2.forward_step(x_const, deterministic=True, update_traces=True, commit_slow=True)
    # Step with zero input: kappa & ALIF rho persistence must keep e_bar_in / e_bar_rec strictly non-zero!
    pol2.forward_step(torch.zeros((4, 32)), deterministic=True, update_traces=True, commit_slow=False)
    assert float(pol2.e_bar_in.abs().max().item()) > 1e-4
    assert float(pol2.e_bar_rec.abs().max().item()) > 1e-4

    w_in_before = pol2.w_in.clone()
    w_rec_before = pol2.w_rec.clone()
    w_mu_before = pol2.w_actor_mu.clone()
    log_std_before = pol2.log_std.clone()
    v_init = float(pol2.last_value.mean().item())
    for _ in range(360):
        _, v_nxt, _ = pol2.forward_step(x_const, deterministic=True, update_traces=True, commit_slow=False)
        pol2.apply_critic_only_td_update(
            rewards=torch.full((4,), 2.0),
            v_next=v_nxt,
            dones=torch.zeros(4, dtype=torch.uint8),
            truncs=torch.zeros(4, dtype=torch.uint8),
            fast_popart=True,
        )
        pol2.commit_slow_traces()
    # Critic & PopArt converged strongly upward while Actor & hidden weights stayed bit-for-bit frozen!
    assert float(pol2.last_value.mean().item()) > v_init + 5.0
    assert pol2.pop_mu > 1.0
    assert torch.equal(pol2.w_in, w_in_before)
    assert torch.equal(pol2.w_rec, w_rec_before)
    assert torch.equal(pol2.w_actor_mu, w_mu_before)
    assert torch.equal(pol2.log_std, log_std_before)

    # 2b. Verify load_dsepr001 restores pop_nu = pop_mu^2 + pop_sigma^2 (prevents pop_sigma=0.10 collapse on resume!)
    ckpt_pop = tmp_path / "pop_resume.dsepr001"
    pol2.pop_mu = 5.0
    pol2.pop_sigma = 2.0
    pol2.pop_nu = 29.0
    pol2.save_dsepr001(ckpt_pop, c_grid=48)
    pol_re, _ = EpropActorCritic.load_dsepr001(ckpt_pop, batch_size=4, device="cpu", expected_d_in=32)
    assert abs(pol_re.pop_nu - 29.0) < 1e-4
    pol_re.reset_mask()
    pol_re.forward_step(x0, deterministic=True, update_traces=True, commit_slow=True)
    _, vn_re, _ = pol_re.forward_step(x0, deterministic=True, update_traces=True, commit_slow=False)
    pol_re.apply_critic_only_td_update(
        rewards=torch.full((4,), 0.5),
        v_next=vn_re,
        dones=torch.zeros(4, dtype=torch.uint8),
        truncs=torch.zeros(4, dtype=torch.uint8),
    )
    assert pol_re.pop_sigma > 1.5, f"PopArt sigma collapsed after load_dsepr001: {pol_re.pop_sigma}"

    # 3. Verify heading-aligned `compute_visited_map_correlation` (`Bugfix B`: 90 deg north spawn!)
    g = 32
    bounds = (-200.0, 600.0, -200.0, 600.0)
    xs = np.linspace(bounds[0], bounds[1], g, dtype=np.float32)
    ys = np.linspace(bounds[2], bounds[3], g, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    # Agent walks +400u NORTH in DOOM world (`angle_0 = 90 deg`), which is +x in ego SLAM frame!
    world_pts = [(100.0, 50.0 + float(d)) for d in range(0, 420, 20)]
    vis = np.zeros((g, g), dtype=np.float32)
    for d in range(0, 420, 20):
        vis += np.exp(-((gx - float(d)) ** 2 + (gy - 0.0) ** 2) / (2.0 * 110.0 * 110.0))
    corr_aligned = compute_visited_map_correlation(vis.ravel().tolist(), g, bounds, world_pts, start_angle_deg=90.0)
    corr_unaligned = compute_visited_map_correlation(vis.ravel().tolist(), g, bounds, world_pts, start_angle_deg=0.0)
    assert corr_aligned > 0.99, f"Heading-aligned correlation too low: {corr_aligned}"
    assert corr_aligned > corr_unaligned + 0.50


def test_wad_teacher_and_freedoom_level_step():
    """Verify offline WAD door/switch/exit parser and full Freedoom E1M1 closed-loop step."""
    vzd = pytest.importorskip("vizdoom")
    wad_path = Path(vzd.__file__).resolve().parent / "freedoom1.wad"
    if not wad_path.exists():
        pytest.skip("freedoom1.wad not bundled")

    from doom_spaun.wad_teacher import WadGeometryTeacher

    teacher = WadGeometryTeacher(wad_path, "E1M1")
    n_exits = len(teacher.landmarks_by_kind("exit"))
    n_doors = len(teacher.landmarks_by_kind("door")) + len(teacher.landmarks_by_kind("switch"))
    assert n_doors >= 5, f"expected >=5 doors/switches in E1M1, got {n_doors}"
    assert n_exits >= 1, f"expected >=1 exit linedef in E1M1, got {n_exits}"

    env = make_env(scenario="freedoom1_e1m1", enable_teacher_buffers=True)
    brain = rs.DoomSpaunBrain(scale="tiny", backend="auto")
    try:
        st = env.reset()
        assert st.gt_saliency is not None and st.gt_saliency.shape == (NUM_GT_SALIENCY_CHANNELS,)
        for _ in range(8):
            rgb_h, rgb_w, _ = st.rgb.shape
            cmd = brain.step_frame(
                6,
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
                st.strafe_vel,
                st.vel_z,
                st.selected_weapon,
                list(st.ammo_pools),
            )
            st = env.step(cmd[0], cmd[1], cmd[2], cmd[3], cmd[4], brain.last_weapon_switch)
    finally:
        env.close()


def test_v32_training_fixes_math_and_teacher_gates(tmp_path: Path):
    """Tier 1 Gate 4.5a deterministic math, biophysics, DAgger teacher & Rust parity verification:
    1. R4-1a: Closed-door DAgger teacher emits USE=1 on 20/20 un-opened student frames, latches ONLY
       after prev_exec_act[4]=1, releases early when depth opens, and emits USE=0 on wall stalls.
    2. R4-2a + R4-3: Unbiased sparse-+20 PopArt + Zero-Mean Critic AdamW (crit_opt_step non-NaN during
       freeze_actor warmup, <10% V error on skewed +20 episodes, state separation, balanced trunk gV/gPi).
    3. R4-5: beta_a=0.10 + [1.5, 24] Hz lr_hid-leak keeps <10% of LIF/ALIF b_rec pinned; err_mu flips
       from saturated -0.995 toward +0.95 in <20 steps.
    4. R4-6: Pathway-balanced w_in + col_lr_scale preserves >=10% Hipp+Ego variance after 2,000 AdamW steps.
    5. DSEPR001 with beta_a=0.10 maintains <1e-5 Python-vs-Rust inference parity."""
    torch = pytest.importorskip("torch")
    import math
    from types import SimpleNamespace
    from doom_spaun.eprop_policy import EpropActorCritic, EpropConfig
    from doom_spaun.offline_teacher import OfflineMultiMapTeacher
    from doom_spaun.wad_teacher import NavNode

    # --- 1. R4-1a Execution-Gated DAgger Teacher State Machine ---
    class _FakeNav:
        def __init__(self) -> None:
            self._sector_floors = [0]
            self._sector_tags = [0]
            self.trigger_nodes_by_tag: dict[int, list[int]] = {}
            self.door_node = NavNode(idx=0, kind="door", x=36.0, y=0.0, sectors=(0,), interact="use")
            self.goal_node = NavNode(idx=1, kind="exit", x=300.0, y=0.0, sectors=(0,), interact="use")
            self.nodes = [self.door_node, self.goal_node]
            self.exit_nodes = [1]

        def is_damaging_pos(self, x: float, y: float) -> bool:
            return False

        def near_lethal_drop(self, x: float, y: float) -> bool:
            return False

        def is_lethal_slime_drop(self, x0: float, y0: float, x1: float, y1: float) -> bool:
            return False

        def sector_at(self, x: float, y: float) -> int:
            return 0

        def floor_at_node(self, nd: NavNode) -> int:
            return 0

        def is_tagged_node(self, nd: NavNode) -> bool:
            return False

        def has_direct_walk_los(self, x0: float, y0: float, x1: float, y1: float) -> bool:
            return False

        def plan_path(self, x: float, y: float, km: int, tags: set[int]) -> list[NavNode]:
            return [self.door_node, self.goal_node]

    t = OfflineMultiMapTeacher(np.random.default_rng(7))
    t.reset(None, 0.0, 0.0)
    t.nav = _FakeNav()
    closed_depth = np.full((200, 320), 6.0, dtype=np.float32)
    open_depth = np.full((200, 320), 32.0, dtype=np.float32)
    st_closed = SimpleNamespace(labels=[], depth_buffer=closed_depth, objects=[])
    st_open = SimpleNamespace(labels=[], depth_buffer=open_depth, objects=[])
    ammo = np.array([50.0, 0.0, 0.0, 0.0], dtype=np.float32)
    owned = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # 20 consecutive steps where student NEVER presses USE -> teacher MUST label USE=1 on 20/20 steps!
    zero_exec = np.zeros(6, dtype=np.float32)
    use_hits = 0
    for step_k in range(20):
        a = t.compute_action(
            st_closed, 0.0, 0.0, 0.0, 100.0, 2, ammo, owned, 0,
            prev_exec_act=None if step_k == 0 else zero_exec,
            supervisor_mode=True,
        )
        if a[4] > 0.5:
            use_hits += 1
    assert use_hits == 20, f"R4-1a phantom latch bug: expected 20/20 closed-door USE=1, got {use_hits}/20"
    assert t.use_wait_steps == 0 and t.stall_count == 0

    # Student finally pulses USE=1 -> latch commits cleanly on next step (wait begins, USE=0)
    pulse_use = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    a_wait = t.compute_action(
        st_closed, 0.0, 0.0, 0.0, 100.0, 2, ammo, owned, 0,
        prev_exec_act=pulse_use, supervisor_mode=True,
    )
    assert a_wait[4] == 0.0 and t.use_wait_steps > 0

    # Door visually opens (d_c=32 > 17) -> wait releases early!
    _ = t.compute_action(
        st_open, 0.0, 0.0, 0.0, 100.0, 2, ammo, owned, 0,
        prev_exec_act=a_wait, supervisor_mode=True,
    )
    assert t.use_wait_steps == 0

    # Student wall-rubbing divergence (10 steps stationary with wrong steering) -> never triggers unstuck or USE=1!
    t2 = OfflineMultiMapTeacher(np.random.default_rng(9))
    t2.reset(None, 0.0, 0.0)
    wall_exec = np.array([-0.8, 0.0, -30.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for step_k in range(10):
        aw = t2.compute_action(
            st_closed, 0.0, 0.0, 0.0, 100.0, 2, ammo, owned, 0,
            prev_exec_act=None if step_k == 0 else wall_exec,
            supervisor_mode=True,
        )
        assert aw[4] == 0.0, f"Wall stall emitted USE=1 on step {step_k}"
    assert t2.stall_count == 0 and t2.unstuck_steps == 0

    # --- 2. R4-2a + R4-3 Unbiased Sparse-+20 PopArt & Zero-Mean Critic AdamW ---
    torch.manual_seed(42)
    cfg_c = EpropConfig(
        d_in=32, n_lif=32, n_alif=32, k_substeps=12, beta_a=0.10,
        gamma=0.99, lambda_pi=0.82, lambda_v=0.92,
        lr=3e-4, lr_w_crit=1e-3, lr_b_crit=0.02, critic_coef=0.08,
        popart_beta=0.01, seed=42,
    )
    pol_c = EpropActorCritic(cfg_c, batch_size=32, device="cpu")
    pol_c.reset_mask()
    # Two distinct states: High (state 0, terminates with +20.0 in 1 step -> V*=+20.0) and
    # Low (state 1, terminates with -0.5 -> V*=-0.5), 30% High / 70% Low -> E[V*] = +5.65!
    x_hi = torch.cat([torch.ones(16), -torch.ones(16)])
    x_lo = torch.cat([-torch.ones(16), torch.ones(16)])
    is_hi = torch.zeros(32, dtype=torch.bool)
    is_hi[:10] = True  # ~31.25% High (+20), ~68.75% Low (-0.5)
    x_batch = torch.where(is_hi.unsqueeze(1), x_hi.unsqueeze(0), x_lo.unsqueeze(0))
    r_batch = torch.where(is_hi, torch.full((32,), 20.0), torch.full((32,), -0.5))
    ones_done = torch.ones(32, dtype=torch.uint8)
    zeros_trunc = torch.zeros(32, dtype=torch.uint8)
    rng_t = torch.Generator().manual_seed(101)

    pol_c.forward_step(x_batch, deterministic=False, update_traces=True, commit_slow=True, rng=rng_t)
    # 50 steps freeze_actor=True warmup (opt_step==0 -> verifies crit_opt_step avoids NaN!)
    for step_k in range(350):
        frz = step_k < 100
        pol_c.reset_fast_state_mask(torch.ones(32, dtype=torch.bool))
        _, v_nxt, _ = pol_c.forward_step(x_batch, deterministic=False, update_traces=True, commit_slow=False, rng=rng_t)
        stats = pol_c.apply_td_update(
            rewards=r_batch, v_next=v_nxt, dones=ones_done, truncs=zeros_trunc, freeze_actor=frz,
        )
        assert math.isfinite(stats["v_mean"]) and math.isfinite(stats["pop_sigma"])
        if frz:
            assert pol_c.opt_step == 0 and pol_c.crit_opt_step == step_k + 1
        pol_c.reset_slow_traces_mask(torch.ones(32, dtype=torch.bool))
        pol_c.commit_slow_traces()

    pol_c.reset_mask()
    _, v_eval, _ = pol_c.forward_step(x_batch, deterministic=True, update_traces=False)
    v_hi = float(v_eval[is_hi].mean().item())
    v_lo = float(v_eval[~is_hi].mean().item())
    v_all = float(v_eval.mean().item())
    true_all = float(r_batch.mean().item())  # +5.90625
    assert abs(v_all - true_all) / abs(true_all) < 0.12, f"PopArt V_mean biased: {v_all:.2f} vs {true_all:.2f}"
    assert v_hi > 15.0 and v_lo < 2.0, f"Zero-mean w_critic failed to separate states: hi={v_hi:.2f}, lo={v_lo:.2f}"
    assert stats["g_v_hid"] / max(stats["g_pi_hid"], 1e-6) < 4.0, (
        f"Trunk E_V overwhelmed E_pi: gV={stats['g_v_hid']:.4f} vs gPi={stats['g_pi_hid']:.4f}"
    )

    # --- 2b. Continuing-Env gamma=0.995 Anti-Echo Stability Probe (defend_the_center regime!) ---
    cfg_st = EpropConfig(
        d_in=32, n_lif=32, n_alif=32, k_substeps=12, beta_a=0.10,
        gamma=0.995, lambda_pi=0.82, lambda_v=0.92,
        lr=3e-4, lr_w_crit=3e-4, lr_b_crit=3e-3, critic_coef=0.08,
        popart_beta=0.002, seed=99,
    )
    pol_st = EpropActorCritic(cfg_st, batch_size=32, device="cpu")
    pol_st.reset_mask()
    x_st = torch.randn((32, 32), generator=rng_t)
    pol_st.forward_step(x_st, deterministic=False, update_traces=True, commit_slow=True, rng=rng_t)
    max_abs_v = 0.0
    max_pop_s = 0.0
    for step_k in range(600):
        u_ev = torch.rand((32,), generator=rng_t)
        d_ev = (u_ev < 0.01).to(torch.uint8)
        r_ev = torch.where(d_ev > 0, torch.full((32,), -1.0), torch.where(u_ev > 0.98, torch.ones(32), torch.zeros(32)))
        rst = d_ev > 0
        pol_st.reset_fast_state_mask(rst)
        x_st = torch.randn((32, 32), generator=rng_t)
        _, v_nx, _ = pol_st.forward_step(x_st, deterministic=False, update_traces=True, commit_slow=False, rng=rng_t)
        st_d = pol_st.apply_td_update(
            rewards=r_ev, v_next=v_nx, dones=d_ev, truncs=zeros_trunc, freeze_actor=(step_k < 150),
        )
        max_abs_v = max(max_abs_v, abs(st_d["v_mean"]))
        max_pop_s = max(max_pop_s, st_d["pop_sigma"])
        pol_st.reset_slow_traces_mask(rst)
        pol_st.commit_slow_traces()
    assert max_abs_v < 12.0 and max_pop_s < 4.0, (
        f"Continuing-env Critic runaway regression: max|V|={max_abs_v:.2f}, max_popS={max_pop_s:.2f}"
    )

    # --- 3. R4-5 ALIF/LIF Rail-Pinning (<10%) & Non-Vanishing err_mu Recovery ---
    cfg_r = EpropConfig(
        d_in=64, n_lif=64, n_alif=64, k_substeps=12, beta_a=0.10,
        lr=1e-3, lr_hidden_mult=0.5, accum_steps=1, seed=77,
    )
    pol_r = EpropActorCritic(cfg_r, batch_size=8, device="cpu")
    pol_r.reset_mask()
    # Force saturated wrong-sign turn mu = -3.0 (tanh = -0.995) with target +0.95
    pol_r.b_actor_mu.fill_(-3.0)
    pol_r.w_actor_mu.zero_()
    pol_r.cfg.lr = 0.08
    tgt_flip = torch.tensor([[0.95, 0.0, 0.95 * 34.0, 0.0, 0.0, 0.0]] * 8, dtype=torch.float32)
    x_flip = torch.randn((8, 64), generator=rng_t)
    flipped_step = None
    for k in range(30):
        _, _, aux_f = pol_r.forward_step(x_flip, deterministic=True, update_traces=True, commit_slow=False)
        pol_r.apply_supervised_update(tgt_flip, aux_f["mu"], aux_f["disc_probs"])
        if float(torch.tanh(aux_f["mu"][:, 0]).mean().item()) > 0.0 and flipped_step is None:
            flipped_step = k
    assert flipped_step is not None and flipped_step < 20, f"err_mu failed fast recovery from -0.995: step={flipped_step}"

    # Verify <10% rail pinning across 300 steps of random inputs at beta_a=0.10
    pol_h = EpropActorCritic(
        EpropConfig(d_in=64, n_lif=64, n_alif=64, k_substeps=12, beta_a=0.10, lr=1e-3, accum_steps=4, seed=88),
        batch_size=8, device="cpu",
    )
    pol_h.reset_mask()
    for _ in range(300):
        xr = torch.randn((8, 64), generator=rng_t)
        _, _, aux_h = pol_h.forward_step(xr, deterministic=True, update_traces=True, commit_slow=False)
        pol_h.apply_supervised_update(tgt_flip * 0.5, aux_h["mu"], aux_h["disc_probs"])
    pinned_frac = float(((pol_h.b_rec <= -2.45) | (pol_h.b_rec >= 2.45)).float().mean().item())
    assert pinned_frac < 0.10, f"Too many neurons rail-pinned at beta_a=0.10: {pinned_frac*100:.1f}%"

    # --- 4. R4-6 Pathway-Balanced w_in + col_lr_scale SNR Survival (2,000 AdamW steps) ---
    d_wide_t, d_fov_t = 400, 100
    d_tot_t = d_wide_t + d_fov_t + 99  # 599
    cfg_snr = EpropConfig(
        d_in=d_tot_t, n_lif=32, n_alif=32, k_substeps=12, beta_a=0.10,
        lr=1e-3, lr_hidden_mult=1.0, d_wide=d_wide_t, d_fov=d_fov_t, seed=55,
    )
    pol_snr = EpropActorCritic(cfg_snr, batch_size=1, device="cpu")
    assert pol_snr.w_in_col_lr is not None
    for s_i in range(1, 2001):
        g_syn = torch.randn(pol_snr.w_in.shape, generator=rng_t) * 0.01
        pol_snr.opt_w_in.step(pol_snr.w_in, g_syn, 5e-4, s_i, eps=1e-6, col_lr_scale=pol_snr.w_in_col_lr)
    w2 = pol_snr.w_in.pow(2)
    tot_var = float(w2.sum().item())
    vis_var = float(w2[:, : d_wide_t + d_fov_t].sum().item())
    hipp_ego_var = float(w2[:, d_wide_t + d_fov_t + 48 : d_wide_t + d_fov_t + 92].sum().item())
    eff_var = float(w2[:, d_wide_t + d_fov_t + 92 :].sum().item())
    share_vis = vis_var / max(tot_var, 1e-12)
    share_he = hipp_ego_var / max(tot_var, 1e-12)
    share_eff = eff_var / max(tot_var, 1e-12)
    assert share_vis >= 0.55, f"Vision variance dropped too low after 2000 AdamW steps: {share_vis*100:.2f}%"
    assert share_he >= 0.10, f"Hipp+Ego variance share washed out after 2000 AdamW steps: {share_he*100:.2f}%"
    assert share_eff <= 0.03, f"prev_act+rew variance too high (causal confusion risk): {share_eff*100:.2f}%"

    # --- 5. DSEPR001 beta_a=0.10 Rust <1e-5 Parity ---
    ckpt_v32 = tmp_path / "v32_parity.dsepr001"
    pol_h.save_dsepr001(ckpt_v32, c_grid=48)
    obs_seq = np.random.default_rng(12).normal(0.0, 0.7, size=(8, 64)).astype(np.float32)
    pol_h.reset_mask()
    pol_h_1, _ = EpropActorCritic.load_dsepr001(ckpt_v32, batch_size=1, device="cpu", expected_d_in=64)
    assert abs(pol_h_1.beta_alif - 0.10) < 1e-6
    pol_h_1.reset_mask()
    py_seq = [pol_h_1.forward_step(torch.from_numpy(o[None, :]), deterministic=True, update_traces=False) for o in obs_seq]
    rs_seq = rs.parity_eprop_forward(str(ckpt_v32), obs_seq.tolist())
    max_err = max(
        max(
            float(np.max(np.abs(pa[0].numpy() - np.array(ra, dtype=np.float32)))),
            abs(float(pv[0].item()) - float(rv)),
        )
        for (pa, pv, _), (ra, rv, _, _) in zip(py_seq, rs_seq)
    )
    assert max_err < 1e-5, f"beta_a=0.10 DSEPR001 Rust parity drift: {max_err}"
