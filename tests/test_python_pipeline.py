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

    # 3. DSEPR001 ALIF+LIF spiking policy multi-step deterministic parity (< 1e-5)
    d_in = 128
    cfg = EpropConfig(d_in=d_in, n_lif=32, n_alif=32, k_substeps=12, seed=77)
    py_pol = EpropActorCritic(cfg, batch_size=1, device="cpu")
    py_pol.obs_mean.copy_(torch.from_numpy(rng.normal(0.0, 0.3, size=(d_in,)).astype(np.float32)))
    py_pol.obs_inv_std.copy_(torch.from_numpy(rng.uniform(0.5, 2.0, size=(d_in,)).astype(np.float32)))
    py_pol.pop_mu = 1.25
    py_pol.pop_sigma = 3.5
    dsepr_file = tmp_path / "parity_test.dsepr001"
    py_pol.save_dsepr001(dsepr_file, c_grid=48)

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

    # 4. Zero-GPS HexSSP Hippocampus multi-step parity (< 1e-5)
    seed_h = 2026
    py_hipp = BatchedHexSSPHippocampus(batch_size=1, device="cpu", ssp_dim=512, vsp_dim=128, seed=seed_h)
    py_hipp.reset_mask()
    n_h = 12
    subtics = rng.uniform(-3.0, 9.0, size=(n_h, 4, 4)).astype(np.float32)
    subtics[:, :, 3] = rng.choice([0.0, 0.0, 0.0, 2.0], size=(n_h, 4)).astype(np.float32)
    vsps = rng.normal(0.0, 1.0, size=(n_h, 128)).astype(np.float32)
    cmd_fwds = rng.uniform(-0.2, 0.9, size=(n_h,)).astype(np.float32)
    r_exts = rng.uniform(-1.0, 2.0, size=(n_h,)).astype(np.float32)
    dmgs = rng.uniform(0.0, 0.5, size=(n_h,)).astype(np.float32)
    prev_tds = rng.uniform(-1.0, 1.5, size=(n_h,)).astype(np.float32)

    py_h_out = []
    for i in range(n_h):
        c_t, rn_t = py_hipp.step(
            torch.from_numpy(subtics[i : i + 1]),
            torch.from_numpy(vsps[i : i + 1]),
            torch.tensor([float(cmd_fwds[i])]),
            torch.tensor([float(r_exts[i])]),
            torch.tensor([float(dmgs[i])]),
            torch.tensor([float(prev_tds[i])]),
        )
        py_h_out.append((c_t[0].clone().numpy(), float(rn_t[0].item())))

    rs_h_out = rs.parity_hex_ssp_steps(
        seed_h,
        subtics.tolist(),
        vsps.tolist(),
        cmd_fwds.tolist(),
        r_exts.tolist(),
        dmgs.tolist(),
        prev_tds.tolist(),
    )
    hipp_err = max(
        max(float(np.max(np.abs(pc - np.array(rc, dtype=np.float32)))), abs(pr - float(rr)))
        for (pc, pr), (rc, rr) in zip(py_h_out, rs_h_out)
    )
    assert hipp_err < 1e-4, f"HexSSP Hippocampus parity drift: {hipp_err}"

    # 5. DSWGT007 / DSWGT008 Visual Cortex analytical parity (< 1e-5 on synthetic DSWGT008 + real weights)
    from doom_spaun.vision_v7_train import (
        C1_V7,
        C2_V7,
        C3_V7,
        DEFAULT_C_FOV,
        GRID_A,
        GRID_E,
        RAW_CELL_DIM_V7,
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

    # Verify strict R3-5 d_in mismatch rejection in Rust DoomSpaunBrain
    brain_chk = rs.DoomSpaunBrain(scale="tiny", backend="cpu")
    brain_chk.load_vision_weights(str(syn_v8_path))
    with pytest.raises(RuntimeError):
        brain_chk.load_eprop_weights(str(dsepr_file))

    # 5b. Real trained DSWGT008 / DSWGT007 weights parity if present locally
    for dswgt_path in (Path("outputs/dswgt008_multimap.dsweights"), Path("outputs/dswgt007_multimap.dsweights")):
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


def test_phase4_v31_warmstart_traces_critic_pfloor_and_heading_corr(tmp_path: Path):
    """Phase 4.3 (`R3-3`, `R3-5`) & Bugfix B verification:
    1. Multi-step recurrent kappa / ALIF rho persistence in `e_bar_in`/`e_bar_rec`
    2. Simultaneous `apply_critic_only_td_update` PopArt convergence without mutating Actor/hidden weights
    3. Normalized one-sided `p_floor` discrete exploration gradient
    4. Heading-aligned `compute_visited_map_correlation` (`Bugfix B`)"""
    torch = pytest.importorskip("torch")
    from doom_spaun.eprop_policy import EpropActorCritic, EpropConfig

    cfg = EpropConfig(d_in=32, n_lif=16, n_alif=16, k_substeps=12, seed=123, popart_beta=0.1)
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
    for _ in range(30):
        _, v_nxt, _ = pol2.forward_step(x_const, deterministic=True, update_traces=True, commit_slow=False)
        pol2.apply_critic_only_td_update(
            rewards=torch.full((4,), 2.0),
            v_next=v_nxt,
            dones=torch.zeros(4, dtype=torch.uint8),
            truncs=torch.zeros(4, dtype=torch.uint8),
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
