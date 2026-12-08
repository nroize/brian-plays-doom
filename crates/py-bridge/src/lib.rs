//! Coarse frame-level PyO3 bridge (`doom_spaun_rs`) crossed only ONCE per DOOM frame (35 Hz).
//!
//! Also exposes low-level NEF primitive test hooks (`nengo_parity_*`) so Python can verify
//! exact numerical parity directly against reference Python `nengo`!

use brain_model::eprop_policy::{CleanLmu8, EpropPolicy};
use brain_model::hippocampus::HexSspCore;
use brain_model::vision_v7_math::{extract_stbar_key_patches, Dswgt007Bundle};
use brain_model::{DoomSpaunBrain, FrameMeta, MotorCmd, ScaleConfig, ScalePreset};
use nef_core::{
    ComputeBackend, DecoderTarget, EncoderInit, LifParams, LowpassCoeffs, PlasticMode, SlabSpec,
};
use nef_cpu::CpuBackend;
use nef_metal::MetalBackend;
use nef_rocm::HipBackend;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::path::PathBuf;

enum BrainInstance {
    Cpu(Box<DoomSpaunBrain<CpuBackend>>),
    Metal(Box<DoomSpaunBrain<MetalBackend>>),
    Hip(Box<DoomSpaunBrain<HipBackend>>),
}

fn to_py_err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// Python-facing DOOM-SPAUN spiking brain handle.
#[pyclass(name = "DoomSpaunBrain")]
pub struct PyDoomSpaunBrain {
    inner: BrainInstance,
}

#[pymethods]
impl PyDoomSpaunBrain {
    /// Construct a DOOM-SPAUN brain at `scale` (`tiny` | `dev` | `realtime` | `flex`)
    /// on `backend` (`auto` | `cpu` | `rocm`).
    #[new]
    #[pyo3(signature = (scale="tiny", backend="auto", device=0, seed=None))]
    fn new(scale: &str, backend: &str, device: i32, seed: Option<u64>) -> PyResult<Self> {
        let preset = ScalePreset::parse(scale)
            .ok_or_else(|| PyRuntimeError::new_err(format!("unknown scale preset: {scale}")))?;
        let mut cfg = ScaleConfig::from_preset(preset);
        if let Some(s) = seed {
            cfg.seed = s;
        }

        let inner = match backend.to_ascii_lowercase().as_str() {
            "rocm" | "hip" => {
                let gpu = HipBackend::try_new(device).map_err(to_py_err)?;
                BrainInstance::Hip(Box::new(DoomSpaunBrain::new(gpu, cfg).map_err(to_py_err)?))
            }
            "metal" => {
                let gpu = MetalBackend::try_new().map_err(to_py_err)?;
                BrainInstance::Metal(Box::new(DoomSpaunBrain::new(gpu, cfg).map_err(to_py_err)?))
            }
            "cpu" => {
                BrainInstance::Cpu(Box::new(
                    DoomSpaunBrain::new(CpuBackend::new(), cfg).map_err(to_py_err)?,
                ))
            }
            _ => {
                if let Ok(gpu) = HipBackend::try_new(device) {
                    BrainInstance::Hip(Box::new(DoomSpaunBrain::new(gpu, cfg).map_err(to_py_err)?))
                } else if let Ok(gpu) = MetalBackend::try_new() {
                    BrainInstance::Metal(Box::new(
                        DoomSpaunBrain::new(gpu, cfg).map_err(to_py_err)?,
                    ))
                } else {
                    BrainInstance::Cpu(Box::new(
                        DoomSpaunBrain::new(CpuBackend::new(), cfg).map_err(to_py_err)?,
                    ))
                }
            }
        };
        Ok(Self { inner })
    }

    /// Coarse 35 Hz step: runs `n_brain_ticks` inner `dt = 1 ms` spiking ticks and returns
    /// `(move_forward, strafe, turn_delta_deg, attack, use_action, selected_action)`.
    /// Note: `x`, `y`, and `angle_deg` are ignored inside the brain (100% zero-GPS `SSP-SLAM`!);
    /// pass egocentric self-motion `(forward_vel, strafe_vel, turn_vel_deg)`.
    #[pyo3(signature = (n_brain_ticks, rgb_frame, src_w, src_h, x, y, angle_deg, health, ammo, kills, reward_delta, forward_vel=0.0, turn_vel_deg=0.0, armor=0.0, items=0, strafe_vel=0.0, vel_z=0.0, selected_weapon=2, ammo_pools=None))]
    #[allow(clippy::too_many_arguments)]
    fn step_frame(
        &mut self,
        py: Python<'_>,
        n_brain_ticks: u32,
        rgb_frame: &[u8],
        src_w: usize,
        src_h: usize,
        x: f32,
        y: f32,
        angle_deg: f32,
        health: f32,
        ammo: f32,
        kills: u32,
        reward_delta: f32,
        forward_vel: f32,
        turn_vel_deg: f32,
        armor: f32,
        items: u32,
        strafe_vel: f32,
        vel_z: f32,
        selected_weapon: u8,
        ammo_pools: Option<[f32; 4]>,
    ) -> PyResult<(f32, f32, f32, bool, bool, usize)> {
        let meta = FrameMeta {
            x,
            y,
            angle_deg,
            health,
            ammo,
            kills,
            reward_delta,
            forward_vel,
            strafe_vel,
            turn_vel_deg,
            vel_z,
            armor,
            items,
            selected_weapon,
            ammo_pools: ammo_pools.unwrap_or([ammo, 0.0, 0.0, 0.0]),
        };
        let cmd: MotorCmd = py.allow_threads(|| match &mut self.inner {
            BrainInstance::Cpu(b) => b.step_frame(n_brain_ticks, rgb_frame, src_w, src_h, meta),
            BrainInstance::Metal(b) => b.step_frame(n_brain_ticks, rgb_frame, src_w, src_h, meta),
            BrainInstance::Hip(b) => b.step_frame(n_brain_ticks, rgb_frame, src_w, src_h, meta),
        }).map_err(to_py_err)?;

        Ok((
            cmd.move_forward,
            cmd.strafe,
            cmd.turn_delta_deg,
            cmd.attack,
            cmd.use_action,
            cmd.selected_action,
        ))
    }

    /// Whether the spiking Motor Cortex requested a weapon switch on the most recent frame.
    #[getter]
    fn last_weapon_switch(&self) -> bool {
        let tel = match &self.inner {
            BrainInstance::Cpu(b) => b.telemetry(),
            BrainInstance::Metal(b) => b.telemetry(),
            BrainInstance::Hip(b) => b.telemetry(),
        };
        tel.motor_cmd[5] > 0.5
    }

    /// Query the live decoded 4-channel 2-D Hippocampal SSP cognitive map directly from spikes.
    /// Returns `(walls, items, enemies, visited, bounds, agent_pose)` where each channel has length `grid_res * grid_res`.
    #[pyo3(signature = (grid_res=48))]
    fn query_hippocampal_map(
        &mut self,
        py: Python<'_>,
        grid_res: usize,
    ) -> PyResult<(
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
        (f32, f32, f32, f32),
        (f32, f32, f32),
    )> {
        let snap = py
            .allow_threads(|| match &mut self.inner {
                BrainInstance::Cpu(b) => b.query_hippocampal_map(grid_res),
                BrainInstance::Metal(b) => b.query_hippocampal_map(grid_res),
                BrainInstance::Hip(b) => b.query_hippocampal_map(grid_res),
            })
            .map_err(to_py_err)?;
        Ok((
            snap.walls,
            snap.items,
            snap.enemies,
            snap.visited,
            snap.bounds,
            (snap.agent_x, snap.agent_y, snap.agent_angle_rad),
        ))
    }

    /// Load offline-trained zero-backprop Visual Cortex weights (`DSWGT007` `.dsweights`).
    fn load_vision_weights(&mut self, path: &str) -> PyResult<()> {
        let p = PathBuf::from(path);
        match &mut self.inner {
            BrainInstance::Cpu(b) => b.load_vision_weights(&p).map_err(to_py_err),
            BrainInstance::Metal(b) => b.load_vision_weights(&p).map_err(to_py_err),
            BrainInstance::Hip(b) => b.load_vision_weights(&p).map_err(to_py_err),
        }
    }

    /// Load trained zero-backprop `DSEPR001` `e-prop` ALIF+LIF spiking policy weights.
    fn load_eprop_weights(&mut self, path: &str) -> PyResult<()> {
        let p = PathBuf::from(path);
        match &mut self.inner {
            BrainInstance::Cpu(b) => b.load_eprop_weights(&p).map_err(to_py_err),
            BrainInstance::Metal(b) => b.load_eprop_weights(&p).map_err(to_py_err),
            BrainInstance::Hip(b) => b.load_eprop_weights(&p).map_err(to_py_err),
        }
    }

    /// Toggle deterministic I&F accumulator (`True`) vs stochastic motor sampling (`False`).
    fn set_deterministic(&mut self, det: bool) {
        match &mut self.inner {
            BrainInstance::Cpu(b) => b.set_deterministic(det),
            BrainInstance::Metal(b) => b.set_deterministic(det),
            BrainInstance::Hip(b) => b.set_deterministic(det),
        }
    }

    /// Configure optional Cerebellar PES motor smoothing gain (`0.0` default; `0.10` for A/B ablation).
    fn set_cereb_pes_gain(&mut self, gain: f32) {
        match &mut self.inner {
            BrainInstance::Cpu(b) => b.set_cereb_pes_gain(gain),
            BrainInstance::Metal(b) => b.set_cereb_pes_gain(gain),
            BrainInstance::Hip(b) => b.set_cereb_pes_gain(gain),
        }
    }

    /// Clear transient episodic map & working memory on episode reset (preserves online PES/Voja weights!).
    fn reset_episode(&mut self) -> PyResult<()> {
        match &mut self.inner {
            BrainInstance::Cpu(b) => b.reset_episode().map_err(to_py_err),
            BrainInstance::Metal(b) => b.reset_episode().map_err(to_py_err),
            BrainInstance::Hip(b) => b.reset_episode().map_err(to_py_err),
        }
    }

    /// Save fast `memmap2` mutable-state checkpoint to disk (returns bytes written).
    fn save_checkpoint(&self, py: Python<'_>, path: &str) -> PyResult<u64> {
        let p = PathBuf::from(path);
        py.allow_threads(|| match &self.inner {
            BrainInstance::Cpu(b) => b.save_checkpoint(&p),
            BrainInstance::Metal(b) => b.save_checkpoint(&p),
            BrainInstance::Hip(b) => b.save_checkpoint(&p),
        })
        .map_err(to_py_err)
    }

    /// Restore mutable state from a `memmap2` checkpoint file.
    fn load_checkpoint(&mut self, py: Python<'_>, path: &str) -> PyResult<()> {
        let p = PathBuf::from(path);
        py.allow_threads(|| match &mut self.inner {
            BrainInstance::Cpu(b) => b.load_checkpoint(&p),
            BrainInstance::Metal(b) => b.load_checkpoint(&p),
            BrainInstance::Hip(b) => b.load_checkpoint(&p),
        })
        .map_err(to_py_err)
    }

    /// Return current frame telemetry as a JSON string.
    fn telemetry_json(&self) -> PyResult<String> {
        let tel = match &self.inner {
            BrainInstance::Cpu(b) => b.telemetry(),
            BrainInstance::Metal(b) => b.telemetry(),
            BrainInstance::Hip(b) => b.telemetry(),
        };
        serde_json::to_string(tel).map_err(to_py_err)
    }

    /// Return exact formatted neuron & VRAM budget table.
    fn budget_table(&self) -> String {
        match &self.inner {
            BrainInstance::Cpu(b) => b.budget.format_table(),
            BrainInstance::Metal(b) => b.budget.format_table(),
            BrainInstance::Hip(b) => b.budget.format_table(),
        }
    }

    #[getter]
    fn img_size(&self) -> (usize, usize) {
        match &self.inner {
            BrainInstance::Cpu(b) => (b.config.img_w, b.config.img_h),
            BrainInstance::Metal(b) => (b.config.img_w, b.config.img_h),
            BrainInstance::Hip(b) => (b.config.img_w, b.config.img_h),
        }
    }

    #[getter]
    fn total_neurons(&self) -> u64 {
        match &self.inner {
            BrainInstance::Cpu(b) => b.budget.total_neurons,
            BrainInstance::Metal(b) => b.budget.total_neurons,
            BrainInstance::Hip(b) => b.budget.total_neurons,
        }
    }

    #[getter]
    fn backend_name(&self) -> String {
        match &self.inner {
            BrainInstance::Cpu(b) => format!("{} ({})", b.backend.name(), b.backend.device_name()),
            BrainInstance::Metal(b) => format!("{} ({})", b.backend.name(), b.backend.device_name()),
            BrainInstance::Hip(b) => format!("{} ({})", b.backend.name(), b.backend.device_name()),
        }
    }
}

// ---------------------------------------------------------------------------
// Low-level parity functions for automated verification against Python `nengo`
// ---------------------------------------------------------------------------

#[pyfunction]
fn parity_lif_step(
    j_input: Vec<f32>,
    init_voltage: Vec<f32>,
    steps: usize,
    dt: f32,
    tau_rc: f32,
    tau_ref: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let lif = LifParams {
        tau_rc,
        tau_ref,
        min_voltage: 0.0,
        amplitude: 1.0,
    };
    let n = j_input.len();
    let mut v = init_voltage;
    let mut r = vec![0.0_f32; n];
    let mut spike_counts = vec![0.0_f32; n];
    for _ in 0..steps {
        for i in 0..n {
            if lif.step_scalar(dt, j_input[i], &mut v[i], &mut r[i]) {
                spike_counts[i] += 1.0;
            }
        }
    }
    (v, r, spike_counts)
}

#[pyfunction]
fn parity_lowpass(inputs: Vec<f32>, tau: f32, dt: f32) -> Vec<f32> {
    let c = LowpassCoeffs::from_tau_dt(tau, dt);
    let mut x = 0.0_f32;
    inputs.into_iter().map(|u| c.step(&mut x, u)).collect()
}

#[pyfunction]
fn parity_circconv(a: Vec<f32>, b: Vec<f32>, invert_a: bool, invert_b: bool) -> Vec<f32> {
    nef_core::ssp::circconv_reference(&a, &b, invert_a, invert_b)
}

#[pyfunction]
fn parity_cholesky_solve(
    a_flat: Vec<f32>,
    y_flat: Vec<f32>,
    m: usize,
    n: usize,
    out_dim: usize,
    reg: f32,
) -> Vec<f32> {
    nef_cpu::solver::cholesky_ridge_solve(&a_flat, &y_flat, m, n, out_dim, reg)
}

#[pyfunction]
fn parity_pes_and_voja(
    bias: Vec<f32>,
    scaled_encoders: Vec<f32>,
    decoders: Vec<f32>,
    encoder_scale: Vec<f32>,
    init_voltage: Vec<f32>,
    x_in: Vec<f32>,
    error: Vec<f32>,
    pes_lr: f32,
    voja_lr: f32,
    pre_tau: f32,
    steps: usize,
    dt: f32,
) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let n = bias.len();
    let ens_dim = (scaled_encoders.len() / n) as u32;
    let out_dim = (decoders.len() / n) as u32;
    let spec = SlabSpec {
        name: "py_parity_plastic".into(),
        n_logical_dims: 1,
        groups_per_logical: 1,
        neurons_per_ens: n as u32,
        ens_dim,
        out_dim,
        radius: 1.0,
        max_rates: (200.0, 400.0),
        intercepts: (-1.0, 1.0),
        encoder_init: EncoderInit::UniformSphere,
        decoder_target: DecoderTarget::Zero,
        lif: LifParams::default(),
        plastic: PlasticMode::VojaPes {
            voja_lr,
            pes_lr,
            pre_tau,
        },
        reg: 0.1,
        seed: 1,
    };
    let cpu = CpuBackend::new();
    let mut slab = cpu
        .create_slab_from_params(
            &spec,
            &bias,
            &scaled_encoders,
            &decoders,
            Some(&encoder_scale),
            &init_voltage,
        )
        .map_err(to_py_err)?;
    let mut vx = cpu.alloc_vec(x_in.len()).map_err(to_py_err)?;
    let mut ve = cpu.alloc_vec(error.len()).map_err(to_py_err)?;
    let mut vo = cpu.alloc_vec(out_dim as usize).map_err(to_py_err)?;
    cpu.upload_vec(&mut vx, &x_in).map_err(to_py_err)?;
    cpu.upload_vec(&mut ve, &error).map_err(to_py_err)?;

    for _ in 0..steps {
        cpu.encode_lif_and_decode(&mut slab, &vx, &mut vo, dt)
            .map_err(to_py_err)?;
        if pes_lr > 0.0 {
            cpu.pes_update_inplace(&mut slab, &ve, pes_lr, dt)
                .map_err(to_py_err)?;
        }
        if voja_lr > 0.0 {
            cpu.voja_update_inplace(&mut slab, &vx, 1.0, voja_lr, dt)
                .map_err(to_py_err)?;
        }
    }
    let dec_after = cpu.debug_download_decoders(&slab).map_err(to_py_err)?;
    let enc_after = cpu.debug_download_encoders(&slab).map_err(to_py_err)?;
    let mut out_h = vec![0.0; out_dim as usize];
    cpu.download_vec(&vo, &mut out_h).map_err(to_py_err)?;
    Ok((dec_after, enc_after, out_h))
}

#[pyfunction]
fn parity_eprop_forward(
    dsepr_path: &str,
    obs_steps: Vec<Vec<f32>>,
) -> PyResult<Vec<(Vec<f32>, f32, Vec<f32>, Vec<f32>)>> {
    let mut pol = EpropPolicy::load_dsepr001(&PathBuf::from(dsepr_path)).map_err(to_py_err)?;
    pol.set_deterministic(true);
    pol.reset_episode();
    let mut results = Vec::with_capacity(obs_steps.len());
    for obs in &obs_steps {
        let out = pol.forward_step(obs).map_err(to_py_err)?;
        let acts = vec![
            out.move_forward,
            out.strafe,
            out.turn_4tic_deg,
            if out.attack { 1.0 } else { 0.0 },
            if out.use_action { 1.0 } else { 0.0 },
            if out.weapon_switch { 1.0 } else { 0.0 },
        ];
        results.push((acts, out.critic_value, pol.z_filt.clone(), out.disc_probs.to_vec()));
    }
    Ok(results)
}

#[pyfunction]
fn parity_clean_lmu(u_steps: Vec<[f32; 8]>) -> Vec<Vec<f32>> {
    let mut lmu = CleanLmu8::new(4.0 / 35.0);
    u_steps.iter().map(|u| lmu.step(u).to_vec()).collect()
}

#[pyfunction]
fn parity_dswgt007_pair(
    dswgt_path: &str,
    prev_rgb160: &[u8],
    cur_rgb160: &[u8],
) -> PyResult<(Vec<f32>, Vec<f32>, f32, f32)> {
    let bundle = Dswgt007Bundle::load(&PathBuf::from(dswgt_path)).map_err(to_py_err)?;
    Ok(bundle.forward_analytical_pair(prev_rgb160, cur_rgb160))
}

#[pyfunction]
fn parity_stbar_key_patches(rgb320: &[u8], src_w: usize, src_h: usize) -> Vec<f32> {
    extract_stbar_key_patches(rgb320, src_w, src_h).to_vec()
}

#[pyfunction]
#[pyo3(signature = (seed, subtic_steps, vsp_steps, cmd_fwds, cmd_uses, dmgs, ssp_dim=None))]
fn parity_hex_ssp_steps(
    seed: u64,
    subtic_steps: Vec<Vec<[f32; 4]>>,
    vsp_steps: Vec<Vec<f32>>,
    cmd_fwds: Vec<f32>,
    cmd_uses: Vec<f32>,
    dmgs: Vec<f32>,
    ssp_dim: Option<usize>,
) -> Vec<(Vec<f32>, f32)> {
    let dim = ssp_dim.unwrap_or(brain_model::hippocampus::HEX_SSP_CORE_DIM);
    let mut core = HexSspCore::new(dim, 128, 60.0, 160.0, seed);
    let mut out = Vec::with_capacity(subtic_steps.len());
    for i in 0..subtic_steps.len() {
        let (cues, r_nov) = core.step(
            &subtic_steps[i],
            &vsp_steps[i],
            cmd_fwds[i],
            cmd_uses[i],
            dmgs[i],
        );
        out.push((cues.as_array().to_vec(), r_nov));
    }
    out
}

#[pyfunction]
fn parity_compute_r_intero(ego_steps: Vec<Vec<f32>>) -> PyResult<Vec<f32>> {
    let mut prev_ammo = [0.0_f32; 4];
    let mut seen_keys = 0u8;
    let mut out = Vec::with_capacity(ego_steps.len());
    for (i, row) in ego_steps.iter().enumerate() {
        if row.len() != 30 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Expected ego length 30, got {}",
                row.len()
            )));
        }
        let mut ego = [0.0_f32; 30];
        ego.copy_from_slice(row);
        out.push(brain_model::compute_r_intero(
            &ego,
            &mut prev_ammo,
            &mut seen_keys,
            i == 0,
        ));
    }
    Ok(out)
}

#[pymodule]
fn doom_spaun_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDoomSpaunBrain>()?;
    m.add_function(wrap_pyfunction!(parity_lif_step, m)?)?;
    m.add_function(wrap_pyfunction!(parity_lowpass, m)?)?;
    m.add_function(wrap_pyfunction!(parity_circconv, m)?)?;
    m.add_function(wrap_pyfunction!(parity_cholesky_solve, m)?)?;
    m.add_function(wrap_pyfunction!(parity_pes_and_voja, m)?)?;
    m.add_function(wrap_pyfunction!(parity_eprop_forward, m)?)?;
    m.add_function(wrap_pyfunction!(parity_clean_lmu, m)?)?;
    m.add_function(wrap_pyfunction!(parity_dswgt007_pair, m)?)?;
    m.add_function(wrap_pyfunction!(parity_stbar_key_patches, m)?)?;
    m.add_function(wrap_pyfunction!(parity_hex_ssp_steps, m)?)?;
    m.add_function(wrap_pyfunction!(parity_compute_r_intero, m)?)?;
    Ok(())
}
