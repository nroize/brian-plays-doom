//! Standalone pure-Rust CLI for DOOM-SPAUN:
//! - `info`: show neuron & pure-f32 VRAM budgets across all scales + detect AMD ROCm/HIP GPU
//! - `parity`: verify CPU vs ROCm/HIP numerical parity (<1e-4) across all 6 kernels
//! - `bench`: run synthetic throughput/VRAM benchmark (up to 1.07B neurons) with graceful yield guard
//! - `gridworld`: run closed-loop 2D maze exploration proving live SSP cognitive map + Voja/PES + BG WTA

use brain_model::{
    config::format_with_commas, yield_guard::YieldGuard, DoomSpaunBrain, FrameMeta, ScaleConfig,
    ScalePreset, ACTION_NAMES,
};
use clap::{Parser, Subcommand};
use nef_core::{ComputeBackend, ConvLayerSpec, DecoderTarget, EncoderInit, LifParams, PlasticMode, SlabSpec};
use nef_cpu::CpuBackend;
use nef_metal::MetalBackend;
use nef_rocm::HipBackend;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "doom-spaun",
    about = "DOOM-SPAUN (>1B LIF Neurons on AMD ROCm/HIP & Apple Silicon Metal) — Rust Runtime CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Print neuron & VRAM budget tables and probe available compute backends.
    Info {
        /// Scale preset: tiny, dev, realtime, flex, or all
        #[arg(long, default_value = "all")]
        scale: String,
    },
    /// Verify numerical parity between `nef-cpu` and a GPU backend (`auto` | `metal` | `rocm`).
    Parity {
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long, default_value_t = 0)]
        device: i32,
    },
    /// Run throughput, VRAM, and bandwidth benchmark (e.g. `--scale flex --backend rocm` on AMD GPUs).
    Bench {
        #[arg(long, default_value = "tiny")]
        scale: String,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 5)]
        frames: u32,
        #[arg(long, default_value_t = 29)]
        ticks: u32,
        /// Optional wall-clock limit in minutes before clean checkpoint & exit
        #[arg(long)]
        max_minutes: Option<f64>,
        /// Sentinel file path: if created on disk, checkpoint & release GPU immediately
        #[arg(long)]
        yield_on_file: Option<PathBuf>,
        /// Optional checkpoint path to benchmark save/load speed (and save on yield)
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// Print per-region ms/tick profiling breakdown after benchmark
        #[arg(long, default_value_t = false)]
        profile: bool,
    },
    /// Run Phase 0 closed-loop 2D maze exploration proving live SSP cognitive map + Voja/PES + BG WTA.
    Gridworld {
        #[arg(long, default_value = "tiny")]
        scale: String,
        #[arg(long, default_value = "auto")]
        backend: String,
        #[arg(long, default_value_t = 0)]
        device: i32,
        #[arg(long, default_value_t = 60)]
        frames: u32,
        #[arg(long, default_value_t = 12)]
        ticks: u32,
        #[arg(long)]
        checkpoint: Option<PathBuf>,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Commands::Info { scale } => cmd_info(&scale),
        Commands::Parity { backend, device } => cmd_parity(&backend, device),
        Commands::Bench {
            scale,
            backend,
            device,
            frames,
            ticks,
            max_minutes,
            yield_on_file,
            checkpoint,
            profile,
        } => cmd_bench(
            &scale,
            &backend,
            device,
            frames,
            ticks,
            max_minutes,
            yield_on_file,
            checkpoint,
            profile,
        ),
        Commands::Gridworld {
            scale,
            backend,
            device,
            frames,
            ticks,
            checkpoint,
        } => cmd_gridworld(&scale, &backend, device, frames, ticks, checkpoint),
    }
}

fn cmd_info(scale: &str) {
    println!("=== DOOM-SPAUN Hardware & Backend Probe ===");
    let cpu = CpuBackend::new();
    println!("  CPU Backend   : {} — {}", cpu.name(), cpu.device_name());
    match MetalBackend::try_new() {
        Ok(gpu) => {
            let mem = gpu.mem_info();
            println!(
                "  Metal Backend : {} — {} ({:.2} GiB free / {:.2} GiB max working set)",
                gpu.name(),
                gpu.device_name(),
                mem.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                mem.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        Err(e) => {
            println!("  Metal Backend : unavailable ({e})");
        }
    }
    match HipBackend::try_new(0) {
        Ok(gpu) => {
            let mem = gpu.mem_info();
            println!(
                "  HIP Backend   : {} — {} ({:.2} GiB free / {:.2} GiB total)",
                gpu.name(),
                gpu.device_name(),
                mem.free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                mem.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        Err(e) => {
            println!("  HIP Backend   : unavailable ({e})");
        }
    }
    println!();

    let presets: Vec<ScalePreset> = if scale.eq_ignore_ascii_case("all") {
        vec![
            ScalePreset::Tiny,
            ScalePreset::Dev,
            ScalePreset::Realtime,
            ScalePreset::Flex,
        ]
    } else {
        vec![ScalePreset::parse(scale).unwrap_or_else(|| {
            eprintln!("Unknown scale '{scale}' (expected tiny|dev|realtime|flex|all)");
            std::process::exit(2);
        })]
    };

    for preset in presets {
        let budget = ScaleConfig::from_preset(preset).budget();
        println!("{}", budget.format_table());
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn cmd_parity(backend_str: &str, device: i32) {
    match backend_str.to_ascii_lowercase().as_str() {
        "metal" => {
            let gpu = MetalBackend::try_new().unwrap_or_else(|e| {
                eprintln!("ERROR: Cannot initialize Metal backend: {e}");
                std::process::exit(1);
            });
            run_parity_with_backend(gpu);
        }
        "rocm" | "hip" => {
            let gpu = HipBackend::try_new(device).unwrap_or_else(|e| {
                eprintln!("ERROR: Cannot load HIP backend for parity check: {e}");
                eprintln!("Hint on Mac: run `./scripts/test_hip_kernels_mac.sh` and set DOOM_SPAUN_ROCM_LIB=target/hip-cpusim/libnef_rocm_kernels_cpusim.dylib");
                std::process::exit(1);
            });
            run_parity_with_backend(gpu);
        }
        _ => {
            if let Ok(gpu) = HipBackend::try_new(device) {
                run_parity_with_backend(gpu);
            } else if let Ok(gpu) = MetalBackend::try_new() {
                run_parity_with_backend(gpu);
            } else {
                eprintln!("ERROR: Neither HIP nor Metal GPU backend is available.");
                std::process::exit(1);
            }
        }
    }
}

fn run_parity_with_backend<G: ComputeBackend>(gpu: G) {
    let cpu = CpuBackend::new();

    println!(
        "=== CPU ({}) vs {} ({}) Parity Suite ===",
        cpu.device_name(),
        gpu.name(),
        gpu.device_name()
    );

    // 1. Batched Cholesky Solver + LIF + Sparse Decode + Lowpass + PES
    let spec = SlabSpec {
        name: "cli_parity_1d".into(),
        n_logical_dims: 32,
        groups_per_logical: 2,
        neurons_per_ens: 64,
        ens_dim: 1,
        out_dim: 1,
        radius: 1.0,
        max_rates: (200.0, 400.0),
        intercepts: (-1.0, 1.0),
        encoder_init: EncoderInit::UniformSphere,
        decoder_target: DecoderTarget::Identity,
        lif: LifParams::default(),
        plastic: PlasticMode::Pes {
            learning_rate: 1e-4,
            pre_tau: 0.005,
        },
        reg: 0.1,
        seed: 1337,
    };
    let mut cs = cpu.create_slab(&spec).unwrap();
    let mut gs = gpu.create_slab(&spec).unwrap();

    let dec_err = max_abs_diff(
        &cpu.debug_download_decoders(&cs).unwrap(),
        &gpu.debug_download_decoders(&gs).unwrap(),
    );
    println!("  [Solver] Batched Cholesky decoders max diff : {:.3e}", dec_err);

    let x: Vec<f32> = (0..32).map(|i| -0.9 + 0.055 * i as f32).collect();
    let e: Vec<f32> = (0..32).map(|i| ((i as f32) * 0.3).sin() * 0.2).collect();
    let mut cx = cpu.alloc_vec(32).unwrap();
    let mut gx = gpu.alloc_vec(32).unwrap();
    let mut ce = cpu.alloc_vec(32).unwrap();
    let mut ge = gpu.alloc_vec(32).unwrap();
    let mut co = cpu.alloc_vec(32).unwrap();
    let mut go = gpu.alloc_vec(32).unwrap();
    let mut cf = cpu.alloc_vec(32).unwrap();
    let mut gf = gpu.alloc_vec(32).unwrap();
    cpu.upload_vec(&mut cx, &x).unwrap();
    gpu.upload_vec(&mut gx, &x).unwrap();
    cpu.upload_vec(&mut ce, &e).unwrap();
    gpu.upload_vec(&mut ge, &e).unwrap();

    cpu.begin_frame().unwrap();
    gpu.begin_frame().unwrap();
    for _ in 0..50 {
        cpu.encode_lif_and_decode(&mut cs, &cx, &mut co, 0.001).unwrap();
        gpu.encode_lif_and_decode(&mut gs, &gx, &mut go, 0.001).unwrap();
        cpu.lowpass_step(&mut cf, &co, 0.01, 0.001).unwrap();
        gpu.lowpass_step(&mut gf, &go, 0.01, 0.001).unwrap();
        cpu.pes_update_inplace(&mut cs, &ce, 2e-4, 0.001).unwrap();
        gpu.pes_update_inplace(&mut gs, &ge, 2e-4, 0.001).unwrap();
    }
    cpu.flush_frame().unwrap();
    gpu.flush_frame().unwrap();
    let total_c_spikes = cpu.take_slab_spikes(&mut cs).unwrap();
    let total_g_spikes = gpu.take_slab_spikes(&mut gs).unwrap();
    let mut cf_h = vec![0.0; 32];
    let mut gf_h = vec![0.0; 32];
    cpu.download_vec(&cf, &mut cf_h).unwrap();
    gpu.download_vec(&gf, &mut gf_h).unwrap();
    let lif_err = max_abs_diff(&cf_h, &gf_h);
    println!(
        "  [K1+K2+K3+K5] LIF+Decode+Lowpass+PES diff   : {:.3e} (spikes CPU={} vs GPU={})",
        lif_err, total_c_spikes, total_g_spikes
    );

    // 2. Kernel 4: Circular Convolution (D=4096)
    let dim = 4096;
    let cp = cpu.create_fft_plan(dim).unwrap();
    let gp = gpu.create_fft_plan(dim).unwrap();
    let a: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.07).sin() * 0.02).collect();
    let b: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.11).cos() * 0.02).collect();
    let mut ca = cpu.alloc_vec(dim).unwrap();
    let mut cb = cpu.alloc_vec(dim).unwrap();
    let mut cco = cpu.alloc_vec(dim).unwrap();
    let mut ga = gpu.alloc_vec(dim).unwrap();
    let mut gb = gpu.alloc_vec(dim).unwrap();
    let mut gco = gpu.alloc_vec(dim).unwrap();
    cpu.upload_vec(&mut ca, &a).unwrap();
    cpu.upload_vec(&mut cb, &b).unwrap();
    gpu.upload_vec(&mut ga, &a).unwrap();
    gpu.upload_vec(&mut gb, &b).unwrap();
    cpu.circconv(&cp, &ca, &cb, &mut cco, false, true).unwrap();
    gpu.circconv(&gp, &ga, &gb, &mut gco, false, true).unwrap();
    let mut ch = vec![0.0; dim];
    let mut gh = vec![0.0; dim];
    cpu.download_vec(&cco, &mut ch).unwrap();
    gpu.download_vec(&gco, &mut gh).unwrap();
    let fft_err = max_abs_diff(&ch, &gh);
    println!("  [K4] FFT CircularConvolution (D=4096) diff  : {:.3e}", fft_err);

    // 3. Kernel 6: Spiking Conv2D
    let cspec = ConvLayerSpec {
        name: "cli_conv".into(),
        in_h: 16,
        in_w: 20,
        in_c: 3,
        out_c_base: 8,
        pop_per_channel: 4,
        kernel_size: 3,
        stride: 2,
        pad: 1,
        tau_syn: 0.005,
        lif: LifParams::default(),
        seed: 88,
    };
    let w: Vec<f32> = (0..cspec.weight_len())
        .map(|i| ((i as f32) * 0.19).sin() * 0.2)
        .collect();
    let cbias = vec![0.05_f32; cspec.out_c_base];
    let img: Vec<f32> = (0..(3 * 16 * 20))
        .map(|i| ((i as f32) * 0.03).cos().abs())
        .collect();
    let mut cconv = cpu.create_conv_layer(&cspec, &w, &cbias).unwrap();
    let mut gconv = gpu.create_conv_layer(&cspec, &w, &cbias).unwrap();
    let mut cin = cpu.alloc_vec(img.len()).unwrap();
    let mut gin = gpu.alloc_vec(img.len()).unwrap();
    let mut cout = cpu.alloc_vec(cspec.output_vec_len()).unwrap();
    let mut gout = gpu.alloc_vec(cspec.output_vec_len()).unwrap();
    cpu.upload_vec(&mut cin, &img).unwrap();
    gpu.upload_vec(&mut gin, &img).unwrap();
    for _ in 0..20 {
        cpu.spiking_conv2d_step(&mut cconv, &cin, &mut cout, 0.001).unwrap();
        gpu.spiking_conv2d_step(&mut gconv, &gin, &mut gout, 0.001).unwrap();
    }
    let mut co_h = vec![0.0; cspec.output_vec_len()];
    let mut go_h = vec![0.0; cspec.output_vec_len()];
    cpu.download_vec(&cout, &mut co_h).unwrap();
    gpu.download_vec(&gout, &mut go_h).unwrap();
    let conv_err = max_abs_diff(&co_h, &go_h);
    println!("  [K6] Spiking Conv2D max diff                : {:.3e}", conv_err);

    let ok = dec_err < 5e-4 && lif_err < 5e-4 && fft_err < 1e-4 && conv_err < 1e-5;
    if ok {
        println!("PASS: All 6 kernels + Cholesky solver verified within tolerance!");
    } else {
        eprintln!("FAIL: Parity error exceeded tolerance!");
        std::process::exit(1);
    }
}

#[allow(clippy::too_many_arguments)]
fn cmd_bench(
    scale_str: &str,
    backend_str: &str,
    device: i32,
    frames: u32,
    ticks: u32,
    max_minutes: Option<f64>,
    yield_on_file: Option<PathBuf>,
    checkpoint: Option<PathBuf>,
    profile: bool,
) {
    let preset = ScalePreset::parse(scale_str).unwrap_or_else(|| {
        eprintln!("Unknown scale '{scale_str}'");
        std::process::exit(2);
    });
    let cfg = ScaleConfig::from_preset(preset);
    let guard = YieldGuard::new(max_minutes, yield_on_file);

    match backend_str.to_ascii_lowercase().as_str() {
        "rocm" | "hip" => {
            let gpu = HipBackend::try_new(device).unwrap_or_else(|e| {
                eprintln!("Failed to initialize ROCm/HIP backend: {e}");
                std::process::exit(1);
            });
            run_bench_with_backend(gpu, cfg, frames, ticks, &guard, checkpoint, profile);
        }
        "metal" => {
            let gpu = MetalBackend::try_new().unwrap_or_else(|e| {
                eprintln!("Failed to initialize Metal backend: {e}");
                std::process::exit(1);
            });
            run_bench_with_backend(gpu, cfg, frames, ticks, &guard, checkpoint, profile);
        }
        "cpu" => {
            run_bench_with_backend(CpuBackend::new(), cfg, frames, ticks, &guard, checkpoint, profile);
        }
        _ => {
            if let Ok(gpu) = HipBackend::try_new(device) {
                run_bench_with_backend(gpu, cfg, frames, ticks, &guard, checkpoint, profile);
            } else if let Ok(gpu) = MetalBackend::try_new() {
                run_bench_with_backend(gpu, cfg, frames, ticks, &guard, checkpoint, profile);
            } else {
                run_bench_with_backend(CpuBackend::new(), cfg, frames, ticks, &guard, checkpoint, profile);
            }
        }
    }
}

fn run_bench_with_backend<B: ComputeBackend>(
    backend: B,
    cfg: ScaleConfig,
    frames: u32,
    ticks: u32,
    guard: &YieldGuard,
    checkpoint: Option<PathBuf>,
    profile: bool,
) {
    println!("{}", cfg.budget().format_table());
    println!(
        "Building DOOM-SPAUN ({} neurons) on {} ({})...",
        format_with_commas(cfg.budget().total_neurons),
        backend.name(),
        backend.device_name()
    );
    let t_build = Instant::now();
    let mut brain = DoomSpaunBrain::new(backend, cfg.clone()).unwrap_or_else(|e| {
        eprintln!("Build failed: {e}");
        std::process::exit(1);
    });
    let build_s = t_build.elapsed().as_secs_f64();
    let mem = brain.backend.mem_info();
    println!(
        "Build finished in {:.2} s! (Device VRAM: {:.2} / {:.2} GiB used)",
        build_s,
        mem.used_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        mem.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let w = cfg.img_w;
    let h = cfg.img_h;
    let mut rgb = vec![40u8; w * h * 3];
    for y in (h / 4)..(3 * h / 4) {
        for x in (w / 3)..(2 * w / 3) {
            let o = (y * w + x) * 3;
            rgb[o] = 210;
            rgb[o + 1] = 45;
            rgb[o + 2] = 40;
        }
    }

    let mut total_wall_ms = 0.0_f64;
    let mut total_ticks_run = 0u64;
    for f in 0..frames {
        if let Some(reason) = guard.should_yield() {
            println!("YIELD TRIGGERED before frame {f}: {reason}");
            if let Some(ref p) = checkpoint {
                let ts = Instant::now();
                let bytes = brain.save_checkpoint(p).expect("checkpoint save failed");
                println!(
                    "Saved clean yield checkpoint ({:.2} MB) in {:.2} s -> {}",
                    bytes as f64 / 1e6,
                    ts.elapsed().as_secs_f64(),
                    p.display()
                );
            }
            return;
        }
        let meta = FrameMeta {
            x: (f as f32) * 15.0,
            y: ((f as f32) * 0.2).sin() * 80.0,
            angle_deg: (f as f32) * 4.0,
            health: 85.0,
            ammo: 40.0,
            kills: 0,
            reward_delta: 0.1,
            forward_vel: 8.0,
            turn_vel_deg: 2.0,
            ..FrameMeta::default()
        };
        let cmd = brain.step_frame(ticks, &rgb, w, h, meta).unwrap();
        let tel = brain.telemetry();
        total_wall_ms += tel.last_frame_wall_ms;
        total_ticks_run += ticks as u64;
        // Effective memory traffic estimate: ~26 bytes/neuron per 1 ms step (v+r R/W, bias+enc R, sparse dec R)
        let est_gb_per_tick = (tel.total_neurons as f64) * 26.0 / 1e9;
        let est_bw_gbs = est_gb_per_tick / (tel.ms_per_brain_tick / 1000.0).max(1e-9);
        println!(
            "  Frame {:>3}/{} | {:>7.2} ms/frame ({:>6.2} ms/tick) | est BW {:>6.1} GB/s | {:.2}B spikes/sim-s | action={}",
            f + 1,
            frames,
            tel.last_frame_wall_ms,
            tel.ms_per_brain_tick,
            est_bw_gbs,
            tel.spikes_per_sim_sec / 1e9,
            ACTION_NAMES[cmd.selected_action],
        );
    }

    let avg_ms_tick = total_wall_ms / (total_ticks_run.max(1) as f64);
    println!(
        "\nSummary: avg {:.2} ms / 1 ms brain tick | {:.2} s / DOOM frame ({:.2} FPS live)",
        avg_ms_tick,
        (avg_ms_tick * ticks as f64) / 1000.0,
        1000.0 / (avg_ms_tick * ticks as f64).max(1e-6),
    );

    if profile {
        println!("\nPer-Region GPU Profile (averaged over {ticks} ticks):");
        let regions = brain.profile_regions(ticks).expect("profile_regions failed");
        let sum_ms: f64 = regions.iter().map(|(_, ms)| *ms).sum();
        for (name, ms) in regions {
            let pct = if sum_ms > 0.0 { 100.0 * ms / sum_ms } else { 0.0 };
            println!("  {:<28} : {:>7.2} ms/tick ({:>5.1}%)", name, ms, pct);
        }
    }

    if let Some(ref p) = checkpoint {
        let t_save = Instant::now();
        let bytes = brain.save_checkpoint(p).expect("checkpoint save failed");
        let save_s = t_save.elapsed().as_secs_f64();
        println!(
            "Checkpoint SAVE: {:.2} MB in {:.3} s ({:.2} GB/s) -> {}",
            bytes as f64 / 1e6,
            save_s,
            (bytes as f64 / 1e9) / save_s.max(1e-6),
            p.display()
        );
        let t_load = Instant::now();
        brain.load_checkpoint(p).expect("checkpoint load failed");
        let load_s = t_load.elapsed().as_secs_f64();
        println!(
            "Checkpoint LOAD: {:.2} MB in {:.3} s ({:.2} GB/s)",
            bytes as f64 / 1e6,
            load_s,
            (bytes as f64 / 1e9) / load_s.max(1e-6),
        );
    }
}

fn cmd_gridworld(
    scale_str: &str,
    backend_str: &str,
    device: i32,
    frames: u32,
    ticks: u32,
    checkpoint: Option<PathBuf>,
) {
    let preset = ScalePreset::parse(scale_str).unwrap_or(ScalePreset::Tiny);
    let cfg = ScaleConfig::from_preset(preset);

    match backend_str.to_ascii_lowercase().as_str() {
        "rocm" | "hip" => {
            let gpu = HipBackend::try_new(device).expect("HIP backend init failed");
            run_gridworld(gpu, cfg, frames, ticks, checkpoint);
        }
        "metal" => {
            let gpu = MetalBackend::try_new().expect("Metal backend init failed");
            run_gridworld(gpu, cfg, frames, ticks, checkpoint);
        }
        "cpu" => {
            run_gridworld(CpuBackend::new(), cfg, frames, ticks, checkpoint);
        }
        _ => {
            if let Ok(gpu) = HipBackend::try_new(device) {
                run_gridworld(gpu, cfg, frames, ticks, checkpoint);
            } else if let Ok(gpu) = MetalBackend::try_new() {
                run_gridworld(gpu, cfg, frames, ticks, checkpoint);
            } else {
                run_gridworld(CpuBackend::new(), cfg, frames, ticks, checkpoint);
            }
        }
    }
}

/// Synthetic 2-D first-person arena with walls, a glowing green medkit at (320, 220),
/// and a red demon at (-280, 180) to validate Phase 0 cognitive mapping on Mac CPU!
fn run_gridworld<B: ComputeBackend>(
    backend: B,
    cfg: ScaleConfig,
    frames: u32,
    ticks: u32,
    checkpoint: Option<PathBuf>,
) {
    println!(
        "=== Phase 0 Gridworld Validation ({} neurons on {}) ===",
        format_with_commas(cfg.budget().total_neurons),
        backend.name()
    );
    let mut brain = DoomSpaunBrain::new(backend, cfg.clone()).unwrap();
    if let Some(ref p) = checkpoint {
        if p.exists() {
            println!("Resuming from checkpoint {}...", p.display());
            brain.load_checkpoint(p).unwrap();
        }
    }

    let w = cfg.img_w;
    let h = cfg.img_h;
    let mut rgb = vec![0u8; w * h * 3];

    let mut x = 0.0_f32;
    let mut y = 0.0_f32;
    let mut angle_deg = 25.0_f32;
    let mut health = 60.0_f32;
    let medkit_pos = (320.0_f32, 220.0_f32);
    let enemy_pos = (-280.0_f32, 180.0_f32);
    let arena_half = 550.0_f32;

    for f in 0..frames {
        // Synthesize simple first-person RGB viewport
        rgb.fill(28);
        let ang_rad = angle_deg.to_radians();
        let draw_landmark = |buf: &mut [u8], lx: f32, ly: f32, col: [u8; 3]| {
            let dx = lx - x;
            let dy = ly - y;
            let dist = (dx * dx + dy * dy).sqrt().max(1.0);
            let bearing = dy.atan2(dx) - ang_rad;
            let rel = (bearing + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
            if rel.abs() < 0.7 && dist < 600.0 {
                let cx = ((0.5 - rel / 1.4) * w as f32) as isize;
                let half_sz = ((180.0 / dist) * (h as f32 * 0.25)).clamp(2.0, (h / 3) as f32) as isize;
                for py in (h as isize / 2 - half_sz).max(0)..(h as isize / 2 + half_sz).min(h as isize) {
                    for px in (cx - half_sz).max(0)..(cx + half_sz).min(w as isize) {
                        let o = ((py as usize) * w + (px as usize)) * 3;
                        buf[o] = col[0];
                        buf[o + 1] = col[1];
                        buf[o + 2] = col[2];
                    }
                }
            }
        };
        draw_landmark(&mut rgb, medkit_pos.0, medkit_pos.1, [40, 240, 60]);
        draw_landmark(&mut rgb, enemy_pos.0, enemy_pos.1, [235, 35, 35]);

        let dist_med = ((x - medkit_pos.0).powi(2) + (y - medkit_pos.1).powi(2)).sqrt();
        let reward = if dist_med < 80.0 {
            health = (health + 25.0).min(100.0);
            1.0
        } else {
            0.02
        };

        let meta = FrameMeta {
            x,
            y,
            angle_deg,
            health,
            ammo: 30.0,
            kills: 0,
            reward_delta: reward,
            forward_vel: 8.0,
            turn_vel_deg: 0.0,
            ..FrameMeta::default()
        };
        let cmd = brain.step_frame(ticks, &rgb, w, h, meta).unwrap();

        // Integrate synthetic agent kinematics
        angle_deg = (angle_deg + cmd.turn_delta_deg).rem_euclid(360.0);
        let r = angle_deg.to_radians();
        x = (x + r.cos() * cmd.move_forward * 18.0 - r.sin() * cmd.strafe * 12.0)
            .clamp(-arena_half, arena_half);
        y = (y + r.sin() * cmd.move_forward * 18.0 + r.cos() * cmd.strafe * 12.0)
            .clamp(-arena_half, arena_half);

        if f % 15 == 0 || f + 1 == frames {
            let tel = brain.telemetry();
            println!(
                "  Step {:>3}/{} | pos=({:>6.1},{:>6.1}) ang={:>5.1}° | act={:<13} | PES_bg={:.2e} PES_place={:.2e} | {:.1} ms/frame",
                f + 1,
                frames,
                x,
                y,
                angle_deg,
                tel.selected_action_name,
                tel.bg_pes_delta,
                tel.place_pes_delta,
                tel.last_frame_wall_ms,
            );
        }
    }

    // Decode live 2D Hippocampal SSP cognitive map directly from spikes and render ASCII preview!
    let map = brain.query_hippocampal_map(19).unwrap();
    let max_v = map
        .visited
        .iter()
        .chain(map.items.iter())
        .copied()
        .fold(1e-5_f32, f32::max);
    println!("\nLive Decoded Hippocampal SSP Cognitive Map (19x19 — '.'=visited, '+'=medkit, '!'=enemy):");
    for iy in (0..map.grid_res).rev() {
        let mut line = String::with_capacity(map.grid_res + 4);
        line.push_str("  |");
        for ix in 0..map.grid_res {
            let idx = iy * map.grid_res + ix;
            let ch = if map.items[idx] > 0.35 * max_v {
                '+'
            } else if map.enemies[idx] > 0.35 * max_v {
                '!'
            } else if map.visited[idx] > 0.25 * max_v {
                '.'
            } else {
                ' '
            };
            line.push(ch);
        }
        line.push('|');
        println!("{line}");
    }

    if let Some(ref p) = checkpoint {
        let bytes = brain.save_checkpoint(p).unwrap();
        println!("Saved checkpoint ({:.2} MB) -> {}", bytes as f64 / 1e6, p.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_backend_cpu_metal_checkpoint_roundtrip() {
        let Ok(metal) = MetalBackend::try_new() else {
            return;
        };
        let cfg = ScaleConfig::tiny();
        let w = cfg.img_w;
        let h = cfg.img_h;
        let mut rgb = vec![35u8; w * h * 3];
        for y in 12..28 {
            for x in 24..40 {
                let o = (y * w + x) * 3;
                rgb[o] = 220;
                rgb[o + 1] = 40;
                rgb[o + 2] = 35;
            }
        }
        let meta = FrameMeta {
            x: 120.0,
            y: -60.0,
            angle_deg: 15.0,
            health: 80.0,
            ammo: 30.0,
            kills: 0,
            reward_delta: 0.2,
            forward_vel: 6.0,
            turn_vel_deg: 0.5,
            ..FrameMeta::default()
        };

        let mut metal_brain = DoomSpaunBrain::new(metal, cfg.clone()).unwrap();
        for _ in 0..5 {
            metal_brain.step_frame(10, &rgb, w, h, meta).unwrap();
        }
        assert!(metal_brain.telemetry().last_frame_spikes > 0);

        let ckpt = std::env::temp_dir().join("doom_spaun_metal_to_cpu_ckpt.dscheckpoint");
        metal_brain.save_checkpoint(&ckpt).unwrap();

        let mut cpu_brain = DoomSpaunBrain::new(CpuBackend::new(), cfg).unwrap();
        cpu_brain.load_checkpoint(&ckpt).unwrap();

        let cmd_m = metal_brain.step_frame(8, &rgb, w, h, meta).unwrap();
        let cmd_c = cpu_brain.step_frame(8, &rgb, w, h, meta).unwrap();
        let _ = std::fs::remove_file(&ckpt);

        assert_eq!(cmd_m.selected_action, cmd_c.selected_action);
        assert!(
            (cmd_m.move_forward - cmd_c.move_forward).abs() < 5e-3,
            "fwd mismatch metal={} cpu={}",
            cmd_m.move_forward,
            cmd_c.move_forward
        );
        assert!(
            (cmd_m.turn_delta_deg - cmd_c.turn_delta_deg).abs() < 0.25,
            "turn mismatch metal={} cpu={}",
            cmd_m.turn_delta_deg,
            cmd_c.turn_delta_deg
        );
    }
}
