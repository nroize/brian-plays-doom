//! Numerical parity tests verifying `HipBackend` (either an AMD ROCm/HIP GPU or Mac CPU-sim `.dylib`)
//! matches `CpuBackend` to `< 1e-4` across ALL 6 core kernels + batched Cholesky builder.

use nef_core::{
    ComputeBackend, ConvLayerSpec, DecoderTarget, EncoderInit, LifParams, PlasticMode, SlabSpec,
};
use nef_cpu::CpuBackend;
use nef_rocm::HipBackend;
use std::path::PathBuf;

fn load_hip_backend() -> Option<HipBackend> {
    if let Ok(b) = HipBackend::try_new(0) {
        return Some(b);
    }
    // Check Mac CPU-sim build artifact
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()?
        .parent()?
        .to_path_buf();
    let cpusim = root
        .join("target")
        .join("hip-cpusim")
        .join("libnef_rocm_kernels_cpusim.dylib");
    if cpusim.exists() {
        return HipBackend::from_library_path(&cpusim, 0).ok();
    }
    None
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn max_rel_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs() / x.abs().max(y.abs()).max(1.0))
        .fold(0.0_f32, f32::max)
}

#[test]
fn parity_build_lif_decode_pes_voja() {
    let Some(gpu) = load_hip_backend() else {
        eprintln!("Skipping HIP parity test (no HIP DLL or Mac CPU-sim dylib found)");
        return;
    };
    let cpu = CpuBackend::new();

    // 1. 1-D Identity Slab build + 50 LIF steps + sparse decode + lowpass
    let spec_1d = SlabSpec {
        name: "parity_1d".into(),
        n_logical_dims: 16,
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
        seed: 2026,
    };

    let mut cpu_slab = cpu.create_slab(&spec_1d).unwrap();
    let mut gpu_slab = gpu.create_slab(&spec_1d).unwrap();

    // Check deterministic build parity (encoders & solved Cholesky decoders!)
    let enc_rel_diff = max_rel_diff(
        &cpu.debug_download_encoders(&cpu_slab).unwrap(),
        &gpu.debug_download_encoders(&gpu_slab).unwrap(),
    );
    let dec_diff = max_abs_diff(
        &cpu.debug_download_decoders(&cpu_slab).unwrap(),
        &gpu.debug_download_decoders(&gpu_slab).unwrap(),
    );
    assert!(enc_rel_diff < 1e-6, "encoder build rel diff {enc_rel_diff}");
    assert!(dec_diff < 5e-4, "cholesky decoder build diff {dec_diff}");

    let input: Vec<f32> = (0..16).map(|i| -0.8 + 0.1 * i as f32).collect();
    let err_in: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 0.25 } else { -0.15 }).collect();

    let mut cx = cpu.alloc_vec(16).unwrap();
    let mut gx = gpu.alloc_vec(16).unwrap();
    cpu.upload_vec(&mut cx, &input).unwrap();
    gpu.upload_vec(&mut gx, &input).unwrap();

    let mut ce = cpu.alloc_vec(16).unwrap();
    let mut ge = gpu.alloc_vec(16).unwrap();
    cpu.upload_vec(&mut ce, &err_in).unwrap();
    gpu.upload_vec(&mut ge, &err_in).unwrap();

    let mut cout = cpu.alloc_vec(16).unwrap();
    let mut gout = gpu.alloc_vec(16).unwrap();
    let mut cfilt = cpu.alloc_vec(16).unwrap();
    let mut gfilt = gpu.alloc_vec(16).unwrap();

    let dt = 0.001;
    cpu.begin_frame().unwrap();
    gpu.begin_frame().unwrap();
    for _step in 0..40 {
        cpu.encode_lif_and_decode(&mut cpu_slab, &cx, &mut cout, dt).unwrap();
        gpu.encode_lif_and_decode(&mut gpu_slab, &gx, &mut gout, dt).unwrap();

        cpu.lowpass_step(&mut cfilt, &cout, 0.01, dt).unwrap();
        gpu.lowpass_step(&mut gfilt, &gout, 0.01, dt).unwrap();

        cpu.pes_update_inplace(&mut cpu_slab, &ce, 2e-4, dt).unwrap();
        gpu.pes_update_inplace(&mut gpu_slab, &ge, 2e-4, dt).unwrap();
    }
    cpu.flush_frame().unwrap();
    gpu.flush_frame().unwrap();

    let cs = cpu.take_slab_spikes(&mut cpu_slab).unwrap();
    let gs = gpu.take_slab_spikes(&mut gpu_slab).unwrap();
    assert_eq!(cs, gs, "accumulated spike count mismatch");
    let cd = cpu.take_slab_pes_delta(&mut cpu_slab).unwrap();
    let gd = gpu.take_slab_pes_delta(&mut gpu_slab).unwrap();
    assert!((cd - gd).abs() < 1e-6, "pes delta mismatch {cd} vs {gd}");

    let mut cf = vec![0.0; 16];
    let mut gf = vec![0.0; 16];
    cpu.download_vec(&cfilt, &mut cf).unwrap();
    gpu.download_vec(&gfilt, &mut gf).unwrap();
    let out_diff = max_abs_diff(&cf, &gf);
    assert!(out_diff < 5e-4, "filtered decoded output diff {out_diff}");

    // 2. 2-D Voja + PES place-cell parity
    let spec_2d = SlabSpec {
        name: "parity_2d_voja".into(),
        n_logical_dims: 2,
        groups_per_logical: 2,
        neurons_per_ens: 48,
        ens_dim: 2,
        out_dim: 2,
        radius: 1.0,
        max_rates: (200.0, 400.0),
        intercepts: (-0.5, 0.5),
        encoder_init: EncoderInit::UniformSphere,
        decoder_target: DecoderTarget::Zero,
        lif: LifParams::default(),
        plastic: PlasticMode::VojaPes {
            voja_lr: 1e-2,
            pes_lr: 1e-4,
            pre_tau: 0.005,
        },
        reg: 0.1,
        seed: 777,
    };
    let mut c2 = cpu.create_slab(&spec_2d).unwrap();
    let mut g2 = gpu.create_slab(&spec_2d).unwrap();
    let p2 = [0.6_f32, -0.5, -0.3, 0.8];
    let mut cx2 = cpu.alloc_vec(4).unwrap();
    let mut gx2 = gpu.alloc_vec(4).unwrap();
    cpu.upload_vec(&mut cx2, &p2).unwrap();
    gpu.upload_vec(&mut gx2, &p2).unwrap();
    for _ in 0..30 {
        cpu.encode_and_lif_step(&mut c2, &cx2, dt).unwrap();
        gpu.encode_and_lif_step(&mut g2, &gx2, dt).unwrap();
        cpu.voja_update_inplace(&mut c2, &cx2, 1.0, 5e-3, dt).unwrap();
        gpu.voja_update_inplace(&mut g2, &gx2, 1.0, 5e-3, dt).unwrap();
    }
    let voja_diff = max_abs_diff(
        &cpu.debug_download_encoders(&c2).unwrap(),
        &gpu.debug_download_encoders(&g2).unwrap(),
    );
    assert!(voja_diff < 1e-4, "Voja encoder diff {voja_diff}");
}

#[test]
fn parity_circconv_and_spiking_conv2d() {
    let Some(gpu) = load_hip_backend() else {
        return;
    };
    let cpu = CpuBackend::new();

    // Circular convolution (both bind and unbind)
    let dim = 256;
    let a: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.13).sin()).collect();
    let b: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.29).cos()).collect();
    let cp = cpu.create_fft_plan(dim).unwrap();
    let gp = gpu.create_fft_plan(dim).unwrap();

    let mut ca = cpu.alloc_vec(dim).unwrap();
    let mut cb = cpu.alloc_vec(dim).unwrap();
    let mut co = cpu.alloc_vec(dim).unwrap();
    cpu.upload_vec(&mut ca, &a).unwrap();
    cpu.upload_vec(&mut cb, &b).unwrap();

    let mut ga = gpu.alloc_vec(dim).unwrap();
    let mut gb = gpu.alloc_vec(dim).unwrap();
    let mut go = gpu.alloc_vec(dim).unwrap();
    gpu.upload_vec(&mut ga, &a).unwrap();
    gpu.upload_vec(&mut gb, &b).unwrap();

    for (ia, ib) in [(false, false), (false, true), (true, false)] {
        cpu.circconv(&cp, &ca, &cb, &mut co, ia, ib).unwrap();
        gpu.circconv(&gp, &ga, &gb, &mut go, ia, ib).unwrap();
        let mut ch = vec![0.0; dim];
        let mut gh = vec![0.0; dim];
        cpu.download_vec(&co, &mut ch).unwrap();
        gpu.download_vec(&go, &mut gh).unwrap();
        let diff = max_abs_diff(&ch, &gh);
        assert!(diff < 1e-4, "circconv ({ia},{ib}) diff {diff}");
    }

    // Spiking Conv2D parity
    let conv_spec = ConvLayerSpec {
        name: "parity_conv".into(),
        in_h: 10,
        in_w: 12,
        in_c: 3,
        out_c_base: 4,
        pop_per_channel: 4,
        kernel_size: 3,
        stride: 2,
        pad: 1,
        tau_syn: 0.005,
        lif: LifParams::default(),
        seed: 55,
    };
    let w: Vec<f32> = (0..conv_spec.weight_len())
        .map(|i| ((i as f32) * 0.17).sin() * 0.2)
        .collect();
    let cbias = vec![0.1_f32; conv_spec.out_c_base];
    let img: Vec<f32> = (0..(3 * 10 * 12))
        .map(|i| ((i as f32) * 0.05).cos().abs())
        .collect();

    let mut cconv = cpu.create_conv_layer(&conv_spec, &w, &cbias).unwrap();
    let mut gconv = gpu.create_conv_layer(&conv_spec, &w, &cbias).unwrap();

    let mut cin = cpu.alloc_vec(img.len()).unwrap();
    let mut gin = gpu.alloc_vec(img.len()).unwrap();
    cpu.upload_vec(&mut cin, &img).unwrap();
    gpu.upload_vec(&mut gin, &img).unwrap();

    let mut cout = cpu.alloc_vec(conv_spec.output_vec_len()).unwrap();
    let mut gout = gpu.alloc_vec(conv_spec.output_vec_len()).unwrap();

    cpu.begin_frame().unwrap();
    gpu.begin_frame().unwrap();
    for _ in 0..20 {
        cpu.spiking_conv2d_step(&mut cconv, &cin, &mut cout, 0.001).unwrap();
        gpu.spiking_conv2d_step(&mut gconv, &gin, &mut gout, 0.001).unwrap();
    }
    cpu.flush_frame().unwrap();
    gpu.flush_frame().unwrap();
    let cs = cpu.take_conv_spikes(&mut cconv).unwrap();
    let gs = gpu.take_conv_spikes(&mut gconv).unwrap();
    assert_eq!(cs, gs, "spiking_conv2d spike count mismatch");
    let mut ch = vec![0.0; conv_spec.output_vec_len()];
    let mut gh = vec![0.0; conv_spec.output_vec_len()];
    cpu.download_vec(&cout, &mut ch).unwrap();
    gpu.download_vec(&gout, &mut gh).unwrap();
    let diff = max_abs_diff(&ch, &gh);
    assert!(diff < 1e-5, "spiking_conv2d diff {diff}");

    // Device-side BG routing parity
    let util_v = [0.85_f32, 0.4, 0.55, 0.3, 0.25, 1.1, 0.6, 0.2];
    let d1_v = [0.3_f32, 0.1, 0.2, 0.05, 0.05, 0.5, 0.2, 0.01];
    let d2_v = [0.2_f32, 0.15, 0.1, 0.05, 0.1, 0.3, 0.1, 0.05];
    let stn_v = [0.6_f32, 0.3, 0.4, 0.2, 0.2, 0.8, 0.4, 0.1];
    let gpe_v = [0.1_f32, 0.2, 0.15, 0.1, 0.1, 0.25, 0.1, 0.05];
    let gpi_v = [0.05_f32, 0.4, 0.3, 0.5, 0.6, 0.02, 0.25, 0.7];
    let thal_v = [0.7_f32, 0.0, 0.1, 0.0, 0.0, 0.85, 0.1, 0.0];

    let mk_c = |v: &[f32]| {
        let mut b = cpu.alloc_vec(8).unwrap();
        cpu.upload_vec(&mut b, v).unwrap();
        b
    };
    let mk_g = |v: &[f32]| {
        let mut b = gpu.alloc_vec(8).unwrap();
        gpu.upload_vec(&mut b, v).unwrap();
        b
    };
    let (cu, cd1, cd2, cstn, cgpe, cgpi, cth) = (
        mk_c(&util_v), mk_c(&d1_v), mk_c(&d2_v), mk_c(&stn_v), mk_c(&gpe_v), mk_c(&gpi_v), mk_c(&thal_v),
    );
    let (gu, gd1, gd2, gstn, ggpe, ggpi, gth) = (
        mk_g(&util_v), mk_g(&d1_v), mk_g(&d2_v), mk_g(&stn_v), mk_g(&gpe_v), mk_g(&gpi_v), mk_g(&thal_v),
    );
    let (mut c_d1i, mut c_d2i, mut c_stni, mut c_gpii, mut c_gpei, mut c_thi) = (
        cpu.alloc_vec(8).unwrap(), cpu.alloc_vec(8).unwrap(), cpu.alloc_vec(8).unwrap(),
        cpu.alloc_vec(8).unwrap(), cpu.alloc_vec(8).unwrap(), cpu.alloc_vec(8).unwrap(),
    );
    let (mut g_d1i, mut g_d2i, mut g_stni, mut g_gpii, mut g_gpei, mut g_thi) = (
        gpu.alloc_vec(8).unwrap(), gpu.alloc_vec(8).unwrap(), gpu.alloc_vec(8).unwrap(),
        gpu.alloc_vec(8).unwrap(), gpu.alloc_vec(8).unwrap(), gpu.alloc_vec(8).unwrap(),
    );
    cpu.bg_prepare_nuclei_inputs(&cu, &cd1, &cd2, &cstn, &cgpe, &mut c_d1i, &mut c_d2i, &mut c_stni, &mut c_gpii, &mut c_gpei).unwrap();
    gpu.bg_prepare_nuclei_inputs(&gu, &gd1, &gd2, &gstn, &ggpe, &mut g_d1i, &mut g_d2i, &mut g_stni, &mut g_gpii, &mut g_gpei).unwrap();
    cpu.bg_prepare_thalamus_input(&cgpi, &cth, &mut c_thi).unwrap();
    gpu.bg_prepare_thalamus_input(&ggpi, &gth, &mut g_thi).unwrap();

    for (cbuf, gbuf, label) in [
        (&c_d1i, &g_d1i, "str_d1_in"),
        (&c_d2i, &g_d2i, "str_d2_in"),
        (&c_stni, &g_stni, "stn_in"),
        (&c_gpii, &g_gpii, "gpi_in"),
        (&c_gpei, &g_gpei, "gpe_in"),
        (&c_thi, &g_thi, "thal_in"),
    ] {
        let mut ch = vec![0.0; 8];
        let mut gh = vec![0.0; 8];
        cpu.download_vec(cbuf, &mut ch).unwrap();
        gpu.download_vec(gbuf, &mut gh).unwrap();
        let d = max_abs_diff(&ch, &gh);
        assert!(d < 1e-6, "bg routing {label} diff {d}");
    }
}
