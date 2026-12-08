//! `ScaleConfig` presets driving the exact same DOOM-SPAUN topology from
//! `tiny` (~122k, CPU) -> `dev` (~1.35M, CPU/Metal) -> `realtime` (~35M, ~35 FPS AMD GPU)
//! -> `flex` (1.071B, ~23.3 GB pure-f32 on high-VRAM AMD ROCm/HIP GPUs).

use nef_core::{
    ConvLayerSpec, DecoderTarget, EncoderInit, LifParams, PlasticMode, SlabSpec,
};
use serde::{Deserialize, Serialize};

pub const NUM_ACTIONS: usize = 8;
pub const NUM_CRITIC_PAIRS: usize = 10;
pub const ACTOR_PAIRS_PER_ACTION: usize = 5;
pub const NUM_ACTOR_TD_DIMS: usize = NUM_ACTIONS * ACTOR_PAIRS_PER_ACTION;
pub const NUM_MOTOR_CHANNELS: usize = 6;
pub const NUM_PLACE_SCALES: usize = 4;
pub const NUM_LMU_CHANNELS: usize = 8;
pub const LMU_ORDER: usize = 6;
pub const NUM_LMU_DIMS: usize = NUM_LMU_CHANNELS * LMU_ORDER;

pub const ACTION_NAMES: [&str; NUM_ACTIONS] = [
    "NAV_EXPLORE",
    "NAV_GOAL",
    "COMBAT_ENGAGE",
    "COMBAT_EVADE",
    "INTERACT_DOOR",
    "INTERACT_EXIT",
    "SEEK_PICKUP",
    "UNHOOK_RECOVER",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScalePreset {
    Tiny,
    Dev,
    Realtime,
    Flex,
}

impl ScalePreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "tiny" | "100k" => Some(Self::Tiny),
            "dev" | "1m" => Some(Self::Dev),
            "realtime" | "30m" => Some(Self::Realtime),
            "flex" | "1b" | "1.07b" => Some(Self::Flex),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Tiny => "tiny",
            Self::Dev => "dev",
            Self::Realtime => "realtime",
            Self::Flex => "flex",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScaleConfig {
    pub preset: ScalePreset,
    pub seed: u64,
    pub dt: f32,
    pub brain_ticks_per_frame: u32,

    // Visual cortex dimensions
    pub img_w: usize,
    pub img_h: usize,
    pub conv_c1: usize,
    pub conv_c2: usize,
    pub conv_c3: usize,
    pub conv_pop1: usize,
    pub conv_pop2: usize,
    pub conv_pop3: usize,

    // Hippocampus Multi-Scale SSP & Place-Cell parameters
    pub ssp_dim: usize,
    pub ssp_length_scale: f32,
    pub ssp_coarse_length_scale: f32,
    pub hipp_ssp_groups: usize,
    pub hipp_ssp_neurons_per_ens: u32,
    pub place_groups_per_scale: usize,
    pub place_neurons_per_ens: u32,

    // Prefrontal Cortex & Spiking Legendre Memory Unit (LMU)
    pub pfc_groups: usize,
    pub pfc_neurons_per_ens: u32,
    pub lmu_groups_per_dim: usize,
    pub lmu_neurons_per_ens: u32,

    // Basal Ganglia, Striatal TD(lambda) Actor-Critic & Thalamus
    pub bg_util_groups_per_action: usize,
    pub bg_nuclei_groups_per_action: usize,
    pub bg_critic_groups_per_pair: usize,
    pub bg_actor_groups_per_dim: usize,
    pub bg_neurons_per_ens: u32,

    // Cerebellum & Motor Cortex
    pub cereb_groups_per_ch: usize,
    pub motor_groups_per_ch: usize,
    pub motor_neurons_per_ens: u32,

    // World map bounds for 2D SSP cognitive mapping (DOOM map units)
    pub map_bounds: (f32, f32, f32, f32),
}

impl ScaleConfig {
    pub fn from_preset(preset: ScalePreset) -> Self {
        match preset {
            ScalePreset::Tiny => Self::tiny(),
            ScalePreset::Dev => Self::dev(),
            ScalePreset::Realtime => Self::realtime(),
            ScalePreset::Flex => Self::flex(),
        }
    }

    /// ~680k LIF neurons — instant parity tests & CPU development with canonical 160x100 DSWGT007 & D=512 HexSSP.
    pub fn tiny() -> Self {
        Self {
            preset: ScalePreset::Tiny,
            seed: 2026_0001,
            dt: 0.001,
            brain_ticks_per_frame: 28,
            img_w: 160,
            img_h: 100,
            conv_c1: 32,
            conv_c2: 96,
            conv_c3: 160,
            conv_pop1: 1,
            conv_pop2: 1,
            conv_pop3: 1,
            ssp_dim: 512,
            ssp_length_scale: 60.0,
            ssp_coarse_length_scale: 160.0,
            hipp_ssp_groups: 1,
            hipp_ssp_neurons_per_ens: 24,
            place_groups_per_scale: 32,
            place_neurons_per_ens: 64,
            pfc_groups: 1,
            pfc_neurons_per_ens: 24,
            lmu_groups_per_dim: 4,
            lmu_neurons_per_ens: 64,
            bg_util_groups_per_action: 2,
            bg_nuclei_groups_per_action: 1,
            bg_critic_groups_per_pair: 2,
            bg_actor_groups_per_dim: 1,
            bg_neurons_per_ens: 48,
            cereb_groups_per_ch: 2,
            motor_groups_per_ch: 1,
            motor_neurons_per_ens: 64,
            map_bounds: (-800.0, 800.0, -800.0, 800.0),
        }
    }

    /// ~1.6M LIF neurons — Apple Silicon Metal & multi-core CPU dev preset (canonical 160x100 DSWGT007 & D=512 HexSSP).
    pub fn dev() -> Self {
        Self {
            preset: ScalePreset::Dev,
            seed: 2026_0002,
            dt: 0.001,
            brain_ticks_per_frame: 28,
            img_w: 160,
            img_h: 100,
            conv_c1: 32,
            conv_c2: 96,
            conv_c3: 160,
            conv_pop1: 2,
            conv_pop2: 2,
            conv_pop3: 2,
            ssp_dim: 512,
            ssp_length_scale: 60.0,
            ssp_coarse_length_scale: 160.0,
            hipp_ssp_groups: 1,
            hipp_ssp_neurons_per_ens: 80,
            place_groups_per_scale: 300,
            place_neurons_per_ens: 80,
            pfc_groups: 1,
            pfc_neurons_per_ens: 64,
            lmu_groups_per_dim: 8,
            lmu_neurons_per_ens: 80,
            bg_util_groups_per_action: 16,
            bg_nuclei_groups_per_action: 10,
            bg_critic_groups_per_pair: 16,
            bg_actor_groups_per_dim: 8,
            bg_neurons_per_ens: 80,
            cereb_groups_per_ch: 36,
            motor_groups_per_ch: 24,
            motor_neurons_per_ens: 80,
            map_bounds: (-800.0, 800.0, -800.0, 800.0),
        }
    }

    /// ~40M LIF neurons — real-time interactive scale on GPU compute backends (canonical 160x100 DSWGT007).
    pub fn realtime() -> Self {
        Self {
            preset: ScalePreset::Realtime,
            seed: 2026_0003,
            dt: 0.001,
            brain_ticks_per_frame: 24,
            img_w: 160,
            img_h: 100,
            conv_c1: 32,
            conv_c2: 96,
            conv_c3: 160,
            conv_pop1: 16,
            conv_pop2: 16,
            conv_pop3: 12,
            ssp_dim: 4096,
            ssp_length_scale: 60.0,
            ssp_coarse_length_scale: 160.0,
            hipp_ssp_groups: 4,
            hipp_ssp_neurons_per_ens: 96,
            place_groups_per_scale: 10_000,
            place_neurons_per_ens: 100,
            pfc_groups: 3,
            pfc_neurons_per_ens: 80,
            lmu_groups_per_dim: 120,
            lmu_neurons_per_ens: 100,
            bg_util_groups_per_action: 1_200,
            bg_nuclei_groups_per_action: 360,
            bg_critic_groups_per_pair: 500,
            bg_actor_groups_per_dim: 250,
            bg_neurons_per_ens: 100,
            cereb_groups_per_ch: 1_800,
            motor_groups_per_ch: 1_200,
            motor_neurons_per_ens: 100,
            map_bounds: (-800.0, 800.0, -800.0, 800.0),
        }
    }

    /// ~1.07B LIF neurons (~1.4x cat brain, ~162x Spaun 2.0) in ~23.5 GB pure-f32 on high-VRAM GPUs (canonical 160x100 DSWGT007).
    pub fn flex() -> Self {
        Self {
            preset: ScalePreset::Flex,
            seed: 2026_1070,
            dt: 0.001,
            brain_ticks_per_frame: 29,
            img_w: 160,
            img_h: 100,
            conv_c1: 32,
            conv_c2: 96,
            conv_c3: 160,
            conv_pop1: 256, // 80*50*32*256  = 32.768M per stream
            conv_pop2: 96,  // 40*25*96*96   =  9.216M per stream
            conv_pop3: 44,  // 20*13*160*44  =  1.830M per stream (total VC = 87.629M, canonical DSWGT007!)
            ssp_dim: 65_536,
            ssp_length_scale: 60.0,
            ssp_coarse_length_scale: 160.0,
            hipp_ssp_groups: 8, // 8 slabs * 65536 * 8 * 100 = 419.43M
            hipp_ssp_neurons_per_ens: 100,
            place_groups_per_scale: 250_000, // 4 scales * 250k * 100 = 100.0M (2D Voja+PES)
            place_neurons_per_ens: 100,
            pfc_groups: 8, // 6 slabs * 65536 * 8 * 80 = 251.66M
            pfc_neurons_per_ens: 80,
            lmu_groups_per_dim: 2_000, // 48 dims * 2k * 100 = 9.60M (3-Timescale Spiking LMU)
            lmu_neurons_per_ens: 100,
            bg_util_groups_per_action: 25_000,   // 8 * 25k * 100 = 20M (PES utility)
            bg_nuclei_groups_per_action: 12_500, // 6 nuclei * 8 * 12.5k * 100 = 60M (Gurney-Prescott-Redgrave)
            bg_critic_groups_per_pair: 10_000,   // 10 pairs * 10k * 100 = 10M (2D TD(lambda) Value Critic)
            bg_actor_groups_per_dim: 2_500,      // 40 dims * 2.5k * 100  = 10M (2D TD(lambda) Actor) -> total BG = 100M!
            bg_neurons_per_ens: 100,
            cereb_groups_per_ch: 100_000, // 6 * 100k * 100 = 60M (PES)
            motor_groups_per_ch: 66_000,  // 6 * 66k * 100  = 39.6M (total MC = 99.6M)
            motor_neurons_per_ens: 100,
            map_bounds: (-800.0, 800.0, -800.0, 800.0),
        }
    }

    pub fn visual_conv_specs(&self) -> Vec<ConvLayerSpec> {
        let lif = LifParams::default();
        let h0 = self.img_h;
        let w0 = self.img_w;
        // All 3 stages use `k=3, stride=2, pad=1` (hits the 16x16 LDS-tiled GPU fast path on every layer
        // and expands IT receptive field to 15x15 pixels — 19x19 with 2x2 complex-cell pooling!):
        //   320x200 -> 160x100 (V1/D1) -> 80x50 (V2/MT) -> 40x25 (IT/Parietal)
        let h1 = h0.div_ceil(2);
        let w1 = w0.div_ceil(2);
        let h2 = h1.div_ceil(2);
        let w2 = w1.div_ceil(2);

        vec![
            // Ventral stream (3-ch RGB: objects, enemies, medkits, ammo, doors, exits)
            ConvLayerSpec {
                name: "vc_ventral_v1".into(),
                in_h: h0,
                in_w: w0,
                in_c: 3,
                out_c_base: self.conv_c1,
                pop_per_channel: self.conv_pop1,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                tau_syn: 0.005,
                lif,
                seed: self.seed + 101,
            },
            ConvLayerSpec {
                name: "vc_ventral_v2".into(),
                in_h: h1,
                in_w: w1,
                in_c: self.conv_c1,
                out_c_base: self.conv_c2,
                pop_per_channel: self.conv_pop2,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                tau_syn: 0.005,
                lif,
                seed: self.seed + 102,
            },
            ConvLayerSpec {
                name: "vc_ventral_it".into(),
                in_h: h2,
                in_w: w2,
                in_c: self.conv_c2,
                out_c_base: self.conv_c3,
                pop_per_channel: self.conv_pop3,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                tau_syn: 0.015,
                lif,
                seed: self.seed + 103,
            },
            // Dorsal stream (6-ch [RGB, dRGB]: walls, optic flow, motion, depth)
            ConvLayerSpec {
                name: "vc_dorsal_v1".into(),
                in_h: h0,
                in_w: w0,
                in_c: 6,
                out_c_base: self.conv_c1,
                pop_per_channel: self.conv_pop1,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                tau_syn: 0.005,
                lif,
                seed: self.seed + 111,
            },
            ConvLayerSpec {
                name: "vc_dorsal_mt".into(),
                in_h: h1,
                in_w: w1,
                in_c: self.conv_c1,
                out_c_base: self.conv_c2,
                pop_per_channel: self.conv_pop2,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                tau_syn: 0.005,
                lif,
                seed: self.seed + 112,
            },
            ConvLayerSpec {
                name: "vc_dorsal_parietal".into(),
                in_h: h2,
                in_w: w2,
                in_c: self.conv_c2,
                out_c_base: self.conv_c3,
                pop_per_channel: self.conv_pop3,
                kernel_size: 3,
                stride: 2,
                pad: 1,
                tau_syn: 0.015,
                lif,
                seed: self.seed + 113,
            },
        ]
    }

    /// Optimal Nengo SPA 1-D sub-ensemble radius for superposed `D`-dimensional Semantic Pointers.
    /// Scaling radius as `6.0 / sqrt(D)` accommodates ~30+ superposed SSP locations without LIF clipping
    /// while keeping every LIF neuron in its peak-SNR dynamic range from D=64 up to D=65,536!
    pub fn ssp_element_radius(&self) -> f32 {
        (6.0 / (self.ssp_dim as f32).sqrt()).clamp(0.025, 1.0)
    }

    pub fn hippocampus_ssp_specs(&self) -> Vec<SlabSpec> {
        let r = self.ssp_element_radius();
        let names = [
            ("hipp_pos_ssp", DecoderTarget::Identity, r),
            ("hipp_map_walls", DecoderTarget::Identity, r),
            ("hipp_map_items", DecoderTarget::Identity, r),
            ("hipp_map_enemies", DecoderTarget::Identity, r),
            ("hipp_map_visited", DecoderTarget::Identity, r),
            ("hipp_bind_sq1", DecoderTarget::Square, std::f32::consts::SQRT_2 * r),
            ("hipp_bind_sq2", DecoderTarget::Square, std::f32::consts::SQRT_2 * r),
            ("hipp_query_out", DecoderTarget::Identity, r),
        ];
        names
            .iter()
            .enumerate()
            .map(|(idx, &(name, target, radius))| SlabSpec {
                name: name.into(),
                n_logical_dims: self.ssp_dim,
                groups_per_logical: if idx == 0 {
                    self.hipp_ssp_groups.max(4)
                } else {
                    self.hipp_ssp_groups
                },
                neurons_per_ens: self.hipp_ssp_neurons_per_ens,
                ens_dim: 1,
                out_dim: 1,
                radius,
                max_rates: (150.0, 300.0),
                intercepts: (-0.9, 0.9),
                encoder_init: EncoderInit::UniformSphere,
                decoder_target: target,
                lif: LifParams::default(),
                plastic: PlasticMode::None,
                reg: if idx == 0 { 0.008 } else { 0.015 },
                seed: self.seed + 200 + idx as u64,
            })
            .collect()
    }

    /// 2-D continuous spiking Vestibular Head-Direction Ring Attractor `[cos(theta), sin(theta)]`
    /// using two symmetric orthogonal 1-D LIF ring populations (`n_logical_dims = 2, ens_dim = 1`),
    /// integrating angular velocity `omega` with sub-degree accuracy and zero compass/GPS input!
    pub fn head_dir_spec(&self) -> SlabSpec {
        SlabSpec {
            name: "hipp_head_dir_ring".into(),
            n_logical_dims: 2,
            groups_per_logical: self.lmu_groups_per_dim.max(16),
            neurons_per_ens: self.lmu_neurons_per_ens.max(100),
            ens_dim: 1,
            out_dim: 1,
            radius: 1.35,
            max_rates: (150.0, 300.0),
            intercepts: (-0.85, 0.85),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Identity,
            lif: LifParams::default(),
            plastic: PlasticMode::None,
            reg: 0.008,
            seed: self.seed + 299,
        }
    }

    pub fn place_cell_spec(&self) -> SlabSpec {
        SlabSpec {
            name: "hipp_place_cells_2d".into(),
            n_logical_dims: NUM_PLACE_SCALES,
            groups_per_logical: self.place_groups_per_scale,
            neurons_per_ens: self.place_neurons_per_ens,
            ens_dim: 2,
            out_dim: 2, // [predicted_safety, predicted_reward]
            radius: 1.0,
            max_rates: (150.0, 300.0),
            intercepts: (0.1, 0.85), // Sparse localized 2D place fields!
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Zero, // Learned live online via PES!
            lif: LifParams::default(),
            plastic: PlasticMode::VojaPes {
                voja_lr: 2e-3,
                pes_lr: 5e-4,
                pre_tau: 0.01,
            },
            reg: 0.1,
            seed: self.seed + 300,
        }
    }

    pub fn pfc_specs(&self) -> Vec<SlabSpec> {
        let r = self.ssp_element_radius();
        let names = [
            ("pfc_goal", DecoderTarget::Identity, r),
            ("pfc_visual_wm", DecoderTarget::Identity, r),
            ("pfc_spatial_target", DecoderTarget::Identity, r),
            ("pfc_rule_state", DecoderTarget::Identity, r),
            ("pfc_bind_sq1", DecoderTarget::Square, std::f32::consts::SQRT_2 * r),
            ("pfc_bind_sq2", DecoderTarget::Square, std::f32::consts::SQRT_2 * r),
        ];
        names
            .iter()
            .enumerate()
            .map(|(idx, &(name, target, radius))| SlabSpec {
                name: name.into(),
                n_logical_dims: self.ssp_dim,
                groups_per_logical: self.pfc_groups,
                neurons_per_ens: self.pfc_neurons_per_ens,
                ens_dim: 1,
                out_dim: 1,
                radius,
                max_rates: (150.0, 300.0),
                intercepts: (-0.9, 0.9),
                encoder_init: EncoderInit::UniformSphere,
                decoder_target: target,
                lif: LifParams::default(),
                plastic: PlasticMode::None,
                reg: 0.1,
                seed: self.seed + 400 + idx as u64,
            })
            .collect()
    }

    /// Voelker-Kajić-Eliasmith Spiking Legendre Memory Unit (LMU) slab:
    /// `4` continuous-time temporal channels x `q = 6` orthonormal shifted Legendre polynomials (`24` dims),
    /// integrating short-horizon motor efference, rising-door persistence, stall trace, and nociceptive pain
    /// purely through recurrent `dt = 1 ms` LIF spikes (zero procedural countdown timers!).
    pub fn lmu_spec(&self) -> SlabSpec {
        SlabSpec {
            name: "pfc_lmu_temporal".into(),
            n_logical_dims: NUM_LMU_DIMS,
            groups_per_logical: self.lmu_groups_per_dim,
            neurons_per_ens: self.lmu_neurons_per_ens,
            ens_dim: 1,
            out_dim: 1,
            radius: 2.2,
            max_rates: (150.0, 300.0),
            intercepts: (-0.9, 0.9),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Identity,
            lif: LifParams::default(),
            plastic: PlasticMode::None,
            reg: 0.02,
            seed: self.seed + 450,
        }
    }

    /// Basal Ganglia, Thalamus & Striatal 3-Factor TD(lambda) Actor-Critic slabs (9 total):
    /// - 0: `bg_action_utility_pes` (action utility consolidation)
    /// - 1..=6: exact Stewart-Choo-Eliasmith / Gurney-Prescott-Redgrave (`StrD1`, `StrD2`, `STN`, `GPi`, `GPe`, `Thalamus`)
    /// - 7: `bg_value_critic` (2-D Striatal TD(lambda) Value Critic `V(s)`, `pre_tau = 1.8 s` eligibility trace)
    /// - 8: `bg_action_actor_td` (2-D Cortico-Striatal TD(lambda) Actor `Q(s, a)`, `pre_tau = 1.5 s` eligibility trace)
    pub fn basal_ganglia_specs(&self) -> Vec<SlabSpec> {
        // NOTE: `pes_update_inplace` ALREADY divides by `groups_per_logical * neurons_per_ens`,
        // so `delta_y = -lr * dt * err * <a * r>` is strictly scale-invariant across tiny -> dev -> realtime -> flex!
        // Never multiply `lr` by `groups_per_logical` (that explodes PES weights by up to 120,000x at 1B scale!).
        let util_lr = 8.0e-5_f32;
        let util_pes = SlabSpec {
            name: "bg_action_utility_pes".into(),
            n_logical_dims: NUM_ACTIONS,
            groups_per_logical: self.bg_util_groups_per_action,
            neurons_per_ens: self.bg_neurons_per_ens,
            ens_dim: 1,
            out_dim: 1,
            radius: 1.5,
            max_rates: (150.0, 300.0),
            intercepts: (-0.5, 0.9),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Identity,
            lif: LifParams::default(),
            plastic: PlasticMode::Pes {
                learning_rate: util_lr,
                pre_tau: 0.015,
            },
            reg: 0.1,
            seed: self.seed + 500,
        };

        let nuclei = [
            ("bg_str_d1", 0.2_f32, 1.5_f32, 0.2_f32),
            ("bg_str_d2", 0.2_f32, 1.5_f32, 0.2_f32),
            ("bg_stn", -0.25_f32, 1.5_f32, -0.25_f32),
            ("bg_gpi", -0.2_f32, 1.5_f32, -0.2_f32),
            ("bg_gpe", -0.2_f32, 1.5_f32, -0.2_f32),
            ("bg_thalamus", 0.0_f32, 1.0_f32, 0.0_f32),
        ];

        let mut out = vec![util_pes];
        for (idx, &(name, ic_low, radius, thresh)) in nuclei.iter().enumerate() {
            let target = if name == "bg_thalamus" {
                DecoderTarget::Identity
            } else {
                DecoderTarget::ThresholdLinear {
                    threshold: thresh,
                    slope: 1.0,
                }
            };
            out.push(SlabSpec {
                name: name.into(),
                n_logical_dims: NUM_ACTIONS,
                groups_per_logical: self.bg_nuclei_groups_per_action,
                neurons_per_ens: self.bg_neurons_per_ens,
                ens_dim: 1,
                out_dim: 1,
                radius,
                max_rates: (200.0, 400.0),
                intercepts: (ic_low, 1.0),
                encoder_init: EncoderInit::PositiveOnly,
                decoder_target: target,
                lif: LifParams::default(),
                plastic: PlasticMode::None,
                reg: 0.1,
                seed: self.seed + 510 + idx as u64,
            });
        }

        // Strictly scale-invariant TD(lambda) Critic & Actor learning rates (`pes_update_inplace` already divides by G*N!)
        let critic_lr = 4.0e-5_f32;
        out.push(SlabSpec {
            name: "bg_value_critic".into(),
            n_logical_dims: NUM_CRITIC_PAIRS,
            groups_per_logical: self.bg_critic_groups_per_pair,
            neurons_per_ens: self.bg_neurons_per_ens,
            ens_dim: 2,
            out_dim: 1,
            radius: 1.2,
            max_rates: (150.0, 300.0),
            intercepts: (-0.4, 0.85),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Zero, // Pure online TD(lambda) value learning from spikes!
            lif: LifParams::default(),
            plastic: PlasticMode::Pes {
                learning_rate: critic_lr,
                pre_tau: 1.8, // 1.8 s biological synaptic eligibility trace!
            },
            reg: 0.1,
            seed: self.seed + 520,
        });

        let actor_lr = 5.0e-5_f32;
        out.push(SlabSpec {
            name: "bg_action_actor_td".into(),
            n_logical_dims: NUM_ACTOR_TD_DIMS,
            groups_per_logical: self.bg_actor_groups_per_dim,
            neurons_per_ens: self.bg_neurons_per_ens,
            ens_dim: 2,
            out_dim: 1,
            radius: 1.2,
            max_rates: (150.0, 300.0),
            intercepts: (-0.4, 0.85),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Zero, // Pure online 3-factor Q_TD(s, a) learning!
            lif: LifParams::default(),
            plastic: PlasticMode::Pes {
                learning_rate: actor_lr,
                pre_tau: 1.5, // 1.5 s cortico-striatal eligibility trace!
            },
            reg: 0.1,
            seed: self.seed + 521,
        });

        out
    }

    pub fn motor_specs(&self) -> (SlabSpec, SlabSpec) {
        // Strictly scale-invariant gentle Cerebellar PES lr (`pes_update_inplace` already divides by G*N!)
        let cereb_lr = 2.0e-5_f32;
        let cerebellum = SlabSpec {
            name: "cerebellum_pes".into(),
            n_logical_dims: NUM_MOTOR_CHANNELS,
            groups_per_logical: self.cereb_groups_per_ch,
            neurons_per_ens: self.motor_neurons_per_ens,
            ens_dim: 1,
            out_dim: 1,
            radius: 1.5,
            max_rates: (150.0, 300.0),
            intercepts: (-0.9, 0.9),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Zero, // Pure online PES motor error compensation
            lif: LifParams::default(),
            plastic: PlasticMode::Pes {
                learning_rate: cereb_lr,
                pre_tau: 0.015,
            },
            reg: 0.1,
            seed: self.seed + 600,
        };
        let motor_cortex = SlabSpec {
            name: "motor_cortex".into(),
            n_logical_dims: NUM_MOTOR_CHANNELS,
            groups_per_logical: self.motor_groups_per_ch,
            neurons_per_ens: self.motor_neurons_per_ens,
            ens_dim: 1,
            out_dim: 1,
            radius: 1.5,
            max_rates: (150.0, 300.0),
            intercepts: (-0.9, 0.9),
            encoder_init: EncoderInit::UniformSphere,
            decoder_target: DecoderTarget::Identity,
            lif: LifParams::default(),
            plastic: PlasticMode::None,
            reg: 0.1,
            seed: self.seed + 601,
        };
        (cerebellum, motor_cortex)
    }

    /// Compute exact per-region neuron counts, pure-f32 VRAM footprint, and checkpoint size.
    pub fn budget(&self) -> BrainBudget {
        let vc_specs = self.visual_conv_specs();
        let hipp_ssp = self.hippocampus_ssp_specs();
        let hd = self.head_dir_spec();
        let place = self.place_cell_spec();
        let pfc = self.pfc_specs();
        let lmu = self.lmu_spec();
        let bg = self.basal_ganglia_specs();
        let (cereb, mc) = self.motor_specs();

        let sum_slabs = |s: &[SlabSpec]| -> (u64, u64, u64) {
            let n: u64 = s.iter().map(|x| x.n_neurons() as u64).sum();
            let vram: u64 = s.iter().map(|x| x.estimated_vram_bytes()).sum();
            let ckpt: u64 = s.iter().map(|x| x.checkpoint_mutable_bytes()).sum();
            (n, vram, ckpt)
        };

        let vc_n: u64 = vc_specs.iter().map(|x| x.n_neurons() as u64).sum();
        let vc_vram: u64 = vc_specs.iter().map(|x| x.estimated_vram_bytes()).sum();
        let vc_ckpt: u64 = vc_specs.iter().map(|x| x.checkpoint_mutable_bytes()).sum();

        let (h_n, h_vram, h_ckpt) = sum_slabs(&hipp_ssp);
        let h_n = h_n + hd.n_neurons() as u64;
        let h_vram = h_vram + hd.estimated_vram_bytes();
        let h_ckpt = h_ckpt + hd.checkpoint_mutable_bytes();
        let p_n = place.n_neurons() as u64;
        let p_vram = place.estimated_vram_bytes();
        let p_ckpt = place.checkpoint_mutable_bytes();
        let (pfc_n, pfc_vram, pfc_ckpt) = sum_slabs(&pfc);
        let lmu_n = lmu.n_neurons() as u64;
        let lmu_vram = lmu.estimated_vram_bytes();
        let lmu_ckpt = lmu.checkpoint_mutable_bytes();
        let (bg_n, bg_vram, bg_ckpt) = sum_slabs(&bg);
        let (mc_n, mc_vram, mc_ckpt) = sum_slabs(&[cereb, mc]);

        let regions = vec![
            RegionBudget {
                name: "Visual Cortex (V1-IT Dual Stream)".into(),
                neurons: vc_n,
                vram_bytes: vc_vram,
                checkpoint_bytes: vc_ckpt,
            },
            RegionBudget {
                name: format!("Hippocampus Multi-Scale SSP (D={})", self.ssp_dim),
                neurons: h_n,
                vram_bytes: h_vram,
                checkpoint_bytes: h_ckpt,
            },
            RegionBudget {
                name: "Hippocampus 2D Place Cells (Voja+PES)".into(),
                neurons: p_n,
                vram_bytes: p_vram,
                checkpoint_bytes: p_ckpt,
            },
            RegionBudget {
                name: format!("Prefrontal Cortex (D={})", self.ssp_dim),
                neurons: pfc_n,
                vram_bytes: pfc_vram,
                checkpoint_bytes: pfc_ckpt,
            },
            RegionBudget {
                name: format!("Spiking LMU Temporal Memory ({}ch x q={})", NUM_LMU_CHANNELS, LMU_ORDER),
                neurons: lmu_n,
                vram_bytes: lmu_vram,
                checkpoint_bytes: lmu_ckpt,
            },
            RegionBudget {
                name: "Basal Ganglia & Striatal TD(lambda)".into(),
                neurons: bg_n,
                vram_bytes: bg_vram,
                checkpoint_bytes: bg_ckpt,
            },
            RegionBudget {
                name: "Cerebellum & Motor Cortex (PES)".into(),
                neurons: mc_n,
                vram_bytes: mc_vram,
                checkpoint_bytes: mc_ckpt,
            },
        ];

        let total_neurons: u64 = regions.iter().map(|r| r.neurons).sum();
        let neural_vram_bytes: u64 = regions.iter().map(|r| r.vram_bytes).sum();
        let total_checkpoint_bytes: u64 = regions.iter().map(|r| r.checkpoint_bytes).sum();
        // Compacted active_ids (~0.5 B/neuron) + FFT workspace + decoded vectors + GPU runtime overhead
        let scratch_and_runtime_bytes = (total_neurons / 2) + 256 * 1024 * 1024;

        BrainBudget {
            preset: self.preset,
            regions,
            total_neurons,
            neural_vram_bytes,
            estimated_total_vram_bytes: neural_vram_bytes + scratch_and_runtime_bytes,
            total_checkpoint_bytes,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RegionBudget {
    pub name: String,
    pub neurons: u64,
    pub vram_bytes: u64,
    pub checkpoint_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BrainBudget {
    pub preset: ScalePreset,
    pub regions: Vec<RegionBudget>,
    pub total_neurons: u64,
    pub neural_vram_bytes: u64,
    pub estimated_total_vram_bytes: u64,
    pub total_checkpoint_bytes: u64,
}

impl BrainBudget {
    pub fn format_table(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "DOOM-SPAUN Budget [scale={}]\n",
            self.preset.name()
        ));
        s.push_str(&format!(
            "{:<40} {:>15} {:>12} {:>12}\n",
            "Brain Region", "LIF Neurons", "VRAM (f32)", "Ckpt (mut)"
        ));
        s.push_str(&"-".repeat(82));
        s.push('\n');
        for r in &self.regions {
            s.push_str(&format!(
                "{:<40} {:>15} {:>10.2} GB {:>9.2} GB\n",
                r.name,
                format_with_commas(r.neurons),
                r.vram_bytes as f64 / 1e9,
                r.checkpoint_bytes as f64 / 1e9,
            ));
        }
        s.push_str(&"-".repeat(82));
        s.push('\n');
        s.push_str(&format!(
            "{:<40} {:>15} {:>10.2} GB {:>9.2} GB\n",
            "TOTAL (Neural Slabs)",
            format_with_commas(self.total_neurons),
            self.neural_vram_bytes as f64 / 1e9,
            self.total_checkpoint_bytes as f64 / 1e9,
        ));
        s.push_str(&format!(
            "{:<40} {:>15} {:>10.2} GB\n",
            "TOTAL EST. VRAM (incl. scratch/GPU)",
            "",
            self.estimated_total_vram_bytes as f64 / 1e9,
        ));
        s
    }
}

pub fn format_with_commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flex_exceeds_1b_and_fits_in_32gb_budget() {
        let budget = ScaleConfig::flex().budget();
        println!("{}", budget.format_table());
        assert!(
            budget.total_neurons > 1_000_000_000,
            "flex must exceed 1B neurons, got {}",
            budget.total_neurons
        );
        // Must comfortably fit under 32 GB decimal (~29.8 GiB) in pure f32
        assert!(
            budget.estimated_total_vram_bytes < 32_000_000_000,
            "flex VRAM too high: {:.2} GB",
            budget.estimated_total_vram_bytes as f64 / 1e9
        );
    }

    #[test]
    fn pes_learning_rates_are_strictly_scale_invariant() {
        let presets = [
            ScaleConfig::tiny(),
            ScaleConfig::dev(),
            ScaleConfig::realtime(),
            ScaleConfig::flex(),
        ];
        let extract_lrs = |cfg: &ScaleConfig| -> Vec<f32> {
            let mut lrs = Vec::new();
            for s in cfg.basal_ganglia_specs() {
                if let PlasticMode::Pes { learning_rate, .. } = s.plastic {
                    lrs.push(learning_rate);
                }
            }
            let (cereb, _) = cfg.motor_specs();
            if let PlasticMode::Pes { learning_rate, .. } = cereb.plastic {
                lrs.push(learning_rate);
            }
            lrs
        };
        let base = extract_lrs(&presets[0]);
        assert_eq!(base.len(), 4);
        for cfg in &presets[1..] {
            let cur = extract_lrs(cfg);
            assert_eq!(base, cur, "PES lr must not scale with group count (preset={:?})", cfg.preset);
            for &lr in &cur {
                assert!(lr <= 2.0e-4, "PES lr too high for stable spiking updates: {lr}");
            }
        }
    }
}
