//! `ScaleConfig` presets driving the exact same DOOM-SPAUN topology from
//! `tiny` (~122k, CPU) -> `dev` (~1.35M, CPU/Metal) -> `realtime` (~35M, ~35 FPS AMD GPU)
//! -> `flex` (1.071B, ~23.3 GB pure-f32 on high-VRAM AMD ROCm/HIP GPUs).

use nef_core::{
    ConvLayerSpec, DecoderTarget, EncoderInit, LifParams, PlasticMode, SlabSpec,
};
use serde::{Deserialize, Serialize};

pub const NUM_ACTIONS: usize = 10;
pub const NUM_CRITIC_PAIRS: usize = 8;
pub const ACTOR_PAIRS_PER_ACTION: usize = 4;
pub const NUM_ACTOR_TD_DIMS: usize = NUM_ACTIONS * ACTOR_PAIRS_PER_ACTION;
pub const NUM_MOTOR_CHANNELS: usize = 5;
pub const NUM_PLACE_SCALES: usize = 4;

pub const ACTION_NAMES: [&str; NUM_ACTIONS] = [
    "EXPLORE_FWD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "STRAFE_LEFT",
    "STRAFE_RIGHT",
    "ENGAGE_FIRE",
    "SEEK_MEDKIT",
    "RETREAT_DODGE",
    "INTERACT_USE",
    "NAVIGATE_GOAL",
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

    // Hippocampus SSP & Place-Cell parameters
    pub ssp_dim: usize,
    pub ssp_length_scale: f32,
    pub hipp_ssp_groups: usize,
    pub hipp_ssp_neurons_per_ens: u32,
    pub place_groups_per_scale: usize,
    pub place_neurons_per_ens: u32,

    // Prefrontal Cortex
    pub pfc_groups: usize,
    pub pfc_neurons_per_ens: u32,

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

    /// ~122k LIF neurons — instant parity tests & Mac CPU development.
    pub fn tiny() -> Self {
        Self {
            preset: ScalePreset::Tiny,
            seed: 2026_0001,
            dt: 0.001,
            brain_ticks_per_frame: 28,
            img_w: 64,
            img_h: 40,
            conv_c1: 8,
            conv_c2: 12,
            conv_c3: 16,
            conv_pop1: 1,
            conv_pop2: 2,
            conv_pop3: 4,
            ssp_dim: 64,
            ssp_length_scale: 120.0,
            hipp_ssp_groups: 1,
            hipp_ssp_neurons_per_ens: 50,
            place_groups_per_scale: 32,
            place_neurons_per_ens: 64,
            pfc_groups: 1,
            pfc_neurons_per_ens: 50,
            bg_util_groups_per_action: 2,
            bg_nuclei_groups_per_action: 1,
            bg_critic_groups_per_pair: 2,
            bg_actor_groups_per_dim: 1,
            bg_neurons_per_ens: 64,
            cereb_groups_per_ch: 2,
            motor_groups_per_ch: 1,
            motor_neurons_per_ens: 64,
            map_bounds: (-800.0, 800.0, -800.0, 800.0),
        }
    }

    /// ~1.35M LIF neurons — Apple Silicon Metal (~35 FPS) & multi-core CPU dev preset.
    pub fn dev() -> Self {
        Self {
            preset: ScalePreset::Dev,
            seed: 2026_0002,
            dt: 0.001,
            brain_ticks_per_frame: 28,
            img_w: 160,
            img_h: 100,
            conv_c1: 12,
            conv_c2: 24,
            conv_c3: 24,
            conv_pop1: 1,
            conv_pop2: 2,
            conv_pop3: 4,
            ssp_dim: 512,
            ssp_length_scale: 120.0,
            hipp_ssp_groups: 1,
            hipp_ssp_neurons_per_ens: 80,
            place_groups_per_scale: 300,
            place_neurons_per_ens: 80,
            pfc_groups: 1,
            pfc_neurons_per_ens: 64,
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

    /// ~35.1M LIF neurons — real-time interactive scale (~35 FPS) on AMD ROCm/HIP GPUs.
    pub fn realtime() -> Self {
        Self {
            preset: ScalePreset::Realtime,
            seed: 2026_0003,
            dt: 0.001,
            brain_ticks_per_frame: 28,
            img_w: 320,
            img_h: 200,
            conv_c1: 32,
            conv_c2: 64,
            conv_c3: 64,
            conv_pop1: 4,
            conv_pop2: 4,
            conv_pop3: 4,
            ssp_dim: 4096,
            ssp_length_scale: 120.0,
            hipp_ssp_groups: 4,
            hipp_ssp_neurons_per_ens: 96,
            place_groups_per_scale: 10_000,
            place_neurons_per_ens: 100,
            pfc_groups: 3,
            pfc_neurons_per_ens: 80,
            bg_util_groups_per_action: 1_000,
            bg_nuclei_groups_per_action: 300,
            bg_critic_groups_per_pair: 600,
            bg_actor_groups_per_dim: 250,
            bg_neurons_per_ens: 100,
            cereb_groups_per_ch: 2_000,
            motor_groups_per_ch: 1_400,
            motor_neurons_per_ens: 100,
            map_bounds: (-800.0, 800.0, -800.0, 800.0),
        }
    }

    /// ~1.071B LIF neurons (~1.4x cat brain, ~162x Spaun 2.0) in ~23.3 GB pure-f32 on AMD ROCm/HIP GPUs.
    pub fn flex() -> Self {
        Self {
            preset: ScalePreset::Flex,
            seed: 2026_1070,
            dt: 0.001,
            brain_ticks_per_frame: 29,
            img_w: 320,
            img_h: 200,
            conv_c1: 32,
            conv_c2: 64,
            conv_c3: 64,
            conv_pop1: 20, // 320*200*32*20 = 40.96M per stream
            conv_pop2: 8,  // 160*100*64*8  =  8.192M per stream
            conv_pop3: 4,  //  80*50*64*4   =  1.024M per stream (total VC = 100.352M)
            ssp_dim: 65_536,
            ssp_length_scale: 120.0,
            hipp_ssp_groups: 8, // 8 slabs * 65536 * 8 * 100 = 419.43M
            hipp_ssp_neurons_per_ens: 100,
            place_groups_per_scale: 250_000, // 4 scales * 250k * 100 = 100.0M (2D Voja+PES)
            place_neurons_per_ens: 100,
            pfc_groups: 8, // 6 slabs * 65536 * 8 * 80 = 251.66M
            pfc_neurons_per_ens: 80,
            bg_util_groups_per_action: 20_000,   // 10 * 20k * 100 = 20M (PES utility)
            bg_nuclei_groups_per_action: 10_000, // 6 nuclei * 10 * 10k * 100 = 60M (Gurney-Prescott-Redgrave)
            bg_critic_groups_per_pair: 12_500,   // 8 pairs * 12.5k * 100 = 10M (2D TD(lambda) Value Critic)
            bg_actor_groups_per_dim: 2_500,      // 40 dims * 2.5k * 100  = 10M (2D TD(lambda) Actor) -> total BG = 100M!
            bg_neurons_per_ens: 100,
            cereb_groups_per_ch: 120_000, // 5 * 120k * 100 = 60M (PES)
            motor_groups_per_ch: 80_000,  // 5 * 80k * 100  = 40M (total MC = 100M)
            motor_neurons_per_ens: 100,
            map_bounds: (-800.0, 800.0, -800.0, 800.0),
        }
    }

    pub fn visual_conv_specs(&self) -> Vec<ConvLayerSpec> {
        let lif = LifParams::default();
        let h1 = self.img_h;
        let w1 = self.img_w;
        let h2 = h1.div_ceil(2);
        let w2 = w1.div_ceil(2);

        vec![
            // Ventral stream (3-ch RGB: objects, enemies, medkits, keys, doors, exits)
            ConvLayerSpec {
                name: "vc_ventral_v1".into(),
                in_h: h1,
                in_w: w1,
                in_c: 3,
                out_c_base: self.conv_c1,
                pop_per_channel: self.conv_pop1,
                kernel_size: 3,
                stride: 1,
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
                tau_syn: 0.008,
                lif,
                seed: self.seed + 103,
            },
            // Dorsal stream (6-ch [RGB, dRGB]: walls, optic flow, motion, depth)
            ConvLayerSpec {
                name: "vc_dorsal_v1".into(),
                in_h: h1,
                in_w: w1,
                in_c: 6,
                out_c_base: self.conv_c1,
                pop_per_channel: self.conv_pop1,
                kernel_size: 3,
                stride: 1,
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
                tau_syn: 0.008,
                lif,
                seed: self.seed + 113,
            },
        ]
    }

    /// Optimal Nengo SPA 1-D sub-ensemble radius for unit-norm `D`-dimensional Semantic Pointers.
    /// Each element of a unit-norm D-dim vector has RMS `1/sqrt(D)`, so scaling radius as
    /// `~4.5 / sqrt(D)` keeps every LIF neuron in its peak-SNR dynamic range from D=64 up to D=65,536!
    pub fn ssp_element_radius(&self) -> f32 {
        (4.5 / (self.ssp_dim as f32).sqrt()).clamp(0.02, 1.0)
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
                groups_per_logical: self.hipp_ssp_groups,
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
                reg: 0.1,
                seed: self.seed + 200 + idx as u64,
            })
            .collect()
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
        let place = self.place_cell_spec();
        let pfc = self.pfc_specs();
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
        let p_n = place.n_neurons() as u64;
        let p_vram = place.estimated_vram_bytes();
        let p_ckpt = place.checkpoint_mutable_bytes();
        let (pfc_n, pfc_vram, pfc_ckpt) = sum_slabs(&pfc);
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
                name: format!("Hippocampus SSP (D={})", self.ssp_dim),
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
