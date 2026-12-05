//! Fast `memmap2` binary checkpointing of mutable brain state ONLY (<5s on PCIe Gen4 NVMe at 1.07B).
//!
//! Static NEF encoders/decoders regenerate deterministically from `ScaleConfig::seed` so we
//! never waste NVMe bandwidth dumping read-only weights.

use crate::config::ScaleConfig;
use memmap2::{Mmap, MmapMut};
use nef_core::{ConvMutableState, NefError, Result, SlabMutableState};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::path::Path;

pub const CHECKPOINT_MAGIC: &[u8; 8] = b"DSCKPT03";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CheckpointHeader {
    pub config: ScaleConfig,
    pub total_frames: u64,
    pub total_ticks: u64,
    pub total_spikes: u64,
    pub agent_x: f32,
    pub agent_y: f32,
    pub agent_angle_rad: f32,
    pub sections: Vec<SectionMeta>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SectionMeta {
    pub name: String,
    pub byte_offset: u64,
    pub num_f32: u64,
}

pub struct BrainMutableSnapshot {
    pub header_base: CheckpointBaseMeta,
    pub conv_states: Vec<ConvMutableState>,
    pub hipp_ssp_states: Vec<SlabMutableState>,
    pub hipp_hd_state: SlabMutableState,
    pub place_state: SlabMutableState,
    pub pfc_states: Vec<SlabMutableState>,
    pub lmu_state: SlabMutableState,
    pub bg_states: Vec<SlabMutableState>,
    pub cereb_state: SlabMutableState,
    pub motor_state: SlabMutableState,
    /// Decoded recurrent memory / synapse vectors (Hippocampal SSP maps + PFC working memory)
    pub synapse_memories: std::collections::HashMap<String, Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct CheckpointBaseMeta {
    pub config: ScaleConfig,
    pub total_frames: u64,
    pub total_ticks: u64,
    pub total_spikes: u64,
    pub agent_x: f32,
    pub agent_y: f32,
    pub agent_angle_rad: f32,
}

struct PendingSlice<'a> {
    name: String,
    data: &'a [f32],
}

fn collect_slab_slices<'a>(prefix: &str, st: &'a SlabMutableState, out: &mut Vec<PendingSlice<'a>>) {
    out.push(PendingSlice {
        name: format!("{prefix}.voltage"),
        data: &st.voltage,
    });
    out.push(PendingSlice {
        name: format!("{prefix}.refractory_time"),
        data: &st.refractory_time,
    });
    if let Some(ref pf) = st.pre_filtered {
        out.push(PendingSlice {
            name: format!("{prefix}.pre_filtered"),
            data: pf,
        });
    }
    if let Some(ref dec) = st.plastic_decoders {
        out.push(PendingSlice {
            name: format!("{prefix}.plastic_decoders"),
            data: dec,
        });
    }
    if let Some(ref enc) = st.plastic_encoders {
        out.push(PendingSlice {
            name: format!("{prefix}.plastic_encoders"),
            data: enc,
        });
    }
}

/// Write a binary checkpoint atomically via `memmap2` (writes `.tmp` then renames).
pub fn save_snapshot_mmap(path: &Path, snap: &BrainMutableSnapshot) -> Result<u64> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut slices: Vec<PendingSlice<'_>> = Vec::new();
    for (i, c) in snap.conv_states.iter().enumerate() {
        slices.push(PendingSlice {
            name: format!("vc.{i}.voltage"),
            data: &c.voltage,
        });
        slices.push(PendingSlice {
            name: format!("vc.{i}.refractory_time"),
            data: &c.refractory_time,
        });
        slices.push(PendingSlice {
            name: format!("vc.{i}.lowpass_out"),
            data: &c.lowpass_out,
        });
    }
    for (i, s) in snap.hipp_ssp_states.iter().enumerate() {
        collect_slab_slices(&format!("hipp.ssp.{i}"), s, &mut slices);
    }
    collect_slab_slices("hipp.hd", &snap.hipp_hd_state, &mut slices);
    collect_slab_slices("hipp.place", &snap.place_state, &mut slices);
    for (i, s) in snap.pfc_states.iter().enumerate() {
        collect_slab_slices(&format!("pfc.{i}"), s, &mut slices);
    }
    collect_slab_slices("pfc.lmu", &snap.lmu_state, &mut slices);
    for (i, s) in snap.bg_states.iter().enumerate() {
        collect_slab_slices(&format!("bg.{i}"), s, &mut slices);
    }
    collect_slab_slices("motor.cereb", &snap.cereb_state, &mut slices);
    collect_slab_slices("motor.cortex", &snap.motor_state, &mut slices);
    let mut mem_keys: Vec<&String> = snap.synapse_memories.keys().collect();
    mem_keys.sort();
    for k in mem_keys {
        slices.push(PendingSlice {
            name: k.clone(),
            data: &snap.synapse_memories[k],
        });
    }

    let mut sections = Vec::with_capacity(slices.len());
    let mut payload_offset = 0u64;
    for sl in &slices {
        sections.push(SectionMeta {
            name: sl.name.clone(),
            byte_offset: payload_offset,
            num_f32: sl.data.len() as u64,
        });
        payload_offset += (sl.data.len() as u64) * 4;
    }

    let header = CheckpointHeader {
        config: snap.header_base.config.clone(),
        total_frames: snap.header_base.total_frames,
        total_ticks: snap.header_base.total_ticks,
        total_spikes: snap.header_base.total_spikes,
        agent_x: snap.header_base.agent_x,
        agent_y: snap.header_base.agent_y,
        agent_angle_rad: snap.header_base.agent_angle_rad,
        sections,
    };
    let header_json = serde_json::to_vec(&header)
        .map_err(|e| NefError::Serialization(format!("checkpoint header encode: {e}")))?;

    // 8-byte magic + 8-byte header_len + header_json + 8-byte alignment padding + payload
    let prefix_len = 16 + header_json.len();
    let aligned_data_start = (prefix_len + 7) & !7;
    let total_file_bytes = aligned_data_start as u64 + payload_offset;

    let tmp_path = path.with_extension("dscheckpoint.tmp");
    {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&tmp_path)?;
        file.set_len(total_file_bytes)?;

        let mut mmap = unsafe { MmapMut::map_mut(&file)? };
        mmap[0..8].copy_from_slice(CHECKPOINT_MAGIC);
        mmap[8..16].copy_from_slice(&(header_json.len() as u64).to_le_bytes());
        mmap[16..16 + header_json.len()].copy_from_slice(&header_json);

        for (sl, meta) in slices.iter().zip(header.sections.iter()) {
            let start = aligned_data_start + meta.byte_offset as usize;
            let nbytes = sl.data.len() * 4;
            if cfg!(target_endian = "little") {
                let src_bytes = unsafe {
                    std::slice::from_raw_parts(sl.data.as_ptr() as *const u8, nbytes)
                };
                mmap[start..start + nbytes].copy_from_slice(src_bytes);
            } else {
                for (idx, &v) in sl.data.iter().enumerate() {
                    let off = start + idx * 4;
                    mmap[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        mmap.flush()?;
    }

    // Replace existing checkpoint atomically (Windows requires removing dest if present)
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(total_file_bytes)
}

/// Load a binary checkpoint via `memmap2` and reconstruct `BrainMutableSnapshot`.
pub fn load_snapshot_mmap(path: &Path) -> Result<BrainMutableSnapshot> {
    let file = OpenOptions::new().read(true).open(path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() < 16 || &mmap[0..8] != CHECKPOINT_MAGIC {
        return Err(NefError::Serialization(format!(
            "invalid checkpoint magic in {}",
            path.display()
        )));
    }
    let header_len = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
    if 16 + header_len > mmap.len() {
        return Err(NefError::Serialization("truncated checkpoint header".into()));
    }
    let header: CheckpointHeader = serde_json::from_slice(&mmap[16..16 + header_len])
        .map_err(|e| NefError::Serialization(format!("checkpoint header decode: {e}")))?;

    let aligned_data_start = (16 + header_len + 7) & !7;
    let mut map = std::collections::HashMap::with_capacity(header.sections.len());
    for meta in &header.sections {
        let start = aligned_data_start + meta.byte_offset as usize;
        let count = meta.num_f32 as usize;
        let nbytes = count * 4;
        if start + nbytes > mmap.len() {
            return Err(NefError::Serialization(format!(
                "truncated checkpoint section {}",
                meta.name
            )));
        }
        let mut vec = vec![0.0_f32; count];
        if cfg!(target_endian = "little") {
            let dst_bytes =
                unsafe { std::slice::from_raw_parts_mut(vec.as_mut_ptr() as *mut u8, nbytes) };
            dst_bytes.copy_from_slice(&mmap[start..start + nbytes]);
        } else {
            for (i, &chunk) in mmap[start..start + nbytes].as_chunks::<4>().0.iter().enumerate() {
                vec[i] = f32::from_le_bytes(chunk);
            }
        }
        map.insert(meta.name.clone(), vec);
    }

    fn take_req(
        map: &mut std::collections::HashMap<String, Vec<f32>>,
        name: &str,
    ) -> Result<Vec<f32>> {
        map.remove(name)
            .ok_or_else(|| NefError::Serialization(format!("missing checkpoint section '{name}'")))
    }

    fn take_slab(
        map: &mut std::collections::HashMap<String, Vec<f32>>,
        prefix: &str,
    ) -> Result<SlabMutableState> {
        Ok(SlabMutableState {
            voltage: take_req(map, &format!("{prefix}.voltage"))?,
            refractory_time: take_req(map, &format!("{prefix}.refractory_time"))?,
            pre_filtered: map.remove(&format!("{prefix}.pre_filtered")),
            plastic_decoders: map.remove(&format!("{prefix}.plastic_decoders")),
            plastic_encoders: map.remove(&format!("{prefix}.plastic_encoders")),
        })
    }

    let n_conv = header.config.visual_conv_specs().len();
    let mut conv_states = Vec::with_capacity(n_conv);
    for i in 0..n_conv {
        conv_states.push(ConvMutableState {
            voltage: take_req(&mut map, &format!("vc.{i}.voltage"))?,
            refractory_time: take_req(&mut map, &format!("vc.{i}.refractory_time"))?,
            lowpass_out: take_req(&mut map, &format!("vc.{i}.lowpass_out"))?,
        });
    }

    let n_hipp = header.config.hippocampus_ssp_specs().len();
    let mut hipp_ssp_states = Vec::with_capacity(n_hipp);
    for i in 0..n_hipp {
        hipp_ssp_states.push(take_slab(&mut map, &format!("hipp.ssp.{i}"))?);
    }
    let hipp_hd_state = take_slab(&mut map, "hipp.hd")?;
    let place_state = take_slab(&mut map, "hipp.place")?;

    let n_pfc = header.config.pfc_specs().len();
    let mut pfc_states = Vec::with_capacity(n_pfc);
    for i in 0..n_pfc {
        pfc_states.push(take_slab(&mut map, &format!("pfc.{i}"))?);
    }
    let lmu_state = take_slab(&mut map, "pfc.lmu")?;

    let n_bg = header.config.basal_ganglia_specs().len();
    let mut bg_states = Vec::with_capacity(n_bg);
    for i in 0..n_bg {
        bg_states.push(take_slab(&mut map, &format!("bg.{i}"))?);
    }

    let cereb_state = take_slab(&mut map, "motor.cereb")?;
    let motor_state = take_slab(&mut map, "motor.cortex")?;

    // Any remaining sections are decoded synapse/working-memory vectors
    let synapse_memories = map;

    Ok(BrainMutableSnapshot {
        header_base: CheckpointBaseMeta {
            config: header.config,
            total_frames: header.total_frames,
            total_ticks: header.total_ticks,
            total_spikes: header.total_spikes,
            agent_x: header.agent_x,
            agent_y: header.agent_y,
            agent_angle_rad: header.agent_angle_rad,
        },
        conv_states,
        hipp_ssp_states,
        hipp_hd_state,
        place_state,
        pfc_states,
        lmu_state,
        bg_states,
        cereb_state,
        motor_state,
        synapse_memories,
    })
}
