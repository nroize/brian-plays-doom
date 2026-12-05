//! Core Neural Engineering Framework (NEF) & Spatial Semantic Pointer (SSP)
//! primitives, slab specifications, exact Nengo math, and backend trait.

pub mod backend;
pub mod lif;
pub mod rng;
pub mod slab;
pub mod ssp;
pub mod synapse;

pub use backend::{ComputeBackend, DeviceMemInfo, NefError, Result};
pub use lif::LifParams;
pub use rng::DeterministicRng;
pub use slab::{
    ConvLayerSpec, ConvMutableState, DecoderTarget, EncoderInit, PlasticMode, SlabMutableState,
    SlabSpec,
};
pub use ssp::{SspSpace, SspSpectrum, Vocabulary};
pub use synapse::LowpassCoeffs;
