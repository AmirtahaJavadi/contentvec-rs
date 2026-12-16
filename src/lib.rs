//! ContentVec inference in Rust on top of [Burn](https://burn.dev).
//!
//! This crate is a faithful, inference-only port of the ContentVec model
//! implemented in `contentvec/models/hubert/contentvec.py` (which itself builds
//! on `contentvec/models/wav2vec/wav2vec2_1.py`). Only the feature extraction
//! path (`ContentvecModel.extract_features`) is ported: masking, the contrastive
//! criterion and every pre-training only head are intentionally left out.
//!
//! ```text
//! waveform [B, T]
//!   -> ConvFeatureExtractionModel   -> [B, 512, T/320]
//!   -> LayerNorm(512)               -> [B, T/320, 512]
//!   -> post_extract_proj            -> [B, T/320, 768]
//!   -> TransformerEncoder_1         -> [B, T/320, 768]   (12 post-norm layers
//!                                                          + N speaker
//!                                                          conditioned layers)
//! ```

pub mod audio;
pub mod config;
pub mod error;
pub mod linear;
pub mod model;
pub mod norm;
pub mod npy;
pub mod weights;

pub use config::ContentVecConfig;
pub use error::{Error, Result};
pub use model::ContentVec;
