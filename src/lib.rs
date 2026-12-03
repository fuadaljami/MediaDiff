//! MediaDiff core library.
//!
//! Exposes the headless media metadata diff engine, frame-accurate software
//! video decoder, background packet indexer, byte-budgeted frame cache, and
//! dual-stream sync coordinator.

pub mod app;
pub mod decoder;
pub mod renderer;
