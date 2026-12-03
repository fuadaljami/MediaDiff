//! Byte-budgeted LRU cache for decoded video frames (`Arc<DecodedFrame>`).

use std::collections::HashMap;
use std::sync::Arc;

use crate::decoder::types::DecodedFrame;

/// Default per-stream byte budget (384 MiB, squarely within the 256–512 MiB guideline).
pub const DEFAULT_CACHE_MAX_BYTES: usize = 384 * 1024 * 1024;

/// Minimum number of frames always retained regardless of byte budget.
pub const CACHE_MIN_FRAMES: usize = 2;

struct CacheEntry {
    frame: Arc<DecodedFrame>,
    bytes: usize,
    last_used_tick: u64,
}

/// Byte-budgeted LRU cache keyed by display `frame_index`.
pub struct FrameCache {
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
    entries: HashMap<usize, CacheEntry>,
}

impl FrameCache {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    pub fn with_default_budget() -> Self {
        Self::new(DEFAULT_CACHE_MAX_BYTES)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn contains(&self, frame_index: usize) -> bool {
        self.entries.contains_key(&frame_index)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
    }

    /// Retrieves a cached frame and marks it most-recently-used.
    pub fn get(&mut self, frame_index: usize) -> Option<Arc<DecodedFrame>> {
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let entry = self.entries.get_mut(&frame_index)?;
        entry.last_used_tick = tick;
        Some(Arc::clone(&entry.frame))
    }

    /// Inserts a frame and evicts least-recently-used entries until within `max_bytes`,
    /// strictly keeping at least [`CACHE_MIN_FRAMES`] (2) frames in cache.
    pub fn insert(&mut self, frame: Arc<DecodedFrame>) {
        let key = frame.frame_index;
        let bytes = frame.byte_size();
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;

        if let Some(old) = self.entries.insert(
            key,
            CacheEntry {
                frame,
                bytes,
                last_used_tick: tick,
            },
        ) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);

        self.evict_if_needed(key);
    }

    fn evict_if_needed(&mut self, protected_key: usize) {
        while self.total_bytes > self.max_bytes && self.entries.len() > CACHE_MIN_FRAMES {
            let victim = self
                .entries
                .iter()
                .filter(|(k, _)| **k != protected_key)
                .min_by_key(|(_, e)| e.last_used_tick)
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::types::{
        ColorSource, FrameColorInfo, FramePlanes, PictureType, PlanarYuvFormat,
    };
    use rsmpeg::ffi;

    fn dummy_frame(idx: usize, payload_bytes: usize) -> Arc<DecodedFrame> {
        Arc::new(DecodedFrame {
            frame_index: idx,
            raw_pts: idx as i64,
            pts_ns: (idx as i64) * 40_000_000,
            duration_ns: Some(40_000_000),
            width: 16,
            height: 16,
            sample_aspect_ratio: (1, 1),
            planes: FramePlanes::PlanarYuv {
                format: PlanarYuvFormat::Yuv420p8,
                y: vec![0u8; payload_bytes],
                u: Vec::new(),
                v: Vec::new(),
            },
            pict_type: PictureType::I,
            packet_size: Some(128),
            color_info: FrameColorInfo {
                color_space: ffi::AVCOL_SPC_BT709,
                color_space_source: ColorSource::Tagged,
                color_range: ffi::AVCOL_RANGE_MPEG,
                color_range_source: ColorSource::Tagged,
                color_primaries: ffi::AVCOL_PRI_BT709,
                color_transfer: ffi::AVCOL_TRC_BT709,
                chroma_location: ffi::AVCHROMA_LOC_LEFT,
            },
            display_matrix: None,
            generation_id: idx as u64 + 1,
        })
    }

    #[test]
    fn enforces_byte_budget_and_lru_order() {
        let f0 = dummy_frame(0, 1000);
        let one_size = f0.byte_size();
        // Budget fits 3 frames cleanly, not 4
        let mut cache = FrameCache::new(one_size * 3 + 10);

        cache.insert(f0);
        cache.insert(dummy_frame(1, 1000));
        cache.insert(dummy_frame(2, 1000));
        assert_eq!(cache.len(), 3);

        // Touch frame 0 so frame 1 becomes LRU
        assert!(cache.get(0).is_some());

        // Inserting frame 3 must evict frame 1 (LRU), keeping 0, 2, 3
        cache.insert(dummy_frame(3, 1000));
        assert_eq!(cache.len(), 3);
        assert!(cache.contains(0));
        assert!(!cache.contains(1));
        assert!(cache.contains(2));
        assert!(cache.contains(3));
        assert!(cache.total_bytes() <= cache.max_bytes());
    }

    #[test]
    fn preserves_minimum_two_frames_even_when_exceeding_budget() {
        // Tiny budget smaller than a single frame
        let mut cache = FrameCache::new(64);
        cache.insert(dummy_frame(0, 4096));
        cache.insert(dummy_frame(1, 4096));
        cache.insert(dummy_frame(2, 4096));

        // Must keep at least 2 frames (frames 1 and 2, having evicted 0)
        assert_eq!(cache.len(), CACHE_MIN_FRAMES);
        assert!(!cache.contains(0));
        assert!(cache.contains(1));
        assert!(cache.contains(2));
    }
}
