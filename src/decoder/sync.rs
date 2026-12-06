//! Dual-stream lockstep coordinator owning two plain `std::thread` [`DecoderWorker`]s
//! (Stream A and Stream B) with Frame-Index Lockstep (default), PTS Sync, and `±N`
//! frame offset support.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;

use crate::decoder::cache::DEFAULT_CACHE_MAX_BYTES;
use crate::decoder::worker::{DecoderWorker, EpochResult, SeekTarget};

/// Process-wide monotonic sync epoch counter (starting at 1, never resets) so swaps,
/// reloads, and slot replacements cannot collide with in-flight worker replies.
static NEXT_SYNC_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Allocates the next globally unique, strictly increasing non-zero sync epoch.
pub fn next_sync_epoch() -> u64 {
    NEXT_SYNC_EPOCH.fetch_add(1, Ordering::Relaxed)
}

/// Synchronization strategy pairing Stream A and Stream B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncMode {
    /// Pair Stream A frame `i` with Stream B frame `i + frame_offset` (default).
    #[default]
    FrameIndex,
    /// Pair Stream A and Stream B by normalized presentation timestamp (`pts_ns`),
    /// matching Stream B's nearest frame (earlier frame wins ties) and applying `frame_offset`.
    Pts,
}

/// Coordinates paired epoch-tracked commands across Stream A and Stream B.
pub struct SyncCoordinator {
    stream_a: DecoderWorker,
    stream_b: DecoderWorker,
    mode: SyncMode,
    frame_offset: i64,
    master_frame: Option<i64>,
    master_pts_ns: Option<i64>,
}

impl SyncCoordinator {
    /// Opens Stream A and Stream B with the default per-stream cache budget.
    pub fn open(path_a: impl AsRef<Path>, path_b: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_cache_budget(path_a, path_b, DEFAULT_CACHE_MAX_BYTES)
    }

    /// Opens Stream A and Stream B with a shared UI repaint wakeup callback.
    pub fn open_with_wakeup(
        path_a: impl AsRef<Path>,
        path_b: impl AsRef<Path>,
        on_event: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Self> {
        let stream_a = DecoderWorker::spawn_with_wakeup(path_a, on_event.clone())?;
        let stream_b = DecoderWorker::spawn_with_wakeup(path_b, on_event)?;
        Ok(Self::from_workers(stream_a, stream_b))
    }

    /// Opens Stream A and Stream B with an explicit per-stream cache byte budget.
    pub fn open_with_cache_budget(
        path_a: impl AsRef<Path>,
        path_b: impl AsRef<Path>,
        cache_max_bytes: usize,
    ) -> Result<Self> {
        let stream_a = DecoderWorker::spawn_with_cache_budget(path_a, cache_max_bytes)?;
        let stream_b = DecoderWorker::spawn_with_cache_budget(path_b, cache_max_bytes)?;
        Ok(Self::from_workers(stream_a, stream_b))
    }

    /// Wraps two already-spawned [`DecoderWorker`] handles in a [`SyncCoordinator`].
    pub fn from_workers(stream_a: DecoderWorker, stream_b: DecoderWorker) -> Self {
        Self {
            stream_a,
            stream_b,
            mode: SyncMode::FrameIndex,
            frame_offset: 0,
            master_frame: Some(0),
            master_pts_ns: Some(0),
        }
    }

    /// Unwraps the two owned [`DecoderWorker`] handles (e.g., when clearing one slot in the GUI).
    pub fn into_workers(self) -> (DecoderWorker, DecoderWorker) {
        (self.stream_a, self.stream_b)
    }

    pub fn stream_a(&self) -> &DecoderWorker {
        &self.stream_a
    }

    pub fn stream_b(&self) -> &DecoderWorker {
        &self.stream_b
    }

    pub fn sync_mode(&self) -> SyncMode {
        self.mode
    }

    pub fn set_sync_mode(&mut self, mode: SyncMode) {
        self.mode = mode;
    }

    pub fn frame_offset(&self) -> i64 {
        self.frame_offset
    }

    pub fn set_frame_offset(&mut self, offset: i64) {
        self.frame_offset = offset;
    }

    pub fn adjust_frame_offset(&mut self, delta: i64) {
        self.frame_offset = self.frame_offset.saturating_add(delta);
    }

    pub fn master_frame(&self) -> Option<i64> {
        self.master_frame
    }

    pub fn set_master_frame(&mut self, master_frame: Option<i64>) {
        self.master_frame = master_frame;
    }

    pub fn master_pts_ns(&self) -> Option<i64> {
        self.master_pts_ns
    }

    /// Swaps Stream A ↔ Stream B while preserving the exact same frame pair on screen
    /// (`new_master = old_b`, `new_offset = -old_offset`) so two consecutive swaps restore
    /// the original state identically.
    ///
    /// Returns the new `master_frame`.
    pub fn swap_streams(&mut self, current_b_logical_frame: Option<i64>) -> i64 {
        let old_master = self.master_frame.unwrap_or(0);
        let new_master = match self.mode {
            SyncMode::FrameIndex => old_master.saturating_add(self.frame_offset),
            SyncMode::Pts => current_b_logical_frame
                .unwrap_or_else(|| old_master.saturating_add(self.frame_offset)),
        };
        std::mem::swap(&mut self.stream_a, &mut self.stream_b);
        self.frame_offset = self.frame_offset.saturating_neg();
        self.master_frame = Some(new_master);
        new_master
    }

    fn alloc_epoch(&mut self) -> u64 {
        next_sync_epoch()
    }

    /// Seeks Stream A to `master_frame` and pairs Stream B according to the current
    /// [`SyncMode`] and `frame_offset` (blocking on Stream A's indexer in `SyncMode::Pts`).
    /// Returns the assigned `sync_epoch`.
    pub fn seek_frame(&mut self, master_frame: i64) -> u64 {
        let epoch = self.alloc_epoch();
        self.master_frame = Some(master_frame);

        match self.mode {
            SyncMode::FrameIndex => {
                self.stream_a
                    .submit_seek(SeekTarget::FrameIndex(master_frame), epoch);
                self.stream_b.submit_seek(
                    SeekTarget::FrameIndex(master_frame.saturating_add(self.frame_offset)),
                    epoch,
                );
            }
            SyncMode::Pts => {
                self.stream_a
                    .submit_seek(SeekTarget::FrameIndex(master_frame), epoch);
                // Resolve Stream A's normalized PTS from its indexer when available.
                let pts_ns = if master_frame < 0 {
                    -1
                } else {
                    self.stream_a
                        .wait_until_indexed()
                        .ok()
                        .and_then(|entries| entries.get(master_frame as usize).map(|e| e.pts_ns))
                        .unwrap_or(i64::MAX / 2)
                };
                self.master_pts_ns = Some(pts_ns);
                self.stream_b.submit_seek(
                    SeekTarget::NearestPtsNs {
                        pts_ns,
                        frame_offset: self.frame_offset,
                    },
                    epoch,
                );
            }
        }

        epoch
    }

    /// Non-blocking GUI seek: NEVER blocks the UI thread on the background indexer.
    ///
    /// Returns `(sync_epoch, needs_pts_follow)`:
    /// - When `needs_pts_follow == false`, both Stream A and Stream B have already been queued
    ///   for `sync_epoch`.
    /// - When `needs_pts_follow == true` (in `SyncMode::Pts` while Stream A is still indexing),
    ///   only Stream A has been queued; once Stream A replies for `sync_epoch`, call
    ///   [`Self::follow_b_with_pts`] to dispatch Stream B under the same `sync_epoch`.
    pub fn seek_frame_nonblocking(&mut self, master_frame: i64) -> (u64, bool) {
        let epoch = self.alloc_epoch();
        self.master_frame = Some(master_frame);

        match self.mode {
            SyncMode::FrameIndex => {
                self.stream_a
                    .submit_seek(SeekTarget::FrameIndex(master_frame), epoch);
                self.stream_b.submit_seek(
                    SeekTarget::FrameIndex(master_frame.saturating_add(self.frame_offset)),
                    epoch,
                );
                (epoch, false)
            }
            SyncMode::Pts => {
                self.stream_a
                    .submit_seek(SeekTarget::FrameIndex(master_frame), epoch);
                if master_frame < 0 {
                    self.master_pts_ns = Some(-1);
                    self.stream_b.submit_seek(
                        SeekTarget::NearestPtsNs {
                            pts_ns: -1,
                            frame_offset: self.frame_offset,
                        },
                        epoch,
                    );
                    return (epoch, false);
                }
                if let Some(entry) = self.stream_a.try_frame_entry(master_frame as usize) {
                    self.master_pts_ns = Some(entry.pts_ns);
                    self.stream_b.submit_seek(
                        SeekTarget::NearestPtsNs {
                            pts_ns: entry.pts_ns,
                            frame_offset: self.frame_offset,
                        },
                        epoch,
                    );
                    return (epoch, false);
                }
                let (_, complete) = self.stream_a.indexer_progress();
                if complete {
                    let end_pts = self
                        .stream_a
                        .end_pts_ns_if_complete()
                        .unwrap_or(i64::MAX / 2);
                    self.master_pts_ns = Some(end_pts);
                    self.stream_b.submit_seek(
                        SeekTarget::NearestPtsNs {
                            pts_ns: end_pts,
                            frame_offset: self.frame_offset,
                        },
                        epoch,
                    );
                    return (epoch, false);
                }
                (epoch, true)
            }
        }
    }

    /// Dispatches Stream B for a deferred non-blocking PTS Sync `epoch` once Stream A's
    /// authoritative `pts_ns` has arrived.
    pub fn follow_b_with_pts(&mut self, epoch: u64, pts_ns: i64) {
        self.master_pts_ns = Some(pts_ns);
        self.stream_b.submit_seek(
            SeekTarget::NearestPtsNs {
                pts_ns,
                frame_offset: self.frame_offset,
            },
            epoch,
        );
    }

    /// Non-blocking sequential 1-frame forward step for GUI playback and step-forward.
    ///
    /// Uses `Advance` on both streams in Frame-Index Lockstep when neither stream is out of bounds,
    /// and pairs Stream B via non-blocking nearest-PTS matching in `SyncMode::Pts`.
    pub fn step_forward_nonblocking(&mut self, a_oob: bool, b_oob: bool) -> (u64, bool) {
        let cur = self.master_frame.unwrap_or(0);
        let next = cur.saturating_add(1);

        match self.mode {
            SyncMode::FrameIndex => {
                if !a_oob && !b_oob && cur >= 0 && cur.saturating_add(self.frame_offset) >= 0 {
                    let epoch = self.alloc_epoch();
                    self.master_frame = Some(next);
                    self.stream_a.submit_advance(epoch);
                    self.stream_b.submit_advance(epoch);
                    (epoch, false)
                } else {
                    self.seek_frame_nonblocking(next)
                }
            }
            SyncMode::Pts => {
                if !a_oob && cur >= 0 {
                    let epoch = self.alloc_epoch();
                    self.master_frame = Some(next);
                    self.stream_a.submit_advance(epoch);
                    if let Some(entry) = self.stream_a.try_frame_entry(next as usize) {
                        self.master_pts_ns = Some(entry.pts_ns);
                        self.stream_b.submit_seek(
                            SeekTarget::NearestPtsNs {
                                pts_ns: entry.pts_ns,
                                frame_offset: self.frame_offset,
                            },
                            epoch,
                        );
                        (epoch, false)
                    } else {
                        (epoch, true)
                    }
                } else {
                    self.seek_frame_nonblocking(next)
                }
            }
        }
    }

    /// Seeks both streams by normalized nanoseconds (`pts_ns`), applying `frame_offset`
    /// to Stream B (floor match preserving Milestone 1 `seek_pts_ns` semantics).
    /// Returns the assigned `sync_epoch`.
    pub fn seek_pts_ns(&mut self, pts_ns: i64) -> u64 {
        let epoch = self.alloc_epoch();
        self.master_pts_ns = Some(pts_ns);
        self.stream_a.submit_seek(
            SeekTarget::PtsNs {
                pts_ns,
                frame_offset: 0,
            },
            epoch,
        );
        self.stream_b.submit_seek(
            SeekTarget::PtsNs {
                pts_ns,
                frame_offset: self.frame_offset,
            },
            epoch,
        );
        epoch
    }

    /// Advances sequentially by 1 frame using `Advance` commands in Frame-Index Lockstep
    /// when both streams are in valid sequential positions, or falls back to a coalesced
    /// `Seek` when in PTS mode or when an offset crosses bounds.
    pub fn step_forward(&mut self) -> u64 {
        if self.mode == SyncMode::FrameIndex
            && let Some(cur) = self.master_frame
            && cur >= 0
            && cur.saturating_add(self.frame_offset) >= 0
        {
            let epoch = self.alloc_epoch();
            self.master_frame = Some(cur.saturating_add(1));
            self.stream_a.submit_advance(epoch);
            self.stream_b.submit_advance(epoch);
            return epoch;
        }
        let next = self.master_frame.unwrap_or(0).saturating_add(1);
        self.seek_frame(next)
    }

    /// Blocks until both Stream A and Stream B emit their replies for `epoch`.
    pub fn recv_pair_for_epoch(&mut self, epoch: u64) -> Result<(EpochResult, EpochResult)> {
        let res_a = self.stream_a.recv_epoch(epoch)?;
        let res_b = self.stream_b.recv_epoch(epoch)?;
        if let EpochResult::Frame(ref f) = res_a {
            self.master_frame = Some(f.frame_index as i64);
            self.master_pts_ns = Some(f.pts_ns);
        }
        Ok((res_a, res_b))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::decoder::index::{FrameIndexEntry, IndexState};
    use rsmpeg::ffi;

    fn corpus(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("test_corpus")
            .join(name)
    }

    #[test]
    fn nearest_frame_at_pts_ns_tie_breaks_deterministically_to_earlier_frame() {
        let entries: Vec<FrameIndexEntry> = (0..5)
            .map(|i| FrameIndexEntry {
                frame_index: i,
                pts: (i as i64) * 40,
                pts_ns: (i as i64) * 40_000_000, // 0, 40ms, 80ms, 120ms, 160ms
                dts: (i as i64) * 40,
                seek_keyframe_ts: 0,
                seek_keyframe_pos: 0,
                is_keyframe: i == 0,
                packet_size: 100,
                has_synthetic_pts: false,
            })
            .collect();
        let state = IndexState {
            time_base: ffi::AVRational { num: 1, den: 1000 },
            entries,
            safe_prefix_len: 5,
            first_display_pts: Some(0),
            is_complete: true,
            error: None,
        };

        assert_eq!(state.nearest_frame_at_pts_ns(0), Some(0));
        assert_eq!(state.nearest_frame_at_pts_ns(19_999_999), Some(0));
        // Exact midpoint between 0ms (frame 0) and 40ms (frame 1): earlier frame (0) wins!
        assert_eq!(state.nearest_frame_at_pts_ns(20_000_000), Some(0));
        // 1 ns past midpoint -> nearer to frame 1 (40ms)
        assert_eq!(state.nearest_frame_at_pts_ns(20_000_001), Some(1));
        // Exact midpoint between 80ms (frame 2) and 120ms (frame 3) -> frame 2
        assert_eq!(state.nearest_frame_at_pts_ns(100_000_000), Some(2));
        // Closer to 120ms (frame 3)
        assert_eq!(state.nearest_frame_at_pts_ns(105_000_000), Some(3));
        // Past last frame -> last frame
        assert_eq!(state.nearest_frame_at_pts_ns(999_000_000), Some(4));
    }

    #[test]
    fn swap_streams_preserves_frame_pair_and_double_swap_restores_original_state() {
        let path_a = corpus("fps_24.mp4");
        let path_b = corpus("fps_25.mp4");
        let mut coord = SyncCoordinator::open(&path_a, &path_b).unwrap();

        // Start at master=10, offset=+3 -> A=10 (fps_24), B=13 (fps_25)
        coord.set_frame_offset(3);
        let ep1 = coord.seek_frame(10);
        let (ra1, rb1) = coord.recv_pair_for_epoch(ep1).unwrap();
        let (EpochResult::Frame(fa1), EpochResult::Frame(fb1)) = (ra1, rb1) else {
            panic!("expected frames before swap");
        };
        assert_eq!((fa1.frame_index, fb1.frame_index), (10, 13));
        let md5_a_orig = fa1.planes.md5_hex();
        let md5_b_orig = fb1.planes.md5_hex();

        // First swap: new_master = old_b = 13, new_offset = -3 -> new A = 13 (fps_25), new B = 10 (fps_24)
        let m_after_1 = coord.swap_streams(Some(fb1.frame_index as i64));
        assert_eq!(m_after_1, 13);
        assert_eq!(coord.frame_offset(), -3);
        assert_eq!(coord.stream_a().stream_info().path, path_b);
        assert_eq!(coord.stream_b().stream_info().path, path_a);

        let ep2 = coord.seek_frame(m_after_1);
        let (ra2, rb2) = coord.recv_pair_for_epoch(ep2).unwrap();
        let (EpochResult::Frame(fa2), EpochResult::Frame(fb2)) = (ra2, rb2) else {
            panic!("expected frames after first swap");
        };
        assert_eq!((fa2.frame_index, fb2.frame_index), (13, 10));
        assert_eq!(fa2.planes.md5_hex(), md5_b_orig);
        assert_eq!(fb2.planes.md5_hex(), md5_a_orig);

        // Second swap: must restore EXACT original state (master=10, offset=+3, A=fps_24, B=fps_25)
        let m_after_2 = coord.swap_streams(Some(fb2.frame_index as i64));
        assert_eq!(m_after_2, 10);
        assert_eq!(coord.frame_offset(), 3);
        assert_eq!(coord.stream_a().stream_info().path, path_a);
        assert_eq!(coord.stream_b().stream_info().path, path_b);

        let ep3 = coord.seek_frame(m_after_2);
        let (ra3, rb3) = coord.recv_pair_for_epoch(ep3).unwrap();
        let (EpochResult::Frame(fa3), EpochResult::Frame(fb3)) = (ra3, rb3) else {
            panic!("expected frames after second swap");
        };
        assert_eq!((fa3.frame_index, fb3.frame_index), (10, 13));
        assert_eq!(fa3.planes.md5_hex(), md5_a_orig);
        assert_eq!(fb3.planes.md5_hex(), md5_b_orig);

        // Also test double-swap roundtrip when offset pushes B out of bounds (master=46, offset=+5 -> B=51 OOB)
        coord.set_frame_offset(5);
        coord.set_master_frame(Some(46));
        let m_oob_1 = coord.swap_streams(None);
        assert_eq!((m_oob_1, coord.frame_offset()), (51, -5));
        let m_oob_2 = coord.swap_streams(None);
        assert_eq!((m_oob_2, coord.frame_offset()), (46, 5));
    }

    #[test]
    fn pts_sync_nearest_frame_matching_and_offset_on_24_vs_25_fps() {
        let path_24 = corpus("fps_24.mp4");
        let path_25 = corpus("fps_25.mp4");
        let mut coord = SyncCoordinator::open(&path_24, &path_25).unwrap();
        coord.set_sync_mode(SyncMode::Pts);

        // Wait once so non-blocking seek hits finalized index immediately
        let _ = coord.stream_a().wait_until_indexed().unwrap();
        let _ = coord.stream_b().wait_until_indexed().unwrap();

        // 1. Frame 12 @ 24fps -> pts = 500ms.
        //    25fps frame 12 = 480ms (dist 20ms), frame 13 = 520ms (dist 20ms).
        //    Exact tie -> deterministic earlier frame 12!
        let (ep1, follow1) = coord.seek_frame_nonblocking(12);
        assert!(!follow1);
        let (ra1, rb1) = coord.recv_pair_for_epoch(ep1).unwrap();
        let (EpochResult::Frame(fa1), EpochResult::Frame(fb1)) = (ra1, rb1) else {
            panic!("expected Frame pair at 24fps frame 12");
        };
        assert_eq!(fa1.frame_index, 12);
        assert_eq!(fb1.frame_index, 12);

        // 2. Frame 13 @ 24fps -> pts = 541.667ms.
        //    25fps frame 13 = 520ms (dist 21.667ms), frame 14 = 560ms (dist 18.333ms).
        //    Nearest match MUST pick frame 14 (not floor frame 13)!
        let (ep2, follow2) = coord.seek_frame_nonblocking(13);
        assert!(!follow2);
        let (ra2, rb2) = coord.recv_pair_for_epoch(ep2).unwrap();
        let (EpochResult::Frame(fa2), EpochResult::Frame(fb2)) = (ra2, rb2) else {
            panic!("expected Frame pair at 24fps frame 13");
        };
        assert_eq!(fa2.frame_index, 13);
        assert_eq!(fb2.frame_index, 14);

        // 3. Apply +2 and -2 frame offsets on top of nearest match (14 + 2 = 16, 14 - 2 = 12)
        coord.set_frame_offset(2);
        let (ep3, _) = coord.seek_frame_nonblocking(13);
        let (_, rb3) = coord.recv_pair_for_epoch(ep3).unwrap();
        let EpochResult::Frame(fb3) = rb3 else {
            panic!("expected Frame 16 on B with +2 offset");
        };
        assert_eq!(fb3.frame_index, 16);

        coord.set_frame_offset(-2);
        let (ep4, _) = coord.seek_frame_nonblocking(13);
        let (_, rb4) = coord.recv_pair_for_epoch(ep4).unwrap();
        let EpochResult::Frame(fb4) = rb4 else {
            panic!("expected Frame 12 on B with -2 offset");
        };
        assert_eq!(fb4.frame_index, 12);
    }

    #[test]
    fn sync_epochs_are_globally_monotonic_across_coordinators() {
        let path_a = corpus("fps_24.mp4");
        let path_b = corpus("fps_25.mp4");
        let mut coord1 = SyncCoordinator::open(&path_a, &path_b).unwrap();
        let ep1 = coord1.seek_frame(0);
        let ep2 = coord1.seek_frame(1);
        assert!(ep2 > ep1);
        drop(coord1);

        // A freshly constructed coordinator must NEVER reset epoch numbering back to 1.
        let mut coord2 = SyncCoordinator::open(&path_a, &path_b).unwrap();
        let ep3 = coord2.seek_frame(0);
        assert!(
            ep3 > ep2,
            "new SyncCoordinator epoch ({ep3}) must remain strictly greater than prior ({ep2})"
        );
    }
}
