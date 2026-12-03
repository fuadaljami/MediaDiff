//! Dual-stream lockstep coordinator owning two plain `std::thread` [`DecoderWorker`]s
//! (Stream A and Stream B) with Frame-Index Lockstep (default), PTS Sync, and `±N`
//! frame offset support.

use std::path::Path;

use anyhow::Result;

use crate::decoder::cache::DEFAULT_CACHE_MAX_BYTES;
use crate::decoder::worker::{DecoderWorker, EpochResult, SeekTarget};

/// Synchronization strategy pairing Stream A and Stream B.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncMode {
    /// Pair Stream A frame `i` with Stream B frame `i + frame_offset` (default).
    #[default]
    FrameIndex,
    /// Pair Stream A and Stream B by normalized presentation timestamp (`pts_ns`),
    /// applying `frame_offset` to Stream B's resolved frame index.
    Pts,
}

/// Coordinates paired epoch-tracked commands across Stream A and Stream B.
pub struct SyncCoordinator {
    stream_a: DecoderWorker,
    stream_b: DecoderWorker,
    mode: SyncMode,
    frame_offset: i64,
    next_epoch: u64,
    master_frame: Option<i64>,
    master_pts_ns: Option<i64>,
}

impl SyncCoordinator {
    /// Opens Stream A and Stream B with the default per-stream cache budget.
    pub fn open(path_a: impl AsRef<Path>, path_b: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_cache_budget(path_a, path_b, DEFAULT_CACHE_MAX_BYTES)
    }

    /// Opens Stream A and Stream B with an explicit per-stream cache byte budget.
    pub fn open_with_cache_budget(
        path_a: impl AsRef<Path>,
        path_b: impl AsRef<Path>,
        cache_max_bytes: usize,
    ) -> Result<Self> {
        let stream_a = DecoderWorker::spawn_with_cache_budget(path_a, cache_max_bytes)?;
        let stream_b = DecoderWorker::spawn_with_cache_budget(path_b, cache_max_bytes)?;
        Ok(Self {
            stream_a,
            stream_b,
            mode: SyncMode::FrameIndex,
            frame_offset: 0,
            next_epoch: 1,
            master_frame: Some(0),
            master_pts_ns: Some(0),
        })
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

    fn alloc_epoch(&mut self) -> u64 {
        let ep = self.next_epoch;
        self.next_epoch += 1;
        ep
    }

    /// Seeks Stream A to `master_frame` and pairs Stream B according to the current
    /// [`SyncMode`] and `frame_offset`. Returns the assigned `sync_epoch`.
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
                    SeekTarget::PtsNs {
                        pts_ns,
                        frame_offset: self.frame_offset,
                    },
                    epoch,
                );
            }
        }

        epoch
    }

    /// Seeks both streams by normalized nanoseconds (`pts_ns`), applying `frame_offset`
    /// to Stream B. Returns the assigned `sync_epoch`.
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
            self.master_frame = Some(cur + 1);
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
