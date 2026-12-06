//! Plain `std::thread` software video decoder worker with coalesced `Seek` vs.
//! sequential `Advance`, `AV_PKT_FLAG_DISCARD` pre-roll handling, authoritative
//! first-decoded-frame timestamp normalization, and byte-budgeted `FrameCache`.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result};
use rsmpeg::avcodec::{AVCodec, AVCodecContext, AVPacket};
use rsmpeg::avformat::AVFormatContextInput;
use rsmpeg::avutil::AVFrame;
use rsmpeg::error::RsmpegError;
use rsmpeg::ffi;

use crate::decoder::cache::{DEFAULT_CACHE_MAX_BYTES, FrameCache};
use crate::decoder::index::{BackgroundIndexer, FrameIndexEntry, WaitFrameOutcome};
use crate::decoder::types::{
    DecodedFrame, PictureType, SwsFallbackState, copy_avframe, next_frame_generation_id,
};
use crate::decoder::{
    format_streams, format_streams_mut, path_to_cstring, pts_to_ns, select_primary_video_stream,
};

/// Bounded notification channel capacity from a worker thread to the coordinator/UI.
pub const WORKER_EVENT_CHANNEL_CAPACITY: usize = 64;

/// Maximum forward distance decoded sequentially without issuing a keyframe seek.
const SHORT_FORWARD_DECODE_LIMIT: usize = 16;

/// Target for a coalesced seek command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeekTarget {
    /// Display-order frame index (signed so callers can pass `master_idx + frame_offset`
    /// directly and receive `EpochResult::OutOfBounds` cleanly when negative or past EOF).
    FrameIndex(i64),
    /// Normalized nanoseconds relative to stream frame 0 (floor match `pts_ns <= target`),
    /// plus optional `±N` frame offset.
    PtsNs { pts_ns: i64, frame_offset: i64 },
    /// Normalized nanoseconds relative to stream frame 0 (nearest match with deterministic
    /// earlier-frame tie-break), plus optional `±N` frame offset.
    NearestPtsNs { pts_ns: i64, frame_offset: i64 },
}

/// Reply payload for a single `sync_epoch`.
#[derive(Debug, Clone)]
pub enum EpochResult {
    Frame(Arc<DecodedFrame>),
    OutOfBounds {
        clamped_frame: Option<Arc<DecodedFrame>>,
        requested_index: Option<i64>,
        total_frames: usize,
    },
    Superseded,
    Error(String),
}

/// Event emitted on the worker's bounded notification channel.
#[derive(Debug, Clone)]
pub enum WorkerEvent {
    EpochCompleted { epoch: u64, result: EpochResult },
}

/// Static stream properties established when the worker opens the media file.
#[derive(Debug, Clone)]
pub struct WorkerStreamInfo {
    pub path: PathBuf,
    pub video_stream_index: usize,
    pub time_base: ffi::AVRational,
    pub width: u32,
    pub height: u32,
    /// Stream-level sample aspect ratio `(num, den)` (`(1, 1)` when unspecified).
    pub sample_aspect_ratio: (u32, u32),
    /// Average frame rate `(num, den)` if known from the container/stream.
    pub avg_frame_rate: Option<(i32, i32)>,
    /// Authoritative normalization origin: `best_effort_timestamp` of the first
    /// non-discard decoded frame (or `0` when the container emits `AV_NOPTS_VALUE`).
    pub origin_pts: i64,
    pub thread_count: i32,
}

#[derive(Debug, Clone, Copy)]
struct SeekRequest {
    target: SeekTarget,
    epoch: u64,
}

#[derive(Debug, Clone, Copy)]
struct AdvanceRequest {
    epoch: u64,
}

struct WorkerCommandState {
    pending_seek: Option<SeekRequest>,
    pending_advances: VecDeque<AdvanceRequest>,
    superseded_epochs: Vec<u64>,
    shutdown: bool,
    /// Test-only dispatch gate allowing deterministic coalescing verification.
    dispatch_paused: bool,
}

enum NextWork {
    Seek(SeekRequest),
    Advance(AdvanceRequest),
    SupersededOnly,
}

/// Handle to a running single-stream decoder `std::thread`.
pub struct DecoderWorker {
    stream_info: WorkerStreamInfo,
    cmd: Arc<(Mutex<WorkerCommandState>, Condvar)>,
    latest_seek_epoch: Arc<AtomicU64>,
    shutdown_flag: Arc<AtomicBool>,
    decoded_frames: Arc<AtomicU64>,
    keyframe_seeks: Arc<AtomicU64>,
    events_rx: Option<Receiver<WorkerEvent>>,
    indexer_ref: Arc<BackgroundIndexer>,
    handle: Option<JoinHandle<()>>,
}

impl DecoderWorker {
    /// Opens `path` and spawns its decoder thread + background packet indexer.
    pub fn spawn(path: impl AsRef<Path>) -> Result<Self> {
        Self::spawn_with_full_options(path, DEFAULT_CACHE_MAX_BYTES, false, None)
    }

    /// Opens `path` with a UI repaint wakeup callback invoked whenever a worker event
    /// is sent or the background indexer publishes progress/completion.
    pub fn spawn_with_wakeup(
        path: impl AsRef<Path>,
        on_event: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Self> {
        Self::spawn_with_full_options(path, DEFAULT_CACHE_MAX_BYTES, false, on_event)
    }

    /// Opens `path` with an explicit byte budget for `FrameCache` and optional UI wakeup callback.
    pub fn spawn_with_cache_budget_and_wakeup(
        path: impl AsRef<Path>,
        cache_max_bytes: usize,
        on_event: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Self> {
        Self::spawn_with_full_options(path, cache_max_bytes, false, on_event)
    }

    /// Opens `path` with an explicit byte budget for `FrameCache` (useful in tests).
    pub fn spawn_with_cache_budget(path: impl AsRef<Path>, cache_max_bytes: usize) -> Result<Self> {
        Self::spawn_with_full_options(path, cache_max_bytes, false, None)
    }

    /// Opens `path` with explicit cache budget and optional initial indexer pause gate
    /// (for deterministic Condvar-interruptibility tests).
    pub fn spawn_with_options(
        path: impl AsRef<Path>,
        cache_max_bytes: usize,
        start_indexer_paused: bool,
    ) -> Result<Self> {
        Self::spawn_with_full_options(path, cache_max_bytes, start_indexer_paused, None)
    }

    fn spawn_with_full_options(
        path: impl AsRef<Path>,
        cache_max_bytes: usize,
        start_indexer_paused: bool,
        on_event: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let (tx, rx) = mpsc::sync_channel::<WorkerEvent>(WORKER_EVENT_CHANNEL_CAPACITY);
        let cmd = Arc::new((
            Mutex::new(WorkerCommandState {
                pending_seek: None,
                pending_advances: VecDeque::new(),
                superseded_epochs: Vec::new(),
                shutdown: false,
                dispatch_paused: false,
            }),
            Condvar::new(),
        ));
        let latest_seek_epoch = Arc::new(AtomicU64::new(0));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let decoded_frames = Arc::new(AtomicU64::new(0));
        let keyframe_seeks = Arc::new(AtomicU64::new(0));

        let (init_tx, init_rx) =
            mpsc::sync_channel::<Result<(WorkerStreamInfo, Arc<BackgroundIndexer>)>>(1);

        let cmd_bg = Arc::clone(&cmd);
        let latest_seek_bg = Arc::clone(&latest_seek_epoch);
        let shutdown_bg = Arc::clone(&shutdown_flag);
        let decoded_bg = Arc::clone(&decoded_frames);
        let kf_seeks_bg = Arc::clone(&keyframe_seeks);
        let path_bg = path.clone();

        let handle = thread::Builder::new()
            .name("mediadiff-decoder".into())
            .spawn(move || {
                match DecoderEngine::open(
                    &path_bg,
                    cache_max_bytes,
                    start_indexer_paused,
                    latest_seek_bg,
                    shutdown_bg,
                    decoded_bg,
                    kf_seeks_bg,
                    on_event.clone(),
                ) {
                    Ok((mut engine, stream_info, indexer)) => {
                        let _ = init_tx.send(Ok((stream_info, indexer)));
                        engine.run_loop(&cmd_bg, &tx, on_event.as_deref());
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                    }
                }
            })
            .context("failed to spawn decoder worker thread")?;

        match init_rx
            .recv()
            .context("decoder thread terminated during initialization")?
        {
            Ok((stream_info, indexer_ref)) => Ok(Self {
                stream_info,
                cmd,
                latest_seek_epoch,
                shutdown_flag,
                decoded_frames,
                keyframe_seeks,
                events_rx: Some(rx),
                indexer_ref,
                handle: Some(handle),
            }),
            Err(e) => {
                let _ = handle.join();
                Err(e)
            }
        }
    }

    pub fn stream_info(&self) -> &WorkerStreamInfo {
        &self.stream_info
    }

    /// Total non-discard frames decoded from `AVCodecContext` since open.
    pub fn decoded_frame_count(&self) -> u64 {
        self.decoded_frames.load(Ordering::Acquire)
    }

    /// Total keyframe seeks executed since open.
    pub fn keyframe_seek_count(&self) -> u64 {
        self.keyframe_seeks.load(Ordering::Acquire)
    }

    /// Pauses or resumes the background indexer scan loop (deterministic test gate).
    pub fn set_indexer_paused(&self, paused: bool) {
        self.indexer_ref.set_paused(paused);
    }

    /// Number of threads currently blocked inside the indexer Condvar wait.
    pub fn indexer_waiter_count(&self) -> usize {
        self.indexer_ref.waiter_count()
    }

    /// Returns the background indexer's first display PTS once finalized (for agreement assertions).
    pub fn indexer_first_display_pts(&self) -> Result<Option<i64>> {
        self.indexer_ref.first_display_pts()
    }

    /// Blocks until the background indexer finishes indexing the full file.
    pub fn wait_until_indexed(&self) -> Result<Vec<FrameIndexEntry>> {
        self.indexer_ref.wait_until_complete()
    }

    /// Returns `(total_known_frames, is_complete)` without blocking the UI thread.
    pub fn indexer_progress(&self) -> (usize, bool) {
        self.indexer_ref.progress()
    }

    /// Returns the finalized index entry for `index` if available, without blocking.
    pub fn try_frame_entry(&self, index: usize) -> Option<FrameIndexEntry> {
        self.indexer_ref.try_get_entry(index)
    }

    /// Returns the estimated end PTS (in normalized ns) once indexing completes, without blocking.
    pub fn end_pts_ns_if_complete(&self) -> Option<i64> {
        self.indexer_ref.end_pts_ns_if_complete()
    }

    /// Submits a coalesced seek command. Any unstarted pending seek or queued sequential
    /// advance is superseded and will still receive an `EpochResult::Superseded` reply.
    /// Also wakes any in-flight seek blocked on the indexer Condvar.
    pub fn submit_seek(&self, target: SeekTarget, epoch: u64) {
        self.latest_seek_epoch.store(epoch, Ordering::Release);
        {
            let (lock, cv) = &*self.cmd;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(old) = st.pending_seek.replace(SeekRequest { target, epoch }) {
                st.superseded_epochs.push(old.epoch);
            }
            while let Some(adv) = st.pending_advances.pop_front() {
                st.superseded_epochs.push(adv.epoch);
            }
            cv.notify_one();
        }
        // Wake the worker immediately if it is currently blocked in `indexer.wait_for_*`.
        self.indexer_ref.notify_waiters();
    }

    /// Submits a sequential 1-frame advance command (not coalesced with other advances).
    pub fn submit_advance(&self, epoch: u64) {
        let (lock, cv) = &*self.cmd;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.pending_advances.push_back(AdvanceRequest { epoch });
        cv.notify_one();
    }

    /// Receives the next [`WorkerEvent`] from the bounded notification channel.
    pub fn recv_event(&self) -> Result<WorkerEvent> {
        self.events_rx
            .as_ref()
            .context("decoder worker event channel closed")?
            .recv()
            .context("decoder worker event channel closed")
    }

    /// Non-blocking poll for the next [`WorkerEvent`].
    pub fn try_recv_event(&self) -> Option<WorkerEvent> {
        self.events_rx.as_ref().and_then(|rx| rx.try_recv().ok())
    }

    /// Blocks until the reply for `target_epoch` arrives (discarding earlier epochs if any).
    pub fn recv_epoch(&self, target_epoch: u64) -> Result<EpochResult> {
        loop {
            match self.recv_event()? {
                WorkerEvent::EpochCompleted { epoch, result } if epoch == target_epoch => {
                    return Ok(result);
                }
                WorkerEvent::EpochCompleted { .. } => continue,
            }
        }
    }

    /// Deterministic test gate: pauses/resumes command dispatch on the worker thread
    /// so multiple rapid seeks can be queued before the worker wakes up.
    pub fn set_dispatch_paused(&self, paused: bool) {
        let (lock, cv) = &*self.cmd;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.dispatch_paused = paused;
        if !paused {
            cv.notify_one();
        }
    }
}

impl Drop for DecoderWorker {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::Release);
        self.indexer_ref.cancel();
        {
            let (lock, cv) = &*self.cmd;
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            st.dispatch_paused = false;
            cv.notify_all();
        }
        // Drop the bounded event receiver before joining so a worker blocked on
        // `SyncSender::send` observes channel disconnect immediately and exits.
        drop(self.events_rx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Internal worker state (lives exclusively on the decoder std::thread)
// ---------------------------------------------------------------------------

struct DecoderEngine {
    ictx: AVFormatContextInput,
    dec_ctx: AVCodecContext,
    video_stream_index: usize,
    time_base: ffi::AVRational,
    origin_pts: i64,
    stream_sar: (u32, u32),
    stream_display_matrix: Option<[i32; 9]>,
    indexer: Arc<BackgroundIndexer>,
    latest_seek_epoch: Arc<AtomicU64>,
    shutdown_flag: Arc<AtomicBool>,
    decoded_frames: Arc<AtomicU64>,
    keyframe_seeks: Arc<AtomicU64>,
    cache: FrameCache,
    sws_cache: Option<SwsFallbackState>,
    /// Last frame index returned to the caller (updated on both cache hits and decodes).
    logical_cursor: Option<usize>,
    /// Actual last frame index emitted by `dec_ctx` (NEVER overwritten by cache hits).
    decoder_cursor: Option<usize>,
    decoder_eof_flushed: bool,
    demux_eof: bool,
    /// Packet held back after `RsmpegError::DecoderFullError` (`EAGAIN`) so it is retried
    /// before reading a new packet from the demuxer.
    pending_pkt: Option<AVPacket>,
}

fn rational_to_sar(r: ffi::AVRational) -> Option<(u32, u32)> {
    if r.num > 0 && r.den > 0 {
        Some((r.num as u32, r.den as u32))
    } else {
        None
    }
}

impl DecoderEngine {
    #[allow(clippy::too_many_arguments)]
    fn open(
        path: &Path,
        cache_max_bytes: usize,
        start_indexer_paused: bool,
        latest_seek_epoch: Arc<AtomicU64>,
        shutdown_flag: Arc<AtomicBool>,
        decoded_frames: Arc<AtomicU64>,
        keyframe_seeks: Arc<AtomicU64>,
        on_indexer_update: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<(Self, WorkerStreamInfo, Arc<BackgroundIndexer>)> {
        let c_path = path_to_cstring(path)?;
        let mut ictx = AVFormatContextInput::open(&c_path)
            .with_context(|| format!("decoder failed to open {}", path.display()))?;

        let video_stream_index = select_primary_video_stream(&ictx)
            .ok_or_else(|| anyhow::anyhow!("no primary video stream found in {}", path.display()))?;

        for (idx, stream) in format_streams_mut(&mut ictx).iter_mut().enumerate() {
            if idx != video_stream_index {
                stream.set_discard(ffi::AVDISCARD_ALL);
            }
        }

        let (time_base, width, height, stream_sar, avg_frame_rate, stream_display_matrix, dec_ctx) = {
            let stream = &format_streams(&ictx)[video_stream_index];
            if stream.codecpar.is_null() {
                anyhow::bail!("video stream {} has null codecpar", video_stream_index);
            }
            let tb = stream.time_base;
            let codecpar = stream.codecpar();
            let w = codecpar.width.max(0) as u32;
            let h = codecpar.height.max(0) as u32;
            let sar = rational_to_sar(stream.sample_aspect_ratio)
                .or_else(|| rational_to_sar(codecpar.sample_aspect_ratio))
                .unwrap_or((1, 1));
            let fps = if stream.avg_frame_rate.num > 0 && stream.avg_frame_rate.den > 0 {
                Some((stream.avg_frame_rate.num, stream.avg_frame_rate.den))
            } else if stream.r_frame_rate.num > 0 && stream.r_frame_rate.den > 0 {
                Some((stream.r_frame_rate.num, stream.r_frame_rate.den))
            } else {
                None
            };

            let dm = extract_stream_display_matrix(&codecpar);

            let decoder = AVCodec::find_decoder(codecpar.codec_id).ok_or_else(|| {
                anyhow::anyhow!(
                    "no FFmpeg software decoder found for codec_id {}",
                    codecpar.codec_id
                )
            })?;
            let mut ctx = AVCodecContext::new(&decoder);
            ctx.apply_codecpar(&codecpar)
                .context("avcodec_parameters_to_context failed")?;

            let cores = thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let thread_count = (cores / 4).clamp(2, 4) as i32;
            unsafe {
                let raw = ctx.as_mut_ptr();
                (*raw).thread_type = ffi::FF_THREAD_FRAME as i32;
                (*raw).thread_count = thread_count;
                (*raw).flags |= ffi::AV_CODEC_FLAG_COPY_OPAQUE as i32;
            }
            ctx.open(None).context("avcodec_open2 failed")?;
            (tb, w, h, sar, fps, dm, ctx)
        };

        let thread_count = unsafe { (*dec_ctx.as_ptr()).thread_count };

        // Start background indexer on its own separate read-only AVFormatContext.
        let indexer = Arc::new(BackgroundIndexer::spawn_with_options(
            path.to_path_buf(),
            video_stream_index,
            time_base,
            start_indexer_paused,
            on_indexer_update,
        )?);

        let mut engine = Self {
            ictx,
            dec_ctx,
            video_stream_index,
            time_base,
            origin_pts: 0,
            stream_sar,
            stream_display_matrix,
            indexer: Arc::clone(&indexer),
            latest_seek_epoch,
            shutdown_flag,
            decoded_frames,
            keyframe_seeks,
            cache: FrameCache::new(cache_max_bytes),
            sws_cache: None,
            logical_cursor: None,
            decoder_cursor: None,
            decoder_eof_flushed: false,
            demux_eof: false,
            pending_pkt: None,
        };

        // Decode Frame 0 immediately to establish the single authoritative normalization
        // origin (`best_effort_timestamp` of the first non-discard decoded frame) and warm
        // Frame 0 in the cache.
        if let Some(av_frame) = engine.pull_next_non_discard_avframe()? {
            let origin_pts = if av_frame.best_effort_timestamp != ffi::AV_NOPTS_VALUE {
                av_frame.best_effort_timestamp
            } else {
                0
            };
            engine.origin_pts = origin_pts;
            let decoded = engine.materialize_frame(&av_frame, 0, origin_pts)?;
            let frame_arc = Arc::new(decoded);
            engine.cache.insert(frame_arc);
            engine.logical_cursor = Some(0);
            engine.decoder_cursor = Some(0);
        } else {
            anyhow::bail!(
                "video stream contains no decodable frames: {}",
                path.display()
            );
        }

        let stream_info = WorkerStreamInfo {
            path: path.to_path_buf(),
            video_stream_index,
            time_base,
            width,
            height,
            sample_aspect_ratio: stream_sar,
            avg_frame_rate,
            origin_pts: engine.origin_pts,
            thread_count,
        };

        Ok((engine, stream_info, indexer))
    }

    fn run_loop(
        &mut self,
        cmd: &(Mutex<WorkerCommandState>, Condvar),
        tx: &SyncSender<WorkerEvent>,
        on_event: Option<&(dyn Fn() + Send + Sync)>,
    ) {
        let (lock, cv) = cmd;
        loop {
            let (superseded, work) = {
                let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if st.shutdown {
                        return;
                    }
                    if st.dispatch_paused {
                        st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                    if let Some(seek) = st.pending_seek.take() {
                        break (std::mem::take(&mut st.superseded_epochs), NextWork::Seek(seek));
                    }
                    if let Some(adv) = st.pending_advances.pop_front() {
                        break (std::mem::take(&mut st.superseded_epochs), NextWork::Advance(adv));
                    }
                    if !st.superseded_epochs.is_empty() {
                        break (
                            std::mem::take(&mut st.superseded_epochs),
                            NextWork::SupersededOnly,
                        );
                    }
                    st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                }
            }; // Mutex strictly released BEFORE any bounded SyncSender::send!

            for ep in superseded {
                if tx
                    .send(WorkerEvent::EpochCompleted {
                        epoch: ep,
                        result: EpochResult::Superseded,
                    })
                    .is_err()
                {
                    return;
                }
                if let Some(cb) = on_event {
                    cb();
                }
            }

            match work {
                NextWork::SupersededOnly => continue,
                NextWork::Seek(req) => {
                    let result = self.handle_seek(req.target, Some(req.epoch));
                    if tx
                        .send(WorkerEvent::EpochCompleted {
                            epoch: req.epoch,
                            result,
                        })
                        .is_err()
                    {
                        return;
                    }
                    if let Some(cb) = on_event {
                        cb();
                    }
                }
                NextWork::Advance(req) => {
                    let result = self.handle_advance();
                    if tx
                        .send(WorkerEvent::EpochCompleted {
                            epoch: req.epoch,
                            result,
                        })
                        .is_err()
                    {
                        return;
                    }
                    if let Some(cb) = on_event {
                        cb();
                    }
                }
            }
        }
    }

    fn is_seek_interrupted(&self, active_epoch: Option<u64>) -> bool {
        if self.shutdown_flag.load(Ordering::Acquire) {
            return true;
        }
        if let Some(ep) = active_epoch {
            let latest = self.latest_seek_epoch.load(Ordering::Acquire);
            if latest != 0 && latest != ep {
                return true;
            }
        }
        false
    }

    fn handle_seek(&mut self, target: SeekTarget, active_epoch: Option<u64>) -> EpochResult {
        match target {
            SeekTarget::FrameIndex(requested) => self.seek_frame_index(requested, active_epoch),
            SeekTarget::PtsNs {
                pts_ns,
                frame_offset,
            } => self.seek_pts_ns(pts_ns, frame_offset, false, active_epoch),
            SeekTarget::NearestPtsNs {
                pts_ns,
                frame_offset,
            } => self.seek_pts_ns(pts_ns, frame_offset, true, active_epoch),
        }
    }

    fn handle_advance(&mut self) -> EpochResult {
        let next_idx = self.logical_cursor.map(|c| c + 1).unwrap_or(0);

        if let Some(cached) = self.cache.get(next_idx) {
            self.logical_cursor = Some(next_idx);
            return EpochResult::Frame(cached);
        }

        // Only pull directly from the open decoder when the decoder pipeline is
        // genuinely positioned at `next_idx - 1`; otherwise route through seek.
        let can_pull_directly = match self.decoder_cursor {
            Some(dc) => dc + 1 == next_idx && !self.decoder_eof_flushed,
            None => next_idx == 0 && !self.decoder_eof_flushed,
        };
        if !can_pull_directly {
            return self.seek_frame_index(next_idx as i64, None);
        }

        match self.pull_next_non_discard_avframe() {
            Ok(Some(av_frame)) => {
                let fallback_pts = self
                    .indexer
                    .try_get_entry(next_idx)
                    .map(|e| e.pts)
                    .unwrap_or(self.origin_pts);
                match self.materialize_frame(&av_frame, next_idx, fallback_pts) {
                    Ok(frame) => {
                        let arc = Arc::new(frame);
                        self.cache.insert(Arc::clone(&arc));
                        self.logical_cursor = Some(next_idx);
                        self.decoder_cursor = Some(next_idx);
                        EpochResult::Frame(arc)
                    }
                    Err(e) => EpochResult::Error(format!("{e:#}")),
                }
            }
            Ok(None) => {
                // Reached EOF: clamp to last valid frame.
                let total = self.logical_cursor.map(|c| c + 1).unwrap_or(0);
                let clamped = self
                    .logical_cursor
                    .and_then(|last| self.cache.get(last));
                EpochResult::OutOfBounds {
                    clamped_frame: clamped,
                    requested_index: Some(next_idx as i64),
                    total_frames: total,
                }
            }
            Err(e) => EpochResult::Error(format!("{e:#}")),
        }
    }

    fn seek_pts_ns(
        &mut self,
        pts_ns: i64,
        frame_offset: i64,
        nearest: bool,
        active_epoch: Option<u64>,
    ) -> EpochResult {
        let outcome = match if nearest {
            self.indexer
                .wait_for_nearest_pts_ns_interruptible(pts_ns, || self.is_seek_interrupted(active_epoch))
        } else {
            self.indexer
                .wait_for_pts_ns_interruptible(pts_ns, || self.is_seek_interrupted(active_epoch))
        } {
            Ok(v) => v,
            Err(e) => return EpochResult::Error(format!("{e:#}")),
        };
        let (entry_opt, total_known, is_complete) = match outcome {
            WaitFrameOutcome::Interrupted => return EpochResult::Superseded,
            WaitFrameOutcome::Ready {
                entry,
                total_known,
                is_complete,
            } => (entry, total_known, is_complete),
        };

        let Some(base_entry) = entry_opt else {
            return EpochResult::OutOfBounds {
                clamped_frame: None,
                requested_index: None,
                total_frames: total_known,
            };
        };

        // Check if pts_ns itself is strictly before 0 or past the end of the clip.
        if pts_ns < 0 && frame_offset <= 0 {
            let clamped = self.fetch_or_decode_frame(0).ok();
            return EpochResult::OutOfBounds {
                clamped_frame: clamped,
                requested_index: Some(frame_offset.min(-1)),
                total_frames: total_known,
            };
        }

        if is_complete
            && let Some(end_ns) = self.indexer.end_pts_ns_if_complete()
            && pts_ns >= end_ns
            && frame_offset >= 0
        {
            let last_idx = total_known.saturating_sub(1);
            let clamped = self.fetch_or_decode_frame(last_idx).ok();
            return EpochResult::OutOfBounds {
                clamped_frame: clamped,
                requested_index: Some((total_known as i64).saturating_add(frame_offset)),
                total_frames: total_known,
            };
        }

        let resolved = (base_entry.frame_index as i64).saturating_add(frame_offset);
        self.seek_frame_index(resolved, active_epoch)
    }

    fn seek_frame_index(&mut self, requested: i64, active_epoch: Option<u64>) -> EpochResult {
        if requested < 0 {
            let (total_known, _) = self.indexer.progress();
            let clamped = self.fetch_or_decode_frame(0).ok();
            let has_clamped = usize::from(clamped.is_some());
            return EpochResult::OutOfBounds {
                clamped_frame: clamped,
                requested_index: Some(requested),
                total_frames: total_known.max(has_clamped),
            };
        }

        let target_idx = requested as usize;

        // Fast path: cache hit (updates logical_cursor only, NOT decoder_cursor!)
        if let Some(cached) = self.cache.get(target_idx) {
            self.logical_cursor = Some(target_idx);
            return EpochResult::Frame(cached);
        }

        // Wait until the indexer reaches `target_idx`, finishes, or is interrupted by a newer seek/shutdown.
        let outcome = match self
            .indexer
            .wait_for_frame_interruptible(target_idx, || self.is_seek_interrupted(active_epoch))
        {
            Ok(v) => v,
            Err(e) => return EpochResult::Error(format!("{e:#}")),
        };
        let (entry_opt, total_known, _is_complete) = match outcome {
            WaitFrameOutcome::Interrupted => return EpochResult::Superseded,
            WaitFrameOutcome::Ready {
                entry,
                total_known,
                is_complete,
            } => (entry, total_known, is_complete),
        };

        let Some(target_entry) = entry_opt else {
            // Out of bounds past EOF -> clamp to last valid frame.
            if total_known == 0 {
                return EpochResult::OutOfBounds {
                    clamped_frame: None,
                    requested_index: Some(requested),
                    total_frames: 0,
                };
            }
            let last_idx = total_known - 1;
            let clamped = self.fetch_or_decode_frame(last_idx).ok();
            return EpochResult::OutOfBounds {
                clamped_frame: clamped,
                requested_index: Some(requested),
                total_frames: total_known,
            };
        };

        match self.decode_to_entry(target_entry) {
            Ok(frame) => EpochResult::Frame(frame),
            Err(e) => EpochResult::Error(format!("{e:#}")),
        }
    }

    fn fetch_or_decode_frame(&mut self, idx: usize) -> Result<Arc<DecodedFrame>> {
        if let Some(cached) = self.cache.get(idx) {
            self.logical_cursor = Some(idx);
            return Ok(cached);
        }
        let (entry_opt, _, _) = self.indexer.wait_for_frame(idx)?;
        let entry = entry_opt.ok_or_else(|| anyhow::anyhow!("frame {idx} out of range"))?;
        self.decode_to_entry(entry)
    }

    fn decode_to_entry(&mut self, target: FrameIndexEntry) -> Result<Arc<DecodedFrame>> {
        let target_idx = target.frame_index;

        // Short forward decode fast path: check the ACTUAL decoder_cursor (never logical_cursor).
        if let Some(cur) = self.decoder_cursor
            && target_idx > cur
            && target_idx - cur <= SHORT_FORWARD_DECODE_LIMIT
            && !self.decoder_eof_flushed
        {
            let mut idx = cur;
            while idx < target_idx {
                let Some(av_frame) = self.pull_next_non_discard_avframe()? else {
                    break;
                };
                idx += 1;
                let fallback_pts = self
                    .indexer
                    .try_get_entry(idx)
                    .map(|e| e.pts)
                    .unwrap_or(target.pts);
                let frame = Arc::new(self.materialize_frame(&av_frame, idx, fallback_pts)?);
                self.cache.insert(Arc::clone(&frame));
                self.decoder_cursor = Some(idx);
                if idx == target_idx {
                    self.logical_cursor = Some(idx);
                    return Ok(frame);
                }
            }
        }

        // Otherwise perform a keyframe seek and decode forward to `target.pts`,
        // populating `FrameCache` with the intermediate frames leading up to `target`
        // so backward stepping doesn't thrash.
        self.seek_and_decode_to_target(target)
    }

    fn seek_and_decode_to_target(&mut self, target: FrameIndexEntry) -> Result<Arc<DecodedFrame>> {
        self.keyframe_seeks.fetch_add(1, Ordering::Relaxed);
        if !target.has_synthetic_pts {
            // Attempt 1: seek by indexed keyframe timestamp (handles discarded pre-roll IDRs,
            // MP4 edit lists, MKV cues, and Open-GOP previous keyframes).
            if let Some(frame) =
                self.try_seek_and_decode(target, SeekStrategy::Timestamp(target.seek_keyframe_ts))?
            {
                return Ok(frame);
            }

            // Attempt 2: byte-offset seek to recorded keyframe pos (handles MPEG-TS where
            // timestamp interpolation can slightly overshoot a keyframe).
            if target.seek_keyframe_pos >= 0
                && let Some(frame) =
                    self.try_seek_and_decode(target, SeekStrategy::BytePos(target.seek_keyframe_pos))?
            {
                return Ok(frame);
            }
        }

        // Attempt 3 (and the only safe strategy for synthetic-NOPTS streams):
        // rewind to start of file and decode forward to target.
        if let Some(frame) = self.try_seek_and_decode(target, SeekStrategy::StartOfFile)? {
            return Ok(frame);
        }

        anyhow::bail!(
            "failed to decode target frame {} (pts={}) after seek fallbacks",
            target.frame_index,
            target.pts
        )
    }

    fn try_seek_and_decode(
        &mut self,
        target: FrameIndexEntry,
        strategy: SeekStrategy,
    ) -> Result<Option<Arc<DecodedFrame>>> {
        match strategy {
            SeekStrategy::Timestamp(ts) => {
                if self
                    .ictx
                    .seek(self.video_stream_index as i32, ts, ffi::AVSEEK_FLAG_BACKWARD as i32)
                    .is_err()
                {
                    return Ok(None);
                }
            }
            SeekStrategy::BytePos(pos) => {
                if self
                    .ictx
                    .seek(-1, pos, ffi::AVSEEK_FLAG_BYTE as i32)
                    .is_err()
                {
                    return Ok(None);
                }
            }
            SeekStrategy::StartOfFile => {
                let byte_ok = self
                    .ictx
                    .seek(-1, 0, ffi::AVSEEK_FLAG_BYTE as i32)
                    .is_ok();
                if !byte_ok {
                    let _ = self.ictx.seek(
                        self.video_stream_index as i32,
                        i64::MIN / 2,
                        ffi::AVSEEK_FLAG_BACKWARD as i32,
                    );
                }
            }
        }

        unsafe {
            ffi::avcodec_flush_buffers(self.dec_ctx.as_mut_ptr());
        }
        self.pending_pkt = None;
        self.decoder_eof_flushed = false;
        self.demux_eof = false;
        self.decoder_cursor = None;

        // Snapshot index entries up to `target.frame_index` so we can accurately map and
        // cache every intermediate frame decoded between the seek keyframe and target.
        let mut expected_cursor: Option<usize> = None;
        let mut first_seen = false;

        while let Some(av_frame) = self.pull_next_non_discard_avframe()? {
            if self.shutdown_flag.load(Ordering::Acquire) {
                return Err(anyhow::anyhow!("worker shutting down"));
            }
            let pts = av_frame.best_effort_timestamp;

            if !first_seen {
                first_seen = true;
                // Detect seek overshoot (e.g., MPEG-TS timestamp seek landing past target)
                if !target.has_synthetic_pts && pts != ffi::AV_NOPTS_VALUE && pts > target.pts {
                    return Ok(None);
                }
            }

            // Determine display frame_index for this decoded frame.
            let matched_idx = if !target.has_synthetic_pts && pts == target.pts {
                Some(target.frame_index)
            } else if !target.has_synthetic_pts && pts != ffi::AV_NOPTS_VALUE {
                self.find_index_by_pts(pts, expected_cursor, target.frame_index)
            } else if matches!(strategy, SeekStrategy::StartOfFile) {
                // Still image / NOPTS fallback: only valid when decoding from StartOfFile!
                Some(expected_cursor.map(|c| c + 1).unwrap_or(0))
            } else {
                // Never guess 0-based indices after a mid-file Timestamp/BytePos seek,
                // or we would poison FrameCache with wrong frame indices.
                return Ok(None);
            };

            if let Some(idx) = matched_idx {
                expected_cursor = Some(idx);
                let fallback_pts = self
                    .indexer
                    .try_get_entry(idx)
                    .map(|e| e.pts)
                    .unwrap_or(target.pts);
                let frame = Arc::new(self.materialize_frame(&av_frame, idx, fallback_pts)?);
                self.cache.insert(Arc::clone(&frame));
                self.decoder_cursor = Some(idx);

                if idx == target.frame_index {
                    self.logical_cursor = Some(idx);
                    return Ok(Some(frame));
                }
                if idx > target.frame_index {
                    return Ok(None);
                }
            } else if pts != ffi::AV_NOPTS_VALUE && pts > target.pts {
                // Passed target PTS without an exact match -> let fallback retry from earlier.
                return Ok(None);
            }
        }

        Ok(None)
    }

    fn find_index_by_pts(
        &self,
        pts: i64,
        hint_prev: Option<usize>,
        max_index: usize,
    ) -> Option<usize> {
        // O(1) sequential hint check first
        if let Some(prev) = hint_prev {
            let next = prev + 1;
            if next <= max_index
                && let Some(e) = self.indexer.try_get_entry(next)
                && e.pts == pts
            {
                return Some(next);
            }
        }

        // Binary search across [0..=max_index]
        let mut lo = 0usize;
        let mut hi = max_index;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let entry = self.indexer.try_get_entry(mid)?;
            match entry.pts.cmp(&pts) {
                std::cmp::Ordering::Equal => return Some(mid),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => {
                    if mid == 0 {
                        return None;
                    }
                    hi = mid - 1;
                }
            }
        }
        None
    }

    /// Pulls the next non-discard `AVFrame` from the decoder, NEVER skipping
    /// `AV_PKT_FLAG_DISCARD` packets into `avcodec_send_packet` and strictly dropping
    /// output frames carrying `AV_FRAME_FLAG_DISCARD` after `avcodec_receive_frame`.
    fn pull_next_non_discard_avframe(&mut self) -> Result<Option<AVFrame>> {
        loop {
            if self.shutdown_flag.load(Ordering::Acquire) {
                return Err(anyhow::anyhow!("worker shutting down"));
            }
            match self.dec_ctx.receive_frame() {
                Ok(frame) => {
                    if (frame.flags as u32 & ffi::AV_FRAME_FLAG_DISCARD) != 0 {
                        continue;
                    }
                    self.decoded_frames.fetch_add(1, Ordering::Relaxed);
                    return Ok(Some(frame));
                }
                Err(RsmpegError::DecoderDrainError) => {
                    // Need more input packets
                }
                Err(RsmpegError::DecoderFlushedError) => {
                    return Ok(None);
                }
                Err(e) => {
                    return Err(anyhow::anyhow!("avcodec_receive_frame error: {e}"));
                }
            }

            // Retry any packet held back after `DecoderFullError` (EAGAIN) before reading another.
            if let Some(pkt) = self.pending_pkt.take() {
                match self.dec_ctx.send_packet(Some(&pkt)) {
                    Ok(()) => continue,
                    Err(RsmpegError::DecoderFullError) => {
                        return Err(anyhow::anyhow!(
                            "avcodec_send_packet returned EAGAIN immediately after drain"
                        ));
                    }
                    Err(e) => {
                        return Err(anyhow::anyhow!("avcodec_send_packet error: {e}"));
                    }
                }
            }

            if self.demux_eof {
                if !self.decoder_eof_flushed {
                    self.decoder_eof_flushed = true;
                    match self.dec_ctx.send_packet(None) {
                        Ok(()) | Err(RsmpegError::DecoderFlushedError) => continue,
                        Err(e) => return Err(anyhow::anyhow!("decoder flush error: {e}")),
                    }
                }
                return Ok(None);
            }

            // Read next video packet (NEVER drop AV_PKT_FLAG_DISCARD packets!)
            loop {
                if self.shutdown_flag.load(Ordering::Acquire) {
                    return Err(anyhow::anyhow!("worker shutting down"));
                }
                match self.ictx.read_packet() {
                    Ok(Some(mut pkt)) => {
                        if pkt.stream_index as usize != self.video_stream_index {
                            continue;
                        }
                        // Tag packet size in `opaque` (offset +1 so 0 means absent) for
                        // AV_CODEC_FLAG_COPY_OPAQUE propagation across B-frame reordering.
                        let tagged_size = pkt.size.max(0) as usize + 1;
                        unsafe {
                            (*pkt.as_mut_ptr()).opaque = tagged_size as *mut c_void;
                        }
                        match self.dec_ctx.send_packet(Some(&pkt)) {
                            Ok(()) => break,
                            Err(RsmpegError::DecoderFullError) => {
                                // Retain packet and drain a frame on the next outer iteration.
                                self.pending_pkt = Some(pkt);
                                break;
                            }
                            Err(e) => {
                                return Err(anyhow::anyhow!("avcodec_send_packet error: {e}"));
                            }
                        }
                    }
                    Ok(None) => {
                        self.demux_eof = true;
                        break;
                    }
                    Err(e) => return Err(anyhow::anyhow!("av_read_frame error: {e}")),
                }
            }
        }
    }

    fn materialize_frame(
        &mut self,
        av_frame: &AVFrame,
        frame_index: usize,
        fallback_pts: i64,
    ) -> Result<DecodedFrame> {
        let (planes, color_info) = copy_avframe(av_frame, &mut self.sws_cache)?;
        let raw_pts = if av_frame.best_effort_timestamp != ffi::AV_NOPTS_VALUE {
            av_frame.best_effort_timestamp
        } else {
            fallback_pts
        };
        let pts_ns = pts_to_ns(raw_pts.saturating_sub(self.origin_pts), self.time_base)
            .unwrap_or(0);
        let duration_ns = if av_frame.duration > 0 {
            pts_to_ns(av_frame.duration, self.time_base)
        } else {
            None
        };

        let opaque_val = av_frame.opaque as usize;
        let packet_size = if opaque_val > 0 {
            Some(opaque_val - 1)
        } else if av_frame.pkt_size >= 0 {
            Some(av_frame.pkt_size as usize)
        } else {
            self.indexer.try_get_entry(frame_index).map(|e| e.packet_size)
        };

        let display_matrix = extract_frame_display_matrix(av_frame).or(self.stream_display_matrix);
        let sample_aspect_ratio =
            rational_to_sar(av_frame.sample_aspect_ratio).unwrap_or(self.stream_sar);
        let generation_id = next_frame_generation_id();

        Ok(DecodedFrame {
            frame_index,
            raw_pts,
            pts_ns,
            duration_ns,
            width: av_frame.width.max(0) as u32,
            height: av_frame.height.max(0) as u32,
            sample_aspect_ratio,
            planes,
            pict_type: PictureType::from_av(av_frame.pict_type),
            packet_size,
            color_info,
            display_matrix,
            generation_id,
        })
    }
}

#[derive(Debug, Clone, Copy)]
enum SeekStrategy {
    Timestamp(i64),
    BytePos(i64),
    StartOfFile,
}

fn extract_stream_display_matrix(
    codecpar: &rsmpeg::avcodec::AVCodecParametersRef<'_>,
) -> Option<[i32; 9]> {
    if codecpar.coded_side_data.is_null() || codecpar.nb_coded_side_data <= 0 {
        return None;
    }
    let ptr = unsafe {
        ffi::av_packet_side_data_get(
            codecpar.coded_side_data,
            codecpar.nb_coded_side_data,
            ffi::AV_PKT_DATA_DISPLAYMATRIX,
        )
    };
    if ptr.is_null() {
        return None;
    }
    let sd = unsafe { &*ptr };
    if sd.data.is_null() || sd.size < 9 * std::mem::size_of::<i32>() {
        return None;
    }
    let mut matrix = [0_i32; 9];
    unsafe {
        std::ptr::copy_nonoverlapping(sd.data as *const i32, matrix.as_mut_ptr(), 9);
    }
    Some(matrix)
}

fn extract_frame_display_matrix(frame: &AVFrame) -> Option<[i32; 9]> {
    let sd = frame.get_side_data(ffi::AV_FRAME_DATA_DISPLAYMATRIX)?;
    if sd.data.is_null() || sd.size < 9 * std::mem::size_of::<i32>() {
        return None;
    }
    let mut matrix = [0_i32; 9];
    unsafe {
        std::ptr::copy_nonoverlapping(sd.data as *const i32, matrix.as_mut_ptr(), 9);
    }
    Some(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn corpus(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("test_corpus")
            .join(name)
    }

    #[test]
    fn drop_completes_without_deadlock_when_bounded_event_channel_is_full() {
        let path = corpus("fps_24.mp4");

        // Case 1: Queue > WORKER_EVENT_CHANNEL_CAPACITY coalesced seeks while paused,
        // resume dispatch so the worker blocks trying to fill the 64-slot channel without
        // anyone draining `events_rx`, then drop the worker and verify it exits promptly.
        {
            let worker = DecoderWorker::spawn(&path).unwrap();
            let _ = worker.wait_until_indexed().unwrap();
            worker.set_dispatch_paused(true);
            for ep in 1..=(WORKER_EVENT_CHANNEL_CAPACITY as u64 + 36) {
                worker.submit_seek(SeekTarget::FrameIndex((ep % 10) as i64), ep);
            }
            worker.set_dispatch_paused(false);
            thread::sleep(Duration::from_millis(50));

            let (done_tx, done_rx) = mpsc::channel();
            thread::spawn(move || {
                drop(worker);
                let _ = done_tx.send(());
            });
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("DecoderWorker::drop deadlocked with full bounded event channel");
        }

        // Case 2: Queue > WORKER_EVENT_CHANNEL_CAPACITY coalesced seeks while paused and
        // drop immediately so shutdown must short-circuit before draining `superseded_epochs`.
        {
            let worker = DecoderWorker::spawn(&path).unwrap();
            worker.set_dispatch_paused(true);
            for ep in 1..=(WORKER_EVENT_CHANNEL_CAPACITY as u64 + 36) {
                worker.submit_seek(SeekTarget::FrameIndex((ep % 10) as i64), ep);
            }

            let (done_tx, done_rx) = mpsc::channel();
            thread::spawn(move || {
                drop(worker);
                let _ = done_tx.send(());
            });
            done_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("DecoderWorker::drop deadlocked draining superseded_epochs on shutdown");
        }
    }
}
