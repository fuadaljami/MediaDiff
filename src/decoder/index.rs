//! Background packet indexer running on a dedicated `std::thread` with its own
//! read-only `AVFormatContextInput`.
//!
//! Rules enforced:
//! - Sets `AVDISCARD_ALL` on all non-video streams.
//! - Cleanly cancellable on file swap / drop via `Arc<AtomicBool>`.
//! - Never assigns a display `frame_index` to `AV_PKT_FLAG_DISCARD` packets, while
//!   still tracking their preceding keyframe seek position so seeking to Frame 0
//!   lands on the discarded pre-roll IDR.
//! - Tracks `prev_keyframe` alongside `curr_keyframe` so Open-GOP leading B-frames
//!   (`pts < curr_keyframe.pts`) seek to the previous keyframe.
//! - Sorts display entries strictly by presentation timestamp (`pts`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rsmpeg::avformat::AVFormatContextInput;
use rsmpeg::ffi;

use crate::decoder::{format_streams_mut, path_to_cstring, pts_to_ns};

/// Minimum wall-clock interval between progressive index snapshots after initial startup.
const PROGRESSIVE_PUBLISH_INTERVAL: Duration = Duration::from_millis(150);
/// Maximum wall-clock interval between progressive index snapshots on slow readers.
const PROGRESSIVE_PUBLISH_MAX_INTERVAL: Duration = Duration::from_secs(2);
/// Minimum new packet count required between progressive index snapshots after initial startup.
const PROGRESSIVE_PUBLISH_MIN_PACKET_DELTA: usize = 256;

/// Single indexed display-order frame entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameIndexEntry {
    /// 0-based display order index.
    pub frame_index: usize,
    /// Raw presentation timestamp in stream `time_base` units.
    pub pts: i64,
    /// Normalized integer nanoseconds relative to the first display frame's PTS.
    pub pts_ns: i64,
    /// Raw decode timestamp in stream `time_base` units (may be `AV_NOPTS_VALUE`).
    pub dts: i64,
    /// Seek timestamp (`min(kf.pts, kf.dts)`) of the keyframe required to decode this frame,
    /// including discarded pre-roll IDRs and previous keyframes for Open-GOP leading B-frames.
    pub seek_keyframe_ts: i64,
    /// Byte position of that keyframe (`-1` if unknown).
    pub seek_keyframe_pos: i64,
    /// Whether this packet itself is a keyframe.
    pub is_keyframe: bool,
    /// Compressed packet size in bytes.
    pub packet_size: usize,
    /// `true` when both packet PTS and DTS were `AV_NOPTS_VALUE` and `pts` is a synthetic counter.
    pub has_synthetic_pts: bool,
}

#[derive(Debug, Clone, Copy)]
struct KeyframePos {
    pts: i64,
    pos: i64,
    seek_ts: i64,
}

#[derive(Debug, Clone)]
struct RawEntry {
    pts: i64,
    dts: i64,
    decode_order: usize,
    seek_keyframe_ts: i64,
    seek_keyframe_pos: i64,
    is_keyframe: bool,
    packet_size: usize,
    has_synthetic_pts: bool,
}

/// Shared progressive index state protected by `Mutex + Condvar`.
pub struct IndexState {
    pub time_base: ffi::AVRational,
    pub entries: Vec<FrameIndexEntry>,
    /// Number of leading entries in `entries` guaranteed finalized (no future B-frame can
    /// insert ahead of them). Equals `entries.len()` when `is_complete == true`.
    pub safe_prefix_len: usize,
    /// Raw PTS of display frame 0 (set once `safe_prefix_len > 0` or `is_complete`).
    pub first_display_pts: Option<i64>,
    pub is_complete: bool,
    pub error: Option<String>,
}

impl IndexState {
    /// Looks up the display frame active at `target_pts_ns` (greatest `pts_ns <= target_pts_ns`).
    ///
    /// Returns `None` if no display frames exist.
    pub fn frame_at_pts_ns(&self, target_pts_ns: i64) -> Option<usize> {
        let len = if self.is_complete {
            self.entries.len()
        } else {
            self.safe_prefix_len
        };
        if len == 0 {
            return None;
        }
        let slice = &self.entries[..len];
        if target_pts_ns <= slice[0].pts_ns {
            return Some(0);
        }
        let pos = slice.partition_point(|e| e.pts_ns <= target_pts_ns);
        Some(pos.saturating_sub(1).min(len - 1))
    }

    /// Looks up the display frame whose `pts_ns` is nearest to `target_pts_ns`, using a
    /// deterministic tie-break (earlier frame index wins exact midpoint ties).
    ///
    /// Returns `None` if no finalized display frames exist.
    pub fn nearest_frame_at_pts_ns(&self, target_pts_ns: i64) -> Option<usize> {
        let len = if self.is_complete {
            self.entries.len()
        } else {
            self.safe_prefix_len
        };
        if len == 0 {
            return None;
        }
        let slice = &self.entries[..len];
        if target_pts_ns <= slice[0].pts_ns {
            return Some(0);
        }
        let pos = slice.partition_point(|e| e.pts_ns <= target_pts_ns);
        let lo = pos.saturating_sub(1).min(len - 1);
        if pos < len {
            let hi = pos;
            let dist_lo = target_pts_ns.abs_diff(slice[lo].pts_ns);
            let dist_hi = slice[hi].pts_ns.abs_diff(target_pts_ns);
            // Deterministic tie-break: earlier frame (`lo`) wins when distances are equal.
            if dist_lo <= dist_hi {
                Some(lo)
            } else {
                Some(hi)
            }
        } else {
            Some(lo)
        }
    }

    /// Estimated end timestamp (exclusive) in normalized nanoseconds.
    pub fn end_pts_ns(&self) -> Option<i64> {
        let last = self.entries.last()?;
        let avg_step = if self.entries.len() >= 2 {
            let prev = &self.entries[self.entries.len() - 2];
            (last.pts_ns - prev.pts_ns).max(1)
        } else {
            1
        };
        Some(last.pts_ns.saturating_add(avg_step))
    }
}

/// Outcome of waiting for the background indexer to reach a target frame or timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitFrameOutcome {
    Ready {
        entry: Option<FrameIndexEntry>,
        total_known: usize,
        is_complete: bool,
    },
    Interrupted,
}

/// Handle to a running (or completed) background packet indexer.
pub struct BackgroundIndexer {
    state: Arc<(Mutex<IndexState>, Condvar)>,
    cancel: Arc<AtomicBool>,
    pause_gate: Arc<(Mutex<bool>, Condvar)>,
    waiter_count: Arc<AtomicUsize>,
    handle: Option<JoinHandle<()>>,
}

impl BackgroundIndexer {
    /// Spawns a background packet indexer on its own `std::thread` with a separate read-only
    /// `AVFormatContextInput`.
    pub fn spawn(
        path: PathBuf,
        video_stream_index: usize,
        time_base: ffi::AVRational,
    ) -> Result<Self> {
        Self::spawn_with_pause(path, video_stream_index, time_base, false)
    }

    /// Spawns a background packet indexer, optionally paused before scanning packets
    /// (used for deterministic interruptibility tests).
    pub fn spawn_with_pause(
        path: PathBuf,
        video_stream_index: usize,
        time_base: ffi::AVRational,
        start_paused: bool,
    ) -> Result<Self> {
        Self::spawn_with_options(path, video_stream_index, time_base, start_paused, None)
    }

    /// Spawns a background packet indexer with an optional UI repaint wakeup callback
    /// invoked whenever progressive index snapshots or final completion are published.
    pub fn spawn_with_options(
        path: PathBuf,
        video_stream_index: usize,
        time_base: ffi::AVRational,
        start_paused: bool,
        on_update: Option<Arc<dyn Fn() + Send + Sync>>,
    ) -> Result<Self> {
        let state = Arc::new((
            Mutex::new(IndexState {
                time_base,
                entries: Vec::new(),
                safe_prefix_len: 0,
                first_display_pts: None,
                is_complete: false,
                error: None,
            }),
            Condvar::new(),
        ));
        let cancel = Arc::new(AtomicBool::new(false));
        let pause_gate = Arc::new((Mutex::new(start_paused), Condvar::new()));

        let state_bg = Arc::clone(&state);
        let cancel_bg = Arc::clone(&cancel);
        let pause_bg = Arc::clone(&pause_gate);

        let handle = thread::Builder::new()
            .name("mediadiff-indexer".into())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_indexer(
                        &path,
                        video_stream_index,
                        time_base,
                        &state_bg,
                        &cancel_bg,
                        &pause_bg,
                        on_update.as_deref(),
                    )
                }));
                let err_msg = match outcome {
                    Ok(Ok(())) => None,
                    Ok(Err(e)) => Some(format!("{e:#}")),
                    Err(payload) => Some(format!(
                        "background indexer panicked: {}",
                        panic_payload_to_string(payload)
                    )),
                };
                if let Some(msg) = err_msg {
                    let (lock, cv) = &*state_bg;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    st.error = Some(msg);
                    st.is_complete = true;
                    st.safe_prefix_len = st.entries.len();
                    cv.notify_all();
                    drop(st);
                    invoke_on_update(on_update.as_deref());
                }
            })
            .context("failed to spawn background indexer thread")?;

        Ok(Self {
            state,
            cancel,
            pause_gate,
            waiter_count: Arc::new(AtomicUsize::new(0)),
            handle: Some(handle),
        })
    }

    /// Number of threads currently blocked inside the indexer Condvar wait.
    pub fn waiter_count(&self) -> usize {
        self.waiter_count.load(Ordering::Acquire)
    }

    /// Wakes all threads currently waiting on the indexer Condvar (e.g., when a newer seek arrives).
    pub fn notify_waiters(&self) {
        let guard = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        drop(guard);
        self.state.1.notify_all();
    }

    /// Pauses or resumes packet scanning on the indexer thread (deterministic test gate).
    pub fn set_paused(&self, paused: bool) {
        let (lock, cv) = &*self.pause_gate;
        let mut p = lock.lock().unwrap_or_else(|e| e.into_inner());
        *p = paused;
        if !paused {
            cv.notify_all();
        }
    }

    /// Signals cancellation without blocking, waking both waiters and any paused indexer loop.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
        {
            let (lock, cv) = &*self.pause_gate;
            let mut p = lock.lock().unwrap_or_else(|e| e.into_inner());
            *p = false;
            cv.notify_all();
        }
        {
            let _guard = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        }
        self.state.1.notify_all();
    }

    /// Waits until the indexer has finalized at least `target_index + 1` entries, finished,
    /// or `is_interrupted()` becomes true.
    pub fn wait_for_frame_interruptible(
        &self,
        target_index: usize,
        is_interrupted: impl Fn() -> bool,
    ) -> Result<WaitFrameOutcome> {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if is_interrupted() || self.cancel.load(Ordering::Acquire) {
                return Ok(WaitFrameOutcome::Interrupted);
            }
            if let Some(ref err) = st.error {
                anyhow::bail!("background indexer failed: {err}");
            }
            if st.is_complete || st.safe_prefix_len > target_index {
                break;
            }
            self.waiter_count.fetch_add(1, Ordering::Release);
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
            self.waiter_count.fetch_sub(1, Ordering::Release);
        }
        let limit = if st.is_complete {
            st.entries.len()
        } else {
            st.safe_prefix_len
        };
        let entry = if target_index < limit {
            Some(st.entries[target_index])
        } else {
            None
        };
        Ok(WaitFrameOutcome::Ready {
            entry,
            total_known: st.entries.len(),
            is_complete: st.is_complete,
        })
    }

    /// Waits until the indexer has finalized at least `target_index + 1` entries, or finished.
    pub fn wait_for_frame(
        &self,
        target_index: usize,
    ) -> Result<(Option<FrameIndexEntry>, usize, bool)> {
        match self.wait_for_frame_interruptible(target_index, || false)? {
            WaitFrameOutcome::Ready {
                entry,
                total_known,
                is_complete,
            } => Ok((entry, total_known, is_complete)),
            WaitFrameOutcome::Interrupted => Ok((None, 0, false)),
        }
    }

    /// Waits until the indexer has indexed past `target_pts_ns`, finished, or `is_interrupted()`
    /// becomes true.
    pub fn wait_for_pts_ns_interruptible(
        &self,
        target_pts_ns: i64,
        is_interrupted: impl Fn() -> bool,
    ) -> Result<WaitFrameOutcome> {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if is_interrupted() || self.cancel.load(Ordering::Acquire) {
                return Ok(WaitFrameOutcome::Interrupted);
            }
            if let Some(ref err) = st.error {
                anyhow::bail!("background indexer failed: {err}");
            }
            let have_past_target = st.safe_prefix_len > 0
                && st.entries[st.safe_prefix_len - 1].pts_ns >= target_pts_ns;
            if st.is_complete || have_past_target {
                break;
            }
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        let idx = st.frame_at_pts_ns(target_pts_ns);
        let entry = idx.and_then(|i| st.entries.get(i).copied());
        Ok(WaitFrameOutcome::Ready {
            entry,
            total_known: st.entries.len(),
            is_complete: st.is_complete,
        })
    }

    /// Waits until the indexer has indexed past `target_pts_ns`, finished, or `is_interrupted()`
    /// becomes true, then returns the nearest frame by `pts_ns` (earlier frame wins exact ties).
    pub fn wait_for_nearest_pts_ns_interruptible(
        &self,
        target_pts_ns: i64,
        is_interrupted: impl Fn() -> bool,
    ) -> Result<WaitFrameOutcome> {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if is_interrupted() || self.cancel.load(Ordering::Acquire) {
                return Ok(WaitFrameOutcome::Interrupted);
            }
            if let Some(ref err) = st.error {
                anyhow::bail!("background indexer failed: {err}");
            }
            let have_past_target = st.safe_prefix_len > 0
                && st.entries[st.safe_prefix_len - 1].pts_ns >= target_pts_ns;
            if st.is_complete || have_past_target {
                break;
            }
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        let idx = st.nearest_frame_at_pts_ns(target_pts_ns);
        let entry = idx.and_then(|i| st.entries.get(i).copied());
        Ok(WaitFrameOutcome::Ready {
            entry,
            total_known: st.entries.len(),
            is_complete: st.is_complete,
        })
    }

    /// Waits until the indexer has indexed past `target_pts_ns` or finished completely.
    pub fn wait_for_pts_ns(&self, target_pts_ns: i64) -> Result<(Option<FrameIndexEntry>, usize, bool)> {
        match self.wait_for_pts_ns_interruptible(target_pts_ns, || false)? {
            WaitFrameOutcome::Ready {
                entry,
                total_known,
                is_complete,
            } => Ok((entry, total_known, is_complete)),
            WaitFrameOutcome::Interrupted => Ok((None, 0, false)),
        }
    }

    /// Waits until the entire file has been indexed and returns a snapshot of all entries.
    pub fn wait_until_complete(&self) -> Result<Vec<FrameIndexEntry>> {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !st.is_complete && !self.cancel.load(Ordering::Acquire) {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(ref err) = st.error {
            anyhow::bail!("background indexer failed: {err}");
        }
        Ok(st.entries.clone())
    }

    /// Returns the indexer's first display PTS once available (blocking until finalized).
    pub fn first_display_pts(&self) -> Result<Option<i64>> {
        let (lock, cv) = &*self.state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !st.is_complete
            && st.safe_prefix_len == 0
            && !self.cancel.load(Ordering::Acquire)
        {
            st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(ref err) = st.error {
            anyhow::bail!("background indexer failed: {err}");
        }
        Ok(st.first_display_pts)
    }

    /// Returns current total known frame count and whether indexing is complete.
    pub fn progress(&self) -> (usize, bool) {
        let st = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        (st.entries.len(), st.is_complete)
    }

    /// Returns the entry at `index` if already finalized, without blocking.
    pub fn try_get_entry(&self, index: usize) -> Option<FrameIndexEntry> {
        let st = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        let limit = if st.is_complete {
            st.entries.len()
        } else {
            st.safe_prefix_len
        };
        if index < limit {
            Some(st.entries[index])
        } else {
            None
        }
    }

    /// Returns the end PTS (in normalized ns) once indexing is complete.
    pub fn end_pts_ns_if_complete(&self) -> Option<i64> {
        let st = self.state.0.lock().unwrap_or_else(|e| e.into_inner());
        if st.is_complete {
            st.end_pts_ns()
        } else {
            None
        }
    }
}

impl Drop for BackgroundIndexer {
    fn drop(&mut self) {
        self.cancel();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn invoke_on_update(on_update: Option<&(dyn Fn() + Send + Sync)>) {
    if let Some(cb) = on_update {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(cb));
    }
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn compute_seek_ts(pts: i64, dts: i64) -> i64 {
    match (pts != ffi::AV_NOPTS_VALUE, dts != ffi::AV_NOPTS_VALUE) {
        (true, true) => pts.min(dts),
        (true, false) => pts,
        (false, true) => dts,
        (false, false) => 0,
    }
}

fn publish_snapshot(
    raw: &[RawEntry],
    time_base: ffi::AVRational,
    safe_pts_watermark: Option<i64>,
    is_complete: bool,
    state: &(Mutex<IndexState>, Condvar),
) -> usize {
    let mut sorted = raw.to_vec();
    sorted.sort_by(|a, b| a.pts.cmp(&b.pts).then_with(|| a.decode_order.cmp(&b.decode_order)));

    let first_pts = sorted.first().map(|e| e.pts);
    let entries: Vec<FrameIndexEntry> = sorted
        .iter()
        .enumerate()
        .map(|(idx, r)| {
            let delta = first_pts.map(|f| r.pts.saturating_sub(f)).unwrap_or(0);
            let pts_ns = pts_to_ns(delta, time_base).unwrap_or(0);
            FrameIndexEntry {
                frame_index: idx,
                pts: r.pts,
                pts_ns,
                dts: r.dts,
                seek_keyframe_ts: r.seek_keyframe_ts,
                seek_keyframe_pos: r.seek_keyframe_pos,
                is_keyframe: r.is_keyframe,
                packet_size: r.packet_size,
                has_synthetic_pts: r.has_synthetic_pts,
            }
        })
        .collect();

    let safe_prefix_len = if is_complete {
        entries.len()
    } else if let Some(wm) = safe_pts_watermark {
        entries.partition_point(|e| e.pts < wm)
    } else {
        0
    };

    let old_entries = {
        let (lock, cv) = state;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        let old = std::mem::replace(&mut st.entries, entries);
        st.safe_prefix_len = safe_prefix_len;
        if safe_prefix_len > 0 || is_complete {
            st.first_display_pts = first_pts;
        }
        st.is_complete = is_complete;
        cv.notify_all();
        old
    };
    drop(old_entries);
    safe_prefix_len
}

fn run_indexer(
    path: &Path,
    video_stream_index: usize,
    time_base: ffi::AVRational,
    state: &(Mutex<IndexState>, Condvar),
    cancel: &AtomicBool,
    pause_gate: &(Mutex<bool>, Condvar),
    on_update: Option<&(dyn Fn() + Send + Sync)>,
) -> Result<()> {
    {
        let (lock, cv) = pause_gate;
        let mut paused = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *paused && !cancel.load(Ordering::Acquire) {
            paused = cv.wait(paused).unwrap_or_else(|e| e.into_inner());
        }
    }
    if cancel.load(Ordering::Acquire) {
        let (lock, cv) = state;
        let _st = lock.lock().unwrap_or_else(|e| e.into_inner());
        cv.notify_all();
        return Ok(());
    }

    let c_path = path_to_cstring(path)?;
    let mut ictx = AVFormatContextInput::open(&c_path)
        .with_context(|| format!("indexer failed to open {}", path.display()))?;

    // Set AVDISCARD_ALL on every non-video stream so the demuxer skips audio/subtitles.
    for (idx, stream) in format_streams_mut(&mut ictx).iter_mut().enumerate() {
        if idx != video_stream_index {
            stream.set_discard(ffi::AVDISCARD_ALL);
        }
    }

    let mut raw: Vec<RawEntry> = Vec::new();
    let mut prev_kf: Option<KeyframePos> = None;
    let mut curr_kf: Option<KeyframePos> = None;
    let mut decode_order: usize = 0;
    let mut keyframes_seen: usize = 0;
    let mut fallback_pts_counter: i64 = 0;
    let mut last_publish_at: Option<Instant> = None;
    let mut last_publish_len: usize = 0;

    loop {
        if cancel.load(Ordering::Acquire) {
            break;
        }
        let Some(pkt) = ictx.read_packet().context("indexer av_read_frame error")? else {
            break;
        };
        if pkt.stream_index as usize != video_stream_index {
            continue;
        }

        let flags = pkt.flags as u32;
        let is_key = (flags & ffi::AV_PKT_FLAG_KEY) != 0;
        let is_discard = (flags & ffi::AV_PKT_FLAG_DISCARD) != 0;

        let (pkt_pts, has_synthetic_pts) = if pkt.pts != ffi::AV_NOPTS_VALUE {
            (pkt.pts, false)
        } else if pkt.dts != ffi::AV_NOPTS_VALUE {
            (pkt.dts, false)
        } else {
            let v = fallback_pts_counter;
            fallback_pts_counter += 1;
            (v, true)
        };
        let pkt_dts = pkt.dts;

        if is_key {
            let kf = KeyframePos {
                pts: pkt_pts,
                pos: pkt.pos,
                seek_ts: compute_seek_ts(pkt_pts, pkt_dts),
            };
            prev_kf = curr_kf;
            curr_kf = Some(kf);
            keyframes_seen += 1;

            // Publish progressive snapshot at GOP boundaries once >= 2 keyframes have passed
            // so waiters on early frames can wake up promptly, while throttling subsequent
            // updates to prevent O(N^2 log N) re-sorting and UI repaint storms on intra codecs.
            let should_publish = match last_publish_at {
                None => keyframes_seen >= 2 && raw.len() >= 16,
                Some(prev) => {
                    let elapsed = prev.elapsed();
                    let packet_delta = raw.len().saturating_sub(last_publish_len);
                    (packet_delta >= PROGRESSIVE_PUBLISH_MIN_PACKET_DELTA
                        && elapsed >= PROGRESSIVE_PUBLISH_INTERVAL)
                        || elapsed >= PROGRESSIVE_PUBLISH_MAX_INTERVAL
                }
            };
            if should_publish {
                let watermark = prev_kf.map(|k| k.pts);
                let safe_prefix_len = publish_snapshot(&raw, time_base, watermark, false, state);
                if safe_prefix_len > 0 {
                    last_publish_at = Some(Instant::now());
                    last_publish_len = raw.len();
                }
                invoke_on_update(on_update);
            }
        }

        // Do NOT assign a display frame_index to AV_PKT_FLAG_DISCARD packets,
        // even though we recorded their keyframe above!
        if is_discard {
            decode_order += 1;
            continue;
        }

        // Choose the keyframe needed to decode this frame:
        // - If this is a non-keyframe whose PTS precedes the latest keyframe (Open-GOP
        //   leading B-frame), seek to `prev_kf`.
        // - Otherwise seek to `curr_kf` (which may be a discarded pre-roll IDR!).
        let chosen_kf = match (curr_kf, prev_kf) {
            (Some(curr), Some(prev))
                if !is_key && curr.pts != ffi::AV_NOPTS_VALUE && pkt_pts < curr.pts =>
            {
                prev
            }
            (Some(curr), _) => curr,
            (None, Some(prev)) => prev,
            (None, None) => KeyframePos {
                pts: pkt_pts,
                pos: pkt.pos,
                seek_ts: compute_seek_ts(pkt_pts, pkt_dts),
            },
        };

        raw.push(RawEntry {
            pts: pkt_pts,
            dts: pkt_dts,
            decode_order,
            seek_keyframe_ts: chosen_kf.seek_ts,
            seek_keyframe_pos: chosen_kf.pos,
            is_keyframe: is_key,
            packet_size: pkt.size.max(0) as usize,
            has_synthetic_pts,
        });
        decode_order += 1;
    }

    if cancel.load(Ordering::Acquire) {
        return Ok(());
    }

    let _ = publish_snapshot(&raw, time_base, None, true, state);
    invoke_on_update(on_update);
    Ok(())
}
