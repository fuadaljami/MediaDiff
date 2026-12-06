//! Dual-video `eframe` GPU comparison viewer (`MediaDiffApp`).
//!
//! Connects Milestone 1's non-blocking [`DecoderWorker`] / [`SyncCoordinator`] to the two-pass
//! `eframe::wgpu` renderer, pure-Rust PTS [`PlaybackPacer`], all 6 v0.1 comparison modes,
//! independent per-stream color overrides, Dual CPU Cursor Pixel Probe, `rfd` async file pickers,
//! Windows Explorer drag-and-drop, and the off-thread in-app Media Info Diff bottom panel.

pub mod file_dialog;
pub mod info_panel;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;
use eframe::egui_wgpu;
use eframe::wgpu;

use crate::decoder::sync::{SyncCoordinator, SyncMode, next_sync_epoch};
use crate::decoder::types::{DecodedFrame, FramePlanes};
use crate::decoder::worker::{DecoderWorker, EpochResult, SeekTarget, WorkerEvent};
use crate::renderer::color::{
    ColorMatrix, ColorOverride, ColorRange, ResolvedColorParams, chroma_location_name,
    diff_color_space_mismatch_warning, resolve_color_params_for_frame,
};
use crate::renderer::pipeline::{
    CompareMode, ComposeParams, ComposeShaderMode, DiffVisualMode, RendererResources,
    SamplingMode, StreamColorConfig, StreamId, StreamPaintInput, VideoPaintCallback,
};
use crate::renderer::probe::{DualPixelProbeResult, PixelProbeResult, probe_dual_at_screen_pt};
use crate::renderer::transform::{
    DisplayOrientation, DualViewportTransform, FrameGeometry, ViewportPixels,
};

use self::file_dialog::FileDialogManager;
use self::info_panel::MediaInfoPanelState;

const MIN_ZOOM: f64 = 0.05;
const MAX_ZOOM: f64 = 64.0;
const CANVAS_BG_COLOR: [f32; 4] = [0.09, 0.095, 0.11, 1.0];
const DEFAULT_FRAME_DURATION_NS: i64 = 41_666_667; // 24 fps fallback

/// Action requested by [`PlaybackPacer::poll_action`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacerAction {
    /// Paused or an `Advance` command is already in flight.
    Idle,
    /// Next frame is due now: submit one sequential `Advance`.
    SubmitAdvance,
    /// Wait this duration before polling again (schedule `request_repaint_after`).
    Wait(Duration),
}

/// Pure-Rust PTS playback pacer driven by an injected monotonic nanosecond clock.
///
/// Enforces at most one in-flight sequential `Advance` so frames are never silently
/// dropped/skipped; if decode falls behind by more than one frame interval, marks
/// `decode_limited` and re-anchors the clock to the delivered frame's PTS.
#[derive(Debug, Clone)]
pub struct PlaybackPacer {
    playing: bool,
    anchor_clock_ns: u64,
    anchor_pts_ns: i64,
    in_flight_epoch: Option<u64>,
    decode_limited: bool,
    on_time_streak: u32,
}

impl Default for PlaybackPacer {
    fn default() -> Self {
        Self::new()
    }
}

impl PlaybackPacer {
    pub const fn new() -> Self {
        Self {
            playing: false,
            anchor_clock_ns: 0,
            anchor_pts_ns: 0,
            in_flight_epoch: None,
            decode_limited: false,
            on_time_streak: 0,
        }
    }

    pub const fn is_playing(&self) -> bool {
        self.playing
    }

    pub const fn is_decode_limited(&self) -> bool {
        self.decode_limited
    }

    pub const fn in_flight_epoch(&self) -> Option<u64> {
        self.in_flight_epoch
    }

    /// Starts (or re-anchors) playback from `current_pts_ns` at monotonic time `now_ns`.
    pub fn start(&mut self, now_ns: u64, current_pts_ns: i64) {
        self.playing = true;
        self.anchor_clock_ns = now_ns;
        self.anchor_pts_ns = current_pts_ns;
        self.in_flight_epoch = None;
        self.decode_limited = false;
        self.on_time_streak = 0;
    }

    /// Pauses playback and clears any in-flight advance expectation.
    pub fn pause(&mut self) {
        self.playing = false;
        self.in_flight_epoch = None;
        self.decode_limited = false;
        self.on_time_streak = 0;
    }

    /// Evaluates whether the next frame (with presentation timestamp `next_frame_pts_ns`)
    /// is due now or requires sleeping until its presentation deadline.
    pub fn poll_action(&self, now_ns: u64, next_frame_pts_ns: i64) -> PacerAction {
        if !self.playing || self.in_flight_epoch.is_some() {
            return PacerAction::Idle;
        }
        let target_delta_ns = (next_frame_pts_ns.saturating_sub(self.anchor_pts_ns)).max(0) as u64;
        let elapsed_ns = now_ns.saturating_sub(self.anchor_clock_ns);
        if elapsed_ns >= target_delta_ns {
            PacerAction::SubmitAdvance
        } else {
            PacerAction::Wait(Duration::from_nanos(target_delta_ns - elapsed_ns))
        }
    }

    /// Records that a sequential `Advance` with `epoch` is now in flight.
    pub fn mark_advance_submitted(&mut self, epoch: u64) {
        self.in_flight_epoch = Some(epoch);
    }

    /// Processes a delivered frame at monotonic time `now_ns`.
    pub fn on_frame_delivered(
        &mut self,
        now_ns: u64,
        epoch: u64,
        frame_pts_ns: i64,
        frame_duration_ns: i64,
    ) {
        if self.in_flight_epoch == Some(epoch) {
            self.in_flight_epoch = None;
        }
        if !self.playing {
            return;
        }

        let target_delta_ns = (frame_pts_ns.saturating_sub(self.anchor_pts_ns)).max(0) as u64;
        let elapsed_ns = now_ns.saturating_sub(self.anchor_clock_ns);
        let late_ns = elapsed_ns.saturating_sub(target_delta_ns);
        let lag_threshold_ns = frame_duration_ns.max(16_000_000) as u64;

        if late_ns > lag_threshold_ns {
            self.decode_limited = true;
            self.on_time_streak = 0;
            self.anchor_clock_ns = now_ns;
            self.anchor_pts_ns = frame_pts_ns;
        } else {
            self.on_time_streak = self.on_time_streak.saturating_add(1);
            if self.on_time_streak >= 8 {
                self.decode_limited = false;
            }
        }
    }

    /// Stops playback cleanly when EOF (`EpochResult::OutOfBounds`) is reached.
    pub fn on_eof(&mut self) {
        self.pause();
    }
}

/// Unified frame counter string shared identically between the Inspector and bottom transport bar.
pub fn format_frame_counter(cur_idx: usize, indexed_total: usize, index_complete: bool) -> String {
    if indexed_total == 0 {
        if index_complete {
            "0 / 0".to_string()
        } else {
            format!("{cur_idx} / 0+ (idx...)")
        }
    } else if !index_complete {
        format!("{cur_idx} / {indexed_total}+ (idx...)")
    } else if indexed_total == 1 {
        format!("{cur_idx} / 1 (still)")
    } else {
        format!("{cur_idx} / {indexed_total} (0..{})", indexed_total - 1)
    }
}

struct StreamSlot {
    path: Option<PathBuf>,
    current_frame: Option<Arc<DecodedFrame>>,
    out_of_bounds: bool,
    oob_requested_index: Option<i64>,
    oob_total_frames: usize,
    worker_error: Option<String>,
    gpu_error_slot: Arc<Mutex<Option<String>>>,
    color_config: StreamColorConfig,
}

impl StreamSlot {
    fn empty() -> Self {
        Self {
            path: None,
            current_frame: None,
            out_of_bounds: false,
            oob_requested_index: None,
            oob_total_frames: 0,
            worker_error: None,
            gpu_error_slot: Arc::new(Mutex::new(None)),
            color_config: StreamColorConfig {
                override_cfg: ColorOverride::default(),
                version: 1,
            },
        }
    }

    fn clear_runtime_state(&mut self) {
        self.current_frame = None;
        self.out_of_bounds = false;
        self.oob_requested_index = None;
        self.oob_total_frames = 0;
        self.worker_error = None;
        if let Ok(mut err) = self.gpu_error_slot.lock() {
            *err = None;
        }
    }

    fn display_name(&self) -> String {
        self.path
            .as_ref()
            .map(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.display().to_string())
            })
            .unwrap_or_else(|| "(none)".to_string())
    }

    fn oob_badge_text(&self, label: &str) -> String {
        let held = self
            .current_frame
            .as_ref()
            .map(|f| format!("held #{}", f.frame_index))
            .unwrap_or_else(|| "no frame".to_string());
        if self.oob_requested_index.is_some_and(|r| r < 0) {
            format!("{label}: OUT OF BOUNDS (< 0, {held})")
        } else {
            format!("{label}: EOF / OUT OF BOUNDS ({held})")
        }
    }
}

enum DecoderSession {
    Empty,
    SingleA { worker: DecoderWorker },
    SingleB { worker: DecoderWorker },
    Dual(Box<SyncCoordinator>),
}

impl DecoderSession {
    fn worker_a(&self) -> Option<&DecoderWorker> {
        match self {
            Self::SingleA { worker, .. } => Some(worker),
            Self::Dual(coord) => Some(coord.stream_a()),
            Self::Empty | Self::SingleB { .. } => None,
        }
    }

    fn worker_b(&self) -> Option<&DecoderWorker> {
        match self {
            Self::SingleB { worker, .. } => Some(worker),
            Self::Dual(coord) => Some(coord.stream_b()),
            Self::Empty | Self::SingleA { .. } => None,
        }
    }

    fn is_dual(&self) -> bool {
        matches!(self, Self::Dual(_))
    }

    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }
}

#[derive(Default)]
struct PendingDualEpoch {
    a: Option<EpochResult>,
    b: Option<EpochResult>,
    needs_pts_follow: bool,
}

/// Coordinates monotonic sync epochs, validity barriers across swap/reload/slot replacement,
/// latest-epoch gating for deferred PTS-follow seeks, and pruning of stale pending pairs.
#[derive(Default)]
struct EpochTracker {
    pending_dual: BTreeMap<u64, PendingDualEpoch>,
    min_valid_epoch: u64,
    latest_issued_epoch: u64,
    last_committed_epoch: u64,
}

impl EpochTracker {
    fn invalidate_in_flight(&mut self) {
        let barrier = next_sync_epoch();
        self.pending_dual.clear();
        self.min_valid_epoch = barrier;
        self.latest_issued_epoch = barrier;
        self.last_committed_epoch = barrier;
    }

    fn record_single_epoch(&mut self, epoch: u64) {
        self.latest_issued_epoch = epoch;
    }

    fn record_dual_epoch(&mut self, epoch: u64, needs_pts_follow: bool) {
        self.latest_issued_epoch = epoch;
        self.pending_dual.insert(
            epoch,
            PendingDualEpoch {
                a: None,
                b: None,
                needs_pts_follow,
            },
        );
    }

    fn accept_single_epoch(&self, epoch: u64) -> bool {
        epoch >= self.min_valid_epoch
    }

    /// Ingests an incoming Stream A dual-stream reply.
    /// Returns `true` iff the caller must dispatch `follow_b_with_pts` for `epoch`
    /// (strictly gated on `epoch == latest_issued_epoch`).
    fn ingest_dual_a(&mut self, epoch: u64, result: EpochResult) -> bool {
        if epoch < self.min_valid_epoch || epoch <= self.last_committed_epoch {
            return false;
        }
        let Some(entry) = self.pending_dual.get_mut(&epoch) else {
            return false;
        };
        let mut should_follow_b = false;
        if entry.needs_pts_follow {
            entry.needs_pts_follow = false;
            if epoch != self.latest_issued_epoch {
                entry.b = Some(EpochResult::Superseded);
            } else {
                match &result {
                    EpochResult::Frame(_) | EpochResult::OutOfBounds { .. } => {
                        should_follow_b = true;
                    }
                    EpochResult::Superseded => {
                        entry.b = Some(EpochResult::Superseded);
                    }
                    EpochResult::Error(msg) => {
                        entry.b = Some(EpochResult::Error(msg.clone()));
                    }
                }
            }
        }
        entry.a = Some(result);
        should_follow_b
    }

    fn ingest_dual_b(&mut self, epoch: u64, result: EpochResult) {
        if epoch < self.min_valid_epoch || epoch <= self.last_committed_epoch {
            return;
        }
        let Some(entry) = self.pending_dual.get_mut(&epoch) else {
            return;
        };
        entry.b = Some(result);
    }

    fn take_ready_dual_pairs(&mut self) -> Vec<(u64, EpochResult, EpochResult)> {
        let ready_epochs: Vec<u64> = self
            .pending_dual
            .iter()
            .filter_map(|(&ep, pair)| {
                if pair.a.is_some() && pair.b.is_some() {
                    Some(ep)
                } else {
                    None
                }
            })
            .collect();

        let mut out = Vec::with_capacity(ready_epochs.len());
        for ep in ready_epochs {
            if let Some(pair) = self.pending_dual.remove(&ep)
                && let (Some(ra), Some(rb)) = (pair.a, pair.b)
            {
                out.push((ep, ra, rb));
            }
        }
        out
    }

    fn commit_dual_epoch(&mut self, epoch: u64) {
        self.last_committed_epoch = epoch;
        self.pending_dual
            .retain(|&ep, _| ep > self.last_committed_epoch);
    }
}

/// Complete Milestone 3 single- and dual-video GPU comparison application.
pub struct MediaDiffApp {
    session: DecoderSession,
    slot_a: StreamSlot,
    slot_b: StreamSlot,
    target_format: wgpu::TextureFormat,

    sync_mode: SyncMode,
    frame_offset: i64,
    master_frame: i64,
    epochs: EpochTracker,

    start_instant: Instant,
    pacer: PlaybackPacer,

    compare_mode: CompareMode,
    flicker_show_b: bool,
    split_pos: f32,
    dragging_split: bool,
    diff_boost: f32,
    /// Diff threshold expressed in 8-bit LSB units (`0..=64`), normalized as `/ 255.0` for GPU.
    diff_threshold_lsb: f32,
    diff_vis_mode: DiffVisualMode,
    onion_opacity: f32,
    sampling: SamplingMode,

    fit_mode: bool,
    zoom: f64,
    pan_px: [f64; 2],
    last_probe: DualPixelProbeResult,

    file_dialog: FileDialogManager,
    info_panel: MediaInfoPanelState,
    /// When both slots are occupied and 1 file is dropped, prompts "Replace A / Replace B".
    pending_drop_path: Option<PathBuf>,
    last_dir: Option<PathBuf>,
}

impl MediaDiffApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        file_a: Option<PathBuf>,
        file_b: Option<PathBuf>,
    ) -> Self {
        let target_format = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| rs.target_format)
            .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);

        let initial_dir = file_a
            .as_ref()
            .or(file_b.as_ref())
            .and_then(|p| p.parent().map(Path::to_path_buf));

        let mut app = Self {
            session: DecoderSession::Empty,
            slot_a: StreamSlot::empty(),
            slot_b: StreamSlot::empty(),
            target_format,
            sync_mode: SyncMode::FrameIndex,
            frame_offset: 0,
            master_frame: 0,
            epochs: EpochTracker::default(),
            start_instant: Instant::now(),
            pacer: PlaybackPacer::new(),
            compare_mode: CompareMode::SplitWipe,
            flicker_show_b: false,
            split_pos: 0.5,
            dragging_split: false,
            diff_boost: 4.0,
            diff_threshold_lsb: 0.0,
            diff_vis_mode: DiffVisualMode::Standard,
            onion_opacity: 0.5,
            sampling: SamplingMode::Auto,
            fit_mode: true,
            zoom: 1.0,
            pan_px: [0.0, 0.0],
            last_probe: DualPixelProbeResult {
                a: None,
                b: None,
                delta: None,
            },
            file_dialog: FileDialogManager::new(),
            info_panel: MediaInfoPanelState::new(),
            pending_drop_path: None,
            last_dir: initial_dir,
        };

        if let Some(pa) = file_a {
            app.slot_a.path = Some(pa);
        }
        if let Some(pb) = file_b {
            app.slot_b.path = Some(pb);
        }
        if app.slot_a.path.is_some() || app.slot_b.path.is_some() {
            app.reopen_all(&cc.egui_ctx, 0);
        }
        app
    }

    fn now_ns(&self) -> u64 {
        self.start_instant.elapsed().as_nanos() as u64
    }

    fn make_wakeup(ctx: &egui::Context) -> Arc<dyn Fn() + Send + Sync> {
        let ctx_clone = ctx.clone();
        Arc::new(move || {
            ctx_clone.request_repaint();
        })
    }

    fn update_window_title(&self, ctx: &egui::Context) {
        let title = match (&self.slot_a.path, &self.slot_b.path) {
            (Some(_), Some(_)) => {
                format!(
                    "MediaDiff — {} vs {}",
                    self.slot_a.display_name(),
                    self.slot_b.display_name()
                )
            }
            (Some(_), None) => format!("MediaDiff — {}", self.slot_a.display_name()),
            (None, Some(_)) => format!("MediaDiff — {}", self.slot_b.display_name()),
            (None, None) => "MediaDiff".to_string(),
        };
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(title));
    }

    fn reset_epoch_tracking(&mut self) {
        self.epochs.invalidate_in_flight();
        self.pacer.pause();
    }

    fn clear_gpu_streams(frame: &eframe::Frame) {
        if let Some(rs) = frame.wgpu_render_state() {
            let mut renderer = rs.renderer.write();
            if let Some(resources) = renderer.callback_resources.get_mut::<RendererResources>() {
                resources.clear_stream(&rs.device, StreamId::A);
                resources.clear_stream(&rs.device, StreamId::B);
            }
        }
    }

    /// Opens/reopens all configured file slots from disk while preserving sync/view state.
    fn reopen_all(&mut self, ctx: &egui::Context, target_master: i64) {
        self.reset_epoch_tracking();
        self.session = DecoderSession::Empty;
        self.slot_a.clear_runtime_state();
        self.slot_b.clear_runtime_state();
        self.master_frame = target_master;

        let wakeup = Self::make_wakeup(ctx);
        let worker_a = self.slot_a.path.as_ref().and_then(|p| {
            match DecoderWorker::spawn_with_wakeup(p, Some(Arc::clone(&wakeup))) {
                Ok(w) => Some(w),
                Err(e) => {
                    self.slot_a.worker_error =
                        Some(format!("Failed to open {}: {e:#}", p.display()));
                    None
                }
            }
        });
        let worker_b = self.slot_b.path.as_ref().and_then(|p| {
            match DecoderWorker::spawn_with_wakeup(p, Some(Arc::clone(&wakeup))) {
                Ok(w) => Some(w),
                Err(e) => {
                    self.slot_b.worker_error =
                        Some(format!("Failed to open {}: {e:#}", p.display()));
                    None
                }
            }
        });

        self.session = match (worker_a, worker_b) {
            (Some(wa), Some(wb)) => {
                let mut coord = SyncCoordinator::from_workers(wa, wb);
                coord.set_sync_mode(self.sync_mode);
                coord.set_frame_offset(self.frame_offset);
                coord.set_master_frame(Some(target_master));
                DecoderSession::Dual(Box::new(coord))
            }
            (Some(wa), None) => DecoderSession::SingleA { worker: wa },
            (None, Some(wb)) => DecoderSession::SingleB { worker: wb },
            (None, None) => DecoderSession::Empty,
        };

        self.info_panel
            .refresh(ctx, self.slot_a.path.clone(), self.slot_b.path.clone());
        self.update_window_title(ctx);
        if !self.session.is_empty() {
            self.seek_to_master(target_master);
        }
    }

    /// Loads `path` into `slot` without unnecessarily reopening the untouched sibling slot.
    fn load_into_slot(&mut self, ctx: &egui::Context, slot: StreamId, path: PathBuf) {
        if let Some(parent) = path.parent() {
            self.last_dir = Some(parent.to_path_buf());
        }

        let target_master = if self.session.is_empty() {
            0
        } else {
            self.master_frame
        };
        let was_empty = self.session.is_empty();

        self.reset_epoch_tracking();
        let wakeup = Self::make_wakeup(ctx);
        let new_worker = match DecoderWorker::spawn_with_wakeup(&path, Some(wakeup)) {
            Ok(w) => Some(w),
            Err(e) => {
                let target_slot = match slot {
                    StreamId::A => &mut self.slot_a,
                    StreamId::B => &mut self.slot_b,
                };
                target_slot.path = Some(path.clone());
                target_slot.clear_runtime_state();
                target_slot.worker_error =
                    Some(format!("Failed to open {}: {e:#}", path.display()));
                None
            }
        };

        let old_session = std::mem::replace(&mut self.session, DecoderSession::Empty);
        let (existing_a, existing_b) = match old_session {
            DecoderSession::Empty => (None, None),
            DecoderSession::SingleA { worker, .. } => (Some(worker), None),
            DecoderSession::SingleB { worker, .. } => (None, Some(worker)),
            DecoderSession::Dual(coord) => {
                let (wa, wb) = coord.into_workers();
                (Some(wa), Some(wb))
            }
        };

        let (wa, wb) = match slot {
            StreamId::A => {
                self.slot_a.path = Some(path);
                if new_worker.is_some() {
                    self.slot_a.clear_runtime_state();
                }
                (new_worker, existing_b)
            }
            StreamId::B => {
                self.slot_b.path = Some(path);
                if new_worker.is_some() {
                    self.slot_b.clear_runtime_state();
                }
                (existing_a, new_worker)
            }
        };

        self.session = match (wa, wb) {
            (Some(a), Some(b)) => {
                let mut coord = SyncCoordinator::from_workers(a, b);
                coord.set_sync_mode(self.sync_mode);
                coord.set_frame_offset(self.frame_offset);
                coord.set_master_frame(Some(target_master));
                DecoderSession::Dual(Box::new(coord))
            }
            (Some(a), None) => DecoderSession::SingleA { worker: a },
            (None, Some(b)) => DecoderSession::SingleB { worker: b },
            (None, None) => DecoderSession::Empty,
        };

        if was_empty {
            self.fit_mode = true;
            self.pan_px = [0.0, 0.0];
        }

        self.info_panel
            .refresh(ctx, self.slot_a.path.clone(), self.slot_b.path.clone());
        self.update_window_title(ctx);
        if !self.session.is_empty() {
            self.seek_to_master(target_master);
        }
    }

    fn reload(&mut self, ctx: &egui::Context) {
        if self.slot_a.path.is_none() && self.slot_b.path.is_none() {
            return;
        }
        let target = self.master_frame;
        self.reopen_all(ctx, target);
    }

    /// Swaps Stream A ↔ Stream B while preserving the exact same frame pair on screen
    /// (`new_master = old_b`, `new_offset = -old_offset`) so two swaps restore the original state.
    fn swap_streams(&mut self, ctx: &egui::Context) {
        if self.slot_a.path.is_none() && self.slot_b.path.is_none() {
            return;
        }
        self.reset_epoch_tracking();

        let current_b_logical = if self.slot_b.out_of_bounds {
            self.slot_b.oob_requested_index
        } else {
            self.slot_b
                .current_frame
                .as_ref()
                .map(|f| f.frame_index as i64)
        };

        std::mem::swap(&mut self.slot_a, &mut self.slot_b);
        // Bump color versions on both slots so Pass 1 never risks stale state after swap.
        self.slot_a.color_config.version = self.slot_a.color_config.version.wrapping_add(1);
        self.slot_b.color_config.version = self.slot_b.color_config.version.wrapping_add(1);

        let old_session = std::mem::replace(&mut self.session, DecoderSession::Empty);
        self.session = match old_session {
            DecoderSession::Empty => DecoderSession::Empty,
            DecoderSession::SingleA { worker } => DecoderSession::SingleB { worker },
            DecoderSession::SingleB { worker } => DecoderSession::SingleA { worker },
            DecoderSession::Dual(mut coord) => {
                let new_master = coord.swap_streams(current_b_logical);
                self.master_frame = new_master;
                self.frame_offset = coord.frame_offset();
                DecoderSession::Dual(coord)
            }
        };

        self.info_panel.on_swap();
        self.update_window_title(ctx);
        ctx.request_repaint();
    }

    fn seek_to_master(&mut self, target: i64) {
        self.pacer.pause();
        self.master_frame = target;
        match &mut self.session {
            DecoderSession::Empty => {}
            DecoderSession::SingleA { worker } | DecoderSession::SingleB { worker } => {
                let ep = next_sync_epoch();
                self.epochs.record_single_epoch(ep);
                let clamped = target.max(0);
                self.master_frame = clamped;
                worker.submit_seek(SeekTarget::FrameIndex(clamped), ep);
            }
            DecoderSession::Dual(coord) => {
                coord.set_sync_mode(self.sync_mode);
                coord.set_frame_offset(self.frame_offset);
                let (ep, needs_pts_follow) = coord.seek_frame_nonblocking(target);
                self.epochs.record_dual_epoch(ep, needs_pts_follow);
            }
        }
    }

    fn step_forward(&mut self) {
        self.pacer.pause();
        let _ = self.submit_step_forward();
    }

    fn submit_step_forward(&mut self) -> Option<u64> {
        let cur_frame = match &self.session {
            DecoderSession::Dual(_) => self.master_frame,
            DecoderSession::SingleA { .. } => self
                .slot_a
                .current_frame
                .as_ref()
                .map(|f| f.frame_index as i64)
                .unwrap_or(self.master_frame),
            DecoderSession::SingleB { .. } => self
                .slot_b
                .current_frame
                .as_ref()
                .map(|f| f.frame_index as i64)
                .unwrap_or(self.master_frame),
            DecoderSession::Empty => return None,
        };
        let (total, complete) = self.timeline_bounds();
        if complete && total > 0 && cur_frame >= (total as i64 - 1) {
            self.pacer.pause();
            return None;
        }

        match &mut self.session {
            DecoderSession::Empty => None,
            DecoderSession::SingleA { worker } | DecoderSession::SingleB { worker } => {
                let ep = next_sync_epoch();
                self.epochs.record_single_epoch(ep);
                worker.submit_advance(ep);
                Some(ep)
            }
            DecoderSession::Dual(coord) => {
                coord.set_sync_mode(self.sync_mode);
                coord.set_frame_offset(self.frame_offset);
                let (ep, needs_pts_follow) = coord
                    .step_forward_nonblocking(self.slot_a.out_of_bounds, self.slot_b.out_of_bounds);
                if let Some(m) = coord.master_frame() {
                    self.master_frame = m;
                }
                self.epochs.record_dual_epoch(ep, needs_pts_follow);
                Some(ep)
            }
        }
    }

    fn step_backward(&mut self) {
        let cur = match &self.session {
            DecoderSession::Dual(_) => self.master_frame,
            DecoderSession::SingleA { .. } => self
                .slot_a
                .current_frame
                .as_ref()
                .map(|f| f.frame_index as i64)
                .unwrap_or(self.master_frame),
            DecoderSession::SingleB { .. } => self
                .slot_b
                .current_frame
                .as_ref()
                .map(|f| f.frame_index as i64)
                .unwrap_or(self.master_frame),
            DecoderSession::Empty => return,
        };
        self.seek_to_master((cur - 1).max(0));
    }

    fn adjust_offset(&mut self, delta: i64) {
        if !self.session.is_dual() {
            return;
        }
        self.frame_offset = self.frame_offset.saturating_add(delta);
        self.seek_to_master(self.master_frame);
    }

    fn set_offset(&mut self, offset: i64) {
        if !self.session.is_dual() {
            return;
        }
        if self.frame_offset != offset {
            self.frame_offset = offset;
            self.seek_to_master(self.master_frame);
        }
    }

    fn set_sync_mode(&mut self, mode: SyncMode) {
        if self.sync_mode != mode {
            self.sync_mode = mode;
            if self.session.is_dual() {
                self.seek_to_master(self.master_frame);
            }
        }
    }

    fn pacing_uses_b(&self) -> bool {
        self.session.is_dual()
            && self.sync_mode == SyncMode::FrameIndex
            && self.slot_a.out_of_bounds
            && !self.slot_b.out_of_bounds
    }

    fn master_frame_ref(&self) -> Option<&Arc<DecodedFrame>> {
        match &self.session {
            DecoderSession::SingleA { .. } => self.slot_a.current_frame.as_ref(),
            DecoderSession::SingleB { .. } => self.slot_b.current_frame.as_ref(),
            DecoderSession::Dual(_) => {
                if self.pacing_uses_b() {
                    self.slot_b.current_frame.as_ref()
                } else {
                    self.slot_a.current_frame.as_ref()
                }
            }
            DecoderSession::Empty => None,
        }
    }

    fn master_worker(&self) -> Option<&DecoderWorker> {
        match &self.session {
            DecoderSession::SingleA { worker } => Some(worker),
            DecoderSession::SingleB { worker } => Some(worker),
            DecoderSession::Dual(coord) => {
                if self.pacing_uses_b() {
                    Some(coord.stream_b())
                } else {
                    Some(coord.stream_a())
                }
            }
            DecoderSession::Empty => None,
        }
    }

    fn timeline_bounds(&self) -> (usize, bool) {
        match &self.session {
            DecoderSession::Empty => (0, true),
            DecoderSession::SingleA { worker, .. } | DecoderSession::SingleB { worker, .. } => {
                worker.indexer_progress()
            }
            DecoderSession::Dual(coord) => {
                let (ta, ca) = coord.stream_a().indexer_progress();
                let (tb, cb) = coord.stream_b().indexer_progress();
                (ta.max(tb), ca && cb)
            }
        }
    }

    fn toggle_play(&mut self) {
        if self.pacer.is_playing() {
            self.pacer.pause();
            return;
        }
        let Some(frame) = self.master_frame_ref() else {
            return;
        };
        let cur_pts = frame.pts_ns;
        let cur_idx = self.master_frame.max(0) as usize;
        let (total, complete) = self.timeline_bounds();

        let restart_from_zero = complete && total > 1 && cur_idx + 1 >= total;
        if restart_from_zero {
            self.seek_to_master(0);
            self.pacer.start(self.now_ns(), 0);
            return;
        }
        self.pacer.start(self.now_ns(), cur_pts);
    }

    fn estimated_frame_duration_for(
        frame: Option<&Arc<DecodedFrame>>,
        worker: Option<&DecoderWorker>,
    ) -> i64 {
        if let Some(f) = frame {
            if let Some(d) = f.duration_ns
                && d > 0
            {
                return d;
            }
            if let Some(w) = worker
                && let Some(next_entry) = w.try_frame_entry(f.frame_index + 1)
            {
                let delta = next_entry.pts_ns - f.pts_ns;
                if delta > 0 {
                    return delta;
                }
            }
        }
        if let Some(w) = worker
            && let Some((num, den)) = w.stream_info().avg_frame_rate
            && num > 0
            && den > 0
        {
            return ((i128::from(den) * 1_000_000_000) / i128::from(num)) as i64;
        }
        DEFAULT_FRAME_DURATION_NS
    }

    fn estimated_frame_duration_ns(&self) -> i64 {
        Self::estimated_frame_duration_for(self.master_frame_ref(), self.master_worker())
    }

    fn next_frame_due_pts_ns(&self) -> i64 {
        let Some(f) = self.master_frame_ref() else {
            return 0;
        };
        if let Some(worker) = self.master_worker()
            && let Some(next_entry) = worker.try_frame_entry(f.frame_index + 1)
        {
            return next_entry.pts_ns;
        }
        f.pts_ns.saturating_add(self.estimated_frame_duration_ns())
    }

    fn drain_worker_events(&mut self) {
        let now_ns = self.now_ns();
        let fallback_dur = self.estimated_frame_duration_ns();
        let sync_mode = self.sync_mode;

        match &mut self.session {
            DecoderSession::Empty => {}
            DecoderSession::SingleA { worker } => {
                let mut events = Vec::new();
                while let Some(ev) = worker.try_recv_event() {
                    events.push(ev);
                }
                for WorkerEvent::EpochCompleted { epoch, result } in events {
                    if !self.epochs.accept_single_epoch(epoch) {
                        continue;
                    }
                    Self::apply_single_event(
                        &mut self.slot_a,
                        &mut self.master_frame,
                        &mut self.pacer,
                        now_ns,
                        fallback_dur,
                        epoch,
                        result,
                    );
                }
            }
            DecoderSession::SingleB { worker } => {
                let mut events = Vec::new();
                while let Some(ev) = worker.try_recv_event() {
                    events.push(ev);
                }
                for WorkerEvent::EpochCompleted { epoch, result } in events {
                    if !self.epochs.accept_single_epoch(epoch) {
                        continue;
                    }
                    Self::apply_single_event(
                        &mut self.slot_b,
                        &mut self.master_frame,
                        &mut self.pacer,
                        now_ns,
                        fallback_dur,
                        epoch,
                        result,
                    );
                }
            }
            DecoderSession::Dual(coord) => {
                let mut events_a = Vec::new();
                let mut events_b = Vec::new();
                while let Some(ev) = coord.stream_a().try_recv_event() {
                    events_a.push(ev);
                }
                while let Some(ev) = coord.stream_b().try_recv_event() {
                    events_b.push(ev);
                }

                for WorkerEvent::EpochCompleted { epoch, result } in events_a {
                    let follow_pts = match &result {
                        EpochResult::Frame(f) => Some(f.pts_ns),
                        EpochResult::OutOfBounds {
                            clamped_frame,
                            requested_index,
                            ..
                        } => {
                            let pts_ns = if requested_index.is_some_and(|r| r < 0) {
                                -1
                            } else {
                                coord
                                    .stream_a()
                                    .end_pts_ns_if_complete()
                                    .or_else(|| clamped_frame.as_ref().map(|f| f.pts_ns))
                                    .unwrap_or(i64::MAX / 2)
                            };
                            Some(pts_ns)
                        }
                        _ => None,
                    };
                    if self.epochs.ingest_dual_a(epoch, result)
                        && let Some(pts_ns) = follow_pts
                    {
                        coord.follow_b_with_pts(epoch, pts_ns);
                    }
                }

                for WorkerEvent::EpochCompleted { epoch, result } in events_b {
                    self.epochs.ingest_dual_b(epoch, result);
                }

                for (ep, ra, rb) in self.epochs.take_ready_dual_pairs() {
                    if ep <= self.epochs.last_committed_epoch {
                        continue;
                    }

                    if matches!(ra, EpochResult::Superseded)
                        || matches!(rb, EpochResult::Superseded)
                    {
                        if self.pacer.in_flight_epoch() == Some(ep) {
                            self.pacer.pause();
                        }
                        continue;
                    }

                    let was_pacing_b = sync_mode == SyncMode::FrameIndex
                        && self.slot_a.out_of_bounds
                        && !self.slot_b.out_of_bounds;

                    self.epochs.commit_dual_epoch(ep);
                    let a_past_eof = apply_slot_result(&mut self.slot_a, &ra);
                    let b_past_eof = apply_slot_result(&mut self.slot_b, &rb);

                    if ep == self.epochs.latest_issued_epoch
                        && let EpochResult::Frame(ref fa) = ra
                    {
                        self.master_frame = fa.frame_index as i64;
                        coord.set_master_frame(Some(self.master_frame));
                    }

                    if matches!(ra, EpochResult::Error(_)) || matches!(rb, EpochResult::Error(_)) {
                        self.pacer.pause();
                        continue;
                    }

                    if (a_past_eof && b_past_eof)
                        || (a_past_eof && sync_mode == SyncMode::Pts)
                    {
                        self.pacer.on_eof();
                    } else if let EpochResult::Frame(ref fa) = ra {
                        if was_pacing_b && self.pacer.is_playing() {
                            self.pacer.start(now_ns, fa.pts_ns);
                        } else {
                            let dur = fa.duration_ns.unwrap_or_else(|| {
                                Self::estimated_frame_duration_for(Some(fa), Some(coord.stream_a()))
                            });
                            self.pacer
                                .on_frame_delivered(now_ns, ep, fa.pts_ns, dur);
                        }
                    } else if let EpochResult::Frame(ref fb) = rb {
                        // Stream A hit EOF/OOB earlier than Stream B in FrameIndex mode;
                        // re-anchor on handoff so B's remaining frames pace smoothly.
                        if !was_pacing_b && self.pacer.is_playing() {
                            self.pacer.start(now_ns, fb.pts_ns);
                        } else {
                            let dur = fb.duration_ns.unwrap_or_else(|| {
                                Self::estimated_frame_duration_for(Some(fb), Some(coord.stream_b()))
                            });
                            self.pacer
                                .on_frame_delivered(now_ns, ep, fb.pts_ns, dur);
                        }
                    } else {
                        self.pacer.on_eof();
                    }
                }
            }
        }
    }

    fn apply_single_event(
        slot: &mut StreamSlot,
        master_frame: &mut i64,
        pacer: &mut PlaybackPacer,
        now_ns: u64,
        fallback_dur: i64,
        epoch: u64,
        result: EpochResult,
    ) {
        match result {
            EpochResult::Frame(frame) => {
                let dur = frame.duration_ns.unwrap_or(fallback_dur);
                let pts_ns = frame.pts_ns;
                *master_frame = frame.frame_index as i64;
                slot.current_frame = Some(frame);
                slot.out_of_bounds = false;
                slot.oob_requested_index = None;
                slot.worker_error = None;
                pacer.on_frame_delivered(now_ns, epoch, pts_ns, dur);
            }
            EpochResult::OutOfBounds {
                clamped_frame,
                requested_index,
                total_frames,
            } => {
                if let Some(f) = clamped_frame {
                    *master_frame = f.frame_index as i64;
                    slot.current_frame = Some(f);
                } else if total_frames == 0 && slot.current_frame.is_none() {
                    slot.worker_error =
                        Some("Video stream contains no decodable frames".to_string());
                }
                slot.out_of_bounds = false;
                slot.oob_requested_index = requested_index;
                slot.oob_total_frames = total_frames;
                pacer.on_eof();
            }
            EpochResult::Superseded => {
                if pacer.in_flight_epoch() == Some(epoch) {
                    pacer.pause();
                }
            }
            EpochResult::Error(msg) => {
                slot.worker_error = Some(msg);
                pacer.pause();
            }
        }
    }

    fn drive_playback(&mut self, ctx: &egui::Context) {
        if !self.pacer.is_playing() {
            return;
        }
        let next_pts = self.next_frame_due_pts_ns();
        match self.pacer.poll_action(self.now_ns(), next_pts) {
            PacerAction::Idle => {}
            PacerAction::SubmitAdvance => {
                if let Some(ep) = self.submit_step_forward() {
                    self.pacer.mark_advance_submitted(ep);
                }
            }
            PacerAction::Wait(wait_dur) => {
                ctx.request_repaint_after(wait_dur);
            }
        }
    }

    fn poll_async_tasks(&mut self, ctx: &egui::Context) {
        if let Some(outcome) = self.file_dialog.poll()
            && let Some(path) = outcome.path
        {
            self.load_into_slot(ctx, outcome.slot, path);
        }
        self.info_panel.poll();
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .filter(|p| p.is_file())
                .collect()
        });
        if dropped.is_empty() {
            return;
        }
        self.pending_drop_path = None;

        if dropped.len() >= 2 {
            self.slot_a.path = Some(dropped[0].clone());
            self.slot_b.path = Some(dropped[1].clone());
            if let Some(dir) = dropped[0].parent() {
                self.last_dir = Some(dir.to_path_buf());
            }
            self.fit_mode = true;
            self.pan_px = [0.0, 0.0];
            self.reopen_all(ctx, 0);
            return;
        }

        let single = dropped.into_iter().next().unwrap();
        match (&self.slot_a.path, &self.slot_b.path) {
            (None, _) => self.load_into_slot(ctx, StreamId::A, single),
            (Some(_), None) => self.load_into_slot(ctx, StreamId::B, single),
            (Some(_), Some(_)) => {
                // Both slots occupied: prompt with explicit "Replace A / Replace B" chooser.
                self.pending_drop_path = Some(single);
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) -> Option<StreamId> {
        // Gate ALL single-key shortcuts on `!ctx.egui_wants_keyboard_input()` and modal chooser.
        if ctx.egui_wants_keyboard_input() {
            return None;
        }
        if self.pending_drop_path.is_some() {
            if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
                self.pending_drop_path = None;
            }
            return None;
        }

        let is_dual = self.session.is_dual();
        let (
            space,
            left,
            right,
            f5,
            swap_x,
            offset_dec,
            offset_inc,
            key_1_1,
            key_fit,
            toggle_info,
            tab_flicker,
            hold_override,
        ) = ctx.input_mut(|i| {
            let no_ctrl = !i.modifiers.ctrl && !i.modifiers.command && !i.modifiers.alt;
            let tab = if is_dual && no_ctrl {
                i.consume_key(egui::Modifiers::NONE, egui::Key::Tab)
            } else {
                false
            };
            let hold = if is_dual && no_ctrl {
                if i.key_down(egui::Key::Num1) {
                    Some(StreamId::A)
                } else if i.key_down(egui::Key::Num2) {
                    Some(StreamId::B)
                } else {
                    None
                }
            } else {
                None
            };
            let zoom_1_1 = (no_ctrl && i.key_pressed(egui::Key::Z))
                || ((i.modifiers.ctrl || i.modifiers.command) && i.key_pressed(egui::Key::Num1));
            (
                no_ctrl && i.key_pressed(egui::Key::Space),
                no_ctrl && i.key_pressed(egui::Key::ArrowLeft),
                no_ctrl && i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::F5),
                no_ctrl && i.key_pressed(egui::Key::X),
                no_ctrl && i.key_pressed(egui::Key::OpenBracket),
                no_ctrl && i.key_pressed(egui::Key::CloseBracket),
                zoom_1_1,
                no_ctrl && (i.key_pressed(egui::Key::Num0) || i.key_pressed(egui::Key::F)),
                no_ctrl && i.key_pressed(egui::Key::I),
                tab,
                hold,
            )
        });

        if f5 {
            self.reload(ctx);
            return hold_override;
        }
        if swap_x {
            self.swap_streams(ctx);
        }
        if space {
            self.toggle_play();
        }
        if left {
            self.step_backward();
        }
        if right {
            self.step_forward();
        }
        if offset_dec {
            self.adjust_offset(-1);
        }
        if offset_inc {
            self.adjust_offset(1);
        }
        if tab_flicker && is_dual {
            if self.compare_mode != CompareMode::Flicker {
                self.compare_mode = CompareMode::Flicker;
                self.flicker_show_b = true;
            } else {
                self.flicker_show_b = !self.flicker_show_b;
            }
        }
        if key_1_1 {
            self.fit_mode = false;
            self.zoom = 1.0;
            self.pan_px = [0.0, 0.0];
        }
        if key_fit {
            self.fit_mode = true;
            self.pan_px = [0.0, 0.0];
        }
        if toggle_info {
            self.info_panel.open = !self.info_panel.open;
        }

        hold_override
    }

    fn effective_shader_mode(&self, hold_override: Option<StreamId>) -> ComposeShaderMode {
        if let Some(held) = hold_override {
            return match held {
                StreamId::A => ComposeShaderMode::SingleA,
                StreamId::B => ComposeShaderMode::SingleB,
            };
        }
        match (&self.slot_a.current_frame, &self.slot_b.current_frame) {
            (Some(_), Some(_)) => match self.compare_mode {
                CompareMode::SplitWipe => ComposeShaderMode::SplitWipe,
                CompareMode::SideBySide => ComposeShaderMode::SideBySide,
                CompareMode::Diff => ComposeShaderMode::Diff,
                CompareMode::LumaDiff => ComposeShaderMode::LumaDiff,
                CompareMode::OnionSkin => ComposeShaderMode::OnionSkin,
                CompareMode::Flicker => {
                    if self.flicker_show_b {
                        ComposeShaderMode::SingleB
                    } else {
                        ComposeShaderMode::SingleA
                    }
                }
            },
            (Some(_), None) => ComposeShaderMode::SingleA,
            (None, Some(_)) => ComposeShaderMode::SingleB,
            (None, None) => ComposeShaderMode::SingleA,
        }
    }

    fn show_top_toolbar(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let ctx = ui.ctx().clone();
        let is_dual = self.session.is_dual();
        let has_any = self.slot_a.path.is_some() || self.slot_b.path.is_some();

        egui::Panel::top("mediadiff_toolbar")
            .frame(
                egui::Frame::side_top_panel(ui.style())
                    .inner_margin(egui::Margin::symmetric(10, 6)),
            )
            .show(ui, |ui| {
                // Row 1: file actions, comparison mode tabs, and right-aligned Media Info Diff toggle
                ui.horizontal(|ui| {
                    let picker_busy = self.file_dialog.active_slot().is_some();
                    if ui
                        .add_enabled(!picker_busy, egui::Button::new("Open A..."))
                        .clicked()
                    {
                        self.file_dialog
                            .open_file(frame, &ctx, StreamId::A, self.last_dir.as_deref());
                    }
                    if ui
                        .add_enabled(!picker_busy, egui::Button::new("Open B..."))
                        .clicked()
                    {
                        self.file_dialog
                            .open_file(frame, &ctx, StreamId::B, self.last_dir.as_deref());
                    }
                    if ui
                        .add_enabled(has_any, egui::Button::new("Swap A↔B (X)"))
                        .clicked()
                    {
                        self.swap_streams(&ctx);
                    }
                    if ui
                        .add_enabled(has_any, egui::Button::new("Reload (F5)"))
                        .clicked()
                    {
                        self.reload(&ctx);
                    }

                    if is_dual {
                        ui.separator();
                        for mode in CompareMode::ALL {
                            if ui
                                .selectable_label(self.compare_mode == mode, mode.label())
                                .clicked()
                            {
                                self.compare_mode = mode;
                            }
                        }
                    }

                    // Media Info Diff panel toggle
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let label = match self.info_panel.diff_counts() {
                            Some((0, _)) => "Media Info Diff (I) [OK]".to_string(),
                            Some((n, _)) => format!("Media Info Diff (I) [{n}]"),
                            None => "Media Info Diff (I)".to_string(),
                        };
                        if ui.selectable_label(self.info_panel.open, label).clicked() {
                            self.info_panel.open = !self.info_panel.open;
                        }
                    });
                });

                // Row 2: mode-specific controls, sync mode, and Stream B offset
                if is_dual {
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        // Context-sensitive mode parameters
                        match self.compare_mode {
                            CompareMode::SplitWipe => {
                                ui.label(format!("Split {:.0}%", self.split_pos * 100.0));
                                if ui.small_button("50%").clicked() {
                                    self.split_pos = 0.5;
                                }
                                ui.separator();
                            }
                            CompareMode::Diff | CompareMode::LumaDiff => {
                                ui.label("Boost:");
                                for &preset in &[1.0_f32, 4.0, 8.0, 16.0] {
                                    let selected = (self.diff_boost - preset).abs() < 0.05;
                                    if ui
                                        .selectable_label(selected, format!("{preset:.0}x"))
                                        .clicked()
                                    {
                                        self.diff_boost = preset;
                                    }
                                }
                                ui.add(
                                    egui::Slider::new(&mut self.diff_boost, 1.0..=32.0)
                                        .max_decimals(1)
                                        .suffix("x"),
                                );
                                ui.label("Thresh:");
                                ui.add(
                                    egui::Slider::new(&mut self.diff_threshold_lsb, 0.0..=64.0)
                                        .max_decimals(0)
                                        .suffix(" LSB"),
                                );
                                for vis in DiffVisualMode::ALL {
                                    if ui
                                        .selectable_label(self.diff_vis_mode == vis, vis.label())
                                        .clicked()
                                    {
                                        self.diff_vis_mode = vis;
                                    }
                                }
                                ui.separator();
                            }
                            CompareMode::OnionSkin => {
                                ui.label("Opacity:");
                                ui.add(
                                    egui::Slider::new(&mut self.onion_opacity, 0.0..=1.0)
                                        .custom_formatter(|v, _| format!("{:.0}% B", v * 100.0)),
                                );
                                ui.separator();
                            }
                            CompareMode::Flicker => {
                                if ui.selectable_label(!self.flicker_show_b, "Show A").clicked() {
                                    self.flicker_show_b = false;
                                }
                                if ui.selectable_label(self.flicker_show_b, "Show B").clicked() {
                                    self.flicker_show_b = true;
                                }
                                ui.small("(Tab / hold 1, 2)");
                                ui.separator();
                            }
                            CompareMode::SideBySide => {}
                        }

                        // Sync mode & Stream B frame offset
                        ui.label("Sync:");
                        if ui
                            .selectable_label(self.sync_mode == SyncMode::FrameIndex, "Frame")
                            .clicked()
                        {
                            self.set_sync_mode(SyncMode::FrameIndex);
                        }
                        if ui
                            .selectable_label(self.sync_mode == SyncMode::Pts, "PTS")
                            .on_hover_text("Stream A paces playback; Stream B matches nearest frame by PTS + offset")
                            .clicked()
                        {
                            self.set_sync_mode(SyncMode::Pts);
                        }
                        ui.label("Offset B:");
                        if ui
                            .small_button("-")
                            .on_hover_text("Decrement Stream B offset ([)")
                            .clicked()
                        {
                            self.adjust_offset(-1);
                        }
                        ui.monospace(format!("{:+}", self.frame_offset));
                        if ui
                            .small_button("+")
                            .on_hover_text("Increment Stream B offset (])")
                            .clicked()
                        {
                            self.adjust_offset(1);
                        }
                        if self.frame_offset != 0 && ui.small_button("0").clicked() {
                            self.set_offset(0);
                        }
                    });
                }
            });
    }

    fn show_banners(
        &self,
        ui: &mut egui::Ui,
        res_a: Option<&ResolvedColorParams>,
        res_b: Option<&ResolvedColorParams>,
        effective_mode: ComposeShaderMode,
    ) {
        let fa = self.slot_a.current_frame.as_deref();
        let fb = self.slot_b.current_frame.as_deref();

        // 1. Resolution mismatch banner in Diff, LumaDiff, and OnionSkin
        if let (Some(a), Some(b)) = (fa, fb)
            && matches!(
                effective_mode,
                ComposeShaderMode::Diff
                    | ComposeShaderMode::LumaDiff
                    | ComposeShaderMode::OnionSkin
            )
        {
            let ga = FrameGeometry::from_frame(a);
            let gb = FrameGeometry::from_frame(b);
            let (_, _, _, wa, ha) = ga.resolve();
            let (_, _, _, wb, hb) = gb.resolve();
            let mismatch = a.width != b.width
                || a.height != b.height
                || (wa - wb).abs() > 0.5
                || (ha - hb).abs() > 0.5;
            if mismatch {
                top_banner(
                    ui,
                    "resolution_mismatch_banner",
                    egui::Color32::from_rgb(165, 55, 25),
                    &format!(
                        "RESOLUTION MISMATCH — Stream A: {}x{} (disp {:.0}x{:.0}) vs Stream B: {}x{} (disp {:.0}x{:.0}) — smaller canvas scaled onto {:.0}x{:.0} reference",
                        a.width,
                        a.height,
                        wa,
                        ha,
                        b.width,
                        b.height,
                        wb,
                        hb,
                        wa.max(wb),
                        ha.max(hb)
                    ),
                );
            }
        }

        // 2. Color space (transfer / primaries) mismatch banner in Diff & LumaDiff
        if let (Some(a), Some(b)) = (fa, fb)
            && effective_mode.is_diff_mode()
            && let Some(warn) = diff_color_space_mismatch_warning(&a.color_info, &b.color_info)
        {
            top_banner(
                ui,
                "color_mismatch_banner",
                egui::Color32::from_rgb(155, 70, 15),
                &warn,
            );
        }

        // 3. HDR un-tonemapped SDR preview banner
        let hdr_a = res_a.is_some_and(|r| r.is_hdr_transfer);
        let hdr_b = res_b.is_some_and(|r| r.is_hdr_transfer);
        if hdr_a || hdr_b {
            let desc = match (hdr_a, hdr_b) {
                (true, true) => format!(
                    "Streams A ({}) & B ({})",
                    res_a.unwrap().transfer_name.to_uppercase(),
                    res_b.unwrap().transfer_name.to_uppercase()
                ),
                (true, false) => format!("Stream A ({})", res_a.unwrap().transfer_name.to_uppercase()),
                (false, true) => format!("Stream B ({})", res_b.unwrap().transfer_name.to_uppercase()),
                (false, false) => String::new(),
            };
            top_banner(
                ui,
                "hdr_warning_banner",
                egui::Color32::from_rgb(175, 85, 10),
                &format!(
                    "HDR STREAM [{desc}] — UN-TONEMAPPED SDR PREVIEW (signal-referred values shown directly without tone mapping)"
                ),
            );
        }

        // 4. Unsupported matrix warnings (already suppressed on RGB swscale fallback like gbr)
        for (id, label, res) in [
            ("unsupported_matrix_a", "Stream A", res_a),
            ("unsupported_matrix_b", "Stream B", res_b),
        ] {
            if let Some(r) = res
                && let Some(warn) = &r.unsupported_matrix_warning
            {
                top_banner(
                    ui,
                    id,
                    egui::Color32::from_rgb(120, 75, 15),
                    &format!("{label} color warning: {warn}"),
                );
            }
        }

        // 5. GPU & decoder error banners
        for (id, label, slot) in [
            ("gpu_err_a", "Stream A", &self.slot_a),
            ("gpu_err_b", "Stream B", &self.slot_b),
        ] {
            if let Some(err) = slot.gpu_error_slot.lock().ok().and_then(|g| g.clone()) {
                top_banner(
                    ui,
                    id,
                    egui::Color32::from_rgb(165, 30, 30),
                    &format!("{label} GPU Renderer Error: {err}"),
                );
            }
        }
        for (id, label, slot) in [
            ("worker_err_a", "Stream A", &self.slot_a),
            ("worker_err_b", "Stream B", &self.slot_b),
        ] {
            if let Some(err) = &slot.worker_error {
                top_banner(
                    ui,
                    id,
                    egui::Color32::from_rgb(150, 28, 28),
                    &format!("{label} Decoder Error: {err}"),
                );
            }
        }
    }

    fn show_inspector_panel(
        &mut self,
        ui: &mut egui::Ui,
        res_a: Option<&ResolvedColorParams>,
        res_b: Option<&ResolvedColorParams>,
        effective_mode: ComposeShaderMode,
    ) {
        let ctx = ui.ctx().clone();
        let prog_a = self.session.worker_a().map(|w| w.indexer_progress());
        let prog_b = self.session.worker_b().map(|w| w.indexer_progress());
        let is_dual = self.session.is_dual();

        egui::Panel::right("inspector_hud")
            .resizable(true)
            .default_size(310.0)
            .size_range(210.0..=540.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Inspector");
                    ui.separator();

                    // Stream A telemetry & color overrides
                    if self.slot_a.path.is_some() {
                        let frame_a = self.slot_a.current_frame.clone();
                        show_stream_inspector_section(
                            ui,
                            &ctx,
                            "Stream A",
                            "a",
                            &mut self.slot_a,
                            frame_a.as_deref(),
                            res_a,
                            prog_a,
                        );
                        ui.separator();
                    }

                    // Stream B telemetry & color overrides
                    if self.slot_b.path.is_some() {
                        let frame_b = self.slot_b.current_frame.clone();
                        show_stream_inspector_section(
                            ui,
                            &ctx,
                            "Stream B",
                            "b",
                            &mut self.slot_b,
                            frame_b.as_deref(),
                            res_b,
                            prog_b,
                        );
                        ui.separator();
                    }

                    if self.slot_a.path.is_none() && self.slot_b.path.is_none() {
                        ui.label("No media loaded. Drop files or click Open A / Open B.");
                        ui.separator();
                    }

                    // View & Zoom controls
                    ui.label(egui::RichText::new("View").strong());
                    let active_filter = if self
                        .sampling
                        .use_nearest_for_mode(self.zoom, effective_mode.is_diff_mode())
                    {
                        "Nearest"
                    } else {
                        "Bilinear"
                    };
                    ui.monospace(format!("Zoom  : {:.0}% ({active_filter})", self.zoom * 100.0));
                    if self.pacer.is_decode_limited() {
                        ui.label(
                            egui::RichText::new("DECODE-LIMITED")
                                .strong()
                                .color(egui::Color32::BLACK)
                                .background_color(egui::Color32::from_rgb(245, 190, 50)),
                        );
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Fit (0/F)").clicked() {
                            self.fit_mode = true;
                            self.pan_px = [0.0, 0.0];
                        }
                        if ui.button("1:1 (Z / Ctrl+1)").clicked() {
                            self.fit_mode = false;
                            self.zoom = 1.0;
                            self.pan_px = [0.0, 0.0];
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Filter:");
                        egui::ComboBox::from_id_salt("sampling_mode")
                            .selected_text(self.sampling.label())
                            .show_ui(ui, |ui| {
                                for mode in [
                                    SamplingMode::Auto,
                                    SamplingMode::Nearest,
                                    SamplingMode::Bilinear,
                                ] {
                                    ui.selectable_value(&mut self.sampling, mode, mode.label());
                                }
                            });
                    });

                    ui.separator();

                    // Live Dual CPU Cursor Pixel Probe
                    ui.label(egui::RichText::new("Cursor Pixel Probe").strong());
                    show_pixel_probe_ui(ui, &self.last_probe, is_dual);
                });
            });
    }

    fn show_transport_panel(&mut self, ui: &mut egui::Ui) {
        let (total, complete) = self.timeline_bounds();
        let cur_idx = self.master_frame.max(0) as usize;
        let max_idx = total.saturating_sub(1).max(cur_idx);
        let has_media = !self.session.is_empty();

        egui::Panel::bottom("transport_bar")
            .frame(
                egui::Frame::side_top_panel(ui.style())
                    .inner_margin(egui::Margin::symmetric(10, 6)),
            )
            .show(ui, |ui| {
                ui.add_enabled_ui(has_media, |ui| {
                    ui.horizontal(|ui| {
                        let play_label = if self.pacer.is_playing() {
                            "Pause (Space)"
                        } else {
                            "Play (Space)"
                        };
                        if ui.button(play_label).clicked() {
                            self.toggle_play();
                        }
                        if ui.button("< Step").clicked() {
                            self.step_backward();
                        }
                        if ui.button("Step >").clicked() {
                            self.step_forward();
                        }

                        let mut scrub = cur_idx;
                        let slider = egui::Slider::new(&mut scrub, 0..=max_idx)
                            .show_value(false)
                            .clamping(egui::SliderClamping::Always);
                        let slider_width = (ui.available_width() - 250.0).max(80.0);
                        let resp = ui.add_sized([slider_width, 20.0], slider);
                        if resp.changed() && scrub != cur_idx {
                            self.seek_to_master(scrub as i64);
                        }

                        // Unified frame counter formatting identical to Inspector
                        ui.monospace(format_frame_counter(cur_idx, total, complete));

                        if self.pacer.is_decode_limited() {
                            ui.label(
                                egui::RichText::new("DECODE-LIMITED")
                                    .strong()
                                    .color(egui::Color32::BLACK)
                                    .background_color(egui::Color32::from_rgb(245, 190, 50)),
                            );
                        }
                    });
                });
            });
    }

    fn show_video_canvas(
        &mut self,
        ui: &mut egui::Ui,
        frame: &eframe::Frame,
        res_a: Option<&ResolvedColorParams>,
        res_b: Option<&ResolvedColorParams>,
        effective_mode: ComposeShaderMode,
        hold_override: Option<StreamId>,
    ) {
        let ctx = ui.ctx().clone();
        let hovered_files_count = ctx.input(|i| i.raw.hovered_files.len());

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(23, 24, 28)))
            .show(ui, |ui| {
                let avail = ui.available_size();
                if avail.x <= 0.0 || avail.y <= 0.0 {
                    self.last_probe = DualPixelProbeResult {
                        a: None,
                        b: None,
                        delta: None,
                    };
                    return;
                }

                // Clean empty drop-zone & file picker when 0 files are loaded
                if self.slot_a.path.is_none() && self.slot_b.path.is_none() {
                    Self::clear_gpu_streams(frame);
                    self.last_probe = DualPixelProbeResult {
                        a: None,
                        b: None,
                        delta: None,
                    };
                    self.show_empty_drop_zone(ui, frame, hovered_files_count);
                    return;
                }

                let (rect, response) =
                    ui.allocate_exact_size(avail, egui::Sense::click_and_drag());

                let frame_a = self.slot_a.current_frame.clone();
                let frame_b = self.slot_b.current_frame.clone();
                if frame_a.is_none() && frame_b.is_none() {
                    Self::clear_gpu_streams(frame);
                    self.last_probe = DualPixelProbeResult {
                        a: None,
                        b: None,
                        delta: None,
                    };
                    let (status_text, status_color) =
                        match (&self.slot_a.worker_error, &self.slot_b.worker_error) {
                            (Some(ea), Some(eb)) => (
                                format!("Failed to decode media:\nA: {ea}\nB: {eb}"),
                                egui::Color32::from_rgb(240, 120, 110),
                            ),
                            (Some(e), None) if self.slot_b.path.is_none() => (
                                format!("Failed to decode Stream A:\n{e}"),
                                egui::Color32::from_rgb(240, 120, 110),
                            ),
                            (None, Some(e)) if self.slot_a.path.is_none() => (
                                format!("Failed to decode Stream B:\n{e}"),
                                egui::Color32::from_rgb(240, 120, 110),
                            ),
                            _ if self.session.is_empty() => (
                                "Failed to open media file(s).".to_string(),
                                egui::Color32::from_rgb(240, 120, 110),
                            ),
                            _ => ("Loading video frame...".to_string(), egui::Color32::LIGHT_GRAY),
                        };
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        status_text,
                        egui::FontId::proportional(16.0),
                        status_color,
                    );
                    draw_drag_hover_overlay(ui, rect, hovered_files_count);
                    return;
                }

                let ppp = ui.pixels_per_point();
                let vp = ViewportPixels::from_points(
                    [rect.min.x, rect.min.y],
                    [rect.max.x, rect.max.y],
                    ppp,
                );
                let layout = if effective_mode == ComposeShaderMode::SideBySide {
                    crate::renderer::transform::DualLayout::SideBySide
                } else {
                    crate::renderer::transform::DualLayout::Overlay
                };
                let mut dual_tf = DualViewportTransform::new(
                    frame_a.as_deref().map(FrameGeometry::from_frame),
                    frame_b.as_deref().map(FrameGeometry::from_frame),
                    vp,
                    layout,
                    self.zoom,
                    self.pan_px,
                );

                if self.fit_mode {
                    let fit = dual_tf.fit_zoom();
                    self.zoom = fit;
                    self.pan_px = [0.0, 0.0];
                    dual_tf.zoom = fit;
                    dual_tf.pan_px = [0.0, 0.0];
                }

                // Interactive Split Wipe divider drag vs. normal canvas pan
                let is_split_wipe = effective_mode == ComposeShaderMode::SplitWipe;
                let split_x_pt = rect.min.x + self.split_pos * rect.width();
                let hover_pos = ui.input(|i| i.pointer.hover_pos());
                let near_split = is_split_wipe
                    && hover_pos.is_some_and(|p| rect.contains(p) && (p.x - split_x_pt).abs() <= 8.0);
                if near_split || self.dragging_split {
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                }

                if response.drag_started_by(egui::PointerButton::Primary) {
                    self.dragging_split = is_split_wipe
                        && ui
                            .input(|i| i.pointer.press_origin())
                            .is_some_and(|p| (p.x - split_x_pt).abs() <= 10.0);
                }
                if !response.dragged_by(egui::PointerButton::Primary) {
                    self.dragging_split = false;
                }

                if self.dragging_split {
                    if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                        self.split_pos =
                            ((pos.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0);
                    }
                } else if response.dragged_by(egui::PointerButton::Primary) {
                    let delta = response.drag_delta();
                    if delta.x != 0.0 || delta.y != 0.0 {
                        self.fit_mode = false;
                        self.pan_px[0] += f64::from(delta.x) * f64::from(ppp);
                        self.pan_px[1] += f64::from(delta.y) * f64::from(ppp);
                        dual_tf.pan_px = self.pan_px;
                    }
                }

                // Scroll-wheel zoom about exact cursor position
                if response.hovered() {
                    let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll_y.abs() > 0.01
                        && let Some(pointer) = hover_pos
                    {
                        self.fit_mode = false;
                        let factor = (f64::from(scroll_y) * 0.0025).exp();
                        let new_zoom = (dual_tf.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
                        let cursor_vp =
                            dual_tf.screen_pt_to_viewport_px_continuous(pointer.x, pointer.y);
                        dual_tf.zoom_about_viewport_px(cursor_vp, new_zoom);
                        self.zoom = dual_tf.zoom;
                        self.pan_px = dual_tf.pan_px;
                    }
                }

                // Live Dual CPU Cursor Pixel Probe via shared DualViewportTransform
                self.last_probe = if response.hovered() {
                    if let Some(pos) = hover_pos {
                        probe_dual_at_screen_pt(
                            frame_a.as_deref().zip(res_a),
                            frame_b.as_deref().zip(res_b),
                            &dual_tf,
                            pos.x,
                            pos.y,
                        )
                    } else {
                        DualPixelProbeResult {
                            a: None,
                            b: None,
                            delta: None,
                        }
                    }
                } else {
                    DualPixelProbeResult {
                        a: None,
                        b: None,
                        delta: None,
                    }
                };

                // Submit two-pass GPU callback
                let callback = VideoPaintCallback {
                    stream_a: frame_a.map(|f| StreamPaintInput {
                        frame: f,
                        color_config: self.slot_a.color_config,
                    }),
                    stream_b: frame_b.map(|f| StreamPaintInput {
                        frame: f,
                        color_config: self.slot_b.color_config,
                    }),
                    transform: dual_tf,
                    compose: ComposeParams {
                        mode: effective_mode,
                        diff_vis_mode: self.diff_vis_mode,
                        sampling: self.sampling,
                        split_pos: self.split_pos,
                        diff_boost: self.diff_boost,
                        diff_threshold: (self.diff_threshold_lsb / 255.0).clamp(0.0, 1.0),
                        onion_opacity: self.onion_opacity,
                        a_out_of_bounds: self.slot_a.out_of_bounds,
                        b_out_of_bounds: self.slot_b.out_of_bounds,
                        bg_color: CANVAS_BG_COLOR,
                    },
                    target_format: self.target_format,
                    gpu_error_slots: [
                        Arc::clone(&self.slot_a.gpu_error_slot),
                        Arc::clone(&self.slot_b.gpu_error_slot),
                    ],
                };
                ui.painter()
                    .add(egui_wgpu::Callback::new_paint_callback(rect, callback));

                // Draw crisp overlays above WGPU quad
                self.draw_canvas_overlays(ui, rect, effective_mode, hold_override);
                draw_drag_hover_overlay(ui, rect, hovered_files_count);
            });
    }

    fn show_empty_drop_zone(
        &mut self,
        ui: &mut egui::Ui,
        frame: &eframe::Frame,
        hovered_files_count: usize,
    ) {
        let ctx = ui.ctx().clone();
        let rect = ui.max_rect();
        ui.centered_and_justified(|ui| {
            egui::Frame::NONE
                .fill(egui::Color32::from_rgb(32, 35, 42))
                .stroke(egui::Stroke::new(
                    1.5,
                    if hovered_files_count > 0 {
                        egui::Color32::from_rgb(90, 175, 255)
                    } else {
                        egui::Color32::from_rgb(70, 76, 90)
                    },
                ))
                .corner_radius(10.0)
                .inner_margin(egui::Margin::same(28))
                .show(ui, |ui| {
                    ui.set_max_width(480.0);
                    ui.vertical_centered(|ui| {
                        ui.heading("MediaDiff");
                        ui.add_space(6.0);
                        ui.label("Drop 1 or 2 video/image files here, or pick files below.");
                        ui.add_space(16.0);
                        let picker_busy = self.file_dialog.active_slot().is_some();
                        ui.horizontal(|ui| {
                            ui.add_space(95.0);
                            if ui
                                .add_enabled(!picker_busy, egui::Button::new("  Open File A...  "))
                                .clicked()
                            {
                                self.file_dialog.open_file(
                                    frame,
                                    &ctx,
                                    StreamId::A,
                                    self.last_dir.as_deref(),
                                );
                            }
                            ui.add_space(12.0);
                            if ui
                                .add_enabled(!picker_busy, egui::Button::new("  Open File B...  "))
                                .clicked()
                            {
                                self.file_dialog.open_file(
                                    frame,
                                    &ctx,
                                    StreamId::B,
                                    self.last_dir.as_deref(),
                                );
                            }
                        });
                        ui.add_space(16.0);
                        ui.small(
                            "Shortcuts: Space Play/Pause | Left/Right Step | [ / ] Offset B | X Swap | Tab / 1,2 Flicker | Z / Ctrl+1 1:1 | F Fit | F5 Reload | I Info Diff",
                        );
                    });
                });
        });
        draw_drag_hover_overlay(ui, rect, hovered_files_count);
    }

    fn draw_canvas_overlays(
        &self,
        ui: &mut egui::Ui,
        rect: egui::Rect,
        effective_mode: ComposeShaderMode,
        hold_override: Option<StreamId>,
    ) {
        let painter = ui.painter().with_clip_rect(rect);

        match effective_mode {
            ComposeShaderMode::SplitWipe => {
                let x = rect.min.x + self.split_pos * rect.width();
                painter.line_segment(
                    [egui::pos2(x, rect.min.y), egui::pos2(x, rect.max.y)],
                    egui::Stroke::new(1.5, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 210)),
                );
                let handle = egui::Rect::from_center_size(
                    egui::pos2(x, rect.center().y),
                    egui::vec2(14.0, 38.0),
                );
                painter.rect_filled(
                    handle,
                    6.0,
                    egui::Color32::from_rgba_unmultiplied(24, 28, 36, 220),
                );
                painter.rect_stroke(
                    handle,
                    6.0,
                    egui::Stroke::new(1.5, egui::Color32::WHITE),
                    egui::StrokeKind::Middle,
                );
                painter.text(
                    handle.center(),
                    egui::Align2::CENTER_CENTER,
                    "<>",
                    egui::FontId::monospace(10.0),
                    egui::Color32::WHITE,
                );
                draw_corner_pill(
                    &painter,
                    egui::pos2(rect.min.x + 10.0, rect.min.y + 10.0),
                    egui::Align2::LEFT_TOP,
                    "A",
                    egui::Color32::from_rgba_unmultiplied(25, 30, 40, 200),
                    egui::Color32::WHITE,
                );
                draw_corner_pill(
                    &painter,
                    egui::pos2(rect.max.x - 10.0, rect.min.y + 10.0),
                    egui::Align2::RIGHT_TOP,
                    "B",
                    egui::Color32::from_rgba_unmultiplied(25, 30, 40, 200),
                    egui::Color32::WHITE,
                );
            }
            ComposeShaderMode::SideBySide => {
                let x = rect.center().x;
                painter.line_segment(
                    [egui::pos2(x, rect.min.y), egui::pos2(x, rect.max.y)],
                    egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 255, 255, 160)),
                );
                draw_corner_pill(
                    &painter,
                    egui::pos2(rect.min.x + 10.0, rect.min.y + 10.0),
                    egui::Align2::LEFT_TOP,
                    "A",
                    egui::Color32::from_rgba_unmultiplied(25, 30, 40, 200),
                    egui::Color32::WHITE,
                );
                draw_corner_pill(
                    &painter,
                    egui::pos2(x + 10.0, rect.min.y + 10.0),
                    egui::Align2::LEFT_TOP,
                    "B",
                    egui::Color32::from_rgba_unmultiplied(25, 30, 40, 200),
                    egui::Color32::WHITE,
                );
            }
            ComposeShaderMode::SingleA | ComposeShaderMode::SingleB if self.session.is_dual() => {
                let text = match (effective_mode, hold_override) {
                    (ComposeShaderMode::SingleA, Some(_)) => "STREAM A (hold 1)",
                    (ComposeShaderMode::SingleB, Some(_)) => "STREAM B (hold 2)",
                    (ComposeShaderMode::SingleA, None) => "FLICKER: STREAM A (Tab)",
                    (ComposeShaderMode::SingleB, None) => "FLICKER: STREAM B (Tab)",
                    _ => "",
                };
                draw_corner_pill(
                    &painter,
                    egui::pos2(rect.min.x + 10.0, rect.min.y + 10.0),
                    egui::Align2::LEFT_TOP,
                    text,
                    egui::Color32::from_rgba_unmultiplied(35, 85, 150, 220),
                    egui::Color32::WHITE,
                );
            }
            _ => {}
        }

        // Out-of-bounds visual badges
        let any_oob = self.slot_a.out_of_bounds || self.slot_b.out_of_bounds;
        if any_oob {
            if matches!(
                effective_mode,
                ComposeShaderMode::Diff
                    | ComposeShaderMode::LumaDiff
                    | ComposeShaderMode::OnionSkin
            ) {
                let msg = match (self.slot_a.out_of_bounds, self.slot_b.out_of_bounds) {
                    (true, true) => "NO CORRESPONDING FRAME — Streams A & B Out of Bounds",
                    (true, false) => "NO CORRESPONDING FRAME — Stream A Out of Bounds",
                    (false, true) => "NO CORRESPONDING FRAME — Stream B Out of Bounds",
                    (false, false) => "",
                };
                draw_corner_pill(
                    &painter,
                    rect.center(),
                    egui::Align2::CENTER_CENTER,
                    msg,
                    egui::Color32::from_rgba_unmultiplied(150, 45, 20, 235),
                    egui::Color32::WHITE,
                );
            } else {
                if self.slot_a.out_of_bounds && effective_mode != ComposeShaderMode::SingleB {
                    draw_corner_pill(
                        &painter,
                        egui::pos2(rect.min.x + 10.0, rect.max.y - 10.0),
                        egui::Align2::LEFT_BOTTOM,
                        &self.slot_a.oob_badge_text("STREAM A"),
                        egui::Color32::from_rgba_unmultiplied(185, 60, 20, 235),
                        egui::Color32::WHITE,
                    );
                }
                if self.slot_b.out_of_bounds && effective_mode != ComposeShaderMode::SingleA {
                    draw_corner_pill(
                        &painter,
                        egui::pos2(rect.max.x - 10.0, rect.max.y - 10.0),
                        egui::Align2::RIGHT_BOTTOM,
                        &self.slot_b.oob_badge_text("STREAM B"),
                        egui::Color32::from_rgba_unmultiplied(185, 60, 20, 235),
                        egui::Color32::WHITE,
                    );
                }
            }
        }
    }

    fn show_replace_drop_chooser(&mut self, ctx: &egui::Context) {
        let Some(pending_path) = self.pending_drop_path.clone() else {
            return;
        };
        let file_name = pending_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| pending_path.display().to_string());

        let mut choice: Option<Option<StreamId>> = None;
        egui::Window::new("Drop File — Choose Slot")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label("Both Stream A and Stream B are currently loaded.");
                ui.monospace(&file_name);
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui
                        .button(format!("Replace A ({})", self.slot_a.display_name()))
                        .clicked()
                    {
                        choice = Some(Some(StreamId::A));
                    }
                    if ui
                        .button(format!("Replace B ({})", self.slot_b.display_name()))
                        .clicked()
                    {
                        choice = Some(Some(StreamId::B));
                    }
                    if ui.button("Cancel").clicked() {
                        choice = Some(None);
                    }
                });
            });

        if let Some(selected) = choice {
            self.pending_drop_path = None;
            if let Some(slot) = selected {
                self.load_into_slot(ctx, slot, pending_path);
            }
        }
    }
}

impl eframe::App for MediaDiffApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_async_tasks(&ctx);
        self.handle_dropped_files(&ctx);
        self.drain_worker_events();
        let hold_override = self.handle_shortcuts(&ctx);
        self.drive_playback(&ctx);

        let res_a = self.slot_a.current_frame.as_deref().map(|f| {
            resolve_color_params_for_frame(f, self.slot_a.color_config.override_cfg)
        });
        let res_b = self.slot_b.current_frame.as_deref().map(|f| {
            resolve_color_params_for_frame(f, self.slot_b.color_config.override_cfg)
        });
        let effective_mode = self.effective_shader_mode(hold_override);

        self.show_top_toolbar(ui, frame);
        self.show_banners(ui, res_a.as_ref(), res_b.as_ref(), effective_mode);
        self.show_transport_panel(ui);
        self.info_panel.show(ui);
        self.show_inspector_panel(ui, res_a.as_ref(), res_b.as_ref(), effective_mode);
        self.show_video_canvas(
            ui,
            frame,
            res_a.as_ref(),
            res_b.as_ref(),
            effective_mode,
            hold_override,
        );
        self.show_replace_drop_chooser(&ctx);
    }
}

/// Launches the native `eframe` MediaDiff viewer (`0`, `1`, or `2` initial files) with
/// `Renderer::Wgpu` and `multisampling = 0`.
pub fn run_viewer(file_a: Option<PathBuf>, file_b: Option<PathBuf>) -> Result<(), eframe::Error> {
    let title = match (&file_a, &file_b) {
        (Some(a), Some(b)) => format!(
            "MediaDiff — {} vs {}",
            a.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| a.display().to_string()),
            b.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| b.display().to_string())
        ),
        (Some(a), None) => format!(
            "MediaDiff — {}",
            a.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| a.display().to_string())
        ),
        (None, Some(b)) => format!(
            "MediaDiff — {}",
            b.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| b.display().to_string())
        ),
        (None, None) => "MediaDiff".to_string(),
    };

    let native_options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        multisampling: 0,
        viewport: egui::ViewportBuilder::default()
            .with_title(&title)
            .with_inner_size([1360.0, 860.0]),
        ..Default::default()
    };

    eframe::run_native(
        &title,
        native_options,
        Box::new(move |cc| Ok(Box::new(MediaDiffApp::new(cc, file_a, file_b)))),
    )
}

/// Backwards-compatible wrapper launching the viewer with a single initial file.
pub fn run_single_video_viewer(path: &Path) -> Result<(), eframe::Error> {
    run_viewer(Some(path.to_path_buf()), None)
}

/// Applies one stream's `EpochResult` to `slot`. Returns `true` iff the stream is past EOF.
fn apply_slot_result(slot: &mut StreamSlot, result: &EpochResult) -> bool {
    match result {
        EpochResult::Frame(frame) => {
            slot.current_frame = Some(Arc::clone(frame));
            slot.out_of_bounds = false;
            slot.oob_requested_index = None;
            slot.worker_error = None;
            false
        }
        EpochResult::OutOfBounds {
            clamped_frame,
            requested_index,
            total_frames,
        } => {
            if let Some(f) = clamped_frame {
                slot.current_frame = Some(Arc::clone(f));
                slot.worker_error = None;
            } else if *total_frames == 0 && slot.current_frame.is_none() {
                slot.worker_error = Some("Video stream contains no decodable frames".to_string());
            } else {
                slot.worker_error = None;
            }
            slot.out_of_bounds = true;
            slot.oob_requested_index = *requested_index;
            slot.oob_total_frames = *total_frames;
            requested_index.is_none_or(|idx| idx >= 0)
        }
        EpochResult::Superseded => false,
        EpochResult::Error(msg) => {
            slot.worker_error = Some(msg.clone());
            false
        }
    }
}

fn top_banner(ui: &mut egui::Ui, id: &str, fill: egui::Color32, text: &str) {
    egui::Panel::top(id)
        .frame(
            egui::Frame::NONE
                .fill(fill)
                .inner_margin(egui::Margin::symmetric(12, 5)),
        )
        .show(ui, |ui| {
            ui.label(egui::RichText::new(text).strong().color(egui::Color32::WHITE));
        });
}

fn draw_corner_pill(
    painter: &egui::Painter,
    anchor: egui::Pos2,
    align: egui::Align2,
    text: &str,
    bg: egui::Color32,
    fg: egui::Color32,
) {
    let font = egui::FontId::monospace(12.0);
    let galley = painter.layout_no_wrap(text.to_string(), font, fg);
    let pad = egui::vec2(8.0, 4.0);
    let size = galley.size() + pad * 2.0;
    let rect = align.anchor_size(anchor, size);
    painter.rect_filled(rect, 4.0, bg);
    painter.galley(rect.min + pad, galley, fg);
}

fn draw_drag_hover_overlay(ui: &mut egui::Ui, rect: egui::Rect, hovered_files_count: usize) {
    if hovered_files_count == 0 {
        return;
    }
    let painter = ui.painter().with_clip_rect(rect);
    painter.rect_filled(
        rect,
        0.0,
        egui::Color32::from_rgba_unmultiplied(18, 45, 78, 175),
    );
    painter.rect_stroke(
        rect.shrink(6.0),
        8.0,
        egui::Stroke::new(2.5, egui::Color32::from_rgb(100, 185, 255)),
        egui::StrokeKind::Inside,
    );
    let msg = if hovered_files_count >= 2 {
        "Drop 2 files to load Stream A & Stream B"
    } else {
        "Drop file to open in MediaDiff"
    };
    painter.text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        msg,
        egui::FontId::proportional(20.0),
        egui::Color32::WHITE,
    );
}

#[allow(clippy::too_many_arguments)]
fn show_stream_inspector_section(
    ui: &mut egui::Ui,
    ctx: &egui::Context,
    title: &str,
    id_suffix: &str,
    slot: &mut StreamSlot,
    frame: Option<&DecodedFrame>,
    resolved: Option<&ResolvedColorParams>,
    progress: Option<(usize, bool)>,
) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(title).strong());
        let name = slot.display_name().to_string();
        ui.add(egui::Label::new(egui::RichText::new(&name).weak()).truncate())
            .on_hover_text(&name);
    });

    if slot.out_of_bounds {
        ui.label(
            egui::RichText::new(slot.oob_badge_text(title))
                .small()
                .strong()
                .color(egui::Color32::WHITE)
                .background_color(egui::Color32::from_rgb(185, 60, 20)),
        );
    }

    let (Some(f), Some(res)) = (frame, resolved) else {
        if let Some(err) = &slot.worker_error {
            ui.colored_label(egui::Color32::from_rgb(240, 120, 110), err);
        } else {
            ui.small("Decoding initial frame...");
        }
        return;
    };

    let (indexed_total, index_complete) = progress.unwrap_or((0, false));
    ui.monospace(format!(
        "Frame : {}",
        format_frame_counter(f.frame_index, indexed_total, index_complete)
    ));
    ui.monospace(format!(
        "PTS   : {} ({} ns)",
        format_pts_ns(f.pts_ns),
        f.pts_ns
    ));
    ui.horizontal(|ui| {
        ui.monospace("Type  :");
        let pt_color = match f.pict_type.as_char() {
            'I' => egui::Color32::from_rgb(235, 110, 90),
            'P' => egui::Color32::from_rgb(100, 185, 240),
            'B' => egui::Color32::from_rgb(130, 215, 130),
            _ => egui::Color32::LIGHT_GRAY,
        };
        ui.label(
            egui::RichText::new(format!(" {} ", f.pict_type.as_char()))
                .strong()
                .color(egui::Color32::BLACK)
                .background_color(pt_color),
        );
        if let Some(sz) = f.packet_size {
            ui.monospace(format!("({sz} B)"));
        }
    });
    ui.monospace(format!(
        "Coded : {}x{} (SAR {}:{})",
        f.width, f.height, f.sample_aspect_ratio.0, f.sample_aspect_ratio.1
    ));
    if f.display_matrix.is_some() {
        let ori = DisplayOrientation::from_display_matrix(f.display_matrix);
        ui.monospace(format!(
            "Orient: {:.0} deg{}",
            ori.rotation_deg(),
            if ori.is_flipped() { " + flip" } else { "" }
        ));
    }

    let is_rgba_planes = matches!(&f.planes, FramePlanes::Rgba8Fallback { .. });
    match &f.planes {
        FramePlanes::PlanarYuv { format, .. } => {
            ui.monospace(format!("Format: {format:?} ({}-bit)", format.bit_depth()));
        }
        FramePlanes::Rgba8Fallback {
            source_pix_fmt,
            swscale_used,
            ..
        } => {
            ui.monospace(format!("Format: {source_pix_fmt} (RGBA8)"));
            if *swscale_used {
                ui.label(
                    egui::RichText::new(format!("SWSCALE FALLBACK ({source_pix_fmt})"))
                        .small()
                        .strong()
                        .color(egui::Color32::BLACK)
                        .background_color(egui::Color32::from_rgb(240, 170, 60)),
                );
            }
        }
    }
    ui.monospace(format!(
        "Matrix: {} ({})",
        res.matrix.label(),
        res.matrix_provenance.label()
    ));
    ui.monospace(format!(
        "Range : {} ({}) | Chroma: {}",
        res.range.label(),
        res.range_provenance.label(),
        chroma_location_name(res.chroma_location)
    ));
    ui.monospace(format!("Trc   : {}", res.transfer_name));

    let mut changed = false;
    ui.add_enabled_ui(!is_rgba_planes, |ui| {
        ui.horizontal(|ui| {
            let mat_selected = match slot.color_config.override_cfg.matrix {
                None => "Auto",
                Some(m) => m.label(),
            };
            egui::ComboBox::from_id_salt(format!("matrix_override_{id_suffix}"))
                .width(100.0)
                .selected_text(mat_selected)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_value(&mut slot.color_config.override_cfg.matrix, None, "Auto")
                        .changed()
                    {
                        changed = true;
                    }
                    for m in ColorMatrix::ALL {
                        if ui
                            .selectable_value(
                                &mut slot.color_config.override_cfg.matrix,
                                Some(m),
                                m.label(),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });

            let rng_selected = match slot.color_config.override_cfg.range {
                None => "Auto",
                Some(r) => r.label(),
            };
            egui::ComboBox::from_id_salt(format!("range_override_{id_suffix}"))
                .width(86.0)
                .selected_text(rng_selected)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_value(&mut slot.color_config.override_cfg.range, None, "Auto")
                        .changed()
                    {
                        changed = true;
                    }
                    for r in ColorRange::ALL {
                        if ui
                            .selectable_value(
                                &mut slot.color_config.override_cfg.range,
                                Some(r),
                                r.label(),
                            )
                            .changed()
                        {
                            changed = true;
                        }
                    }
                });
        });
    });
    if changed {
        slot.color_config.version = slot.color_config.version.wrapping_add(1);
        ctx.request_repaint();
    }
}

fn show_pixel_probe_ui(ui: &mut egui::Ui, probe: &DualPixelProbeResult, is_dual: bool) {
    if probe.is_empty() {
        ui.small("Hover over video frame to inspect pixels.");
        return;
    }

    if !is_dual {
        if let Some(p) = probe.a.or(probe.b) {
            show_single_probe_lines(ui, &p);
        }
        return;
    }

    // Dual-stream side-by-side probe + exact Δ (A - B)
    ui.horizontal(|ui| {
        if let Some(pa) = probe.a {
            let swatch = egui::Color32::from_rgb(pa.rgb_u8[0], pa.rgb_u8[1], pa.rgb_u8[2]);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
            ui.painter().rect_filled(rect, 2.0, swatch);
            ui.monospace(format!("A({},{})", pa.coded_x, pa.coded_y));
        } else {
            ui.monospace("A(oob)");
        }
        ui.separator();
        if let Some(pb) = probe.b {
            let swatch = egui::Color32::from_rgb(pb.rgb_u8[0], pb.rgb_u8[1], pb.rgb_u8[2]);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
            ui.painter().rect_filled(rect, 2.0, swatch);
            ui.monospace(format!("B({},{})", pb.coded_x, pb.coded_y));
        } else {
            ui.monospace("B(oob)");
        }
    });

    egui::Grid::new("dual_pixel_probe_grid")
        .striped(true)
        .spacing([8.0, 3.0])
        .show(ui, |ui| {
            ui.label(egui::RichText::new("Ch").strong());
            ui.label(egui::RichText::new("A").strong());
            ui.label(egui::RichText::new("B").strong());
            ui.label(egui::RichText::new("Δ(A−B)").strong());
            ui.end_row();

            // Raw Y / Cb / Cr
            let raw_a = probe.a.and_then(|p| p.raw_yuv);
            let raw_b = probe.b.and_then(|p| p.raw_yuv);
            if raw_a.is_some() || raw_b.is_some() {
                let d_raw = probe.delta.and_then(|d| d.raw_yuv_delta);
                let mismatched_bd = match (raw_a, raw_b) {
                    (Some(a), Some(b)) => a.bit_depth != b.bit_depth,
                    _ => false,
                };
                for (label, idx) in [("Raw Y", 0), ("Raw Cb", 1), ("Raw Cr", 2)] {
                    ui.monospace(label);
                    let va = raw_a.map(|r| match idx {
                        0 => r.y.to_string(),
                        1 => r.cb.to_string(),
                        _ => r.cr.to_string(),
                    });
                    let vb = raw_b.map(|r| match idx {
                        0 => r.y.to_string(),
                        1 => r.cb.to_string(),
                        _ => r.cr.to_string(),
                    });
                    ui.monospace(va.as_deref().unwrap_or("—"));
                    ui.monospace(vb.as_deref().unwrap_or("—"));
                    if let Some(dr) = d_raw {
                        ui.monospace(format!("{:+}", dr[idx]));
                    } else if mismatched_bd {
                        ui.small("8b/10b");
                    } else {
                        ui.monospace("—");
                    }
                    ui.end_row();
                }
            }

            // RGB8
            for (label, idx) in [("R8", 0), ("G8", 1), ("B8", 2)] {
                ui.monospace(label);
                ui.monospace(
                    probe
                        .a
                        .map(|p| format!("{:3}", p.rgb_u8[idx]))
                        .unwrap_or_else(|| "—".to_string()),
                );
                ui.monospace(
                    probe
                        .b
                        .map(|p| format!("{:3}", p.rgb_u8[idx]))
                        .unwrap_or_else(|| "—".to_string()),
                );
                ui.monospace(
                    probe
                        .delta
                        .map(|d| format!("{:+}", d.rgb_u8_delta[idx]))
                        .unwrap_or_else(|| "—".to_string()),
                );
                ui.end_row();
            }

            // RGBf
            ui.monospace("RGBf");
            ui.monospace(
                probe
                    .a
                    .map(|p| format!("{:.3},{:.3},{:.3}", p.rgb_f32[0], p.rgb_f32[1], p.rgb_f32[2]))
                    .unwrap_or_else(|| "—".to_string()),
            );
            ui.monospace(
                probe
                    .b
                    .map(|p| format!("{:.3},{:.3},{:.3}", p.rgb_f32[0], p.rgb_f32[1], p.rgb_f32[2]))
                    .unwrap_or_else(|| "—".to_string()),
            );
            ui.monospace(
                probe
                    .delta
                    .map(|d| {
                        format!(
                            "{:+.3},{:+.3},{:+.3}",
                            d.rgb_f32_delta[0], d.rgb_f32_delta[1], d.rgb_f32_delta[2]
                        )
                    })
                    .unwrap_or_else(|| "—".to_string()),
            );
            ui.end_row();

            // Plane-true Luma Y
            ui.monospace("Luma Y");
            ui.monospace(
                probe
                    .a
                    .map(|p| format!("{:.5}", p.luma_norm))
                    .unwrap_or_else(|| "—".to_string()),
            );
            ui.monospace(
                probe
                    .b
                    .map(|p| format!("{:.5}", p.luma_norm))
                    .unwrap_or_else(|| "—".to_string()),
            );
            ui.monospace(
                probe
                    .delta
                    .map(|d| format!("{:+.5}", d.luma_delta))
                    .unwrap_or_else(|| "—".to_string()),
            );
            ui.end_row();
        });
}

fn show_single_probe_lines(ui: &mut egui::Ui, p: &PixelProbeResult) {
    ui.monospace(format!("Pixel : ({}, {})", p.coded_x, p.coded_y));
    if let Some(raw) = p.raw_yuv {
        ui.monospace(format!("Raw Y : {} ({}-bit)", raw.y, raw.bit_depth));
        ui.monospace(format!(
            "Raw UV: Cb={} Cr={} @({},{})",
            raw.cb, raw.cr, raw.chroma_x, raw.chroma_y
        ));
    }
    ui.horizontal(|ui| {
        let swatch = egui::Color32::from_rgb(p.rgb_u8[0], p.rgb_u8[1], p.rgb_u8[2]);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::hover());
        ui.painter().rect_filled(rect, 2.0, swatch);
        ui.monospace(format!(
            "RGB8  : ({:3}, {:3}, {:3})",
            p.rgb_u8[0], p.rgb_u8[1], p.rgb_u8[2]
        ));
    });
    ui.monospace(format!(
        "RGBf  : ({:.4}, {:.4}, {:.4})",
        p.rgb_f32[0], p.rgb_f32[1], p.rgb_f32[2]
    ));
    ui.monospace(format!("Luma Y: {:.5}", p.luma_norm));
}

fn format_pts_ns(pts_ns: i64) -> String {
    let sign = if pts_ns < 0 { "-" } else { "" };
    let abs_ms = pts_ns.unsigned_abs() / 1_000_000;
    let ms = abs_ms % 1000;
    let total_secs = abs_ms / 1000;
    let secs = total_secs % 60;
    let mins = (total_secs / 60) % 60;
    let hours = total_secs / 3600;
    if hours > 0 {
        format!("{sign}{hours:02}:{mins:02}:{secs:02}.{ms:03}")
    } else {
        format!("{sign}{mins:02}:{secs:02}.{ms:03}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_frame_counter_formats_consistently() {
        assert_eq!(format_frame_counter(23, 44, true), "23 / 44 (0..43)");
        assert_eq!(format_frame_counter(0, 1, true), "0 / 1 (still)");
        assert_eq!(format_frame_counter(5, 20, false), "5 / 20+ (idx...)");
        assert_eq!(format_frame_counter(0, 0, true), "0 / 0");
    }

    #[test]
    fn pacer_paces_cfr_and_vfr_pts_without_duplicate_advances() {
        let mut pacer = PlaybackPacer::new();
        assert_eq!(pacer.poll_action(0, 40_000_000), PacerAction::Idle);

        // Start playback at t=100ms, frame 0 pts=0
        pacer.start(100_000_000, 0);
        // Next frame at pts=40ms -> must wait 40ms
        assert_eq!(
            pacer.poll_action(100_000_000, 40_000_000),
            PacerAction::Wait(Duration::from_millis(40))
        );
        // Halfway through (t=125ms) -> wait remaining 15ms
        assert_eq!(
            pacer.poll_action(125_000_000, 40_000_000),
            PacerAction::Wait(Duration::from_millis(15))
        );
        // Exactly at deadline (t=140ms) -> submit 1 advance
        assert_eq!(
            pacer.poll_action(140_000_000, 40_000_000),
            PacerAction::SubmitAdvance
        );

        // Once advance is in flight, must NOT submit another advance even if time passes
        pacer.mark_advance_submitted(7);
        assert_eq!(pacer.poll_action(180_000_000, 80_000_000), PacerAction::Idle);

        // Frame 1 arrives on time at t=142ms (2ms after 140ms deadline)
        pacer.on_frame_delivered(142_000_000, 7, 40_000_000, 40_000_000);
        assert!(!pacer.is_decode_limited());

        // VFR jump: frame 2 is at pts=140ms (100ms after frame 1 -> clock deadline t=240ms)
        assert_eq!(
            pacer.poll_action(142_000_000, 140_000_000),
            PacerAction::Wait(Duration::from_millis(98))
        );
        assert_eq!(
            pacer.poll_action(240_000_000, 140_000_000),
            PacerAction::SubmitAdvance
        );
    }

    #[test]
    fn pacer_detects_decode_limited_reanchors_without_skipping_and_recovers() {
        let mut pacer = PlaybackPacer::new();
        let dur = 40_000_000_i64; // 25 fps
        pacer.start(0, 0);

        // Submit frame 1 (pts=40ms) at t=40ms
        assert_eq!(pacer.poll_action(40_000_000, dur), PacerAction::SubmitAdvance);
        pacer.mark_advance_submitted(1);

        // Simulate slow decode: frame 1 arrives 120ms late at t=160ms (>40ms threshold)
        pacer.on_frame_delivered(160_000_000, 1, dur, dur);
        assert!(
            pacer.is_decode_limited(),
            "late delivery must trigger DECODE-LIMITED indicator"
        );

        // Re-anchor check: frame 2 (pts=80ms) must wait a FULL 40ms from t=160ms (until t=200ms)
        assert_eq!(
            pacer.poll_action(160_000_000, 2 * dur),
            PacerAction::Wait(Duration::from_millis(40))
        );
        assert_eq!(
            pacer.poll_action(199_000_000, 2 * dur),
            PacerAction::Wait(Duration::from_millis(1))
        );
        assert_eq!(
            pacer.poll_action(200_000_000, 2 * dur),
            PacerAction::SubmitAdvance
        );

        // 8 consecutive on-time frames clear the DECODE-LIMITED indicator
        for k in 2_i64..=9 {
            let due_clock = 160_000_000_u64 + ((k - 1) as u64) * (dur as u64);
            let ep = k as u64;
            pacer.mark_advance_submitted(ep);
            pacer.on_frame_delivered(due_clock + 1_000_000, ep, k * dur, dur);
        }
        assert!(
            !pacer.is_decode_limited(),
            "sustained on-time delivery should clear DECODE-LIMITED"
        );

        // EOF stops playback cleanly
        pacer.on_eof();
        assert!(!pacer.is_playing());
        assert_eq!(pacer.poll_action(999_000_000, 10 * dur), PacerAction::Idle);
    }

    fn dummy_frame(frame_index: usize, pts_ns: i64) -> Arc<DecodedFrame> {
        use crate::decoder::types::{ColorSource, FrameColorInfo, PictureType};
        use rsmpeg::ffi;
        Arc::new(DecodedFrame {
            frame_index,
            raw_pts: pts_ns,
            pts_ns,
            duration_ns: Some(40_000_000),
            width: 4,
            height: 4,
            sample_aspect_ratio: (1, 1),
            planes: FramePlanes::Rgba8Fallback {
                rgba: vec![0u8; 4 * 4 * 4],
                source_pix_fmt: "rgba".to_string(),
                swscale_used: false,
            },
            pict_type: PictureType::I,
            packet_size: Some(64),
            color_info: FrameColorInfo {
                color_space: ffi::AVCOL_SPC_BT709,
                color_space_source: ColorSource::Tagged,
                color_range: ffi::AVCOL_RANGE_JPEG,
                color_range_source: ColorSource::Tagged,
                color_primaries: ffi::AVCOL_PRI_BT709,
                color_transfer: ffi::AVCOL_TRC_BT709,
                chroma_location: ffi::AVCHROMA_LOC_LEFT,
            },
            display_matrix: None,
            generation_id: crate::decoder::types::next_frame_generation_id(),
        })
    }

    #[test]
    fn epoch_tracker_filters_stale_barriers_gates_pts_follow_and_prunes_orphans() {
        let mut tracker = EpochTracker::default();
        tracker.invalidate_in_flight();
        let barrier1 = tracker.min_valid_epoch;

        // Epochs allocated before barrier are rejected
        assert!(!tracker.accept_single_epoch(barrier1.saturating_sub(1)));

        // 1. Stale PTS-follow gating: issue ep1 (deferred PTS) then ep2 (deferred PTS).
        // When ep1's Stream A reply arrives AFTER ep2 was issued, it must NOT trigger
        // `follow_b_with_pts` (which would overwrite Stream B's newer seek).
        let ep1 = next_sync_epoch();
        let ep2 = next_sync_epoch();
        assert!(ep1 > barrier1 && ep2 > ep1);
        tracker.record_dual_epoch(ep1, true);
        tracker.record_dual_epoch(ep2, true);

        let should_follow_1 =
            tracker.ingest_dual_a(ep1, EpochResult::Frame(dummy_frame(1, 40_000_000)));
        assert!(
            !should_follow_1,
            "stale epoch {ep1} must not trigger follow_b_with_pts once {ep2} was issued"
        );
        // Latest epoch ep2 DOES trigger follow_b_with_pts.
        let should_follow_2 =
            tracker.ingest_dual_a(ep2, EpochResult::Frame(dummy_frame(2, 80_000_000)));
        assert!(should_follow_2, "latest epoch {ep2} must trigger follow_b_with_pts");

        // ep1 should now be ready with (Frame, Superseded) so it is discarded cleanly.
        let ready = tracker.take_ready_dual_pairs();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].0, ep1);
        assert!(matches!(ready[0].2, EpochResult::Superseded));

        // 2. Orphaned pending_dual pruning: ep3 only gets Stream A; ep4 gets both A and B.
        let ep3 = next_sync_epoch();
        let ep4 = next_sync_epoch();
        tracker.record_dual_epoch(ep3, false);
        tracker.record_dual_epoch(ep4, false);

        tracker.ingest_dual_a(ep3, EpochResult::Frame(dummy_frame(3, 120_000_000)));
        tracker.ingest_dual_a(ep4, EpochResult::Frame(dummy_frame(4, 160_000_000)));
        tracker.ingest_dual_b(ep4, EpochResult::Frame(dummy_frame(4, 160_000_000)));

        let ready = tracker.take_ready_dual_pairs();
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].0, ep4);

        // Committing ep4 must prune older incomplete ep2 and ep3 so no frames leak.
        tracker.commit_dual_epoch(ep4);
        assert!(
            tracker.pending_dual.is_empty(),
            "older incomplete epochs must be pruned on commit"
        );

        // Late arrival for pruned ep3 must be ignored and NOT re-inserted into pending_dual.
        tracker.ingest_dual_b(ep3, EpochResult::Frame(dummy_frame(3, 120_000_000)));
        assert!(tracker.pending_dual.is_empty());

        // 3. Swap / reload / slot-replacement barrier advances monotonically and drops older replies.
        let ep5 = next_sync_epoch();
        tracker.record_dual_epoch(ep5, false);
        tracker.invalidate_in_flight();
        assert!(tracker.min_valid_epoch > ep5);
        assert!(tracker.pending_dual.is_empty());
        assert!(!tracker.accept_single_epoch(ep5));
        assert!(!tracker.ingest_dual_a(ep5, EpochResult::Frame(dummy_frame(5, 200_000_000))));

        let ep6 = next_sync_epoch();
        assert!(ep6 > tracker.min_valid_epoch);
        assert!(tracker.accept_single_epoch(ep6));
    }
}
