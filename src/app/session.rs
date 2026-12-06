//! Stream slot state, decoder session management, epoch tracking, and playback/sync driving.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use eframe::egui;

use crate::decoder::sync::{SyncCoordinator, SyncMode, next_sync_epoch};
use crate::decoder::types::DecodedFrame;
use crate::decoder::worker::{DecoderWorker, EpochResult, SeekTarget, WorkerEvent};
use crate::renderer::color::ColorOverride;
use crate::renderer::pipeline::{StreamColorConfig, StreamId};

use super::MediaDiffApp;
use super::pacer::{PacerAction, PlaybackPacer};

const DEFAULT_FRAME_DURATION_NS: i64 = 41_666_667; // 24 fps fallback

pub(super) struct StreamSlot {
    pub(super) path: Option<PathBuf>,
    pub(super) current_frame: Option<Arc<DecodedFrame>>,
    pub(super) out_of_bounds: bool,
    pub(super) oob_requested_index: Option<i64>,
    pub(super) oob_total_frames: usize,
    pub(super) worker_error: Option<String>,
    pub(super) gpu_error_slot: Arc<Mutex<Option<String>>>,
    pub(super) color_config: StreamColorConfig,
}

impl StreamSlot {
    pub(super) fn empty() -> Self {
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

    pub(super) fn clear_runtime_state(&mut self) {
        self.current_frame = None;
        self.out_of_bounds = false;
        self.oob_requested_index = None;
        self.oob_total_frames = 0;
        self.worker_error = None;
        if let Ok(mut err) = self.gpu_error_slot.lock() {
            *err = None;
        }
    }

    pub(super) fn display_name(&self) -> String {
        self.path
            .as_ref()
            .map(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.display().to_string())
            })
            .unwrap_or_else(|| "(none)".to_string())
    }

    pub(super) fn oob_badge_text(&self, label: &str) -> String {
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

pub(super) enum DecoderSession {
    Empty,
    SingleA { worker: DecoderWorker },
    SingleB { worker: DecoderWorker },
    Dual(Box<SyncCoordinator>),
}

impl DecoderSession {
    pub(super) fn worker_a(&self) -> Option<&DecoderWorker> {
        match self {
            Self::SingleA { worker, .. } => Some(worker),
            Self::Dual(coord) => Some(coord.stream_a()),
            Self::Empty | Self::SingleB { .. } => None,
        }
    }

    pub(super) fn worker_b(&self) -> Option<&DecoderWorker> {
        match self {
            Self::SingleB { worker, .. } => Some(worker),
            Self::Dual(coord) => Some(coord.stream_b()),
            Self::Empty | Self::SingleA { .. } => None,
        }
    }

    pub(super) fn is_dual(&self) -> bool {
        matches!(self, Self::Dual(_))
    }

    pub(super) fn is_empty(&self) -> bool {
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
pub(super) struct EpochTracker {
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

impl MediaDiffApp {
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

    /// Opens/reopens all configured file slots from disk while preserving sync/view state.
    pub(super) fn reopen_all(&mut self, ctx: &egui::Context, target_master: i64) {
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
    pub(super) fn load_into_slot(&mut self, ctx: &egui::Context, slot: StreamId, path: PathBuf) {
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

    pub(super) fn reload(&mut self, ctx: &egui::Context) {
        if self.slot_a.path.is_none() && self.slot_b.path.is_none() {
            return;
        }
        let target = self.master_frame;
        self.reopen_all(ctx, target);
    }

    /// Swaps Stream A ↔ Stream B while preserving the exact same frame pair on screen
    /// (`new_master = old_b`, `new_offset = -old_offset`) so two swaps restore the original state.
    pub(super) fn swap_streams(&mut self, ctx: &egui::Context) {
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

    pub(super) fn seek_to_master(&mut self, target: i64) {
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

    pub(super) fn step_forward(&mut self) {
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

    pub(super) fn step_backward(&mut self) {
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

    pub(super) fn adjust_offset(&mut self, delta: i64) {
        if !self.session.is_dual() {
            return;
        }
        self.frame_offset = self.frame_offset.saturating_add(delta);
        self.seek_to_master(self.master_frame);
    }

    pub(super) fn set_offset(&mut self, offset: i64) {
        if !self.session.is_dual() {
            return;
        }
        if self.frame_offset != offset {
            self.frame_offset = offset;
            self.seek_to_master(self.master_frame);
        }
    }

    pub(super) fn set_sync_mode(&mut self, mode: SyncMode) {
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

    pub(super) fn timeline_bounds(&self) -> (usize, bool) {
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

    pub(super) fn toggle_play(&mut self) {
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

    pub(super) fn drain_worker_events(&mut self) {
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

    pub(super) fn drive_playback(&mut self, ctx: &egui::Context) {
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

    pub(super) fn poll_async_tasks(&mut self, ctx: &egui::Context) {
        if let Some(outcome) = self.file_dialog.poll()
            && let Some(path) = outcome.path
        {
            self.load_into_slot(ctx, outcome.slot, path);
        }
        self.info_panel.poll();
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::types::FramePlanes;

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
