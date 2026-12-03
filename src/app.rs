//! Minimal single-video `eframe` viewer for Milestone 2.
//!
//! Connects a non-blocking [`DecoderWorker`] (with `ctx.request_repaint()` wakeup) to the
//! two-pass `eframe::wgpu` renderer, pure-Rust PTS [`PlaybackPacer`], manual color override
//! controls, HDR / `swscale` / GPU-limit HUD warnings, and live CPU Cursor Pixel Probe.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;
use eframe::egui_wgpu;
use eframe::wgpu;

use crate::decoder::types::{DecodedFrame, FramePlanes};
use crate::decoder::worker::{DecoderWorker, EpochResult, SeekTarget, WorkerEvent};
use crate::renderer::color::{
    ColorMatrix, ColorOverride, ColorRange, ResolvedColorParams, chroma_location_name,
    resolve_color_params,
};
use crate::renderer::pipeline::{SamplingMode, StreamColorConfig, StreamId, VideoPaintCallback};
use crate::renderer::probe::{PixelProbeResult, probe_pixel_at_screen_pt};
use crate::renderer::transform::{ViewportPixels, ViewportTransform};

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
    ///
    /// If the frame arrived later than `frame_duration_ns` past its scheduled PTS deadline,
    /// sets `decode_limited = true` and re-anchors `(anchor_clock_ns, anchor_pts_ns)` so
    /// subsequent frames display smoothly without burst-skipping.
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

/// Minimal single-video GPU viewer application.
pub struct SingleVideoApp {
    path: PathBuf,
    worker: Option<DecoderWorker>,
    worker_error: Option<String>,
    gpu_error_slot: Arc<Mutex<Option<String>>>,
    target_format: wgpu::TextureFormat,

    current_frame: Option<Arc<DecodedFrame>>,
    next_epoch: u64,
    latest_requested_frame: usize,

    start_instant: Instant,
    pacer: PlaybackPacer,

    color_config: StreamColorConfig,
    sampling: SamplingMode,
    fit_mode: bool,
    zoom: f64,
    pan_px: [f64; 2],
    last_probe: Option<PixelProbeResult>,
}

impl SingleVideoApp {
    /// Initializes the single-video viewer and spawns its non-blocking `DecoderWorker`.
    pub fn new(cc: &eframe::CreationContext<'_>, path: PathBuf) -> Self {
        let target_format = cc
            .wgpu_render_state
            .as_ref()
            .map(|rs| rs.target_format)
            .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);

        let mut app = Self {
            path,
            worker: None,
            worker_error: None,
            gpu_error_slot: Arc::new(Mutex::new(None)),
            target_format,
            current_frame: None,
            next_epoch: 1,
            latest_requested_frame: 0,
            start_instant: Instant::now(),
            pacer: PlaybackPacer::new(),
            color_config: StreamColorConfig {
                override_cfg: ColorOverride::default(),
                version: 1,
            },
            sampling: SamplingMode::Auto,
            fit_mode: true,
            zoom: 1.0,
            pan_px: [0.0, 0.0],
            last_probe: None,
        };
        app.open_worker(&cc.egui_ctx, 0);
        app
    }

    fn now_ns(&self) -> u64 {
        self.start_instant.elapsed().as_nanos() as u64
    }

    fn alloc_epoch(&mut self) -> u64 {
        let ep = self.next_epoch;
        self.next_epoch += 1;
        ep
    }

    fn open_worker(&mut self, ctx: &egui::Context, seek_to_frame: usize) {
        self.pacer.pause();
        self.worker = None;
        self.worker_error = None;
        self.current_frame = None;
        if let Ok(mut slot) = self.gpu_error_slot.lock() {
            *slot = None;
        }

        let ctx_clone = ctx.clone();
        let wakeup: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            ctx_clone.request_repaint();
        });

        match DecoderWorker::spawn_with_wakeup(&self.path, Some(wakeup)) {
            Ok(worker) => {
                let epoch = self.alloc_epoch();
                worker.submit_seek(SeekTarget::FrameIndex(seek_to_frame as i64), epoch);
                self.latest_requested_frame = seek_to_frame;
                self.worker = Some(worker);
            }
            Err(e) => {
                self.worker_error = Some(format!("Failed to open {}: {e:#}", self.path.display()));
            }
        }
    }

    fn reload(&mut self, ctx: &egui::Context) {
        let target_idx = self
            .current_frame
            .as_ref()
            .map(|f| f.frame_index)
            .unwrap_or(self.latest_requested_frame);
        self.open_worker(ctx, target_idx);
    }

    fn seek_to_frame(&mut self, target_idx: i64) {
        self.pacer.pause();
        let clamped = target_idx.max(0);
        self.latest_requested_frame = clamped as usize;
        let epoch = self.alloc_epoch();
        if let Some(worker) = &self.worker {
            worker.submit_seek(SeekTarget::FrameIndex(clamped), epoch);
        }
    }

    fn step_forward(&mut self) {
        self.pacer.pause();
        let epoch = self.alloc_epoch();
        if let Some(worker) = &self.worker {
            worker.submit_advance(epoch);
        }
    }

    fn step_backward(&mut self) {
        let cur = self
            .current_frame
            .as_ref()
            .map(|f| f.frame_index as i64)
            .unwrap_or(0);
        self.seek_to_frame((cur - 1).max(0));
    }

    fn toggle_play(&mut self) {
        if self.pacer.is_playing() {
            self.pacer.pause();
            return;
        }
        let Some(frame) = &self.current_frame else {
            return;
        };
        let cur_idx = frame.frame_index;
        let cur_pts = frame.pts_ns;

        // If paused at the last frame of a finished index, restart from frame 0.
        let restart_from_zero = self.worker.as_ref().is_some_and(|worker| {
            let (total, complete) = worker.indexer_progress();
            complete && total > 1 && cur_idx + 1 >= total
        });
        if restart_from_zero {
            let epoch = self.alloc_epoch();
            if let Some(worker) = &self.worker {
                worker.submit_seek(SeekTarget::FrameIndex(0), epoch);
            }
            self.pacer.start(self.now_ns(), 0);
            return;
        }
        self.pacer.start(self.now_ns(), cur_pts);
    }

    fn estimated_frame_duration_ns(&self) -> i64 {
        if let Some(f) = &self.current_frame {
            if let Some(d) = f.duration_ns
                && d > 0
            {
                return d;
            }
            if let Some(worker) = &self.worker
                && let Some(next_entry) = worker.try_frame_entry(f.frame_index + 1)
            {
                let delta = next_entry.pts_ns - f.pts_ns;
                if delta > 0 {
                    return delta;
                }
            }
        }
        if let Some(worker) = &self.worker
            && let Some((num, den)) = worker.stream_info().avg_frame_rate
            && num > 0
            && den > 0
        {
            return ((i128::from(den) * 1_000_000_000) / i128::from(num)) as i64;
        }
        DEFAULT_FRAME_DURATION_NS
    }

    fn next_frame_due_pts_ns(&self) -> i64 {
        let Some(f) = &self.current_frame else {
            return 0;
        };
        if let Some(worker) = &self.worker
            && let Some(next_entry) = worker.try_frame_entry(f.frame_index + 1)
        {
            return next_entry.pts_ns;
        }
        f.pts_ns.saturating_add(self.estimated_frame_duration_ns())
    }

    fn drain_worker_events(&mut self) {
        let mut events = Vec::new();
        if let Some(worker) = &self.worker {
            while let Some(ev) = worker.try_recv_event() {
                events.push(ev);
            }
        }
        let now_ns = self.now_ns();
        let fallback_dur = self.estimated_frame_duration_ns();

        for WorkerEvent::EpochCompleted { epoch, result } in events {
            match result {
                EpochResult::Frame(frame) => {
                    let dur = frame.duration_ns.unwrap_or(fallback_dur);
                    let pts_ns = frame.pts_ns;
                    self.latest_requested_frame = frame.frame_index;
                    self.current_frame = Some(frame);
                    self.worker_error = None;
                    self.pacer.on_frame_delivered(now_ns, epoch, pts_ns, dur);
                }
                EpochResult::OutOfBounds { clamped_frame, .. } => {
                    if let Some(f) = clamped_frame {
                        self.latest_requested_frame = f.frame_index;
                        self.current_frame = Some(f);
                    }
                    self.pacer.on_eof();
                }
                EpochResult::Superseded => {
                    if self.pacer.in_flight_epoch() == Some(epoch) {
                        self.pacer.pause();
                    }
                }
                EpochResult::Error(msg) => {
                    self.worker_error = Some(msg);
                    self.pacer.pause();
                }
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
                let epoch = self.alloc_epoch();
                if let Some(worker) = &self.worker {
                    worker.submit_advance(epoch);
                    self.pacer.mark_advance_submitted(epoch);
                }
            }
            PacerAction::Wait(wait_dur) => {
                ctx.request_repaint_after(wait_dur);
            }
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (space, left, right, f5, key_one, key_fit) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Space),
                i.key_pressed(egui::Key::ArrowLeft),
                i.key_pressed(egui::Key::ArrowRight),
                i.key_pressed(egui::Key::F5),
                i.key_pressed(egui::Key::Num1),
                i.key_pressed(egui::Key::Num0) || i.key_pressed(egui::Key::F),
            )
        });

        if f5 {
            self.reload(ctx);
            return;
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
        if key_one {
            self.fit_mode = false;
            self.zoom = 1.0;
            self.pan_px = [0.0, 0.0];
        }
        if key_fit {
            self.fit_mode = true;
            self.pan_px = [0.0, 0.0];
        }
    }

    fn resolved_color(&self, frame: &DecodedFrame) -> ResolvedColorParams {
        let effective_override = match &frame.planes {
            FramePlanes::Rgba8Fallback { .. } => ColorOverride::default(),
            FramePlanes::PlanarYuv { .. } => self.color_config.override_cfg,
        };
        resolve_color_params(&frame.color_info, effective_override)
    }

    fn show_banners(&self, ui: &mut egui::Ui, resolved: Option<&ResolvedColorParams>) {
        if let Some(res) = resolved
            && res.is_hdr_transfer
        {
            egui::Panel::top("hdr_warning_banner")
                .frame(
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgb(175, 85, 10))
                        .inner_margin(egui::Margin::symmetric(12, 6)),
                )
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!(
                                "HDR STREAM ({}) — UN-TONEMAPPED SDR PREVIEW (signal-referred values shown directly without tone mapping)",
                                res.transfer_name.to_uppercase()
                            ))
                            .strong()
                            .color(egui::Color32::WHITE),
                        );
                    });
                });
        }

        if let Some(res) = resolved
            && let Some(warn) = &res.unsupported_matrix_warning
        {
            egui::Panel::top("unsupported_matrix_banner")
                .frame(
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgb(120, 75, 15))
                        .inner_margin(egui::Margin::symmetric(12, 5)),
                )
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(format!("Color warning: {warn}"))
                            .strong()
                            .color(egui::Color32::WHITE),
                    );
                });
        }

        let gpu_err = self.gpu_error_slot.lock().ok().and_then(|g| g.clone());
        if let Some(err) = gpu_err {
            egui::Panel::top("gpu_error_banner")
                .frame(
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgb(165, 30, 30))
                        .inner_margin(egui::Margin::symmetric(12, 6)),
                )
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(format!("GPU Renderer Error: {err}"))
                            .strong()
                            .color(egui::Color32::WHITE),
                    );
                });
        }

        if let Some(err) = &self.worker_error {
            egui::Panel::top("worker_error_banner")
                .frame(
                    egui::Frame::NONE
                        .fill(egui::Color32::from_rgb(150, 28, 28))
                        .inner_margin(egui::Margin::symmetric(12, 6)),
                )
                .show(ui, |ui| {
                    ui.label(
                        egui::RichText::new(format!("Decoder Error: {err}"))
                            .strong()
                            .color(egui::Color32::WHITE),
                    );
                });
        }
    }

    fn show_inspector_panel(
        &mut self,
        ui: &mut egui::Ui,
        frame: Option<&Arc<DecodedFrame>>,
        resolved: Option<&ResolvedColorParams>,
    ) {
        let ctx = ui.ctx().clone();
        let (indexed_total, index_complete) = self
            .worker
            .as_ref()
            .map(|w| w.indexer_progress())
            .unwrap_or((0, false));

        egui::Panel::right("inspector_hud")
            .resizable(true)
            .default_size(285.0)
            .size_range(180.0..=520.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Inspector");
                    let file_name = self
                        .path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| self.path.display().to_string());
                    ui.label(egui::RichText::new(file_name).strong());
                    ui.separator();

                    if let (Some(f), Some(res)) = (frame, resolved) {
                        // Frame telemetry
                        ui.label(egui::RichText::new("Frame").strong());
                        let total_str = if index_complete {
                            format!("{indexed_total}")
                        } else {
                            format!("{indexed_total}+ (indexing...)")
                        };
                        ui.monospace(format!("Index : {} / {total_str}", f.frame_index));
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
                                ui.monospace(format!(" ({sz} B)"));
                            }
                        });
                        ui.monospace(format!(
                            "Coded : {}x{} (SAR {}:{})",
                            f.width, f.height, f.sample_aspect_ratio.0, f.sample_aspect_ratio.1
                        ));
                        if f.display_matrix.is_some() {
                            let ori = crate::renderer::transform::DisplayOrientation::from_display_matrix(
                                f.display_matrix,
                            );
                            ui.monospace(format!(
                                "Orient: {:.0} deg{}",
                                ori.rotation_deg(),
                                if ori.is_flipped() { " + flip" } else { "" }
                            ));
                        }
                        let active_filter = if self.sampling.use_nearest(self.zoom) {
                            "Nearest"
                        } else {
                            "Bilinear"
                        };
                        ui.monospace(format!(
                            "Zoom  : {:.0}% ({active_filter})",
                            self.zoom * 100.0
                        ));

                        if self.pacer.is_decode_limited() {
                            ui.label(
                                egui::RichText::new("DECODE-LIMITED")
                                    .strong()
                                    .color(egui::Color32::BLACK)
                                    .background_color(egui::Color32::from_rgb(245, 190, 50)),
                            );
                        }

                        ui.separator();

                        // Color metadata + manual overrides
                        ui.label(egui::RichText::new("Color Pipeline").strong());
                        let is_swscale_fallback = matches!(
                            &f.planes,
                            FramePlanes::Rgba8Fallback {
                                swscale_used: true,
                                ..
                            }
                        );
                        match &f.planes {
                            FramePlanes::PlanarYuv { format, .. } => {
                                ui.monospace(format!(
                                    "Format: {format:?} ({}-bit)",
                                    format.bit_depth()
                                ));
                            }
                            FramePlanes::Rgba8Fallback {
                                source_pix_fmt,
                                swscale_used,
                                ..
                            } => {
                                ui.monospace(format!("Format: {source_pix_fmt} (RGBA8)"));
                                if *swscale_used {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "SWSCALE FALLBACK ({source_pix_fmt})"
                                        ))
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
                            "Range : {} ({})",
                            res.range.label(),
                            res.range_provenance.label()
                        ));
                        ui.monospace(format!(
                            "Chroma: {}",
                            chroma_location_name(res.chroma_location)
                        ));
                        ui.monospace(format!("Trc   : {}", res.transfer_name));

                        let mut changed = false;
                        ui.add_enabled_ui(!is_swscale_fallback, |ui| {
                            ui.horizontal(|ui| {
                                ui.label("Matrix:");
                                let selected = match self.color_config.override_cfg.matrix {
                                    None => "Auto",
                                    Some(m) => m.label(),
                                };
                                egui::ComboBox::from_id_salt("matrix_override")
                                    .selected_text(selected)
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_value(
                                                &mut self.color_config.override_cfg.matrix,
                                                None,
                                                "Auto",
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                        for m in ColorMatrix::ALL {
                                            if ui
                                                .selectable_value(
                                                    &mut self.color_config.override_cfg.matrix,
                                                    Some(m),
                                                    m.label(),
                                                )
                                                .changed()
                                            {
                                                changed = true;
                                            }
                                        }
                                    });
                            });
                            ui.horizontal(|ui| {
                                ui.label("Range :");
                                let selected = match self.color_config.override_cfg.range {
                                    None => "Auto",
                                    Some(r) => r.label(),
                                };
                                egui::ComboBox::from_id_salt("range_override")
                                    .selected_text(selected)
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_value(
                                                &mut self.color_config.override_cfg.range,
                                                None,
                                                "Auto",
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                        for r in ColorRange::ALL {
                                            if ui
                                                .selectable_value(
                                                    &mut self.color_config.override_cfg.range,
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
                        if is_swscale_fallback {
                            ui.small(
                                "Manual color override is disabled on swscale fallback frames.",
                            );
                        }
                        if changed {
                            self.color_config.version = self.color_config.version.wrapping_add(1);
                            ctx.request_repaint();
                        }
                    } else {
                        ui.label("Decoding initial frame...");
                    }

                    ui.separator();

                    // View controls
                    ui.label(egui::RichText::new("View").strong());
                    ui.horizontal(|ui| {
                        if ui.button("Fit (0/F)").clicked() {
                            self.fit_mode = true;
                            self.pan_px = [0.0, 0.0];
                        }
                        if ui.button("1:1 (1)").clicked() {
                            self.fit_mode = false;
                            self.zoom = 1.0;
                            self.pan_px = [0.0, 0.0];
                        }
                        if ui.button("Reload (F5)").clicked() {
                            self.reload(&ctx);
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

                    // Live CPU Cursor Pixel Probe
                    ui.label(egui::RichText::new("Cursor Pixel Probe").strong());
                    if let Some(p) = self.last_probe {
                        ui.monospace(format!("Pixel : ({}, {})", p.coded_x, p.coded_y));
                        if let Some(raw) = p.raw_yuv {
                            ui.monospace(format!(
                                "Raw Y : {} ({}-bit)",
                                raw.y, raw.bit_depth
                            ));
                            ui.monospace(format!(
                                "Raw UV: Cb={} Cr={} @({},{})",
                                raw.cb, raw.cr, raw.chroma_x, raw.chroma_y
                            ));
                        }
                        ui.horizontal(|ui| {
                            let swatch =
                                egui::Color32::from_rgb(p.rgb_u8[0], p.rgb_u8[1], p.rgb_u8[2]);
                            let (rect, _) = ui.allocate_exact_size(
                                egui::vec2(16.0, 16.0),
                                egui::Sense::hover(),
                            );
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
                    } else {
                        ui.small("Hover over video frame to inspect pixels.");
                    }
                });
            });
    }

    fn show_transport_panel(&mut self, ui: &mut egui::Ui) {
        let (indexed_total, index_complete) = self
            .worker
            .as_ref()
            .map(|w| w.indexer_progress())
            .unwrap_or((0, false));
        let cur_idx = self
            .current_frame
            .as_ref()
            .map(|f| f.frame_index)
            .unwrap_or(self.latest_requested_frame);
        let max_idx = indexed_total.saturating_sub(1).max(cur_idx);

        egui::Panel::bottom("transport_bar")
            .frame(
                egui::Frame::side_top_panel(ui.style())
                    .inner_margin(egui::Margin::symmetric(10, 6)),
            )
            .show(ui, |ui| {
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
                    let slider_width = (ui.available_width() - 210.0).max(80.0);
                    let resp = ui.add_sized([slider_width, 20.0], slider);
                    if resp.changed() && scrub != cur_idx {
                        self.seek_to_frame(scrub as i64);
                    }

                    let suffix = if index_complete { "" } else { " (idx...)" };
                    ui.monospace(format!("{cur_idx} / {max_idx}{suffix}"));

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
    }

    fn show_video_canvas(
        &mut self,
        ui: &mut egui::Ui,
        frame: Option<Arc<DecodedFrame>>,
        resolved: Option<&ResolvedColorParams>,
    ) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(egui::Color32::from_rgb(23, 24, 28)))
            .show(ui, |ui| {
                let avail = ui.available_size();
                if avail.x <= 0.0 || avail.y <= 0.0 {
                    self.last_probe = None;
                    return;
                }
                let (rect, response) =
                    ui.allocate_exact_size(avail, egui::Sense::click_and_drag());

                let Some(frame) = frame else {
                    self.last_probe = None;
                    ui.painter().text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Loading video frame...",
                        egui::FontId::proportional(16.0),
                        egui::Color32::LIGHT_GRAY,
                    );
                    return;
                };

                let ppp = ui.pixels_per_point();
                let vp = ViewportPixels::from_points(
                    [rect.min.x, rect.min.y],
                    [rect.max.x, rect.max.y],
                    ppp,
                );
                let mut tf = ViewportTransform::new(
                    frame.width,
                    frame.height,
                    frame.sample_aspect_ratio,
                    frame.display_matrix,
                    vp,
                    self.zoom,
                    self.pan_px,
                );

                if self.fit_mode {
                    let fit = tf.fit_zoom();
                    self.zoom = fit;
                    self.pan_px = [0.0, 0.0];
                    tf.zoom = fit;
                    tf.pan_px = [0.0, 0.0];
                }

                // Mouse drag pan
                if response.dragged_by(egui::PointerButton::Primary) {
                    let delta = response.drag_delta();
                    if delta.x != 0.0 || delta.y != 0.0 {
                        self.fit_mode = false;
                        self.pan_px[0] += f64::from(delta.x) * f64::from(ppp);
                        self.pan_px[1] += f64::from(delta.y) * f64::from(ppp);
                        tf.pan_px = self.pan_px;
                    }
                }

                // Scroll-wheel zoom about exact cursor position
                if response.hovered() {
                    let scroll_y = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll_y.abs() > 0.01
                        && let Some(pointer) = ui.input(|i| i.pointer.hover_pos())
                    {
                        self.fit_mode = false;
                        let factor = (f64::from(scroll_y) * 0.0025).exp();
                        let new_zoom = (tf.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
                        let cursor_vp =
                            tf.screen_pt_to_viewport_px_continuous(pointer.x, pointer.y);
                        tf.zoom_about_viewport_px(cursor_vp, new_zoom);
                        self.zoom = tf.zoom;
                        self.pan_px = tf.pan_px;
                    }
                }

                // Live CPU Cursor Pixel Probe via shared ViewportTransform
                self.last_probe = if response.hovered() {
                    ui.input(|i| i.pointer.hover_pos()).and_then(|pos| {
                        resolved.and_then(|res| {
                            probe_pixel_at_screen_pt(&frame, res, &tf, pos.x, pos.y)
                        })
                    })
                } else {
                    None
                };

                // Submit two-pass GPU callback
                let callback = VideoPaintCallback {
                    stream_id: StreamId::A,
                    frame,
                    color_config: self.color_config,
                    transform: tf,
                    target_format: self.target_format,
                    sampling: self.sampling,
                    bg_color: CANVAS_BG_COLOR,
                    gpu_error_slot: Arc::clone(&self.gpu_error_slot),
                };
                ui.painter()
                    .add(egui_wgpu::Callback::new_paint_callback(rect, callback));
            });
    }
}

impl eframe::App for SingleVideoApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.drain_worker_events();
        self.handle_shortcuts(&ctx);
        self.drive_playback(&ctx);

        let frame = self.current_frame.clone();
        let resolved = frame.as_deref().map(|f| self.resolved_color(f));

        self.show_banners(ui, resolved.as_ref());
        self.show_transport_panel(ui);
        self.show_inspector_panel(ui, frame.as_ref(), resolved.as_ref());
        self.show_video_canvas(ui, frame, resolved.as_ref());
    }
}

/// Launches the native `eframe` single-video viewer with `Renderer::Wgpu` and `multisampling = 0`.
pub fn run_single_video_viewer(path: &Path) -> Result<(), eframe::Error> {
    let title = path
        .file_name()
        .map(|n| format!("MediaDiff — {}", n.to_string_lossy()))
        .unwrap_or_else(|| "MediaDiff".to_string());

    let native_options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        multisampling: 0,
        viewport: egui::ViewportBuilder::default()
            .with_title(&title)
            .with_inner_size([1280.0, 800.0]),
        ..Default::default()
    };

    let path_owned = path.to_path_buf();
    eframe::run_native(
        &title,
        native_options,
        Box::new(move |cc| Ok(Box::new(SingleVideoApp::new(cc, path_owned)))),
    )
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
        // instead of firing immediately and burst-skipping frames!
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
}
