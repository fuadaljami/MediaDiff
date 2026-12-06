//! Dual-video `eframe` GPU comparison viewer (`MediaDiffApp`).
//!
//! Connects Milestone 1's non-blocking decoder workers / sync coordinator to the two-pass
//! `eframe::wgpu` renderer, pure-Rust PTS [`PlaybackPacer`], all 6 v0.1 comparison modes,
//! independent per-stream color overrides, Dual CPU Cursor Pixel Probe, `rfd` async file pickers,
//! Windows Explorer drag-and-drop, and the off-thread in-app Media Info Diff bottom panel.

pub mod file_dialog;
pub mod info_panel;

mod canvas;
mod input;
mod inspector;
mod pacer;
mod session;
mod toolbar;
mod transport;

pub use self::pacer::{PacerAction, PlaybackPacer, format_frame_counter};

use std::path::{Path, PathBuf};
use std::time::Instant;

use eframe::egui;
use eframe::wgpu;

use crate::decoder::sync::SyncMode;
use crate::renderer::color::resolve_color_params_for_frame;
use crate::renderer::pipeline::{CompareMode, DiffVisualMode, SamplingMode};
use crate::renderer::probe::DualPixelProbeResult;

use self::file_dialog::FileDialogManager;
use self::info_panel::MediaInfoPanelState;
use self::session::{DecoderSession, EpochTracker, StreamSlot};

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
