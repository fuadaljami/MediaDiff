//! Central GPU video canvas, empty drop zone, interactive pan/zoom/split, and canvas overlays.

use std::sync::Arc;

use eframe::egui;
use eframe::egui_wgpu;

use crate::renderer::color::ResolvedColorParams;
use crate::renderer::pipeline::{
    CompareMode, ComposeParams, ComposeShaderMode, RendererResources, StreamId, StreamPaintInput,
    VideoPaintCallback,
};
use crate::renderer::probe::{DualPixelProbeResult, probe_dual_at_screen_pt};
use crate::renderer::transform::{DualViewportTransform, FrameGeometry, ViewportPixels};

use super::MediaDiffApp;

const MIN_ZOOM: f64 = 0.05;
const MAX_ZOOM: f64 = 64.0;
const CANVAS_BG_COLOR: [f32; 4] = [0.09, 0.095, 0.11, 1.0];

impl MediaDiffApp {
    fn clear_gpu_streams(frame: &eframe::Frame) {
        if let Some(rs) = frame.wgpu_render_state() {
            let mut renderer = rs.renderer.write();
            if let Some(resources) = renderer.callback_resources.get_mut::<RendererResources>() {
                resources.clear_stream(&rs.device, StreamId::A);
                resources.clear_stream(&rs.device, StreamId::B);
            }
        }
    }

    pub(super) fn effective_shader_mode(&self, hold_override: Option<StreamId>) -> ComposeShaderMode {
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

    pub(super) fn show_video_canvas(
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
