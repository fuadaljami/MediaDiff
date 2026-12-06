//! Top toolbar controls and status/warning banners.

use eframe::egui;

use crate::decoder::sync::SyncMode;
use crate::renderer::color::{ResolvedColorParams, diff_color_space_mismatch_warning};
use crate::renderer::pipeline::{CompareMode, ComposeShaderMode, DiffVisualMode, StreamId};
use crate::renderer::transform::FrameGeometry;

use super::MediaDiffApp;

impl MediaDiffApp {
    pub(super) fn show_top_toolbar(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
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

    pub(super) fn show_banners(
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
