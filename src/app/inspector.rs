//! Right-hand Inspector HUD panel: per-stream telemetry, color overrides, view controls, and Dual Cursor Pixel Probe.

use eframe::egui;

use crate::decoder::types::{DecodedFrame, FramePlanes};
use crate::renderer::color::{
    ColorMatrix, ColorRange, ResolvedColorParams, chroma_location_name,
};
use crate::renderer::pipeline::{ComposeShaderMode, SamplingMode};
use crate::renderer::probe::{DualPixelProbeResult, PixelProbeResult};
use crate::renderer::transform::DisplayOrientation;

use super::MediaDiffApp;
use super::pacer::{format_frame_counter, format_pts_ns};
use super::session::StreamSlot;

impl MediaDiffApp {
    pub(super) fn show_inspector_panel(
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
