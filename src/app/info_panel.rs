//! Collapsible in-app Media Info Diff bottom panel powered off-thread by `src/decoder/info.rs`.

use std::path::PathBuf;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui;

use crate::decoder::info::{
    self, DiffOptions, DiffStatus, FieldDiff, MediaDiffReport, MediaInfo,
};

struct InfoJobResult {
    job_id: u64,
    info_a: Option<MediaInfo>,
    info_b: Option<MediaInfo>,
    error: Option<String>,
}

/// Manages off-thread media info extraction, caching, live diffing, and bottom panel rendering.
pub struct MediaInfoPanelState {
    pub open: bool,
    pub strict: bool,
    info_a: Option<MediaInfo>,
    info_b: Option<MediaInfo>,
    report: Option<MediaDiffReport>,
    error: Option<String>,
    loading: bool,
    job_id: u64,
    rx: Option<mpsc::Receiver<InfoJobResult>>,
    copied_until: Option<Instant>,
}

impl Default for MediaInfoPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl MediaInfoPanelState {
    pub fn new() -> Self {
        Self {
            open: false,
            strict: false,
            info_a: None,
            info_b: None,
            report: None,
            error: None,
            loading: false,
            job_id: 0,
            rx: None,
            copied_until: None,
        }
    }

    /// Starts off-thread metadata extraction for any loaded paths and discards stale in-flight jobs.
    pub fn refresh(
        &mut self,
        ctx: &egui::Context,
        path_a: Option<PathBuf>,
        path_b: Option<PathBuf>,
    ) {
        self.job_id = self.job_id.wrapping_add(1);
        let job_id = self.job_id;
        self.error = None;
        self.report = None;

        if path_a.is_none() && path_b.is_none() {
            self.info_a = None;
            self.info_b = None;
            self.loading = false;
            self.rx = None;
            return;
        }

        self.loading = true;
        let (tx, rx) = mpsc::sync_channel::<InfoJobResult>(1);
        let ctx_clone = ctx.clone();

        let spawned = thread::Builder::new()
            .name("mediadiff-info-extract".into())
            .spawn(move || {
                let mut errors = Vec::new();
                let info_a = match path_a {
                    Some(ref p) => match info::extract_media_info(p) {
                        Ok(i) => Some(i),
                        Err(e) => {
                            errors.push(format!("Stream A: {e:#}"));
                            None
                        }
                    },
                    None => None,
                };
                let info_b = match path_b {
                    Some(ref p) => match info::extract_media_info(p) {
                        Ok(i) => Some(i),
                        Err(e) => {
                            errors.push(format!("Stream B: {e:#}"));
                            None
                        }
                    },
                    None => None,
                };
                let error = if errors.is_empty() {
                    None
                } else {
                    Some(errors.join(" | "))
                };
                let _ = tx.send(InfoJobResult {
                    job_id,
                    info_a,
                    info_b,
                    error,
                });
                ctx_clone.request_repaint();
            });

        if spawned.is_ok() {
            self.rx = Some(rx);
        } else {
            self.loading = false;
            self.error = Some("Failed to spawn metadata extraction thread".to_string());
        }
    }

    /// Non-blocking poll for completed off-thread extraction.
    pub fn poll(&mut self) {
        let Some(rx) = &self.rx else {
            return;
        };
        match rx.try_recv() {
            Ok(res) => {
                self.rx = None;
                if res.job_id != self.job_id {
                    return;
                }
                self.loading = false;
                self.info_a = res.info_a;
                self.info_b = res.info_b;
                self.error = res.error;
                self.recompute_diff();
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                self.rx = None;
                self.loading = false;
            }
        }
    }

    /// Swaps cached Stream A ↔ Stream B metadata and recomputes the diff instantaneously in memory.
    pub fn on_swap(&mut self) {
        std::mem::swap(&mut self.info_a, &mut self.info_b);
        self.recompute_diff();
    }

    /// Recomputes `self.report` from cached `(info_a, info_b)` when `strict` changes or swap occurs.
    pub fn recompute_diff(&mut self) {
        self.report = match (&self.info_a, &self.info_b) {
            (Some(a), Some(b)) => Some(info::diff_media_info(
                a,
                b,
                &DiffOptions {
                    strict: self.strict,
                    extra_ignored_fields: Vec::new(),
                },
            )),
            _ => None,
        };
    }

    /// Returns `(substantive_diff_count, noise_diff_count)` when a dual-file diff report is ready.
    pub fn diff_counts(&self) -> Option<(usize, usize)> {
        self.report
            .as_ref()
            .map(|r| (r.diffs.len(), r.noise_diffs.len()))
    }

    /// Renders the collapsible bottom Media Info Diff panel when `self.open` is true.
    pub fn show(&mut self, ui: &mut egui::Ui) {
        if !self.open {
            return;
        }

        let ctx = ui.ctx().clone();
        egui::Panel::bottom("media_info_diff_panel")
            .resizable(true)
            .default_size(245.0)
            .size_range(120.0..=520.0)
            .show(ui, |ui| {
                // Header toolbar
                ui.horizontal_wrapped(|ui| {
                    ui.label(egui::RichText::new("Media Info Diff").strong());

                    if self.loading {
                        ui.spinner();
                        ui.label("Extracting metadata...");
                    } else if let Some(ref rep) = self.report {
                        if rep.identical {
                            badge(
                                ui,
                                "IDENTICAL",
                                egui::Color32::from_rgb(35, 130, 65),
                                egui::Color32::WHITE,
                            );
                        } else {
                            badge(
                                ui,
                                &format!("{} DIFF{}", rep.diffs.len(), if rep.diffs.len() == 1 { "" } else { "S" }),
                                egui::Color32::from_rgb(190, 110, 20),
                                egui::Color32::WHITE,
                            );
                        }
                        if !rep.noise_diffs.is_empty() {
                            badge(
                                ui,
                                &format!("+{} noise", rep.noise_diffs.len()),
                                egui::Color32::from_rgb(65, 72, 85),
                                egui::Color32::LIGHT_GRAY,
                            );
                        }
                    }

                    ui.separator();

                    let mut strict = self.strict;
                    if ui
                        .checkbox(&mut strict, "Strict (include noise)")
                        .on_hover_text("Include filename, size, mtime, and encoder tags in substantive diffs")
                        .changed()
                    {
                        self.strict = strict;
                        self.recompute_diff();
                    }

                    if let Some(ref rep) = self.report {
                        let copied_active = self
                            .copied_until
                            .is_some_and(|t| Instant::now() < t);
                        let copy_label = if copied_active {
                            "Copied Markdown!"
                        } else {
                            "Copy as Markdown"
                        };
                        if ui.button(copy_label).clicked() {
                            ctx.copy_text(info::render_markdown(rep));
                            self.copied_until = Some(Instant::now() + Duration::from_secs(2));
                            ctx.request_repaint_after(Duration::from_secs(2));
                        }
                    }

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Close (I)").clicked() {
                            self.open = false;
                        }
                    });
                });

                ui.separator();

                if let Some(ref err) = self.error {
                    ui.label(
                        egui::RichText::new(format!("Metadata error: {err}"))
                            .color(egui::Color32::from_rgb(240, 110, 110)),
                    );
                }

                // Stream summary badges strip
                if self.info_a.is_some() || self.info_b.is_some() {
                    ui.horizontal_wrapped(|ui| {
                        if let Some(ref ia) = self.info_a {
                            show_stream_badges(ui, "A", ia);
                        }
                        if self.info_a.is_some() && self.info_b.is_some() {
                            ui.separator();
                        }
                        if let Some(ref ib) = self.info_b {
                            show_stream_badges(ui, "B", ib);
                        }
                    });
                    ui.separator();
                }

                // Scrollable diff tables
                egui::ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
                    if let Some(ref rep) = self.report {
                        if rep.diffs.is_empty() {
                            ui.label(
                                egui::RichText::new("No substantive metadata differences detected.")
                                    .color(egui::Color32::from_rgb(130, 215, 145)),
                            );
                        } else {
                            render_diff_grid(ui, "substantive_diffs_grid", &rep.diffs);
                        }

                        if !rep.noise_diffs.is_empty() {
                            ui.add_space(6.0);
                            egui::CollapsingHeader::new(format!(
                                "Noise Differences ({}) — excluded by default",
                                rep.noise_diffs.len()
                            ))
                            .id_salt("media_info_noise_diffs")
                            .default_open(self.strict)
                            .show(ui, |ui| {
                                render_diff_grid(ui, "noise_diffs_grid", &rep.noise_diffs);
                            });
                        }
                    } else if let Some(single) = self.info_a.as_ref().or(self.info_b.as_ref()) {
                        let slot_label = if self.info_a.is_some() { "A" } else { "B" };
                        let other_label = if self.info_a.is_some() { "B" } else { "A" };
                        ui.label(format!(
                            "Loaded Stream {slot_label}: {} ({}, {} streams). Open Stream {other_label} to view side-by-side metadata diff.",
                            single.filename, single.format_name, single.nb_streams
                        ));
                        if let Some(pidx) = single.primary_video_stream_index
                            && let Some(vs) = single
                                .video_streams
                                .iter()
                                .find(|v| v.stream_index == pidx)
                        {
                            ui.monospace(format!(
                                "Primary video: {} {}x{} (SAR {}, DAR {}), {}, {}, frames={}",
                                vs.codec_name,
                                vs.width,
                                vs.height,
                                vs.sar.format_ratio(),
                                vs.dar.format_ratio(),
                                vs.pixel_format,
                                vs.frame_rate_mode,
                                vs.frame_count
                            ));
                        }
                    } else if !self.loading {
                        ui.label("Load two media files to inspect side-by-side metadata differences.");
                    }
                });
            });
    }
}

fn badge(ui: &mut egui::Ui, text: &str, bg: egui::Color32, fg: egui::Color32) {
    ui.label(
        egui::RichText::new(format!(" {text} "))
            .small()
            .strong()
            .color(fg)
            .background_color(bg),
    );
}

fn show_stream_badges(ui: &mut egui::Ui, label: &str, info: &MediaInfo) {
    ui.label(egui::RichText::new(format!("{label}:")).strong());
    badge(
        ui,
        &info.format_name,
        egui::Color32::from_rgb(52, 58, 70),
        egui::Color32::from_rgb(220, 225, 235),
    );
    if let Some(pidx) = info.primary_video_stream_index
        && let Some(vs) = info.video_streams.iter().find(|v| v.stream_index == pidx)
    {
        let depth = vs
            .bit_depth
            .map(|d| format!(" {d}-bit"))
            .unwrap_or_default();
        badge(
            ui,
            &format!("V: {} {}x{}{depth}", vs.codec_name, vs.width, vs.height),
            egui::Color32::from_rgb(40, 82, 128),
            egui::Color32::WHITE,
        );
        if !vs.hdr.is_empty()
            || matches!(
                vs.color.color_transfer.as_deref(),
                Some("smpte2084" | "arib-std-b67")
            )
        {
            badge(
                ui,
                "HDR",
                egui::Color32::from_rgb(175, 85, 10),
                egui::Color32::WHITE,
            );
        }
    }
    if !info.audio_streams.is_empty() {
        badge(
            ui,
            &format!("A: {}", info.audio_streams.len()),
            egui::Color32::from_rgb(45, 95, 75),
            egui::Color32::WHITE,
        );
    }
    if !info.subtitle_streams.is_empty() {
        badge(
            ui,
            &format!("S: {}", info.subtitle_streams.len()),
            egui::Color32::from_rgb(90, 70, 120),
            egui::Color32::WHITE,
        );
    }
    if !info.chapters.is_empty() {
        badge(
            ui,
            &format!("Ch: {}", info.chapters.len()),
            egui::Color32::from_rgb(75, 75, 85),
            egui::Color32::LIGHT_GRAY,
        );
    }
}

fn render_diff_grid(ui: &mut egui::Ui, id: &str, rows: &[FieldDiff]) {
    egui::Grid::new(id)
        .striped(true)
        .min_col_width(90.0)
        .spacing([12.0, 4.0])
        .show(ui, |ui| {
            ui.label(egui::RichText::new("Field").strong());
            ui.label(egui::RichText::new("Stream A").strong());
            ui.label(egui::RichText::new("Stream B").strong());
            ui.label(egui::RichText::new("Status").strong());
            ui.end_row();

            for d in rows {
                ui.monospace(&d.field);
                ui.monospace(d.value_a.as_deref().unwrap_or("—"));
                ui.monospace(d.value_b.as_deref().unwrap_or("—"));
                let (status_str, bg, fg) = match d.status {
                    DiffStatus::Changed => (
                        "Changed",
                        egui::Color32::from_rgb(165, 100, 20),
                        egui::Color32::WHITE,
                    ),
                    DiffStatus::OnlyInA => (
                        "Only in A",
                        egui::Color32::from_rgb(160, 55, 55),
                        egui::Color32::WHITE,
                    ),
                    DiffStatus::OnlyInB => (
                        "Only in B",
                        egui::Color32::from_rgb(45, 105, 165),
                        egui::Color32::WHITE,
                    ),
                };
                badge(ui, status_str, bg, fg);
                ui.end_row();
            }
        });
}
