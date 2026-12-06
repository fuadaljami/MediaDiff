//! Bottom playback transport bar with play/pause, frame step, scrubber, and frame counter.

use eframe::egui;

use super::MediaDiffApp;
use super::pacer::format_frame_counter;

impl MediaDiffApp {
    pub(super) fn show_transport_panel(&mut self, ui: &mut egui::Ui) {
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
}
