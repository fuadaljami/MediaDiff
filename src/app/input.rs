//! Drag-and-drop file handling, keyboard shortcuts, and slot replacement chooser modal.

use std::path::PathBuf;

use eframe::egui;

use crate::renderer::pipeline::{CompareMode, StreamId};

use super::MediaDiffApp;

impl MediaDiffApp {
    pub(super) fn handle_dropped_files(&mut self, ctx: &egui::Context) {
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

    pub(super) fn handle_shortcuts(&mut self, ctx: &egui::Context) -> Option<StreamId> {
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

    pub(super) fn show_replace_drop_chooser(&mut self, ctx: &egui::Context) {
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
