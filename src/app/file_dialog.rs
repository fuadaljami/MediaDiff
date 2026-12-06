//! Non-blocking native file picker built on `rfd::AsyncFileDialog`.
//!
//! Strictly follows `AGENTS.md`: `AsyncFileDialog::pick_file()` is constructed and started
//! on the main UI thread (binding the parent window handle from `eframe::Frame`), and its
//! `Send` future is awaited on a helper `std::thread` via `pollster::block_on` so the GUI
//! event loop never stalls.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use eframe::egui;

use crate::renderer::pipeline::StreamId;

const MEDIA_EXTENSIONS: &[&str] = &[
    "mp4", "mkv", "mov", "webm", "ts", "m2ts", "avi", "m4v", "flv", "wmv", "mpg", "mpeg", "y4m",
    "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff",
];

/// Outcome delivered back to the UI thread when a file dialog finishes or is cancelled.
#[derive(Debug, Clone)]
pub struct FileDialogOutcome {
    pub slot: StreamId,
    pub path: Option<PathBuf>,
}

/// Manages at most one active asynchronous native file picker dialog.
#[derive(Default)]
pub struct FileDialogManager {
    in_flight: Option<StreamId>,
    rx: Option<mpsc::Receiver<FileDialogOutcome>>,
}

impl FileDialogManager {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns which slot currently has an open native file picker, if any.
    pub fn active_slot(&self) -> Option<StreamId> {
        self.in_flight
    }

    /// Spawns a native file picker for `slot` strictly on the main thread and awaits its
    /// `Send` future off-thread without blocking `eframe`.
    pub fn open_file(
        &mut self,
        frame: &eframe::Frame,
        ctx: &egui::Context,
        slot: StreamId,
        initial_dir: Option<&Path>,
    ) {
        if self.in_flight.is_some() {
            return;
        }

        let title = match slot {
            StreamId::A => "Open Stream A — MediaDiff",
            StreamId::B => "Open Stream B — MediaDiff",
        };

        let mut dialog = rfd::AsyncFileDialog::new()
            .set_title(title)
            .set_parent(frame)
            .add_filter("Media Files", MEDIA_EXTENSIONS)
            .add_filter("All Files", &["*"]);

        if let Some(dir) = initial_dir
            && dir.is_dir()
        {
            dialog = dialog.set_directory(dir);
        }

        // Spawn the OS dialog strictly on the main thread; the returned future is `Send + 'static`.
        let fut = dialog.pick_file();

        let (tx, rx) = mpsc::sync_channel::<FileDialogOutcome>(1);
        let ctx_clone = ctx.clone();

        let spawn_res = thread::Builder::new()
            .name("mediadiff-file-dialog".into())
            .spawn(move || {
                let picked = pollster::block_on(fut).map(|fh| fh.path().to_path_buf());
                let _ = tx.send(FileDialogOutcome { slot, path: picked });
                ctx_clone.request_repaint();
            });

        if spawn_res.is_ok() {
            self.in_flight = Some(slot);
            self.rx = Some(rx);
        }
    }

    /// Non-blocking poll for completion of an active file dialog.
    pub fn poll(&mut self) -> Option<FileDialogOutcome> {
        let rx = self.rx.as_ref()?;
        match rx.try_recv() {
            Ok(outcome) => {
                self.in_flight = None;
                self.rx = None;
                Some(outcome)
            }
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.in_flight = None;
                self.rx = None;
                None
            }
        }
    }
}
