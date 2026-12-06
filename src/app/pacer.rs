//! Pure-Rust PTS playback pacer and unified frame/timestamp formatting helpers.

use std::time::Duration;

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

/// Unified frame counter string shared identically between the Inspector and bottom transport bar.
pub fn format_frame_counter(cur_idx: usize, indexed_total: usize, index_complete: bool) -> String {
    if indexed_total == 0 {
        if index_complete {
            "0 / 0".to_string()
        } else {
            format!("{cur_idx} / 0+ (idx...)")
        }
    } else if !index_complete {
        format!("{cur_idx} / {indexed_total}+ (idx...)")
    } else if indexed_total == 1 {
        format!("{cur_idx} / 1 (still)")
    } else {
        format!("{cur_idx} / {indexed_total} (0..{})", indexed_total - 1)
    }
}

pub(super) fn format_pts_ns(pts_ns: i64) -> String {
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
    fn unified_frame_counter_formats_consistently() {
        assert_eq!(format_frame_counter(23, 44, true), "23 / 44 (0..43)");
        assert_eq!(format_frame_counter(0, 1, true), "0 / 1 (still)");
        assert_eq!(format_frame_counter(5, 20, false), "5 / 20+ (idx...)");
        assert_eq!(format_frame_counter(0, 0, true), "0 / 0");
    }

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
