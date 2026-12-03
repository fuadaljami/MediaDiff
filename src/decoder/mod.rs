//! Decoder, background indexer, frame cache, sync coordinator, and Media Info Diff modules.

pub mod cache;
pub mod index;
pub mod info;
pub mod sync;
pub mod types;
pub mod worker;

use rsmpeg::avformat::AVFormatContextInput;
use rsmpeg::ffi;

/// Nanoseconds per second.
pub const NS_PER_SEC: i128 = 1_000_000_000;

/// Converts a timestamp `pts` in `time_base` units to integer nanoseconds using
/// overflow-safe `i128` arithmetic (never `f64`), rounding half away from zero.
///
/// Returns `None` if `pts == AV_NOPTS_VALUE` or `time_base.den <= 0`.
pub fn pts_to_ns(pts: i64, time_base: ffi::AVRational) -> Option<i64> {
    if pts == ffi::AV_NOPTS_VALUE || time_base.den <= 0 {
        return None;
    }
    let num = i128::from(pts) * i128::from(time_base.num) * NS_PER_SEC;
    let den = i128::from(time_base.den);
    let rounded = if num >= 0 {
        (num + den / 2) / den
    } else {
        (num - den / 2) / den
    };
    i64::try_from(rounded).ok()
}

/// Converts an integer nanosecond timestamp back to `time_base` units using
/// overflow-safe `i128` arithmetic (never `f64`).
///
/// Returns `None` if `time_base.num <= 0` or `time_base.den <= 0`.
pub fn ns_to_pts(ns: i64, time_base: ffi::AVRational) -> Option<i64> {
    if time_base.num <= 0 || time_base.den <= 0 {
        return None;
    }
    let num = i128::from(ns) * i128::from(time_base.den);
    let den = i128::from(time_base.num) * NS_PER_SEC;
    let rounded = if num >= 0 {
        (num + den / 2) / den
    } else {
        (num - den / 2) / den
    };
    i64::try_from(rounded).ok()
}

/// Safely returns stream references without triggering UB in `rsmpeg`'s
/// `AVFormatContextInput::streams()` when a corrupt or empty container has
/// `nb_streams == 0` and `streams == NULL`.
pub fn format_streams<'a>(
    ictx: &'a AVFormatContextInput,
) -> &'a [rsmpeg::avformat::AVStreamRef<'a>] {
    if ictx.nb_streams == 0 || ictx.streams.is_null() {
        &[]
    } else {
        ictx.streams()
    }
}

/// Safely returns mutable stream references without triggering UB when `nb_streams == 0`.
pub fn format_streams_mut<'a>(
    ictx: &'a mut AVFormatContextInput,
) -> &'a mut [rsmpeg::avformat::AVStreamMut<'a>] {
    if ictx.nb_streams == 0 || ictx.streams.is_null() {
        &mut []
    } else {
        ictx.streams_mut()
    }
}

/// Selects the primary video stream index, strictly ignoring streams carrying
/// `AV_DISPOSITION_ATTACHED_PIC` (embedded cover art).
///
/// Prefers a non-attached-pic video stream marked `AV_DISPOSITION_DEFAULT` if present;
/// otherwise returns the first non-attached-pic video stream.
pub fn select_primary_video_stream(ictx: &AVFormatContextInput) -> Option<usize> {
    let mut fallback: Option<usize> = None;
    for (idx, stream) in format_streams(ictx).iter().enumerate() {
        if stream.codecpar.is_null() {
            continue;
        }
        let codecpar = stream.codecpar();
        if codecpar.codec_type != ffi::AVMEDIA_TYPE_VIDEO {
            continue;
        }
        let disp = stream.disposition as u32;
        if (disp & ffi::AV_DISPOSITION_ATTACHED_PIC) != 0 {
            continue;
        }
        if (disp & ffi::AV_DISPOSITION_DEFAULT) != 0 {
            return Some(idx);
        }
        if fallback.is_none() {
            fallback = Some(idx);
        }
    }
    fallback
}

/// Converts a filesystem path into a UTF-8 `CString` for FFmpeg `avformat_open_input`.
pub(crate) fn path_to_cstring(path: &std::path::Path) -> anyhow::Result<std::ffi::CString> {
    let s = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("path contains invalid UTF-8: {}", path.display()))?;
    std::ffi::CString::new(s)
        .map_err(|_| anyhow::anyhow!("path contains interior NUL byte: {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pts_to_ns_handles_large_values_without_overflow() {
        // 10 hours at 90 kHz timebase
        let tb = ffi::AVRational { num: 1, den: 90_000 };
        let ten_hours_pts = 10_i64 * 3600 * 90_000;
        assert_eq!(pts_to_ns(ten_hours_pts, tb), Some(36_000_000_000_000));

        // 23.976 fps (1001/24000) frame 1 -> 41_708_333 ns
        let tb_ntsc = ffi::AVRational {
            num: 1001,
            den: 24_000,
        };
        assert_eq!(pts_to_ns(1, tb_ntsc), Some(41_708_333));

        // Negative PTS (e.g. MP4 edit-list pre-roll)
        assert_eq!(pts_to_ns(-1, tb_ntsc), Some(-41_708_333));

        // AV_NOPTS_VALUE returns None
        assert_eq!(pts_to_ns(ffi::AV_NOPTS_VALUE, tb), None);

        // Extreme timestamp that would lose precision in f64 (53-bit significand)
        let exact_ns_tb = ffi::AVRational {
            num: 1,
            den: 1_000_000_000,
        };
        let huge = (1_i64 << 55) + 7;
        assert_eq!(pts_to_ns(huge, exact_ns_tb), Some(huge));
    }

    #[test]
    fn ns_to_pts_roundtrips() {
        let tb = ffi::AVRational { num: 1, den: 90_000 };
        assert_eq!(ns_to_pts(1_000_000_000, tb), Some(90_000));
        assert_eq!(ns_to_pts(-500_000_000, tb), Some(-45_000));
    }
}
