//! Pure `rsmpeg` media metadata extraction, smart stream matching, and side-by-side diffing.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CStr;
use std::fmt::Write as _;
use std::path::Path;
use std::slice;
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result};
use rsmpeg::avcodec::{AVCodec, AVCodecContext};
use rsmpeg::avformat::{AVFormatContextInput, AVStreamRef};
use rsmpeg::avutil::AVDictionaryRef;
use rsmpeg::error::RsmpegError;
use rsmpeg::ffi;
use serde::{Deserialize, Serialize};

use crate::decoder::{
    format_streams, format_streams_mut, path_to_cstring, pts_to_ns, select_primary_video_stream,
};

/// Exact rational number (`num / den`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

impl Rational {
    pub fn new(num: i64, den: i64) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let g = gcd(num.unsigned_abs(), den.unsigned_abs()) as i64;
        let (mut n, mut d) = (num / g, den / g);
        if d < 0 {
            n = -n;
            d = -d;
        }
        Some(Self { num: n, den: d })
    }

    pub fn from_av(r: ffi::AVRational) -> Option<Self> {
        if r.num <= 0 || r.den <= 0 {
            return None;
        }
        Self::new(i64::from(r.num), i64::from(r.den))
    }

    pub fn as_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    pub fn format_ratio(self) -> String {
        format!("{}:{}", self.num, self.den)
    }

    pub fn format_fps(self) -> String {
        if self.den == 1 {
            format!("{} fps", self.num)
        } else {
            format!("{:.3} fps ({}/{})", self.as_f64(), self.num, self.den)
        }
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Frame rate mode classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrameRateMode {
    Constant,
    Variable,
    StillImage,
    Unknown,
}

impl std::fmt::Display for FrameRateMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Constant => f.write_str("CFR"),
            Self::Variable => f.write_str("VFR"),
            Self::StillImage => f.write_str("Still Image"),
            Self::Unknown => f.write_str("Unknown"),
        }
    }
}

/// Distinguishes container-declared exact frame counts from estimated ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value")]
pub enum FrameCount {
    Exact(u64),
    Estimated(u64),
    Unknown,
}

impl std::fmt::Display for FrameCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exact(n) => write!(f, "{n}"),
            Self::Estimated(n) => write!(f, "~{n} (estimated)"),
            Self::Unknown => f.write_str("Unknown"),
        }
    }
}

/// Distinguishes exact codec bitrate from MKV `BPS` tag fallbacks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "source")]
pub enum BitRate {
    Exact { bps: i64 },
    FromTag { bps: i64, tag: String },
    Unknown,
}

impl BitRate {
    pub fn bps(&self) -> Option<i64> {
        match self {
            Self::Exact { bps } | Self::FromTag { bps, .. } => Some(*bps),
            Self::Unknown => None,
        }
    }
}

/// Rounds a bitrate in bits-per-second to kilobits-per-second using `i128` to avoid overflow.
pub(crate) fn bps_to_kbps_rounded(bps: i64) -> i64 {
    let v = i128::from(bps);
    if v >= 0 {
        ((v + 500) / 1000) as i64
    } else {
        ((v - 500) / 1000) as i64
    }
}

impl std::fmt::Display for BitRate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Exact { bps } => write!(f, "{} kbps", bps_to_kbps_rounded(*bps)),
            Self::FromTag { bps, tag } => {
                write!(f, "{} kbps (tag: {tag})", bps_to_kbps_rounded(*bps))
            }
            Self::Unknown => f.write_str("Unknown"),
        }
    }
}

/// CICP color tags for a video stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorTags {
    pub color_space: Option<String>,
    pub color_primaries: Option<String>,
    pub color_transfer: Option<String>,
    pub color_range: Option<String>,
    pub chroma_location: Option<String>,
}

/// SMPTE ST 2086 mastering display color volume metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MasteringDisplayInfo {
    pub has_primaries: bool,
    pub has_luminance: bool,
    pub red_x: Option<f64>,
    pub red_y: Option<f64>,
    pub green_x: Option<f64>,
    pub green_y: Option<f64>,
    pub blue_x: Option<f64>,
    pub blue_y: Option<f64>,
    pub white_x: Option<f64>,
    pub white_y: Option<f64>,
    pub min_luminance: Option<f64>,
    pub max_luminance: Option<f64>,
}

/// CTA-861.3 Content Light Level metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentLightLevelInfo {
    pub max_cll: u32,
    pub max_fall: u32,
}

/// Dolby Vision decoder configuration record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DolbyVisionInfo {
    pub version_major: u8,
    pub version_minor: u8,
    pub profile: u8,
    pub level: u8,
    pub rpu_present: bool,
    pub el_present: bool,
    pub bl_present: bool,
    pub bl_signal_compatibility_id: u8,
}

/// Aggregated HDR metadata for a video stream.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HdrMetadata {
    pub mastering_display: Option<MasteringDisplayInfo>,
    pub content_light_level: Option<ContentLightLevelInfo>,
    pub dolby_vision: Option<DolbyVisionInfo>,
}

impl HdrMetadata {
    pub fn is_empty(&self) -> bool {
        self.mastering_display.is_none()
            && self.content_light_level.is_none()
            && self.dolby_vision.is_none()
    }
}

/// Display matrix rotation and flip metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayMatrixInfo {
    pub matrix: [i32; 9],
    pub rotation_deg: f64,
    pub h_flip: bool,
    pub v_flip: bool,
}

/// Video stream metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VideoStreamInfo {
    pub stream_index: usize,
    pub is_attached_pic: bool,
    pub is_default: bool,
    pub disposition_flags: Vec<String>,
    pub language: Option<String>,
    pub title: Option<String>,
    pub codec_name: String,
    pub codec_long_name: Option<String>,
    pub profile: Option<String>,
    pub level: Option<i32>,
    pub codec_tag: Option<String>,
    pub width: u32,
    pub height: u32,
    pub sar: Rational,
    pub dar: Rational,
    pub pixel_format: String,
    pub bit_depth: Option<u8>,
    pub avg_frame_rate: Option<Rational>,
    pub r_frame_rate: Option<Rational>,
    pub frame_rate_mode: FrameRateMode,
    pub frame_count: FrameCount,
    pub bit_rate: BitRate,
    pub duration_ns: Option<i64>,
    pub color: ColorTags,
    pub hdr: HdrMetadata,
    pub display_matrix: Option<DisplayMatrixInfo>,
    pub tags: BTreeMap<String, String>,
}

/// Audio stream metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioStreamInfo {
    pub stream_index: usize,
    pub is_default: bool,
    pub disposition_flags: Vec<String>,
    pub language: Option<String>,
    pub title: Option<String>,
    pub codec_name: String,
    pub profile: Option<String>,
    pub sample_rate: i32,
    pub channels: i32,
    pub channel_layout: Option<String>,
    pub sample_format: Option<String>,
    pub bit_rate: BitRate,
    pub tags: BTreeMap<String, String>,
}

/// Subtitle stream metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtitleStreamInfo {
    pub stream_index: usize,
    pub is_default: bool,
    pub disposition_flags: Vec<String>,
    pub language: Option<String>,
    pub title: Option<String>,
    pub codec_name: String,
    pub tags: BTreeMap<String, String>,
}

/// Container chapter entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChapterInfo {
    pub id: i64,
    pub start_ns: i64,
    pub end_ns: i64,
    pub title: Option<String>,
    pub tags: BTreeMap<String, String>,
}

/// Complete extracted media info for one file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaInfo {
    pub path: String,
    pub filename: String,
    pub file_size_bytes: u64,
    pub modified_epoch_secs: Option<u64>,
    pub format_name: String,
    pub format_long_name: String,
    pub duration_ns: Option<i64>,
    pub overall_bit_rate: Option<i64>,
    pub nb_streams: usize,
    pub primary_video_stream_index: Option<usize>,
    pub video_streams: Vec<VideoStreamInfo>,
    pub audio_streams: Vec<AudioStreamInfo>,
    pub subtitle_streams: Vec<SubtitleStreamInfo>,
    pub chapters: Vec<ChapterInfo>,
    pub tags: BTreeMap<String, String>,
}

/// Options controlling how differences are evaluated.
#[derive(Debug, Clone, Default)]
pub struct DiffOptions {
    /// When `false` (default), noise fields (`filename`, `size`, `mtime`, `encoder`) are
    /// reported separately in `noise_diffs` and excluded from `identical` / exit code.
    /// When `true` (`--strict`), noise fields count toward `diffs` and exit code.
    pub strict: bool,
    /// Additional field key prefixes to ignore (case-insensitive).
    pub extra_ignored_fields: Vec<String>,
}

/// Whether a field changed, was added, or was removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiffStatus {
    Changed,
    OnlyInA,
    OnlyInB,
}

/// Single field difference between File A and File B.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldDiff {
    pub field: String,
    pub value_a: Option<String>,
    pub value_b: Option<String>,
    pub status: DiffStatus,
    pub is_noise: bool,
}

/// Complete side-by-side metadata diff report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MediaDiffReport {
    pub identical: bool,
    pub strict: bool,
    pub diffs: Vec<FieldDiff>,
    pub noise_diffs: Vec<FieldDiff>,
    pub file_a: MediaInfo,
    pub file_b: MediaInfo,
}

/// Extracts complete container, stream, HDR, chapter, and tag metadata using pure `rsmpeg`.
pub fn extract_media_info(path: &Path) -> Result<MediaInfo> {
    let fs_meta = std::fs::metadata(path)
        .with_context(|| format!("failed to access file: {}", path.display()))?;
    if !fs_meta.is_file() {
        anyhow::bail!("path is not a regular file: {}", path.display());
    }
    let file_size_bytes = fs_meta.len();
    let modified_epoch_secs = fs_meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs());

    let c_path = path_to_cstring(path)?;
    let mut ictx = AVFormatContextInput::open(&c_path)
        .with_context(|| format!("FFmpeg failed to open media container: {}", path.display()))?;

    let filename = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());

    let (format_name, format_long_name) = if ictx.iformat.is_null() {
        ("unknown".to_string(), "Unknown".to_string())
    } else {
        let iformat = ictx.iformat();
        (
            cstr_opt(iformat.name).unwrap_or_else(|| "unknown".to_string()),
            cstr_opt(iformat.long_name).unwrap_or_else(|| "Unknown".to_string()),
        )
    };

    let av_tb = ffi::AVRational {
        num: 1,
        den: ffi::AV_TIME_BASE as i32,
    };
    let duration_ns = if ictx.duration > 0 && ictx.duration != ffi::AV_NOPTS_VALUE {
        pts_to_ns(ictx.duration, av_tb)
    } else {
        None
    };
    let overall_bit_rate = if ictx.bit_rate > 0 {
        Some(ictx.bit_rate)
    } else {
        None
    };

    let container_tags = dict_to_map(ictx.metadata());
    let streams = format_streams(&ictx);
    if streams.is_empty() {
        anyhow::bail!("media container contains no streams: {}", path.display());
    }
    let primary_video_stream_index = select_primary_video_stream(&ictx);
    let nb_streams = streams.len();
    let is_image_demuxer = is_still_image_format(&format_name);

    let mut video_streams = Vec::new();
    let mut audio_streams = Vec::new();
    let mut subtitle_streams = Vec::new();

    for (idx, stream) in streams.iter().enumerate() {
        if stream.codecpar.is_null() {
            continue;
        }
        let codecpar = stream.codecpar();
        match codecpar.codec_type {
            ffi::AVMEDIA_TYPE_VIDEO => {
                video_streams.push(extract_video_stream(
                    idx,
                    stream,
                    duration_ns,
                    is_image_demuxer,
                ));
            }
            ffi::AVMEDIA_TYPE_AUDIO => {
                audio_streams.push(extract_audio_stream(idx, stream));
            }
            ffi::AVMEDIA_TYPE_SUBTITLE => {
                subtitle_streams.push(extract_subtitle_stream(idx, stream));
            }
            _ => {}
        }
    }

    let chapters = extract_chapters(&ictx);

    // Sample up to 256 primary-video packets to classify CFR vs VFR accurately,
    // and probe first decoded frame side data if HDR/display_matrix metadata wasn't
    // already present in container-level `codecpar.coded_side_data`.
    if let Some(primary_idx) = primary_video_stream_index
        && let Some(vs) = video_streams
            .iter_mut()
            .find(|v| v.stream_index == primary_idx)
    {
        let sampled_pts = sample_video_packet_pts(&mut ictx, primary_idx, 256);
        vs.frame_rate_mode = classify_frame_rate_mode(
            &sampled_pts,
            vs.frame_count,
            is_image_demuxer,
            vs.avg_frame_rate,
            vs.r_frame_rate,
        );

        let needs_frame_probe = vs.hdr.mastering_display.is_none()
            || vs.hdr.content_light_level.is_none()
            || vs.display_matrix.is_none();
        if needs_frame_probe {
            probe_first_frame_side_data(&c_path, primary_idx, &mut vs.hdr, &mut vs.display_matrix);
        }
    }

    Ok(MediaInfo {
        path: path.display().to_string(),
        filename,
        file_size_bytes,
        modified_epoch_secs,
        format_name,
        format_long_name,
        duration_ns,
        overall_bit_rate,
        nb_streams,
        primary_video_stream_index,
        video_streams,
        audio_streams,
        subtitle_streams,
        chapters,
        tags: container_tags,
    })
}

fn is_still_image_format(format_name: &str) -> bool {
    format_name.split(',').any(|f| {
        matches!(
            f.trim(),
            "image2"
                | "png_pipe"
                | "jpeg_pipe"
                | "mjpeg_2000"
                | "webp_pipe"
                | "bmp_pipe"
                | "tiff_pipe"
                | "j2k_pipe"
                | "jxl_pipe"
        )
    })
}

fn extract_video_stream(
    idx: usize,
    stream: &AVStreamRef<'_>,
    container_duration_ns: Option<i64>,
    is_image_demuxer: bool,
) -> VideoStreamInfo {
    let codecpar = stream.codecpar();
    let tags = dict_to_map(stream.metadata());
    let disp = stream.disposition as u32;
    let is_attached_pic = (disp & ffi::AV_DISPOSITION_ATTACHED_PIC) != 0;
    let is_default = (disp & ffi::AV_DISPOSITION_DEFAULT) != 0;
    let disposition_flags = format_disposition_flags(disp);

    let (codec_name, codec_long_name) = codec_names(codecpar.codec_id);
    let profile = profile_name(codecpar.codec_id, codecpar.profile);
    let level = if codecpar.level != ffi::FF_LEVEL_UNKNOWN {
        Some(codecpar.level)
    } else {
        None
    };
    let codec_tag = format_codec_tag(codecpar.codec_tag);

    let width = codecpar.width.max(0) as u32;
    let height = codecpar.height.max(0) as u32;

    let sar = Rational::from_av(stream.sample_aspect_ratio)
        .or_else(|| Rational::from_av(codecpar.sample_aspect_ratio))
        .unwrap_or(Rational { num: 1, den: 1 });
    let dar = if width > 0 && height > 0 {
        Rational::new(i64::from(width) * sar.num, i64::from(height) * sar.den)
            .unwrap_or(Rational { num: 1, den: 1 })
    } else {
        Rational { num: 0, den: 1 }
    };

    let pix_fmt = codecpar.format;
    let pixel_format = cstr_opt(unsafe { ffi::av_get_pix_fmt_name(pix_fmt) })
        .unwrap_or_else(|| format!("unknown({pix_fmt})"));
    let bit_depth = unsafe {
        let desc = ffi::av_pix_fmt_desc_get(pix_fmt);
        if !desc.is_null() && (*desc).nb_components > 0 {
            Some((*desc).comp[0].depth as u8)
        } else {
            None
        }
    };

    let avg_frame_rate = Rational::from_av(stream.avg_frame_rate);
    let r_frame_rate = Rational::from_av(stream.r_frame_rate);

    let stream_duration_ns = if stream.duration > 0 && stream.duration != ffi::AV_NOPTS_VALUE {
        pts_to_ns(stream.duration, stream.time_base)
    } else {
        parse_duration_tag_ns(&tags).or(container_duration_ns)
    };

    let frame_count = if stream.nb_frames > 0 {
        FrameCount::Exact(stream.nb_frames as u64)
    } else if is_image_demuxer || is_attached_pic {
        FrameCount::Exact(1)
    } else if let Some(tag_frames) = find_tag_u64(&tags, "NUMBER_OF_FRAMES") {
        FrameCount::Estimated(tag_frames)
    } else if let (Some(dur_ns), Some(fps)) = (stream_duration_ns, avg_frame_rate.or(r_frame_rate)) {
        if dur_ns > 0 && fps.num > 0 && fps.den > 0 {
            let num = i128::from(dur_ns) * i128::from(fps.num);
            let den = i128::from(fps.den) * crate::decoder::NS_PER_SEC;
            let est = ((num.saturating_add(den / 2)) / den).clamp(0, u64::MAX as i128) as u64;
            FrameCount::Estimated(est.max(1))
        } else {
            FrameCount::Unknown
        }
    } else {
        FrameCount::Unknown
    };

    let bit_rate = extract_bitrate(codecpar.bit_rate, &tags);

    let is_yuvj = matches!(
        pix_fmt,
        ffi::AV_PIX_FMT_YUVJ420P
            | ffi::AV_PIX_FMT_YUVJ422P
            | ffi::AV_PIX_FMT_YUVJ444P
            | ffi::AV_PIX_FMT_YUVJ440P
            | ffi::AV_PIX_FMT_YUVJ411P
    );
    let color_range = if codecpar.color_range != ffi::AVCOL_RANGE_UNSPECIFIED {
        cstr_opt(unsafe { ffi::av_color_range_name(codecpar.color_range) })
    } else if is_yuvj {
        Some("pc".to_string())
    } else {
        None
    };

    let color = ColorTags {
        color_space: if codecpar.color_space != ffi::AVCOL_SPC_UNSPECIFIED {
            cstr_opt(unsafe { ffi::av_color_space_name(codecpar.color_space) })
        } else {
            None
        },
        color_primaries: if codecpar.color_primaries != ffi::AVCOL_PRI_UNSPECIFIED {
            cstr_opt(unsafe { ffi::av_color_primaries_name(codecpar.color_primaries) })
        } else {
            None
        },
        color_transfer: if codecpar.color_trc != ffi::AVCOL_TRC_UNSPECIFIED {
            cstr_opt(unsafe { ffi::av_color_transfer_name(codecpar.color_trc) })
        } else {
            None
        },
        color_range,
        chroma_location: if codecpar.chroma_location != ffi::AVCHROMA_LOC_UNSPECIFIED {
            cstr_opt(unsafe { ffi::av_chroma_location_name(codecpar.chroma_location) })
        } else {
            None
        },
    };

    let (hdr, display_matrix) = extract_codecpar_side_data(&codecpar);

    let frame_rate_mode = if is_image_demuxer || is_attached_pic || frame_count == FrameCount::Exact(1)
    {
        FrameRateMode::StillImage
    } else {
        FrameRateMode::Unknown
    };

    VideoStreamInfo {
        stream_index: idx,
        is_attached_pic,
        is_default,
        disposition_flags,
        language: find_tag_ci(&tags, "language"),
        title: find_tag_ci(&tags, "title"),
        codec_name,
        codec_long_name,
        profile,
        level,
        codec_tag,
        width,
        height,
        sar,
        dar,
        pixel_format,
        bit_depth,
        avg_frame_rate,
        r_frame_rate,
        frame_rate_mode,
        frame_count,
        bit_rate,
        duration_ns: stream_duration_ns,
        color,
        hdr,
        display_matrix,
        tags,
    }
}

fn extract_audio_stream(idx: usize, stream: &AVStreamRef<'_>) -> AudioStreamInfo {
    let codecpar = stream.codecpar();
    let tags = dict_to_map(stream.metadata());
    let disp = stream.disposition as u32;
    let (codec_name, _) = codec_names(codecpar.codec_id);
    let profile = profile_name(codecpar.codec_id, codecpar.profile);
    let channel_layout = codecpar
        .ch_layout()
        .describe()
        .ok()
        .map(|s| s.to_string_lossy().into_owned());
    let sample_format = cstr_opt(unsafe { ffi::av_get_sample_fmt_name(codecpar.format) });

    AudioStreamInfo {
        stream_index: idx,
        is_default: (disp & ffi::AV_DISPOSITION_DEFAULT) != 0,
        disposition_flags: format_disposition_flags(disp),
        language: find_tag_ci(&tags, "language"),
        title: find_tag_ci(&tags, "title"),
        codec_name,
        profile,
        sample_rate: codecpar.sample_rate,
        channels: codecpar.ch_layout.nb_channels,
        channel_layout,
        sample_format,
        bit_rate: extract_bitrate(codecpar.bit_rate, &tags),
        tags,
    }
}

fn extract_subtitle_stream(idx: usize, stream: &AVStreamRef<'_>) -> SubtitleStreamInfo {
    let codecpar = stream.codecpar();
    let tags = dict_to_map(stream.metadata());
    let disp = stream.disposition as u32;
    let (codec_name, _) = codec_names(codecpar.codec_id);

    SubtitleStreamInfo {
        stream_index: idx,
        is_default: (disp & ffi::AV_DISPOSITION_DEFAULT) != 0,
        disposition_flags: format_disposition_flags(disp),
        language: find_tag_ci(&tags, "language"),
        title: find_tag_ci(&tags, "title"),
        codec_name,
        tags,
    }
}

fn extract_chapters(ictx: &AVFormatContextInput) -> Vec<ChapterInfo> {
    let count = ictx.nb_chapters as usize;
    if count == 0 || ictx.chapters.is_null() {
        return Vec::new();
    }
    let ptrs = unsafe { slice::from_raw_parts(ictx.chapters, count) };
    let mut out = Vec::with_capacity(count);
    for &ch_ptr in ptrs {
        if ch_ptr.is_null() {
            continue;
        }
        let ch = unsafe { &*ch_ptr };
        let start_ns = pts_to_ns(ch.start, ch.time_base).unwrap_or(0);
        let end_ns = pts_to_ns(ch.end, ch.time_base).unwrap_or(0);
        let tags = if ch.metadata.is_null() {
            BTreeMap::new()
        } else {
            let dict = unsafe {
                AVDictionaryRef::from_raw(std::ptr::NonNull::new_unchecked(ch.metadata))
            };
            dict_to_map(Some(dict))
        };
        let title = find_tag_ci(&tags, "title");
        out.push(ChapterInfo {
            id: ch.id,
            start_ns,
            end_ns,
            title,
            tags,
        });
    }
    out
}

fn extract_codecpar_side_data(
    codecpar: &rsmpeg::avcodec::AVCodecParametersRef<'_>,
) -> (HdrMetadata, Option<DisplayMatrixInfo>) {
    let mut hdr = HdrMetadata::default();
    let mut display_matrix = None;

    let sd_ptr = codecpar.coded_side_data;
    let nb_sd = codecpar.nb_coded_side_data;
    if sd_ptr.is_null() || nb_sd <= 0 {
        return (hdr, display_matrix);
    }

    unsafe {
        if let Some(sd) = get_packet_side_data(
            sd_ptr,
            nb_sd,
            ffi::AV_PKT_DATA_MASTERING_DISPLAY_METADATA,
        ) && !sd.data.is_null()
            && sd.size >= std::mem::size_of::<ffi::AVMasteringDisplayMetadata>()
        {
            let md = &*(sd.data as *const ffi::AVMasteringDisplayMetadata);
            hdr.mastering_display = Some(parse_mastering_display(md));
        }

        if let Some(sd) =
            get_packet_side_data(sd_ptr, nb_sd, ffi::AV_PKT_DATA_CONTENT_LIGHT_LEVEL)
            && !sd.data.is_null()
            && sd.size >= std::mem::size_of::<ffi::AVContentLightMetadata>()
        {
            let cll = &*(sd.data as *const ffi::AVContentLightMetadata);
            hdr.content_light_level = Some(ContentLightLevelInfo {
                max_cll: cll.MaxCLL,
                max_fall: cll.MaxFALL,
            });
        }

        if let Some(sd) = get_packet_side_data(sd_ptr, nb_sd, ffi::AV_PKT_DATA_DOVI_CONF)
            && !sd.data.is_null()
            && sd.size >= std::mem::size_of::<ffi::AVDOVIDecoderConfigurationRecord>()
        {
            let dovi = &*(sd.data as *const ffi::AVDOVIDecoderConfigurationRecord);
            hdr.dolby_vision = Some(DolbyVisionInfo {
                version_major: dovi.dv_version_major,
                version_minor: dovi.dv_version_minor,
                profile: dovi.dv_profile,
                level: dovi.dv_level,
                rpu_present: dovi.rpu_present_flag != 0,
                el_present: dovi.el_present_flag != 0,
                bl_present: dovi.bl_present_flag != 0,
                bl_signal_compatibility_id: dovi.dv_bl_signal_compatibility_id,
            });
        }

        if let Some(sd) = get_packet_side_data(sd_ptr, nb_sd, ffi::AV_PKT_DATA_DISPLAYMATRIX)
            && !sd.data.is_null()
            && sd.size >= 9 * std::mem::size_of::<i32>()
        {
            let bytes = slice::from_raw_parts(sd.data, sd.size);
            display_matrix = parse_display_matrix(bytes);
        }
    }

    (hdr, display_matrix)
}

unsafe fn get_packet_side_data<'a>(
    sd: *const ffi::AVPacketSideData,
    nb_sd: i32,
    kind: ffi::AVPacketSideDataType,
) -> Option<&'a ffi::AVPacketSideData> {
    let ptr = unsafe { ffi::av_packet_side_data_get(sd, nb_sd, kind) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { &*ptr })
    }
}

fn parse_mastering_display(md: &ffi::AVMasteringDisplayMetadata) -> MasteringDisplayInfo {
    let to_opt = |r: ffi::AVRational, present: bool| {
        if present && r.den > 0 {
            Some(f64::from(r.num) / f64::from(r.den))
        } else {
            None
        }
    };
    let hp = md.has_primaries != 0;
    let hl = md.has_luminance != 0;
    MasteringDisplayInfo {
        has_primaries: hp,
        has_luminance: hl,
        red_x: to_opt(md.display_primaries[0][0], hp),
        red_y: to_opt(md.display_primaries[0][1], hp),
        green_x: to_opt(md.display_primaries[1][0], hp),
        green_y: to_opt(md.display_primaries[1][1], hp),
        blue_x: to_opt(md.display_primaries[2][0], hp),
        blue_y: to_opt(md.display_primaries[2][1], hp),
        white_x: to_opt(md.white_point[0], hp),
        white_y: to_opt(md.white_point[1], hp),
        min_luminance: to_opt(md.min_luminance, hl),
        max_luminance: to_opt(md.max_luminance, hl),
    }
}

pub(crate) fn parse_display_matrix(bytes: &[u8]) -> Option<DisplayMatrixInfo> {
    if bytes.len() < 9 * std::mem::size_of::<i32>() {
        return None;
    }
    let mut matrix = [0_i32; 9];
    for (dst, &chunk) in matrix.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *dst = i32::from_ne_bytes(chunk);
    }
    let rotation_deg = unsafe { ffi::av_display_rotation_get(matrix.as_ptr()) };
    // Normalize -0.0 to 0.0
    let rotation_deg = if rotation_deg == 0.0 {
        0.0
    } else {
        rotation_deg
    };
    // Determinant of upper-left 2x2 in 16.16 fixed point detects reflection (flip).
    let a = i64::from(matrix[0]);
    let b = i64::from(matrix[1]);
    let c = i64::from(matrix[3]);
    let d = i64::from(matrix[4]);
    let det = a * d - b * c;
    let flipped = det < 0;
    let (h_flip, v_flip) = if flipped {
        if a < 0 { (true, false) } else { (false, true) }
    } else {
        (false, false)
    };
    Some(DisplayMatrixInfo {
        matrix,
        rotation_deg,
        h_flip,
        v_flip,
    })
}

/// Samples up to `max_packets` non-discard primary video packet PTS values and sorts them
/// ascending before computing inter-frame deltas (required because B-frame packets arrive
/// in decode order, not presentation order).
fn sample_video_packet_pts(
    ictx: &mut AVFormatContextInput,
    video_stream_index: usize,
    max_packets: usize,
) -> Vec<i64> {
    let mut pts_list = Vec::with_capacity(max_packets.min(256));
    let mut total_read = 0usize;
    let read_cap = max_packets * 8;
    while pts_list.len() < max_packets && total_read < read_cap {
        let Ok(Some(pkt)) = ictx.read_packet() else {
            break;
        };
        total_read += 1;
        if pkt.stream_index as usize != video_stream_index {
            continue;
        }
        if (pkt.flags as u32 & ffi::AV_PKT_FLAG_DISCARD) != 0 {
            continue;
        }
        let ts = if pkt.pts != ffi::AV_NOPTS_VALUE {
            pkt.pts
        } else if pkt.dts != ffi::AV_NOPTS_VALUE {
            pkt.dts
        } else {
            continue;
        };
        pts_list.push(ts);
    }
    pts_list.sort_unstable();
    pts_list
}

/// Classifies CFR vs. VFR from sorted display-order PTS samples.
pub fn classify_frame_rate_mode(
    sorted_pts: &[i64],
    frame_count: FrameCount,
    is_image_demuxer: bool,
    avg_frame_rate: Option<Rational>,
    r_frame_rate: Option<Rational>,
) -> FrameRateMode {
    if is_image_demuxer || frame_count == FrameCount::Exact(1) {
        return FrameRateMode::StillImage;
    }

    if sorted_pts.len() >= 3 {
        let mut min_delta = i128::MAX;
        let mut max_delta = 0_i128;
        let mut delta_count = 0usize;
        for w in sorted_pts.windows(2) {
            if let Some(d) = i128::from(w[1]).checked_sub(i128::from(w[0]))
                && d > 0
            {
                min_delta = min_delta.min(d);
                max_delta = max_delta.max(d);
                delta_count += 1;
            }
        }
        if delta_count >= 2 {
            let spread = max_delta.checked_sub(min_delta).unwrap_or(i128::MAX);
            // Tolerate <= 2 timebase ticks (e.g. 41ms/42ms alternation in 1000Hz MKV for 24fps)
            // and <= 5% relative jitter; anything larger is VFR.
            if spread > 2 && spread.checked_mul(20).is_none_or(|v| v > min_delta) {
                return FrameRateMode::Variable;
            }
            return FrameRateMode::Constant;
        }
    }

    if let (Some(avg), Some(r)) = (avg_frame_rate, r_frame_rate) {
        let ratio = avg.as_f64() / r.as_f64();
        if (ratio - 1.0).abs() > 0.05 {
            return FrameRateMode::Variable;
        }
        return FrameRateMode::Constant;
    }

    if avg_frame_rate.is_some() || r_frame_rate.is_some() {
        FrameRateMode::Constant
    } else {
        FrameRateMode::Unknown
    }
}

/// Decodes at most the first non-discard frame to harvest bitstream SEI side data
/// (Mastering Display, Content Light Level, Display Matrix) when not present in
/// container-level `codecpar.coded_side_data`.
fn probe_first_frame_side_data(
    c_path: &CStr,
    video_stream_index: usize,
    hdr: &mut HdrMetadata,
    display_matrix: &mut Option<DisplayMatrixInfo>,
) {
    let Ok(mut ictx) = AVFormatContextInput::open(c_path) else {
        return;
    };
    for (idx, stream) in format_streams_mut(&mut ictx).iter_mut().enumerate() {
        if idx != video_stream_index {
            stream.set_discard(ffi::AVDISCARD_ALL);
        }
    }
    let mut dec_ctx = {
        let Some(stream) = format_streams(&ictx).get(video_stream_index) else {
            return;
        };
        if stream.codecpar.is_null() {
            return;
        }
        let codecpar = stream.codecpar();
        let Some(decoder) = AVCodec::find_decoder(codecpar.codec_id) else {
            return;
        };
        let mut ctx = AVCodecContext::new(&decoder);
        if ctx.apply_codecpar(&codecpar).is_err() {
            return;
        }
        ctx
    };
    unsafe {
        (*dec_ctx.as_mut_ptr()).thread_count = 1;
    }
    if dec_ctx.open(None).is_err() {
        return;
    }

    const MAX_TOTAL_PACKETS_READ: usize = 2048;
    let mut decoded_frame = None;
    let mut packets_sent = 0usize;
    let mut total_packets_read = 0usize;
    while packets_sent < 64 && total_packets_read < MAX_TOTAL_PACKETS_READ {
        let Ok(Some(pkt)) = ictx.read_packet() else {
            break;
        };
        total_packets_read += 1;
        if pkt.stream_index as usize != video_stream_index {
            continue;
        }
        packets_sent += 1;
        if dec_ctx.send_packet(Some(&pkt)).is_err() {
            continue;
        }
        loop {
            match dec_ctx.receive_frame() {
                Ok(frame) => {
                    if (frame.flags as u32 & ffi::AV_FRAME_FLAG_DISCARD) != 0 {
                        continue;
                    }
                    decoded_frame = Some(frame);
                    break;
                }
                Err(RsmpegError::DecoderDrainError | RsmpegError::DecoderFlushedError) => break,
                Err(_) => return,
            }
        }
        if decoded_frame.is_some() {
            break;
        }
    }

    if decoded_frame.is_none() && dec_ctx.send_packet(None).is_ok() {
        while let Ok(frame) = dec_ctx.receive_frame() {
            if (frame.flags as u32 & ffi::AV_FRAME_FLAG_DISCARD) == 0 {
                decoded_frame = Some(frame);
                break;
            }
        }
    }

    let Some(frame) = decoded_frame else {
        return;
    };

    if hdr.mastering_display.is_none()
        && let Some(sd) = frame.get_side_data(ffi::AV_FRAME_DATA_MASTERING_DISPLAY_METADATA)
        && !sd.data.is_null()
        && sd.size >= std::mem::size_of::<ffi::AVMasteringDisplayMetadata>()
    {
        let md = unsafe { &*(sd.data as *const ffi::AVMasteringDisplayMetadata) };
        hdr.mastering_display = Some(parse_mastering_display(md));
    }

    if hdr.content_light_level.is_none()
        && let Some(sd) = frame.get_side_data(ffi::AV_FRAME_DATA_CONTENT_LIGHT_LEVEL)
        && !sd.data.is_null()
        && sd.size >= std::mem::size_of::<ffi::AVContentLightMetadata>()
    {
        let cll = unsafe { &*(sd.data as *const ffi::AVContentLightMetadata) };
        hdr.content_light_level = Some(ContentLightLevelInfo {
            max_cll: cll.MaxCLL,
            max_fall: cll.MaxFALL,
        });
    }

    if display_matrix.is_none()
        && let Some(sd) = frame.get_side_data(ffi::AV_FRAME_DATA_DISPLAYMATRIX)
        && !sd.data.is_null()
        && sd.size >= 9 * std::mem::size_of::<i32>()
    {
        let bytes = unsafe { slice::from_raw_parts(sd.data, sd.size) };
        *display_matrix = parse_display_matrix(bytes);
    }
}

fn extract_bitrate(codecpar_bitrate: i64, tags: &BTreeMap<String, String>) -> BitRate {
    if codecpar_bitrate > 0 {
        return BitRate::Exact {
            bps: codecpar_bitrate,
        };
    }
    // MKV statistics tag fallback: prefer exact `BPS`, then `BPS-eng`, then any `BPS-*`.
    for preferred in ["BPS", "BPS-eng"] {
        if let Some((k, v)) = tags
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(preferred))
            && let Ok(bps) = v.trim().parse::<i64>()
            && bps > 0
        {
            return BitRate::FromTag {
                bps,
                tag: k.clone(),
            };
        }
    }
    for (k, v) in tags {
        let upper = k.to_ascii_uppercase();
        if upper.starts_with("BPS-")
            && let Ok(bps) = v.trim().parse::<i64>()
            && bps > 0
        {
            return BitRate::FromTag {
                bps,
                tag: k.clone(),
            };
        }
    }
    BitRate::Unknown
}

fn parse_duration_tag_ns(tags: &BTreeMap<String, String>) -> Option<i64> {
    let val = tags
        .iter()
        .find(|(k, _)| {
            let u = k.to_ascii_uppercase();
            u == "DURATION" || u.starts_with("DURATION-")
        })
        .map(|(_, v)| v.trim())?;
    // Format: HH:MM:SS.nnnnnnnnn
    let mut parts = val.split(':');
    let h: i128 = parts.next()?.parse().ok()?;
    let m: i128 = parts.next()?.parse().ok()?;
    let sec_part = parts.next()?;
    let (s_str, frac_str) = match sec_part.split_once('.') {
        Some((s, f)) => (s, f),
        None => (sec_part, ""),
    };
    let s: i128 = s_str.parse().ok()?;
    if h < 0 || m < 0 || s < 0 {
        return None;
    }
    let mut frac_ns: i128 = 0;
    let mut scale: i128 = 100_000_000;
    for b in frac_str.bytes().take(9) {
        if !b.is_ascii_digit() {
            break;
        }
        let digit = i128::from(b - b'0');
        frac_ns = frac_ns.checked_add(digit.checked_mul(scale)?)?;
        scale /= 10;
    }
    let total_secs = h
        .checked_mul(3600)?
        .checked_add(m.checked_mul(60)?)?
        .checked_add(s)?;
    let total = total_secs
        .checked_mul(crate::decoder::NS_PER_SEC)?
        .checked_add(frac_ns)?;
    i64::try_from(total).ok()
}

fn find_tag_u64(tags: &BTreeMap<String, String>, prefix: &str) -> Option<u64> {
    let upper_prefix = prefix.to_ascii_uppercase();
    let dash_prefix = format!("{upper_prefix}-");
    for (k, v) in tags {
        let ku = k.to_ascii_uppercase();
        if (ku == upper_prefix || ku.starts_with(&dash_prefix))
            && let Ok(n) = v.trim().parse::<u64>()
            && n > 0
        {
            return Some(n);
        }
    }
    None
}

fn find_tag_ci(tags: &BTreeMap<String, String>, key: &str) -> Option<String> {
    tags.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.clone())
}

fn dict_to_map(dict: Option<AVDictionaryRef<'_>>) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(d) = dict {
        for entry in d.iter() {
            if entry.key.is_null() || entry.value.is_null() {
                continue;
            }
            let k = entry.key().to_string_lossy().into_owned();
            let v = entry.value().to_string_lossy().into_owned();
            map.insert(k, v);
        }
    }
    map
}

fn cstr_opt(ptr: *const std::os::raw::c_char) -> Option<String> {
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
    }
}

fn codec_names(id: ffi::AVCodecID) -> (String, Option<String>) {
    let desc = unsafe { ffi::avcodec_descriptor_get(id) };
    if !desc.is_null() {
        let name = cstr_opt(unsafe { (*desc).name }).unwrap_or_else(|| format!("codec({id})"));
        let long = cstr_opt(unsafe { (*desc).long_name });
        return (name, long);
    }
    let name = cstr_opt(unsafe { ffi::avcodec_get_name(id) })
        .unwrap_or_else(|| format!("codec({id})"));
    (name, None)
}

fn profile_name(id: ffi::AVCodecID, profile: i32) -> Option<String> {
    if profile == ffi::FF_PROFILE_UNKNOWN {
        return None;
    }
    cstr_opt(unsafe { ffi::avcodec_profile_name(id, profile) })
}

fn format_codec_tag(tag: u32) -> Option<String> {
    if tag == 0 {
        return None;
    }
    let bytes = tag.to_le_bytes();
    if bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
        Some(String::from_utf8_lossy(&bytes).into_owned())
    } else {
        Some(format!("0x{tag:08x}"))
    }
}

fn format_disposition_flags(disp: u32) -> Vec<String> {
    const FLAGS: &[(u32, &str)] = &[
        (ffi::AV_DISPOSITION_DEFAULT, "default"),
        (ffi::AV_DISPOSITION_DUB, "dub"),
        (ffi::AV_DISPOSITION_ORIGINAL, "original"),
        (ffi::AV_DISPOSITION_COMMENT, "comment"),
        (ffi::AV_DISPOSITION_FORCED, "forced"),
        (ffi::AV_DISPOSITION_HEARING_IMPAIRED, "hearing_impaired"),
        (ffi::AV_DISPOSITION_VISUAL_IMPAIRED, "visual_impaired"),
        (ffi::AV_DISPOSITION_ATTACHED_PIC, "attached_pic"),
        (ffi::AV_DISPOSITION_CAPTIONS, "captions"),
        (ffi::AV_DISPOSITION_DESCRIPTIONS, "descriptions"),
    ];
    FLAGS
        .iter()
        .filter(|(bit, _)| (disp & *bit) != 0)
        .map(|(_, name)| (*name).to_string())
        .collect()
}

// ---------------------------------------------------------------------------
// Smart Stream Matching & Diff Engine
// ---------------------------------------------------------------------------

/// Trait-free candidate descriptor for smart stream matching within a stream class.
#[derive(Debug, Clone)]
pub struct MatchCandidate<'a> {
    pub language: Option<&'a str>,
    pub disposition_flags: &'a [String],
    pub title: Option<&'a str>,
    pub codec_name: &'a str,
    pub channel_layout: Option<&'a str>,
}

/// Pairs streams from `a` and `b` within the same class using language, disposition,
/// title, and soft codec/channel-layout scoring (never naive stream index).
///
/// Guarantees that when exactly one candidate exists on each side, they are always paired.
pub fn match_stream_group(
    a: &[MatchCandidate<'_>],
    b: &[MatchCandidate<'_>],
) -> Vec<(Option<usize>, Option<usize>)> {
    if a.len() == 1 && b.len() == 1 {
        return vec![(Some(0), Some(0))];
    }

    let mut scores: Vec<(i32, usize, usize)> = Vec::with_capacity(a.len() * b.len());
    for (i, ca) in a.iter().enumerate() {
        for (j, cb) in b.iter().enumerate() {
            let mut score = 0_i32;
            if let (Some(la), Some(lb)) = (ca.language, cb.language)
                && la.eq_ignore_ascii_case(lb)
            {
                score += 40;
            }
            if ca.disposition_flags == cb.disposition_flags {
                score += 30;
            }
            if let (Some(ta), Some(tb)) = (ca.title, cb.title)
                && ta.eq_ignore_ascii_case(tb)
            {
                score += 20;
            }
            // Codec is a soft tie-breaking score (never disqualifies a pair)
            if ca.codec_name.eq_ignore_ascii_case(cb.codec_name) {
                score += 10;
            }
            if let (Some(cla), Some(clb)) = (ca.channel_layout, cb.channel_layout)
                && cla.eq_ignore_ascii_case(clb)
            {
                score += 5;
            }
            if i == j {
                score += 2;
            }
            scores.push((score, i, j));
        }
    }

    // Sort highest score first, deterministic tie-breaking by (i, j)
    scores.sort_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)).then_with(|| x.2.cmp(&y.2)));

    let mut used_a = vec![false; a.len()];
    let mut used_b = vec![false; b.len()];
    let mut pairs = Vec::new();

    for (_, i, j) in scores {
        if !used_a[i] && !used_b[j] {
            used_a[i] = true;
            used_b[j] = true;
            pairs.push((Some(i), Some(j)));
        }
    }

    // Preserve logical ordering of paired items by index in A
    pairs.sort_by_key(|(ia, ib)| (ia.unwrap_or(usize::MAX), ib.unwrap_or(usize::MAX)));

    for (i, &used) in used_a.iter().enumerate() {
        if !used {
            pairs.push((Some(i), None));
        }
    }
    for (j, &used) in used_b.iter().enumerate() {
        if !used {
            pairs.push((None, Some(j)));
        }
    }

    pairs
}

fn is_encoder_tag(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    matches!(
        k.as_str(),
        "encoder" | "writing_application" | "muxing_app" | "writing_library" | "creation_time"
    )
}

fn is_extra_ignored(field: &str, opts: &DiffOptions) -> bool {
    let fl = field.to_ascii_lowercase();
    opts.extra_ignored_fields.iter().any(|ig| {
        let igl = ig.to_ascii_lowercase();
        fl == igl || fl.starts_with(&format!("{igl}.")) || fl.ends_with(&format!(".{igl}"))
    })
}

/// Computes a structured diff between two [`MediaInfo`] snapshots.
pub fn diff_media_info(a: &MediaInfo, b: &MediaInfo, opts: &DiffOptions) -> MediaDiffReport {
    let mut diffs = Vec::new();
    let mut noise_diffs = Vec::new();

    let mut push_field =
        |field: String, val_a: Option<String>, val_b: Option<String>, is_noise: bool| {
            if val_a == val_b || is_extra_ignored(&field, opts) {
                return;
            }
            let status = match (&val_a, &val_b) {
                (Some(_), Some(_)) => DiffStatus::Changed,
                (Some(_), None) => DiffStatus::OnlyInA,
                (None, Some(_)) => DiffStatus::OnlyInB,
                (None, None) => return,
            };
            let entry = FieldDiff {
                field,
                value_a: val_a,
                value_b: val_b,
                status,
                is_noise,
            };
            if is_noise && !opts.strict {
                noise_diffs.push(entry);
            } else {
                diffs.push(entry);
            }
        };

    // File noise fields
    push_field(
        "file.filename".into(),
        Some(a.filename.clone()),
        Some(b.filename.clone()),
        true,
    );
    push_field(
        "file.size".into(),
        Some(format!("{} B", a.file_size_bytes)),
        Some(format!("{} B", b.file_size_bytes)),
        true,
    );
    push_field(
        "file.mtime".into(),
        a.modified_epoch_secs.map(|t| t.to_string()),
        b.modified_epoch_secs.map(|t| t.to_string()),
        true,
    );

    // Container fields
    push_field(
        "container.format".into(),
        Some(a.format_name.clone()),
        Some(b.format_name.clone()),
        false,
    );
    push_field(
        "container.duration".into(),
        a.duration_ns.map(format_duration_ns),
        b.duration_ns.map(format_duration_ns),
        false,
    );
    push_field(
        "container.overall_bit_rate".into(),
        a.overall_bit_rate
            .map(|r| format!("{} kbps", bps_to_kbps_rounded(r))),
        b.overall_bit_rate
            .map(|r| format!("{} kbps", bps_to_kbps_rounded(r))),
        false,
    );

    diff_tag_maps("container.tag", &a.tags, &b.tags, &mut push_field);

    // Video streams split into primary, secondary, and attached_pic classes
    let (va_prim, va_sec, va_att) = split_video_classes(a);
    let (vb_prim, vb_sec, vb_att) = split_video_classes(b);

    diff_video_group("video.primary", &va_prim, &vb_prim, &mut push_field);
    diff_video_group("video.secondary", &va_sec, &vb_sec, &mut push_field);
    diff_video_group("video.attached_pic", &va_att, &vb_att, &mut push_field);

    // Audio streams
    let ca_audio: Vec<MatchCandidate<'_>> = a
        .audio_streams
        .iter()
        .map(|s| MatchCandidate {
            language: s.language.as_deref(),
            disposition_flags: &s.disposition_flags,
            title: s.title.as_deref(),
            codec_name: &s.codec_name,
            channel_layout: s.channel_layout.as_deref(),
        })
        .collect();
    let cb_audio: Vec<MatchCandidate<'_>> = b
        .audio_streams
        .iter()
        .map(|s| MatchCandidate {
            language: s.language.as_deref(),
            disposition_flags: &s.disposition_flags,
            title: s.title.as_deref(),
            codec_name: &s.codec_name,
            channel_layout: s.channel_layout.as_deref(),
        })
        .collect();
    for (slot, (ia, ib)) in match_stream_group(&ca_audio, &cb_audio)
        .into_iter()
        .enumerate()
    {
        let prefix = format!("audio[{slot}]");
        match (ia.map(|i| &a.audio_streams[i]), ib.map(|j| &b.audio_streams[j])) {
            (Some(sa), Some(sb)) => {
                push_field(
                    format!("{prefix}.codec"),
                    Some(sa.codec_name.clone()),
                    Some(sb.codec_name.clone()),
                    false,
                );
                push_field(
                    format!("{prefix}.profile"),
                    sa.profile.clone(),
                    sb.profile.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.sample_rate"),
                    Some(format!("{} Hz", sa.sample_rate)),
                    Some(format!("{} Hz", sb.sample_rate)),
                    false,
                );
                push_field(
                    format!("{prefix}.channels"),
                    Some(sa.channels.to_string()),
                    Some(sb.channels.to_string()),
                    false,
                );
                push_field(
                    format!("{prefix}.channel_layout"),
                    sa.channel_layout.clone(),
                    sb.channel_layout.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.bit_rate"),
                    Some(sa.bit_rate.to_string()),
                    Some(sb.bit_rate.to_string()),
                    false,
                );
                push_field(
                    format!("{prefix}.language"),
                    sa.language.clone(),
                    sb.language.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.title"),
                    sa.title.clone(),
                    sb.title.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.disposition"),
                    Some(sa.disposition_flags.join(",")),
                    Some(sb.disposition_flags.join(",")),
                    false,
                );
                diff_tag_maps(&format!("{prefix}.tag"), &sa.tags, &sb.tags, &mut push_field);
            }
            (Some(sa), None) => push_field(
                prefix,
                Some(format!(
                    "{} {} Hz {}ch ({})",
                    sa.codec_name,
                    sa.sample_rate,
                    sa.channels,
                    sa.language.as_deref().unwrap_or("und")
                )),
                None,
                false,
            ),
            (None, Some(sb)) => push_field(
                prefix,
                None,
                Some(format!(
                    "{} {} Hz {}ch ({})",
                    sb.codec_name,
                    sb.sample_rate,
                    sb.channels,
                    sb.language.as_deref().unwrap_or("und")
                )),
                false,
            ),
            (None, None) => {}
        }
    }

    // Subtitle streams
    let ca_sub: Vec<MatchCandidate<'_>> = a
        .subtitle_streams
        .iter()
        .map(|s| MatchCandidate {
            language: s.language.as_deref(),
            disposition_flags: &s.disposition_flags,
            title: s.title.as_deref(),
            codec_name: &s.codec_name,
            channel_layout: None,
        })
        .collect();
    let cb_sub: Vec<MatchCandidate<'_>> = b
        .subtitle_streams
        .iter()
        .map(|s| MatchCandidate {
            language: s.language.as_deref(),
            disposition_flags: &s.disposition_flags,
            title: s.title.as_deref(),
            codec_name: &s.codec_name,
            channel_layout: None,
        })
        .collect();
    for (slot, (ia, ib)) in match_stream_group(&ca_sub, &cb_sub)
        .into_iter()
        .enumerate()
    {
        let prefix = format!("subtitle[{slot}]");
        match (
            ia.map(|i| &a.subtitle_streams[i]),
            ib.map(|j| &b.subtitle_streams[j]),
        ) {
            (Some(sa), Some(sb)) => {
                push_field(
                    format!("{prefix}.codec"),
                    Some(sa.codec_name.clone()),
                    Some(sb.codec_name.clone()),
                    false,
                );
                push_field(
                    format!("{prefix}.language"),
                    sa.language.clone(),
                    sb.language.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.title"),
                    sa.title.clone(),
                    sb.title.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.disposition"),
                    Some(sa.disposition_flags.join(",")),
                    Some(sb.disposition_flags.join(",")),
                    false,
                );
                diff_tag_maps(&format!("{prefix}.tag"), &sa.tags, &sb.tags, &mut push_field);
            }
            (Some(sa), None) => push_field(
                prefix,
                Some(format!(
                    "{} ({})",
                    sa.codec_name,
                    sa.language.as_deref().unwrap_or("und")
                )),
                None,
                false,
            ),
            (None, Some(sb)) => push_field(
                prefix,
                None,
                Some(format!(
                    "{} ({})",
                    sb.codec_name,
                    sb.language.as_deref().unwrap_or("und")
                )),
                false,
            ),
            (None, None) => {}
        }
    }

    // Chapters
    let max_ch = a.chapters.len().max(b.chapters.len());
    for i in 0..max_ch {
        let prefix = format!("chapter[{i}]");
        match (a.chapters.get(i), b.chapters.get(i)) {
            (Some(ca), Some(cb)) => {
                push_field(
                    format!("{prefix}.range"),
                    Some(format!(
                        "{} -> {}",
                        format_duration_ns(ca.start_ns),
                        format_duration_ns(ca.end_ns)
                    )),
                    Some(format!(
                        "{} -> {}",
                        format_duration_ns(cb.start_ns),
                        format_duration_ns(cb.end_ns)
                    )),
                    false,
                );
                push_field(
                    format!("{prefix}.title"),
                    ca.title.clone(),
                    cb.title.clone(),
                    false,
                );
            }
            (Some(ca), None) => push_field(
                prefix,
                Some(format!(
                    "{} ({} -> {})",
                    ca.title.as_deref().unwrap_or("(untitled)"),
                    format_duration_ns(ca.start_ns),
                    format_duration_ns(ca.end_ns)
                )),
                None,
                false,
            ),
            (None, Some(cb)) => push_field(
                prefix,
                None,
                Some(format!(
                    "{} ({} -> {})",
                    cb.title.as_deref().unwrap_or("(untitled)"),
                    format_duration_ns(cb.start_ns),
                    format_duration_ns(cb.end_ns)
                )),
                false,
            ),
            (None, None) => {}
        }
    }

    MediaDiffReport {
        identical: diffs.is_empty(),
        strict: opts.strict,
        diffs,
        noise_diffs,
        file_a: a.clone(),
        file_b: b.clone(),
    }
}

fn split_video_classes(
    info: &MediaInfo,
) -> (
    Vec<&VideoStreamInfo>,
    Vec<&VideoStreamInfo>,
    Vec<&VideoStreamInfo>,
) {
    let mut primary = Vec::new();
    let mut secondary = Vec::new();
    let mut attached = Vec::new();
    for v in &info.video_streams {
        if v.is_attached_pic {
            attached.push(v);
        } else if Some(v.stream_index) == info.primary_video_stream_index {
            primary.push(v);
        } else {
            secondary.push(v);
        }
    }
    (primary, secondary, attached)
}

fn diff_video_group<F>(
    group_name: &str,
    a: &[&VideoStreamInfo],
    b: &[&VideoStreamInfo],
    push_field: &mut F,
) where
    F: FnMut(String, Option<String>, Option<String>, bool),
{
    let ca: Vec<MatchCandidate<'_>> = a
        .iter()
        .map(|s| MatchCandidate {
            language: s.language.as_deref(),
            disposition_flags: &s.disposition_flags,
            title: s.title.as_deref(),
            codec_name: &s.codec_name,
            channel_layout: None,
        })
        .collect();
    let cb: Vec<MatchCandidate<'_>> = b
        .iter()
        .map(|s| MatchCandidate {
            language: s.language.as_deref(),
            disposition_flags: &s.disposition_flags,
            title: s.title.as_deref(),
            codec_name: &s.codec_name,
            channel_layout: None,
        })
        .collect();

    for (slot, (ia, ib)) in match_stream_group(&ca, &cb).into_iter().enumerate() {
        let prefix = if a.len() <= 1 && b.len() <= 1 && group_name == "video.primary" {
            group_name.to_string()
        } else {
            format!("{group_name}[{slot}]")
        };
        match (ia.map(|i| a[i]), ib.map(|j| b[j])) {
            (Some(va), Some(vb)) => {
                push_field(
                    format!("{prefix}.codec"),
                    Some(va.codec_name.clone()),
                    Some(vb.codec_name.clone()),
                    false,
                );
                push_field(
                    format!("{prefix}.profile"),
                    va.profile.clone(),
                    vb.profile.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.level"),
                    va.level.map(|v| v.to_string()),
                    vb.level.map(|v| v.to_string()),
                    false,
                );
                push_field(
                    format!("{prefix}.resolution"),
                    Some(format!("{}x{}", va.width, va.height)),
                    Some(format!("{}x{}", vb.width, vb.height)),
                    false,
                );
                push_field(
                    format!("{prefix}.sar"),
                    Some(va.sar.format_ratio()),
                    Some(vb.sar.format_ratio()),
                    false,
                );
                push_field(
                    format!("{prefix}.dar"),
                    Some(va.dar.format_ratio()),
                    Some(vb.dar.format_ratio()),
                    false,
                );
                push_field(
                    format!("{prefix}.pixel_format"),
                    Some(va.pixel_format.clone()),
                    Some(vb.pixel_format.clone()),
                    false,
                );
                push_field(
                    format!("{prefix}.bit_depth"),
                    va.bit_depth.map(|d| format!("{d}-bit")),
                    vb.bit_depth.map(|d| format!("{d}-bit")),
                    false,
                );
                push_field(
                    format!("{prefix}.frame_rate_mode"),
                    Some(va.frame_rate_mode.to_string()),
                    Some(vb.frame_rate_mode.to_string()),
                    false,
                );
                push_field(
                    format!("{prefix}.avg_frame_rate"),
                    va.avg_frame_rate.map(Rational::format_fps),
                    vb.avg_frame_rate.map(Rational::format_fps),
                    false,
                );
                push_field(
                    format!("{prefix}.frame_count"),
                    Some(va.frame_count.to_string()),
                    Some(vb.frame_count.to_string()),
                    false,
                );
                push_field(
                    format!("{prefix}.bit_rate"),
                    Some(va.bit_rate.to_string()),
                    Some(vb.bit_rate.to_string()),
                    false,
                );
                push_field(
                    format!("{prefix}.color.space"),
                    va.color.color_space.clone(),
                    vb.color.color_space.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.color.primaries"),
                    va.color.color_primaries.clone(),
                    vb.color.color_primaries.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.color.transfer"),
                    va.color.color_transfer.clone(),
                    vb.color.color_transfer.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.color.range"),
                    va.color.color_range.clone(),
                    vb.color.color_range.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.color.chroma_location"),
                    va.color.chroma_location.clone(),
                    vb.color.chroma_location.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.hdr.mastering_display"),
                    va.hdr
                        .mastering_display
                        .as_ref()
                        .map(format_mastering_display),
                    vb.hdr
                        .mastering_display
                        .as_ref()
                        .map(format_mastering_display),
                    false,
                );
                push_field(
                    format!("{prefix}.hdr.content_light_level"),
                    va.hdr
                        .content_light_level
                        .map(|c| format!("MaxCLL={} / MaxFALL={}", c.max_cll, c.max_fall)),
                    vb.hdr
                        .content_light_level
                        .map(|c| format!("MaxCLL={} / MaxFALL={}", c.max_cll, c.max_fall)),
                    false,
                );
                push_field(
                    format!("{prefix}.hdr.dolby_vision"),
                    va.hdr.dolby_vision.map(|d| {
                        format!(
                            "dvhe.{:02}.{:02} (v{}.{}, compat={})",
                            d.profile,
                            d.level,
                            d.version_major,
                            d.version_minor,
                            d.bl_signal_compatibility_id
                        )
                    }),
                    vb.hdr.dolby_vision.map(|d| {
                        format!(
                            "dvhe.{:02}.{:02} (v{}.{}, compat={})",
                            d.profile,
                            d.level,
                            d.version_major,
                            d.version_minor,
                            d.bl_signal_compatibility_id
                        )
                    }),
                    false,
                );
                push_field(
                    format!("{prefix}.display_rotation"),
                    va.display_matrix.as_ref().map(format_display_matrix),
                    vb.display_matrix.as_ref().map(format_display_matrix),
                    false,
                );
                push_field(
                    format!("{prefix}.language"),
                    va.language.clone(),
                    vb.language.clone(),
                    false,
                );
                push_field(
                    format!("{prefix}.disposition"),
                    Some(va.disposition_flags.join(",")),
                    Some(vb.disposition_flags.join(",")),
                    false,
                );
                diff_tag_maps(&format!("{prefix}.tag"), &va.tags, &vb.tags, push_field);
            }
            (Some(va), None) => push_field(
                prefix,
                Some(format!(
                    "{} {}x{} {}",
                    va.codec_name, va.width, va.height, va.pixel_format
                )),
                None,
                false,
            ),
            (None, Some(vb)) => push_field(
                prefix,
                None,
                Some(format!(
                    "{} {}x{} {}",
                    vb.codec_name, vb.width, vb.height, vb.pixel_format
                )),
                false,
            ),
            (None, None) => {}
        }
    }
}

fn diff_tag_maps<F>(
    prefix: &str,
    a: &BTreeMap<String, String>,
    b: &BTreeMap<String, String>,
    push_field: &mut F,
) where
    F: FnMut(String, Option<String>, Option<String>, bool),
{
    let mut keys: BTreeSet<&str> = BTreeSet::new();
    for k in a.keys() {
        keys.insert(k.as_str());
    }
    for k in b.keys() {
        keys.insert(k.as_str());
    }
    for k in keys {
        // Skip tags already normalized as dedicated fields (`language`, `title`, `BPS*`, `DURATION*`, `NUMBER_OF_FRAMES*`)
        let ku = k.to_ascii_uppercase();
        if ku == "LANGUAGE"
            || ku == "TITLE"
            || ku == "BPS"
            || ku.starts_with("BPS-")
            || ku == "DURATION"
            || ku.starts_with("DURATION-")
            || ku == "NUMBER_OF_FRAMES"
            || ku.starts_with("NUMBER_OF_FRAMES-")
        {
            continue;
        }
        let is_noise = is_encoder_tag(k);
        push_field(
            format!("{prefix}.{k}"),
            a.get(k).cloned(),
            b.get(k).cloned(),
            is_noise,
        );
    }
}

fn format_mastering_display(md: &MasteringDisplayInfo) -> String {
    let mut parts = Vec::new();
    if md.has_primaries
        && let (Some(rx), Some(ry), Some(gx), Some(gy), Some(bx), Some(by), Some(wx), Some(wy)) = (
            md.red_x,
            md.red_y,
            md.green_x,
            md.green_y,
            md.blue_x,
            md.blue_y,
            md.white_x,
            md.white_y,
        )
    {
        parts.push(format!(
            "R({rx:.4},{ry:.4}) G({gx:.4},{gy:.4}) B({bx:.4},{by:.4}) WP({wx:.4},{wy:.4})"
        ));
    }
    if md.has_luminance
        && let (Some(min_l), Some(max_l)) = (md.min_luminance, md.max_luminance)
    {
        parts.push(format!("L({min_l:.4}..{max_l:.1} nits)"));
    }
    parts.join(" ")
}

fn format_display_matrix(dm: &DisplayMatrixInfo) -> String {
    let mut s = format!("{:.0}°", dm.rotation_deg);
    if dm.h_flip {
        s.push_str(" +HFlip");
    }
    if dm.v_flip {
        s.push_str(" +VFlip");
    }
    s
}

fn format_duration_ns(ns: i64) -> String {
    let sign = if ns < 0 { "-" } else { "" };
    let abs = ns.unsigned_abs();
    let total_ms = (abs + 500_000) / 1_000_000;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let total_m = total_s / 60;
    let m = total_m % 60;
    let h = total_m / 60;
    format!("{sign}{h:02}:{m:02}:{s:02}.{ms:03}")
}

/// Renders a [`MediaDiffReport`] as a readable side-by-side Markdown table.
pub fn render_markdown(report: &MediaDiffReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# MediaDiff Info Comparison");
    let _ = writeln!(out);
    let _ = writeln!(out, "- **File A:** `{}`", report.file_a.path);
    let _ = writeln!(out, "- **File B:** `{}`", report.file_b.path);
    let _ = writeln!(
        out,
        "- **Result:** {}",
        if report.identical {
            "IDENTICAL (exit 0)"
        } else {
            "DIFFERS (exit 1)"
        }
    );
    let _ = writeln!(out);

    if report.diffs.is_empty() {
        let _ = writeln!(out, "_No metadata differences detected._");
    } else {
        let _ = writeln!(out, "## Differences");
        let _ = writeln!(out);
        write_diff_table(&mut out, &report.diffs);
    }

    if !report.noise_diffs.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "## Noise Differences (excluded from exit code; pass `--strict` to include)"
        );
        let _ = writeln!(out);
        write_diff_table(&mut out, &report.noise_diffs);
    }

    out
}

fn write_diff_table(out: &mut String, rows: &[FieldDiff]) {
    let _ = writeln!(out, "| Field | File A | File B | Status |");
    let _ = writeln!(out, "| :--- | :--- | :--- | :--- |");
    for d in rows {
        let va = d.value_a.as_deref().unwrap_or("—").replace('|', "\\|");
        let vb = d.value_b.as_deref().unwrap_or("—").replace('|', "\\|");
        let status = match d.status {
            DiffStatus::Changed => "Changed",
            DiffStatus::OnlyInA => "Only in A",
            DiffStatus::OnlyInB => "Only in B",
        };
        let _ = writeln!(out, "| `{}` | {} | {} | {} |", d.field, va, vb, status);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand<'a>(
        lang: Option<&'a str>,
        disp: &'a [String],
        title: Option<&'a str>,
        codec: &'a str,
    ) -> MatchCandidate<'a> {
        MatchCandidate {
            language: lang,
            disposition_flags: disp,
            title,
            codec_name: codec,
            channel_layout: None,
        }
    }

    #[test]
    fn single_candidate_per_class_always_pairs_even_with_different_codec() {
        let d_empty: Vec<String> = vec![];
        let a = vec![cand(Some("eng"), &d_empty, None, "h264")];
        let b = vec![cand(Some("jpn"), &d_empty, None, "hevc")];
        assert_eq!(match_stream_group(&a, &b), vec![(Some(0), Some(0))]);
    }

    #[test]
    fn smart_matching_pairs_reordered_streams_by_language_and_disposition() {
        let d_def = vec!["default".to_string()];
        let d_com = vec!["comment".to_string()];
        let a = vec![
            cand(Some("eng"), &d_def, Some("Main"), "aac"),
            cand(Some("jpn"), &d_com, Some("Commentary"), "opus"),
        ];
        // Reordered in B, and codec changed on English track
        let b = vec![
            cand(Some("jpn"), &d_com, Some("Commentary"), "opus"),
            cand(Some("eng"), &d_def, Some("Main"), "flac"),
        ];
        assert_eq!(
            match_stream_group(&a, &b),
            vec![(Some(0), Some(1)), (Some(1), Some(0))]
        );
    }

    #[test]
    fn vfr_classifier_tolerates_mkv_1ms_rounding_and_detects_real_vfr() {
        // 24 fps in 1000Hz MKV timebase alternates 41ms / 42ms -> must be CFR
        let cfr_mkv = vec![0, 42, 83, 125, 167, 208, 250, 292, 333, 375];
        assert_eq!(
            classify_frame_rate_mode(&cfr_mkv, FrameCount::Unknown, false, None, None),
            FrameRateMode::Constant
        );

        // Real VFR (33ms, 83ms, 100ms in 90kHz timebase) -> must be VFR
        let vfr = vec![0, 2970, 5940, 13410, 20880, 29880];
        assert_eq!(
            classify_frame_rate_mode(&vfr, FrameCount::Unknown, false, None, None),
            FrameRateMode::Variable
        );
    }

    #[test]
    fn arithmetic_helpers_do_not_overflow_on_extreme_inputs() {
        // 1. bps_to_kbps_rounded & Display for BitRate on i64::MAX / i64::MIN
        assert_eq!(bps_to_kbps_rounded(0), 0);
        assert_eq!(bps_to_kbps_rounded(499), 0);
        assert_eq!(bps_to_kbps_rounded(500), 1);
        assert_eq!(bps_to_kbps_rounded(i64::MAX), 9_223_372_036_854_776);
        assert_eq!(bps_to_kbps_rounded(i64::MIN), -9_223_372_036_854_776);
        assert_eq!(
            BitRate::Exact { bps: i64::MAX }.to_string(),
            "9223372036854776 kbps"
        );
        assert_eq!(
            BitRate::FromTag {
                bps: i64::MAX,
                tag: "BPS".into()
            }
            .to_string(),
            "9223372036854776 kbps (tag: BPS)"
        );

        // 2. parse_duration_tag_ns on valid and extreme/overflowing tag strings
        let mut tags = BTreeMap::new();
        tags.insert("DURATION".into(), "01:02:03.123456789".into());
        assert_eq!(
            parse_duration_tag_ns(&tags),
            Some((3600 + 120 + 3) * 1_000_000_000 + 123_456_789)
        );

        for bad in [
            format!("{}:00:00.000", i64::MAX),
            format!("{}:00:00.000", i64::MIN),
            format!("00:{}:00.000", i64::MAX),
            format!("00:00:{}.999999999", i64::MAX),
            "99999999999999999999999999999999999:00:00".to_string(),
            "-1:00:00.500".to_string(),
        ] {
            let mut t = BTreeMap::new();
            t.insert("DURATION-eng".into(), bad.clone());
            assert_eq!(
                parse_duration_tag_ns(&t),
                None,
                "expected None (no overflow panic) for extreme duration tag `{bad}`"
            );
        }

        // 3. classify_frame_rate_mode on i64::MIN / i64::MAX PTS sequences
        assert_eq!(
            classify_frame_rate_mode(&[i64::MIN, 0, i64::MAX], FrameCount::Unknown, false, None, None),
            FrameRateMode::Constant
        );
        assert_eq!(
            classify_frame_rate_mode(
                &[i64::MIN, i64::MIN + 10, i64::MAX],
                FrameCount::Unknown,
                false,
                None,
                None
            ),
            FrameRateMode::Variable
        );
        assert_eq!(
            classify_frame_rate_mode(&[0, 10, i64::MAX], FrameCount::Unknown, false, None, None),
            FrameRateMode::Variable
        );
        assert_eq!(
            classify_frame_rate_mode(&[i64::MAX, i64::MIN, 0], FrameCount::Unknown, false, None, None),
            FrameRateMode::Unknown
        );
    }
}
