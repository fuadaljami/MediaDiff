//! Decoded video frame types, planar YUV / fallback RGBA copy helpers, and color metadata.

use std::ffi::CStr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use rsmpeg::avutil::{AVFrame, AVMD5};
use rsmpeg::ffi;
use rsmpeg::swscale::SwsContext;

/// Process-wide monotonic frame generation ID (starting at 1) so `F5` reloads and
/// stream swaps can never collide with a previous GPU `last_generation_id`.
static NEXT_FRAME_GENERATION_ID: AtomicU64 = AtomicU64::new(1);

/// Allocates the next globally unique non-zero frame generation ID.
pub fn next_frame_generation_id() -> u64 {
    NEXT_FRAME_GENERATION_ID.fetch_add(1, Ordering::Relaxed)
}

/// Native planar YUV pixel formats uploaded directly to GPU Pass 1 without `swscale`.
///
/// Explicitly matches only 8-bit `YUV{420,422,444}P` (plus `YUVJ*` full-range variants)
/// and little-endian 10-bit `AV_PIX_FMT_YUV{420,422,444}P10LE` so `P10BE`, `P010LE`,
/// and `P12LE` route cleanly to the `swscale` RGBA8 fallback path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanarYuvFormat {
    Yuv420p8,
    Yuv422p8,
    Yuv444p8,
    Yuv420p10le,
    Yuv422p10le,
    Yuv444p10le,
}

impl PlanarYuvFormat {
    /// Classifies an FFmpeg `AVPixelFormat`. Returns `Some((format, is_yuvj_full_range))`
    /// only for the 6 explicitly supported native planar formats.
    pub fn from_av_pix_fmt(pix_fmt: ffi::AVPixelFormat) -> Option<(Self, bool)> {
        match pix_fmt {
            ffi::AV_PIX_FMT_YUV420P => Some((Self::Yuv420p8, false)),
            ffi::AV_PIX_FMT_YUVJ420P => Some((Self::Yuv420p8, true)),
            ffi::AV_PIX_FMT_YUV422P => Some((Self::Yuv422p8, false)),
            ffi::AV_PIX_FMT_YUVJ422P => Some((Self::Yuv422p8, true)),
            ffi::AV_PIX_FMT_YUV444P => Some((Self::Yuv444p8, false)),
            ffi::AV_PIX_FMT_YUVJ444P => Some((Self::Yuv444p8, true)),
            ffi::AV_PIX_FMT_YUV420P10LE => Some((Self::Yuv420p10le, false)),
            ffi::AV_PIX_FMT_YUV422P10LE => Some((Self::Yuv422p10le, false)),
            ffi::AV_PIX_FMT_YUV444P10LE => Some((Self::Yuv444p10le, false)),
            _ => None,
        }
    }

    /// Bytes per sample per plane (`1` for 8-bit, `2` for 10-bit LE).
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Yuv420p8 | Self::Yuv422p8 | Self::Yuv444p8 => 1,
            Self::Yuv420p10le | Self::Yuv422p10le | Self::Yuv444p10le => 2,
        }
    }

    /// Bit depth (`8` or `10`).
    pub const fn bit_depth(self) -> u8 {
        match self {
            Self::Yuv420p8 | Self::Yuv422p8 | Self::Yuv444p8 => 8,
            Self::Yuv420p10le | Self::Yuv422p10le | Self::Yuv444p10le => 10,
        }
    }

    /// Chroma plane `(width, height)` for the given luma `(width, height)`, honoring
    /// odd chroma dimensions `(w + 1) >> 1`.
    pub const fn chroma_dims(self, width: u32, height: u32) -> (u32, u32) {
        match self {
            Self::Yuv420p8 | Self::Yuv420p10le => ((width + 1) >> 1, (height + 1) >> 1),
            Self::Yuv422p8 | Self::Yuv422p10le => ((width + 1) >> 1, height),
            Self::Yuv444p8 | Self::Yuv444p10le => (width, height),
        }
    }
}

/// Owned, tightly packed top-down pixel buffers copied out of an `AVFrame`.
///
/// Raw `AVFrame` handles are never cached.
#[derive(Debug, Clone)]
pub enum FramePlanes {
    PlanarYuv {
        format: PlanarYuvFormat,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    },
    Rgba8Fallback {
        rgba: Vec<u8>,
        source_pix_fmt: String,
        swscale_used: bool,
    },
}

impl FramePlanes {
    /// Total heap bytes consumed by the pixel plane buffers.
    pub fn byte_size(&self) -> usize {
        match self {
            Self::PlanarYuv { y, u, v, .. } => y.len() + u.len() + v.len(),
            Self::Rgba8Fallback { rgba, .. } => rgba.len(),
        }
    }

    /// Computes the lowercase hex MD5 matching FFmpeg's `-f framemd5` raw plane layout
    /// (`Y || U || V` for planar YUV; `RGBA` for native RGBA8) using FFmpeg's `av_md5_*`.
    pub fn md5_hex(&self) -> String {
        let mut ctx = AVMD5::new();
        ctx.init();
        match self {
            Self::PlanarYuv { y, u, v, .. } => {
                ctx.update(y);
                ctx.update(u);
                ctx.update(v);
            }
            Self::Rgba8Fallback { rgba, .. } => {
                ctx.update(rgba);
            }
        }
        let digest = ctx.finalize();
        let mut hex = String::with_capacity(32);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(hex, "{byte:02x}");
        }
        hex
    }
}

/// Decoded picture type for HUD inspection (`I`, `P`, `B`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PictureType {
    I,
    P,
    B,
    Other(char),
}

impl PictureType {
    pub fn from_av(pict_type: ffi::AVPictureType) -> Self {
        let ch = unsafe { ffi::av_get_picture_type_char(pict_type) } as u8 as char;
        match ch {
            'I' => Self::I,
            'P' => Self::P,
            'B' => Self::B,
            other => Self::Other(other),
        }
    }

    pub const fn as_char(self) -> char {
        match self {
            Self::I => 'I',
            Self::P => 'P',
            Self::B => 'B',
            Self::Other(c) => c,
        }
    }
}

/// Indicates whether a color attribute was explicitly tagged or inferred by resolution heuristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorSource {
    Tagged,
    Inferred,
}

/// Per-frame color metadata carried to Milestone 2 Pass 1 shaders and HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameColorInfo {
    pub color_space: ffi::AVColorSpace,
    pub color_space_source: ColorSource,
    pub color_range: ffi::AVColorRange,
    pub color_range_source: ColorSource,
    pub color_primaries: ffi::AVColorPrimaries,
    pub color_transfer: ffi::AVColorTransferCharacteristic,
    pub chroma_location: ffi::AVChromaLocation,
}

impl FrameColorInfo {
    /// Extracts color metadata from an `AVFrame`, treating `yuvj*` as full range and
    /// inferring SD as BT.601 and HD (>= 720p) as BT.709 limited when unspecified.
    pub fn from_frame(frame: &AVFrame, is_yuvj: bool) -> Self {
        let (color_space, color_space_source) =
            if frame.colorspace != ffi::AVCOL_SPC_UNSPECIFIED {
                (frame.colorspace, ColorSource::Tagged)
            } else if frame.width >= 1280 || frame.height >= 720 {
                (ffi::AVCOL_SPC_BT709, ColorSource::Inferred)
            } else {
                (ffi::AVCOL_SPC_SMPTE170M, ColorSource::Inferred)
            };

        let (color_range, color_range_source) =
            if frame.color_range != ffi::AVCOL_RANGE_UNSPECIFIED {
                (frame.color_range, ColorSource::Tagged)
            } else if is_yuvj {
                (ffi::AVCOL_RANGE_JPEG, ColorSource::Tagged)
            } else {
                (ffi::AVCOL_RANGE_MPEG, ColorSource::Inferred)
            };

        Self {
            color_space,
            color_space_source,
            color_range,
            color_range_source,
            color_primaries: frame.color_primaries,
            color_transfer: frame.color_trc,
            chroma_location: frame.chroma_location,
        }
    }

    /// Returns `true` when the frame carries an HDR transfer characteristic (PQ / HLG)
    /// that requires an un-tonemapped SDR preview banner in the viewer.
    pub const fn is_hdr_transfer(&self) -> bool {
        matches!(
            self.color_transfer,
            ffi::AVCOL_TRC_SMPTE2084 | ffi::AVCOL_TRC_ARIB_STD_B67
        )
    }
}

/// A decoded, cacheable video frame owned completely in Rust heap memory.
#[derive(Debug, Clone)]
pub struct DecodedFrame {
    pub frame_index: usize,
    pub raw_pts: i64,
    pub pts_ns: i64,
    pub duration_ns: Option<i64>,
    pub width: u32,
    pub height: u32,
    /// Sample aspect ratio `(num, den)` (`(1, 1)` for square pixels).
    pub sample_aspect_ratio: (u32, u32),
    pub planes: FramePlanes,
    pub pict_type: PictureType,
    pub packet_size: Option<usize>,
    pub color_info: FrameColorInfo,
    pub display_matrix: Option<[i32; 9]>,
    pub generation_id: u64,
}

impl DecodedFrame {
    /// Approximate byte size used for byte-budgeted cache accounting.
    pub fn byte_size(&self) -> usize {
        self.planes.byte_size() + std::mem::size_of::<Self>()
    }
}

/// Maps an FFmpeg `AVColorSpace` to `libswscale`'s `SWS_CS_*` constant.
fn av_color_space_to_sws_cs(color_space: ffi::AVColorSpace) -> i32 {
    match color_space {
        ffi::AVCOL_SPC_BT709 => ffi::SWS_CS_ITU709 as i32,
        ffi::AVCOL_SPC_BT2020_NCL | ffi::AVCOL_SPC_BT2020_CL => ffi::SWS_CS_BT2020 as i32,
        ffi::AVCOL_SPC_SMPTE170M | ffi::AVCOL_SPC_BT470BG => ffi::SWS_CS_ITU601 as i32,
        ffi::AVCOL_SPC_SMPTE240M => ffi::SWS_CS_SMPTE240M as i32,
        ffi::AVCOL_SPC_FCC => ffi::SWS_CS_FCC as i32,
        _ => ffi::SWS_CS_ITU709 as i32,
    }
}

/// Returns `true` if `pix_fmt` is a legacy `yuvj*` full-range pixel format.
fn is_yuvj_pix_fmt(pix_fmt: ffi::AVPixelFormat) -> bool {
    matches!(
        pix_fmt,
        ffi::AV_PIX_FMT_YUVJ420P
            | ffi::AV_PIX_FMT_YUVJ422P
            | ffi::AV_PIX_FMT_YUVJ444P
            | ffi::AV_PIX_FMT_YUVJ440P
            | ffi::AV_PIX_FMT_YUVJ411P
    )
}

/// Returns `true` when `pix_fmt` is an RGB format according to FFmpeg's pixel format descriptor.
fn is_rgb_pix_fmt(pix_fmt: ffi::AVPixelFormat) -> bool {
    unsafe {
        let desc = ffi::av_pix_fmt_desc_get(pix_fmt);
        !desc.is_null() && (((*desc).flags & (ffi::AV_PIX_FMT_FLAG_RGB as u64)) != 0)
    }
}

/// Reusable `SwsContext` cache for non-native pixel formats routed to RGBA8 fallback.
pub struct SwsFallbackState {
    ctx: SwsContext,
    src_w: i32,
    src_h: i32,
    src_fmt: ffi::AVPixelFormat,
    color_space: ffi::AVColorSpace,
    color_range: ffi::AVColorRange,
}

impl SwsFallbackState {
    fn convert_to_rgba(
        slot: &mut Option<Self>,
        frame: &AVFrame,
        width: usize,
        height: usize,
        color_info: &FrameColorInfo,
    ) -> Result<Vec<u8>> {
        let needs_recreate = match slot {
            Some(s) => {
                s.src_w != frame.width
                    || s.src_h != frame.height
                    || s.src_fmt != frame.format
                    || s.color_space != color_info.color_space
                    || s.color_range != color_info.color_range
            }
            None => true,
        };
        if needs_recreate {
            let mut ctx = SwsContext::get_context(
                frame.width,
                frame.height,
                frame.format,
                frame.width,
                frame.height,
                ffi::AV_PIX_FMT_RGBA,
                ffi::SWS_BILINEAR,
                None,
                None,
                None,
            )
            .context("sws_getContext failed for RGBA8 fallback")?;

            // Configure exact tagged/inferred YUV->RGB matrix & range for non-RGB inputs.
            if !is_rgb_pix_fmt(frame.format) {
                let cs_id = av_color_space_to_sws_cs(color_info.color_space);
                let src_range = i32::from(color_info.color_range == ffi::AVCOL_RANGE_JPEG);
                let dst_range = 1; // Full-range RGBA8 output
                unsafe {
                    let inv_table = ffi::sws_getCoefficients(cs_id);
                    if !inv_table.is_null() {
                        let _ = ffi::sws_setColorspaceDetails(
                            ctx.as_mut_ptr(),
                            inv_table,
                            src_range,
                            inv_table,
                            dst_range,
                            0,
                            1 << 16,
                            1 << 16,
                        );
                    }
                }
            }

            *slot = Some(Self {
                ctx,
                src_w: frame.width,
                src_h: frame.height,
                src_fmt: frame.format,
                color_space: color_info.color_space,
                color_range: color_info.color_range,
            });
        }

        let state = slot.as_mut().expect("SwsFallbackState initialized");
        let dst_stride = width
            .checked_mul(4)
            .context("RGBA row stride overflow")?;
        let total = dst_stride
            .checked_mul(height)
            .context("RGBA buffer size overflow")?;
        let mut rgba = vec![0u8; total];
        let stride_i32 = i32::try_from(dst_stride).context("RGBA stride exceeds i32")?;
        let dst_ptrs = [
            rgba.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        ];
        let dst_strides = [stride_i32, 0, 0, 0];

        unsafe {
            state
                .ctx
                .scale(
                    frame.data.as_ptr() as *const *const u8,
                    frame.linesize.as_ptr(),
                    0,
                    frame.height,
                    dst_ptrs.as_ptr(),
                    dst_strides.as_ptr(),
                )
                .context("sws_scale failed for RGBA8 fallback")?;
        }

        Ok(rgba)
    }
}

/// Copies a single image plane from `src_ptr` with stride `linesize` into a tightly packed
/// top-down `Vec<u8>`, stripping any horizontal padding and handling negative strides.
///
/// # Safety
/// `src_ptr` must be valid for `height` rows stepped by `linesize` bytes (following
/// FFmpeg's `AVFrame` convention: row `y` begins at `src_ptr.offset(y * linesize)` with
/// at least `row_bytes` readable bytes).
pub unsafe fn copy_plane_top_down(
    src_ptr: *const u8,
    linesize: i32,
    row_bytes: usize,
    height: usize,
) -> Result<Vec<u8>> {
    if src_ptr.is_null() {
        anyhow::bail!("plane data pointer is null");
    }
    let abs_stride = usize::try_from(linesize.unsigned_abs())
        .context("invalid plane linesize")?;
    if abs_stride < row_bytes {
        anyhow::bail!(
            "plane |linesize| ({abs_stride}) is smaller than row_bytes ({row_bytes})"
        );
    }

    let total = row_bytes
        .checked_mul(height)
        .context("plane byte size overflow")?;
    let mut dst = vec![0u8; total];

    if linesize > 0 && abs_stride == row_bytes {
        // Tightly packed top-down fast path
        unsafe {
            let src = slice::from_raw_parts(src_ptr, total);
            dst.copy_from_slice(src);
        }
        return Ok(dst);
    }

    let step = linesize as isize;
    for y in 0..height {
        let src_row = unsafe {
            let ptr = src_ptr.offset((y as isize) * step);
            slice::from_raw_parts(ptr, row_bytes)
        };
        let dst_off = y * row_bytes;
        dst[dst_off..dst_off + row_bytes].copy_from_slice(src_row);
    }

    Ok(dst)
}

/// Copies an `AVFrame` into tightly packed top-down [`FramePlanes`] + [`FrameColorInfo`].
pub fn copy_avframe(
    frame: &AVFrame,
    sws_cache: &mut Option<SwsFallbackState>,
) -> Result<(FramePlanes, FrameColorInfo)> {
    let width = u32::try_from(frame.width).context("negative AVFrame width")?;
    let height = u32::try_from(frame.height).context("negative AVFrame height")?;
    if width == 0 || height == 0 {
        anyhow::bail!("AVFrame has zero dimension ({width}x{height})");
    }
    if frame.format == ffi::AV_PIX_FMT_NONE || frame.format < 0 {
        anyhow::bail!("AVFrame has invalid pixel format ({})", frame.format);
    }

    if let Some((fmt, is_yuvj)) = PlanarYuvFormat::from_av_pix_fmt(frame.format) {
        let bps = fmt.bytes_per_sample();
        let (cw, ch) = fmt.chroma_dims(width, height);
        let y_row = (width as usize) * bps;
        let c_row = (cw as usize) * bps;

        let y = unsafe { copy_plane_top_down(frame.data[0], frame.linesize[0], y_row, height as usize)? };
        let u = unsafe { copy_plane_top_down(frame.data[1], frame.linesize[1], c_row, ch as usize)? };
        let v = unsafe { copy_plane_top_down(frame.data[2], frame.linesize[2], c_row, ch as usize)? };

        let color_info = FrameColorInfo::from_frame(frame, is_yuvj);
        return Ok((FramePlanes::PlanarYuv { format: fmt, y, u, v }, color_info));
    }

    let source_pix_fmt = unsafe {
        let ptr = ffi::av_get_pix_fmt_name(frame.format);
        if ptr.is_null() {
            format!("unknown({})", frame.format)
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    let color_info = FrameColorInfo::from_frame(frame, is_yuvj_pix_fmt(frame.format));

    if frame.format == ffi::AV_PIX_FMT_RGBA {
        let row_bytes = (width as usize) * 4;
        let rgba = unsafe {
            copy_plane_top_down(frame.data[0], frame.linesize[0], row_bytes, height as usize)?
        };
        return Ok((
            FramePlanes::Rgba8Fallback {
                rgba,
                source_pix_fmt,
                swscale_used: false,
            },
            color_info,
        ));
    }

    let rgba = SwsFallbackState::convert_to_rgba(
        sws_cache,
        frame,
        width as usize,
        height as usize,
        &color_info,
    )?;
    Ok((
        FramePlanes::Rgba8Fallback {
            rgba,
            source_pix_fmt,
            swscale_used: true,
        },
        color_info,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_native_10bit_formats_route_to_fallback() {
        // Explicitly supported native formats
        assert_eq!(
            PlanarYuvFormat::from_av_pix_fmt(ffi::AV_PIX_FMT_YUV420P10LE),
            Some((PlanarYuvFormat::Yuv420p10le, false))
        );
        assert_eq!(
            PlanarYuvFormat::from_av_pix_fmt(ffi::AV_PIX_FMT_YUV422P10LE),
            Some((PlanarYuvFormat::Yuv422p10le, false))
        );
        assert_eq!(
            PlanarYuvFormat::from_av_pix_fmt(ffi::AV_PIX_FMT_YUV444P10LE),
            Some((PlanarYuvFormat::Yuv444p10le, false))
        );
        assert_eq!(
            PlanarYuvFormat::from_av_pix_fmt(ffi::AV_PIX_FMT_YUVJ420P),
            Some((PlanarYuvFormat::Yuv420p8, true))
        );

        // Must route to swscale fallback (NEVER treated as native P10LE)
        assert_eq!(
            PlanarYuvFormat::from_av_pix_fmt(ffi::AV_PIX_FMT_YUV420P10BE),
            None
        );
        assert_eq!(
            PlanarYuvFormat::from_av_pix_fmt(ffi::AV_PIX_FMT_P010LE),
            None
        );
        assert_eq!(
            PlanarYuvFormat::from_av_pix_fmt(ffi::AV_PIX_FMT_YUV420P12LE),
            None
        );
        assert_eq!(
            PlanarYuvFormat::from_av_pix_fmt(ffi::AV_PIX_FMT_RGB24),
            None
        );
    }

    #[test]
    fn odd_chroma_dimensions_round_up() {
        assert_eq!(PlanarYuvFormat::Yuv420p8.chroma_dims(161, 121), (81, 61));
        assert_eq!(PlanarYuvFormat::Yuv422p10le.chroma_dims(161, 121), (81, 121));
        assert_eq!(PlanarYuvFormat::Yuv444p8.chroma_dims(161, 121), (161, 121));
    }

    #[test]
    fn copy_plane_strips_padding_and_flips_negative_stride() {
        // 3 rows x 3 bytes, padded to linesize = 5
        let padded: Vec<u8> = vec![
            1, 2, 3, 0xAA, 0xBB, // row 0 (bottom in memory if flipped)
            4, 5, 6, 0xCC, 0xDD, // row 1
            7, 8, 9, 0xEE, 0xFF, // row 2 (top visual row when linesize = -5)
        ];

        // Positive stride: strips 2 padding bytes per row
        let pos = unsafe { copy_plane_top_down(padded.as_ptr(), 5, 3, 3).unwrap() };
        assert_eq!(pos, vec![1, 2, 3, 4, 5, 6, 7, 8, 9]);

        // Negative stride: data[0] points to visual row 0 (last row in memory = offset 10)
        // and stepping by -5 walks upward to offset 5 then offset 0.
        let neg_start = unsafe { padded.as_ptr().add(10) };
        let neg = unsafe { copy_plane_top_down(neg_start, -5, 3, 3).unwrap() };
        assert_eq!(neg, vec![7, 8, 9, 4, 5, 6, 1, 2, 3]);
    }

    #[test]
    fn sws_fallback_applies_tagged_matrix_and_range_on_flat_color() {
        // Construct a flat-color NV12 frame (non-native -> routes through SwsFallbackState).
        // Choose Y=126, Cb=80, Cr=200:
        //   - Under BT.709 limited (Y_off=16, Y_scale=219, C_off=128, C_scale=224):
        //     y = 110/219 = 0.50228, cb = -48/224 = -0.21429, cr = 72/224 = +0.32143
        //     R = 0.50228 + 1.5748*0.32143 = 1.008 -> 255
        //     G = 0.50228 - 0.18732*(-0.21429) - 0.46812*(0.32143) = 0.39196 -> ~100
        //     B = 0.50228 + 1.8556*(-0.21429) = 0.10465 -> ~27
        //   - Under BT.601 full (Y_off=0, Y_scale=255, C_off=128, C_scale=255):
        //     y = 126/255 = 0.49412, cb = -48/255 = -0.18824, cr = 72/255 = +0.28235
        //     R = 0.49412 + 1.402*0.28235 = 0.8900 -> ~227
        //     G = 0.49412 - 0.34414*(-0.18824) - 0.71414*(0.28235) = 0.3572 -> ~91
        //     B = 0.49412 + 1.772*(-0.18824) = 0.1606 -> ~41
        fn make_nv12_frame(
            cs: ffi::AVColorSpace,
            cr: ffi::AVColorRange,
            y_val: u8,
            u_val: u8,
            v_val: u8,
        ) -> AVFrame {
            let mut f = AVFrame::new();
            f.set_width(16);
            f.set_height(16);
            f.set_format(ffi::AV_PIX_FMT_NV12);
            f.get_buffer(1).expect("av_frame_get_buffer");
            unsafe {
                let raw = f.as_mut_ptr();
                (*raw).colorspace = cs;
                (*raw).color_range = cr;
                for row in 0..16 {
                    let y_ptr = (*raw).data[0].offset(row * (*raw).linesize[0] as isize);
                    std::ptr::write_bytes(y_ptr, y_val, 16);
                }
                for row in 0..8 {
                    let uv_ptr = (*raw).data[1].offset(row * (*raw).linesize[1] as isize);
                    let row_slice = std::slice::from_raw_parts_mut(uv_ptr, 16);
                    for pair in row_slice.as_chunks_mut::<2>().0 {
                        pair[0] = u_val;
                        pair[1] = v_val;
                    }
                }
            }
            f
        }

        let mut sws = None;

        let f709_lim = make_nv12_frame(
            ffi::AVCOL_SPC_BT709,
            ffi::AVCOL_RANGE_MPEG,
            126,
            80,
            200,
        );
        let (planes_709, info_709) = copy_avframe(&f709_lim, &mut sws).unwrap();
        assert_eq!(info_709.color_space, ffi::AVCOL_SPC_BT709);
        assert_eq!(info_709.color_range, ffi::AVCOL_RANGE_MPEG);
        let FramePlanes::Rgba8Fallback {
            rgba: rgba_709,
            swscale_used,
            ..
        } = planes_709
        else {
            panic!("expected Rgba8Fallback for NV12");
        };
        assert!(swscale_used);
        let center_709 = &rgba_709[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4];
        assert!(
            (center_709[0] as i32 - 255).abs() <= 3
                && (center_709[1] as i32 - 100).abs() <= 3
                && (center_709[2] as i32 - 27).abs() <= 3,
            "BT.709 limited swscale center pixel out of 3-LSB tolerance: {center_709:?}"
        );

        // Reuse the SAME sws slot with BT.601 full -> must reconfigure colorspace details!
        let f601_full = make_nv12_frame(
            ffi::AVCOL_SPC_SMPTE170M,
            ffi::AVCOL_RANGE_JPEG,
            126,
            80,
            200,
        );
        let (planes_601, info_601) = copy_avframe(&f601_full, &mut sws).unwrap();
        assert_eq!(info_601.color_space, ffi::AVCOL_SPC_SMPTE170M);
        assert_eq!(info_601.color_range, ffi::AVCOL_RANGE_JPEG);
        let FramePlanes::Rgba8Fallback {
            rgba: rgba_601,
            swscale_used,
            ..
        } = planes_601
        else {
            panic!("expected Rgba8Fallback for NV12");
        };
        assert!(swscale_used);
        let center_601 = &rgba_601[(8 * 16 + 8) * 4..(8 * 16 + 8) * 4 + 4];
        assert!(
            (center_601[0] as i32 - 227).abs() <= 3
                && (center_601[1] as i32 - 91).abs() <= 3
                && (center_601[2] as i32 - 41).abs() <= 3,
            "BT.601 full swscale center pixel out of 3-LSB tolerance: {center_601:?}"
        );
    }

    #[test]
    fn sws_fallback_convert_to_rgba_handles_rgb24_and_12bit_with_4_plane_arrays() {
        // 1. Packed non-native RGB24 -> RGBA8 via SwsFallbackState::convert_to_rgba
        let mut rgb_frame = AVFrame::new();
        rgb_frame.set_width(8);
        rgb_frame.set_height(6);
        rgb_frame.set_format(ffi::AV_PIX_FMT_RGB24);
        rgb_frame.get_buffer(1).expect("av_frame_get_buffer rgb24");
        unsafe {
            let raw = rgb_frame.as_mut_ptr();
            for row in 0..6 {
                let row_ptr = (*raw).data[0].offset(row * (*raw).linesize[0] as isize);
                let slice = std::slice::from_raw_parts_mut(row_ptr, 8 * 3);
                for px in slice.as_chunks_mut::<3>().0 {
                    px[0] = 42;
                    px[1] = 128;
                    px[2] = 210;
                }
            }
        }
        let color_info = FrameColorInfo::from_frame(&rgb_frame, false);
        let mut sws = None;
        let rgba = SwsFallbackState::convert_to_rgba(&mut sws, &rgb_frame, 8, 6, &color_info)
            .expect("RGB24 -> RGBA8 sws_scale");
        assert_eq!(rgba.len(), 8 * 6 * 4);
        for &px in rgba.as_chunks::<4>().0 {
            assert_eq!(px, [42, 128, 210, 255]);
        }

        // 2. Non-native planar 12-bit YUV420P12LE -> RGBA8 reusing the same SwsFallbackState slot
        let mut yuv12 = AVFrame::new();
        yuv12.set_width(8);
        yuv12.set_height(6);
        yuv12.set_format(ffi::AV_PIX_FMT_YUV420P12LE);
        yuv12.get_buffer(1).expect("av_frame_get_buffer yuv420p12le");
        unsafe {
            let raw = yuv12.as_mut_ptr();
            (*raw).colorspace = ffi::AVCOL_SPC_BT709;
            (*raw).color_range = ffi::AVCOL_RANGE_MPEG;
            // Neutral mid-gray in 12-bit limited: Y=2048, U=2048, V=2048
            for row in 0..6 {
                let y_ptr = (*raw).data[0].offset(row * (*raw).linesize[0] as isize) as *mut u16;
                for x in 0..8 {
                    *y_ptr.add(x) = 2048u16.to_le();
                }
            }
            for plane in [1usize, 2usize] {
                for row in 0..3 {
                    let c_ptr =
                        (*raw).data[plane].offset(row * (*raw).linesize[plane] as isize) as *mut u16;
                    for x in 0..4 {
                        *c_ptr.add(x) = 2048u16.to_le();
                    }
                }
            }
        }
        let (planes, _) = copy_avframe(&yuv12, &mut sws).expect("YUV420P12LE -> RGBA8 fallback");
        let FramePlanes::Rgba8Fallback {
            rgba: rgba12,
            swscale_used,
            ..
        } = planes
        else {
            panic!("expected Rgba8Fallback for YUV420P12LE");
        };
        assert!(swscale_used);
        assert_eq!(rgba12.len(), 8 * 6 * 4);
        let center = &rgba12[(3 * 8 + 4) * 4..(3 * 8 + 4) * 4 + 4];
        // Neutral gray: R ~= G ~= B around ~130, alpha == 255
        assert!(
            (center[0] as i32 - center[1] as i32).abs() <= 2
                && (center[1] as i32 - center[2] as i32).abs() <= 2
                && center[3] == 255,
            "unexpected YUV420P12LE neutral gray RGBA pixel: {center:?}"
        );
    }
}
