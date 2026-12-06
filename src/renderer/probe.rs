//! CPU Cursor Pixel Probe built directly on the shared [`ViewportTransform`] and
//! matching `convert.wgsl`'s 4-tap bilinear `chroma_location` upsampling & range/matrix math.

use crate::decoder::types::{DecodedFrame, FramePlanes, PlanarYuvFormat};
use crate::renderer::color::{ResolvedColorParams, chroma_siting_params};
use crate::renderer::transform::{DualViewportTransform, ViewportTransform};

/// Raw integer Y / Cb / Cr samples inspected directly from the cached CPU planar YUV frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawYuvSample {
    pub bit_depth: u8,
    pub y: u16,
    pub cb: u16,
    pub cr: u16,
    pub chroma_x: u32,
    pub chroma_y: u32,
}

/// Complete CPU Cursor Pixel Probe readout for one cursor pixel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelProbeResult {
    pub coded_x: u32,
    pub coded_y: u32,
    pub raw_yuv: Option<RawYuvSample>,
    /// Clamped signal-referred RGB `[0.0, 1.0]` matching Pass 1 -> Pass 2 output.
    pub rgb_f32: [f32; 3],
    /// Rounded 8-bit display RGB `[0..=255]`.
    pub rgb_u8: [u8; 3],
    /// Unclamped range-expanded luma `Y` (matching Pass 1 `.a`).
    pub luma_norm: f32,
}

#[inline]
fn read_plane_sample(buf: &[u8], width: u32, x: u32, y: u32, bit_depth: u8) -> u16 {
    let idx = (y as usize) * (width as usize) + (x as usize);
    if bit_depth == 10 {
        let off = idx * 2;
        u16::from_le_bytes([buf[off], buf[off + 1]])
    } else {
        u16::from(buf[idx])
    }
}

/// Reproduces `convert.wgsl`'s exact manual 4-tap bilinear chroma upsampling with
/// independent clamp-to-edge on `i0` and `i1`.
fn sample_chroma_bilinear_cpu(
    buf: &[u8],
    cw: u32,
    ch: u32,
    bit_depth: u8,
    cx: f32,
    cy: f32,
) -> f32 {
    let max_x = cw.saturating_sub(1) as i32;
    let max_y = ch.saturating_sub(1) as i32;

    let fx_floor = cx.floor();
    let fy_floor = cy.floor();
    let tx = cx - fx_floor;
    let ty = cy - fy_floor;

    let i0x = fx_floor as i32;
    let i0y = fy_floor as i32;
    let p0x = i0x.clamp(0, max_x) as u32;
    let p1x = (i0x + 1).clamp(0, max_x) as u32;
    let p0y = i0y.clamp(0, max_y) as u32;
    let p1y = (i0y + 1).clamp(0, max_y) as u32;

    let s00 = f32::from(read_plane_sample(buf, cw, p0x, p0y, bit_depth));
    let s10 = f32::from(read_plane_sample(buf, cw, p1x, p0y, bit_depth));
    let s01 = f32::from(read_plane_sample(buf, cw, p0x, p1y, bit_depth));
    let s11 = f32::from(read_plane_sample(buf, cw, p1x, p1y, bit_depth));

    let top = s00 + (s10 - s00) * tx;
    let bot = s01 + (s11 - s01) * tx;
    top + (bot - top) * ty
}

/// Probes the exact coded pixel `(x, y)` of `frame` using `resolved` color parameters.
pub fn probe_coded_pixel(
    frame: &DecodedFrame,
    resolved: &ResolvedColorParams,
    coded_x: u32,
    coded_y: u32,
) -> Option<PixelProbeResult> {
    if coded_x >= frame.width || coded_y >= frame.height {
        return None;
    }

    match &frame.planes {
        FramePlanes::PlanarYuv { format, y, u, v } => {
            let bd = format.bit_depth();
            let (cw, ch) = format.chroma_dims(frame.width, frame.height);
            let bps = format.bytes_per_sample();
            if y.len() < (frame.width as usize) * (frame.height as usize) * bps
                || u.len() < (cw as usize) * (ch as usize) * bps
                || v.len() < (cw as usize) * (ch as usize) * bps
            {
                return None;
            }

            let raw_y = read_plane_sample(y, frame.width, coded_x, coded_y, bd);

            // Raw subsampled chroma coordinate for inspecting exact stored Cb/Cr samples.
            let (chroma_x, chroma_y) = match format {
                PlanarYuvFormat::Yuv420p8 | PlanarYuvFormat::Yuv420p10le => {
                    ((coded_x / 2).min(cw - 1), (coded_y / 2).min(ch - 1))
                }
                PlanarYuvFormat::Yuv422p8 | PlanarYuvFormat::Yuv422p10le => {
                    ((coded_x / 2).min(cw - 1), coded_y.min(ch - 1))
                }
                PlanarYuvFormat::Yuv444p8 | PlanarYuvFormat::Yuv444p10le => (coded_x, coded_y),
            };
            let raw_cb = read_plane_sample(u, cw, chroma_x, chroma_y, bd);
            let raw_cr = read_plane_sample(v, cw, chroma_x, chroma_y, bd);

            // Upsampled Cb/Cr matching convert.wgsl's 4-tap bilinear + chroma_location siting.
            let siting = chroma_siting_params(*format, resolved.chroma_location, resolved.range);
            let cx = (coded_x as f32) * siting[0] + siting[2];
            let cy = (coded_y as f32) * siting[1] + siting[3];
            let up_u = sample_chroma_bilinear_cpu(u, cw, ch, bd, cx, cy);
            let up_v = sample_chroma_bilinear_cpu(v, cw, ch, bd, cx, cy);

            let [y_off, y_scale, c_off, c_scale] = resolved.range.raw_range_params(bd);
            let [cr_to_r, cb_to_g, cr_to_g, cb_to_b] = resolved.matrix.ycbcr_to_rgb_coeffs();

            let y_norm = (f32::from(raw_y) - y_off) / y_scale;
            let cb = (up_u - c_off) / c_scale;
            let cr = (up_v - c_off) / c_scale;

            let r = (y_norm + cr_to_r * cr).clamp(0.0, 1.0);
            let g = (y_norm + cb_to_g * cb + cr_to_g * cr).clamp(0.0, 1.0);
            let b = (y_norm + cb_to_b * cb).clamp(0.0, 1.0);

            Some(PixelProbeResult {
                coded_x,
                coded_y,
                raw_yuv: Some(RawYuvSample {
                    bit_depth: bd,
                    y: raw_y,
                    cb: raw_cb,
                    cr: raw_cr,
                    chroma_x,
                    chroma_y,
                }),
                rgb_f32: [r, g, b],
                rgb_u8: [
                    (r * 255.0).round() as u8,
                    (g * 255.0).round() as u8,
                    (b * 255.0).round() as u8,
                ],
                luma_norm: y_norm,
            })
        }
        FramePlanes::Rgba8Fallback { rgba, .. } => {
            let off = ((coded_y as usize) * (frame.width as usize) + (coded_x as usize)) * 4;
            if off + 3 >= rgba.len() {
                return None;
            }
            let r_u8 = rgba[off];
            let g_u8 = rgba[off + 1];
            let b_u8 = rgba[off + 2];
            let r = f32::from(r_u8) / 255.0;
            let g = f32::from(g_u8) / 255.0;
            let b = f32::from(b_u8) / 255.0;
            let [kr, kg, kb] = resolved.matrix.luma_weights();
            let luma_norm = (kr as f32) * r + (kg as f32) * g + (kb as f32) * b;

            Some(PixelProbeResult {
                coded_x,
                coded_y,
                raw_yuv: None,
                rgb_f32: [r, g, b],
                rgb_u8: [r_u8, g_u8, b_u8],
                luma_norm,
            })
        }
    }
}

/// Probes the pixel under a viewport-local physical pixel center `(fx, fy)` matching
/// WGSL `@builtin(position).xy - viewport_origin_px`.
pub fn probe_pixel_at_viewport_px(
    frame: &DecodedFrame,
    resolved: &ResolvedColorParams,
    transform: &ViewportTransform,
    vp_px: [f64; 2],
) -> Option<PixelProbeResult> {
    let (cx, cy) = transform.viewport_px_to_coded_pixel_index(vp_px)?;
    probe_coded_pixel(frame, resolved, cx, cy)
}

/// Probes the pixel under an egui logical cursor point `(pt_x, pt_y)`, snapping to the
/// physical framebuffer pixel center (`floor(pt * ppp) + 0.5`) so the readout agrees
/// pixel-for-pixel with the GPU fragment drawn at that cursor location.
pub fn probe_pixel_at_screen_pt(
    frame: &DecodedFrame,
    resolved: &ResolvedColorParams,
    transform: &ViewportTransform,
    pt_x: f32,
    pt_y: f32,
) -> Option<PixelProbeResult> {
    let vp_px = transform.screen_pt_to_viewport_px_center(pt_x, pt_y);
    probe_pixel_at_viewport_px(frame, resolved, transform, vp_px)
}

/// Exact pixel delta `(A - B)` computed from paired CPU Cursor Pixel Probe samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelDelta {
    /// Raw integer `(Y, Cb, Cr)` delta `(A - B)` when both streams are planar YUV of matching bit depth.
    pub raw_yuv_delta: Option<[i32; 3]>,
    /// Rounded 8-bit displayed RGB delta `(A - B)`.
    pub rgb_u8_delta: [i16; 3],
    /// Clamped signal-referred RGB delta `(A - B)` matching Pass 2 RGB Diff.
    pub rgb_f32_delta: [f32; 3],
    /// Unclamped plane-true normalized luma delta `(A - B)` matching Pass 2 Luma Diff.
    pub luma_delta: f32,
}

/// Dual-stream CPU Cursor Pixel Probe readout for Stream A, Stream B, and `Δ (A - B)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualPixelProbeResult {
    pub a: Option<PixelProbeResult>,
    pub b: Option<PixelProbeResult>,
    pub delta: Option<PixelDelta>,
}

impl DualPixelProbeResult {
    pub fn is_empty(&self) -> bool {
        self.a.is_none() && self.b.is_none()
    }
}

/// Computes exact `PixelDelta` `(A - B)` from two single-stream probe readouts.
pub fn compute_pixel_delta(a: &PixelProbeResult, b: &PixelProbeResult) -> PixelDelta {
    let raw_yuv_delta = match (a.raw_yuv, b.raw_yuv) {
        (Some(ra), Some(rb)) if ra.bit_depth == rb.bit_depth => Some([
            i32::from(ra.y) - i32::from(rb.y),
            i32::from(ra.cb) - i32::from(rb.cb),
            i32::from(ra.cr) - i32::from(rb.cr),
        ]),
        _ => None,
    };
    PixelDelta {
        raw_yuv_delta,
        rgb_u8_delta: [
            i16::from(a.rgb_u8[0]) - i16::from(b.rgb_u8[0]),
            i16::from(a.rgb_u8[1]) - i16::from(b.rgb_u8[1]),
            i16::from(a.rgb_u8[2]) - i16::from(b.rgb_u8[2]),
        ],
        rgb_f32_delta: [
            a.rgb_f32[0] - b.rgb_f32[0],
            a.rgb_f32[1] - b.rgb_f32[1],
            a.rgb_f32[2] - b.rgb_f32[2],
        ],
        luma_delta: a.luma_norm - b.luma_norm,
    }
}

/// Probes both Stream A and Stream B under an egui logical cursor point `(pt_x, pt_y)` via the
/// shared [`DualViewportTransform`] (works identically in Overlay and Side-by-Side layouts).
pub fn probe_dual_at_screen_pt(
    stream_a: Option<(&DecodedFrame, &ResolvedColorParams)>,
    stream_b: Option<(&DecodedFrame, &ResolvedColorParams)>,
    transform: &DualViewportTransform,
    pt_x: f32,
    pt_y: f32,
) -> DualPixelProbeResult {
    let (coord_a, coord_b) = transform.screen_pt_to_coded_pixels(pt_x, pt_y);
    let a = match (stream_a, coord_a) {
        (Some((fa, ra)), Some((x, y))) => probe_coded_pixel(fa, ra, x, y),
        _ => None,
    };
    let b = match (stream_b, coord_b) {
        (Some((fb, rb)), Some((x, y))) => probe_coded_pixel(fb, rb, x, y),
        _ => None,
    };
    let delta = match (&a, &b) {
        (Some(pa), Some(pb)) => Some(compute_pixel_delta(pa, pb)),
        _ => None,
    };
    DualPixelProbeResult { a, b, delta }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::types::{ColorSource, FrameColorInfo, PictureType};
    use crate::renderer::color::{ColorOverride, resolve_color_params_for_frame};
    use crate::renderer::transform::{DualLayout, FrameGeometry, ViewportPixels};
    use rsmpeg::ffi;

    fn make_yuv_frame(bd: u8, y_val: u16, u_val: u16, v_val: u16) -> DecodedFrame {
        let fmt = if bd == 10 {
            PlanarYuvFormat::Yuv444p10le
        } else {
            PlanarYuvFormat::Yuv444p8
        };
        let pack = |val: u16| -> Vec<u8> {
            if bd == 10 {
                let mut out = Vec::with_capacity(8);
                for _ in 0..4 {
                    out.extend_from_slice(&val.to_le_bytes());
                }
                out
            } else {
                vec![val as u8; 4]
            }
        };
        DecodedFrame {
            frame_index: 0,
            raw_pts: 0,
            pts_ns: 0,
            duration_ns: None,
            width: 2,
            height: 2,
            sample_aspect_ratio: (1, 1),
            planes: FramePlanes::PlanarYuv {
                format: fmt,
                y: pack(y_val),
                u: pack(u_val),
                v: pack(v_val),
            },
            pict_type: PictureType::I,
            packet_size: None,
            color_info: FrameColorInfo {
                color_space: ffi::AVCOL_SPC_BT709,
                color_space_source: ColorSource::Tagged,
                color_range: ffi::AVCOL_RANGE_MPEG,
                color_range_source: ColorSource::Tagged,
                color_primaries: ffi::AVCOL_PRI_BT709,
                color_transfer: ffi::AVCOL_TRC_BT709,
                chroma_location: ffi::AVCHROMA_LOC_LEFT,
            },
            display_matrix: None,
            generation_id: 1,
        }
    }

    #[test]
    fn dual_probe_computes_exact_deltas_and_omits_raw_delta_on_8_vs_10_bit() {
        let fa8 = make_yuv_frame(8, 126, 128, 128);
        let fb8 = make_yuv_frame(8, 116, 128, 148);
        let fb10 = make_yuv_frame(10, 126 << 2, 128 << 2, 128 << 2);

        let ra = resolve_color_params_for_frame(&fa8, ColorOverride::default());
        let rb8 = resolve_color_params_for_frame(&fb8, ColorOverride::default());
        let rb10 = resolve_color_params_for_frame(&fb10, ColorOverride::default());

        let vp = ViewportPixels::from_physical(0, 0, 2, 2, 1.0);
        let dual = DualViewportTransform::new(
            Some(FrameGeometry::from_frame(&fa8)),
            Some(FrameGeometry::from_frame(&fb8)),
            vp,
            DualLayout::Overlay,
            1.0,
            [0.0, 0.0],
        );

        let res_8v8 = probe_dual_at_screen_pt(Some((&fa8, &ra)), Some((&fb8, &rb8)), &dual, 0.2, 0.2);
        let delta = res_8v8.delta.expect("expected delta for 8v8");
        assert_eq!(delta.raw_yuv_delta, Some([10, 0, -20]));
        assert!((delta.luma_delta - (10.0 / 219.0)).abs() < 1e-5);

        // 8-bit vs 10-bit promoted frame: raw_yuv_delta must be None (mismatched bit depths),
        // while normalized luma_delta and rgb_f32_delta match near 0!
        let res_8v10 =
            probe_dual_at_screen_pt(Some((&fa8, &ra)), Some((&fb10, &rb10)), &dual, 0.2, 0.2);
        let delta10 = res_8v10.delta.expect("expected delta for 8v10");
        assert!(delta10.raw_yuv_delta.is_none());
        assert!(delta10.luma_delta.abs() < 1e-5);
        for c in delta10.rgb_f32_delta {
            assert!(c.abs() < 1e-5);
        }
    }
}
