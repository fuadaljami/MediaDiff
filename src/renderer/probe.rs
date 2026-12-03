//! CPU Cursor Pixel Probe built directly on the shared [`ViewportTransform`] and
//! matching `convert.wgsl`'s 4-tap bilinear `chroma_location` upsampling & range/matrix math.

use crate::decoder::types::{DecodedFrame, FramePlanes, PlanarYuvFormat};
use crate::renderer::color::{ResolvedColorParams, chroma_siting_params};
use crate::renderer::transform::ViewportTransform;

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
