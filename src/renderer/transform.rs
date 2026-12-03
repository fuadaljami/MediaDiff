//! Shared pure-Rust coordinate transform used identically by Pass 2 GPU uniforms
//! and the CPU Cursor Pixel Probe.
//!
//! Transform order:
//! 1. Coded pixel space `(x_c, y_c) in [0, W_c] x [0, H_c]` (pixel `(i, j)` center at `(i + 0.5, j + 0.5)`).
//! 2. `sample_aspect_ratio` (SAR) applied on coded axes **before** display matrix rotation/flip.
//! 3. `AV_PKT_DATA_DISPLAYMATRIX` 2x2 linear orientation (`p' = a*p + c*q`, `q' = b*p + d*q`).
//! 4. Pan and zoom in physical viewport pixels, matching WGSL's `@builtin(position).xy`
//!    pixel-center (`+0.5`) convention and `egui`'s `pixels_per_point` rounding.

/// Normalized 2x2 orientation derived from FFmpeg's 3x3 `AV_PKT_DATA_DISPLAYMATRIX`.
///
/// Follows `libavutil/display.h`:
/// ```text
/// [p, q] * [[a, b], [c, d]] = [a*p + c*q, b*p + d*q]
/// ```
/// where `(p, q)` are centered SAR-corrected coded coordinates (`+x` right, `+y` down)
/// and `(p', q')` are centered display coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisplayOrientation {
    /// Forward matrix entries: `x_d = a*p + c*q`, `y_d = b*p + d*q`.
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    /// Inverse matrix entries: `p = inv_a*x_d + inv_c*y_d`, `q = inv_b*x_d + inv_d*y_d`.
    pub inv_a: f64,
    pub inv_b: f64,
    pub inv_c: f64,
    pub inv_d: f64,
}

impl Default for DisplayOrientation {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl DisplayOrientation {
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        inv_a: 1.0,
        inv_b: 0.0,
        inv_c: 0.0,
        inv_d: 1.0,
    };

    /// Parses FFmpeg's 9-element row-major 16.16 fixed-point `AV_PKT_DATA_DISPLAYMATRIX`
    /// into a unit-row-normalized 2x2 orientation. Falls back to identity if `None` or singular.
    pub fn from_display_matrix(matrix: Option<[i32; 9]>) -> Self {
        let Some(m) = matrix else {
            return Self::IDENTITY;
        };
        let raw_a = f64::from(m[0]) / 65536.0;
        let raw_b = f64::from(m[1]) / 65536.0;
        let raw_c = f64::from(m[3]) / 65536.0;
        let raw_d = f64::from(m[4]) / 65536.0;

        let len0 = raw_a.hypot(raw_b);
        let len1 = raw_c.hypot(raw_d);
        if !len0.is_finite() || !len1.is_finite() || len0 < 1e-6 || len1 < 1e-6 {
            return Self::IDENTITY;
        }

        let a = raw_a / len0;
        let b = raw_b / len0;
        let c = raw_c / len1;
        let d = raw_d / len1;

        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-6 {
            return Self::IDENTITY;
        }

        Self {
            a,
            b,
            c,
            d,
            inv_a: d / det,
            inv_b: -b / det,
            inv_c: -c / det,
            inv_d: a / det,
        }
    }

    /// Maps centered SAR-corrected coded coords `(p, q)` to centered display coords `(x_d, y_d)`.
    #[inline]
    pub fn forward(&self, p: f64, q: f64) -> [f64; 2] {
        [self.a * p + self.c * q, self.b * p + self.d * q]
    }

    /// Maps centered display coords `(x_d, y_d)` back to centered SAR-corrected coded coords `(p, q)`.
    #[inline]
    pub fn inverse(&self, x_d: f64, y_d: f64) -> [f64; 2] {
        [
            self.inv_a * x_d + self.inv_c * y_d,
            self.inv_b * x_d + self.inv_d * y_d,
        ]
    }

    /// Oriented display bounding box `(W_disp, H_disp)` for a SAR-corrected coded size `(w_sar, h_sar)`.
    #[inline]
    pub fn display_extent(&self, w_sar: f64, h_sar: f64) -> (f64, f64) {
        let w = self.a.abs() * w_sar + self.c.abs() * h_sar;
        let h = self.b.abs() * w_sar + self.d.abs() * h_sar;
        (w, h)
    }

    /// Returns `true` when the display matrix includes a mirror reflection (`det < 0`).
    #[inline]
    pub fn is_flipped(&self) -> bool {
        (self.a * self.d - self.b * self.c) < 0.0
    }

    /// Approximate counterclockwise rotation angle in degrees matching `av_display_rotation_get`.
    #[inline]
    pub fn rotation_deg(&self) -> f64 {
        let deg = -self.b.atan2(self.a).to_degrees();
        if deg == 0.0 { 0.0 } else { deg }
    }
}

/// Unclamped viewport rectangle in physical framebuffer pixels, rounded identically to
/// `epaint::ViewportInPixels::from_points`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportPixels {
    pub left_px: i32,
    pub top_px: i32,
    pub width_px: i32,
    pub height_px: i32,
    pub pixels_per_point: f32,
}

impl ViewportPixels {
    /// Converts logical egui points `[min_x, min_y]..[max_x, max_y]` to physical pixels
    /// using the exact `.round()` rule of `epaint::ViewportInPixels::from_points` without
    /// clamping away off-screen origin coordinates (so clipped viewports never shift).
    pub fn from_points(min_pt: [f32; 2], max_pt: [f32; 2], pixels_per_point: f32) -> Self {
        let ppp = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
            pixels_per_point
        } else {
            1.0
        };
        let left_px = (min_pt[0] * ppp).round() as i32;
        let top_px = (min_pt[1] * ppp).round() as i32;
        let right_px = (max_pt[0] * ppp).round() as i32;
        let bottom_px = (max_pt[1] * ppp).round() as i32;
        Self {
            left_px,
            top_px,
            width_px: (right_px - left_px).max(0),
            height_px: (bottom_px - top_px).max(0),
            pixels_per_point: ppp,
        }
    }

    /// Constructs a `ViewportPixels` directly from integer physical pixel bounds.
    pub const fn from_physical(
        left_px: i32,
        top_px: i32,
        width_px: i32,
        height_px: i32,
        pixels_per_point: f32,
    ) -> Self {
        Self {
            left_px,
            top_px,
            width_px: if width_px > 0 { width_px } else { 0 },
            height_px: if height_px > 0 { height_px } else { 0 },
            pixels_per_point,
        }
    }
}

/// Validated, non-empty physical pixel rectangle guaranteed to fit strictly inside
/// `[0, screen_w] x [0, screen_h]` for `wgpu::RenderPass::{set_viewport, set_scissor_rect}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClampedRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Guards against `0x0` minimized windows and collapsed or out-of-bounds `clip_rect_in_pixels()`,
/// clamping strictly to `screen_size_px`. Returns `None` if nothing is visible.
pub fn clamp_clip_rect(
    left_px: i32,
    top_px: i32,
    width_px: i32,
    height_px: i32,
    screen_size_px: [u32; 2],
) -> Option<ClampedRect> {
    let screen_w = screen_size_px[0];
    let screen_h = screen_size_px[1];
    if screen_w == 0 || screen_h == 0 || width_px <= 0 || height_px <= 0 {
        return None;
    }

    let sw = i64::from(screen_w);
    let sh = i64::from(screen_h);
    let x0 = i64::from(left_px).clamp(0, sw);
    let y0 = i64::from(top_px).clamp(0, sh);
    let x1 = (i64::from(left_px) + i64::from(width_px)).clamp(x0, sw);
    let y1 = (i64::from(top_px) + i64::from(height_px)).clamp(y0, sh);

    let w = (x1 - x0) as u32;
    let h = (y1 - y0) as u32;
    if w == 0 || h == 0 {
        return None;
    }

    Some(ClampedRect {
        x: x0 as u32,
        y: y0 as u32,
        width: w,
        height: h,
    })
}

/// Exact 2D affine mapping from physical framebuffer pixel center `pos.xy` (`@builtin(position).xy`)
/// to coded image UV `[0, 1] x [0, 1]`, shared between Pass 2 WGSL and CPU tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuViewportAffine {
    pub viewport_origin_px: [f32; 2],
    pub uv_origin: [f32; 2],
    pub uv_row0: [f32; 2],
    pub uv_row1: [f32; 2],
}

impl GpuViewportAffine {
    /// Evaluates the exact WGSL expression at a framebuffer pixel center `frag_pos_xy = (ix + 0.5, iy + 0.5)`.
    #[inline]
    pub fn eval_frag_pos(&self, frag_pos_xy: [f32; 2]) -> [f32; 2] {
        let vp_x = frag_pos_xy[0] - self.viewport_origin_px[0];
        let vp_y = frag_pos_xy[1] - self.viewport_origin_px[1];
        [
            self.uv_origin[0] + self.uv_row0[0] * vp_x + self.uv_row0[1] * vp_y,
            self.uv_origin[1] + self.uv_row1[0] * vp_x + self.uv_row1[1] * vp_y,
        ]
    }
}

/// Complete single-source-of-truth transform connecting coded pixels, SAR/display orientation,
/// pan/zoom, physical framebuffer pixel centers (`+0.5`), and egui logical points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportTransform {
    pub coded_width: u32,
    pub coded_height: u32,
    /// Effective scale along coded X and Y axes (`sar_x / sar_y == sar`, `min == 1.0`).
    pub sar_x: f64,
    pub sar_y: f64,
    pub orientation: DisplayOrientation,
    /// Oriented display-space bounding box in square display pixels.
    pub display_width: f64,
    pub display_height: f64,
    pub viewport: ViewportPixels,
    /// Physical viewport pixels per square display pixel (`1.0` == physical `1:1`).
    pub zoom: f64,
    /// Pan offset of the oriented image center relative to viewport center in physical pixels.
    pub pan_px: [f64; 2],
}

impl ViewportTransform {
    /// Builds a `ViewportTransform` with SAR applied on coded axes *before* `display_matrix`.
    pub fn new(
        coded_width: u32,
        coded_height: u32,
        sample_aspect_ratio: (u32, u32),
        display_matrix: Option<[i32; 9]>,
        viewport: ViewportPixels,
        zoom: f64,
        pan_px: [f64; 2],
    ) -> Self {
        let sar = if sample_aspect_ratio.0 > 0 && sample_aspect_ratio.1 > 0 {
            f64::from(sample_aspect_ratio.0) / f64::from(sample_aspect_ratio.1)
        } else {
            1.0
        };
        // Never shrink either coded axis at 1:1 zoom while preserving exact SAR ratio.
        let (sar_x, sar_y) = if sar >= 1.0 {
            (sar, 1.0)
        } else {
            (1.0, 1.0 / sar)
        };

        let orientation = DisplayOrientation::from_display_matrix(display_matrix);
        let w_sar = f64::from(coded_width.max(1)) * sar_x;
        let h_sar = f64::from(coded_height.max(1)) * sar_y;
        let (display_width, display_height) = orientation.display_extent(w_sar, h_sar);

        let safe_zoom = if zoom.is_finite() && zoom > 1e-6 {
            zoom
        } else {
            1.0
        };

        Self {
            coded_width,
            coded_height,
            sar_x,
            sar_y,
            orientation,
            display_width,
            display_height,
            viewport,
            zoom: safe_zoom,
            pan_px,
        }
    }

    /// Computes the zoom factor that fits the oriented DAR image cleanly inside `self.viewport`.
    pub fn fit_zoom(&self) -> f64 {
        if self.viewport.width_px <= 0
            || self.viewport.height_px <= 0
            || self.display_width <= 0.0
            || self.display_height <= 0.0
        {
            return 1.0;
        }
        let zx = f64::from(self.viewport.width_px) / self.display_width;
        let zy = f64::from(self.viewport.height_px) / self.display_height;
        zx.min(zy).max(1e-6)
    }

    /// Converts a framebuffer integer pixel `(ix, iy)`'s pixel center `(ix + 0.5, iy + 0.5)`
    /// (matching WGSL `@builtin(position).xy`) into viewport-local physical pixel coordinates.
    #[inline]
    pub fn framebuffer_pixel_center_to_viewport_px(&self, ix: u32, iy: u32) -> [f64; 2] {
        [
            (f64::from(ix) + 0.5) - f64::from(self.viewport.left_px),
            (f64::from(iy) + 0.5) - f64::from(self.viewport.top_px),
        ]
    }

    /// Converts an egui logical point `(pt_x, pt_y)` to the physical framebuffer pixel index
    /// `(ix, iy)` containing that point (`floor(pt * ppp)`).
    #[inline]
    pub fn screen_pt_to_framebuffer_pixel(&self, pt_x: f32, pt_y: f32) -> [i32; 2] {
        let ppp = f64::from(self.viewport.pixels_per_point);
        [
            (f64::from(pt_x) * ppp).floor() as i32,
            (f64::from(pt_y) * ppp).floor() as i32,
        ]
    }

    /// Converts an egui logical point `(pt_x, pt_y)` to the exact pixel center (`floor + 0.5`)
    /// in viewport-local physical pixels — guaranteed to match WGSL `@builtin(position).xy`
    /// for the physical pixel under the cursor (including non-integer HiDPI like `1.5`).
    #[inline]
    pub fn screen_pt_to_viewport_px_center(&self, pt_x: f32, pt_y: f32) -> [f64; 2] {
        let fb = self.screen_pt_to_framebuffer_pixel(pt_x, pt_y);
        [
            (f64::from(fb[0]) + 0.5) - f64::from(self.viewport.left_px),
            (f64::from(fb[1]) + 0.5) - f64::from(self.viewport.top_px),
        ]
    }

    /// Converts an egui logical point `(pt_x, pt_y)` continuously to viewport-local physical
    /// pixels (`pt * ppp - origin_px`), suitable for smooth pan & zoom-about-cursor controls.
    #[inline]
    pub fn screen_pt_to_viewport_px_continuous(&self, pt_x: f32, pt_y: f32) -> [f64; 2] {
        let ppp = f64::from(self.viewport.pixels_per_point);
        [
            f64::from(pt_x) * ppp - f64::from(self.viewport.left_px),
            f64::from(pt_y) * ppp - f64::from(self.viewport.top_px),
        ]
    }

    /// Forward transform: coded pixel coordinates `(x_c, y_c)` -> viewport-local physical pixels.
    pub fn coded_px_to_viewport_px(&self, coded_px: [f64; 2]) -> [f64; 2] {
        let w_c = f64::from(self.coded_width.max(1));
        let h_c = f64::from(self.coded_height.max(1));
        let p = (coded_px[0] - 0.5 * w_c) * self.sar_x;
        let q = (coded_px[1] - 0.5 * h_c) * self.sar_y;
        let [x_d, y_d] = self.orientation.forward(p, q);
        [
            0.5 * f64::from(self.viewport.width_px) + self.pan_px[0] + x_d * self.zoom,
            0.5 * f64::from(self.viewport.height_px) + self.pan_px[1] + y_d * self.zoom,
        ]
    }

    /// Inverse transform: viewport-local physical pixels `(fx, fy)` -> coded pixel coordinates `(x_c, y_c)`.
    pub fn viewport_px_to_coded_px(&self, vp_px: [f64; 2]) -> [f64; 2] {
        let w_c = f64::from(self.coded_width.max(1));
        let h_c = f64::from(self.coded_height.max(1));
        let x_d = (vp_px[0] - 0.5 * f64::from(self.viewport.width_px) - self.pan_px[0]) / self.zoom;
        let y_d =
            (vp_px[1] - 0.5 * f64::from(self.viewport.height_px) - self.pan_px[1]) / self.zoom;
        let [p, q] = self.orientation.inverse(x_d, y_d);
        [p / self.sar_x + 0.5 * w_c, q / self.sar_y + 0.5 * h_c]
    }

    /// Inverse transform: viewport-local physical pixels `(fx, fy)` -> normalized coded UV `[0, 1]^2`.
    pub fn viewport_px_to_coded_uv(&self, vp_px: [f64; 2]) -> [f64; 2] {
        let coded = self.viewport_px_to_coded_px(vp_px);
        [
            coded[0] / f64::from(self.coded_width.max(1)),
            coded[1] / f64::from(self.coded_height.max(1)),
        ]
    }

    /// Maps a viewport-local physical pixel center `(fx, fy)` to an integer coded luma pixel
    /// `(x, y)` iff it lands inside `[0, 1) x [0, 1)`.
    pub fn viewport_px_to_coded_pixel_index(&self, vp_px: [f64; 2]) -> Option<(u32, u32)> {
        if self.coded_width == 0 || self.coded_height == 0 {
            return None;
        }
        let [u, v] = self.viewport_px_to_coded_uv(vp_px);
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return None;
        }
        let x = (u * f64::from(self.coded_width))
            .floor()
            .clamp(0.0, f64::from(self.coded_width - 1)) as u32;
        let y = (v * f64::from(self.coded_height))
            .floor()
            .clamp(0.0, f64::from(self.coded_height - 1)) as u32;
        Some((x, y))
    }

    /// Updates `self.zoom` and `self.pan_px` so that the image point currently underneath
    /// `cursor_vp_px` remains fixed at `cursor_vp_px` after zooming to `new_zoom`.
    pub fn zoom_about_viewport_px(&mut self, cursor_vp_px: [f64; 2], new_zoom: f64) {
        if !new_zoom.is_finite() || new_zoom <= 1e-6 {
            return;
        }
        let cx = 0.5 * f64::from(self.viewport.width_px);
        let cy = 0.5 * f64::from(self.viewport.height_px);
        let ratio = new_zoom / self.zoom;
        self.pan_px[0] = (cursor_vp_px[0] - cx) - ((cursor_vp_px[0] - cx) - self.pan_px[0]) * ratio;
        self.pan_px[1] = (cursor_vp_px[1] - cy) - ((cursor_vp_px[1] - cy) - self.pan_px[1]) * ratio;
        self.zoom = new_zoom;
    }

    /// Produces the exact 2D affine coefficients consumed by `compose.wgsl`.
    pub fn to_gpu_affine(&self) -> GpuViewportAffine {
        let w_c = f64::from(self.coded_width.max(1));
        let h_c = f64::from(self.coded_height.max(1));
        let cx = 0.5 * f64::from(self.viewport.width_px) + self.pan_px[0];
        let cy = 0.5 * f64::from(self.viewport.height_px) + self.pan_px[1];

        let inv_z = 1.0 / self.zoom;
        let du_dfx = (self.orientation.inv_a * inv_z) / (self.sar_x * w_c);
        let du_dfy = (self.orientation.inv_c * inv_z) / (self.sar_x * w_c);
        let dv_dfx = (self.orientation.inv_b * inv_z) / (self.sar_y * h_c);
        let dv_dfy = (self.orientation.inv_d * inv_z) / (self.sar_y * h_c);

        let u0 = 0.5 - du_dfx * cx - du_dfy * cy;
        let v0 = 0.5 - dv_dfx * cx - dv_dfy * cy;

        GpuViewportAffine {
            viewport_origin_px: [self.viewport.left_px as f32, self.viewport.top_px as f32],
            uv_origin: [u0 as f32, v0 as f32],
            uv_row0: [du_dfx as f32, du_dfy as f32],
            uv_row1: [dv_dfx as f32, dv_dfy as f32],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix_from_2x2(a: i32, b: i32, c: i32, d: i32) -> [i32; 9] {
        [a * 65536, b * 65536, 0, c * 65536, d * 65536, 0, 0, 0, 1 << 30]
    }

    #[test]
    fn forward_inverse_roundtrip_across_rotations_flips_sar_and_hidpi() {
        // Test 0, 90 CCW (matches hdr_tags.mp4), 180, 270 CCW (90 CW), hflip, vflip, 90+hflip.
        let matrices: &[Option<[i32; 9]>] = &[
            None,
            Some(matrix_from_2x2(1, 0, 0, 1)),    // 0 deg
            Some(matrix_from_2x2(0, -1, 1, 0)),   // 90 deg CCW (ffmpeg -display_rotation 90)
            Some(matrix_from_2x2(-1, 0, 0, -1)),  // 180 deg
            Some(matrix_from_2x2(0, 1, -1, 0)),   // 270 deg CCW (90 CW)
            Some(matrix_from_2x2(-1, 0, 0, 1)),   // hflip
            Some(matrix_from_2x2(1, 0, 0, -1)),   // vflip
            Some(matrix_from_2x2(0, -1, -1, 0)),  // 90 CCW + flip
        ];

        let sars = [(1, 1), (4, 3), (3, 4), (16, 9)];
        let vp = ViewportPixels::from_points([13.0, 27.0], [547.0, 389.0], 1.5);

        for &dm in matrices {
            for &sar in &sars {
                let tf = ViewportTransform::new(161, 121, sar, dm, vp, 2.35, [19.5, -11.25]);
                let gpu = tf.to_gpu_affine();

                for &(cx, cy) in &[(0.5, 0.5), (80.5, 60.5), (160.5, 120.5), (37.25, 99.75)] {
                    let vp_pt = tf.coded_px_to_viewport_px([cx, cy]);
                    let back = tf.viewport_px_to_coded_px(vp_pt);
                    assert!(
                        (back[0] - cx).abs() < 1e-9 && (back[1] - cy).abs() < 1e-9,
                        "roundtrip failed for sar={sar:?}, dm={dm:?}: ({cx},{cy}) -> {vp_pt:?} -> {back:?}"
                    );

                    // Verify GpuViewportAffine matches ViewportTransform at the exact same pixel center.
                    let frag_pos = [
                        (vp_pt[0] + f64::from(vp.left_px)) as f32,
                        (vp_pt[1] + f64::from(vp.top_px)) as f32,
                    ];
                    let gpu_uv = gpu.eval_frag_pos(frag_pos);
                    let cpu_uv = tf.viewport_px_to_coded_uv(vp_pt);
                    assert!(
                        (f64::from(gpu_uv[0]) - cpu_uv[0]).abs() < 1e-5
                            && (f64::from(gpu_uv[1]) - cpu_uv[1]).abs() < 1e-5,
                        "GPU affine mismatch: gpu={gpu_uv:?}, cpu={cpu_uv:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn sar_applied_on_coded_axes_before_display_matrix_rotation() {
        // 160x120 with SAR 2:1 -> SAR-corrected coded size is 320x120 (landscape 8:3).
        // Rotating 90 deg CCW must produce display extent 120x320 (portrait 3:8).
        let rot90_ccw = matrix_from_2x2(0, -1, 1, 0);
        let vp = ViewportPixels::from_physical(0, 0, 800, 600, 1.0);
        let tf = ViewportTransform::new(160, 120, (2, 1), Some(rot90_ccw), vp, 1.0, [0.0, 0.0]);

        assert!((tf.display_width - 120.0).abs() < 1e-9);
        assert!((tf.display_height - 320.0).abs() < 1e-9);

        // Top-right coded corner (160, 0) must rotate to top-left display corner (-60, -160).
        let tr = tf.coded_px_to_viewport_px([160.0, 0.0]);
        assert!((tr[0] - (400.0 - 60.0)).abs() < 1e-9);
        assert!((tr[1] - (300.0 - 160.0)).abs() < 1e-9);

        // Top-left coded corner (0, 0) must rotate to bottom-left display corner (-60, +160).
        let tl = tf.coded_px_to_viewport_px([0.0, 0.0]);
        assert!((tl[0] - (400.0 - 60.0)).abs() < 1e-9);
        assert!((tl[1] - (300.0 + 160.0)).abs() < 1e-9);
    }

    #[test]
    fn zoom_about_cursor_keeps_image_point_fixed_at_hidpi_1_5() {
        let rot90_ccw = matrix_from_2x2(0, -1, 1, 0);
        let vp = ViewportPixels::from_points([40.0, 30.0], [640.0, 430.0], 1.5);
        let mut tf = ViewportTransform::new(160, 120, (4, 3), Some(rot90_ccw), vp, 1.25, [15.0, -22.0]);

        let cursor_vp = tf.screen_pt_to_viewport_px_continuous(217.5, 193.25);
        let before_coded = tf.viewport_px_to_coded_px(cursor_vp);

        tf.zoom_about_viewport_px(cursor_vp, 4.75);
        let after_coded = tf.viewport_px_to_coded_px(cursor_vp);

        assert!(
            (before_coded[0] - after_coded[0]).abs() < 1e-9
                && (before_coded[1] - after_coded[1]).abs() < 1e-9,
            "zoom_about_cursor shifted image point: before={before_coded:?}, after={after_coded:?}"
        );
    }

    #[test]
    fn screen_pt_center_matches_wgsl_builtin_position_at_hidpi_1_5() {
        let vp = ViewportPixels::from_points([11.0, 17.0], [311.0, 217.0], 1.5);
        let tf = ViewportTransform::new(160, 120, (1, 1), None, vp, 2.0, [0.0, 0.0]);

        // At ppp = 1.5, logical point (50.3, 80.7) -> physical pixel floor(75.45, 121.05) = (75, 121),
        // whose WGSL @builtin(position).xy is (75.5, 121.5).
        let fb = tf.screen_pt_to_framebuffer_pixel(50.3, 80.7);
        assert_eq!(fb, [75, 121]);
        let center_from_pt = tf.screen_pt_to_viewport_px_center(50.3, 80.7);
        let center_from_fb = tf.framebuffer_pixel_center_to_viewport_px(75, 121);
        assert_eq!(center_from_pt, center_from_fb);
    }

    #[test]
    fn clamp_clip_rect_guards_zero_collapsed_and_oob_rects() {
        // 0x0 minimized window
        assert_eq!(clamp_clip_rect(0, 0, 100, 100, [0, 0]), None);
        assert_eq!(clamp_clip_rect(0, 0, 100, 100, [800, 0]), None);
        // Collapsed / negative clip rect
        assert_eq!(clamp_clip_rect(10, 10, 0, 50, [800, 600]), None);
        assert_eq!(clamp_clip_rect(10, 10, -5, 50, [800, 600]), None);
        // Completely off-screen
        assert_eq!(clamp_clip_rect(900, 10, 100, 100, [800, 600]), None);
        assert_eq!(clamp_clip_rect(-200, 10, 100, 100, [800, 600]), None);
        // Partially off-screen (left/top negative and right/bottom overflow)
        assert_eq!(
            clamp_clip_rect(-20, -10, 100, 50, [800, 600]),
            Some(ClampedRect {
                x: 0,
                y: 0,
                width: 80,
                height: 40,
            })
        );
        assert_eq!(
            clamp_clip_rect(750, 580, 100, 100, [800, 600]),
            Some(ClampedRect {
                x: 750,
                y: 580,
                width: 50,
                height: 20,
            })
        );
    }
}
