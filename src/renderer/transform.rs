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

/// Coded dimensions, SAR, and display matrix describing one stream's display geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameGeometry {
    pub coded_width: u32,
    pub coded_height: u32,
    pub sample_aspect_ratio: (u32, u32),
    pub display_matrix: Option<[i32; 9]>,
}

impl FrameGeometry {
    pub fn from_frame(frame: &crate::decoder::types::DecodedFrame) -> Self {
        Self {
            coded_width: frame.width,
            coded_height: frame.height,
            sample_aspect_ratio: frame.sample_aspect_ratio,
            display_matrix: frame.display_matrix,
        }
    }

    /// Computes `(sar_x, sar_y, orientation, display_width, display_height)` using the exact
    /// same SAR-before-display-matrix rule as [`ViewportTransform::new`].
    pub fn resolve(self) -> (f64, f64, DisplayOrientation, f64, f64) {
        let sar = if self.sample_aspect_ratio.0 > 0 && self.sample_aspect_ratio.1 > 0 {
            f64::from(self.sample_aspect_ratio.0) / f64::from(self.sample_aspect_ratio.1)
        } else {
            1.0
        };
        let (sar_x, sar_y) = if sar >= 1.0 {
            (sar, 1.0)
        } else {
            (1.0, 1.0 / sar)
        };
        let orientation = DisplayOrientation::from_display_matrix(self.display_matrix);
        let w_sar = f64::from(self.coded_width.max(1)) * sar_x;
        let h_sar = f64::from(self.coded_height.max(1)) * sar_y;
        let (display_width, display_height) = orientation.display_extent(w_sar, h_sar);
        (sar_x, sar_y, orientation, display_width, display_height)
    }
}

/// Layout geometry for dual-stream composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualLayout {
    /// Streams A and B share one centered reference canvas (Single, SplitWipe, Diff, LumaDiff, OnionSkin, Flicker).
    Overlay,
    /// Single-quad Side-by-Side: Stream A centered in left half, Stream B centered in right half.
    SideBySide,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct StreamPlacement {
    geom: FrameGeometry,
    sar_x: f64,
    sar_y: f64,
    orientation: DisplayOrientation,
    display_width: f64,
    display_height: f64,
    /// Uniform aspect-preserving contain scale from this stream's display extent into the shared reference canvas.
    scale: f64,
    /// Stream center offset relative to the reference canvas center, snapped to whole reference pixels.
    offset_ref: [f64; 2],
}

impl StreamPlacement {
    fn new(geom: FrameGeometry, ref_width: f64, ref_height: f64) -> Self {
        let (sar_x, sar_y, orientation, display_width, display_height) = geom.resolve();
        let scale = if display_width > 0.0 && display_height > 0.0 {
            (ref_width / display_width)
                .min(ref_height / display_height)
                .max(1e-6)
        } else {
            1.0
        };
        let scaled_w = display_width * scale;
        let scaled_h = display_height * scale;
        // Snap top-left placement inside [0, ref_w] x [0, ref_h] to whole reference pixels
        // so odd-vs-even mismatches (e.g. 161x121 vs 162x120) never incur a 0.5 px centering blur.
        let left_ref = ((ref_width - scaled_w) * 0.5).floor();
        let top_ref = ((ref_height - scaled_h) * 0.5).floor();
        let offset_ref = [
            (left_ref + 0.5 * scaled_w) - 0.5 * ref_width,
            (top_ref + 0.5 * scaled_h) - 0.5 * ref_height,
        ];
        Self {
            geom,
            sar_x,
            sar_y,
            orientation,
            display_width,
            display_height,
            scale,
            offset_ref,
        }
    }

    /// Maps centered reference-canvas coordinates `(ref_x, ref_y)` to coded UV `[0, 1]^2`.
    #[inline]
    fn ref_display_to_coded_uv(&self, ref_xy: [f64; 2]) -> [f64; 2] {
        let x_d = (ref_xy[0] - self.offset_ref[0]) / self.scale;
        let y_d = (ref_xy[1] - self.offset_ref[1]) / self.scale;
        let [p, q] = self.orientation.inverse(x_d, y_d);
        let w_c = f64::from(self.geom.coded_width.max(1));
        let h_c = f64::from(self.geom.coded_height.max(1));
        [
            (p / self.sar_x + 0.5 * w_c) / w_c,
            (q / self.sar_y + 0.5 * h_c) / h_c,
        ]
    }

    /// Maps centered reference-canvas coordinates `(ref_x, ref_y)` to an integer coded pixel
    /// index `(x, y)` iff UV lies strictly within `[0, 1) x [0, 1)`.
    fn ref_display_to_coded_pixel_index(&self, ref_xy: [f64; 2]) -> Option<(u32, u32)> {
        if self.geom.coded_width == 0 || self.geom.coded_height == 0 {
            return None;
        }
        let [u, v] = self.ref_display_to_coded_uv(ref_xy);
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return None;
        }
        let x = (u * f64::from(self.geom.coded_width))
            .floor()
            .clamp(0.0, f64::from(self.geom.coded_width - 1)) as u32;
        let y = (v * f64::from(self.geom.coded_height))
            .floor()
            .clamp(0.0, f64::from(self.geom.coded_height - 1)) as u32;
        Some((x, y))
    }

    /// Produces the exact 2D GPU affine from full-viewport pixel center `pos.xy` to this stream's
    /// coded UV, given the reference canvas center `(ref_cx, ref_cy)` in viewport-local physical px.
    fn to_gpu_affine(
        self,
        viewport: ViewportPixels,
        ref_cx: f64,
        ref_cy: f64,
        zoom: f64,
    ) -> GpuViewportAffine {
        let w_c = f64::from(self.geom.coded_width.max(1));
        let h_c = f64::from(self.geom.coded_height.max(1));
        let stream_cx = ref_cx + self.offset_ref[0] * zoom;
        let stream_cy = ref_cy + self.offset_ref[1] * zoom;
        let inv_z = 1.0 / (zoom * self.scale);

        let du_dfx = (self.orientation.inv_a * inv_z) / (self.sar_x * w_c);
        let du_dfy = (self.orientation.inv_c * inv_z) / (self.sar_x * w_c);
        let dv_dfx = (self.orientation.inv_b * inv_z) / (self.sar_y * h_c);
        let dv_dfy = (self.orientation.inv_d * inv_z) / (self.sar_y * h_c);

        let u0 = 0.5 - du_dfx * stream_cx - du_dfy * stream_cy;
        let v0 = 0.5 - dv_dfx * stream_cx - dv_dfy * stream_cy;

        GpuViewportAffine {
            viewport_origin_px: [viewport.left_px as f32, viewport.top_px as f32],
            uv_origin: [u0 as f32, v0 as f32],
            uv_row0: [du_dfx as f32, du_dfy as f32],
            uv_row1: [dv_dfx as f32, dv_dfy as f32],
        }
    }
}

/// Paired optional coded pixel coordinates `(stream_a, stream_b)` returned by [`DualViewportTransform`].
pub type CodedPixelPair = (Option<(u32, u32)>, Option<(u32, u32)>);

/// Paired optional oriented display extents `(stream_a, stream_b)` in square display pixels.
pub type DisplayExtentPair = (Option<(f64, f64)>, Option<(f64, f64)>);

/// Shared single-source-of-truth dual-stream coordinate transform used identically by Pass 2
/// comparison shaders (`compose.wgsl`) and the CPU Dual Cursor Pixel Probe (`probe.rs`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DualViewportTransform {
    stream_a: Option<StreamPlacement>,
    stream_b: Option<StreamPlacement>,
    /// Shared reference oriented display extent `(max(W_a, W_b), max(H_a, H_b))`.
    pub ref_width: f64,
    pub ref_height: f64,
    pub viewport: ViewportPixels,
    pub layout: DualLayout,
    /// Physical viewport pixels per reference display pixel (`1.0` == physical `1:1` on reference canvas).
    pub zoom: f64,
    /// Pan offset of the reference canvas center relative to viewport (or half-viewport) center in physical px.
    pub pan_px: [f64; 2],
}

impl DualViewportTransform {
    /// Builds a [`DualViewportTransform`] for one or two streams on a shared reference canvas.
    pub fn new(
        geom_a: Option<FrameGeometry>,
        geom_b: Option<FrameGeometry>,
        viewport: ViewportPixels,
        layout: DualLayout,
        zoom: f64,
        pan_px: [f64; 2],
    ) -> Self {
        let ext_a = geom_a.map(|g| {
            let (_, _, _, w, h) = g.resolve();
            (w, h)
        });
        let ext_b = geom_b.map(|g| {
            let (_, _, _, w, h) = g.resolve();
            (w, h)
        });

        let (ref_width, ref_height) = match (ext_a, ext_b) {
            (Some((wa, ha)), Some((wb, hb))) => (wa.max(wb), ha.max(hb)),
            (Some((w, h)), None) | (None, Some((w, h))) => (w, h),
            (None, None) => (1.0, 1.0),
        };

        let safe_zoom = if zoom.is_finite() && zoom > 1e-6 {
            zoom
        } else {
            1.0
        };

        let stream_a = geom_a.map(|g| StreamPlacement::new(g, ref_width, ref_height));
        let stream_b = geom_b.map(|g| StreamPlacement::new(g, ref_width, ref_height));

        Self {
            stream_a,
            stream_b,
            ref_width,
            ref_height,
            viewport,
            layout,
            zoom: safe_zoom,
            pan_px,
        }
    }

    /// Returns `true` when both streams are present and differ in coded dimensions or oriented display extent.
    pub fn has_resolution_mismatch(&self) -> bool {
        let (Some(a), Some(b)) = (self.stream_a, self.stream_b) else {
            return false;
        };
        a.geom.coded_width != b.geom.coded_width
            || a.geom.coded_height != b.geom.coded_height
            || (a.display_width - b.display_width).abs() > 0.5
            || (a.display_height - b.display_height).abs() > 0.5
    }

    /// Oriented display extents `(W_a, H_a)` and `(W_b, H_b)` for banners/HUD readouts.
    pub fn display_extents(&self) -> DisplayExtentPair {
        (
            self.stream_a.map(|s| (s.display_width, s.display_height)),
            self.stream_b.map(|s| (s.display_width, s.display_height)),
        )
    }

    /// Uniform contain scales `(scale_a, scale_b)` applied onto the shared reference canvas.
    pub fn stream_scales(&self) -> (Option<f64>, Option<f64>) {
        (self.stream_a.map(|s| s.scale), self.stream_b.map(|s| s.scale))
    }

    /// Horizontal split position in viewport-local physical pixels for [`DualLayout::SideBySide`].
    #[inline]
    pub fn side_by_side_split_px(&self) -> f64 {
        f64::from(self.viewport.width_px / 2)
    }

    /// Computes the zoom factor that fits the reference canvas inside the full viewport
    /// (overlay modes) or inside one half-viewport (`SideBySide`).
    pub fn fit_zoom(&self) -> f64 {
        let avail_w = match self.layout {
            DualLayout::Overlay => f64::from(self.viewport.width_px),
            DualLayout::SideBySide => f64::from(self.viewport.width_px / 2),
        };
        let avail_h = f64::from(self.viewport.height_px);
        if avail_w <= 0.0 || avail_h <= 0.0 || self.ref_width <= 0.0 || self.ref_height <= 0.0 {
            return 1.0;
        }
        (avail_w / self.ref_width)
            .min(avail_h / self.ref_height)
            .max(1e-6)
    }

    /// Converts an egui logical point `(pt_x, pt_y)` to the physical framebuffer pixel `(ix, iy)`.
    #[inline]
    pub fn screen_pt_to_framebuffer_pixel(&self, pt_x: f32, pt_y: f32) -> [i32; 2] {
        let ppp = f64::from(self.viewport.pixels_per_point);
        [
            (f64::from(pt_x) * ppp).floor() as i32,
            (f64::from(pt_y) * ppp).floor() as i32,
        ]
    }

    /// Converts an egui logical point `(pt_x, pt_y)` to the exact physical pixel center (`floor + 0.5`)
    /// in viewport-local physical pixels, matching WGSL `@builtin(position).xy - viewport_origin_px`.
    #[inline]
    pub fn screen_pt_to_viewport_px_center(&self, pt_x: f32, pt_y: f32) -> [f64; 2] {
        let fb = self.screen_pt_to_framebuffer_pixel(pt_x, pt_y);
        [
            (f64::from(fb[0]) + 0.5) - f64::from(self.viewport.left_px),
            (f64::from(fb[1]) + 0.5) - f64::from(self.viewport.top_px),
        ]
    }

    /// Converts an egui logical point `(pt_x, pt_y)` continuously to viewport-local physical pixels.
    #[inline]
    pub fn screen_pt_to_viewport_px_continuous(&self, pt_x: f32, pt_y: f32) -> [f64; 2] {
        let ppp = f64::from(self.viewport.pixels_per_point);
        [
            f64::from(pt_x) * ppp - f64::from(self.viewport.left_px),
            f64::from(pt_y) * ppp - f64::from(self.viewport.top_px),
        ]
    }

    /// Active pane center `(base_cx, base_cy)` (without `pan_px`) for a given viewport-local X coordinate.
    #[inline]
    fn pane_base_center(&self, vp_x: f64) -> [f64; 2] {
        let cy = 0.5 * f64::from(self.viewport.height_px);
        match self.layout {
            DualLayout::Overlay => [0.5 * f64::from(self.viewport.width_px), cy],
            DualLayout::SideBySide => {
                let left_w = f64::from(self.viewport.width_px / 2);
                let right_w = f64::from(self.viewport.width_px) - left_w;
                if vp_x < left_w {
                    [0.5 * left_w, cy]
                } else {
                    [left_w + 0.5 * right_w, cy]
                }
            }
        }
    }

    /// Maps a viewport-local physical pixel coordinate `(fx, fy)` to centered reference-canvas
    /// coordinates `(ref_x, ref_y)`. In `SideBySide` mode, both left and right halves map cleanly
    /// into the same logical reference canvas so Dual Pixel Probe reads both streams under the cursor.
    #[inline]
    pub fn viewport_px_to_ref_display(&self, vp_px: [f64; 2]) -> [f64; 2] {
        let base = self.pane_base_center(vp_px[0]);
        [
            (vp_px[0] - base[0] - self.pan_px[0]) / self.zoom,
            (vp_px[1] - base[1] - self.pan_px[1]) / self.zoom,
        ]
    }

    /// Maps a viewport-local physical pixel center `(fx, fy)` to coded integer pixel indices
    /// `(coded_a, coded_b)` for both streams using the exact shared reference transform.
    pub fn viewport_px_to_coded_pixels(&self, vp_px: [f64; 2]) -> CodedPixelPair {
        let ref_xy = self.viewport_px_to_ref_display(vp_px);
        let a = self
            .stream_a
            .and_then(|s| s.ref_display_to_coded_pixel_index(ref_xy));
        let b = self
            .stream_b
            .and_then(|s| s.ref_display_to_coded_pixel_index(ref_xy));
        (a, b)
    }

    /// Maps an egui logical cursor point `(pt_x, pt_y)` (snapped to framebuffer pixel center `+0.5`)
    /// to coded integer pixel indices `(coded_a, coded_b)` for both streams.
    pub fn screen_pt_to_coded_pixels(&self, pt_x: f32, pt_y: f32) -> CodedPixelPair {
        let vp_px = self.screen_pt_to_viewport_px_center(pt_x, pt_y);
        self.viewport_px_to_coded_pixels(vp_px)
    }

    /// Updates `self.zoom` and `self.pan_px` so that the reference image point currently underneath
    /// `cursor_vp_px` stays fixed at `cursor_vp_px` (in both Overlay and SideBySide layouts).
    pub fn zoom_about_viewport_px(&mut self, cursor_vp_px: [f64; 2], new_zoom: f64) {
        if !new_zoom.is_finite() || new_zoom <= 1e-6 {
            return;
        }
        let base = self.pane_base_center(cursor_vp_px[0]);
        let ratio = new_zoom / self.zoom;
        self.pan_px[0] =
            (cursor_vp_px[0] - base[0]) - ((cursor_vp_px[0] - base[0]) - self.pan_px[0]) * ratio;
        self.pan_px[1] =
            (cursor_vp_px[1] - base[1]) - ((cursor_vp_px[1] - base[1]) - self.pan_px[1]) * ratio;
        self.zoom = new_zoom;
    }

    /// Produces exact Pass 2 GPU affines `(affine_a, affine_b)` relative to the full viewport origin.
    pub fn to_gpu_affines(&self) -> (GpuViewportAffine, GpuViewportAffine) {
        let cy = 0.5 * f64::from(self.viewport.height_px) + self.pan_px[1];
        let (cx_a, cx_b) = match self.layout {
            DualLayout::Overlay => {
                let cx = 0.5 * f64::from(self.viewport.width_px) + self.pan_px[0];
                (cx, cx)
            }
            DualLayout::SideBySide => {
                let left_w = f64::from(self.viewport.width_px / 2);
                let right_w = f64::from(self.viewport.width_px) - left_w;
                (
                    0.5 * left_w + self.pan_px[0],
                    left_w + 0.5 * right_w + self.pan_px[0],
                )
            }
        };

        let zero = GpuViewportAffine {
            viewport_origin_px: [self.viewport.left_px as f32, self.viewport.top_px as f32],
            uv_origin: [-1.0, -1.0],
            uv_row0: [0.0, 0.0],
            uv_row1: [0.0, 0.0],
        };

        let aff_a = self
            .stream_a
            .map(|s| s.to_gpu_affine(self.viewport, cx_a, cy, self.zoom))
            .unwrap_or(zero);
        let aff_b = self
            .stream_b
            .map(|s| s.to_gpu_affine(self.viewport, cx_b, cy, self.zoom))
            .unwrap_or(zero);
        (aff_a, aff_b)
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

    #[test]
    fn dual_transform_snaps_mismatched_161x121_vs_162x120_to_whole_pixels() {
        let ga = FrameGeometry {
            coded_width: 161,
            coded_height: 121,
            sample_aspect_ratio: (1, 1),
            display_matrix: None,
        };
        let gb = FrameGeometry {
            coded_width: 162,
            coded_height: 120,
            sample_aspect_ratio: (1, 1),
            display_matrix: None,
        };
        let vp = ViewportPixels::from_physical(0, 0, 162, 121, 1.0);
        let dual = DualViewportTransform::new(
            Some(ga),
            Some(gb),
            vp,
            DualLayout::Overlay,
            1.0,
            [0.0, 0.0],
        );

        assert!(dual.has_resolution_mismatch());
        assert_eq!((dual.ref_width, dual.ref_height), (162.0, 121.0));

        // Verify exact whole-pixel alignment (zero 0.5px centering blur!) across overlap [0..161) x [0..120)
        let (aff_a, aff_b) = dual.to_gpu_affines();
        for &(ix, iy) in &[(0_u32, 0_u32), (80, 60), (160, 119)] {
            let frag = [ix as f32 + 0.5, iy as f32 + 0.5];
            let uv_a = aff_a.eval_frag_pos(frag);
            let uv_b = aff_b.eval_frag_pos(frag);
            let ca_x = f64::from(uv_a[0]) * 161.0;
            let ca_y = f64::from(uv_a[1]) * 121.0;
            let cb_x = f64::from(uv_b[0]) * 162.0;
            let cb_y = f64::from(uv_b[1]) * 120.0;
            assert!(
                (ca_x - (f64::from(ix) + 0.5)).abs() < 1e-4
                    && (ca_y - (f64::from(iy) + 0.5)).abs() < 1e-4,
                "A misaligned at ({ix},{iy}): ({ca_x}, {ca_y})"
            );
            assert!(
                (cb_x - (f64::from(ix) + 0.5)).abs() < 1e-4
                    && (cb_y - (f64::from(iy) + 0.5)).abs() < 1e-4,
                "B misaligned at ({ix},{iy}): ({cb_x}, {cb_y})"
            );
            assert_eq!(
                dual.viewport_px_to_coded_pixels([f64::from(ix) + 0.5, f64::from(iy) + 0.5]),
                (Some((ix, iy)), Some((ix, iy)))
            );
        }

        // Non-overlapping rightmost column x=161: A out of bounds, B valid
        assert_eq!(
            dual.viewport_px_to_coded_pixels([161.5, 50.5]),
            (None, Some((161, 50)))
        );
        // Non-overlapping bottommost row y=120: A valid, B out of bounds
        assert_eq!(
            dual.viewport_px_to_coded_pixels([50.5, 120.5]),
            (Some((50, 120)), None)
        );
        // Bottom-right corner (161, 120): both out of bounds
        assert_eq!(
            dual.viewport_px_to_coded_pixels([161.5, 120.5]),
            (None, None)
        );
    }

    #[test]
    fn dual_transform_scales_160x120_to_320x240_and_aligns_side_by_side() {
        let ga = FrameGeometry {
            coded_width: 160,
            coded_height: 120,
            sample_aspect_ratio: (1, 1),
            display_matrix: None,
        };
        let gb = FrameGeometry {
            coded_width: 320,
            coded_height: 240,
            sample_aspect_ratio: (1, 1),
            display_matrix: None,
        };
        let vp = ViewportPixels::from_physical(10, 20, 640, 240, 1.0);
        let dual = DualViewportTransform::new(
            Some(ga),
            Some(gb),
            vp,
            DualLayout::SideBySide,
            1.0,
            [0.0, 0.0],
        );

        assert!(dual.has_resolution_mismatch());
        assert_eq!(dual.stream_scales(), (Some(2.0), Some(1.0)));
        assert!((dual.fit_zoom() - 1.0).abs() < 1e-9);

        // Hovering left half center (vp_x = 160.5, vp_y = 120.5) must probe center of BOTH A and B!
        let (pa_left, pb_left) = dual.viewport_px_to_coded_pixels([160.5, 120.5]);
        assert_eq!(pa_left, Some((80, 60)));
        assert_eq!(pb_left, Some((160, 120)));

        // Hovering right half center (vp_x = 480.5, vp_y = 120.5) must probe the exact same pair!
        let (pa_right, pb_right) = dual.viewport_px_to_coded_pixels([480.5, 120.5]);
        assert_eq!(pa_right, Some((80, 60)));
        assert_eq!(pb_right, Some((160, 120)));

        // Verify GPU affines match the left/right panes
        let (aff_a, aff_b) = dual.to_gpu_affines();
        let uv_a = aff_a.eval_frag_pos([10.0 + 160.5, 20.0 + 120.5]);
        let uv_b = aff_b.eval_frag_pos([10.0 + 480.5, 20.0 + 120.5]);
        assert!((uv_a[0] - (80.25 / 160.0)).abs() < 1e-4);
        assert!((uv_b[0] - (160.5 / 320.0)).abs() < 1e-4);
    }
}
