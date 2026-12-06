//! Color space matrix, range expansion, chroma siting, and manual override resolution
//! shared between Pass 1 GPU uniforms and the CPU Cursor Pixel Probe.

use std::ffi::CStr;

use rsmpeg::ffi;

use crate::decoder::types::{ColorSource, DecodedFrame, FrameColorInfo, FramePlanes, PlanarYuvFormat};

/// Supported YCbCr -> R'G'B' conversion matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorMatrix {
    Bt601,
    Bt709,
    Bt2020Ncl,
}

impl ColorMatrix {
    pub const ALL: [Self; 3] = [Self::Bt601, Self::Bt709, Self::Bt2020Ncl];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Bt601 => "BT.601",
            Self::Bt709 => "BT.709",
            Self::Bt2020Ncl => "BT.2020-NCL",
        }
    }

    /// Luma weights `(K_R, K_G, K_B)` defined by ITU-R BT.601 / BT.709 / BT.2020-NCL.
    pub const fn luma_weights(self) -> [f64; 3] {
        match self {
            Self::Bt601 => [0.299, 0.587, 0.114],
            Self::Bt709 => [0.2126, 0.7152, 0.0722],
            Self::Bt2020Ncl => [0.2627, 0.6780, 0.0593],
        }
    }

    /// Exact YCbCr -> R'G'B' conversion coefficients `(cr_to_r, cb_to_g, cr_to_g, cb_to_b)`
    /// computed from `(K_R, K_G, K_B)` in `f64` and rounded to `f32` for GPU uniforms.
    pub fn ycbcr_to_rgb_coeffs(self) -> [f32; 4] {
        let [kr, kg, kb] = self.luma_weights();
        let cr_to_r = 2.0 * (1.0 - kr);
        let cb_to_g = -2.0 * kb * (1.0 - kb) / kg;
        let cr_to_g = -2.0 * kr * (1.0 - kr) / kg;
        let cb_to_b = 2.0 * (1.0 - kb);
        [cr_to_r as f32, cb_to_g as f32, cr_to_g as f32, cb_to_b as f32]
    }
}

/// Signal range (MPEG/TV Limited vs. JPEG/PC Full).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorRange {
    Limited,
    Full,
}

impl ColorRange {
    pub const ALL: [Self; 2] = [Self::Limited, Self::Full];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Limited => "Limited",
            Self::Full => "Full",
        }
    }

    /// Precomputed `(y_offset, y_scale, c_offset, c_scale)` in exact raw integer units
    /// to eliminate 8-bit vs. 10-bit chroma neutral bias.
    pub const fn raw_range_params(self, bit_depth: u8) -> [f32; 4] {
        match (bit_depth, self) {
            (10, Self::Limited) => [64.0, 876.0, 512.0, 896.0],
            (10, Self::Full) => [0.0, 1023.0, 512.0, 1023.0],
            (_, Self::Limited) => [16.0, 219.0, 128.0, 224.0],
            (_, Self::Full) => [0.0, 255.0, 128.0, 255.0],
        }
    }
}

/// User-controlled manual color overrides (`None` = use tagged/inferred metadata).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ColorOverride {
    pub matrix: Option<ColorMatrix>,
    pub range: Option<ColorRange>,
}

/// Provenance label for a resolved color attribute shown in the HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorProvenance {
    Tagged,
    Inferred,
    Override,
}

impl ColorProvenance {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Tagged => "tagged",
            Self::Inferred => "inferred",
            Self::Override => "override",
        }
    }
}

/// Fully resolved per-frame color conversion parameters and HUD warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedColorParams {
    pub matrix: ColorMatrix,
    pub matrix_provenance: ColorProvenance,
    pub range: ColorRange,
    pub range_provenance: ColorProvenance,
    pub chroma_location: ffi::AVChromaLocation,
    pub is_hdr_transfer: bool,
    pub transfer_name: String,
    /// Non-empty when the stream's tagged matrix is unsupported (e.g., YCgCo, GBR, ICtCp)
    /// and no manual override is active.
    pub unsupported_matrix_warning: Option<String>,
}

fn av_color_space_name(cs: ffi::AVColorSpace) -> String {
    unsafe {
        let ptr = ffi::av_color_space_name(cs);
        if ptr.is_null() {
            format!("unknown({cs})")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

fn av_color_transfer_name(trc: ffi::AVColorTransferCharacteristic) -> String {
    unsafe {
        let ptr = ffi::av_color_transfer_name(trc);
        if ptr.is_null() {
            format!("unknown({trc})")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

/// Resolves effective matrix, range, provenance, and unsupported-matrix warnings from
/// decoded frame metadata and optional user manual overrides.
pub fn resolve_color_params(
    color_info: &FrameColorInfo,
    override_cfg: ColorOverride,
) -> ResolvedColorParams {
    let (auto_matrix, auto_matrix_prov, unsupported_warning) = match color_info.color_space {
        ffi::AVCOL_SPC_SMPTE170M | ffi::AVCOL_SPC_BT470BG => {
            let prov = match color_info.color_space_source {
                ColorSource::Tagged => ColorProvenance::Tagged,
                ColorSource::Inferred => ColorProvenance::Inferred,
            };
            (ColorMatrix::Bt601, prov, None)
        }
        ffi::AVCOL_SPC_BT709 => {
            let prov = match color_info.color_space_source {
                ColorSource::Tagged => ColorProvenance::Tagged,
                ColorSource::Inferred => ColorProvenance::Inferred,
            };
            (ColorMatrix::Bt709, prov, None)
        }
        ffi::AVCOL_SPC_BT2020_NCL => {
            let prov = match color_info.color_space_source {
                ColorSource::Tagged => ColorProvenance::Tagged,
                ColorSource::Inferred => ColorProvenance::Inferred,
            };
            (ColorMatrix::Bt2020Ncl, prov, None)
        }
        other => {
            let name = av_color_space_name(other);
            (
                ColorMatrix::Bt709,
                ColorProvenance::Inferred,
                Some(format!(
                    "unsupported matrix ({name}), assumed BT.709 (inferred)"
                )),
            )
        }
    };

    let (matrix, matrix_provenance, unsupported_matrix_warning) = match override_cfg.matrix {
        Some(m) => (m, ColorProvenance::Override, None),
        None => (auto_matrix, auto_matrix_prov, unsupported_warning),
    };

    let auto_range = if color_info.color_range == ffi::AVCOL_RANGE_JPEG {
        ColorRange::Full
    } else {
        ColorRange::Limited
    };
    let auto_range_prov = match color_info.color_range_source {
        ColorSource::Tagged => ColorProvenance::Tagged,
        ColorSource::Inferred => ColorProvenance::Inferred,
    };

    let (range, range_provenance) = match override_cfg.range {
        Some(r) => (r, ColorProvenance::Override),
        None => (auto_range, auto_range_prov),
    };

    ResolvedColorParams {
        matrix,
        matrix_provenance,
        range,
        range_provenance,
        chroma_location: color_info.chroma_location,
        is_hdr_transfer: color_info.is_hdr_transfer(),
        transfer_name: av_color_transfer_name(color_info.color_transfer),
        unsupported_matrix_warning,
    }
}

/// Resolves effective color parameters for a concrete [`DecodedFrame`].
///
/// Forces auto/default overrides on CPU `swscale` RGBA8 fallback frames (already converted
/// to RGB) and suppresses the `unsupported matrix (gbr)` warning on RGB fallback frames
/// (such as `still_rgb24.png`, where `AVCOL_SPC_RGB` is expected).
pub fn resolve_color_params_for_frame(
    frame: &DecodedFrame,
    override_cfg: ColorOverride,
) -> ResolvedColorParams {
    let is_rgba_fallback = matches!(frame.planes, FramePlanes::Rgba8Fallback { .. });
    let effective_override = if is_rgba_fallback {
        ColorOverride::default()
    } else {
        override_cfg
    };
    let mut resolved = resolve_color_params(&frame.color_info, effective_override);
    if is_rgba_fallback && frame.color_info.color_space == ffi::AVCOL_SPC_RGB {
        resolved.unsupported_matrix_warning = None;
    }
    resolved
}

fn av_color_primaries_name(pri: ffi::AVColorPrimaries) -> String {
    unsafe {
        let ptr = ffi::av_color_primaries_name(pri);
        if ptr.is_null() {
            format!("unknown({pri})")
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

/// Returns a human-readable warning when Stream A and Stream B carry differing transfer
/// characteristics (e.g. PQ/HLG vs SDR) or color primaries (e.g. BT.2020 vs BT.709),
/// so Diff / Luma Diff modes never silently compare incompatible color spaces.
pub fn diff_color_space_mismatch_warning(
    a: &FrameColorInfo,
    b: &FrameColorInfo,
) -> Option<String> {
    let mut parts = Vec::new();

    let trc_a = a.color_transfer;
    let trc_b = b.color_transfer;
    let trc_differs = trc_a != trc_b
        && (a.is_hdr_transfer()
            || b.is_hdr_transfer()
            || (trc_a != ffi::AVCOL_TRC_UNSPECIFIED && trc_b != ffi::AVCOL_TRC_UNSPECIFIED));
    if trc_differs {
        parts.push(format!(
            "transfer A={} vs B={}",
            av_color_transfer_name(trc_a),
            av_color_transfer_name(trc_b)
        ));
    }

    let pri_a = a.color_primaries;
    let pri_b = b.color_primaries;
    let pri_differs = pri_a != pri_b
        && ((pri_a != ffi::AVCOL_PRI_UNSPECIFIED && pri_b != ffi::AVCOL_PRI_UNSPECIFIED)
            || pri_a == ffi::AVCOL_PRI_BT2020
            || pri_b == ffi::AVCOL_PRI_BT2020);
    if pri_differs {
        parts.push(format!(
            "primaries A={} vs B={}",
            av_color_primaries_name(pri_a),
            av_color_primaries_name(pri_b)
        ));
    }

    if parts.is_empty() {
        None
    } else {
        Some(format!(
            "Color space mismatch ({}) — pixel diffs compare unaligned transfer/gamut values",
            parts.join("; ")
        ))
    }
}

/// Computes `(chroma_scale_x, chroma_scale_y, chroma_offset_x, chroma_offset_y)` mapping
/// integer luma coordinates `(x, y)` to chroma texel-center index space:
/// `c = vec2(x, y) * scale + offset`.
pub fn chroma_siting_params(
    format: PlanarYuvFormat,
    chroma_location: ffi::AVChromaLocation,
    range: ColorRange,
) -> [f32; 4] {
    let (sub_x, sub_y) = match format {
        PlanarYuvFormat::Yuv420p8 | PlanarYuvFormat::Yuv420p10le => (2.0_f32, 2.0_f32),
        PlanarYuvFormat::Yuv422p8 | PlanarYuvFormat::Yuv422p10le => (2.0_f32, 1.0_f32),
        PlanarYuvFormat::Yuv444p8 | PlanarYuvFormat::Yuv444p10le => (1.0_f32, 1.0_f32),
    };

    if sub_x == 1.0 && sub_y == 1.0 {
        return [1.0, 1.0, 0.0, 0.0];
    }

    let effective_loc = if chroma_location == ffi::AVCHROMA_LOC_UNSPECIFIED {
        if range == ColorRange::Full {
            ffi::AVCHROMA_LOC_CENTER
        } else {
            ffi::AVCHROMA_LOC_LEFT
        }
    } else {
        chroma_location
    };

    let (off_x, off_y_420) = match effective_loc {
        ffi::AVCHROMA_LOC_LEFT => (0.0_f32, -0.25_f32),
        ffi::AVCHROMA_LOC_CENTER => (-0.25_f32, -0.25_f32),
        ffi::AVCHROMA_LOC_TOPLEFT => (0.0_f32, 0.0_f32),
        ffi::AVCHROMA_LOC_TOP => (-0.25_f32, 0.0_f32),
        ffi::AVCHROMA_LOC_BOTTOMLEFT => (0.0_f32, -0.5_f32),
        ffi::AVCHROMA_LOC_BOTTOM => (-0.25_f32, -0.5_f32),
        _ => (0.0_f32, -0.25_f32),
    };

    let off_y = if sub_y > 1.0 { off_y_420 } else { 0.0 };
    [1.0 / sub_x, 1.0 / sub_y, off_x, off_y]
}

/// Human-readable name for `AVChromaLocation`.
pub fn chroma_location_name(loc: ffi::AVChromaLocation) -> &'static str {
    match loc {
        ffi::AVCHROMA_LOC_LEFT => "left",
        ffi::AVCHROMA_LOC_CENTER => "center",
        ffi::AVCHROMA_LOC_TOPLEFT => "topleft",
        ffi::AVCHROMA_LOC_TOP => "top",
        ffi::AVCHROMA_LOC_BOTTOMLEFT => "bottomleft",
        ffi::AVCHROMA_LOC_BOTTOM => "bottom",
        _ => "unspecified",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_color_info(cs: ffi::AVColorSpace) -> FrameColorInfo {
        FrameColorInfo {
            color_space: cs,
            color_space_source: ColorSource::Tagged,
            color_range: ffi::AVCOL_RANGE_MPEG,
            color_range_source: ColorSource::Tagged,
            color_primaries: ffi::AVCOL_PRI_BT709,
            color_transfer: ffi::AVCOL_TRC_BT709,
            chroma_location: ffi::AVCHROMA_LOC_LEFT,
        }
    }

    #[test]
    fn maps_smpte170m_and_bt470bg_to_bt601() {
        for cs in [ffi::AVCOL_SPC_SMPTE170M, ffi::AVCOL_SPC_BT470BG] {
            let resolved = resolve_color_params(&sample_color_info(cs), ColorOverride::default());
            assert_eq!(resolved.matrix, ColorMatrix::Bt601);
            assert_eq!(resolved.matrix_provenance, ColorProvenance::Tagged);
            assert!(resolved.unsupported_matrix_warning.is_none());
        }
    }

    #[test]
    fn warns_explicitly_on_unsupported_matrices_and_clears_on_override() {
        for cs in [
            ffi::AVCOL_SPC_YCGCO,
            ffi::AVCOL_SPC_RGB,
            ffi::AVCOL_SPC_ICTCP,
        ] {
            let resolved = resolve_color_params(&sample_color_info(cs), ColorOverride::default());
            assert_eq!(resolved.matrix, ColorMatrix::Bt709);
            assert_eq!(resolved.matrix_provenance, ColorProvenance::Inferred);
            let warn = resolved
                .unsupported_matrix_warning
                .expect("unsupported matrix must emit HUD warning");
            assert!(
                warn.contains("unsupported matrix") && warn.contains("assumed BT.709 (inferred)"),
                "unexpected warning text: {warn}"
            );

            // Manual override clears the warning.
            let overridden = resolve_color_params(
                &sample_color_info(cs),
                ColorOverride {
                    matrix: Some(ColorMatrix::Bt2020Ncl),
                    range: None,
                },
            );
            assert_eq!(overridden.matrix, ColorMatrix::Bt2020Ncl);
            assert_eq!(overridden.matrix_provenance, ColorProvenance::Override);
            assert!(overridden.unsupported_matrix_warning.is_none());
        }
    }

    #[test]
    fn suppresses_gbr_warning_only_on_rgb_fallback_frames() {
        use crate::decoder::types::{DecodedFrame, FramePlanes, PictureType};

        let mut base = DecodedFrame {
            frame_index: 0,
            raw_pts: 0,
            pts_ns: 0,
            duration_ns: None,
            width: 2,
            height: 2,
            sample_aspect_ratio: (1, 1),
            planes: FramePlanes::Rgba8Fallback {
                rgba: vec![0; 16],
                source_pix_fmt: "rgb24".to_string(),
                swscale_used: true,
            },
            pict_type: PictureType::I,
            packet_size: None,
            color_info: sample_color_info(ffi::AVCOL_SPC_RGB),
            display_matrix: None,
            generation_id: 1,
        };

        // RGB fallback with AVCOL_SPC_RGB (gbr) suppresses the warning
        let rgb_res = resolve_color_params_for_frame(&base, ColorOverride::default());
        assert!(rgb_res.unsupported_matrix_warning.is_none());

        // Planar YUV frame tagged AVCOL_SPC_RGB must still emit the warning
        base.planes = FramePlanes::PlanarYuv {
            format: PlanarYuvFormat::Yuv444p8,
            y: vec![128; 4],
            u: vec![128; 4],
            v: vec![128; 4],
        };
        let yuv_res = resolve_color_params_for_frame(&base, ColorOverride::default());
        assert!(yuv_res.unsupported_matrix_warning.is_some());
    }

    #[test]
    fn detects_transfer_and_primaries_mismatch_for_diff_modes() {
        let sdr_709 = sample_color_info(ffi::AVCOL_SPC_BT709);
        assert!(diff_color_space_mismatch_warning(&sdr_709, &sdr_709).is_none());

        // SDR tagged vs SDR untagged should not spam a false warning
        let mut sdr_untagged = sdr_709;
        sdr_untagged.color_transfer = ffi::AVCOL_TRC_UNSPECIFIED;
        sdr_untagged.color_primaries = ffi::AVCOL_PRI_UNSPECIFIED;
        assert!(diff_color_space_mismatch_warning(&sdr_709, &sdr_untagged).is_none());

        // PQ HDR vs SDR must warn
        let mut hdr_pq = sdr_709;
        hdr_pq.color_transfer = ffi::AVCOL_TRC_SMPTE2084;
        hdr_pq.color_primaries = ffi::AVCOL_PRI_BT2020;
        let warn = diff_color_space_mismatch_warning(&hdr_pq, &sdr_untagged)
            .expect("PQ/BT.2020 vs SDR must emit warning");
        assert!(warn.contains("smpte2084") && warn.contains("bt2020"), "{warn}");
    }
}
