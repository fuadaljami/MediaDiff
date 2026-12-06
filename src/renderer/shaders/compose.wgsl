// Pass 2: Dual-stream viewport composition & comparison shader.
//
// Evaluates exact shared Rust affine transforms (`src/renderer/transform.rs`) directly from
// `@builtin(position).xy - viewport_origin_px` for both Stream A and Stream B, guaranteeing
// pixel-exact agreement with the CPU Dual Cursor Pixel Probe and zero distortion when clipped.
//
// All comparison math runs in perceptual gamma space on Pass 1's `Rgba16Float` output:
// - RGB Diff uses clamped `[0.0, 1.0]` displayed RGB (matching CPU probe `Δ`).
// - Plane-True Luma Diff uses unclamped range-expanded luma directly from Pass 1's `.a` channel.
// - Explicit `[0.0, 1.0)` UV bounds checks prevent non-overlapping strips from smearing border texels.
// - `oob_mask != 0u` renders a hatched "no corresponding frame" pattern in Diff / LumaDiff / OnionSkin.

struct ComposeUniforms {
    viewport_origin_px: vec2<f32>,
    viewport_size_px: vec2<f32>,

    uv_origin_a: vec2<f32>,
    uv_row0_a: vec2<f32>,
    uv_row1_a: vec2<f32>,
    tex_size_a: vec2<f32>,

    uv_origin_b: vec2<f32>,
    uv_row0_b: vec2<f32>,
    uv_row1_b: vec2<f32>,
    tex_size_b: vec2<f32>,

    // 0=SingleA, 1=SingleB, 2=SplitWipe, 3=SideBySide, 4=Diff, 5=LumaDiff, 6=OnionSkin
    mode: u32,
    // 0=Standard, 1=Binary, 2=Heatmap
    diff_vis_mode: u32,
    target_is_srgb: u32,
    use_nearest: u32,

    split_pos_px: f32,
    diff_boost: f32,
    diff_threshold: f32,
    onion_opacity: f32,

    // bit 0 = Stream A OutOfBounds, bit 1 = Stream B OutOfBounds
    oob_mask: u32,
    has_a: u32,
    has_b: u32,
    _pad: u32,

    // Background canvas color in signal-referred [0, 1] sRGB
    bg_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ComposeUniforms;
@group(0) @binding(1) var tex_a: texture_2d<f32>;
@group(0) @binding(2) var tex_b: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(vid & 2u) * 2.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn srgb_channel_to_linear(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn encode_output_rgb(signal_rgb: vec3<f32>) -> vec4<f32> {
    // Strictly clamp to [0.0, 1.0] BEFORE srgb_to_linear so negative Pass 1 excursions
    // can never trigger `pow(negative, 2.4)` NaNs.
    var rgb = clamp(signal_rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    if (u.target_is_srgb != 0u) {
        rgb = vec3<f32>(
            srgb_channel_to_linear(rgb.r),
            srgb_channel_to_linear(rgb.g),
            srgb_channel_to_linear(rgb.b),
        );
    }
    return vec4<f32>(rgb, 1.0);
}

fn uv_in_bounds(uv: vec2<f32>) -> bool {
    return uv.x >= 0.0 && uv.x < 1.0 && uv.y >= 0.0 && uv.y < 1.0;
}

fn sample_converted(tex: texture_2d<f32>, tex_size: vec2<f32>, uv: vec2<f32>) -> vec4<f32> {
    if (u.use_nearest != 0u) {
        let tex_max = vec2<i32>(max(i32(tex_size.x) - 1, 0), max(i32(tex_size.y) - 1, 0));
        let texel = clamp(vec2<i32>(floor(uv * tex_size)), vec2<i32>(0, 0), tex_max);
        return textureLoad(tex, texel, 0);
    }
    return textureSampleLevel(tex, linear_sampler, uv, 0.0);
}

fn oob_hatch_color(vp_px: vec2<f32>) -> vec3<f32> {
    let diag = i32(floor(vp_px.x + vp_px.y));
    let m = ((diag % 16) + 16) % 16;
    if (m < 6) {
        return vec3<f32>(0.42, 0.26, 0.10);
    }
    return vec3<f32>(0.14, 0.14, 0.17);
}

fn non_overlap_hatch_color(vp_px: vec2<f32>) -> vec3<f32> {
    let diag = i32(floor(vp_px.x - vp_px.y));
    let m = ((diag % 12) + 12) % 12;
    if (m < 4) {
        return vec3<f32>(0.24, 0.25, 0.31);
    }
    return vec3<f32>(0.12, 0.12, 0.15);
}

fn heatmap_color(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    if (t < 0.25) {
        return mix(vec3<f32>(0.02, 0.04, 0.25), vec3<f32>(0.0, 0.45, 0.90), t * 4.0);
    }
    if (t < 0.50) {
        return mix(vec3<f32>(0.0, 0.45, 0.90), vec3<f32>(0.10, 0.88, 0.45), (t - 0.25) * 4.0);
    }
    if (t < 0.75) {
        return mix(vec3<f32>(0.10, 0.88, 0.45), vec3<f32>(1.0, 0.86, 0.05), (t - 0.50) * 4.0);
    }
    return mix(vec3<f32>(1.0, 0.86, 0.05), vec3<f32>(1.0, 0.16, 0.08), (t - 0.75) * 4.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let vp_px = pos.xy - u.viewport_origin_px;

    let uv_a = u.uv_origin_a + vec2<f32>(
        dot(u.uv_row0_a, vp_px),
        dot(u.uv_row1_a, vp_px),
    );
    let uv_b = u.uv_origin_b + vec2<f32>(
        dot(u.uv_row0_b, vp_px),
        dot(u.uv_row1_b, vp_px),
    );

    let in_a = (u.has_a != 0u) && uv_in_bounds(uv_a);
    let in_b = (u.has_b != 0u) && uv_in_bounds(uv_b);

    // 0: SingleA (or Flicker showing A)
    if (u.mode == 0u) {
        if (!in_a) {
            return encode_output_rgb(u.bg_color.rgb);
        }
        return encode_output_rgb(sample_converted(tex_a, u.tex_size_a, uv_a).rgb);
    }

    // 1: SingleB (or Flicker showing B)
    if (u.mode == 1u) {
        if (!in_b) {
            return encode_output_rgb(u.bg_color.rgb);
        }
        return encode_output_rgb(sample_converted(tex_b, u.tex_size_b, uv_b).rgb);
    }

    // 2: SplitWipe, 3: SideBySide (single quad)
    if (u.mode == 2u || u.mode == 3u) {
        if (vp_px.x < u.split_pos_px) {
            if (!in_a) {
                return encode_output_rgb(u.bg_color.rgb);
            }
            return encode_output_rgb(sample_converted(tex_a, u.tex_size_a, uv_a).rgb);
        } else {
            if (!in_b) {
                return encode_output_rgb(u.bg_color.rgb);
            }
            return encode_output_rgb(sample_converted(tex_b, u.tex_size_b, uv_b).rgb);
        }
    }

    // Dual-comparison modes: 4=Diff, 5=LumaDiff, 6=OnionSkin
    if (!in_a && !in_b) {
        return encode_output_rgb(u.bg_color.rgb);
    }

    // When either stream is OutOfBounds, render hatched "no corresponding frame" pattern.
    if (u.oob_mask != 0u) {
        return encode_output_rgb(oob_hatch_color(vp_px));
    }

    // 6: OnionSkin (explicit UV bounds check so non-overlapping strips never smear border texels)
    if (u.mode == 6u) {
        var rgb_a = u.bg_color.rgb;
        var rgb_b = u.bg_color.rgb;
        if (in_a) {
            rgb_a = clamp(sample_converted(tex_a, u.tex_size_a, uv_a).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        if (in_b) {
            rgb_b = clamp(sample_converted(tex_b, u.tex_size_b, uv_b).rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        return encode_output_rgb(mix(rgb_a, rgb_b, u.onion_opacity));
    }

    // In Diff / LumaDiff, non-overlapping strips have no corresponding pixel in the other stream.
    if (!in_a || !in_b) {
        return encode_output_rgb(non_overlap_hatch_color(vp_px));
    }

    let sa = sample_converted(tex_a, u.tex_size_a, uv_a);
    let sb = sample_converted(tex_b, u.tex_size_b, uv_b);
    let eps = max(u.diff_threshold, 1e-6);

    // 4: RGB Diff on clamped [0.0, 1.0] displayed RGB (matches CPU Dual Cursor Pixel Probe Δ)
    if (u.mode == 4u) {
        let rgb_a = clamp(sa.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        let rgb_b = clamp(sb.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        let raw_delta = abs(rgb_a - rgb_b);
        if (u.diff_vis_mode == 1u) {
            let mag = max(raw_delta.r, max(raw_delta.g, raw_delta.b));
            let bit = select(0.0, 1.0, mag > eps);
            return encode_output_rgb(vec3<f32>(bit));
        }
        if (u.diff_vis_mode == 2u) {
            let mag = max(raw_delta.r, max(raw_delta.g, raw_delta.b));
            if (mag <= eps) {
                return encode_output_rgb(vec3<f32>(0.0));
            }
            return encode_output_rgb(heatmap_color(mag * u.diff_boost));
        }
        let masked = select(raw_delta, vec3<f32>(0.0), raw_delta < vec3<f32>(u.diff_threshold));
        return encode_output_rgb(masked * u.diff_boost);
    }

    // 5: Plane-True Luma Diff directly on Pass 1's unclamped normalized `.a` channel
    let raw_luma_delta = abs(sa.a - sb.a);
    if (u.diff_vis_mode == 1u) {
        let bit = select(0.0, 1.0, raw_luma_delta > eps);
        return encode_output_rgb(vec3<f32>(bit));
    }
    if (u.diff_vis_mode == 2u) {
        if (raw_luma_delta <= eps) {
            return encode_output_rgb(vec3<f32>(0.0));
        }
        return encode_output_rgb(heatmap_color(raw_luma_delta * u.diff_boost));
    }
    let masked_luma = select(raw_luma_delta, 0.0, raw_luma_delta < u.diff_threshold);
    return encode_output_rgb(vec3<f32>(masked_luma * u.diff_boost));
}
