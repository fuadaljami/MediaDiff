// Pass 2: Viewport composition shader.
//
// Evaluates the exact shared Rust affine transform (`src/renderer/transform.rs`) directly
// from `@builtin(position).xy - viewport_origin_px`, guaranteeing pixel-exact agreement
// with the CPU Cursor Pixel Probe and zero distortion when clipped/scissored by panels.

struct ComposeUniforms {
    viewport_origin_px: vec2<f32>,
    uv_origin: vec2<f32>,
    uv_row0: vec2<f32>,
    uv_row1: vec2<f32>,
    tex_size: vec2<f32>,
    target_is_srgb: u32,
    use_nearest: u32,
    // Background canvas color in signal-referred [0, 1] sRGB
    bg_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ComposeUniforms;
@group(0) @binding(1) var converted_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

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

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let vp_px = pos.xy - u.viewport_origin_px;
    let uv = u.uv_origin + vec2<f32>(
        dot(u.uv_row0, vp_px),
        dot(u.uv_row1, vp_px),
    );

    if (uv.x < 0.0 || uv.x >= 1.0 || uv.y < 0.0 || uv.y >= 1.0) {
        return encode_output_rgb(u.bg_color.rgb);
    }

    var sampled: vec4<f32>;
    if (u.use_nearest != 0u) {
        let tex_max = vec2<i32>(i32(u.tex_size.x) - 1, i32(u.tex_size.y) - 1);
        let texel = clamp(vec2<i32>(floor(uv * u.tex_size)), vec2<i32>(0, 0), tex_max);
        sampled = textureLoad(converted_tex, texel, 0);
    } else {
        sampled = textureSampleLevel(converted_tex, linear_sampler, uv, 0.0);
    }

    return encode_output_rgb(sampled.rgb);
}
