// Pass 1: Planar 8-bit (`R8Unorm`), 10-bit (`R16Uint`), and `Rgba8Fallback` conversion
// into signal-referred unclamped `Rgba16Float` with normalized luma stored in `.a`.
//
// Both 8-bit and 10-bit chroma planes use the identical manual 4-tap `textureLoad`
// bilinear helper with independent clamp-to-edge so output is adapter-independent and
// 8-bit/10-bit agree by construction.

struct ConvertUniforms {
    // (y_offset, y_scale, c_offset, c_scale) in exact raw integer units
    range_params: vec4<f32>,
    // (cr_to_r, cb_to_g, cr_to_g, cb_to_b)
    matrix_coeffs: vec4<f32>,
    // (kr, kg, kb, 0.0) for Rgba8Fallback luma calculation
    luma_weights: vec4<f32>,
    // (chroma_scale_x, chroma_scale_y, chroma_offset_x, chroma_offset_y)
    chroma_siting: vec4<f32>,
    // (luma_width, luma_height, chroma_width, chroma_height)
    dims: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: ConvertUniforms;

// Planar 8-bit (`R8Unorm`) bindings used by `fs_yuv8`
@group(0) @binding(1) var y_tex_8: texture_2d<f32>;
@group(0) @binding(2) var u_tex_8: texture_2d<f32>;
@group(0) @binding(3) var v_tex_8: texture_2d<f32>;

// Planar 10-bit (`R16Uint`) bindings used by `fs_yuv10`
@group(0) @binding(4) var y_tex_10: texture_2d<u32>;
@group(0) @binding(5) var u_tex_10: texture_2d<u32>;
@group(0) @binding(6) var v_tex_10: texture_2d<u32>;

// Fallback `Rgba8Unorm` binding used by `fs_rgba_fallback`
@group(0) @binding(7) var rgba_tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(vid & 2u) * 2.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn ycbcr_raw_to_rgba16f(raw_y: f32, raw_u: f32, raw_v: f32) -> vec4<f32> {
    let y_norm = (raw_y - u.range_params.x) / u.range_params.y;
    let cb = (raw_u - u.range_params.z) / u.range_params.w;
    let cr = (raw_v - u.range_params.z) / u.range_params.w;

    let r = y_norm + u.matrix_coeffs.x * cr;
    let g = y_norm + u.matrix_coeffs.y * cb + u.matrix_coeffs.z * cr;
    let b = y_norm + u.matrix_coeffs.w * cb;

    // Unclamped signal-referred RGB + unclamped range-expanded luma in `.a`
    return vec4<f32>(r, g, b, y_norm);
}

fn sample_chroma_bilinear_8(tex: texture_2d<f32>, c: vec2<f32>) -> f32 {
    let c_max = vec2<i32>(i32(u.dims.z) - 1, i32(u.dims.w) - 1);
    let c_floor = floor(c);
    let frac = c - c_floor;
    let i0 = vec2<i32>(c_floor);
    let i1 = i0 + vec2<i32>(1, 1);
    let p0 = clamp(i0, vec2<i32>(0, 0), c_max);
    let p1 = clamp(i1, vec2<i32>(0, 0), c_max);

    let s00 = textureLoad(tex, vec2<i32>(p0.x, p0.y), 0).r * 255.0;
    let s10 = textureLoad(tex, vec2<i32>(p1.x, p0.y), 0).r * 255.0;
    let s01 = textureLoad(tex, vec2<i32>(p0.x, p1.y), 0).r * 255.0;
    let s11 = textureLoad(tex, vec2<i32>(p1.x, p1.y), 0).r * 255.0;

    let top = mix(s00, s10, frac.x);
    let bot = mix(s01, s11, frac.x);
    return mix(top, bot, frac.y);
}

fn sample_chroma_bilinear_10(tex: texture_2d<u32>, c: vec2<f32>) -> f32 {
    let c_max = vec2<i32>(i32(u.dims.z) - 1, i32(u.dims.w) - 1);
    let c_floor = floor(c);
    let frac = c - c_floor;
    let i0 = vec2<i32>(c_floor);
    let i1 = i0 + vec2<i32>(1, 1);
    let p0 = clamp(i0, vec2<i32>(0, 0), c_max);
    let p1 = clamp(i1, vec2<i32>(0, 0), c_max);

    let s00 = f32(textureLoad(tex, vec2<i32>(p0.x, p0.y), 0).r);
    let s10 = f32(textureLoad(tex, vec2<i32>(p1.x, p0.y), 0).r);
    let s01 = f32(textureLoad(tex, vec2<i32>(p0.x, p1.y), 0).r);
    let s11 = f32(textureLoad(tex, vec2<i32>(p1.x, p1.y), 0).r);

    let top = mix(s00, s10, frac.x);
    let bot = mix(s01, s11, frac.x);
    return mix(top, bot, frac.y);
}

@fragment
fn fs_yuv8(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let luma_max = vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1);
    let luma_coord = clamp(vec2<i32>(pos.xy), vec2<i32>(0, 0), luma_max);
    let raw_y = textureLoad(y_tex_8, luma_coord, 0).r * 255.0;

    let c = vec2<f32>(luma_coord) * u.chroma_siting.xy + u.chroma_siting.zw;
    let raw_u = sample_chroma_bilinear_8(u_tex_8, c);
    let raw_v = sample_chroma_bilinear_8(v_tex_8, c);

    return ycbcr_raw_to_rgba16f(raw_y, raw_u, raw_v);
}

@fragment
fn fs_yuv10(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let luma_max = vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1);
    let luma_coord = clamp(vec2<i32>(pos.xy), vec2<i32>(0, 0), luma_max);
    let raw_y = f32(textureLoad(y_tex_10, luma_coord, 0).r);

    let c = vec2<f32>(luma_coord) * u.chroma_siting.xy + u.chroma_siting.zw;
    let raw_u = sample_chroma_bilinear_10(u_tex_10, c);
    let raw_v = sample_chroma_bilinear_10(v_tex_10, c);

    return ycbcr_raw_to_rgba16f(raw_y, raw_u, raw_v);
}

@fragment
fn fs_rgba_fallback(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let luma_max = vec2<i32>(i32(u.dims.x) - 1, i32(u.dims.y) - 1);
    let coord = clamp(vec2<i32>(pos.xy), vec2<i32>(0, 0), luma_max);
    let rgb = textureLoad(rgba_tex, coord, 0).rgb;
    let luma = dot(rgb, u.luma_weights.xyz);
    return vec4<f32>(rgb, luma);
}
