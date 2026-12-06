//! Headless `wgpu` shader verification suite for Pass 1 (`convert.wgsl`) and Pass 2 (`compose.wgsl`).
//!
//! Environment controls:
//! - `MEDIADIFF_REQUIRE_GPU=1`: fail loudly if no hardware or software fallback adapter exists.
//! - `MEDIADIFF_FORCE_FALLBACK=1`: force software fallback adapter (WARP / Lavapipe) locally.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use eframe::wgpu;
use mediadiff::decoder::types::{
    ColorSource, DecodedFrame, FrameColorInfo, FramePlanes, PictureType, PlanarYuvFormat,
    next_frame_generation_id,
};
use mediadiff::decoder::worker::{DecoderWorker, EpochResult, SeekTarget};
use mediadiff::renderer::color::{
    ColorMatrix, ColorOverride, ColorRange, resolve_color_params, resolve_color_params_for_frame,
};
use mediadiff::renderer::pipeline::{
    ComposeParams, ComposeShaderMode, DiffVisualMode, RendererResources, SamplingMode,
    StreamColorConfig, StreamId,
};
use mediadiff::renderer::probe::{
    probe_coded_pixel, probe_dual_at_screen_pt, probe_pixel_at_screen_pt,
};
use mediadiff::renderer::transform::{
    ClampedRect, DualLayout, DualViewportTransform, FrameGeometry, ViewportPixels,
    ViewportTransform,
};
use rsmpeg::ffi;

struct HeadlessGpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_label: String,
    /// Serializes validation error-scope checks across tests sharing this device.
    lock: Mutex<()>,
}

static SHARED_GPU: OnceLock<Option<HeadlessGpu>> = OnceLock::new();

fn acquire_gpu() -> Option<&'static HeadlessGpu> {
    let gpu = SHARED_GPU.get_or_init(|| {
        let force_fallback = std::env::var("MEDIADIFF_FORCE_FALLBACK").as_deref() == Ok("1");
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());

        let adapter = if force_fallback {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: true,
                ..Default::default()
            }))
            .ok()
        } else {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .ok()
            .or_else(|| {
                pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::LowPower,
                    compatible_surface: None,
                    force_fallback_adapter: true,
                    ..Default::default()
                }))
                .ok()
            })
        };

        let adapter = adapter?;

        let info = adapter.get_info();
        let adapter_label = format!(
            "{} ({:?}, {:?}, driver={})",
            info.name, info.backend, info.device_type, info.driver
        );
        eprintln!("[mediadiff-gpu-test] adapter: {adapter_label} (force_fallback={force_fallback})");

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mediadiff_headless_test_device"),
            ..Default::default()
        }))
        .expect("failed to request headless wgpu device");

        Some(HeadlessGpu {
            device,
            queue,
            adapter_label,
            lock: Mutex::new(()),
        })
    });

    if gpu.is_none() {
        if std::env::var("MEDIADIFF_REQUIRE_GPU").as_deref() == Ok("1") {
            panic!("MEDIADIFF_REQUIRE_GPU=1 is set, but no wgpu hardware or software fallback adapter was found");
        }
        eprintln!("[mediadiff-gpu-test] skipping: no wgpu adapter available (set MEDIADIFF_REQUIRE_GPU=1 to fail)");
    }
    gpu.as_ref()
}

/// Exact IEEE-754 binary16 -> f32 conversion (zero extra crate dependencies).
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal binary16: value = (-1)^s * 2^-14 * (mant / 2^10)
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 31 {
        // Inf / NaN
        sign | (0xFF << 23) | (mant << 13)
    } else {
        let f_exp = (exp + 127 - 15) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Reads back an `Rgba16Float` texture into tightly packed `[f32; 4]` pixels (top-down).
fn readback_rgba16f(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Vec<[f32; 4]> {
    let unpadded_bpr = width * 8; // 4 x f16 = 8 bytes/pixel
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let buf_size = u64::from(padded_bpr) * u64::from(height);

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback_rgba16f_staging"),
        size: buf_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("readback_rgba16f_encoder"),
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([enc.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().expect("map_async failed");

    let data = slice.get_mapped_range().expect("get_mapped_range failed");
    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        let row_start = (y * padded_bpr) as usize;
        for x in 0..width {
            let off = row_start + (x * 8) as usize;
            let r = f16_to_f32(u16::from_le_bytes([data[off], data[off + 1]]));
            let g = f16_to_f32(u16::from_le_bytes([data[off + 2], data[off + 3]]));
            let b = f16_to_f32(u16::from_le_bytes([data[off + 4], data[off + 5]]));
            let a = f16_to_f32(u16::from_le_bytes([data[off + 6], data[off + 7]]));
            out.push([r, g, b, a]);
        }
    }
    drop(data);
    staging.unmap();
    out
}

// ---------------------------------------------------------------------------
// Independent f64 ITU-R spec oracle (zero shared constants/math with library!)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum OracleMatrix {
    Bt601,
    Bt709,
    Bt2020Ncl,
}

#[derive(Clone, Copy)]
enum OracleRange {
    Limited,
    Full,
}

#[derive(Clone, Copy)]
enum OracleSubsampling {
    Yuv420,
    Yuv422,
    Yuv444,
}

#[derive(Clone, Copy)]
enum OracleChromaLoc {
    Left,
    Center,
    TopLeft,
}

#[allow(clippy::too_many_arguments)]
fn oracle_convert_frame(
    width: u32,
    height: u32,
    y_samples: &[u16],
    u_samples: &[u16],
    v_samples: &[u16],
    bit_depth: u8,
    sub: OracleSubsampling,
    matrix: OracleMatrix,
    range: OracleRange,
    loc: OracleChromaLoc,
) -> Vec<[f64; 4]> {
    let (cw, ch, sub_x, sub_y) = match sub {
        OracleSubsampling::Yuv420 => ((width + 1) >> 1, (height + 1) >> 1, 2.0_f64, 2.0_f64),
        OracleSubsampling::Yuv422 => ((width + 1) >> 1, height, 2.0_f64, 1.0_f64),
        OracleSubsampling::Yuv444 => (width, height, 1.0_f64, 1.0_f64),
    };

    // Independent hard-coded ITU-R constants (not imported from mediadiff)
    let (y_off, y_scale, c_off, c_scale) = match (bit_depth, range) {
        (8, OracleRange::Limited) => (16.0_f64, 219.0_f64, 128.0_f64, 224.0_f64),
        (8, OracleRange::Full) => (0.0_f64, 255.0_f64, 128.0_f64, 255.0_f64),
        (10, OracleRange::Limited) => (64.0_f64, 876.0_f64, 512.0_f64, 896.0_f64),
        (10, OracleRange::Full) => (0.0_f64, 1023.0_f64, 512.0_f64, 1023.0_f64),
        _ => unreachable!(),
    };

    let (kr, kb) = match matrix {
        OracleMatrix::Bt601 => (0.299_f64, 0.114_f64),
        OracleMatrix::Bt709 => (0.2126_f64, 0.0722_f64),
        OracleMatrix::Bt2020Ncl => (0.2627_f64, 0.0593_f64),
    };
    let kg = 1.0 - kr - kb;

    let (off_x, off_y) = if sub_x == 1.0 && sub_y == 1.0 {
        (0.0, 0.0)
    } else {
        let (ox, oy420) = match loc {
            OracleChromaLoc::Left => (0.0, -0.25),
            OracleChromaLoc::Center => (-0.25, -0.25),
            OracleChromaLoc::TopLeft => (0.0, 0.0),
        };
        (ox, if sub_y > 1.0 { oy420 } else { 0.0 })
    };

    let sample_bilinear = |plane: &[u16], cx: f64, cy: f64| -> f64 {
        let fx_floor = cx.floor();
        let fy_floor = cy.floor();
        let tx = cx - fx_floor;
        let ty = cy - fy_floor;
        let x0 = (fx_floor as i64).clamp(0, i64::from(cw) - 1) as usize;
        let x1 = (fx_floor as i64 + 1).clamp(0, i64::from(cw) - 1) as usize;
        let y0 = (fy_floor as i64).clamp(0, i64::from(ch) - 1) as usize;
        let y1 = (fy_floor as i64 + 1).clamp(0, i64::from(ch) - 1) as usize;

        let cw_u = cw as usize;
        let s00 = f64::from(plane[y0 * cw_u + x0]);
        let s10 = f64::from(plane[y0 * cw_u + x1]);
        let s01 = f64::from(plane[y1 * cw_u + x0]);
        let s11 = f64::from(plane[y1 * cw_u + x1]);

        let top = s00 + (s10 - s00) * tx;
        let bot = s01 + (s11 - s01) * tx;
        top + (bot - top) * ty
    };

    let mut out = Vec::with_capacity((width * height) as usize);
    for y in 0..height {
        for x in 0..width {
            let raw_y = f64::from(y_samples[(y * width + x) as usize]);
            let cx = f64::from(x) / sub_x + off_x;
            let cy = f64::from(y) / sub_y + off_y;
            let raw_u = sample_bilinear(u_samples, cx, cy);
            let raw_v = sample_bilinear(v_samples, cx, cy);

            let yn = (raw_y - y_off) / y_scale;
            let cb = (raw_u - c_off) / c_scale;
            let cr = (raw_v - c_off) / c_scale;

            let r = yn + 2.0 * (1.0 - kr) * cr;
            let g = yn - (2.0 * kb * (1.0 - kb) / kg) * cb - (2.0 * kr * (1.0 - kr) / kg) * cr;
            let b = yn + 2.0 * (1.0 - kb) * cb;
            out.push([r, g, b, yn]);
        }
    }
    out
}

fn pack_samples(samples: &[u16], bit_depth: u8) -> Vec<u8> {
    if bit_depth == 8 {
        samples.iter().map(|&v| v as u8).collect()
    } else {
        let mut bytes = Vec::with_capacity(samples.len() * 2);
        for &v in samples {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }
}

#[allow(clippy::too_many_arguments)]
fn make_synthetic_frame(
    width: u32,
    height: u32,
    y_samples: &[u16],
    u_samples: &[u16],
    v_samples: &[u16],
    format: PlanarYuvFormat,
    color_space: ffi::AVColorSpace,
    color_range: ffi::AVColorRange,
    chroma_location: ffi::AVChromaLocation,
) -> DecodedFrame {
    let bd = format.bit_depth();
    DecodedFrame {
        frame_index: 0,
        raw_pts: 0,
        pts_ns: 0,
        duration_ns: Some(41_666_667),
        width,
        height,
        sample_aspect_ratio: (1, 1),
        planes: FramePlanes::PlanarYuv {
            format,
            y: pack_samples(y_samples, bd),
            u: pack_samples(u_samples, bd),
            v: pack_samples(v_samples, bd),
        },
        pict_type: PictureType::I,
        packet_size: None,
        color_info: FrameColorInfo {
            color_space,
            color_space_source: ColorSource::Tagged,
            color_range,
            color_range_source: ColorSource::Tagged,
            color_primaries: ffi::AVCOL_PRI_BT709,
            color_transfer: ffi::AVCOL_TRC_BT709,
            chroma_location,
        },
        display_matrix: None,
        generation_id: next_frame_generation_id(),
    }
}

fn run_pass1_and_readback(
    gpu: &HeadlessGpu,
    renderer: &mut RendererResources,
    frame: &DecodedFrame,
    color_override: ColorOverride,
    color_params_version: u64,
) -> Vec<[f32; 4]> {
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_pass1_encoder"),
        });
    renderer
        .prepare_stream(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            StreamId::A,
            frame,
            StreamColorConfig {
                override_cfg: color_override,
                version: color_params_version,
            },
        )
        .expect("prepare_stream failed");
    gpu.queue.submit([encoder.finish()]);
    let tex = renderer
        .converted_texture(StreamId::A)
        .expect("converted texture missing");
    let pixels = readback_rgba16f(&gpu.device, &gpu.queue, tex, frame.width, frame.height);
    let err = pollster::block_on(scope.pop());
    assert!(
        err.is_none(),
        "wgpu validation error on {}: {err:?}",
        gpu.adapter_label
    );
    pixels
}

/// Allowed tolerance accounting for IEEE-754 binary16 significand quantization (10-bit mantissa)
/// on Pass 1 `Rgba16Float` output: within `1/1023` for in-range `[0, 1]` values and scaling
/// naturally with `|expected|` when out-of-gamut excursions exceed `1.0`.
fn pass1_tolerance(expected: f64, bit_depth: u8) -> f64 {
    let base: f64 = if bit_depth == 10 {
        1.0 / 1023.0
    } else {
        1.0 / 255.0
    };
    let f16_ulp = (expected.abs().max(1.0) / 1024.0) * 1.5;
    base.max(f16_ulp)
}

#[test]
fn f16_decoder_handles_zero_subnormals_and_normals() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xBC00), -1.0);
    assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
    // Smallest positive subnormal = 2^-24
    assert!((f16_to_f32(0x0001) - 2.0_f32.powi(-24)).abs() < 1e-12);
}

#[test]
fn pass1_36_combo_matrix_matches_independent_f64_oracle() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    let width = 32_u32;
    let height = 16_u32;

    let matrices = [
        (ffi::AVCOL_SPC_SMPTE170M, OracleMatrix::Bt601, "bt601"),
        (ffi::AVCOL_SPC_BT709, OracleMatrix::Bt709, "bt709"),
        (ffi::AVCOL_SPC_BT2020_NCL, OracleMatrix::Bt2020Ncl, "bt2020nc"),
    ];
    let ranges = [
        (ffi::AVCOL_RANGE_MPEG, OracleRange::Limited, "limited"),
        (ffi::AVCOL_RANGE_JPEG, OracleRange::Full, "full"),
    ];
    let formats = [
        (PlanarYuvFormat::Yuv420p8, OracleSubsampling::Yuv420, 8_u8, "420p8"),
        (PlanarYuvFormat::Yuv422p8, OracleSubsampling::Yuv422, 8_u8, "422p8"),
        (PlanarYuvFormat::Yuv444p8, OracleSubsampling::Yuv444, 8_u8, "444p8"),
        (PlanarYuvFormat::Yuv420p10le, OracleSubsampling::Yuv420, 10_u8, "420p10le"),
        (PlanarYuvFormat::Yuv422p10le, OracleSubsampling::Yuv422, 10_u8, "422p10le"),
        (PlanarYuvFormat::Yuv444p10le, OracleSubsampling::Yuv444, 10_u8, "444p10le"),
    ];

    let mut combos = 0usize;
    for &(av_cs, o_mat, mat_name) in &matrices {
        for &(av_range, o_range, range_name) in &ranges {
            for &(fmt, o_sub, bd, fmt_name) in &formats {
                combos += 1;
                let max_val = (1_u32 << bd) - 1;
                let (cw, ch) = fmt.chroma_dims(width, height);

                // Deterministic synthetic pattern mixing:
                // - Row 0..4: horizontal Y ramp spanning full raw code range (exercises BTB/WTW too)
                // - Row 4..8: 75% color bars (grey, yellow, cyan, green, magenta, red, blue, black)
                // - Row 8..16: diagonal gradient exercising 2D bilinear chroma interpolation
                let mut y_buf = vec![0_u16; (width * height) as usize];
                let mut u_buf = vec![0_u16; (cw * ch) as usize];
                let mut v_buf = vec![0_u16; (cw * ch) as usize];

                for y in 0..height {
                    for x in 0..width {
                        let val = if y < 4 {
                            (x * max_val) / (width - 1)
                        } else if y < 8 {
                            let bar = (x * 8) / width;
                            let levels_8 = [180_u32, 162, 131, 112, 84, 65, 35, 16];
                            let v8 = levels_8[bar as usize];
                            if bd == 10 { v8 << 2 } else { v8 }
                        } else {
                            (x * 19 + y * 37) % (max_val + 1)
                        };
                        y_buf[(y * width + x) as usize] = val as u16;
                    }
                }

                for cy in 0..ch {
                    for cx in 0..cw {
                        let (u_val, v_val) = if cy < (ch / 2).max(1) {
                            // Neutral + color-bar chroma steps
                            let step = (cx * 4) / cw.max(1);
                            let uv_8 = [(128_u32, 128_u32), (44, 142), (156, 44), (212, 114)];
                            let (u8v, v8v) = uv_8[step as usize];
                            if bd == 10 { (u8v << 2, v8v << 2) } else { (u8v, v8v) }
                        } else {
                            let u_ramp = (cx * max_val) / (cw.saturating_sub(1).max(1));
                            let v_ramp = (cy * max_val) / (ch.saturating_sub(1).max(1));
                            (u_ramp, v_ramp)
                        };
                        u_buf[(cy * cw + cx) as usize] = u_val as u16;
                        v_buf[(cy * cw + cx) as usize] = v_val as u16;
                    }
                }

                let frame = make_synthetic_frame(
                    width,
                    height,
                    &y_buf,
                    &u_buf,
                    &v_buf,
                    fmt,
                    av_cs,
                    av_range,
                    ffi::AVCHROMA_LOC_LEFT,
                );
                let actual = run_pass1_and_readback(
                    gpu,
                    &mut renderer,
                    &frame,
                    ColorOverride::default(),
                    1,
                );
                let expected = oracle_convert_frame(
                    width,
                    height,
                    &y_buf,
                    &u_buf,
                    &v_buf,
                    bd,
                    o_sub,
                    o_mat,
                    o_range,
                    OracleChromaLoc::Left,
                );

                assert_eq!(actual.len(), expected.len());
                for (i, (got, exp)) in actual.iter().zip(expected.iter()).enumerate() {
                    for ch_idx in 0..4 {
                        let diff = (f64::from(got[ch_idx]) - exp[ch_idx]).abs();
                        let tol = pass1_tolerance(exp[ch_idx], bd);
                        assert!(
                            diff <= tol,
                            "combo ({mat_name}/{range_name}/{fmt_name}) px ({},{}) ch {ch_idx}: got={}, expected={}, diff={diff:.6} > tol={tol:.6}",
                            i as u32 % width,
                            i as u32 / width,
                            got[ch_idx],
                            exp[ch_idx]
                        );
                    }
                }
            }
        }
    }
    assert_eq!(combos, 36);
}

#[test]
fn pass1_anchors_btb_wtw_luma_and_odd_161x121_siting() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // 1. Exact limited-range anchors (8-bit and 10-bit) + unclamped BTB/WTW in `.a`
    for &(fmt, bd, y_black, y_white, y_btb, y_wtw, c_mid) in &[
        (PlanarYuvFormat::Yuv444p8, 8_u8, 16_u16, 235_u16, 0_u16, 255_u16, 128_u16),
        (PlanarYuvFormat::Yuv444p10le, 10_u8, 64_u16, 940_u16, 0_u16, 1023_u16, 512_u16),
    ] {
        let y_buf = vec![y_black, y_white, y_btb, y_wtw];
        let u_buf = vec![c_mid; 4];
        let v_buf = vec![c_mid; 4];
        let frame = make_synthetic_frame(
            4,
            1,
            &y_buf,
            &u_buf,
            &v_buf,
            fmt,
            ffi::AVCOL_SPC_BT709,
            ffi::AVCOL_RANGE_MPEG,
            ffi::AVCHROMA_LOC_LEFT,
        );
        let px = run_pass1_and_readback(gpu, &mut renderer, &frame, ColorOverride::default(), 1);

        // Limited black -> exact (0, 0, 0, 0)
        for c in px[0] {
            assert!(c.abs() < 1e-5, "{bd}-bit limited black not 0: {:?}", px[0]);
        }
        // Limited white -> exact (1, 1, 1, 1)
        for c in px[1] {
            assert!((c - 1.0).abs() < 1e-4, "{bd}-bit limited white not 1: {:?}", px[1]);
        }
        // BTB (Y=0) -> negative unclamped `.a` = -16/219 (== -64/876 == -0.07306)
        let exp_btb = -16.0 / 219.0;
        assert!(
            (f64::from(px[2][3]) - exp_btb).abs() < 1e-3,
            "{bd}-bit BTB unclamped .a mismatch: got {}, exp {exp_btb}",
            px[2][3]
        );
        // WTW (Y=max) -> >1.0 unclamped `.a`
        let exp_wtw = if bd == 8 {
            (255.0 - 16.0) / 219.0
        } else {
            (1023.0 - 64.0) / 876.0
        };
        assert!(
            (f64::from(px[3][3]) - exp_wtw).abs() < 2e-3,
            "{bd}-bit WTW unclamped .a mismatch: got {}, exp {exp_wtw}",
            px[3][3]
        );
    }

    // 2. Odd 161x121 dimensions across 4:2:0 (81x61) and 4:2:2 (81x121), 8-bit & 10-bit
    for &(fmt, o_sub, bd) in &[
        (PlanarYuvFormat::Yuv420p8, OracleSubsampling::Yuv420, 8_u8),
        (PlanarYuvFormat::Yuv422p10le, OracleSubsampling::Yuv422, 10_u8),
    ] {
        let (w, h) = (161_u32, 121_u32);
        let (cw, ch) = fmt.chroma_dims(w, h);
        let max_v = (1_u32 << bd) - 1;
        let y_buf: Vec<u16> = (0..(w * h)).map(|i| ((i * 7) % (max_v + 1)) as u16).collect();
        let u_buf: Vec<u16> = (0..(cw * ch)).map(|i| ((i * 11 + 31) % (max_v + 1)) as u16).collect();
        let v_buf: Vec<u16> = (0..(cw * ch)).map(|i| ((i * 13 + 73) % (max_v + 1)) as u16).collect();

        let frame = make_synthetic_frame(
            w,
            h,
            &y_buf,
            &u_buf,
            &v_buf,
            fmt,
            ffi::AVCOL_SPC_BT709,
            ffi::AVCOL_RANGE_JPEG,
            ffi::AVCHROMA_LOC_CENTER,
        );
        let got = run_pass1_and_readback(gpu, &mut renderer, &frame, ColorOverride::default(), 1);
        let exp = oracle_convert_frame(
            w,
            h,
            &y_buf,
            &u_buf,
            &v_buf,
            bd,
            o_sub,
            OracleMatrix::Bt709,
            OracleRange::Full,
            OracleChromaLoc::Center,
        );
        // Spot-check corners, last odd row/col (x=160, y=120), and interior
        for &(x, y) in &[(0, 0), (1, 1), (80, 60), (160, 0), (0, 120), (160, 120)] {
            let i = (y * w + x) as usize;
            for c in 0..4 {
                let diff = (f64::from(got[i][c]) - exp[i][c]).abs();
                let tol = pass1_tolerance(exp[i][c], bd);
                assert!(
                    diff <= tol,
                    "odd 161x121 {fmt:?} ({x},{y}) ch {c}: got={}, exp={}, diff={diff}",
                    got[i][c],
                    exp[i][c]
                );
            }
        }
    }

    // 3. Explicit chroma_location siting test (LEFT vs CENTER vs TOPLEFT) on a sharp 4:2:0 step
    // 4x4 luma -> 2x2 chroma: chroma col 0 = 128 (neutral), col 1 = 228; row 0 = neutral, row 1 = 228
    let y_buf = vec![128_u16; 16];
    let u_buf = vec![128_u16, 228, 128, 228]; // horizontal step between chroma col 0 and col 1
    let v_buf = vec![128_u16, 128, 228, 228]; // vertical step between chroma row 0 and row 1

    for &(av_loc, o_loc) in &[
        (ffi::AVCHROMA_LOC_LEFT, OracleChromaLoc::Left),
        (ffi::AVCHROMA_LOC_CENTER, OracleChromaLoc::Center),
        (ffi::AVCHROMA_LOC_TOPLEFT, OracleChromaLoc::TopLeft),
    ] {
        let frame = make_synthetic_frame(
            4,
            4,
            &y_buf,
            &u_buf,
            &v_buf,
            PlanarYuvFormat::Yuv420p8,
            ffi::AVCOL_SPC_BT709,
            ffi::AVCOL_RANGE_JPEG,
            av_loc,
        );
        let got = run_pass1_and_readback(gpu, &mut renderer, &frame, ColorOverride::default(), 1);
        let exp = oracle_convert_frame(
            4,
            4,
            &y_buf,
            &u_buf,
            &v_buf,
            8,
            OracleSubsampling::Yuv420,
            OracleMatrix::Bt709,
            OracleRange::Full,
            o_loc,
        );
        for i in 0..16 {
            for c in 0..4 {
                let diff = (f64::from(got[i][c]) - exp[i][c]).abs();
                assert!(
                    diff <= pass1_tolerance(exp[i][c], 8),
                    "chroma_location {av_loc} px {i} ch {c}: got={}, exp={}",
                    got[i][c],
                    exp[i][c]
                );
            }
        }
    }
}

#[test]
fn pass1_cache_invalidation_on_color_override_and_rgba_fallback_luma_and_size_guard() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // 1. Same generation_id + same color_params_version -> 0 extra uploads, 0 extra Pass 1 runs.
    //    Same generation_id + bumped color_params_version -> 0 extra uploads, +1 Pass 1 run, RGB changes!
    let frame = make_synthetic_frame(
        4,
        4,
        &[128_u16; 16],
        &[64_u16; 16],
        &[210_u16; 16],
        PlanarYuvFormat::Yuv444p8,
        ffi::AVCOL_SPC_SMPTE170M,
        ffi::AVCOL_RANGE_MPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );

    let px_601 = run_pass1_and_readback(gpu, &mut renderer, &frame, ColorOverride::default(), 1);
    assert_eq!(renderer.texture_uploads(StreamId::A), 1);
    assert_eq!(renderer.pass1_runs(StreamId::A), 1);

    // Re-prepare with identical key -> must be a complete no-op
    let px_cached = run_pass1_and_readback(gpu, &mut renderer, &frame, ColorOverride::default(), 1);
    assert_eq!(renderer.texture_uploads(StreamId::A), 1);
    assert_eq!(renderer.pass1_runs(StreamId::A), 1);
    assert_eq!(px_601[0], px_cached[0]);

    // Override matrix to BT.709 with bumped color_params_version=2 (SAME frame.generation_id!)
    let px_709 = run_pass1_and_readback(
        gpu,
        &mut renderer,
        &frame,
        ColorOverride {
            matrix: Some(ColorMatrix::Bt709),
            range: None,
        },
        2,
    );
    assert_eq!(
        renderer.texture_uploads(StreamId::A),
        1,
        "manual color override must NOT re-upload Y/U/V textures"
    );
    assert_eq!(
        renderer.pass1_runs(StreamId::A),
        2,
        "manual color override MUST invalidate and re-run Pass 1"
    );
    assert!(
        (px_601[0][0] - px_709[0][0]).abs() > 0.03,
        "expected BT.601 vs BT.709 override to change R channel: 601={:?}, 709={:?}",
        px_601[0],
        px_709[0]
    );

    // 2. Rgba8Fallback computes `.a` luma via resolved matrix weights
    let rgba_frame = DecodedFrame {
        frame_index: 0,
        raw_pts: 0,
        pts_ns: 0,
        duration_ns: None,
        width: 2,
        height: 2,
        sample_aspect_ratio: (1, 1),
        planes: FramePlanes::Rgba8Fallback {
            rgba: vec![
                255, 0, 0, 255, // pure red
                0, 255, 0, 255, // pure green
                0, 0, 255, 255, // pure blue
                128, 128, 128, 255,
            ],
            source_pix_fmt: "rgb24".to_string(),
            swscale_used: true,
        },
        pict_type: PictureType::I,
        packet_size: None,
        color_info: FrameColorInfo {
            color_space: ffi::AVCOL_SPC_BT709,
            color_space_source: ColorSource::Tagged,
            color_range: ffi::AVCOL_RANGE_JPEG,
            color_range_source: ColorSource::Tagged,
            color_primaries: ffi::AVCOL_PRI_BT709,
            color_transfer: ffi::AVCOL_TRC_BT709,
            chroma_location: ffi::AVCHROMA_LOC_UNSPECIFIED,
        },
        display_matrix: None,
        generation_id: next_frame_generation_id(),
    };
    let rgba_px = run_pass1_and_readback(gpu, &mut renderer, &rgba_frame, ColorOverride::default(), 3);
    assert!((rgba_px[0][3] - 0.2126).abs() < 2e-3, "BT.709 red luma: {:?}", rgba_px[0]);
    assert!((rgba_px[1][3] - 0.7152).abs() < 2e-3, "BT.709 green luma: {:?}", rgba_px[1]);
    assert!((rgba_px[2][3] - 0.0722).abs() < 2e-3, "BT.709 blue luma: {:?}", rgba_px[2]);

    // 3. Oversized frame dimension guard returns Err cleanly instead of panicking
    let max_dim = gpu.device.limits().max_texture_dimension_2d;
    let mut oversized = rgba_frame.clone();
    oversized.width = max_dim + 1;
    oversized.generation_id = next_frame_generation_id();
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let err = renderer
        .prepare_stream(
            &gpu.device,
            &gpu.queue,
            &mut enc,
            StreamId::B,
            &oversized,
            StreamColorConfig {
                override_cfg: ColorOverride::default(),
                version: 1,
            },
        )
        .expect_err("oversized frame must return Err");
    assert!(err.contains("max_texture_dimension_2d"), "unexpected error: {err}");
    assert_eq!(renderer.last_error(StreamId::B), Some(err.as_str()));
}

// ---------------------------------------------------------------------------
// Stage 4: Pass 2 (`compose.wgsl`) Readback, Clip Guard, Probe & Rotation Tests
// ---------------------------------------------------------------------------

/// Renders Pass 1 + Pass 2 into an offscreen `Bgra8Unorm` or `Bgra8UnormSrgb` target and
/// returns tightly packed top-down RGBA `[r, g, b, a]` bytes (channel-swapped from BGRA).
#[allow(clippy::too_many_arguments)]
fn run_pass1_and_pass2_bgra8(
    gpu: &HeadlessGpu,
    renderer: &mut RendererResources,
    frame: &DecodedFrame,
    transform: &ViewportTransform,
    target_format: wgpu::TextureFormat,
    target_w: u32,
    target_h: u32,
    clip: ClampedRect,
    sampling: SamplingMode,
    bg_color: [f32; 4],
) -> Vec<[u8; 4]> {
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    renderer.ensure_compose_pipeline(&gpu.device, target_format);

    let target_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test_pass2_target"),
        size: wgpu::Extent3d {
            width: target_w,
            height: target_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_pass1_pass2_encoder"),
        });

    renderer
        .prepare_stream(
            &gpu.device,
            &gpu.queue,
            &mut encoder,
            StreamId::A,
            frame,
            StreamColorConfig {
                override_cfg: ColorOverride::default(),
                version: 1,
            },
        )
        .expect("prepare_stream failed");

    renderer.update_compose_uniforms(
        &gpu.queue,
        StreamId::A,
        transform,
        target_format,
        sampling,
        bg_color,
    );

    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test_pass2_compose"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.paint_stream(&mut rpass, StreamId::A, target_format, clip);
    }

    let unpadded_bpr = target_w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback_bgra8_staging"),
        size: u64::from(padded_bpr) * u64::from(target_h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(target_h),
            },
        },
        wgpu::Extent3d {
            width: target_w,
            height: target_h,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().expect("map_async failed");

    let data = slice.get_mapped_range().expect("get_mapped_range failed");
    let mut out = Vec::with_capacity((target_w * target_h) as usize);
    for y in 0..target_h {
        let row_start = (y * padded_bpr) as usize;
        for x in 0..target_w {
            let off = row_start + (x * 4) as usize;
            // BGRA -> RGBA
            out.push([data[off + 2], data[off + 1], data[off], data[off + 3]]);
        }
    }
    drop(data);
    staging.unmap();

    let err = pollster::block_on(scope.pop());
    assert!(
        err.is_none(),
        "wgpu validation error in Pass 2 on {}: {err:?}",
        gpu.adapter_label
    );
    out
}

#[test]
fn pass2_readback_bgra8_unorm_and_srgb_with_negative_input_clamp() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // 16x4 4:4:4 limited-range frame containing:
    // - Row 0: super-black BTB (Y=0, U=128, V=128 -> negative RGB ~ -0.073) and out-of-gamut negative G/B
    // - Row 1: super-white WTW (Y=255 -> RGB > 1.0) and extreme Cr/Cb -> > 1.0 & < 0.0
    // - Row 2..4: smooth in-gamut ramps across [16..235]
    let (w, h) = (16_u32, 4_u32);
    let mut y_buf = vec![0_u16; (w * h) as usize];
    let mut u_buf = vec![128_u16; (w * h) as usize];
    let mut v_buf = vec![128_u16; (w * h) as usize];

    for x in 0..w {
        // Row 0: negative RGB inputs (BTB + heavy chroma)
        y_buf[x as usize] = 0;
        u_buf[x as usize] = if x % 2 == 0 { 16 } else { 240 };
        v_buf[x as usize] = if x % 2 == 0 { 240 } else { 16 };
        // Row 1: super-white WTW
        y_buf[(w + x) as usize] = 255;
        u_buf[(w + x) as usize] = 128;
        v_buf[(w + x) as usize] = 128;
        // Row 2: grey ramp 16..=235
        y_buf[(2 * w + x) as usize] = (16 + (x * 219) / (w - 1)) as u16;
        // Row 3: colored ramp
        y_buf[(3 * w + x) as usize] = (40 + (x * 160) / (w - 1)) as u16;
        u_buf[(3 * w + x) as usize] = (60 + (x * 130) / (w - 1)) as u16;
        v_buf[(3 * w + x) as usize] = (190 - (x * 120) / (w - 1)) as u16;
    }

    let frame = make_synthetic_frame(
        w,
        h,
        &y_buf,
        &u_buf,
        &v_buf,
        PlanarYuvFormat::Yuv444p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_MPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );
    let oracle = oracle_convert_frame(
        w,
        h,
        &y_buf,
        &u_buf,
        &v_buf,
        8,
        OracleSubsampling::Yuv444,
        OracleMatrix::Bt709,
        OracleRange::Limited,
        OracleChromaLoc::Left,
    );

    let vp = ViewportPixels::from_physical(0, 0, w as i32, h as i32, 1.0);
    let tf = ViewportTransform::new(w, h, (1, 1), None, vp, 1.0, [0.0, 0.0]);
    let clip = ClampedRect {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };

    for target_fmt in [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        let pixels = run_pass1_and_pass2_bgra8(
            gpu,
            &mut renderer,
            &frame,
            &tf,
            target_fmt,
            w,
            h,
            clip,
            SamplingMode::Nearest,
            [0.1, 0.1, 0.1, 1.0],
        );

        for (i, (got, exp)) in pixels.iter().zip(oracle.iter()).enumerate() {
            assert_eq!(got[3], 255, "{target_fmt:?} px {i} must emit alpha=255");
            for c in 0..3 {
                let exp_u8 = (exp[c].clamp(0.0, 1.0) * 255.0).round() as i32;
                let diff = (i32::from(got[c]) - exp_u8).abs();
                assert!(
                    diff <= 1,
                    "{target_fmt:?} px ({},{}) ch {c}: got={}, exp={exp_u8} (raw={:.4})",
                    i as u32 % w,
                    i as u32 / w,
                    got[c],
                    exp[c]
                );
            }
        }
    }
}

#[test]
fn pass2_partial_clip_rect_preserves_exact_pixel_alignment() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    let (w, h) = (160_u32, 120_u32);
    let y_buf: Vec<u16> = (0..(w * h))
        .map(|i| (((i % w) * 200 / w) + ((i / w) * 40 / h) + 16) as u16)
        .collect();
    let (cw, ch) = PlanarYuvFormat::Yuv420p8.chroma_dims(w, h);
    let u_buf: Vec<u16> = (0..(cw * ch)).map(|i| (64 + (i % 128)) as u16).collect();
    let v_buf: Vec<u16> = (0..(cw * ch)).map(|i| (192 - (i % 128)) as u16).collect();
    let frame = make_synthetic_frame(
        w,
        h,
        &y_buf,
        &u_buf,
        &v_buf,
        PlanarYuvFormat::Yuv420p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_MPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );

    let (tw, th) = (320_u32, 240_u32);
    let vp = ViewportPixels::from_physical(20, 10, 280, 220, 1.0);
    let tf = ViewportTransform::new(w, h, (1, 1), None, vp, 1.5, [7.0, -5.0]);

    let full_clip = ClampedRect {
        x: 20,
        y: 10,
        width: 280,
        height: 220,
    };
    let partial_clip = ClampedRect {
        x: 80,
        y: 50,
        width: 140,
        height: 110,
    };

    let full_img = run_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        &frame,
        &tf,
        wgpu::TextureFormat::Bgra8Unorm,
        tw,
        th,
        full_clip,
        SamplingMode::Bilinear,
        [0.08, 0.08, 0.1, 1.0],
    );
    let clipped_img = run_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        &frame,
        &tf,
        wgpu::TextureFormat::Bgra8Unorm,
        tw,
        th,
        partial_clip,
        SamplingMode::Bilinear,
        [0.08, 0.08, 0.1, 1.0],
    );

    for y in partial_clip.y..(partial_clip.y + partial_clip.height) {
        for x in partial_clip.x..(partial_clip.x + partial_clip.width) {
            let idx = (y * tw + x) as usize;
            assert_eq!(
                full_img[idx], clipped_img[idx],
                "partial clip shifted pixel at ({x},{y}): full={:?}, clipped={:?}",
                full_img[idx], clipped_img[idx]
            );
        }
    }
}

#[test]
fn pass2_probe_agrees_with_gpu_across_grid_at_hidpi_1_5_with_rotation_and_sar() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // Coordinate-encoded 4:2:0 frame (160x120 -> 80x60 chroma) so any 1-pixel offset
    // or chroma upsampling discrepancy causes immediate mismatch.
    let (w, h) = (160_u32, 120_u32);
    let (cw, ch) = PlanarYuvFormat::Yuv420p8.chroma_dims(w, h);
    let mut y_buf = vec![0_u16; (w * h) as usize];
    let mut u_buf = vec![0_u16; (cw * ch) as usize];
    let mut v_buf = vec![0_u16; (cw * ch) as usize];

    for y in 0..h {
        for x in 0..w {
            let val = 24 + ((x * 110) / (w - 1)) + ((y * 90) / (h - 1));
            y_buf[(y * w + x) as usize] = val as u16;
        }
    }
    for cy in 0..ch {
        for cx in 0..cw {
            u_buf[(cy * cw + cx) as usize] = (48 + (cx * 160) / (cw - 1)) as u16;
            v_buf[(cy * cw + cx) as usize] = (208 - (cy * 160) / (ch - 1)) as u16;
        }
    }

    // 90 deg CCW rotation (matches hdr_tags.mp4) + SAR 4:3
    let rot90_ccw = [0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30];
    let mut frame = make_synthetic_frame(
        w,
        h,
        &y_buf,
        &u_buf,
        &v_buf,
        PlanarYuvFormat::Yuv420p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_MPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );
    frame.sample_aspect_ratio = (4, 3);
    frame.display_matrix = Some(rot90_ccw);

    let resolved = resolve_color_params(&frame.color_info, ColorOverride::default());

    // Framebuffer size 480x360 at HiDPI pixels_per_point = 1.5 (320x240 logical points)
    let (tw, th) = (480_u32, 360_u32);
    let vp = ViewportPixels::from_points([14.0, 10.0], [306.0, 230.0], 1.5);
    // Zoom = 2.6 (> 2.0 -> triggers Auto Nearest) with non-zero pan
    let tf = ViewportTransform::new(w, h, (4, 3), Some(rot90_ccw), vp, 2.6, [17.5, -13.25]);
    let bg = [0.05_f32, 0.06, 0.08, 1.0];
    let bg_u8 = [
        (bg[0] * 255.0).round() as u8,
        (bg[1] * 255.0).round() as u8,
        (bg[2] * 255.0).round() as u8,
    ];

    let clip = ClampedRect {
        x: vp.left_px as u32,
        y: vp.top_px as u32,
        width: vp.width_px as u32,
        height: vp.height_px as u32,
    };

    let fb_img = run_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        &frame,
        &tf,
        wgpu::TextureFormat::Bgra8Unorm,
        tw,
        th,
        clip,
        SamplingMode::Auto,
        bg,
    );

    let mut checked_in_image = 0usize;
    let mut checked_bg = 0usize;

    // Sweep a grid of logical egui cursor points across the viewport at ppp = 1.5
    for gy in 0..32 {
        for gx in 0..40 {
            let pt_x = 15.2 + (gx as f32) * 7.1;
            let pt_y = 11.3 + (gy as f32) * 6.7;
            let fb = tf.screen_pt_to_framebuffer_pixel(pt_x, pt_y);
            if fb[0] < vp.left_px
                || fb[1] < vp.top_px
                || fb[0] >= vp.left_px + vp.width_px
                || fb[1] >= vp.top_px + vp.height_px
            {
                continue;
            }
            let gpu_px = fb_img[(fb[1] as u32 * tw + fb[0] as u32) as usize];
            match probe_pixel_at_screen_pt(&frame, &resolved, &tf, pt_x, pt_y) {
                Some(probe) => {
                    checked_in_image += 1;
                    for c in 0..3 {
                        let diff = (i32::from(gpu_px[c]) - i32::from(probe.rgb_u8[c])).abs();
                        assert!(
                            diff <= 1,
                            "probe/GPU mismatch at pt=({pt_x:.1},{pt_y:.1}) fb={fb:?} coded=({},{}) ch {c}: gpu={}, probe={}",
                            probe.coded_x,
                            probe.coded_y,
                            gpu_px[c],
                            probe.rgb_u8[c]
                        );
                    }
                    // Verify raw Y/Cb/Cr sample matches stored buffers directly
                    let raw = probe.raw_yuv.expect("expected raw YUV sample");
                    assert_eq!(raw.bit_depth, 8);
                    assert_eq!(
                        raw.y,
                        y_buf[(probe.coded_y * w + probe.coded_x) as usize]
                    );
                    assert_eq!(
                        raw.cb,
                        u_buf[(raw.chroma_y * cw + raw.chroma_x) as usize]
                    );
                    assert_eq!(
                        raw.cr,
                        v_buf[(raw.chroma_y * cw + raw.chroma_x) as usize]
                    );
                }
                None => {
                    checked_bg += 1;
                    for c in 0..3 {
                        assert!(
                            (i32::from(gpu_px[c]) - i32::from(bg_u8[c])).abs() <= 1,
                            "expected bg pixel at pt=({pt_x:.1},{pt_y:.1}) fb={fb:?}, got {gpu_px:?}"
                        );
                    }
                }
            }
        }
    }

    assert!(
        checked_in_image >= 200,
        "expected >=200 in-image probe checks, got {checked_in_image}"
    );
    // Also verify out-of-image background detection when zoomed out (fit mode)
    let tf_fit = ViewportTransform::new(w, h, (4, 3), Some(rot90_ccw), vp, 0.5, [0.0, 0.0]);
    let fb_fit = run_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        &frame,
        &tf_fit,
        wgpu::TextureFormat::Bgra8Unorm,
        tw,
        th,
        clip,
        SamplingMode::Nearest,
        bg,
    );
    let corner_pt = (16.0_f32, 12.0_f32);
    assert!(probe_pixel_at_screen_pt(&frame, &resolved, &tf_fit, corner_pt.0, corner_pt.1).is_none());
    let fb_c = tf_fit.screen_pt_to_framebuffer_pixel(corner_pt.0, corner_pt.1);
    let gpu_c = fb_fit[(fb_c[1] as u32 * tw + fb_c[0] as u32) as usize];
    for c in 0..3 {
        assert!((i32::from(gpu_c[c]) - i32::from(bg_u8[c])).abs() <= 1);
    }
    let _ = checked_bg;
}

#[test]
fn pass2_asymmetric_four_quadrant_rotation_sign_matches_ffmpeg_autorotate() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // Build a 160x120 4:4:4 full-range BT.709 asymmetric 4-quadrant image:
    //   TL = Red    (R~1, G~0, B~0) -> Y=54,  U=99,  V=255
    //   TR = Green  (R~0, G~1, B~0) -> Y=182, U=29,  V=18
    //   BL = Blue   (R~0, G~0, B~1) -> Y=18,  U=255, V=116
    //   BR = Yellow (R~1, G~1, B~0) -> Y=236, U=0,   V=145
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum QuadColor {
        Red,
        Green,
        Blue,
        Yellow,
    }
    let classify = |px: [u8; 4]| -> QuadColor {
        let (r, g, b) = (px[0], px[1], px[2]);
        if r > 180 && g > 180 && b < 80 {
            QuadColor::Yellow
        } else if r > 180 && g < 80 && b < 80 {
            QuadColor::Red
        } else if g > 180 && r < 80 && b < 80 {
            QuadColor::Green
        } else if b > 180 && r < 80 && g < 80 {
            QuadColor::Blue
        } else {
            panic!("ambiguous quadrant RGB: {px:?}");
        }
    };

    let (w, h) = (160_u32, 120_u32);
    let mut y_buf = vec![0_u16; (w * h) as usize];
    let mut u_buf = vec![0_u16; (w * h) as usize];
    let mut v_buf = vec![0_u16; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let (yv, uv, vv) = match (x < w / 2, y < h / 2) {
                (true, true) => (54_u16, 99_u16, 255_u16),   // TL: Red
                (false, true) => (182_u16, 29_u16, 18_u16),  // TR: Green
                (true, false) => (18_u16, 255_u16, 116_u16), // BL: Blue
                (false, false) => (236_u16, 0_u16, 145_u16), // BR: Yellow
            };
            let idx = (y * w + x) as usize;
            y_buf[idx] = yv;
            u_buf[idx] = uv;
            v_buf[idx] = vv;
        }
    }

    let dm = |a: i32, b: i32, c: i32, d: i32| -> [i32; 9] {
        [a * 65536, b * 65536, 0, c * 65536, d * 65536, 0, 0, 0, 1 << 30]
    };

    type RotationCase = (&'static str, Option<[i32; 9]>, [QuadColor; 4]);
    // Expected [TL, TR, BL, BR] after applying FFmpeg display matrix:
    let cases: &[RotationCase] = &[
        (
            "identity",
            None,
            [QuadColor::Red, QuadColor::Green, QuadColor::Blue, QuadColor::Yellow],
        ),
        (
            "90_ccw_hdr_tags",
            Some(dm(0, -1, 1, 0)),
            // 90 deg CCW: TR->TL (Green), BR->TR (Yellow), TL->BL (Red), BL->BR (Blue)
            [QuadColor::Green, QuadColor::Yellow, QuadColor::Red, QuadColor::Blue],
        ),
        (
            "180_deg",
            Some(dm(-1, 0, 0, -1)),
            [QuadColor::Yellow, QuadColor::Blue, QuadColor::Green, QuadColor::Red],
        ),
        (
            "270_ccw_90_cw",
            Some(dm(0, 1, -1, 0)),
            // 90 deg CW: BL->TL (Blue), TL->TR (Red), BR->BL (Yellow), TR->BR (Green)
            [QuadColor::Blue, QuadColor::Red, QuadColor::Yellow, QuadColor::Green],
        ),
        (
            "hflip",
            Some(dm(-1, 0, 0, 1)),
            [QuadColor::Green, QuadColor::Red, QuadColor::Yellow, QuadColor::Blue],
        ),
        (
            "vflip",
            Some(dm(1, 0, 0, -1)),
            [QuadColor::Blue, QuadColor::Yellow, QuadColor::Red, QuadColor::Green],
        ),
    ];

    let (tw, th) = (240_u32, 240_u32);
    let vp = ViewportPixels::from_physical(0, 0, tw as i32, th as i32, 1.0);
    let clip = ClampedRect {
        x: 0,
        y: 0,
        width: tw,
        height: th,
    };

    for &(name, matrix, expected_quads) in cases {
        let mut frame = make_synthetic_frame(
            w,
            h,
            &y_buf,
            &u_buf,
            &v_buf,
            PlanarYuvFormat::Yuv444p8,
            ffi::AVCOL_SPC_BT709,
            ffi::AVCOL_RANGE_JPEG,
            ffi::AVCHROMA_LOC_LEFT,
        );
        frame.display_matrix = matrix;

        let tf = ViewportTransform::new(w, h, (1, 1), matrix, vp, 1.0, [0.0, 0.0]);
        let img = run_pass1_and_pass2_bgra8(
            gpu,
            &mut renderer,
            &frame,
            &tf,
            wgpu::TextureFormat::Bgra8Unorm,
            tw,
            th,
            clip,
            SamplingMode::Nearest,
            [0.0, 0.0, 0.0, 1.0],
        );

        // Sample the center of each quadrant of the centered oriented frame
        let sample = |dx: i32, dy: i32| -> QuadColor {
            let sx = ((tw as i32) / 2 + dx) as u32;
            let sy = ((th as i32) / 2 + dy) as u32;
            classify(img[(sy * tw + sx) as usize])
        };
        let got = [
            sample(-30, -30), // TL
            sample(30, -30),  // TR
            sample(-30, 30),  // BL
            sample(30, 30),   // BR
        ];
        assert_eq!(
            got, expected_quads,
            "rotation case `{name}` quadrant mismatch: got={got:?}, expected={expected_quads:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Stage 6: End-to-End Real Milestone 1 Corpus Smoke Tests
// ---------------------------------------------------------------------------

fn corpus_path(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("test_corpus")
        .join(name);
    assert!(
        p.is_file(),
        "missing corpus fixture `{}` — run scripts/gen-corpus.ps1 first",
        p.display()
    );
    p
}

fn decode_frame_zero(clip_name: &str) -> std::sync::Arc<DecodedFrame> {
    let worker = DecoderWorker::spawn(corpus_path(clip_name))
        .unwrap_or_else(|e| panic!("failed to open {clip_name}: {e:#}"));
    worker.submit_seek(SeekTarget::FrameIndex(0), 1);
    match worker.recv_epoch(1).unwrap() {
        EpochResult::Frame(f) => f,
        other => panic!("{clip_name}: expected Frame 0, got {other:?}"),
    }
}

#[test]
fn corpus_end_to_end_pass1_and_pass2_smoke_and_hdr_autorotate() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // 1. yuv420p10le.mp4 (10-bit 4:2:0, 162x120 -> odd chroma width 81)
    {
        let frame = decode_frame_zero("yuv420p10le.mp4");
        assert_eq!((frame.width, frame.height), (162, 120));
        let resolved = resolve_color_params(&frame.color_info, ColorOverride::default());
        assert_eq!(resolved.matrix, ColorMatrix::Bt709);
        assert_eq!(resolved.range, ColorRange::Limited);

        let p1 = run_pass1_and_readback(gpu, &mut renderer, &frame, ColorOverride::default(), 1);
        assert!(p1.iter().all(|px| px.iter().all(|c| c.is_finite())));

        let vp = ViewportPixels::from_physical(0, 0, frame.width as i32, frame.height as i32, 1.0);
        let tf = ViewportTransform::new(frame.width, frame.height, frame.sample_aspect_ratio, frame.display_matrix, vp, 1.0, [0.0, 0.0]);
        let clip = ClampedRect { x: 0, y: 0, width: frame.width, height: frame.height };
        let p2 = run_pass1_and_pass2_bgra8(
            gpu, &mut renderer, &frame, &tf, wgpu::TextureFormat::Bgra8Unorm,
            frame.width, frame.height, clip, SamplingMode::Nearest, [0.0, 0.0, 0.0, 1.0],
        );

        for y in (0..frame.height).step_by(11) {
            for x in (0..frame.width).step_by(13) {
                let gpu_px = p2[(y * frame.width + x) as usize];
                let probe = probe_coded_pixel(&frame, &resolved, x, y).unwrap();
                for c in 0..3 {
                    assert!(
                        (i32::from(gpu_px[c]) - i32::from(probe.rgb_u8[c])).abs() <= 1,
                        "yuv420p10le.mp4 ({x},{y}) ch {c}: gpu={}, probe={}",
                        gpu_px[c], probe.rgb_u8[c]
                    );
                }
            }
        }
    }

    // 2. mjpeg_odd_161x121.mov (odd 161x121 yuvj420p full-range, chroma 81x61)
    {
        let frame = decode_frame_zero("mjpeg_odd_161x121.mov");
        assert_eq!((frame.width, frame.height), (161, 121));
        let resolved = resolve_color_params(&frame.color_info, ColorOverride::default());
        assert_eq!(resolved.range, ColorRange::Full);

        let vp = ViewportPixels::from_physical(0, 0, frame.width as i32, frame.height as i32, 1.0);
        let tf = ViewportTransform::new(frame.width, frame.height, frame.sample_aspect_ratio, frame.display_matrix, vp, 1.0, [0.0, 0.0]);
        let clip = ClampedRect { x: 0, y: 0, width: frame.width, height: frame.height };
        let p2 = run_pass1_and_pass2_bgra8(
            gpu, &mut renderer, &frame, &tf, wgpu::TextureFormat::Bgra8UnormSrgb,
            frame.width, frame.height, clip, SamplingMode::Nearest, [0.0, 0.0, 0.0, 1.0],
        );

        // Verify corners including odd rightmost/bottommost pixels (160, 120)
        for &(x, y) in &[(0, 0), (160, 0), (0, 120), (160, 120), (80, 60)] {
            let gpu_px = p2[(y * frame.width + x) as usize];
            let probe = probe_coded_pixel(&frame, &resolved, x, y).unwrap();
            for c in 0..3 {
                assert!(
                    (i32::from(gpu_px[c]) - i32::from(probe.rgb_u8[c])).abs() <= 1,
                    "mjpeg_odd_161x121.mov ({x},{y}) ch {c}: gpu={}, probe={}",
                    gpu_px[c], probe.rgb_u8[c]
                );
            }
        }
    }

    // 3. hdr_tags.mp4 (HEVC 10-bit BT.2020-NCL + PQ HDR + 90 deg CCW display matrix)
    {
        let frame = decode_frame_zero("hdr_tags.mp4");
        assert_eq!((frame.width, frame.height), (160, 120));
        let resolved = resolve_color_params(&frame.color_info, ColorOverride::default());
        assert_eq!(resolved.matrix, ColorMatrix::Bt2020Ncl);
        assert!(resolved.is_hdr_transfer, "hdr_tags.mp4 must trigger HDR banner flag");
        assert!(frame.display_matrix.is_some(), "hdr_tags.mp4 must carry display_matrix");

        // Confirm hdr_tags.mp4 genuinely has asymmetric content across its 4 coded quadrants
        let quad_mean = |x0: u32, x1: u32, y0: u32, y1: u32| -> [f64; 3] {
            let mut sum = [0.0_f64; 3];
            let mut n = 0.0_f64;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = probe_coded_pixel(&frame, &resolved, x, y).unwrap();
                    for c in 0..3 {
                        sum[c] += f64::from(p.rgb_u8[c]);
                    }
                    n += 1.0;
                }
            }
            [sum[0] / n, sum[1] / n, sum[2] / n]
        };
        let q_tl = quad_mean(0, 80, 0, 60);
        let q_tr = quad_mean(80, 160, 0, 60);
        let q_bl = quad_mean(0, 80, 60, 120);
        let q_br = quad_mean(80, 160, 60, 120);
        let l1 = |a: [f64; 3], b: [f64; 3]| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs();
        assert!(
            l1(q_tl, q_tr) > 10.0 && l1(q_tl, q_bl) > 10.0 && l1(q_tr, q_br) > 10.0,
            "hdr_tags.mp4 coded quadrants are unexpectedly symmetric: TL={q_tl:?}, TR={q_tr:?}, BL={q_bl:?}, BR={q_br:?}"
        );

        // Render into exact transposed portrait dimensions 120x160 matching FFmpeg `transpose=cclock`
        let (dw, dh) = (120_u32, 160_u32);
        let vp = ViewportPixels::from_physical(0, 0, dw as i32, dh as i32, 1.0);
        let tf = ViewportTransform::new(
            frame.width,
            frame.height,
            frame.sample_aspect_ratio,
            frame.display_matrix,
            vp,
            1.0,
            [0.0, 0.0],
        );
        assert!((tf.display_width - 120.0).abs() < 1e-6);
        assert!((tf.display_height - 160.0).abs() < 1e-6);

        let clip = ClampedRect { x: 0, y: 0, width: dw, height: dh };
        let portrait = run_pass1_and_pass2_bgra8(
            gpu, &mut renderer, &frame, &tf, wgpu::TextureFormat::Bgra8Unorm,
            dw, dh, clip, SamplingMode::Nearest, [0.0, 0.0, 0.0, 1.0],
        );

        // Verify portrait pixel (dx, dy) matches coded pixel (x_c = 159 - dy, y_c = dx) (exact 90 deg CCW)
        for dy in (0..dh).step_by(7) {
            for dx in (0..dw).step_by(7) {
                let gpu_px = portrait[(dy * dw + dx) as usize];
                let coded_x = (frame.width - 1) - dy;
                let coded_y = dx;
                let expected = probe_coded_pixel(&frame, &resolved, coded_x, coded_y).unwrap();
                for c in 0..3 {
                    assert!(
                        (i32::from(gpu_px[c]) - i32::from(expected.rgb_u8[c])).abs() <= 1,
                        "hdr_tags.mp4 autorotate mismatch at display ({dx},{dy}) -> coded ({coded_x},{coded_y}) ch {c}: gpu={}, expected={}",
                        gpu_px[c], expected.rgb_u8[c]
                    );
                }
            }
        }
    }

    // 4. still_rgb24.png (swscale RGBA8 fallback path + computed .a luma)
    {
        let frame = decode_frame_zero("still_rgb24.png");
        assert!(matches!(
            &frame.planes,
            FramePlanes::Rgba8Fallback { swscale_used: true, .. }
        ));
        let resolved = resolve_color_params(&frame.color_info, ColorOverride::default());

        let p1 = run_pass1_and_readback(gpu, &mut renderer, &frame, ColorOverride::default(), 1);
        assert!(p1.iter().all(|px| px.iter().all(|c| c.is_finite())));

        let vp = ViewportPixels::from_physical(0, 0, frame.width as i32, frame.height as i32, 1.0);
        let tf = ViewportTransform::new(frame.width, frame.height, frame.sample_aspect_ratio, frame.display_matrix, vp, 1.0, [0.0, 0.0]);
        let clip = ClampedRect { x: 0, y: 0, width: frame.width, height: frame.height };
        let p2 = run_pass1_and_pass2_bgra8(
            gpu, &mut renderer, &frame, &tf, wgpu::TextureFormat::Bgra8Unorm,
            frame.width, frame.height, clip, SamplingMode::Nearest, [0.0, 0.0, 0.0, 1.0],
        );

        let probe = probe_coded_pixel(&frame, &resolved, 40, 60).unwrap();
        assert!(probe.raw_yuv.is_none());
        let gpu_px = p2[(60 * frame.width + 40) as usize];
        for c in 0..3 {
            assert!((i32::from(gpu_px[c]) - i32::from(probe.rgb_u8[c])).abs() <= 1);
        }
        let p1_luma = p1[(60 * frame.width + 40) as usize][3];
        assert!((p1_luma - probe.luma_norm).abs() < 2e-3);
    }
}

// ---------------------------------------------------------------------------
// Milestone 3 Stage 2: Dual-Stream Pass 2 Comparison Modes & Accuracy Tests
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_dual_pass1_and_pass2_bgra8(
    gpu: &HeadlessGpu,
    renderer: &mut RendererResources,
    frame_a: Option<(&DecodedFrame, StreamColorConfig)>,
    frame_b: Option<(&DecodedFrame, StreamColorConfig)>,
    transform: &DualViewportTransform,
    params: &ComposeParams,
    target_format: wgpu::TextureFormat,
    target_w: u32,
    target_h: u32,
    clip: ClampedRect,
) -> Vec<[u8; 4]> {
    let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    renderer.ensure_compose_pipeline(&gpu.device, target_format);

    let target_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test_dual_pass2_target"),
        size: wgpu::Extent3d {
            width: target_w,
            height: target_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: target_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_dual_pass1_pass2_encoder"),
        });

    match frame_a {
        Some((fa, cfg_a)) => {
            renderer
                .prepare_stream(&gpu.device, &gpu.queue, &mut encoder, StreamId::A, fa, cfg_a)
                .expect("prepare_stream A failed");
        }
        None => renderer.clear_stream(&gpu.device, StreamId::A),
    }
    match frame_b {
        Some((fb, cfg_b)) => {
            renderer
                .prepare_stream(&gpu.device, &gpu.queue, &mut encoder, StreamId::B, fb, cfg_b)
                .expect("prepare_stream B failed");
        }
        None => renderer.clear_stream(&gpu.device, StreamId::B),
    }

    renderer.update_dual_compose_uniforms(&gpu.queue, transform, target_format, params);

    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("test_dual_pass2_compose"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        renderer.paint_compose(&mut rpass, target_format, clip);
    }

    let unpadded_bpr = target_w * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback_dual_bgra8_staging"),
        size: u64::from(padded_bpr) * u64::from(target_h),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(target_h),
            },
        },
        wgpu::Extent3d {
            width: target_w,
            height: target_h,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv().unwrap().expect("map_async failed");

    let data = slice.get_mapped_range().expect("get_mapped_range failed");
    let mut out = Vec::with_capacity((target_w * target_h) as usize);
    for y in 0..target_h {
        let row_start = (y * padded_bpr) as usize;
        for x in 0..target_w {
            let off = row_start + (x * 4) as usize;
            out.push([data[off + 2], data[off + 1], data[off], data[off + 3]]);
        }
    }
    drop(data);
    staging.unmap();

    let err = pollster::block_on(scope.pop());
    assert!(
        err.is_none(),
        "wgpu validation error in Dual Pass 2 on {}: {err:?}",
        gpu.adapter_label
    );
    out
}

fn make_solid_yuv444_8(w: u32, h: u32, y_v: u16, u_v: u16, v_v: u16) -> DecodedFrame {
    let n = (w * h) as usize;
    make_synthetic_frame(
        w,
        h,
        &vec![y_v; n],
        &vec![u_v; n],
        &vec![v_v; n],
        PlanarYuvFormat::Yuv444p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_JPEG,
        ffi::AVCHROMA_LOC_LEFT,
    )
}

#[test]
fn pass2_split_wipe_boundary_and_side_by_side() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // Distinct solid frames: A = reddish (Y=80, U=90, V=220), B = cyanish (Y=180, U=210, V=40)
    let (w, h) = (64_u32, 32_u32);
    let fa = make_solid_yuv444_8(w, h, 80, 90, 220);
    let fb = make_solid_yuv444_8(w, h, 180, 210, 40);
    let ra = resolve_color_params_for_frame(&fa, ColorOverride::default());
    let rb = resolve_color_params_for_frame(&fb, ColorOverride::default());
    let exp_a = probe_coded_pixel(&fa, &ra, 0, 0).unwrap().rgb_u8;
    let exp_b = probe_coded_pixel(&fb, &rb, 0, 0).unwrap().rgb_u8;
    assert!((i32::from(exp_a[0]) - i32::from(exp_b[0])).abs() > 80);

    let cfg = StreamColorConfig {
        override_cfg: ColorOverride::default(),
        version: 1,
    };

    // 1. Split Wipe across 0.25, 0.5, 0.75 on both Unorm and Srgb targets
    let vp = ViewportPixels::from_physical(0, 0, w as i32, h as i32, 1.0);
    let dual = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fa)),
        Some(FrameGeometry::from_frame(&fb)),
        vp,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let clip = ClampedRect {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };

    for target_fmt in [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        for &split in &[0.25_f32, 0.5, 0.75] {
            let params = ComposeParams {
                mode: ComposeShaderMode::SplitWipe,
                sampling: SamplingMode::Nearest,
                split_pos: split,
                ..Default::default()
            };
            let img = run_dual_pass1_and_pass2_bgra8(
                gpu,
                &mut renderer,
                Some((&fa, cfg)),
                Some((&fb, cfg)),
                &dual,
                &params,
                target_fmt,
                w,
                h,
                clip,
            );
            let split_x = (split * (w as f32)) as u32;
            for x in 0..w {
                let px = img[(16 * w + x) as usize];
                assert_eq!(px[3], 255, "alpha must always be 255");
                let expected = if x < split_x { exp_a } else { exp_b };
                for c in 0..3 {
                    assert!(
                        (i32::from(px[c]) - i32::from(expected[c])).abs() <= 1,
                        "SplitWipe {target_fmt:?} split={split} x={x} ch {c}: got={}, exp={}",
                        px[c],
                        expected[c]
                    );
                }
            }
        }
    }

    // 2. Side-by-Side (single quad) with synchronized non-zero pan & zoom
    let (tw, th) = (128_u32, 48_u32);
    let vp_sbs = ViewportPixels::from_physical(0, 0, tw as i32, th as i32, 1.0);
    let dual_sbs = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fa)),
        Some(FrameGeometry::from_frame(&fb)),
        vp_sbs,
        DualLayout::SideBySide,
        1.0,
        [4.0, -2.0],
    );
    let params_sbs = ComposeParams {
        mode: ComposeShaderMode::SideBySide,
        sampling: SamplingMode::Nearest,
        bg_color: [0.05, 0.05, 0.05, 1.0],
        ..Default::default()
    };
    let sbs_img = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual_sbs,
        &params_sbs,
        wgpu::TextureFormat::Bgra8Unorm,
        tw,
        th,
        ClampedRect {
            x: 0,
            y: 0,
            width: tw,
            height: th,
        },
    );

    // Left half center (32 + 4 = 36, 24 - 2 = 22) shows A; right half center (96 + 4 = 100, 22) shows B
    let left_px = sbs_img[(22 * tw + 36) as usize];
    let right_px = sbs_img[(22 * tw + 100) as usize];
    for c in 0..3 {
        assert!((i32::from(left_px[c]) - i32::from(exp_a[c])).abs() <= 1);
        assert!((i32::from(right_px[c]) - i32::from(exp_b[c])).abs() <= 1);
    }

    // Dual probe hovering left half reads BOTH A and B!
    let probe = probe_dual_at_screen_pt(
        Some((&fa, &ra)),
        Some((&fb, &rb)),
        &dual_sbs,
        36.2,
        22.2,
    );
    assert!(probe.a.is_some() && probe.b.is_some() && probe.delta.is_some());
    assert_eq!(probe.a.unwrap().rgb_u8, exp_a);
    assert_eq!(probe.b.unwrap().rgb_u8, exp_b);
}

#[test]
fn pass2_diff_boost_threshold_binary_heatmap_and_plane_true_luma_diff() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // 4x1 full-range 4:4:4 frames testing:
    //   px 0: identical (Y=100, U=128, V=128)
    //   px 1: small delta (+4 Y -> 4/255 = 0.01569)
    //   px 2: medium delta (+20 Y -> 20/255 = 0.07843)
    //   px 3: CHROMA-ONLY change (same Y=128, U=128->40, V=128->220)
    let fa = make_synthetic_frame(
        4,
        1,
        &[100, 100, 100, 128],
        &[128, 128, 128, 128],
        &[128, 128, 128, 128],
        PlanarYuvFormat::Yuv444p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_JPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );
    let fb = make_synthetic_frame(
        4,
        1,
        &[100, 104, 120, 128],
        &[128, 128, 128, 40],
        &[128, 128, 128, 220],
        PlanarYuvFormat::Yuv444p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_JPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );
    let cfg = StreamColorConfig {
        override_cfg: ColorOverride::default(),
        version: 1,
    };
    let vp = ViewportPixels::from_physical(0, 0, 4, 1, 1.0);
    let dual = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fa)),
        Some(FrameGeometry::from_frame(&fb)),
        vp,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let clip = ClampedRect {
        x: 0,
        y: 0,
        width: 4,
        height: 1,
    };

    // 1. RGB Diff at 8x boost, threshold = 0
    let rgb_diff_8x = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual,
        &ComposeParams {
            mode: ComposeShaderMode::Diff,
            diff_boost: 8.0,
            diff_threshold: 0.0,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        4,
        1,
        clip,
    );
    // px 0: identical -> (0, 0, 0)
    assert_eq!([rgb_diff_8x[0][0], rgb_diff_8x[0][1], rgb_diff_8x[0][2]], [0, 0, 0]);
    // px 1: delta 4/255 * 8 = 32/255
    for c in 0..3 {
        assert!((i32::from(rgb_diff_8x[1][c]) - 32).abs() <= 1, "px1 ch {c}: {:?}", rgb_diff_8x[1]);
    }
    // px 2: delta 20/255 * 8 = 160/255
    for c in 0..3 {
        assert!((i32::from(rgb_diff_8x[2][c]) - 160).abs() <= 1, "px2 ch {c}: {:?}", rgb_diff_8x[2]);
    }
    // px 3: chroma-only change MUST show strong RGB Diff!
    assert!(
        rgb_diff_8x[3][0] > 200 && rgb_diff_8x[3][2] > 200,
        "chroma-only change must appear in RGB Diff: {:?}",
        rgb_diff_8x[3]
    );

    // 2. RGB Diff with threshold = 10/255 (clamps px 1 delta=4 to 0, keeps px 2 delta=20*8=160)
    let rgb_diff_thresh = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual,
        &ComposeParams {
            mode: ComposeShaderMode::Diff,
            diff_boost: 8.0,
            diff_threshold: 10.0 / 255.0,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        4,
        1,
        clip,
    );
    assert_eq!([rgb_diff_thresh[1][0], rgb_diff_thresh[1][1], rgb_diff_thresh[1][2]], [0, 0, 0]);
    for &ch in rgb_diff_thresh[2].iter().take(3) {
        assert!((i32::from(ch) - 160).abs() <= 1);
    }

    // 3. Binary & Heatmap visualization modes
    let rgb_bin = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual,
        &ComposeParams {
            mode: ComposeShaderMode::Diff,
            diff_vis_mode: DiffVisualMode::Binary,
            diff_threshold: 10.0 / 255.0,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        4,
        1,
        clip,
    );
    assert_eq!(rgb_bin[0][0], 0);
    assert_eq!(rgb_bin[1][0], 0);
    assert_eq!(rgb_bin[2], [255, 255, 255, 255]);
    assert_eq!(rgb_bin[3], [255, 255, 255, 255]);

    let rgb_heat = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual,
        &ComposeParams {
            mode: ComposeShaderMode::Diff,
            diff_vis_mode: DiffVisualMode::Heatmap,
            diff_boost: 8.0,
            diff_threshold: 10.0 / 255.0,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        4,
        1,
        clip,
    );
    assert_eq!([rgb_heat[0][0], rgb_heat[0][1], rgb_heat[0][2]], [0, 0, 0]);
    assert_eq!([rgb_heat[1][0], rgb_heat[1][1], rgb_heat[1][2]], [0, 0, 0]);
    assert!(rgb_heat[2][0] > 0 || rgb_heat[2][1] > 0 || rgb_heat[2][2] > 0);

    // 4. Plane-True Luma Diff at 16x boost:
    //    px 3 (chroma-only change!) MUST be strictly (0, 0, 0) even at 16x boost!
    let luma_diff = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual,
        &ComposeParams {
            mode: ComposeShaderMode::LumaDiff,
            diff_boost: 16.0,
            diff_threshold: 0.0,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        4,
        1,
        clip,
    );
    assert_eq!([luma_diff[0][0], luma_diff[0][1], luma_diff[0][2]], [0, 0, 0]);
    // px 1: 4/255 * 16 = 64/255
    for c in 0..3 {
        assert!((i32::from(luma_diff[1][c]) - 64).abs() <= 1, "luma px1: {:?}", luma_diff[1]);
    }
    // px 2: 20/255 * 16 = 320/255 -> clamped to 255
    assert_eq!(luma_diff[2], [255, 255, 255, 255]);
    // px 3: chroma-only change -> STRICTLY ZERO luma diff!
    assert_eq!(
        [luma_diff[3][0], luma_diff[3][1], luma_diff[3][2]],
        [0, 0, 0],
        "Plane-true Luma Diff MUST ignore chroma-only changes even at 16x boost: {:?}",
        luma_diff[3]
    );
}

#[test]
fn pass2_onion_skin_flicker_and_oob_hatch_pattern() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // Solid grey A (Y=60 -> 60/255) and solid grey B (Y=200 -> 200/255)
    let (w, h) = (32_u32, 32_u32);
    let fa = make_solid_yuv444_8(w, h, 60, 128, 128);
    let fb = make_solid_yuv444_8(w, h, 200, 128, 128);
    let cfg = StreamColorConfig {
        override_cfg: ColorOverride::default(),
        version: 1,
    };
    let vp = ViewportPixels::from_physical(0, 0, w as i32, h as i32, 1.0);
    let dual = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fa)),
        Some(FrameGeometry::from_frame(&fb)),
        vp,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let clip = ClampedRect {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };

    // 1. Onion Skin: 0.0 -> 60, 0.5 -> 130, 1.0 -> 200 (tested on both Unorm and Srgb)
    for target_fmt in [
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Bgra8UnormSrgb,
    ] {
        for &(opacity, expected) in &[(0.0_f32, 60_i32), (0.5, 130), (1.0, 200)] {
            let img = run_dual_pass1_and_pass2_bgra8(
                gpu,
                &mut renderer,
                Some((&fa, cfg)),
                Some((&fb, cfg)),
                &dual,
                &ComposeParams {
                    mode: ComposeShaderMode::OnionSkin,
                    onion_opacity: opacity,
                    ..Default::default()
                },
                target_fmt,
                w,
                h,
                clip,
            );
            let px = img[(16 * w + 16) as usize];
            assert_eq!(px[3], 255);
            for &ch in px.iter().take(3) {
                assert!(
                    (i32::from(ch) - expected).abs() <= 1,
                    "OnionSkin {target_fmt:?} opacity={opacity}: got={ch}, exp={expected}",
                );
            }
        }
    }

    // 2. Flicker (SingleA vs SingleB) must trigger ZERO extra Pass 1 runs or uploads
    let p1_a_before = renderer.pass1_runs(StreamId::A);
    let p1_b_before = renderer.pass1_runs(StreamId::B);
    let flick_a = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual,
        &ComposeParams {
            mode: ComposeShaderMode::SingleA,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        w,
        h,
        clip,
    );
    let flick_b = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual,
        &ComposeParams {
            mode: ComposeShaderMode::SingleB,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        w,
        h,
        clip,
    );
    assert_eq!(renderer.pass1_runs(StreamId::A), p1_a_before);
    assert_eq!(renderer.pass1_runs(StreamId::B), p1_b_before);
    assert!((i32::from(flick_a[0][0]) - 60).abs() <= 1);
    assert!((i32::from(flick_b[0][0]) - 200).abs() <= 1);

    // 3. OutOfBounds hatch pattern in Diff / LumaDiff / OnionSkin, while SplitWipe keeps held frame
    for mode in [
        ComposeShaderMode::Diff,
        ComposeShaderMode::LumaDiff,
        ComposeShaderMode::OnionSkin,
    ] {
        let img = run_dual_pass1_and_pass2_bgra8(
            gpu,
            &mut renderer,
            Some((&fa, cfg)),
            Some((&fb, cfg)),
            &dual,
            &ComposeParams {
                mode,
                b_out_of_bounds: true,
                ..Default::default()
            },
            wgpu::TextureFormat::Bgra8Unorm,
            w,
            h,
            clip,
        );
        // Hatch alternates two distinct stripe colors across horizontal pixels
        let mut distinct = std::collections::BTreeSet::new();
        for x in 0..16 {
            distinct.insert(img[x as usize]);
        }
        assert_eq!(
            distinct.len(),
            2,
            "OOB hatch in {mode:?} must render two alternating stripe colors, got {distinct:?}"
        );
    }

    // SplitWipe with b_out_of_bounds=true MUST still render held clamped frame B on right half
    let split_oob = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg)),
        Some((&fb, cfg)),
        &dual,
        &ComposeParams {
            mode: ComposeShaderMode::SplitWipe,
            split_pos: 0.5,
            b_out_of_bounds: true,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        w,
        h,
        clip,
    );
    assert!((i32::from(split_oob[8][0]) - 60).abs() <= 1);
    assert!((i32::from(split_oob[24][0]) - 200).abs() <= 1);
}

#[test]
fn pass2_mismatched_resolution_alignment_uv_bounds_and_dual_probe() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);
    let cfg = StreamColorConfig {
        override_cfg: ColorOverride::default(),
        version: 1,
    };

    // 1. 160x120 vs 320x240 with identical 4-quadrant luma pattern -> Diff == 0 everywhere!
    let make_quad_frame = |w: u32, h: u32| -> DecodedFrame {
        let mut y = vec![0_u16; (w * h) as usize];
        for py in 0..h {
            for px in 0..w {
                y[(py * w + px) as usize] = match (px < w / 2, py < h / 2) {
                    (true, true) => 40,
                    (false, true) => 110,
                    (true, false) => 170,
                    (false, false) => 230,
                };
            }
        }
        make_synthetic_frame(
            w,
            h,
            &y,
            &vec![128; (w * h) as usize],
            &vec![128; (w * h) as usize],
            PlanarYuvFormat::Yuv444p8,
            ffi::AVCOL_SPC_BT709,
            ffi::AVCOL_RANGE_JPEG,
            ffi::AVCHROMA_LOC_LEFT,
        )
    };
    let fa_small = make_quad_frame(160, 120);
    let fb_large = make_quad_frame(320, 240);
    let vp_320 = ViewportPixels::from_physical(0, 0, 320, 240, 1.0);
    let dual_320 = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fa_small)),
        Some(FrameGeometry::from_frame(&fb_large)),
        vp_320,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    assert!(dual_320.has_resolution_mismatch());

    let diff_img = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa_small, cfg)),
        Some((&fb_large, cfg)),
        &dual_320,
        &ComposeParams {
            mode: ComposeShaderMode::Diff,
            diff_boost: 16.0,
            sampling: SamplingMode::Auto, // defaults to Nearest at 1x in Diff mode!
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        320,
        240,
        ClampedRect {
            x: 0,
            y: 0,
            width: 320,
            height: 240,
        },
    );
    for (i, px) in diff_img.iter().enumerate() {
        assert_eq!(
            [px[0], px[1], px[2]],
            [0, 0, 0],
            "160x120 vs 320x240 Diff must be 0 at pixel ({},{}): {px:?}",
            i as u32 % 320,
            i as u32 / 320
        );
    }

    // 2. Odd mismatch 161x121 vs 162x120:
    //    - Interior [0..161) x [0..120) shares identical white pixels -> Diff == 0 (no 0.5px blur!)
    //    - Rightmost col x=161 and bottom row y=120 are non-overlapping strips -> NEVER smeared,
    //      rendered with non-overlap hatch in Diff/LumaDiff and blended against bg_color in OnionSkin!
    let fa_odd = make_solid_yuv444_8(161, 121, 220, 128, 128);
    let fb_even = make_solid_yuv444_8(162, 120, 220, 128, 128);
    let vp_odd = ViewportPixels::from_physical(0, 0, 162, 121, 1.0);
    let dual_odd = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fa_odd)),
        Some(FrameGeometry::from_frame(&fb_even)),
        vp_odd,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let bg = [0.0, 0.0, 0.0, 1.0];
    let diff_odd = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa_odd, cfg)),
        Some((&fb_even, cfg)),
        &dual_odd,
        &ComposeParams {
            mode: ComposeShaderMode::Diff,
            diff_boost: 16.0,
            bg_color: bg,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        162,
        121,
        ClampedRect {
            x: 0,
            y: 0,
            width: 162,
            height: 121,
        },
    );
    // Overlap pixel (80, 60) -> exact 0
    assert_eq!(diff_odd[(60 * 162 + 80) as usize], [0, 0, 0, 255]);
    // Non-overlapping rightmost col (161, 60) -> non-overlap hatch (non-black, NOT smeared 0 diff!)
    let strip_px = diff_odd[(60 * 162 + 161) as usize];
    assert!(
        strip_px[0] > 10 && strip_px[2] > 10,
        "non-overlapping strip in Diff must not smear clamped border texels: {strip_px:?}"
    );
    // Corner (161, 120) -> outside both -> bg_color (0, 0, 0)
    assert_eq!(diff_odd[(120 * 162 + 161) as usize], [0, 0, 0, 255]);

    // OnionSkin on non-overlapping strip x=161 must blend B (220) with bg (0) -> ~110 (NOT 220 from smeared A!)
    let onion_odd = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa_odd, cfg)),
        Some((&fb_even, cfg)),
        &dual_odd,
        &ComposeParams {
            mode: ComposeShaderMode::OnionSkin,
            onion_opacity: 0.5,
            bg_color: bg,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        162,
        121,
        ClampedRect {
            x: 0,
            y: 0,
            width: 162,
            height: 121,
        },
    );
    let overlap_onion = onion_odd[(60 * 162 + 80) as usize];
    let strip_onion = onion_odd[(60 * 162 + 161) as usize];
    assert!((i32::from(overlap_onion[0]) - 220).abs() <= 1);
    assert!(
        (i32::from(strip_onion[0]) - 110).abs() <= 2,
        "OnionSkin non-overlap strip smeared clamped A instead of blending with bg: {strip_onion:?}"
    );
}

#[test]
fn pass2_same_frame_zero_diff_8v10_and_rot90_vs_pretransposed() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);
    let cfg = StreamColorConfig {
        override_cfg: ColorOverride::default(),
        version: 1,
    };

    // 1. Same frame on A and B -> Diff == 0 and LumaDiff == 0 even with zoom/pan offset
    let f = decode_frame_zero("h264_bframes_elst.mp4");
    let vp_same = ViewportPixels::from_physical(0, 0, 200, 150, 1.0);
    let dual_same = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&f)),
        Some(FrameGeometry::from_frame(&f)),
        vp_same,
        DualLayout::Overlay,
        1.75,
        [13.5, -7.25],
    );
    for mode in [ComposeShaderMode::Diff, ComposeShaderMode::LumaDiff] {
        let img = run_dual_pass1_and_pass2_bgra8(
            gpu,
            &mut renderer,
            Some((&f, cfg)),
            Some((&f, cfg)),
            &dual_same,
            &ComposeParams {
                mode,
                diff_boost: 16.0,
                bg_color: [0.0, 0.0, 0.0, 1.0],
                ..Default::default()
            },
            wgpu::TextureFormat::Bgra8Unorm,
            200,
            150,
            ClampedRect {
                x: 0,
                y: 0,
                width: 200,
                height: 150,
            },
        );
        for (i, px) in img.iter().enumerate() {
            assert_eq!(
                [px[0], px[1], px[2]],
                [0, 0, 0],
                "same-frame {mode:?} non-zero at px {i}: {px:?}"
            );
        }
    }

    // 2. 8-bit vs 10-bit promoted frame (Y<<2, U<<2, V<<2) -> Diff <= 1 LSB at 8-bit (1x boost)
    let (w, h) = (32_u32, 16_u32);
    let mut y8 = vec![0_u16; (w * h) as usize];
    let mut u8v = vec![0_u16; (w * h) as usize];
    let mut v8v = vec![0_u16; (w * h) as usize];
    for py in 0..h {
        for px in 0..w {
            let idx = (py * w + px) as usize;
            y8[idx] = (16 + (px * 219) / (w - 1)) as u16;
            u8v[idx] = (64 + (py * 128) / (h - 1)) as u16;
            v8v[idx] = (192 - (px * 128) / (w - 1)) as u16;
        }
    }
    let y10: Vec<u16> = y8.iter().map(|&v| v << 2).collect();
    let u10: Vec<u16> = u8v.iter().map(|&v| v << 2).collect();
    let v10: Vec<u16> = v8v.iter().map(|&v| v << 2).collect();

    let f8 = make_synthetic_frame(
        w,
        h,
        &y8,
        &u8v,
        &v8v,
        PlanarYuvFormat::Yuv444p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_MPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );
    let f10 = make_synthetic_frame(
        w,
        h,
        &y10,
        &u10,
        &v10,
        PlanarYuvFormat::Yuv444p10le,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_MPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );
    let vp_810 = ViewportPixels::from_physical(0, 0, w as i32, h as i32, 1.0);
    let dual_810 = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&f8)),
        Some(FrameGeometry::from_frame(&f10)),
        vp_810,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let diff_810 = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&f8, cfg)),
        Some((&f10, cfg)),
        &dual_810,
        &ComposeParams {
            mode: ComposeShaderMode::Diff,
            diff_boost: 1.0,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        w,
        h,
        ClampedRect {
            x: 0,
            y: 0,
            width: w,
            height: h,
        },
    );
    for (i, px) in diff_810.iter().enumerate() {
        for c in 0..3 {
            assert!(
                px[c] <= 1,
                "8-bit vs 10-bit promoted Diff exceeded 1 LSB at px {i} ch {c}: {px:?}"
            );
        }
    }

    // 3. Synthetic 4:4:4 frame (32x20) with 90 deg CCW display matrix vs pre-transposed 20x32 copy -> Diff == 0
    let (rw, rh) = (32_u32, 20_u32);
    let mut ry = vec![0_u16; (rw * rh) as usize];
    let mut ru = vec![0_u16; (rw * rh) as usize];
    let mut rv = vec![0_u16; (rw * rh) as usize];
    for py in 0..rh {
        for px in 0..rw {
            let idx = (py * rw + px) as usize;
            ry[idx] = (20 + px * 5 + py * 3) as u16;
            ru[idx] = (40 + px * 4) as u16;
            rv[idx] = (210 - py * 6) as u16;
        }
    }
    let rot90_ccw = [0, -65536, 0, 65536, 0, 0, 0, 0, 1 << 30];
    let mut f_rot = make_synthetic_frame(
        rw,
        rh,
        &ry,
        &ru,
        &rv,
        PlanarYuvFormat::Yuv444p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_JPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );
    f_rot.display_matrix = Some(rot90_ccw);

    // Pre-transposed 20x32 copy matching 90 deg CCW: dst(dx, dy) = src(rw - 1 - dy, dx)
    let (tw, th) = (rh, rw);
    let mut ty = vec![0_u16; (tw * th) as usize];
    let mut tu = vec![0_u16; (tw * th) as usize];
    let mut tv = vec![0_u16; (tw * th) as usize];
    for dy in 0..th {
        for dx in 0..tw {
            let sx = (rw - 1) - dy;
            let sy = dx;
            let s_idx = (sy * rw + sx) as usize;
            let d_idx = (dy * tw + dx) as usize;
            ty[d_idx] = ry[s_idx];
            tu[d_idx] = ru[s_idx];
            tv[d_idx] = rv[s_idx];
        }
    }
    let f_transposed = make_synthetic_frame(
        tw,
        th,
        &ty,
        &tu,
        &tv,
        PlanarYuvFormat::Yuv444p8,
        ffi::AVCOL_SPC_BT709,
        ffi::AVCOL_RANGE_JPEG,
        ffi::AVCHROMA_LOC_LEFT,
    );

    let vp_rot = ViewportPixels::from_physical(0, 0, tw as i32, th as i32, 1.0);
    let dual_rot = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&f_rot)),
        Some(FrameGeometry::from_frame(&f_transposed)),
        vp_rot,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let diff_rot = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&f_rot, cfg)),
        Some((&f_transposed, cfg)),
        &dual_rot,
        &ComposeParams {
            mode: ComposeShaderMode::Diff,
            diff_boost: 16.0,
            ..Default::default()
        },
        wgpu::TextureFormat::Bgra8Unorm,
        tw,
        th,
        ClampedRect {
            x: 0,
            y: 0,
            width: tw,
            height: th,
        },
    );
    for (i, px) in diff_rot.iter().enumerate() {
        assert_eq!(
            [px[0], px[1], px[2]],
            [0, 0, 0],
            "90-deg display matrix vs pre-transposed 4:4:4 Diff non-zero at px ({},{}): {px:?}",
            i as u32 % tw,
            i as u32 / tw
        );
    }
}

#[test]
fn pass1_and_pass2_ab_swap_without_stale_cache_hits() {
    let Some(gpu) = acquire_gpu() else { return };
    let _guard = gpu.lock.lock().unwrap();
    let mut renderer = RendererResources::new(&gpu.device);

    // 1. Swap differing resolutions (16x16 red vs 32x32 blue) + differing color overrides
    let fa = make_solid_yuv444_8(16, 16, 128, 70, 220);
    let fb = make_solid_yuv444_8(32, 32, 128, 220, 70);
    let cfg_601 = StreamColorConfig {
        override_cfg: ColorOverride {
            matrix: Some(ColorMatrix::Bt601),
            range: Some(ColorRange::Limited),
        },
        version: 1,
    };
    let cfg_709 = StreamColorConfig {
        override_cfg: ColorOverride {
            matrix: Some(ColorMatrix::Bt709),
            range: Some(ColorRange::Full),
        },
        version: 1, // Intentionally identical numeric version to test override-keyed invalidation!
    };

    let vp = ViewportPixels::from_physical(0, 0, 32, 32, 1.0);
    let clip = ClampedRect {
        x: 0,
        y: 0,
        width: 32,
        height: 32,
    };
    let params = ComposeParams {
        mode: ComposeShaderMode::SplitWipe,
        split_pos: 0.5,
        sampling: SamplingMode::Nearest,
        ..Default::default()
    };

    let dual_ab = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fa)),
        Some(FrameGeometry::from_frame(&fb)),
        vp,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let before = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fa, cfg_601)),
        Some((&fb, cfg_709)),
        &dual_ab,
        &params,
        wgpu::TextureFormat::Bgra8Unorm,
        32,
        32,
        clip,
    );
    let left_before = before[16 * 32 + 4];
    let right_before = before[16 * 32 + 28];

    // Swap A <-> B (including swapping color configs)
    let dual_ba = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fb)),
        Some(FrameGeometry::from_frame(&fa)),
        vp,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let after = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fb, cfg_709)),
        Some((&fa, cfg_601)),
        &dual_ba,
        &params,
        wgpu::TextureFormat::Bgra8Unorm,
        32,
        32,
        clip,
    );
    let left_after = after[16 * 32 + 4];
    let right_after = after[16 * 32 + 28];

    assert_eq!(left_after, right_before, "after swap, left must match old right");
    assert_eq!(right_after, left_before, "after swap, right must match old left");

    // 2. Same frame generation_id swapped with different ColorOverride and SAME version=1
    //    must STILL invalidate Pass 1 via `last_color_override`!
    let p1_runs_before = renderer.pass1_runs(StreamId::A);
    let dual_same = DualViewportTransform::new(
        Some(FrameGeometry::from_frame(&fb)),
        Some(FrameGeometry::from_frame(&fb)),
        vp,
        DualLayout::Overlay,
        1.0,
        [0.0, 0.0],
    );
    let _ = run_dual_pass1_and_pass2_bgra8(
        gpu,
        &mut renderer,
        Some((&fb, cfg_601)), // SAME frame `fb` as already in StreamId::A, SAME version=1, DIFFERENT override!
        Some((&fb, cfg_709)),
        &dual_same,
        &params,
        wgpu::TextureFormat::Bgra8Unorm,
        32,
        32,
        clip,
    );
    assert_eq!(
        renderer.pass1_runs(StreamId::A),
        p1_runs_before + 1,
        "changing ColorOverride with identical (generation_id, version) must still re-run Pass 1"
    );
}



