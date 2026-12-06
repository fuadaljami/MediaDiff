//! Two-pass `eframe::wgpu` video rendering pipeline keyed by [`StreamId`].
//!
//! - **Pass 1 (`convert.wgsl`):** Runs in `CallbackTrait::prepare()` ONLY when
//!   `(frame_generation_id, color_params_version, color_override)` changes. Uploads planar 8-bit
//!   (`R8Unorm`), planar 10-bit (`R16Uint`), or `Rgba8Fallback` (`Rgba8Unorm`) planes and converts
//!   to signal-referred unclamped `Rgba16Float` with normalized luma in `.a`.
//! - **Pass 2 (`compose.wgsl`):** Runs in `CallbackTrait::paint()` with strict `0x0` and
//!   clamped `clip_rect_in_pixels()` guards, shared Rust dual-stream affine transforms,
//!   all v0.1 comparison modes (Split Wipe, Side-by-Side, RGB Diff, Plane-True Luma Diff,
//!   Onion Skin, A/B Flicker), OOB hatch pattern, explicit UV bounds checks, and clamped
//!   `srgb_to_linear` encoding for sRGB targets.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu;
use eframe::epaint::PaintCallbackInfo;
use eframe::wgpu;

use crate::decoder::types::{DecodedFrame, FramePlanes};
use crate::renderer::color::{
    ColorOverride, ResolvedColorParams, chroma_siting_params, resolve_color_params_for_frame,
};
use crate::renderer::transform::{
    ClampedRect, DualLayout, DualViewportTransform, FrameGeometry, ViewportTransform,
    clamp_clip_rect,
};

/// Stream slot identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamId {
    A,
    B,
}

impl StreamId {
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::A => 0,
            Self::B => 1,
        }
    }
}

/// User-facing v0.1 dual-video comparison mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompareMode {
    #[default]
    SplitWipe,
    SideBySide,
    Diff,
    LumaDiff,
    OnionSkin,
    Flicker,
}

impl CompareMode {
    pub const ALL: [Self; 6] = [
        Self::SplitWipe,
        Self::SideBySide,
        Self::Diff,
        Self::LumaDiff,
        Self::OnionSkin,
        Self::Flicker,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::SplitWipe => "Split Wipe",
            Self::SideBySide => "Side-by-Side",
            Self::Diff => "RGB Diff",
            Self::LumaDiff => "Luma Diff",
            Self::OnionSkin => "Onion Skin",
            Self::Flicker => "A/B Flicker",
        }
    }

    #[inline]
    pub const fn layout(self) -> DualLayout {
        match self {
            Self::SideBySide => DualLayout::SideBySide,
            _ => DualLayout::Overlay,
        }
    }

    #[inline]
    pub const fn is_diff_mode(self) -> bool {
        matches!(self, Self::Diff | Self::LumaDiff)
    }

    /// Modes that directly overlay/combine pixels from A and B and therefore warn on
    /// resolution mismatch and render the OOB hatch when either stream is out of range.
    #[inline]
    pub const fn is_pixel_paired_mode(self) -> bool {
        matches!(self, Self::Diff | Self::LumaDiff | Self::OnionSkin)
    }
}

/// Concrete Pass 2 shader composition mode (`ComposeUniforms.mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ComposeShaderMode {
    SingleA = 0,
    SingleB = 1,
    SplitWipe = 2,
    SideBySide = 3,
    Diff = 4,
    LumaDiff = 5,
    OnionSkin = 6,
}

impl ComposeShaderMode {
    #[inline]
    pub const fn is_diff_mode(self) -> bool {
        matches!(self, Self::Diff | Self::LumaDiff)
    }
}

/// Visualization style for `Diff` and `LumaDiff` modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum DiffVisualMode {
    #[default]
    Standard = 0,
    Binary = 1,
    Heatmap = 2,
}

impl DiffVisualMode {
    pub const ALL: [Self; 3] = [Self::Standard, Self::Binary, Self::Heatmap];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Binary => "Binary",
            Self::Heatmap => "Heatmap",
        }
    }
}

/// Texture filtering mode for Pass 2 composition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamplingMode {
    /// Bilinear normally, crisp Nearest above 200% zoom (`zoom > 2.0`) and at `1x` in Diff modes.
    #[default]
    Auto,
    Nearest,
    Bilinear,
}

impl SamplingMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (>200% / 1x Diff Nearest)",
            Self::Nearest => "Nearest",
            Self::Bilinear => "Bilinear",
        }
    }

    #[inline]
    pub fn use_nearest(self, zoom: f64) -> bool {
        self.use_nearest_for_mode(zoom, false)
    }

    #[inline]
    pub fn use_nearest_for_mode(self, zoom: f64, is_diff_mode: bool) -> bool {
        match self {
            Self::Auto => zoom > 2.0 || (is_diff_mode && (zoom - 1.0).abs() < 1e-3),
            Self::Nearest => true,
            Self::Bilinear => false,
        }
    }
}

/// Parameters controlling Pass 2 dual-stream composition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComposeParams {
    pub mode: ComposeShaderMode,
    pub diff_vis_mode: DiffVisualMode,
    pub sampling: SamplingMode,
    /// Normalized `[0.0..=1.0]` split position in viewport space for `SplitWipe`.
    pub split_pos: f32,
    pub diff_boost: f32,
    /// Normalized `[0.0..=1.0]` threshold below which deltas clamp to `0`.
    pub diff_threshold: f32,
    /// Onion Skin blend factor (`0.0` = all A, `1.0` = all B).
    pub onion_opacity: f32,
    pub a_out_of_bounds: bool,
    pub b_out_of_bounds: bool,
    pub bg_color: [f32; 4],
}

impl Default for ComposeParams {
    fn default() -> Self {
        Self {
            mode: ComposeShaderMode::SingleA,
            diff_vis_mode: DiffVisualMode::Standard,
            sampling: SamplingMode::Auto,
            split_pos: 0.5,
            diff_boost: 1.0,
            diff_threshold: 0.0,
            onion_opacity: 0.5,
            a_out_of_bounds: false,
            b_out_of_bounds: false,
            bg_color: [0.09, 0.095, 0.11, 1.0],
        }
    }
}

/// GPU uniform layout for `convert.wgsl` (80 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ConvertUniforms {
    pub range_params: [f32; 4],
    pub matrix_coeffs: [f32; 4],
    pub luma_weights: [f32; 4],
    pub chroma_siting: [f32; 4],
    pub dims: [u32; 4],
}

/// GPU uniform layout for `compose.wgsl` (144 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ComposeUniforms {
    pub viewport_origin_px: [f32; 2],
    pub viewport_size_px: [f32; 2],

    pub uv_origin_a: [f32; 2],
    pub uv_row0_a: [f32; 2],
    pub uv_row1_a: [f32; 2],
    pub tex_size_a: [f32; 2],

    pub uv_origin_b: [f32; 2],
    pub uv_row0_b: [f32; 2],
    pub uv_row1_b: [f32; 2],
    pub tex_size_b: [f32; 2],

    pub mode: u32,
    pub diff_vis_mode: u32,
    pub target_is_srgb: u32,
    pub use_nearest: u32,

    pub split_pos_px: f32,
    pub diff_boost: f32,
    pub diff_threshold: f32,
    pub onion_opacity: f32,

    pub oob_mask: u32,
    pub has_a: u32,
    pub has_b: u32,
    pub _pad: u32,

    pub bg_color: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceTextureKind {
    Yuv8 {
        luma_w: u32,
        luma_h: u32,
        chroma_w: u32,
        chroma_h: u32,
    },
    Yuv10 {
        luma_w: u32,
        luma_h: u32,
        chroma_w: u32,
        chroma_h: u32,
    },
    Rgba8 {
        width: u32,
        height: u32,
    },
}

enum SourceTextures {
    Yuv {
        y: wgpu::Texture,
        u: wgpu::Texture,
        v: wgpu::Texture,
    },
    Rgba {
        rgba: wgpu::Texture,
    },
}

struct StreamGpuState {
    kind: SourceTextureKind,
    source_textures: SourceTextures,
    converted_tex: wgpu::Texture,
    converted_view: wgpu::TextureView,
    convert_uniform_buf: wgpu::Buffer,
    convert_bind_group: wgpu::BindGroup,
    last_generation_id: u64,
    last_color_params_version: u64,
    last_color_override: ColorOverride,
    coded_width: u32,
    coded_height: u32,
}

/// Versioned per-stream color override state whose `(override_cfg, version)` participates in
/// Pass 1's `(frame_generation_id, color_params_version, color_override)` cache key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StreamColorConfig {
    pub override_cfg: ColorOverride,
    pub version: u64,
}

/// Shared GPU pipelines and per-stream (`StreamId::A` / `StreamId::B`) texture/pass state.
pub struct RendererResources {
    yuv8_layout: wgpu::BindGroupLayout,
    yuv10_layout: wgpu::BindGroupLayout,
    rgba_layout: wgpu::BindGroupLayout,
    yuv8_pipeline: wgpu::RenderPipeline,
    yuv10_pipeline: wgpu::RenderPipeline,
    rgba_pipeline: wgpu::RenderPipeline,

    compose_shader: wgpu::ShaderModule,
    compose_bgl: wgpu::BindGroupLayout,
    compose_pipeline_layout: wgpu::PipelineLayout,
    compose_pipelines: HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>,
    linear_sampler: wgpu::Sampler,

    _dummy_converted_tex: wgpu::Texture,
    dummy_converted_view: wgpu::TextureView,
    compose_uniform_buf: wgpu::Buffer,
    compose_bind_group: wgpu::BindGroup,

    streams: [Option<StreamGpuState>; 2],
    last_errors: [Option<String>; 2],
    pass1_runs: [u64; 2],
    texture_uploads: [u64; 2],
}

impl RendererResources {
    /// Creates Pass 1 pipelines, Pass 2 dual-stream shader/layouts, dummy texture, and samplers.
    pub fn new(device: &wgpu::Device) -> Self {
        let convert_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mediadiff_convert_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/convert.wgsl").into()),
        });

        let uniform_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let yuv8_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mediadiff_convert_yuv8_bgl"),
            entries: &[
                uniform_entry,
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(3, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });

        let yuv10_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mediadiff_convert_yuv10_bgl"),
            entries: &[
                uniform_entry,
                texture_entry(4, wgpu::TextureSampleType::Uint),
                texture_entry(5, wgpu::TextureSampleType::Uint),
                texture_entry(6, wgpu::TextureSampleType::Uint),
            ],
        });

        let rgba_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mediadiff_convert_rgba_bgl"),
            entries: &[
                uniform_entry,
                texture_entry(7, wgpu::TextureSampleType::Float { filterable: false }),
            ],
        });

        let yuv8_pipeline =
            create_pass1_pipeline(device, &convert_shader, &yuv8_layout, "fs_yuv8", "yuv8");
        let yuv10_pipeline =
            create_pass1_pipeline(device, &convert_shader, &yuv10_layout, "fs_yuv10", "yuv10");
        let rgba_pipeline = create_pass1_pipeline(
            device,
            &convert_shader,
            &rgba_layout,
            "fs_rgba_fallback",
            "rgba_fallback",
        );

        let compose_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mediadiff_compose_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/compose.wgsl").into()),
        });

        let compose_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mediadiff_compose_bgl"),
            entries: &[
                uniform_entry,
                texture_entry(1, wgpu::TextureSampleType::Float { filterable: true }),
                texture_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let compose_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mediadiff_compose_pipeline_layout"),
                bind_group_layouts: &[Some(&compose_bgl)],
                immediate_size: 0,
            });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mediadiff_compose_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let dummy_converted_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mediadiff_dummy_rgba16f"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let dummy_converted_view =
            dummy_converted_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let compose_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mediadiff_compose_uniforms"),
            size: std::mem::size_of::<ComposeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let compose_bind_group = create_compose_bind_group(
            device,
            &compose_bgl,
            &compose_uniform_buf,
            &dummy_converted_view,
            &dummy_converted_view,
            &linear_sampler,
        );

        Self {
            yuv8_layout,
            yuv10_layout,
            rgba_layout,
            yuv8_pipeline,
            yuv10_pipeline,
            rgba_pipeline,
            compose_shader,
            compose_bgl,
            compose_pipeline_layout,
            compose_pipelines: HashMap::new(),
            linear_sampler,
            _dummy_converted_tex: dummy_converted_tex,
            dummy_converted_view,
            compose_uniform_buf,
            compose_bind_group,
            streams: [None, None],
            last_errors: [None, None],
            pass1_runs: [0, 0],
            texture_uploads: [0, 0],
        }
    }

    /// Ensures a Pass 2 compose pipeline compiled for `target_format` exists.
    pub fn ensure_compose_pipeline(
        &mut self,
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
    ) {
        self.compose_pipelines
            .entry(target_format)
            .or_insert_with(|| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(&format!("mediadiff_pass2_compose_{target_format:?}")),
                    layout: Some(&self.compose_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &self.compose_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        ..Default::default()
                    },
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    fragment: Some(wgpu::FragmentState {
                        module: &self.compose_shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                })
            });
    }

    fn rebuild_compose_bind_group(&mut self, device: &wgpu::Device) {
        let view_a = self.streams[0]
            .as_ref()
            .map(|s| &s.converted_view)
            .unwrap_or(&self.dummy_converted_view);
        let view_b = self.streams[1]
            .as_ref()
            .map(|s| &s.converted_view)
            .unwrap_or(&self.dummy_converted_view);
        self.compose_bind_group = create_compose_bind_group(
            device,
            &self.compose_bgl,
            &self.compose_uniform_buf,
            view_a,
            view_b,
            &self.linear_sampler,
        );
    }

    /// Clears GPU resources for `stream_id` and rebinds Pass 2 safely to the dummy view.
    pub fn clear_stream(&mut self, device: &wgpu::Device, stream_id: StreamId) {
        let idx = stream_id.index();
        self.last_errors[idx] = None;
        if self.streams[idx].take().is_some() {
            self.rebuild_compose_bind_group(device);
        }
    }

    /// Number of Pass 1 render passes executed for `stream_id`.
    pub fn pass1_runs(&self, stream_id: StreamId) -> u64 {
        self.pass1_runs[stream_id.index()]
    }

    /// Number of frame plane texture uploads performed for `stream_id`.
    pub fn texture_uploads(&self, stream_id: StreamId) -> u64 {
        self.texture_uploads[stream_id.index()]
    }

    /// Last non-fatal GPU preparation error for `stream_id` (e.g., texture dimension limit exceeded).
    pub fn last_error(&self, stream_id: StreamId) -> Option<&str> {
        self.last_errors[stream_id.index()].as_deref()
    }

    /// Returns the Pass 1 `Rgba16Float` converted texture for `stream_id` (used for readback tests).
    pub fn converted_texture(&self, stream_id: StreamId) -> Option<&wgpu::Texture> {
        self.streams[stream_id.index()]
            .as_ref()
            .map(|s| &s.converted_tex)
    }

    /// Returns the coded `(width, height)` currently allocated for `stream_id`.
    pub fn stream_dimensions(&self, stream_id: StreamId) -> Option<(u32, u32)> {
        self.streams[stream_id.index()]
            .as_ref()
            .map(|s| (s.coded_width, s.coded_height))
    }

    /// Validates dimensions, uploads source planes when `frame.generation_id` changes,
    /// and executes Pass 1 into `Rgba16Float` ONLY when
    /// `(frame.generation_id, color_config.version, color_override)` changes.
    pub fn prepare_stream(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        stream_id: StreamId,
        frame: &DecodedFrame,
        color_config: StreamColorConfig,
    ) -> Result<ResolvedColorParams, String> {
        let color_override = color_config.override_cfg;
        let color_params_version = color_config.version;
        let idx = stream_id.index();
        let max_dim = device.limits().max_texture_dimension_2d;

        if frame.width == 0 || frame.height == 0 {
            let msg = format!(
                "Invalid zero frame dimensions ({}x{})",
                frame.width, frame.height
            );
            self.last_errors[idx] = Some(msg.clone());
            return Err(msg);
        }
        if frame.width > max_dim || frame.height > max_dim {
            let msg = format!(
                "Frame dimensions {}x{} exceed GPU max_texture_dimension_2d ({max_dim})",
                frame.width, frame.height
            );
            self.last_errors[idx] = Some(msg.clone());
            return Err(msg);
        }

        let effective_override = match &frame.planes {
            FramePlanes::Rgba8Fallback { .. } => ColorOverride::default(),
            FramePlanes::PlanarYuv { .. } => color_override,
        };
        let resolved = resolve_color_params_for_frame(frame, effective_override);

        let desired_kind = match &frame.planes {
            FramePlanes::PlanarYuv { format, .. } => {
                let (cw, ch) = format.chroma_dims(frame.width, frame.height);
                if format.bit_depth() == 10 {
                    SourceTextureKind::Yuv10 {
                        luma_w: frame.width,
                        luma_h: frame.height,
                        chroma_w: cw,
                        chroma_h: ch,
                    }
                } else {
                    SourceTextureKind::Yuv8 {
                        luma_w: frame.width,
                        luma_h: frame.height,
                        chroma_w: cw,
                        chroma_h: ch,
                    }
                }
            }
            FramePlanes::Rgba8Fallback { .. } => SourceTextureKind::Rgba8 {
                width: frame.width,
                height: frame.height,
            },
        };

        let needs_alloc = match &self.streams[idx] {
            Some(st) => st.kind != desired_kind,
            None => true,
        };
        if needs_alloc {
            let state = self.allocate_stream_state(device, desired_kind);
            self.streams[idx] = Some(state);
            self.rebuild_compose_bind_group(device);
        }

        let (needs_upload, needs_pass1) = {
            let st = self.streams[idx].as_ref().expect("stream state allocated");
            let upload = st.last_generation_id != frame.generation_id;
            let pass1 = upload
                || st.last_color_params_version != color_params_version
                || st.last_color_override != effective_override;
            (upload, pass1)
        };

        if needs_upload {
            let upload_res = {
                let st = self.streams[idx].as_ref().expect("stream state allocated");
                upload_frame_planes(queue, &st.source_textures, frame)
            };
            if let Err(msg) = upload_res {
                self.streams[idx] = None;
                self.rebuild_compose_bind_group(device);
                self.last_errors[idx] = Some(msg.clone());
                return Err(msg);
            }
            let st = self.streams[idx].as_mut().expect("stream state allocated");
            st.last_generation_id = frame.generation_id;
            self.texture_uploads[idx] += 1;
        }

        let st = self.streams[idx].as_mut().expect("stream state allocated");
        if needs_pass1 {
            let uniforms = build_convert_uniforms(frame, &resolved);
            queue.write_buffer(&st.convert_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

            let pipeline = match st.kind {
                SourceTextureKind::Yuv8 { .. } => &self.yuv8_pipeline,
                SourceTextureKind::Yuv10 { .. } => &self.yuv10_pipeline,
                SourceTextureKind::Rgba8 { .. } => &self.rgba_pipeline,
            };

            {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("mediadiff_pass1_convert"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &st.converted_view,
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
                rpass.set_pipeline(pipeline);
                rpass.set_bind_group(0, &st.convert_bind_group, &[]);
                rpass.draw(0..3, 0..1);
            }

            st.last_color_params_version = color_params_version;
            st.last_color_override = effective_override;
            self.pass1_runs[idx] += 1;
        }

        self.last_errors[idx] = None;
        Ok(resolved)
    }

    /// Backwards-compatible single-stream Pass 2 uniform update (preserves Milestone 2 tests).
    pub fn update_compose_uniforms(
        &self,
        queue: &wgpu::Queue,
        stream_id: StreamId,
        transform: &ViewportTransform,
        target_format: wgpu::TextureFormat,
        sampling: SamplingMode,
        bg_color: [f32; 4],
    ) {
        let Some(st) = &self.streams[stream_id.index()] else {
            return;
        };
        let geom = FrameGeometry {
            coded_width: transform.coded_width,
            coded_height: transform.coded_height,
            sample_aspect_ratio: (1, 1),
            display_matrix: None,
        };
        let _ = geom; // Preserve exact ViewportTransform affine directly:
        let affine = transform.to_gpu_affine();
        let tex_size = [st.coded_width as f32, st.coded_height as f32];
        let zero_uv = [-1.0_f32, -1.0_f32];
        let zero_row = [0.0_f32, 0.0_f32];

        let (mode, ua, r0a, r1a, tsa, ub, r0b, r1b, tsb, has_a, has_b) = match stream_id {
            StreamId::A => (
                ComposeShaderMode::SingleA as u32,
                affine.uv_origin,
                affine.uv_row0,
                affine.uv_row1,
                tex_size,
                zero_uv,
                zero_row,
                zero_row,
                [1.0, 1.0],
                1u32,
                0u32,
            ),
            StreamId::B => (
                ComposeShaderMode::SingleB as u32,
                zero_uv,
                zero_row,
                zero_row,
                [1.0, 1.0],
                affine.uv_origin,
                affine.uv_row0,
                affine.uv_row1,
                tex_size,
                0u32,
                1u32,
            ),
        };

        let uniforms = ComposeUniforms {
            viewport_origin_px: affine.viewport_origin_px,
            viewport_size_px: [
                transform.viewport.width_px as f32,
                transform.viewport.height_px as f32,
            ],
            uv_origin_a: ua,
            uv_row0_a: r0a,
            uv_row1_a: r1a,
            tex_size_a: tsa,
            uv_origin_b: ub,
            uv_row0_b: r0b,
            uv_row1_b: r1b,
            tex_size_b: tsb,
            mode,
            diff_vis_mode: DiffVisualMode::Standard as u32,
            target_is_srgb: u32::from(target_format.is_srgb()),
            use_nearest: u32::from(sampling.use_nearest(transform.zoom)),
            split_pos_px: 0.5 * (transform.viewport.width_px as f32),
            diff_boost: 1.0,
            diff_threshold: 0.0,
            onion_opacity: 0.5,
            oob_mask: 0,
            has_a,
            has_b,
            _pad: 0,
            bg_color,
        };
        queue.write_buffer(&self.compose_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Updates Pass 2 dual-stream uniforms from the shared [`DualViewportTransform`] and [`ComposeParams`].
    pub fn update_dual_compose_uniforms(
        &self,
        queue: &wgpu::Queue,
        transform: &DualViewportTransform,
        target_format: wgpu::TextureFormat,
        params: &ComposeParams,
    ) {
        let (aff_a, aff_b) = transform.to_gpu_affines();
        let has_a = u32::from(self.streams[0].is_some() && self.last_errors[0].is_none());
        let has_b = u32::from(self.streams[1].is_some() && self.last_errors[1].is_none());
        let tex_size_a = self.streams[0]
            .as_ref()
            .map(|s| [s.coded_width as f32, s.coded_height as f32])
            .unwrap_or([1.0, 1.0]);
        let tex_size_b = self.streams[1]
            .as_ref()
            .map(|s| [s.coded_width as f32, s.coded_height as f32])
            .unwrap_or([1.0, 1.0]);

        let split_pos_px = match params.mode {
            ComposeShaderMode::SideBySide => transform.side_by_side_split_px() as f32,
            _ => params.split_pos.clamp(0.0, 1.0) * (transform.viewport.width_px as f32),
        };
        let oob_mask = u32::from(params.a_out_of_bounds) | (u32::from(params.b_out_of_bounds) << 1);
        let use_nearest = params
            .sampling
            .use_nearest_for_mode(transform.zoom, params.mode.is_diff_mode());

        let uniforms = ComposeUniforms {
            viewport_origin_px: [
                transform.viewport.left_px as f32,
                transform.viewport.top_px as f32,
            ],
            viewport_size_px: [
                transform.viewport.width_px as f32,
                transform.viewport.height_px as f32,
            ],
            uv_origin_a: aff_a.uv_origin,
            uv_row0_a: aff_a.uv_row0,
            uv_row1_a: aff_a.uv_row1,
            tex_size_a,
            uv_origin_b: aff_b.uv_origin,
            uv_row0_b: aff_b.uv_row0,
            uv_row1_b: aff_b.uv_row1,
            tex_size_b,
            mode: params.mode as u32,
            diff_vis_mode: params.diff_vis_mode as u32,
            target_is_srgb: u32::from(target_format.is_srgb()),
            use_nearest: u32::from(use_nearest),
            split_pos_px,
            diff_boost: params.diff_boost.max(0.0),
            diff_threshold: params.diff_threshold.clamp(0.0, 1.0),
            onion_opacity: params.onion_opacity.clamp(0.0, 1.0),
            oob_mask,
            has_a,
            has_b,
            _pad: 0,
            bg_color: params.bg_color,
        };
        queue.write_buffer(&self.compose_uniform_buf, 0, bytemuck::bytes_of(&uniforms));
    }

    /// Backwards-compatible single-stream Pass 2 draw helper (preserves Milestone 2 tests).
    pub fn paint_stream(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        stream_id: StreamId,
        target_format: wgpu::TextureFormat,
        clamped_clip: ClampedRect,
    ) {
        if self.last_errors[stream_id.index()].is_some() || self.streams[stream_id.index()].is_none()
        {
            return;
        }
        self.paint_compose(render_pass, target_format, clamped_clip);
    }

    /// Issues Pass 2 draw commands into an active `wgpu::RenderPass` strictly clamped to
    /// `clamped_clip` (safe against `0x0` minimized windows and OOB/collapsed clip rects).
    pub fn paint_compose(
        &self,
        render_pass: &mut wgpu::RenderPass<'_>,
        target_format: wgpu::TextureFormat,
        clamped_clip: ClampedRect,
    ) {
        let Some(pipeline) = self.compose_pipelines.get(&target_format) else {
            return;
        };

        render_pass.set_viewport(
            clamped_clip.x as f32,
            clamped_clip.y as f32,
            clamped_clip.width as f32,
            clamped_clip.height as f32,
            0.0,
            1.0,
        );
        render_pass.set_scissor_rect(
            clamped_clip.x,
            clamped_clip.y,
            clamped_clip.width,
            clamped_clip.height,
        );
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, &self.compose_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }

    fn allocate_stream_state(
        &self,
        device: &wgpu::Device,
        kind: SourceTextureKind,
    ) -> StreamGpuState {
        let (coded_width, coded_height) = match kind {
            SourceTextureKind::Yuv8 { luma_w, luma_h, .. }
            | SourceTextureKind::Yuv10 { luma_w, luma_h, .. } => (luma_w, luma_h),
            SourceTextureKind::Rgba8 { width, height } => (width, height),
        };

        let converted_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mediadiff_pass1_rgba16f"),
            size: wgpu::Extent3d {
                width: coded_width,
                height: coded_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let converted_view = converted_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let convert_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mediadiff_convert_uniforms"),
            size: std::mem::size_of::<ConvertUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let (source_textures, convert_bind_group) = match kind {
            SourceTextureKind::Yuv8 {
                luma_w,
                luma_h,
                chroma_w,
                chroma_h,
            } => {
                let y = create_plane_tex(device, "y_8", luma_w, luma_h, wgpu::TextureFormat::R8Unorm);
                let u = create_plane_tex(device, "u_8", chroma_w, chroma_h, wgpu::TextureFormat::R8Unorm);
                let v = create_plane_tex(device, "v_8", chroma_w, chroma_h, wgpu::TextureFormat::R8Unorm);
                let yv = y.create_view(&wgpu::TextureViewDescriptor::default());
                let uv = u.create_view(&wgpu::TextureViewDescriptor::default());
                let vv = v.create_view(&wgpu::TextureViewDescriptor::default());
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mediadiff_convert_yuv8_bg"),
                    layout: &self.yuv8_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: convert_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(&yv),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: wgpu::BindingResource::TextureView(&uv),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&vv),
                        },
                    ],
                });
                (SourceTextures::Yuv { y, u, v }, bg)
            }
            SourceTextureKind::Yuv10 {
                luma_w,
                luma_h,
                chroma_w,
                chroma_h,
            } => {
                let y = create_plane_tex(device, "y_10", luma_w, luma_h, wgpu::TextureFormat::R16Uint);
                let u = create_plane_tex(device, "u_10", chroma_w, chroma_h, wgpu::TextureFormat::R16Uint);
                let v = create_plane_tex(device, "v_10", chroma_w, chroma_h, wgpu::TextureFormat::R16Uint);
                let yv = y.create_view(&wgpu::TextureViewDescriptor::default());
                let uv = u.create_view(&wgpu::TextureViewDescriptor::default());
                let vv = v.create_view(&wgpu::TextureViewDescriptor::default());
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mediadiff_convert_yuv10_bg"),
                    layout: &self.yuv10_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: convert_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::TextureView(&yv),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: wgpu::BindingResource::TextureView(&uv),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: wgpu::BindingResource::TextureView(&vv),
                        },
                    ],
                });
                (SourceTextures::Yuv { y, u, v }, bg)
            }
            SourceTextureKind::Rgba8 { width, height } => {
                let rgba = create_plane_tex(
                    device,
                    "rgba_fallback",
                    width,
                    height,
                    wgpu::TextureFormat::Rgba8Unorm,
                );
                let rv = rgba.create_view(&wgpu::TextureViewDescriptor::default());
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mediadiff_convert_rgba_bg"),
                    layout: &self.rgba_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: convert_uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: wgpu::BindingResource::TextureView(&rv),
                        },
                    ],
                });
                (SourceTextures::Rgba { rgba }, bg)
            }
        };

        StreamGpuState {
            kind,
            source_textures,
            converted_tex,
            converted_view,
            convert_uniform_buf,
            convert_bind_group,
            last_generation_id: 0,
            last_color_params_version: 0,
            last_color_override: ColorOverride::default(),
            coded_width,
            coded_height,
        }
    }
}

/// Per-stream input passed into [`VideoPaintCallback`].
pub struct StreamPaintInput {
    pub frame: Arc<DecodedFrame>,
    pub color_config: StreamColorConfig,
}

/// `egui_wgpu::CallbackTrait` implementation connecting `eframe` UI frames to Pass 1 (`prepare`)
/// for Stream A & Stream B and Pass 2 (`paint`) dual-stream composition.
pub struct VideoPaintCallback {
    pub stream_a: Option<StreamPaintInput>,
    pub stream_b: Option<StreamPaintInput>,
    pub transform: DualViewportTransform,
    pub compose: ComposeParams,
    pub target_format: wgpu::TextureFormat,
    pub gpu_error_slots: [Arc<Mutex<Option<String>>>; 2],
}

impl egui_wgpu::CallbackTrait for VideoPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if callback_resources.get::<RendererResources>().is_none() {
            callback_resources.insert(RendererResources::new(device));
        }
        let resources = callback_resources
            .get_mut::<RendererResources>()
            .expect("RendererResources inserted");
        resources.ensure_compose_pipeline(device, self.target_format);

        for (stream_id, input_opt) in [
            (StreamId::A, self.stream_a.as_ref()),
            (StreamId::B, self.stream_b.as_ref()),
        ] {
            let slot = &self.gpu_error_slots[stream_id.index()];
            match input_opt {
                Some(input) => {
                    match resources.prepare_stream(
                        device,
                        queue,
                        egui_encoder,
                        stream_id,
                        &input.frame,
                        input.color_config,
                    ) {
                        Ok(_) => {
                            if let Ok(mut err) = slot.lock() {
                                *err = None;
                            }
                        }
                        Err(msg) => {
                            if let Ok(mut err) = slot.lock() {
                                *err = Some(msg);
                            }
                        }
                    }
                }
                None => {
                    resources.clear_stream(device, stream_id);
                    if let Ok(mut err) = slot.lock() {
                        *err = None;
                    }
                }
            }
        }

        resources.update_dual_compose_uniforms(
            queue,
            &self.transform,
            self.target_format,
            &self.compose,
        );
        Vec::new()
    }

    fn paint(
        &self,
        info: PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if info.screen_size_px[0] == 0 || info.screen_size_px[1] == 0 {
            return;
        }
        let vp_px = info.viewport_in_pixels();
        if vp_px.width_px <= 0 || vp_px.height_px <= 0 {
            return;
        }
        let clip_px = info.clip_rect_in_pixels();
        let Some(clamped_clip) = clamp_clip_rect(
            clip_px.left_px,
            clip_px.top_px,
            clip_px.width_px,
            clip_px.height_px,
            info.screen_size_px,
        ) else {
            return;
        };

        let Some(resources) = callback_resources.get::<RendererResources>() else {
            return;
        };
        resources.paint_compose(render_pass, self.target_format, clamped_clip);
    }
}

fn create_compose_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    view_a: &wgpu::TextureView,
    view_b: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("mediadiff_compose_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(view_a),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(view_b),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn create_plane_tex(
    device: &wgpu::Device,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn create_pass1_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    fs_entry: &str,
    label_suffix: &str,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(&format!("mediadiff_pass1_layout_{label_suffix}")),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(&format!("mediadiff_pass1_pipeline_{label_suffix}")),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba16Float,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn upload_frame_planes(
    queue: &wgpu::Queue,
    textures: &SourceTextures,
    frame: &DecodedFrame,
) -> Result<(), String> {
    match (&frame.planes, textures) {
        (FramePlanes::PlanarYuv { format, y, u, v }, SourceTextures::Yuv { y: ty, u: tu, v: tv }) => {
            let bps = format.bytes_per_sample() as u32;
            let (cw, ch) = format.chroma_dims(frame.width, frame.height);
            upload_2d_plane(queue, ty, y, frame.width, frame.height, bps)?;
            upload_2d_plane(queue, tu, u, cw, ch, bps)?;
            upload_2d_plane(queue, tv, v, cw, ch, bps)?;
            Ok(())
        }
        (FramePlanes::Rgba8Fallback { rgba, .. }, SourceTextures::Rgba { rgba: tr }) => {
            upload_2d_plane(queue, tr, rgba, frame.width, frame.height, 4)
        }
        _ => Err("Internal mismatch between FramePlanes and allocated SourceTextures".to_string()),
    }
}

fn upload_2d_plane(
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    data: &[u8],
    width: u32,
    height: u32,
    bytes_per_pixel: u32,
) -> Result<(), String> {
    let bytes_per_row = width
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| "Plane row stride overflow".to_string())?;
    let expected = (bytes_per_row as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "Plane byte length overflow".to_string())?;
    if data.len() < expected {
        return Err(format!(
            "Plane buffer too small: got {} bytes, expected at least {expected} ({width}x{height}x{bytes_per_pixel})",
            data.len()
        ));
    }

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data[..expected],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    Ok(())
}

fn build_convert_uniforms(frame: &DecodedFrame, resolved: &ResolvedColorParams) -> ConvertUniforms {
    let [kr, kg, kb] = resolved.matrix.luma_weights();
    match &frame.planes {
        FramePlanes::PlanarYuv { format, .. } => {
            let (cw, ch) = format.chroma_dims(frame.width, frame.height);
            ConvertUniforms {
                range_params: resolved.range.raw_range_params(format.bit_depth()),
                matrix_coeffs: resolved.matrix.ycbcr_to_rgb_coeffs(),
                luma_weights: [kr as f32, kg as f32, kb as f32, 0.0],
                chroma_siting: chroma_siting_params(*format, resolved.chroma_location, resolved.range),
                dims: [frame.width, frame.height, cw, ch],
            }
        }
        FramePlanes::Rgba8Fallback { .. } => ConvertUniforms {
            range_params: [0.0, 1.0, 0.0, 1.0],
            matrix_coeffs: [0.0; 4],
            luma_weights: [kr as f32, kg as f32, kb as f32, 0.0],
            chroma_siting: [1.0, 1.0, 0.0, 0.0],
            dims: [frame.width, frame.height, frame.width, frame.height],
        },
    }
}
