# MediaDiff (`mediadiff`)

Frame-accurate GPU video inspection, dual-stream comparison, and headless side-by-side metadata diffing built in Rust (`eframe`/`wgpu` + dynamically linked LGPL FFmpeg 7.1).

---

## Overview & Accuracy Guarantees

MediaDiff is designed for codec engineers, colorists, and QA workflows where subtle chroma shifts, rounding errors, or dropped frames matter:

- **Manual 4-Tap Chroma Upsampling:** Pass 1 converts planar 8-bit (`R8Unorm`) and 10-bit (`R16Uint`, `yuv{420,422,444}p10le`) YUV frames on the GPU using a manual 4-tap `textureLoad` bilinear helper with explicit `chroma_location` siting offsets and odd chroma dimensions `(w + 1) >> 1`. Both GPU rendering and the CPU Dual Cursor Pixel Probe share the same math, eliminating hardware-sampler variance and 8-bit vs. 10-bit neutral bias.
- **Integer-Pixel Placement & Shared Transform:** Mismatched resolutions are uniformly aspect-preserving contain-scaled onto `(max(W_a, W_b), max(H_a, H_b))` and snapped to whole reference pixels with no `0.5 px` centering blur. SAR is applied on coded axes before `AV_PKT_DATA_DISPLAYMATRIX` rotation/flip, and one shared Rust coordinate transform drives both the Pass 2 shader and the CPU pixel probe.
- **Plane-True Luma Diff:** Pass 1 writes signal-referred `Rgba16Float` with unclamped normalized decoded `Y` stored directly in `.a`, so **Luma Diff** computes `abs(a.a - b.a) * boost` directly on the luma plane (chroma-only changes produce exact `0` luma delta).
- **Non-Blocking Dual Sync:** Two independent `std::thread` software decoders with separate background packet indexers support **Frame-Index Lockstep** (default) and **PTS Sync** (Stream A paces playback; Stream B matches the nearest frame by integer nanosecond `pts_ns` with deterministic tie-breaking and `±N` frame offset), plus explicit `OutOfBounds` handling (hatched pattern in Diff/LumaDiff/OnionSkin, held frame + badge in Split/Side-by-Side/Flicker).
- **Color Tag Transparency & HDR Warning:** Per-stream `AVColorSpace` and `AVColorRange` are displayed as `(tagged)` or `(inferred)` with independent manual overrides. PQ/HLG transfer tags display an un-tonemapped SDR preview warning, and Diff modes warn whenever transfer characteristics or color primaries differ between Stream A and Stream B.

---

## Comparison Modes & Inspection Tools

MediaDiff provides **6 comparison modes** in dual-stream sessions:

1. **Split Wipe** — Interactive draggable vertical wipe divider between Stream A and Stream B.
2. **Side-by-Side** — Single-quad synchronized pan/zoom view of Stream A and Stream B side by side.
3. **RGB Diff** — Perceptual gamma-space `abs(clamp(A.rgb, 0, 1) - clamp(B.rgb, 0, 1)) * boost` with configurable gain, LSB threshold, and Standard / Binary / Heatmap visualizations.
4. **Luma Diff** — Plane-true `abs(a.a - b.a) * boost` operating on unclamped decoded `Y` with gain, LSB threshold, and Standard / Binary / Heatmap visualizations.
5. **Onion Skin** — Adjustable alpha blend between Stream A and Stream B.
6. **A/B Flicker** — Instant full-frame A ↔ B toggling (`Tab`), plus momentary hold-to-compare (`1` / `2`) from any mode.

Additional inspection tools:

- **Dual Cursor Pixel Probe:** Hovering over the canvas reads exact decoded raw YUV, RGB, normalized Luma, and `Δ` values directly from the cached CPU frames for both Stream A and Stream B using the shared viewport transform.
- **In-App Media Info Diff Panel (`I`):** Runs off-thread container, video/audio/subtitle stream, HDR metadata (Mastering Display, MaxCLL, Dolby Vision), chapter, and tag diffing side by side without blocking playback.
- **Drag-and-Drop & Async File Pickers:** Drop 1 or 2 media files onto the window (dropping 1 file onto two occupied slots opens a "Replace A / Replace B" chooser) or open files via non-blocking native OS dialogs.

---

## Keyboard Shortcuts

All single-key shortcuts are gated on `!ctx.egui_wants_keyboard_input()` so typing in UI fields never triggers canvas actions.

| Key | Action |
|---|---|
| `Space` | Play / Pause |
| `Left Arrow` | Step backward 1 frame |
| `Right Arrow` | Step forward 1 frame |
| `[` | Decrease Stream B frame offset (`-1`, dual mode) |
| `]` | Increase Stream B frame offset (`+1`, dual mode) |
| `X` | Swap Stream A ↔ Stream B (preserving frame pair and negating offset) |
| `F5` | Reload open file(s) from disk at the current frame |
| `Tab` | Switch to A/B Flicker mode / toggle A ↔ B (dual mode) |
| `1` (hold) | Temporarily hold Stream A full-frame (dual mode) |
| `2` (hold) | Temporarily hold Stream B full-frame (dual mode) |
| `Z` or `Ctrl+1` | Zoom `1:1` (100% native pixels, centered) |
| `0` or `F` | Fit to viewport (reset pan) |
| `I` | Toggle Media Info Diff bottom panel |
| `Esc` | Dismiss the "Replace A / Replace B" drop chooser modal |

Mouse controls: drag with primary button to pan (or drag the divider in Split Wipe mode), scroll wheel to zoom around the cursor (auto-switching to nearest-neighbor above 200% zoom).

---

## CLI Usage

```text
mediadiff [OPTIONS] [FILE_A] [FILE_B]
```

### Launch GUI Viewer

```powershell
# Empty drop zone
mediadiff

# Single-video inspection
mediadiff video_a.mp4

# Dual-video comparison
mediadiff video_a.mp4 video_b.mp4
```

### Headless Media Info Diff (`--info`)

`mediadiff --info` inspects both files via FFmpeg and exits **before** initializing any GUI or GPU context:

```powershell
# Markdown table diff (noise fields shown separately, excluded from exit code)
mediadiff --info file_a.mp4 file_b.mp4

# Machine-readable JSON output
mediadiff --info --json file_a.mp4 file_b.mp4

# Include noise fields (filename, size, mtime, encoder) in the exit code
mediadiff --info --strict file_a.mp4 file_b.mp4

# Ignore additional field names or prefixes (repeatable)
mediadiff --info --ignore-field duration --ignore-field tag: file_a.mp4 file_b.mp4
```

| Exit Code | Meaning |
|---|---|
| `0` | Metadata is identical (excluding noise fields unless `--strict` is passed) |
| `1` | Metadata differs |
| `2` | Error (missing file, corrupt container, invalid arguments) |

---

## Windows Offline Build Instructions

### Prerequisites

- **Rust toolchain** (Edition `2024`, `x86_64-pc-windows-msvc` target)
- **Visual Studio 2022 Build Tools** (Desktop development with C++ / MSVC linker `link.exe`)
- **FFmpeg 7.1 LTS LGPL shared build** — BtbN `ffmpeg-n7.1-latest-win64-lgpl-shared-7.1.zip` (strictly LGPL, never GPL)
- **LLVM 20** (`libclang.dll` for `bindgen`)

### Setup & Build

1. **Stage FFmpeg 7.1 LGPL + LLVM 20 and generate `.cargo/config.toml`:**

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/setup-ffmpeg.ps1 `
     -FfmpegZip path\to\ffmpeg-n7.1-latest-win64-lgpl-shared-7.1.zip `
     -LlvmDir "C:\Program Files\LLVM"
   ```

   This populates `vendor/ffmpeg-7.1/` (copying `lib/*.lib` next to `bin/*.dll`), `vendor/llvm-20/`, and writes `.cargo/config.toml` with relative `FFMPEG_DLL_PATH`, `FFMPEG_INCLUDE_DIR`, and `LIBCLANG_PATH`.

2. **Prefetch crates once (online), then work strictly `--offline`:**

   ```powershell
   cargo fetch --target x86_64-pc-windows-msvc
   ```

3. **Lint, build, and test offline** (from an MSVC x64 developer prompt or after running `vcvars64.bat`):

   ```powershell
   cargo clippy --all-targets --offline -- -D warnings
   cargo build --release --offline
   cargo test --release --offline
   ```

   For deterministic software-adapter GPU shader tests on Windows (WARP):

   ```powershell
   $env:MEDIADIFF_FORCE_FALLBACK = "1"
   cargo test --release --offline
   ```

4. **Create a portable Windows ZIP package:**

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/package-windows.ps1
   ```

   This stages `dist/mediadiff-v0.1.0-windows-x64/` and compresses `dist/mediadiff-v0.1.0-windows-x64.zip`.

---

## Licensing & FFmpeg LGPL Compliance

- **MediaDiff:** Dual-licensed under **MIT OR Apache-2.0** (see [`LICENSE`](LICENSE)).
- **FFmpeg 7.1 Shared Libraries:** MediaDiff dynamically links against FFmpeg 7.1 shared libraries at runtime (`avcodec-61.dll`, `avdevice-61.dll`, `avfilter-10.dll`, `avformat-61.dll`, `avutil-59.dll`, `swresample-5.dll`, `swscale-8.dll`) and never statically links or bundles GPL FFmpeg builds (`--enable-gpl`, `x264`, `x265`).
  - FFmpeg's base license is **LGPL v2.1 or later**; the bundled BtbN `n7.1` `win64-lgpl-shared` build is configured with `--enable-version3`, placing the distributed DLLs under **LGPL v3.0**.
  - The verbatim FFmpeg license text is included in [`LICENSE-FFMPEG-LGPL.txt`](LICENSE-FFMPEG-LGPL.txt).
  - Exact FFmpeg version, source/build provenance, and key Rust crate notices are documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
  - Because FFmpeg is dynamically linked, users may drop in any ABI-compatible LGPL FFmpeg 7.1 DLLs alongside `mediadiff.exe`.
