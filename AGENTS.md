# MediaDiff (`mediadiff`) — Locked Project Rules (v0.1)

## Build & Dependency Guardrails
- **Rust Edition:** `2024`. Binary name: `mediadiff`.
- **FFmpeg Bindings (`rsmpeg`):** Pin to FFmpeg 7.1 LTS using `default-features = false, features = ["ffmpeg7_1"]` in `Cargo.toml` (never default features, which target FFmpeg 8).
- **Dynamic LGPL Linking Only:** `ffmpeg7_1` only selects bindings—it does not enforce LGPL or dynamic linking. Use `FFMPEG_DLL_PATH` on Windows with BtbN `n7.1` `win64-lgpl-shared` (copy `lib/*.lib` next to `bin/*.dll`), or `link_system_ffmpeg` for local macOS/Linux dev. On Windows, ensure the DLL directory is also on `PATH` (or copied next to test binaries) so `cargo test` does not fail with `0xc0000135`. Never statically link or bundle GPL FFmpeg builds (`--enable-gpl` / `x264` / `x265`).
- **GPU Crate (`eframe::wgpu`):** Always use `eframe::wgpu` directly via `egui_wgpu::CallbackTrait`. Do NOT add a separate `wgpu` crate. Set `eframe::NativeOptions::multisampling = 0`.
- **File Dialogs (`rfd`):** Keep default features enabled. Spawn dialogs strictly on the main thread (`AsyncFileDialog` spawned on main thread, awaited off-thread for UI).
- **Headless CLI First:** `mediadiff --info` must parse args (`clap`), run `src/decoder/info.rs`, print Markdown/table or `--json`, and exit BEFORE touching `winit`/`wgpu`. Exit codes: `0` = identical, `1` = metadata differs, `2` = error (missing file, corrupt container, invalid args). Noise fields (`filename`, `size`, `mtime`, `encoder`) are displayed separately and excluded from the exit code by default; pass `--strict` to include them. Do not add `#![windows_subsystem = "windows"]` until release packaging adds a `.com` CLI wrapper.
- **Concurrency:** Two plain `std::thread` decoders (no `Decoder` trait), `Mutex<Option<SeekTarget>> + Condvar` for coalesced seeks, bounded `std::sync::mpsc` for UI notifications.

## Decoder, Sync & Media Info Rules (`src/decoder/`)
- **Stream Selection & Safe Stream Access:** Always access `AVFormatContextInput` streams through `format_streams()` / `format_streams_mut()` (guarding `nb_streams == 0 || streams.is_null()` against `rsmpeg` null-slice UB on corrupt/empty containers). Ignore `AV_DISPOSITION_ATTACHED_PIC` (embedded cover art) when selecting the primary video stream. Handle 1-frame still images gracefully.
- **MP4 Edit Lists & `AV_PKT_FLAG_DISCARD`:**
  - **Decoder:** NEVER skip sending `AV_PKT_FLAG_DISCARD` packets to `avcodec_send_packet()` (discarded pre-roll IDRs are required reference frames). Decode them and drop output frames carrying `AV_FRAME_FLAG_DISCARD` after `avcodec_receive_frame()`.
  - **Background Indexer:** Open a separate read-only `AVFormatContext` (`AVDISCARD_ALL` on non-video streams, clean cancellation on file swap). Do not assign display `frame_index` to `AV_PKT_FLAG_DISCARD` packets, but track their preceding keyframe seek position so seeking to frame 0 hits the discarded IDR. Sort indexed display entries by PTS (not decode order).
- **Overflow-Safe Integer Timestamps:** Convert `AVRational` `time_base` to integer nanoseconds (`i64`) using `i128` intermediate math (or `av_rescale_q`)—never `f64`. Normalize by the first non-discard decoded frame's `best_effort_timestamp`.
- **Never Cache Raw `AVFrame` Handles:** Use a byte-budgeted decoded frame cache per stream (256–512 MB cap, minimum 2 frames). Copy YUV planes out of `AVFrame` into tightly packed top-down `Vec<u8>` buffers, stripping `AVFrame.linesize` padding and flipping negative strides during copy. Store `pict_type` (`I`/`P`/`B`) and packet size for the HUD.
- **Lockstep & Command Separation:** Separate coalesced `Seek { target, epoch }` from sequential `Advance`. Support Frame-Index Lockstep (default) and PTS Sync, plus `±N` frame offset (`[` / `]`). Always reply to every `sync_epoch`—return `EpochResult::OutOfBounds { clamped_frame }` when offset/EOF pushes a stream out of range.
- **Threading:** Software decode only with `FF_THREAD_FRAME` enabled and per-worker thread count capped at `(cores / 4).clamp(2, 4)`.
- **Media Info Diff (`src/decoder/info.rs`):** Pure `rsmpeg` (no `libmediainfo`). Match streams by type, language, and disposition (never naive index; codec is a soft score and single candidates per class always pair). Include HDR metadata (Mastering Display, MaxCLL, Dolby Vision), chapters, and tags. Fall back to MKV `BPS`/`BPS-eng` tags when `bit_rate == 0`, mark estimated frame counts clearly, display noise fields (`filename`, `size`, `mtime`, `encoder`) separately while excluding them from the exit code by default, and support `--strict` to include them.

## GPU Pipeline Rules (`src/renderer/`)
- **Two-Pass Pipeline:**
  - **Pass 1 (Convert — runs in `CallbackTrait::prepare()` ONLY when `frame_generation_id` changes):**
    - Upload planar 8-bit (`R8Unorm`) and 10-bit (`R16Uint` + `textureLoad`, explicitly matching `AV_PIX_FMT_YUV{420,422,444}P10LE` so `P10BE`/`P010LE`/`P12LE` route cleanly to fallback) across 4:2:0, 4:2:2, and 4:4:4 with odd chroma dimensions `(w+1)>>1` and `chroma_location` siting offset.
    - For 10-bit `R16Uint` U/V planes (where hardware linear sampling is unavailable), implement a manual 4-tap bilinear helper in WGSL so 10-bit matches 8-bit chroma quality and honors `chroma_location`.
    - Pass precomputed per-stream `(y_offset, y_scale, c_offset, c_scale)` uniforms from Rust in exact raw integer units (8-bit limited: `16, 219, 128, 224`; 10-bit limited: `64, 876, 512, 896`; full: `0, max, 1<<(D-1), max`) to eliminate 8-bit vs. 10-bit chroma neutral bias.
    - Output signal-referred (gamma-encoded) `Rgba16Float` with normalized decoded `Y` stored directly in `.a` (computed luma for RGB `swscale` fallback) for plane-true Luma Diff. Show a visible HUD badge whenever `swscale` fallback triggers.
  - **Color Handling:** Apply per-stream `AVColorSpace` and `AVColorRange` (treat `yuvj*` as full range; infer SD as BT.601 and HD as BT.709 limited when unspecified, labeling `(inferred)` vs. `(tagged)` with manual overrides). Detect PQ/HLG transfer tags and show an un-tonemapped SDR preview warning.
  - **Pass 2 (Compose — runs in `paint()`):**
    - Guard against `0×0` minimized windows AND collapsed/out-of-bounds `clip_rect_in_pixels()` (e.g., side panel dragged across viewport; clamp to `screen_descriptor.size_in_pixels` before `set_viewport` / `set_scissor_rect`).
    - Put pan/zoom, DAR, `AV_PKT_DATA_DISPLAYMATRIX` 2×2 rotation/flip (`AVFrame` side data → `codecpar->coded_side_data`), and mismatched-resolution scaling (smaller → larger, Nearest/Bilinear toggle + Diff resolution warning) into ONE shared Rust coordinate transform helper used by both Pass 2 uniforms and the CPU Cursor Pixel Probe.
    - Compute Split Wipe, Side-by-Side (single quad), Diff (`abs(A-B) * boost` + threshold), plane-true Luma Diff (`abs(a.a - b.a) * boost`), Onion Skin, and Tab Flicker in perceptual gamma space. Emit `alpha = 1.0`.
    - Clamp RGB to `[0.0, 1.0]` before applying `srgb_to_linear` when `RenderState::target_format.is_srgb()` is true (prevents `pow(negative, 2.4)` NaNs).
- **UX Essentials:** Cursor Pixel Probe (raw YUV/RGB/Δ from cached CPU frame via shared transform), Swap A ↔ B (`X`), Reload (`F5`), nearest-neighbor zoom above 200%.

## Verification & Workflow
- **Milestone 1 Gate:** Pass `framemd5` integration tests (sequential + random/backward seeks on `libx264` MP4 with B-frames/edit list, MKV, 24 vs. 25 fps, VFR, 10-bit `yuv420p10le`/`yuv422p10le`, attached cover art) AND `mediadiff --info` CLI/unit tests before building any UI.
- **Milestone 2 Gate:** Add headless `wgpu` shader tests (falling back to `force_fallback_adapter: true` for WARP/Lavapipe on GPU-less CI) verifying Pass 1 + Pass 2 output within 1 LSB across BT.601/709/2020, Limited/Full, 4:2:0/4:2:2/4:4:4, and 8-bit/10-bit.
- Run `cargo clippy --all-targets` and `cargo test` before declaring any milestone complete.