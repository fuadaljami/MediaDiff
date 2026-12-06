# Third-Party Notices

MediaDiff (`mediadiff` v0.1.0) is licensed under **MIT OR Apache-2.0** (see [LICENSE](LICENSE)).
This document lists the third-party software components dynamically linked or compiled into MediaDiff.

---

## 1. FFmpeg 7.1 LTS (Dynamically Linked Shared Libraries)

- **Component:** FFmpeg (`avcodec-61.dll`, `avdevice-61.dll`, `avfilter-10.dll`, `avformat-61.dll`, `avutil-59.dll`, `swresample-5.dll`, `swscale-8.dll`)
- **Version:** `n7.1.5-12-g1fdbca85aa-20260731` (FFmpeg 7.1 LTS series)
  - `libavutil 59.39.100`, `libavcodec 61.19.101`, `libavformat 61.7.103`, `libavdevice 61.3.100`, `libavfilter 10.5.100`, `libswscale 8.3.100`, `libswresample 5.3.100`
- **Copyright:** Copyright (c) 2000–2026 the FFmpeg developers
- **License:** GNU Lesser General Public License — FFmpeg's base license is **LGPL v2.1 or later**; the bundled BtbN `win64-lgpl-shared` build is configured with `--enable-version3` (and strictly without `--enable-gpl`, `libx264`, `libx265`, `libxavs2`, or `libxvid`), placing the distributed DLLs under **LGPL v3.0**. The verbatim license text shipped with this FFmpeg build is included in [`LICENSE-FFMPEG-LGPL.txt`](LICENSE-FFMPEG-LGPL.txt).
- **Linking Method:** MediaDiff dynamically links against the FFmpeg shared libraries at runtime (never statically linked). Users may replace the colocated `*.dll` files with any ABI-compatible LGPL FFmpeg 7.1 shared build.
- **Source & Build Provenance:**
  - Upstream FFmpeg source: <https://ffmpeg.org/> and <https://git.ffmpeg.org/ffmpeg.git> (branch `release/7.1`, commit `1fdbca85aa`)
  - Windows shared binary distribution: BtbN FFmpeg-Builds (<https://github.com/BtbN/FFmpeg-Builds>), archive `ffmpeg-n7.1-latest-win64-lgpl-shared-7.1.zip` (build date `20260731`, built with `x86_64-w64-mingw32-gcc 15.2.0`, `--enable-shared --disable-static --enable-version3`, no `--enable-gpl`).
  - FFmpeg is a trademark of Fabrice Bellard, originator of the FFmpeg project.

---

## 2. Key Rust Crates

The following Rust crates (and their transitive dependencies recorded in `Cargo.lock`) are compiled into `mediadiff`:

| Crate | Version | License | Role |
|---|---|---|---|
| `eframe` / `egui` | `0.37.0` | MIT OR Apache-2.0 | Application shell, immediate-mode UI, and `egui-wgpu` integration |
| `wgpu` | `30.0.2` | MIT OR Apache-2.0 | Cross-platform GPU rendering (Pass 1 YUV convert + Pass 2 compose) via `eframe::wgpu` |
| `rfd` | `0.18.0` | MIT | Native OS asynchronous file dialogs |
| `rsmpeg` | `0.18.0+ffmpeg.8.0` (`ffmpeg7_1` feature) | MIT | Safe Rust wrapper around FFmpeg 7.1 C APIs |
| `rusty_ffmpeg` | `0.16.7+ffmpeg.8` | MIT | Low-level FFI bindings to FFmpeg 7.1 shared libraries |
| `clap` | `4.6.10` | MIT OR Apache-2.0 | Command-line argument parsing (`--info`, `--json`, `--strict`, etc.) |
| `serde` / `serde_json` | `1.0.229` / `1.0.154` | MIT OR Apache-2.0 | Media Info Diff serialization (`--json`) |
| `image` | `0.25.10` | MIT OR Apache-2.0 | Image decoding support (transitive via `eframe`/`egui`) |
| `bytemuck` | `1.25.2` | Zlib OR Apache-2.0 OR MIT | Zero-copy GPU uniform buffer casting |
| `pollster` | `1.0.3` | Apache-2.0 OR MIT | Minimal executor for off-thread `rfd` async dialogs and headless GPU tests |
| `anyhow` | `1.0.105` | MIT OR Apache-2.0 | Error context propagation |
| `thiserror` | `2.0.21` | MIT OR Apache-2.0 | Typed error definitions |

Full dependency versions and checksums are locked in `Cargo.lock`.
