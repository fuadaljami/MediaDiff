use std::path::{Path, PathBuf};
use std::process::Command;

use mediadiff::decoder::info::{self, DiffOptions};
use mediadiff::decoder::worker::{DecoderWorker, SeekTarget};

fn corpus_path(name: &str) -> PathBuf {
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("test_corpus")
        .join(name);
    assert!(
        p.is_file(),
        "missing corpus fixture `{}` — run `powershell -ExecutionPolicy Bypass -File scripts/gen-corpus.ps1` first",
        p.display()
    );
    p
}

fn mediadiff_bin() -> &'static str {
    env!("CARGO_BIN_EXE_mediadiff")
}

/// Deterministic xorshift64* PRNG (no external crate needed).
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

/// Exercises both `extract_media_info` + `diff_media_info` and `DecoderWorker`
/// (open, index, seek 0, advance, seek 5) on an arbitrary potentially-corrupt file.
/// Must NEVER panic or trigger null-pointer UB; errors are returned cleanly.
fn exercise_in_process(corrupt_path: &Path, valid_ref: &info::MediaInfo) {
    if let Ok(parsed) = info::extract_media_info(corrupt_path) {
        let report = info::diff_media_info(valid_ref, &parsed, &DiffOptions::default());
        let _ = info::render_markdown(&report);
        let _ = serde_json::to_string(&report);
    }

    if let Ok(worker) = DecoderWorker::spawn(corrupt_path) {
        let _ = worker.wait_until_indexed();
        worker.submit_seek(SeekTarget::FrameIndex(0), 1);
        let _ = worker.recv_epoch(1);
        worker.submit_advance(2);
        let _ = worker.recv_epoch(2);
        worker.submit_seek(SeekTarget::FrameIndex(5), 3);
        let _ = worker.recv_epoch(3);
    }
}

/// Runs `mediadiff --info` subprocess against a valid reference + corrupt candidate and
/// asserts exit code is strictly one of 0, 1, or 2 (never a crash/abort signal).
fn exercise_cli(valid_path: &Path, corrupt_path: &Path) {
    let out = Command::new(mediadiff_bin())
        .args(["--info"])
        .arg(valid_path)
        .arg(corrupt_path)
        .output()
        .expect("failed to launch mediadiff CLI");

    let code = out.status.code();
    assert!(
        matches!(code, Some(0) | Some(1) | Some(2)),
        "mediadiff --info crashed on `{}` with status {:?}\nstderr: {}",
        corrupt_path.display(),
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn truncation_sweep_exits_cleanly_without_panics_or_ub() {
    let tmp_dir = std::env::temp_dir().join("mediadiff_truncation_sweep");
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let valid_path = corpus_path("fps_24.mp4");
    let valid_ref = info::extract_media_info(&valid_path).unwrap();

    let sources = [
        ("h264_bframes_elst.mp4", "mp4"),
        ("mkv_bframes.mkv", "mkv"),
        ("mpegts_nonzero_pts.ts", "ts"),
        ("hdr_tags.mp4", "mp4"),
        ("mjpeg_odd_161x121.mov", "mov"),
        ("still.png", "png"),
    ];

    for (clip_name, ext) in sources {
        let bytes = std::fs::read(corpus_path(clip_name)).unwrap();
        let len = bytes.len();
        let offsets = [
            0usize,
            1,
            4,
            8,
            16,
            32,
            64,
            128,
            512,
            1024,
            len / 4,
            len / 2,
            len.saturating_sub(17),
        ];

        for (i, &cut) in offsets.iter().enumerate() {
            let cut = cut.min(len);
            let out_path = tmp_dir.join(format!("{clip_name}.trunc_{i}.{ext}"));
            std::fs::write(&out_path, &bytes[..cut]).unwrap();

            exercise_in_process(&out_path, &valid_ref);
            // Spot-check CLI subprocess across key truncation offsets (empty, tiny header, mid-file)
            if matches!(cut, 0 | 16 | 128) || i == offsets.len() - 1 {
                exercise_cli(&valid_path, &out_path);
            }

            let _ = std::fs::remove_file(&out_path);
        }
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn random_garbage_and_corrupt_headers_exit_cleanly_without_panics_or_ub() {
    let tmp_dir = std::env::temp_dir().join("mediadiff_garbage_sweep");
    std::fs::create_dir_all(&tmp_dir).unwrap();

    let valid_path = corpus_path("fps_24.mp4");
    let valid_ref = info::extract_media_info(&valid_path).unwrap();

    let mut rng = Rng(0xD1FF_2026_CAFE_BABE);

    // 1. Pure random garbage across sizes and container extensions
    let specs: &[(&str, usize)] = &[
        ("mp4", 0),
        ("mp4", 12),
        ("mp4", 256),
        ("mp4", 4096),
        ("mkv", 64),
        ("mkv", 2048),
        ("ts", 188),
        ("ts", 1880),
        ("mov", 512),
        ("png", 128),
    ];

    for (idx, &(ext, size)) in specs.iter().enumerate() {
        let mut buf = vec![0u8; size];
        rng.fill_bytes(&mut buf);
        let p = tmp_dir.join(format!("rand_{idx}.{ext}"));
        std::fs::write(&p, &buf).unwrap();

        exercise_in_process(&p, &valid_ref);
        exercise_cli(&valid_path, &p);

        let _ = std::fs::remove_file(&p);
    }

    // 2. Valid container magic signatures followed by random garbage
    let headers: &[(&str, &[u8])] = &[
        // MP4 ftyp + corrupt moov
        ("mp4", b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\xffmoov"),
        // Matroska EBML header
        ("mkv", b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\xf7\x81\x01\x42\xf2\x81\x04"),
        // PNG signature + corrupt IHDR
        ("png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"),
        // MPEG-TS sync bytes
        ("ts", b"\x47\x40\x00\x10\x00\x00\xb0\x0d"),
    ];

    for (idx, &(ext, prefix)) in headers.iter().enumerate() {
        let mut buf = Vec::with_capacity(prefix.len() + 512);
        buf.extend_from_slice(prefix);
        let mut tail = vec![0u8; 512];
        rng.fill_bytes(&mut tail);
        buf.extend_from_slice(&tail);

        let p = tmp_dir.join(format!("magic_garbage_{idx}.{ext}"));
        std::fs::write(&p, &buf).unwrap();

        exercise_in_process(&p, &valid_ref);
        exercise_cli(&valid_path, &p);

        let _ = std::fs::remove_file(&p);
    }

    // 3. Zero-filled files with media extensions
    for ext in ["mp4", "mkv", "ts", "png"] {
        let p = tmp_dir.join(format!("zeros.{ext}"));
        std::fs::write(&p, vec![0u8; 1024]).unwrap();
        exercise_in_process(&p, &valid_ref);
        exercise_cli(&valid_path, &p);
        let _ = std::fs::remove_file(&p);
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
