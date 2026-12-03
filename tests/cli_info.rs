use std::path::{Path, PathBuf};
use std::process::Command;

use mediadiff::decoder::info::{
    self, BitRate, FrameCount, FrameRateMode, MediaDiffReport,
};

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

#[test]
fn cli_exit_code_0_for_identical_file() {
    let a = corpus_path("fps_24.mp4");
    let out = Command::new(mediadiff_bin())
        .args(["--info"])
        .arg(&a)
        .arg(&a)
        .output()
        .expect("failed to execute mediadiff");

    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("IDENTICAL"));
}

#[test]
fn cli_noise_fields_excluded_by_default_and_included_with_strict() {
    let a = corpus_path("fps_24.mp4");
    let b = corpus_path("info_noise_copy.mp4");

    // Default: noise fields (filename, mtime, encoder) excluded from exit code -> 0,
    // but displayed separately in the report.
    let out_default = Command::new(mediadiff_bin())
        .args(["--info"])
        .arg(&a)
        .arg(&b)
        .output()
        .expect("failed to execute mediadiff");
    assert_eq!(
        out_default.status.code(),
        Some(0),
        "expected exit 0 when only noise fields differ; stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_default.stdout),
        String::from_utf8_lossy(&out_default.stderr)
    );
    let stdout_default = String::from_utf8_lossy(&out_default.stdout);
    assert!(
        stdout_default.contains("Noise Differences"),
        "expected noise differences to be displayed separately:\n{stdout_default}"
    );

    // --strict: noise fields count -> exit code 1.
    let out_strict = Command::new(mediadiff_bin())
        .args(["--info", "--strict"])
        .arg(&a)
        .arg(&b)
        .output()
        .expect("failed to execute mediadiff");
    assert_eq!(out_strict.status.code(), Some(1));
}

#[test]
fn cli_exit_code_1_and_valid_json_when_metadata_differs() {
    let a = corpus_path("fps_24.mp4");
    let b = corpus_path("fps_25.mp4");

    let out = Command::new(mediadiff_bin())
        .args(["--info", "--json"])
        .arg(&a)
        .arg(&b)
        .output()
        .expect("failed to execute mediadiff");

    assert_eq!(
        out.status.code(),
        Some(1),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let report: MediaDiffReport =
        serde_json::from_slice(&out.stdout).expect("stdout must be valid MediaDiffReport JSON");
    assert!(!report.identical);
    assert!(
        report
            .diffs
            .iter()
            .any(|d| d.field == "video.primary.avg_frame_rate"),
        "expected avg_frame_rate diff, got: {:?}",
        report.diffs
    );
    assert!(
        report
            .diffs
            .iter()
            .any(|d| d.field == "video.primary.frame_count"),
        "expected frame_count diff, got: {:?}",
        report.diffs
    );
}

#[test]
fn cli_exit_code_2_on_errors_and_bad_args() {
    let a = corpus_path("fps_24.mp4");
    let missing = Path::new(env!("CARGO_MANIFEST_DIR")).join("test_corpus/does_not_exist.mp4");

    // Missing file
    let out_missing = Command::new(mediadiff_bin())
        .args(["--info"])
        .arg(&a)
        .arg(&missing)
        .output()
        .unwrap();
    assert_eq!(out_missing.status.code(), Some(2));

    // Corrupt / truncated MP4 container
    let corrupt = std::env::temp_dir().join("mediadiff_corrupt_test.mp4");
    std::fs::write(
        &corrupt,
        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00\x00\xffmoov\xde\xad\xbe\xef",
    )
    .expect("write corrupt fixture");
    let out_corrupt = Command::new(mediadiff_bin())
        .args(["--info"])
        .arg(&a)
        .arg(&corrupt)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&corrupt);
    assert_eq!(out_corrupt.status.code(), Some(2));

    // Missing second file argument
    let out_one_arg = Command::new(mediadiff_bin())
        .args(["--info"])
        .arg(&a)
        .output()
        .unwrap();
    assert_eq!(out_one_arg.status.code(), Some(2));

    // Unknown CLI flag
    let out_bad_flag = Command::new(mediadiff_bin())
        .args(["--not-a-real-flag"])
        .output()
        .unwrap();
    assert_eq!(out_bad_flag.status.code(), Some(2));
}

#[test]
fn mkv_bps_fallback_estimated_frames_and_chapters() {
    let mkv = corpus_path("mkv_bframes.mkv");
    let info = info::extract_media_info(&mkv).expect("extract mkv info");

    let primary_idx = info.primary_video_stream_index.expect("primary video");
    let vs = info
        .video_streams
        .iter()
        .find(|v| v.stream_index == primary_idx)
        .unwrap();

    // MKV video bitrate falls back to BPS-eng tag
    match &vs.bit_rate {
        BitRate::FromTag { bps, tag } => {
            assert_eq!(*bps, 285_000);
            assert!(tag.eq_ignore_ascii_case("BPS-eng"));
        }
        other => panic!("expected MKV BPS-eng tag fallback, got {other:?}"),
    }

    // MKV frame count is clearly marked as Estimated
    match vs.frame_count {
        FrameCount::Estimated(n) => {
            assert!(
                (35..=37).contains(&n),
                "expected ~36 estimated frames, got {n}"
            );
            assert!(vs.frame_count.to_string().contains("estimated"));
        }
        other => panic!("expected Estimated frame count for MKV, got {other:?}"),
    }

    // Audio stream + BPS fallback
    assert_eq!(info.audio_streams.len(), 1);
    assert_eq!(info.audio_streams[0].language.as_deref(), Some("eng"));
    assert_eq!(info.audio_streams[0].bit_rate.bps(), Some(64_000));

    // Chapters extracted
    assert_eq!(info.chapters.len(), 2);
    assert_eq!(info.chapters[0].title.as_deref(), Some("Intro"));
    assert_eq!(info.chapters[1].title.as_deref(), Some("Main"));
}

#[test]
fn attached_pic_excluded_from_primary_video_selection() {
    let mp4 = corpus_path("attached_pic.mp4");
    let info = info::extract_media_info(&mp4).expect("extract attached_pic info");

    assert!(
        info.video_streams.len() >= 2,
        "expected primary video + attached_pic stream"
    );
    assert!(
        info.video_streams.iter().any(|v| v.is_attached_pic),
        "expected an attached_pic stream"
    );

    let primary_idx = info.primary_video_stream_index.expect("primary video");
    let primary = info
        .video_streams
        .iter()
        .find(|v| v.stream_index == primary_idx)
        .unwrap();
    assert!(!primary.is_attached_pic);
    assert_eq!(primary.codec_name, "h264");
    assert_eq!((primary.width, primary.height), (160, 120));
}

#[test]
fn hdr_side_data_rotation_and_vfr_detection() {
    let hdr = corpus_path("hdr_tags.mp4");
    let hdr_info = info::extract_media_info(&hdr).expect("extract hdr_tags info");
    let vs = &hdr_info.video_streams[0];

    assert_eq!(vs.codec_name, "hevc");
    assert_eq!(vs.color.color_transfer.as_deref(), Some("smpte2084"));
    assert_eq!(vs.color.color_primaries.as_deref(), Some("bt2020"));

    let md = vs
        .hdr
        .mastering_display
        .as_ref()
        .expect("expected mastering display metadata");
    assert!(md.has_primaries && md.has_luminance);
    assert!((md.max_luminance.unwrap() - 1000.0).abs() < 1.0);

    let cll = vs
        .hdr
        .content_light_level
        .expect("expected content light level");
    assert_eq!(cll.max_cll, 1000);
    assert_eq!(cll.max_fall, 400);

    let dm = vs
        .display_matrix
        .as_ref()
        .expect("expected 90-deg display matrix");
    assert!((dm.rotation_deg.abs() - 90.0).abs() < 0.1);

    // VFR detection on vfr.mp4
    let vfr = corpus_path("vfr.mp4");
    let vfr_info = info::extract_media_info(&vfr).expect("extract vfr info");
    assert_eq!(
        vfr_info.video_streams[0].frame_rate_mode,
        FrameRateMode::Variable
    );

    // Still image detection on still.png
    let still = corpus_path("still.png");
    let still_info = info::extract_media_info(&still).expect("extract still.png info");
    assert_eq!(
        still_info.video_streams[0].frame_rate_mode,
        FrameRateMode::StillImage
    );
    assert_eq!(still_info.video_streams[0].frame_count, FrameCount::Exact(1));
}
