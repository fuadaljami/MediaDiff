use std::path::{Path, PathBuf};

use mediadiff::decoder::pts_to_ns;
use mediadiff::decoder::sync::{SyncCoordinator, SyncMode};
use mediadiff::decoder::types::{FramePlanes, PlanarYuvFormat};
use mediadiff::decoder::worker::{DecoderWorker, EpochResult, SeekTarget, WorkerEvent};
use rsmpeg::ffi;

#[derive(Debug, Clone)]
struct FrameMd5Line {
    pts: i64,
    size: usize,
    md5: String,
}

#[derive(Debug)]
struct FrameMd5File {
    time_base: ffi::AVRational,
    frames: Vec<FrameMd5Line>,
}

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

fn parse_framemd5(clip_path: &Path) -> FrameMd5File {
    let md5_path = PathBuf::from(format!("{}.framemd5", clip_path.display()));
    let content = std::fs::read_to_string(&md5_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", md5_path.display()));

    let mut time_base = ffi::AVRational { num: 1, den: 25 };
    let mut frames = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#tb 0:") {
            let mut parts = rest.trim().split('/');
            let num: i32 = parts.next().unwrap().trim().parse().unwrap();
            let den: i32 = parts.next().unwrap().trim().parse().unwrap();
            time_base = ffi::AVRational { num, den };
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        assert!(
            cols.len() >= 6,
            "unexpected framemd5 line in {}: {trimmed}",
            md5_path.display()
        );
        let pts: i64 = cols[2].parse().unwrap();
        let size: usize = cols[4].parse().unwrap();
        let md5 = cols[5].to_ascii_lowercase();
        frames.push(FrameMd5Line { pts, size, md5 });
    }

    assert!(
        !frames.is_empty(),
        "no frames parsed from {}",
        md5_path.display()
    );
    FrameMd5File { time_base, frames }
}

fn assert_sequential_matches_framemd5(clip_name: &str) {
    let path = corpus_path(clip_name);
    let expected = parse_framemd5(&path);
    let worker = DecoderWorker::spawn(&path)
        .unwrap_or_else(|e| panic!("failed to open {clip_name}: {e:#}"));

    // Assert the background indexer agrees with the worker's authoritative
    // first-decoded-frame `best_effort_timestamp` origin.
    let indexed = worker
        .wait_until_indexed()
        .unwrap_or_else(|e| panic!("indexer failed on {clip_name}: {e:#}"));
    assert_eq!(
        indexed.len(),
        expected.frames.len(),
        "{clip_name}: indexer frame count mismatch"
    );
    let indexer_origin = worker
        .indexer_first_display_pts()
        .expect("indexer_first_display_pts")
        .expect("non-empty clip must have first_display_pts");
    assert_eq!(
        worker.stream_info().origin_pts,
        indexer_origin,
        "{clip_name}: worker first-decoded-frame origin_pts != indexer first_display_pts"
    );

    let ref_origin_pts = expected.frames[0].pts;
    let mut epoch = 1_u64;

    // Frame 0 via Seek(FrameIndex(0)) (cache-warmed during open)
    worker.submit_seek(SeekTarget::FrameIndex(0), epoch);
    let f0 = match worker.recv_epoch(epoch).unwrap() {
        EpochResult::Frame(f) => f,
        other => panic!("{clip_name}: expected Frame 0, got {other:?}"),
    };
    assert_eq!(f0.frame_index, 0);
    assert_eq!(f0.pts_ns, 0);
    assert_eq!(
        f0.planes.md5_hex(),
        expected.frames[0].md5,
        "{clip_name} frame 0 MD5 mismatch"
    );
    assert_eq!(
        f0.planes.byte_size(),
        expected.frames[0].size,
        "{clip_name} frame 0 raw byte size mismatch"
    );

    // Remaining frames sequentially via Advance
    for (idx, exp) in expected.frames.iter().enumerate().skip(1) {
        epoch += 1;
        worker.submit_advance(epoch);
        let frame = match worker.recv_epoch(epoch).unwrap() {
            EpochResult::Frame(f) => f,
            other => panic!("{clip_name}: expected frame {idx}, got {other:?}"),
        };
        assert_eq!(frame.frame_index, idx, "{clip_name}: frame_index mismatch");
        assert_eq!(
            frame.planes.md5_hex(),
            exp.md5,
            "{clip_name}: frame {idx} MD5 mismatch"
        );
        assert_eq!(
            frame.planes.byte_size(),
            exp.size,
            "{clip_name}: frame {idx} byte size mismatch"
        );

        // Normalize framemd5 PTS relative to Frame 0 and compare in integer nanoseconds.
        let expected_pts_ns =
            pts_to_ns(exp.pts - ref_origin_pts, expected.time_base).unwrap_or(0);
        assert_eq!(
            frame.pts_ns, expected_pts_ns,
            "{clip_name}: frame {idx} normalized pts_ns mismatch"
        );
    }

    // One more Advance must return OutOfBounds clamped to the last frame.
    epoch += 1;
    worker.submit_advance(epoch);
    match worker.recv_epoch(epoch).unwrap() {
        EpochResult::OutOfBounds {
            clamped_frame,
            total_frames,
            ..
        } => {
            assert_eq!(total_frames, expected.frames.len());
            let last = clamped_frame.expect("clamped last frame");
            assert_eq!(last.frame_index, expected.frames.len() - 1);
            assert_eq!(last.planes.md5_hex(), expected.frames.last().unwrap().md5);
        }
        other => panic!("{clip_name}: expected OutOfBounds past EOF, got {other:?}"),
    }
}

#[test]
fn sequential_framemd5_all_corpus_clips() {
    let clips = [
        "h264_bframes_elst.mp4",
        "h264_open_gop.mp4",
        "mpegts_nonzero_pts.ts",
        "mkv_bframes.mkv",
        "fps_24.mp4",
        "fps_25.mp4",
        "vfr.mp4",
        "yuv420p10le.mp4",
        "yuv422p10le.mp4",
        "yuv444p.mp4",
        "mjpeg_odd_161x121.mov",
        "attached_pic.mp4",
        "hdr_tags.mp4",
        "still.png",
    ];
    for clip in clips {
        assert_sequential_matches_framemd5(clip);
    }
}

#[test]
fn odd_mjpeg_and_10bit_formats_use_expected_planar_layouts() {
    // 161x121 yuvj420p MJPEG -> Yuv420p8 with odd chroma (81x61) and JPEG full range
    let mjpeg = DecoderWorker::spawn(corpus_path("mjpeg_odd_161x121.mov")).unwrap();
    mjpeg.submit_seek(SeekTarget::FrameIndex(0), 1);
    let EpochResult::Frame(f) = mjpeg.recv_epoch(1).unwrap() else {
        panic!("expected frame 0");
    };
    assert_eq!((f.width, f.height), (161, 121));
    assert_eq!(f.color_info.color_range, ffi::AVCOL_RANGE_JPEG);
    match &f.planes {
        FramePlanes::PlanarYuv { format, y, u, v } => {
            assert_eq!(*format, PlanarYuvFormat::Yuv420p8);
            assert_eq!(y.len(), 161 * 121);
            assert_eq!(u.len(), 81 * 61);
            assert_eq!(v.len(), 81 * 61);
        }
        other => panic!("expected native PlanarYuv for yuvj420p, got {other:?}"),
    }

    // yuv422p10le 162x120 -> Yuv422p10le with 2 bytes/sample and odd chroma width 81
    let p10 = DecoderWorker::spawn(corpus_path("yuv422p10le.mp4")).unwrap();
    p10.submit_seek(SeekTarget::FrameIndex(0), 1);
    let EpochResult::Frame(f10) = p10.recv_epoch(1).unwrap() else {
        panic!("expected frame 0");
    };
    match &f10.planes {
        FramePlanes::PlanarYuv { format, y, u, v } => {
            assert_eq!(*format, PlanarYuvFormat::Yuv422p10le);
            assert_eq!(y.len(), 162 * 120 * 2);
            assert_eq!(u.len(), 81 * 120 * 2);
            assert_eq!(v.len(), 81 * 120 * 2);
        }
        other => panic!("expected native Yuv422p10le, got {other:?}"),
    }

    // rgb24 PNG routes cleanly through swscale RGBA8 fallback with swscale_used == true
    let rgb24 = DecoderWorker::spawn(corpus_path("still_rgb24.png")).unwrap();
    rgb24.submit_seek(SeekTarget::FrameIndex(0), 1);
    let EpochResult::Frame(frgb) = rgb24.recv_epoch(1).unwrap() else {
        panic!("expected frame 0");
    };
    match &frgb.planes {
        FramePlanes::Rgba8Fallback {
            rgba,
            source_pix_fmt,
            swscale_used,
        } => {
            assert!(*swscale_used, "expected swscale fallback for rgb24");
            assert_eq!(source_pix_fmt, "rgb24");
            assert_eq!(rgba.len(), 160 * 120 * 4);
        }
        other => panic!("expected Rgba8Fallback for rgb24, got {other:?}"),
    }
}

fn assert_random_seeks_match_framemd5(clip_name: &str, targets: &[usize]) {
    let path = corpus_path(clip_name);
    let expected = parse_framemd5(&path);
    let ref_origin_pts = expected.frames[0].pts;

    // Tiny byte budget (1 byte -> retains only the minimum 2 frames) so jumps across
    // GOPs and back to Frame 0 are forced through real FFmpeg seeks rather than cache hits.
    let worker = DecoderWorker::spawn_with_cache_budget(&path, 1)
        .unwrap_or_else(|e| panic!("failed to open {clip_name}: {e:#}"));

    for (epoch, &idx) in (1_u64..).zip(targets.iter()) {
        assert!(
            idx < expected.frames.len(),
            "{clip_name}: test target {idx} >= {}",
            expected.frames.len()
        );
        worker.submit_seek(SeekTarget::FrameIndex(idx as i64), epoch);
        let frame = match worker.recv_epoch(epoch).unwrap() {
            EpochResult::Frame(f) => f,
            other => panic!("{clip_name}: seek to {idx} returned {other:?}"),
        };
        assert_eq!(frame.frame_index, idx, "{clip_name}: seek frame_index mismatch");
        assert_eq!(
            frame.planes.md5_hex(),
            expected.frames[idx].md5,
            "{clip_name}: random seek to frame {idx} MD5 mismatch"
        );
        let expected_pts_ns =
            pts_to_ns(expected.frames[idx].pts - ref_origin_pts, expected.time_base).unwrap_or(0);
        assert_eq!(
            frame.pts_ns, expected_pts_ns,
            "{clip_name}: random seek to frame {idx} pts_ns mismatch"
        );
    }
}

#[test]
fn random_and_backward_seeks_match_framemd5_including_frame_zero() {
    // MP4 edit list + B-frames: repeatedly seek backward to Frame 0 (requires discarded pre-roll IDR!)
    // and mid-GOP B-frames.
    let elst_len = parse_framemd5(&corpus_path("h264_bframes_elst.mp4")).frames.len();
    assert_random_seeks_match_framemd5(
        "h264_bframes_elst.mp4",
        &[elst_len - 1, 0, elst_len / 2, 1, elst_len - 2, 0, 5, 2, 19, 14, 0],
    );

    // Open-GOP (-x264-params open-gop=1): seek directly to leading B-frames around GOP boundaries (16, 32).
    let og_len = parse_framemd5(&corpus_path("h264_open_gop.mp4")).frames.len();
    assert_random_seeks_match_framemd5(
        "h264_open_gop.mp4",
        &[og_len - 1, 15, 14, 13, 16, 17, 31, 30, 32, 0, 15, 1],
    );

    // MPEG-TS with non-zero start PTS (~11.9s)
    let ts_len = parse_framemd5(&corpus_path("mpegts_nonzero_pts.ts")).frames.len();
    assert_random_seeks_match_framemd5(
        "mpegts_nonzero_pts.ts",
        &[ts_len - 1, 0, ts_len / 2, 5, ts_len - 2, 12, 0],
    );

    // MKV with B-frames
    let mkv_len = parse_framemd5(&corpus_path("mkv_bframes.mkv")).frames.len();
    assert_random_seeks_match_framemd5(
        "mkv_bframes.mkv",
        &[mkv_len - 1, 0, 17, 3, 25, 1, 0],
    );

    // VFR clip
    let vfr_len = parse_framemd5(&corpus_path("vfr.mp4")).frames.len();
    assert_random_seeks_match_framemd5(
        "vfr.mp4",
        &[vfr_len - 1, 0, 12, 4, 18, 1, 0],
    );

    // 10-bit planar clips
    let p10_420_len = parse_framemd5(&corpus_path("yuv420p10le.mp4")).frames.len();
    assert_random_seeks_match_framemd5(
        "yuv420p10le.mp4",
        &[p10_420_len - 1, 0, 15, 2, 20, 0],
    );
    let p10_422_len = parse_framemd5(&corpus_path("yuv422p10le.mp4")).frames.len();
    assert_random_seeks_match_framemd5(
        "yuv422p10le.mp4",
        &[p10_422_len - 1, 0, 15, 2, 20, 0],
    );

    // 8-bit 4:4:4 planar clip
    let yuv444_len = parse_framemd5(&corpus_path("yuv444p.mp4")).frames.len();
    assert_random_seeks_match_framemd5(
        "yuv444p.mp4",
        &[yuv444_len - 1, 0, 12, 3, 18, 0],
    );

    // Odd-dimension 161x121 yuvj420p MJPEG clip
    let mjpeg_len = parse_framemd5(&corpus_path("mjpeg_odd_161x121.mov")).frames.len();
    assert_random_seeks_match_framemd5(
        "mjpeg_odd_161x121.mov",
        &[mjpeg_len - 1, 0, mjpeg_len / 2, 1, mjpeg_len - 2, 0],
    );

    // HEVC 10-bit HDR clip with 90-deg display matrix
    let hdr_len = parse_framemd5(&corpus_path("hdr_tags.mp4")).frames.len();
    assert_random_seeks_match_framemd5(
        "hdr_tags.mp4",
        &[hdr_len - 1, 0, 12, 2, 19, 0],
    );

    // 24 fps, 25 fps, and attached_pic clips
    let fps24_len = parse_framemd5(&corpus_path("fps_24.mp4")).frames.len();
    assert_random_seeks_match_framemd5("fps_24.mp4", &[fps24_len - 1, 0, 24, 5, 0]);
    let fps25_len = parse_framemd5(&corpus_path("fps_25.mp4")).frames.len();
    assert_random_seeks_match_framemd5("fps_25.mp4", &[fps25_len - 1, 0, 25, 6, 0]);
    let att_len = parse_framemd5(&corpus_path("attached_pic.mp4")).frames.len();
    assert_random_seeks_match_framemd5("attached_pic.mp4", &[att_len - 1, 0, 11, 2, 0]);
}

#[test]
fn forward_keyframe_decode_populates_cache_for_backward_stepping() {
    let path = corpus_path("h264_bframes_elst.mp4");
    let expected = parse_framemd5(&path);
    let worker = DecoderWorker::spawn(&path).unwrap();

    // Verify per-worker thread cap adheres to `(cores / 4).clamp(2, 4)`.
    let tc = worker.stream_info().thread_count;
    assert!((2..=4).contains(&tc), "expected thread_count in 2..=4, got {tc}");

    // Jump straight to frame 30 (well past SHORT_FORWARD_DECODE_LIMIT so it triggers
    // a single keyframe seek + forward decode to 30, populating intermediate frames in cache).
    worker.submit_seek(SeekTarget::FrameIndex(30), 1);
    let EpochResult::Frame(f30) = worker.recv_epoch(1).unwrap() else {
        panic!("expected frame 30");
    };
    assert_eq!(f30.planes.md5_hex(), expected.frames[30].md5);
    let gen30 = f30.generation_id;
    let seeks_at_30 = worker.keyframe_seek_count();
    let decoded_at_30 = worker.decoded_frame_count();
    assert!(
        seeks_at_30 <= 1,
        "expected at most 1 keyframe seek to reach frame 30, got {seeks_at_30}"
    );

    // Step backward across the GOP (29 -> 28 -> 27): every step MUST hit FrameCache
    // with ZERO additional keyframe seeks and ZERO additional frame decodes.
    for (epoch, idx) in [(2_u64, 29_usize), (3, 28), (4, 27)] {
        worker.submit_seek(SeekTarget::FrameIndex(idx as i64), epoch);
        let EpochResult::Frame(f) = worker.recv_epoch(epoch).unwrap() else {
            panic!("expected cached frame {idx}");
        };
        assert_eq!(f.planes.md5_hex(), expected.frames[idx].md5);
        assert!(
            f.generation_id < gen30,
            "expected frame {idx} served from cache populated before frame 30 (gen {} vs {})",
            f.generation_id,
            gen30
        );
    }

    assert_eq!(
        worker.keyframe_seek_count(),
        seeks_at_30,
        "backward stepping inside GOP must not trigger additional keyframe re-decodes"
    );
    assert_eq!(
        worker.decoded_frame_count(),
        decoded_at_30,
        "backward stepping inside GOP must hit FrameCache with zero extra AVCodec decodes"
    );
}

#[test]
fn frame_index_seek_waiting_on_indexer_wakes_immediately_on_newer_seek_and_drop() {
    use std::time::{Duration, Instant};

    let path = corpus_path("h264_bframes_elst.mp4");
    let expected = parse_framemd5(&path);

    // Case 1: Worker blocks in indexer Condvar waiting for frame 30; a newer seek to cached
    // Frame 0 wakes it immediately WITHOUT unpausing the indexer.
    {
        let worker = DecoderWorker::spawn_with_options(&path, 64 * 1024 * 1024, true).unwrap();
        worker.submit_seek(SeekTarget::FrameIndex(30), 1);

        let wait_start = Instant::now();
        while worker.indexer_waiter_count() == 0 {
            assert!(
                wait_start.elapsed() < Duration::from_secs(2),
                "worker did not enter indexer Condvar wait"
            );
            std::thread::yield_now();
        }

        // Submit newer seek to Frame 0 while the indexer is still paused.
        let interrupt_start = Instant::now();
        worker.submit_seek(SeekTarget::FrameIndex(0), 2);

        let ev1 = worker.recv_event().unwrap();
        let ev2 = worker.recv_event().unwrap();
        assert!(
            interrupt_start.elapsed() < Duration::from_secs(1),
            "newer seek stalled waiting on paused indexer"
        );

        match ev1 {
            WorkerEvent::EpochCompleted {
                epoch: 1,
                result: EpochResult::Superseded,
            } => {}
            other => panic!("expected epoch 1 Superseded on interrupt, got {other:?}"),
        }
        match ev2 {
            WorkerEvent::EpochCompleted {
                epoch: 2,
                result: EpochResult::Frame(f),
            } => {
                assert_eq!(f.frame_index, 0);
                assert_eq!(f.planes.md5_hex(), expected.frames[0].md5);
            }
            other => panic!("expected epoch 2 Frame(0), got {other:?}"),
        }
    }

    // Case 2: Dropping the worker while blocked in indexer Condvar wakes and joins immediately.
    {
        let worker = DecoderWorker::spawn_with_options(&path, 64 * 1024 * 1024, true).unwrap();
        worker.submit_seek(SeekTarget::FrameIndex(30), 1);

        let wait_start = Instant::now();
        while worker.indexer_waiter_count() == 0 {
            assert!(
                wait_start.elapsed() < Duration::from_secs(2),
                "worker did not enter indexer Condvar wait before drop"
            );
            std::thread::yield_now();
        }

        let drop_start = Instant::now();
        drop(worker);
        assert!(
            drop_start.elapsed() < Duration::from_secs(1),
            "dropping DecoderWorker while waiting on paused indexer stalled"
        );
    }
}

#[test]
fn dual_stream_sync_24_vs_25_fps_lockstep_offset_pts_and_oob() {
    let path_a = corpus_path("fps_24.mp4"); // 48 frames (2.0s)
    let path_b = corpus_path("fps_25.mp4"); // 50 frames (2.0s)
    let ref_a = parse_framemd5(&path_a);
    let ref_b = parse_framemd5(&path_b);

    let mut coord = SyncCoordinator::open(&path_a, &path_b).unwrap();
    assert_eq!(coord.sync_mode(), SyncMode::FrameIndex);

    // 1. Frame-Index Lockstep at frame 10
    let ep = coord.seek_frame(10);
    let (ra, rb) = coord.recv_pair_for_epoch(ep).unwrap();
    let (EpochResult::Frame(fa), EpochResult::Frame(fb)) = (ra, rb) else {
        panic!("expected Frame pair at 10");
    };
    assert_eq!(fa.frame_index, 10);
    assert_eq!(fb.frame_index, 10);
    assert_eq!(fa.planes.md5_hex(), ref_a.frames[10].md5);
    assert_eq!(fb.planes.md5_hex(), ref_b.frames[10].md5);

    // 2. Sequential step_forward uses Advance -> frame 11 on both
    let ep = coord.step_forward();
    let (ra, rb) = coord.recv_pair_for_epoch(ep).unwrap();
    let (EpochResult::Frame(fa), EpochResult::Frame(fb)) = (ra, rb) else {
        panic!("expected Frame pair at 11");
    };
    assert_eq!((fa.frame_index, fb.frame_index), (11, 11));
    assert_eq!(fa.planes.md5_hex(), ref_a.frames[11].md5);
    assert_eq!(fb.planes.md5_hex(), ref_b.frames[11].md5);

    // 3. Past-EOF OutOfBounds on Stream A (frame 49 exists on B, not on 48-frame A)
    let ep = coord.seek_frame(49);
    let (ra, rb) = coord.recv_pair_for_epoch(ep).unwrap();
    match ra {
        EpochResult::OutOfBounds {
            clamped_frame,
            total_frames,
            ..
        } => {
            assert_eq!(total_frames, 48);
            let clamped = clamped_frame.expect("clamped last frame on A");
            assert_eq!(clamped.frame_index, 47);
            assert_eq!(clamped.planes.md5_hex(), ref_a.frames[47].md5);
        }
        other => panic!("expected OutOfBounds on A at frame 49, got {other:?}"),
    }
    let EpochResult::Frame(fb) = rb else {
        panic!("expected Frame 49 on B");
    };
    assert_eq!(fb.frame_index, 49);
    assert_eq!(fb.planes.md5_hex(), ref_b.frames[49].md5);

    // 4. Positive frame offset (+5) pushing B past EOF while A is in bounds (frame 46 -> B=51)
    coord.set_frame_offset(5);
    let ep = coord.seek_frame(46);
    let (ra, rb) = coord.recv_pair_for_epoch(ep).unwrap();
    let EpochResult::Frame(fa) = ra else {
        panic!("expected Frame 46 on A");
    };
    assert_eq!(fa.frame_index, 46);
    match rb {
        EpochResult::OutOfBounds {
            clamped_frame,
            total_frames,
            ..
        } => {
            assert_eq!(total_frames, 50);
            assert_eq!(clamped_frame.unwrap().frame_index, 49);
        }
        other => panic!("expected OutOfBounds on B with +5 offset, got {other:?}"),
    }

    // 5. Negative frame offset (-3) pushing B below 0 at frame 1 -> clamped to 0
    coord.set_frame_offset(-3);
    let ep = coord.seek_frame(1);
    let (ra, rb) = coord.recv_pair_for_epoch(ep).unwrap();
    let EpochResult::Frame(fa) = ra else {
        panic!("expected Frame 1 on A");
    };
    assert_eq!(fa.frame_index, 1);
    match rb {
        EpochResult::OutOfBounds { clamped_frame, .. } => {
            let clamped = clamped_frame.expect("clamped frame 0 on B");
            assert_eq!(clamped.frame_index, 0);
            assert_eq!(clamped.planes.md5_hex(), ref_b.frames[0].md5);
        }
        other => panic!("expected OutOfBounds on B with -3 offset, got {other:?}"),
    }

    // 6. PTS Sync at t = 1.0s (1_000_000_000 ns): 24 fps -> frame 24, 25 fps -> frame 25
    coord.set_frame_offset(0);
    coord.set_sync_mode(SyncMode::Pts);
    let ep = coord.seek_pts_ns(1_000_000_000);
    let (ra, rb) = coord.recv_pair_for_epoch(ep).unwrap();
    let (EpochResult::Frame(fa), EpochResult::Frame(fb)) = (ra, rb) else {
        panic!("expected Frame pair at 1.0s in PTS Sync");
    };
    assert_eq!(fa.frame_index, 24);
    assert_eq!(fb.frame_index, 25);
    assert_eq!(fa.planes.md5_hex(), ref_a.frames[24].md5);
    assert_eq!(fb.planes.md5_hex(), ref_b.frames[25].md5);

    // 7. PTS Sync past EOF (5.0s) -> both OutOfBounds clamped to last frame
    let ep = coord.seek_pts_ns(5_000_000_000);
    let (ra, rb) = coord.recv_pair_for_epoch(ep).unwrap();
    assert!(matches!(ra, EpochResult::OutOfBounds { .. }));
    assert!(matches!(rb, EpochResult::OutOfBounds { .. }));
}

#[test]
fn dual_stream_pts_sync_vfr_paired_with_cfr() {
    let path_vfr = corpus_path("vfr.mp4");
    let path_cfr = corpus_path("fps_24.mp4");
    let ref_vfr = parse_framemd5(&path_vfr);
    let ref_cfr = parse_framemd5(&path_cfr);

    let mut coord = SyncCoordinator::open(&path_vfr, &path_cfr).unwrap();
    coord.set_sync_mode(SyncMode::Pts);

    let vfr_entries = coord.stream_a().wait_until_indexed().unwrap();
    // Pick a VFR frame in the slower segment (frame 16) and seek both streams to its exact pts_ns
    let target_vfr_idx = 16;
    let target_ns = vfr_entries[target_vfr_idx].pts_ns;

    let ep = coord.seek_pts_ns(target_ns);
    let (ra, rb) = coord.recv_pair_for_epoch(ep).unwrap();
    let (EpochResult::Frame(fa), EpochResult::Frame(fb)) = (ra, rb) else {
        panic!("expected Frame pair for VFR/CFR PTS sync");
    };

    assert_eq!(fa.frame_index, target_vfr_idx);
    assert_eq!(fa.pts_ns, target_ns);
    assert_eq!(fa.planes.md5_hex(), ref_vfr.frames[target_vfr_idx].md5);

    // CFR stream must be at the greatest frame whose pts_ns <= target_ns
    assert!(fb.pts_ns <= target_ns);
    assert_eq!(fb.planes.md5_hex(), ref_cfr.frames[fb.frame_index].md5);
    if fb.frame_index + 1 < ref_cfr.frames.len() {
        let next_cfr_ns = pts_to_ns(
            ref_cfr.frames[fb.frame_index + 1].pts - ref_cfr.frames[0].pts,
            ref_cfr.time_base,
        )
        .unwrap();
        assert!(
            next_cfr_ns > target_ns,
            "expected next CFR frame ({next_cfr_ns}) > target_ns ({target_ns})"
        );
    }
}

#[test]
fn deterministic_rapid_seek_coalescing() {
    let path = corpus_path("h264_bframes_elst.mp4");
    let expected = parse_framemd5(&path);
    let worker = DecoderWorker::spawn(&path).unwrap();

    // Pause worker command dispatch deterministically before queuing a burst of commands.
    worker.set_dispatch_paused(true);

    worker.submit_seek(SeekTarget::FrameIndex(5), 1);
    worker.submit_seek(SeekTarget::FrameIndex(12), 2);
    worker.submit_seek(SeekTarget::FrameIndex(20), 3);
    worker.submit_seek(SeekTarget::FrameIndex(3), 4);
    worker.submit_advance(5);
    worker.submit_seek(SeekTarget::FrameIndex(18), 6);

    // Resume dispatch: epochs 1..=5 must be Superseded, epoch 6 must return Frame 18.
    worker.set_dispatch_paused(false);

    let mut seen = std::collections::BTreeMap::new();
    for _ in 0..6 {
        let WorkerEvent::EpochCompleted { epoch, result } = worker.recv_event().unwrap();
        seen.insert(epoch, result);
    }

    for ep in 1..=5 {
        assert!(
            matches!(seen.get(&ep), Some(EpochResult::Superseded)),
            "expected epoch {ep} to be Superseded, got {:?}",
            seen.get(&ep)
        );
    }
    match seen.get(&6) {
        Some(EpochResult::Frame(f)) => {
            assert_eq!(f.frame_index, 18);
            assert_eq!(f.planes.md5_hex(), expected.frames[18].md5);
        }
        other => panic!("expected epoch 6 to return Frame 18, got {other:?}"),
    }
}
