<#
.SYNOPSIS
    Generates deterministic synthetic test clips and FFmpeg 7.1 framemd5 ground truth into test_corpus/.

.DESCRIPTION
    Uses:
      - EncodeFfmpeg (defaults to PATH `ffmpeg` with libx264/libx265) ONLY to encode synthetic test fixtures.
      - RefFfmpeg (defaults to vendor/ffmpeg-7.1/bin/ffmpeg.exe) to generate all `.framemd5` ground truth
        so hashes match the exact FFmpeg 7.1 LGPL decoders linked into mediadiff.
#>
[CmdletBinding()]
param(
    [string]$EncodeFfmpeg = "ffmpeg",
    [string]$RefFfmpeg = "",
    [string]$RefFfprobe = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$OutDir = Join-Path $RepoRoot "test_corpus"
$VendorBin = Join-Path $RepoRoot "vendor\ffmpeg-7.1\bin"

if ($RefFfmpeg -eq "") {
    $vendorExe = Join-Path $VendorBin "ffmpeg.exe"
    $RefFfmpeg = if (Test-Path $vendorExe) { $vendorExe } else { $EncodeFfmpeg }
}
if ($RefFfprobe -eq "") {
    $vendorProbe = Join-Path $VendorBin "ffprobe.exe"
    $RefFfprobe = if (Test-Path $vendorProbe) { $vendorProbe } else { "ffprobe" }
}

function Invoke-Tool {
    param(
        [string]$Exe,
        [string[]]$ArgList
    )
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $Exe $($ArgList -join ' ')"
    }
}

function Write-FrameMd5 {
    param([string]$ClipPath)
    $md5Path = "$ClipPath.framemd5"
    Invoke-Tool $RefFfmpeg @(
        "-hide_banner", "-loglevel", "error", "-y",
        "-noautorotate",
        "-i", $ClipPath,
        "-map", "0:V:0",
        "-fps_mode", "passthrough",
        "-enc_time_base", "-1",
        "-f", "framemd5", $md5Path
    )
}

# Verify encoder ffmpeg has libx264
$encCheck = (& $EncodeFfmpeg -hide_banner -encoders | Out-String)
if ($encCheck -notmatch "libx264") {
    throw "Encoder ffmpeg ($EncodeFfmpeg) does not include libx264. Pass -EncodeFfmpeg <path>."
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
Write-Host "Generating deterministic synthetic corpus into $OutDir"
Write-Host "  Encode FFmpeg : $EncodeFfmpeg"
Write-Host "  Ref FFmpeg    : $RefFfmpeg"

# 1. h264_bframes_elst.mp4: libx264 with B-frames + mid-GOP edit list (AV_PKT_FLAG_DISCARD pre-roll)
$tmpElstSrc = Join-Path $OutDir "_tmp_bframes_src.mp4"
$elstMp4 = Join-Path $OutDir "h264_bframes_elst.mp4"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=162x120:rate=24:duration=2.5",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high",
    "-preset", "ultrafast", "-crf", "22", "-threads", "1",
    "-bf", "3", "-g", "20", "-keyint_min", "20", "-sc_threshold", "0", "-refs", "3",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    "-fflags", "+bitexact",
    $tmpElstSrc
)
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-ss", "0.25",
    "-i", $tmpElstSrc,
    "-t", "1.75",
    "-c", "copy",
    "-use_editlist", "1",
    "-movflags", "+faststart",
    $elstMp4
)
Remove-Item -Force $tmpElstSrc

# Assert h264_bframes_elst.mp4 genuinely has AV_PKT_FLAG_DISCARD packets and B-frames
$pktFlags = (& $RefFfprobe -hide_banner -loglevel error -select_streams v:0 -show_packets -show_entries packet=flags -of csv=p=0 $elstMp4 | Out-String)
if ($pktFlags -notmatch "D") {
    throw "Expected AV_PKT_FLAG_DISCARD ('D') packets in $elstMp4, got:`n$pktFlags"
}
$pictTypes = (& $RefFfprobe -hide_banner -loglevel error -select_streams v:0 -show_frames -show_entries frame=pict_type -of csv=p=0 $elstMp4 | Out-String)
if ($pictTypes -notmatch "(?m)^B\r?$") {
    throw "Expected B-frames in $elstMp4"
}
Write-FrameMd5 $elstMp4

# 2. h264_open_gop.mp4: Open-GOP clip (-x264-params open-gop=1) with leading B-frames
$openGopMp4 = Join-Path $OutDir "h264_open_gop.mp4"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=162x120:rate=24:duration=2.0",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high",
    "-preset", "ultrafast", "-crf", "22", "-threads", "1",
    "-bf", "3", "-g", "16", "-keyint_min", "16", "-sc_threshold", "0",
    "-x264-params", "open-gop=1",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    "-fflags", "+bitexact",
    $openGopMp4
)
Write-FrameMd5 $openGopMp4

# 3. mpegts_nonzero_pts.ts: MPEG-TS with non-zero start PTS (~10.5s + muxdelay)
$mpegTs = Join-Path $OutDir "mpegts_nonzero_pts.ts"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:duration=1.2",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "high",
    "-preset", "ultrafast", "-crf", "22", "-threads", "1",
    "-bf", "2", "-g", "12", "-keyint_min", "12", "-sc_threshold", "0",
    "-output_ts_offset", "10.5",
    "-f", "mpegts",
    $mpegTs
)
Write-FrameMd5 $mpegTs

# 4. mkv_bframes.mkv: Matroska with B-frames, audio track, chapters, and BPS/BPS-eng tags
$chaptersMeta = Join-Path $OutDir "_tmp_chapters.txt"
@"
;FFMETADATA1
title=MediaDiff MKV Test
[CHAPTER]
TIMEBASE=1/1000
START=0
END=750
title=Intro
[CHAPTER]
TIMEBASE=1/1000
START=750
END=1500
title=Main
"@ | Set-Content -Path $chaptersMeta -Encoding Ascii

$mkvPath = Join-Path $OutDir "mkv_bframes.mkv"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=162x120:rate=24:duration=1.5",
    "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
    "-i", $chaptersMeta,
    "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "2", "-map_chapters", "2",
    "-shortest",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "22", "-threads", "1",
    "-bf", "2", "-g", "12",
    "-c:a", "aac", "-b:a", "64k",
    "-metadata:s:v:0", "language=eng",
    "-metadata:s:v:0", "BPS-eng=285000",
    "-metadata:s:a:0", "language=eng",
    "-metadata:s:a:0", "title=Stereo Silence",
    "-metadata:s:a:0", "BPS=64000",
    $mkvPath
)
Remove-Item -Force $chaptersMeta
Write-FrameMd5 $mkvPath

# 5. fps_24.mp4 (48 frames = 2.0s) & fps_25.mp4 (50 frames = 2.0s)
$fps24 = Join-Path $OutDir "fps_24.mp4"
$fps25 = Join-Path $OutDir "fps_25.mp4"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24:duration=2.0",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "22", "-threads", "1",
    "-bf", "2", "-g", "12",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    $fps24
)
Write-FrameMd5 $fps24

Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25:duration=2.0",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "22", "-threads", "1",
    "-bf", "2", "-g", "12",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    $fps25
)
Write-FrameMd5 $fps25

# 6. vfr.mp4: Variable frame rate (non-uniform PTS deltas: 33ms, 83ms, 100ms)
$vfrMp4 = Join-Path $OutDir "vfr.mp4"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=30:duration=0.8",
    "-vf", "setpts='(N*0.033 + if(gt(N,7),(N-7)*0.050,0) + if(gt(N,15),(N-15)*0.017,0))/TB'",
    "-fps_mode", "vfr",
    "-video_track_timescale", "90000",
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "22", "-threads", "1",
    "-bf", "2", "-g", "8",
    $vfrMp4
)
Write-FrameMd5 $vfrMp4

# 7. 10-bit planar clips: yuv420p10le.mp4 & yuv422p10le.mp4 (162x120 -> odd chroma width 81)
$yuv420p10 = Join-Path $OutDir "yuv420p10le.mp4"
$yuv422p10 = Join-Path $OutDir "yuv422p10le.mp4"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=162x120:rate=24:duration=1.25",
    "-c:v", "libx264", "-pix_fmt", "yuv420p10le", "-profile:v", "high10",
    "-preset", "ultrafast", "-crf", "20", "-threads", "1",
    "-bf", "2", "-g", "15",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    $yuv420p10
)
Write-FrameMd5 $yuv420p10

Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=162x120:rate=24:duration=1.25",
    "-c:v", "libx264", "-pix_fmt", "yuv422p10le", "-profile:v", "high422",
    "-preset", "ultrafast", "-crf", "20", "-threads", "1",
    "-bf", "2", "-g", "15",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    $yuv422p10
)
Write-FrameMd5 $yuv422p10

# 8. yuv444p.mp4: 8-bit 4:4:4 planar clip
$yuv444p = Join-Path $OutDir "yuv444p.mp4"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=162x120:rate=24:duration=1.0",
    "-c:v", "libx264", "-pix_fmt", "yuv444p", "-profile:v", "high444",
    "-preset", "ultrafast", "-crf", "20", "-threads", "1",
    "-bf", "2", "-g", "12",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
    $yuv444p
)
Write-FrameMd5 $yuv444p

# 9. mjpeg_odd_161x121.mov: odd width & height (161x121) yuvj420p MJPEG
$mjpegOdd = Join-Path $OutDir "mjpeg_odd_161x121.mov"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "rgbtestsrc=size=161x121:rate=24:duration=0.75",
    "-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "5",
    $mjpegOdd
)
Write-FrameMd5 $mjpegOdd

# 10. attached_pic.mp4 (MP4 with embedded JPEG cover art) + still.png (rgba) + still_rgb24.png (rgb24 fallback)
$coverJpg = Join-Path $OutDir "_tmp_cover.jpg"
$attachedMp4 = Join-Path $OutDir "attached_pic.mp4"
$stillPng = Join-Path $OutDir "still.png"
$stillRgb24 = Join-Path $OutDir "still_rgb24.png"

Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "smptebars=size=128x128:rate=1:duration=1",
    "-frames:v", "1", "-c:v", "mjpeg", "-q:v", "5",
    $coverJpg
)
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24:duration=1.0",
    "-i", $coverJpg,
    "-map", "0:v:0", "-map", "1:v:0",
    "-c:v:0", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "22", "-threads", "1",
    "-c:v:1", "copy", "-disposition:v:1", "attached_pic",
    $attachedMp4
)
Remove-Item -Force $coverJpg
Write-FrameMd5 $attachedMp4

Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "smptebars=size=160x120:rate=1:duration=1",
    "-frames:v", "1", "-pix_fmt", "rgba",
    $stillPng
)
Write-FrameMd5 $stillPng

Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "smptebars=size=160x120:rate=1:duration=1",
    "-frames:v", "1", "-pix_fmt", "rgb24",
    $stillRgb24
)
Write-FrameMd5 $stillRgb24

# 11. hdr_tags.mp4: HEVC 10-bit with Mastering Display + MaxCLL side data + 90-deg display rotation + chapters
$hdrMeta = Join-Path $OutDir "_tmp_hdr_chapters.txt"
@"
;FFMETADATA1
[CHAPTER]
TIMEBASE=1/1000
START=0
END=500
title=HDR Part 1
[CHAPTER]
TIMEBASE=1/1000
START=500
END=1000
title=HDR Part 2
"@ | Set-Content -Path $hdrMeta -Encoding Ascii

$hdrMp4 = Join-Path $OutDir "hdr_tags.mp4"
$hdrTmp = Join-Path $OutDir "_tmp_hdr.mp4"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=24:duration=1.0",
    "-i", $hdrMeta,
    "-map", "0:v:0", "-map_chapters", "1",
    "-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-preset", "ultrafast", "-crf", "24",
    "-x265-params", "log-level=error:hdr-opt=1:repeat-headers=1:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400",
    "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-color_range", "tv",
    $hdrTmp
)
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-display_rotation", "90",
    "-i", $hdrTmp,
    "-c", "copy",
    "-map", "0",
    $hdrMp4
)
Remove-Item -Force $hdrTmp
Remove-Item -Force $hdrMeta
Write-FrameMd5 $hdrMp4

# 12. info_noise_copy.mp4: same media streams as fps_24.mp4, differing only in noise fields (filename, mtime, encoder tag)
$noiseCopy = Join-Path $OutDir "info_noise_copy.mp4"
Invoke-Tool $EncodeFfmpeg @(
    "-hide_banner", "-loglevel", "error", "-y",
    "-i", $fps24,
    "-c", "copy",
    "-metadata:s:v:0", "encoder=MediaDiffNoiseTestEncoder",
    $noiseCopy
)

Write-Host "Synthetic test corpus generated successfully:"
Get-ChildItem -Path $OutDir | Sort-Object Name | Format-Table Name, Length -AutoSize
