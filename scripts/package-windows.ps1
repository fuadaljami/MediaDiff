<#
.SYNOPSIS
    Stages and compresses the portable Windows x64 release package for MediaDiff.

.DESCRIPTION
    Creates dist/mediadiff-v<Version>-windows-x64/ containing:
      - target/release/mediadiff.exe
      - Required runtime FFmpeg 7.1 LGPL shared DLLs from vendor/ffmpeg-7.1/bin/
      - README.md, LICENSE, THIRD_PARTY_NOTICES.md, and LICENSE-FFMPEG-LGPL.txt
    and compresses it to dist/mediadiff-v<Version>-windows-x64.zip.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/package-windows.ps1
#>
[CmdletBinding()]
param(
    [string]$Version = "0.1.1",
    [string]$ReleaseExe = "",
    [string]$FfmpegBinDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ($ReleaseExe -eq "") {
    $ReleaseExe = Join-Path $RepoRoot "target\release\mediadiff.exe"
}
if ($FfmpegBinDir -eq "") {
    $FfmpegBinDir = Join-Path $RepoRoot "vendor\ffmpeg-7.1\bin"
}

$FfmpegRoot = Split-Path -Parent $FfmpegBinDir
$PackageName = "mediadiff-v$Version-windows-x64"
$DistRoot = Join-Path $RepoRoot "dist"
$StageDir = Join-Path $DistRoot $PackageName
$ZipPath = Join-Path $DistRoot "$PackageName.zip"

# 1. Validate required inputs
if (-not (Test-Path $ReleaseExe)) {
    throw "Release binary not found at $ReleaseExe. Run 'cargo build --release --offline' first."
}
if (-not (Test-Path $FfmpegBinDir)) {
    throw "FFmpeg bin directory not found at $FfmpegBinDir."
}

# Verify bundled FFmpeg is strictly LGPL (never GPL)
$FfmpegExe = Join-Path $FfmpegBinDir "ffmpeg.exe"
if (Test-Path $FfmpegExe) {
    $verOut = (& $FfmpegExe -hide_banner -version | Out-String)
    if ($verOut -match "--enable-gpl") {
        throw "Refusing to package GPL FFmpeg build from $FfmpegBinDir! Only LGPL builds are permitted."
    }
}

$RequiredDllPrefixes = @(
    "avcodec-",
    "avdevice-",
    "avfilter-",
    "avformat-",
    "avutil-",
    "swresample-",
    "swscale-"
)

$AllDlls = @(Get-ChildItem -Path $FfmpegBinDir -Filter "*.dll" -File)
foreach ($prefix in $RequiredDllPrefixes) {
    $matched = @($AllDlls | Where-Object { $_.Name -like "$prefix*.dll" })
    if ($matched.Count -eq 0) {
        throw "Required FFmpeg runtime DLL matching '$prefix*.dll' not found in $FfmpegBinDir."
    }
}

$DocFiles = @(
    (Join-Path $RepoRoot "README.md"),
    (Join-Path $RepoRoot "LICENSE"),
    (Join-Path $RepoRoot "THIRD_PARTY_NOTICES.md")
)
foreach ($doc in $DocFiles) {
    if (-not (Test-Path $doc)) {
        throw "Required release documentation file missing: $doc"
    }
}

$FfmpegLicenseSrc = Join-Path $RepoRoot "LICENSE-FFMPEG-LGPL.txt"
if (-not (Test-Path $FfmpegLicenseSrc)) {
    $vendorLicense = Join-Path $FfmpegRoot "LICENSE.txt"
    if (Test-Path $vendorLicense) {
        $FfmpegLicenseSrc = $vendorLicense
    } else {
        throw "FFmpeg LGPL license file missing (checked LICENSE-FFMPEG-LGPL.txt and vendor/ffmpeg-7.1/LICENSE.txt)."
    }
}

# 2. Clean and stage dist/<PackageName>/
if (Test-Path $StageDir) {
    Remove-Item -Recurse -Force $StageDir
}
if (Test-Path $ZipPath) {
    Remove-Item -Force $ZipPath
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

# Copy release executable
Copy-Item -Path $ReleaseExe -Destination (Join-Path $StageDir "mediadiff.exe") -Force

# Copy only required runtime DLLs (all 7 FFmpeg shared libraries + any extra runtime DLL deps if present)
foreach ($dll in $AllDlls) {
    Copy-Item -Path $dll.FullName -Destination (Join-Path $StageDir $dll.Name) -Force
}

# Copy documentation and license files
foreach ($doc in $DocFiles) {
    Copy-Item -Path $doc -Destination (Join-Path $StageDir (Split-Path -Leaf $doc)) -Force
}
Copy-Item -Path $FfmpegLicenseSrc -Destination (Join-Path $StageDir "LICENSE-FFMPEG-LGPL.txt") -Force

# 3. Compress staged directory into portable ZIP
Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal -Force

$zipInfo = Get-Item $ZipPath
Write-Host "Staged portable package: $StageDir"
Write-Host "Created archive:         $($zipInfo.FullName) ($([Math]::Round($zipInfo.Length / 1MB, 2)) MB / $($zipInfo.Length) bytes)"
Write-Host ""
Write-Host "Package contents:"
Get-ChildItem -Path $StageDir -File | Sort-Object Name | ForEach-Object {
    Write-Host ("  {0,-32} {1,12:N0} bytes" -f $_.Name, $_.Length)
}
