<#
.SYNOPSIS
    Documents and reproduces the offline LGPL FFmpeg 7.1 + LLVM 20 setup for MediaDiff on Windows.

.DESCRIPTION
    Configures:
      - vendor/ffmpeg-7.1/ from a BtbN FFmpeg n7.1 win64-lgpl-shared build (strictly LGPL, never GPL)
      - Copies vendor/ffmpeg-7.1/lib/*.lib next to vendor/ffmpeg-7.1/bin/*.dll for rusty_ffmpeg MSVC linking
      - vendor/llvm-20/ (libclang.dll for bindgen)
      - .cargo/config.toml with relative = true paths

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/setup-ffmpeg.ps1 -FfmpegZip path\to\ffmpeg-n7.1-latest-win64-lgpl-shared-7.1.zip -LlvmDir "C:\Program Files\LLVM"
#>
[CmdletBinding()]
param(
    [string]$FfmpegZip = "",
    [string]$FfmpegUrl = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n7.1-latest-win64-lgpl-shared-7.1.zip",
    [string]$LlvmDir = "",
    [switch]$DownloadFfmpeg
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VendorDir = Join-Path $RepoRoot "vendor"
$FfmpegRoot = Join-Path $VendorDir "ffmpeg-7.1"
$LlvmRoot = Join-Path $VendorDir "llvm-20"
$CargoDir = Join-Path $RepoRoot ".cargo"
$CargoConfig = Join-Path $CargoDir "config.toml"

New-Item -ItemType Directory -Force -Path $VendorDir | Out-Null

# 1. Prepare vendor/ffmpeg-7.1 (LGPL shared only)
if ($FfmpegZip -ne "" -or $DownloadFfmpeg) {
    $zipPath = $FfmpegZip
    if ($DownloadFfmpeg -and $zipPath -eq "") {
        $zipPath = Join-Path $env:TEMP "ffmpeg-n7.1-win64-lgpl-shared.zip"
        Write-Host "Downloading BtbN FFmpeg 7.1 LGPL shared build..."
        Invoke-WebRequest -Uri $FfmpegUrl -OutFile $zipPath
    }
    if (-not (Test-Path $zipPath)) {
        throw "FFmpeg archive not found: $zipPath"
    }
    $extractTmp = Join-Path $env:TEMP ("mediadiff-ffmpeg-" + [Guid]::NewGuid().ToString("N"))
    Expand-Archive -Path $zipPath -DestinationPath $extractTmp -Force
    $topDir = Get-ChildItem -Path $extractTmp -Directory | Select-Object -First 1
    if ($null -eq $topDir) {
        throw "Unexpected FFmpeg archive structure in $zipPath"
    }
    if (Test-Path $FfmpegRoot) {
        Remove-Item -Recurse -Force $FfmpegRoot
    }
    Move-Item -Path $topDir.FullName -Destination $FfmpegRoot
    Remove-Item -Recurse -Force $extractTmp
}

if (-not (Test-Path (Join-Path $FfmpegRoot "bin\avcodec-61.dll"))) {
    throw "Missing $FfmpegRoot\bin\avcodec-61.dll. Pass -DownloadFfmpeg or -FfmpegZip <path-to-n7.1-win64-lgpl-shared.zip>."
}

# Verify strictly LGPL (never GPL)
$ffmpegExe = Join-Path $FfmpegRoot "bin\ffmpeg.exe"
if (Test-Path $ffmpegExe) {
    $verOut = (& $ffmpegExe -hide_banner -version | Out-String)
    if ($verOut -match "--enable-gpl") {
        throw "Refusing GPL FFmpeg build in $FfmpegRoot! MediaDiff requires BtbN n7.1 win64-lgpl-shared."
    }
    if ($verOut -notmatch "n7\.1") {
        Write-Warning "FFmpeg version in $FfmpegRoot does not look like n7.1 LTS."
    }
}

# Copy lib/*.lib next to bin/*.dll as required by rusty_ffmpeg FFMPEG_DLL_PATH on Windows MSVC
$libDir = Join-Path $FfmpegRoot "lib"
$binDir = Join-Path $FfmpegRoot "bin"
Get-ChildItem -Path $libDir -Filter "*.lib" | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination (Join-Path $binDir $_.Name) -Force
}

# 2. Prepare / verify vendor/llvm-20
if ($LlvmDir -ne "") {
    if (-not (Test-Path (Join-Path $LlvmDir "bin\libclang.dll"))) {
        throw "libclang.dll not found under $LlvmDir\bin"
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $LlvmRoot "bin") | Out-Null
    Copy-Item -Path (Join-Path $LlvmDir "bin\libclang.dll") -Destination (Join-Path $LlvmRoot "bin\libclang.dll") -Force
    if (Test-Path (Join-Path $LlvmDir "lib\clang")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $LlvmRoot "lib") | Out-Null
        Copy-Item -Recurse -Force -Path (Join-Path $LlvmDir "lib\clang") -Destination (Join-Path $LlvmRoot "lib\clang")
    }
}

if (-not (Test-Path (Join-Path $LlvmRoot "bin\libclang.dll"))) {
    throw "Missing $LlvmRoot\bin\libclang.dll. Pass -LlvmDir <LLVM-20-install-dir> or populate vendor/llvm-20/bin/libclang.dll."
}

# 3. Write .cargo/config.toml with relative = true
New-Item -ItemType Directory -Force -Path $CargoDir | Out-Null
$configContent = @"
[env]
FFMPEG_DLL_PATH = { value = "vendor/ffmpeg-7.1/bin", relative = true }
FFMPEG_INCLUDE_DIR = { value = "vendor/ffmpeg-7.1/include", relative = true }
LIBCLANG_PATH = { value = "vendor/llvm-20/bin", relative = true }
"@
Set-Content -Path $CargoConfig -Value $configContent -Encoding Ascii -NoNewline

Write-Host "MediaDiff FFmpeg 7.1 LGPL + LLVM 20 environment verified:"
Write-Host "  FFMPEG_DLL_PATH    = vendor/ffmpeg-7.1/bin"
Write-Host "  FFMPEG_INCLUDE_DIR = vendor/ffmpeg-7.1/include"
Write-Host "  LIBCLANG_PATH      = vendor/llvm-20/bin"
Write-Host "  .cargo/config.toml written."
