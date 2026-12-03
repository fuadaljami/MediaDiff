use clap::Parser;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(name = "mediadiff", version, about = "Frame-accurate video comparison and metadata diff")]
struct Cli {
    /// Print side-by-side Media Info Diff and exit without launching the GUI
    #[arg(long)]
    info: bool,

    /// Output Media Info Diff as JSON (used with --info)
    #[arg(long)]
    json: bool,

    /// First media file (Stream A)
    file_a: Option<PathBuf>,

    /// Second media file (Stream B)
    file_b: Option<PathBuf>,
}

fn main() {
    let _cli = Cli::parse();
    // Milestone 1 entrypoint placeholder — verifies rsmpeg 7.1 dynamic linking
    let version = rsmpeg::avutil::version_info().to_string_lossy().into_owned();
    println!("mediadiff linked against FFmpeg {version}");
}

#[cfg(test)]
mod tests {
    #[test]
    fn links_ffmpeg_7_1_dynamically() {
        let version = rsmpeg::avutil::version_info().to_string_lossy();
        assert!(
            version.starts_with("n7.1"),
            "expected FFmpeg 7.1 LTS, got {version}"
        );
    }
}
