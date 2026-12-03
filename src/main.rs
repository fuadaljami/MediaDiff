use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use mediadiff::decoder::info::{self, DiffOptions};

#[derive(Debug, Parser)]
#[command(
    name = "mediadiff",
    version,
    about = "Frame-accurate video comparison and metadata diff"
)]
struct Cli {
    /// Print side-by-side Media Info Diff and exit without launching the GUI
    #[arg(long)]
    info: bool,

    /// Output Media Info Diff as JSON (used with --info)
    #[arg(long)]
    json: bool,

    /// Include noise fields (filename, size, mtime, encoder) in the diff exit code
    #[arg(long)]
    strict: bool,

    /// Explicitly exclude noise fields from exit code (default behavior)
    #[arg(long, conflicts_with = "strict")]
    ignore_noise: bool,

    /// Ignore additional field name or prefix (repeatable, used with --info)
    #[arg(long = "ignore-field", value_name = "FIELD")]
    ignore_fields: Vec<String>,

    /// First media file (Stream A)
    file_a: Option<PathBuf>,

    /// Second media file (Stream B)
    file_b: Option<PathBuf>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    if cli.info {
        return run_info_cli(&cli);
    }

    if let Some(ref file_a) = cli.file_a {
        if cli.file_b.is_some() {
            eprintln!(
                "note: dual-video comparison arrives in Milestone 3; opening {} in single-video viewer",
                file_a.display()
            );
        }
        return match mediadiff::app::run_single_video_viewer(file_a) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: viewer failed: {e}");
                ExitCode::from(2)
            }
        };
    }

    // Bare `mediadiff` with no arguments: print CLI usage without starting a GUI window.
    let version = rsmpeg::avutil::version_info()
        .to_string_lossy()
        .into_owned();
    println!("mediadiff linked against FFmpeg {version}");
    println!("Usage:");
    println!("  mediadiff <file>                        Open single-video GPU viewer");
    println!("  mediadiff --info <file_a> <file_b>      Headless side-by-side metadata diff");
    ExitCode::SUCCESS
}

fn run_info_cli(cli: &Cli) -> ExitCode {
    let (Some(path_a), Some(path_b)) = (&cli.file_a, &cli.file_b) else {
        eprintln!("error: `--info` requires two input files: mediadiff --info <file_a> <file_b>");
        return ExitCode::from(2);
    };

    let info_a = match info::extract_media_info(path_a) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::from(2);
        }
    };
    let info_b = match info::extract_media_info(path_b) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("error: {e:#}");
            return ExitCode::from(2);
        }
    };

    let opts = DiffOptions {
        strict: cli.strict,
        extra_ignored_fields: cli.ignore_fields.clone(),
    };
    let report = info::diff_media_info(&info_a, &info_b, &opts);

    if cli.json {
        match serde_json::to_string_pretty(&report) {
            Ok(json) => println!("{json}"),
            Err(e) => {
                eprintln!("error: failed to serialize JSON report: {e}");
                return ExitCode::from(2);
            }
        }
    } else {
        print!("{}", info::render_markdown(&report));
    }

    if report.identical {
        ExitCode::from(0)
    } else {
        ExitCode::from(1)
    }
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
