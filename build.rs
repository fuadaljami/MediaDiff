use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=FFMPEG_DLL_PATH");

    #[cfg(target_os = "windows")]
    if let Ok(dll_dir) = env::var("FFMPEG_DLL_PATH") {
        let src_dir = Path::new(&dll_dir);
        if !src_dir.is_dir() {
            return;
        }

        let Some(profile_dir) = env::var_os("OUT_DIR")
            .map(PathBuf::from)
            .and_then(|p| {
                p.ancestors()
                    .find(|a| a.file_name().and_then(|n| n.to_str()) == Some("build"))
                    .and_then(|b| b.parent())
                    .map(Path::to_path_buf)
            })
        else {
            return;
        };

        let target_dirs = [profile_dir.clone(), profile_dir.join("deps")];
        for dir in &target_dirs {
            let _ = fs::create_dir_all(dir);
        }

        if let Ok(entries) = fs::read_dir(src_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("dll")
                    && let Some(file_name) = path.file_name()
                {
                    let src_len = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    for dir in &target_dirs {
                        let dst = dir.join(file_name);
                        let needs_copy = dst
                            .metadata()
                            .map(|m| m.len() != src_len)
                            .unwrap_or(true);
                        if needs_copy {
                            let _ = fs::copy(&path, &dst);
                        }
                    }
                }
            }
        }
    }
}
