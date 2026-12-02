//! Cross-platform build script for `nef-rocm`.
//!
//! - On Windows / Linux with AMD HIP SDK (`HIP_PATH` or `ROCM_PATH` or `hipcc` on PATH):
//!   automatically compiles `kernels/*.hip` into `nef_rocm_kernels.dll` (Windows) or
//!   `libnef_rocm_kernels.so` (Linux) targeting `gfx1100` (override via `DOOM_SPAUN_GPU_ARCH`).
//! - Detects `rocfft` automatically; if absent, compiles with the built-in pure-HIP radix-2 FFT.
//! - On macOS (or machines without HIP SDK): succeeds cleanly so the workspace compiles and
//!   runs on `nef-cpu`, while `scripts/test_hip_kernels_mac.sh` verifies all `.hip` kernels
//!   under `clang++ -DNEF_HIP_CPU_SIM`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=DOOM_SPAUN_GPU_ARCH");
    println!("cargo:rerun-if-env-changed=DOOM_SPAUN_SKIP_HIP_BUILD");

    if env::var("DOOM_SPAUN_SKIP_HIP_BUILD").is_ok() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        return;
    }

    let hip_root = find_hip_root(&target_os);
    let hipcc = find_hipcc(&hip_root, &target_os);
    let Some(hipcc_bin) = hipcc else {
        println!(
            "cargo:warning=hipcc not found (set HIP_PATH or ROCM_PATH to build nef_rocm_kernels); building CPU-only stub"
        );
        return;
    };

    let arch = env::var("DOOM_SPAUN_GPU_ARCH").unwrap_or_else(|_| "gfx1100".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let kernels_dir = manifest_dir.join("kernels");

    let lib_filename = if target_os == "windows" {
        "nef_rocm_kernels.dll"
    } else {
        "libnef_rocm_kernels.so"
    };
    let out_lib = out_dir.join(lib_filename);

    let mut cmd = Command::new(&hipcc_bin);
    cmd.arg(format!("--offload-arch={arch}"))
        .arg("-O3")
        .arg("-std=c++17")
        .arg("-shared")
        .arg("-DNEF_BUILD_DLL")
        .arg(format!("-I{}", kernels_dir.display()));

    // Detect optional rocFFT headers & library
    let has_rocfft = detect_rocfft(&hip_root, &target_os);
    if has_rocfft {
        cmd.arg("-DNEF_HAVE_ROCFFT");
    }

    if let Some(ref root) = hip_root {
        let inc = root.join("include");
        if inc.exists() {
            cmd.arg(format!("-I{}", inc.display()));
        }
        let lib = root.join("lib");
        if lib.exists() {
            cmd.arg(format!("-L{}", lib.display()));
        }
    }

    // Single unity translation unit (`runtime_api.hip` includes the kernel sources cleanly)
    cmd.arg(kernels_dir.join("runtime_api.hip"));
    cmd.arg("-o").arg(&out_lib);

    if target_os == "windows" {
        if has_rocfft {
            if let Some(ref root) = hip_root {
                cmd.arg(root.join("lib").join("rocfft.lib"));
            } else {
                cmd.arg("-lrocfft");
            }
        }
    } else {
        cmd.arg("-fPIC");
        if has_rocfft {
            cmd.arg("-lrocfft");
        }
    }

    println!(
        "cargo:warning=Compiling HIP kernels for {} via {} (rocFFT={})",
        arch,
        hipcc_bin.display(),
        has_rocfft
    );
    let status = cmd.status();
    match status {
        Ok(s) if s.success() => {
            println!("cargo:rustc-env=NEF_ROCM_LIB_PATH={}", out_lib.display());
            // Also mirror DLL/SO next to the workspace target profile directory for easy discovery
            if let Some(profile_dir) = out_dir.ancestors().nth(3) {
                let _ = std::fs::copy(&out_lib, profile_dir.join(lib_filename));
            }
        }
        Ok(s) => {
            println!(
                "cargo:warning=hipcc exited with status {s}; HIP runtime DLL not built (you can build manually via scripts/setup_windows.ps1)"
            );
        }
        Err(e) => {
            println!("cargo:warning=failed to invoke hipcc: {e}");
        }
    }
}

fn find_hip_root(target_os: &str) -> Option<PathBuf> {
    for var in ["HIP_PATH", "ROCM_PATH"] {
        if let Ok(val) = env::var(var) {
            let p = PathBuf::from(val);
            if p.exists() {
                return Some(p);
            }
        }
    }
    if target_os == "windows" {
        let base = Path::new(r"C:\Program Files\AMD\ROCm");
        if let Ok(entries) = std::fs::read_dir(base) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            if let Some(latest) = dirs.pop() {
                return Some(latest);
            }
        }
        let legacy = PathBuf::from(r"C:\Program Files\AMD\HIP");
        if legacy.exists() {
            return Some(legacy);
        }
    } else {
        let linux_rocm = PathBuf::from("/opt/rocm");
        if linux_rocm.exists() {
            return Some(linux_rocm);
        }
    }
    None
}

fn find_hipcc(hip_root: &Option<PathBuf>, target_os: &str) -> Option<PathBuf> {
    let names: &[&str] = if target_os == "windows" {
        &["hipcc.bin.exe", "hipcc.exe", "hipcc.bat", "hipcc"]
    } else {
        &["hipcc"]
    };
    if let Some(root) = hip_root {
        let bin = root.join("bin");
        for name in names {
            let cand = bin.join(name);
            if cand.exists() {
                return Some(cand);
            }
        }
    }
    // Check PATH
    for name in names {
        if Command::new(name)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Some(PathBuf::from(name));
        }
    }
    None
}

fn detect_rocfft(hip_root: &Option<PathBuf>, target_os: &str) -> bool {
    let Some(root) = hip_root else {
        return false;
    };
    let inc_a = root.join("include").join("rocfft").join("rocfft.h");
    let inc_b = root.join("include").join("rocfft.h");
    if !inc_a.exists() && !inc_b.exists() {
        return false;
    }
    let lib_dir = root.join("lib");
    if target_os == "windows" {
        lib_dir.join("rocfft.lib").exists()
    } else {
        lib_dir.join("librocfft.so").exists()
    }
}
