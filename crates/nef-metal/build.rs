use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/metal_bridge.h");
    println!("cargo:rerun-if-changed=src/metal_bridge.mm");
    println!("cargo:rerun-if-changed=shaders/nef_kernels.metal");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let mm_src = manifest_dir.join("src").join("metal_bridge.mm");
    let obj_path = out_dir.join("metal_bridge.o");
    let lib_path = out_dir.join("libnef_metal_bridge.a");

    let status = Command::new("clang++")
        .args([
            "-std=c++17",
            "-O3",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
        ])
        .arg(manifest_dir.join("src"))
        .arg("-c")
        .arg(&mm_src)
        .arg("-o")
        .arg(&obj_path)
        .status()
        .expect("failed to invoke clang++ for nef-metal bridge");
    if !status.success() {
        panic!("clang++ failed to compile src/metal_bridge.mm");
    }

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar for libnef_metal_bridge.a");
    if !ar_status.success() {
        panic!("ar failed to archive libnef_metal_bridge.a");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=nef_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=c++");
}
