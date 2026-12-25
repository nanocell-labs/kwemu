// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Records the exact resolved `wasmtime` crate version from `Cargo.lock` for
//! `kwemu-wasmtime probe`.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=Cargo.lock");
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());
    let lock_path = manifest_dir.join("Cargo.lock");
    let version = std::fs::read_to_string(&lock_path)
        .ok()
        .and_then(|s| extract_wasmtime_version(&s))
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=KWEMU_WASMTIME_DEP_VERSION={version}");
}

fn extract_wasmtime_version(lock: &str) -> Option<String> {
    let mut in_wasmtime = false;
    for line in lock.lines() {
        let trimmed = line.trim();
        if trimmed == "[[package]]" {
            in_wasmtime = false;
        } else if trimmed == r#"name = "wasmtime""# {
            in_wasmtime = true;
        } else if in_wasmtime && trimmed.starts_with("version = ") {
            let v = trimmed
                .trim_start_matches("version = ")
                .trim_matches('"')
                .to_string();
            return Some(v);
        }
    }
    None
}
