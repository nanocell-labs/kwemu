// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Multi-threaded background AOT `.cwasm` precompilation, serialization, and
//! optional Binaryen `wasm-opt -O3` super-optimization pool.
//!
//! Used by:
//! - `--backend aot --aot-cache <dir>`: offloads `Module::serialize()` + atomic
//!   disk writes (or `wasm-opt -O3` + `Engine::precompile_module` when
//!   `--aot-wasm-opt` is set) off the guest execution critical path.
//! - `--backend winch --winch-to-aot <dir>`: compiles emitted relocatable Wasm
//!   modules (and the harness itself) with Cranelift across `N` background
//!   worker threads while Winch executes the guest with zero stall.

use crate::engine::atomic_write;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use wasmtime::{Engine, Module};

pub enum BgJob {
    /// Already-compiled `Module` ready for fast `serialize()` + atomic write.
    SerializeModule { module: Module, dest: PathBuf },
    /// Raw Wasm bytes to compile with `cranelift_engine` (and optional
    /// `wasm-opt -O3` super-optimization) + atomic write.
    CompileWasm {
        wasm_bytes: Vec<u8>,
        fallback_module: Option<Module>,
        dest: PathBuf,
        is_mem32: bool,
    },
}

#[derive(Debug, Clone, Default)]
pub struct BgAotSummary {
    pub queued: u64,
    pub compiled: u64,
    pub cpu_ns: u64,
    pub drain_wait_ns: u64,
}

pub struct BgAotPool {
    tx: Option<mpsc::Sender<BgJob>>,
    handles: Vec<JoinHandle<()>>,
    seen_dests: HashSet<PathBuf>,
    queued: u64,
    compiled: Arc<AtomicU64>,
    cpu_ns: Arc<AtomicU64>,
    drained: bool,
    drain_wait_ns: u64,
}

impl BgAotPool {
    pub fn spawn(
        num_threads: usize,
        compile_engine: Option<Engine>,
        wasm_opt_path: Option<PathBuf>,
        wasm_opt_level: Option<String>,
    ) -> Self {
        let threads = num_threads.max(1);
        let (tx, rx) = mpsc::channel::<BgJob>();
        let rx = Arc::new(Mutex::new(rx));
        let compiled = Arc::new(AtomicU64::new(0));
        let cpu_ns = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let rx = Arc::clone(&rx);
            let engine = compile_engine.clone();
            let wasm_opt = wasm_opt_path.clone();
            let opt_level = wasm_opt_level.clone();
            let compiled = Arc::clone(&compiled);
            let cpu_ns = Arc::clone(&cpu_ns);

            handles.push(thread::spawn(move || {
                loop {
                    let job = {
                        let guard = match rx.lock() {
                            Ok(g) => g,
                            Err(_) => break,
                        };
                        match guard.recv() {
                            Ok(j) => j,
                            Err(_) => break,
                        }
                    };

                    let t0 = Instant::now();
                    let ok = match job {
                        BgJob::SerializeModule { module, dest } => {
                            if dest.exists() {
                                false
                            } else if let Ok(bytes) = module.serialize() {
                                atomic_write(&dest, &bytes).is_ok()
                            } else {
                                false
                            }
                        }
                        BgJob::CompileWasm {
                            wasm_bytes,
                            fallback_module,
                            dest,
                            is_mem32,
                        } => {
                            if dest.exists() {
                                false
                            } else if let Some(ref eng) = engine {
                                let opt_bytes = match (&wasm_opt, &opt_level) {
                                    (Some(tool), Some(lvl)) => {
                                        run_wasm_opt(tool, lvl, &wasm_bytes, is_mem32)
                                    }
                                    _ => None,
                                };
                                let input = opt_bytes.as_deref().unwrap_or(&wasm_bytes);
                                match eng.precompile_module(input) {
                                    Ok(cwasm) => atomic_write(&dest, &cwasm).is_ok(),
                                    Err(_) => {
                                        if let Some(m) = fallback_module {
                                            m.serialize()
                                                .ok()
                                                .and_then(|b| atomic_write(&dest, &b).ok())
                                                .is_some()
                                        } else if opt_bytes.is_some() {
                                            // Retry without wasm-opt if wasm-opt output failed Cranelift.
                                            eng.precompile_module(&wasm_bytes)
                                                .ok()
                                                .and_then(|b| atomic_write(&dest, &b).ok())
                                                .is_some()
                                        } else {
                                            false
                                        }
                                    }
                                }
                            } else {
                                false
                            }
                        }
                    };
                    let dt = t0.elapsed().as_nanos() as u64;
                    if ok {
                        compiled.fetch_add(1, Ordering::Relaxed);
                        cpu_ns.fetch_add(dt, Ordering::Relaxed);
                    }
                }
            }));
        }

        Self {
            tx: Some(tx),
            handles,
            seen_dests: HashSet::new(),
            queued: 0,
            compiled,
            cpu_ns,
            drained: false,
            drain_wait_ns: 0,
        }
    }

    pub fn enqueue_serialize(&mut self, module: Module, dest: PathBuf) {
        if !self.seen_dests.insert(dest.clone()) || dest.exists() {
            return;
        }
        if let Some(ref tx) = self.tx {
            if tx.send(BgJob::SerializeModule { module, dest }).is_ok() {
                self.queued += 1;
            }
        }
    }

    pub fn enqueue_compile(
        &mut self,
        wasm_bytes: Vec<u8>,
        fallback_module: Option<Module>,
        dest: PathBuf,
        is_mem32: bool,
    ) {
        if !self.seen_dests.insert(dest.clone()) || dest.exists() {
            return;
        }
        if let Some(ref tx) = self.tx {
            if tx
                .send(BgJob::CompileWasm {
                    wasm_bytes,
                    fallback_module,
                    dest,
                    is_mem32,
                })
                .is_ok()
            {
                self.queued += 1;
            }
        }
    }

    /// Close the channel and wait for all worker threads to finish committing
    /// `.cwasm` files to disk. Returns summary telemetry including how long
    /// the caller actually had to wait after guest execution finished.
    pub fn drain(&mut self) -> BgAotSummary {
        if !self.drained {
            self.drained = true;
            let t0 = Instant::now();
            self.tx.take();
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
            self.drain_wait_ns = t0.elapsed().as_nanos() as u64;
        }
        BgAotSummary {
            queued: self.queued,
            compiled: self.compiled.load(Ordering::Relaxed),
            cpu_ns: self.cpu_ns.load(Ordering::Relaxed),
            drain_wait_ns: self.drain_wait_ns,
        }
    }
}

impl Drop for BgAotPool {
    fn drop(&mut self) {
        self.drain();
    }
}

fn run_wasm_opt(wasm_opt: &Path, opt_level: &str, wasm_bytes: &[u8], is_mem32: bool) -> Option<Vec<u8>> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir().join("kwemu-wasm-opt-bg");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let pid = std::process::id();
    let in_path = tmp_dir.join(format!("in-{pid}-{seq}.wasm"));
    let out_path = tmp_dir.join(format!("out-{pid}-{seq}.wasm"));

    if std::fs::write(&in_path, wasm_bytes).is_err() {
        return None;
    }

    let mut cmd = Command::new(wasm_opt);
    cmd.arg(opt_level).args([
        "--enable-simd",
        "--enable-relaxed-simd",
        "--enable-tail-call",
        "--enable-bulk-memory",
        "--enable-sign-ext",
        "--enable-nontrapping-float-to-int",
        "--enable-mutable-globals",
        "--enable-extended-const",
        "--enable-multivalue",
        "--enable-reference-types",
        "--enable-wide-arithmetic",
    ]);
    if !is_mem32 {
        cmd.arg("--enable-memory64");
    }
    cmd.arg(&in_path).arg("-o").arg(&out_path);

    let result = cmd.output().ok().and_then(|out| {
        if out.status.success() {
            std::fs::read(&out_path).ok()
        } else {
            None
        }
    });

    let _ = std::fs::remove_file(&in_path);
    let _ = std::fs::remove_file(&out_path);
    result
}
