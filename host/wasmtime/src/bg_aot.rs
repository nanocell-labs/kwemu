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
use clap::ValueEnum;
use sha2::{Digest, Sha256};
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use wasmtime::{Engine, Module};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum BgQos {
    /// macOS `QOS_CLASS_UTILITY (0x11)` — can run on P-cores or E-cores.
    Utility,
    /// macOS `QOS_CLASS_BACKGROUND (0x09)` — strictly E-cores on Apple Silicon,
    /// zero P-core L2 cache contention with foreground execution.
    Background,
}

/// Hint macOS QoS scheduler to keep the foreground guest execution thread on an
/// uncontended P-core (`QOS_CLASS_USER_INTERACTIVE = 0x21`).
pub fn set_thread_qos_foreground() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        unsafe {
            let _ = pthread_set_qos_class_self_np(0x21, 0);
        }
    }
}

/// Hint macOS QoS scheduler for background AOT precompilation / prefetch threads.
pub fn set_thread_qos_background(qos: BgQos) {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        let class = match qos {
            BgQos::Utility => 0x11,
            BgQos::Background => 0x09,
        };
        unsafe {
            let _ = pthread_set_qos_class_self_np(class, 0);
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = qos;
    }
}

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
    /// Raw Wasm bytes whose SHA-256 hash, dedup, `dest.exists()` check, and
    /// `.idx` hash recording all happen off the foreground thread (`--winch-to-aot`).
    CompileWasmRaw {
        wasm_bytes: Vec<u8>,
        dir: PathBuf,
        is_mem32: bool,
        seq: u64,
    },
    /// Small metadata file write (e.g. `guest-*.idx` prefetch manifest).
    WriteFile { bytes: Vec<u8>, dest: PathBuf },
}

struct PrioritizedJob {
    /// Priority key for LPT (Longest Processing Time first) scheduling:
    /// larger `.wasm` modules compile first to minimize tail drain wait.
    priority: usize,
    seq: u64,
    job: BgJob,
}

impl PartialEq for PrioritizedJob {
    fn eq(&self, other: &Self) -> bool {
        self.priority == other.priority && self.seq == other.seq
    }
}
impl Eq for PrioritizedJob {}

impl PartialOrd for PrioritizedJob {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for PrioritizedJob {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

struct QueueState {
    heap: BinaryHeap<PrioritizedJob>,
    closed: bool,
}

#[derive(Debug, Clone, Default)]
pub struct BgAotSummary {
    pub queued: u64,
    pub compiled: u64,
    pub cpu_ns: u64,
    pub drain_wait_ns: u64,
}

pub struct BgAotPool {
    queue: Arc<(Mutex<QueueState>, Condvar)>,
    handles: Vec<JoinHandle<()>>,
    harness_handle: Option<JoinHandle<()>>,
    seen_dests: HashSet<PathBuf>,
    worker_recorded_hashes: Arc<Mutex<Vec<(u64, String)>>>,
    draining: Arc<AtomicBool>,
    queued: u64,
    next_seq: u64,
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
        qos: BgQos,
    ) -> Self {
        let threads = num_threads.max(1);
        let queue = Arc::new((
            Mutex::new(QueueState {
                heap: BinaryHeap::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let worker_seen_hashes = Arc::new(Mutex::new(HashSet::new()));
        let worker_recorded_hashes = Arc::new(Mutex::new(Vec::new()));
        let draining = Arc::new(AtomicBool::new(false));
        let compiled = Arc::new(AtomicU64::new(0));
        let cpu_ns = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let queue = Arc::clone(&queue);
            let engine = compile_engine.clone();
            let wasm_opt = wasm_opt_path.clone();
            let opt_level = wasm_opt_level.clone();
            let seen_hashes = Arc::clone(&worker_seen_hashes);
            let recorded_hashes = Arc::clone(&worker_recorded_hashes);
            let draining = Arc::clone(&draining);
            let compiled = Arc::clone(&compiled);
            let cpu_ns = Arc::clone(&cpu_ns);

            handles.push(thread::spawn(move || {
                set_thread_qos_background(qos);
                let mut promoted = false;
                loop {
                    let job = {
                        let (lock, cvar) = &*queue;
                        let mut st = match lock.lock() {
                            Ok(g) => g,
                            Err(_) => break,
                        };
                        while st.heap.is_empty() && !st.closed {
                            st = match cvar.wait(st) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        match st.heap.pop() {
                            Some(pj) => pj.job,
                            None => break,
                        }
                    };
                    // Once guest execution finishes (`drain()`), promote background
                    // threads to foreground QoS so any remaining tail jobs burst
                    // onto now-idle P-cores immediately.
                    if !promoted && draining.load(Ordering::Acquire) {
                        set_thread_qos_foreground();
                        promoted = true;
                    }

                    let t0 = Instant::now();
                    let ok = match job {
                        BgJob::WriteFile { bytes, dest } => {
                            let _ = atomic_write(&dest, &bytes);
                            false
                        }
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
                        } => compile_wasm_job(
                            engine.as_ref(),
                            wasm_opt.as_deref(),
                            opt_level.as_deref(),
                            &wasm_bytes,
                            fallback_module,
                            &dest,
                            is_mem32,
                        ),
                        BgJob::CompileWasmRaw {
                            wasm_bytes,
                            dir,
                            is_mem32,
                            seq,
                        } => {
                            let hash = hex::encode(Sha256::digest(&wasm_bytes));
                            let is_new = seen_hashes
                                .lock()
                                .map(|mut s| s.insert(hash.clone()))
                                .unwrap_or(false);
                            if !is_new {
                                false
                            } else {
                                if let Ok(mut rec) = recorded_hashes.lock() {
                                    rec.push((seq, hash.clone()));
                                }
                                let dest = dir.join(format!("{hash}.cwasm"));
                                compile_wasm_job(
                                    engine.as_ref(),
                                    wasm_opt.as_deref(),
                                    opt_level.as_deref(),
                                    &wasm_bytes,
                                    None,
                                    &dest,
                                    is_mem32,
                                )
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
            queue,
            handles,
            harness_handle: None,
            seen_dests: HashSet::new(),
            worker_recorded_hashes,
            draining,
            queued: 0,
            next_seq: 0,
            compiled,
            cpu_ns,
            drained: false,
            drain_wait_ns: 0,
        }
    }

    fn push_job(&mut self, priority: usize, job: BgJob) -> bool {
        let seq = self.next_seq;
        self.next_seq += 1;
        let (lock, cvar) = &*self.queue;
        if let Ok(mut st) = lock.lock() {
            if st.closed {
                return false;
            }
            st.heap.push(PrioritizedJob { priority, seq, job });
            cvar.notify_one();
            true
        } else {
            false
        }
    }

    /// Precompile the 1.4 MiB harness `.wasm` on a dedicated bounded rayon pool
    /// at `QOS_CLASS_UTILITY` so short `<600ms` `--winch-to-aot` runs finish
    /// harness precompilation in ~150ms without long tail drain, while guest
    /// JIT workers stay on `QOS_CLASS_BACKGROUND` (Apple Silicon E-cores) to
    /// protect foreground Winch throughput.
    pub fn spawn_parallel_harness(
        &mut self,
        harness_engine: Engine,
        wasm_bytes: Vec<u8>,
        dest: PathBuf,
        harness_threads_override: Option<usize>,
        harness_qos: BgQos,
    ) {
        if !self.seen_dests.insert(dest.clone()) || dest.exists() {
            return;
        }
        self.queued += 1;
        let compiled = Arc::clone(&self.compiled);
        let cpu_ns = Arc::clone(&self.cpu_ns);
        let harness_threads = harness_threads_override
            .unwrap_or_else(|| {
                thread::available_parallelism()
                    .map(|n| n.get().saturating_sub(2).clamp(2, 3))
                    .unwrap_or(2)
            })
            .max(1);
        self.harness_handle = Some(thread::spawn(move || {
            set_thread_qos_background(harness_qos);
            let t0 = Instant::now();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(harness_threads)
                .start_handler(move |_| set_thread_qos_background(harness_qos))
                .build();
            let res = match pool {
                Ok(p) => p.install(|| harness_engine.precompile_module(&wasm_bytes)),
                Err(_) => harness_engine.precompile_module(&wasm_bytes),
            };
            if let Ok(cwasm) = res {
                if atomic_write(&dest, &cwasm).is_ok() {
                    compiled.fetch_add(1, Ordering::Relaxed);
                    cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        }));
    }

    pub fn enqueue_write(&mut self, bytes: Vec<u8>, dest: PathBuf) {
        self.push_job(0, BgJob::WriteFile { bytes, dest });
    }

    pub fn enqueue_serialize(&mut self, module: Module, dest: PathBuf) {
        if !self.seen_dests.insert(dest.clone()) || dest.exists() {
            return;
        }
        if self.push_job(1, BgJob::SerializeModule { module, dest }) {
            self.queued += 1;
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
        let prio = wasm_bytes.len();
        if self.push_job(
            prio,
            BgJob::CompileWasm {
                wasm_bytes,
                fallback_module,
                dest,
                is_mem32,
            },
        ) {
            self.queued += 1;
        }
    }

    /// Zero-overhead foreground enqueue for `--winch-to-aot`: skips SHA-256,
    /// `stat()`, and `PathBuf` formatting on the Winch thread and lets the
    /// background Cranelift workers hash, dedup, record, and compile.
    pub fn enqueue_compile_raw(&mut self, wasm_bytes: Vec<u8>, dir: PathBuf, is_mem32: bool) {
        let prio = wasm_bytes.len();
        let seq = self.next_seq;
        if self.push_job(
            prio,
            BgJob::CompileWasmRaw {
                wasm_bytes,
                dir,
                is_mem32,
                seq,
            },
        ) {
            self.queued += 1;
        }
    }

    /// Return execution-ordered hashes recorded by `CompileWasmRaw` workers
    /// (call after `drain()`).
    pub fn take_worker_recorded_hashes(&self) -> Vec<String> {
        let Ok(mut rec) = self.worker_recorded_hashes.lock() else {
            return Vec::new();
        };
        rec.sort_by_key(|(seq, _)| *seq);
        rec.drain(..).map(|(_, h)| h).collect()
    }

    /// Close the queue and wait for all worker threads to finish committing
    /// `.cwasm` files to disk. Returns summary telemetry including how long
    /// the caller actually had to wait after guest execution finished.
    pub fn drain(&mut self) -> BgAotSummary {
        if !self.drained {
            self.drained = true;
            self.draining.store(true, Ordering::Release);
            let t0 = Instant::now();
            {
                let (lock, cvar) = &*self.queue;
                if let Ok(mut st) = lock.lock() {
                    st.closed = true;
                    cvar.notify_all();
                }
            }
            // On macOS Apple Silicon, immediately elevate any still-running
            // E-core (`QOS_CLASS_BACKGROUND`) worker threads to P-cores
            // (`QOS_CLASS_USER_INTERACTIVE`) mid-compile now that foreground
            // guest execution has finished.
            #[cfg(target_os = "macos")]
            let overrides: Vec<*mut std::ffi::c_void> = {
                use std::os::unix::thread::{JoinHandleExt, RawPthread};
                unsafe extern "C" {
                    fn pthread_override_qos_class_start_np(
                        pthread: RawPthread,
                        qos_class: u32,
                        relative_priority: i32,
                    ) -> *mut std::ffi::c_void;
                }
                let mut ovs = Vec::with_capacity(self.handles.len());
                for h in &self.handles {
                    if !h.is_finished() {
                        let ov = unsafe {
                            pthread_override_qos_class_start_np(h.as_pthread_t(), 0x21, 0)
                        };
                        if !ov.is_null() {
                            ovs.push(ov);
                        }
                    }
                }
                ovs
            };
            if let Some(h) = self.harness_handle.take() {
                let _ = h.join();
            }
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
            #[cfg(target_os = "macos")]
            {
                unsafe extern "C" {
                    fn pthread_override_qos_class_end_np(
                        ov: *mut std::ffi::c_void,
                    ) -> i32;
                }
                for ov in overrides {
                    unsafe {
                        let _ = pthread_override_qos_class_end_np(ov);
                    }
                }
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

/// Parallel background `.cwasm` prefetcher for warm AOT runs.
/// Reads a per-guest `.idx` manifest (written on cold runs in execution order)
/// and pre-deserializes `.cwasm` files on background threads while the guest
/// starts up, turning per-module `Module::deserialize_file` (~27 us) into an
/// `O(1)` in-memory `HashMap` hit (~0.2 us).
pub struct AotPrefetcher {
    map: Arc<Mutex<HashMap<String, Module>>>,
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

impl AotPrefetcher {
    pub fn spawn(engine: Engine, cache_dir: PathBuf, idx_path: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(idx_path).ok()?;
        let hashes: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .map(str::to_string)
            .collect();
        if hashes.len() < 4 {
            return None;
        }

        let num_threads = (hashes.len() / 8).clamp(1, 4);
        let hashes = Arc::new(hashes);
        let next_idx = Arc::new(AtomicUsize::new(0));
        let map = Arc::new(Mutex::new(HashMap::with_capacity(hashes.len())));
        let stop = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let engine = engine.clone();
            let dir = cache_dir.clone();
            let hashes = Arc::clone(&hashes);
            let next_idx = Arc::clone(&next_idx);
            let map = Arc::clone(&map);
            let stop = Arc::clone(&stop);
            handles.push(thread::spawn(move || {
                set_thread_qos_background(BgQos::Utility);
                loop {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= hashes.len() {
                        break;
                    }
                    let hash = &hashes[i];
                    let path = dir.join(format!("{hash}.cwasm"));
                    // SAFETY: `.cwasm` files in our engine-fingerprinted cache
                    // directory are written atomically by this exact engine.
                    if let Ok(module) = unsafe { Module::deserialize_file(&engine, &path) } {
                        if let Ok(mut guard) = map.lock() {
                            guard.insert(hash.clone(), module);
                        }
                    }
                }
            }));
        }

        Some(Self { map, stop, handles })
    }

    pub fn take(&self, hash: &str) -> Option<Module> {
        self.map.lock().ok()?.remove(hash)
    }

    pub fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for AotPrefetcher {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

fn compile_wasm_job(
    engine: Option<&Engine>,
    wasm_opt: Option<&Path>,
    opt_level: Option<&str>,
    wasm_bytes: &[u8],
    fallback_module: Option<Module>,
    dest: &Path,
    is_mem32: bool,
) -> bool {
    if dest.exists() {
        return false;
    }
    let Some(eng) = engine else {
        return false;
    };
    let opt_bytes = match (wasm_opt, opt_level) {
        (Some(tool), Some(lvl)) => run_wasm_opt(tool, lvl, wasm_bytes, is_mem32),
        _ => None,
    };
    let input = opt_bytes.as_deref().unwrap_or(wasm_bytes);
    match eng.precompile_module(input) {
        Ok(cwasm) => atomic_write(dest, &cwasm).is_ok(),
        Err(_) => {
            if let Some(m) = fallback_module {
                m.serialize()
                    .ok()
                    .and_then(|b| atomic_write(dest, &b).ok())
                    .is_some()
            } else if opt_bytes.is_some() {
                // Retry without wasm-opt if wasm-opt output failed Cranelift.
                eng.precompile_module(wasm_bytes)
                    .ok()
                    .and_then(|b| atomic_write(dest, &b).ok())
                    .is_some()
            } else {
                false
            }
        }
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
        "--enable-multimemory",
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
