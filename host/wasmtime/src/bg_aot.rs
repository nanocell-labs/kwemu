// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Multi-threaded background AOT `.cwasm` precompilation, bounded async
//! serialization, global content-addressed in-process `.cwasm`/`Module` pool,
//! and optional Binaryen `wasm-opt -O3` super-optimization.
//!
//! Used by:
//! - `--backend aot --aot-cache <dir>`: offloads `Module::serialize()` + atomic
//!   disk writes (or `wasm-opt -O3` + `Engine::precompile_module` when
//!   `--aot-wasm-opt` is set) off the guest execution critical path with zero
//!   foreground stalls (`Ser (ms) == 0.0`).
//! - `--backend winch --winch-to-aot <dir>`: compiles emitted relocatable Wasm
//!   modules (and the harness itself) with Cranelift across background worker
//!   threads while Winch executes the guest with zero stall.

use clap::ValueEnum;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;
use wasmtime::{Config, Engine, Inlining, Module, OptLevel, Strategy, WasmBacktraceDetails};

/// Upper bound on verified `.cwasm` artifact size accepted for deserialization (256 MiB).
const MAX_VERIFIED_CWASM_BYTES: u64 = 256 << 20;
/// Upper bound on `.cwasm.sha256` integrity sidecar size (4 KiB).
const MAX_CWASM_SIDECAR_BYTES: u64 = 4096;
/// Upper bound on `.hot.manifest.json` size read from disk (16 MiB).
const MAX_HOT_MANIFEST_BYTES: u64 = 16 << 20;

#[cfg(unix)]
#[inline]
fn unix_geteuid() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: POSIX `geteuid()` is always safe to call and has no preconditions.
    unsafe { geteuid() }
}

#[cfg(unix)]
#[inline]
fn apply_unix_no_follow(opts: &mut std::fs::OpenOptions) {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    const O_NOFOLLOW: i32 = 0x0100;
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    const O_NOFOLLOW: i32 = 0o0100000;
    #[cfg(all(
        target_os = "linux",
        not(any(target_arch = "aarch64", target_arch = "arm"))
    ))]
    const O_NOFOLLOW: i32 = 0o0400000;
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "linux"
    ))]
    {
        opts.custom_flags(O_NOFOLLOW);
    }
}

/// Companion SHA-256 + length + engine-compat sidecar path (`<path>.sha256`).
pub fn cwasm_sha256_sidecar_path(cwasm_path: &Path) -> PathBuf {
    let mut os = OsString::from(cwasm_path.as_os_str());
    os.push(".sha256");
    PathBuf::from(os)
}

/// Atomically write `bytes` to `dest` using a private `0o600` (on Unix) temporary
/// file in the same directory followed by `rename`.
fn atomic_write_private(dest: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dest.with_extension(format!("tmp.{}.{}", std::process::id(), seq));

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_res = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.flush()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&tmp, dest) {
        let _ = std::fs::remove_file(&tmp);
        if cfg!(windows)
            && matches!(
                e.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::AlreadyExists
            )
            && dest.exists()
        {
            return Ok(());
        }
        return Err(e);
    }
    Ok(())
}

/// Atomically persist a precompiled `.cwasm` artifact with `0o600` Unix permissions
/// alongside its cryptographic `.sha256` sidecar (`<sha256_hex> <byte_len> <compat_key_hex>`).
fn atomic_write_cwasm_with_sidecar(
    engine: &Engine,
    dest: &Path,
    cwasm_bytes: &[u8],
) -> std::io::Result<()> {
    atomic_write_private(dest, cwasm_bytes)?;
    let sha_hex = hex::encode(Sha256::digest(cwasm_bytes));
    let sidecar = format!(
        "{sha_hex} {} {:016x}\n",
        cwasm_bytes.len(),
        engine_compat_key(engine)
    );
    atomic_write_private(&cwasm_sha256_sidecar_path(dest), sidecar.as_bytes())
}

/// Open and validate a private regular file without following symlinks (`O_NOFOLLOW`
/// + `symlink_metadata().is_file()` + Unix `euid` & `0o600` ownership/mode check).
fn open_verified_private_regular_file(
    path: &Path,
    max_bytes: u64,
) -> Result<(std::fs::File, u64), String> {
    let lmeta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("symlink_metadata {} failed: {e}", path.display()))?;
    if !lmeta.file_type().is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    apply_unix_no_follow(&mut opts);
    let f = opts
        .open(path)
        .map_err(|e| format!("open {} failed: {e}", path.display()))?;
    let meta = f
        .metadata()
        .map_err(|e| format!("fstat {} failed: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.dev() != lmeta.dev() || meta.ino() != lmeta.ino() {
            return Err(format!("{} changed identity during open", path.display()));
        }
        let euid = unix_geteuid();
        if meta.uid() != euid || (meta.mode() & 0o077) != 0 {
            return Err(format!(
                "{} has unsafe ownership or permissions (uid={}, mode={:o})",
                path.display(),
                meta.uid(),
                meta.mode() & 0o777
            ));
        }
    }
    let file_len = meta.len();
    if file_len > max_bytes {
        return Err(format!(
            "{} exceeds max allowed size ({file_len} > {max_bytes})",
            path.display()
        ));
    }
    Ok((f, file_len))
}

fn read_private_regular_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let (f, file_len) = open_verified_private_regular_file(path, max_bytes)?;
    let cap = (file_len.min(max_bytes).min(16 << 20)) as usize;
    let mut buf = Vec::with_capacity(cap);
    f.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| format!("read {} failed: {e}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        return Err(format!("{} grew beyond {max_bytes} bytes", path.display()));
    }
    Ok(buf)
}

/// Verify a `.cwasm` file's private ownership/mode (`O_NOFOLLOW`, `symlink_metadata().is_file()`,
/// Unix same-UID & `0o600`), engine compatibility key, exact byte length, and streaming SHA-256
/// digest against its `.sha256` sidecar before invoking zero-copy `Module::deserialize_file`.
pub fn deserialize_verified_cwasm_file(
    engine: &Engine,
    cwasm_path: &Path,
) -> Result<(Module, usize), String> {
    let sidecar_path = cwasm_sha256_sidecar_path(cwasm_path);
    let sidecar_bytes = read_private_regular_file(&sidecar_path, MAX_CWASM_SIDECAR_BYTES)?;
    let sidecar_str = std::str::from_utf8(&sidecar_bytes)
        .map_err(|e| format!("invalid UTF-8 in {}: {e}", sidecar_path.display()))?;
    let mut parts = sidecar_str.split_whitespace();
    let expected_sha = parts
        .next()
        .ok_or_else(|| format!("missing sha256 in {}", sidecar_path.display()))?;
    let expected_len: u64 = parts
        .next()
        .ok_or_else(|| format!("missing length in {}", sidecar_path.display()))?
        .parse()
        .map_err(|e| format!("invalid length in {}: {e}", sidecar_path.display()))?;
    let expected_compat: u64 = u64::from_str_radix(
        parts
            .next()
            .ok_or_else(|| format!("missing compat key in {}", sidecar_path.display()))?,
        16,
    )
    .map_err(|e| format!("invalid compat key in {}: {e}", sidecar_path.display()))?;
    if expected_sha.len() != 64
        || !expected_sha
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(format!(
            "malformed sha256 digest in {}",
            sidecar_path.display()
        ));
    }
    let actual_compat = engine_compat_key(engine);
    if expected_compat != actual_compat {
        return Err(format!(
            "engine compat mismatch for {} (expected {:016x}, got {:016x})",
            cwasm_path.display(),
            expected_compat,
            actual_compat
        ));
    }

    let (mut f, file_len) = open_verified_private_regular_file(cwasm_path, MAX_VERIFIED_CWASM_BYTES)?;
    if file_len != expected_len {
        return Err(format!(
            "cwasm length mismatch for {} ({file_len} != {expected_len})",
            cwasm_path.display()
        ));
    }
    let mut hasher = Sha256::new();
    let mut chunk = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = f
            .read(&mut chunk)
            .map_err(|e| format!("read {} failed: {e}", cwasm_path.display()))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > expected_len {
            return Err(format!(
                "cwasm grew past expected length for {}",
                cwasm_path.display()
            ));
        }
        hasher.update(&chunk[..n]);
    }
    if total != expected_len {
        return Err(format!(
            "cwasm truncated during hash for {} ({total} != {expected_len})",
            cwasm_path.display()
        ));
    }
    let actual_sha = hex::encode(hasher.finalize());
    if actual_sha != expected_sha {
        return Err(format!(
            "cwasm sha256 mismatch for {} (expected {expected_sha}, got {actual_sha})",
            cwasm_path.display()
        ));
    }
    drop(f);

    // SAFETY: `cwasm_path` was verified immediately prior as a private regular file
    // (`O_NOFOLLOW`, `symlink_metadata().is_file()`, Unix same-UID & `0o600` mode) with
    // exact byte length, streaming SHA-256 match, and matching `engine_compat_key(engine)`.
    let module = unsafe { Module::deserialize_file(engine, cwasm_path) }
        .map_err(|e| format!("Module::deserialize_file {} failed: {e}", cwasm_path.display()))?;
    Ok((module, expected_len as usize))
}

/// Default bounded pending queue capacity for async `.cwasm` serialization
/// (`SerializeModule` jobs). Keeps memory bounded on tight 256/512 MiB
/// containers while preventing foreground stalls.
pub const DEFAULT_MAX_PENDING_SERIALIZE: usize = 32;

/// Default bounded pending queue capacity for raw Wasm background compilation
/// (`CompileWasm` / `CompileWasmRaw` jobs).
pub const DEFAULT_MAX_PENDING_COMPILE: usize = 512;

/// Default bounded pending raw Wasm byte budget (16 MiB) for background compile
/// jobs.
pub const DEFAULT_MAX_PENDING_COMPILE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of content-addressed entries kept in the global in-process
/// `.cwasm` / `Module` cache.
pub const GLOBAL_CACHE_MAX_ENTRIES: usize = 512;

/// Maximum serialized `.cwasm` payload retained in the global in-process pool
/// (32 MiB).
pub const GLOBAL_CACHE_MAX_CWASM_BYTES: usize = 32 * 1024 * 1024;

/// Maximum number of unread hot-swap tier-up notifications retained per pool.
const MAX_READY_QUEUE: usize = 64;

/// Number of lock shards for [`AotPrefetcher`] to eliminate contention between
/// background deserializers and the foreground lookup path.
const PREFETCH_SHARDS: usize = 8;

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

/// Deterministic in-process compatibility key for a Wasmtime [`Engine`], derived
/// from `Engine::precompile_compatibility_hash()`.
pub fn engine_compat_key(engine: &Engine) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    engine.precompile_compatibility_hash().hash(&mut h);
    h.finish()
}

/// Fast 64-bit non-cryptographic hash over Wasm module bytes (used on the
/// foreground Winch path paired with exact byte comparison for zero-collision
/// deduplication without paying foreground SHA-256 cost).
#[inline]
pub fn fast_wasm_hash64(bytes: &[u8]) -> u64 {
    const K0: u64 = 0xa076_1d64_78bd_642f;
    const K1: u64 = 0xe703_7ed1_a0b4_28db;
    let mut h: u64 = (bytes.len() as u64).wrapping_mul(K0) ^ K1;
    let mut chunks = bytes.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h = (h ^ v).wrapping_mul(K0);
        h = h.rotate_left(27) ^ K1;
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = 0u64;
        for (i, &b) in rem.iter().enumerate() {
            tail |= (b as u64) << (i * 8);
        }
        h = (h ^ tail).wrapping_mul(K0);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    compat_hash: u64,
    sha256: [u8; 32],
}

struct CachedEntry {
    module: Option<Module>,
    cwasm_bytes: Option<Arc<Vec<u8>>>,
    cwasm_len: usize,
}

struct GlobalCacheInner {
    entries: HashMap<CacheKey, CachedEntry>,
    order: VecDeque<CacheKey>,
    total_cwasm_bytes: usize,
    max_entries: usize,
    max_cwasm_bytes: usize,
}

impl GlobalCacheInner {
    fn new(max_entries: usize, max_cwasm_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            total_cwasm_bytes: 0,
            max_entries: max_entries.max(1),
            max_cwasm_bytes,
        }
    }

    fn evict_if_needed(&mut self) {
        while self.entries.len() > self.max_entries
            || (self.entries.len() > 1 && self.total_cwasm_bytes > self.max_cwasm_bytes)
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.total_cwasm_bytes = self.total_cwasm_bytes.saturating_sub(removed.cwasm_len);
            }
        }
    }
}

/// Global content-addressed in-process `Module` + `.cwasm` sharing pool.
///
/// - Same-`Engine` lookups hit in O(1) via `Module::clone()` (`Arc` refcount
///   bump, zero compilation, zero deserialization, zero syscalls).
/// - Cross-`Engine` lookups with identical `precompile_compatibility_hash()`
///   deserialize directly from the shared in-memory `Arc<Vec<u8>>` `.cwasm`
///   buffer (zero Cranelift compile, zero disk I/O).
/// - Strictly bounded by entry count and total `.cwasm` bytes to stay OOM-safe.
pub struct GlobalCwasmPool {
    inner: RwLock<GlobalCacheInner>,
}

impl GlobalCwasmPool {
    pub fn new(max_entries: usize, max_cwasm_bytes: usize) -> Self {
        Self {
            inner: RwLock::new(GlobalCacheInner::new(max_entries, max_cwasm_bytes)),
        }
    }

    /// Look up a `Module` compatible with `engine` for the given Wasm SHA-256.
    pub fn get_for_engine(&self, engine: &Engine, sha256: [u8; 32]) -> Option<Module> {
        let key = CacheKey {
            compat_hash: engine_compat_key(engine),
            sha256,
        };
        let cwasm_fallback: Option<Arc<Vec<u8>>> = {
            let guard = self.inner.read().ok()?;
            let entry = guard.entries.get(&key)?;
            if let Some(ref m) = entry.module {
                if Engine::same(engine, m.engine()) {
                    return Some(m.clone());
                }
            }
            entry.cwasm_bytes.as_ref().map(Arc::clone)
        };
        if let Some(bytes) = cwasm_fallback {
            // SAFETY: Bytes in `GlobalCwasmPool` were produced in-process by a
            // Wasmtime engine with matching `precompile_compatibility_hash()`.
            if let Ok(module) = unsafe { Module::deserialize(engine, bytes.as_slice()) } {
                return Some(module);
            }
        }
        None
    }

    /// Look up raw precompiled `.cwasm` bytes for `(compat_hash, sha256)`.
    pub fn get_cwasm(&self, compat_hash: u64, sha256: [u8; 32]) -> Option<Arc<Vec<u8>>> {
        let key = CacheKey {
            compat_hash,
            sha256,
        };
        let guard = self.inner.read().ok()?;
        guard
            .entries
            .get(&key)
            .and_then(|e| e.cwasm_bytes.as_ref().map(Arc::clone))
    }

    /// Record a compiled `Module` for `(engine_compat_key(engine), sha256)`.
    pub fn insert_module(&self, engine: &Engine, sha256: [u8; 32], module: Module) {
        let key = CacheKey {
            compat_hash: engine_compat_key(engine),
            sha256,
        };
        let Ok(mut guard) = self.inner.write() else {
            return;
        };
        if let Some(existing) = guard.entries.get_mut(&key) {
            existing.module = Some(module);
            return;
        }
        guard.entries.insert(
            key,
            CachedEntry {
                module: Some(module),
                cwasm_bytes: None,
                cwasm_len: 0,
            },
        );
        guard.order.push_back(key);
        guard.evict_if_needed();
    }

    /// Record precompiled `.cwasm` bytes (and optional `Module`) for
    /// `(compat_hash, sha256)`.
    pub fn insert_cwasm(
        &self,
        compat_hash: u64,
        sha256: [u8; 32],
        cwasm: Arc<Vec<u8>>,
        module: Option<Module>,
    ) {
        let key = CacheKey {
            compat_hash,
            sha256,
        };
        let new_len = cwasm.len();
        let Ok(mut guard) = self.inner.write() else {
            return;
        };
        if new_len > guard.max_cwasm_bytes && guard.max_cwasm_bytes > 0 {
            // Do not retain single oversized artifact in RAM; keep Module if any.
            if let Some(m) = module {
                if let Some(existing) = guard.entries.get_mut(&key) {
                    existing.module = Some(m);
                } else {
                    guard.entries.insert(
                        key,
                        CachedEntry {
                            module: Some(m),
                            cwasm_bytes: None,
                            cwasm_len: 0,
                        },
                    );
                    guard.order.push_back(key);
                    guard.evict_if_needed();
                }
            }
            return;
        }
        if let Some(existing) = guard.entries.get_mut(&key) {
            let old_len = existing.cwasm_len;
            existing.cwasm_bytes = Some(cwasm);
            existing.cwasm_len = new_len;
            if let Some(m) = module {
                existing.module = Some(m);
            }
            guard.total_cwasm_bytes = guard
                .total_cwasm_bytes
                .saturating_sub(old_len)
                .saturating_add(new_len);
            guard.evict_if_needed();
            return;
        }
        guard.entries.insert(
            key,
            CachedEntry {
                module,
                cwasm_bytes: Some(cwasm),
                cwasm_len: new_len,
            },
        );
        guard.order.push_back(key);
        guard.total_cwasm_bytes = guard.total_cwasm_bytes.saturating_add(new_len);
        guard.evict_if_needed();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.inner.read().map(|g| g.entries.len()).unwrap_or(0)
    }
}

/// Process-wide content-addressed `.cwasm` / `Module` cache.
pub fn global_cwasm_pool() -> &'static GlobalCwasmPool {
    static POOL: OnceLock<GlobalCwasmPool> = OnceLock::new();
    POOL.get_or_init(|| {
        GlobalCwasmPool::new(GLOBAL_CACHE_MAX_ENTRIES, GLOBAL_CACHE_MAX_CWASM_BYTES)
    })
}

/// Notification published by a background compile worker once a Cranelift
/// `.cwasm` (optionally super-optimized with `wasm-opt -O3`) completes,
/// enabling zero-stall foreground hot-swap into `table[slot]`.
pub struct ReadyTierUp {
    pub sha256: [u8; 32],
    pub compat_hash: u64,
    pub module: Option<Module>,
    pub cwasm_bytes: Arc<Vec<u8>>,
}

/// Configurable bounded queue limits for [`BgAotPool`].
#[derive(Debug, Clone, Copy)]
pub struct BgAotLimits {
    pub max_pending_serialize: usize,
    pub max_pending_compile: usize,
    pub max_pending_compile_bytes: usize,
}

impl Default for BgAotLimits {
    fn default() -> Self {
        Self {
            max_pending_serialize: DEFAULT_MAX_PENDING_SERIALIZE,
            max_pending_compile: DEFAULT_MAX_PENDING_COMPILE,
            max_pending_compile_bytes: DEFAULT_MAX_PENDING_COMPILE_BYTES,
        }
    }
}

pub enum BgJob {
    /// Already-compiled `Module` ready for fast `serialize()` + atomic write.
    SerializeModule {
        module: Module,
        dest: PathBuf,
        sha256: Option<[u8; 32]>,
        compat_hash: u64,
    },
    /// Raw Wasm bytes to compile with `cranelift_engine` (and optional
    /// `wasm-opt -O3` super-optimization) + atomic write.
    CompileWasm {
        wasm_bytes: Vec<u8>,
        fallback_module: Option<Module>,
        dest: PathBuf,
        is_mem32: bool,
        sha256: Option<[u8; 32]>,
        compat_hash: u64,
    },
    /// Raw Wasm bytes whose SHA-256 hash, dedup, `dest.exists()` check, and
    /// `.idx` hash recording all happen off the foreground thread (`--winch-to-aot`).
    CompileWasmRaw {
        wasm_bytes: Arc<[u8]>,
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
    pending_serialize: usize,
    pending_compile: usize,
    pending_compile_bytes: usize,
    closed: bool,
}

struct HashTracker {
    seen: HashSet<[u8; 32]>,
    recorded: Vec<(u64, [u8; 32])>,
}

#[cfg(target_os = "macos")]
struct HarnessPthreadTracker {
    pthreads: Vec<std::os::unix::thread::RawPthread>,
}

#[derive(Debug, Clone, Default)]
pub struct BgAotSummary {
    pub queued: u64,
    pub compiled: u64,
    #[allow(dead_code)]
    pub dropped: u64,
    #[allow(dead_code)]
    pub coalesced: u64,
    pub cpu_ns: u64,
    pub drain_wait_ns: u64,
}

pub struct BgAotPool {
    queue: Arc<(Mutex<QueueState>, Condvar)>,
    handles: Vec<JoinHandle<()>>,
    harness_handle: Option<JoinHandle<()>>,
    #[cfg(target_os = "macos")]
    harness_pthreads: Option<Arc<Mutex<HarnessPthreadTracker>>>,
    seen_dests: HashSet<PathBuf>,
    hash_tracker: Arc<Mutex<HashTracker>>,
    ready_queue: Arc<Mutex<VecDeque<ReadyTierUp>>>,
    ready_count: Arc<AtomicUsize>,
    limits: BgAotLimits,
    draining: Arc<AtomicBool>,
    queued: u64,
    dropped: u64,
    coalesced: u64,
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
        // For pure async `.cwasm` serialization (`compile_engine.is_none()`),
        // use up to 2 lightweight background workers at `Utility` QoS so bursts
        // (e.g. `smc_icache` / `e2e_sqlite`) never starve under host CPU load
        // and stay far below the bounded 32-slot queue while still staying
        // strictly below foreground `USER_INTERACTIVE` priority.
        let (effective_threads, effective_qos) = if compile_engine.is_none() {
            let t = if num_threads == 1 {
                thread::available_parallelism()
                    .map(|n| n.get().clamp(1, 2))
                    .unwrap_or(1)
            } else {
                num_threads.max(1)
            };
            (t, BgQos::Utility)
        } else {
            (num_threads.max(1), qos)
        };
        Self::spawn_with_limits(
            effective_threads,
            compile_engine,
            wasm_opt_path,
            wasm_opt_level,
            effective_qos,
            BgAotLimits::default(),
        )
    }

    pub fn spawn_with_limits(
        num_threads: usize,
        compile_engine: Option<Engine>,
        wasm_opt_path: Option<PathBuf>,
        wasm_opt_level: Option<String>,
        qos: BgQos,
        limits: BgAotLimits,
    ) -> Self {
        let threads = num_threads.max(1);
        let compile_compat_hash = compile_engine.as_ref().map(engine_compat_key).unwrap_or(0);
        let queue = Arc::new((
            Mutex::new(QueueState {
                heap: BinaryHeap::new(),
                pending_serialize: 0,
                pending_compile: 0,
                pending_compile_bytes: 0,
                closed: false,
            }),
            Condvar::new(),
        ));
        let hash_tracker = Arc::new(Mutex::new(HashTracker {
            seen: HashSet::new(),
            recorded: Vec::new(),
        }));
        let ready_queue = Arc::new(Mutex::new(VecDeque::new()));
        let ready_count = Arc::new(AtomicUsize::new(0));
        let draining = Arc::new(AtomicBool::new(false));
        let compiled = Arc::new(AtomicU64::new(0));
        let cpu_ns = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let queue = Arc::clone(&queue);
            let engine = compile_engine.clone();
            let wasm_opt = wasm_opt_path.clone();
            let opt_level = wasm_opt_level.clone();
            let hash_tracker = Arc::clone(&hash_tracker);
            let ready_queue = Arc::clone(&ready_queue);
            let ready_count = Arc::clone(&ready_count);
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
                            Some(pj) => {
                                match &pj.job {
                                    BgJob::SerializeModule { .. } => {
                                        st.pending_serialize =
                                            st.pending_serialize.saturating_sub(1);
                                    }
                                    BgJob::CompileWasm { wasm_bytes, .. } => {
                                        st.pending_compile = st.pending_compile.saturating_sub(1);
                                        st.pending_compile_bytes = st
                                            .pending_compile_bytes
                                            .saturating_sub(wasm_bytes.len());
                                    }
                                    BgJob::CompileWasmRaw { wasm_bytes, .. } => {
                                        st.pending_compile = st.pending_compile.saturating_sub(1);
                                        st.pending_compile_bytes = st
                                            .pending_compile_bytes
                                            .saturating_sub(wasm_bytes.len());
                                    }
                                    BgJob::WriteFile { .. } => {}
                                }
                                pj.job
                            }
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
                            let _ = atomic_write_private(&dest, &bytes);
                            false
                        }
                        BgJob::SerializeModule {
                            module,
                            dest,
                            sha256,
                            compat_hash,
                        } => {
                            if dest.exists() {
                                false
                            } else if let Ok(bytes) = module.serialize() {
                                let written = atomic_write_cwasm_with_sidecar(
                                    module.engine(),
                                    &dest,
                                    &bytes,
                                )
                                .is_ok();
                                if written {
                                    if let Some(h) = sha256 {
                                        let ckey = if compat_hash != 0 {
                                            compat_hash
                                        } else {
                                            engine_compat_key(module.engine())
                                        };
                                        global_cwasm_pool().insert_cwasm(
                                            ckey,
                                            h,
                                            Arc::new(bytes),
                                            Some(module),
                                        );
                                    }
                                }
                                written
                            } else {
                                false
                            }
                        }
                        BgJob::CompileWasm {
                            wasm_bytes,
                            fallback_module,
                            dest,
                            is_mem32,
                            sha256,
                            compat_hash,
                        } => {
                            let ckey = if compat_hash != 0 {
                                compat_hash
                            } else {
                                compile_compat_hash
                            };
                            let digest = sha256.unwrap_or_else(|| Sha256::digest(&wasm_bytes).into());
                            let res = compile_wasm_job(
                                engine.as_ref(),
                                ckey,
                                digest,
                                wasm_opt.as_deref(),
                                opt_level.as_deref(),
                                &wasm_bytes,
                                fallback_module,
                                &dest,
                                is_mem32,
                            );
                            if let Some((cwasm_arc, pre_mod)) = res {
                                push_ready(
                                    &ready_queue,
                                    &ready_count,
                                    ReadyTierUp {
                                        sha256: digest,
                                        compat_hash: ckey,
                                        module: pre_mod,
                                        cwasm_bytes: cwasm_arc,
                                    },
                                );
                                true
                            } else {
                                false
                            }
                        }
                        BgJob::CompileWasmRaw {
                            wasm_bytes,
                            dir,
                            is_mem32,
                            seq,
                        } => {
                            let digest: [u8; 32] = Sha256::digest(&wasm_bytes).into();
                            let is_new = hash_tracker
                                .lock()
                                .map(|mut tr| {
                                    if tr.seen.insert(digest) {
                                        tr.recorded.push((seq, digest));
                                        true
                                    } else {
                                        false
                                    }
                                })
                                .unwrap_or(false);
                            if !is_new {
                                false
                            } else {
                                let hash_hex = hex::encode(digest);
                                let dest = dir.join(format!("{hash_hex}.cwasm"));
                                let res = compile_wasm_job(
                                    engine.as_ref(),
                                    compile_compat_hash,
                                    digest,
                                    wasm_opt.as_deref(),
                                    opt_level.as_deref(),
                                    &wasm_bytes,
                                    None,
                                    &dest,
                                    is_mem32,
                                );
                                if let Some((cwasm_arc, pre_mod)) = res {
                                    push_ready(
                                        &ready_queue,
                                        &ready_count,
                                        ReadyTierUp {
                                            sha256: digest,
                                            compat_hash: compile_compat_hash,
                                            module: pre_mod,
                                            cwasm_bytes: cwasm_arc,
                                        },
                                    );
                                    true
                                } else {
                                    false
                                }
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
            #[cfg(target_os = "macos")]
            harness_pthreads: None,
            seen_dests: HashSet::new(),
            hash_tracker,
            ready_queue,
            ready_count,
            limits,
            draining,
            queued: 0,
            dropped: 0,
            coalesced: 0,
            next_seq: 0,
            compiled,
            cpu_ns,
            drained: false,
            drain_wait_ns: 0,
        }
    }

    /// Precompile the 1.4+ MiB harness `.wasm` on a dedicated bounded rayon pool
    /// at `harness_qos` (`QOS_CLASS_UTILITY`) so short `--winch-to-aot` runs
    /// finish harness precompilation rapidly without long tail drain, while
    /// guest JIT workers stay on `QOS_CLASS_BACKGROUND` (Apple Silicon E-cores)
    /// to protect foreground Winch throughput.
    ///
    /// On macOS, rayon worker pthreads are tracked safely across their lifetime
    /// (`start_handler` / `exit_handler`) so `drain()` immediately elevates
    /// still-running harness threads to `QOS_CLASS_USER_INTERACTIVE` the moment
    /// guest execution completes.
    pub fn spawn_parallel_harness(
        &mut self,
        harness_engine: Engine,
        wasm_bytes: Vec<u8>,
        dest: PathBuf,
        harness_threads_override: Option<usize>,
        harness_qos: BgQos,
    ) {
        if !self.seen_dests.insert(dest.clone()) {
            self.coalesced += 1;
            return;
        }
        if dest.exists() {
            return;
        }
        self.queued += 1;
        let compiled = Arc::clone(&self.compiled);
        let cpu_ns = Arc::clone(&self.cpu_ns);
        let draining = Arc::clone(&self.draining);
        let harness_threads = harness_threads_override
            .unwrap_or_else(|| {
                thread::available_parallelism()
                    .map(|n| n.get().saturating_sub(2).clamp(2, 6))
                    .unwrap_or(2)
            })
            .max(1);

        #[cfg(target_os = "macos")]
        let pt_tracker = Arc::new(Mutex::new(HarnessPthreadTracker {
            pthreads: Vec::with_capacity(harness_threads),
        }));
        #[cfg(target_os = "macos")]
        {
            self.harness_pthreads = Some(Arc::clone(&pt_tracker));
        }

        self.harness_handle = Some(thread::spawn(move || {
            if draining.load(Ordering::Acquire) {
                set_thread_qos_foreground();
            } else {
                set_thread_qos_background(harness_qos);
            }
            let t0 = Instant::now();
            let compat_hash = engine_compat_key(&harness_engine);
            let digest: [u8; 32] = Sha256::digest(&wasm_bytes).into();

            // Check in-process global content-addressed pool before burning
            // CPU recompiling the harness across multi-run invocations.
            if let Some(cached) = global_cwasm_pool().get_cwasm(compat_hash, digest) {
                if atomic_write_cwasm_with_sidecar(&harness_engine, &dest, &cached).is_ok() {
                    compiled.fetch_add(1, Ordering::Relaxed);
                    cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                return;
            }

            let draining_start = Arc::clone(&draining);
            #[cfg(target_os = "macos")]
            let pt_start = Arc::clone(&pt_tracker);
            #[cfg(target_os = "macos")]
            let pt_exit = Arc::clone(&pt_tracker);

            let builder = rayon::ThreadPoolBuilder::new()
                .num_threads(harness_threads)
                .start_handler(move |_| {
                    if draining_start.load(Ordering::Acquire) {
                        set_thread_qos_foreground();
                    } else {
                        set_thread_qos_background(harness_qos);
                    }
                    #[cfg(target_os = "macos")]
                    {
                        let tid = current_raw_pthread();
                        if let Ok(mut g) = pt_start.lock() {
                            g.pthreads.push(tid);
                        }
                    }
                });
            #[cfg(target_os = "macos")]
            let builder = builder.exit_handler(move |_| {
                let tid = current_raw_pthread();
                if let Ok(mut g) = pt_exit.lock() {
                    if let Some(pos) = g.pthreads.iter().position(|&p| p == tid) {
                        g.pthreads.swap_remove(pos);
                    }
                }
            });

            let pool = builder.build();
            let res = match pool {
                Ok(p) => p.install(|| harness_engine.precompile_module(&wasm_bytes)),
                Err(_) => harness_engine.precompile_module(&wasm_bytes),
            };
            if let Ok(cwasm) = res {
                if atomic_write_cwasm_with_sidecar(&harness_engine, &dest, &cwasm).is_ok() {
                    global_cwasm_pool().insert_cwasm(compat_hash, digest, Arc::new(cwasm), None);
                    compiled.fetch_add(1, Ordering::Relaxed);
                    cpu_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        }));
    }

    pub fn enqueue_write(&mut self, bytes: Vec<u8>, dest: PathBuf) {
        let seq = self.next_seq;
        self.next_seq += 1;
        let (lock, cvar) = &*self.queue;
        if let Ok(mut st) = lock.lock() {
            if !st.closed {
                st.heap.push(PrioritizedJob {
                    priority: 0,
                    seq,
                    job: BgJob::WriteFile { bytes, dest },
                });
                cvar.notify_one();
            }
        }
    }

    #[allow(dead_code)]
    pub fn enqueue_serialize(&mut self, module: Module, dest: PathBuf) {
        let ckey = engine_compat_key(module.engine());
        let _ = self.enqueue_serialize_inner(module, dest, None, ckey);
    }

    /// Zero-stall, bounded, duplicate-coalescing async `.cwasm` serialization
    /// enqueue with precomputed SHA-256 and engine compatibility key.
    /// Returns `true` if queued, `false` if coalesced, closed, or dropped due
    /// to bounded queue backpressure.
    pub fn enqueue_serialize_with_hash(
        &mut self,
        module: Module,
        dest: PathBuf,
        sha256: [u8; 32],
        compat_hash: u64,
    ) -> bool {
        self.enqueue_serialize_inner(module, dest, Some(sha256), compat_hash)
    }

    fn enqueue_serialize_inner(
        &mut self,
        module: Module,
        dest: PathBuf,
        sha256: Option<[u8; 32]>,
        compat_hash: u64,
    ) -> bool {
        if self.seen_dests.contains(&dest) {
            self.coalesced += 1;
            return false;
        }
        let seq = self.next_seq;
        let (lock, cvar) = &*self.queue;
        let accepted = if let Ok(mut st) = lock.lock() {
            if st.closed {
                false
            } else if st.pending_serialize >= self.limits.max_pending_serialize {
                self.dropped += 1;
                false
            } else {
                st.pending_serialize += 1;
                st.heap.push(PrioritizedJob {
                    priority: 1,
                    seq,
                    job: BgJob::SerializeModule {
                        module,
                        dest: dest.clone(),
                        sha256,
                        compat_hash,
                    },
                });
                cvar.notify_one();
                true
            }
        } else {
            false
        };
        if accepted {
            self.next_seq += 1;
            self.seen_dests.insert(dest);
            self.queued += 1;
        }
        accepted
    }

    #[allow(dead_code)]
    pub fn enqueue_compile(
        &mut self,
        wasm_bytes: Vec<u8>,
        fallback_module: Option<Module>,
        dest: PathBuf,
        is_mem32: bool,
    ) {
        let _ = self.enqueue_compile_inner(wasm_bytes, fallback_module, dest, is_mem32, None, 0);
    }

    pub fn enqueue_compile_with_hash(
        &mut self,
        wasm_bytes: Vec<u8>,
        fallback_module: Option<Module>,
        dest: PathBuf,
        is_mem32: bool,
        sha256: [u8; 32],
        compat_hash: u64,
    ) -> bool {
        self.enqueue_compile_inner(
            wasm_bytes,
            fallback_module,
            dest,
            is_mem32,
            Some(sha256),
            compat_hash,
        )
    }

    fn enqueue_compile_inner(
        &mut self,
        wasm_bytes: Vec<u8>,
        fallback_module: Option<Module>,
        dest: PathBuf,
        is_mem32: bool,
        sha256: Option<[u8; 32]>,
        compat_hash: u64,
    ) -> bool {
        if self.seen_dests.contains(&dest) {
            self.coalesced += 1;
            return false;
        }
        let byte_len = wasm_bytes.len();
        let seq = self.next_seq;
        let (lock, cvar) = &*self.queue;
        let accepted = if let Ok(mut st) = lock.lock() {
            if st.closed {
                false
            } else if st.pending_compile >= self.limits.max_pending_compile
                || (st.pending_compile > 0
                    && st.pending_compile_bytes.saturating_add(byte_len)
                        > self.limits.max_pending_compile_bytes)
            {
                self.dropped += 1;
                false
            } else {
                st.pending_compile += 1;
                st.pending_compile_bytes = st.pending_compile_bytes.saturating_add(byte_len);
                st.heap.push(PrioritizedJob {
                    priority: byte_len,
                    seq,
                    job: BgJob::CompileWasm {
                        wasm_bytes,
                        fallback_module,
                        dest: dest.clone(),
                        is_mem32,
                        sha256,
                        compat_hash,
                    },
                });
                cvar.notify_one();
                true
            }
        } else {
            false
        };
        if accepted {
            self.next_seq += 1;
            self.seen_dests.insert(dest);
            self.queued += 1;
        }
        accepted
    }

    /// Zero-overhead foreground enqueue for `--winch-to-aot`: skips SHA-256,
    /// `stat()`, and `PathBuf` formatting on the Winch thread and lets the
    /// background Cranelift workers hash, dedup, record, and compile.
    #[allow(dead_code)]
    pub fn enqueue_compile_raw(&mut self, wasm_bytes: Vec<u8>, dir: PathBuf, is_mem32: bool) {
        let _ = self.enqueue_compile_raw_arc(Arc::from(wasm_bytes), dir, is_mem32);
    }

    /// Shared-buffer variant of [`Self::enqueue_compile_raw`] allowing the
    /// foreground Winch deduplicator and background worker to share one
    /// `Arc<[u8]>` with zero extra copies.
    pub fn enqueue_compile_raw_arc(
        &mut self,
        wasm_bytes: Arc<[u8]>,
        dir: PathBuf,
        is_mem32: bool,
    ) -> bool {
        let byte_len = wasm_bytes.len();
        let seq = self.next_seq;
        let (lock, cvar) = &*self.queue;
        let accepted = if let Ok(mut st) = lock.lock() {
            if st.closed {
                false
            } else if st.pending_compile >= self.limits.max_pending_compile
                || (st.pending_compile > 0
                    && st.pending_compile_bytes.saturating_add(byte_len)
                        > self.limits.max_pending_compile_bytes)
            {
                self.dropped += 1;
                false
            } else {
                st.pending_compile += 1;
                st.pending_compile_bytes = st.pending_compile_bytes.saturating_add(byte_len);
                st.heap.push(PrioritizedJob {
                    priority: byte_len,
                    seq,
                    job: BgJob::CompileWasmRaw {
                        wasm_bytes,
                        dir,
                        is_mem32,
                        seq,
                    },
                });
                cvar.notify_one();
                true
            }
        } else {
            false
        };
        if accepted {
            self.next_seq += 1;
            self.queued += 1;
        }
        accepted
    }

    /// O(1) lock-free check for completed background tier-up modules ready for
    /// foreground hot-swap.
    #[inline]
    pub fn has_ready(&self) -> bool {
        self.ready_count.load(Ordering::Acquire) > 0
    }

    /// Non-blocking drain of completed background tier-up modules. Never blocks
    /// the foreground thread if a worker is momentarily pushing a notification.
    pub fn try_drain_ready(&self) -> Vec<ReadyTierUp> {
        if !self.has_ready() {
            return Vec::new();
        }
        let Ok(mut guard) = self.ready_queue.try_lock() else {
            return Vec::new();
        };
        let drained: Vec<ReadyTierUp> = guard.drain(..).collect();
        self.ready_count.store(0, Ordering::Release);
        drained
    }

    /// Return execution-ordered hashes recorded by `CompileWasmRaw` workers
    /// (call after `drain()`).
    pub fn take_worker_recorded_hashes(&self) -> Vec<String> {
        let Ok(mut tr) = self.hash_tracker.lock() else {
            return Vec::new();
        };
        tr.recorded.sort_by_key(|(seq, _)| *seq);
        tr.recorded.drain(..).map(|(_, d)| hex::encode(d)).collect()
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
            // E-core (`QOS_CLASS_BACKGROUND`) worker threads AND harness rayon
            // threads to P-cores (`QOS_CLASS_USER_INTERACTIVE`) mid-compile now
            // that foreground guest execution has finished.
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
                let mut ovs = Vec::with_capacity(self.handles.len() + 8);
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
                if let Some(ref h) = self.harness_handle {
                    if !h.is_finished() {
                        let ov = unsafe {
                            pthread_override_qos_class_start_np(h.as_pthread_t(), 0x21, 0)
                        };
                        if !ov.is_null() {
                            ovs.push(ov);
                        }
                    }
                }
                // Hold the tracker mutex while starting overrides so no rayon
                // thread can exit before `pthread_override_qos_class_start_np`
                // returns (synchronized with `exit_handler`).
                if let Some(ref tracker) = self.harness_pthreads {
                    if let Ok(g) = tracker.lock() {
                        for &tid in &g.pthreads {
                            let ov = unsafe { pthread_override_qos_class_start_np(tid, 0x21, 0) };
                            if !ov.is_null() {
                                ovs.push(ov);
                            }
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
                    fn pthread_override_qos_class_end_np(ov: *mut std::ffi::c_void) -> i32;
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
            dropped: self.dropped,
            coalesced: self.coalesced,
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

#[cfg(target_os = "macos")]
#[inline]
fn current_raw_pthread() -> std::os::unix::thread::RawPthread {
    use std::os::unix::thread::RawPthread;
    unsafe extern "C" {
        fn pthread_self() -> RawPthread;
    }
    unsafe { pthread_self() }
}

fn push_ready(
    ready_queue: &Mutex<VecDeque<ReadyTierUp>>,
    ready_count: &AtomicUsize,
    item: ReadyTierUp,
) {
    if let Ok(mut q) = ready_queue.lock() {
        while q.len() >= MAX_READY_QUEUE {
            q.pop_front();
        }
        q.push_back(item);
        ready_count.store(q.len(), Ordering::Release);
    }
}

/// Parallel background `.cwasm` prefetcher for warm AOT runs.
/// Reads a per-guest `.idx` manifest (written on cold runs in execution order)
/// and pre-deserializes `.cwasm` files on background threads into a sharded
/// map while the guest starts up, turning per-module `Module::deserialize_file`
/// (~27 us) into a contention-free `O(1)` in-memory hit (~0.2 us).
pub struct AotPrefetcher {
    shards: Arc<[Mutex<HashMap<String, Module>>; PREFETCH_SHARDS]>,
    ready_count: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handles: Vec<JoinHandle<()>>,
}

#[inline]
fn prefetch_shard_index(hash: &str) -> usize {
    (hash.as_bytes().first().copied().unwrap_or(0) as usize) & (PREFETCH_SHARDS - 1)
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
        let per_shard_cap = (hashes.len() / PREFETCH_SHARDS).max(4);
        let shards = Arc::new(std::array::from_fn(|_| {
            Mutex::new(HashMap::with_capacity(per_shard_cap))
        }));
        let ready_count = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let mut handles = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let engine = engine.clone();
            let dir = cache_dir.clone();
            let hashes = Arc::clone(&hashes);
            let next_idx = Arc::clone(&next_idx);
            let shards = Arc::clone(&shards);
            let ready_count = Arc::clone(&ready_count);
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
                    if let Ok((module, _)) = deserialize_verified_cwasm_file(&engine, &path) {
                        let shard_idx = prefetch_shard_index(hash);
                        if let Ok(mut guard) = shards[shard_idx].lock() {
                            if guard.insert(hash.clone(), module).is_none() {
                                ready_count.fetch_add(1, Ordering::Release);
                            }
                        }
                    }
                }
            }));
        }

        Some(Self {
            shards,
            ready_count,
            stop,
            handles,
        })
    }

    pub fn take(&self, hash: &str) -> Option<Module> {
        if self.ready_count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let shard_idx = prefetch_shard_index(hash);
        let removed = self.shards[shard_idx].lock().ok()?.remove(hash);
        if removed.is_some() {
            self.ready_count.fetch_sub(1, Ordering::AcqRel);
        }
        removed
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

#[allow(clippy::too_many_arguments)]
fn compile_wasm_job(
    engine: Option<&Engine>,
    compat_hash: u64,
    digest: [u8; 32],
    wasm_opt: Option<&Path>,
    opt_level: Option<&str>,
    wasm_bytes: &[u8],
    fallback_module: Option<Module>,
    dest: &Path,
    is_mem32: bool,
) -> Option<(Arc<Vec<u8>>, Option<Module>)> {
    let eng = engine?;
    // Fast-path: check global in-process content-addressed `.cwasm` pool first
    // so identical Wasm hashes across runs/threads compile at most ONCE.
    if let Some(cached) = global_cwasm_pool().get_cwasm(compat_hash, digest) {
        if !dest.exists() {
            let _ = atomic_write_cwasm_with_sidecar(eng, dest, &cached);
        }
        let pre_mod = global_cwasm_pool().get_for_engine(eng, digest);
        return Some((cached, pre_mod));
    }
    if dest.exists() {
        return None;
    }
    let opt_bytes = match (wasm_opt, opt_level) {
        (Some(tool), Some(lvl)) => run_wasm_opt(tool, lvl, wasm_bytes, is_mem32),
        _ => None,
    };
    let input = opt_bytes.as_deref().unwrap_or(wasm_bytes);
    let cwasm = match eng.precompile_module(input) {
        Ok(b) => b,
        Err(_) => {
            if let Some(m) = fallback_module {
                m.serialize().ok()?
            } else if opt_bytes.is_some() {
                // Retry without wasm-opt if wasm-opt output failed Cranelift.
                eng.precompile_module(wasm_bytes).ok()?
            } else {
                return None;
            }
        }
    };
    if atomic_write_cwasm_with_sidecar(eng, dest, &cwasm).is_err() {
        return None;
    }
    let cwasm_arc = Arc::new(cwasm);
    global_cwasm_pool().insert_cwasm(compat_hash, digest, Arc::clone(&cwasm_arc), None);
    Some((cwasm_arc, None))
}

fn run_wasm_opt(
    wasm_opt: &Path,
    opt_level: &str,
    wasm_bytes: &[u8],
    is_mem32: bool,
) -> Option<Vec<u8>> {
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

// ============================================================================
// Seamless Online-JIT -> Background Zig `--hot-only` Whole-ELF Tier-Up
// ============================================================================

/// Lightweight runtime PC-sample histogram collected during online JIT execution
/// and fed to `kwemu-aot emit --profile <tmp> --hot-only --hot-pct N`.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct PcSampleHistogram {
    samples: HashMap<u64, u64>,
    total_samples: u64,
}

#[allow(dead_code)]
impl PcSampleHistogram {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn record(&mut self, pc: u64, weight: u64) {
        if weight == 0 {
            return;
        }
        *self.samples.entry(pc).or_insert(0) =
            self.samples.get(&pc).copied().unwrap_or(0).saturating_add(weight);
        self.total_samples = self.total_samples.saturating_add(weight);
    }

    pub fn record_batch(&mut self, pairs: &[(u64, u64)]) {
        for &(pc, weight) in pairs {
            self.record(pc, weight);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn total_samples(&self) -> u64 {
        self.total_samples
    }

    /// Deterministic sorted `0xPC count` profile text compatible with
    /// `kwemu-aot emit --profile <path>`.
    pub fn to_profile_text(&self) -> String {
        let mut entries: Vec<(u64, u64)> = self.samples.iter().map(|(&k, &v)| (k, v)).collect();
        entries.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut out = String::with_capacity(entries.len() * 24 + 32);
        out.push_str("# kwemu runtime pc-sample histogram\n");
        for (pc, cnt) in entries {
            use std::fmt::Write;
            let _ = writeln!(&mut out, "0x{pc:x} {cnt}");
        }
        out
    }

    /// Stable 16-hex digest of the sorted histogram so different hot sets never
    /// collide on the same `.hot.cwasm` cache entry.
    pub fn fingerprint_hex(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.to_profile_text().as_bytes());
        let d = h.finalize();
        hex::encode(&d[..8])
    }
}

/// Single lifted function entry from a v2 `kwemu-aot` manifest JSON.
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct HotFuncEntry {
    pub pc_offset: u64,
    pub guest_va: u64,
    pub size: u64,
    pub export_name: String,
    #[serde(default)]
    pub has_br_table: bool,
}

/// Subset of the v2 `kwemu-aot` JSON manifest needed for zero-pause function-entry handoff.
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
pub struct HotElfManifest {
    pub schema_version: u32,
    pub build_id: String,
    pub elf_name: String,
    pub is_pie: bool,
    pub load_vaddr: u64,
    pub entry_vaddr: u64,
    pub wasm_sha256: String,
    pub wasm_bytes: usize,
    pub func_table: Vec<HotFuncEntry>,
}

/// End-to-end timing and artifact telemetry for a completed background Zig
/// `--hot-only` tier-up job.
#[derive(Debug, Clone, Default)]
#[allow(dead_code)]
pub struct HotElfTierMetrics {
    pub profile_write_ns: u64,
    pub zig_emit_ns: u64,
    pub precompile_ns: u64,
    pub deserialize_ns: u64,
    pub total_bg_ns: u64,
    pub wasm_bytes: usize,
    pub cwasm_bytes: usize,
    pub lifted_functions: usize,
    pub cache_hit: bool,
}

/// Ready-to-instantiate zero-copy `.hot.cwasm` tier-up handle published atomically
/// for zero-pause function-entry handoff.
#[allow(dead_code)]
pub struct HotElfTierHandle {
    pub build_id: String,
    pub elf_path: PathBuf,
    pub wasm_path: PathBuf,
    pub cwasm_path: PathBuf,
    pub manifest_path: PathBuf,
    pub manifest: HotElfManifest,
    pub module: Module,
    pub va_to_export: HashMap<u64, String>,
    pub metrics: HotElfTierMetrics,
}

#[allow(dead_code)]
impl HotElfTierHandle {
    /// O(1) lookup from guest virtual address to exported Wasm function name.
    #[inline]
    pub fn lookup_export(&self, guest_va: u64) -> Option<&str> {
        self.va_to_export.get(&guest_va).map(String::as_str)
    }
}

/// Configuration for [`BgZigWholeElfTierUp`].
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct BgZigTierUpConfig {
    /// Path to the pure-Zig `kwemu-aot` executable.
    pub kwemu_aot_bin: PathBuf,
    /// Directory where `<id>.hot.wasm`, `<id>.hot.manifest.json`, and
    /// `<id>.hot.cwasm` are stored atomically.
    pub cache_dir: PathBuf,
    /// Percentage of functions to lift in `--hot-only` mode (default: `10`).
    pub hot_pct: u32,
    /// macOS QoS class for the background tier-up worker (default: `Background`).
    pub qos: BgQos,
}

#[allow(dead_code)]
impl BgZigTierUpConfig {
    pub fn new(kwemu_aot_bin: PathBuf, cache_dir: PathBuf) -> Self {
        Self {
            kwemu_aot_bin,
            cache_dir,
            hot_pct: 10,
            qos: BgQos::Background,
        }
    }
}

/// Construct a 100% stock Wasmtime 52.0.1 [`Engine`] tuned for whole-ELF
/// `.hot.wasm` -> `.hot.cwasm` background precompilation and zero-copy
/// `Module::deserialize_file`:
/// - `Inlining::Yes`
/// - `table_lazy_init(false)`
/// - Spectre mitigations off (`enable_heap_access_spectre_mitigation=false`,
///   `enable_table_access_spectre_mitigation=false`)
/// - `memory_may_move(false)` + 4 GiB static reservation + 2 GiB guard (64-bit)
/// - `native_unwind_info(false)` on Unix
#[allow(dead_code)]
pub fn build_hot_elf_engine(parallel_compilation: bool) -> wasmtime::Result<Engine> {
    let mut config = Config::new();
    config.strategy(Strategy::Cranelift);
    config.cranelift_opt_level(OptLevel::Speed);
    config.compiler_inlining(Inlining::Yes);
    config.table_lazy_init(false);
    config.wasm_multi_memory(true);
    config.wasm_simd(true);
    config.wasm_relaxed_simd(true);
    config.relaxed_simd_deterministic(false);
    config.wasm_tail_call(true);
    config.wasm_multi_value(true);
    config.wasm_bulk_memory(true);
    config.wasm_wide_arithmetic(true);
    config.wasm_function_references(true);
    config.wasm_exceptions(true);
    config.wasm_branch_hinting(true);
    config.memory_init_cow(true);
    config.parallel_compilation(parallel_compilation);
    #[cfg(target_pointer_width = "64")]
    {
        config.signals_based_traps(true);
        config.memory_reservation(1u64 << 32);
        config.memory_guard_size(1u64 << 31);
        config.memory_may_move(false);
    }
    #[cfg(unix)]
    {
        config.native_unwind_info(false);
        config.wasm_backtrace_max_frames(None);
        config.wasm_backtrace_details(WasmBacktraceDetails::Disable);
    }
    // SAFETY: Valid Cranelift boolean settings in stock Wasmtime 52.0.1.
    unsafe {
        config.cranelift_flag_set("enable_heap_access_spectre_mitigation", "false");
        config.cranelift_flag_set("enable_table_access_spectre_mitigation", "false");
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        config.cranelift_flag_set("sign_return_address", "false");
    }
    Engine::new(&config)
}

fn sanitize_cache_id(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    if cleaned.is_empty() {
        "elf".to_string()
    } else {
        cleaned
    }
}

/// Seamless non-blocking background coordinator that tiers up from online JIT
/// execution to a pure-Zig `--hot-only` whole-ELF `.hot.cwasm` module with
/// **zero foreground stall**:
/// 1. Foreground calls [`Self::submit`] with a [`PcSampleHistogram`] + ELF path
///    + `build_id`; `submit()` returns immediately in microseconds.
/// 2. Background thread runs:
///    `kwemu-aot emit <elf> --profile <tmp> --hot-only --hot-pct N -o <cache>/<id>.hot.wasm --manifest <cache>/<id>.hot.manifest.json`
///    -> `Engine::precompile_module` -> atomic `<id>.hot.cwasm` write
///    -> zero-copy `Module::deserialize_file` -> publishes `Arc<HotElfTierHandle>`
///    behind an `AtomicBool` release barrier.
/// 3. Foreground polls [`Self::is_ready`] (single `Acquire` load) /
///    [`Self::try_get_ready`] (`try_lock` only after `is_ready()`) at function
///    entry for zero-pause handoff!
#[allow(dead_code)]
pub struct BgZigWholeElfTierUp {
    engine: Engine,
    config: BgZigTierUpConfig,
    ready: Arc<AtomicBool>,
    in_flight: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
    last_error: Arc<Mutex<Option<String>>>,
    handle_slot: Arc<Mutex<Option<Arc<HotElfTierHandle>>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

#[allow(dead_code)]
impl BgZigWholeElfTierUp {
    pub fn new(engine: Engine, config: BgZigTierUpConfig) -> Self {
        Self {
            engine,
            config,
            ready: Arc::new(AtomicBool::new(false)),
            in_flight: Arc::new(AtomicBool::new(false)),
            failed: Arc::new(AtomicBool::new(false)),
            last_error: Arc::new(Mutex::new(None)),
            handle_slot: Arc::new(Mutex::new(None)),
            worker: Mutex::new(None),
        }
    }

    /// Submit a background Zig `--hot-only` tier-up request with **0 foreground
    /// blocking**. Returns `true` if a background worker was spawned, `false` if
    /// a job is already in flight or a ready handle has already been published.
    pub fn submit(
        &self,
        elf_path: PathBuf,
        build_id: impl Into<String>,
        histogram: PcSampleHistogram,
    ) -> bool {
        if self.ready.load(Ordering::Acquire) {
            return false;
        }
        if self
            .in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }
        self.failed.store(false, Ordering::Release);
        if let Ok(mut e) = self.last_error.lock() {
            *e = None;
        }

        let engine = self.engine.clone();
        let config = self.config.clone();
        let build_id = build_id.into();
        let ready = Arc::clone(&self.ready);
        let in_flight = Arc::clone(&self.in_flight);
        let failed = Arc::clone(&self.failed);
        let last_error = Arc::clone(&self.last_error);
        let handle_slot = Arc::clone(&self.handle_slot);

        let jh = thread::spawn(move || {
            set_thread_qos_background(config.qos);
            match run_bg_zig_tierup_pipeline(&engine, &config, &elf_path, &build_id, &histogram) {
                Ok(handle) => {
                    let arc = Arc::new(handle);
                    if let Ok(mut slot) = handle_slot.lock() {
                        *slot = Some(arc);
                        ready.store(true, Ordering::Release);
                    } else {
                        failed.store(true, Ordering::Release);
                    }
                }
                Err(msg) => {
                    if let Ok(mut e) = last_error.lock() {
                        *e = Some(msg);
                    }
                    failed.store(true, Ordering::Release);
                }
            }
            in_flight.store(false, Ordering::Release);
        });

        if let Ok(mut w) = self.worker.lock() {
            if let Some(prev) = w.replace(jh) {
                let _ = prev.join();
            }
        }
        true
    }

    /// O(1) lock-free check for function-entry handoff.
    #[inline]
    pub fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_in_flight(&self) -> bool {
        self.in_flight.load(Ordering::Acquire)
    }

    #[inline]
    pub fn has_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// Non-blocking fetch of the published [`HotElfTierHandle`]. Never stalls
    /// the foreground thread: returns `None` immediately when `!is_ready()`.
    pub fn try_get_ready(&self) -> Option<Arc<HotElfTierHandle>> {
        if !self.is_ready() {
            return None;
        }
        self.handle_slot
            .try_lock()
            .ok()
            .and_then(|g| g.as_ref().map(Arc::clone))
    }

    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|g| g.clone())
    }

    /// Wait for the background worker to finish (used on shutdown or in tests).
    pub fn wait_until_done(&self) -> Option<Arc<HotElfTierHandle>> {
        let jh = self.worker.lock().ok().and_then(|mut g| g.take());
        if let Some(h) = jh {
            let _ = h.join();
        }
        self.handle_slot
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(Arc::clone))
    }
}

impl Drop for BgZigWholeElfTierUp {
    fn drop(&mut self) {
        let _ = self.wait_until_done();
    }
}

fn run_bg_zig_tierup_pipeline(
    engine: &Engine,
    config: &BgZigTierUpConfig,
    elf_path: &Path,
    build_id: &str,
    histogram: &PcSampleHistogram,
) -> Result<HotElfTierHandle, String> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let t_total = Instant::now();
    std::fs::create_dir_all(&config.cache_dir)
        .map_err(|e| format!("failed to create cache dir {}: {e}", config.cache_dir.display()))?;

    let compat_key = engine_compat_key(engine);
    let hist_fp = histogram.fingerprint_hex();
    let hot_pct = config.hot_pct.clamp(1, 100);
    let safe_id = format!(
        "{}-p{}-{:016x}-{}",
        sanitize_cache_id(build_id),
        hot_pct,
        compat_key,
        hist_fp
    );

    let wasm_path = config.cache_dir.join(format!("{safe_id}.hot.wasm"));
    let manifest_path = config.cache_dir.join(format!("{safe_id}.hot.manifest.json"));
    let cwasm_path = config.cache_dir.join(format!("{safe_id}.hot.cwasm"));

    let mut metrics = HotElfTierMetrics::default();

    // Fast path: reuse existing atomic `.hot.cwasm` + `.hot.cwasm.sha256` + `.hot.manifest.json`
    // after verifying `O_NOFOLLOW`, private `0o600`/same-UID ownership, and streaming SHA-256.
    if let Ok(manifest_bytes) = read_private_regular_file(&manifest_path, MAX_HOT_MANIFEST_BYTES) {
        if let Ok(manifest) = serde_json::from_slice::<HotElfManifest>(&manifest_bytes) {
            let t_deser = Instant::now();
            if let Ok((module, cwasm_len)) = deserialize_verified_cwasm_file(engine, &cwasm_path) {
                metrics.deserialize_ns = t_deser.elapsed().as_nanos() as u64;
                metrics.total_bg_ns = t_total.elapsed().as_nanos() as u64;
                metrics.wasm_bytes = manifest.wasm_bytes;
                metrics.cwasm_bytes = cwasm_len;
                metrics.lifted_functions = manifest.func_table.len();
                metrics.cache_hit = true;
                let mut va_to_export = HashMap::with_capacity(manifest.func_table.len());
                for f in &manifest.func_table {
                    va_to_export.insert(f.guest_va, f.export_name.clone());
                }
                return Ok(HotElfTierHandle {
                    build_id: build_id.to_string(),
                    elf_path: elf_path.to_path_buf(),
                    wasm_path,
                    cwasm_path,
                    manifest_path,
                    manifest,
                    module,
                    va_to_export,
                    metrics,
                });
            }
        }
    }

    // 1. Write lightweight PC-sample histogram to a temp file
    let t_prof = Instant::now();
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_profile = config.cache_dir.join(format!(
        "{safe_id}.prof.{}.{seq}.tmp",
        std::process::id()
    ));
    let prof_text = histogram.to_profile_text();
    std::fs::write(&tmp_profile, prof_text.as_bytes())
        .map_err(|e| format!("failed to write profile {}: {e}", tmp_profile.display()))?;
    metrics.profile_write_ns = t_prof.elapsed().as_nanos() as u64;

    // 2. Spawn pure-Zig `kwemu-aot emit <elf> --profile <tmp> --hot-only --hot-pct N -o <id>.hot.wasm`
    let t_zig = Instant::now();
    let tmp_wasm = config.cache_dir.join(format!(
        "{safe_id}.hot.wasm.tmp.{}.{seq}",
        std::process::id()
    ));
    let tmp_manifest = config.cache_dir.join(format!(
        "{safe_id}.hot.manifest.json.tmp.{}.{seq}",
        std::process::id()
    ));
    let pct_str = hot_pct.to_string();
    let output = Command::new(&config.kwemu_aot_bin)
        .arg("emit")
        .arg(elf_path)
        .arg("--profile")
        .arg(&tmp_profile)
        .arg("--hot-only")
        .arg("--hot-pct")
        .arg(&pct_str)
        .arg("-o")
        .arg(&tmp_wasm)
        .arg("--manifest")
        .arg(&tmp_manifest)
        .output();
    let _ = std::fs::remove_file(&tmp_profile);

    let out = match output {
        Ok(o) => o,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_wasm);
            let _ = std::fs::remove_file(&tmp_manifest);
            return Err(format!(
                "failed to spawn kwemu-aot '{}': {e}",
                config.kwemu_aot_bin.display()
            ));
        }
    };
    metrics.zig_emit_ns = t_zig.elapsed().as_nanos() as u64;
    if !out.status.success() {
        let _ = std::fs::remove_file(&tmp_wasm);
        let _ = std::fs::remove_file(&tmp_manifest);
        return Err(format!(
            "kwemu-aot exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    let wasm_bytes = std::fs::read(&tmp_wasm)
        .map_err(|e| format!("failed to read emitted {}: {e}", tmp_wasm.display()))?;
    let manifest_bytes = std::fs::read(&tmp_manifest)
        .map_err(|e| format!("failed to read emitted {}: {e}", tmp_manifest.display()))?;
    let _ = std::fs::remove_file(&tmp_wasm);
    let _ = std::fs::remove_file(&tmp_manifest);

    atomic_write_private(&wasm_path, &wasm_bytes)
        .map_err(|e| format!("atomic_write_private {} failed: {e}", wasm_path.display()))?;
    atomic_write_private(&manifest_path, &manifest_bytes)
        .map_err(|e| format!("atomic_write_private {} failed: {e}", manifest_path.display()))?;

    let manifest: HotElfManifest = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| format!("failed to parse hot manifest JSON: {e}"))?;
    metrics.wasm_bytes = wasm_bytes.len();
    metrics.lifted_functions = manifest.func_table.len();

    // 3. Precompile `.hot.wasm` -> `.hot.cwasm` + `.hot.cwasm.sha256` with stock Wasmtime 52.0.1
    let t_pre = Instant::now();
    let cwasm_bytes = engine
        .precompile_module(&wasm_bytes)
        .map_err(|e| format!("Wasmtime precompile_module failed: {e}"))?;
    atomic_write_cwasm_with_sidecar(engine, &cwasm_path, &cwasm_bytes).map_err(|e| {
        format!(
            "atomic_write_cwasm_with_sidecar {} failed: {e}",
            cwasm_path.display()
        )
    })?;
    metrics.precompile_ns = t_pre.elapsed().as_nanos() as u64;
    metrics.cwasm_bytes = cwasm_bytes.len();

    // 4. Verified zero-copy load via `O_NOFOLLOW` + `0o600`/same-UID + SHA-256 + `deserialize_file`
    let t_deser = Instant::now();
    let (module, _) = deserialize_verified_cwasm_file(engine, &cwasm_path)?;
    metrics.deserialize_ns = t_deser.elapsed().as_nanos() as u64;
    metrics.total_bg_ns = t_total.elapsed().as_nanos() as u64;

    let mut va_to_export = HashMap::with_capacity(manifest.func_table.len());
    for f in &manifest.func_table {
        va_to_export.insert(f.guest_va, f.export_name.clone());
    }

    Ok(HotElfTierHandle {
        build_id: build_id.to_string(),
        elf_path: elf_path.to_path_buf(),
        wasm_path,
        cwasm_path,
        manifest_path,
        manifest,
        module,
        va_to_export,
        metrics,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        CompilerKind, EngineTuning, InliningArg, OptLevelArg, RegallocArg, build_engine,
    };
    use wasm_encoder::{
        CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction,
        Module as EncModule, TypeSection, ValType,
    };

    fn test_tuning() -> EngineTuning {
        EngineTuning {
            opt_level: OptLevelArg::Speed,
            regalloc: RegallocArg::Backtracking,
            inlining: InliningArg::No,
            enable_branch_hinting: false,
            unwind_info: false,
            address_map: false,
            table_lazy_init: false,
            guard_before_memory: false,
            memory_init_cow: true,
            alias_analysis: true,
            licm: true,
            func_align_log2: 0,
            spectre_mitigations: false,
            pauth: false,
            parallel_compilation: false,
            pooling: false,
        }
    }

    fn build_const_return_wasm(ret_val: i64) -> Vec<u8> {
        let mut types = TypeSection::new();
        types.ty().function([], [ValType::I64]);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        let mut codes = CodeSection::new();
        let mut f = Function::new([]);
        f.instruction(&Instruction::I64Const(ret_val));
        f.instruction(&Instruction::End);
        codes.function(&f);
        let mut m = EncModule::new();
        m.section(&types);
        m.section(&funcs);
        m.section(&exports);
        m.section(&codes);
        m.finish()
    }

    fn make_temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kwemu-bg-aot-test-{}-{}-{seq}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn async_serialize_bounded_queue_coalesces_duplicates_and_persists_atomically() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let dir = make_temp_dir("async-ser");

        let mut mods = Vec::new();
        for i in 0..8 {
            let wasm = build_const_return_wasm(1000 + i);
            let digest: [u8; 32] = Sha256::digest(&wasm).into();
            let module = Module::new(&engine, &wasm).unwrap();
            mods.push((i, digest, module));
        }

        let limits = BgAotLimits {
            max_pending_serialize: 32,
            max_pending_compile: 32,
            max_pending_compile_bytes: 4 * 1024 * 1024,
        };
        let mut pool = BgAotPool::spawn_with_limits(2, None, None, None, BgQos::Utility, limits);
        let ckey = engine_compat_key(&engine);

        for (_, digest, module) in &mods {
            let dest = dir.join(format!("{}.cwasm", hex::encode(digest)));
            // Enqueue the same key 3x: first accepts, next two coalesce in O(1).
            assert!(pool.enqueue_serialize_with_hash(module.clone(), dest.clone(), *digest, ckey));
            assert!(!pool.enqueue_serialize_with_hash(module.clone(), dest.clone(), *digest, ckey));
            assert!(!pool.enqueue_serialize_with_hash(module.clone(), dest, *digest, ckey));
        }

        let summary = pool.drain();
        assert_eq!(summary.queued, 8);
        assert_eq!(summary.compiled, 8);
        assert_eq!(summary.coalesced, 16);
        assert_eq!(summary.dropped, 0);

        // Verify every `.cwasm` file exists, has zero leftover `.tmp` files,
        // and deserializes cleanly with exact return value.
        for (i, digest, _) in &mods {
            let dest = dir.join(format!("{}.cwasm", hex::encode(digest)));
            assert!(dest.is_file(), "missing {}", dest.display());
            let loaded = unsafe { Module::deserialize_file(&engine, &dest) }.unwrap();
            let mut store = wasmtime::Store::new(&engine, ());
            let inst = wasmtime::Instance::new(&mut store, &loaded, &[]).unwrap();
            let f = inst.get_typed_func::<(), i64>(&mut store, "f").unwrap();
            assert_eq!(f.call(&mut store, ()).unwrap(), 1000 + *i);
        }
        for entry in std::fs::read_dir(&dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.contains(".tmp."),
                "leftover temp file after atomic write: {name}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_serialize_queue_drops_without_blocking_when_capacity_exceeded() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let dir = make_temp_dir("bounded-drop");

        // Zero-capacity serialize queue forces immediate non-blocking drop
        // deterministically regardless of thread scheduling speed.
        let limits = BgAotLimits {
            max_pending_serialize: 0,
            max_pending_compile: 4,
            max_pending_compile_bytes: 1024 * 1024,
        };
        let mut pool = BgAotPool::spawn_with_limits(1, None, None, None, BgQos::Utility, limits);
        let wasm = build_const_return_wasm(42);
        let digest: [u8; 32] = Sha256::digest(&wasm).into();
        let module = Module::new(&engine, &wasm).unwrap();
        let dest = dir.join(format!("{}.cwasm", hex::encode(digest)));

        assert!(!pool.enqueue_serialize_with_hash(module, dest, digest, engine_compat_key(&engine)));
        let summary = pool.drain();
        assert_eq!(summary.queued, 0);
        assert_eq!(summary.dropped, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn global_cwasm_pool_shares_same_engine_and_cross_engine_and_evicts_bounded() {
        let engine_a = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let engine_b = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        assert!(!Engine::same(&engine_a, &engine_b));
        assert_eq!(engine_compat_key(&engine_a), engine_compat_key(&engine_b));

        let cache = GlobalCwasmPool::new(2, 16 * 1024 * 1024);

        let wasm1 = build_const_return_wasm(111);
        let h1: [u8; 32] = Sha256::digest(&wasm1).into();
        let m1 = Module::new(&engine_a, &wasm1).unwrap();
        let b1 = Arc::new(m1.serialize().unwrap());
        cache.insert_cwasm(engine_compat_key(&engine_a), h1, b1, Some(m1));

        // Same-engine hit returns exact same Engine Module (zero deserialize).
        let hit_a = cache.get_for_engine(&engine_a, h1).unwrap();
        assert!(Engine::same(&engine_a, hit_a.engine()));

        // Cross-engine hit deserializes cleanly for engine_b without recompiling.
        let hit_b = cache.get_for_engine(&engine_b, h1).unwrap();
        assert!(Engine::same(&engine_b, hit_b.engine()));
        let mut store_b = wasmtime::Store::new(&engine_b, ());
        let inst_b = wasmtime::Instance::new(&mut store_b, &hit_b, &[]).unwrap();
        let f_b = inst_b.get_typed_func::<(), i64>(&mut store_b, "f").unwrap();
        assert_eq!(f_b.call(&mut store_b, ()).unwrap(), 111);

        // Insert 2 more entries to verify strict bounded eviction (max_entries = 2).
        for val in [222, 333] {
            let w = build_const_return_wasm(val);
            let h: [u8; 32] = Sha256::digest(&w).into();
            let m = Module::new(&engine_a, &w).unwrap();
            cache.insert_module(&engine_a, h, m);
        }
        assert_eq!(cache.len(), 2);
        assert!(cache.get_for_engine(&engine_a, h1).is_none());
    }

    #[test]
    fn bg_compile_raw_deduplicates_hashes_and_publishes_ready_tierups() {
        let cl_engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let dir = make_temp_dir("tierup-dedup");

        let wasm_a = build_const_return_wasm(7001);
        let wasm_b = build_const_return_wasm(7002);
        let hash_a: [u8; 32] = Sha256::digest(&wasm_a).into();
        let hash_b: [u8; 32] = Sha256::digest(&wasm_b).into();

        let mut pool = BgAotPool::spawn_with_limits(
            2,
            Some(cl_engine.clone()),
            None,
            None,
            BgQos::Utility,
            BgAotLimits::default(),
        );

        // Enqueue duplicates of wasm_a and one wasm_b.
        pool.enqueue_compile_raw(wasm_a.clone(), dir.clone(), false);
        pool.enqueue_compile_raw(wasm_a.clone(), dir.clone(), false);
        pool.enqueue_compile_raw(wasm_b.clone(), dir.clone(), false);
        pool.enqueue_compile_raw(wasm_a, dir.clone(), false);

        let summary = pool.drain();
        assert_eq!(summary.queued, 4);
        // Only 2 unique hashes should actually compile!
        assert_eq!(summary.compiled, 2);

        let hashes = pool.take_worker_recorded_hashes();
        assert_eq!(hashes.len(), 2);
        assert_eq!(hashes[0], hex::encode(hash_a));
        assert_eq!(hashes[1], hex::encode(hash_b));

        // Ready tier-up notifications should be available non-blockingly.
        assert!(pool.has_ready());
        let ready = pool.try_drain_ready();
        assert_eq!(ready.len(), 2);
        assert!(!pool.has_ready());

        // Verify both `.cwasm` files on disk deserialize & execute cleanly.
        for (h, expected) in [(hash_a, 7001), (hash_b, 7002)] {
            let path = dir.join(format!("{}.cwasm", hex::encode(h)));
            assert!(path.is_file());
            let m = unsafe { Module::deserialize_file(&cl_engine, &path) }.unwrap();
            let mut store = wasmtime::Store::new(&cl_engine, ());
            let inst = wasmtime::Instance::new(&mut store, &m, &[]).unwrap();
            let f = inst.get_typed_func::<(), i64>(&mut store, "f").unwrap();
            assert_eq!(f.call(&mut store, ()).unwrap(), expected);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_flushes_pending_cwasm_writes_before_exit() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let dir = make_temp_dir("drop-flush");
        let wasm = build_const_return_wasm(9999);
        let digest: [u8; 32] = Sha256::digest(&wasm).into();
        let dest = dir.join(format!("{}.cwasm", hex::encode(digest)));
        {
            let module = Module::new(&engine, &wasm).unwrap();
            let mut pool = BgAotPool::spawn(1, None, None, None, BgQos::Utility);
            pool.enqueue_serialize(module, dest.clone());
            // Do NOT call drain() explicitly; Drop must flush cleanly.
        }
        assert!(dest.is_file(), "Drop did not flush .cwasm to disk");
        let loaded = unsafe { Module::deserialize_file(&engine, &dest) }.unwrap();
        let mut store = wasmtime::Store::new(&engine, ());
        let inst = wasmtime::Instance::new(&mut store, &loaded, &[]).unwrap();
        let f = inst.get_typed_func::<(), i64>(&mut store, "f").unwrap();
        assert_eq!(f.call(&mut store, ()).unwrap(), 9999);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn build_synthetic_aarch64_elf(add_imm: u32) -> Vec<u8> {
        let mut buf = vec![0u8; 0x2000];
        let text_off: usize = 0x400;
        let text_va: u64 = 0x10000;
        // Fn 0 @ 0x10000 (hot function): add x0, x0, #add_imm; ret
        let add_insn: u32 = 0x9100_0000 | ((add_imm & 0xfff) << 10);
        // Fn 1 @ 0x10008 (cold entry): bl 0x10000; ret
        let insns: [u32; 4] = [add_insn, 0xd65f_03c0, 0x97ff_fffe, 0xd65f_03c0];
        for (i, w) in insns.iter().enumerate() {
            buf[text_off + i * 4..text_off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        // ELF64 little-endian ET_EXEC EM_AARCH64 header
        buf[0..4].copy_from_slice(&0x464c_457fu32.to_le_bytes());
        buf[4] = 2;
        buf[5] = 1;
        buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        buf[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
        buf[24..32].copy_from_slice(&(text_va + 8).to_le_bytes()); // e_entry = Fn 1
        buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        buf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
        // PT_LOAD (PF_R | PF_X)
        buf[64..68].copy_from_slice(&1u32.to_le_bytes());
        buf[68..72].copy_from_slice(&5u32.to_le_bytes());
        buf[72..80].copy_from_slice(&(text_off as u64).to_le_bytes());
        buf[80..88].copy_from_slice(&text_va.to_le_bytes());
        buf[96..104].copy_from_slice(&((insns.len() * 4) as u64).to_le_bytes());
        buf[104..112].copy_from_slice(&((insns.len() * 4) as u64).to_le_bytes());
        buf[112..120].copy_from_slice(&0x1000u64.to_le_bytes());
        buf
    }

    fn resolve_or_build_kwemu_aot() -> PathBuf {
        if let Ok(p) = std::env::var("KWEMU_AOT_BIN") {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return pb;
            }
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_root = manifest_dir
            .parent()
            .and_then(Path::parent)
            .unwrap_or(&manifest_dir);
        let candidates = [
            PathBuf::from("/tmp/kwemu-aot-w18"),
            repo_root.join("zig-out/bin/kwemu-aot"),
            std::env::temp_dir().join("kwemu-aot-test-bin"),
        ];
        for c in &candidates {
            if c.is_file() {
                return c.clone();
            }
        }
        // Build once into temp dir using Zig 0.16
        let zig_bin = [
            PathBuf::from("zig"),
            repo_root.join("../unkernel/vendor/toolchain/zig/zig"),
        ]
        .into_iter()
        .find(|z| Command::new(z).arg("version").output().is_ok())
        .expect("zig compiler not found for building kwemu-aot test binary");

        let out_bin = std::env::temp_dir().join("kwemu-aot-test-bin");
        let status = Command::new(zig_bin)
            .current_dir(repo_root)
            .args([
                "build-exe",
                "-O",
                "ReleaseFast",
                "src/aot_cli.zig",
                &format!("-femit-bin={}", out_bin.display()),
            ])
            .status()
            .expect("failed to invoke zig build-exe");
        assert!(status.success(), "zig build-exe src/aot_cli.zig failed");
        out_bin
    }

    #[test]
    fn bg_zig_tierup_engine_config_and_histogram_format() {
        let engine = build_hot_elf_engine(false).expect("stock Wasmtime 52.0.1 engine build");
        assert_ne!(engine_compat_key(&engine), 0);

        let mut hist = PcSampleHistogram::new();
        assert!(hist.is_empty());
        hist.record(0x10008, 150);
        hist.record(0x10000, 9000);
        hist.record(0x10000, 1000);
        hist.record(0x10010, 0);
        assert_eq!(hist.len(), 2);
        assert_eq!(hist.total_samples(), 10_150);

        let txt = hist.to_profile_text();
        let lines: Vec<&str> = txt.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(lines, vec!["0x10000 10000", "0x10008 150"]);
    }

    #[test]
    fn bg_zig_whole_elf_tierup_end_to_end_nonblocking_handoff() {
        let kwemu_aot_bin = resolve_or_build_kwemu_aot();
        let engine = build_hot_elf_engine(false).unwrap();
        let dir = make_temp_dir("bg-zig-tierup");

        // Write synthetic AArch64 ELF (Fn 0 @ 0x10000 = `x0 + 42`, Fn 1 @ 0x10008 = `_start`)
        let elf_path = dir.join("synth_hot.elf");
        std::fs::write(&elf_path, build_synthetic_aarch64_elf(42)).unwrap();

        let mut hist = PcSampleHistogram::new();
        hist.record(0x10000, 50_000);

        let cfg = BgZigTierUpConfig {
            kwemu_aot_bin: kwemu_aot_bin.clone(),
            cache_dir: dir.join("cache"),
            hot_pct: 10,
            qos: BgQos::Utility,
        };
        let coord = BgZigWholeElfTierUp::new(engine.clone(), cfg.clone());
        assert!(!coord.is_ready());
        assert!(coord.try_get_ready().is_none());

        // 1. Verify non-blocking submission (0 foreground stall!)
        let t_sub = Instant::now();
        assert!(coord.submit(elf_path.clone(), "test-build-id-01", hist.clone()));
        let submit_ms = t_sub.elapsed().as_secs_f64() * 1000.0;
        assert!(
            submit_ms < 25.0,
            "submit() blocked foreground for {submit_ms:.2} ms"
        );

        // Duplicate submission while in-flight or ready is coalesced in O(1)
        assert!(!coord.submit(elf_path.clone(), "test-build-id-01", hist.clone()));

        // 2. Wait for background Zig `--hot-only` emission -> `.hot.cwasm` -> `deserialize_file`
        let handle = coord
            .wait_until_done()
            .unwrap_or_else(|| panic!("bg tier-up failed: {:?}", coord.last_error()));
        assert!(coord.is_ready());
        assert!(!coord.has_failed());
        assert!(coord.try_get_ready().is_some());

        // Verify artifacts on disk and zero leftover temp files
        assert!(handle.wasm_path.is_file());
        assert!(handle.cwasm_path.is_file());
        assert!(handle.manifest_path.is_file());
        assert!(!handle.metrics.cache_hit);
        assert_eq!(handle.manifest.schema_version, 2);
        assert_eq!(handle.manifest.func_table.len(), 1);
        let export_name = handle
            .lookup_export(0x10000)
            .expect("profiled hot function 0x10000 must be lifted")
            .to_string();

        // 3. Instantiate the zero-copy deserialized `.hot.cwasm` Module and invoke it!
        let mut store = wasmtime::Store::new(&engine, ());
        let mem0 = wasmtime::Memory::new(&mut store, wasmtime::MemoryType::new(24, None).unwrap()).unwrap();
        let mem1 =
            wasmtime::Memory::new(&mut store, wasmtime::MemoryType::new(32, None).unwrap()).unwrap();
        let stub_fn = |_: i64, _: i32, _: i32| -> i32 { 0 };
        let f_disp = wasmtime::Func::wrap(&mut store, stub_fn);
        let f_svc = wasmtime::Func::wrap(&mut store, stub_fn);
        let f_fb = wasmtime::Func::wrap(&mut store, stub_fn);

        let inst = wasmtime::Instance::new(
            &mut store,
            &handle.module,
            &[
                mem0.into(),
                mem1.into(),
                f_disp.into(),
                f_svc.into(),
                f_fb.into(),
            ],
        )
        .expect("instantiating deserialized .hot.cwasm failed");

        let func = inst
            .get_typed_func::<(i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32), (i64, i32)>(
                &mut store,
                &export_name,
            )
            .expect("missing hot export with v2 reg ABI");
        let (ret_val, status) = func
            .call(&mut store, (100, 0, 0, 0, 0, 0, 0, 0, 0x10000, 0, 0x10000))
            .expect("invoking lifted hot function failed");
        assert_eq!(status, 0, "expected BAILOUT_OK (0)");
        assert_eq!(ret_val, 142, "expected 100 + 42 == 142");

        // 4. Verify warm cache hit on a fresh coordinator reuses `.hot.cwasm` via verified deserialize_file
        let coord2 = BgZigWholeElfTierUp::new(engine.clone(), cfg.clone());
        assert!(coord2.submit(elf_path.clone(), "test-build-id-01", hist.clone()));
        let handle2 = coord2.wait_until_done().expect("warm cache hit failed");
        assert!(handle2.metrics.cache_hit);
        assert_eq!(handle2.lookup_export(0x10000), Some(export_name.as_str()));
        assert!(cwasm_sha256_sidecar_path(&handle2.cwasm_path).is_file());

        // 4b. Verify tampering `.hot.cwasm` causes fail-closed rejection and transparent self-heal
        let mut tampered = std::fs::read(&handle2.cwasm_path).unwrap();
        let last = tampered.len() - 1;
        tampered[last] ^= 0xff;
        atomic_write_private(&handle2.cwasm_path, &tampered).unwrap();
        assert!(
            deserialize_verified_cwasm_file(&engine, &handle2.cwasm_path).is_err(),
            "tampered .hot.cwasm must be rejected"
        );
        let coord3 = BgZigWholeElfTierUp::new(engine.clone(), cfg);
        assert!(coord3.submit(elf_path.clone(), "test-build-id-01", hist));
        let handle3 = coord3
            .wait_until_done()
            .unwrap_or_else(|| panic!("self-heal tier-up failed: {:?}", coord3.last_error()));
        assert!(!handle3.metrics.cache_hit, "tampered cache must self-heal via re-emit");

        // Verify zero leftover `.tmp` files in cache_dir
        for entry in std::fs::read_dir(dir.join("cache")).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp"), "leftover temp file: {name}");
        }

        // 5. If real e2e_chess.elf exists in zig-out, also measure real-ELF end-to-end bg tier-up!
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let chess_elf = manifest_dir
            .parent()
            .and_then(Path::parent)
            .unwrap_or(&manifest_dir)
            .join("zig-out/guest/e2e/e2e_chess.elf");
        if chess_elf.is_file() {
            let mut chess_hist = PcSampleHistogram::new();
            chess_hist.record(0x0040_0000, 1);
            let chess_cfg = BgZigTierUpConfig {
                kwemu_aot_bin,
                cache_dir: dir.join("cache-chess"),
                hot_pct: 10,
                qos: BgQos::Utility,
            };
            let chess_coord = BgZigWholeElfTierUp::new(engine, chess_cfg);
            assert!(chess_coord.submit(chess_elf, "e2e-chess-test", chess_hist));
            let ch = chess_coord
                .wait_until_done()
                .unwrap_or_else(|| panic!("chess bg tier-up failed: {:?}", chess_coord.last_error()));
            assert!(ch.metrics.lifted_functions >= 1);
            assert!(ch.cwasm_path.is_file());
            eprintln!(
                "BG_ZIG_CHESS_METRICS zig_emit_ms={:.3} precompile_ms={:.3} deser_ms={:.3} total_bg_ms={:.3} wasm_bytes={} cwasm_bytes={} lifted={}",
                ch.metrics.zig_emit_ns as f64 / 1e6,
                ch.metrics.precompile_ns as f64 / 1e6,
                ch.metrics.deserialize_ns as f64 / 1e6,
                ch.metrics.total_bg_ns as f64 / 1e6,
                ch.metrics.wasm_bytes,
                ch.metrics.cwasm_bytes,
                ch.metrics.lifted_functions,
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verified_cwasm_deserialization_enforces_nofollow_mode_and_sha256_sidecar() {
        let engine = build_engine(CompilerKind::Cranelift, test_tuning()).unwrap();
        let dir = make_temp_dir("cwasm-verify");

        let wasm = build_const_return_wasm(4242);
        let cwasm_bytes = engine.precompile_module(&wasm).unwrap();
        let cwasm_path = dir.join("artifact.cwasm");
        let sidecar_path = cwasm_sha256_sidecar_path(&cwasm_path);

        atomic_write_cwasm_with_sidecar(&engine, &cwasm_path, &cwasm_bytes).unwrap();
        assert!(cwasm_path.is_file());
        assert!(sidecar_path.is_file());

        // 1. Valid verified load succeeds and executes
        let (module, len) = deserialize_verified_cwasm_file(&engine, &cwasm_path).unwrap();
        assert_eq!(len, cwasm_bytes.len());
        let mut store = wasmtime::Store::new(&engine, ());
        let inst = wasmtime::Instance::new(&mut store, &module, &[]).unwrap();
        let f = inst.get_typed_func::<(), i64>(&mut store, "f").unwrap();
        assert_eq!(f.call(&mut store, ()).unwrap(), 4242);

        // 2. Tampered cwasm byte is rejected
        let mut bad = cwasm_bytes.clone();
        bad[0] ^= 0x01;
        atomic_write_private(&cwasm_path, &bad).unwrap();
        let err = deserialize_verified_cwasm_file(&engine, &cwasm_path).unwrap_err();
        assert!(err.contains("sha256 mismatch"), "unexpected err: {err}");
        atomic_write_private(&cwasm_path, &cwasm_bytes).unwrap();

        // 3. Missing sidecar is rejected
        std::fs::remove_file(&sidecar_path).unwrap();
        assert!(deserialize_verified_cwasm_file(&engine, &cwasm_path).is_err());
        atomic_write_cwasm_with_sidecar(&engine, &cwasm_path, &cwasm_bytes).unwrap();

        // 4. Unix 0o600 permission check & symlink rejection (`O_NOFOLLOW`)
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
            let mode = std::fs::metadata(&cwasm_path).unwrap().mode() & 0o777;
            assert_eq!(mode, 0o600, "cwasm must be created with 0o600");
            let sc_mode = std::fs::metadata(&sidecar_path).unwrap().mode() & 0o777;
            assert_eq!(sc_mode, 0o600, "sidecar must be created with 0o600");

            std::fs::set_permissions(&cwasm_path, std::fs::Permissions::from_mode(0o644)).unwrap();
            let err = deserialize_verified_cwasm_file(&engine, &cwasm_path).unwrap_err();
            assert!(
                err.contains("unsafe ownership or permissions"),
                "expected permission error, got: {err}"
            );
            std::fs::set_permissions(&cwasm_path, std::fs::Permissions::from_mode(0o600)).unwrap();

            let link_cwasm = dir.join("link.cwasm");
            let link_sidecar = cwasm_sha256_sidecar_path(&link_cwasm);
            symlink(&cwasm_path, &link_cwasm).unwrap();
            let sc_bytes = std::fs::read(&sidecar_path).unwrap();
            atomic_write_private(&link_sidecar, &sc_bytes).unwrap();
            let err = deserialize_verified_cwasm_file(&engine, &link_cwasm).unwrap_err();
            assert!(
                err.contains("not a regular file"),
                "expected symlink rejection, got: {err}"
            );
        }

        // 5. AotPrefetcher loads verified artifacts and skips tampered ones
        let prefetch_dir = dir.join("prefetch");
        std::fs::create_dir_all(&prefetch_dir).unwrap();
        let mut idx_lines = Vec::new();
        let mut hashes = Vec::new();
        for i in 0..4i64 {
            let w = build_const_return_wasm(5000 + i);
            let h = hex::encode(Sha256::digest(&w));
            let c = engine.precompile_module(&w).unwrap();
            let p = prefetch_dir.join(format!("{h}.cwasm"));
            atomic_write_cwasm_with_sidecar(&engine, &p, &c).unwrap();
            if i == 3 {
                // Corrupt entry 3 without updating its sidecar -> prefetcher must skip it!
                let mut corrupted = c;
                corrupted[0] ^= 0xff;
                atomic_write_private(&p, &corrupted).unwrap();
            }
            idx_lines.push(h.clone());
            hashes.push(h);
        }
        let idx_path = prefetch_dir.join("guest.idx");
        std::fs::write(&idx_path, idx_lines.join("\n")).unwrap();
        let mut prefetcher =
            AotPrefetcher::spawn(engine.clone(), prefetch_dir.clone(), &idx_path).unwrap();
        for h in prefetcher.handles.drain(..) {
            let _ = h.join();
        }
        prefetcher.stop_and_join();
        for (i, h) in hashes.iter().enumerate() {
            let got = prefetcher.take(h);
            if i < 3 {
                assert!(got.is_some(), "expected verified entry {i} to be prefetched");
            } else {
                assert!(got.is_none(), "tampered entry 3 must NOT be prefetched");
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
