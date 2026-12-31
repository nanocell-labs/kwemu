// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Hardware Guard Page + `SIGBUS`/`SIGSEGV` Trap Table runtime for zero-check
//! `HwMmu` guest loads and stores.
//!
//! When a trapping `ldrb`/`ldr`/`str`/`strb` instruction inside `NativeCodeArena`
//! faults on a `PROT_NONE` (unmapped / 4 KiB-only) or `PROT_READ` (RO / SMC)
//! page in `memory 1` (`guest_va`), the installed Unix signal handler:
//! 1. Performs a lock-free O(log N) binary search in `ACTIVE_SNAPSHOT` keyed by
//!    the exact faulting host PC (`fault_pc`).
//! 2. Reconstructs and flushes all dirty promoted guest GPRs/V128s, architectural
//!    `NZCV`, and `*ctx.cur_ptr` straight from the saved `ucontext_t` registers
//!    and CFA stack spill slots (`preserve_frame_pointers = true`).
//! 3. Redirects `ucontext` `PC` to a static AArch64 recovery stub (`trap_recover`)
//!    with `x0 = (cur_jl << 8) | op_k` and `x1 = &ActiveTrapFrame`, then returns
//!    normally from the signal handler so the kernel restores the signal mask via
//!    `sigreturn` and resumes cleanly in Rust `call_block_trapped`.
//!
//! On platforms without native trap-table support, `is_supported()` returns `false`
//! and compilation falls back cleanly to standard software `hw_perm` / `LoopPage`.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering, compiler_fence};
use std::sync::{Mutex, OnceLock};

use crate::abi::{CTX_CUR_PTR_OFF, NativeBlockFn, NativeCtx, SLOT_NZCV_OFF, SLOT_V0_OFF, TailEntryTrampoline};
use crate::arena::NativeCodeArena;
use crate::wire::WireError;

/// Returns `true` if the current host OS + architecture supports the Hardware
/// Guard Page + `SIGBUS`/`SIGSEGV` Trap Table backend.
#[inline]
pub const fn is_supported() -> bool {
    cfg!(any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "x86_64", target_os = "linux")
    ))
}

/// Physical location of a live value at a trapping instruction PC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapValLoc {
    /// Host integer register (`0..=30` on AArch64: `x0..x28`, `29=fp`, `30=lr`).
    IntReg(u8),
    /// Host FP/SIMD register (`0..=31` on AArch64: `v0..v31`).
    VecReg(u8),
    /// Spill slot offset relative to CFA (`FP + 16` on AArch64 with frame pointers).
    CfaOffset(i32),
    /// Compile-time 64-bit integer constant.
    Const64(u64),
}

/// How to reconstruct architectural `regs.nzcv` (bits 31..28) on hardware trap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapFlags {
    Clean,
    Exact(TrapValLoc),
    Logic { res: TrapValLoc, w32: bool },
    Sub { a: TrapValLoc, b: TrapValLoc, w32: bool },
    Add { a: TrapValLoc, b: TrapValLoc, w32: bool },
}

/// Relocatable per-site trap descriptor (offset relative to compiled block start).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrapSiteDesc {
    pub code_offset: u32,
    pub op_k: u8,
    pub cur_tag: i8,
    pub ctx_loc: TrapValLoc,
    pub x_ptr_loc: TrapValLoc,
    pub jl_loc: TrapValLoc,
    pub flags: TrapFlags,
    pub x_regs: Vec<(u8, TrapValLoc)>,
    pub v_regs: Vec<(u8, TrapValLoc)>,
}

/// Installed trap table entry keyed by absolute host PC (`fault_pc`).
#[derive(Debug, Clone)]
struct InstalledTrapSite {
    fault_pc: usize,
    op_k: u8,
    cur_tag: i8,
    ctx_loc: TrapValLoc,
    x_ptr_loc: TrapValLoc,
    jl_loc: TrapValLoc,
    flags: TrapFlags,
    x_regs: Box<[(u8, TrapValLoc)]>,
    v_regs: Box<[(u8, TrapValLoc)]>,
}

struct TrapTableSnapshot {
    entries: Box<[InstalledTrapSite]>,
}

struct TrapTableWriter {
    by_block: BTreeMap<usize, Vec<InstalledTrapSite>>,
    retired: Vec<*mut TrapTableSnapshot>,
}

// SAFETY: `retired` holds heap-allocated `Box<TrapTableSnapshot>` pointers owned
// exclusively by `TrapTableWriter` until reclaimed once `IN_SIGNAL_HANDLER == 0`.
unsafe impl Send for TrapTableWriter {}

static ACTIVE_SNAPSHOT: AtomicPtr<TrapTableSnapshot> = AtomicPtr::new(std::ptr::null_mut());
static IN_SIGNAL_HANDLER: AtomicUsize = AtomicUsize::new(0);
static WRITER: OnceLock<Mutex<TrapTableWriter>> = OnceLock::new();

fn writer() -> &'static Mutex<TrapTableWriter> {
    WRITER.get_or_init(|| {
        Mutex::new(TrapTableWriter {
            by_block: BTreeMap::new(),
            retired: Vec::new(),
        })
    })
}

fn publish_snapshot_locked(w: &mut TrapTableWriter) {
    let total: usize = w.by_block.values().map(Vec::len).sum();
    let mut entries = Vec::with_capacity(total);
    for sites in w.by_block.values() {
        entries.extend(sites.iter().cloned());
    }
    entries.sort_unstable_by_key(|e| e.fault_pc);
    let new_ptr = if entries.is_empty() {
        std::ptr::null_mut()
    } else {
        Box::into_raw(Box::new(TrapTableSnapshot {
            entries: entries.into_boxed_slice(),
        }))
    };
    let old_ptr = ACTIVE_SNAPSHOT.swap(new_ptr, Ordering::AcqRel);
    if !old_ptr.is_null() {
        w.retired.push(old_ptr);
    }
    if IN_SIGNAL_HANDLER.load(Ordering::Acquire) == 0 && !w.retired.is_empty() {
        for p in w.retired.drain(..) {
            // SAFETY: `p` was created by `Box::into_raw`, is no longer published in
            // `ACTIVE_SNAPSHOT`, and no thread is currently reading inside the signal handler.
            unsafe {
                drop(Box::from_raw(p));
            }
        }
    }
}

/// Register all `TrapSiteDesc` entries for a compiled block installed at `code_base`.
pub fn register_trap_sites(code_base: usize, sites: &[TrapSiteDesc]) {
    if sites.is_empty() || code_base == 0 {
        return;
    }
    ensure_trap_handler_installed();
    let installed: Vec<InstalledTrapSite> = sites
        .iter()
        .map(|s| InstalledTrapSite {
            fault_pc: code_base.wrapping_add(s.code_offset as usize),
            op_k: s.op_k,
            cur_tag: s.cur_tag,
            ctx_loc: s.ctx_loc,
            x_ptr_loc: s.x_ptr_loc,
            jl_loc: s.jl_loc,
            flags: s.flags,
            x_regs: s.x_regs.clone().into_boxed_slice(),
            v_regs: s.v_regs.clone().into_boxed_slice(),
        })
        .collect();
    let mut w = writer().lock().unwrap_or_else(|e| e.into_inner());
    w.by_block.insert(code_base, installed);
    publish_snapshot_locked(&mut w);
}

/// Unregister all trap sites for a freed block installed at `code_base`.
pub fn unregister_trap_sites(code_base: usize) {
    if code_base == 0 {
        return;
    }
    let Some(m) = WRITER.get() else {
        return;
    };
    let mut w = m.lock().unwrap_or_else(|e| e.into_inner());
    if w.by_block.remove(&code_base).is_some() {
        publish_snapshot_locked(&mut w);
    }
}

/// Total number of currently registered trap sites across all installed blocks.
pub fn registered_trap_site_count() -> usize {
    let snap = ACTIVE_SNAPSHOT.load(Ordering::Acquire);
    if snap.is_null() {
        0
    } else {
        unsafe { (&(*snap).entries).len() }
    }
}

/// Fast single-load check for whether any Hardware Guard Page trap sites are
/// currently registered in this process.
#[inline]
pub fn has_registered_trap_sites() -> bool {
    !ACTIVE_SNAPSHOT.load(Ordering::Relaxed).is_null()
}

/// Total number of hardware guard-page faults caught and recovered by the trap
/// handler across this process (for stats / diagnostics).
pub fn trap_hit_count() -> u64 {
    TRAP_HITS.load(Ordering::Relaxed)
}

static TRAP_HITS: AtomicU64 = AtomicU64::new(0);

/// Stack-allocated per-call recovery frame holding host callee-saved registers
/// (`x19..x28`, `x29=fp`, `x30=lr`, `sp`, `d8..d15`) saved before entering JIT code.
#[repr(C, align(16))]
pub struct ActiveTrapFrame {
    pub x19_x28: [u64; 10], // offset 0..80
    pub fp: u64,            // offset 80
    pub lr: u64,            // offset 88
    pub sp: u64,            // offset 96
    pub trapped: u64,       // offset 104 (set to 1 by signal handler on trap)
    pub d8_d15: [u64; 8],   // offset 112..176
}

impl Default for ActiveTrapFrame {
    #[inline]
    fn default() -> Self {
        Self {
            x19_x28: [0; 10],
            fp: 0,
            lr: 0,
            sp: 0,
            trapped: 0,
            d8_d15: [0; 8],
        }
    }
}

const _: () = {
    assert!(std::mem::offset_of!(ActiveTrapFrame, fp) == 80);
    assert!(std::mem::offset_of!(ActiveTrapFrame, lr) == 88);
    assert!(std::mem::offset_of!(ActiveTrapFrame, sp) == 96);
    assert!(std::mem::offset_of!(ActiveTrapFrame, trapped) == 104);
    assert!(std::mem::offset_of!(ActiveTrapFrame, d8_d15) == 112);
};

/// Signature of the static AArch64 entry wrapper that saves callee-saved host
/// registers into `frame` and tail-calls `tramp(func, ctx, jl, entry_m)`.
pub type TrapEnterStub = unsafe extern "C" fn(
    TailEntryTrampoline,
    NativeBlockFn,
    *mut NativeCtx,
    i64,
    u32,
    *mut ActiveTrapFrame,
) -> i64;

#[cfg(any(
    all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
    all(target_arch = "x86_64", target_os = "linux")
))]
mod unix_trap {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static TRAP_RECOVER_PC: AtomicUsize = AtomicUsize::new(0);
    static TRAP_ENTER_STUB: OnceLock<TrapEnterStub> = OnceLock::new();
    static TRAP_ENTER_FAST: AtomicUsize = AtomicUsize::new(0);
    static TRAP_FRAME_KEY: OnceLock<libc::pthread_key_t> = OnceLock::new();
    static HANDLER_INIT: OnceLock<()> = OnceLock::new();
    static DEBUG_TRAPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    thread_local! {
        static THREAD_TRAP_SLOT: Cell<*const AtomicPtr<ActiveTrapFrame>> =
            const { Cell::new(std::ptr::null()) };
    }

    unsafe extern "C" fn drop_thread_trap_slot(ptr: *mut libc::c_void) {
        if !ptr.is_null() {
            // SAFETY: Allocated via `Box::into_raw` in `get_or_init_thread_slot`.
            unsafe {
                drop(Box::from_raw(ptr as *mut AtomicPtr<ActiveTrapFrame>));
            }
        }
    }

    #[cold]
    unsafe fn write_debug_hex(label: &[u8], val: u64) {
        let mut buf = [0u8; 64];
        let mut n = label.len().min(40);
        buf[..n].copy_from_slice(&label[..n]);
        buf[n] = b'=';
        n += 1;
        buf[n] = b'0';
        n += 1;
        buf[n] = b'x';
        n += 1;
        const HEX: &[u8; 16] = b"0123456789abcdef";
        for shift in (0..16).rev() {
            buf[n] = HEX[((val >> (shift * 4)) & 0xf) as usize];
            n += 1;
        }
        buf[n] = b'\n';
        n += 1;
        unsafe {
            let _ = libc::write(2, buf.as_ptr() as *const libc::c_void, n);
        }
    }

    // Saved previous signal actions for chaining non-KWIR faults cleanly.
    static mut PREV_SIGSEGV: libc::sigaction = unsafe { std::mem::zeroed() };
    static mut PREV_SIGBUS: libc::sigaction = unsafe { std::mem::zeroed() };

    fn frame_key() -> libc::pthread_key_t {
        *TRAP_FRAME_KEY.get_or_init(|| {
            let mut key: libc::pthread_key_t = 0;
            // SAFETY: Valid out-pointer and thread-exit destructor for the Box slot.
            let rc = unsafe { libc::pthread_key_create(&mut key, Some(drop_thread_trap_slot)) };
            assert_eq!(rc, 0, "pthread_key_create for kwemu-clif trap frame failed");
            key
        })
    }

    #[cold]
    fn init_thread_slot() -> *const AtomicPtr<ActiveTrapFrame> {
        install_handler();
        let key = frame_key();
        let raw = Box::into_raw(Box::new(AtomicPtr::new(std::ptr::null_mut())));
        // SAFETY: `key` is valid; `drop_thread_trap_slot` frees `raw` on thread exit.
        let rc = unsafe { libc::pthread_setspecific(key, raw.cast()) };
        assert_eq!(rc, 0, "pthread_setspecific for kwemu-clif trap slot failed");
        THREAD_TRAP_SLOT.with(|c| c.set(raw));
        raw
    }

    #[inline(always)]
    fn get_thread_slot() -> &'static AtomicPtr<ActiveTrapFrame> {
        let p = THREAD_TRAP_SLOT.with(Cell::get);
        let ptr = if !p.is_null() { p } else { init_thread_slot() };
        // SAFETY: Lives until this thread exits (owned by `pthread_key_create` destructor).
        unsafe { &*ptr }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn enc_stp_x(t1: u32, t2: u32, rn: u32, off_bytes: u32) -> u32 {
        debug_assert!(off_bytes % 8 == 0 && (off_bytes / 8) < 64);
        0xA900_0000 | (((off_bytes / 8) & 0x7F) << 15) | ((t2 & 31) << 10) | ((rn & 31) << 5) | (t1 & 31)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn enc_ldp_x(t1: u32, t2: u32, rn: u32, off_bytes: u32) -> u32 {
        debug_assert!(off_bytes % 8 == 0 && (off_bytes / 8) < 64);
        0xA940_0000 | (((off_bytes / 8) & 0x7F) << 15) | ((t2 & 31) << 10) | ((rn & 31) << 5) | (t1 & 31)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn enc_stp_d(t1: u32, t2: u32, rn: u32, off_bytes: u32) -> u32 {
        debug_assert!(off_bytes % 8 == 0 && (off_bytes / 8) < 64);
        0x6D00_0000 | (((off_bytes / 8) & 0x7F) << 15) | ((t2 & 31) << 10) | ((rn & 31) << 5) | (t1 & 31)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn enc_ldp_d(t1: u32, t2: u32, rn: u32, off_bytes: u32) -> u32 {
        debug_assert!(off_bytes % 8 == 0 && (off_bytes / 8) < 64);
        0x6D40_0000 | (((off_bytes / 8) & 0x7F) << 15) | ((t2 & 31) << 10) | ((rn & 31) << 5) | (t1 & 31)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn enc_mov_x(rd: u32, rm: u32) -> u32 {
        0xAA00_03E0 | ((rm & 31) << 16) | (rd & 31)
    }

    /// Emit static process-wide AArch64 `enter_with_trap_frame` + `trap_recover`
    /// machine code once into a leaked `NativeCodeArena` page.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn get_or_init_stubs() -> TrapEnterStub {
        *TRAP_ENTER_STUB.get_or_init(|| {
            let enter_insns: [u32; 18] = [
                enc_stp_x(19, 20, 5, 0),
                enc_stp_x(21, 22, 5, 16),
                enc_stp_x(23, 24, 5, 32),
                enc_stp_x(25, 26, 5, 48),
                enc_stp_x(27, 28, 5, 64),
                enc_stp_x(29, 30, 5, 80),
                0x9100_03E9,                                      // mov x9, sp
                0xF900_0000 | ((96 / 8) << 10) | (5 << 5) | 9,    // str x9, [x5, #96]
                enc_stp_d(8, 9, 5, 112),
                enc_stp_d(10, 11, 5, 128),
                enc_stp_d(12, 13, 5, 144),
                enc_stp_d(14, 15, 5, 160),
                enc_mov_x(9, 0),                                  // mov x9, x0 (tramp)
                enc_mov_x(0, 1),                                  // mov x0, x1 (func)
                enc_mov_x(1, 2),                                  // mov x1, x2 (ctx)
                enc_mov_x(2, 3),                                  // mov x2, x3 (jl)
                enc_mov_x(3, 4),                                  // mov x3, x4 (entry_m)
                0xD61F_0120,                                      // br x9
            ];
            let recover_insns: [u32; 13] = [
                enc_ldp_x(19, 20, 1, 0),
                enc_ldp_x(21, 22, 1, 16),
                enc_ldp_x(23, 24, 1, 32),
                enc_ldp_x(25, 26, 1, 48),
                enc_ldp_x(27, 28, 1, 64),
                enc_ldp_x(29, 30, 1, 80),
                0xF940_0000 | ((96 / 8) << 10) | (1 << 5) | 9,    // ldr x9, [x1, #96]
                0x9100_013F,                                      // mov sp, x9
                enc_ldp_d(8, 9, 1, 112),
                enc_ldp_d(10, 11, 1, 128),
                enc_ldp_d(12, 13, 1, 144),
                enc_ldp_d(14, 15, 1, 160),
                0xD65F_03C0,                                      // ret
            ];
            let mut enter_bytes = Vec::with_capacity(enter_insns.len() * 4);
            for w in enter_insns {
                enter_bytes.extend_from_slice(&w.to_le_bytes());
            }
            let mut recover_bytes = Vec::with_capacity(recover_insns.len() * 4);
            for w in recover_insns {
                recover_bytes.extend_from_slice(&w.to_le_bytes());
            }
            // Process-lifetime executable arena for the 2 tiny static stubs (124 bytes).
            let mut arena = NativeCodeArena::new();
            let enter_ptr = arena
                .emit_raw_aligned(&enter_bytes, 4)
                .expect("emit enter_with_trap_frame stub");
            let recover_ptr = arena
                .emit_raw_aligned(&recover_bytes, 4)
                .expect("emit trap_recover stub");
            std::mem::forget(arena);
            TRAP_RECOVER_PC.store(recover_ptr as usize, Ordering::Release);
            TRAP_ENTER_FAST.store(enter_ptr as usize, Ordering::Release);
            unsafe { std::mem::transmute::<*const u8, TrapEnterStub>(enter_ptr) }
        })
    }

    /// Emit static process-wide SysV x86_64 `enter_with_trap_frame` + `trap_recover`
    /// machine code once into a leaked `NativeCodeArena` page (89 bytes total).
    #[cfg(target_arch = "x86_64")]
    pub(super) fn get_or_init_stubs() -> TrapEnterStub {
        *TRAP_ENTER_STUB.get_or_init(|| {
            // SysV AMD64 entry args: rdi=tramp, rsi=func, rdx=ctx, rcx=jl, r8d=entry_m, r9=frame.
            // Saves callee-saved GPRs (rbx, rbp, r12..r15), return address ([rsp] -> [r9+88]),
            // and rsp ([r9+96]), shifts args, and tail-jumps to `tramp` preserving rsp % 16 == 8.
            const ENTER_BYTES: [u8; 52] = [
                0x49, 0x89, 0x19,             // mov [r9 + 0x00], rbx
                0x49, 0x89, 0x69, 0x08,       // mov [r9 + 0x08], rbp
                0x4D, 0x89, 0x61, 0x10,       // mov [r9 + 0x10], r12
                0x4D, 0x89, 0x69, 0x18,       // mov [r9 + 0x18], r13
                0x4D, 0x89, 0x71, 0x20,       // mov [r9 + 0x20], r14
                0x4D, 0x89, 0x79, 0x28,       // mov [r9 + 0x28], r15
                0x48, 0x8B, 0x04, 0x24,       // mov rax, [rsp]
                0x49, 0x89, 0x41, 0x58,       // mov [r9 + 0x58], rax (lr/rip)
                0x49, 0x89, 0x61, 0x60,       // mov [r9 + 0x60], rsp (sp)
                0x48, 0x89, 0xF8,             // mov rax, rdi (tramp)
                0x48, 0x89, 0xF7,             // mov rdi, rsi (func)
                0x48, 0x89, 0xD6,             // mov rsi, rdx (ctx)
                0x48, 0x89, 0xCA,             // mov rdx, rcx (jl)
                0x44, 0x89, 0xC1,             // mov ecx, r8d (entry_m)
                0xFF, 0xE0,                   // jmp rax
            ];
            // Signal handler resumes here with rax = ret_word, rdx = frame_ptr.
            const RECOVER_BYTES: [u8; 37] = [
                0x48, 0x8B, 0x1A,             // mov rbx, [rdx + 0x00]
                0x48, 0x8B, 0x6A, 0x08,       // mov rbp, [rdx + 0x08]
                0x4C, 0x8B, 0x62, 0x10,       // mov r12, [rdx + 0x10]
                0x4C, 0x8B, 0x6A, 0x18,       // mov r13, [rdx + 0x18]
                0x4C, 0x8B, 0x72, 0x20,       // mov r14, [rdx + 0x20]
                0x4C, 0x8B, 0x7A, 0x28,       // mov r15, [rdx + 0x28]
                0x48, 0x8B, 0x62, 0x60,       // mov rsp, [rdx + 0x60]
                0x48, 0x8B, 0x4A, 0x58,       // mov rcx, [rdx + 0x58]
                0x48, 0x83, 0xC4, 0x08,       // add rsp, 8
                0xFF, 0xE1,                   // jmp rcx
            ];
            let mut arena = NativeCodeArena::new();
            let enter_ptr = arena
                .emit_raw_aligned(&ENTER_BYTES, 16)
                .expect("emit x86_64 enter_with_trap_frame stub");
            let recover_ptr = arena
                .emit_raw_aligned(&RECOVER_BYTES, 16)
                .expect("emit x86_64 trap_recover stub");
            std::mem::forget(arena);
            TRAP_RECOVER_PC.store(recover_ptr as usize, Ordering::Release);
            TRAP_ENTER_FAST.store(enter_ptr as usize, Ordering::Release);
            unsafe { std::mem::transmute::<*const u8, TrapEnterStub>(enter_ptr) }
        })
    }

    #[inline(always)]
    fn get_enter_stub_fast() -> TrapEnterStub {
        let p = TRAP_ENTER_FAST.load(Ordering::Relaxed);
        if p != 0 {
            unsafe { std::mem::transmute::<usize, TrapEnterStub>(p) }
        } else {
            get_or_init_stubs()
        }
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct DarwinArmExceptionState64 {
        far: u64,
        esr: u32,
        exception: u32,
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct DarwinArmThreadState64 {
        x: [u64; 29],
        fp: u64,
        lr: u64,
        sp: u64,
        pc: u64,
        cpsr: u32,
        pad: u32,
    }

    #[cfg(target_os = "macos")]
    #[repr(C, align(16))]
    struct DarwinArmNeonState64 {
        v: [u128; 32],
        fpsr: u32,
        fpcr: u32,
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct DarwinMcontext64 {
        es: DarwinArmExceptionState64,
        ss: DarwinArmThreadState64,
        ns: DarwinArmNeonState64,
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct DarwinUcontext {
        uc_onstack: libc::c_int,
        uc_sigmask: libc::sigset_t,
        uc_stack: libc::stack_t,
        uc_link: *mut DarwinUcontext,
        uc_mcsize: libc::size_t,
        uc_mcontext: *mut DarwinMcontext64,
    }

    #[cfg(target_os = "macos")]
    #[inline]
    unsafe fn get_pc_fp(ctx: *mut libc::c_void) -> (usize, usize) {
        let uc = unsafe { &*(ctx as *const DarwinUcontext) };
        let mc = unsafe { &*uc.uc_mcontext };
        (mc.ss.pc as usize, mc.ss.fp as usize)
    }

    #[cfg(target_os = "macos")]
    #[inline]
    unsafe fn read_int_reg(ctx: *mut libc::c_void, reg: u8) -> u64 {
        let uc = unsafe { &*(ctx as *const DarwinUcontext) };
        let mc = unsafe { &*uc.uc_mcontext };
        match reg {
            0..=28 => mc.ss.x[reg as usize],
            29 => mc.ss.fp,
            30 => mc.ss.lr,
            _ => 0,
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    unsafe fn read_vec_reg(ctx: *mut libc::c_void, reg: u8) -> u128 {
        let uc = unsafe { &*(ctx as *const DarwinUcontext) };
        let mc = unsafe { &*uc.uc_mcontext };
        if reg < 32 {
            mc.ns.v[reg as usize]
        } else {
            0
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    unsafe fn set_resume(ctx: *mut libc::c_void, pc: usize, x0: u64, x1: u64) {
        let uc = unsafe { &mut *(ctx as *mut DarwinUcontext) };
        let mc = unsafe { &mut *uc.uc_mcontext };
        mc.ss.x[0] = x0;
        mc.ss.x[1] = x1;
        mc.ss.pc = pc as u64;
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[inline]
    unsafe fn get_pc_fp(ctx: *mut libc::c_void) -> (usize, usize) {
        let uc = unsafe { &*(ctx as *const libc::ucontext_t) };
        (uc.uc_mcontext.pc as usize, uc.uc_mcontext.regs[29] as usize)
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[inline]
    unsafe fn read_int_reg(ctx: *mut libc::c_void, reg: u8) -> u64 {
        let uc = unsafe { &*(ctx as *const libc::ucontext_t) };
        if reg < 31 {
            uc.uc_mcontext.regs[reg as usize]
        } else {
            0
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[repr(C, align(16))]
    struct LinuxArm64Mcontext {
        fault_address: u64,
        regs: [u64; 31],
        sp: u64,
        pc: u64,
        pstate: u64,
        _pad: u64,
        reserved: [u8; 4096],
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    const _: () = {
        assert!(
            std::mem::size_of::<LinuxArm64Mcontext>() == std::mem::size_of::<libc::mcontext_t>()
        );
    };

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[inline]
    unsafe fn read_vec_reg(ctx: *mut libc::c_void, reg: u8) -> u128 {
        // Linux AArch64 FPSIMD context lives in `mcontext_t.__reserved` (private in
        // `libc::mcontext_t`) with magic `0x46508001` (`FPSIMD_MAGIC`).
        let uc = unsafe { &*(ctx as *const libc::ucontext_t) };
        let mc = unsafe { &*((&raw const uc.uc_mcontext) as *const LinuxArm64Mcontext) };
        let base = mc.reserved.as_ptr();
        let end = unsafe { base.add(mc.reserved.len()) };
        let mut p = base;
        while unsafe { p.add(8) } <= end {
            let magic = unsafe { std::ptr::read_unaligned(p as *const u32) };
            let size = unsafe { std::ptr::read_unaligned(p.add(4) as *const u32) } as usize;
            if magic == 0 && size == 0 {
                break;
            }
            if magic == 0x4650_8001 && size >= 16 + 32 * 16 && reg < 32 {
                // struct fpsimd_context { head(8), fpsr(4), fpcr(4), vregs[32] }
                return unsafe {
                    std::ptr::read_unaligned(p.add(16 + (reg as usize) * 16) as *const u128)
                };
            }
            if size < 8 || unsafe { p.add(size) } > end {
                break;
            }
            p = unsafe { p.add(size) };
        }
        0
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[inline]
    unsafe fn set_resume(ctx: *mut libc::c_void, pc: usize, x0: u64, x1: u64) {
        let uc = unsafe { &mut *(ctx as *mut libc::ucontext_t) };
        uc.uc_mcontext.regs[0] = x0;
        uc.uc_mcontext.regs[1] = x1;
        uc.uc_mcontext.pc = pc as u64;
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[inline]
    unsafe fn get_pc_fp(ctx: *mut libc::c_void) -> (usize, usize) {
        let uc = unsafe { &*(ctx as *const libc::ucontext_t) };
        (
            uc.uc_mcontext.gregs[libc::REG_RIP as usize] as usize,
            uc.uc_mcontext.gregs[libc::REG_RBP as usize] as usize,
        )
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[inline]
    unsafe fn read_int_reg(ctx: *mut libc::c_void, reg: u8) -> u64 {
        let uc = unsafe { &*(ctx as *const libc::ucontext_t) };
        // Cranelift x64 `hw_enc()` uses Intel hardware encoding:
        // 0=rax, 1=rcx, 2=rdx, 3=rbx, 4=rsp, 5=rbp, 6=rsi, 7=rdi, 8..15=r8..r15.
        let idx = match reg {
            0 => libc::REG_RAX,
            1 => libc::REG_RCX,
            2 => libc::REG_RDX,
            3 => libc::REG_RBX,
            4 => libc::REG_RSP,
            5 => libc::REG_RBP,
            6 => libc::REG_RSI,
            7 => libc::REG_RDI,
            8 => libc::REG_R8,
            9 => libc::REG_R9,
            10 => libc::REG_R10,
            11 => libc::REG_R11,
            12 => libc::REG_R12,
            13 => libc::REG_R13,
            14 => libc::REG_R14,
            15 => libc::REG_R15,
            _ => return 0,
        };
        uc.uc_mcontext.gregs[idx as usize] as u64
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[inline]
    unsafe fn read_vec_reg(ctx: *mut libc::c_void, reg: u8) -> u128 {
        let uc = unsafe { &*(ctx as *const libc::ucontext_t) };
        let fp = uc.uc_mcontext.fpregs;
        if !fp.is_null() && reg < 16 {
            let elem = unsafe { (*fp)._xmm[reg as usize].element };
            u128::from(elem[0])
                | (u128::from(elem[1]) << 32)
                | (u128::from(elem[2]) << 64)
                | (u128::from(elem[3]) << 96)
        } else {
            0
        }
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[inline]
    unsafe fn set_resume(ctx: *mut libc::c_void, pc: usize, ret: u64, frame_ptr: u64) {
        let uc = unsafe { &mut *(ctx as *mut libc::ucontext_t) };
        uc.uc_mcontext.gregs[libc::REG_RAX as usize] = ret as libc::greg_t;
        uc.uc_mcontext.gregs[libc::REG_RDX as usize] = frame_ptr as libc::greg_t;
        uc.uc_mcontext.gregs[libc::REG_RIP as usize] = pc as libc::greg_t;
    }

    #[inline]
    unsafe fn eval_u64(ctx: *mut libc::c_void, cfa: usize, loc: TrapValLoc) -> u64 {
        match loc {
            TrapValLoc::IntReg(r) => unsafe { read_int_reg(ctx, r) },
            TrapValLoc::VecReg(r) => unsafe { read_vec_reg(ctx, r) as u64 },
            TrapValLoc::CfaOffset(off) => {
                let addr = (cfa as isize).wrapping_add(off as isize) as *const u64;
                unsafe { std::ptr::read_unaligned(addr) }
            }
            TrapValLoc::Const64(c) => c,
        }
    }

    #[inline]
    unsafe fn eval_u128(ctx: *mut libc::c_void, cfa: usize, loc: TrapValLoc) -> u128 {
        match loc {
            TrapValLoc::VecReg(r) => unsafe { read_vec_reg(ctx, r) },
            TrapValLoc::CfaOffset(off) => {
                let addr = (cfa as isize).wrapping_add(off as isize) as *const u128;
                unsafe { std::ptr::read_unaligned(addr) }
            }
            TrapValLoc::IntReg(r) => unsafe { read_int_reg(ctx, r) as u128 },
            TrapValLoc::Const64(c) => c as u128,
        }
    }

    #[inline]
    fn compute_nzcv(flags: TrapFlags, ctx: *mut libc::c_void, cfa: usize) -> Option<u32> {
        match flags {
            TrapFlags::Clean => None,
            TrapFlags::Exact(loc) => Some(unsafe { eval_u64(ctx, cfa, loc) as u32 }),
            TrapFlags::Logic { res, w32 } => {
                let r = unsafe { eval_u64(ctx, cfa, res) };
                let (n, z) = if w32 {
                    let r32 = r as u32;
                    (((r32 as i32) < 0) as u32, (r32 == 0) as u32)
                } else {
                    (((r as i64) < 0) as u32, (r == 0) as u32)
                };
                Some((n << 31) | (z << 30))
            }
            TrapFlags::Sub { a, b, w32 } => {
                let av = unsafe { eval_u64(ctx, cfa, a) };
                let bv = unsafe { eval_u64(ctx, cfa, b) };
                if w32 {
                    let a32 = av as u32;
                    let b32 = bv as u32;
                    let r32 = a32.wrapping_sub(b32);
                    let n = ((r32 as i32) < 0) as u32;
                    let z = (r32 == 0) as u32;
                    let c = (a32 >= b32) as u32;
                    let v = ((((a32 ^ b32) & (a32 ^ r32)) as i32) < 0) as u32;
                    Some((n << 31) | (z << 30) | (c << 29) | (v << 28))
                } else {
                    let r = av.wrapping_sub(bv);
                    let n = ((r as i64) < 0) as u32;
                    let z = (r == 0) as u32;
                    let c = (av >= bv) as u32;
                    let v = ((((av ^ bv) & (av ^ r)) as i64) < 0) as u32;
                    Some((n << 31) | (z << 30) | (c << 29) | (v << 28))
                }
            }
            TrapFlags::Add { a, b, w32 } => {
                let av = unsafe { eval_u64(ctx, cfa, a) };
                let bv = unsafe { eval_u64(ctx, cfa, b) };
                if w32 {
                    let a32 = av as u32;
                    let b32 = bv as u32;
                    let r32 = a32.wrapping_add(b32);
                    let n = ((r32 as i32) < 0) as u32;
                    let z = (r32 == 0) as u32;
                    let c = (r32 < a32) as u32;
                    let v = ((((a32 ^ r32) & (b32 ^ r32)) as i32) < 0) as u32;
                    Some((n << 31) | (z << 30) | (c << 29) | (v << 28))
                } else {
                    let r = av.wrapping_add(bv);
                    let n = ((r as i64) < 0) as u32;
                    let z = (r == 0) as u32;
                    let c = (r < av) as u32;
                    let v = ((((av ^ r) & (bv ^ r)) as i64) < 0) as u32;
                    Some((n << 31) | (z << 30) | (c << 29) | (v << 28))
                }
            }
        }
    }

    unsafe extern "C" fn trap_sig_handler(
        signum: libc::c_int,
        siginfo: *mut libc::siginfo_t,
        ucontext: *mut libc::c_void,
    ) {
        if !ucontext.is_null() {
            IN_SIGNAL_HANDLER.fetch_add(1, Ordering::Acquire);
            let handled = 'probe: {
                let dbg = DEBUG_TRAPS.load(Ordering::Relaxed);
                let snap = ACTIVE_SNAPSHOT.load(Ordering::Acquire);
                if snap.is_null() {
                    if dbg {
                        unsafe { write_debug_hex(b"trap_miss_snap_null sig", signum as u64) };
                    }
                    break 'probe false;
                }
                let (pc, fp) = unsafe { get_pc_fp(ucontext) };
                let entries = unsafe { &(*snap).entries };
                let Ok(idx) = entries.binary_search_by_key(&pc, |e| e.fault_pc) else {
                    if dbg {
                        unsafe {
                            write_debug_hex(b"trap_miss_pc", pc as u64);
                            write_debug_hex(b"trap_entries_len", entries.len() as u64);
                            if let Err(ins) = entries.binary_search_by_key(&pc, |e| e.fault_pc) {
                                if ins > 0 {
                                    write_debug_hex(b"trap_prev_pc", entries[ins - 1].fault_pc as u64);
                                }
                                if ins < entries.len() {
                                    write_debug_hex(b"trap_next_pc", entries[ins].fault_pc as u64);
                                }
                            }
                        }
                    }
                    break 'probe false;
                };
                let slot_ptr =
                    unsafe { libc::pthread_getspecific(frame_key()) } as *const AtomicPtr<ActiveTrapFrame>;
                let frame_ptr = if slot_ptr.is_null() {
                    std::ptr::null_mut()
                } else {
                    unsafe { (*slot_ptr).load(Ordering::Relaxed) }
                };
                if frame_ptr.is_null() {
                    if dbg {
                        unsafe { write_debug_hex(b"trap_miss_frame_null pc", pc as u64) };
                    }
                    break 'probe false;
                }
                let recover_pc = TRAP_RECOVER_PC.load(Ordering::Acquire);
                if recover_pc == 0 {
                    if dbg {
                        unsafe { write_debug_hex(b"trap_miss_recover_zero pc", pc as u64) };
                    }
                    break 'probe false;
                }
                let site = &entries[idx];
                // On AArch64 with `preserve_frame_pointers = true`, the prologue pushes
                // `[fp, lr]` at `sp` and sets `fp = sp`, so caller's SP (CFA) is `fp + 16`.
                let cfa = fp.wrapping_add(16);
                let ctx_ptr = unsafe { eval_u64(ucontext, cfa, site.ctx_loc) } as *const u8;
                let x_ptr = unsafe { eval_u64(ucontext, cfa, site.x_ptr_loc) } as *mut u8;
                let cur_jl = unsafe { eval_u64(ucontext, cfa, site.jl_loc) } as i64;

                // Flush all dirty promoted GPRs and V128 registers back into `regs`.
                for &(slot, loc) in site.x_regs.iter() {
                    let val = unsafe { eval_u64(ucontext, cfa, loc) };
                    let dst = unsafe { x_ptr.add((slot as usize) * 8) as *mut u64 };
                    unsafe { std::ptr::write_unaligned(dst, val) };
                }
                for &(slot, loc) in site.v_regs.iter() {
                    let val = unsafe { eval_u128(ucontext, cfa, loc) };
                    let dst = unsafe {
                        x_ptr.add((SLOT_V0_OFF as usize) + (slot as usize) * 16) as *mut u128
                    };
                    unsafe { std::ptr::write_unaligned(dst, val) };
                }
                if let Some(nzcv) = compute_nzcv(site.flags, ucontext, cfa) {
                    let dst = unsafe { x_ptr.add(SLOT_NZCV_OFF as usize) as *mut u32 };
                    unsafe { std::ptr::write_unaligned(dst, nzcv) };
                }
                if !ctx_ptr.is_null() {
                    let cur_ptr = unsafe {
                        std::ptr::read_unaligned(ctx_ptr.add(CTX_CUR_PTR_OFF as usize) as *const *mut i64)
                    };
                    if !cur_ptr.is_null() {
                        unsafe { std::ptr::write_unaligned(cur_ptr, site.cur_tag as i64) };
                    }
                }
                TRAP_HITS.fetch_add(1, Ordering::Relaxed);
                unsafe { (*frame_ptr).trapped = 1 };
                let ret = ((cur_jl as u64) << 8) | (site.op_k as u64);
                unsafe { set_resume(ucontext, recover_pc, ret, frame_ptr as u64) };
                true
            };
            IN_SIGNAL_HANDLER.fetch_sub(1, Ordering::Release);
            if handled {
                return;
            }
        }

        // Not a KWIR guard-page fault: chain cleanly to the previous signal handler.
        let prev = if signum == libc::SIGBUS {
            &raw const PREV_SIGBUS
        } else {
            &raw const PREV_SIGSEGV
        };
        unsafe {
            let act = *prev;
            let handler = act.sa_sigaction;
            if (act.sa_flags & libc::SA_SIGINFO) != 0 && handler != 0 {
                let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
                    std::mem::transmute(handler);
                f(signum, siginfo, ucontext);
            } else if handler == libc::SIG_DFL || handler == libc::SIG_IGN {
                libc::sigaction(signum, &act, std::ptr::null_mut());
                libc::raise(signum);
            } else {
                let f: extern "C" fn(libc::c_int) = std::mem::transmute(handler);
                f(signum);
            }
        }
    }

    pub(super) fn install_handler() {
        HANDLER_INIT.get_or_init(|| {
            if std::env::var("NANOCELL_OS_TRAP_DEBUG").ok().as_deref() == Some("1") {
                DEBUG_TRAPS.store(true, Ordering::Relaxed);
            }
            let _ = frame_key();
            let _ = get_or_init_stubs();
            unsafe {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                sa.sa_sigaction = (trap_sig_handler as *const ()) as usize;
                libc::sigemptyset(&mut sa.sa_mask);
                let rc1 = libc::sigaction(libc::SIGSEGV, &sa, &raw mut PREV_SIGSEGV);
                assert_eq!(rc1, 0, "sigaction(SIGSEGV) failed");
                let rc2 = libc::sigaction(libc::SIGBUS, &sa, &raw mut PREV_SIGBUS);
                assert_eq!(rc2, 0, "sigaction(SIGBUS) failed");
            }
        });
    }

    /// Execute `tramp(func, ctx, jl, entry_m)` inside an active `ActiveTrapFrame`
    /// so any registered hardware guard-page fault cleanly recovers and returns
    /// `(ret, trapped)`.
    ///
    /// Hot path performs ZERO `pthread_*` FFI calls and ZERO 176-byte stack zeroing:
    /// only `frame.trapped = 0` + two relaxed stores to the thread's `AtomicPtr` slot.
    #[inline]
    pub(super) unsafe fn call_trapped(
        tramp: TailEntryTrampoline,
        func: NativeBlockFn,
        ctx: *mut NativeCtx,
        jl: i64,
        entry_m: u32,
    ) -> (i64, bool) {
        let slot = get_thread_slot();
        let enter_stub = get_enter_stub_fast();
        let mut frame = MaybeUninit::<ActiveTrapFrame>::uninit();
        let frame_ptr = frame.as_mut_ptr();
        unsafe { (&raw mut (*frame_ptr).trapped).write(0) };
        let prev = slot.load(Ordering::Relaxed);
        struct Guard<'a> {
            slot: &'a AtomicPtr<ActiveTrapFrame>,
            prev: *mut ActiveTrapFrame,
        }
        impl Drop for Guard<'_> {
            #[inline(always)]
            fn drop(&mut self) {
                compiler_fence(Ordering::Acquire);
                self.slot.store(self.prev, Ordering::Relaxed);
            }
        }
        slot.store(frame_ptr, Ordering::Relaxed);
        compiler_fence(Ordering::Release);
        let _guard = Guard { slot, prev };
        let ret = unsafe { enter_stub(tramp, func, ctx, jl, entry_m, frame_ptr) };
        let trapped = unsafe { (&raw const (*frame_ptr).trapped).read() != 0 };
        (ret, trapped)
    }
}

/// Ensure the process-wide `SIGBUS`/`SIGSEGV` guard-page trap handler and
/// recovery stubs are installed (idempotent, thread-safe, zero cost after first call).
pub fn ensure_trap_handler_installed() {
    #[cfg(any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "x86_64", target_os = "linux")
    ))]
    unix_trap::install_handler();
}

/// Invoke `tramp(func, ctx, jl, entry_m)` guarded by an `ActiveTrapFrame`.
/// Returns `(ret_word, did_hardware_trap)`.
///
/// # Safety
/// Same safety contract as calling `tramp(func, ctx, jl, entry_m)`.
#[inline]
pub unsafe fn call_with_trap_frame(
    tramp: TailEntryTrampoline,
    func: NativeBlockFn,
    ctx: *mut NativeCtx,
    jl: i64,
    entry_m: u32,
) -> (i64, bool) {
    #[cfg(any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "x86_64", target_os = "linux")
    ))]
    {
        unsafe { unix_trap::call_trapped(tramp, func, ctx, jl, entry_m) }
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", any(target_os = "macos", target_os = "linux")),
        all(target_arch = "x86_64", target_os = "linux")
    )))]
    {
        (unsafe { tramp(func, ctx, jl, entry_m) }, false)
    }
}

// ============================================================================
// Binary serialization helpers for `TrapSiteDesc` in `RelocatableKwirArtifact`
// ============================================================================

fn encode_loc(loc: TrapValLoc, out: &mut Vec<u8>) {
    match loc {
        TrapValLoc::IntReg(r) => {
            out.push(0);
            out.push(r);
        }
        TrapValLoc::VecReg(r) => {
            out.push(1);
            out.push(r);
        }
        TrapValLoc::CfaOffset(off) => {
            out.push(2);
            out.extend_from_slice(&off.to_le_bytes());
        }
        TrapValLoc::Const64(c) => {
            out.push(3);
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
}

fn decode_loc(bytes: &[u8], off: &mut usize) -> Result<TrapValLoc, WireError> {
    if *off >= bytes.len() {
        return Err(WireError::Truncated);
    }
    let tag = bytes[*off];
    *off += 1;
    match tag {
        0 => {
            if *off >= bytes.len() {
                return Err(WireError::Truncated);
            }
            let r = bytes[*off];
            *off += 1;
            Ok(TrapValLoc::IntReg(r))
        }
        1 => {
            if *off >= bytes.len() {
                return Err(WireError::Truncated);
            }
            let r = bytes[*off];
            *off += 1;
            Ok(TrapValLoc::VecReg(r))
        }
        2 => {
            if *off + 4 > bytes.len() {
                return Err(WireError::Truncated);
            }
            let v = i32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
            *off += 4;
            Ok(TrapValLoc::CfaOffset(v))
        }
        3 => {
            if *off + 8 > bytes.len() {
                return Err(WireError::Truncated);
            }
            let v = u64::from_le_bytes(bytes[*off..*off + 8].try_into().unwrap());
            *off += 8;
            Ok(TrapValLoc::Const64(v))
        }
        _ => Err(WireError::InvalidRegionHeader("unknown TrapValLoc tag")),
    }
}

pub(crate) fn encode_trap_sites(sites: &[TrapSiteDesc], out: &mut Vec<u8>) {
    out.extend_from_slice(&(sites.len() as u32).to_le_bytes());
    for s in sites {
        out.extend_from_slice(&s.code_offset.to_le_bytes());
        out.push(s.op_k);
        out.push(s.cur_tag as u8);
        encode_loc(s.ctx_loc, out);
        encode_loc(s.x_ptr_loc, out);
        encode_loc(s.jl_loc, out);
        match s.flags {
            TrapFlags::Clean => out.push(0),
            TrapFlags::Exact(loc) => {
                out.push(1);
                encode_loc(loc, out);
            }
            TrapFlags::Logic { res, w32 } => {
                out.push(if w32 { 3 } else { 2 });
                encode_loc(res, out);
            }
            TrapFlags::Sub { a, b, w32 } => {
                out.push(if w32 { 5 } else { 4 });
                encode_loc(a, out);
                encode_loc(b, out);
            }
            TrapFlags::Add { a, b, w32 } => {
                out.push(if w32 { 7 } else { 6 });
                encode_loc(a, out);
                encode_loc(b, out);
            }
        }
        out.push(s.x_regs.len() as u8);
        for &(slot, loc) in &s.x_regs {
            out.push(slot);
            encode_loc(loc, out);
        }
        out.push(s.v_regs.len() as u8);
        for &(slot, loc) in &s.v_regs {
            out.push(slot);
            encode_loc(loc, out);
        }
    }
}

pub(crate) fn decode_trap_sites(
    bytes: &[u8],
    off: &mut usize,
    code_len: usize,
) -> Result<Vec<TrapSiteDesc>, WireError> {
    if *off + 4 > bytes.len() {
        return Err(WireError::Truncated);
    }
    let count = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap()) as usize;
    *off += 4;
    if count > 512 {
        return Err(WireError::InvalidRegionHeader("KWRA trap_site count too large"));
    }
    let mut sites = Vec::with_capacity(count);
    for _ in 0..count {
        if *off + 6 > bytes.len() {
            return Err(WireError::Truncated);
        }
        let code_offset = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
        let op_k = bytes[*off + 4];
        let cur_tag = bytes[*off + 5] as i8;
        *off += 6;
        if (code_offset as usize) >= code_len {
            return Err(WireError::InvalidRegionHeader("KWRA trap code_offset OOB"));
        }
        let ctx_loc = decode_loc(bytes, off)?;
        let x_ptr_loc = decode_loc(bytes, off)?;
        let jl_loc = decode_loc(bytes, off)?;
        if *off >= bytes.len() {
            return Err(WireError::Truncated);
        }
        let ftag = bytes[*off];
        *off += 1;
        let flags = match ftag {
            0 => TrapFlags::Clean,
            1 => TrapFlags::Exact(decode_loc(bytes, off)?),
            2 => TrapFlags::Logic {
                res: decode_loc(bytes, off)?,
                w32: false,
            },
            3 => TrapFlags::Logic {
                res: decode_loc(bytes, off)?,
                w32: true,
            },
            4 => TrapFlags::Sub {
                a: decode_loc(bytes, off)?,
                b: decode_loc(bytes, off)?,
                w32: false,
            },
            5 => TrapFlags::Sub {
                a: decode_loc(bytes, off)?,
                b: decode_loc(bytes, off)?,
                w32: true,
            },
            6 => TrapFlags::Add {
                a: decode_loc(bytes, off)?,
                b: decode_loc(bytes, off)?,
                w32: false,
            },
            7 => TrapFlags::Add {
                a: decode_loc(bytes, off)?,
                b: decode_loc(bytes, off)?,
                w32: true,
            },
            _ => return Err(WireError::InvalidRegionHeader("unknown TrapFlags tag")),
        };
        if *off >= bytes.len() {
            return Err(WireError::Truncated);
        }
        let nx = bytes[*off] as usize;
        *off += 1;
        if nx > 36 {
            return Err(WireError::InvalidRegionHeader("KWRA trap x_regs count OOB"));
        }
        let mut x_regs = Vec::with_capacity(nx);
        for _ in 0..nx {
            if *off >= bytes.len() {
                return Err(WireError::Truncated);
            }
            let slot = bytes[*off];
            *off += 1;
            let loc = decode_loc(bytes, off)?;
            x_regs.push((slot, loc));
        }
        if *off >= bytes.len() {
            return Err(WireError::Truncated);
        }
        let nv = bytes[*off] as usize;
        *off += 1;
        if nv > 32 {
            return Err(WireError::InvalidRegionHeader("KWRA trap v_regs count OOB"));
        }
        let mut v_regs = Vec::with_capacity(nv);
        for _ in 0..nv {
            if *off >= bytes.len() {
                return Err(WireError::Truncated);
            }
            let slot = bytes[*off];
            *off += 1;
            let loc = decode_loc(bytes, off)?;
            v_regs.push((slot, loc));
        }
        sites.push(TrapSiteDesc {
            code_offset,
            op_k,
            cur_tag,
            ctx_loc,
            x_ptr_loc,
            jl_loc,
            flags,
            x_regs,
            v_regs,
        });
    }
    Ok(sites)
}

#[cfg(all(test, target_arch = "aarch64", any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;
    use crate::compiler::NativeJitCompiler;

    #[test]
    fn hardware_prot_none_fault_recovers_cleanly_via_trap_table() {
        // Allocate a real OS `PROT_NONE` guard page!
        let page_sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }.max(4096);
        let guard_page = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                page_sz,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert_ne!(guard_page, libc::MAP_FAILED);

        // Hand-assembled tiny AArch64 function (called via TailEntryTrampoline):
        // Cranelift's AArch64 `CallConv::Tail` passes arg0 (`ctx_ptr`) in `x2` and arg1 (`jl_entry`) in `x3`.
        //   0: stp x29, x30, [sp, #-16]!   (0xA9BF7BFD)
        //   4: mov x29, sp                  (0x910003FD)
        //   8: ldr x10, [x2, #0]            (x10 = x_ptr)
        //  12: ldr x11, [x2, #8]            (x11 = guest_va_ptr = guard_page!)
        //  16: movz x12, #0x1234            (dirty promoted guest X5 = 0x1234)
        //  20: ldrb w9, [x11, #0]           <-- FAULTS HERE (offset 20)!
        //  24: ldp x29, x30, [sp], #16
        //  28: ret
        let insns: [u32; 8] = [
            0xA9BF_7BFD,
            0x9100_03FD,
            0xF940_004A, // ldr x10, [x2, #0]
            0xF940_044B, // ldr x11, [x2, #8]
            0xD282_468C, // movz x12, #0x1234
            0x3940_0169, // ldrb w9, [x11, #0] -> FAULT!
            0xA8C1_7BFD,
            0xD65F_03C0,
        ];
        let mut bytes = Vec::with_capacity(insns.len() * 4);
        for w in insns {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let mut arena = NativeCodeArena::new();
        let code_ptr = arena.emit_raw_aligned(&bytes, 4).expect("emit trap test fn");
        let block_fn: NativeBlockFn = unsafe { std::mem::transmute(code_ptr) };

        let site = TrapSiteDesc {
            code_offset: 20,
            op_k: 7,
            cur_tag: -3,
            ctx_loc: TrapValLoc::IntReg(2),
            x_ptr_loc: TrapValLoc::IntReg(10),
            jl_loc: TrapValLoc::IntReg(3),
            flags: TrapFlags::Sub {
                a: TrapValLoc::Const64(5),
                b: TrapValLoc::Const64(5),
                w32: false,
            },
            x_regs: vec![(5, TrapValLoc::IntReg(12))],
            v_regs: vec![],
        };
        register_trap_sites(code_ptr as usize, &[site]);

        let comp = NativeJitCompiler::new("none").expect("compiler");
        let tramp = comp.entry_trampoline();
        let mut regs = [0u64; 100];
        let mut cur_val: i64 = 0;
        let mut ctx = NativeCtx {
            x_ptr: regs.as_mut_ptr() as *mut u8,
            guest_va_ptr: guard_page as *mut u8,
            cur_ptr: &mut cur_val as *mut i64,
            ..Default::default()
        };

        let (ret, trapped) = unsafe { call_with_trap_frame(tramp, block_fn, &mut ctx, 777, 0) };
        unregister_trap_sites(code_ptr as usize);
        unsafe {
            libc::munmap(guard_page, page_sz);
        }

        assert!(trapped, "expected hardware trap flag to be set");
        assert_eq!(ret, (777 << 8) | 7);
        assert_eq!(regs[5], 0x1234, "dirty promoted X5 must be flushed");
        assert_eq!(regs[33] as u32, 0x6000_0000, "Sub(5,5) must pack Z|C (0x6000_0000)");
        assert_eq!(cur_val, -3, "*cur_ptr must record cur_tag");
    }
}
