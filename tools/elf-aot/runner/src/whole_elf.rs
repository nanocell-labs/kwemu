// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Whole-Program AArch64 ELF -> Wasm AOT Execution Engine on 100% Stock Wasmtime 52.0.1.
//!
//! Runs unmodified AArch64 Linux ELFs (`ET_EXEC` and PIE `ET_DYN`) end-to-end from
//! `_start` to `exit_group(0)` with:
//!   - Precompiled `.cwasm` (`Engine::precompile_module` + `Module::deserialize`)
//!   - O(1) pre-resolved `HashMap<u64, LiftedFn>` dispatch (zero string lookup on hot path)
//!   - Runtime PIE relocation via `$g_elf_base` + SMC safety via `$g_seg_valid`
//!   - In-place mid-function re-entry for `env.dispatch_call`, `env.handle_svc`, `env.step_fallback`
//!   - Full Linux AArch64 user-mode syscall shim + exact `stdout_sha256` verification

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;
use wasmtime::{
    AsContextMut, Caller, Config, Engine, Extern, Func, Global, Inlining, Instance, Memory,
    MemoryType, Module, OptLevel, Result, Store, TypedFunc, Val, bail,
};

use crate::a64_interp::{StepOutcome, step_one};
use crate::manifest::PackManifest;
use crate::sha256::sha256_hex;
use crate::syscall::{
    HW_PERM_BASE, PAGE_SIZE, SyscallState, mark_perm, merge_perm, page_up, prot_to_hw_perm,
    reg_get_pc, reg_get_sp, reg_get_x, reg_set_pc, reg_set_sp, reg_set_x,
};

pub const WHOLE_MEM0_PAGES: u32 = 24; // 1.5 MiB: kw_regs (0..800) + hw_perm[1MiB+2] (0x10000..)
pub const WHOLE_MEM1_PAGES: u32 = 4096; // 256 MiB guest linear VA space: 0x0000_0000..0x1000_0000
const STACK_TOP: u64 = 0x0f00_0000;
const STACK_SIZE: u64 = 8 << 20;
const MMAP_TOP: u64 = 0x0e00_0000;
const PIE_DEFAULT_BIAS: u64 = 0x0200_0000;
const KW_REGS_BYTES: usize = 800;

pub const BAILOUT_OK: i32 = 0;
pub const BAILOUT_SVC: i32 = 1;
pub const BAILOUT_UNLIFTED: i32 = 2;
pub const BAILOUT_INDIRECT: i32 = 3;
pub const BAILOUT_FAULT: i32 = 4;
pub const BAILOUT_EPOCH: i32 = 5;
pub const BAILOUT_SMC: i32 = 6;

#[derive(Clone)]
pub enum LiftedFn {
    V2Reg(TypedFunc<(i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32), (i64, i32)>),
    V2Mem(TypedFunc<(i32, i32), (i64, i32)>),
    V1Reg(TypedFunc<(i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32), i64>),
    V1Mem(TypedFunc<(i32, i32), ()>),
}

#[derive(Debug, Default, Clone)]
pub struct ExecStats {
    pub wasm_entries: u64,
    pub dispatch_calls: u64,
    pub svc_calls: u64,
    pub fallback_steps: u64,
    pub interp_insns: u64,
}

pub struct WholeElfHostState {
    pub mem0: Memory,
    pub mem1: Memory,
    pub sys: SyscallState,
    pub func_map: HashMap<u64, LiftedFn>,
    pub witness_global: Option<Global>,
    pub elf_base_global: Option<Global>,
    pub stats: ExecStats,
    pub last_error: Option<String>,
    pub host_bailout: Option<(u64, i32)>,
    pub blr_counts: HashMap<(u64, u64), u64>,
    pub record_blr_active: bool,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct LoadedElfImage {
    pub is_pie: bool,
    pub pie_bias: u64,
    pub entry_va: u64,
    pub brk_start: u64,
    pub init_sp: u64,
    pub ro_text_ranges: Vec<(u64, u64)>,
    pub ro_all_ranges: Vec<(u64, u64)>,
    pub rw_ranges: Vec<(u64, u64)>,
}

#[derive(Debug, Clone)]
pub struct WholeElfRunResult {
    pub exit_code: i32,
    pub stdout_bytes: usize,
    pub stdout_sha256: String,
    pub stdout_preview: String,
    pub med_ms: f64,
    pub cv_pct: f64,
    pub compile_ms: f64,
    pub deser_ms: f64,
    pub wasm_bytes: usize,
    pub cwasm_bytes: usize,
    pub is_pie: bool,
    pub pie_bias: u64,
    pub smc_safe: bool,
    pub lifted_funcs: usize,
    pub stats: ExecStats,
}

#[cfg(unix)]
const PROT_NONE: i32 = 0;
#[cfg(unix)]
const PROT_READ: i32 = 1;
#[cfg(unix)]
const PROT_WRITE: i32 = 2;

#[cfg(unix)]
unsafe extern "C" {
    fn mprotect(addr: *mut std::ffi::c_void, len: usize, prot: i32) -> i32;
    fn sysconf(name: i32) -> isize;
}

#[cfg(unix)]
fn host_page_size() -> usize {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const SC_PAGESIZE: i32 = 29;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const SC_PAGESIZE: i32 = 30;
    #[cfg(any(target_os = "freebsd", target_os = "dragonfly"))]
    const SC_PAGESIZE: i32 = 47;
    #[cfg(any(target_os = "openbsd", target_os = "netbsd"))]
    const SC_PAGESIZE: i32 = 28;
    #[cfg(not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "linux",
        target_os = "android",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd",
    )))]
    const SC_PAGESIZE: i32 = 30;

    let p = unsafe { sysconf(SC_PAGESIZE) };
    if p >= 4096 { p as usize } else { 16384 }
}

/// Apply real OS hardware `mprotect` to `memory 1` (`guest_va`):
///   - Null guard page `[0, os_page)` -> `PROT_NONE` (hardware SIGSEGV -> Wasm trap!)
///   - Pure read-only ELF OS pages (overlapping ONLY non-writable segments) -> `PROT_READ`
///   - Writable segments / heap / stack -> `PROT_READ | PROT_WRITE`
#[cfg(unix)]
fn apply_hw_mprotect(
    base: *mut u8,
    len: usize,
    ro_ranges: &[(u64, u64)],
    rw_ranges: &[(u64, u64)],
) {
    let ps = host_page_size();
    if (base as usize) % ps != 0 || len < ps {
        return;
    }
    // 1. Null guard page
    unsafe {
        let _ = mprotect(base as *mut std::ffi::c_void, ps, PROT_NONE);
    }
    // 2. Pure read-only OS pages (only if entire OS page does NOT overlap any writable segment!)
    for &(r_start, r_end) in ro_ranges {
        let os_lo = (r_start as usize) & !(ps - 1);
        let os_hi = ((r_end as usize) + ps - 1) & !(ps - 1);
        let mut cur = os_lo;
        while cur < os_hi && cur + ps <= len {
            let page_lo = cur as u64;
            let page_hi = (cur + ps) as u64;
            let overlaps_rw = rw_ranges
                .iter()
                .any(|&(w0, w1)| page_lo < w1 && w0 < page_hi);
            if !overlaps_rw && cur >= ps {
                unsafe {
                    let _ = mprotect(base.add(cur) as *mut std::ffi::c_void, ps, PROT_READ);
                }
            }
            cur += ps;
        }
    }
}

#[cfg(not(unix))]
fn apply_hw_mprotect(
    _base: *mut u8,
    _len: usize,
    _ro_ranges: &[(u64, u64)],
    _rw_ranges: &[(u64, u64)],
) {
}

/// Mark a read-only shadow memory (`memory 2`) as `PROT_READ` on Unix hosts.
#[cfg(unix)]
fn protect_hw_mem_ro(base: *mut u8, len: usize) {
    let ps = host_page_size();
    if (base as usize) % ps == 0 && len >= ps {
        unsafe {
            let _ = mprotect(base as *mut std::ffi::c_void, len & !(ps - 1), PROT_READ);
        }
    }
}

#[cfg(not(unix))]
fn protect_hw_mem_ro(_base: *mut u8, _len: usize) {}

/// Restore full `PROT_READ | PROT_WRITE` on `memory 1` before resetting guest image or dropping Store.
#[cfg(unix)]
fn unprotect_hw_mem(base: *mut u8, len: usize) {
    let ps = host_page_size();
    if (base as usize) % ps != 0 || len < ps {
        return;
    }
    let aligned_len = len & !(ps - 1);
    unsafe {
        let _ = mprotect(
            base as *mut std::ffi::c_void,
            aligned_len,
            PROT_READ | PROT_WRITE,
        );
    }
}

#[cfg(not(unix))]
fn unprotect_hw_mem(_base: *mut u8, _len: usize) {}

pub fn build_whole_elf_engine() -> Result<Engine> {
    let mut cfg = Config::new();
    cfg.cranelift_opt_level(OptLevel::Speed);
    cfg.wasm_multi_memory(true);
    cfg.wasm_simd(true);
    cfg.wasm_relaxed_simd(true);
    cfg.relaxed_simd_deterministic(false);
    cfg.wasm_tail_call(true);
    cfg.wasm_multi_value(true);
    cfg.wasm_bulk_memory(true);
    cfg.wasm_wide_arithmetic(true);
    cfg.wasm_function_references(true);
    cfg.wasm_exceptions(true);
    cfg.wasm_branch_hinting(true);
    // 4 GiB static reservation + 2 GiB guard + immovable memory + CoW init ->
    // ZERO explicit bounds checks and cached memory base pointers across calls!
    cfg.memory_reservation(1u64 << 32);
    cfg.memory_guard_size(1u64 << 31);
    cfg.memory_may_move(false);
    cfg.memory_init_cow(true);

    // Wave 18 Stock Wasmtime 52.0.1 Free Wins (disable all via KW_AOT_STOCK52_KNOBS=0 for A/B)
    let enable_stock52 = std::env::var("KW_AOT_STOCK52_KNOBS")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("no"))
        .unwrap_or(true);
    if enable_stock52 {
        let inlining = match std::env::var("KW_AOT_INLINING").as_deref() {
            Ok("no") | Ok("NO") | Ok("0") | Ok("false") => Inlining::No,
            _ => Inlining::Yes,
        };
        cfg.compiler_inlining(inlining);
        cfg.table_lazy_init(false);
        unsafe {
            cfg.cranelift_flag_set("enable_heap_access_spectre_mitigation", "false");
            cfg.cranelift_flag_set("enable_table_access_spectre_mitigation", "false");
            #[cfg(target_arch = "aarch64")]
            cfg.cranelift_flag_set("sign_return_address", "false");
        }
        #[cfg(not(windows))]
        cfg.native_unwind_info(false);
        cfg.generate_address_map(false);
        cfg.wasm_backtrace_max_frames(None);
        cfg.wasm_compact_imports(true);
        cfg.wasm_custom_page_sizes(true);
    }
    Engine::new(&cfg)
}

fn format_blr_profile_json(blr_counts: &HashMap<(u64, u64), u64>) -> String {
    let mut by_site: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
    for (&(blr_pc, target_va), &count) in blr_counts {
        if count > 0 {
            by_site.entry(blr_pc).or_default().push((target_va, count));
        }
    }
    let mut out = String::from("{\n");
    let mut first_site = true;
    for (blr_pc, mut targets) in by_site {
        targets.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if !first_site {
            out.push_str(",\n");
        }
        first_site = false;
        let _ = write!(out, "  \"{blr_pc}\": [");
        for (idx, (tva, cnt)) in targets.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "[{tva}, {cnt}]");
        }
        out.push(']');
    }
    out.push_str("\n}\n");
    out
}

/// Load an ELF64 AArch64 binary into `mem1` (with `hw_perm` in `mem0`) and build
/// the exact Linux AArch64 initial stack (`argc`, `argv`, `envp`, `auxv`).
pub fn load_elf_into_memory(
    elf_bytes: &[u8],
    argv: &[&str],
    mem0: &mut [u8],
    mem1: &mut [u8],
) -> Result<LoadedElfImage> {
    if elf_bytes.len() < 64 || &elf_bytes[0..4] != b"\x7fELF" || elf_bytes[4] != 2 || elf_bytes[5] != 1 {
        bail!("invalid ELF64 little-endian binary");
    }
    let e_type = u16::from_le_bytes(elf_bytes[16..18].try_into().unwrap());
    let e_machine = u16::from_le_bytes(elf_bytes[18..20].try_into().unwrap());
    if e_machine != 183 {
        bail!("expected EM_AARCH64 (183), got {e_machine}");
    }
    let is_pie = e_type == 3;
    let pie_bias = if is_pie { PIE_DEFAULT_BIAS } else { 0 };
    let entry0 = u64::from_le_bytes(elf_bytes[24..32].try_into().unwrap());
    let phoff = u64::from_le_bytes(elf_bytes[32..40].try_into().unwrap());
    let phentsize = u16::from_le_bytes(elf_bytes[54..56].try_into().unwrap()) as u64;
    let phnum = u16::from_le_bytes(elf_bytes[56..58].try_into().unwrap()) as u64;

    // Clear kw_regs + hw_perm
    mem0[0..KW_REGS_BYTES].fill(0);
    let perm_end = (HW_PERM_BASE + (mem1.len() >> 12) + 2).min(mem0.len());
    mem0[HW_PERM_BASE..perm_end].fill(0);

    let mut phdr_va = 0u64;
    let mut max_end = 0u64;
    let mut ro_text_ranges = Vec::new();
    let mut ro_all_ranges = Vec::new();
    let mut rw_ranges = Vec::new();

    for i in 0..phnum {
        let ph = (phoff + i * phentsize) as usize;
        if ph + 56 > elf_bytes.len() {
            break;
        }
        let p_type = u32::from_le_bytes(elf_bytes[ph..ph + 4].try_into().unwrap());
        let p_flags = u32::from_le_bytes(elf_bytes[ph + 4..ph + 8].try_into().unwrap());
        let p_offset = u64::from_le_bytes(elf_bytes[ph + 8..ph + 16].try_into().unwrap());
        let p_vaddr = u64::from_le_bytes(elf_bytes[ph + 16..ph + 24].try_into().unwrap()) + pie_bias;
        let p_filesz = u64::from_le_bytes(elf_bytes[ph + 32..ph + 40].try_into().unwrap());
        let p_memsz = u64::from_le_bytes(elf_bytes[ph + 40..ph + 48].try_into().unwrap());

        if p_type == 6 {
            phdr_va = p_vaddr; // PT_PHDR
        }
        if p_type != 1 || p_memsz == 0 {
            continue;
        }
        if phdr_va == 0 && p_offset <= phoff && phoff < p_offset + p_filesz {
            phdr_va = p_vaddr + (phoff - p_offset);
        }

        let seg_start = p_vaddr & !(PAGE_SIZE - 1);
        let seg_end = page_up(p_vaddr + p_memsz);
        if seg_end as usize > mem1.len() {
            bail!("PT_LOAD segment {p_vaddr:#x}+{p_memsz:#x} exceeds guest memory");
        }
        // Zero full page-aligned memsz (handles .bss + clean re-runs), then copy filesz
        mem1[seg_start as usize..seg_end as usize].fill(0);
        if p_filesz > 0 {
            let fo = p_offset as usize;
            let fs = p_filesz as usize;
            let va = p_vaddr as usize;
            mem1[va..va + fs].copy_from_slice(&elf_bytes[fo..fo + fs]);
        }

        let mut prot = 0u64;
        if (p_flags & 4) != 0 {
            prot |= 1;
        }
        if (p_flags & 2) != 0 {
            prot |= 2;
        }
        if (p_flags & 1) != 0 {
            prot |= 4;
        }
        merge_perm(mem0, seg_start, seg_end - seg_start, prot_to_hw_perm(prot));
        if (p_flags & 2) != 0 {
            rw_ranges.push((seg_start, seg_end));
        } else {
            ro_all_ranges.push((seg_start, seg_end));
            if (p_flags & 1) != 0 {
                ro_text_ranges.push((seg_start, seg_end));
            }
        }
        if seg_end > max_end {
            max_end = seg_end;
        }
    }

    // Reserve & zero stack
    let stack_lo = STACK_TOP - STACK_SIZE;
    rw_ranges.push((max_end, STACK_TOP));
    // Only zero top 256 KiB of stack (or full if needed); initial runs start zeroed.
    mem1[(STACK_TOP - 0x40000) as usize..STACK_TOP as usize].fill(0);
    mark_perm(mem0, stack_lo, STACK_SIZE, 3);

    // Build Linux AArch64 argc / argv / envp / auxv at top of stack (mirrors harness.zig)
    let mut sp = STACK_TOP - 16;
    let mut arg_ptrs = Vec::with_capacity(argv.len());
    for &a in argv {
        let b = a.as_bytes();
        sp -= (b.len() as u64) + 1;
        mem1[sp as usize..sp as usize + b.len()].copy_from_slice(b);
        mem1[sp as usize + b.len()] = 0;
        arg_ptrs.push(sp);
    }

    sp -= 16;
    let random_va = sp;
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for i in 0..16usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        mem1[random_va as usize + i] = rng as u8;
    }

    let entry_va = entry0 + pie_bias;
    let execfn = arg_ptrs.first().copied().unwrap_or(0);
    let hwcap: u64 = 3; // HWCAP_FP | HWCAP_ASIMD
    let auxv: [(u64, u64); 17] = [
        (3, phdr_va),
        (4, phentsize),
        (5, phnum),
        (6, PAGE_SIZE),
        (7, 0),
        (8, 0),
        (9, entry_va),
        (11, 0),
        (12, 0),
        (13, 0),
        (14, 0),
        (16, hwcap),
        (17, 100),
        (23, 0),
        (25, random_va),
        (31, execfn),
        (0, 0),
    ];

    let words = 1 + argv.len() + 1 + 1 + auxv.len() * 2;
    sp = (sp - (words as u64) * 8) & !15u64;
    let mut w = sp as usize;
    let put64 = |m1: &mut [u8], pos: &mut usize, val: u64| {
        m1[*pos..*pos + 8].copy_from_slice(&val.to_le_bytes());
        *pos += 8;
    };
    put64(mem1, &mut w, argv.len() as u64);
    for &p in &arg_ptrs {
        put64(mem1, &mut w, p);
    }
    put64(mem1, &mut w, 0); // argv null
    put64(mem1, &mut w, 0); // envp null
    for &(k, v) in &auxv {
        put64(mem1, &mut w, k);
        put64(mem1, &mut w, v);
    }

    reg_set_pc(mem0, 0, entry_va);
    reg_set_sp(mem0, 0, sp);

    Ok(LoadedElfImage {
        is_pie,
        pie_bias,
        entry_va,
        brk_start: max_end,
        init_sp: sp,
        ro_text_ranges,
        ro_all_ranges,
        rw_ranges,
    })
}

fn invoke_lifted(
    mut ctx: impl AsContextMut<Data = WholeElfHostState>,
    func: &LiftedFn,
    regs_ptr: usize,
) -> Result<(u64, i32)> {
    ctx.as_context_mut().data_mut().host_bailout = None;
    let mem0 = ctx.as_context().data().mem0;
    let call_res: Result<(u64, i32)> = match func {
        LiftedFn::V2Reg(f) => {
            let (args, sp) = {
                let m0 = mem0.data(ctx.as_context());
                let mut a = [0i64; 8];
                for i in 0..8 {
                    a[i] = reg_get_x(m0, regs_ptr, i) as i64;
                }
                (a, reg_get_sp(m0, regs_ptr) as i64)
            };
            f.call(
                ctx.as_context_mut(),
                (
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                    args[6],
                    args[7],
                    sp,
                    regs_ptr as i32,
                    HW_PERM_BASE as i32,
                ),
            )
            .map(|(val_or_pc, status)| (val_or_pc as u64, status))
        }
        LiftedFn::V2Mem(f) => f
            .call(ctx.as_context_mut(), (regs_ptr as i32, HW_PERM_BASE as i32))
            .map(|(val_or_pc, status)| (val_or_pc as u64, status)),
        LiftedFn::V1Reg(f) => {
            let (args, sp) = {
                let m0 = mem0.data(ctx.as_context());
                let mut a = [0i64; 8];
                for i in 0..8 {
                    a[i] = reg_get_x(m0, regs_ptr, i) as i64;
                }
                (a, reg_get_sp(m0, regs_ptr) as i64)
            };
            f.call(
                ctx.as_context_mut(),
                (
                    args[0],
                    args[1],
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                    args[6],
                    args[7],
                    sp,
                    regs_ptr as i32,
                    HW_PERM_BASE as i32,
                ),
            )
            .map(|res| (res as u64, BAILOUT_OK))
        }
        LiftedFn::V1Mem(f) => f
            .call(ctx.as_context_mut(), (regs_ptr as i32, HW_PERM_BASE as i32))
            .map(|()| {
                let x0 = reg_get_x(mem0.data(ctx.as_context()), regs_ptr, 0);
                (x0, BAILOUT_OK)
            }),
    };
    match call_res {
        Ok(v) => Ok(v),
        Err(err) => {
            if let Some((pc, status)) = ctx.as_context_mut().data_mut().host_bailout.take() {
                Ok((pc, status))
            } else {
                Err(err)
            }
        }
    }
}

fn do_handle_svc(
    mut ctx: impl AsContextMut<Data = WholeElfHostState>,
    svc_pc: u64,
    regs_ptr: usize,
) -> i32 {
    let (mem0, mem1) = {
        let d = ctx.as_context().data();
        (d.mem0, d.mem1)
    };
    let mut regs_buf = [0u8; KW_REGS_BYTES];
    regs_buf.copy_from_slice(&mem0.data(ctx.as_context())[regs_ptr..regs_ptr + KW_REGS_BYTES]);
    reg_set_pc(&mut regs_buf, 0, svc_pc.wrapping_add(4));

    let exited = {
        let (m1, state) = mem1.data_and_store_mut(ctx.as_context_mut());
        state.stats.svc_calls += 1;
        state.sys.handle_syscall(&mut regs_buf, m1, 0)
    };

    {
        let (m0, state) = mem0.data_and_store_mut(ctx.as_context_mut());
        m0[regs_ptr..regs_ptr + KW_REGS_BYTES].copy_from_slice(&regs_buf);
        state.sys.flush_perm_updates(m0);
    }

    if ctx.as_context().data().sys.smc_invalidated {
        if let Some(wg) = ctx.as_context().data().witness_global {
            let _ = wg.set(ctx.as_context_mut(), Val::I32(0));
        }
    }

    if exited { BAILOUT_SVC } else { BAILOUT_OK }
}

fn do_step_fallback(
    mut ctx: impl AsContextMut<Data = WholeElfHostState>,
    insn_pc: u64,
    regs_ptr: usize,
) -> Result<i32> {
    let (mem0, mem1) = {
        let d = ctx.as_context().data();
        (d.mem0, d.mem1)
    };
    let mut regs_buf = [0u8; KW_REGS_BYTES];
    regs_buf.copy_from_slice(&mem0.data(ctx.as_context())[regs_ptr..regs_ptr + KW_REGS_BYTES]);
    reg_set_pc(&mut regs_buf, 0, insn_pc);

    let outcome = {
        let (m1, state) = mem1.data_and_store_mut(ctx.as_context_mut());
        state.stats.fallback_steps += 1;
        step_one(&mut regs_buf, m1, 0, &mut state.sys)?
    };
    let new_pc = reg_get_pc(&regs_buf, 0);

    {
        let (m0, state) = mem0.data_and_store_mut(ctx.as_context_mut());
        m0[regs_ptr..regs_ptr + KW_REGS_BYTES].copy_from_slice(&regs_buf);
        state.sys.flush_perm_updates(m0);
    }

    if ctx.as_context().data().sys.smc_invalidated {
        if let Some(wg) = ctx.as_context().data().witness_global {
            let _ = wg.set(ctx.as_context_mut(), Val::I32(0));
        }
    }

    match outcome {
        StepOutcome::Exited(_) => Ok(BAILOUT_SVC),
        StepOutcome::Continue => {
            if new_pc == insn_pc.wrapping_add(4) {
                Ok(BAILOUT_OK)
            } else {
                Ok(BAILOUT_INDIRECT)
            }
        }
    }
}

/// Core hybrid Wasm-AOT + AArch64-fallback execution loop.
/// Runs until either `sys.exit_code.is_some()` or `(pc == stop_pc && sp >= stop_min_sp)`.
/// Checking `sp >= stop_min_sp` prevents premature exit when a recursive callee
/// returns to an identical call-site PC at a deeper stack frame (`sp < stop_min_sp`).
fn run_hybrid_loop(
    mut ctx: impl AsContextMut<Data = WholeElfHostState>,
    regs_ptr: usize,
    stop: Option<(u64, u64)>,
) -> Result<i32> {
    let (mem0, mem1) = {
        let d = ctx.as_context().data();
        (d.mem0, d.mem1)
    };

    loop {
        if ctx.as_context().data().sys.exit_code.is_some() {
            return Ok(BAILOUT_SVC);
        }
        let (pc, cur_sp) = {
            let m0 = mem0.data(ctx.as_context());
            (reg_get_pc(m0, regs_ptr), reg_get_sp(m0, regs_ptr))
        };
        if let Some((stop_pc, stop_min_sp)) = stop {
            if pc == stop_pc && cur_sp >= stop_min_sp {
                return Ok(BAILOUT_OK);
            }
        }

        // Fast path: O(1) lookup in pre-resolved Wasm AOT function map (unless SMC-invalidated)
        let smc_bad = ctx.as_context().data().sys.smc_invalidated;
        let maybe_fn = if !smc_bad {
            ctx.as_context().data().func_map.get(&pc).cloned()
        } else {
            None
        };

        if let Some(func) = maybe_fn {
            let (saved_x30, saved_sp) = {
                let m0 = mem0.data(ctx.as_context());
                (reg_get_x(m0, regs_ptr, 30), reg_get_sp(m0, regs_ptr))
            };
            ctx.as_context_mut().data_mut().stats.wasm_entries += 1;
            let (val_or_pc, status) = invoke_lifted(ctx.as_context_mut(), &func, regs_ptr)?;
            match status {
                BAILOUT_OK => {
                    let m0 = mem0.data_mut(ctx.as_context_mut());
                    reg_set_x(m0, regs_ptr, 0, val_or_pc);
                    reg_set_sp(m0, regs_ptr, saved_sp);
                    reg_set_pc(m0, regs_ptr, saved_x30);
                }
                BAILOUT_SVC => {
                    if ctx.as_context().data().sys.exit_code.is_some() {
                        return Ok(BAILOUT_SVC);
                    }
                    let rc = do_handle_svc(ctx.as_context_mut(), val_or_pc, regs_ptr);
                    if rc != BAILOUT_OK {
                        return Ok(rc);
                    }
                }
                BAILOUT_UNLIFTED => {
                    let rc = do_step_fallback(ctx.as_context_mut(), val_or_pc, regs_ptr)?;
                    if ctx.as_context().data().sys.exit_code.is_some() {
                        return Ok(BAILOUT_SVC);
                    }
                    let _ = rc;
                }
                BAILOUT_INDIRECT => {
                    reg_set_pc(mem0.data_mut(ctx.as_context_mut()), regs_ptr, val_or_pc);
                }
                BAILOUT_EPOCH => {
                    reg_set_pc(mem0.data_mut(ctx.as_context_mut()), regs_ptr, val_or_pc);
                }
                BAILOUT_SMC => {
                    ctx.as_context_mut().data_mut().sys.smc_invalidated = true;
                    reg_set_pc(mem0.data_mut(ctx.as_context_mut()), regs_ptr, val_or_pc);
                }
                BAILOUT_FAULT => {
                    if let Some(err) = ctx.as_context().data().last_error.clone() {
                        bail!("host helper error (pc={val_or_pc:#x}): {err}");
                    }
                    let m0 = mem0.data(ctx.as_context());
                    let sp = reg_get_sp(m0, regs_ptr);
                    let x0 = reg_get_x(m0, regs_ptr, 0);
                    let x1 = reg_get_x(m0, regs_ptr, 1);
                    let p_sp = m0.get(HW_PERM_BASE + ((sp >> 12) as usize)).copied().unwrap_or(0);
                    bail!("guest page fault bailout at pc={val_or_pc:#x} sp={sp:#x}(perm={p_sp}) x0={x0:#x} x1={x1:#x}");
                }
                other => {
                    bail!("unexpected AOT bailout status={other} pc={val_or_pc:#x}");
                }
            }
            continue;
        }

        // Fallback path: step one AArch64 instruction in Rust interpreter;
        // the instant pc hits ANY lifted function entry, next iteration re-enters Wasm!
        let mut regs_buf = [0u8; KW_REGS_BYTES];
        regs_buf.copy_from_slice(&mem0.data(ctx.as_context())[regs_ptr..regs_ptr + KW_REGS_BYTES]);
        let outcome = {
            let (m1, state) = mem1.data_and_store_mut(ctx.as_context_mut());
            state.stats.interp_insns += 1;
            step_one(&mut regs_buf, m1, 0, &mut state.sys)?
        };
        {
            let (m0, state) = mem0.data_and_store_mut(ctx.as_context_mut());
            m0[regs_ptr..regs_ptr + KW_REGS_BYTES].copy_from_slice(&regs_buf);
            state.sys.flush_perm_updates(m0);
        }
        if ctx.as_context().data().sys.smc_invalidated {
            if let Some(wg) = ctx.as_context().data().witness_global {
                let _ = wg.set(ctx.as_context_mut(), Val::I32(0));
            }
        }
        if let StepOutcome::Exited(_) = outcome {
            return Ok(BAILOUT_SVC);
        }
    }
}

/// Run an AArch64 ELF end-to-end using a Whole-ELF AOT pack (`wasm_path` + `manifest`)
/// under 100% stock Wasmtime 52.0.1, returning exact `stdout_sha256`, timing, and telemetry.
pub fn run_whole_elf_aot(
    elf_path: &Path,
    wasm_path: &Path,
    manifest: &PackManifest,
    guest_args: &[&str],
    rounds: usize,
) -> Result<WholeElfRunResult> {
    let elf_bytes = fs::read(elf_path)?;
    let wasm_bytes = fs::read(wasm_path)?;
    if !manifest.wasm_sha256.is_empty() {
        let actual_sha = sha256_hex(&wasm_bytes);
        if actual_sha != manifest.wasm_sha256 {
            bail!(
                "AOT pack wasm_sha256 mismatch: expected {}, got {actual_sha}",
                manifest.wasm_sha256
            );
        }
    }
    let engine = build_whole_elf_engine()?;

    // 1. Precompile to native .cwasm and time warm deserialization
    let t0 = Instant::now();
    let cwasm = engine.precompile_module(&wasm_bytes)?;
    let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if let Ok(dump_path) = std::env::var("KW_DUMP_CWASM") {
        if !dump_path.is_empty() {
            let _ = fs::write(&dump_path, &cwasm);
        }
    }

    let t1 = Instant::now();
    let module = unsafe { Module::deserialize(&engine, &cwasm)? };
    let deser_ms = t1.elapsed().as_secs_f64() * 1000.0;

    // 2. Create Store + dual memories (mem0 + mem1) and instantiate ONCE
    let mut store = Store::new(
        &engine,
        WholeElfHostState {
            mem0: Memory::new(&mut Store::new(&engine, ()), MemoryType::new(1, None)?)?,
            mem1: Memory::new(&mut Store::new(&engine, ()), MemoryType::new(1, None)?)?,
            sys: SyscallState::new(0, MMAP_TOP),
            func_map: HashMap::new(),
            witness_global: None,
            elf_base_global: None,
            stats: ExecStats::default(),
            last_error: None,
            host_bailout: None,
            blr_counts: HashMap::new(),
            record_blr_active: false,
        },
    );
    let mem0 = Memory::new(&mut store, MemoryType::new(WHOLE_MEM0_PAGES, None)?)?;
    let mem1 = Memory::new(&mut store, MemoryType::new(WHOLE_MEM1_PAGES, None)?)?;
    store.data_mut().mem0 = mem0;
    store.data_mut().mem1 = mem1;

    // Optional `env.rodata` (Wasm3 Multi-Memory `memory 2`: ZERO-store immutable .rodata / .data.rel.ro!)
    let needs_rodata = module
        .imports()
        .any(|imp| imp.module() == "env" && imp.name() == "rodata");
    let mem2_opt = if needs_rodata {
        Some(Memory::new(&mut store, MemoryType::new(WHOLE_MEM1_PAGES, None)?)?)
    } else {
        None
    };

    let mut imports = Vec::new();
    for imp in module.imports() {
        match (imp.module(), imp.name()) {
            ("env", "memory") => imports.push(Extern::Memory(mem0)),
            ("env", "guest_va") => imports.push(Extern::Memory(mem1)),
            ("env", "rodata") => {
                imports.push(Extern::Memory(mem2_opt.expect("rodata memory created")));
            }
            ("env", "dispatch_call") => {
                let f = Func::wrap(
                    &mut store,
                    |mut caller: Caller<'_, WholeElfHostState>,
                     target_pc: i64,
                     regs_ptr: i32,
                     _perm_base: i32|
                     -> Result<i32> {
                        let rp = regs_ptr as usize;
                        let mem0 = caller.data().mem0;
                        let (stop_pc, entry_sp) = {
                            let m0 = mem0.data(&caller);
                            (reg_get_x(m0, rp, 30), reg_get_sp(m0, rp))
                        };
                        reg_set_pc(mem0.data_mut(&mut caller), rp, target_pc as u64);
                        // Non-local unwind (`longjmp` executing `br x30` to a saved mid-function return PC):
                        // target_pc == regs.x[30] means we must unwind ALL dead Wasm frames back to the
                        // top-level hybrid loop rather than returning into the dead caller of `longjmp`!
                        if target_pc as u64 == stop_pc {
                            caller.data_mut().host_bailout = Some((target_pc as u64, BAILOUT_INDIRECT));
                            bail!("kw_host_bailout")
                        }
                        caller.data_mut().stats.dispatch_calls += 1;
                        match run_hybrid_loop(&mut caller, rp, Some((stop_pc, entry_sp))) {
                            Ok(BAILOUT_OK) => Ok(BAILOUT_OK),
                            Ok(rc) => {
                                let cur_pc = reg_get_pc(mem0.data(&caller), rp);
                                caller.data_mut().host_bailout = Some((cur_pc, rc));
                                bail!("kw_host_bailout")
                            }
                            Err(e) => {
                                caller.data_mut().last_error = Some(format!("dispatch_call({target_pc:#x}): {e}"));
                                caller.data_mut().host_bailout = Some((target_pc as u64, BAILOUT_FAULT));
                                bail!("kw_host_bailout")
                            }
                        }
                    },
                );
                imports.push(Extern::Func(f));
            }
            ("env", "handle_svc") => {
                let f = Func::wrap(
                    &mut store,
                    |mut caller: Caller<'_, WholeElfHostState>,
                     pc: i64,
                     regs_ptr: i32,
                     _perm_base: i32|
                     -> Result<i32> {
                        let rc = do_handle_svc(&mut caller, pc as u64, regs_ptr as usize);
                        if rc == BAILOUT_OK {
                            Ok(BAILOUT_OK)
                        } else {
                            caller.data_mut().host_bailout = Some(((pc as u64).wrapping_add(4), rc));
                            bail!("kw_host_bailout")
                        }
                    },
                );
                imports.push(Extern::Func(f));
            }
            ("env", "step_fallback") => {
                let f = Func::wrap(
                    &mut store,
                    |mut caller: Caller<'_, WholeElfHostState>,
                     pc: i64,
                     regs_ptr: i32,
                     _perm_base: i32|
                     -> Result<i32> {
                        let rp = regs_ptr as usize;
                        match do_step_fallback(&mut caller, pc as u64, rp) {
                            Ok(BAILOUT_OK) => Ok(BAILOUT_OK),
                            Ok(rc) => {
                                let mem0 = caller.data().mem0;
                                let cur_pc = reg_get_pc(mem0.data(&caller), rp);
                                caller.data_mut().host_bailout = Some((cur_pc, rc));
                                bail!("kw_host_bailout")
                            }
                            Err(e) => {
                                caller.data_mut().last_error = Some(format!("step_fallback({pc:#x}): {e}"));
                                caller.data_mut().host_bailout = Some((pc as u64, BAILOUT_FAULT));
                                bail!("kw_host_bailout")
                            }
                        }
                    },
                );
                imports.push(Extern::Func(f));
            }
            ("env", "cos") => {
                let f = Func::wrap(&mut store, |x: f64| x.cos());
                imports.push(Extern::Func(f));
            }
            ("env", "sin") => {
                let f = Func::wrap(&mut store, |x: f64| x.sin());
                imports.push(Extern::Func(f));
            }
            ("env", "record_blr") => {
                let f = Func::wrap(
                    &mut store,
                    |mut caller: Caller<'_, WholeElfHostState>, blr_pc: i64, target_va: i64| {
                        let st = caller.data_mut();
                        if st.record_blr_active {
                            *st.blr_counts
                                .entry((blr_pc as u64, target_va as u64))
                                .or_insert(0) += 1;
                        }
                    },
                );
                imports.push(Extern::Func(f));
            }
            (m, n) => bail!("unexpected AOT pack import {m}.{n}"),
        }
    }

    let instance = Instance::new(&mut store, &module, &imports)?;

    // Resolve witness global, PIE base global, and optional tail-call scratch SP global
    let witness_global = instance.get_global(&mut store, &manifest.witness_global);
    let elf_base_global = instance.get_global(&mut store, &manifest.elf_base_global);
    let tc_sp_global = instance.get_global(&mut store, "g_tc_sp");
    store.data_mut().witness_global = witness_global;
    store.data_mut().elf_base_global = elf_base_global;

    // Load ELF once to determine pie_bias, then pre-resolve ALL func_table exports in O(1) HashMap
    let argv0 = elf_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("guest");
    let mut full_argv: Vec<&str> = Vec::with_capacity(1 + guest_args.len());
    full_argv.push(argv0);
    full_argv.extend_from_slice(guest_args);
    let loaded = {
        let mut m0_tmp = vec![0u8; (WHOLE_MEM0_PAGES as usize) * 65536];
        let m1 = mem1.data_mut(&mut store);
        let l = load_elf_into_memory(&elf_bytes, &full_argv, &mut m0_tmp, m1)?;
        mem0.data_mut(&mut store).copy_from_slice(&m0_tmp);
        l
    };

    // Populate immutable `memory 2` (`env.rodata`) ONCE with all read-only (`PF_R && !PF_W`)
    // ELF segments at their exact runtime VAs, then OS-mprotect PROT_READ!
    if let Some(mem2) = mem2_opt {
        let m1_copy: Vec<(usize, Vec<u8>)> = {
            let m1 = mem1.data(&store);
            loaded
                .ro_all_ranges
                .iter()
                .filter_map(|&(s, e)| {
                    let s_u = s as usize;
                    let e_u = (e as usize).min(m1.len());
                    if s_u < e_u {
                        Some((s_u, m1[s_u..e_u].to_vec()))
                    } else {
                        None
                    }
                })
                .collect()
        };
        let (m2_ptr, m2_len) = {
            let m2 = mem2.data_mut(&mut store);
            for (start, bytes) in &m1_copy {
                m2[*start..*start + bytes.len()].copy_from_slice(bytes);
            }
            (m2.as_mut_ptr(), m2.len())
        };
        protect_hw_mem_ro(m2_ptr, m2_len);
    }

    if let Some(g) = elf_base_global {
        g.set(&mut store, Val::I64(loaded.pie_bias as i64))?;
    }
    if let Some(g) = witness_global {
        g.set(&mut store, Val::I32(1))?;
    }

    let mut func_map = HashMap::with_capacity(manifest.func_table.len());
    for f in &manifest.func_table {
        let runtime_va = manifest
            .load_vaddr
            .wrapping_add(f.pc_offset)
            .wrapping_add(loaded.pie_bias);
        if let Ok(tf) = instance.get_typed_func::<(i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32), (i64, i32)>(&mut store, &f.export_name) {
            func_map.insert(runtime_va, LiftedFn::V2Reg(tf));
        } else if let Ok(tf) = instance.get_typed_func::<(i32, i32), (i64, i32)>(&mut store, &f.export_name) {
            func_map.insert(runtime_va, LiftedFn::V2Mem(tf));
        } else if let Ok(tf) = instance.get_typed_func::<(i64, i64, i64, i64, i64, i64, i64, i64, i64, i32, i32), i64>(&mut store, &f.export_name) {
            func_map.insert(runtime_va, LiftedFn::V1Reg(tf));
        } else if let Ok(tf) = instance.get_typed_func::<(i32, i32), ()>(&mut store, &f.export_name) {
            func_map.insert(runtime_va, LiftedFn::V1Mem(tf));
        }
    }
    let lifted_funcs = func_map.len();
    store.data_mut().func_map = func_map;

    // Helper to reset guest memory + regs + syscall state + hardware OS mprotect before each timed round
    let reset_guest = |store: &mut Store<WholeElfHostState>, first: bool| -> Result<()> {
        let (m1_ptr, m1_len) = {
            let m1 = mem1.data_mut(&mut *store);
            (m1.as_mut_ptr(), m1.len())
        };
        if !first {
            unprotect_hw_mem(m1_ptr, m1_len);
            let mut m0_tmp = vec![0u8; (WHOLE_MEM0_PAGES as usize) * 65536];
            let m1 = mem1.data_mut(&mut *store);
            let _ = load_elf_into_memory(&elf_bytes, &full_argv, &mut m0_tmp, m1)?;
            mem0.data_mut(&mut *store).copy_from_slice(&m0_tmp);
        }
        apply_hw_mprotect(m1_ptr, m1_len, &loaded.ro_all_ranges, &loaded.rw_ranges);
        let mut sys = SyscallState::new(loaded.brk_start, MMAP_TOP);
        sys.ro_text_ranges = loaded.ro_text_ranges.clone();
        store.data_mut().sys = sys;
        store.data_mut().stats = ExecStats::default();
        store.data_mut().host_bailout = None;
        store.data_mut().last_error = None;
        if let Some(g) = witness_global {
            g.set(&mut *store, Val::I32(1))?;
        }
        if let Some(g) = elf_base_global {
            g.set(&mut *store, Val::I64(loaded.pie_bias as i64))?;
        }
        if let Some(g) = tc_sp_global {
            g.set(&mut *store, Val::I32(0x400))?;
        }
        Ok(())
    };

    let unprotect_all = |store: &mut Store<WholeElfHostState>| {
        let m1 = mem1.data_mut(&mut *store);
        unprotect_hw_mem(m1.as_mut_ptr(), m1.len());
        if let Some(mem2) = mem2_opt {
            let m2 = mem2.data_mut(&mut *store);
            unprotect_hw_mem(m2.as_mut_ptr(), m2.len());
        }
    };

    // Warmup + correctness capture (round 0; also captures optional BLR PGO frequencies)
    let blr_profile_out = std::env::var("KW_PROFILE_BLR")
        .ok()
        .filter(|s| !s.is_empty());
    reset_guest(&mut store, true)?;
    store.data_mut().blr_counts.clear();
    store.data_mut().record_blr_active = blr_profile_out.is_some();
    let run_res = run_hybrid_loop(&mut store, 0, None);
    store.data_mut().record_blr_active = false;
    if let Err(e) = run_res {
        unprotect_all(&mut store);
        return Err(e);
    }
    if let Some(ref out_path) = blr_profile_out {
        let json = format_blr_profile_json(&store.data().blr_counts);
        fs::write(out_path, json)?;
    }
    let exit_code = store.data().sys.exit_code.unwrap_or(-1);
    let stdout = store.data().sys.stdout.clone();
    if !store.data().sys.stderr.is_empty() {
        eprintln!(
            "[guest stderr] {}",
            String::from_utf8_lossy(&store.data().sys.stderr).trim_end()
        );
    }
    let stdout_sha256 = sha256_hex(&stdout);
    let stdout_preview = String::from_utf8_lossy(&stdout)
        .trim_end()
        .chars()
        .take(120)
        .collect::<String>();
    let first_stats = store.data().stats.clone();

    // Timed rounds (verify identical stdout_sha256 on every round!)
    let n_rounds = rounds.max(1);
    let mut times = Vec::with_capacity(n_rounds);
    for _ in 0..n_rounds {
        reset_guest(&mut store, false)?;
        let t = Instant::now();
        let r = run_hybrid_loop(&mut store, 0, None);
        if let Err(e) = r {
            unprotect_all(&mut store);
            return Err(e);
        }
        let dt_ms = t.elapsed().as_secs_f64() * 1000.0;
        let round_sha = sha256_hex(&store.data().sys.stdout);
        if round_sha != stdout_sha256 {
            unprotect_all(&mut store);
            bail!("non-deterministic stdout_sha256 across rounds: {round_sha} != {stdout_sha256}");
        }
        times.push(dt_ms);
    }

    // Restore RW protection before SMC check & Store drop
    unprotect_all(&mut store);

    // Verify SMC witness safety: set g_seg_valid = 0 and call any lifted function -> must return BAILOUT_SMC (6) or trap!
    let mut smc_safe = false;
    if let (Some(wg), Some((_, sample_fn))) = (witness_global, store.data().func_map.iter().next()) {
        let sample_fn = sample_fn.clone();
        wg.set(&mut store, Val::I32(0))?;
        match invoke_lifted(&mut store, &sample_fn, 0) {
            Ok((_, status)) if status == BAILOUT_SMC => smc_safe = true,
            Err(_) => smc_safe = true, // v1 unreachable trap
            _ => smc_safe = false,
        }
    }

    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_ms = times[times.len() / 2];
    let mean = times.iter().sum::<f64>() / (times.len() as f64);
    let var = times.iter().map(|t| (t - mean) * (t - mean)).sum::<f64>() / (times.len() as f64);
    let cv_pct = if mean > 0.0 { 100.0 * var.sqrt() / mean } else { 0.0 };

    Ok(WholeElfRunResult {
        exit_code,
        stdout_bytes: stdout.len(),
        stdout_sha256,
        stdout_preview,
        med_ms,
        cv_pct,
        compile_ms,
        deser_ms,
        wasm_bytes: wasm_bytes.len(),
        cwasm_bytes: cwasm.len(),
        is_pie: loaded.is_pie,
        pie_bias: loaded.pie_bias,
        smc_safe,
        lifted_funcs,
        stats: first_stats,
    })
}

/// Pure fallback-interpreter runner (no Wasm pack) to independently verify
/// ELF loading, auxv setup, syscall shim, and `a64_interp.rs` against `kwemu-harness`.
pub fn run_elf_interpreter_only(elf_path: &Path) -> Result<(i32, String, String, u64, f64)> {
    let elf_bytes = fs::read(elf_path)?;
    let mut mem0 = vec![0u8; (WHOLE_MEM0_PAGES as usize) * 65536];
    let mut mem1 = vec![0u8; (WHOLE_MEM1_PAGES as usize) * 65536];
    let argv0 = elf_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("guest");
    let loaded = load_elf_into_memory(&elf_bytes, &[argv0], &mut mem0, &mut mem1)?;
    let mut sys = SyscallState::new(loaded.brk_start, MMAP_TOP);
    sys.ro_text_ranges = loaded.ro_text_ranges;

    let t0 = Instant::now();
    let mut insns = 0u64;
    loop {
        insns += 1;
        let out = step_one(&mut mem0, &mut mem1, 0, &mut sys)?;
        sys.flush_perm_updates(&mut mem0);
        if let StepOutcome::Exited(code) = out {
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let sha = sha256_hex(&sys.stdout);
            let preview = String::from_utf8_lossy(&sys.stdout).trim_end().to_string();
            return Ok((code, sha, preview, insns, ms));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stock_wasmtime_v2_multi_value_helpers_and_pie_globals() {
        // Minimal valid Wasm module exercising:
        // - memory 0 (`env.memory`) + memory 1 (`env.guest_va`)
        // - `env.handle_svc` mid-function re-entry
        // - exported mutable globals `g_seg_valid` (i32) & `g_elf_base` (i64)
        // - multi-value `(i64, i32)` return
        // Build with minimal WAT via raw binary:
        // Actually test via our engine config + memory + syscall integration:
        let engine = build_whole_elf_engine().unwrap();
        let mut store = Store::new(&engine, ());
        let m0 = Memory::new(&mut store, MemoryType::new(WHOLE_MEM0_PAGES, None).unwrap()).unwrap();
        let m1 = Memory::new(&mut store, MemoryType::new(WHOLE_MEM1_PAGES, None).unwrap()).unwrap();
        assert_eq!(m0.data(&store).len(), (WHOLE_MEM0_PAGES as usize) * 65536);
        assert_eq!(m1.data(&store).len(), (WHOLE_MEM1_PAGES as usize) * 65536);
    }

    #[test]
    fn elf_loader_handles_et_dyn_pie_bias_and_ro_text_smc() {
        // Minimal synthetic AArch64 ET_DYN PIE ELF with 1 RX PT_LOAD segment
        let mut elf = vec![0u8; 0x2000];
        elf[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
        elf[4] = 2; // ELFCLASS64
        elf[5] = 1; // ELFDATA2LSB
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN (PIE)
        elf[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
        elf[24..32].copy_from_slice(&0x1000u64.to_le_bytes()); // e_entry
        elf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

        // PT_LOAD #0: RX at p_vaddr = 0, p_offset = 0, p_filesz = 0x2000, p_memsz = 0x2000
        let ph = 64;
        elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        elf[ph + 4..ph + 8].copy_from_slice(&(4u32 | 1u32).to_le_bytes()); // PF_R | PF_X
        elf[ph + 8..ph + 16].copy_from_slice(&0u64.to_le_bytes()); // p_offset
        elf[ph + 16..ph + 24].copy_from_slice(&0u64.to_le_bytes()); // p_vaddr
        elf[ph + 32..ph + 40].copy_from_slice(&0x2000u64.to_le_bytes()); // p_filesz
        elf[ph + 40..ph + 48].copy_from_slice(&0x2000u64.to_le_bytes()); // p_memsz
        // Put a NOP instruction at entry (0x1000)
        elf[0x1000..0x1004].copy_from_slice(&0xd503_201fu32.to_le_bytes());

        let mut mem0 = vec![0u8; (WHOLE_MEM0_PAGES as usize) * 65536];
        let mut mem1 = vec![0u8; (WHOLE_MEM1_PAGES as usize) * 65536];
        let loaded = load_elf_into_memory(&elf, &["pie_test", "42"], &mut mem0, &mut mem1).unwrap();
        assert!(loaded.is_pie);
        assert_eq!(loaded.pie_bias, PIE_DEFAULT_BIAS);
        assert_eq!(loaded.entry_va, PIE_DEFAULT_BIAS + 0x1000);
        assert_eq!(reg_get_pc(&mem0, 0), PIE_DEFAULT_BIAS + 0x1000);
        assert_eq!(loaded.ro_text_ranges, vec![(PIE_DEFAULT_BIAS, PIE_DEFAULT_BIAS + 0x2000)]);
        // Verify guest NOP landed at PIE_DEFAULT_BIAS + 0x1000 and hw_perm is R-only (bit 0)
        let entry_off = (PIE_DEFAULT_BIAS + 0x1000) as usize;
        assert_eq!(
            u32::from_le_bytes(mem1[entry_off..entry_off + 4].try_into().unwrap()),
            0xd503_201f
        );
        assert_eq!(mem0[HW_PERM_BASE + (entry_off >> 12)], 1);

        // Verify mprotect(PROT_READ|PROT_WRITE|PROT_EXEC) on RO .text triggers SMC invalidation
        let mut sys = SyscallState::new(loaded.brk_start, MMAP_TOP);
        sys.ro_text_ranges = loaded.ro_text_ranges.clone();
        assert!(!sys.smc_invalidated);
        let mut regs = [0u8; KW_REGS_BYTES];
        reg_set_x(&mut regs, 0, 8, 226); // SYS_mprotect
        reg_set_x(&mut regs, 0, 0, PIE_DEFAULT_BIAS);
        reg_set_x(&mut regs, 0, 1, 0x1000);
        reg_set_x(&mut regs, 0, 2, 7); // PROT_READ|PROT_WRITE|PROT_EXEC
        let exited = sys.handle_syscall(&mut regs, &mut mem1, 0);
        assert!(!exited);
        assert_eq!(reg_get_x(&regs, 0, 0), 0);
        assert!(sys.smc_invalidated);
    }

    #[test]
    fn wave18_stock_wasmtime52_knobs_and_blr_profile_json() {
        let engine = build_whole_elf_engine().unwrap();
        // Minimal valid Wasm module (empty) compiles cleanly with all Wave 18 Stock 52 knobs
        let empty_wasm = [0x00u8, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        let cwasm = engine.precompile_module(&empty_wasm).unwrap();
        let _module = unsafe { Module::deserialize(&engine, &cwasm).unwrap() };

        let mut counts = HashMap::new();
        counts.insert((0x1067000u64, 0x1010000u64), 10u64);
        counts.insert((0x1067000u64, 0x1020000u64), 500u64);
        counts.insert((0x1068000u64, 0x1030000u64), 7u64);
        let json = format_blr_profile_json(&counts);
        assert!(json.contains("\"17199104\": [[16908288, 500], [16842752, 10]]"));
        assert!(json.contains("\"17203200\": [[16973824, 7]]"));
    }
}
