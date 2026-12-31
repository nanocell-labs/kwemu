// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Native runtime ABI: `NativeCtx`, struct field offsets, exit codes, and `CallConv::Tail` signatures.

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, Function, InstBuilder, MemFlagsData, SigRef, Signature, UserFuncName, types,
};
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::Context;

use crate::arena::{NativeCodeArena, TailLink};
use crate::wire::WireError;

pub(crate) const SLOT_FP: u8 = 29;
pub(crate) const SLOT_SP: u8 = 31;
pub(crate) const SLOT_PC_OFF: i32 = 32 * 8; // offset of `pc` in `struct kw_regs` (256)
pub(crate) const SLOT_NZCV_OFF: i32 = 33 * 8; // offset of `nzcv` in `struct kw_regs` (264)
pub(crate) const SLOT_FPCR_OFF: i32 = 268; // offset of `fpcr` (u32) in `struct kw_regs`
pub(crate) const SLOT_FPSR_OFF: i32 = 272; // offset of `fpsr` (u32) in `struct kw_regs`
pub(crate) const SLOT_TPIDR: u8 = 35;
pub(crate) const SLOT_V0_OFF: i32 = 288; // offset of `v[0]` in `struct kw_regs` (align 16)

pub(crate) const FPCR_RMODE_MASK: u32 = 3 << 22; // 0x00c0_0000
pub(crate) const FPCR_FZ: u32 = 1 << 24; // 0x0100_0000
pub(crate) const FPCR_FAST_MASK: u32 = FPCR_FZ | FPCR_RMODE_MASK; // 0x01c0_0000

pub(crate) const FPSR_IOC: u32 = 1 << 0;
pub(crate) const FPSR_DZC: u32 = 1 << 1;
pub(crate) const FPSR_OFC: u32 = 1 << 2;
pub(crate) const FPSR_UFC: u32 = 1 << 3;
pub(crate) const FPSR_IXC: u32 = 1 << 4;
pub(crate) const FPSR_QC: u32 = 1 << 27;
pub(crate) const FPSR_CUMULATIVE: u32 = 0x1f;
pub(crate) const FPSR_IXC_HI64: i64 = (FPSR_IXC as i64) << 32;
pub(crate) const FPCR_FAST_AND_IXC_MASK: i64 = (FPCR_FAST_MASK as i64) | FPSR_IXC_HI64;
pub(crate) const FPCR_RMODE_AND_IXC_MASK: i64 = (FPCR_RMODE_MASK as i64) | FPSR_IXC_HI64;
pub(crate) const FPSR_IOC_IXC_HI64: i64 = ((FPSR_IOC | FPSR_IXC) as i64) << 32;

pub(crate) const CODE_DONE: i64 = 64;
pub(crate) const CODE_DONE_SIDE: i64 = 65;
pub(crate) const CODE_DONE_STOP: i64 = 66;
pub(crate) const CODE_SYSCALL: i64 = 67;
#[cfg(test)]
#[allow(dead_code)]
pub(crate) const CODE_SIDE: i64 = 128;

pub(crate) const TL_TARGET_FN_OFF: i32 = 0;
pub(crate) const TL_TARGET_PC_OFF: i32 = 8;
pub(crate) const TL_ENTRY_NINSN_OFF: i32 = 16;
pub(crate) const TL_SLOT_WORD_OFF: i32 = 24;

/// Total number of `TailLink` entries in the per-vCPU 4-way set-associative
/// `native_xfer` table (1024 sets x 4 ways = 4096 entries = 128 KiB) probed
/// inline on megamorphic `SharedPicExit` misses.
pub const NATIVE_XFER_WAYS: usize = 4;
pub const NATIVE_XFER_SETS: usize = 1024;
pub const NATIVE_XFER_LEN: usize = NATIVE_XFER_SETS * NATIVE_XFER_WAYS;
pub const NATIVE_XFER_MASK: usize = NATIVE_XFER_LEN - 1;
pub const NATIVE_XFER_SET_MASK: usize = NATIVE_XFER_SETS - 1;

const _: () = {
    assert!(NATIVE_XFER_LEN == 4096);
    assert!(NATIVE_XFER_WAYS == 4);
    assert!(NATIVE_XFER_SETS == 1024);
    assert!(NATIVE_XFER_SET_MASK == 1023);
};

/// Set index (`0..NATIVE_XFER_SETS`) into the 4-way set-associative `native_xfer` table.
#[inline]
pub const fn native_xfer_set_idx(pc: u64) -> usize {
    (((pc >> 2) ^ (pc >> 11) ^ (pc >> 20)) & (NATIVE_XFER_SETS as u64 - 1)) as usize
}

/// Base entry index (way 0) into the per-vCPU `native_xfer` table for `pc`.
#[inline]
pub const fn native_xfer_idx(pc: u64) -> usize {
    native_xfer_set_idx(pc) * NATIVE_XFER_WAYS
}


/// Runtime context passed to every Phase 2 native compiled block or v2 region.
#[repr(C)]
pub struct NativeCtx {
    pub x_ptr: *mut u8,                            // offset 0:   &regs.x[0] in memory0 (validated >= 800B)
    pub guest_va_ptr: *mut u8,                     // offset 8:   memory 1 base ptr (4 GiB) or null
    pub hw_perm_ptr: *const u8,                    // offset 16:  hw_perm[0] in memory0 or null
    pub hw_va_limit: u64,                          // offset 24:  hw_va_limit (<= guest_va.len()) or 0
    pub irqp_ptr: *const u8,                       // offset 32:  &irq_pending in memory0 or null
    pub cur_entry: u32,                            // offset 40:  cpu.priv.jit.cur_entry (v2 region entry idx)
    pub npool_max: u32,                            // offset 44:  chain.npool_max
    pub cur_ptr: *mut i64,                         // offset 48:  &mut cpu.priv.jit.cur (v2 region exit tag)
    pub cur_entry_ptr: *mut u32,                   // offset 56:  &mut cpu.priv.jit.cur_entry
    pub cur_slot_ptr: *mut u32,                    // offset 64:  &mut cpu.priv.jit.cur_slot
    pub slot_ref_ptr: *mut u8,                     // offset 72:  &mut cpu.priv.jit.slot_ref[0]
    pub cpu_guest_addr: u64,                       // offset 80:  Wasm linear addr of `Cpu`
    pub pending_link: *mut TailLink,               // offset 88:  set on unlinked exit so jit_host patches it
    pub mem0_ptr: *mut u8,                         // offset 96:  memory 0 base ptr (for SW D-TLB)
    pub mem0_safe_limit: u64,                      // offset 104: mem0.len().saturating_sub(16)
    pub tlb_r_ptr: *const u8,                      // offset 112: &cpu.priv.tlb_r[0] in memory 0
    pub tlb_w_ptr: *const u8,                      // offset 120: &cpu.priv.tlb_w[0] in memory 0
    pub cur_fn: usize,                             // offset 128: current executing `NativeBlockFn` address
    pub ras_top: u32,                              // offset 136: 4-entry software RAS ring index (0..4)
    pub ras_depth: u32,                            // offset 140: valid pushed RAS entries (0..=4; 0 = empty)
    pub ras: [std::mem::MaybeUninit<TailLink>; 4], // offset 144: 4 x 32B software RAS ring (size 128, lazy-init)
    pub cpu_ptr: *const u8,                        // offset 272: host pointer to `Cpu` in memory 0 (!ro_sealed v2)
    pub tlb_x_ptr: *const u8,                      // offset 280: host pointer to `cpu.priv.tlb_x[0]` in memory 0
    pub xtlb_set_mask: u64,                        // offset 288: xtlb_sets - 1
    pub block_op_tgen_off: u64,                    // offset 296: block_op_off | (block_tgen_off << 32)
    pub xtlb_stride_gen: u64,                      // offset 304: sizeof_xtlb | (xtlb_gen_off << 32)
    pub syscall_fast_fn: usize,                    // offset 312: extern "C" fn(*mut NativeCtx) -> i32 (0 = off)
    pub syscall_host_data: *mut std::ffi::c_void,  // offset 320: opaque host context for `syscall_fast_fn`
    pub native_xfer_ptr: *const TailLink,          // offset 328: per-vCPU 4096-entry `native_xfer` cache or null
    pub cold_sw_probe_fn: usize,                   // offset 336: CallConv::PreserveAll cold SW D-TLB probe helper
    pub cold_sw_straddle_fn: usize,                // offset 344: CallConv::PreserveAll cold SW D-TLB 2-page straddle helper
    pub cold_ret: [u64; 3],                        // offset 352: return-value scratch slots for PreserveAll cold helpers
}

impl NativeCtx {
    /// Construct a `NativeCtx` with `ras_top = 0`, `ras_depth = 0`, and uninitialized
    /// `ras` storage (skipping 128 bytes of stack zeroing on every `enter()` call).
    /// Generated `SharedRasExit` checks `ras_depth != 0` before reading `ras`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub fn new_fast(
        x_ptr: *mut u8,
        guest_va_ptr: *mut u8,
        hw_perm_ptr: *const u8,
        hw_va_limit: u64,
        irqp_ptr: *const u8,
        cur_entry: u32,
        npool_max: u32,
        cur_ptr: *mut i64,
        cur_entry_ptr: *mut u32,
        cur_slot_ptr: *mut u32,
        slot_ref_ptr: *mut u8,
        cpu_guest_addr: u64,
        mem0_ptr: *mut u8,
        mem0_safe_limit: u64,
        tlb_r_ptr: *const u8,
        tlb_w_ptr: *const u8,
        cur_fn: usize,
    ) -> Self {
        Self {
            x_ptr,
            guest_va_ptr,
            hw_perm_ptr,
            hw_va_limit,
            irqp_ptr,
            cur_entry,
            npool_max,
            cur_ptr,
            cur_entry_ptr,
            cur_slot_ptr,
            slot_ref_ptr,
            cpu_guest_addr,
            pending_link: std::ptr::null_mut(),
            mem0_ptr,
            mem0_safe_limit,
            tlb_r_ptr,
            tlb_w_ptr,
            cur_fn,
            ras_top: 0,
            ras_depth: 0,
            ras: [std::mem::MaybeUninit::uninit(); 4],
            cpu_ptr: std::ptr::null(),
            tlb_x_ptr: std::ptr::null(),
            xtlb_set_mask: 0,
            block_op_tgen_off: 0,
            xtlb_stride_gen: 0,
            syscall_fast_fn: 0,
            syscall_host_data: std::ptr::null_mut(),
            native_xfer_ptr: std::ptr::null(),
            cold_sw_probe_fn: 0,
            cold_sw_straddle_fn: 0,
            cold_ret: [0; 3],
        }
    }

    /// Populate the precompiled `CallConv::PreserveAll` outlined cold SW D-TLB
    /// probe and 2-page straddle helper pointers from `NativeJitCompiler`.
    #[inline(always)]
    pub fn set_cold_helpers(&mut self, probe_fn: usize, straddle_fn: usize) {
        self.cold_sw_probe_fn = probe_fn;
        self.cold_sw_straddle_fn = straddle_fn;
    }
}

impl Default for NativeCtx {
    #[inline]
    fn default() -> Self {
        Self::new_fast(
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
        )
    }
}

pub(crate) const CTX_X_PTR_OFF: i32 = 0;
pub(crate) const CTX_GUEST_VA_OFF: i32 = 8;
pub(crate) const CTX_HW_PERM_OFF: i32 = 16;
pub(crate) const CTX_HW_VA_LIMIT_OFF: i32 = 24;
pub(crate) const CTX_IRQP_PTR_OFF: i32 = 32;
pub(crate) const CTX_CUR_ENTRY_OFF: i32 = 40;
pub(crate) const CTX_CUR_PTR_OFF: i32 = 48;
pub(crate) const CTX_CUR_ENTRY_PTR_OFF: i32 = 56;
pub(crate) const CTX_CUR_SLOT_PTR_OFF: i32 = 64;
pub(crate) const CTX_SLOT_REF_PTR_OFF: i32 = 72;
pub(crate) const CTX_CPU_GUEST_ADDR_OFF: i32 = 80;
pub(crate) const CTX_PENDING_LINK_OFF: i32 = 88;
pub(crate) const CTX_MEM0_PTR_OFF: i32 = 96;
pub(crate) const CTX_MEM0_SAFE_LIMIT_OFF: i32 = 104;
pub(crate) const CTX_TLB_R_PTR_OFF: i32 = 112;
pub(crate) const CTX_TLB_W_PTR_OFF: i32 = 120;
pub(crate) const CTX_CUR_FN_OFF: i32 = 128;
pub(crate) const CTX_RAS_TOP_OFF: i32 = 136;
pub(crate) const CTX_RAS_DEPTH_OFF: i32 = 140;
pub(crate) const CTX_RAS_OFF: i32 = 144;
pub(crate) const CTX_CPU_PTR_OFF: i32 = 272;
pub(crate) const CTX_TLB_X_PTR_OFF: i32 = 280;
pub(crate) const CTX_XTLB_SET_MASK_OFF: i32 = 288;
pub(crate) const CTX_BLOCK_OP_TGEN_OFF: i32 = 296;
pub(crate) const CTX_XTLB_STRIDE_GEN_OFF: i32 = 304;
pub(crate) const CTX_SYSCALL_FAST_FN_OFF: i32 = 312;
pub(crate) const CTX_NATIVE_XFER_PTR_OFF: i32 = std::mem::offset_of!(NativeCtx, native_xfer_ptr) as i32;
pub(crate) const CTX_COLD_SW_PROBE_FN_OFF: i32 = std::mem::offset_of!(NativeCtx, cold_sw_probe_fn) as i32;
pub(crate) const CTX_COLD_SW_STRADDLE_FN_OFF: i32 = std::mem::offset_of!(NativeCtx, cold_sw_straddle_fn) as i32;
pub(crate) const CTX_COLD_RET0_OFF: i32 = std::mem::offset_of!(NativeCtx, cold_ret) as i32;
pub(crate) const CTX_COLD_RET1_OFF: i32 = CTX_COLD_RET0_OFF + 8;
pub(crate) const CTX_COLD_RET2_OFF: i32 = CTX_COLD_RET0_OFF + 16;

const _: () = {
    assert!(std::mem::size_of::<TailLink>() == 32);
    assert!(std::mem::offset_of!(NativeCtx, ras) == CTX_RAS_OFF as usize);
    assert!(std::mem::offset_of!(NativeCtx, cpu_ptr) == CTX_CPU_PTR_OFF as usize);
    assert!(std::mem::offset_of!(NativeCtx, tlb_x_ptr) == CTX_TLB_X_PTR_OFF as usize);
    assert!(std::mem::offset_of!(NativeCtx, xtlb_set_mask) == CTX_XTLB_SET_MASK_OFF as usize);
    assert!(std::mem::offset_of!(NativeCtx, block_op_tgen_off) == CTX_BLOCK_OP_TGEN_OFF as usize);
    assert!(std::mem::offset_of!(NativeCtx, xtlb_stride_gen) == CTX_XTLB_STRIDE_GEN_OFF as usize);
    assert!(std::mem::offset_of!(NativeCtx, syscall_fast_fn) == CTX_SYSCALL_FAST_FN_OFF as usize);
    assert!(std::mem::offset_of!(NativeCtx, native_xfer_ptr) == CTX_NATIVE_XFER_PTR_OFF as usize);
    assert!(CTX_NATIVE_XFER_PTR_OFF == 328);
    assert!(std::mem::offset_of!(NativeCtx, cold_sw_probe_fn) == CTX_COLD_SW_PROBE_FN_OFF as usize);
    assert!(CTX_COLD_SW_PROBE_FN_OFF == 336);
    assert!(std::mem::offset_of!(NativeCtx, cold_sw_straddle_fn) == CTX_COLD_SW_STRADDLE_FN_OFF as usize);
    assert!(CTX_COLD_SW_STRADDLE_FN_OFF == 344);
    assert!(std::mem::offset_of!(NativeCtx, cold_ret) == CTX_COLD_RET0_OFF as usize);
    assert!(CTX_COLD_RET0_OFF == 352);
};

/// Native compiled block entry point (compiled with `CallConv::Tail`):
/// `(ctx: *mut NativeCtx, jl_entry: i64, sp: i64, fp: i64, x0: i64, x1: i64) -> i64`
/// Must be invoked via `NativeJitCompiler::entry_trampoline` / `call_block`.
///
/// - `jl_entry` packs `((entry_m as u64) << 56) | (cur_jl & 0x00ff_ffff_ffff_ffff)`.
/// - `(sp, fp, x0, x1)` carry guest `X31`, `X29`, `X0`, `X1` directly in native
///   integer argument registers across `CallConv::Tail` hops with zero `x_ptr` traffic.
///
/// Returns `(jl_left << 8) | code`.
pub type NativeBlockFn =
    unsafe extern "C" fn(*mut NativeCtx, i64, i64, i64, i64, i64) -> i64;

/// Host `extern "C"` -> `CallConv::Tail` entry trampoline compiled once per
/// `NativeJitCompiler` so Rust enters the native tail-call graph with 100%
/// ABI-exact callee-save preservation on every OS/architecture.
pub type TailEntryTrampoline = unsafe extern "C" fn(NativeBlockFn, *mut NativeCtx, i64, u32) -> i64;


pub(crate) const JL_MASK: i64 = 0x00ff_ffff_ffff_ffff;


#[inline]
pub(crate) fn host_c_call_conv() -> CallConv {
    #[cfg(windows)]
    {
        CallConv::WindowsFastcall
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        CallConv::AppleAarch64
    }
    #[cfg(not(any(windows, all(target_os = "macos", target_arch = "aarch64"))))]
    {
        CallConv::SystemV
    }
}

pub(crate) fn host_syscall_fast_signature() -> Signature {
    let mut sig = Signature::new(host_c_call_conv());
    sig.params.push(AbiParam::new(types::I64)); // ctx: *mut NativeCtx
    sig.returns.push(AbiParam::new(types::I32)); // handled: i32 (0 = fallback, != 0 = done)
    sig
}

/// Exact signature of a Phase 2 native block/region function:
/// `(ctx_ptr: *mut NativeCtx, jl_entry: i64, sp: i64, fp: i64, x0: i64, x1: i64) -> i64`
pub fn native_block_signature(call_conv: CallConv) -> Signature {
    let mut sig = Signature::new(call_conv);
    sig.params.push(AbiParam::new(types::I64)); // arg0: ctx_ptr
    sig.params.push(AbiParam::new(types::I64)); // arg1: jl_entry = (entry_m << 56) | cur_jl
    sig.params.push(AbiParam::new(types::I64)); // arg2: sp (guest X31)
    sig.params.push(AbiParam::new(types::I64)); // arg3: fp (guest X29)
    sig.params.push(AbiParam::new(types::I64)); // arg4: x0 (guest X0)
    sig.params.push(AbiParam::new(types::I64)); // arg5: x1 (guest X1)
    sig.returns.push(AbiParam::new(types::I64)); // (jl_left << 8) | code
    sig
}


pub(crate) fn compile_tail_entry_trampoline(
    isa: &dyn TargetIsa,
    ctx: &mut Context,
    ctrl: &mut ControlPlane,
    arena: &mut NativeCodeArena,
) -> Result<TailEntryTrampoline, WireError> {
    let mut sig = Signature::new(isa.default_call_conv());
    sig.params.push(AbiParam::new(types::I64)); // target: NativeBlockFn (CallConv::Tail)
    sig.params.push(AbiParam::new(types::I64)); // ctx: *mut NativeCtx
    sig.params.push(AbiParam::new(types::I64)); // jl: i64
    sig.params.push(AbiParam::new(types::I32)); // entry_m: u32
    sig.returns.push(AbiParam::new(types::I64)); // (jl_left << 8) | code

    let mut func = Function::with_name_signature(UserFuncName::user(0, u32::MAX), sig);
    let tail_sig = func.import_signature(native_block_signature(CallConv::Tail));
    let entry = func.dfg.make_block();
    func.layout.append_block(entry);
    let target = func.dfg.append_block_param(entry, types::I64);
    let ctx_ptr = func.dfg.append_block_param(entry, types::I64);
    let jl = func.dfg.append_block_param(entry, types::I64);
    let entry_m = func.dfg.append_block_param(entry, types::I32);

    let mut pos = FuncCursor::new(&mut func).at_bottom(entry);
    let trusted_mem = MemFlagsData::trusted();
    let x_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_X_PTR_OFF);
    let sp = pos.ins().load(types::I64, trusted_mem, x_ptr, 31 * 8);
    let fp = pos.ins().load(types::I64, trusted_mem, x_ptr, 29 * 8);
    let x0 = pos.ins().load(types::I64, trusted_mem, x_ptr, 0);
    let x1 = pos.ins().load(types::I64, trusted_mem, x_ptr, 8);
    let c255 = pos.ins().iconst(types::I32, 255);
    let em_clamped = pos.ins().umin(entry_m, c255);
    let em64 = pos.ins().uextend(types::I64, em_clamped);
    let em_hi = pos.ins().ishl_imm_u(em64, 56);
    let zero64 = pos.ins().iconst(types::I64, 0);
    let jl_nonneg = pos.ins().smax(jl, zero64);
    let jl_lo = pos.ins().band_imm_s(jl_nonneg, JL_MASK);
    let jl_entry = pos.ins().bor(em_hi, jl_lo);
    let call = pos
        .ins()
        .call_indirect(tail_sig, target, &[ctx_ptr, jl_entry, sp, fp, x0, x1]);
    let res = pos.func.dfg.inst_results(call)[0];
    pos.ins().return_(&[res]);

    ctx.clear();
    ctx.func = func;
    let compiled = ctx
        .compile(isa, ctrl)
        .map_err(|e| WireError::CodegenError(format!("tail trampoline: {e:?}")))?;
    let raw = arena.emit_sealed_trampoline(compiled.code_buffer())?;
    Ok(unsafe { std::mem::transmute::<*const u8, TailEntryTrampoline>(raw) })
}

/// Deduplicated `Signature` import helper on a Cranelift `Function`.
#[inline]
pub(crate) fn get_or_import_signature(func: &mut Function, sig: Signature) -> SigRef {
    for (sig_ref, existing) in func.dfg.signatures.iter() {
        if existing == &sig {
            return sig_ref;
        }
    }
    func.import_signature(sig)
}

/// Signature of the `CallConv::PreserveAll` outlined cold SW D-TLB probe helper:
/// `(ctx_ptr: I64, va: I64, packed_meta: I64) -> ()`.
/// Cranelift's `PreserveAll` ABI forbids direct register returns (`NO_CLOBBERS`
/// preserves every caller register), so results are written to `ctx.cold_ret[0..2]`
/// (`cold_base`, `ok`).
pub(crate) fn cold_sw_probe_signature() -> Signature {
    let mut sig = Signature::new(CallConv::PreserveAll);
    sig.params.push(AbiParam::new(types::I64)); // ctx_ptr
    sig.params.push(AbiParam::new(types::I64)); // va
    sig.params.push(AbiParam::new(types::I64)); // packed_meta
    sig
}

/// Pack metadata for `cold_sw_probe_fn`:
/// - bits 0..15: `check_size` (`1..=4096`)
/// - bits 16..19: `req_mask`
/// - bit 20: `require_aligned`
/// - bit 21: `is_mem32`
/// - bit 22: `full_page`
#[inline]
pub(crate) const fn pack_cold_sw_probe_meta(
    check_size: u64,
    req_mask: i64,
    require_aligned: bool,
    is_mem32: bool,
    full_page: bool,
) -> i64 {
    ((check_size & 0xffff)
        | (((req_mask as u64) & 0xf) << 16)
        | ((require_aligned as u64) << 20)
        | ((is_mem32 as u64) << 21)
        | ((full_page as u64) << 22)) as i64
}

/// Signature of the `CallConv::PreserveAll` outlined cold SW D-TLB 2-page straddle helper:
/// `(ctx_ptr: I64, va: I64, packed_meta: I64) -> ()`.
/// Results are written to `ctx.cold_ret[0..3]` (`p0_base`, `p1_base`, `rem_in_p0`);
/// `rem_in_p0 == 0` signals miss -> handback.
pub(crate) fn cold_sw_straddle_signature() -> Signature {
    let mut sig = Signature::new(CallConv::PreserveAll);
    sig.params.push(AbiParam::new(types::I64)); // ctx_ptr
    sig.params.push(AbiParam::new(types::I64)); // va
    sig.params.push(AbiParam::new(types::I64)); // packed_meta
    sig
}

/// Pack metadata for `cold_sw_straddle_fn`:
/// - bits 0..15: `span` (`2..=1024`)
/// - bits 16..23: `req_align`
/// - bit 24: `member_aligned`
/// - bit 25: `is_write`
/// - bit 26: `is_mem32`
#[inline]
pub(crate) const fn pack_cold_sw_straddle_meta(
    span: u64,
    req_align: u8,
    member_aligned: bool,
    is_write: bool,
    is_mem32: bool,
) -> i64 {
    ((span & 0xffff)
        | ((req_align as u64) << 16)
        | ((member_aligned as u64) << 24)
        | ((is_write as u64) << 25)
        | ((is_mem32 as u64) << 26)) as i64
}

/// Precompile the `CallConv::PreserveAll` cold SW D-TLB fallback helper once
/// per `NativeJitCompiler` into `NativeCodeArena`.
pub(crate) fn compile_cold_sw_probe_helper(
    isa: &dyn TargetIsa,
    ctx: &mut Context,
    ctrl: &mut ControlPlane,
    arena: &mut NativeCodeArena,
) -> Result<usize, WireError> {
    let mut func = Function::with_name_signature(
        UserFuncName::user(0, u32::MAX - 1),
        cold_sw_probe_signature(),
    );
    let entry = func.dfg.make_block();
    let probe_blk = func.dfg.make_block();
    let fail_blk = func.dfg.make_block();
    func.layout.append_block(entry);
    func.layout.append_block(probe_blk);
    func.layout.append_block(fail_blk);
    let ctx_ptr = func.dfg.append_block_param(entry, types::I64);
    let va = func.dfg.append_block_param(entry, types::I64);
    let packed_meta = func.dfg.append_block_param(entry, types::I64);

    let trusted_mem = MemFlagsData::trusted();
    let mut pos = FuncCursor::new(&mut func).at_bottom(entry);

    let check_size = pos.ins().band_imm_s(packed_meta, 0xffff);
    let is_write_bit = pos.ins().band_imm_s(packed_meta, 2 << 16);
    let is_write = pos.ins().icmp_imm_s(IntCC::NotEqual, is_write_bit, 0);
    let req_align_bit = pos.ins().band_imm_s(packed_meta, 1 << 20);
    let require_aligned = pos.ins().icmp_imm_s(IntCC::NotEqual, req_align_bit, 0);
    let mem32_bit = pos.ins().band_imm_s(packed_meta, 1 << 21);
    let is_mem32 = pos.ins().icmp_imm_s(IntCC::NotEqual, mem32_bit, 0);
    let full_page_bit = pos.ins().band_imm_s(packed_meta, 1 << 22);
    let full_page = pos.ins().icmp_imm_s(IntCC::NotEqual, full_page_bit, 0);

    let off_r = pos.ins().iconst(types::I64, CTX_TLB_R_PTR_OFF as i64);
    let off_w = pos.ins().iconst(types::I64, CTX_TLB_W_PTR_OFF as i64);
    let tlb_off = pos.ins().select(is_write, off_w, off_r);
    let tlb_slot_ptr = pos.ins().iadd(ctx_ptr, tlb_off);
    let tlb_ptr = pos.ins().load(types::I64, trusted_mem, tlb_slot_ptr, 0);

    let null_tlb = pos.ins().icmp_imm_s(IntCC::Equal, tlb_ptr, 0);
    let sz_m1 = pos.ins().iadd_imm_s(check_size, -1);
    let mis = pos.ins().band(va, sz_m1);
    let mis_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, mis, 0);
    let page_off = pos.ins().band_imm_s(va, 0xfff);
    let k4096 = pos.ins().iconst(types::I64, 4096);
    let max_off = pos.ins().isub(k4096, check_size);
    let straddle = pos.ins().icmp(IntCC::UnsignedGreaterThan, page_off, max_off);
    let sz_fail = pos.ins().select(require_aligned, mis_nz, straddle);
    let early_fail = pos.ins().bor(null_tlb, sz_fail);
    pos.ins().brif(early_fail, fail_blk, &[], probe_blk, &[]);

    pos.goto_bottom(probe_blk);
    let lo = pos.ins().ushr_imm_u(va, 8);
    let hi_raw = pos.ins().ushr_imm_u(va, 15);
    let hi = pos.ins().band_imm_s(hi_raw, 0x3f000);
    let xored = pos.ins().bxor(lo, hi);
    let byte_off = pos.ins().band_imm_s(xored, 0x3fff0);
    let entry_ptr = pos.ins().iadd(tlb_ptr, byte_off);

    let tag = pos.ins().load(types::I64, trusted_mem, entry_ptr, 0);
    let vpn = pos.ins().ushr_imm_u(va, 12);
    let tag_miss = pos.ins().icmp(IntCC::NotEqual, tag, vpn);

    let mem0_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_PTR_OFF);
    let mem0_safe_limit = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_SAFE_LIMIT_OFF);

    let add64 = pos.ins().load(types::I64, trusted_mem, entry_ptr, 8);
    let page_va = pos.ins().band_imm_s(va, !0xfffi64);
    let addr_in = pos.ins().select(full_page, page_va, va);
    let raw_off = pos.ins().iadd(add64, addr_in);
    let off32 = pos.ins().band_imm_s(raw_off, 0xffff_ffff);
    let host_off = pos.ins().select(is_mem32, off32, raw_off);

    let zero64 = pos.ins().iconst(types::I64, 0);
    let k4079 = pos.ins().iconst(types::I64, 4079);
    let has_4k = pos
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, mem0_safe_limit, 4080);
    let sub4079 = pos.ins().isub(mem0_safe_limit, k4079);
    let mem0_page_excl = pos.ins().select(has_4k, sub4079, zero64);
    let oob_full = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, host_off, mem0_page_excl);

    let gt16 = pos.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, check_size, 16);
    let sz_sub16 = pos.ins().iadd_imm_s(check_size, -16);
    let extra = pos.ins().select(gt16, sz_sub16, zero64);
    let too_small = pos
        .ins()
        .icmp(IntCC::UnsignedLessThan, mem0_safe_limit, extra);
    let max_host_off = pos.ins().isub(mem0_safe_limit, extra);
    let past_end = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThan, host_off, max_host_off);
    let oob_norm = pos.ins().bor(too_small, past_end);

    let oob = pos.ins().select(full_page, oob_full, oob_norm);
    let sw_fail = pos.ins().bor(tag_miss, oob);
    let ok = pos.ins().icmp_imm_s(IntCC::Equal, sw_fail, 0);

    let host_addr = pos.ins().iadd(mem0_ptr, host_off);
    let cold_base = pos.ins().isub(host_addr, addr_in);
    let ret_base = pos.ins().select(ok, cold_base, zero64);
    let ok64 = pos.ins().uextend(types::I64, ok);
    pos.ins()
        .store(trusted_mem, ret_base, ctx_ptr, CTX_COLD_RET0_OFF);
    pos.ins()
        .store(trusted_mem, ok64, ctx_ptr, CTX_COLD_RET1_OFF);
    pos.ins().return_(&[]);

    pos.goto_bottom(fail_blk);
    let z64 = pos.ins().iconst(types::I64, 0);
    pos.ins()
        .store(trusted_mem, z64, ctx_ptr, CTX_COLD_RET0_OFF);
    pos.ins()
        .store(trusted_mem, z64, ctx_ptr, CTX_COLD_RET1_OFF);
    pos.ins().return_(&[]);

    ctx.clear();
    ctx.func = func;
    let compiled = ctx
        .compile(isa, ctrl)
        .map_err(|e| WireError::CodegenError(format!("cold_sw_probe_fn: {e:?}")))?;
    let raw = arena.emit_sealed_trampoline(compiled.code_buffer())?;
    Ok(raw as usize)
}

/// Precompile the `CallConv::PreserveAll` cold SW D-TLB 2-page straddle helper
/// once per `NativeJitCompiler` into `NativeCodeArena`.
pub(crate) fn compile_cold_sw_straddle_helper(
    isa: &dyn TargetIsa,
    ctx: &mut Context,
    ctrl: &mut ControlPlane,
    arena: &mut NativeCodeArena,
) -> Result<usize, WireError> {
    let mut func = Function::with_name_signature(
        UserFuncName::user(0, u32::MAX - 2),
        cold_sw_straddle_signature(),
    );
    let entry = func.dfg.make_block();
    let probe_blk = func.dfg.make_block();
    let fail_blk = func.dfg.make_block();
    func.layout.append_block(entry);
    func.layout.append_block(probe_blk);
    func.layout.append_block(fail_blk);
    let ctx_ptr = func.dfg.append_block_param(entry, types::I64);
    let va = func.dfg.append_block_param(entry, types::I64);
    let packed_meta = func.dfg.append_block_param(entry, types::I64);

    let trusted_mem = MemFlagsData::trusted();
    let mut pos = FuncCursor::new(&mut func).at_bottom(entry);

    let span = pos.ins().band_imm_s(packed_meta, 0xffff);
    let req_align_raw = pos.ins().ushr_imm_u(packed_meta, 16);
    let req_align = pos.ins().band_imm_s(req_align_raw, 0xff);
    let ma_bit = pos.ins().band_imm_s(packed_meta, 1 << 24);
    let member_aligned = pos.ins().icmp_imm_s(IntCC::NotEqual, ma_bit, 0);
    let wr_bit = pos.ins().band_imm_s(packed_meta, 1 << 25);
    let is_write = pos.ins().icmp_imm_s(IntCC::NotEqual, wr_bit, 0);
    let m32_bit = pos.ins().band_imm_s(packed_meta, 1 << 26);
    let is_mem32 = pos.ins().icmp_imm_s(IntCC::NotEqual, m32_bit, 0);

    let off_r = pos.ins().iconst(types::I64, CTX_TLB_R_PTR_OFF as i64);
    let off_w = pos.ins().iconst(types::I64, CTX_TLB_W_PTR_OFF as i64);
    let tlb_off = pos.ins().select(is_write, off_w, off_r);
    let tlb_slot_ptr = pos.ins().iadd(ctx_ptr, tlb_off);
    let tlb_ptr = pos.ins().load(types::I64, trusted_mem, tlb_slot_ptr, 0);
    let null_tlb = pos.ins().icmp_imm_s(IntCC::Equal, tlb_ptr, 0);
    pos.ins().brif(null_tlb, fail_blk, &[], probe_blk, &[]);

    pos.goto_bottom(probe_blk);
    // Page-0 TLB lookup
    let lo0 = pos.ins().ushr_imm_u(va, 8);
    let hi0_raw = pos.ins().ushr_imm_u(va, 15);
    let hi0 = pos.ins().band_imm_s(hi0_raw, 0x3f000);
    let xored0 = pos.ins().bxor(lo0, hi0);
    let byte_off0 = pos.ins().band_imm_s(xored0, 0x3fff0);
    let entry0 = pos.ins().iadd(tlb_ptr, byte_off0);
    let tag0 = pos.ins().load(types::I64, trusted_mem, entry0, 0);

    let start_vpn = pos.ins().ushr_imm_u(va, 12);
    let tag0_miss = pos.ins().icmp(IntCC::NotEqual, tag0, start_vpn);
    let span_m1 = pos.ins().iadd_imm_s(span, -1);
    let end_va = pos.ins().iadd(va, span_m1);
    let end_vpn = pos.ins().ushr_imm_u(end_va, 12);
    let next_vpn = pos.ins().iadd_imm_s(start_vpn, 1);
    let adj_fail = pos.ins().icmp(IntCC::NotEqual, end_vpn, next_vpn);

    // Page-1 TLB lookup
    let lo1 = pos.ins().ushr_imm_u(end_va, 8);
    let hi1_raw = pos.ins().ushr_imm_u(end_va, 15);
    let hi1 = pos.ins().band_imm_s(hi1_raw, 0x3f000);
    let xored1 = pos.ins().bxor(lo1, hi1);
    let byte_off1 = pos.ins().band_imm_s(xored1, 0x3fff0);
    let entry1 = pos.ins().iadd(tlb_ptr, byte_off1);
    let tag1 = pos.ins().load(types::I64, trusted_mem, entry1, 0);
    let tag1_miss = pos.ins().icmp(IntCC::NotEqual, tag1, end_vpn);

    // Host page offsets & contiguity comparison
    let page0_va = pos.ins().band_imm_s(va, !0xfffi64);
    let page1_va = pos.ins().iadd_imm_s(page0_va, 4096);
    let add0_64 = pos.ins().load(types::I64, trusted_mem, entry0, 8);
    let add1_64 = pos.ins().load(types::I64, trusted_mem, entry1, 8);
    let add0_32 = pos.ins().band_imm_s(add0_64, 0xffff_ffff);
    let add1_32 = pos.ins().band_imm_s(add1_64, 0xffff_ffff);
    let add0_eff = pos.ins().select(is_mem32, add0_32, add0_64);
    let add1_eff = pos.ins().select(is_mem32, add1_32, add1_64);

    let p0_raw = pos.ins().iadd(add0_64, page0_va);
    let p1_raw = pos.ins().iadd(add1_64, page1_va);
    let p0_32 = pos.ins().band_imm_s(p0_raw, 0xffff_ffff);
    let p1_32 = pos.ins().band_imm_s(p1_raw, 0xffff_ffff);
    let page0_host_off = pos.ins().select(is_mem32, p0_32, p0_raw);
    let page1_host_off = pos.ins().select(is_mem32, p1_32, p1_raw);

    let mem0_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_PTR_OFF);
    let mem0_safe_limit = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_SAFE_LIMIT_OFF);

    let zero64 = pos.ins().iconst(types::I64, 0);
    let k4079 = pos.ins().iconst(types::I64, 4079);
    let has_4k = pos
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, mem0_safe_limit, 4080);
    let sub4079 = pos.ins().isub(mem0_safe_limit, k4079);
    let page_excl = pos.ins().select(has_4k, sub4079, zero64);

    let oob0 = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, page0_host_off, page_excl);
    let oob1 = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, page1_host_off, page_excl);

    let add_ne = pos.ins().icmp(IntCC::NotEqual, add0_eff, add1_eff);
    let has_align = pos.ins().icmp_imm_s(IntCC::UnsignedGreaterThan, req_align, 1);
    let align_m1 = pos.ins().iadd_imm_s(req_align, -1);
    let align_mask = pos.ins().select(has_align, align_m1, zero64);
    let mis = pos.ins().band(va, align_mask);
    let is_mis = pos.ins().icmp_imm_s(IntCC::NotEqual, mis, 0);
    let ma_fail = pos.ins().band(is_mis, add_ne);
    let align_fail = pos.ins().select(member_aligned, ma_fail, add_ne);

    let f0 = pos.ins().bor(tag0_miss, adj_fail);
    let f1 = pos.ins().bor(tag1_miss, align_fail);
    let f2 = pos.ins().bor(oob0, oob1);
    let f01 = pos.ins().bor(f0, f1);
    let cold_fail = pos.ins().bor(f01, f2);
    let ok = pos.ins().icmp_imm_s(IntCC::Equal, cold_fail, 0);

    let k4096 = pos.ins().iconst(types::I64, 4096);
    let va_page_off = pos.ins().band_imm_s(va, 0xfff);
    let rem_in_p0 = pos.ins().isub(k4096, va_page_off);
    let p0_host_off = pos.ins().iadd(page0_host_off, va_page_off);
    let p0_cold = pos.ins().iadd(mem0_ptr, p0_host_off);
    let p1_page_ptr = pos.ins().iadd(mem0_ptr, page1_host_off);
    let p1_cold = pos.ins().isub(p1_page_ptr, rem_in_p0);

    let ret_p0 = pos.ins().select(ok, p0_cold, zero64);
    let ret_p1 = pos.ins().select(ok, p1_cold, zero64);
    let ret_rem = pos.ins().select(ok, rem_in_p0, zero64);
    pos.ins()
        .store(trusted_mem, ret_p0, ctx_ptr, CTX_COLD_RET0_OFF);
    pos.ins()
        .store(trusted_mem, ret_p1, ctx_ptr, CTX_COLD_RET1_OFF);
    pos.ins()
        .store(trusted_mem, ret_rem, ctx_ptr, CTX_COLD_RET2_OFF);
    pos.ins().return_(&[]);

    pos.goto_bottom(fail_blk);
    let z64 = pos.ins().iconst(types::I64, 0);
    pos.ins()
        .store(trusted_mem, z64, ctx_ptr, CTX_COLD_RET0_OFF);
    pos.ins()
        .store(trusted_mem, z64, ctx_ptr, CTX_COLD_RET1_OFF);
    pos.ins()
        .store(trusted_mem, z64, ctx_ptr, CTX_COLD_RET2_OFF);
    pos.ins().return_(&[]);

    ctx.clear();
    ctx.func = func;
    let compiled = ctx
        .compile(isa, ctrl)
        .map_err(|e| WireError::CodegenError(format!("cold_sw_straddle_fn: {e:?}")))?;
    let raw = arena.emit_sealed_trampoline(compiled.code_buffer())?;
    Ok(raw as usize)
}

