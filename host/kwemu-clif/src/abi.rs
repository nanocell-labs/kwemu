// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Native runtime ABI: `NativeCtx`, struct field offsets, exit codes, and `CallConv::Tail` signatures.

use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::{
    AbiParam, Function, InstBuilder, MemFlagsData, Signature, UserFuncName, types,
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
pub(crate) const CODE_SIDE: i64 = 128;

pub(crate) const TL_TARGET_FN_OFF: i32 = 0;
pub(crate) const TL_TARGET_PC_OFF: i32 = 8;
pub(crate) const TL_ENTRY_NINSN_OFF: i32 = 16;
pub(crate) const TL_SLOT_WORD_OFF: i32 = 24;

/// Number of entries in the per-vCPU direct-mapped `native_xfer` table probed
/// inline on megamorphic `SharedPicExit` misses.
pub const NATIVE_XFER_LEN: usize = 2048;
pub const NATIVE_XFER_MASK: usize = NATIVE_XFER_LEN - 1;

/// Direct-mapped hash index into the per-vCPU `native_xfer` table.
#[inline]
pub const fn native_xfer_idx(pc: u64) -> usize {
    (((pc >> 2) ^ (pc >> 13)) as usize) & NATIVE_XFER_MASK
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
    pub native_xfer_ptr: *const TailLink,          // offset 328: per-vCPU 2048-entry `native_xfer` cache or null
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
        }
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

