// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! CLIF function and v2 multi-block region builders, block body lowering,
//! integer/flag/NZCV/bitfield/safe-div helpers, and self-loop back-edge lowering.

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::condcodes::{CondCode, FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, BlockArg, BlockCall, DataFlowGraph, Endianness, Function, InstBuilder,
    InstructionData, JumpTableData, MemFlagsData, Opcode, SigRef, Type, UserFuncName, Value,
    ValueDef, types,
};
use cranelift_codegen::isa::CallConv;
use std::collections::HashMap;

use crate::abi::{
    CODE_DONE, CODE_DONE_SIDE, CODE_DONE_STOP, CTX_GUEST_VA_OFF, CTX_HW_PERM_OFF,
    CTX_HW_VA_LIMIT_OFF, CTX_IRQP_PTR_OFF, CTX_MEM0_PTR_OFF, CTX_MEM0_SAFE_LIMIT_OFF,
    CTX_TLB_R_PTR_OFF, CTX_TLB_W_PTR_OFF, CTX_X_PTR_OFF, JL_MASK, SLOT_NZCV_OFF, SLOT_PC_OFF,
    SLOT_V0_OFF, host_syscall_fast_signature, native_block_signature,
};
use crate::arena::{TailLinkBump, TailLinkPool, TailLinkSource};
use crate::exit::{
    CurTag, MemberFlow, PcRelEmitter, PcRelScratch, RegionMemberFlow, RegionTrampolines,
    SharedHandback, SharedIndirectRef, SharedStopExit, TailExitCtx, emit_host_done_pc_val,
    emit_indirect_bsearch, emit_indirect_exit, emit_jump_to_region_member, emit_non_ro_is_stale,
    emit_non_ro_stale_check, emit_return_code, emit_shared_ras_and_pic_exits,
    emit_single_branch_handback, emit_static_exit, emit_store_cur_tag, emit_store_cur_tag_imm,
    emit_svc_exit, emit_tail_link_exit, emit_v1_store_cur_neg1_if_nonnull,
    prepare_region_member_jump,
};
use crate::lower_fp::{
    emit_fp_exact_add_sub, emit_fp_exact_div, emit_fp_exact_fcmp, emit_fp_exact_fcvt,
    emit_fp_exact_fcvt_from_int, emit_fp_exact_fcvt_to_int, emit_fp_exact_fma, emit_fp_exact_mul,
    emit_fp_exact_sqrt,
};
use crate::lower_simd::{
    bitcast_v, emit_vec_across, emit_vec_clz, emit_vec_fp_bin, emit_vec_fp_fma, emit_vec_fp_un,
    emit_vec_pmul8, emit_vec_qbin, emit_vec_qnarrow, emit_vec_qun, emit_vec_sha256,
    emit_vec_shl_reg, emit_vec_widen, emit_vzero_hi, v_elem_ty, vconst_bytes, vconst_splat_elem,
    vconst_u64x2, vshuffle_bytes,
};
use crate::mmu::{
    ColdSwFallback, MemAccessCtx, PendingTrapRecorder, emit_aligned_hw_perm_guard,
    emit_hw_mmu_guard_page_guard, emit_hw_perm_guard, emit_planned_mem_guard, emit_sw_dtlb_access,
    emit_sw_dtlb_translate,
};
use crate::plan::{
    FlagRhs, GuardPlan, GuardScratch, LazyFlag, MAX_SW_LOOP_SLOTS, MemberGuardBuf,
    PAGE_BASE_SENTINEL, PASSTHROUGH_X_SLOTS, PageCacheState, PassthroughRegs, PromotedPlan,
    PromotedState, RegionPageParams, SmallBlockArgs, SmallRetTargets, SwDirCache, SwLoopSlotKey,
    analyze_affine_addrs_into, analyze_self_loop_iv_plan, collect_self_loop_window_insts,
    compute_v2_fwd_budget_plan, compute_v2_in_region_ret_targets, count_sw_dtlb_mem_ops,
    eval_iv_addr_expr, find_v2_loop_members, is_passthrough_x, is_sp_fp_base, plan_hw_perm_guards_into,
    plan_sw_dtlb_guards_into, plan_v2_sw_loop_slots, scan_sw_dtlb_rw,
};
use crate::wire::{
    DecodedRegionV2, DecodedWire, IrCmp, IrOp, IrTy, MEM_PAIR_HI, MEM_PAIR_LO, MEM_SIGNED,
    MEM_SZ_MASK, MEM_W32_MASK, NO_VAL, RegionHeaderV2, WireError, WireHeader, WireInst,
    decode_and_verify, decode_and_verify_v2, host_has_fma, is_exact_fp_op,
};

/// Codegen options for `build_clif_function_with_opts` / `build_clif_region_v2_with_opts`.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuildOpts {
    pub full_hw_perm: bool,
    pub va_limit_is_4gib: bool,
    pub sw_same_base_cache: bool,
    pub inline_cold_sw_probe: bool,
    /// Enable Hardware Guard Page + `SIGBUS`/`SIGSEGV` Trap Table zero-check
    /// loads/stores when the wire header sets `FLAG_HW_MMU | FLAG_HW_MMU_GUARD_PAGE`,
    /// `va_limit_is_4gib` is true, and the host supports the trap table runtime.
    pub hw_mmu_guard_page: bool,
}

/// Per-member temporary scratch buffers reused across every member and every
/// compilation to avoid repeated heap allocations in `emit_member_body`.
#[derive(Default)]
pub(crate) struct MemberScratch {
    pub(crate) vals: Vec<Option<Value>>,
    pub(crate) const_vals: Vec<Option<u64>>,
    pub(crate) bool_vals: Vec<Option<Value>>,
    pub(crate) affine_vals: Vec<Option<(u16, i64)>>,
    pub(crate) flags_repr: Vec<Option<LazyFlag>>,
    pub(crate) deferred_sets: Vec<(u8, Value)>,
    pub(crate) coalesced_bases: Vec<Option<(Value, Option<Value>)>>,
    pub(crate) sw_coalesced_bases: Vec<Option<(Value, Value, Value)>>,
    pub(crate) sw_counts: Vec<((bool, u16), usize)>,
    pub(crate) bitset_skip: Vec<bool>,
    pub(crate) bitset_roots: Vec<Option<BitsetMatch>>,
    pub(crate) use_counts: Vec<u16>,
    pub(crate) k_vals: Vec<Option<u64>>,
    pub(crate) verified_u32_bases: Vec<(u16, Value)>,
}

#[derive(Clone, Copy)]
pub(crate) struct BitsetMatch {
    pub(crate) base_idx: u16,
    pub(crate) w32: bool,
    pub(crate) min_u: u64,
    pub(crate) max_u: u64,
    pub(crate) mask: u64,
    pub(crate) invert_ne: bool,
}

/// Reusable per-compiler scratch storage for `build_clif_function_inner` and
/// `build_clif_region_v2_inner`. Owned by `NativeJitCompiler` and
/// `SpeedRecompiler` so repeated compilations retain backing `Vec`/`HashMap`
/// capacities and allocate near-zero heap memory.
#[derive(Default)]
pub(crate) struct BuilderScratch {
    pub(crate) member: MemberScratch,
    pub(crate) guard_scratch: GuardScratch,
    pub(crate) pc_rel: PcRelScratch,
    pub(crate) pc_to_member: HashMap<u64, usize>,
    pub(crate) sorted_targets_delta: Vec<(i64, usize)>,
    pub(crate) sorted_rel_targets: Vec<(u64, usize)>,
    pub(crate) member_start_pcs: Vec<u64>,
    pub(crate) member_n_insns: Vec<u16>,
    pub(crate) member_ret_targets: Vec<SmallRetTargets>,
    pub(crate) member_bodies: Vec<cranelift_codegen::ir::Block>,
    pub(crate) member_jls: Vec<Value>,
    pub(crate) member_regs: Vec<([Option<Value>; 36], [Option<Value>; 32])>,
    pub(crate) member_page_params: Vec<RegionPageParams>,
    pub(crate) member_masks: Vec<Option<Value>>,
    pub(crate) member_guards: Vec<MemberGuardBuf>,
    pub(crate) trampolines: RegionTrampolines,
    pub(crate) init_args: SmallBlockArgs,
    pub(crate) jump_args: SmallBlockArgs,
    pub(crate) pending_traps: PendingTrapRecorder,
}

/// Reset `func` in place (retaining internal Cranelift `dfg`/`layout`/`signature`
/// backing buffer capacities) to a fresh Phase 2 native block function.
#[inline]
pub(crate) fn reset_function_for_native_block(
    func: &mut Function,
    func_index: u32,
    call_conv: CallConv,
) {
    func.clear();
    func.name = UserFuncName::user(0, func_index);
    func.signature.clear(call_conv);
    func.signature.params.push(AbiParam::new(types::I64)); // arg0: ctx_ptr
    func.signature.params.push(AbiParam::new(types::I64)); // arg1: jl_entry
    func.signature.params.push(AbiParam::new(types::I64)); // arg2: sp (guest X31)
    func.signature.params.push(AbiParam::new(types::I64)); // arg3: fp (guest X29)
    func.signature.params.push(AbiParam::new(types::I64)); // arg4: x0 (guest X0)
    func.signature.params.push(AbiParam::new(types::I64)); // arg5: x1 (guest X1)
    func.signature.returns.push(AbiParam::new(types::I64)); // (jl_left << 8) | code
}


pub(crate) fn count_needed_links_v1(wire: &DecodedWire) -> usize {
    let ro_sealed = wire.header.ro_sealed();
    let fp_exact = wire.header.is_fp_exact();
    let mut n = 0usize;
    let mut terminated = false;
    for wi in &wire.insts {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        match wi.op {
            IrOp::SideExit => {
                n += 1;
            }
            IrOp::Fma | IrOp::VfpFma if fp_exact && wi.fl_side_fx() && !host_has_fma() => {
                terminated = true;
                break;
            }
            IrOp::TermGoto => {
                if !wi.fl_sub() {
                    if ro_sealed && wi.fl_w32() {
                        n += 1;
                    }
                    n += 1;
                }
                terminated = true;
                break;
            }
            IrOp::TermCond => {
                n += if wi.fl_sub() { 1 } else { 2 };
                terminated = true;
                break;
            }
            IrOp::TermIndirect => {
                if ro_sealed && wi.fl_w32() {
                    n += 1;
                }
                n += 2;
                terminated = true;
                break;
            }
            IrOp::TermSvc => {
                n += 1;
                terminated = true;
                break;
            }
            _ => {}
        }
    }
    if !terminated && !wire.header.partial_handback() {
        n += 1;
    }
    n
}

pub(crate) fn count_needed_links_v2(
    region: &DecodedRegionV2,
    pc_to_member: &HashMap<u64, usize>,
) -> usize {
    let ro_sealed = region.header.ro_sealed();
    let mut n = 0usize;
    for mem in &region.members {
        let fp_exact = mem.is_fp_exact();
        let mut terminated = false;
        for wi in &mem.insts {
            if wi.fl_dead() || wi.op == IrOp::Nop {
                continue;
            }
            match wi.op {
                IrOp::Fma | IrOp::VfpFma if fp_exact && wi.fl_side_fx() && !host_has_fma() => {
                    terminated = true;
                    break;
                }
                IrOp::SideExit => {
                    let tgt = mem.imms[wi.aux16 as usize];
                    if !pc_to_member.contains_key(&tgt) {
                        n += 1;
                    }
                }
                IrOp::TermGoto => {
                    let tgt = mem.imms[wi.aux16 as usize];
                    if !pc_to_member.contains_key(&tgt) {
                        n += 1;
                        if ro_sealed && wi.fl_w32() && !pc_to_member.contains_key(&mem.end_pc()) {
                            n += 1;
                        }
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermCond => {
                    let taken_pc = mem.imms[wi.aux16 as usize];
                    let fall_pc = mem.end_pc();
                    if !pc_to_member.contains_key(&taken_pc) {
                        n += 1;
                    }
                    if !pc_to_member.contains_key(&fall_pc) {
                        n += 1;
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermIndirect => {
                    if ro_sealed && wi.fl_w32() && !pc_to_member.contains_key(&mem.end_pc()) {
                        n += 1;
                    }
                    n += 2;
                    terminated = true;
                    break;
                }
                IrOp::TermSvc => {
                    if !pc_to_member.contains_key(&mem.end_pc()) {
                        n += 1;
                    }
                    terminated = true;
                    break;
                }
                _ => {}
            }
        }
        if !terminated && !mem.partial_handback() && !pc_to_member.contains_key(&mem.end_pc()) {
            n += 1;
        }
    }
    n
}

/// Build a Cranelift `Function` directly from a `KWIR` v1 byte stream.
pub fn build_clif_function(
    bytes: &[u8],
    func_index: u32,
    call_conv: CallConv,
) -> Result<(Function, WireHeader), WireError> {
    build_clif_function_with_opts(bytes, func_index, call_conv, BuildOpts::default(), None)
}

/// Build a Cranelift `Function` directly from a `KWIR` v1 byte stream with options.
pub fn build_clif_function_with_opts(
    bytes: &[u8],
    func_index: u32,
    call_conv: CallConv,
    opts: BuildOpts,
    tail_links: Option<&mut TailLinkPool>,
) -> Result<(Function, WireHeader), WireError> {
    let wire = decode_and_verify(bytes)?;
    let mut func = Function::new();
    let mut scratch = BuilderScratch::default();
    build_clif_function_inner(
        &wire,
        func_index,
        call_conv,
        opts,
        tail_links.map(TailLinkSource::Pool),
        None,
        &mut func,
        &mut scratch,
    )?;
    Ok((func, wire.header))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_clif_function_inner(
    wire: &DecodedWire,
    func_index: u32,
    call_conv: CallConv,
    opts: BuildOpts,
    mut tail_links: Option<TailLinkSource<'_>>,
    pc_rel_deltas: Option<&mut Vec<u64>>,
    func: &mut Function,
    scratch: &mut BuilderScratch,
) -> Result<(u32, u32), WireError> {
    let pc_relocatable = pc_rel_deltas.is_some() && wire.header.pic_pc();
    let mut pc_rel = PcRelEmitter::new(wire.header.pc_base, pc_relocatable, &mut scratch.pc_rel);
    reset_function_for_native_block(func, func_index, call_conv);
    let tail_sig_ref = if tail_links.is_some() {
        Some(func.import_signature(native_block_signature(CallConv::Tail)))
    } else {
        None
    };
    let has_any_svc = wire
        .insts
        .iter()
        .any(|w| !w.fl_dead() && w.op == IrOp::TermSvc);
    let syscall_sig_ref = if has_any_svc {
        Some(func.import_signature(host_syscall_fast_signature()))
    } else {
        None
    };

    let entry = func.dfg.make_block();
    func.layout.append_block(entry);
    let ctx_ptr = func.dfg.append_block_param(entry, types::I64);
    let jl_entry_param = func.dfg.append_block_param(entry, types::I64);
    let in_pt = PassthroughRegs::append_block_params(func, entry);
    let trusted_mem = MemFlagsData::trusted();
    let guest_mem = MemFlagsData::new().with_notrap();

    let mut pos = FuncCursor::new(func).at_bottom(entry);
    // Keep `x_ptr` load as the first instruction in `entry`.
    let x_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_X_PTR_OFF);
    let entry_jl = pos.ins().band_imm_s(jl_entry_param, JL_MASK);
    if scratch.member_guards.is_empty() {
        scratch.member_guards.push(MemberGuardBuf::default());
    }
    let mg0 = &mut scratch.member_guards[0];
    mg0.valid = false;
    let mut iv_plan = None;
    if wire.header.has_mem() {
        if wire.header.is_hw_mmu() || wire.header.is_self_loop() {
            plan_hw_perm_guards_into(
                &wire.imms,
                &wire.insts,
                false,
                &mut scratch.guard_scratch,
                &mut mg0.affine,
                &mut mg0.plans,
            );
            mg0.valid = true;
            if wire.header.is_self_loop() {
                iv_plan = analyze_self_loop_iv_plan(&wire.imms, &wire.insts, &mg0.plans);
            }
        }
        if !wire.header.is_hw_mmu() && iv_plan.is_none() {
            if wire.header.is_self_loop() {
                // Non-`ivPlan` SW D-TLB `v1 self_loop`s use loop-carried `LoopVpn`
                // (which caches the 4 KiB page across iterations and loads `mem0_ptr`/
                // `tlb_ptr` strictly inside its cold refill block via `sw_loop_all_cold`).
                // Keep all accesses `GuardPlan::Normal` so `LoopVpn` handles them!
                analyze_affine_addrs_into(&wire.imms, &wire.insts, &mut mg0.affine);
                mg0.plans.clear();
                mg0.plans.resize(wire.insts.len(), GuardPlan::Normal);
                mg0.valid = true;
            } else {
                plan_sw_dtlb_guards_into(
                    &wire.imms,
                    &wire.insts,
                    &mut scratch.guard_scratch,
                    &mut mg0.affine,
                    &mut mg0.plans,
                );
                mg0.valid = true;
            }
        }
    }

    let guard_page_active = opts.hw_mmu_guard_page
        && opts.va_limit_is_4gib
        && crate::trap::is_supported()
        && wire.header.has_mem()
        && wire.header.is_hw_mmu()
        && wire.header.hw_mmu_guard_page()
        && iv_plan.is_none();
    scratch.pending_traps.reset(guard_page_active);
    if guard_page_active {
        pos.func.collect_debug_info();
    }

    let window_insts: Vec<usize> = if !guard_page_active
        && wire.header.is_self_loop()
        && wire.header.is_hw_mmu()
        && iv_plan.is_none()
        && mg0.valid
    {
        collect_self_loop_window_insts(&wire.insts, &mg0.plans)
    } else {
        Vec::new()
    };

    let (use_sw_r_loop, use_sw_w_loop) = if wire.header.is_self_loop()
        && wire.header.has_mem()
        && !wire.header.is_hw_mmu()
        && iv_plan.is_none()
    {
        let (rc, wc) = count_sw_dtlb_mem_ops(&wire.insts);
        (rc >= 1, wc >= 1)
    } else {
        (false, false)
    };

    let sw_loop_all_cold = wire.header.is_self_loop()
        && !wire.header.is_hw_mmu()
        && (iv_plan.is_some()
            || ((use_sw_r_loop || use_sw_w_loop)
                && !wire.insts.iter().any(|w| {
                    !w.fl_dead()
                        && matches!(
                            w.op,
                            IrOp::AtomicLoad
                                | IrOp::AtomicStore
                                | IrOp::AtomicRmw
                                | IrOp::AtomicCas
                        )
                })));

    let hw_iv_all_cold = wire.header.is_self_loop()
        && wire.header.is_hw_mmu()
        && iv_plan.is_some();

    let mem_ctx = if wire.header.has_mem() {
        if wire.header.is_hw_mmu() {
            if hw_iv_all_cold {
                // Every `HwMmu` `ivPlan` probe loads `gva_ptr`/`perm_ptr`/`va_limit`
                // strictly inside its cold `probe_blk`, and every body access uses the
                // loop-carried per-site `eff_base` (`iv_sw_diffs`), saving 1..2 live
                // registers across the hot loop body!
                Some(MemAccessCtx::HwMmu {
                    ctx_ptr,
                    gva_ptr: ctx_ptr,
                    perm_ptr: ctx_ptr,
                    va_limit: ctx_ptr,
                    is_mem32: wire.header.is_mem32(),
                    inline_cold_sw_probe: opts.inline_cold_sw_probe,
                    guard_page: false,
                })
            } else if guard_page_active {
                let gva_ptr = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_GUEST_VA_OFF);
                Some(MemAccessCtx::HwMmu {
                    ctx_ptr,
                    gva_ptr,
                    perm_ptr: ctx_ptr,
                    va_limit: ctx_ptr,
                    is_mem32: wire.header.is_mem32(),
                    inline_cold_sw_probe: opts.inline_cold_sw_probe,
                    guard_page: true,
                })
            } else {
                let gva_ptr = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_GUEST_VA_OFF);
                let perm_ptr = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                let va_limit = if opts.full_hw_perm
                    && opts.va_limit_is_4gib
                    && window_insts.is_empty()
                    && iv_plan.is_none()
                {
                    ctx_ptr
                } else {
                    pos.ins()
                        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF)
                };
                Some(MemAccessCtx::HwMmu {
                    ctx_ptr,
                    gva_ptr,
                    perm_ptr,
                    va_limit,
                    is_mem32: wire.header.is_mem32(),
                    inline_cold_sw_probe: opts.inline_cold_sw_probe,
                    guard_page: false,
                })
            }
        } else if sw_loop_all_cold {
            // Every SW D-TLB refill/probe in this `self_loop` loads from `ctx_ptr`
            // inside its own cold block — skip hoisting 4 dead entry loads!
            Some(MemAccessCtx::SwDtlb {
                ctx_ptr,
                mem0_ptr: ctx_ptr,
                mem0_safe_limit: ctx_ptr,
                mem0_page_excl: ctx_ptr,
                tlb_r_ptr: ctx_ptr,
                tlb_w_ptr: ctx_ptr,
                is_mem32: wire.header.is_mem32(),
            })
        } else {
            let mem0_ptr = pos
                .ins()
                .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_PTR_OFF);
            let mem0_safe_limit = pos
                .ins()
                .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_SAFE_LIMIT_OFF);
            let mem0_page_excl = if opts.sw_same_base_cache || wire.header.is_self_loop() {
                let k4079 = pos.ins().iconst(types::I64, 4079);
                let has_4k = pos
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, mem0_safe_limit, 4080);
                let sub4079 = pos.ins().isub(mem0_safe_limit, k4079);
                let zero64 = pos.ins().iconst(types::I64, 0);
                pos.ins().select(has_4k, sub4079, zero64)
            } else {
                ctx_ptr
            };
            let (has_r, has_w) = scan_sw_dtlb_rw(std::iter::once(wire.insts.as_slice()));
            let tlb_r_ptr = if has_r {
                pos.ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_TLB_R_PTR_OFF)
            } else {
                ctx_ptr
            };
            let tlb_w_ptr = if has_w {
                pos.ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_TLB_W_PTR_OFF)
            } else {
                ctx_ptr
            };
            Some(MemAccessCtx::SwDtlb {
                ctx_ptr,
                mem0_ptr,
                mem0_safe_limit,
                mem0_page_excl,
                tlb_r_ptr,
                tlb_w_ptr,
                is_mem32: wire.header.is_mem32(),
            })
        }
    } else {
        None
    };
    let irqp_ptr = if wire.header.is_self_loop() || (tail_links.is_some() && wire.header.no_budget())
    {
        let raw_ip = pos
            .ins()
            .load(types::I64, trusted_mem, ctx_ptr, CTX_IRQP_PTR_OFF);
        let is_null = pos.ins().icmp_imm_s(IntCC::Equal, raw_ip, 0);
        // Position-independent null-safe fallback: when `ctx.irqp_ptr == 0`,
        // `&ctx.irqp_ptr` itself holds 8 zero bytes, so loading `u32` from
        // `ctx_ptr + CTX_IRQP_PTR_OFF` always reads `0` with zero ASLR-dependent
        // static pointers embedded in machine code!
        let zero_addr = pos.ins().iadd_imm_s(ctx_ptr, CTX_IRQP_PTR_OFF as i64);
        Some(pos.ins().select(is_null, zero_addr, raw_ip))
    } else {
        None
    };

    let plan = if wire.header.is_self_loop() {
        PromotedPlan::from_streams(std::iter::once(wire.insts.as_slice()), 16, 8, 1, false, 1)
    } else {
        PromotedPlan::passthrough_from_stream(&wire.insts)
    };
    let (entry_ro_x, entry_ro_v) = plan.load_ro_init(&mut pos, x_ptr, Some(in_pt), trusted_mem);

    let mut v1_prologue_irq_stop_blk: Option<cranelift_codegen::ir::Block> = None;
    let (
        loop_head,
        cur_jl,
        mut promoted,
        mut page_cache,
        iv_safe_rem_param,
        iv_sw_diff_params,
    ) = if wire.header.is_self_loop() {
        // Flush any unpromoted passthrough regs `(sp, fp, x0, x1)` ONCE in the
        // prologue before entering `loop_head` so `in_pt` values are NEVER live
        // across the hot inner loop (cold loop-exit blocks reload unpromoted
        // passthrough regs from `x_ptr` instead).
        for &s in &PASSTHROUGH_X_SLOTS {
            if !plan.has_x(s) {
                let v = in_pt.get(s).expect("passthrough slot");
                pos.ins().store(trusted_mem, v, x_ptr, (s as i32) * 8);
            }
        }
        let iv_site_n = iv_plan.as_ref().map_or(0, |p| p.sites.len());
        let mut init_args = SmallBlockArgs::new();
        init_args.push(entry_jl.into());
        plan.load_init(&mut pos, x_ptr, Some(in_pt), trusted_mem, &mut init_args);
        if iv_plan.is_some() {
            let zero = pos.ins().iconst(types::I64, 0);
            init_args.push(zero.into());
            for _ in 0..iv_site_n {
                init_args.push(zero.into());
            }
        } else if use_sw_r_loop || use_sw_w_loop {
            let sentinel = pos.ins().iconst(types::I64, PAGE_BASE_SENTINEL);
            let zero = pos.ins().iconst(types::I64, 0);
            if use_sw_r_loop {
                init_args.push(sentinel.into());
                init_args.push(zero.into());
            }
            if use_sw_w_loop {
                init_args.push(sentinel.into());
                init_args.push(zero.into());
            }
        } else if !window_insts.is_empty() {
            let sentinel = pos.ins().iconst(types::I64, PAGE_BASE_SENTINEL);
            for _ in 0..window_insts.len() {
                init_args.push(sentinel.into());
            }
        }

        let lh = pos.func.dfg.make_block();
        pos.func.layout.append_block(lh);
        let lh_jl = pos.func.dfg.append_block_param(lh, types::I64);
        let (cx, cv) = plan.append_block_params(pos.func, lh);
        let mut loop_windows = Vec::with_capacity(window_insts.len());
        let mut sw_diff_params = Vec::with_capacity(iv_site_n);
        let mut sw_r_cache = SwDirCache::Disabled;
        let mut sw_w_cache = SwDirCache::Disabled;
        let rem_p = if iv_plan.is_some() {
            let rp = pos.func.dfg.append_block_param(lh, types::I64);
            for _ in 0..iv_site_n {
                sw_diff_params.push(pos.func.dfg.append_block_param(lh, types::I64));
            }
            Some(rp)
        } else if use_sw_r_loop || use_sw_w_loop {
            if use_sw_r_loop {
                let page_va = pos.func.dfg.append_block_param(lh, types::I64);
                let base_diff = pos.func.dfg.append_block_param(lh, types::I64);
                sw_r_cache = SwDirCache::LoopVpn { page_va, base_diff };
            }
            if use_sw_w_loop {
                let page_va = pos.func.dfg.append_block_param(lh, types::I64);
                let base_diff = pos.func.dfg.append_block_param(lh, types::I64);
                sw_w_cache = SwDirCache::LoopVpn { page_va, base_diff };
            }
            None
        } else {
            for &wi_idx in &window_insts {
                let vp = pos.func.dfg.append_block_param(lh, types::I64);
                loop_windows.push((wi_idx, vp));
            }
            None
        };
        if !wire.header.no_budget() {
            // Budgeted `self_loop`: check `*irqp != 0` ONCE in prologue before
            // entering `loop_head`; the hot back-edge checks ONLY `cur_jl <u n_insn`.
            let ip = irqp_ptr.expect("irqp_ptr loaded for self_loop");
            let w = pos.ins().load(types::I32, trusted_mem, ip, 0);
            let irq_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
            let irq_stop_blk = pos.func.dfg.make_block();
            v1_prologue_irq_stop_blk = Some(irq_stop_blk);
            pos.ins().brif(irq_nz, irq_stop_blk, &[], lh, &init_args);
        } else {
            pos.ins().jump(lh, &init_args);
        }
        pos.goto_bottom(lh);
        (
            Some(lh),
            lh_jl,
            PromotedState::from_overlay(&plan, &entry_ro_x, &entry_ro_v, cx, cv),
            PageCacheState {
                loop_windows,
                region_vpns: [None; 2],
                region_sw_loop: [None; MAX_SW_LOOP_SLOTS],
                region_sw_loop_active: false,
                iv_rem: None,
                iv_skip_all_guards: false,
                iv_sw_diffs: Vec::new(),
                iv_inst_to_site: Vec::new(),
                sw_r_cache,
                sw_w_cache,
                sw_same_base: Vec::new(),
            },
            rem_p,
            sw_diff_params,
        )
    } else {
        let mut cx = [None; 36];
        cx[0] = Some(in_pt.x0);
        cx[1] = Some(in_pt.x1);
        cx[29] = Some(in_pt.fp);
        cx[31] = Some(in_pt.sp);
        (
            None,
            entry_jl,
            PromotedState {
                plan: &plan,
                cur_x: cx,
                cur_v: [None; 32],
            },
            PageCacheState::empty(),
            None,
            Vec::new(),
        )
    };
    let mut shared_hb: Option<SharedHandback> = None;

    // Emit `ivPlan` loop-head probe: single `cbz safe_rem, probe_blk` covering
    // all 1..2 constant-stride memory streams in the loop body (0 checks per access!).
    if let (Some(ivp), Some(safe_rem)) = (iv_plan, iv_safe_rem_param) {
        match mem_ctx {
            Some(MemAccessCtx::HwMmu {
                ctx_ptr,
                is_mem32,
                ..
            }) => {
                let body_blk = pos.func.dfg.make_block();
                let cur_rem = pos.func.dfg.append_block_param(body_blk, types::I64);
                let mut body_diffs = Vec::with_capacity(ivp.sites.len());
                for _ in 0..ivp.sites.len() {
                    body_diffs.push(pos.func.dfg.append_block_param(body_blk, types::I64));
                }
                let probe_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(body_blk);
                pos.func.layout.append_block(probe_blk);
                pos.func.layout.set_cold(probe_blk);

                let mut fast_args = SmallBlockArgs::new();
                fast_args.push(safe_rem.into());
                for &dp in &iv_sw_diff_params {
                    fast_args.push(dp.into());
                }
                let need_probe = pos.ins().icmp_imm_s(IntCC::Equal, safe_rem, 0);
                pos.ins()
                    .brif(need_probe, probe_blk, &[], body_blk, &fast_args);

                // Load HW MMU metadata strictly inside the cold `probe_blk` so
                // `gva_ptr`/`perm_ptr`/`va_limit` do NOT occupy live registers
                // across the hot loop body; each site carries its resolved
                // `eff_base` (`gva_ptr` on `hw_perm` hit, or
                // `(mem0_ptr + page_host_off) - page_va` on cold `SwDtlb` hit).
                pos.goto_bottom(probe_blk);
                let gva_ptr = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_GUEST_VA_OFF);
                let perm_ptr = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                let va_limit = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF);

                let mut min_rem: Option<Value> = None;
                let mut probed_diffs = Vec::with_capacity(ivp.sites.len());
                for site in &ivp.sites {
                    let mut va =
                        eval_iv_addr_expr(&mut pos, &site.expr, &promoted, x_ptr, trusted_mem);
                    if site.extra_off != 0 {
                        va = pos.ins().iadd_imm_s(va, site.extra_off);
                    }
                    let (eff_base_opt, is_hw_hit_opt) = emit_hw_perm_guard(
                        &mut pos,
                        va,
                        site.check_sz,
                        site.req_mask,
                        opts.full_hw_perm,
                        opts.va_limit_is_4gib,
                        perm_ptr,
                        va_limit,
                        Some(ColdSwFallback {
                            ctx_ptr,
                            gva_ptr,
                            is_mem32,
                            want_hw_hit_flag: site.stride != 0,
                            full_page: true,
                            inline_probe: opts.inline_cold_sw_probe,
                            loop_page_va: None,
                        }),
                        x_ptr,
                        cur_jl,
                        0, // exact start-of-iteration hand-back!
                        NO_VAL,
                        &[],
                        &promoted,
                        &mut shared_hb,
                        trusted_mem,
                    )?;
                    let eff_base = eff_base_opt.expect("ColdSwFallback returns eff_base");
                    probed_diffs.push(eff_base);

                    let rem_s = if site.stride == 0 {
                        pos.ins().iconst(types::I64, i64::MAX)
                    } else {
                        let is_hw_hit =
                            is_hw_hit_opt.expect("want_hw_hit_flag returns is_hw_hit");
                        let abs_s = site.stride.unsigned_abs();
                        let page_off = pos.ins().band_imm_s(va, 0xfff);
                        let page_base = pos.ins().band_imm_s(va, !0xfffi64);
                        let page_end = pos.ins().iadd_imm_s(page_base, 4096);
                        let in_lim = pos
                            .ins()
                            .icmp(IntCC::UnsignedLessThanOrEqual, page_end, va_limit);
                        let sw_hit = pos.ins().icmp_imm_s(IntCC::Equal, is_hw_hit, 0);
                        let page_lim_ok = pos.ins().bor(in_lim, sw_hit);
                        let max_off = (4096 - site.check_sz) as i64;
                        let no_straddle = pos.ins().icmp_imm_s(
                            IntCC::UnsignedLessThanOrEqual,
                            page_off,
                            max_off,
                        );
                        let full_ok = pos.ins().band(page_lim_ok, no_straddle);
                        let room = if site.stride > 0 {
                            let mo = pos.ins().iconst(types::I64, max_off);
                            pos.ins().isub(mo, page_off)
                        } else {
                            page_off
                        };
                        let extra = if abs_s.is_power_of_two() {
                            pos.ins().ushr_imm_u(room, abs_s.trailing_zeros() as i64)
                        } else {
                            let dv = pos.ins().iconst(types::I64, abs_s as i64);
                            pos.ins().udiv(room, dv)
                        };
                        let cand = pos.ins().iadd_imm_s(extra, 1);
                        let one = pos.ins().iconst(types::I64, 1);
                        pos.ins().select(full_ok, cand, one)
                    };
                    min_rem = Some(match min_rem {
                        None => rem_s,
                        Some(prev) => pos.ins().umin(prev, rem_s),
                    });
                }
                let mut probe_args = SmallBlockArgs::new();
                probe_args.push(min_rem.unwrap().into());
                for d in probed_diffs {
                    probe_args.push(d.into());
                }
                pos.ins().jump(body_blk, &probe_args);

                pos.goto_bottom(body_blk);
                let next_rem = pos.ins().iadd_imm_s(cur_rem, -1);
                page_cache.iv_rem = Some(next_rem);
                page_cache.iv_skip_all_guards = true;
                page_cache.iv_sw_diffs = body_diffs;
                page_cache.iv_inst_to_site = ivp.inst_to_site;
            }
            Some(MemAccessCtx::SwDtlb {
                ctx_ptr,
                is_mem32,
                ..
            }) => {
                let body_blk = pos.func.dfg.make_block();
                let cur_rem = pos.func.dfg.append_block_param(body_blk, types::I64);
                let mut body_diffs = Vec::with_capacity(ivp.sites.len());
                for _ in 0..ivp.sites.len() {
                    body_diffs.push(pos.func.dfg.append_block_param(body_blk, types::I64));
                }
                let probe_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(body_blk);
                pos.func.layout.append_block(probe_blk);
                pos.func.layout.set_cold(probe_blk);

                let mut fast_args = SmallBlockArgs::new();
                fast_args.push(safe_rem.into());
                for &dp in &iv_sw_diff_params {
                    fast_args.push(dp.into());
                }
                let need_probe = pos.ins().icmp_imm_s(IntCC::Equal, safe_rem, 0);
                pos.ins()
                    .brif(need_probe, probe_blk, &[], body_blk, &fast_args);

                // Load SW D-TLB metadata strictly inside the cold `probe_blk` so
                // `mem0_ptr`/`mem0_page_excl`/`tlb_r_ptr`/`tlb_w_ptr` do NOT occupy
                // live registers across the hot loop body!
                pos.goto_bottom(probe_blk);
                let mem0_ptr = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_PTR_OFF);
                let mem0_safe_limit = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_SAFE_LIMIT_OFF);
                let k4079 = pos.ins().iconst(types::I64, 4079);
                let has_4k = pos.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThanOrEqual,
                    mem0_safe_limit,
                    4080,
                );
                let sub4079 = pos.ins().isub(mem0_safe_limit, k4079);
                let zero64 = pos.ins().iconst(types::I64, 0);
                let mem0_page_excl = pos.ins().select(has_4k, sub4079, zero64);
                let need_r = ivp.sites.iter().any(|s| (s.req_mask & 1) != 0);
                let need_w = ivp.sites.iter().any(|s| (s.req_mask & 2) != 0);
                let tlb_r_ptr = if need_r {
                    Some(
                        pos.ins()
                            .load(types::I64, trusted_mem, ctx_ptr, CTX_TLB_R_PTR_OFF),
                    )
                } else {
                    None
                };
                let tlb_w_ptr = if need_w {
                    Some(
                        pos.ins()
                            .load(types::I64, trusted_mem, ctx_ptr, CTX_TLB_W_PTR_OFF),
                    )
                } else {
                    None
                };

                let mut min_rem: Option<Value> = None;
                let mut probed_diffs = Vec::with_capacity(ivp.sites.len());
                for site in &ivp.sites {
                    let mut va =
                        eval_iv_addr_expr(&mut pos, &site.expr, &promoted, x_ptr, trusted_mem);
                    if site.extra_off != 0 {
                        va = pos.ins().iadd_imm_s(va, site.extra_off);
                    }
                    let vpn = pos.ins().ushr_imm_u(va, 12);
                    let page_va = pos.ins().band_imm_s(va, !0xfffi64);
                    let page_off = pos.ins().band_imm_s(va, 0xfff);
                    let max_off = (4096 - site.check_sz) as i64;
                    let straddle = if site.check_sz > 1 {
                        Some(pos.ins().icmp_imm_s(
                            IntCC::UnsignedGreaterThan,
                            page_off,
                            max_off,
                        ))
                    } else {
                        None
                    };

                    let lo = pos.ins().ushr_imm_u(va, 8);
                    let hi_raw = pos.ins().ushr_imm_u(va, 15);
                    let hi = pos.ins().band_imm_s(hi_raw, 0x3f000);
                    let xored = pos.ins().bxor(lo, hi);
                    let byte_off = pos.ins().band_imm_s(xored, 0x3fff0);

                    let (tag_miss, page_host_off) = if site.req_mask == 3 {
                        let r_entry = pos.ins().iadd(tlb_r_ptr.unwrap(), byte_off);
                        let w_entry = pos.ins().iadd(tlb_w_ptr.unwrap(), byte_off);
                        let tag_r = pos.ins().load(types::I64, trusted_mem, r_entry, 0);
                        let tag_w = pos.ins().load(types::I64, trusted_mem, w_entry, 0);
                        let miss_r = pos.ins().icmp(IntCC::NotEqual, tag_r, vpn);
                        let miss_w = pos.ins().icmp(IntCC::NotEqual, tag_w, vpn);
                        let mut tm = pos.ins().bor(miss_r, miss_w);
                        let pho = if is_mem32 {
                            let add_r = pos.ins().load(types::I32, trusted_mem, r_entry, 8);
                            let add_w = pos.ins().load(types::I32, trusted_mem, w_entry, 8);
                            let diff_add = pos.ins().icmp(IntCC::NotEqual, add_r, add_w);
                            tm = pos.ins().bor(tm, diff_add);
                            let page_va32 = pos.ins().ireduce(types::I32, page_va);
                            let off32 = pos.ins().iadd(add_r, page_va32);
                            pos.ins().uextend(types::I64, off32)
                        } else {
                            let add_r = pos.ins().load(types::I64, trusted_mem, r_entry, 8);
                            let add_w = pos.ins().load(types::I64, trusted_mem, w_entry, 8);
                            let diff_add = pos.ins().icmp(IntCC::NotEqual, add_r, add_w);
                            tm = pos.ins().bor(tm, diff_add);
                            pos.ins().iadd(add_r, page_va)
                        };
                        (tm, pho)
                    } else {
                        let tlb_ptr = if (site.req_mask & 2) != 0 {
                            tlb_w_ptr.unwrap()
                        } else {
                            tlb_r_ptr.unwrap()
                        };
                        let entry_ptr = pos.ins().iadd(tlb_ptr, byte_off);
                        let tag = pos.ins().load(types::I64, trusted_mem, entry_ptr, 0);
                        let tm = pos.ins().icmp(IntCC::NotEqual, tag, vpn);
                        let pho = if is_mem32 {
                            let add32 = pos.ins().load(types::I32, trusted_mem, entry_ptr, 8);
                            let page_va32 = pos.ins().ireduce(types::I32, page_va);
                            let off32 = pos.ins().iadd(add32, page_va32);
                            pos.ins().uextend(types::I64, off32)
                        } else {
                            let add64 = pos.ins().load(types::I64, trusted_mem, entry_ptr, 8);
                            pos.ins().iadd(add64, page_va)
                        };
                        (tm, pho)
                    };

                    let oob = pos.ins().icmp(
                        IntCC::UnsignedGreaterThanOrEqual,
                        page_host_off,
                        mem0_page_excl,
                    );
                    let mut fail = pos.ins().bor(tag_miss, oob);
                    if let Some(sf) = straddle {
                        fail = pos.ins().bor(fail, sf);
                    }
                    emit_single_branch_handback(
                        &mut pos,
                        fail,
                        x_ptr,
                        cur_jl,
                        0, // exact start-of-iteration hand-back!
                        NO_VAL,
                        &[],
                        &promoted,
                        &mut shared_hb,
                        trusted_mem,
                    )?;

                    let page_ptr = pos.ins().iadd(mem0_ptr, page_host_off);
                    let base_diff = pos.ins().isub(page_ptr, page_va);
                    probed_diffs.push(base_diff);

                    let rem_s = if site.stride == 0 {
                        pos.ins().iconst(types::I64, i64::MAX)
                    } else {
                        let abs_s = site.stride.unsigned_abs();
                        let room = if site.stride > 0 {
                            let mo = pos.ins().iconst(types::I64, max_off);
                            pos.ins().isub(mo, page_off)
                        } else {
                            page_off
                        };
                        let extra = if abs_s.is_power_of_two() {
                            pos.ins().ushr_imm_u(room, abs_s.trailing_zeros() as i64)
                        } else {
                            let dv = pos.ins().iconst(types::I64, abs_s as i64);
                            pos.ins().udiv(room, dv)
                        };
                        pos.ins().iadd_imm_s(extra, 1)
                    };
                    min_rem = Some(match min_rem {
                        None => rem_s,
                        Some(prev) => pos.ins().umin(prev, rem_s),
                    });
                }
                let mut probe_args = SmallBlockArgs::new();
                probe_args.push(min_rem.unwrap().into());
                for d in probed_diffs {
                    probe_args.push(d.into());
                }
                pos.ins().jump(body_blk, &probe_args);

                pos.goto_bottom(body_blk);
                let next_rem = pos.ins().iadd_imm_s(cur_rem, -1);
                page_cache.iv_rem = Some(next_rem);
                page_cache.iv_sw_diffs = body_diffs;
                page_cache.iv_inst_to_site = ivp.inst_to_site;
            }
            None => {}
        }
    }

    let mut flow = MemberFlow {
        pc_base: wire.header.pc_base,
        start_pc: wire.header.block_start_pc(),
        end_pc: wire.header.block_end_pc(),
        n_insn: wire.header.n_insn,
        no_budget: wire.header.no_budget(),
        partial_handback: wire.header.partial_handback(),
        handback_op: wire.header.handback_op,
        fp_exact: wire.header.is_fp_exact(),
        v1_ro_sealed: wire.header.ro_sealed(),
        region: None,
        v1_loop_head: loop_head,
        v1_irqp_ptr: if wire.header.no_budget() {
            irqp_ptr
        } else {
            None
        },
    };
    let tail_irqp_ptr = if wire.header.no_budget() {
        irqp_ptr
    } else {
        None
    };
    let mut tail_ctx = match (tail_links.as_mut(), tail_sig_ref) {
        (Some(src), Some(sig_ref)) => Some(TailExitCtx {
            links: TailLinkBump::from_source(
                src,
                count_needed_links_v1(wire),
                wire.header.pc_base,
            )?,
            sig_ref,
            ctx_ptr,
            irqp_ptr: tail_irqp_ptr,
            is_region: false,
            shared: None,
            shared_pic: None,
            shared_ras: None,
        }),
        _ => None,
    };
    let pre_guards = if scratch.member_guards[0].valid {
        Some((
            scratch.member_guards[0].affine.as_slice(),
            scratch.member_guards[0].plans.as_slice(),
        ))
    } else {
        None
    };
    let emit_res = emit_member_body(
        &mut pos,
        &mut pc_rel,
        &wire.imms,
        &wire.insts,
        pre_guards,
        &mut flow,
        &mut promoted,
        &mut page_cache,
        &mut shared_hb,
        tail_ctx.as_mut(),
        syscall_sig_ref,
        opts.full_hw_perm,
        opts.va_limit_is_4gib,
        opts.sw_same_base_cache,
        wire.header.is_up(),
        ctx_ptr,
        x_ptr,
        mem_ctx,
        cur_jl,
        trusted_mem,
        guest_mem,
        &mut scratch.member,
        &mut scratch.pending_traps,
    );
    if let Err(err) = emit_res {
        if let (Some(tail), Some(src)) = (tail_ctx, tail_links.as_mut()) {
            tail.links.abort_source(src);
        }
        return Err(err);
    }

    if let Some(hb) = shared_hb {
        hb.emit_block(
            &mut pos,
            ctx_ptr,
            x_ptr,
            false,
            &plan,
            &entry_ro_x,
            trusted_mem,
        );
    }

    if let Some(irq_stop_blk) = v1_prologue_irq_stop_blk {
        pos.func.layout.append_block(irq_stop_blk);
        pos.func.layout.set_cold(irq_stop_blk);
        pos.goto_bottom(irq_stop_blk);
        // Unpromoted passthrough regs were already stored in `entry`; store only
        // promoted ones here so unpromoted `in_pt` values die inside `entry`.
        for &s in &PASSTHROUGH_X_SLOTS {
            if plan.has_x(s) {
                let v = in_pt.get(s).expect("passthrough slot");
                pos.ins().store(trusted_mem, v, x_ptr, (s as i32) * 8);
            }
        }
        emit_v1_store_cur_neg1_if_nonnull(&mut pos, ctx_ptr, trusted_mem);
        let spc = pc_rel.emit_pc_delta(&mut pos, wire.header.start_pc_offset as u64);
        pos.ins().store(trusted_mem, spc, x_ptr, SLOT_PC_OFF);
        let shifted = pos.ins().ishl_imm_u(entry_jl, 8);
        let res = pos.ins().bor_imm_s(shifted, CODE_DONE_STOP);
        pos.ins().return_(&[res]);
    }

    let (link_start, link_end) = if let Some(tail) = tail_ctx {
        let TailExitCtx {
            links,
            sig_ref,
            ctx_ptr,
            irqp_ptr,
            shared,
            shared_pic,
            shared_ras,
            ..
        } = tail;
        let cold_exits = wire.header.is_self_loop();
        if let Some(ste) = shared {
            ste.emit_block(
                &mut pos,
                sig_ref,
                ctx_ptr,
                x_ptr,
                irqp_ptr,
                cold_exits,
                trusted_mem,
            );
        }
        emit_shared_ras_and_pic_exits(
            &mut pos,
            shared_ras,
            shared_pic,
            sig_ref,
            ctx_ptr,
            x_ptr,
            irqp_ptr,
            false,
            cold_exits,
            trusted_mem,
        );
        if let Some(src) = tail_links.as_mut() {
            links.finish_source(src)?
        } else {
            (0, 0)
        }
    } else {
        (0, 0)
    };

    if let Some(out_deltas) = pc_rel_deltas {
        pc_rel.copy_deltas_into(out_deltas);
    }

    Ok((link_start, link_end))
}

/// Build a single native Cranelift `Function` for an entire `KWIR` v2
/// multi-block Region CFG (`1..=32` members) with `br_table` entry dispatch,
/// region-wide GPR + V128/FP SSA promotion, direct intra-region transitions,
/// and O(log N) in-region `TermIndirect` (`RET`/`BR`) dispatch.
pub fn build_clif_region_v2(
    bytes: &[u8],
    func_index: u32,
    call_conv: CallConv,
) -> Result<(Function, RegionHeaderV2), WireError> {
    build_clif_region_v2_with_opts(bytes, func_index, call_conv, BuildOpts::default(), None)
}

/// Build a single native Cranelift `Function` for a `KWIR` v2 region with options.
pub fn build_clif_region_v2_with_opts(
    bytes: &[u8],
    func_index: u32,
    call_conv: CallConv,
    opts: BuildOpts,
    tail_links: Option<&mut TailLinkPool>,
) -> Result<(Function, RegionHeaderV2), WireError> {
    let region = decode_and_verify_v2(bytes)?;
    let mut func = Function::new();
    let mut scratch = BuilderScratch::default();
    build_clif_region_v2_inner(
        &region,
        func_index,
        call_conv,
        opts,
        tail_links.map(TailLinkSource::Pool),
        None,
        &mut func,
        &mut scratch,
    )?;
    Ok((func, region.header))
}

#[cfg(test)]
std::thread_local! {
    pub(crate) static TEST_FORCE_V2_SP_CACHE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_clif_region_v2_inner(
    region: &DecodedRegionV2,
    func_index: u32,
    call_conv: CallConv,
    opts: BuildOpts,
    mut tail_links: Option<TailLinkSource<'_>>,
    pc_rel_deltas: Option<&mut Vec<u64>>,
    func: &mut Function,
    scratch: &mut BuilderScratch,
) -> Result<(u32, u32, u32, bool), WireError> {
    let n_members = region.members.len();
    let ro_sealed = region.header.ro_sealed();
    let pc_relocatable = pc_rel_deltas.is_some() && region.header.pic_pc() && ro_sealed;
    let mut pc_rel = PcRelEmitter::new(region.header.pc_base, pc_relocatable, &mut scratch.pc_rel);
    let track_mask = !ro_sealed;
    let max_block_off = if ro_sealed {
        0
    } else {
        region
            .members
            .iter()
            .map(|m| m.block_off)
            .max()
            .unwrap_or(0)
    };
    reset_function_for_native_block(func, func_index, call_conv);
    let tail_sig_ref = if tail_links.is_some() {
        Some(func.import_signature(native_block_signature(CallConv::Tail)))
    } else {
        None
    };
    let has_any_svc = region
        .members
        .iter()
        .any(|m| m.insts.iter().any(|w| !w.fl_dead() && w.op == IrOp::TermSvc));
    let syscall_sig_ref = if has_any_svc {
        Some(func.import_signature(host_syscall_fast_signature()))
    } else {
        None
    };

    let entry = func.dfg.make_block();
    func.layout.append_block(entry);
    let ctx_ptr = func.dfg.append_block_param(entry, types::I64);
    let jl_entry_param = func.dfg.append_block_param(entry, types::I64);
    let in_pt = PassthroughRegs::append_block_params(func, entry);
    let trusted_mem = MemFlagsData::trusted();
    let guest_mem = MemFlagsData::new().with_notrap();

    scratch.pc_to_member.clear();
    scratch.sorted_targets_delta.clear();
    scratch.member_start_pcs.clear();
    scratch.member_n_insns.clear();
    for (m, mem) in region.members.iter().enumerate() {
        scratch.pc_to_member.insert(mem.start_pc, m);
        scratch
            .sorted_targets_delta
            .push((mem.start_pc.wrapping_sub(region.header.pc_base) as i64, m));
        scratch.member_start_pcs.push(mem.start_pc);
        scratch.member_n_insns.push(mem.n_insn);
    }
    scratch.sorted_targets_delta.sort_unstable_by_key(|&(delta, _)| delta);

    // Detect in-region `BL` -> leaf -> `RET` return sites BEFORE loop detection so
    // call/return cycles (`tok_lp -> parse_string -> after_bl -> tok_lp`) are
    // included in `in_loop_mask` and get zero-spill intra-region `RET` dispatch!
    scratch.member_ret_targets =
        compute_v2_in_region_ret_targets(&region.members, &scratch.pc_to_member);

    // Always detect intra-region looping members (<0.5 us) for both HwMmu and SwDtlb
    // so `PromotedPlan` can make cross-member & loop-aware promotion decisions and
    // `CompiledNativeBlock::has_intra_loop` / `RelocatableKwirArtifact::has_intra_loop`
    // accurately report intra-region loops.
    let in_loop_mask = find_v2_loop_members(
        &region.members,
        &scratch.pc_to_member,
        &scratch.member_ret_targets,
    );
    let fwd_budget = compute_v2_fwd_budget_plan(
        &region.members,
        &scratch.pc_to_member,
        &scratch.member_ret_targets,
        region.header.coalesce_fwd_budget() && ro_sealed && !region.header.no_budget(),
    );
    let has_entry_dag_check = !track_mask && fwd_budget.has_any_dag_check(n_members);

    let max_x = if n_members > 1 && in_loop_mask == 0 {
        10
    } else {
        14
    };
    let mut plan = PromotedPlan::from_streams(
        region.members.iter().map(|m| m.insts.as_slice()),
        max_x,
        8,
        2,
        true,
        in_loop_mask,
    );

    // Pre-scan all member guards once into reusable `scratch.member_guards` buffers.
    // For `HwMmu` `v2` looping members (`in_loop_mask` bit set), keep R and W
    // coalescing clusters strictly separate (`split_rw = true`) so every guard
    // maps cleanly onto a read or write `LoopPage` slot while preserving W-only
    // page safety and SMC `code_flag` bit 63 separation.
    while scratch.member_guards.len() < n_members {
        scratch.member_guards.push(MemberGuardBuf::default());
    }
    for (m, mem) in region.members.iter().enumerate() {
        let mg = &mut scratch.member_guards[m];
        if region.header.has_mem() {
            if region.header.is_hw_mmu() {
                let split_rw = (in_loop_mask & (1u32 << m)) != 0;
                plan_hw_perm_guards_into(
                    &mem.imms,
                    &mem.insts,
                    split_rw,
                    &mut scratch.guard_scratch,
                    &mut mg.affine,
                    &mut mg.plans,
                );
            } else {
                plan_sw_dtlb_guards_into(
                    &mem.imms,
                    &mem.insts,
                    &mut scratch.guard_scratch,
                    &mut mg.affine,
                    &mut mg.plans,
                );
            }
            mg.valid = true;
        } else {
            mg.valid = false;
        }
    }

    // If any member has an intra-region `TermSvc` whose continuation reloads all
    // promoted slots from `x_ptr` after the host syscall updates guest regs (e.g.
    // `x0`), thread all promoted slots as `rw` params so reloads propagate cleanly.
    let has_intra_region_svc = has_any_svc
        && region.members.iter().any(|m| {
            scratch.pc_to_member.contains_key(&m.end_pc())
                && m.insts.iter().any(|w| !w.fl_dead() && w.op == IrOp::TermSvc)
        });
    if has_intra_region_svc {
        plan.force_all_rw();
    }

    let guard_page_active = opts.hw_mmu_guard_page
        && opts.va_limit_is_4gib
        && crate::trap::is_supported()
        && region.header.has_mem()
        && region.header.is_hw_mmu()
        && region.header.hw_mmu_guard_page();
    scratch.pending_traps.reset(guard_page_active);
    if guard_page_active {
        func.collect_debug_info();
    }

    // Select up to 3 `(is_write, is_sp_fp)` loop-carried page-cache slots
    // (`LoopPage`) for BOTH `HwMmu` and `SwDtlb` regions with intra-region loops.
    // Disabled when `guard_page_active` (hardware guard pages replace LoopPage).
    let sw_loop_keys = if !guard_page_active && region.header.has_mem() && in_loop_mask != 0 {
        plan_v2_sw_loop_slots(
            &region.members,
            &scratch.member_guards[..n_members],
            in_loop_mask,
            plan.x_slots.len(),
        )
    } else {
        [None; MAX_SW_LOOP_SLOTS]
    };
    let _has_loop_sp_fp = sw_loop_keys.iter().any(|k| k.is_some_and(|s| s.is_sp_fp));
    #[cfg(test)]
    let use_sp_cache =
        !guard_page_active && TEST_FORCE_V2_SP_CACHE.with(|c| c.get()) && !_has_loop_sp_fp;
    #[cfg(not(test))]
    let use_sp_cache = false;
    let use_fp_cache = false;

    // Pre-create `member_body[m]` blocks with SSA params; `fwd_entries[m]` and
    // `checked_entries[m]` trampolines are created lazily only when targeted.
    scratch.member_bodies.clear();
    scratch.member_jls.clear();
    scratch.member_regs.clear();
    scratch.member_page_params.clear();
    scratch.member_masks.clear();
    scratch.trampolines.reset(
        n_members,
        use_sp_cache,
        use_fp_cache,
        sw_loop_keys,
        in_loop_mask,
        track_mask,
    );

    for m in 0..n_members {
        let mb = func.dfg.make_block();
        let m_jl = func.dfg.append_block_param(mb, types::I64);
        let (mx, mv) = plan.append_block_params(func, mb);
        let mpv = scratch
            .trampolines
            .append_page_params(func, mb, scratch.trampolines.member_has_sw_loop(m));
        let mmask = scratch.trampolines.append_mask_param(func, mb);
        scratch.member_bodies.push(mb);
        scratch.member_jls.push(m_jl);
        scratch.member_regs.push((mx, mv));
        scratch.member_page_params.push(mpv);
        scratch.member_masks.push(mmask);
    }

    // Pre-create one shared indirect-branch binary-search dispatcher ONLY when:
    // - `tail_links.is_some()`: at least one member has an indirect `BR` (switch
    //   table: `!fl_signed && !fl_w32`). `RET` routes directly to `SharedRasExit`
    //   and `BLR` directly to `SharedPicExit`, avoiding massive binary-search CFG
    //   explosion on normal regions!
    // - `tail_links.is_none()`: any `TermIndirect` (preserves standalone tests
    //   built without a `TailLinkPool`).
    let mut has_any_br = false;
    let mut has_any_indirect_any = false;
    let mut any_indirect_in_loop = false;
    for (m, mem) in region.members.iter().enumerate() {
        let m_in_loop = scratch.trampolines.member_has_sw_loop(m);
        for wi in &mem.insts {
            if !wi.fl_dead() && wi.op == IrOp::TermIndirect {
                let fast_in_region_ret =
                    wi.fl_signed() && !scratch.member_ret_targets[m].as_slice().is_empty();
                if !fast_in_region_ret {
                    has_any_indirect_any = true;
                }
                if !wi.fl_signed() && !wi.fl_w32() {
                    has_any_br = true;
                    if m_in_loop {
                        any_indirect_in_loop = true;
                    }
                } else if !fast_in_region_ret && !tail_links.is_some() && m_in_loop {
                    any_indirect_in_loop = true;
                }
            }
        }
    }
    let has_tail_links = tail_links.is_some();
    let has_any_indirect = n_members > 1
        && if has_tail_links {
            has_any_br
        } else {
            has_any_indirect_any
        };
    let shared_indirect_info = if has_any_indirect {
        let blk = func.dfg.make_block();
        let ind_pc = func.dfg.append_block_param(blk, types::I64);
        let ind_jl = func.dfg.append_block_param(blk, types::I64);
        let ind_prev_cur = func.dfg.append_block_param(blk, types::I64);
        let ind_link0 = if has_tail_links {
            Some(func.dfg.append_block_param(blk, types::I64))
        } else {
            None
        };
        let (ix, iv) = plan.append_block_params(func, blk);
        let ipv = scratch
            .trampolines
            .append_page_params(func, blk, any_indirect_in_loop);
        let imask = scratch.trampolines.append_mask_param(func, blk);
        Some((
            blk,
            ind_pc,
            ind_jl,
            ind_prev_cur,
            ind_link0,
            ix,
            iv,
            ipv,
            imask,
        ))
    } else {
        None
    };
    let shared_indirect_ref = shared_indirect_info.as_ref().map(|t| SharedIndirectRef {
        blk: t.0,
        has_link_param: t.4.is_some(),
        has_sw_loop_params: any_indirect_in_loop,
    });

    let mut pos = FuncCursor::new(func).at_bottom(entry);
    let x_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_X_PTR_OFF);
    let entry_jl = pos.ins().band_imm_s(jl_entry_param, JL_MASK);
    let entry_m_param = if n_members > 1 {
        let em64 = pos.ins().ushr_imm_u(jl_entry_param, 56);
        Some(pos.ins().ireduce(types::I32, em64))
    } else {
        None
    };
    let mem_ctx = if region.header.has_mem() {
        if region.header.is_hw_mmu() {
            if guard_page_active {
                let gva = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_GUEST_VA_OFF);
                Some(MemAccessCtx::HwMmu {
                    ctx_ptr,
                    gva_ptr: gva,
                    perm_ptr: ctx_ptr,
                    va_limit: ctx_ptr,
                    is_mem32: region.header.is_mem32(),
                    inline_cold_sw_probe: opts.inline_cold_sw_probe,
                    guard_page: true,
                })
            } else {
            // Check if any memory access in the region falls outside `LoopPage`
            // (non-looping members, uncovered loop buckets, atomics, or SP/FP cache).
            // When every access is covered by `LoopPage`, `miss_blk` loads
            // `gva_ptr`/`perm_ptr`/`va_limit` lazily from `ctx_ptr`, freeing 2-3
            // permanent GPRs in `entry`!
            let mut need_entry_hw = use_sp_cache || use_fp_cache;
            if !need_entry_hw {
                for (m, mem) in region.members.iter().enumerate() {
                    let is_loop_m = (in_loop_mask & (1u32 << m)) != 0;
                    let mg = &scratch.member_guards[m];
                    let affine_opt = mg.valid.then_some(mg.affine.as_slice());
                    for wi in &mem.insts {
                        if wi.fl_dead() || wi.op == IrOp::Nop {
                            continue;
                        }
                        match wi.op {
                            IrOp::AtomicLoad
                            | IrOp::AtomicStore
                            | IrOp::AtomicRmw
                            | IrOp::AtomicCas => {
                                need_entry_hw = true;
                                break;
                            }
                            IrOp::MemLoad
                            | IrOp::MemLoadV
                            | IrOp::MemStore
                            | IrOp::MemStoreV => {
                                if (wi.aux16 & MEM_PAIR_HI) != 0 || wi.a == NO_VAL {
                                    continue;
                                }
                                let is_write =
                                    matches!(wi.op, IrOp::MemStore | IrOp::MemStoreV);
                                let covered = is_loop_m
                                    && affine_opt.is_some_and(|aff| {
                                        let want = SwLoopSlotKey {
                                            is_write,
                                            is_sp_fp: is_sp_fp_base(&mem.insts, aff, wi.a),
                                        };
                                        sw_loop_keys.contains(&Some(want))
                                    });
                                if !covered {
                                    need_entry_hw = true;
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                    if need_entry_hw {
                        break;
                    }
                }
            }
            let (gva_ptr, perm_ptr, va_limit) = if need_entry_hw {
                let gva = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_GUEST_VA_OFF);
                let perm = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                let lim = if opts.full_hw_perm
                    && opts.va_limit_is_4gib
                    && !use_sp_cache
                    && !use_fp_cache
                {
                    ctx_ptr
                } else {
                    pos.ins()
                        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF)
                };
                (gva, perm, lim)
            } else {
                (ctx_ptr, ctx_ptr, ctx_ptr)
            };
            Some(MemAccessCtx::HwMmu {
                ctx_ptr,
                gva_ptr,
                perm_ptr,
                va_limit,
                is_mem32: region.header.is_mem32(),
                inline_cold_sw_probe: opts.inline_cold_sw_probe,
                guard_page: false,
            })
            }
        } else {
            // Determine whether any memory access in the region actually needs
            // hoisted `entry` SW D-TLB pointers (`mem0_ptr`, `mem0_safe_limit`,
            // `tlb_r_ptr`, `tlb_w_ptr`): accesses covered by `LoopPage` load
            // them strictly inside cold `miss_blk`, freeing permanent GPRs!
            let mut need_entry_r = false;
            let mut need_entry_w = false;
            for (m, mem) in region.members.iter().enumerate() {
                let is_loop_m = (in_loop_mask & (1u32 << m)) != 0;
                let mg = &scratch.member_guards[m];
                let affine_opt = mg.valid.then_some(mg.affine.as_slice());
                for wi in &mem.insts {
                    if wi.fl_dead() || wi.op == IrOp::Nop {
                        continue;
                    }
                    match wi.op {
                        IrOp::AtomicLoad => need_entry_r = true,
                        IrOp::AtomicStore => need_entry_w = true,
                        IrOp::AtomicRmw | IrOp::AtomicCas => {
                            need_entry_r = true;
                            need_entry_w = true;
                        }
                        IrOp::MemLoad | IrOp::MemLoadV | IrOp::MemStore | IrOp::MemStoreV => {
                            if (wi.aux16 & MEM_PAIR_HI) != 0 || wi.a == NO_VAL {
                                continue;
                            }
                            let is_write = matches!(wi.op, IrOp::MemStore | IrOp::MemStoreV);
                            let covered = is_loop_m
                                && affine_opt.is_some_and(|aff| {
                                    let want = SwLoopSlotKey {
                                        is_write,
                                        is_sp_fp: is_sp_fp_base(&mem.insts, aff, wi.a),
                                    };
                                    sw_loop_keys.contains(&Some(want))
                                });
                            if !covered {
                                if is_write {
                                    need_entry_w = true;
                                } else {
                                    need_entry_r = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            let need_entry_mem0 = need_entry_r || need_entry_w;
            let (mem0_ptr, mem0_safe_limit, mem0_page_excl) = if need_entry_mem0 {
                let m0 = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_PTR_OFF);
                let lim = pos
                    .ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_SAFE_LIMIT_OFF);
                let pexcl = if opts.sw_same_base_cache {
                    let k4079 = pos.ins().iconst(types::I64, 4079);
                    let has_4k = pos
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, lim, 4080);
                    let sub4079 = pos.ins().isub(lim, k4079);
                    let zero64 = pos.ins().iconst(types::I64, 0);
                    pos.ins().select(has_4k, sub4079, zero64)
                } else {
                    ctx_ptr
                };
                (m0, lim, pexcl)
            } else {
                (ctx_ptr, ctx_ptr, ctx_ptr)
            };
            let tlb_r_ptr = if need_entry_r {
                pos.ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_TLB_R_PTR_OFF)
            } else {
                ctx_ptr
            };
            let tlb_w_ptr = if need_entry_w {
                pos.ins()
                    .load(types::I64, trusted_mem, ctx_ptr, CTX_TLB_W_PTR_OFF)
            } else {
                ctx_ptr
            };
            Some(MemAccessCtx::SwDtlb {
                ctx_ptr,
                mem0_ptr,
                mem0_safe_limit,
                mem0_page_excl,
                tlb_r_ptr,
                tlb_w_ptr,
                is_mem32: region.header.is_mem32(),
            })
        }
    } else {
        None
    };
    let irqp_ptr = if region.header.no_budget() {
        let raw_ip = pos
            .ins()
            .load(types::I64, trusted_mem, ctx_ptr, CTX_IRQP_PTR_OFF);
        let is_null = pos.ins().icmp_imm_s(IntCC::Equal, raw_ip, 0);
        // Position-independent null-safe fallback: when `ctx.irqp_ptr == 0`,
        // `&ctx.irqp_ptr` itself holds 8 zero bytes, so loading `u32` from
        // `ctx_ptr + CTX_IRQP_PTR_OFF` always reads `0` with zero ASLR-dependent
        // static pointers embedded in machine code!
        let zero_addr = pos.ins().iadd_imm_s(ctx_ptr, CTX_IRQP_PTR_OFF as i64);
        Some(pos.ins().select(is_null, zero_addr, raw_ip))
    } else {
        None
    };

    let (entry_ro_x, entry_ro_v) = plan.load_ro_init(&mut pos, x_ptr, Some(in_pt), trusted_mem);

    scratch.init_args.clear();
    scratch.init_args.push(entry_jl.into());
    plan.load_init(
        &mut pos,
        x_ptr,
        Some(in_pt),
        trusted_mem,
        &mut scratch.init_args,
    );
    let has_sw_loop_slots = scratch.trampolines.n_sw_loop_slots > 0;
    let mut init_args_loop = SmallBlockArgs::new();
    if use_sp_cache || use_fp_cache || has_sw_loop_slots {
        let sentinel = pos.ins().iconst(types::I64, PAGE_BASE_SENTINEL);
        if use_sp_cache {
            scratch.init_args.push(sentinel.into());
        }
        if use_fp_cache {
            scratch.init_args.push(sentinel.into());
        }
        init_args_loop.extend_from_slice(&scratch.init_args);
        if has_sw_loop_slots {
            let zero = pos.ins().iconst(types::I64, 0);
            for _ in 0..scratch.trampolines.n_sw_loop_slots {
                init_args_loop.push(sentinel.into());
                init_args_loop.push(zero.into());
            }
        }
    } else {
        init_args_loop.extend_from_slice(&scratch.init_args);
    }
    // For `!ro_sealed` regions (`track_mask == true`), validate `entry_m`'s
    // `Block.op` and `tlb_x.gen` on EVERY region entry (making direct
    // `TailLink` / `native_xfer` / `SharedPicExit` calls into `!ro_sealed`
    // regions 100% SMC-safe!). If stale, flush passthrough regs, store
    // `*cur_ptr = -(entry_m + 1)` and `regs.pc = mem.start_pc`, refund
    // `mem.n_insn` pre-charged by the caller, and return `CODE_DONE_STOP (66)`.
    let max_entry_dag = if has_entry_dag_check {
        fwd_budget.dag_max[..n_members.min(32)]
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    let entry_stop_info = if track_mask {
        let es_blk = pos.func.dfg.make_block();
        let es_pc = pos.func.dfg.append_block_param(es_blk, types::I64);
        let es_tag = pos.func.dfg.append_block_param(es_blk, types::I64);
        let es_ninsn = pos.func.dfg.append_block_param(es_blk, types::I64);
        Some((es_blk, es_pc, es_tag, es_ninsn))
    } else {
        None
    };
    let entry_dag_low_blk = if has_entry_dag_check && max_entry_dag > 0 {
        let low_blk = pos.func.dfg.make_block();
        let ok_blk = pos.func.dfg.make_block();
        let low = pos
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, entry_jl, max_entry_dag as i64);
        pos.ins().brif(low, low_blk, &[], ok_blk, &[]);
        pos.func.layout.append_block(ok_blk);
        pos.goto_bottom(ok_blk);
        Some(low_blk)
    } else {
        None
    };

    let m0_init_base: &[BlockArg] = if scratch.trampolines.member_has_sw_loop(0) {
        init_args_loop.as_slice()
    } else {
        scratch.init_args.as_slice()
    };
    let deferred_dispatch = if track_mask {
        let es_blk = entry_stop_info.unwrap().0;
        if n_members == 1 {
            let mem0 = &region.members[0];
            let is_stale0 = emit_non_ro_is_stale(&mut pos, ctx_ptr, mem0, trusted_mem);
            let spc0 = pc_rel.emit_pc_va(&mut pos, mem0.start_pc);
            let tag0 = pos.ins().iconst(types::I64, -1);
            let ninsn0 = pos.ins().iconst(types::I64, mem0.n_insn as i64);
            scratch.jump_args.clear();
            scratch.jump_args.extend_from_slice(m0_init_base);
            let mask0 = pos.ins().iconst(types::I32, 1);
            scratch.jump_args.push(mask0.into());
            pos.ins().brif(
                is_stale0,
                es_blk,
                &[spc0.into(), tag0.into(), ninsn0.into()],
                scratch.member_bodies[0],
                &scratch.jump_args,
            );
            pos.func.layout.append_block(scratch.member_bodies[0]);
            None
        } else {
            let em = entry_m_param.expect("entry_m_param when n_members > 1");
            let dispatch_blk = pos.func.dfg.make_block();
            let check_blks: Vec<cranelift_codegen::ir::Block> =
                (0..n_members).map(|_| pos.func.dfg.make_block()).collect();
            pos.ins().brif(em, dispatch_blk, &[], check_blks[0], &[]);
            pos.func.layout.append_block(check_blks[0]);
            pos.goto_bottom(check_blks[0]);
            let mem0 = &region.members[0];
            let is_stale0 = emit_non_ro_is_stale(&mut pos, ctx_ptr, mem0, trusted_mem);
            let spc0 = pc_rel.emit_pc_va(&mut pos, mem0.start_pc);
            let tag0 = pos.ins().iconst(types::I64, -1);
            let ninsn0 = pos.ins().iconst(types::I64, mem0.n_insn as i64);
            scratch.jump_args.clear();
            scratch.jump_args.extend_from_slice(m0_init_base);
            let mask0 = pos.ins().iconst(types::I32, 1);
            scratch.jump_args.push(mask0.into());
            pos.ins().brif(
                is_stale0,
                es_blk,
                &[spc0.into(), tag0.into(), ninsn0.into()],
                scratch.member_bodies[0],
                &scratch.jump_args,
            );
            pos.func.layout.append_block(scratch.member_bodies[0]);
            Some((dispatch_blk, em, Some(check_blks)))
        }
    } else if n_members == 1 {
        pos.func.layout.append_block(scratch.member_bodies[0]);
        pos.ins().jump(scratch.member_bodies[0], m0_init_base);
        None
    } else {
        // Fast-path `entry_m == 0` (region header, ~75-85% of cross-region calls):
        // single `cbnz` falling straight through into `member_bodies[0]`
        // with ZERO `br_table` jump-table load and ZERO indirect branch!
        let em = entry_m_param.expect("entry_m_param when n_members > 1");
        let dispatch_blk = pos.func.dfg.make_block();
        pos.ins().brif(
            em,
            dispatch_blk,
            &[],
            scratch.member_bodies[0],
            m0_init_base,
        );
        pos.func.layout.append_block(scratch.member_bodies[0]);
        Some((dispatch_blk, em, None))
    };

    let mut tail_ctx = match (tail_links.as_mut(), tail_sig_ref) {
        (Some(src), Some(sig_ref)) => Some(TailExitCtx {
            links: TailLinkBump::from_source(
                src,
                count_needed_links_v2(region, &scratch.pc_to_member),
                region.header.pc_base,
            )?,
            sig_ref,
            ctx_ptr,
            irqp_ptr,
            is_region: true,
            shared: None,
            shared_pic: None,
            shared_ras: None,
        }),
        _ => None,
    };

    // Single region-wide `SharedHandback` and `SharedStopExit` cold epilogues
    // (1 each per region instead of up to 32-57 duplicated flush blocks!).
    let mut shared_hb: Option<SharedHandback> = None;
    let mut shared_stop: Option<SharedStopExit> = None;

    // Emit each member body (and its lightweight `fwd_entry[m]` right before
    // `member_bodies[m]` when `no_budget && !ro_sealed` forward edges targeted `m`).
    for m in 0..n_members {
        let mem = &region.members[m];
        if let Some((fe, fe_jl, fe_prev_cur, fx, fv, fpv, fmask)) =
            scratch.trampolines.fwd[m].take()
        {
            pos.func.layout.append_block(fe);
            pos.goto_bottom(fe);
            let fe_promoted =
                PromotedState::from_overlay(&plan, &entry_ro_x, &entry_ro_v, fx, fv);
            let fe_pages = PageCacheState::from_region_params(fpv, false);
            let stop_stub = pos.func.dfg.make_block();
            let mut next_mask = fmask;

            if !region.header.no_budget() {
                let cont_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(cont_blk);
                let low_jl = pos
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, fe_jl, mem.n_insn as i64);
                pos.ins().brif(low_jl, stop_stub, &[], cont_blk, &[]);
                pos.goto_bottom(cont_blk);
            }

            if let Some(cur_mask) = next_mask {
                next_mask = Some(emit_non_ro_stale_check(
                    &mut pos,
                    ctx_ptr,
                    mem,
                    m,
                    cur_mask,
                    stop_stub,
                    &[],
                    trusted_mem,
                ));
            }

            let next_jl = if !region.header.no_budget() {
                pos.ins().iadd_imm_s(fe_jl, -(mem.n_insn as i64))
            } else {
                fe_jl
            };
            scratch.jump_args.clear();
            scratch.jump_args.push(next_jl.into());
            fe_promoted.push_jump_args(&mut scratch.jump_args);
            fe_pages.push_region_args(&mut scratch.jump_args);
            if let Some(nm) = next_mask {
                scratch.jump_args.push(nm.into());
            }
            pos.ins()
                .jump(scratch.member_bodies[m], &scratch.jump_args);

            pos.func.layout.append_block(stop_stub);
            pos.func.layout.set_cold(stop_stub);
            pos.goto_bottom(stop_stub);
            let spc = pc_rel.emit_pc_va(&mut pos, mem.start_pc);
            let stop_ep = SharedStopExit::get_or_create(&mut shared_stop, pos.func, &plan);
            let stop_blk = stop_ep.blk;
            let stop_args = stop_ep.build_args(fe_jl, fe_prev_cur, spc, &fe_promoted);
            pos.ins().jump(stop_blk, &stop_args);
        }

        if n_members > 1 && m > 0 {
            pos.func.layout.append_block(scratch.member_bodies[m]);
        }
        pos.goto_bottom(scratch.member_bodies[m]);
        let (mx, mv) = scratch.member_regs[m];
        let mut promoted = PromotedState::from_overlay(&plan, &entry_ro_x, &entry_ro_v, mx, mv);
        let mut page_cache = PageCacheState::from_region_params(
            scratch.member_page_params[m],
            (in_loop_mask & (1u32 << m)) != 0,
        );
        let mut flow = MemberFlow {
            pc_base: region.header.pc_base,
            start_pc: mem.start_pc,
            end_pc: mem.end_pc(),
            n_insn: mem.n_insn,
            no_budget: region.header.no_budget(),
            partial_handback: mem.partial_handback(),
            handback_op: mem.handback_op,
            fp_exact: mem.is_fp_exact(),
            v1_ro_sealed: false,
            region: Some(RegionMemberFlow {
                member_idx: m,
                ro_sealed,
                checked_mask: scratch.member_masks[m],
                member_bodies: &scratch.member_bodies,
                member_start_pcs: &scratch.member_start_pcs,
                member_n_insns: &scratch.member_n_insns,
                in_region_ret_targets: scratch.member_ret_targets[m].as_slice(),
                fwd_unchecked_mask: fwd_budget.unchecked_mask(),
                trampolines: &mut scratch.trampolines,
                pc_to_member: &scratch.pc_to_member,
                shared_indirect: shared_indirect_ref,
            }),
            v1_loop_head: None,
            v1_irqp_ptr: None,
        };
        let pre_g = if scratch.member_guards[m].valid {
            Some((
                scratch.member_guards[m].affine.as_slice(),
                scratch.member_guards[m].plans.as_slice(),
            ))
        } else {
            None
        };
        let emit_res = emit_member_body(
            &mut pos,
            &mut pc_rel,
            &mem.imms,
            &mem.insts,
            pre_g,
            &mut flow,
            &mut promoted,
            &mut page_cache,
            &mut shared_hb,
            tail_ctx.as_mut(),
            syscall_sig_ref,
            opts.full_hw_perm,
            opts.va_limit_is_4gib,
            opts.sw_same_base_cache,
            region.header.is_up(),
            ctx_ptr,
            x_ptr,
            mem_ctx,
            scratch.member_jls[m],
            trusted_mem,
            guest_mem,
            &mut scratch.member,
            &mut scratch.pending_traps,
        );
        if let Err(err) = emit_res {
            if let (Some(tail), Some(src)) = (tail_ctx, tail_links.as_mut()) {
                tail.links.abort_source(src);
            }
            return Err(err);
        }
    }

    if let Some((ind_blk, ind_pc, ind_jl, ind_prev_cur, ind_link0, ix, iv, ipv, imask)) =
        shared_indirect_info
    {
        pos.func.layout.append_block(ind_blk);
        pos.goto_bottom(ind_blk);
        let ind_promoted = PromotedState::from_overlay(&plan, &entry_ro_x, &entry_ro_v, ix, iv);
        let ind_pages = PageCacheState::from_region_params(ipv, false);
        let search_blk = pos.func.dfg.make_block();
        let out_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(search_blk);
        pos.func.layout.append_block(out_blk);

        let min_delta = scratch.sorted_targets_delta.first().unwrap().0;
        let max_delta = scratch.sorted_targets_delta.last().unwrap().0;
        let span = (max_delta as u64).wrapping_sub(min_delta as u64);
        let min_v = pc_rel.emit_pc_delta(&mut pos, min_delta as u64);
        let ind_rel = pos.ins().isub(ind_pc, min_v);
        let in_range = pos
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, ind_rel, span as i64);
        pos.ins().brif(in_range, search_blk, &[], out_blk, &[]);

        pos.goto_bottom(search_blk);
        scratch.sorted_rel_targets.clear();
        for &(d, midx) in &scratch.sorted_targets_delta {
            scratch
                .sorted_rel_targets
                .push(((d as u64).wrapping_sub(min_delta as u64), midx));
        }
        emit_indirect_bsearch(
            &mut pos,
            ind_rel,
            &scratch.sorted_rel_targets,
            out_blk,
            &mut scratch.trampolines,
            ind_jl,
            ind_prev_cur,
            &ind_promoted,
            &ind_pages,
            imask,
        );

        pos.goto_bottom(out_blk);
        if let Some(ref mut tail) = tail_ctx {
            ind_promoted.flush_for_tail(&mut pos, x_ptr, trusted_mem);
            let ipt = ind_promoted.passthrough_or_reload(&mut pos, x_ptr, trusted_mem);
            let link0_v = ind_link0.expect("ind_link0 present when tail_ctx is Some");
            let exit_args: [BlockArg; 8] = [
                link0_v.into(),
                ind_pc.into(),
                ind_jl.into(),
                ind_prev_cur.into(),
                ipt.sp.into(),
                ipt.fp.into(),
                ipt.x0.into(),
                ipt.x1.into(),
            ];
            // When `tail_ctx.is_some()`, ONLY `BR` enters `shared_indirect_blk`
            // (`RET` goes straight to `SharedRasExit`), so miss always hits PIC!
            let pic_blk = tail.get_or_create_pic(pos.func);
            pos.ins().jump(pic_blk, &exit_args);
        } else {
            ind_promoted.flush_to_host(&mut pos, x_ptr, trusted_mem);
            emit_store_cur_tag(&mut pos, ctx_ptr, ind_prev_cur, trusted_mem);
            pos.ins().store(trusted_mem, ind_pc, x_ptr, SLOT_PC_OFF);
            let shifted = pos.ins().ishl_imm_u(ind_jl, 8);
            let res = pos.ins().bor_imm_s(shifted, CODE_DONE);
            pos.ins().return_(&[res]);
        }
    }

    // Emit unified `checked[m]` ONLY for members targeted by intra-region edges,
    // `shared_indirect_blk`, or intra-region `TermSvc` fast-path.
    // For `ro_sealed` regions (`cmask.is_none()`), each trampoline is a SINGLE
    // block branching straight to `SharedStopExit` or `member_bodies[m]`!
    for m in 0..n_members {
        let Some((ce, ce_jl, ce_prev_cur, cx, cv, cpv, cmask)) =
            scratch.trampolines.checked[m].take()
        else {
            continue;
        };
        let mem = &region.members[m];
        pos.func.layout.append_block(ce);
        pos.goto_bottom(ce);
        let ce_promoted = PromotedState::from_overlay(&plan, &entry_ro_x, &entry_ro_v, cx, cv);
        let ce_pages = PageCacheState::from_region_params(cpv, false);

        // In normal budgeted mode (`!no_budget`), fold `*irqp` polling into the
        // budget check (zero `*irqp` load per edge; budget underflow returns
        // to host/Wasm which immediately checks `*irqp`). In `no_budget` mode,
        // keep polling `*irqp != 0` on every back-edge.
        let req_jl = (mem.n_insn as i64) + (fwd_budget.dag_max[m] as i64);
        let stop_cond = if let Some(ip) = irqp_ptr {
            let w = pos.ins().load(types::I32, trusted_mem, ip, 0);
            let irq_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, w, 0);
            if !region.header.no_budget() {
                let low_jl = pos
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, ce_jl, req_jl);
                pos.ins().bor(irq_nz, low_jl)
            } else {
                irq_nz
            }
        } else {
            pos.ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, ce_jl, req_jl)
        };

        // Defer `pc_rel.emit_pc_va(mem.start_pc)` into a cold `stop_stub` block
        // so hot intra-region edges and `v2` loop back-edges NEVER materialize
        // a 64-bit PC immediate (`movz/movk` or relocatable literal-pool `ldr`)!
        let stop_stub = pos.func.dfg.make_block();

        if let Some(cur_mask) = cmask {
            let cont_blk = pos.func.dfg.make_block();
            pos.func.layout.append_block(cont_blk);
            pos.ins().brif(stop_cond, stop_stub, &[], cont_blk, &[]);

            pos.goto_bottom(cont_blk);
            let next_mask = emit_non_ro_stale_check(
                &mut pos,
                ctx_ptr,
                mem,
                m,
                cur_mask,
                stop_stub,
                &[],
                trusted_mem,
            );
            let next_jl = if !region.header.no_budget() {
                pos.ins().iadd_imm_s(ce_jl, -(mem.n_insn as i64))
            } else {
                ce_jl
            };
            scratch.jump_args.clear();
            scratch.jump_args.push(next_jl.into());
            ce_promoted.push_jump_args(&mut scratch.jump_args);
            ce_pages.push_region_args(&mut scratch.jump_args);
            scratch.jump_args.push(next_mask.into());
            pos.ins()
                .jump(scratch.member_bodies[m], &scratch.jump_args);
        } else {
            let next_jl = if !region.header.no_budget() {
                pos.ins().iadd_imm_s(ce_jl, -(mem.n_insn as i64))
            } else {
                ce_jl
            };
            scratch.jump_args.clear();
            scratch.jump_args.push(next_jl.into());
            ce_promoted.push_jump_args(&mut scratch.jump_args);
            ce_pages.push_region_args(&mut scratch.jump_args);
            pos.ins().brif(
                stop_cond,
                stop_stub,
                &[],
                scratch.member_bodies[m],
                &scratch.jump_args,
            );
        }

        pos.func.layout.append_block(stop_stub);
        pos.func.layout.set_cold(stop_stub);
        pos.goto_bottom(stop_stub);
        let spc = pc_rel.emit_pc_va(&mut pos, mem.start_pc);
        let stop_ep = SharedStopExit::get_or_create(&mut shared_stop, pos.func, &plan);
        let stop_blk = stop_ep.blk;
        let stop_args = stop_ep.build_args(ce_jl, ce_prev_cur, spc, &ce_promoted);
        pos.ins().jump(stop_blk, &stop_args);
    }

    if let Some(hb) = shared_hb {
        hb.emit_block(
            &mut pos,
            ctx_ptr,
            x_ptr,
            true,
            &plan,
            &entry_ro_x,
            trusted_mem,
        );
    }

    if let Some(se) = shared_stop {
        se.emit_block(&mut pos, ctx_ptr, x_ptr, &plan, &entry_ro_x, trusted_mem);
    }

    if let Some((dispatch_blk, em_param, check_blks_opt)) = deferred_dispatch {
        pos.func.layout.append_block(dispatch_blk);
        pos.goto_bottom(dispatch_blk);
        let bail_blk = pos.func.dfg.make_block();
        let def_call = pos.func.dfg.block_call(bail_blk, &[]);
        if let Some(check_blks) = check_blks_opt {
            let es_blk = entry_stop_info.unwrap().0;
            let table_calls: Vec<BlockCall> = check_blks
                .iter()
                .map(|&cb| pos.func.dfg.block_call(cb, &[]))
                .collect();
            let jt = pos
                .func
                .dfg
                .jump_tables
                .push(JumpTableData::new(def_call, &table_calls));
            pos.ins().br_table(em_param, jt);

            for m in 1..n_members {
                let mem = &region.members[m];
                pos.func.layout.append_block(check_blks[m]);
                pos.goto_bottom(check_blks[m]);
                let is_stale = emit_non_ro_is_stale(&mut pos, ctx_ptr, mem, trusted_mem);
                let spc = pc_rel.emit_pc_va(&mut pos, mem.start_pc);
                let tag = pos.ins().iconst(types::I64, -(m as i64 + 1));
                let ninsn = pos.ins().iconst(types::I64, mem.n_insn as i64);
                scratch.jump_args.clear();
                scratch.jump_args.extend_from_slice(
                    if scratch.trampolines.member_has_sw_loop(m) {
                        init_args_loop.as_slice()
                    } else {
                        scratch.init_args.as_slice()
                    },
                );
                let bit = ((1u32 << (m as u32)) as i32) as i64;
                let mask_m = pos.ins().iconst(types::I32, bit);
                scratch.jump_args.push(mask_m.into());
                pos.ins().brif(
                    is_stale,
                    es_blk,
                    &[spc.into(), tag.into(), ninsn.into()],
                    scratch.member_bodies[m],
                    &scratch.jump_args,
                );
            }
        } else {
            let table_calls: Vec<BlockCall> = scratch
                .member_bodies
                .iter()
                .enumerate()
                .map(|(m, &mb)| {
                    let args = if scratch.trampolines.member_has_sw_loop(m) {
                        init_args_loop.as_slice()
                    } else {
                        scratch.init_args.as_slice()
                    };
                    pos.func.dfg.block_call(mb, args)
                })
                .collect();
            let jt = pos
                .func
                .dfg
                .jump_tables
                .push(JumpTableData::new(def_call, &table_calls));
            pos.ins().br_table(em_param, jt);
        }

        pos.func.layout.append_block(bail_blk);
        pos.func.layout.set_cold(bail_blk);
        pos.goto_bottom(bail_blk);
        in_pt.store_to_mem(&mut pos, x_ptr, trusted_mem);
        let shifted = pos.ins().ishl_imm_u(entry_jl, 8);
        let res = pos.ins().bor_imm_s(shifted, CODE_DONE_STOP);
        pos.ins().return_(&[res]);
    }

    if let Some((es_blk, es_pc, es_tag, es_ninsn)) = entry_stop_info {
        pos.func.layout.append_block(es_blk);
        pos.func.layout.set_cold(es_blk);
        pos.goto_bottom(es_blk);
        in_pt.store_to_mem(&mut pos, x_ptr, trusted_mem);
        emit_store_cur_tag(&mut pos, ctx_ptr, es_tag, trusted_mem);
        pos.ins().store(trusted_mem, es_pc, x_ptr, SLOT_PC_OFF);
        let ret_jl = if !region.header.no_budget() {
            pos.ins().iadd(entry_jl, es_ninsn)
        } else {
            entry_jl
        };
        emit_return_code(&mut pos, ret_jl, CODE_DONE_STOP);
    }

    if let Some(low_blk) = entry_dag_low_blk {
        pos.func.layout.append_block(low_blk);
        pos.func.layout.set_cold(low_blk);
        pos.goto_bottom(low_blk);
        // Cold entry under low remaining budget (`entry_jl < max_entry_dag <= 128`):
        // select `(start_pc, -(em+1), n_insn)` via a tiny linear select chain
        // (1 single cold block, ZERO jump-table or per-member block overhead!),
        // refund `n_insn` back into `entry_jl`, and return `CODE_DONE_STOP`.
        let em = entry_m_param.expect("entry_m_param when n_members > 1");
        let mut spc = pc_rel.emit_pc_va(&mut pos, region.members[0].start_pc);
        let mut ninsn = pos
            .ins()
            .iconst(types::I64, region.members[0].n_insn as i64);
        for m in 1..n_members {
            let eq = pos.ins().icmp_imm_s(IntCC::Equal, em, m as i64);
            let m_pc = pc_rel.emit_pc_va(&mut pos, region.members[m].start_pc);
            let m_ni = pos
                .ins()
                .iconst(types::I64, region.members[m].n_insn as i64);
            spc = pos.ins().select(eq, m_pc, spc);
            ninsn = pos.ins().select(eq, m_ni, ninsn);
        }
        let em64 = pos.ins().uextend(types::I64, em);
        let neg_em = pos.ins().ineg(em64);
        let tag = pos.ins().iadd_imm_s(neg_em, -1);
        in_pt.store_to_mem(&mut pos, x_ptr, trusted_mem);
        emit_store_cur_tag(&mut pos, ctx_ptr, tag, trusted_mem);
        pos.ins().store(trusted_mem, spc, x_ptr, SLOT_PC_OFF);
        let ret_jl = pos.ins().iadd(entry_jl, ninsn);
        emit_return_code(&mut pos, ret_jl, CODE_DONE_STOP);
    }

    let (link_start, link_end) = if let Some(tail) = tail_ctx {
        let TailExitCtx {
            links,
            sig_ref,
            ctx_ptr,
            irqp_ptr,
            shared,
            shared_pic,
            shared_ras,
            ..
        } = tail;
        if let Some(ste) = shared {
            ste.emit_block(
                &mut pos,
                sig_ref,
                ctx_ptr,
                x_ptr,
                irqp_ptr,
                false,
                trusted_mem,
            );
        }
        emit_shared_ras_and_pic_exits(
            &mut pos,
            shared_ras,
            shared_pic,
            sig_ref,
            ctx_ptr,
            x_ptr,
            irqp_ptr,
            true,
            false,
            trusted_mem,
        );
        if let Some(src) = tail_links.as_mut() {
            links.finish_source(src)?
        } else {
            (0, 0)
        }
    } else {
        (0, 0)
    };

    if let Some(out_deltas) = pc_rel_deltas {
        pc_rel.copy_deltas_into(out_deltas);
    }

    Ok((link_start, link_end, max_block_off, in_loop_mask != 0))
}

/// Materialize a lazy SSA operand (`K64`/`K32` constant, raw `I8` bool, or
/// deferred `Add64`/`Sub64` affine offset) into a concrete CLIF `Value`,
/// caching it in `vals[v]` along the dominating linear member backbone.
#[inline]
pub(crate) fn materialize_val(
    pos: &mut FuncCursor<'_>,
    insts: &[WireInst],
    vals: &mut [Option<Value>],
    const_vals: &[Option<u64>],
    bool_vals: &[Option<Value>],
    affine_vals: &[Option<(u16, i64)>],
    inst_i: usize,
    v: u16,
) -> Result<Value, WireError> {
    if v == NO_VAL {
        return Err(WireError::MissingOperand {
            inst: inst_i,
            slot: "operand",
        });
    }
    let idx = v as usize;
    if let Some(val) = vals[idx] {
        return Ok(val);
    }
    if let Some(c) = const_vals[idx] {
        let ty = if insts[idx].ty == IrTy::I32 {
            types::I32
        } else {
            types::I64
        };
        let val = pos.ins().iconst(ty, c as i64);
        vals[idx] = Some(val);
        return Ok(val);
    }
    if let Some(b8) = bool_vals[idx] {
        let val = pos.ins().uextend(types::I32, b8);
        vals[idx] = Some(val);
        return Ok(val);
    }
    if let Some((base_idx, off)) = affine_vals[idx] {
        let base_v = materialize_val(
            pos,
            insts,
            vals,
            const_vals,
            bool_vals,
            affine_vals,
            inst_i,
            base_idx,
        )?;
        let val = if off == 0 {
            base_v
        } else {
            pos.ins().iadd_imm_s(base_v, off)
        };
        vals[idx] = Some(val);
        return Ok(val);
    }
    Err(WireError::TypeMismatch {
        inst: inst_i,
        expected: "value",
    })
}

#[inline]
pub(crate) fn materialize_val_ty(
    pos: &mut FuncCursor<'_>,
    insts: &[WireInst],
    vals: &mut [Option<Value>],
    const_vals: &[Option<u64>],
    bool_vals: &[Option<Value>],
    affine_vals: &[Option<(u16, i64)>],
    inst_i: usize,
    v: u16,
    expected: Type,
) -> Result<Value, WireError> {
    let val = materialize_val(
        pos,
        insts,
        vals,
        const_vals,
        bool_vals,
        affine_vals,
        inst_i,
        v,
    )?;
    if pos.func.dfg.value_type(val) != expected {
        return Err(WireError::TypeMismatch {
            inst: inst_i,
            expected: "matching clif type",
        });
    }
    Ok(val)
}

#[inline]
pub(crate) fn materialize_int_val(
    pos: &mut FuncCursor<'_>,
    insts: &[WireInst],
    vals: &mut [Option<Value>],
    const_vals: &[Option<u64>],
    bool_vals: &[Option<Value>],
    affine_vals: &[Option<(u16, i64)>],
    inst_i: usize,
    v: u16,
) -> Result<Value, WireError> {
    let val = materialize_val(
        pos,
        insts,
        vals,
        const_vals,
        bool_vals,
        affine_vals,
        inst_i,
        v,
    )?;
    let ty = pos.func.dfg.value_type(val);
    if ty != types::I32 && ty != types::I64 {
        return Err(WireError::TypeMismatch {
            inst: inst_i,
            expected: "int",
        });
    }
    Ok(val)
}

/// Materialize a boolean/branch condition operand, returning raw `I8` directly
/// from `bool_vals[v]` (zero `uextend`) whenever available so Cranelift ISLE
/// fuses `cmp + b.cc` / `csel` / `tbz` / `tbnz`.
#[inline]
pub(crate) fn materialize_cond(
    pos: &mut FuncCursor<'_>,
    insts: &[WireInst],
    vals: &mut [Option<Value>],
    const_vals: &[Option<u64>],
    bool_vals: &[Option<Value>],
    affine_vals: &[Option<(u16, i64)>],
    inst_i: usize,
    v: u16,
) -> Result<Value, WireError> {
    if v == NO_VAL {
        return Err(WireError::MissingOperand {
            inst: inst_i,
            slot: "operand",
        });
    }
    let idx = v as usize;
    if let Some(b8) = bool_vals[idx] {
        return Ok(b8);
    }
    let val = materialize_val(
        pos,
        insts,
        vals,
        const_vals,
        bool_vals,
        affine_vals,
        inst_i,
        v,
    )?;
    let ty = pos.func.dfg.value_type(val);
    if ty != types::I8 && ty != types::I32 && ty != types::I64 {
        return Err(WireError::TypeMismatch {
            inst: inst_i,
            expected: "int",
        });
    }
    Ok(val)
}

/// If `cond` is `icmp(NotEqual, band(x, iconst(1 << bit)), iconst(0))`, return
/// the inner `band` value directly so Cranelift AArch64 ISLE matches its
/// single-instruction `tbnz x, #bit, taken` rule on `brif`.
#[inline]
fn unwrap_tbnz_band(dfg: &DataFlowGraph, cond: Value) -> Value {
    let ValueDef::Result(inst, 0) = dfg.value_def(cond) else {
        return cond;
    };
    let InstructionData::IntCompare {
        opcode: Opcode::Icmp,
        cond: IntCC::NotEqual,
        args: [lhs, rhs],
    } = dfg.insts[inst]
    else {
        return cond;
    };
    let iconst_val = |v: Value| -> Option<u64> {
        if let ValueDef::Result(ci, 0) = dfg.value_def(v) {
            if let InstructionData::UnaryImm {
                opcode: Opcode::Iconst,
                imm,
            } = dfg.insts[ci]
            {
                return Some(imm.bits() as u64);
            }
        }
        None
    };
    let candidate = if iconst_val(rhs) == Some(0) {
        lhs
    } else if iconst_val(lhs) == Some(0) {
        rhs
    } else {
        return cond;
    };
    let ValueDef::Result(binst, 0) = dfg.value_def(candidate) else {
        return cond;
    };
    let InstructionData::Binary {
        opcode: Opcode::Band,
        args: [_, mask_v],
    } = dfg.insts[binst]
    else {
        return cond;
    };
    if let Some(n) = iconst_val(mask_v) {
        let ty = dfg.value_type(candidate);
        if n.count_ones() == 1 && n.trailing_zeros() < ty.bits() {
            return candidate;
        }
    }
    cond
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_member_body(
    mut pos: &mut FuncCursor<'_>,
    pc_rel: &mut PcRelEmitter<'_>,
    imms: &[u64],
    insts: &[WireInst],
    pre_guards: Option<(&[(u16, i64)], &[GuardPlan])>,
    flow: &mut MemberFlow<'_>,
    promoted: &mut PromotedState<'_>,
    page_cache: &mut PageCacheState,
    shared_hb: &mut Option<SharedHandback>,
    mut tail_ctx: Option<&mut TailExitCtx>,
    syscall_sig_ref: Option<SigRef>,
    full_hw_perm: bool,
    va_limit_is_4gib: bool,
    sw_same_base_cache: bool,
    is_up: bool,
    ctx_ptr: Value,
    x_ptr: Value,
    mem_ctx: Option<MemAccessCtx>,
    mut cur_jl: Value,
    trusted_mem: MemFlagsData,
    guest_mem: MemFlagsData,
    scratch: &mut MemberScratch,
    pending_traps: &mut PendingTrapRecorder,
) -> Result<(), WireError> {
    let MemberScratch {
        vals,
        const_vals,
        bool_vals,
        affine_vals,
        flags_repr,
        deferred_sets,
        coalesced_bases,
        sw_coalesced_bases,
        sw_counts: counts,
        bitset_skip,
        bitset_roots,
        use_counts,
        k_vals,
        verified_u32_bases,
    } = scratch;
    vals.clear();
    vals.resize(insts.len(), None);
    const_vals.clear();
    const_vals.resize(insts.len(), None);
    bool_vals.clear();
    bool_vals.resize(insts.len(), None);
    affine_vals.clear();
    affine_vals.resize(insts.len(), None);
    flags_repr.clear();
    flags_repr.resize(insts.len(), None);
    deferred_sets.clear();
    verified_u32_bases.clear();
    bitset_skip.clear();
    bitset_roots.clear();
    if insts
        .iter()
        .any(|w| !w.fl_dead() && matches!(w.op, IrOp::Or32 | IrOp::And32))
    {
        detect_const_bitset_chains(imms, insts, use_counts, k_vals, bitset_skip, bitset_roots);
    }
    let mut last_pair: Option<(Value, i32, u64, bool)> = None;
    let mut cached_fp_ok: Option<Value> = None;
    let mut terminated = false;
    let cur_tag = flow.cur_tag();
    let cur_tag_i8: i8 = cur_tag.map_or(-1, |t| t as i8);
    let pack_hb_op_k = |op_k: i64| -> i64 {
        if let Some(tag) = cur_tag {
            (tag << 8) | (op_k & 0xff)
        } else {
            op_k
        }
    };
    let loop_reads_nzcv = flow.v1_loop_head.is_some()
        && insts
            .iter()
            .any(|w| !w.fl_dead() && w.op == IrOp::GetNzcv);
    let first_side_exit_idx = insts.iter().position(|w| {
        !w.fl_dead()
            && (matches!(
                w.op,
                IrOp::SideExit
                    | IrOp::TermSvc
                    | IrOp::MemLoad
                    | IrOp::MemStore
                    | IrOp::MemLoadV
                    | IrOp::MemStoreV
                    | IrOp::AtomicLoad
                    | IrOp::AtomicStore
                    | IrOp::AtomicRmw
                    | IrOp::AtomicCas
            ) || (flow.fp_exact && is_exact_fp_op(w.op) && w.fl_side_fx()))
    });
    let (affine, guard_plans): (&[(u16, i64)], &[GuardPlan]) = if let Some(pg) = pre_guards {
        pg
    } else {
        (&[], &[])
    };
    coalesced_bases.clear();
    sw_coalesced_bases.clear();
    match mem_ctx {
        Some(MemAccessCtx::HwMmu { .. }) => coalesced_bases.resize(insts.len(), None),
        Some(MemAccessCtx::SwDtlb { .. }) => sw_coalesced_bases.resize(insts.len(), None),
        None => {}
    }

    // Approach 3C: intra-member same-base `(is_write, base_ir_val)` SW D-TLB page
    // cache for BOTH `v2` region members AND straight-line `v1` blocks!
    // Gated behind `BuildOpts::sw_same_base_cache` (`opt_level == "speed"` / Tier-1)
    // so cold Tier-0 `"none"` skips the extra basic-block/compile-time overhead.
    // Count only `GuardPlan::Normal` accesses since `Coalesced`/`Skip` clusters
    // use dual-base 2-page translation directly.
    if sw_same_base_cache
        && flow.v1_loop_head.is_none()
        && matches!(mem_ctx, Some(MemAccessCtx::SwDtlb { .. }))
    {
        counts.clear();
        for (i, wi) in insts.iter().enumerate() {
            if wi.fl_dead()
                || wi.op == IrOp::Nop
                || (wi.aux16 & MEM_PAIR_HI) != 0
                || wi.a == NO_VAL
                || !matches!(guard_plans.get(i), Some(GuardPlan::Normal) | None)
            {
                continue;
            }
            let is_write = match wi.op {
                IrOp::MemLoad | IrOp::MemLoadV => false,
                IrOp::MemStore | IrOp::MemStoreV => true,
                _ => continue,
            };
            if page_cache.region_sw_loop_active {
                let want = SwLoopSlotKey {
                    is_write,
                    is_sp_fp: is_sp_fp_base(insts, &affine, wi.a),
                };
                if page_cache
                    .region_sw_loop
                    .iter()
                    .any(|s| s.is_some_and(|slot| slot.key == want))
                {
                    continue;
                }
            }
            let base_id = affine[wi.a as usize].0;
            let key = (is_write, base_id);
            if let Some(entry) = counts.iter_mut().find(|(k, _)| *k == key) {
                entry.1 += 1;
            } else {
                counts.push((key, 1));
            }
        }
        counts.retain(|&(_, c)| c >= 2);
        if counts.len() > 4 {
            counts.sort_by(|a, b| b.1.cmp(&a.1));
            counts.truncate(4);
        }
        page_cache.sw_same_base.clear();
        for &(key, _) in counts.iter() {
            page_cache.sw_same_base.push((key, SwDirCache::ColdInit));
        }
    }

    #[inline]
    fn unmat_const(vals: &[Option<Value>], const_vals: &[Option<u64>], v: u16) -> Option<u64> {
        if v == NO_VAL {
            return None;
        }
        let idx = v as usize;
        if vals[idx].is_none() {
            const_vals[idx]
        } else {
            None
        }
    }

    for (i, wi) in insts.iter().enumerate() {
        if terminated {
            break;
        }
        if wi.fl_dead() || wi.op == IrOp::Nop || bitset_skip.get(i).copied().unwrap_or(false) {
            continue;
        }
        if let Some(bm) = bitset_roots.get(i).copied().flatten() {
            let base_raw = materialize_val(
                pos,
                insts,
                vals,
                const_vals,
                bool_vals,
                affine_vals,
                i,
                bm.base_idx,
            )?;
            bool_vals[i] = Some(emit_const_bitset_test(
                pos,
                base_raw,
                bm.w32,
                bm.min_u,
                bm.max_u,
                bm.mask,
                bm.invert_ne,
            ));
            continue;
        }
        macro_rules! need_val {
            ($v:expr) => {
                materialize_val(pos, insts, vals, const_vals, bool_vals, affine_vals, i, $v)
            };
        }
        macro_rules! need_val_ty {
            ($v:expr, $ty:expr) => {
                materialize_val_ty(
                    pos,
                    insts,
                    vals,
                    const_vals,
                    bool_vals,
                    affine_vals,
                    i,
                    $v,
                    $ty,
                )
            };
        }
        macro_rules! need_int_val {
            ($v:expr) => {
                materialize_int_val(pos, insts, vals, const_vals, bool_vals, affine_vals, i, $v)
            };
        }
        macro_rules! need_cond {
            ($v:expr) => {
                materialize_cond(pos, insts, vals, const_vals, bool_vals, affine_vals, i, $v)
            };
        }
        match wi.op {
            IrOp::Nop => {}
            IrOp::K32 => {
                let raw = (wi.a as u32) | ((wi.b as u32) << 16);
                const_vals[i] = Some((raw as i32 as i64) as u64);
            }
            IrOp::K64 => {
                const_vals[i] = Some(imms[wi.aux16 as usize]);
            }
            IrOp::PcRel => {
                vals[i] = Some(pc_rel.emit_pc_delta(pos, imms[wi.aux16 as usize]));
            }
            IrOp::GetX => {
                if let Some(v) = promoted.cur_x[wi.aux as usize] {
                    vals[i] = Some(v);
                } else {
                    let off = (wi.aux as i32) * 8;
                    vals[i] = Some(pos.ins().load(types::I64, trusted_mem, x_ptr, off));
                }
            }
            IrOp::SetX => {
                let v = need_val!(wi.a)?;
                if wi.fl_sub() {
                    // Cold-only deferred register flush: emitted strictly inside
                    // the immediately following `SideExit` taken arm.
                    deferred_sets.push((wi.aux, v));
                } else if promoted.cur_x[wi.aux as usize].is_some() {
                    promoted.cur_x[wi.aux as usize] = Some(v);
                } else {
                    let off = (wi.aux as i32) * 8;
                    pos.ins().store(trusted_mem, v, x_ptr, off);
                }
            }
            IrOp::GetNzcv => {
                let raw = pos
                    .ins()
                    .load(types::I32, trusted_mem, x_ptr, SLOT_NZCV_OFF);
                vals[i] = Some(pos.ins().uextend(types::I64, raw));
            }
            IrOp::SetNzcv => {
                let v = need_val!(wi.a)?;
                let low = pos.ins().ireduce(types::I32, v);
                pos.ins()
                    .store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
            }
            // ---- 32-bit integer ALU ----
            IrOp::Add32 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        let r = (a as u32).wrapping_add(b as u32) as i32 as i64;
                        const_vals[i] = Some(r as u64);
                    }
                    (_, Some(c)) => {
                        let a = need_val!(wi.a)?;
                        let c32 = c as i32;
                        vals[i] = Some(if c32 == 0 {
                            a
                        } else {
                            pos.ins().iadd_imm_s(a, c32 as i64)
                        });
                    }
                    (Some(c), None) => {
                        let b = need_val!(wi.b)?;
                        let c32 = c as i32;
                        vals[i] = Some(if c32 == 0 {
                            b
                        } else {
                            pos.ins().iadd_imm_s(b, c32 as i64)
                        });
                    }
                    (None, None) => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        vals[i] = Some(pos.ins().iadd(a, b));
                    }
                }
            }
            IrOp::Sub32 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        let r = (a as u32).wrapping_sub(b as u32) as i32 as i64;
                        const_vals[i] = Some(r as u64);
                    }
                    (_, Some(c)) => {
                        let a = need_val!(wi.a)?;
                        let c32 = c as i32;
                        vals[i] = Some(if c32 == 0 {
                            a
                        } else {
                            pos.ins().iadd_imm_s(a, c32.wrapping_neg() as i64)
                        });
                    }
                    (Some(0), None) => {
                        let b = need_val!(wi.b)?;
                        vals[i] = Some(pos.ins().ineg(b));
                    }
                    _ => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        vals[i] = Some(pos.ins().isub(a, b));
                    }
                }
            }
            IrOp::Mul32 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                vals[i] = Some(pos.ins().imul(a, b));
            }
            IrOp::And32 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        let r = ((a as u32) & (b as u32)) as i32 as i64;
                        const_vals[i] = Some(r as u64);
                    }
                    (_, Some(c)) => {
                        let c32 = c as i32;
                        if c32 == 0 {
                            const_vals[i] = Some(0);
                        } else {
                            let a = need_val!(wi.a)?;
                            vals[i] = Some(if c32 == -1 {
                                a
                            } else {
                                pos.ins().band_imm_s(a, c32 as i64)
                            });
                        }
                    }
                    (Some(c), None) => {
                        let c32 = c as i32;
                        if c32 == 0 {
                            const_vals[i] = Some(0);
                        } else {
                            let b = need_val!(wi.b)?;
                            vals[i] = Some(if c32 == -1 {
                                b
                            } else {
                                pos.ins().band_imm_s(b, c32 as i64)
                            });
                        }
                    }
                    (None, None) => {
                        if let (Some(ba), Some(bb)) =
                            (bool_vals[wi.a as usize], bool_vals[wi.b as usize])
                        {
                            bool_vals[i] = Some(pos.ins().band(ba, bb));
                        } else {
                            let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                            vals[i] = Some(pos.ins().band(a, b));
                        }
                    }
                }
            }
            IrOp::Or32 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        let r = ((a as u32) | (b as u32)) as i32 as i64;
                        const_vals[i] = Some(r as u64);
                    }
                    (_, Some(c)) => {
                        let c32 = c as i32;
                        if c32 == -1 {
                            const_vals[i] = Some((-1i64) as u64);
                        } else {
                            let a = need_val!(wi.a)?;
                            vals[i] = Some(if c32 == 0 {
                                a
                            } else {
                                pos.ins().bor_imm_s(a, c32 as i64)
                            });
                        }
                    }
                    (Some(c), None) => {
                        let c32 = c as i32;
                        if c32 == -1 {
                            const_vals[i] = Some((-1i64) as u64);
                        } else {
                            let b = need_val!(wi.b)?;
                            vals[i] = Some(if c32 == 0 {
                                b
                            } else {
                                pos.ins().bor_imm_s(b, c32 as i64)
                            });
                        }
                    }
                    (None, None) => {
                        if let (Some(ba), Some(bb)) =
                            (bool_vals[wi.a as usize], bool_vals[wi.b as usize])
                        {
                            bool_vals[i] = Some(pos.ins().bor(ba, bb));
                        } else {
                            let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                            vals[i] = Some(pos.ins().bor(a, b));
                        }
                    }
                }
            }
            IrOp::Xor32 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        let r = ((a as u32) ^ (b as u32)) as i32 as i64;
                        const_vals[i] = Some(r as u64);
                    }
                    (_, Some(c)) => {
                        let a = need_val!(wi.a)?;
                        let c32 = c as i32;
                        vals[i] = Some(if c32 == 0 {
                            a
                        } else {
                            pos.ins().bxor_imm_s(a, c32 as i64)
                        });
                    }
                    (Some(c), None) => {
                        let b = need_val!(wi.b)?;
                        let c32 = c as i32;
                        vals[i] = Some(if c32 == 0 {
                            b
                        } else {
                            pos.ins().bxor_imm_s(b, c32 as i64)
                        });
                    }
                    (None, None) => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        vals[i] = Some(pos.ins().bxor(a, b));
                    }
                }
            }
            IrOp::Shl32 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let sh = (c & 31) as u32;
                    if let Some(a) = unmat_const(vals, const_vals, wi.a) {
                        const_vals[i] = Some(((a as u32).wrapping_shl(sh) as i32 as i64) as u64);
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if sh == 0 {
                            a
                        } else {
                            pos.ins().ishl_imm_u(a, sh as i64)
                        });
                    }
                } else {
                    let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                    vals[i] = Some(pos.ins().ishl(a, b));
                }
            }
            IrOp::ShrU32 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let sh = (c & 31) as u32;
                    if let Some(a) = unmat_const(vals, const_vals, wi.a) {
                        const_vals[i] = Some(((a as u32).wrapping_shr(sh) as i32 as i64) as u64);
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if sh == 0 {
                            a
                        } else {
                            pos.ins().ushr_imm_u(a, sh as i64)
                        });
                    }
                } else {
                    let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                    vals[i] = Some(pos.ins().ushr(a, b));
                }
            }
            IrOp::ShrS32 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let sh = (c & 31) as u32;
                    if let Some(a) = unmat_const(vals, const_vals, wi.a) {
                        const_vals[i] = Some(((a as i32).wrapping_shr(sh) as i64) as u64);
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if sh == 0 {
                            a
                        } else {
                            pos.ins().sshr_imm_u(a, sh as i64)
                        });
                    }
                } else {
                    let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                    vals[i] = Some(pos.ins().sshr(a, b));
                }
            }
            IrOp::Rotr32 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let sh = (c & 31) as u32;
                    if let Some(a) = unmat_const(vals, const_vals, wi.a) {
                        const_vals[i] = Some(((a as u32).rotate_right(sh) as i32 as i64) as u64);
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if sh == 0 {
                            a
                        } else {
                            pos.ins().rotr_imm_u(a, sh as i64)
                        });
                    }
                } else {
                    let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                    vals[i] = Some(pos.ins().rotr(a, b));
                }
            }
            IrOp::Clz32 => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().clz(a));
            }
            IrOp::Ctz32 => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().ctz(a));
            }
            IrOp::Udiv32 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                vals[i] = Some(emit_safe_udiv(&mut pos, types::I32, a, b));
            }
            IrOp::Sdiv32 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                vals[i] = Some(emit_safe_sdiv(&mut pos, types::I32, a, b));
            }
            IrOp::Eqz32 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.a) {
                    const_vals[i] = Some(if (c as u32) == 0 { 1 } else { 0 });
                } else if wi.a != NO_VAL && vals[wi.a as usize].is_none() {
                    if let Some(b8) = bool_vals[wi.a as usize] {
                        bool_vals[i] = Some(pos.ins().icmp_imm_s(IntCC::Equal, b8, 0));
                    } else {
                        let a = need_val!(wi.a)?;
                        bool_vals[i] = Some(pos.ins().icmp_imm_s(IntCC::Equal, a, 0));
                    }
                } else {
                    let a = need_val!(wi.a)?;
                    bool_vals[i] = Some(pos.ins().icmp_imm_s(IntCC::Equal, a, 0));
                }
            }
            IrOp::Cmp32 => {
                let cc = IrCmp::from_u8(wi.aux)?.to_int_cc();
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                let cmp = match (ca, cb) {
                    (_, Some(c)) => {
                        let a = need_val!(wi.a)?;
                        pos.ins().icmp_imm_s(cc, a, (c as i32) as i64)
                    }
                    (Some(c), None) => {
                        let b = need_val!(wi.b)?;
                        pos.ins().icmp_imm_s(cc.swap_args(), b, (c as i32) as i64)
                    }
                    (None, None) => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        pos.ins().icmp(cc, a, b)
                    }
                };
                bool_vals[i] = Some(cmp);
            }
            IrOp::Sel32 => {
                let (a, b, c) = (need_val!(wi.a)?, need_val!(wi.b)?, need_cond!(wi.c)?);
                vals[i] = Some(pos.ins().select(c, a, b));
            }
            // ---- 64-bit integer ALU ----
            IrOp::Add64 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        const_vals[i] = Some(a.wrapping_add(b));
                    }
                    (_, Some(c)) => {
                        let off = c as i64;
                        let a_idx = wi.a as usize;
                        if off == 0 {
                            if let Some(v) = vals[a_idx] {
                                vals[i] = Some(v);
                            } else if let Some(av) = affine_vals[a_idx] {
                                affine_vals[i] = Some(av);
                            } else {
                                vals[i] = Some(need_val!(wi.a)?);
                            }
                        } else if vals[a_idx].is_none() {
                            if let Some((base, prev_off)) = affine_vals[a_idx] {
                                affine_vals[i] = Some((base, prev_off.wrapping_add(off)));
                            } else {
                                affine_vals[i] = Some((wi.a, off));
                            }
                        } else {
                            affine_vals[i] = Some((wi.a, off));
                        }
                    }
                    (Some(c), None) => {
                        let off = c as i64;
                        let b_idx = wi.b as usize;
                        if off == 0 {
                            if let Some(v) = vals[b_idx] {
                                vals[i] = Some(v);
                            } else if let Some(av) = affine_vals[b_idx] {
                                affine_vals[i] = Some(av);
                            } else {
                                vals[i] = Some(need_val!(wi.b)?);
                            }
                        } else if vals[b_idx].is_none() {
                            if let Some((base, prev_off)) = affine_vals[b_idx] {
                                affine_vals[i] = Some((base, prev_off.wrapping_add(off)));
                            } else {
                                affine_vals[i] = Some((wi.b, off));
                            }
                        } else {
                            affine_vals[i] = Some((wi.b, off));
                        }
                    }
                    (None, None) => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        vals[i] = Some(pos.ins().iadd(a, b));
                    }
                }
            }
            IrOp::Sub64 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        const_vals[i] = Some(a.wrapping_sub(b));
                    }
                    (_, Some(c)) => {
                        let neg = (c as i64).wrapping_neg();
                        let a_idx = wi.a as usize;
                        if neg == 0 {
                            if let Some(v) = vals[a_idx] {
                                vals[i] = Some(v);
                            } else if let Some(av) = affine_vals[a_idx] {
                                affine_vals[i] = Some(av);
                            } else {
                                vals[i] = Some(need_val!(wi.a)?);
                            }
                        } else if vals[a_idx].is_none() {
                            if let Some((base, prev_off)) = affine_vals[a_idx] {
                                affine_vals[i] = Some((base, prev_off.wrapping_add(neg)));
                            } else {
                                affine_vals[i] = Some((wi.a, neg));
                            }
                        } else {
                            affine_vals[i] = Some((wi.a, neg));
                        }
                    }
                    (Some(0), None) => {
                        let b = need_val!(wi.b)?;
                        vals[i] = Some(pos.ins().ineg(b));
                    }
                    _ => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        vals[i] = Some(pos.ins().isub(a, b));
                    }
                }
            }
            IrOp::Mul64 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                vals[i] = Some(pos.ins().imul(a, b));
            }
            IrOp::Mulhu64 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                vals[i] = Some(pos.ins().umulhi(a, b));
            }
            IrOp::Mulhs64 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                vals[i] = Some(pos.ins().smulhi(a, b));
            }
            IrOp::And64 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        const_vals[i] = Some(a & b);
                    }
                    (_, Some(c)) => {
                        if c == 0 {
                            const_vals[i] = Some(0);
                        } else {
                            let a = need_val!(wi.a)?;
                            vals[i] = Some(if c == u64::MAX {
                                a
                            } else {
                                pos.ins().band_imm_s(a, c as i64)
                            });
                        }
                    }
                    (Some(c), None) => {
                        if c == 0 {
                            const_vals[i] = Some(0);
                        } else {
                            let b = need_val!(wi.b)?;
                            vals[i] = Some(if c == u64::MAX {
                                b
                            } else {
                                pos.ins().band_imm_s(b, c as i64)
                            });
                        }
                    }
                    (None, None) => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        vals[i] = Some(pos.ins().band(a, b));
                    }
                }
            }
            IrOp::Or64 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        const_vals[i] = Some(a | b);
                    }
                    (_, Some(c)) => {
                        if c == u64::MAX {
                            const_vals[i] = Some(u64::MAX);
                        } else {
                            let a = need_val!(wi.a)?;
                            vals[i] = Some(if c == 0 {
                                a
                            } else {
                                pos.ins().bor_imm_s(a, c as i64)
                            });
                        }
                    }
                    (Some(c), None) => {
                        if c == u64::MAX {
                            const_vals[i] = Some(u64::MAX);
                        } else {
                            let b = need_val!(wi.b)?;
                            vals[i] = Some(if c == 0 {
                                b
                            } else {
                                pos.ins().bor_imm_s(b, c as i64)
                            });
                        }
                    }
                    (None, None) => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        vals[i] = Some(pos.ins().bor(a, b));
                    }
                }
            }
            IrOp::Xor64 => {
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                match (ca, cb) {
                    (Some(a), Some(b)) => {
                        const_vals[i] = Some(a ^ b);
                    }
                    (_, Some(c)) => {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if c == 0 {
                            a
                        } else {
                            pos.ins().bxor_imm_s(a, c as i64)
                        });
                    }
                    (Some(c), None) => {
                        let b = need_val!(wi.b)?;
                        vals[i] = Some(if c == 0 {
                            b
                        } else {
                            pos.ins().bxor_imm_s(b, c as i64)
                        });
                    }
                    (None, None) => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        vals[i] = Some(pos.ins().bxor(a, b));
                    }
                }
            }
            IrOp::Shl64 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let sh = (c & 63) as u32;
                    if let Some(a) = unmat_const(vals, const_vals, wi.a) {
                        const_vals[i] = Some(a.wrapping_shl(sh));
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if sh == 0 {
                            a
                        } else {
                            pos.ins().ishl_imm_u(a, sh as i64)
                        });
                    }
                } else {
                    let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                    vals[i] = Some(pos.ins().ishl(a, b));
                }
            }
            IrOp::ShrU64 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let sh = (c & 63) as u32;
                    if let Some(a) = unmat_const(vals, const_vals, wi.a) {
                        const_vals[i] = Some(a.wrapping_shr(sh));
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if sh == 0 {
                            a
                        } else {
                            pos.ins().ushr_imm_u(a, sh as i64)
                        });
                    }
                } else {
                    let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                    vals[i] = Some(pos.ins().ushr(a, b));
                }
            }
            IrOp::ShrS64 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let sh = (c & 63) as u32;
                    if let Some(a) = unmat_const(vals, const_vals, wi.a) {
                        const_vals[i] = Some((a as i64).wrapping_shr(sh) as u64);
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if sh == 0 {
                            a
                        } else {
                            pos.ins().sshr_imm_u(a, sh as i64)
                        });
                    }
                } else {
                    let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                    vals[i] = Some(pos.ins().sshr(a, b));
                }
            }
            IrOp::Rotr64 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let sh = (c & 63) as u32;
                    if let Some(a) = unmat_const(vals, const_vals, wi.a) {
                        const_vals[i] = Some(a.rotate_right(sh));
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(if sh == 0 {
                            a
                        } else {
                            pos.ins().rotr_imm_u(a, sh as i64)
                        });
                    }
                } else {
                    let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                    vals[i] = Some(pos.ins().rotr(a, b));
                }
            }
            IrOp::Clz64 => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().clz(a));
            }
            IrOp::Ctz64 => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().ctz(a));
            }
            IrOp::Udiv64 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                vals[i] = Some(emit_safe_udiv(&mut pos, types::I64, a, b));
            }
            IrOp::Sdiv64 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                vals[i] = Some(emit_safe_sdiv(&mut pos, types::I64, a, b));
            }
            IrOp::Eqz64 => {
                if let Some(c) = unmat_const(vals, const_vals, wi.a) {
                    const_vals[i] = Some(if c == 0 { 1 } else { 0 });
                } else {
                    let a = need_val!(wi.a)?;
                    bool_vals[i] = Some(pos.ins().icmp_imm_s(IntCC::Equal, a, 0));
                }
            }
            IrOp::Cmp64 => {
                let cc = IrCmp::from_u8(wi.aux)?.to_int_cc();
                let cb = unmat_const(vals, const_vals, wi.b);
                let ca = unmat_const(vals, const_vals, wi.a);
                let cmp = match (ca, cb) {
                    (_, Some(c)) => {
                        let a = need_val!(wi.a)?;
                        pos.ins().icmp_imm_s(cc, a, c as i64)
                    }
                    (Some(c), None) => {
                        let b = need_val!(wi.b)?;
                        pos.ins().icmp_imm_s(cc.swap_args(), b, c as i64)
                    }
                    (None, None) => {
                        let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                        pos.ins().icmp(cc, a, b)
                    }
                };
                bool_vals[i] = Some(cmp);
            }
            IrOp::Sel64 => {
                let (a, b, c) = (need_val!(wi.a)?, need_val!(wi.b)?, need_cond!(wi.c)?);
                vals[i] = Some(pos.ins().select(c, a, b));
            }
            // ---- Width / sign conversions & bit-reverse ----
            IrOp::Wrap32 => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().ireduce(types::I32, a));
            }
            IrOp::Zext32 => {
                if wi.a != NO_VAL && vals[wi.a as usize].is_none() {
                    if let Some(b8) = bool_vals[wi.a as usize] {
                        vals[i] = Some(pos.ins().uextend(types::I64, b8));
                    } else {
                        let a = need_val!(wi.a)?;
                        vals[i] = Some(pos.ins().uextend(types::I64, a));
                    }
                } else {
                    let a = need_val!(wi.a)?;
                    vals[i] = Some(pos.ins().uextend(types::I64, a));
                }
            }
            IrOp::Sext32 => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().sextend(types::I64, a));
            }
            IrOp::Sext8_64 => {
                let a = need_val!(wi.a)?;
                let t = pos.ins().ireduce(types::I8, a);
                vals[i] = Some(pos.ins().sextend(types::I64, t));
            }
            IrOp::Sext16_64 => {
                let a = need_val!(wi.a)?;
                let t = pos.ins().ireduce(types::I16, a);
                vals[i] = Some(pos.ins().sextend(types::I64, t));
            }
            IrOp::Sext32_64 => {
                let a = need_val!(wi.a)?;
                let t = pos.ins().ireduce(types::I32, a);
                vals[i] = Some(pos.ins().sextend(types::I64, t));
            }
            IrOp::Rev1 => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(emit_rev1(&mut pos, a, wi.aux, wi.fl_w32())?);
            }
            // ---- First-class lazy flags ----
            IrOp::FlagsSub => {
                let a = need_val!(wi.a)?;
                let b = if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let imm = if wi.fl_w32() {
                        (c as i32) as i64
                    } else {
                        c as i64
                    };
                    FlagRhs::Const(imm)
                } else {
                    FlagRhs::Val(need_val!(wi.b)?)
                };
                flags_repr[i] = Some(LazyFlag::Sub {
                    a,
                    b,
                    w32: wi.fl_w32(),
                });
            }
            IrOp::FlagsAdd => {
                let a = need_val!(wi.a)?;
                let b = if let Some(c) = unmat_const(vals, const_vals, wi.b) {
                    let imm = if wi.fl_w32() {
                        (c as i32) as i64
                    } else {
                        c as i64
                    };
                    FlagRhs::Const(imm)
                } else {
                    FlagRhs::Val(need_val!(wi.b)?)
                };
                flags_repr[i] = Some(LazyFlag::Add {
                    a,
                    b,
                    w32: wi.fl_w32(),
                });
            }
            IrOp::FlagsLogic => {
                let a = need_val!(wi.a)?;
                flags_repr[i] = Some(LazyFlag::Logic {
                    res: a,
                    w32: wi.fl_w32(),
                });
            }
            IrOp::FlagsCcmp => {
                let cond = need_cond!(wi.a)?;
                if wi.b == NO_VAL || flags_repr[wi.b as usize].is_none() {
                    return Err(WireError::TypeMismatch {
                        inst: i,
                        expected: "flags",
                    });
                }
                flags_repr[i] = Some(LazyFlag::Ccmp {
                    cond,
                    cond_ir: wi.a,
                    inner: wi.b as usize,
                    def_nzcv4: wi.aux & 0xf,
                });
            }
            IrOp::FlagsExact => {
                let nzcv64 = need_val!(wi.a)?;
                flags_repr[i] = Some(LazyFlag::Exact { nzcv64 });
            }
            IrOp::TestCond => {
                if wi.a == NO_VAL || flags_repr[wi.a as usize].is_none() {
                    return Err(WireError::TypeMismatch {
                        inst: i,
                        expected: "flags",
                    });
                }
                match emit_test_cond_with_ir(&mut pos, insts, &flags_repr, wi.a as usize, wi.aux16)? {
                    TestCondVal::Const(c) => const_vals[i] = Some(c),
                    TestCondVal::Bool8(b8) => bool_vals[i] = Some(b8),
                    TestCondVal::I32(v) => vals[i] = Some(v),
                }
            }
            IrOp::PackNzcv => {
                if wi.a == NO_VAL || flags_repr[wi.a as usize].is_none() {
                    return Err(WireError::TypeMismatch {
                        inst: i,
                        expected: "flags",
                    });
                }
                let packed = emit_pack_nzcv(&mut pos, &flags_repr, wi.a as usize)?;
                vals[i] = Some(packed);
            }
            // ---- First-class SSA memory ops (`hw_mmu` or Software D-TLB) ----
            IrOp::MemLoad => {
                let sz_log2 = wi.aux16 & MEM_SZ_MASK;
                let size = 1u64 << sz_log2;
                let is_signed = (wi.aux16 & MEM_SIGNED) != 0;
                let is_w32_mask = (wi.aux16 & MEM_W32_MASK) != 0;
                let is_pair_lo = (wi.aux16 & MEM_PAIR_LO) != 0;
                let is_pair_hi = (wi.aux16 & MEM_PAIR_HI) != 0;
                if is_pair_lo && is_pair_hi {
                    return Err(WireError::InvalidMemSize {
                        inst: i,
                        sz_log2: wi.aux16,
                    });
                }

                let (eff_addr, eff_off, mem_flags) = if is_pair_hi {
                    let (base_ptr, base_off, exp_sz, exp_write) =
                        last_pair.take().ok_or(WireError::MissingOperand {
                            inst: i,
                            slot: "pair_ptr",
                        })?;
                    if exp_sz != size {
                        return Err(WireError::InvalidMemSize { inst: i, sz_log2 });
                    }
                    if exp_write {
                        return Err(WireError::TypeMismatch {
                            inst: i,
                            expected: "pair_lo load",
                        });
                    }
                    if let Some(off_hi) = base_off.checked_add(size as i32) {
                        (base_ptr, off_hi, guest_mem)
                    } else {
                        (
                            pos.ins()
                                .iadd_imm_s(base_ptr, (base_off as i64) + (size as i64)),
                            0,
                            guest_mem,
                        )
                    }
                } else {
                    let check_sz = if is_pair_lo { size * 2 } else { size };
                    let (ptr, off, mf) = match mem_ctx {
                        Some(MemAccessCtx::HwMmu {
                            ctx_ptr,
                            gva_ptr,
                            perm_ptr,
                            va_limit,
                            is_mem32,
                            inline_cold_sw_probe,
                            guard_page,
                        }) => {
                            let gp_res = if guard_page {
                                emit_hw_mmu_guard_page_guard(
                                    pos,
                                    i,
                                    wi.a,
                                    size,
                                    is_pair_lo,
                                    flow.v1_loop_head.is_some() || page_cache.region_sw_loop_active,
                                    insts,
                                    vals,
                                    const_vals,
                                    bool_vals,
                                    affine_vals,
                                    &affine,
                                    verified_u32_bases,
                                    pending_traps,
                                    ctx_ptr,
                                    gva_ptr,
                                    x_ptr,
                                    cur_jl,
                                    wi.aux,
                                    cur_tag_i8,
                                    pack_hb_op_k(wi.aux as i64),
                                    wi.b,
                                    &flags_repr,
                                    deferred_sets.is_empty(),
                                    promoted,
                                    shared_hb,
                                    trusted_mem,
                                )?
                            } else {
                                None
                            };
                            if let Some((p, o, tc)) = gp_res {
                                (p, o, MemFlagsData::new().with_trap_code(Some(tc)))
                            } else {
                                let (eff_perm, eff_lim) = if guard_page {
                                    let p = pos
                                        .ins()
                                        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                                    let l = if full_hw_perm && va_limit_is_4gib {
                                        ctx_ptr
                                    } else {
                                        pos.ins().load(
                                            types::I64,
                                            trusted_mem,
                                            ctx_ptr,
                                            CTX_HW_VA_LIMIT_OFF,
                                        )
                                    };
                                    (p, l)
                                } else {
                                    (perm_ptr, va_limit)
                                };
                                let (p, o) = emit_planned_mem_guard(
                                    pos,
                                    i,
                                    wi.a,
                                    check_sz,
                                    1, // R bit
                                    insts,
                                    vals,
                                    const_vals,
                                    bool_vals,
                                    affine_vals,
                                    &affine,
                                    guard_plans[i],
                                    coalesced_bases,
                                    page_cache,
                                    full_hw_perm,
                                    va_limit_is_4gib,
                                    ctx_ptr,
                                    gva_ptr,
                                    eff_perm,
                                    eff_lim,
                                    is_mem32,
                                    inline_cold_sw_probe,
                                    x_ptr,
                                    cur_jl,
                                    pack_hb_op_k(wi.aux as i64),
                                    wi.b,
                                    &flags_repr,
                                    promoted,
                                    shared_hb,
                                    trusted_mem,
                                )?;
                                (p, o, guest_mem)
                            }
                        }
                        Some(MemAccessCtx::SwDtlb {
                            ctx_ptr,
                            mem0_ptr,
                            mem0_safe_limit,
                            mem0_page_excl,
                            tlb_r_ptr,
                            is_mem32,
                            ..
                        }) => (
                            emit_sw_dtlb_access(
                                pos,
                                i,
                                wi.a,
                                check_sz,
                                false,
                                insts,
                                vals,
                                const_vals,
                                bool_vals,
                                affine_vals,
                                &affine,
                                &guard_plans,
                                sw_coalesced_bases,
                                page_cache,
                                ctx_ptr,
                                mem0_ptr,
                                mem0_safe_limit,
                                mem0_page_excl,
                                tlb_r_ptr,
                                is_mem32,
                                x_ptr,
                                cur_jl,
                                pack_hb_op_k(wi.aux as i64),
                                wi.b,
                                &flags_repr,
                                promoted,
                                shared_hb,
                                trusted_mem,
                            )?,
                            0i32,
                            guest_mem,
                        ),
                        None => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                    };
                    last_pair = if is_pair_lo {
                        Some((ptr, off, size, false))
                    } else {
                        None
                    };
                    (ptr, off, mf)
                };

                let loaded = if wi.fl_w32() {
                    match sz_log2 {
                        0 => {
                            if is_signed {
                                pos.ins().sload8(types::I32, mem_flags, eff_addr, eff_off)
                            } else {
                                pos.ins().uload8(types::I32, mem_flags, eff_addr, eff_off)
                            }
                        }
                        1 => {
                            if is_signed {
                                pos.ins().sload16(types::I32, mem_flags, eff_addr, eff_off)
                            } else {
                                pos.ins().uload16(types::I32, mem_flags, eff_addr, eff_off)
                            }
                        }
                        2 => pos.ins().load(types::I32, mem_flags, eff_addr, eff_off),
                        _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                    }
                } else {
                    match sz_log2 {
                        0 => {
                            if is_signed && is_w32_mask {
                                let v32 =
                                    pos.ins().sload8(types::I32, mem_flags, eff_addr, eff_off);
                                pos.ins().uextend(types::I64, v32)
                            } else if is_signed {
                                pos.ins().sload8(types::I64, mem_flags, eff_addr, eff_off)
                            } else {
                                pos.ins().uload8(types::I64, mem_flags, eff_addr, eff_off)
                            }
                        }
                        1 => {
                            if is_signed && is_w32_mask {
                                let v32 =
                                    pos.ins().sload16(types::I32, mem_flags, eff_addr, eff_off);
                                pos.ins().uextend(types::I64, v32)
                            } else if is_signed {
                                pos.ins().sload16(types::I64, mem_flags, eff_addr, eff_off)
                            } else {
                                pos.ins().uload16(types::I64, mem_flags, eff_addr, eff_off)
                            }
                        }
                        2 => {
                            if is_signed {
                                pos.ins().sload32(mem_flags, eff_addr, eff_off)
                            } else {
                                pos.ins().uload32(mem_flags, eff_addr, eff_off)
                            }
                        }
                        3 => pos.ins().load(types::I64, mem_flags, eff_addr, eff_off),
                        _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                    }
                };
                vals[i] = Some(loaded);
            }
            IrOp::MemStore => {
                let sz_log2 = wi.aux16 & MEM_SZ_MASK;
                let size = 1u64 << sz_log2;
                let is_pair_lo = (wi.aux16 & MEM_PAIR_LO) != 0;
                let is_pair_hi = (wi.aux16 & MEM_PAIR_HI) != 0;
                if is_pair_lo && is_pair_hi {
                    return Err(WireError::InvalidMemSize {
                        inst: i,
                        sz_log2: wi.aux16,
                    });
                }
                let store_val = if sz_log2 == 3 {
                    need_val_ty!(wi.b, types::I64)?
                } else {
                    need_int_val!(wi.b)?
                };

                let (eff_addr, eff_off, mem_flags) = if is_pair_hi {
                    let (base_ptr, base_off, exp_sz, exp_write) =
                        last_pair.take().ok_or(WireError::MissingOperand {
                            inst: i,
                            slot: "pair_ptr",
                        })?;
                    if exp_sz != size {
                        return Err(WireError::InvalidMemSize { inst: i, sz_log2 });
                    }
                    if !exp_write {
                        return Err(WireError::TypeMismatch {
                            inst: i,
                            expected: "pair_lo store",
                        });
                    }
                    if let Some(off_hi) = base_off.checked_add(size as i32) {
                        (base_ptr, off_hi, guest_mem)
                    } else {
                        (
                            pos.ins()
                                .iadd_imm_s(base_ptr, (base_off as i64) + (size as i64)),
                            0,
                            guest_mem,
                        )
                    }
                } else {
                    let check_sz = if is_pair_lo { size * 2 } else { size };
                    let (ptr, off, mf) = match mem_ctx {
                        Some(MemAccessCtx::HwMmu {
                            ctx_ptr,
                            gva_ptr,
                            perm_ptr,
                            va_limit,
                            is_mem32,
                            inline_cold_sw_probe,
                            guard_page,
                        }) => {
                            let gp_res = if guard_page {
                                emit_hw_mmu_guard_page_guard(
                                    pos,
                                    i,
                                    wi.a,
                                    size,
                                    is_pair_lo,
                                    flow.v1_loop_head.is_some() || page_cache.region_sw_loop_active,
                                    insts,
                                    vals,
                                    const_vals,
                                    bool_vals,
                                    affine_vals,
                                    &affine,
                                    verified_u32_bases,
                                    pending_traps,
                                    ctx_ptr,
                                    gva_ptr,
                                    x_ptr,
                                    cur_jl,
                                    wi.aux,
                                    cur_tag_i8,
                                    pack_hb_op_k(wi.aux as i64),
                                    wi.c,
                                    &flags_repr,
                                    deferred_sets.is_empty(),
                                    promoted,
                                    shared_hb,
                                    trusted_mem,
                                )?
                            } else {
                                None
                            };
                            if let Some((p, o, tc)) = gp_res {
                                (p, o, MemFlagsData::new().with_trap_code(Some(tc)))
                            } else {
                                let (eff_perm, eff_lim) = if guard_page {
                                    let p = pos
                                        .ins()
                                        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                                    let l = if full_hw_perm && va_limit_is_4gib {
                                        ctx_ptr
                                    } else {
                                        pos.ins().load(
                                            types::I64,
                                            trusted_mem,
                                            ctx_ptr,
                                            CTX_HW_VA_LIMIT_OFF,
                                        )
                                    };
                                    (p, l)
                                } else {
                                    (perm_ptr, va_limit)
                                };
                                let (p, o) = emit_planned_mem_guard(
                                    pos,
                                    i,
                                    wi.a,
                                    check_sz,
                                    2, // W bit
                                    insts,
                                    vals,
                                    const_vals,
                                    bool_vals,
                                    affine_vals,
                                    &affine,
                                    guard_plans[i],
                                    coalesced_bases,
                                    page_cache,
                                    full_hw_perm,
                                    va_limit_is_4gib,
                                    ctx_ptr,
                                    gva_ptr,
                                    eff_perm,
                                    eff_lim,
                                    is_mem32,
                                    inline_cold_sw_probe,
                                    x_ptr,
                                    cur_jl,
                                    pack_hb_op_k(wi.aux as i64),
                                    wi.c,
                                    &flags_repr,
                                    promoted,
                                    shared_hb,
                                    trusted_mem,
                                )?;
                                (p, o, guest_mem)
                            }
                        }
                        Some(MemAccessCtx::SwDtlb {
                            ctx_ptr,
                            mem0_ptr,
                            mem0_safe_limit,
                            mem0_page_excl,
                            tlb_w_ptr,
                            is_mem32,
                            ..
                        }) => (
                            emit_sw_dtlb_access(
                                pos,
                                i,
                                wi.a,
                                check_sz,
                                true,
                                insts,
                                vals,
                                const_vals,
                                bool_vals,
                                affine_vals,
                                &affine,
                                &guard_plans,
                                sw_coalesced_bases,
                                page_cache,
                                ctx_ptr,
                                mem0_ptr,
                                mem0_safe_limit,
                                mem0_page_excl,
                                tlb_w_ptr,
                                is_mem32,
                                x_ptr,
                                cur_jl,
                                pack_hb_op_k(wi.aux as i64),
                                wi.c,
                                &flags_repr,
                                promoted,
                                shared_hb,
                                trusted_mem,
                            )?,
                            0i32,
                            guest_mem,
                        ),
                        None => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                    };
                    last_pair = if is_pair_lo {
                        Some((ptr, off, size, true))
                    } else {
                        None
                    };
                    (ptr, off, mf)
                };

                match sz_log2 {
                    0 => {
                        pos.ins().istore8(mem_flags, store_val, eff_addr, eff_off);
                    }
                    1 => {
                        pos.ins().istore16(mem_flags, store_val, eff_addr, eff_off);
                    }
                    2 => {
                        pos.ins().istore32(mem_flags, store_val, eff_addr, eff_off);
                    }
                    3 => {
                        pos.ins().store(mem_flags, store_val, eff_addr, eff_off);
                    }
                    _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                }
            }
            // ---- Control flow: side exits, budget refund, and terminators ----
            IrOp::RefundJl => {
                let cond = need_cond!(wi.a)?;
                if !flow.no_budget && wi.aux != 0 {
                    let k_add = pos.ins().iconst(types::I64, wi.aux as i64);
                    let k_zero = pos.ins().iconst(types::I64, 0);
                    let delta = pos.ins().select(cond, k_add, k_zero);
                    cur_jl = pos.ins().iadd(cur_jl, delta);
                }
            }
            IrOp::SideExit => {
                last_pair = None;
                let raw_cond = need_cond!(wi.a)?;
                let cond = unwrap_tbnz_band(&pos.func.dfg, raw_cond);
                let target = imms[wi.aux16 as usize];

                let exit_blk = pos.func.dfg.make_block();
                let cont_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(cont_blk);
                pos.func.layout.append_block(exit_blk);
                pos.func.layout.set_cold(exit_blk);

                pos.ins().brif(cond, exit_blk, &[], cont_blk, &[]);

                pos.goto_bottom(exit_blk);
                let no_budget = flow.no_budget;
                let n_insn = flow.n_insn;
                if let Some(rg) = &mut flow.region {
                    let refund = n_insn.saturating_sub(wi.aux as u16 + 1);
                    let jl_adj = if !no_budget && refund > 0 {
                        pos.ins().iadd_imm_s(cur_jl, refund as i64)
                    } else {
                        cur_jl
                    };
                    if let Some(&t_idx) = rg.pc_to_member.get(&target) {
                        let mut edge_state = PromotedState {
                            plan: promoted.plan,
                            cur_x: promoted.cur_x,
                            cur_v: promoted.cur_v,
                        };
                        for (slot, v) in deferred_sets.drain(..) {
                            if edge_state.cur_x[slot as usize].is_some() {
                                edge_state.cur_x[slot as usize] = Some(v);
                            } else {
                                pos.ins().store(trusted_mem, v, x_ptr, (slot as i32) * 8);
                            }
                        }
                        if wi.b != NO_VAL {
                            let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                            let low = pos.ins().ireduce(types::I32, packed);
                            pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                        }
                        emit_jump_to_region_member(
                            pos,
                            rg,
                            t_idx,
                            jl_adj,
                            &edge_state,
                            page_cache,
                            no_budget,
                        );
                    } else if let Some(tail) = tail_ctx.as_deref_mut() {
                        // External `v2` `SideExit`: route through `SharedTailExit` so hot
                        // side-exits (e.g. `sqlite`/`regex` loops exiting to neighbor blocks)
                        // tail-call natively instead of bouncing back to host on every exit.
                        let mut edge_state = PromotedState {
                            plan: promoted.plan,
                            cur_x: promoted.cur_x,
                            cur_v: promoted.cur_v,
                        };
                        for (slot, v) in deferred_sets.drain(..) {
                            if edge_state.cur_x[slot as usize].is_some() {
                                edge_state.cur_x[slot as usize] = Some(v);
                            } else {
                                pos.ins().store(trusted_mem, v, x_ptr, (slot as i32) * 8);
                            }
                        }
                        if wi.b != NO_VAL {
                            let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                            let low = pos.ins().ireduce(types::I32, packed);
                            pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                        }
                        edge_state.flush_for_tail(pos, x_ptr, trusted_mem);
                        let pt = edge_state.passthrough_or_reload(pos, x_ptr, trusted_mem);
                        emit_tail_link_exit(
                            pos,
                            tail,
                            jl_adj,
                            target,
                            cur_tag.map(CurTag::Const),
                            pt,
                        );
                    } else {
                        // Fallback when compiling without a `TailLinkPool`.
                        promoted.flush_to_host(pos, x_ptr, trusted_mem);
                        for (slot, v) in deferred_sets.drain(..) {
                            pos.ins().store(trusted_mem, v, x_ptr, (slot as i32) * 8);
                        }
                        if wi.b != NO_VAL {
                            let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                            let low = pos.ins().ireduce(types::I32, packed);
                            pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                        }
                        if let Some(tag) = cur_tag {
                            emit_store_cur_tag_imm(pos, ctx_ptr, tag, trusted_mem);
                        }
                        let tgt_v = pc_rel.emit_pc_va(pos, target);
                        pos.ins().store(trusted_mem, tgt_v, x_ptr, SLOT_PC_OFF);
                        let shifted = pos.ins().ishl_imm_u(jl_adj, 8);
                        let res = pos.ins().bor_imm_s(shifted, CODE_DONE_SIDE);
                        pos.ins().return_(&[res]);
                    }
                } else if let Some(tail) = tail_ctx.as_deref_mut() {
                    let k = wi.aux as u16;
                    let refund = n_insn.saturating_sub(k + 1);
                    let refunded_jl = if !no_budget && refund > 0 {
                        pos.ins().iadd_imm_s(cur_jl, refund as i64)
                    } else {
                        cur_jl
                    };
                    let mut edge_state = PromotedState {
                        plan: promoted.plan,
                        cur_x: promoted.cur_x,
                        cur_v: promoted.cur_v,
                    };
                    for (slot, v) in deferred_sets.drain(..) {
                        if edge_state.cur_x[slot as usize].is_some() || is_passthrough_x(slot) {
                            edge_state.cur_x[slot as usize] = Some(v);
                        } else {
                            pos.ins().store(trusted_mem, v, x_ptr, (slot as i32) * 8);
                        }
                    }
                    if wi.b != NO_VAL {
                        let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                        let low = pos.ins().ireduce(types::I32, packed);
                        pos.ins()
                            .store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                    }
                    edge_state.flush_for_tail(pos, x_ptr, trusted_mem);
                    let pt = edge_state.passthrough_or_reload(pos, x_ptr, trusted_mem);
                    emit_tail_link_exit(pos, tail, refunded_jl, target, None, pt);
                } else {
                    let k = wi.aux as u16;
                    let refund = n_insn.saturating_sub(k + 1);
                    let refunded_jl = if !no_budget && refund > 0 {
                        pos.ins().iadd_imm_s(cur_jl, refund as i64)
                    } else {
                        cur_jl
                    };
                    promoted.flush_to_host(pos, x_ptr, trusted_mem);
                    for (slot, v) in deferred_sets.drain(..) {
                        pos.ins()
                            .store(trusted_mem, v, x_ptr, (slot as i32) * 8);
                    }
                    if wi.b != NO_VAL {
                        let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                        let low = pos.ins().ireduce(types::I32, packed);
                        pos.ins()
                            .store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                    }
                    emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
                    let tgt_v = pc_rel.emit_pc_va(pos, target);
                    pos.ins()
                        .store(trusted_mem, tgt_v, x_ptr, SLOT_PC_OFF);
                    let shifted = pos.ins().ishl_imm_u(refunded_jl, 8);
                    let res = pos.ins().bor_imm_s(shifted, CODE_DONE_SIDE);
                    pos.ins().return_(&[res]);
                }

                // Continue straight-line emission on the fallthrough block.
                pos.goto_bottom(cont_blk);
            }
            IrOp::TermGoto => {
                last_pair = None;
                let defer_loop_nzcv = wi.fl_sub()
                    && flow.region.is_none()
                    && wi.b != NO_VAL
                    && !loop_reads_nzcv
                    && first_side_exit_idx.is_none_or(|se| se > wi.b as usize);
                if wi.b != NO_VAL && !defer_loop_nzcv {
                    let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                    let low = pos.ins().ireduce(types::I32, packed);
                    pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                }
                if flow.region.is_none() && wi.fl_sub() {
                    let lh = flow
                        .v1_loop_head
                        .ok_or(WireError::UnsupportedInSlice(wi.op as u8))?;
                    emit_back_edge(
                        pos,
                        pc_rel,
                        lh,
                        flow.v1_irqp_ptr,
                        ctx_ptr,
                        x_ptr,
                        cur_jl,
                        flow.start_pc,
                        flow.n_insn,
                        flow.no_budget,
                        if defer_loop_nzcv { wi.b } else { NO_VAL },
                        &flags_repr,
                        promoted,
                        page_cache,
                        trusted_mem,
                    )?;
                } else {
                    let tgt = imms[wi.aux16 as usize];
                    emit_static_exit(
                        pos,
                        pc_rel,
                        flow,
                        &mut tail_ctx,
                        ctx_ptr,
                        x_ptr,
                        cur_jl,
                        tgt,
                        wi.fl_w32(),
                        promoted,
                        page_cache,
                        trusted_mem,
                    );
                }
                terminated = true;
            }
            IrOp::TermCond => {
                last_pair = None;
                let cond = need_cond!(wi.a)?;
                let br_cond = unwrap_tbnz_band(&pos.func.dfg, cond);
                let defer_loop_nzcv = wi.fl_sub()
                    && flow.region.is_none()
                    && wi.b != NO_VAL
                    && !loop_reads_nzcv
                    && first_side_exit_idx.is_none_or(|se| se > wi.b as usize);
                if wi.b != NO_VAL && !defer_loop_nzcv {
                    let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                    let low = pos.ins().ireduce(types::I32, packed);
                    pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                }
                let end_pc = flow.end_pc;
                let no_budget = flow.no_budget;
                if flow.region.is_some() {
                    let taken_pc = imms[wi.aux16 as usize];
                    let fall_pc = end_pc;
                    let (taken_in, fall_in) = {
                        let rg = flow.region.as_ref().unwrap();
                        (
                            rg.pc_to_member.get(&taken_pc).copied(),
                            rg.pc_to_member.get(&fall_pc).copied(),
                        )
                    };
                    match (taken_in, fall_in) {
                        (None, None) if tail_ctx.is_none() => {
                            let t_v = pc_rel.emit_pc_va(pos, taken_pc);
                            let f_v = pc_rel.emit_pc_va(pos, fall_pc);
                            let next_pc = pos.ins().select(cond, t_v, f_v);
                            emit_host_done_pc_val(
                                pos,
                                ctx_ptr,
                                x_ptr,
                                cur_jl,
                                next_pc,
                                cur_tag,
                                promoted,
                                trusted_mem,
                            );
                        }
                        (Some(t_idx), Some(f_idx)) => {
                            // Both arms in-region: direct `brif` with ZERO wrapper blocks!
                            let rg = flow.region.as_mut().unwrap();
                            let (t_blk, t_args) = prepare_region_member_jump(
                                pos, rg, t_idx, cur_jl, promoted, page_cache, no_budget,
                            );
                            let (f_blk, f_args) = prepare_region_member_jump(
                                pos, rg, f_idx, cur_jl, promoted, page_cache, no_budget,
                            );
                            pos.ins().brif(br_cond, t_blk, &t_args, f_blk, &f_args);
                        }
                        (Some(t_idx), None) => {
                            // Taken in-region (direct), fall external (1 cold wrapper block).
                            let (t_blk, t_args) = {
                                let rg = flow.region.as_mut().unwrap();
                                prepare_region_member_jump(
                                    pos, rg, t_idx, cur_jl, promoted, page_cache, no_budget,
                                )
                            };
                            let fall_blk = pos.func.dfg.make_block();
                            pos.func.layout.append_block(fall_blk);
                            pos.func.layout.set_cold(fall_blk);
                            pos.ins().brif(br_cond, t_blk, &t_args, fall_blk, &[]);

                            pos.goto_bottom(fall_blk);
                            emit_static_exit(
                                pos,
                                pc_rel,
                                flow,
                                &mut tail_ctx,
                                ctx_ptr,
                                x_ptr,
                                cur_jl,
                                fall_pc,
                                false,
                                promoted,
                                page_cache,
                                trusted_mem,
                            );
                        }
                        (None, Some(f_idx)) => {
                            // Fall in-region (direct), taken external (1 cold wrapper block).
                            let (f_blk, f_args) = {
                                let rg = flow.region.as_mut().unwrap();
                                prepare_region_member_jump(
                                    pos, rg, f_idx, cur_jl, promoted, page_cache, no_budget,
                                )
                            };
                            let taken_blk = pos.func.dfg.make_block();
                            pos.func.layout.append_block(taken_blk);
                            pos.func.layout.set_cold(taken_blk);
                            pos.ins().brif(br_cond, taken_blk, &[], f_blk, &f_args);

                            pos.goto_bottom(taken_blk);
                            emit_static_exit(
                                pos,
                                pc_rel,
                                flow,
                                &mut tail_ctx,
                                ctx_ptr,
                                x_ptr,
                                cur_jl,
                                taken_pc,
                                false,
                                promoted,
                                page_cache,
                                trusted_mem,
                            );
                        }
                        (None, None) => {
                            let taken_blk = pos.func.dfg.make_block();
                            let fall_blk = pos.func.dfg.make_block();
                            pos.func.layout.append_block(taken_blk);
                            pos.func.layout.append_block(fall_blk);
                            pos.ins().brif(br_cond, taken_blk, &[], fall_blk, &[]);

                            pos.goto_bottom(taken_blk);
                            emit_static_exit(
                                pos,
                                pc_rel,
                                flow,
                                &mut tail_ctx,
                                ctx_ptr,
                                x_ptr,
                                cur_jl,
                                taken_pc,
                                false,
                                promoted,
                                page_cache,
                                trusted_mem,
                            );

                            pos.goto_bottom(fall_blk);
                            emit_static_exit(
                                pos,
                                pc_rel,
                                flow,
                                &mut tail_ctx,
                                ctx_ptr,
                                x_ptr,
                                cur_jl,
                                fall_pc,
                                false,
                                promoted,
                                page_cache,
                                trusted_mem,
                            );
                        }
                    }
                } else if wi.fl_sub() {
                    let lh = flow
                        .v1_loop_head
                        .ok_or(WireError::UnsupportedInSlice(wi.op as u8))?;
                    let back_blk = pos.func.dfg.make_block();
                    let exit_blk = pos.func.dfg.make_block();
                    pos.func.layout.append_block(back_blk);
                    pos.func.layout.append_block(exit_blk);
                    pos.func.layout.set_cold(exit_blk);
                    pos.ins().brif(br_cond, back_blk, &[], exit_blk, &[]);

                    pos.goto_bottom(back_blk);
                    emit_back_edge(
                        pos,
                        pc_rel,
                        lh,
                        flow.v1_irqp_ptr,
                        ctx_ptr,
                        x_ptr,
                        cur_jl,
                        flow.start_pc,
                        flow.n_insn,
                        flow.no_budget,
                        if defer_loop_nzcv { wi.b } else { NO_VAL },
                        &flags_repr,
                        promoted,
                        page_cache,
                        trusted_mem,
                    )?;

                    pos.goto_bottom(exit_blk);
                    if defer_loop_nzcv {
                        let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                        let low = pos.ins().ireduce(types::I32, packed);
                        pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                    }
                    emit_static_exit(
                        pos,
                        pc_rel,
                        flow,
                        &mut tail_ctx,
                        ctx_ptr,
                        x_ptr,
                        cur_jl,
                        end_pc,
                        false,
                        promoted,
                        page_cache,
                        trusted_mem,
                    );
                } else {
                    let taken_pc = imms[wi.aux16 as usize];
                    let fall_pc = flow.end_pc;
                    if let Some(tail) = tail_ctx.as_deref_mut() {
                        promoted.flush_for_tail(pos, x_ptr, trusted_mem);
                        let pt = promoted.passthrough_or_reload(pos, x_ptr, trusted_mem);
                        let taken_blk = pos.func.dfg.make_block();
                        let fall_blk = pos.func.dfg.make_block();
                        pos.func.layout.append_block(taken_blk);
                        pos.func.layout.append_block(fall_blk);
                        pos.ins().brif(br_cond, taken_blk, &[], fall_blk, &[]);

                        pos.goto_bottom(taken_blk);
                        emit_tail_link_exit(pos, tail, cur_jl, taken_pc, None, pt);
                        pos.goto_bottom(fall_blk);
                        emit_tail_link_exit(pos, tail, cur_jl, fall_pc, None, pt);
                    } else {
                        let t_v = pc_rel.emit_pc_va(pos, taken_pc);
                        let f_v = pc_rel.emit_pc_va(pos, fall_pc);
                        let next_pc = pos.ins().select(cond, t_v, f_v);
                        emit_host_done_pc_val(
                            pos,
                            ctx_ptr,
                            x_ptr,
                            cur_jl,
                            next_pc,
                            None,
                            promoted,
                            trusted_mem,
                        );
                    }
                }
                terminated = true;
            }
            IrOp::TermIndirect => {
                last_pair = None;
                let raw_tgt = need_val_ty!(wi.a, types::I64)?;
                if wi.b != NO_VAL {
                    let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                    let low = pos.ins().ireduce(types::I32, packed);
                    pos.ins()
                        .store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                }
                // AArch64 TBI untagging: `target & ((target << 8) >>s 8)`
                let shl8 = pos.ins().ishl_imm_u(raw_tgt, 8);
                let mask = pos.ins().sshr_imm_u(shl8, 8);
                let untagged = pos.ins().band(raw_tgt, mask);
                emit_indirect_exit(
                    pos,
                    pc_rel,
                    flow,
                    &mut tail_ctx,
                    ctx_ptr,
                    x_ptr,
                    cur_jl,
                    untagged,
                    wi.fl_w32(),
                    wi.fl_signed(),
                    promoted,
                    page_cache,
                    trusted_mem,
                );
                terminated = true;
            }
            // ---- Wave 1: V-register state, V-memory, SVC, and Scalar FP ----
            IrOp::GetV => {
                if let Some(v) = promoted.cur_v[wi.aux as usize] {
                    vals[i] = Some(v);
                } else {
                    let off = SLOT_V0_OFF + (wi.aux as i32) * 16;
                    vals[i] = Some(pos.ins().load(types::I8X16, trusted_mem, x_ptr, off));
                }
            }
            IrOp::SetV => {
                let v = need_val!(wi.a)?;
                if promoted.cur_v[wi.aux as usize].is_some() {
                    promoted.cur_v[wi.aux as usize] = Some(v);
                } else {
                    let off = SLOT_V0_OFF + (wi.aux as i32) * 16;
                    pos.ins().store(trusted_mem, v, x_ptr, off);
                }
            }
            IrOp::GetF32 => {
                if let Some(v) = promoted.cur_v[wi.aux as usize] {
                    let vf32 = pos.ins().bitcast(
                        types::F32X4,
                        MemFlagsData::new().with_endianness(Endianness::Little),
                        v,
                    );
                    vals[i] = Some(pos.ins().extractlane(vf32, 0));
                } else {
                    let off = SLOT_V0_OFF + (wi.aux as i32) * 16;
                    vals[i] = Some(pos.ins().load(types::F32, trusted_mem, x_ptr, off));
                }
            }
            IrOp::SetF32 => {
                let v = need_val!(wi.a)?;
                if promoted.cur_v[wi.aux as usize].is_some() {
                    let vf32 = pos.ins().scalar_to_vector(types::F32X4, v);
                    let vb = pos.ins().bitcast(
                        types::I8X16,
                        MemFlagsData::new().with_endianness(Endianness::Little),
                        vf32,
                    );
                    promoted.cur_v[wi.aux as usize] = Some(vb);
                } else {
                    let off = SLOT_V0_OFF + (wi.aux as i32) * 16;
                    pos.ins().store(trusted_mem, v, x_ptr, off);
                    let z32 = pos.ins().iconst(types::I32, 0);
                    let z64 = pos.ins().iconst(types::I64, 0);
                    pos.ins().store(trusted_mem, z32, x_ptr, off + 4);
                    pos.ins().store(trusted_mem, z64, x_ptr, off + 8);
                }
            }
            IrOp::GetF64 => {
                if let Some(v) = promoted.cur_v[wi.aux as usize] {
                    let vf64 = pos.ins().bitcast(
                        types::F64X2,
                        MemFlagsData::new().with_endianness(Endianness::Little),
                        v,
                    );
                    vals[i] = Some(pos.ins().extractlane(vf64, 0));
                } else {
                    let off = SLOT_V0_OFF + (wi.aux as i32) * 16;
                    vals[i] = Some(pos.ins().load(types::F64, trusted_mem, x_ptr, off));
                }
            }
            IrOp::SetF64 => {
                let v = need_val!(wi.a)?;
                if promoted.cur_v[wi.aux as usize].is_some() {
                    let vf64 = pos.ins().scalar_to_vector(types::F64X2, v);
                    let vb = pos.ins().bitcast(
                        types::I8X16,
                        MemFlagsData::new().with_endianness(Endianness::Little),
                        vf64,
                    );
                    promoted.cur_v[wi.aux as usize] = Some(vb);
                } else {
                    let off = SLOT_V0_OFF + (wi.aux as i32) * 16;
                    pos.ins().store(trusted_mem, v, x_ptr, off);
                    let z64 = pos.ins().iconst(types::I64, 0);
                    pos.ins().store(trusted_mem, z64, x_ptr, off + 8);
                }
            }
            IrOp::MemLoadV => {
                let sz_log2 = wi.aux16 & 7;
                let size = 1u64 << sz_log2;
                let is_pair_lo = (wi.aux16 & MEM_PAIR_LO) != 0;
                let is_pair_hi = (wi.aux16 & MEM_PAIR_HI) != 0;
                if is_pair_lo && is_pair_hi {
                    return Err(WireError::InvalidMemSize {
                        inst: i,
                        sz_log2: wi.aux16,
                    });
                }
                let (eff_addr, eff_off, mem_flags) = if is_pair_hi {
                    let (base_ptr, base_off, exp_sz, exp_write) =
                        last_pair.take().ok_or(WireError::MissingOperand {
                            inst: i,
                            slot: "pair_ptr",
                        })?;
                    if exp_sz != size {
                        return Err(WireError::InvalidMemSize { inst: i, sz_log2 });
                    }
                    if exp_write {
                        return Err(WireError::TypeMismatch {
                            inst: i,
                            expected: "pair_lo load",
                        });
                    }
                    if let Some(off_hi) = base_off.checked_add(size as i32) {
                        (base_ptr, off_hi, guest_mem)
                    } else {
                        (
                            pos.ins()
                                .iadd_imm_s(base_ptr, (base_off as i64) + (size as i64)),
                            0,
                            guest_mem,
                        )
                    }
                } else {
                    let check_sz = if is_pair_lo { size * 2 } else { size };
                    let (ptr, off, mf) = match mem_ctx {
                        Some(MemAccessCtx::HwMmu {
                            ctx_ptr,
                            gva_ptr,
                            perm_ptr,
                            va_limit,
                            is_mem32,
                            inline_cold_sw_probe,
                            guard_page,
                        }) => {
                            let gp_res = if guard_page {
                                emit_hw_mmu_guard_page_guard(
                                    pos,
                                    i,
                                    wi.a,
                                    size,
                                    is_pair_lo,
                                    flow.v1_loop_head.is_some() || page_cache.region_sw_loop_active,
                                    insts,
                                    vals,
                                    const_vals,
                                    bool_vals,
                                    affine_vals,
                                    &affine,
                                    verified_u32_bases,
                                    pending_traps,
                                    ctx_ptr,
                                    gva_ptr,
                                    x_ptr,
                                    cur_jl,
                                    wi.aux,
                                    cur_tag_i8,
                                    pack_hb_op_k(wi.aux as i64),
                                    wi.b,
                                    &flags_repr,
                                    deferred_sets.is_empty(),
                                    promoted,
                                    shared_hb,
                                    trusted_mem,
                                )?
                            } else {
                                None
                            };
                            if let Some((p, o, tc)) = gp_res {
                                (p, o, MemFlagsData::new().with_trap_code(Some(tc)))
                            } else {
                                let (eff_perm, eff_lim) = if guard_page {
                                    let p = pos
                                        .ins()
                                        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                                    let l = if full_hw_perm && va_limit_is_4gib {
                                        ctx_ptr
                                    } else {
                                        pos.ins().load(
                                            types::I64,
                                            trusted_mem,
                                            ctx_ptr,
                                            CTX_HW_VA_LIMIT_OFF,
                                        )
                                    };
                                    (p, l)
                                } else {
                                    (perm_ptr, va_limit)
                                };
                                let (p, o) = emit_planned_mem_guard(
                                    pos,
                                    i,
                                    wi.a,
                                    check_sz,
                                    1,
                                    insts,
                                    vals,
                                    const_vals,
                                    bool_vals,
                                    affine_vals,
                                    &affine,
                                    guard_plans[i],
                                    coalesced_bases,
                                    page_cache,
                                    full_hw_perm,
                                    va_limit_is_4gib,
                                    ctx_ptr,
                                    gva_ptr,
                                    eff_perm,
                                    eff_lim,
                                    is_mem32,
                                    inline_cold_sw_probe,
                                    x_ptr,
                                    cur_jl,
                                    pack_hb_op_k(wi.aux as i64),
                                    wi.b,
                                    &flags_repr,
                                    promoted,
                                    shared_hb,
                                    trusted_mem,
                                )?;
                                (p, o, guest_mem)
                            }
                        }
                        Some(MemAccessCtx::SwDtlb {
                            ctx_ptr,
                            mem0_ptr,
                            mem0_safe_limit,
                            mem0_page_excl,
                            tlb_r_ptr,
                            is_mem32,
                            ..
                        }) => (
                            emit_sw_dtlb_access(
                                pos,
                                i,
                                wi.a,
                                check_sz,
                                false,
                                insts,
                                vals,
                                const_vals,
                                bool_vals,
                                affine_vals,
                                &affine,
                                &guard_plans,
                                sw_coalesced_bases,
                                page_cache,
                                ctx_ptr,
                                mem0_ptr,
                                mem0_safe_limit,
                                mem0_page_excl,
                                tlb_r_ptr,
                                is_mem32,
                                x_ptr,
                                cur_jl,
                                pack_hb_op_k(wi.aux as i64),
                                wi.b,
                                &flags_repr,
                                promoted,
                                shared_hb,
                                trusted_mem,
                            )?,
                            0i32,
                            guest_mem,
                        ),
                        None => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                    };
                    last_pair = if is_pair_lo {
                        Some((ptr, off, size, false))
                    } else {
                        None
                    };
                    (ptr, off, mf)
                };
                let vec_val = if sz_log2 == 4 {
                    pos.ins().load(types::I8X16, mem_flags, eff_addr, eff_off)
                } else {
                    let lo64 = match sz_log2 {
                        0 => pos.ins().uload8(types::I64, mem_flags, eff_addr, eff_off),
                        1 => pos.ins().uload16(types::I64, mem_flags, eff_addr, eff_off),
                        2 => pos.ins().uload32(mem_flags, eff_addr, eff_off),
                        3 => pos.ins().load(types::I64, mem_flags, eff_addr, eff_off),
                        _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                    };
                    let v64x2 = pos.ins().scalar_to_vector(types::I64X2, lo64);
                    pos.ins().bitcast(types::I8X16, MemFlagsData::new().with_endianness(Endianness::Little), v64x2)
                };
                vals[i] = Some(vec_val);
            }
            IrOp::MemStoreV => {
                let sz_log2 = wi.aux16 & 7;
                let size = 1u64 << sz_log2;
                let is_pair_lo = (wi.aux16 & MEM_PAIR_LO) != 0;
                let is_pair_hi = (wi.aux16 & MEM_PAIR_HI) != 0;
                if is_pair_lo && is_pair_hi {
                    return Err(WireError::InvalidMemSize {
                        inst: i,
                        sz_log2: wi.aux16,
                    });
                }
                let store_v = need_val_ty!(wi.b, types::I8X16)?;
                let (eff_addr, eff_off, mem_flags) = if is_pair_hi {
                    let (base_ptr, base_off, exp_sz, exp_write) =
                        last_pair.take().ok_or(WireError::MissingOperand {
                            inst: i,
                            slot: "pair_ptr",
                        })?;
                    if exp_sz != size {
                        return Err(WireError::InvalidMemSize { inst: i, sz_log2 });
                    }
                    if !exp_write {
                        return Err(WireError::TypeMismatch {
                            inst: i,
                            expected: "pair_lo store",
                        });
                    }
                    if let Some(off_hi) = base_off.checked_add(size as i32) {
                        (base_ptr, off_hi, guest_mem)
                    } else {
                        (
                            pos.ins()
                                .iadd_imm_s(base_ptr, (base_off as i64) + (size as i64)),
                            0,
                            guest_mem,
                        )
                    }
                } else {
                    let check_sz = if is_pair_lo { size * 2 } else { size };
                    let (ptr, off, mf) = match mem_ctx {
                        Some(MemAccessCtx::HwMmu {
                            ctx_ptr,
                            gva_ptr,
                            perm_ptr,
                            va_limit,
                            is_mem32,
                            inline_cold_sw_probe,
                            guard_page,
                        }) => {
                            let gp_res = if guard_page {
                                emit_hw_mmu_guard_page_guard(
                                    pos,
                                    i,
                                    wi.a,
                                    size,
                                    is_pair_lo,
                                    flow.v1_loop_head.is_some() || page_cache.region_sw_loop_active,
                                    insts,
                                    vals,
                                    const_vals,
                                    bool_vals,
                                    affine_vals,
                                    &affine,
                                    verified_u32_bases,
                                    pending_traps,
                                    ctx_ptr,
                                    gva_ptr,
                                    x_ptr,
                                    cur_jl,
                                    wi.aux,
                                    cur_tag_i8,
                                    pack_hb_op_k(wi.aux as i64),
                                    wi.c,
                                    &flags_repr,
                                    deferred_sets.is_empty(),
                                    promoted,
                                    shared_hb,
                                    trusted_mem,
                                )?
                            } else {
                                None
                            };
                            if let Some((p, o, tc)) = gp_res {
                                (p, o, MemFlagsData::new().with_trap_code(Some(tc)))
                            } else {
                                let (eff_perm, eff_lim) = if guard_page {
                                    let p = pos
                                        .ins()
                                        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                                    let l = if full_hw_perm && va_limit_is_4gib {
                                        ctx_ptr
                                    } else {
                                        pos.ins().load(
                                            types::I64,
                                            trusted_mem,
                                            ctx_ptr,
                                            CTX_HW_VA_LIMIT_OFF,
                                        )
                                    };
                                    (p, l)
                                } else {
                                    (perm_ptr, va_limit)
                                };
                                let (p, o) = emit_planned_mem_guard(
                                    pos,
                                    i,
                                    wi.a,
                                    check_sz,
                                    2,
                                    insts,
                                    vals,
                                    const_vals,
                                    bool_vals,
                                    affine_vals,
                                    &affine,
                                    guard_plans[i],
                                    coalesced_bases,
                                    page_cache,
                                    full_hw_perm,
                                    va_limit_is_4gib,
                                    ctx_ptr,
                                    gva_ptr,
                                    eff_perm,
                                    eff_lim,
                                    is_mem32,
                                    inline_cold_sw_probe,
                                    x_ptr,
                                    cur_jl,
                                    pack_hb_op_k(wi.aux as i64),
                                    wi.c,
                                    &flags_repr,
                                    promoted,
                                    shared_hb,
                                    trusted_mem,
                                )?;
                                (p, o, guest_mem)
                            }
                        }
                        Some(MemAccessCtx::SwDtlb {
                            ctx_ptr,
                            mem0_ptr,
                            mem0_safe_limit,
                            mem0_page_excl,
                            tlb_w_ptr,
                            is_mem32,
                            ..
                        }) => (
                            emit_sw_dtlb_access(
                                pos,
                                i,
                                wi.a,
                                check_sz,
                                true,
                                insts,
                                vals,
                                const_vals,
                                bool_vals,
                                affine_vals,
                                &affine,
                                &guard_plans,
                                sw_coalesced_bases,
                                page_cache,
                                ctx_ptr,
                                mem0_ptr,
                                mem0_safe_limit,
                                mem0_page_excl,
                                tlb_w_ptr,
                                is_mem32,
                                x_ptr,
                                cur_jl,
                                pack_hb_op_k(wi.aux as i64),
                                wi.c,
                                &flags_repr,
                                promoted,
                                shared_hb,
                                trusted_mem,
                            )?,
                            0i32,
                            guest_mem,
                        ),
                        None => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                    };
                    last_pair = if is_pair_lo {
                        Some((ptr, off, size, true))
                    } else {
                        None
                    };
                    (ptr, off, mf)
                };
                if sz_log2 == 4 {
                    pos.ins().store(mem_flags, store_v, eff_addr, eff_off);
                } else {
                    let v64x2 = pos.ins().bitcast(types::I64X2, MemFlagsData::new().with_endianness(Endianness::Little), store_v);
                    let lo64 = pos.ins().extractlane(v64x2, 0);
                    match sz_log2 {
                        0 => {
                            pos.ins().istore8(mem_flags, lo64, eff_addr, eff_off);
                        }
                        1 => {
                            pos.ins().istore16(mem_flags, lo64, eff_addr, eff_off);
                        }
                        2 => {
                            pos.ins().istore32(mem_flags, lo64, eff_addr, eff_off);
                        }
                        3 => {
                            pos.ins().store(mem_flags, lo64, eff_addr, eff_off);
                        }
                        _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                    }
                }
            }
            IrOp::TermSvc => {
                last_pair = None;
                if wi.b != NO_VAL {
                    let packed = emit_pack_nzcv(pos, &flags_repr, wi.b as usize)?;
                    let low = pos.ins().ireduce(types::I32, packed);
                    pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                }
                emit_svc_exit(
                    pos,
                    pc_rel,
                    flow,
                    &mut tail_ctx,
                    syscall_sig_ref,
                    ctx_ptr,
                    x_ptr,
                    cur_jl,
                    promoted,
                    page_cache,
                    trusted_mem,
                );
                terminated = true;
            }
            IrOp::BitcastIF => {
                let a = need_val!(wi.a)?;
                let dst_ty = if wi.fl_w32() { types::F32 } else { types::F64 };
                vals[i] = Some(pos.ins().bitcast(dst_ty, MemFlagsData::new(), a));
            }
            IrOp::BitcastFI => {
                let a = need_val!(wi.a)?;
                let dst_ty = if wi.fl_w32() { types::I32 } else { types::I64 };
                vals[i] = Some(pos.ins().bitcast(dst_ty, MemFlagsData::new(), a));
            }
            IrOp::Fadd => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let r = if flow.fp_exact && wi.fl_side_fx() {
                    emit_fp_exact_add_sub(
                        pos,
                        a,
                        b,
                        wi.fl_w32(),
                        false,
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        &mut cached_fp_ok,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )
                } else {
                    pos.ins().fadd(a, b)
                };
                vals[i] = Some(r);
            }
            IrOp::Fsub => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let r = if flow.fp_exact && wi.fl_side_fx() {
                    emit_fp_exact_add_sub(
                        pos,
                        a,
                        b,
                        wi.fl_w32(),
                        true,
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        &mut cached_fp_ok,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )
                } else {
                    pos.ins().fsub(a, b)
                };
                vals[i] = Some(r);
            }
            IrOp::Fmul => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let r = if flow.fp_exact && wi.fl_side_fx() {
                    emit_fp_exact_mul(
                        pos,
                        a,
                        b,
                        wi.fl_w32(),
                        host_has_fma(),
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        &mut cached_fp_ok,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )
                } else {
                    pos.ins().fmul(a, b)
                };
                vals[i] = Some(r);
            }
            IrOp::Fdiv => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let r = if flow.fp_exact && wi.fl_side_fx() {
                    emit_fp_exact_div(
                        pos,
                        a,
                        b,
                        wi.fl_w32(),
                        host_has_fma(),
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        &mut cached_fp_ok,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )
                } else {
                    pos.ins().fdiv(a, b)
                };
                vals[i] = Some(r);
            }
            IrOp::Fsqrt => {
                let a = need_val!(wi.a)?;
                let r = if flow.fp_exact && wi.fl_side_fx() {
                    emit_fp_exact_sqrt(
                        pos,
                        a,
                        wi.fl_w32(),
                        host_has_fma(),
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        &mut cached_fp_ok,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )
                } else {
                    pos.ins().sqrt(a)
                };
                vals[i] = Some(r);
            }
            IrOp::Fabs => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().fabs(a));
            }
            IrOp::Fneg => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().fneg(a));
            }
            IrOp::Fma => {
                let (a, b, c) = (need_val!(wi.a)?, need_val!(wi.b)?, need_val!(wi.c)?);
                if flow.fp_exact && wi.fl_side_fx() {
                    if let Some(r) = emit_fp_exact_fma(
                        pos,
                        a,
                        b,
                        c,
                        wi.fl_w32(),
                        host_has_fma(),
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        &mut cached_fp_ok,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    ) {
                        vals[i] = Some(r);
                    } else {
                        terminated = true;
                    }
                } else {
                    vals[i] = Some(pos.ins().fma(a, b, c));
                }
            }
            IrOp::Fsel => {
                let (a, b, c) = (need_val!(wi.a)?, need_val!(wi.b)?, need_cond!(wi.c)?);
                vals[i] = Some(pos.ins().select(c, a, b));
            }
            IrOp::Fcvt => {
                let a = need_val!(wi.a)?;
                let r = if flow.fp_exact && wi.fl_side_fx() {
                    emit_fp_exact_fcvt(
                        pos,
                        a,
                        wi.fl_w32(),
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        &mut cached_fp_ok,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )?
                } else if wi.fl_w32() {
                    pos.ins().fdemote(types::F32, a)
                } else {
                    pos.ins().fpromote(types::F64, a)
                };
                vals[i] = Some(r);
            }
            IrOp::FcvtFromInt => {
                let raw_a = need_val!(wi.a)?;
                let r = if flow.fp_exact && wi.fl_side_fx() {
                    cached_fp_ok = None;
                    emit_fp_exact_fcvt_from_int(
                        pos,
                        raw_a,
                        wi.fl_w32(),
                        wi.aux != 0,
                        wi.fl_signed(),
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )?
                } else {
                    let src = if wi.aux != 0 {
                        pos.ins().ireduce(types::I32, raw_a)
                    } else {
                        raw_a
                    };
                    let dst_ty = if wi.fl_w32() { types::F32 } else { types::F64 };
                    if wi.fl_signed() {
                        pos.ins().fcvt_from_sint(dst_ty, src)
                    } else {
                        pos.ins().fcvt_from_uint(dst_ty, src)
                    }
                };
                vals[i] = Some(r);
            }
            IrOp::FcvtToInt => {
                let a = need_val!(wi.a)?;
                let r = if flow.fp_exact && wi.fl_side_fx() {
                    cached_fp_ok = None;
                    emit_fp_exact_fcvt_to_int(
                        pos,
                        a,
                        wi.fl_w32(),
                        wi.aux != 0,
                        wi.fl_signed(),
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )?
                } else if wi.aux != 0 {
                    let v32 = if wi.fl_signed() {
                        pos.ins().fcvt_to_sint_sat(types::I32, a)
                    } else {
                        pos.ins().fcvt_to_uint_sat(types::I32, a)
                    };
                    pos.ins().uextend(types::I64, v32)
                } else if wi.fl_signed() {
                    pos.ins().fcvt_to_sint_sat(types::I64, a)
                } else {
                    pos.ins().fcvt_to_uint_sat(types::I64, a)
                };
                vals[i] = Some(r);
            }
            IrOp::FlagsFcmp => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                if flow.fp_exact && wi.fl_side_fx() {
                    emit_fp_exact_fcmp(
                        pos,
                        a,
                        b,
                        wi.fl_w32(),
                        wi.fl_signed(),
                        wi.fl_sub(),
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux16 as i64),
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )?;
                }
                flags_repr[i] = Some(LazyFlag::Fcmp { a, b });
            }
            // ---- Wave 2: AdvSIMD v128 ----
            IrOp::VconstSplat64 => {
                let k = pos.ins().iconst(types::I64, imms[wi.aux16 as usize] as i64);
                let v64x2 = if wi.aux != 0 {
                    pos.ins().splat(types::I64X2, k)
                } else {
                    pos.ins().scalar_to_vector(types::I64X2, k)
                };
                vals[i] = Some(pos.ins().bitcast(types::I8X16, MemFlagsData::new().with_endianness(Endianness::Little), v64x2));
            }
            IrOp::VdupX => {
                let a = need_val!(wi.a)?;
                let sz = wi.aux & 3;
                let q = (wi.aux & 16) != 0;
                let v_full = match sz {
                    0 => {
                        let s = pos.ins().ireduce(types::I8, a);
                        pos.ins().splat(types::I8X16, s)
                    }
                    1 => {
                        let s = pos.ins().ireduce(types::I16, a);
                        let v = pos.ins().splat(types::I16X8, s);
                        pos.ins().bitcast(types::I8X16, MemFlagsData::new().with_endianness(Endianness::Little), v)
                    }
                    2 => {
                        let s = pos.ins().ireduce(types::I32, a);
                        let v = pos.ins().splat(types::I32X4, s);
                        pos.ins().bitcast(types::I8X16, MemFlagsData::new().with_endianness(Endianness::Little), v)
                    }
                    _ => {
                        let v = pos.ins().splat(types::I64X2, a);
                        pos.ins().bitcast(types::I8X16, MemFlagsData::new().with_endianness(Endianness::Little), v)
                    }
                };
                vals[i] = Some(if q {
                    v_full
                } else {
                    emit_vzero_hi(&mut pos, v_full)
                });
            }
            IrOp::Vextract64 => {
                let a = need_val!(wi.a)?;
                let v64x2 = pos.ins().bitcast(types::I64X2, MemFlagsData::new().with_endianness(Endianness::Little), a);
                vals[i] = Some(pos.ins().extractlane(v64x2, wi.aux & 1));
            }
            IrOp::Vins64 => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let v64x2 = pos.ins().bitcast(types::I64X2, MemFlagsData::new().with_endianness(Endianness::Little), a);
                let ins = pos.ins().insertlane(v64x2, b, wi.aux & 1);
                vals[i] = Some(pos.ins().bitcast(types::I8X16, MemFlagsData::new().with_endianness(Endianness::Little), ins));
            }
            IrOp::VbitBin => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let r = match wi.aux {
                    0 => pos.ins().band(a, b),
                    1 => pos.ins().band_not(a, b),
                    2 => pos.ins().bor(a, b),
                    3 => pos.ins().bor_not(a, b),
                    4 => pos.ins().bxor(a, b),
                    _ => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                vals[i] = Some(r);
            }
            IrOp::Vbsl => {
                let (a, b, c) = (need_val!(wi.a)?, need_val!(wi.b)?, need_val!(wi.c)?);
                vals[i] = Some(pos.ins().bitselect(a, b, c));
            }
            IrOp::Vnot => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(pos.ins().bnot(a));
            }
            IrOp::VzeroHi => {
                let a = need_val!(wi.a)?;
                vals[i] = Some(emit_vzero_hi(&mut pos, a));
            }
            IrOp::VintBin => {
                let (a_raw, b_raw) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let elem = wi.aux & 3;
                let subop = wi.aux >> 2;
                let vty = v_elem_ty(elem);
                let a = bitcast_v(pos, vty, a_raw);
                let b = bitcast_v(pos, vty, b_raw);
                let r_ty = match subop {
                    0 => pos.ins().iadd(a, b),
                    1 => pos.ins().isub(a, b),
                    2 => pos.ins().imul(a, b),
                    3 => pos.ins().smin(a, b),
                    4 => pos.ins().smax(a, b),
                    5 => pos.ins().umin(a, b),
                    6 => pos.ins().umax(a, b),
                    7 => pos.ins().icmp(IntCC::Equal, a, b),
                    8 => pos.ins().icmp(IntCC::SignedGreaterThan, a, b),
                    9 => pos.ins().icmp(IntCC::UnsignedGreaterThan, a, b),
                    10 => pos.ins().icmp(IntCC::SignedGreaterThanOrEqual, a, b),
                    11 => pos.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, a, b),
                    12 => pos.ins().icmp(IntCC::NotEqual, a, b),
                    13 => pos.ins().icmp(IntCC::SignedLessThan, a, b),
                    14 => pos.ins().icmp(IntCC::SignedLessThanOrEqual, a, b),
                    15 => pos.ins().icmp(IntCC::UnsignedLessThan, a, b),
                    16 => {
                        if elem > 1 {
                            return Err(WireError::UnsupportedInSlice(wi.op as u8));
                        }
                        pos.ins().avg_round(a, b)
                    }
                    17 => {
                        if elem != 0 {
                            return Err(WireError::UnsupportedInSlice(wi.op as u8));
                        }
                        emit_vec_pmul8(pos, a_raw, b_raw)
                    }
                    _ => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                let r_bytes = bitcast_v(pos, types::I8X16, r_ty);
                vals[i] = Some(if wi.fl_w32() {
                    emit_vzero_hi(pos, r_bytes)
                } else {
                    r_bytes
                });
            }
            IrOp::VfpBin => {
                let (a_raw, b_raw) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let is_f64 = ((wi.aux >> 4) & 1) != 0;
                let subop = wi.aux & 15;
                let r = emit_vec_fp_bin(
                    pos,
                    a_raw,
                    b_raw,
                    is_f64,
                    subop,
                    wi.fl_w32(),
                    wi.fl_sub(),
                    flow.fp_exact && wi.fl_side_fx(),
                    x_ptr,
                    cur_jl,
                    pack_hb_op_k(wi.aux16 as i64),
                    &mut cached_fp_ok,
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
                vals[i] = Some(r);
            }
            IrOp::VshiftImm => {
                let a_raw = need_val!(wi.a)?;
                let elem = wi.aux & 3;
                let kind = wi.aux >> 2;
                let vty = v_elem_ty(elem);
                let a = bitcast_v(pos, vty, a_raw);
                let sh = pos.ins().iconst(types::I32, wi.aux16 as i64);
                let r_ty = match kind {
                    0 => pos.ins().ishl(a, sh),
                    1 => pos.ins().ushr(a, sh),
                    2 => pos.ins().sshr(a, sh),
                    _ => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                let r_bytes = bitcast_v(pos, types::I8X16, r_ty);
                vals[i] = Some(if wi.fl_w32() {
                    emit_vzero_hi(pos, r_bytes)
                } else {
                    r_bytes
                });
            }
            // ---- Wave 2B: Expanded AdvSIMD v128 ops ----
            IrOp::Vconst128 => {
                let lo = imms[wi.aux16 as usize];
                let hi = imms[wi.aux16 as usize + 1];
                vals[i] = Some(vconst_u64x2(pos, lo, hi));
            }
            IrOp::Vshuffle => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let lo = imms[wi.aux16 as usize].to_le_bytes();
                let hi = imms[wi.aux16 as usize + 1].to_le_bytes();
                let mut mask = [0u8; 16];
                mask[..8].copy_from_slice(&lo);
                mask[8..].copy_from_slice(&hi);
                let mut r = vshuffle_bytes(pos, a, b, mask);
                if wi.fl_w32() {
                    r = emit_vzero_hi(pos, r);
                }
                vals[i] = Some(r);
            }
            IrOp::Vswizzle => {
                let (a, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let mut r = pos.ins().swizzle(a, b);
                if wi.fl_w32() {
                    r = emit_vzero_hi(pos, r);
                }
                vals[i] = Some(r);
            }
            IrOp::VextractLane => {
                let a_raw = need_val!(wi.a)?;
                let elem = wi.aux & 3;
                let lane = wi.aux >> 2;
                let a_ty = bitcast_v(pos, v_elem_ty(elem), a_raw);
                let raw = pos.ins().extractlane(a_ty, lane);
                let out = if elem == 3 {
                    raw
                } else if wi.fl_signed() {
                    if wi.fl_w32() {
                        let s32 = if elem == 2 {
                            raw
                        } else {
                            pos.ins().sextend(types::I32, raw)
                        };
                        pos.ins().uextend(types::I64, s32)
                    } else {
                        pos.ins().sextend(types::I64, raw)
                    }
                } else {
                    pos.ins().uextend(types::I64, raw)
                };
                vals[i] = Some(out);
            }
            IrOp::VinsLane => {
                let (a_raw, b) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let elem = wi.aux & 3;
                let lane = wi.aux >> 2;
                let s = match elem {
                    0 => pos.ins().ireduce(types::I8, b),
                    1 => pos.ins().ireduce(types::I16, b),
                    2 => pos.ins().ireduce(types::I32, b),
                    _ => b,
                };
                let a_ty = bitcast_v(pos, v_elem_ty(elem), a_raw);
                let ins = pos.ins().insertlane(a_ty, s, lane);
                vals[i] = Some(bitcast_v(pos, types::I8X16, ins));
            }
            IrOp::VintUn => {
                let a_raw = need_val!(wi.a)?;
                let elem = wi.aux & 3;
                let subop = wi.aux >> 2;
                let r_bytes = match subop {
                    0 => {
                        let a_ty = bitcast_v(pos, v_elem_ty(elem), a_raw);
                        let r = pos.ins().iabs(a_ty);
                        bitcast_v(pos, types::I8X16, r)
                    }
                    1 => {
                        let a_ty = bitcast_v(pos, v_elem_ty(elem), a_raw);
                        let r = pos.ins().ineg(a_ty);
                        bitcast_v(pos, types::I8X16, r)
                    }
                    2 => {
                        if elem != 0 {
                            return Err(WireError::UnsupportedInSlice(wi.op as u8));
                        }
                        pos.ins().popcnt(a_raw)
                    }
                    3 => {
                        if elem != 0 {
                            return Err(WireError::UnsupportedInSlice(wi.op as u8));
                        }
                        let lut = vconst_bytes(
                            pos,
                            [
                                0x0, 0x8, 0x4, 0xc, 0x2, 0xa, 0x6, 0xe, 0x1, 0x9, 0x5, 0xd, 0x3,
                                0xb, 0x7, 0xf,
                            ],
                        );
                        let lo_mask = vconst_splat_elem(pos, 0x0f, 0);
                        let sh4 = pos.ins().iconst(types::I32, 4);
                        let lo_nib = pos.ins().band(a_raw, lo_mask);
                        let hi_nib = pos.ins().ushr(a_raw, sh4);
                        let sw_lo = pos.ins().swizzle(lut, lo_nib);
                        let rev_lo = pos.ins().ishl(sw_lo, sh4);
                        let rev_hi = pos.ins().swizzle(lut, hi_nib);
                        pos.ins().bor(rev_lo, rev_hi)
                    }
                    4 => {
                        if elem > 2 {
                            return Err(WireError::UnsupportedInSlice(wi.op as u8));
                        }
                        emit_vec_clz(pos, a_raw, elem)
                    }
                    5 => {
                        if elem > 2 {
                            return Err(WireError::UnsupportedInSlice(wi.op as u8));
                        }
                        let vty = v_elem_ty(elem);
                        let a_ty = bitcast_v(pos, vty, a_raw);
                        let sh1 = pos.ins().iconst(types::I32, 1);
                        let shifted = pos.ins().sshr(a_ty, sh1);
                        let xored_ty = pos.ins().bxor(a_ty, shifted);
                        let xored = bitcast_v(pos, types::I8X16, xored_ty);
                        let lz_b = emit_vec_clz(pos, xored, elem);
                        let lz = bitcast_v(pos, vty, lz_b);
                        let one_b = vconst_splat_elem(pos, 1, elem);
                        let one = bitcast_v(pos, vty, one_b);
                        let diff = pos.ins().isub(lz, one);
                        bitcast_v(pos, types::I8X16, diff)
                    }
                    _ => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                vals[i] = Some(if wi.fl_w32() {
                    emit_vzero_hi(pos, r_bytes)
                } else {
                    r_bytes
                });
            }
            IrOp::Vwiden => {
                let a_raw = need_val!(wi.a)?;
                let narrow_elem = wi.aux & 3;
                if narrow_elem > 2 {
                    return Err(WireError::UnsupportedInSlice(wi.op as u8));
                }
                let high = ((wi.aux >> 2) & 1) != 0;
                let uns = ((wi.aux >> 3) & 1) != 0;
                let w = emit_vec_widen(pos, a_raw, narrow_elem, high, uns);
                vals[i] = Some(bitcast_v(pos, types::I8X16, w));
            }
            IrOp::Vextmul => {
                let (a_raw, b_raw) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let narrow_elem = wi.aux & 3;
                if narrow_elem > 2 {
                    return Err(WireError::UnsupportedInSlice(wi.op as u8));
                }
                let high = ((wi.aux >> 2) & 1) != 0;
                let uns = ((wi.aux >> 3) & 1) != 0;
                let wa = emit_vec_widen(pos, a_raw, narrow_elem, high, uns);
                let wb = emit_vec_widen(pos, b_raw, narrow_elem, high, uns);
                let prod = pos.ins().imul(wa, wb);
                vals[i] = Some(bitcast_v(pos, types::I8X16, prod));
            }
            IrOp::VextaddP => {
                let a_raw = need_val!(wi.a)?;
                let narrow_elem = wi.aux & 3;
                if narrow_elem > 1 {
                    return Err(WireError::UnsupportedInSlice(wi.op as u8));
                }
                let uns = ((wi.aux >> 2) & 1) != 0;
                let lo = emit_vec_widen(pos, a_raw, narrow_elem, false, uns);
                let hi = emit_vec_widen(pos, a_raw, narrow_elem, true, uns);
                let sum = pos.ins().iadd_pairwise(lo, hi);
                let r_bytes = bitcast_v(pos, types::I8X16, sum);
                vals[i] = Some(if wi.fl_w32() {
                    emit_vzero_hi(pos, r_bytes)
                } else {
                    r_bytes
                });
            }
            IrOp::Vacross => {
                let a_raw = need_val!(wi.a)?;
                let elem = wi.aux & 3;
                let kind = wi.aux >> 2;
                if elem > 2 || kind > 6 {
                    return Err(WireError::UnsupportedInSlice(wi.op as u8));
                }
                vals[i] = Some(emit_vec_across(pos, a_raw, elem, kind, wi.fl_w32()));
            }
            IrOp::Vdot => {
                let (a_raw, b_raw, c_raw) = (need_val!(wi.a)?, need_val!(wi.b)?, need_val!(wi.c)?);
                let uns = wi.aux != 0;
                let b_lo = emit_vec_widen(pos, b_raw, 0, false, uns);
                let c_lo = emit_vec_widen(pos, c_raw, 0, false, uns);
                let p_lo_ty = pos.ins().imul(b_lo, c_lo);
                let p_lo = bitcast_v(pos, types::I8X16, p_lo_ty);
                let b_hi = emit_vec_widen(pos, b_raw, 0, true, uns);
                let c_hi = emit_vec_widen(pos, c_raw, 0, true, uns);
                let p_hi_ty = pos.ins().imul(b_hi, c_hi);
                let p_hi = bitcast_v(pos, types::I8X16, p_hi_ty);

                let plo_lo = emit_vec_widen(pos, p_lo, 1, false, uns);
                let plo_hi = emit_vec_widen(pos, p_lo, 1, true, uns);
                let s0 = pos.ins().iadd_pairwise(plo_lo, plo_hi);
                let phi_lo = emit_vec_widen(pos, p_hi, 1, false, uns);
                let phi_hi = emit_vec_widen(pos, p_hi, 1, true, uns);
                let s1 = pos.ins().iadd_pairwise(phi_lo, phi_hi);
                let dots = pos.ins().iadd_pairwise(s0, s1);
                let a32 = bitcast_v(pos, types::I32X4, a_raw);
                let sum32 = pos.ins().iadd(a32, dots);
                let r_bytes = bitcast_v(pos, types::I8X16, sum32);
                vals[i] = Some(if wi.fl_w32() {
                    emit_vzero_hi(pos, r_bytes)
                } else {
                    r_bytes
                });
            }
            IrOp::VshlReg => {
                let (a_raw, b_raw) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let elem = wi.aux & 3;
                let signed = ((wi.aux >> 2) & 1) != 0;
                let round = ((wi.aux >> 3) & 1) != 0;
                vals[i] = Some(emit_vec_shl_reg(
                    pos,
                    a_raw,
                    b_raw,
                    elem,
                    signed,
                    round,
                    wi.fl_w32(),
                ));
            }
            IrOp::VqBin => {
                let (a_raw, b_raw) = (need_val!(wi.a)?, need_val!(wi.b)?);
                let elem = wi.aux & 3;
                let subop = wi.aux >> 2;
                let c_opt = if wi.c != NO_VAL {
                    Some(need_val!(wi.c)?)
                } else {
                    None
                };
                vals[i] = Some(emit_vec_qbin(
                    pos,
                    a_raw,
                    b_raw,
                    c_opt,
                    elem,
                    subop,
                    wi.fl_w32(),
                    wi.fl_sub(),
                    wi.fl_signed(),
                    x_ptr,
                    trusted_mem,
                )?);
            }
            IrOp::VqUn => {
                let a_raw = need_val!(wi.a)?;
                let elem = wi.aux & 3;
                let subop = wi.aux >> 2;
                vals[i] = Some(emit_vec_qun(
                    pos,
                    a_raw,
                    elem,
                    subop,
                    wi.aux16,
                    wi.fl_w32(),
                    wi.fl_sub(),
                    x_ptr,
                    trusted_mem,
                )?);
            }
            IrOp::VqNarrow => {
                let a_raw = need_val!(wi.a)?;
                let narrow_elem = wi.aux & 3;
                let x_bits = wi.aux >> 2;
                let b_opt = if wi.b != NO_VAL {
                    Some(need_val!(wi.b)?)
                } else {
                    None
                };
                vals[i] = Some(emit_vec_qnarrow(
                    pos,
                    a_raw,
                    b_opt,
                    narrow_elem,
                    x_bits,
                    wi.aux16,
                    wi.fl_w32(),
                    x_ptr,
                    trusted_mem,
                )?);
            }
            IrOp::VfpFma => {
                let (a_raw, b_raw, c_raw) = (need_val!(wi.a)?, need_val!(wi.b)?, need_val!(wi.c)?);
                let is_f64 = ((wi.aux >> 4) & 1) != 0;
                let subop = wi.aux & 15;
                if let Some(r) = emit_vec_fp_fma(
                    pos,
                    a_raw,
                    b_raw,
                    c_raw,
                    is_f64,
                    subop,
                    wi.fl_w32(),
                    wi.fl_sub(),
                    flow.fp_exact && wi.fl_side_fx(),
                    host_has_fma(),
                    x_ptr,
                    cur_jl,
                    pack_hb_op_k(wi.aux16 as i64),
                    &mut cached_fp_ok,
                    promoted,
                    shared_hb,
                    trusted_mem,
                )? {
                    vals[i] = Some(r);
                } else {
                    terminated = true;
                }
            }
            IrOp::VfpUn => {
                let a_raw = need_val!(wi.a)?;
                let b_opt = if wi.b != NO_VAL {
                    Some(need_val!(wi.b)?)
                } else {
                    None
                };
                let is_f64 = ((wi.aux >> 5) & 1) != 0;
                let subop = wi.aux & 31;
                vals[i] = Some(emit_vec_fp_un(
                    pos,
                    a_raw,
                    b_opt,
                    is_f64,
                    subop,
                    wi.fl_w32(),
                    wi.fl_sub(),
                    wi.fl_signed(),
                    flow.fp_exact && wi.fl_side_fx(),
                    x_ptr,
                    cur_jl,
                    pack_hb_op_k(wi.aux16 as i64),
                    &mut cached_fp_ok,
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?);
            }
            IrOp::Vsha256 => {
                let a_raw = need_val!(wi.a)?;
                let b_raw = need_val!(wi.b)?;
                let c_opt = if wi.c != NO_VAL {
                    Some(need_val!(wi.c)?)
                } else {
                    None
                };
                vals[i] = Some(emit_vec_sha256(pos, a_raw, b_raw, c_opt, wi.aux)?);
            }
            // ---- Wave 3: LSE Atomics (naturally aligned + hw_perm or SW D-TLB checked) ----
            IrOp::AtomicLoad => {
                last_pair = None;
                let sz_log2 = wi.aux16 & MEM_SZ_MASK;
                let size = 1u64 << sz_log2;
                let is_signed = (wi.aux16 & MEM_SIGNED) != 0;
                let is_w32_mask = (wi.aux16 & MEM_W32_MASK) != 0;
                let va = need_val!(wi.a)?;
                let eff_addr = match mem_ctx {
                    Some(MemAccessCtx::HwMmu {
                        ctx_ptr,
                        gva_ptr,
                        perm_ptr,
                        va_limit,
                        is_mem32,
                        inline_cold_sw_probe,
                        guard_page,
                    }) => {
                        let (eff_perm, eff_lim) = if guard_page {
                            let p = pos
                                .ins()
                                .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                            let l = if full_hw_perm && va_limit_is_4gib {
                                ctx_ptr
                            } else {
                                pos.ins()
                                    .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF)
                            };
                            (p, l)
                        } else {
                            (perm_ptr, va_limit)
                        };
                        let eff_base = emit_aligned_hw_perm_guard(
                            pos,
                            va,
                            size,
                            1,
                            full_hw_perm,
                            va_limit_is_4gib,
                            ctx_ptr,
                            gva_ptr,
                            eff_perm,
                            eff_lim,
                            is_mem32,
                            inline_cold_sw_probe,
                            x_ptr,
                            cur_jl,
                            pack_hb_op_k(wi.aux as i64),
                            wi.b,
                            &flags_repr,
                            promoted,
                            shared_hb,
                            trusted_mem,
                        )?;
                        pos.ins().iadd(eff_base, va)
                    }
                    Some(MemAccessCtx::SwDtlb {
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_r_ptr,
                        is_mem32,
                        ..
                    }) => emit_sw_dtlb_translate(
                        pos,
                        va,
                        size,
                        true,
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_r_ptr,
                        is_mem32,
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux as i64),
                        wi.b,
                        &flags_repr,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )?,
                    None => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                // Natural alignment is guaranteed for 1/2/4/8-byte accesses,
                // giving single-copy atomicity on both AArch64 and x86_64.
                let atomic_mem = guest_mem.with_aligned(true);
                let loaded = match sz_log2 {
                    0 => {
                        if is_signed && is_w32_mask {
                            let v32 = pos.ins().sload8(types::I32, atomic_mem, eff_addr, 0);
                            pos.ins().uextend(types::I64, v32)
                        } else if is_signed {
                            pos.ins().sload8(types::I64, atomic_mem, eff_addr, 0)
                        } else {
                            pos.ins().uload8(types::I64, atomic_mem, eff_addr, 0)
                        }
                    }
                    1 => {
                        if is_signed && is_w32_mask {
                            let v32 = pos.ins().sload16(types::I32, atomic_mem, eff_addr, 0);
                            pos.ins().uextend(types::I64, v32)
                        } else if is_signed {
                            pos.ins().sload16(types::I64, atomic_mem, eff_addr, 0)
                        } else {
                            pos.ins().uload16(types::I64, atomic_mem, eff_addr, 0)
                        }
                    }
                    2 => {
                        if is_signed {
                            pos.ins().sload32(atomic_mem, eff_addr, 0)
                        } else {
                            pos.ins().uload32(atomic_mem, eff_addr, 0)
                        }
                    }
                    3 => pos.ins().load(types::I64, atomic_mem, eff_addr, 0),
                    _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                };
                if !is_up {
                    // Acquire memory barrier (`dmb ish` on aarch64, `mfence` on x86_64)
                    // for `LDAR`/`LDAPR`/`LDAPUR` in SMP mode.
                    pos.ins().fence();
                }
                vals[i] = Some(loaded);
            }
            IrOp::AtomicStore => {
                last_pair = None;
                let sz_log2 = wi.aux16 & MEM_SZ_MASK;
                let size = 1u64 << sz_log2;
                let va = need_val!(wi.a)?;
                let sv = need_val!(wi.b)?;
                let eff_addr = match mem_ctx {
                    Some(MemAccessCtx::HwMmu {
                        ctx_ptr,
                        gva_ptr,
                        perm_ptr,
                        va_limit,
                        is_mem32,
                        inline_cold_sw_probe,
                        guard_page,
                    }) => {
                        let (eff_perm, eff_lim) = if guard_page {
                            let p = pos
                                .ins()
                                .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                            let l = if full_hw_perm && va_limit_is_4gib {
                                ctx_ptr
                            } else {
                                pos.ins()
                                    .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF)
                            };
                            (p, l)
                        } else {
                            (perm_ptr, va_limit)
                        };
                        let eff_base = emit_aligned_hw_perm_guard(
                            pos,
                            va,
                            size,
                            2,
                            full_hw_perm,
                            va_limit_is_4gib,
                            ctx_ptr,
                            gva_ptr,
                            eff_perm,
                            eff_lim,
                            is_mem32,
                            inline_cold_sw_probe,
                            x_ptr,
                            cur_jl,
                            pack_hb_op_k(wi.aux as i64),
                            wi.c,
                            &flags_repr,
                            promoted,
                            shared_hb,
                            trusted_mem,
                        )?;
                        pos.ins().iadd(eff_base, va)
                    }
                    Some(MemAccessCtx::SwDtlb {
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_w_ptr,
                        is_mem32,
                        ..
                    }) => emit_sw_dtlb_translate(
                        pos,
                        va,
                        size,
                        true,
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_w_ptr,
                        is_mem32,
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux as i64),
                        wi.c,
                        &flags_repr,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )?,
                    None => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                let atomic_mem = guest_mem.with_aligned(true);
                if !is_up {
                    // Release memory barrier before `STLR`/`STLUR` in SMP mode.
                    pos.ins().fence();
                }
                match sz_log2 {
                    0 => {
                        pos.ins().istore8(atomic_mem, sv, eff_addr, 0);
                    }
                    1 => {
                        pos.ins().istore16(atomic_mem, sv, eff_addr, 0);
                    }
                    2 => {
                        pos.ins().istore32(atomic_mem, sv, eff_addr, 0);
                    }
                    3 => {
                        pos.ins().store(atomic_mem, sv, eff_addr, 0);
                    }
                    _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                }
                if !is_up {
                    // RCsc StoreLoad barrier after `STLR`/`STLUR` so a subsequent
                    // `LDAR` cannot be reordered before this store on ARM64/x86_64.
                    pos.ins().fence();
                }
            }
            IrOp::AtomicRmw => {
                last_pair = None;
                let sz_log2 = wi.aux16 & MEM_SZ_MASK;
                let lse_op = wi.aux16 >> 2;
                let size = 1u64 << sz_log2;
                let va = need_val_ty!(wi.a, types::I64)?;
                let raw_opv = need_val_ty!(wi.b, types::I64)?;
                let eff_addr = match mem_ctx {
                    Some(MemAccessCtx::HwMmu {
                        ctx_ptr,
                        gva_ptr,
                        perm_ptr,
                        va_limit,
                        is_mem32,
                        inline_cold_sw_probe,
                        guard_page,
                    }) => {
                        let (eff_perm, eff_lim) = if guard_page {
                            let p = pos
                                .ins()
                                .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                            let l = if full_hw_perm && va_limit_is_4gib {
                                ctx_ptr
                            } else {
                                pos.ins()
                                    .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF)
                            };
                            (p, l)
                        } else {
                            (perm_ptr, va_limit)
                        };
                        let eff_base = emit_aligned_hw_perm_guard(
                            pos,
                            va,
                            size,
                            3,
                            full_hw_perm,
                            va_limit_is_4gib,
                            ctx_ptr,
                            gva_ptr,
                            eff_perm,
                            eff_lim,
                            is_mem32,
                            inline_cold_sw_probe,
                            x_ptr,
                            cur_jl,
                            pack_hb_op_k(wi.aux as i64),
                            wi.c,
                            &flags_repr,
                            promoted,
                            shared_hb,
                            trusted_mem,
                        )?;
                        pos.ins().iadd(eff_base, va)
                    }
                    Some(MemAccessCtx::SwDtlb {
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_w_ptr,
                        is_mem32,
                        ..
                    }) => emit_sw_dtlb_translate(
                        pos,
                        va,
                        size,
                        true,
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_w_ptr,
                        is_mem32,
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux as i64),
                        wi.c,
                        &flags_repr,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )?,
                    None => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                let ty = match sz_log2 {
                    0 => types::I8,
                    1 => types::I16,
                    2 => types::I32,
                    3 => types::I64,
                    _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                };
                let mut opv = if ty == types::I64 {
                    raw_opv
                } else {
                    pos.ins().ireduce(ty, raw_opv)
                };
                let rmw_op = match lse_op {
                    0 => AtomicRmwOp::Add,
                    1 => {
                        // LDCLR: atomic AND with bitwise NOT of operand
                        opv = pos.ins().bnot(opv);
                        AtomicRmwOp::And
                    }
                    2 => AtomicRmwOp::Xor,
                    3 => AtomicRmwOp::Or,
                    4 => AtomicRmwOp::Smax,
                    5 => AtomicRmwOp::Smin,
                    6 => AtomicRmwOp::Umax,
                    7 => AtomicRmwOp::Umin,
                    8 => AtomicRmwOp::Xchg,
                    _ => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                let old = pos
                    .ins()
                    .atomic_rmw(ty, trusted_mem, rmw_op, eff_addr, opv);
                vals[i] = Some(if ty == types::I64 {
                    old
                } else {
                    pos.ins().uextend(types::I64, old)
                });
            }
            IrOp::AtomicCas => {
                last_pair = None;
                let sz_log2 = wi.aux16 & MEM_SZ_MASK;
                let size = 1u64 << sz_log2;
                let va = need_val_ty!(wi.a, types::I64)?;
                let raw_exp = need_val_ty!(wi.b, types::I64)?;
                let raw_new = need_val_ty!(wi.c, types::I64)?;
                let eff_addr = match mem_ctx {
                    Some(MemAccessCtx::HwMmu {
                        ctx_ptr,
                        gva_ptr,
                        perm_ptr,
                        va_limit,
                        is_mem32,
                        inline_cold_sw_probe,
                        guard_page,
                    }) => {
                        let (eff_perm, eff_lim) = if guard_page {
                            let p = pos
                                .ins()
                                .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
                            let l = if full_hw_perm && va_limit_is_4gib {
                                ctx_ptr
                            } else {
                                pos.ins()
                                    .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF)
                            };
                            (p, l)
                        } else {
                            (perm_ptr, va_limit)
                        };
                        let eff_base = emit_aligned_hw_perm_guard(
                            pos,
                            va,
                            size,
                            3,
                            full_hw_perm,
                            va_limit_is_4gib,
                            ctx_ptr,
                            gva_ptr,
                            eff_perm,
                            eff_lim,
                            is_mem32,
                            inline_cold_sw_probe,
                            x_ptr,
                            cur_jl,
                            pack_hb_op_k(wi.aux as i64),
                            NO_VAL,
                            &flags_repr,
                            promoted,
                            shared_hb,
                            trusted_mem,
                        )?;
                        pos.ins().iadd(eff_base, va)
                    }
                    Some(MemAccessCtx::SwDtlb {
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_w_ptr,
                        is_mem32,
                        ..
                    }) => emit_sw_dtlb_translate(
                        pos,
                        va,
                        size,
                        true,
                        mem0_ptr,
                        mem0_safe_limit,
                        tlb_w_ptr,
                        is_mem32,
                        x_ptr,
                        cur_jl,
                        pack_hb_op_k(wi.aux as i64),
                        NO_VAL,
                        &flags_repr,
                        promoted,
                        shared_hb,
                        trusted_mem,
                    )?,
                    None => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
                };
                let ty = match sz_log2 {
                    0 => types::I8,
                    1 => types::I16,
                    2 => types::I32,
                    3 => types::I64,
                    _ => return Err(WireError::InvalidMemSize { inst: i, sz_log2 }),
                };
                let exp = if ty == types::I64 {
                    raw_exp
                } else {
                    pos.ins().ireduce(ty, raw_exp)
                };
                let newv = if ty == types::I64 {
                    raw_new
                } else {
                    pos.ins().ireduce(ty, raw_new)
                };
                let old = pos.ins().atomic_cas(trusted_mem, eff_addr, exp, newv);
                vals[i] = Some(if ty == types::I64 {
                    old
                } else {
                    pos.ins().uextend(types::I64, old)
                });
            }
            _ => return Err(WireError::UnsupportedInSlice(wi.op as u8)),
        }
    }

    if !terminated {
        let end_pc = flow.end_pc;
        if flow.partial_handback {
            promoted.flush_to_host(pos, x_ptr, trusted_mem);
            flow.write_cur_on_exit(pos, ctx_ptr, trusted_mem);
            emit_return_code(pos, cur_jl, (flow.handback_op & 0xff) as i64);
        } else {
            emit_static_exit(
                pos,
                pc_rel,
                flow,
                &mut tail_ctx,
                ctx_ptr,
                x_ptr,
                cur_jl,
                end_pc,
                false,
                promoted,
                page_cache,
                trusted_mem,
            );
        }
    }

    Ok(())
}


/// Emit `self_loop` back-edge matching `jitcore.zig::backEdge`:
/// checks `*irqp != 0` and (unless `no_budget`) `cur_jl <u n_insn`.
/// When `deferred_nzcv != NO_VAL`, packs & stores `NZCV` ONLY in the cold
/// `stop_blk` (zero flag-packing instructions on the hot back-edge!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_back_edge(
    pos: &mut FuncCursor<'_>,
    pc_rel: &mut PcRelEmitter<'_>,
    loop_head: cranelift_codegen::ir::Block,
    irqp_ptr: Option<Value>,
    ctx_ptr: Value,
    x_ptr: Value,
    cur_jl: Value,
    start_pc_val: u64,
    n_insn: u16,
    no_budget: bool,
    deferred_nzcv: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    page_cache: &PageCacheState,
    trusted_mem: MemFlagsData,
) -> Result<(), WireError> {
    let stop_blk = pos.func.dfg.make_block();
    let cont_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cont_blk);
    pos.func.layout.append_block(stop_blk);
    pos.func.layout.set_cold(stop_blk);

    let mut stop_cond: Option<Value> = None;
    if let Some(ip) = irqp_ptr {
        // `ip` was normalized in `entry` to `&ZERO_IRQ` when null, avoiding a
        // null-check branch inside the hot loop back-edge.
        let w = pos.ins().load(types::I32, trusted_mem, ip, 0);
        stop_cond = Some(pos.ins().icmp_imm_s(IntCC::NotEqual, w, 0));
    }

    if !no_budget {
        let low_jl = pos
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, cur_jl, n_insn as i64);
        stop_cond = Some(match stop_cond {
            Some(prev) => pos.ins().bor(prev, low_jl),
            None => low_jl,
        });
    }

    if let Some(sc) = stop_cond {
        pos.ins().brif(sc, stop_blk, &[], cont_blk, &[]);
    } else {
        pos.ins().jump(cont_blk, &[]);
    }

    pos.goto_bottom(stop_blk);
    if deferred_nzcv != NO_VAL {
        let packed = emit_pack_nzcv(pos, flags_repr, deferred_nzcv as usize)?;
        let low = pos.ins().ireduce(types::I32, packed);
        pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
    }
    promoted.flush_to_host(pos, x_ptr, trusted_mem);
    emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
    let start_pc = pc_rel.emit_pc_va(pos, start_pc_val);
    pos.ins().store(trusted_mem, start_pc, x_ptr, SLOT_PC_OFF);
    let shifted = pos.ins().ishl_imm_u(cur_jl, 8);
    let res = pos.ins().bor_imm_s(shifted, CODE_DONE_STOP);
    pos.ins().return_(&[res]);

    pos.goto_bottom(cont_blk);
    let next_jl = if !no_budget {
        pos.ins().iadd_imm_s(cur_jl, -(n_insn as i64))
    } else {
        cur_jl
    };
    let mut back_args = SmallBlockArgs::new();
    back_args.push(next_jl.into());
    promoted.push_jump_args(&mut back_args);
    page_cache.push_loop_args(&mut back_args);
    pos.ins().jump(loop_head, &back_args);
    Ok(())
}

/// Non-trapping AArch64 `UDIV`: returns `0` when `b == 0`.
pub(crate) fn emit_safe_udiv(pos: &mut FuncCursor<'_>, ty: Type, a: Value, b: Value) -> Value {
    let is_zero = pos.ins().icmp_imm_s(IntCC::Equal, b, 0);
    let one = pos.ins().iconst(ty, 1);
    let zero = pos.ins().iconst(ty, 0);
    let safe_b = pos.ins().select(is_zero, one, b);
    let q = pos.ins().udiv(a, safe_b);
    pos.ins().select(is_zero, zero, q)
}

/// Non-trapping AArch64 `SDIV`: returns `0` when `b == 0`, and `INT_MIN` when
/// `a == INT_MIN && b == -1`.
pub(crate) fn emit_safe_sdiv(pos: &mut FuncCursor<'_>, ty: Type, a: Value, b: Value) -> Value {
    let is_zero = pos.ins().icmp_imm_s(IntCC::Equal, b, 0);
    let min_val: i64 = if ty == types::I32 {
        i32::MIN as i64
    } else {
        i64::MIN
    };
    let is_min = pos.ins().icmp_imm_s(IntCC::Equal, a, min_val);
    let is_neg1 = pos.ins().icmp_imm_s(IntCC::Equal, b, -1);
    let is_ovf = pos.ins().band(is_min, is_neg1);
    let is_bad = pos.ins().bor(is_zero, is_ovf);

    let one = pos.ins().iconst(ty, 1);
    let zero = pos.ins().iconst(ty, 0);
    let min_c = pos.ins().iconst(ty, min_val);
    let safe_b = pos.ins().select(is_bad, one, b);
    let q = pos.ins().sdiv(a, safe_b);
    let q_no_zero = pos.ins().select(is_zero, zero, q);
    pos.ins().select(is_ovf, min_c, q_no_zero)
}

/// Lower `ir.Op.rev1` (`aux`: 0=RBIT, 1=REV16, 2=REV32, 3=REV, 5=CLS; `a: i64 -> i64`).
pub(crate) fn emit_rev1(pos: &mut FuncCursor<'_>, a: Value, aux: u8, w32: bool) -> Result<Value, WireError> {
    if w32 {
        let a32 = pos.ins().ireduce(types::I32, a);
        let r32 = match aux {
            0 => pos.ins().bitrev(a32),
            1 => {
                // REV16 in 32-bit: swap bytes in each 16-bit halfword
                let m = 0x00ff_00ff_u32 as i32 as i64;
                let lo = pos.ins().band_imm_s(a32, m);
                let lo_sh = pos.ins().ishl_imm_u(lo, 8);
                let hi = pos.ins().ushr_imm_u(a32, 8);
                let hi_m = pos.ins().band_imm_s(hi, m);
                pos.ins().bor(lo_sh, hi_m)
            }
            2 | 3 => pos.ins().bswap(a32),
            5 => {
                let sh = pos.ins().ishl_imm_u(a32, 1);
                let x = pos.ins().bxor(a32, sh);
                let o1 = pos.ins().bor_imm_s(x, 1);
                pos.ins().clz(o1)
            }
            _ => return Err(WireError::UnsupportedInSlice(IrOp::Rev1 as u8)),
        };
        Ok(pos.ins().uextend(types::I64, r32))
    } else {
        match aux {
            0 => Ok(pos.ins().bitrev(a)),
            1 => {
                let m = pos.ins().iconst(types::I64, 0x00ff_00ff_00ff_00ff_u64 as i64);
                let lo = pos.ins().band(a, m);
                let lo_sh = pos.ins().ishl_imm_u(lo, 8);
                let hi = pos.ins().ushr_imm_u(a, 8);
                let hi_m = pos.ins().band(hi, m);
                Ok(pos.ins().bor(lo_sh, hi_m))
            }
            2 => {
                // REV32 in 64-bit: bswap each 32-bit half
                let sw = pos.ins().bswap(a);
                Ok(pos.ins().rotr_imm_u(sw, 32))
            }
            3 => Ok(pos.ins().bswap(a)),
            5 => {
                let sh = pos.ins().ishl_imm_u(a, 1);
                let x = pos.ins().bxor(a, sh);
                let o1 = pos.ins().bor_imm_s(x, 1);
                Ok(pos.ins().clz(o1))
            }
            _ => Err(WireError::UnsupportedInSlice(IrOp::Rev1 as u8)),
        }
    }
}

/// Pack a lazy flag into architectural NZCV word (bits 31..28, `i64`).
pub(crate) fn emit_pack_nzcv(
    pos: &mut FuncCursor<'_>,
    flags_repr: &[Option<LazyFlag>],
    idx: usize,
) -> Result<Value, WireError> {
    let lf = flags_repr[idx].ok_or(WireError::TypeMismatch {
        inst: idx,
        expected: "flags",
    })?;
    match lf {
        LazyFlag::Exact { nzcv64 } => Ok(nzcv64),
        LazyFlag::Ccmp {
            cond,
            inner,
            def_nzcv4,
            ..
        } => {
            let inner_v = emit_pack_nzcv(pos, flags_repr, inner)?;
            let def_v = pos.ins().iconst(types::I64, (def_nzcv4 as i64) << 28);
            Ok(pos.ins().select(cond, inner_v, def_v))
        }
        LazyFlag::Logic { res, .. } => {
            let n_b = pos.ins().icmp_imm_s(IntCC::SignedLessThan, res, 0);
            let z_b = pos.ins().icmp_imm_s(IntCC::Equal, res, 0);
            let n32 = pos.ins().uextend(types::I32, n_b);
            let z32 = pos.ins().uextend(types::I32, z_b);
            let n_sh = pos.ins().ishl_imm_u(n32, 31);
            let z_sh = pos.ins().ishl_imm_u(z32, 30);
            let nz32 = pos.ins().bor(n_sh, z_sh);
            Ok(pos.ins().uextend(types::I64, nz32))
        }
        LazyFlag::Sub { a, b, w32 } => {
            let b_val = match b {
                FlagRhs::Val(v) => v,
                FlagRhs::Const(c) => pos
                    .ins()
                    .iconst(if w32 { types::I32 } else { types::I64 }, c),
            };
            let r = pos.ins().isub(a, b_val);
            let n_b = pos.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0);
            let z_b = pos.ins().icmp_imm_s(IntCC::Equal, r, 0);
            let c_b = pos
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, a, b_val);
            let axb = pos.ins().bxor(a, b_val);
            let axr = pos.ins().bxor(a, r);
            let ov = pos.ins().band(axb, axr);
            let v_b = pos.ins().icmp_imm_s(IntCC::SignedLessThan, ov, 0);
            Ok(pack_nzcv_bits(pos, n_b, z_b, c_b, v_b))
        }
        LazyFlag::Add { a, b, w32 } => {
            let b_val = match b {
                FlagRhs::Val(v) => v,
                FlagRhs::Const(c) => pos
                    .ins()
                    .iconst(if w32 { types::I32 } else { types::I64 }, c),
            };
            let r = pos.ins().iadd(a, b_val);
            let n_b = pos.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0);
            let z_b = pos.ins().icmp_imm_s(IntCC::Equal, r, 0);
            let c_b = pos.ins().icmp(IntCC::UnsignedLessThan, r, a);
            let axr = pos.ins().bxor(a, r);
            let bxr = pos.ins().bxor(b_val, r);
            let ov = pos.ins().band(axr, bxr);
            let v_b = pos.ins().icmp_imm_s(IntCC::SignedLessThan, ov, 0);
            Ok(pack_nzcv_bits(pos, n_b, z_b, c_b, v_b))
        }
        LazyFlag::Fcmp { a, b } => {
            // ARMv8 FCMP NZCV:
            // eq => Z|C (0x6), lt => N (0x8), gt => C (0x2), unordered => C|V (0x3)
            let is_eq = pos.ins().fcmp(FloatCC::Equal, a, b);
            let is_lt = pos.ins().fcmp(FloatCC::LessThan, a, b);
            let is_unord = pos.ins().fcmp(FloatCC::Unordered, a, b);
            let is_gt = pos.ins().fcmp(FloatCC::GreaterThan, a, b);
            let c_or_eq = pos.ins().bor(is_eq, is_gt);
            let c_b = pos.ins().bor(c_or_eq, is_unord);
            Ok(pack_nzcv_bits(pos, is_lt, is_eq, c_b, is_unord))
        }
    }
}

pub(crate) fn pack_nzcv_bits(
    pos: &mut FuncCursor<'_>,
    n_b: Value,
    z_b: Value,
    c_b: Value,
    v_b: Value,
) -> Value {
    let n32 = pos.ins().uextend(types::I32, n_b);
    let z32 = pos.ins().uextend(types::I32, z_b);
    let c32 = pos.ins().uextend(types::I32, c_b);
    let v32 = pos.ins().uextend(types::I32, v_b);
    let n_sh = pos.ins().ishl_imm_u(n32, 31);
    let z_sh = pos.ins().ishl_imm_u(z32, 30);
    let c_sh = pos.ins().ishl_imm_u(c32, 29);
    let v_sh = pos.ins().ishl_imm_u(v32, 28);
    let nz = pos.ins().bor(n_sh, z_sh);
    let cv = pos.ins().bor(c_sh, v_sh);
    let nzcv32 = pos.ins().bor(nz, cv);
    pos.ins().uextend(types::I64, nzcv32)
}

pub(crate) enum TestCondVal {
    Const(u64),
    Bool8(Value),
    I32(Value),
}

#[inline]
fn emit_sub_flag_res(pos: &mut FuncCursor<'_>, a: Value, b: FlagRhs, w32: bool) -> Value {
    match b {
        FlagRhs::Val(bv) => pos.ins().isub(a, bv),
        FlagRhs::Const(c) => {
            let neg = if w32 {
                (c as i32).wrapping_neg() as i64
            } else {
                c.wrapping_neg()
            };
            if neg == 0 {
                a
            } else {
                pos.ins().iadd_imm_s(a, neg)
            }
        }
    }
}

#[inline]
fn emit_add_flag_res(pos: &mut FuncCursor<'_>, a: Value, b: FlagRhs) -> Value {
    match b {
        FlagRhs::Val(bv) => pos.ins().iadd(a, bv),
        FlagRhs::Const(c) => {
            if c == 0 {
                a
            } else {
                pos.ins().iadd_imm_s(a, c)
            }
        }
    }
}

#[inline]
fn emit_flag_icmp(pos: &mut FuncCursor<'_>, cc: IntCC, a: Value, b: FlagRhs) -> Value {
    match b {
        FlagRhs::Val(bv) => pos.ins().icmp(cc, a, bv),
        FlagRhs::Const(c) => pos.ins().icmp_imm_s(cc, a, c),
    }
}

#[inline]
fn emit_flag_bxor(pos: &mut FuncCursor<'_>, a: Value, b: FlagRhs) -> Value {
    match b {
        FlagRhs::Val(bv) => pos.ins().bxor(a, bv),
        FlagRhs::Const(c) => pos.ins().bxor_imm_s(a, c),
    }
}

/// Emit a compact 64-bit bitmask membership test for `base_raw` against a
/// dense constant set `mask` covering `[min_u, max_u]` (`max_u - min_u < 64`).
/// Returns a strict `I8` boolean (`0`/`1`): `in_set` when `!invert_ne`, or
/// `!in_set` when `invert_ne`.
pub(crate) fn emit_const_bitset_test(
    pos: &mut FuncCursor<'_>,
    base_raw: Value,
    w32: bool,
    min_u: u64,
    max_u: u64,
    mask: u64,
    invert_ne: bool,
) -> Value {
    let base64 = if w32 && pos.func.dfg.value_type(base_raw) == types::I32 {
        pos.ins().uextend(types::I64, base_raw)
    } else if w32 {
        pos.ins().band_imm_s(base_raw, 0xffff_ffffi64)
    } else {
        base_raw
    };
    let (idx_v, bound) = if max_u < 64 {
        (base64, max_u)
    } else {
        let u = pos
            .ins()
            .iadd_imm_s(base64, (0u64.wrapping_sub(min_u)) as i64);
        (u, max_u - min_u)
    };
    let in_range = pos
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, idx_v, bound as i64);
    let mask_v = pos.ins().iconst(types::I64, mask as i64);
    let shifted = pos.ins().ushr(mask_v, idx_v);
    let zero64 = pos.ins().iconst(types::I64, 0);
    let gated = pos.ins().select(in_range, shifted, zero64);
    let bit = pos.ins().band_imm_s(gated, 1);
    let cc = if invert_ne {
        IntCC::Equal
    } else {
        IntCC::NotEqual
    };
    pos.ins().icmp_imm_s(cc, bit, 0)
}

/// Detect `Or32` (all-`Eq`) and `And32` (all-`Ne`) trees of `>= 3` equality/inequality
/// comparisons against the same base SSA value whose constant span is `< 64`
/// (e.g. folded `CMP + CCMP + CCMP + CCMP` whitespace checks `{' ', '\n', '\t', '\r'}`).
fn detect_const_bitset_chains(
    imms: &[u64],
    insts: &[WireInst],
    use_counts: &mut Vec<u16>,
    k_vals: &mut Vec<Option<u64>>,
    bitset_skip: &mut Vec<bool>,
    bitset_roots: &mut Vec<Option<BitsetMatch>>,
) {
    let n = insts.len();
    use_counts.clear();
    use_counts.resize(n, 0);
    k_vals.clear();
    k_vals.resize(n, None);
    bitset_skip.clear();
    bitset_skip.resize(n, false);
    bitset_roots.clear();
    bitset_roots.resize(n, None);

    for (i, wi) in insts.iter().enumerate() {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        match wi.op {
            IrOp::K32 => {
                let raw = (wi.a as u32) | ((wi.b as u32) << 16);
                k_vals[i] = Some((raw as i32 as i64) as u64);
            }
            IrOp::K64 => {
                k_vals[i] = Some(imms[wi.aux16 as usize]);
            }
            _ => {
                for opnd in [wi.a, wi.b, wi.c] {
                    if opnd != NO_VAL && (opnd as usize) < n {
                        use_counts[opnd as usize] = use_counts[opnd as usize].saturating_add(1);
                    }
                }
            }
        }
    }

    fn extract_cmp_leaf(
        insts: &[WireInst],
        k_vals: &[Option<u64>],
        idx: usize,
        want_eq: bool,
    ) -> Option<(u16, bool, u64)> {
        let wi = &insts[idx];
        let want_cc = if want_eq {
            IrCmp::Eq as u8
        } else {
            IrCmp::Ne as u8
        };
        match wi.op {
            IrOp::Eqz32 if want_eq && wi.a != NO_VAL => Some((wi.a, true, 0)),
            IrOp::Eqz64 if want_eq && wi.a != NO_VAL => Some((wi.a, false, 0)),
            IrOp::Cmp32 if wi.aux == want_cc => {
                if let Some(c) = k_vals.get(wi.b as usize).copied().flatten() {
                    Some((wi.a, true, (c as u32) as u64))
                } else if let Some(c) = k_vals.get(wi.a as usize).copied().flatten() {
                    Some((wi.b, true, (c as u32) as u64))
                } else {
                    None
                }
            }
            IrOp::Cmp64 if wi.aux == want_cc => {
                if let Some(c) = k_vals.get(wi.b as usize).copied().flatten() {
                    Some((wi.a, false, c))
                } else if let Some(c) = k_vals.get(wi.a as usize).copied().flatten() {
                    Some((wi.b, false, c))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn collect_chain(
        insts: &[WireInst],
        k_vals: &[Option<u64>],
        use_counts: &[u16],
        idx: usize,
        is_root: bool,
        is_and: bool,
        base_out: &mut Option<(u16, bool)>,
        consts: &mut Vec<u64>,
        interior: &mut Vec<usize>,
    ) -> bool {
        if !is_root && use_counts[idx] != 1 {
            return false;
        }
        let wi = &insts[idx];
        let expect_op = if is_and { IrOp::And32 } else { IrOp::Or32 };
        if wi.op == expect_op {
            if wi.a == NO_VAL || wi.b == NO_VAL {
                return false;
            }
            if !is_root {
                interior.push(idx);
            }
            return collect_chain(
                insts,
                k_vals,
                use_counts,
                wi.a as usize,
                false,
                is_and,
                base_out,
                consts,
                interior,
            ) && collect_chain(
                insts,
                k_vals,
                use_counts,
                wi.b as usize,
                false,
                is_and,
                base_out,
                consts,
                interior,
            );
        }
        if let Some((b_idx, w32, c)) = extract_cmp_leaf(insts, k_vals, idx, !is_and) {
            if let Some((eb, ew)) = *base_out {
                if eb != b_idx || ew != w32 {
                    return false;
                }
            } else {
                *base_out = Some((b_idx, w32));
            }
            interior.push(idx);
            consts.push(c);
            true
        } else {
            false
        }
    }

    let mut consts = Vec::with_capacity(8);
    let mut interior = Vec::with_capacity(16);
    // Walk top-down (reverse order) so a parent `Or32`/`And32` claims the full chain
    // before any child node is considered.
    for i in (0..n).rev() {
        if bitset_skip[i] {
            continue;
        }
        let wi = &insts[i];
        if wi.fl_dead() {
            continue;
        }
        let is_and = match wi.op {
            IrOp::Or32 => false,
            IrOp::And32 => true,
            _ => continue,
        };
        consts.clear();
        interior.clear();
        let mut base_out = None;
        if !collect_chain(
            insts,
            k_vals,
            use_counts,
            i,
            true,
            is_and,
            &mut base_out,
            &mut consts,
            &mut interior,
        ) {
            continue;
        }
        let Some((base_idx, w32)) = base_out else {
            continue;
        };
        consts.sort_unstable();
        consts.dedup();
        if consts.len() < 3 {
            continue;
        }
        let min_u = consts[0];
        let max_u = *consts.last().unwrap();
        if max_u.wrapping_sub(min_u) >= 64 {
            continue;
        }
        let base_shift = if max_u < 64 { 0 } else { min_u };
        let mut mask = 0u64;
        for &c in &consts {
            mask |= 1u64 << (c - base_shift);
        }
        for &j in &interior {
            bitset_skip[j] = true;
        }
        bitset_roots[i] = Some(BitsetMatch {
            base_idx,
            w32,
            min_u,
            max_u,
            mask,
            invert_ne: is_and,
        });
    }
}

/// Try to recognize a `>= 3`-element constant-set equality/inequality `CMP + CCMP*`
/// chain directly from `LazyFlag::Ccmp` (when `opt.zig` did not fold `flags_ccmp`,
/// e.g. due to a secondary `PackNzcv` use on a cold `SideExit`).
fn try_match_ccmp_const_bitset(
    insts: &[WireInst],
    flags_repr: &[Option<LazyFlag>],
    idx: usize,
    mask: u16,
) -> Option<(Value, bool, u64, u64, u64, bool)> {
    // Only EQ (0xf0f0) or NE (0x0f0f) membership chains.
    if mask != 0xf0f0 && mask != 0x0f0f {
        return None;
    }
    let want_eq = mask == 0xf0f0;
    let mut cur = idx;
    let mut base: Option<(Value, bool)> = None;
    let mut consts: [u64; 16] = [0; 16];
    let mut n_consts = 0usize;
    let mut mode_or: Option<bool> = None; // true => EQ chain (OR of ==), false => NE chain (AND of !=)

    loop {
        match flags_repr.get(cur).copied().flatten()? {
            LazyFlag::Ccmp {
                cond_ir,
                inner,
                def_nzcv4,
                ..
            } => {
                if n_consts >= consts.len() {
                    return None;
                }
                let def_holds = ((mask >> def_nzcv4) & 1) != 0;
                // Extract inner Sub(a, Const(c), w32)
                let (a, c_u64, w32) = match flags_repr.get(inner).copied().flatten()? {
                    LazyFlag::Sub {
                        a,
                        b: FlagRhs::Const(c),
                        w32,
                    } => {
                        let cu = if w32 { (c as u32) as u64 } else { c as u64 };
                        (a, cu, w32)
                    }
                    _ => return None,
                };
                if let Some((eb, ew)) = base {
                    if eb != a || ew != w32 {
                        return None;
                    }
                } else {
                    base = Some((a, w32));
                }
                // Check outer condition: must be `TestCond(prev_flags, prev_mask)`
                let cwi = insts.get(cond_ir as usize)?;
                if cwi.op != IrOp::TestCond || cwi.a == NO_VAL {
                    return None;
                }
                // For OR-of-EQ (`want_eq && def_holds`, e.g. `ccmp #c, #4, ne` tested with `EQ`):
                //   `(!outer) || (a == c)` => `outer` must be `NE` (`0x0f0f`) so `!outer` is `EQ`.
                // For AND-of-NE (`!want_eq && !def_holds`, e.g. `ccmp #c, #4, ne` tested with `NE`):
                //   `outer && (a != c)` => `outer` must be `NE` (`0x0f0f`).
                if want_eq && def_holds && cwi.aux16 == 0x0f0f {
                    if mode_or == Some(false) {
                        return None;
                    }
                    mode_or = Some(true);
                } else if !want_eq && !def_holds && cwi.aux16 == 0x0f0f {
                    if mode_or == Some(true) {
                        return None;
                    }
                    mode_or = Some(false);
                } else {
                    return None;
                }
                consts[n_consts] = c_u64;
                n_consts += 1;
                cur = cwi.a as usize;
            }
            LazyFlag::Sub {
                a,
                b: FlagRhs::Const(c),
                w32,
            } => {
                if n_consts >= consts.len() {
                    return None;
                }
                let cu = if w32 { (c as u32) as u64 } else { c as u64 };
                let (eb, ew) = base?;
                if eb != a || ew != w32 {
                    return None;
                }
                consts[n_consts] = cu;
                n_consts += 1;
                break;
            }
            _ => return None,
        }
    }

    let is_or = mode_or?;
    let slice = &mut consts[..n_consts];
    slice.sort_unstable();
    let mut uniq = 0usize;
    for k in 0..n_consts {
        if uniq == 0 || slice[k] != slice[uniq - 1] {
            slice[uniq] = slice[k];
            uniq += 1;
        }
    }
    if uniq < 3 {
        return None;
    }
    let min_u = slice[0];
    let max_u = slice[uniq - 1];
    if max_u.wrapping_sub(min_u) >= 64 {
        return None;
    }
    let base_shift = if max_u < 64 { 0 } else { min_u };
    let mut bitmask = 0u64;
    for &c in &slice[..uniq] {
        bitmask |= 1u64 << (c - base_shift);
    }
    let (base_v, w32) = base?;
    Some((base_v, w32, min_u, max_u, bitmask, !is_or))
}

/// Lower A64 condition mask (`aux16`) on a lazy flag directly to a raw `I8`
/// boolean (`TestCondVal::Bool8`) on all fast paths (zero `uextend` and zero
/// `emit_pack_nzcv`), including recursive `LazyFlag::Ccmp` lowering and dense
/// constant-set bitmask folding.
pub(crate) fn emit_test_cond(
    pos: &mut FuncCursor<'_>,
    flags_repr: &[Option<LazyFlag>],
    idx: usize,
    mask: u16,
) -> Result<TestCondVal, WireError> {
    emit_test_cond_with_ir(pos, &[], flags_repr, idx, mask)
}

pub(crate) fn emit_test_cond_with_ir(
    pos: &mut FuncCursor<'_>,
    insts: &[WireInst],
    flags_repr: &[Option<LazyFlag>],
    idx: usize,
    mask: u16,
) -> Result<TestCondVal, WireError> {
    if mask == 0xffff {
        return Ok(TestCondVal::Const(1));
    }
    if mask == 0x0000 {
        return Ok(TestCondVal::Const(0));
    }
    let lf = flags_repr[idx].ok_or(WireError::TypeMismatch {
        inst: idx,
        expected: "flags",
    })?;
    if let LazyFlag::Ccmp {
        cond,
        inner,
        def_nzcv4,
        ..
    } = lf
    {
        if !insts.is_empty()
            && let Some((base_v, w32, min_u, max_u, bitmask, invert_ne)) =
                try_match_ccmp_const_bitset(insts, flags_repr, idx, mask)
        {
            return Ok(TestCondVal::Bool8(emit_const_bitset_test(
                pos, base_v, w32, min_u, max_u, bitmask, invert_ne,
            )));
        }
        let def_holds = ((mask >> def_nzcv4) & 1) != 0;
        let cond_b8 = if pos.func.dfg.value_type(cond) == types::I8 {
            cond
        } else {
            pos.ins().icmp_imm_s(IntCC::NotEqual, cond, 0)
        };
        return match emit_test_cond_with_ir(pos, insts, flags_repr, inner, mask)? {
            TestCondVal::Const(ic) => {
                let inner_holds = ic != 0;
                if def_holds == inner_holds {
                    Ok(TestCondVal::Const(u64::from(def_holds)))
                } else if inner_holds {
                    Ok(TestCondVal::Bool8(cond_b8))
                } else {
                    Ok(TestCondVal::Bool8(pos.ins().bxor_imm_s(cond_b8, 1)))
                }
            }
            TestCondVal::Bool8(ib) => {
                let res = if def_holds {
                    let inv = pos.ins().bxor_imm_s(cond_b8, 1);
                    pos.ins().bor(inv, ib)
                } else {
                    pos.ins().band(cond_b8, ib)
                };
                Ok(TestCondVal::Bool8(res))
            }
            TestCondVal::I32(iv) => {
                let def_v = pos.ins().iconst(types::I32, i64::from(def_holds));
                Ok(TestCondVal::I32(pos.ins().select(cond_b8, iv, def_v)))
            }
        };
    }
    let fast_bool = match (lf, mask) {
        // ---- SUBS / CMP fast paths (NZCV bit order: N=3, Z=2, C=1, V=0) ----
        // EQ (0xf0f0) / NE (0x0f0f)
        (LazyFlag::Sub { a, b, .. }, 0xf0f0) => Some(emit_flag_icmp(pos, IntCC::Equal, a, b)),
        (LazyFlag::Sub { a, b, .. }, 0x0f0f) => Some(emit_flag_icmp(pos, IntCC::NotEqual, a, b)),
        // CS/HS (0xcccc) / CC/LO (0x3333)
        (LazyFlag::Sub { a, b, .. }, 0xcccc) => {
            Some(emit_flag_icmp(pos, IntCC::UnsignedGreaterThanOrEqual, a, b))
        }
        (LazyFlag::Sub { a, b, .. }, 0x3333) => {
            Some(emit_flag_icmp(pos, IntCC::UnsignedLessThan, a, b))
        }
        // MI (0xff00) / PL (0x00ff): N = sign_bit(a - b)
        (LazyFlag::Sub { a, b, w32 }, 0xff00) => {
            let r = emit_sub_flag_res(pos, a, b, w32);
            Some(pos.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0))
        }
        (LazyFlag::Sub { a, b, w32 }, 0x00ff) => {
            let r = emit_sub_flag_res(pos, a, b, w32);
            Some(pos.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, r, 0))
        }
        // VS (0xaaaa) / VC (0x5555): V = sign_bit((a ^ b) & (a ^ (a - b)))
        (LazyFlag::Sub { a, b, w32 }, 0xaaaa) => {
            let r = emit_sub_flag_res(pos, a, b, w32);
            let axb = emit_flag_bxor(pos, a, b);
            let axr = pos.ins().bxor(a, r);
            let ov = pos.ins().band(axb, axr);
            Some(pos.ins().icmp_imm_s(IntCC::SignedLessThan, ov, 0))
        }
        (LazyFlag::Sub { a, b, w32 }, 0x5555) => {
            let r = emit_sub_flag_res(pos, a, b, w32);
            let axb = emit_flag_bxor(pos, a, b);
            let axr = pos.ins().bxor(a, r);
            let ov = pos.ins().band(axb, axr);
            Some(pos.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, ov, 0))
        }
        // HI (0x0c0c) / LS (0xf3f3)
        (LazyFlag::Sub { a, b, .. }, 0x0c0c) => {
            Some(emit_flag_icmp(pos, IntCC::UnsignedGreaterThan, a, b))
        }
        (LazyFlag::Sub { a, b, .. }, 0xf3f3) => {
            Some(emit_flag_icmp(pos, IntCC::UnsignedLessThanOrEqual, a, b))
        }
        // GT (0x0a05) / LE (0xf5fa) / LT (0x55aa) / GE (0xaa55)
        (LazyFlag::Sub { a, b, .. }, 0x0a05) => {
            Some(emit_flag_icmp(pos, IntCC::SignedGreaterThan, a, b))
        }
        (LazyFlag::Sub { a, b, .. }, 0xf5fa) => {
            Some(emit_flag_icmp(pos, IntCC::SignedLessThanOrEqual, a, b))
        }
        (LazyFlag::Sub { a, b, .. }, 0x55aa) => {
            Some(emit_flag_icmp(pos, IntCC::SignedLessThan, a, b))
        }
        (LazyFlag::Sub { a, b, .. }, 0xaa55) => {
            Some(emit_flag_icmp(pos, IntCC::SignedGreaterThanOrEqual, a, b))
        }
        // ---- ADDS / CMN fast paths (zero `emit_pack_nzcv`!) ----
        (LazyFlag::Add { a, b, .. }, 0xf0f0) => {
            let r = emit_add_flag_res(pos, a, b);
            Some(pos.ins().icmp_imm_s(IntCC::Equal, r, 0))
        }
        (LazyFlag::Add { a, b, .. }, 0x0f0f) => {
            let r = emit_add_flag_res(pos, a, b);
            Some(pos.ins().icmp_imm_s(IntCC::NotEqual, r, 0))
        }
        (LazyFlag::Add { a, b, .. }, 0xff00) => {
            let r = emit_add_flag_res(pos, a, b);
            Some(pos.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0))
        }
        (LazyFlag::Add { a, b, .. }, 0x00ff) => {
            let r = emit_add_flag_res(pos, a, b);
            Some(pos.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, r, 0))
        }
        (LazyFlag::Add { a, b, .. }, 0xcccc) => {
            let r = emit_add_flag_res(pos, a, b);
            Some(pos.ins().icmp(IntCC::UnsignedLessThan, r, a))
        }
        (LazyFlag::Add { a, b, .. }, 0x3333) => {
            let r = emit_add_flag_res(pos, a, b);
            Some(pos.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, r, a))
        }
        (LazyFlag::Add { a, b, .. }, 0x0c0c) => {
            let r = emit_add_flag_res(pos, a, b);
            let c_b = pos.ins().icmp(IntCC::UnsignedLessThan, r, a);
            let nz_b = pos.ins().icmp_imm_s(IntCC::NotEqual, r, 0);
            Some(pos.ins().band(c_b, nz_b))
        }
        (LazyFlag::Add { a, b, .. }, 0xf3f3) => {
            let r = emit_add_flag_res(pos, a, b);
            let nc_b = pos.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, r, a);
            let z_b = pos.ins().icmp_imm_s(IntCC::Equal, r, 0);
            Some(pos.ins().bor(nc_b, z_b))
        }
        (LazyFlag::Add { a, b, .. }, 0xaaaa) => {
            let r = emit_add_flag_res(pos, a, b);
            let axr = pos.ins().bxor(a, r);
            let bxr = emit_flag_bxor(pos, r, b);
            let ov = pos.ins().band(axr, bxr);
            Some(pos.ins().icmp_imm_s(IntCC::SignedLessThan, ov, 0))
        }
        (LazyFlag::Add { a, b, .. }, 0x5555) => {
            let r = emit_add_flag_res(pos, a, b);
            let axr = pos.ins().bxor(a, r);
            let bxr = emit_flag_bxor(pos, r, b);
            let ov = pos.ins().band(axr, bxr);
            Some(pos.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, ov, 0))
        }
        (LazyFlag::Add { a, b, .. }, 0xaa55) => {
            // GE: N == V  <=>  sign_bit(r ^ ov) == 0
            let r = emit_add_flag_res(pos, a, b);
            let axr = pos.ins().bxor(a, r);
            let bxr = emit_flag_bxor(pos, r, b);
            let ov = pos.ins().band(axr, bxr);
            let nxv = pos.ins().bxor(r, ov);
            Some(pos.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, nxv, 0))
        }
        (LazyFlag::Add { a, b, .. }, 0x55aa) => {
            // LT: N != V  <=>  sign_bit(r ^ ov) == 1
            let r = emit_add_flag_res(pos, a, b);
            let axr = pos.ins().bxor(a, r);
            let bxr = emit_flag_bxor(pos, r, b);
            let ov = pos.ins().band(axr, bxr);
            let nxv = pos.ins().bxor(r, ov);
            Some(pos.ins().icmp_imm_s(IntCC::SignedLessThan, nxv, 0))
        }
        (LazyFlag::Add { a, b, .. }, 0x0a05) => {
            // GT: Z == 0 && N == V
            let r = emit_add_flag_res(pos, a, b);
            let axr = pos.ins().bxor(a, r);
            let bxr = emit_flag_bxor(pos, r, b);
            let ov = pos.ins().band(axr, bxr);
            let nxv = pos.ins().bxor(r, ov);
            let ge_b = pos.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, nxv, 0);
            let nz_b = pos.ins().icmp_imm_s(IntCC::NotEqual, r, 0);
            Some(pos.ins().band(ge_b, nz_b))
        }
        (LazyFlag::Add { a, b, .. }, 0xf5fa) => {
            // LE: Z == 1 || N != V
            let r = emit_add_flag_res(pos, a, b);
            let axr = pos.ins().bxor(a, r);
            let bxr = emit_flag_bxor(pos, r, b);
            let ov = pos.ins().band(axr, bxr);
            let nxv = pos.ins().bxor(r, ov);
            let lt_b = pos.ins().icmp_imm_s(IntCC::SignedLessThan, nxv, 0);
            let z_b = pos.ins().icmp_imm_s(IntCC::Equal, r, 0);
            Some(pos.ins().bor(lt_b, z_b))
        }
        // ---- Logic (ANDS/TST/BICS) fast paths ----
        (LazyFlag::Logic { res, .. }, 0xf0f0) => Some(pos.ins().icmp_imm_s(IntCC::Equal, res, 0)),
        (LazyFlag::Logic { res, .. }, 0x0f0f) => Some(pos.ins().icmp_imm_s(IntCC::NotEqual, res, 0)),
        (LazyFlag::Logic { res, .. }, 0xff00) => {
            Some(pos.ins().icmp_imm_s(IntCC::SignedLessThan, res, 0))
        }
        (LazyFlag::Logic { res, .. }, 0x00ff) => {
            Some(pos.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, res, 0))
        }
        // ---- FCMP fast paths (exact AArch64 NZCV: EQ=0110, LT=1000, GT=0010, UN=0011) ----
        (LazyFlag::Fcmp { a, b }, 0xf0f0) => Some(pos.ins().fcmp(FloatCC::Equal, a, b)),
        (LazyFlag::Fcmp { a, b }, 0x0f0f) => Some(pos.ins().fcmp(FloatCC::NotEqual, a, b)),
        (LazyFlag::Fcmp { a, b }, 0xcccc | 0x00ff) => {
            Some(pos.ins().fcmp(FloatCC::UnorderedOrGreaterThanOrEqual, a, b))
        }
        (LazyFlag::Fcmp { a, b }, 0x3333 | 0xff00) => Some(pos.ins().fcmp(FloatCC::LessThan, a, b)),
        (LazyFlag::Fcmp { a, b }, 0xaaaa) => Some(pos.ins().fcmp(FloatCC::Unordered, a, b)),
        (LazyFlag::Fcmp { a, b }, 0x5555) => Some(pos.ins().fcmp(FloatCC::Ordered, a, b)),
        (LazyFlag::Fcmp { a, b }, 0x0c0c) => {
            Some(pos.ins().fcmp(FloatCC::UnorderedOrGreaterThan, a, b))
        }
        (LazyFlag::Fcmp { a, b }, 0xf3f3) => Some(pos.ins().fcmp(FloatCC::LessThanOrEqual, a, b)),
        (LazyFlag::Fcmp { a, b }, 0xaa55) => {
            Some(pos.ins().fcmp(FloatCC::GreaterThanOrEqual, a, b))
        }
        (LazyFlag::Fcmp { a, b }, 0x55aa) => {
            Some(pos.ins().fcmp(FloatCC::UnorderedOrLessThan, a, b))
        }
        (LazyFlag::Fcmp { a, b }, 0x0a05) => Some(pos.ins().fcmp(FloatCC::GreaterThan, a, b)),
        (LazyFlag::Fcmp { a, b }, 0xf5fa) => {
            Some(pos.ins().fcmp(FloatCC::UnorderedOrLessThanOrEqual, a, b))
        }
        _ => None,
    };

    if let Some(b) = fast_bool {
        return Ok(TestCondVal::Bool8(b));
    }

    // Exact bit-accurate fallback for all remaining combinations (CCMP, Exact NZCV, etc.):
    // `(mask >> ((nzcv >> 28) & 15)) & 1`.
    let packed = emit_pack_nzcv(pos, flags_repr, idx)?;
    let nzcv32 = pos.ins().ireduce(types::I32, packed);
    let idx4 = pos.ins().ushr_imm_u(nzcv32, 28);
    let mask_v = pos.ins().iconst(types::I32, mask as i64);
    let shifted = pos.ins().ushr(mask_v, idx4);
    Ok(TestCondVal::I32(pos.ins().band_imm_s(shifted, 1)))
}

