// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Guest memory access & MMU lowering: hardware permission guards, cold SW D-TLB
//! fallback, page-cached translation, coalesced guards, and alignment checks.

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    BlockArg, Function, InstBuilder, InstructionData, MemFlagsData, Opcode, RelSourceLoc, TrapCode,
    Value, ValueDef, ValueLabel, ValueLabelAssignments, ValueLabelStart, types,
};

use crate::abi::{
    CTX_COLD_RET0_OFF, CTX_COLD_RET1_OFF, CTX_COLD_RET2_OFF, CTX_COLD_SW_PROBE_FN_OFF,
    CTX_COLD_SW_STRADDLE_FN_OFF, CTX_GUEST_VA_OFF, CTX_HW_PERM_OFF, CTX_HW_VA_LIMIT_OFF,
    CTX_MEM0_PTR_OFF, CTX_MEM0_SAFE_LIMIT_OFF, CTX_TLB_R_PTR_OFF, CTX_TLB_W_PTR_OFF, SLOT_FP,
    SLOT_NZCV_OFF, SLOT_SP, SLOT_V0_OFF, cold_sw_probe_signature, cold_sw_straddle_signature,
    get_or_import_signature, pack_cold_sw_probe_meta, pack_cold_sw_straddle_meta,
};
use crate::builder::{emit_pack_nzcv, materialize_val_ty};
use crate::exit::{SharedHandback, emit_single_branch_handback};
use crate::plan::{
    FlagRhs, GuardPlan, LazyFlag, PAGE_BASE_SENTINEL, PageCacheState, PromotedState,
    SmallBlockArgs, SwDirCache, SwLoopSlotKey, is_passthrough_x, is_sp_fp_base,
};
use crate::wire::{IrOp, NO_VAL, WireError, WireInst};

/// Hoisted memory-translation registers loaded once in the function entry block
/// (outside any `self_loop` or v2 region loop).
#[derive(Clone, Copy)]
pub(crate) enum MemAccessCtx {
    HwMmu {
        ctx_ptr: Value,
        gva_ptr: Value,
        perm_ptr: Value,
        va_limit: Value,
        is_mem32: bool,
        inline_cold_sw_probe: bool,
        /// When `true`, hot `MemLoad`/`MemStore`/`MemLoadV`/`MemStoreV` omit
        /// software `hw_perm` / `LoopPage` checks and emit trapping hardware
        /// accesses resolved via Cranelift `ValueLabelsRanges` + `MachTrap`.
        /// (`perm_ptr`/`va_limit` are NOT hoisted in `entry`; any fallback or
        /// atomic op loads them lazily from `ctx_ptr`.)
        guard_page: bool,
    },
    SwDtlb {
        ctx_ptr: Value,
        mem0_ptr: Value,
        mem0_safe_limit: Value,
        /// Exclusive upper bound for a full 4 KiB page start offset inside `mem0`:
        /// `mem0_safe_limit.saturating_sub(4079)` (0 when `mem0_safe_limit < 4080`).
        /// `page_host_off <u mem0_page_excl` guarantees `page_host_off + 4096 <= mem0_len`.
        mem0_page_excl: Value,
        tlb_r_ptr: Value,
        tlb_w_ptr: Value,
        is_mem32: bool,
    },
}

/// SSA or constant operand recorded at CLIF build time for a Hardware Guard Page
/// trapping load/store, resolved against `compiled.value_labels_ranges` after
/// Cranelift regalloc.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PendingVal {
    Ssa(Value),
    Const64(u64),
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PendingFlags {
    Clean,
    Exact(PendingVal),
    Logic { res: PendingVal, w32: bool },
    Sub { a: PendingVal, b: PendingVal, w32: bool },
    Add { a: PendingVal, b: PendingVal, w32: bool },
}

#[derive(Debug, Clone)]
pub(crate) struct PendingTrapSite {
    pub(crate) trap_code: u8,
    pub(crate) op_k: u8,
    pub(crate) cur_tag: i8,
    pub(crate) ctx_val: PendingVal,
    pub(crate) x_ptr_val: PendingVal,
    pub(crate) jl_val: PendingVal,
    pub(crate) flags: PendingFlags,
    pub(crate) x_regs: Vec<(u8, PendingVal)>,
    pub(crate) v_regs: Vec<(u8, PendingVal)>,
}

/// Reusable per-compiler recorder for Hardware Guard Page trap sites (max 250
/// distinct `TrapCode::user(1..=250)` per compiled function/region).
#[derive(Default)]
pub(crate) struct PendingTrapRecorder {
    pub(crate) active: bool,
    pub(crate) sites: Vec<PendingTrapSite>,
}

impl PendingTrapRecorder {
    #[inline]
    pub(crate) fn reset(&mut self, active: bool) {
        self.active = active;
        self.sites.clear();
    }

    #[inline]
    pub(crate) fn can_record(&self) -> bool {
        self.active && self.sites.len() < 250
    }

    /// After Cranelift's `remove_constant_phis` turns redundant block params
    /// into `ValueData::Alias` (and BEFORE `dfg.resolve_all_aliases()` discards
    /// `values_labels` entries keyed by aliases), remap every `PendingVal::Ssa`
    /// to its surviving canonical `Value` (or `Const64`) and re-attach
    /// `ValueLabel`s onto those surviving real values.
    pub(crate) fn remap_aliases_and_relabel(&mut self, func: &mut Function) {
        if self.sites.is_empty() {
            return;
        }
        let remap = |func: &mut Function, pv: &mut PendingVal| {
            if let PendingVal::Ssa(v) = *pv {
                let next = pending_val_of(func, v);
                *pv = next;
                attach_value_label(func, next);
            }
        };
        for s in &mut self.sites {
            remap(func, &mut s.ctx_val);
            remap(func, &mut s.x_ptr_val);
            remap(func, &mut s.jl_val);
            match &mut s.flags {
                PendingFlags::Clean => {}
                PendingFlags::Exact(v) | PendingFlags::Logic { res: v, .. } => {
                    remap(func, v);
                }
                PendingFlags::Sub { a, b, .. } | PendingFlags::Add { a, b, .. } => {
                    remap(func, a);
                    remap(func, b);
                }
            }
            for &mut (_, ref mut pv) in &mut s.x_regs {
                remap(func, pv);
            }
            for &mut (_, ref mut pv) in &mut s.v_regs {
                remap(func, pv);
            }
        }
    }
}

#[inline]
fn pending_val_of(func: &Function, raw: Value) -> PendingVal {
    let v = func.dfg.resolve_aliases(raw);
    if let ValueDef::Result(inst, 0) = func.dfg.value_def(v) {
        if let InstructionData::UnaryImm {
            opcode: Opcode::Iconst,
            imm,
        } = func.dfg.insts[inst]
        {
            return PendingVal::Const64(imm.bits() as u64);
        }
    }
    PendingVal::Ssa(v)
}

#[inline]
fn attach_value_label(func: &mut Function, pv: PendingVal) {
    if let PendingVal::Ssa(v) = pv {
        let resolved = func.dfg.resolve_aliases(v);
        let label = ValueLabel::from_u32(resolved.as_u32());
        let map = func.dfg.values_labels.get_or_insert_with(Default::default);
        map.entry(resolved).or_insert_with(|| {
            ValueLabelAssignments::Starts(vec![ValueLabelStart {
                from: RelSourceLoc::default(),
                label,
            }])
        });
    }
}

/// Scan `insts[inst_i + 1..]` up to the first `SideExit` or terminator to find:
/// - `dead_x` / `dead_v`: promoted X (`0..36`) and V (`0..32`) slots that are
///   overwritten before the next `SideExit`/`Term*` WITHOUT their pre-`inst_i`
///   value being read after `inst_i` (so `regalloc2` might drop their live range
///   before the trapping load/store). Any promoted slot read after `inst_i`
///   (e.g. `x0 = x0 + 1` in `ldrb w9, [x0], #1` or `x10 = x10 * 31 + w9`) stays
///   strictly live across `inst_i` and needs ZERO pre-load flush!
/// - `flags_used_after`: whether `live_flags` itself is consumed after `inst_i`.
/// - `(flag_v0_used, flag_v1_used)`: whether the SSA operands of `live_flags`
///   are directly referenced after `inst_i` (so `PendingFlags` can stay deferred
///   with ZERO `emit_pack_nzcv` even when `flags_used_after == false`!).
#[allow(clippy::too_many_arguments)]
fn scan_post_mem_liveness(
    func: &Function,
    insts: &[WireInst],
    vals: &[Option<Value>],
    affine_vals: &[Option<(u16, i64)>],
    promoted: &PromotedState<'_>,
    inst_i: usize,
    live_flags: u16,
    flag_watch: [Option<Value>; 2],
) -> (u64, u32, bool, bool, bool) {
    let mut seen_overwrite_x = 0u64;
    let mut seen_overwrite_v = 0u32;
    let mut live_after_x = 0u64;
    let mut live_after_v = 0u32;
    let mut flags_used_after = false;
    let mut flag_v0_used = false;
    let mut flag_v1_used = false;

    let watch0 = flag_watch[0].map(|v| func.dfg.resolve_aliases(v));
    let watch1 = flag_watch[1].map(|v| func.dfg.resolve_aliases(v));

    for wi in &insts[inst_i + 1..] {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        if live_flags != NO_VAL {
            match wi.op {
                IrOp::TestCond | IrOp::PackNzcv if wi.a == live_flags => {
                    flags_used_after = true;
                }
                IrOp::FlagsCcmp
                | IrOp::MemLoad
                | IrOp::MemLoadV
                | IrOp::AtomicLoad
                | IrOp::SideExit
                | IrOp::TermGoto
                | IrOp::TermCond
                | IrOp::TermIndirect
                | IrOp::TermSvc
                    if wi.b == live_flags =>
                {
                    flags_used_after = true;
                }
                IrOp::MemStore | IrOp::MemStoreV | IrOp::AtomicStore | IrOp::AtomicRmw
                    if wi.c == live_flags =>
                {
                    flags_used_after = true;
                }
                _ => {}
            }
        }
        // Check direct reads of pre-`inst_i` SSA operands and `GetX`/`GetV`
        // BEFORE handling `SetX`/`SetV` or breaking on `SideExit`/`Term*`.
        for raw_idx in [wi.a, wi.b, wi.c] {
            if raw_idx == NO_VAL {
                continue;
            }
            let mut idx = raw_idx as usize;
            if idx >= inst_i {
                continue;
            }
            if vals[idx].is_none() {
                if let Some((base, _)) = affine_vals[idx] {
                    idx = base as usize;
                    if idx >= inst_i {
                        continue;
                    }
                }
            }
            let Some(raw_v) = vals[idx] else {
                continue;
            };
            let v = func.dfg.resolve_aliases(raw_v);
            if watch0 == Some(v) {
                flag_v0_used = true;
            }
            if watch1 == Some(v) {
                flag_v1_used = true;
            }
            for &s in &promoted.plan.x_slots {
                let bit = 1u64 << s;
                if (seen_overwrite_x & bit) != 0 || (live_after_x & bit) != 0 {
                    continue;
                }
                if let Some(cv) = promoted.cur_x[s as usize] {
                    if func.dfg.resolve_aliases(cv) == v {
                        live_after_x |= bit;
                    }
                }
            }
            for &s in &promoted.plan.v_slots {
                let bit = 1u32 << s;
                if (seen_overwrite_v & bit) != 0 || (live_after_v & bit) != 0 {
                    continue;
                }
                if let Some(cv) = promoted.cur_v[s as usize] {
                    if func.dfg.resolve_aliases(cv) == v {
                        live_after_v |= bit;
                    }
                }
            }
        }
        match wi.op {
            IrOp::GetX if (wi.aux as usize) < 36 => {
                let bit = 1u64 << wi.aux;
                if (seen_overwrite_x & bit) == 0 {
                    live_after_x |= bit;
                }
            }
            IrOp::GetV | IrOp::GetF32 | IrOp::GetF64 if (wi.aux as usize) < 32 => {
                let bit = 1u32 << wi.aux;
                if (seen_overwrite_v & bit) == 0 {
                    live_after_v |= bit;
                }
            }
            IrOp::SideExit
            | IrOp::TermGoto
            | IrOp::TermCond
            | IrOp::TermIndirect
            | IrOp::TermSvc => break,
            IrOp::SetX if !wi.fl_sub() && (wi.aux as usize) < 36 => {
                seen_overwrite_x |= 1u64 << wi.aux;
            }
            IrOp::SetV | IrOp::SetF32 | IrOp::SetF64 if (wi.aux as usize) < 32 => {
                seen_overwrite_v |= 1u32 << wi.aux;
            }
            _ => {}
        }
    }
    let dead_x = seen_overwrite_x & !live_after_x;
    let dead_v = seen_overwrite_v & !live_after_v;
    (dead_x, dead_v, flags_used_after, flag_v0_used, flag_v1_used)
}

/// Hardware Guard Page + Trap Table memory guard for `HwMmu` (`va_limit == 4 GiB`
/// with a >= 64 KiB `PROT_NONE` guard region above `4 GiB` in `memory 1`).
///
/// Emits ZERO `hw_perm` loads and ZERO `LoopPage` checks:
/// - Verifies `va < 4 GiB` once per distinct base SSA value per member (skipping
///   the check completely for subsequent `[base + off]` accesses with
///   `0 <= off && off + size <= 65536`!).
/// - For `MEM_PAIR_LO` (`LDP`/`STP`), also verifies `(va & 0xfff) <= 4096 - 2*size`
///   so both halves stay in the same 4 KiB page and `STP` can never partially fault.
/// - Flushes only promoted slots that are truly dead at `inst_i` (overwritten later
///   without being read after `inst_i`, typically 0..1 scratch reg) to `x_ptr`,
///   keeping all live promoted slots and `PendingFlags` zero-overhead in registers.
/// - Records a `PendingTrapSite` (`TrapCode::user(1..=250)`) and attaches Cranelift
///   `ValueLabel`s so `resolve_trap_sites` maps the exact faulting PC to physical
///   registers / CFA spill slots.
///
/// Returns `Ok(Some((eff_addr, eff_off, trap_code)))` on success, or `Ok(None)` if
/// this op must fall back to software `hw_perm` (e.g. >250 trap sites in one block).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hw_mmu_guard_page_guard(
    pos: &mut FuncCursor<'_>,
    inst_i: usize,
    wi_a: u16,
    size: u64,
    is_pair_lo: bool,
    in_loop: bool,
    insts: &[WireInst],
    vals: &mut [Option<Value>],
    const_vals: &[Option<u64>],
    bool_vals: &[Option<Value>],
    affine_vals: &[Option<(u16, i64)>],
    affine: &[(u16, i64)],
    verified_u32_bases: &mut Vec<(u16, Value)>,
    pending_traps: &mut PendingTrapRecorder,
    ctx_ptr: Value,
    gva_ptr: Value,
    x_ptr: Value,
    cur_jl: Value,
    op_k_byte: u8,
    cur_tag: i8,
    hb_op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    deferred_sets_empty: bool,
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Option<(Value, i32, TrapCode)>, WireError> {
    if !pending_traps.can_record() || !deferred_sets_empty {
        return Ok(None);
    }

    let flag_watch = if live_flags != NO_VAL {
        match flags_repr.get(live_flags as usize).and_then(|o| *o) {
            Some(LazyFlag::Exact { nzcv64 }) => [Some(nzcv64), None],
            Some(LazyFlag::Logic { res, .. }) => [Some(res), None],
            Some(LazyFlag::Sub { a, b, .. } | LazyFlag::Add { a, b, .. }) => [
                Some(a),
                match b {
                    FlagRhs::Val(v) => Some(v),
                    FlagRhs::Const(_) => None,
                },
            ],
            _ => [None, None],
        }
    } else {
        [None, None]
    };

    let (dead_x, dead_v, flags_used_after, flag_v0_used, flag_v1_used) = scan_post_mem_liveness(
        pos.func,
        insts,
        vals,
        affine_vals,
        promoted,
        inst_i,
        live_flags,
        flag_watch,
    );

    // Determine effective address and emit only the minimal `< 4 GiB` (and
    // `is_pair_lo` single-page) guard, reusing any already-verified base.
    let (base_inst, off) = affine.get(wi_a as usize).copied().unwrap_or((wi_a, 0));
    let small_pos_off = !is_pair_lo && off >= 0 && (off as u64).saturating_add(size) <= 65_536;

    let (eff_addr, eff_off) = if small_pos_off
        && let Some(&(_, host_base)) = verified_u32_bases.iter().find(|&&(b, _)| b == base_inst)
    {
        (host_base, off as i32)
    } else if small_pos_off && base_inst != wi_a {
        let base_val = materialize_val_ty(
            pos,
            insts,
            vals,
            const_vals,
            bool_vals,
            affine_vals,
            inst_i,
            base_inst,
            types::I64,
        )?;
        let hi = pos.ins().band_imm_s(base_val, !0xffff_ffffu64 as i64);
        emit_single_branch_handback(
            pos,
            hi,
            x_ptr,
            cur_jl,
            hb_op_k,
            live_flags,
            flags_repr,
            promoted,
            shared_hb,
            trusted_mem,
        )?;
        let host_base = pos.ins().iadd(gva_ptr, base_val);
        verified_u32_bases.push((base_inst, host_base));
        (host_base, off as i32)
    } else {
        let va = materialize_val_ty(
            pos,
            insts,
            vals,
            const_vals,
            bool_vals,
            affine_vals,
            inst_i,
            wi_a,
            types::I64,
        )?;
        let hi = pos.ins().band_imm_s(va, !0xffff_ffffu64 as i64);
        let bad = if is_pair_lo {
            let page_off = pos.ins().band_imm_s(va, 0xfff);
            let straddle = pos.ins().icmp_imm_s(
                IntCC::UnsignedGreaterThan,
                page_off,
                (4096 - 2 * size) as i64,
            );
            let straddle64 = pos.ins().uextend(types::I64, straddle);
            pos.ins().bor(hi, straddle64)
        } else {
            hi
        };
        emit_single_branch_handback(
            pos,
            bad,
            x_ptr,
            cur_jl,
            hb_op_k,
            live_flags,
            flags_repr,
            promoted,
            shared_hb,
            trusted_mem,
        )?;
        let host_addr = pos.ins().iadd(gva_ptr, va);
        if off == 0 && !is_pair_lo {
            verified_u32_bases.push((base_inst, host_addr));
        }
        (host_addr, 0i32)
    };

    // Helper: is SSA operand `pv` guaranteed live across the trapping load/store?
    let is_flag_op_live = |func: &Function, pv: PendingVal, directly_used: bool| -> bool {
        if flags_used_after || directly_used {
            return true;
        }
        match pv {
            PendingVal::Const64(_) => true,
            PendingVal::Ssa(v) => {
                let rv = func.dfg.resolve_aliases(v);
                for &s in &promoted.plan.x_slots {
                    let Some(cv) = promoted.cur_x[s as usize] else {
                        continue;
                    };
                    if func.dfg.resolve_aliases(cv) != rv {
                        continue;
                    }
                    let is_rw = is_passthrough_x(s) || promoted.plan.written_x[s as usize];
                    if is_rw {
                        if (dead_x & (1u64 << s)) == 0 {
                            return true;
                        }
                    } else if in_loop {
                        // Read-only promoted slot used before `inst_i` inside a loop
                        // is guaranteed live across `inst_i` via the loop back-edge.
                        return true;
                    }
                }
                false
            }
        }
    };

    // Reconstruct or flush live architectural NZCV before the trapping op.
    let pending_flags = if live_flags == NO_VAL {
        PendingFlags::Clean
    } else {
        let deferred = match flags_repr.get(live_flags as usize).and_then(|o| *o) {
            Some(LazyFlag::Exact { nzcv64 }) => {
                let pv = pending_val_of(pos.func, nzcv64);
                if is_flag_op_live(pos.func, pv, flag_v0_used) {
                    Some(PendingFlags::Exact(pv))
                } else {
                    None
                }
            }
            Some(LazyFlag::Logic { res, w32 }) => {
                let pv = pending_val_of(pos.func, res);
                if is_flag_op_live(pos.func, pv, flag_v0_used) {
                    Some(PendingFlags::Logic { res: pv, w32 })
                } else {
                    None
                }
            }
            Some(LazyFlag::Sub { a, b, w32 }) => {
                let pa = pending_val_of(pos.func, a);
                let pb = match b {
                    FlagRhs::Val(v) => pending_val_of(pos.func, v),
                    FlagRhs::Const(c) => PendingVal::Const64(c as u64),
                };
                if is_flag_op_live(pos.func, pa, flag_v0_used)
                    && is_flag_op_live(pos.func, pb, flag_v1_used)
                {
                    Some(PendingFlags::Sub { a: pa, b: pb, w32 })
                } else {
                    None
                }
            }
            Some(LazyFlag::Add { a, b, w32 }) => {
                let pa = pending_val_of(pos.func, a);
                let pb = match b {
                    FlagRhs::Val(v) => pending_val_of(pos.func, v),
                    FlagRhs::Const(c) => PendingVal::Const64(c as u64),
                };
                if is_flag_op_live(pos.func, pa, flag_v0_used)
                    && is_flag_op_live(pos.func, pb, flag_v1_used)
                {
                    Some(PendingFlags::Add { a: pa, b: pb, w32 })
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(pf) = deferred {
            pf
        } else {
            let packed = emit_pack_nzcv(pos, flags_repr, live_flags as usize)?;
            let low = pos.ins().ireduce(types::I32, packed);
            pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
            PendingFlags::Clean
        }
    };

    // Flush only truly dead promoted X/V slots (`dead_x`/`dead_v`) to `x_ptr`
    // so they never lose their register before the trapping instruction; record
    // all remaining live dirty/passthrough promoted slots in `PendingTrapSite`.
    let mut x_regs = Vec::with_capacity(promoted.plan.x_slots.len());
    for &s in &promoted.plan.x_slots {
        if !(is_passthrough_x(s) || promoted.plan.written_x[s as usize]) {
            continue;
        }
        let val = promoted.cur_x[s as usize].expect("promoted x slot");
        if (dead_x & (1u64 << s)) != 0 {
            pos.ins().store(trusted_mem, val, x_ptr, (s as i32) * 8);
        } else {
            x_regs.push((s, pending_val_of(pos.func, val)));
        }
    }
    let mut v_regs = Vec::with_capacity(promoted.plan.v_slots.len());
    for &s in &promoted.plan.v_slots {
        if !promoted.plan.written_v[s as usize] {
            continue;
        }
        let val = promoted.cur_v[s as usize].expect("promoted v slot");
        if (dead_v & (1u32 << s)) != 0 {
            pos.ins()
                .store(trusted_mem, val, x_ptr, SLOT_V0_OFF + (s as i32) * 16);
        } else {
            v_regs.push((s, pending_val_of(pos.func, val)));
        }
    }

    let ctx_val = pending_val_of(pos.func, ctx_ptr);
    let x_ptr_val = pending_val_of(pos.func, x_ptr);
    let jl_val = pending_val_of(pos.func, cur_jl);

    attach_value_label(pos.func, ctx_val);
    attach_value_label(pos.func, x_ptr_val);
    attach_value_label(pos.func, jl_val);
    match pending_flags {
        PendingFlags::Clean => {}
        PendingFlags::Exact(v) | PendingFlags::Logic { res: v, .. } => {
            attach_value_label(pos.func, v);
        }
        PendingFlags::Sub { a, b, .. } | PendingFlags::Add { a, b, .. } => {
            attach_value_label(pos.func, a);
            attach_value_label(pos.func, b);
        }
    }
    for &(_, pv) in &x_regs {
        attach_value_label(pos.func, pv);
    }
    for &(_, pv) in &v_regs {
        attach_value_label(pos.func, pv);
    }

    let trap_code_u8 = (pending_traps.sites.len() + 1) as u8;
    let trap_code = TrapCode::user(trap_code_u8).expect("trap_code in 1..=250");
    pending_traps.sites.push(PendingTrapSite {
        trap_code: trap_code_u8,
        op_k: op_k_byte,
        cur_tag,
        ctx_val,
        x_ptr_val,
        jl_val,
        flags: pending_flags,
        x_regs,
        v_regs,
    });

    Ok(Some((eff_addr, eff_off, trap_code)))
}


#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_cached_page_guard(
    pos: &mut FuncCursor<'_>,
    va: Value,
    check_size: u64,
    refill_req_mask: i64,
    cached_vpn: Value,
    full_hw_perm: bool,
    va_limit_is_4gib: bool,
    ctx_ptr: Value,
    gva_ptr: Value,
    perm_ptr: Value,
    va_limit: Value,
    is_mem32: bool,
    inline_cold_sw_probe: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(Value, Value), WireError> {
    let cont_blk = pos.func.dfg.make_block();
    let updated_vpn = pos.func.dfg.append_block_param(cont_blk, types::I64);
    let eff_base = pos.func.dfg.append_block_param(cont_blk, types::I64);
    let refill_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cont_blk);
    pos.func.layout.append_block(refill_blk);
    pos.func.layout.set_cold(refill_blk);

    // Fast path (ZERO `hw_perm` loads!):
    // - `cached_vpn` holds a valid 4 KiB-aligned page base (`bits[11..0] == 0`)
    //   verified strictly via `hw_perm` (NEVER populated on a cold SW D-TLB hit!),
    //   or `PAGE_BASE_SENTINEL` (`0x800`, bit 11 = 1).
    // - For power-of-2 sizes `1, 2, 4, 8, 16`: `mask = !0xfff | (check_size - 1)`
    //   is a single-cycle ARM64 logical immediate that clears bit 11 and preserves
    //   both the 52-bit VPN and alignment bits:
    //     `and tmp, va, #mask; cmp tmp, cached_page; b.ne refill_blk` (3 insns!)
    //   Natural alignment to a power-of-2 <= 16 guarantees zero 4 KiB page straddle;
    //   any unaligned access safely takes `refill_blk` (`emit_hw_perm_guard`).
    // - For non-power-of-2 coalesced spans (`<= 1024`): verifies both `va & !0xfff`
    //   and `(va + check_size - 1) & !0xfff` equal `cached_page`.
    let miss = if check_size.is_power_of_two() && check_size <= 16 {
        let mask = (!0xfffu64 | (check_size - 1)) as i64;
        let masked = pos.ins().band_imm_s(va, mask);
        pos.ins().icmp(IntCC::NotEqual, masked, cached_vpn)
    } else {
        let p0 = pos.ins().band_imm_s(va, !0xfffi64);
        let va_end = pos.ins().iadd_imm_s(va, (check_size - 1) as i64);
        let p1 = pos.ins().band_imm_s(va_end, !0xfffi64);
        let d0 = pos.ins().bxor(p0, cached_vpn);
        let d1 = pos.ins().bxor(p1, cached_vpn);
        pos.ins().bor(d0, d1)
    };
    pos.ins().brif(
        miss,
        refill_blk,
        &[],
        cont_blk,
        &[cached_vpn.into(), gva_ptr.into()],
    );

    // Cold refill path (runs once per 4 KiB page): full `hw_perm` check + cold SW D-TLB fallback + handback.
    pos.goto_bottom(refill_blk);
    let (refill_eff_base_opt, is_hw_hit_opt) = emit_hw_perm_guard(
        pos,
        va,
        check_size,
        refill_req_mask,
        full_hw_perm,
        va_limit_is_4gib,
        perm_ptr,
        va_limit,
        Some(ColdSwFallback {
            ctx_ptr,
            gva_ptr,
            is_mem32,
            want_hw_hit_flag: true,
            full_page: false,
            inline_probe: inline_cold_sw_probe,
            loop_page_va: None,
        }),
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )?;
    let refill_eff_base = refill_eff_base_opt.expect("ColdSwFallback returns eff_base");
    let is_hw_hit = is_hw_hit_opt.expect("want_hw_hit_flag returns is_hw_hit");
    // Cache `end_va & !0xfff` ONLY when `hw_perm` itself hit (`is_hw_hit != 0`)
    // and the full 4 KiB page lies within `va_limit`. A cold SW D-TLB fallback hit
    // MUST NOT poison `cached_vpn` with a page that is unmapped in `gva_ptr`!
    let end_va = if check_size > 1 {
        pos.ins().iadd_imm_s(va, (check_size - 1) as i64)
    } else {
        va
    };
    let page_base = pos.ins().band_imm_s(end_va, !0xfffi64);
    let page_end = pos.ins().iadd_imm_s(page_base, 4096);
    let full_page_ok = pos
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, page_end, va_limit);
    let can_cache = pos.ins().band(full_page_ok, is_hw_hit);
    let sentinel = pos.ins().iconst(types::I64, PAGE_BASE_SENTINEL);
    let new_vpn = pos.ins().select(can_cache, page_base, sentinel);
    pos.ins()
        .jump(cont_blk, &[new_vpn.into(), refill_eff_base.into()]);

    pos.goto_bottom(cont_blk);
    Ok((updated_vpn, eff_base))
}

/// Loop-carried 1-entry `(page_va, base_diff)` guard for `HwMmu` `v2` looping
/// members (`LoopPage`), covering BOTH `hw_perm`-mapped pages (`base_diff = gva_ptr`)
/// AND 4 KiB-only SW D-TLB fallback pages (`base_diff = (mem0_ptr + page_host_off) - page_va`).
///
/// - **Hot fast path (3 ALU insns for pow2 <= 16, 4 ALU insns for coalesced spans;
///   ZERO `hw_perm` loads and ZERO `cold_sw_probe_fn` calls)**:
///   verifies `[va, va + check_size)` lies strictly within `cached_page` and jumps
///   directly to `cont_blk(cached_page, cached_diff, cached_diff)`.
/// - **Cold refill path (`miss_blk`, runs once per 4 KiB page transition or straddle)**:
///   loads `gva_ptr`/`perm_ptr`/(when needed)`va_limit` lazily from `ctx_ptr`,
///   verifies `hw_perm` (executing mapped adjacent-page straddles natively without
///   poisoning `(cached_page, cached_diff)`), and on `hw_perm` miss falls back to
///   `emit_cold_sw_dtlb_fallback` with `full_page: true` (verifying `tlb_r`/`tlb_w`
///   tag + SMC `code_flag` bit 63 + full 4 KiB `mem0` bounds and caching
///   `(page_va, cold_base)` directly into `cont_blk`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hw_mmu_loop_page_guard(
    pos: &mut FuncCursor<'_>,
    va: Value,
    check_size: u64,
    req_mask: i64,
    cached_page: Value,
    cached_diff: Value,
    full_hw_perm: bool,
    va_limit_is_4gib: bool,
    ctx_ptr: Value,
    is_mem32: bool,
    inline_cold_sw_probe: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(Value, Value, Value), WireError> {
    debug_assert!(req_mask == 1 || req_mask == 2);
    let cont_blk = pos.func.dfg.make_block();
    let next_page = pos.func.dfg.append_block_param(cont_blk, types::I64);
    let next_diff = pos.func.dfg.append_block_param(cont_blk, types::I64);
    let eff_base = pos.func.dfg.append_block_param(cont_blk, types::I64);
    let miss_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cont_blk);
    pos.func.layout.append_block(miss_blk);
    pos.func.layout.set_cold(miss_blk);

    let miss = if check_size.is_power_of_two() && check_size <= 16 {
        let mask = (!0xfffu64 | (check_size - 1)) as i64;
        let masked = pos.ins().band_imm_s(va, mask);
        pos.ins().icmp(IntCC::NotEqual, masked, cached_page)
    } else {
        let delta = pos.ins().isub(va, cached_page);
        let sentinel_hi = pos.ins().ishl_imm_u(cached_page, 52);
        let chk = pos.ins().bor(delta, sentinel_hi);
        pos.ins().icmp_imm_s(
            IntCC::UnsignedGreaterThan,
            chk,
            (4096 - check_size) as i64,
        )
    };
    pos.ins().brif(
        miss,
        miss_blk,
        &[],
        cont_blk,
        &[cached_page.into(), cached_diff.into(), cached_diff.into()],
    );

    pos.goto_bottom(miss_blk);
    let cold_gva_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_GUEST_VA_OFF);
    let cold_perm_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_PERM_OFF);
    let page_va = pos.ins().band_imm_s(va, !0xfffi64);
    let cold_sw_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(cold_sw_blk);
    pos.func.layout.set_cold(cold_sw_blk);

    if full_hw_perm {
        let va32 = pos.ins().ireduce(types::I32, va);
        let vpn32 = pos.ins().ushr_imm_u(va32, 12);
        let vpn = pos.ins().uextend(types::I64, vpn32);
        let perm_addr = pos.ins().iadd(cold_perm_ptr, vpn);
        if check_size > 1 {
            let both = req_mask | (req_mask << 8);
            let p16 = pos.ins().uload16(types::I32, trusted_mem, perm_addr, 0);
            let xored = pos.ins().bxor_imm_s(p16, both);
            let p0_fail = pos.ins().band_imm_s(xored, req_mask);
            let p1_fail = pos.ins().band_imm_s(xored, req_mask << 8);
            let page_off = pos.ins().band_imm_s(va, 0xfff);
            let crosses = pos.ins().icmp_imm_s(
                IntCC::UnsignedGreaterThan,
                page_off,
                (4096 - check_size) as i64,
            );
            let zero32 = pos.ins().iconst(types::I32, 0);
            let extra_fail = pos.ins().select(crosses, p1_fail, zero32);
            let perm_fail = pos.ins().bor(p0_fail, extra_fail);
            let (hw_fail, can_cache) = if va_limit_is_4gib {
                let pf64 = pos.ins().uextend(types::I64, perm_fail);
                let va_hi = pos.ins().ushr_imm_u(va, 32);
                let fail = pos.ins().bor(pf64, va_hi);
                let not_crosses = pos.ins().icmp_imm_s(IntCC::Equal, crosses, 0);
                (fail, not_crosses)
            } else {
                let cold_va_limit =
                    pos.ins()
                        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF);
                let oob_lo = pos
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, va, cold_va_limit);
                let end_va = pos.ins().iadd_imm_s(va, (check_size - 1) as i64);
                let oob_hi = pos.ins().icmp(
                    IntCC::UnsignedGreaterThanOrEqual,
                    end_va,
                    cold_va_limit,
                );
                let oob = pos.ins().bor(oob_lo, oob_hi);
                let oob32 = pos.ins().uextend(types::I32, oob);
                let fail = pos.ins().bor(perm_fail, oob32);
                let not_crosses = pos.ins().icmp_imm_s(IntCC::Equal, crosses, 0);
                let rem = pos.ins().isub(cold_va_limit, page_va);
                let full_ok =
                    pos.ins()
                        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rem, 4096);
                let cc = pos.ins().band(not_crosses, full_ok);
                (fail, cc)
            };
            let new_page = pos.ins().select(can_cache, page_va, cached_page);
            let new_diff = pos.ins().select(can_cache, cold_gva_ptr, cached_diff);
            pos.ins().brif(
                hw_fail,
                cold_sw_blk,
                &[],
                cont_blk,
                &[new_page.into(), new_diff.into(), cold_gva_ptr.into()],
            );
        } else {
            let p8 = pos.ins().uload8(types::I32, trusted_mem, perm_addr, 0);
            let xored = pos.ins().bxor_imm_s(p8, req_mask);
            let perm_fail = pos.ins().band_imm_s(xored, req_mask);
            let (hw_fail, new_page, new_diff) = if va_limit_is_4gib {
                let pf64 = pos.ins().uextend(types::I64, perm_fail);
                let va_hi = pos.ins().ushr_imm_u(va, 32);
                (pos.ins().bor(pf64, va_hi), page_va, cold_gva_ptr)
            } else {
                let cold_va_limit =
                    pos.ins()
                        .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF);
                let oob = pos
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, va, cold_va_limit);
                let oob32 = pos.ins().uextend(types::I32, oob);
                let fail = pos.ins().bor(perm_fail, oob32);
                let rem = pos.ins().isub(cold_va_limit, page_va);
                let full_ok =
                    pos.ins()
                        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rem, 4096);
                let np = pos.ins().select(full_ok, page_va, cached_page);
                let nd = pos.ins().select(full_ok, cold_gva_ptr, cached_diff);
                (fail, np, nd)
            };
            pos.ins().brif(
                hw_fail,
                cold_sw_blk,
                &[],
                cont_blk,
                &[new_page.into(), new_diff.into(), cold_gva_ptr.into()],
            );
        }
    } else {
        let cold_va_limit = pos
            .ins()
            .load(types::I64, trusted_mem, ctx_ptr, CTX_HW_VA_LIMIT_OFF);
        let in_limit = pos.ins().icmp(IntCC::UnsignedLessThan, va, cold_va_limit);
        let ok1 = if check_size > 1 {
            let page_off = pos.ins().band_imm_s(va, 0xfff);
            let no_straddle = pos.ins().icmp_imm_s(
                IntCC::UnsignedLessThanOrEqual,
                page_off,
                (4096 - check_size) as i64,
            );
            let end_va = pos.ins().iadd_imm_s(va, (check_size - 1) as i64);
            let end_in_limit = pos
                .ins()
                .icmp(IntCC::UnsignedLessThan, end_va, cold_va_limit);
            let c0 = pos.ins().band(in_limit, no_straddle);
            pos.ins().band(c0, end_in_limit)
        } else {
            in_limit
        };
        let perm_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(perm_blk);
        pos.func.layout.set_cold(perm_blk);
        pos.ins().brif(ok1, perm_blk, &[], cold_sw_blk, &[]);

        pos.goto_bottom(perm_blk);
        let vpn = pos.ins().ushr_imm_u(va, 12);
        let perm_addr = pos.ins().iadd(cold_perm_ptr, vpn);
        let perm_byte = pos.ins().uload8(types::I32, trusted_mem, perm_addr, 0);
        let perm_ok = pos.ins().band_imm_s(perm_byte, req_mask);
        let rem = pos.ins().isub(cold_va_limit, page_va);
        let full_ok = pos
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, rem, 4096);
        let new_page = pos.ins().select(full_ok, page_va, cached_page);
        let new_diff = pos.ins().select(full_ok, cold_gva_ptr, cached_diff);
        pos.ins().brif(
            perm_ok,
            cont_blk,
            &[new_page.into(), new_diff.into(), cold_gva_ptr.into()],
            cold_sw_blk,
            &[],
        );
    }

    pos.goto_bottom(cold_sw_blk);
    emit_cold_sw_dtlb_fallback(
        pos,
        va,
        check_size,
        req_mask,
        false,
        ColdSwFallback {
            ctx_ptr,
            gva_ptr: cold_gva_ptr,
            is_mem32,
            want_hw_hit_flag: false,
            full_page: true,
            inline_probe: inline_cold_sw_probe,
            loop_page_va: Some(page_va),
        },
        cont_blk,
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )?;

    pos.goto_bottom(cont_blk);
    Ok((next_page, next_diff, eff_base))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_planned_mem_guard(
    pos: &mut FuncCursor<'_>,
    inst_i: usize,
    wi_a: u16,
    default_check_sz: u64,
    default_req_mask: i64,
    insts: &[WireInst],
    vals: &mut [Option<Value>],
    const_vals: &[Option<u64>],
    bool_vals: &[Option<Value>],
    affine_vals: &[Option<(u16, i64)>],
    affine: &[(u16, i64)],
    plan: GuardPlan,
    coalesced_bases: &mut [Option<(Value, Option<Value>)>],
    page_cache: &mut PageCacheState,
    full_hw_perm: bool,
    va_limit_is_4gib: bool,
    ctx_ptr: Value,
    gva_ptr: Value,
    perm_ptr: Value,
    va_limit: Value,
    is_mem32: bool,
    inline_cold_sw_probe: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(Value, i32), WireError> {
    if page_cache.iv_skip_all_guards {
        let eff_base = if let Some(site_idx) = page_cache.iv_sw_site(inst_i) {
            page_cache.iv_sw_diffs[site_idx]
        } else {
            gva_ptr
        };
        match plan {
            GuardPlan::Skip { leader } => {
                if let Some((_, Some(host_base))) = coalesced_bases[leader] {
                    let cur_off = affine[wi_a as usize].1;
                    if let Ok(off32) = i32::try_from(cur_off) {
                        return Ok((host_base, off32));
                    }
                }
            }
            GuardPlan::Coalesced { base_inst, .. } => {
                let base_val = materialize_val_ty(
                    pos,
                    insts,
                    vals,
                    const_vals,
                    bool_vals,
                    affine_vals,
                    inst_i,
                    base_inst,
                    types::I64,
                )?;
                let host_base = pos.ins().iadd(eff_base, base_val);
                coalesced_bases[inst_i] = Some((eff_base, Some(host_base)));
                let cur_off = affine[wi_a as usize].1;
                if let Ok(off32) = i32::try_from(cur_off) {
                    return Ok((host_base, off32));
                }
            }
            GuardPlan::Normal => {}
        }
        let v_va = materialize_val_ty(
            pos,
            insts,
            vals,
            const_vals,
            bool_vals,
            affine_vals,
            inst_i,
            wi_a,
            types::I64,
        )?;
        return Ok((pos.ins().iadd(eff_base, v_va), 0));
    }

    let (guard_va, check_sz, req_mask, base_inst, coalesced_base_val, normal_va) = match plan {
        GuardPlan::Skip { leader } => {
            let (eff_base, host_base_opt) =
                coalesced_bases[leader].ok_or(WireError::TypeMismatch {
                    inst: inst_i,
                    expected: "coalesced_base",
                })?;
            let cur_off = affine[wi_a as usize].1;
            if let (Some(host_base), Ok(off32)) = (host_base_opt, i32::try_from(cur_off)) {
                return Ok((host_base, off32));
            }
            let v_va = materialize_val_ty(
                pos,
                insts,
                vals,
                const_vals,
                bool_vals,
                affine_vals,
                inst_i,
                wi_a,
                types::I64,
            )?;
            return Ok((pos.ins().iadd(eff_base, v_va), 0));
        }
        GuardPlan::Normal => {
            let v_va = materialize_val_ty(
                pos,
                insts,
                vals,
                const_vals,
                bool_vals,
                affine_vals,
                inst_i,
                wi_a,
                types::I64,
            )?;
            (
                v_va,
                default_check_sz,
                default_req_mask,
                affine[wi_a as usize].0,
                None,
                Some(v_va),
            )
        }
        GuardPlan::Coalesced {
            base_inst,
            min_off,
            span,
            req_mask,
            ..
        } => {
            let base_val = materialize_val_ty(
                pos,
                insts,
                vals,
                const_vals,
                bool_vals,
                affine_vals,
                inst_i,
                base_inst,
                types::I64,
            )?;
            let cur_off = affine[wi_a as usize].1;
            let guard_va = if min_off == 0 {
                base_val
            } else if min_off == cur_off {
                materialize_val_ty(
                    pos,
                    insts,
                    vals,
                    const_vals,
                    bool_vals,
                    affine_vals,
                    inst_i,
                    wi_a,
                    types::I64,
                )?
            } else {
                pos.ins().iadd_imm_s(base_val, min_off)
            };
            (guard_va, span, req_mask, base_inst, Some(base_val), None)
        }
    };

    // Tier 1A: `v1 self_loop` per-site page-window cache.
    let eff_base = if let Some(slot_pos) = page_cache
        .loop_windows
        .iter()
        .position(|&(idx, _)| idx == inst_i)
    {
        let cur_vpn = page_cache.loop_windows[slot_pos].1;
        let (next_vpn, eff_base) = emit_cached_page_guard(
            pos,
            guard_va,
            check_sz,
            req_mask,
            cur_vpn,
            full_hw_perm,
            va_limit_is_4gib,
            ctx_ptr,
            gva_ptr,
            perm_ptr,
            va_limit,
            is_mem32,
            inline_cold_sw_probe,
            x_ptr,
            cur_jl,
            op_k,
            live_flags,
            flags_repr,
            promoted,
            shared_hb,
            trusted_mem,
        )?;
        page_cache.loop_windows[slot_pos].1 = next_vpn;
        eff_base
    } else if let Some(slot_idx) = if page_cache.region_sw_loop_active
        && (req_mask == 1 || req_mask == 2)
    {
        // Tier 1B: `v2` intra-region loop-carried `(page_va, base_diff)` `LoopPage`
        // slot keyed by `(is_write, is_sp_fp)` — eliminates per-iteration `hw_perm`
        // loads AND caches 4 KiB-only SW D-TLB fallback pages across loop iterations!
        let bwi = &insts[base_inst as usize];
        let is_sp_fp =
            !bwi.fl_dead() && bwi.op == IrOp::GetX && (bwi.aux == SLOT_SP || bwi.aux == SLOT_FP);
        let want = SwLoopSlotKey {
            is_write: req_mask == 2,
            is_sp_fp,
        };
        page_cache
            .region_sw_loop
            .iter()
            .position(|s| s.is_some_and(|slot| slot.key == want))
    } else {
        None
    } {
        let slot = page_cache.region_sw_loop[slot_idx].unwrap();
        let (next_page, next_diff, eff_base) = emit_hw_mmu_loop_page_guard(
            pos,
            guard_va,
            check_sz,
            req_mask,
            slot.page_va,
            slot.base_diff,
            full_hw_perm,
            va_limit_is_4gib,
            ctx_ptr,
            is_mem32,
            inline_cold_sw_probe,
            x_ptr,
            cur_jl,
            op_k,
            live_flags,
            flags_repr,
            promoted,
            shared_hb,
            trusted_mem,
        )?;
        if let Some(ref mut s) = page_cache.region_sw_loop[slot_idx] {
            s.page_va = next_page;
            s.base_diff = next_diff;
        }
        eff_base
    } else {
        // Tier 1C: `v2 region` region-wide `SP` (x31) / `FP` (x29) RW page-window cache.
        let bwi = &insts[base_inst as usize];
        let region_slot = if !bwi.fl_dead() && bwi.op == IrOp::GetX {
            if bwi.aux == SLOT_SP {
                Some(0usize)
            } else if bwi.aux == SLOT_FP {
                Some(1usize)
            } else {
                None
            }
        } else {
            None
        };
        if let Some((rs, cur_vpn)) = region_slot.and_then(|rs| page_cache.region_vpns[rs].map(|v| (rs, v))) {
            let (next_vpn, eff_base) = emit_cached_page_guard(
                pos,
                guard_va,
                check_sz,
                3, // stack/frame pages are always R|W
                cur_vpn,
                full_hw_perm,
                va_limit_is_4gib,
                ctx_ptr,
                gva_ptr,
                perm_ptr,
                va_limit,
                is_mem32,
                inline_cold_sw_probe,
                x_ptr,
                cur_jl,
                op_k,
                live_flags,
                flags_repr,
                promoted,
                shared_hb,
                trusted_mem,
            )?;
            page_cache.region_vpns[rs] = Some(next_vpn);
            eff_base
        } else {
            let (eff_base_opt, _) = emit_hw_perm_guard(
                pos,
                guard_va,
                check_sz,
                req_mask,
                full_hw_perm,
                va_limit_is_4gib,
                perm_ptr,
                va_limit,
                Some(ColdSwFallback {
                    ctx_ptr,
                    gva_ptr,
                    is_mem32,
                    want_hw_hit_flag: false,
                    full_page: false,
                    inline_probe: inline_cold_sw_probe,
                    loop_page_va: None,
                }),
                x_ptr,
                cur_jl,
                op_k,
                live_flags,
                flags_repr,
                promoted,
                shared_hb,
                trusted_mem,
            )?;
            eff_base_opt.expect("ColdSwFallback returns eff_base")
        }
    };

    if let Some(base_val) = coalesced_base_val {
        let host_base = pos.ins().iadd(eff_base, base_val);
        coalesced_bases[inst_i] = Some((eff_base, Some(host_base)));
        let cur_off = affine[wi_a as usize].1;
        if let Ok(off32) = i32::try_from(cur_off) {
            return Ok((host_base, off32));
        }
        let v_va = materialize_val_ty(
            pos,
            insts,
            vals,
            const_vals,
            bool_vals,
            affine_vals,
            inst_i,
            wi_a,
            types::I64,
        )?;
        Ok((pos.ins().iadd(eff_base, v_va), 0))
    } else {
        let v_va = normal_va.expect("normal_va present for GuardPlan::Normal");
        Ok((pos.ins().iadd(eff_base, v_va), 0))
    }
}


#[derive(Clone, Copy)]
pub(crate) struct ColdSwFallback {
    pub(crate) ctx_ptr: Value,
    pub(crate) gva_ptr: Value,
    pub(crate) is_mem32: bool,
    pub(crate) want_hw_hit_flag: bool,
    /// When true (for `v1 self_loop` `ivPlan` loop-head probes), verify that the
    /// entire 4 KiB page `[page_va, page_va + 4096)` fits inside `mem0`
    /// (`page_host_off <u mem0_page_excl`) and compute
    /// `cold_base = (mem0_ptr + page_host_off) - page_va`.
    pub(crate) full_page: bool,
    /// When true (Tier-1 `speed` background compile), emit the specialized
    /// ~14-insn inline SW D-TLB probe directly inside the cold block instead
    /// of calling `cold_sw_probe_fn` (`PreserveAll` indirect call), avoiding
    /// per-access call overhead on 16 KiB-host 4 KiB-only heap/B-tree pages.
    pub(crate) inline_probe: bool,
    /// When `Some(page_va)` (`HwMmu` `v2` `LoopPage` refill), pass
    /// `[page_va, cold_base, cold_base]` directly to `ok_blk` (`cont_blk`)
    /// so zero trampoline basic blocks are needed!
    pub(crate) loop_page_va: Option<Value>,
}

/// Cold SW D-TLB fallback emitted strictly inside a cold block when `hw_perm`
/// misses (e.g. non-contiguous / mixed-permission 16 KiB host pages on Apple
/// Silicon where `hw_perm[vpn] == 0` while `kwemu.zig` already populated
/// `tlb_r`/`tlb_w` for that 4 KiB guest page).
///
/// Precondition: cursor `pos` is positioned at the bottom of a cold block.
/// On SW D-TLB hit, computes `cold_base = (mem0_ptr + host_off) - va` and jumps
/// to `ok_blk` (passing `[cold_base]` or `[cold_base, 0i8]` if `want_hw_hit_flag`).
/// On any failure (`tlb_ptr == 0`, 4 KiB page straddle, misalignment when
/// `require_aligned`, TLB tag miss / `code_flag` bit 63 SMC, or `mem0` OOB),
/// hands back via `shared_hb`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_cold_sw_dtlb_fallback(
    pos: &mut FuncCursor<'_>,
    va: Value,
    check_size: u64,
    req_mask: i64,
    require_aligned: bool,
    sw: ColdSwFallback,
    ok_blk: cranelift_codegen::ir::Block,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(), WireError> {
    debug_assert!((1..=4096).contains(&check_size));

    let (hb_target_blk, hb_target_args, deferred_flag_stub) = if live_flags == NO_VAL {
        let op_k_val = pos.ins().iconst(types::I64, op_k);
        let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
        let hb_blk = hb.blk;
        let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
        (hb_blk, hb_args, None)
    } else {
        let flag_stub = pos.func.dfg.make_block();
        pos.func.layout.append_block(flag_stub);
        pos.func.layout.set_cold(flag_stub);
        (flag_stub, SmallBlockArgs::new(), Some(flag_stub))
    };

    if sw.inline_probe {
        // Tier-1 `speed` specialized inline cold SW D-TLB probe: zero indirect call,
        // zero `PreserveAll` spill frame, zero runtime bitfield decoding!
        let tlb_off = if (req_mask & 2) != 0 {
            CTX_TLB_W_PTR_OFF
        } else {
            CTX_TLB_R_PTR_OFF
        };
        let tlb_ptr = pos.ins().load(types::I64, trusted_mem, sw.ctx_ptr, tlb_off);
        let null_tlb = pos.ins().icmp_imm_s(IntCC::Equal, tlb_ptr, 0);
        let early_fail = if require_aligned && check_size > 1 {
            let mis = pos.ins().band_imm_s(va, (check_size - 1) as i64);
            let mis_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, mis, 0);
            pos.ins().bor(null_tlb, mis_nz)
        } else if check_size > 1 {
            let page_off = pos.ins().band_imm_s(va, 0xfff);
            let straddle =
                pos.ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThan, page_off, (4096 - check_size) as i64);
            pos.ins().bor(null_tlb, straddle)
        } else {
            null_tlb
        };
        let probe_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(probe_blk);
        pos.func.layout.set_cold(probe_blk);
        pos.ins()
            .brif(early_fail, hb_target_blk, &hb_target_args, probe_blk, &[]);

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
            .load(types::I64, trusted_mem, sw.ctx_ptr, CTX_MEM0_PTR_OFF);
        let mem0_safe_limit = pos.ins().load(
            types::I64,
            trusted_mem,
            sw.ctx_ptr,
            CTX_MEM0_SAFE_LIMIT_OFF,
        );
        let add64 = pos.ins().load(types::I64, trusted_mem, entry_ptr, 8);
        let addr_in = if sw.full_page {
            pos.ins().band_imm_s(va, !0xfffi64)
        } else {
            va
        };
        let raw_off = pos.ins().iadd(add64, addr_in);
        let host_off = if sw.is_mem32 {
            pos.ins().band_imm_s(raw_off, 0xffff_ffff)
        } else {
            raw_off
        };
        let oob = if sw.full_page {
            let zero64 = pos.ins().iconst(types::I64, 0);
            let k4079 = pos.ins().iconst(types::I64, 4079);
            let has_4k =
                pos.ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, mem0_safe_limit, 4080);
            let sub4079 = pos.ins().isub(mem0_safe_limit, k4079);
            let page_excl = pos.ins().select(has_4k, sub4079, zero64);
            pos.ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, host_off, page_excl)
        } else if check_size > 16 {
            let extra = (check_size - 16) as i64;
            let too_small = pos
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, mem0_safe_limit, extra);
            let max_host_off = pos.ins().iadd_imm_s(mem0_safe_limit, -extra);
            let past_end = pos
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, host_off, max_host_off);
            pos.ins().bor(too_small, past_end)
        } else {
            pos.ins()
                .icmp(IntCC::UnsignedGreaterThan, host_off, mem0_safe_limit)
        };
        let sw_fail = pos.ins().bor(tag_miss, oob);
        let host_addr = pos.ins().iadd(mem0_ptr, host_off);
        let cold_base = pos.ins().isub(host_addr, addr_in);
        if let Some(lp_va) = sw.loop_page_va {
            let ok_args: [BlockArg; 3] = [lp_va.into(), cold_base.into(), cold_base.into()];
            pos.ins().brif(
                sw_fail,
                hb_target_blk,
                &hb_target_args,
                ok_blk,
                &ok_args,
            );
        } else if sw.want_hw_hit_flag {
            let zero8 = pos.ins().iconst(types::I8, 0);
            pos.ins().brif(
                sw_fail,
                hb_target_blk,
                &hb_target_args,
                ok_blk,
                &[cold_base.into(), zero8.into()],
            );
        } else {
            pos.ins().brif(
                sw_fail,
                hb_target_blk,
                &hb_target_args,
                ok_blk,
                &[cold_base.into()],
            );
        }
    } else {
        // Tier-0 outlined `CallConv::PreserveAll` cold SW D-TLB probe helper:
        // load `ctx.cold_sw_probe_fn`, fall back cleanly to handback if null, else
        // invoke `(ctx_ptr, va, packed_meta) -> (cold_base, ok)` with zero caller clobbers!
        let probe_sig = get_or_import_signature(pos.func, cold_sw_probe_signature());
        let fn_ptr = pos
            .ins()
            .load(types::I64, trusted_mem, sw.ctx_ptr, CTX_COLD_SW_PROBE_FN_OFF);
        let call_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(call_blk);
        pos.func.layout.set_cold(call_blk);
        pos.ins()
            .brif(fn_ptr, call_blk, &[], hb_target_blk, &hb_target_args);

        pos.goto_bottom(call_blk);
        let packed_meta = pos.ins().iconst(
            types::I64,
            pack_cold_sw_probe_meta(
                check_size,
                req_mask,
                require_aligned,
                sw.is_mem32,
                sw.full_page,
            ),
        );
        pos.ins()
            .call_indirect(probe_sig, fn_ptr, &[sw.ctx_ptr, va, packed_meta]);
        let cold_base = pos
            .ins()
            .load(types::I64, trusted_mem, sw.ctx_ptr, CTX_COLD_RET0_OFF);
        let ok = pos
            .ins()
            .load(types::I64, trusted_mem, sw.ctx_ptr, CTX_COLD_RET1_OFF);
        if let Some(lp_va) = sw.loop_page_va {
            let ok_args: [BlockArg; 3] = [lp_va.into(), cold_base.into(), cold_base.into()];
            pos.ins().brif(
                ok,
                ok_blk,
                &ok_args,
                hb_target_blk,
                &hb_target_args,
            );
        } else if sw.want_hw_hit_flag {
            let zero8 = pos.ins().iconst(types::I8, 0);
            pos.ins().brif(
                ok,
                ok_blk,
                &[cold_base.into(), zero8.into()],
                hb_target_blk,
                &hb_target_args,
            );
        } else {
            pos.ins().brif(
                ok,
                ok_blk,
                &[cold_base.into()],
                hb_target_blk,
                &hb_target_args,
            );
        }
    }

    if let Some(flag_stub) = deferred_flag_stub {
        pos.goto_bottom(flag_stub);
        let packed = emit_pack_nzcv(pos, flags_repr, live_flags as usize)?;
        let low = pos.ins().ireduce(types::I32, packed);
        pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
        let op_k_val = pos.ins().iconst(types::I64, op_k);
        let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
        let hb_blk = hb.blk;
        let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
        pos.ins().jump(hb_blk, &hb_args);
    }

    Ok(())
}

/// Shared tail of `hw_perm` guards (fallback mode when `full_hw_perm == false`):
/// branch on `ok1` into `perm_blk`, verify `hw_perm[va >> 12]` matches `req_mask`
/// (exact equality when `req_mask == 3` for combined R|W spans), and on failure
/// probe the cold SW D-TLB fallback (if enabled) before handing back via `shared_hb`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_perm_check_and_handback(
    pos: &mut FuncCursor<'_>,
    va: Value,
    check_size: u64,
    ok1: Value,
    req_mask: i64,
    require_aligned: bool,
    perm_ptr: Value,
    sw_fallback: Option<ColdSwFallback>,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(Option<Value>, Option<Value>), WireError> {
    let perm_blk = pos.func.dfg.make_block();
    let fast_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(perm_blk);
    pos.func.layout.append_block(fast_blk);

    if let Some(sw) = sw_fallback {
        let eff_base = pos.func.dfg.append_block_param(fast_blk, types::I64);
        let is_hw_hit = if sw.want_hw_hit_flag {
            Some(pos.func.dfg.append_block_param(fast_blk, types::I8))
        } else {
            None
        };
        let cold_sw_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(cold_sw_blk);
        pos.func.layout.set_cold(cold_sw_blk);

        pos.ins().brif(ok1, perm_blk, &[], cold_sw_blk, &[]);

        // `perm_blk`: va < va_limit is guaranteed, so `hw_perm[va >> 12]` is in-bounds.
        pos.goto_bottom(perm_blk);
        let vpn = pos.ins().ushr_imm_u(va, 12);
        let perm_addr = pos.ins().iadd(perm_ptr, vpn);
        let perm_byte = pos.ins().uload8(types::I32, trusted_mem, perm_addr, 0);
        let masked = pos.ins().band_imm_s(perm_byte, req_mask);
        let perm_ok = if req_mask == 3 {
            pos.ins().icmp_imm_s(IntCC::Equal, masked, 3)
        } else {
            masked
        };
        if sw.want_hw_hit_flag {
            let one8 = pos.ins().iconst(types::I8, 1);
            pos.ins().brif(
                perm_ok,
                fast_blk,
                &[sw.gva_ptr.into(), one8.into()],
                cold_sw_blk,
                &[],
            );
        } else {
            pos.ins()
                .brif(perm_ok, fast_blk, &[sw.gva_ptr.into()], cold_sw_blk, &[]);
        }

        pos.goto_bottom(cold_sw_blk);
        emit_cold_sw_dtlb_fallback(
            pos,
            va,
            check_size,
            req_mask,
            require_aligned,
            sw,
            fast_blk,
            x_ptr,
            cur_jl,
            op_k,
            live_flags,
            flags_repr,
            promoted,
            shared_hb,
            trusted_mem,
        )?;

        pos.goto_bottom(fast_blk);
        return Ok((Some(eff_base), is_hw_hit));
    }

    if live_flags == NO_VAL {
        let op_k_val = pos.ins().iconst(types::I64, op_k);
        let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
        let hb_blk = hb.blk;
        let hb_args = hb.build_args(op_k_val, cur_jl, promoted);

        pos.ins().brif(ok1, perm_blk, &[], hb_blk, &hb_args);

        // `perm_blk`: va < va_limit is guaranteed, so `hw_perm[va >> 12]` is in-bounds.
        pos.goto_bottom(perm_blk);
        let vpn = pos.ins().ushr_imm_u(va, 12);
        let perm_addr = pos.ins().iadd(perm_ptr, vpn);
        let perm_byte = pos.ins().uload8(types::I32, trusted_mem, perm_addr, 0);
        let masked = pos.ins().band_imm_s(perm_byte, req_mask);
        let perm_ok = if req_mask == 3 {
            pos.ins().icmp_imm_s(IntCC::Equal, masked, 3)
        } else {
            masked
        };
        pos.ins().brif(perm_ok, fast_blk, &[], hb_blk, &hb_args);
    } else {
        let flag_stub = pos.func.dfg.make_block();
        pos.func.layout.append_block(flag_stub);
        pos.func.layout.set_cold(flag_stub);

        pos.ins().brif(ok1, perm_blk, &[], flag_stub, &[]);

        pos.goto_bottom(perm_blk);
        let vpn = pos.ins().ushr_imm_u(va, 12);
        let perm_addr = pos.ins().iadd(perm_ptr, vpn);
        let perm_byte = pos.ins().uload8(types::I32, trusted_mem, perm_addr, 0);
        let masked = pos.ins().band_imm_s(perm_byte, req_mask);
        let perm_ok = if req_mask == 3 {
            pos.ins().icmp_imm_s(IntCC::Equal, masked, 3)
        } else {
            masked
        };
        pos.ins().brif(perm_ok, fast_blk, &[], flag_stub, &[]);

        // Tiny cold flag-pack stub -> jumps to shared `member_hb_blk`.
        pos.goto_bottom(flag_stub);
        let packed = emit_pack_nzcv(pos, flags_repr, live_flags as usize)?;
        let low = pos.ins().ireduce(types::I32, packed);
        pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
        let op_k_val = pos.ins().iconst(types::I64, op_k);
        let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
        let hb_blk = hb.blk;
        let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
        pos.ins().jump(hb_blk, &hb_args);
    }

    // Continue on `fast_blk` with guaranteed valid guest memory access.
    pos.goto_bottom(fast_blk);
    Ok((None, None))
}


/// Emit `hw_perm` bounds + page-straddle + R/W permission guard for a guest
/// memory access on `guest_va`.
///
/// When `full_hw_perm == true` (`hw_perm` is `(1 << 20) + 2` bytes with 2-byte
/// zero guard sentinel at `1 << 20`), emits a SINGLE branch using `uload16`
/// (matching `jitcore.zig::hwPermCheckImpl`) so mapped adjacent-page straddles
/// execute directly in hardware with zero hand-back!
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_hw_perm_guard(
    pos: &mut FuncCursor<'_>,
    va: Value,
    check_size: u64,
    req_mask: i64,
    full_hw_perm: bool,
    va_limit_is_4gib: bool,
    perm_ptr: Value,
    va_limit: Value,
    sw_fallback: Option<ColdSwFallback>,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(Option<Value>, Option<Value>), WireError> {
    if full_hw_perm {
        let va32 = pos.ins().ireduce(types::I32, va);
        let vpn32 = pos.ins().ushr_imm_u(va32, 12);
        let vpn = pos.ins().uextend(types::I64, vpn32);
        let perm_addr = pos.ins().iadd(perm_ptr, vpn);
        if check_size > 1 {
            // Approach 3A + 3B: speculative `both`-bit fast path (6 insns on ARM64!).
            // Hot path verifies both `hw_perm[vpn]` and `hw_perm[vpn + 1]` satisfy
            // `req_mask` (handling both in-page and adjacent-page straddles in one check).
            // Cold refine path handles 1-page VMAs (`hw_perm[vpn + 1] == 0` with no
            // straddle) by jumping straight back to `ok_blk` (zero false hand-backs!),
            // and on `hw_perm` miss falls back to cold SW D-TLB before hand-back!
            let both = req_mask | (req_mask << 8);
            let p16 = pos.ins().uload16(types::I32, trusted_mem, perm_addr, 0);
            let xored = pos.ins().bxor_imm_s(p16, both);
            let perm_fail = pos.ins().band_imm_s(xored, both);
            let fail_nz = if va_limit_is_4gib {
                let pf64 = pos.ins().uextend(types::I64, perm_fail);
                let va_hi = pos.ins().ushr_imm_u(va, 32);
                pos.ins().bor(pf64, va_hi)
            } else {
                let oob = pos
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, va, va_limit);
                let oob32 = pos.ins().uextend(types::I32, oob);
                pos.ins().bor(perm_fail, oob32)
            };

            let ok_blk = pos.func.dfg.make_block();
            let cold_refine_blk = pos.func.dfg.make_block();
            pos.func.layout.append_block(ok_blk);
            pos.func.layout.append_block(cold_refine_blk);
            pos.func.layout.set_cold(cold_refine_blk);

            let mut ok_fast_buf = [BlockArg::TryCallRet(0); 2];
            let (eff_base_opt, is_hw_hit_opt, ok_fast_len): (
                Option<Value>,
                Option<Value>,
                usize,
            ) = if let Some(sw) = sw_fallback {
                let eb = pos.func.dfg.append_block_param(ok_blk, types::I64);
                ok_fast_buf[0] = sw.gva_ptr.into();
                if sw.want_hw_hit_flag {
                    let hit = pos.func.dfg.append_block_param(ok_blk, types::I8);
                    let one8 = pos.ins().iconst(types::I8, 1);
                    ok_fast_buf[1] = one8.into();
                    (Some(eb), Some(hit), 2)
                } else {
                    (Some(eb), None, 1)
                }
            } else {
                (None, None, 0)
            };
            let ok_fast_args = &ok_fast_buf[..ok_fast_len];

            pos.ins()
                .brif(fail_nz, cold_refine_blk, &[], ok_blk, ok_fast_args);

            pos.goto_bottom(cold_refine_blk);
            // Single-page refine: valid iff in-bounds AND `(p16 & req_mask) == req_mask`
            // (equivalent to `(xored & req_mask) == 0`) AND `(va & 0xfff) <= (4096 - check_size)`.
            let p0_fail = pos.ins().band_imm_s(xored, req_mask);
            let page_off = pos.ins().band_imm_s(va, 0xfff);
            let crosses = pos.ins().icmp_imm_s(
                IntCC::UnsignedGreaterThan,
                page_off,
                (4096 - check_size) as i64,
            );
            let crosses32 = pos.ins().uextend(types::I32, crosses);
            let pf = pos.ins().bor(p0_fail, crosses32);
            let refine_fail = if va_limit_is_4gib {
                let pf64 = pos.ins().uextend(types::I64, pf);
                let va_hi_c = pos.ins().ushr_imm_u(va, 32);
                pos.ins().bor(pf64, va_hi_c)
            } else {
                let oob_c = pos
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, va, va_limit);
                let oob_c32 = pos.ins().uextend(types::I32, oob_c);
                pos.ins().bor(pf, oob_c32)
            };

            if let Some(sw) = sw_fallback {
                let cold_sw_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(cold_sw_blk);
                pos.func.layout.set_cold(cold_sw_blk);
                pos.ins()
                    .brif(refine_fail, cold_sw_blk, &[], ok_blk, ok_fast_args);

                pos.goto_bottom(cold_sw_blk);
                emit_cold_sw_dtlb_fallback(
                    pos,
                    va,
                    check_size,
                    req_mask,
                    false,
                    sw,
                    ok_blk,
                    x_ptr,
                    cur_jl,
                    op_k,
                    live_flags,
                    flags_repr,
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
            } else if live_flags == NO_VAL {
                let op_k_val = pos.ins().iconst(types::I64, op_k);
                let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
                let hb_blk = hb.blk;
                let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
                pos.ins().brif(refine_fail, hb_blk, &hb_args, ok_blk, &[]);
            } else {
                let flag_stub = pos.func.dfg.make_block();
                pos.func.layout.append_block(flag_stub);
                pos.func.layout.set_cold(flag_stub);
                pos.ins().brif(refine_fail, flag_stub, &[], ok_blk, &[]);

                pos.goto_bottom(flag_stub);
                let packed = emit_pack_nzcv(pos, flags_repr, live_flags as usize)?;
                let low = pos.ins().ireduce(types::I32, packed);
                pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
                let op_k_val = pos.ins().iconst(types::I64, op_k);
                let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
                let hb_blk = hb.blk;
                let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
                pos.ins().jump(hb_blk, &hb_args);
            }

            pos.goto_bottom(ok_blk);
            return Ok((eff_base_opt, is_hw_hit_opt));
        } else {
            let p8 = pos.ins().uload8(types::I32, trusted_mem, perm_addr, 0);
            let xored = pos.ins().bxor_imm_s(p8, req_mask);
            let perm_fail = pos.ins().band_imm_s(xored, req_mask);
            let fail_nz = if va_limit_is_4gib {
                let pf64 = pos.ins().uextend(types::I64, perm_fail);
                let va_hi = pos.ins().ushr_imm_u(va, 32);
                pos.ins().bor(pf64, va_hi)
            } else {
                let oob = pos
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, va, va_limit);
                let oob32 = pos.ins().uextend(types::I32, oob);
                pos.ins().bor(perm_fail, oob32)
            };
            if let Some(sw) = sw_fallback {
                let ok_blk = pos.func.dfg.make_block();
                let eff_base = pos.func.dfg.append_block_param(ok_blk, types::I64);
                let is_hw_hit = if sw.want_hw_hit_flag {
                    Some(pos.func.dfg.append_block_param(ok_blk, types::I8))
                } else {
                    None
                };
                let cold_sw_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(ok_blk);
                pos.func.layout.append_block(cold_sw_blk);
                pos.func.layout.set_cold(cold_sw_blk);

                if sw.want_hw_hit_flag {
                    let one8 = pos.ins().iconst(types::I8, 1);
                    pos.ins().brif(
                        fail_nz,
                        cold_sw_blk,
                        &[],
                        ok_blk,
                        &[sw.gva_ptr.into(), one8.into()],
                    );
                } else {
                    pos.ins()
                        .brif(fail_nz, cold_sw_blk, &[], ok_blk, &[sw.gva_ptr.into()]);
                }

                pos.goto_bottom(cold_sw_blk);
                emit_cold_sw_dtlb_fallback(
                    pos,
                    va,
                    1,
                    req_mask,
                    false,
                    sw,
                    ok_blk,
                    x_ptr,
                    cur_jl,
                    op_k,
                    live_flags,
                    flags_repr,
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;

                pos.goto_bottom(ok_blk);
                return Ok((Some(eff_base), is_hw_hit));
            }
            emit_single_branch_handback(
                pos,
                fail_nz,
                x_ptr,
                cur_jl,
                op_k,
                live_flags,
                flags_repr,
                promoted,
                shared_hb,
                trusted_mem,
            )?;
            return Ok((None, None));
        }
    }

    let in_limit = pos.ins().icmp(IntCC::UnsignedLessThan, va, va_limit);
    let ok1 = if check_size > 1 {
        let page_off = pos.ins().band_imm_s(va, 0xfff);
        let max_off = (4096 - check_size) as i64;
        let no_straddle = pos
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, page_off, max_off);
        pos.ins().band(in_limit, no_straddle)
    } else {
        in_limit
    };

    emit_perm_check_and_handback(
        pos,
        va,
        check_size,
        ok1,
        req_mask,
        false,
        perm_ptr,
        sw_fallback,
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )
}


/// Software D-TLB (`tlb_r` / `tlb_w`) address translation + single-branch
/// miss/straddle/SMC/OOB/alignment guard for `!FLAG_HW_MMU` native blocks.
///
/// Exact hash matches `kwemu.dtlbIdx` (`dtlb_n = 16384`, 16-byte `Tlb { tag, add }`):
/// `byte_off = ((va >> 8) ^ ((va >> 15) & 0x3f000)) & 0x3fff0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_sw_dtlb_translate(
    pos: &mut FuncCursor<'_>,
    va: Value,
    check_size: u64,
    require_aligned: bool,
    mem0_ptr: Value,
    mem0_safe_limit: Value,
    tlb_ptr: Value,
    is_mem32: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    let lo = pos.ins().ushr_imm_u(va, 8);
    let hi_raw = pos.ins().ushr_imm_u(va, 15);
    let hi = pos.ins().band_imm_s(hi_raw, 0x3f000);
    let xored = pos.ins().bxor(lo, hi);
    let byte_off = pos.ins().band_imm_s(xored, 0x3fff0);
    let entry_ptr = pos.ins().iadd(tlb_ptr, byte_off);

    let tag = pos.ins().load(types::I64, trusted_mem, entry_ptr, 0);
    let end_va = if check_size > 1 {
        pos.ins().iadd_imm_s(va, (check_size - 1) as i64)
    } else {
        va
    };
    let end_vpn = pos.ins().ushr_imm_u(end_va, 12);
    let tag_miss = pos.ins().icmp(IntCC::NotEqual, tag, end_vpn);

    let host_off = if is_mem32 {
        let add32 = pos.ins().load(types::I32, trusted_mem, entry_ptr, 8);
        let va32 = pos.ins().ireduce(types::I32, va);
        let off32 = pos.ins().iadd(add32, va32);
        pos.ins().uextend(types::I64, off32)
    } else {
        let add64 = pos.ins().load(types::I64, trusted_mem, entry_ptr, 8);
        pos.ins().iadd(add64, va)
    };

    let oob = if check_size > 16 {
        let hi_off = pos.ins().iadd_imm_s(host_off, (check_size - 16) as i64);
        let oob_hi = pos
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, hi_off, mem0_safe_limit);
        if is_mem32 {
            // `host_off` is zero-extended `u32` (`<= 0xffff_ffff`), so
            // `hi_off = host_off + (check_size - 16)` cannot overflow `u64` and
            // strictly exceeds `host_off`: `hi_off <=u mem0_safe_limit` proves
            // `host_off + check_size <= mem0_safe_limit + 16 == mem0.len()`.
            oob_hi
        } else {
            let oob_lo = pos
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, host_off, mem0_safe_limit);
            let wrapped = pos.ins().icmp(IntCC::UnsignedLessThan, hi_off, host_off);
            let oob_lo_or_hi = pos.ins().bor(oob_lo, oob_hi);
            pos.ins().bor(oob_lo_or_hi, wrapped)
        }
    } else {
        pos.ins()
            .icmp(IntCC::UnsignedGreaterThan, host_off, mem0_safe_limit)
    };

    let mut fail = pos.ins().bor(tag_miss, oob);
    if require_aligned && check_size > 1 {
        let mis = pos.ins().band_imm_s(va, (check_size - 1) as i64);
        let mis_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, mis, 0);
        fail = pos.ins().bor(fail, mis_nz);
    }

    emit_single_branch_handback(
        pos,
        fail,
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )?;

    Ok(pos.ins().iadd(mem0_ptr, host_off))
}

/// Dual-base Software D-TLB span translation for `GuardPlan::Coalesced` leaders.
///
/// - **Fast path (single 4 KiB page, ~98.5% of dynamic accesses)**:
///   Identical single-lookup check to `emit_sw_dtlb_translate`: checks
///   `tag == ((va + span - 1) >> 12)` and `mem0_safe_limit`, then yields
///   `(base0, base0, 4096)` so every member selects `base0 + delta` with zero branches.
/// - **Cold 2-page straddle path (both contiguous AND non-contiguous `mem0` pages!)**:
///   When `[va, va + span)` crosses from `start_vpn` into `end_vpn == start_vpn + 1`,
///   probes BOTH `start_vpn` and `end_vpn` in `tlb_ptr` (verifying non-SMC tags,
///   no 64-bit wrap, and full-page `mem0` bounds for both pages).
///   - If `member_aligned && (va & (req_align - 1)) == 0`, no individual member
///     access can straddle the 4 KiB page boundary, so even non-contiguous `mem0`
///     frames succeed natively with `(p0_base, p1_base, rem_in_p0)` where
///     `p1_base = page1_host_ptr - rem_in_p0` and every member computes
///     `select(delta < rem_in_p0, p0_base, p1_base) + delta`!
///   - Otherwise (unaligned `va` or unaligned member offset), succeeds natively iff
///     `add0 == add1` (physically contiguous in `mem0`), else hands back cleanly.
#[allow(clippy::too_many_arguments)]
fn emit_sw_dtlb_coalesced_translate(
    pos: &mut FuncCursor<'_>,
    va: Value,
    span: u64,
    req_align: u8,
    member_aligned: bool,
    is_write: bool,
    ctx_ptr: Value,
    mem0_ptr: Value,
    mem0_safe_limit: Value,
    tlb_ptr: Value,
    is_mem32: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(Value, Value, Value), WireError> {
    debug_assert!((2..=1024).contains(&span));
    let lo = pos.ins().ushr_imm_u(va, 8);
    let hi_raw = pos.ins().ushr_imm_u(va, 15);
    let hi = pos.ins().band_imm_s(hi_raw, 0x3f000);
    let xored = pos.ins().bxor(lo, hi);
    let byte_off = pos.ins().band_imm_s(xored, 0x3fff0);
    let entry_ptr = pos.ins().iadd(tlb_ptr, byte_off);

    let tag = pos.ins().load(types::I64, trusted_mem, entry_ptr, 0);
    let end_va = pos.ins().iadd_imm_s(va, (span - 1) as i64);
    let end_vpn = pos.ins().ushr_imm_u(end_va, 12);
    let tag_miss = pos.ins().icmp(IntCC::NotEqual, tag, end_vpn);

    let host_off = if is_mem32 {
        let add32 = pos.ins().load(types::I32, trusted_mem, entry_ptr, 8);
        let va32 = pos.ins().ireduce(types::I32, va);
        let off32 = pos.ins().iadd(add32, va32);
        pos.ins().uextend(types::I64, off32)
    } else {
        let add64 = pos.ins().load(types::I64, trusted_mem, entry_ptr, 8);
        pos.ins().iadd(add64, va)
    };

    let oob = if span > 16 {
        let hi_off = pos.ins().iadd_imm_s(host_off, (span - 16) as i64);
        let oob_hi = pos
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, hi_off, mem0_safe_limit);
        if is_mem32 {
            oob_hi
        } else {
            let oob_lo = pos
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, host_off, mem0_safe_limit);
            let wrapped = pos.ins().icmp(IntCC::UnsignedLessThan, hi_off, host_off);
            let oob_lo_or_hi = pos.ins().bor(oob_lo, oob_hi);
            pos.ins().bor(oob_lo_or_hi, wrapped)
        }
    } else {
        pos.ins()
            .icmp(IntCC::UnsignedGreaterThan, host_off, mem0_safe_limit)
    };

    let fail = pos.ins().bor(tag_miss, oob);
    let base0_fast = pos.ins().iadd(mem0_ptr, host_off);
    let k4096 = pos.ins().iconst(types::I64, 4096);

    let fast_blk = pos.func.dfg.make_block();
    let p0_param = pos.func.dfg.append_block_param(fast_blk, types::I64);
    let p1_param = pos.func.dfg.append_block_param(fast_blk, types::I64);
    let rem_param = pos.func.dfg.append_block_param(fast_blk, types::I64);
    let cold_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(fast_blk);
    pos.func.layout.append_block(cold_blk);
    pos.func.layout.set_cold(cold_blk);

    pos.ins().brif(
        fail,
        cold_blk,
        &[],
        fast_blk,
        &[base0_fast.into(), base0_fast.into(), k4096.into()],
    );

    // Cold 2-page straddle path outlined to `CallConv::PreserveAll` helper
    // (`cold_sw_straddle_fn`), handling both contiguous and non-contiguous mem0 pages.
    pos.goto_bottom(cold_blk);
    let (hb_target_blk, hb_target_args, deferred_flag_stub) = if live_flags == NO_VAL {
        let op_k_val = pos.ins().iconst(types::I64, op_k);
        let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
        let hb_blk = hb.blk;
        let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
        (hb_blk, hb_args, None)
    } else {
        let flag_stub = pos.func.dfg.make_block();
        pos.func.layout.append_block(flag_stub);
        pos.func.layout.set_cold(flag_stub);
        (flag_stub, SmallBlockArgs::new(), Some(flag_stub))
    };

    let straddle_sig = get_or_import_signature(pos.func, cold_sw_straddle_signature());
    let fn_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_COLD_SW_STRADDLE_FN_OFF);
    let call_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(call_blk);
    pos.func.layout.set_cold(call_blk);
    pos.ins()
        .brif(fn_ptr, call_blk, &[], hb_target_blk, &hb_target_args);

    pos.goto_bottom(call_blk);
    let packed_meta = pos.ins().iconst(
        types::I64,
        pack_cold_sw_straddle_meta(span, req_align, member_aligned, is_write, is_mem32),
    );
    pos.ins()
        .call_indirect(straddle_sig, fn_ptr, &[ctx_ptr, va, packed_meta]);
    let p0_cold = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_COLD_RET0_OFF);
    let p1_cold = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_COLD_RET1_OFF);
    let rem_in_p0 = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_COLD_RET2_OFF);
    pos.ins().brif(
        rem_in_p0,
        fast_blk,
        &[p0_cold.into(), p1_cold.into(), rem_in_p0.into()],
        hb_target_blk,
        &hb_target_args,
    );

    if let Some(flag_stub) = deferred_flag_stub {
        pos.goto_bottom(flag_stub);
        let packed = emit_pack_nzcv(pos, flags_repr, live_flags as usize)?;
        let low = pos.ins().ireduce(types::I32, packed);
        pos.ins().store(trusted_mem, low, x_ptr, SLOT_NZCV_OFF);
        let op_k_val = pos.ins().iconst(types::I64, op_k);
        let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
        let hb_blk = hb.blk;
        let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
        pos.ins().jump(hb_blk, &hb_args);
    }

    pos.goto_bottom(fast_blk);
    Ok((p0_param, p1_param, rem_param))
}

/// Resolve the 4 KiB page containing `va` in `tlb_ptr` (`tlb_r` or `tlb_w`),
/// verifying `tag == vpn`, `!straddle_fail`, and `page_host_off <u mem0_page_excl`,
/// handing back on failure.
/// Returns `base_diff = (mem0_ptr + page_host_off).wrapping_sub(page_va)` so
/// every in-page access computes `host_ptr = base_diff + va` in one add.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_sw_dtlb_page_refill(
    pos: &mut FuncCursor<'_>,
    va: Value,
    vpn: Value,
    page_va: Value,
    straddle_fail: Option<Value>,
    mem0_ptr: Value,
    mem0_page_excl: Value,
    tlb_ptr: Value,
    is_mem32: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    let lo = pos.ins().ushr_imm_u(va, 8);
    let hi_raw = pos.ins().ushr_imm_u(va, 15);
    let hi = pos.ins().band_imm_s(hi_raw, 0x3f000);
    let xored = pos.ins().bxor(lo, hi);
    let byte_off = pos.ins().band_imm_s(xored, 0x3fff0);
    let entry_ptr = pos.ins().iadd(tlb_ptr, byte_off);

    let tag = pos.ins().load(types::I64, trusted_mem, entry_ptr, 0);
    let tag_miss = pos.ins().icmp(IntCC::NotEqual, tag, vpn);

    let page_host_off = if is_mem32 {
        let add32 = pos.ins().load(types::I32, trusted_mem, entry_ptr, 8);
        let page_va32 = pos.ins().ireduce(types::I32, page_va);
        let off32 = pos.ins().iadd(add32, page_va32);
        pos.ins().uextend(types::I64, off32)
    } else {
        let add64 = pos.ins().load(types::I64, trusted_mem, entry_ptr, 8);
        pos.ins().iadd(add64, page_va)
    };

    let oob = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, page_host_off, mem0_page_excl);
    let mut fail = pos.ins().bor(tag_miss, oob);
    if let Some(sf) = straddle_fail {
        fail = pos.ins().bor(fail, sf);
    }

    emit_single_branch_handback(
        pos,
        fail,
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )?;

    let page_ptr = pos.ins().iadd(mem0_ptr, page_host_off);
    Ok(pos.ins().isub(page_ptr, page_va))
}

/// Software D-TLB translation with a 1-entry per-direction page cache.
/// - `Disabled`: direct `emit_sw_dtlb_translate`.
/// - `ColdInit`: first access in a straight-line block (`>= 2` accesses);
///   directly populates `PageBase` with zero hit-check branch.
/// - `PageBase`: subsequent accesses in straight-line block; single
///   `(va - cached_page_va) >u (4096 - check_size)` check + `base_diff + va`.
/// - `LoopVpn`: loop-carried 1-entry cache (`v1 self_loop` or `v2` `LoopPage`
///   slot); `page_va` starts at `PAGE_BASE_SENTINEL` (`0x800`, bit 11 = 1).
///   For power-of-2 `check_size ∈ {1, 2, 4, 8, 16}`: 3-insn fast path
///   `(va & (!0xfff | (check_size - 1))) != cached_page` (`and + cmp + b.ne`) + `add`!
///   For non-power-of-2 or `> 16` sizes: 4-insn fast path
///   `((va - cached_page) | (cached_page << 52)) >u (4096 - check_size)` + `add`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_sw_dtlb_cached_translate(
    pos: &mut FuncCursor<'_>,
    va: Value,
    check_size: u64,
    is_write: bool,
    cache: &mut SwDirCache,
    ctx_ptr: Value,
    mem0_ptr: Value,
    mem0_safe_limit: Value,
    mem0_page_excl: Value,
    tlb_ptr: Value,
    is_mem32: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    match *cache {
        SwDirCache::Disabled => emit_sw_dtlb_translate(
            pos,
            va,
            check_size,
            false,
            mem0_ptr,
            mem0_safe_limit,
            tlb_ptr,
            is_mem32,
            x_ptr,
            cur_jl,
            op_k,
            live_flags,
            flags_repr,
            promoted,
            shared_hb,
            trusted_mem,
        ),
        SwDirCache::ColdInit => {
            let vpn = pos.ins().ushr_imm_u(va, 12);
            let page_va = pos.ins().band_imm_s(va, !0xfffi64);
            let straddle_fail = if check_size > 1 {
                let off = pos.ins().band_imm_s(va, 0xfff);
                Some(pos.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    off,
                    (4096 - check_size) as i64,
                ))
            } else {
                None
            };
            let base_diff = emit_sw_dtlb_page_refill(
                pos,
                va,
                vpn,
                page_va,
                straddle_fail,
                mem0_ptr,
                mem0_page_excl,
                tlb_ptr,
                is_mem32,
                x_ptr,
                cur_jl,
                op_k,
                live_flags,
                flags_repr,
                promoted,
                shared_hb,
                trusted_mem,
            )?;
            *cache = SwDirCache::PageBase { page_va, base_diff };
            Ok(pos.ins().iadd(base_diff, va))
        }
        SwDirCache::PageBase {
            page_va: cached_page_va,
            base_diff: cached_base_diff,
        } => {
            let hit_blk = pos.func.dfg.make_block();
            let cur_page_va = pos.func.dfg.append_block_param(hit_blk, types::I64);
            let cur_base_diff = pos.func.dfg.append_block_param(hit_blk, types::I64);
            let miss_blk = pos.func.dfg.make_block();
            pos.func.layout.append_block(hit_blk);
            pos.func.layout.append_block(miss_blk);
            pos.func.layout.set_cold(miss_blk);

            let delta = pos.ins().isub(va, cached_page_va);
            let miss = pos.ins().icmp_imm_s(
                IntCC::UnsignedGreaterThan,
                delta,
                (4096 - check_size) as i64,
            );
            pos.ins().brif(
                miss,
                miss_blk,
                &[],
                hit_blk,
                &[cached_page_va.into(), cached_base_diff.into()],
            );

            pos.goto_bottom(miss_blk);
            let vpn = pos.ins().ushr_imm_u(va, 12);
            let new_page_va = pos.ins().band_imm_s(va, !0xfffi64);
            let straddle_fail = if check_size > 1 {
                let off = pos.ins().band_imm_s(va, 0xfff);
                Some(pos.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    off,
                    (4096 - check_size) as i64,
                ))
            } else {
                None
            };
            let new_base_diff = emit_sw_dtlb_page_refill(
                pos,
                va,
                vpn,
                new_page_va,
                straddle_fail,
                mem0_ptr,
                mem0_page_excl,
                tlb_ptr,
                is_mem32,
                x_ptr,
                cur_jl,
                op_k,
                live_flags,
                flags_repr,
                promoted,
                shared_hb,
                trusted_mem,
            )?;
            pos.ins()
                .jump(hit_blk, &[new_page_va.into(), new_base_diff.into()]);

            pos.goto_bottom(hit_blk);
            *cache = SwDirCache::PageBase {
                page_va: cur_page_va,
                base_diff: cur_base_diff,
            };
            Ok(pos.ins().iadd(cur_base_diff, va))
        }
        SwDirCache::LoopVpn {
            page_va: cached_page,
            base_diff: cached_base_diff,
        } => {
            let hit_blk = pos.func.dfg.make_block();
            let cur_page_va = pos.func.dfg.append_block_param(hit_blk, types::I64);
            let cur_base_diff = pos.func.dfg.append_block_param(hit_blk, types::I64);
            let miss_blk = pos.func.dfg.make_block();
            pos.func.layout.append_block(hit_blk);
            pos.func.layout.append_block(miss_blk);
            pos.func.layout.set_cold(miss_blk);

            // Fast path:
            // - For power-of-2 `check_size ∈ {1, 2, 4, 8, 16}`:
            //   `mask = !0xfff | (check_size - 1)` is a single-cycle ARM64 logical
            //   immediate with bit 11 = 0, so `PAGE_BASE_SENTINEL` (`0x800`) can
            //   never match and any aligned access on `cached_page` cannot straddle:
            //     `and tmp, va, #mask; cmp tmp, cached_page; b.ne miss_blk` (3 insns!)
            //   Unaligned accesses safely take `miss_blk` (checking straddle).
            // - For non-power-of-2 or `> 16` sizes (e.g. 32B `LDP Q0, Q1`):
            //   `cached_page << 52` is `0` for valid 4 KiB-aligned page bases and
            //   `1 << 63` for `PAGE_BASE_SENTINEL`, so
            //   `((va - cached_page) | (cached_page << 52)) >u (4096 - check_size)`
            //   never false-hits on sentinel or straddle (4 ARM64 insns!).
            let miss = if check_size.is_power_of_two() && check_size <= 16 {
                let mask = (!0xfffu64 | (check_size - 1)) as i64;
                let masked = pos.ins().band_imm_s(va, mask);
                pos.ins().icmp(IntCC::NotEqual, masked, cached_page)
            } else {
                let delta = pos.ins().isub(va, cached_page);
                let sentinel_hi = pos.ins().ishl_imm_u(cached_page, 52);
                let chk = pos.ins().bor(delta, sentinel_hi);
                pos.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    chk,
                    (4096 - check_size) as i64,
                )
            };
            pos.ins().brif(
                miss,
                miss_blk,
                &[],
                hit_blk,
                &[cached_page.into(), cached_base_diff.into()],
            );

            pos.goto_bottom(miss_blk);
            // Load SW D-TLB metadata strictly inside the cold `miss_blk` so
            // `mem0_ptr`/`mem0_page_excl`/`tlb_ptr` do NOT occupy live registers
            // across the hot loop body!
            let cold_mem0_ptr = pos
                .ins()
                .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_PTR_OFF);
            let cold_safe_limit = pos
                .ins()
                .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_SAFE_LIMIT_OFF);
            let k4079 = pos.ins().iconst(types::I64, 4079);
            let has_4k = pos.ins().icmp_imm_s(
                IntCC::UnsignedGreaterThanOrEqual,
                cold_safe_limit,
                4080,
            );
            let sub4079 = pos.ins().isub(cold_safe_limit, k4079);
            let zero64 = pos.ins().iconst(types::I64, 0);
            let cold_page_excl = pos.ins().select(has_4k, sub4079, zero64);
            let cold_tlb_ptr = pos.ins().load(
                types::I64,
                trusted_mem,
                ctx_ptr,
                if is_write {
                    CTX_TLB_W_PTR_OFF
                } else {
                    CTX_TLB_R_PTR_OFF
                },
            );
            let vpn = pos.ins().ushr_imm_u(va, 12);
            let page_va = pos.ins().band_imm_s(va, !0xfffi64);
            let straddle_fail = if check_size > 1 {
                let off = pos.ins().band_imm_s(va, 0xfff);
                Some(pos.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    off,
                    (4096 - check_size) as i64,
                ))
            } else {
                None
            };
            let new_base_diff = emit_sw_dtlb_page_refill(
                pos,
                va,
                vpn,
                page_va,
                straddle_fail,
                cold_mem0_ptr,
                cold_page_excl,
                cold_tlb_ptr,
                is_mem32,
                x_ptr,
                cur_jl,
                op_k,
                live_flags,
                flags_repr,
                promoted,
                shared_hb,
                trusted_mem,
            )?;
            pos.ins()
                .jump(hit_blk, &[page_va.into(), new_base_diff.into()]);

            pos.goto_bottom(hit_blk);
            *cache = SwDirCache::LoopVpn {
                page_va: cur_page_va,
                base_diff: cur_base_diff,
            };
            Ok(pos.ins().iadd(cur_base_diff, va))
        }
    }
}

/// Inner SW D-TLB translation dispatcher for uncoalesced accesses and coalesced
/// span leaders (choosing `sw_same_base`, `LoopVpn`, or direct `emit_sw_dtlb_translate`).
#[allow(clippy::too_many_arguments)]
fn emit_sw_dtlb_access_uncoalesced(
    pos: &mut FuncCursor<'_>,
    base_ir_val: Option<u16>,
    va: Value,
    check_size: u64,
    is_write: bool,
    page_cache: &mut PageCacheState,
    ctx_ptr: Value,
    mem0_ptr: Value,
    mem0_safe_limit: Value,
    mem0_page_excl: Value,
    tlb_ptr: Value,
    is_mem32: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    if let Some(base_id) = base_ir_val {
        let key = (is_write, base_id);
        if let Some(pos_idx) = page_cache.sw_same_base.iter().position(|&(k, _)| k == key) {
            let cache = &mut page_cache.sw_same_base[pos_idx].1;
            return emit_sw_dtlb_cached_translate(
                pos,
                va,
                check_size,
                is_write,
                cache,
                ctx_ptr,
                mem0_ptr,
                mem0_safe_limit,
                mem0_page_excl,
                tlb_ptr,
                is_mem32,
                x_ptr,
                cur_jl,
                op_k,
                live_flags,
                flags_repr,
                promoted,
                shared_hb,
                trusted_mem,
            );
        }
    }
    let cache = if is_write {
        &mut page_cache.sw_w_cache
    } else {
        &mut page_cache.sw_r_cache
    };
    emit_sw_dtlb_cached_translate(
        pos,
        va,
        check_size,
        is_write,
        cache,
        ctx_ptr,
        mem0_ptr,
        mem0_safe_limit,
        mem0_page_excl,
        tlb_ptr,
        is_mem32,
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )
}

/// Loop-cached dual-base Software D-TLB span translation for `v2` looping
/// `GuardPlan::Coalesced` leaders matching an active `LoopPage` slot:
/// - **Fast path (same verified 4 KiB page, ZERO D-TLB loads)**:
///   `((va_lo - cached_page) | (cached_page << 52)) <=u (4096 - span)`
///   passes `(cached_base_diff + va_lo, cached_base_diff + va_lo, 4096)`
///   directly to `fast_blk` while preserving `(cached_page, cached_base_diff)`.
/// - **Cold miss path** (loads `mem0_ptr`/`mem0_safe_limit`/`tlb_ptr` lazily
///   from `ctx_ptr` so zero extra GPRs are pinned across the hot loop):
///   runs `emit_sw_dtlb_coalesced_translate` (handling both single-page refill
///   and non-contiguous 2-page straddles!). Updates `(cached_page, cached_base_diff)`
///   strictly when `!straddle` (`rem_miss == 4096`) AND the full 4 KiB page fits
///   in `mem0` (`page0_host_off <u cold_page_excl`), otherwise preserves the
///   previous `(cached_page, cached_base_diff)`.
#[allow(clippy::too_many_arguments)]
fn emit_sw_dtlb_coalesced_loop_cached(
    pos: &mut FuncCursor<'_>,
    va_lo: Value,
    span: u64,
    req_align: u8,
    member_aligned: bool,
    is_write: bool,
    cached_page: Value,
    cached_base_diff: Value,
    ctx_ptr: Value,
    is_mem32: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(Value, Value, Value, Value, Value), WireError> {
    let fast_blk = pos.func.dfg.make_block();
    let p0_param = pos.func.dfg.append_block_param(fast_blk, types::I64);
    let p1_param = pos.func.dfg.append_block_param(fast_blk, types::I64);
    let rem_param = pos.func.dfg.append_block_param(fast_blk, types::I64);
    let new_page_param = pos.func.dfg.append_block_param(fast_blk, types::I64);
    let new_diff_param = pos.func.dfg.append_block_param(fast_blk, types::I64);
    let miss_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(fast_blk);
    pos.func.layout.append_block(miss_blk);
    pos.func.layout.set_cold(miss_blk);

    let delta = pos.ins().isub(va_lo, cached_page);
    let sentinel_hi = pos.ins().ishl_imm_u(cached_page, 52);
    let chk = pos.ins().bor(delta, sentinel_hi);
    let miss = pos.ins().icmp_imm_s(
        IntCC::UnsignedGreaterThan,
        chk,
        (4096 - span) as i64,
    );
    let fast_ptr = pos.ins().iadd(cached_base_diff, va_lo);
    let k4096 = pos.ins().iconst(types::I64, 4096);
    pos.ins().brif(
        miss,
        miss_blk,
        &[],
        fast_blk,
        &[
            fast_ptr.into(),
            fast_ptr.into(),
            k4096.into(),
            cached_page.into(),
            cached_base_diff.into(),
        ],
    );

    pos.goto_bottom(miss_blk);
    let cold_mem0_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_PTR_OFF);
    let cold_safe_limit = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_MEM0_SAFE_LIMIT_OFF);
    let cold_tlb_ptr = pos.ins().load(
        types::I64,
        trusted_mem,
        ctx_ptr,
        if is_write {
            CTX_TLB_W_PTR_OFF
        } else {
            CTX_TLB_R_PTR_OFF
        },
    );
    let (p0_miss, p1_miss, rem_miss) = emit_sw_dtlb_coalesced_translate(
        pos,
        va_lo,
        span,
        req_align,
        member_aligned,
        is_write,
        ctx_ptr,
        cold_mem0_ptr,
        cold_safe_limit,
        cold_tlb_ptr,
        is_mem32,
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )?;

    let k4079 = pos.ins().iconst(types::I64, 4079);
    let has_4k = pos
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, cold_safe_limit, 4080);
    let sub4079 = pos.ins().isub(cold_safe_limit, k4079);
    let zero64 = pos.ins().iconst(types::I64, 0);
    let cold_page_excl = pos.ins().select(has_4k, sub4079, zero64);

    let is_single = pos.ins().icmp_imm_s(IntCC::Equal, rem_miss, 4096);
    let va_page_off = pos.ins().band_imm_s(va_lo, 0xfff);
    let host_off = pos.ins().isub(p0_miss, cold_mem0_ptr);
    let no_underflow = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, host_off, va_page_off);
    let page0_host_off = pos.ins().isub(host_off, va_page_off);
    let page_in_bounds = pos
        .ins()
        .icmp(IntCC::UnsignedLessThan, page0_host_off, cold_page_excl);
    let c0 = pos.ins().band(is_single, no_underflow);
    let can_cache = pos.ins().band(c0, page_in_bounds);

    let cand_page = pos.ins().band_imm_s(va_lo, !0xfffi64);
    let cand_diff = pos.ins().isub(p0_miss, va_lo);
    let upd_page = pos.ins().select(can_cache, cand_page, cached_page);
    let upd_diff = pos.ins().select(can_cache, cand_diff, cached_base_diff);
    pos.ins().jump(
        fast_blk,
        &[
            p0_miss.into(),
            p1_miss.into(),
            rem_miss.into(),
            upd_page.into(),
            upd_diff.into(),
        ],
    );

    pos.goto_bottom(fast_blk);
    Ok((
        p0_param,
        p1_param,
        rem_param,
        new_page_param,
        new_diff_param,
    ))
}

/// Unified SW D-TLB address translation for normal (`MemLoad`/`MemStore`/
/// `MemLoadV`/`MemStoreV`) ops:
/// 1. `ivPlan` zero-check `base_diff + va` (`v1 self_loop` constant-stride)
/// 2. Straight-line same-base `(base_inst, is_write)` dual-base span coalescing
///    (`GuardPlan`): leader translates `[va_lo, va_lo + span)` once (with fast
///    `LoopPage` hit check inside `v2` loops and cold 2-page straddle support
///    even across non-contiguous `mem0` frames); followers select
///    `select(delta < rem_in_p0, p0_base, p1_base) + delta` with zero branches
/// 3. `v2` intra-region loop-carried 2-slot `LoopPage` (`(is_write, is_sp_fp)`)
/// 4. Intra-member same-base `(is_write, base_ir_val)` page cache (`v2` regions
///    & straight-line `v1` blocks, >= 2 uncoalesced sites per base)
/// 5. Loop-carried `LoopVpn` cache (`v1 self_loop` non-constant-stride)
/// 6. Direct `emit_sw_dtlb_translate` (count-1 unrelated bases: 0 thrashing!)
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_sw_dtlb_access(
    pos: &mut FuncCursor<'_>,
    inst_i: usize,
    wi_a: u16,
    check_size: u64,
    is_write: bool,
    insts: &[WireInst],
    vals: &mut [Option<Value>],
    const_vals: &[Option<u64>],
    bool_vals: &[Option<Value>],
    affine_vals: &[Option<(u16, i64)>],
    affine: &[(u16, i64)],
    guard_plans: &[GuardPlan],
    sw_coalesced_bases: &mut [Option<(Value, Value, Value)>],
    page_cache: &mut PageCacheState,
    ctx_ptr: Value,
    mem0_ptr: Value,
    mem0_safe_limit: Value,
    mem0_page_excl: Value,
    tlb_ptr: Value,
    is_mem32: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    if let Some(site_idx) = page_cache.iv_sw_site(inst_i) {
        let va = materialize_val_ty(
            pos,
            insts,
            vals,
            const_vals,
            bool_vals,
            affine_vals,
            inst_i,
            wi_a,
            types::I64,
        )?;
        return Ok(pos.ins().iadd(page_cache.iv_sw_diffs[site_idx], va));
    }

    let select_dual_base = |pos: &mut FuncCursor<'_>,
                            p0_base: Value,
                            p1_base: Value,
                            rem_in_p0: Value,
                            delta: i64|
     -> Value {
        if delta == 0 {
            p0_base
        } else {
            let in_p0 = pos
                .ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThan, rem_in_p0, delta);
            let base = pos.ins().select(in_p0, p0_base, p1_base);
            pos.ins().iadd_imm_s(base, delta)
        }
    };

    let loop_slot_idx = if page_cache.region_sw_loop_active {
        let want = SwLoopSlotKey {
            is_write,
            is_sp_fp: is_sp_fp_base(insts, affine, wi_a),
        };
        page_cache
            .region_sw_loop
            .iter()
            .position(|s| s.is_some_and(|slot| slot.key == want))
    } else {
        None
    };

    let plan = guard_plans.get(inst_i).copied().unwrap_or(GuardPlan::Normal);
    match plan {
        GuardPlan::Skip { leader } => {
            let (p0_base, p1_base, rem_in_p0) =
                sw_coalesced_bases[leader].ok_or(WireError::TypeMismatch {
                    inst: inst_i,
                    expected: "coalesced_base",
                })?;
            let leader_min_off = match guard_plans[leader] {
                GuardPlan::Coalesced { min_off, .. } => min_off,
                _ => {
                    return Err(WireError::TypeMismatch {
                        inst: inst_i,
                        expected: "coalesced_leader",
                    });
                }
            };
            let cur_off = affine[wi_a as usize].1;
            let delta = cur_off.wrapping_sub(leader_min_off);
            return Ok(select_dual_base(pos, p0_base, p1_base, rem_in_p0, delta));
        }
        GuardPlan::Coalesced {
            base_inst,
            min_off,
            span,
            req_align,
            member_aligned,
            ..
        } => {
            let cur_off = affine[wi_a as usize].1;
            let va_lo = if min_off == 0 {
                materialize_val_ty(
                    pos,
                    insts,
                    vals,
                    const_vals,
                    bool_vals,
                    affine_vals,
                    inst_i,
                    base_inst,
                    types::I64,
                )?
            } else if min_off == cur_off {
                materialize_val_ty(
                    pos,
                    insts,
                    vals,
                    const_vals,
                    bool_vals,
                    affine_vals,
                    inst_i,
                    wi_a,
                    types::I64,
                )?
            } else {
                let base_val = materialize_val_ty(
                    pos,
                    insts,
                    vals,
                    const_vals,
                    bool_vals,
                    affine_vals,
                    inst_i,
                    base_inst,
                    types::I64,
                )?;
                pos.ins().iadd_imm_s(base_val, min_off)
            };
            let (p0_base, p1_base, rem_in_p0) = if let Some(slot_idx) = loop_slot_idx {
                let slot = page_cache.region_sw_loop[slot_idx].unwrap();
                let (p0, p1, rem, upd_page, upd_diff) = emit_sw_dtlb_coalesced_loop_cached(
                    pos,
                    va_lo,
                    span,
                    req_align,
                    member_aligned,
                    is_write,
                    slot.page_va,
                    slot.base_diff,
                    ctx_ptr,
                    is_mem32,
                    x_ptr,
                    cur_jl,
                    op_k,
                    live_flags,
                    flags_repr,
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?;
                if let Some(ref mut s) = page_cache.region_sw_loop[slot_idx] {
                    s.page_va = upd_page;
                    s.base_diff = upd_diff;
                }
                (p0, p1, rem)
            } else {
                emit_sw_dtlb_coalesced_translate(
                    pos,
                    va_lo,
                    span,
                    req_align,
                    member_aligned,
                    is_write,
                    ctx_ptr,
                    mem0_ptr,
                    mem0_safe_limit,
                    tlb_ptr,
                    is_mem32,
                    x_ptr,
                    cur_jl,
                    op_k,
                    live_flags,
                    flags_repr,
                    promoted,
                    shared_hb,
                    trusted_mem,
                )?
            };
            sw_coalesced_bases[inst_i] = Some((p0_base, p1_base, rem_in_p0));
            let delta = cur_off.wrapping_sub(min_off);
            return Ok(select_dual_base(pos, p0_base, p1_base, rem_in_p0, delta));
        }
        GuardPlan::Normal => {}
    }

    let va = materialize_val_ty(
        pos,
        insts,
        vals,
        const_vals,
        bool_vals,
        affine_vals,
        inst_i,
        wi_a,
        types::I64,
    )?;

    if let Some(slot_idx) = loop_slot_idx {
        let slot = page_cache.region_sw_loop[slot_idx].unwrap();
        let mut cache = SwDirCache::LoopVpn {
            page_va: slot.page_va,
            base_diff: slot.base_diff,
        };
        let host_ptr = emit_sw_dtlb_cached_translate(
            pos,
            va,
            check_size,
            is_write,
            &mut cache,
            ctx_ptr,
            mem0_ptr,
            mem0_safe_limit,
            mem0_page_excl,
            tlb_ptr,
            is_mem32,
            x_ptr,
            cur_jl,
            op_k,
            live_flags,
            flags_repr,
            promoted,
            shared_hb,
            trusted_mem,
        )?;
        if let (SwDirCache::LoopVpn { page_va, base_diff }, Some(s)) =
            (cache, &mut page_cache.region_sw_loop[slot_idx])
        {
            s.page_va = page_va;
            s.base_diff = base_diff;
        }
        return Ok(host_ptr);
    }

    let base_ir_val = affine.get(wi_a as usize).map(|&(b, _)| b);
    emit_sw_dtlb_access_uncoalesced(
        pos,
        base_ir_val,
        va,
        check_size,
        is_write,
        page_cache,
        ctx_ptr,
        mem0_ptr,
        mem0_safe_limit,
        mem0_page_excl,
        tlb_ptr,
        is_mem32,
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )
}

/// Naturally-aligned + `hw_perm` guard for LSE atomic instructions, with cold
/// SW D-TLB fallback on `hw_perm` miss (misaligned addresses always hand back).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_aligned_hw_perm_guard(
    pos: &mut FuncCursor<'_>,
    va: Value,
    size: u64,
    req_mask: i64,
    full_hw_perm: bool,
    va_limit_is_4gib: bool,
    ctx_ptr: Value,
    gva_ptr: Value,
    perm_ptr: Value,
    va_limit: Value,
    is_mem32: bool,
    inline_cold_sw_probe: bool,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<Value, WireError> {
    let sw = ColdSwFallback {
        ctx_ptr,
        gva_ptr,
        is_mem32,
        want_hw_hit_flag: false,
        full_page: false,
        inline_probe: inline_cold_sw_probe,
        loop_page_va: None,
    };
    if full_hw_perm {
        let va32 = pos.ins().ireduce(types::I32, va);
        let vpn32 = pos.ins().ushr_imm_u(va32, 12);
        let vpn = pos.ins().uextend(types::I64, vpn32);
        let perm_addr = pos.ins().iadd(perm_ptr, vpn);
        let p8 = pos.ins().uload8(types::I32, trusted_mem, perm_addr, 0);
        let xored = pos.ins().bxor_imm_s(p8, req_mask);
        let perm_fail = pos.ins().band_imm_s(xored, req_mask);
        let fail_nz = if va_limit_is_4gib {
            // Aligned `va < 4 GiB` mathematically implies `va + size <= 4 GiB`,
            // so `end_va` is omitted completely!
            let pf64 = pos.ins().uextend(types::I64, perm_fail);
            let va_hi = pos.ins().ushr_imm_u(va, 32);
            let mut fail64 = pos.ins().bor(pf64, va_hi);
            if size > 1 {
                let mis = pos.ins().band_imm_s(va, (size - 1) as i64);
                fail64 = pos.ins().bor(fail64, mis);
            }
            fail64
        } else {
            let end_va = if size > 1 {
                pos.ins().bor_imm_s(va, (size - 1) as i64)
            } else {
                va
            };
            let oob = pos
                .ins()
                .icmp(IntCC::UnsignedGreaterThanOrEqual, end_va, va_limit);
            let oob32 = pos.ins().uextend(types::I32, oob);
            let mut fail32 = pos.ins().bor(perm_fail, oob32);
            if size > 1 {
                let mis = pos.ins().band_imm_s(va32, (size - 1) as i64);
                fail32 = pos.ins().bor(fail32, mis);
            }
            fail32
        };
        let ok_blk = pos.func.dfg.make_block();
        let eff_base = pos.func.dfg.append_block_param(ok_blk, types::I64);
        let cold_sw_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(ok_blk);
        pos.func.layout.append_block(cold_sw_blk);
        pos.func.layout.set_cold(cold_sw_blk);
        pos.ins()
            .brif(fail_nz, cold_sw_blk, &[], ok_blk, &[gva_ptr.into()]);

        pos.goto_bottom(cold_sw_blk);
        emit_cold_sw_dtlb_fallback(
            pos,
            va,
            size,
            req_mask,
            true,
            sw,
            ok_blk,
            x_ptr,
            cur_jl,
            op_k,
            live_flags,
            flags_repr,
            promoted,
            shared_hb,
            trusted_mem,
        )?;

        pos.goto_bottom(ok_blk);
        return Ok(eff_base);
    }

    // For power-of-2 sizes (1/2/4/8), whenever `va` is naturally aligned
    // (`va & (size - 1) == 0`), `va | (size - 1)` equals the exact inclusive
    // last byte `va + size - 1` without overflow, and the access cannot cross
    // a 4 KiB page boundary. Misaligned or out-of-bounds addresses hand back
    // safely before touching guest memory.
    let end_va = if size > 1 {
        pos.ins().bor_imm_s(va, (size - 1) as i64)
    } else {
        va
    };
    let in_limit = pos.ins().icmp(IntCC::UnsignedLessThan, end_va, va_limit);
    let ok1 = if size > 1 {
        let mis = pos.ins().band_imm_s(va, (size - 1) as i64);
        let aligned = pos.ins().icmp_imm_s(IntCC::Equal, mis, 0);
        pos.ins().band(in_limit, aligned)
    } else {
        in_limit
    };

    let (eff_base_opt, _) = emit_perm_check_and_handback(
        pos,
        va,
        size,
        ok1,
        req_mask,
        true,
        perm_ptr,
        Some(sw),
        x_ptr,
        cur_jl,
        op_k,
        live_flags,
        flags_repr,
        promoted,
        shared_hb,
        trusted_mem,
    )?;
    Ok(eff_base_opt.expect("ColdSwFallback returns eff_base"))
}

