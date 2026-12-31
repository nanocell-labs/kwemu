// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Exit, handback, indirect-dispatch, RAS/PIC/native_xfer, and region control-flow state machines.

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::immediates::Imm64;
use cranelift_codegen::ir::{
    BlockArg, ExternalName, Function, GlobalValue, GlobalValueData, InstBuilder, MemFlagsData,
    SigRef, UserExternalName, Value, types,
};
use std::collections::HashMap;

use crate::abi::{
    CODE_DONE, CODE_DONE_STOP, CODE_SYSCALL, CTX_BLOCK_OP_TGEN_OFF, CTX_CPU_PTR_OFF,
    CTX_CUR_FN_OFF, CTX_CUR_PTR_OFF, CTX_CUR_SLOT_PTR_OFF, CTX_NATIVE_XFER_PTR_OFF,
    CTX_PENDING_LINK_OFF, CTX_RAS_DEPTH_OFF, CTX_RAS_OFF, CTX_RAS_TOP_OFF,
    CTX_SYSCALL_FAST_FN_OFF, CTX_TLB_X_PTR_OFF, CTX_XTLB_SET_MASK_OFF, CTX_XTLB_STRIDE_GEN_OFF,
    NATIVE_XFER_SET_MASK, SLOT_NZCV_OFF, SLOT_PC_OFF, SLOT_V0_OFF, TL_ENTRY_NINSN_OFF,
    TL_SLOT_WORD_OFF, TL_TARGET_FN_OFF, TL_TARGET_PC_OFF,
};
use crate::arena::{PC_REL_RELOC_NS, TAIL_LINK_RELOC_NS, TailLinkBump, TailLinkRef};
use crate::builder::emit_pack_nzcv;
use crate::plan::{
    LazyFlag, MAX_SW_LOOP_SLOTS, PageCacheState, PassthroughRegs, PromotedPlan, PromotedState,
    RegionPageParams, RegionSwLoopSlot, SmallBlockArgs, SmallSlotList, SwLoopSlotKey,
    is_passthrough_x,
};
use crate::wire::{DecodedMemberV2, NO_VAL, WireError};

/// Reusable scratch buffers for `PcRelEmitter::Relocatable` (retained in `BuilderScratch`).
#[derive(Default)]
pub(crate) struct PcRelScratch {
    pub(crate) deltas: Vec<u64>,
    pub(crate) dedup: HashMap<u64, GlobalValue>,
}

/// Emits guest PC values either directly as immediate `iconst` (`Direct`) or as
/// deduplicated `PC_REL_RELOC_NS` symbolic relocations (`Relocatable`) so the
/// compiled machine code can be rebased to any ASLR `new_pc_base` with matching
/// page offset (`(new_pc_base & 0xfff) == (pc_base & 0xfff)`).
pub(crate) enum PcRelEmitter<'a> {
    Direct {
        pc_base: u64,
    },
    Relocatable {
        pc_base: u64,
        scratch: &'a mut PcRelScratch,
    },
}

impl<'a> PcRelEmitter<'a> {
    pub(crate) fn new(pc_base: u64, relocatable: bool, scratch: &'a mut PcRelScratch) -> Self {
        if relocatable {
            scratch.deltas.clear();
            scratch.dedup.clear();
            Self::Relocatable { pc_base, scratch }
        } else {
            Self::Direct { pc_base }
        }
    }

    #[inline]
    pub(crate) fn pc_base(&self) -> u64 {
        match *self {
            Self::Direct { pc_base } | Self::Relocatable { pc_base, .. } => pc_base,
        }
    }

    pub(crate) fn emit_pc_delta(&mut self, pos: &mut FuncCursor<'_>, delta: u64) -> Value {
        match self {
            Self::Direct { pc_base } => {
                pos.ins().iconst(types::I64, pc_base.wrapping_add(delta) as i64)
            }
            Self::Relocatable { scratch, .. } => {
                let gv = if let Some(&gv) = scratch.dedup.get(&delta) {
                    gv
                } else {
                    let idx = scratch.deltas.len() as u32;
                    scratch.deltas.push(delta);
                    let name_ref = pos
                        .func
                        .declare_imported_user_function(UserExternalName::new(PC_REL_RELOC_NS, idx));
                    let gv = pos.func.create_global_value(GlobalValueData::Symbol {
                        name: ExternalName::user(name_ref),
                        offset: Imm64::new(0),
                        colocated: false,
                        tls: false,
                    });
                    scratch.dedup.insert(delta, gv);
                    gv
                };
                pos.ins().symbol_value(types::I64, gv)
            }
        }
    }

    #[inline]
    pub(crate) fn emit_pc_va(&mut self, pos: &mut FuncCursor<'_>, va: u64) -> Value {
        let delta = va.wrapping_sub(self.pc_base());
        self.emit_pc_delta(pos, delta)
    }

    pub(crate) fn copy_deltas_into(&self, out: &mut Vec<u64>) {
        out.clear();
        if let Self::Relocatable { scratch, .. } = self {
            out.extend_from_slice(&scratch.deltas);
        }
    }
}

pub(crate) type TrampolineEntry = (
    cranelift_codegen::ir::Block,
    Value,
    Value,
    [Option<Value>; 36],
    [Option<Value>; 32],
    RegionPageParams,
    Option<Value>,
);


#[derive(Default)]
pub(crate) struct RegionTrampolines {
    pub(crate) checked: Vec<Option<TrampolineEntry>>,
    pub(crate) fwd: Vec<Option<TrampolineEntry>>,
    pub(crate) use_sp_cache: bool,
    pub(crate) use_fp_cache: bool,
    pub(crate) sw_loop_keys: [Option<SwLoopSlotKey>; MAX_SW_LOOP_SLOTS],
    pub(crate) n_sw_loop_slots: usize,
    pub(crate) in_loop_mask: u32,
    pub(crate) track_checked_mask: bool,
}

impl RegionTrampolines {
    pub(crate) fn reset(
        &mut self,
        n_members: usize,
        use_sp_cache: bool,
        use_fp_cache: bool,
        sw_loop_keys: [Option<SwLoopSlotKey>; MAX_SW_LOOP_SLOTS],
        in_loop_mask: u32,
        track_checked_mask: bool,
    ) {
        self.checked.clear();
        self.checked.resize(n_members, None);
        self.fwd.clear();
        self.fwd.resize(n_members, None);
        self.use_sp_cache = use_sp_cache;
        self.use_fp_cache = use_fp_cache;
        self.sw_loop_keys = sw_loop_keys;
        self.n_sw_loop_slots = sw_loop_keys.iter().filter(|k| k.is_some()).count();
        self.in_loop_mask = in_loop_mask;
        self.track_checked_mask = track_checked_mask;
    }

    #[inline]
    pub(crate) fn member_has_sw_loop(&self, idx: usize) -> bool {
        self.n_sw_loop_slots > 0 && idx < 32 && (self.in_loop_mask & (1u32 << idx)) != 0
    }

    pub(crate) fn append_page_params(
        &self,
        func: &mut Function,
        blk: cranelift_codegen::ir::Block,
        include_sw_loop: bool,
    ) -> RegionPageParams {
        let sp = if self.use_sp_cache {
            Some(func.dfg.append_block_param(blk, types::I64))
        } else {
            None
        };
        let fp = if self.use_fp_cache {
            Some(func.dfg.append_block_param(blk, types::I64))
        } else {
            None
        };
        let mut sw_loop = [None; MAX_SW_LOOP_SLOTS];
        if include_sw_loop {
            for (idx, key_opt) in self.sw_loop_keys.into_iter().enumerate() {
                if let Some(key) = key_opt {
                    let page_va = func.dfg.append_block_param(blk, types::I64);
                    let base_diff = func.dfg.append_block_param(blk, types::I64);
                    sw_loop[idx] = Some(RegionSwLoopSlot {
                        key,
                        page_va,
                        base_diff,
                    });
                }
            }
        }
        RegionPageParams {
            vpns: [sp, fp],
            sw_loop,
        }
    }

    pub(crate) fn append_mask_param(
        &self,
        func: &mut Function,
        blk: cranelift_codegen::ir::Block,
    ) -> Option<Value> {
        if self.track_checked_mask {
            Some(func.dfg.append_block_param(blk, types::I32))
        } else {
            None
        }
    }

    fn make_trampoline_entry(
        &self,
        func: &mut Function,
        plan: &PromotedPlan,
        idx: usize,
    ) -> TrampolineEntry {
        let blk = func.dfg.make_block();
        let jl = func.dfg.append_block_param(blk, types::I64);
        let prev_cur = func.dfg.append_block_param(blk, types::I64);
        let (px, pv_reg) = plan.append_block_params(func, blk);
        let pv = self.append_page_params(func, blk, self.member_has_sw_loop(idx));
        let mask = self.append_mask_param(func, blk);
        (blk, jl, prev_cur, px, pv_reg, pv, mask)
    }

    pub(crate) fn get_or_create_checked(
        &mut self,
        func: &mut Function,
        plan: &PromotedPlan,
        idx: usize,
    ) -> cranelift_codegen::ir::Block {
        if let Some((blk, ..)) = self.checked[idx] {
            return blk;
        }
        let entry = self.make_trampoline_entry(func, plan, idx);
        let blk = entry.0;
        self.checked[idx] = Some(entry);
        blk
    }

    pub(crate) fn get_or_create_fwd(
        &mut self,
        func: &mut Function,
        plan: &PromotedPlan,
        idx: usize,
    ) -> cranelift_codegen::ir::Block {
        if let Some((blk, ..)) = self.fwd[idx] {
            return blk;
        }
        let entry = self.make_trampoline_entry(func, plan, idx);
        let blk = entry.0;
        self.fwd[idx] = Some(entry);
        blk
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SharedIndirectRef {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) has_link_param: bool,
    pub(crate) has_sw_loop_params: bool,
}

pub(crate) struct RegionMemberFlow<'a> {
    pub(crate) member_idx: usize,
    pub(crate) ro_sealed: bool,
    pub(crate) checked_mask: Option<Value>,
    pub(crate) member_bodies: &'a [cranelift_codegen::ir::Block],
    pub(crate) member_start_pcs: &'a [u64],
    pub(crate) member_n_insns: &'a [u16],
    pub(crate) in_region_ret_targets: &'a [usize],
    pub(crate) fwd_unchecked_mask: u32,
    pub(crate) trampolines: &'a mut RegionTrampolines,
    pub(crate) pc_to_member: &'a HashMap<u64, usize>,
    pub(crate) shared_indirect: Option<SharedIndirectRef>,
}

pub(crate) struct MemberFlow<'a> {
    pub(crate) pc_base: u64,
    pub(crate) start_pc: u64,
    pub(crate) end_pc: u64,
    pub(crate) n_insn: u16,
    pub(crate) no_budget: bool,
    pub(crate) partial_handback: bool,
    pub(crate) handback_op: u16,
    pub(crate) fp_exact: bool,
    pub(crate) v1_ro_sealed: bool,
    pub(crate) region: Option<RegionMemberFlow<'a>>,
    pub(crate) v1_loop_head: Option<cranelift_codegen::ir::Block>,
    pub(crate) v1_irqp_ptr: Option<Value>,
}

/// Emit a cold-path store `*ctx.cur_ptr = -1` guarded by `cur_ptr != 0` for
/// `v1` single blocks / `self_loop`s so `jitcore.zig::lastBlock(cpu)` resolves
/// `pool(cpu)[cur_slot].members[0]` after any `v2 -> v1` or `v1 -> v1` native
/// `TailLink` chain while preserving 100% compatibility with standalone unit
/// tests that construct `NativeCtx` with `cur_ptr == null`.
pub(crate) fn emit_v1_store_cur_neg1_if_nonnull(
    pos: &mut FuncCursor<'_>,
    ctx_ptr: Value,
    trusted_mem: MemFlagsData,
) {
    let cp = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_CUR_PTR_OFF);
    let cp_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, cp, 0);
    let store_blk = pos.func.dfg.make_block();
    let done_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(store_blk);
    pos.func.layout.append_block(done_blk);
    pos.func.layout.set_cold(store_blk);
    pos.func.layout.set_cold(done_blk);
    pos.ins().brif(cp_nz, store_blk, &[], done_blk, &[]);
    pos.goto_bottom(store_blk);
    let neg1 = pos.ins().iconst(types::I64, -1);
    pos.ins().store(trusted_mem, neg1, cp, 0);
    pos.ins().jump(done_blk, &[]);
    pos.goto_bottom(done_blk);
}

/// Load `ctx.cur_ptr` lazily in a cold host-return exit and store `tag_v` to `*cur_ptr`.
#[inline]
pub(crate) fn emit_store_cur_tag(
    pos: &mut FuncCursor<'_>,
    ctx_ptr: Value,
    tag_v: Value,
    trusted_mem: MemFlagsData,
) {
    let cur_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_CUR_PTR_OFF);
    pos.ins().store(trusted_mem, tag_v, cur_ptr, 0);
}

/// Load `ctx.cur_ptr` lazily in a cold host-return exit and store constant `tag` to `*cur_ptr`.
#[inline]
pub(crate) fn emit_store_cur_tag_imm(
    pos: &mut FuncCursor<'_>,
    ctx_ptr: Value,
    tag: i64,
    trusted_mem: MemFlagsData,
) {
    let tag_v = pos.ins().iconst(types::I64, tag);
    emit_store_cur_tag(pos, ctx_ptr, tag_v, trusted_mem);
}

/// Emit the standard `(cur_jl << 8) | code` return-to-host instruction sequence.
#[inline]
pub(crate) fn emit_return_code(pos: &mut FuncCursor<'_>, cur_jl: Value, code: i64) {
    let shifted = pos.ins().ishl_imm_u(cur_jl, 8);
    let res = pos.ins().bor_imm_s(shifted, code);
    pos.ins().return_(&[res]);
}

/// Flush promoted registers, record `cur_tag` (or `-1` if non-null for v1),
/// store `pc_val` to `regs.pc`, and return `CODE_DONE` to the host.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_host_done_pc_val(
    pos: &mut FuncCursor<'_>,
    ctx_ptr: Value,
    x_ptr: Value,
    cur_jl: Value,
    pc_val: Value,
    cur_tag: Option<i64>,
    promoted: &PromotedState<'_>,
    trusted_mem: MemFlagsData,
) {
    promoted.flush_to_host(pos, x_ptr, trusted_mem);
    if let Some(tag) = cur_tag {
        emit_store_cur_tag_imm(pos, ctx_ptr, tag, trusted_mem);
    } else {
        emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
    }
    pos.ins().store(trusted_mem, pc_val, x_ptr, SLOT_PC_OFF);
    emit_return_code(pos, cur_jl, CODE_DONE);
}

/// Convenience wrapper around `emit_host_done_pc_val` for a static guest PC.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_host_done_pc(
    pos: &mut FuncCursor<'_>,
    pc_rel: &mut PcRelEmitter<'_>,
    ctx_ptr: Value,
    x_ptr: Value,
    cur_jl: Value,
    pc: u64,
    cur_tag: Option<i64>,
    promoted: &PromotedState<'_>,
    trusted_mem: MemFlagsData,
) {
    promoted.flush_to_host(pos, x_ptr, trusted_mem);
    if let Some(tag) = cur_tag {
        emit_store_cur_tag_imm(pos, ctx_ptr, tag, trusted_mem);
    } else {
        emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
    }
    let pc_v = pc_rel.emit_pc_va(pos, pc);
    pos.ins().store(trusted_mem, pc_v, x_ptr, SLOT_PC_OFF);
    emit_return_code(pos, cur_jl, CODE_DONE);
}

impl<'a> MemberFlow<'a> {
    #[inline]
    pub(crate) fn cur_tag(&self) -> Option<i64> {
        self.region
            .as_ref()
            .map(|r| -(r.member_idx as i64 + 1))
    }

    #[inline]
    pub(crate) fn write_cur_if_region(
        &self,
        pos: &mut FuncCursor<'_>,
        ctx_ptr: Value,
        trusted_mem: MemFlagsData,
    ) {
        if let Some(tag) = self.cur_tag() {
            emit_store_cur_tag_imm(pos, ctx_ptr, tag, trusted_mem);
        }
    }

    #[inline]
    pub(crate) fn write_cur_on_exit(
        &self,
        pos: &mut FuncCursor<'_>,
        ctx_ptr: Value,
        trusted_mem: MemFlagsData,
    ) {
        if let Some(tag) = self.cur_tag() {
            emit_store_cur_tag_imm(pos, ctx_ptr, tag, trusted_mem);
        } else {
            emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
        }
    }
}

/// Compute the target `(block, args)` for an intra-region jump to `target_idx`:
/// - Under `no_budget` on a forward edge (`target_idx > member_idx`):
///   - `ro_sealed`: jump directly to `member_bodies[target_idx]`
///   - `!ro_sealed`: jump to `fwd[target_idx]` (staleness check only, no `*irqp` poll)
/// - Under `!no_budget` (both forward and back-edges) or `no_budget` back-edges:
///   - jump to unified `checked[target_idx]` trampoline!
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_region_member_jump(
    pos: &mut FuncCursor<'_>,
    rg: &mut RegionMemberFlow<'_>,
    target_idx: usize,
    jl: Value,
    promoted: &PromotedState<'_>,
    page_cache: &PageCacheState,
    no_budget: bool,
) -> (cranelift_codegen::ir::Block, SmallBlockArgs) {
    let tgt_has_loop = rg.trampolines.member_has_sw_loop(target_idx);
    let n_loop_slots = rg.trampolines.n_sw_loop_slots;
    if target_idx > rg.member_idx && no_budget {
        // Strictly forward edge in RPO order under `no_budget`: cannot close a
        // cycle without a back-edge or indirect branch, so skip the `*irqp != 0` poll.
        if rg.ro_sealed {
            let mut args = SmallBlockArgs::new();
            args.push(jl.into());
            promoted.push_jump_args(&mut args);
            page_cache.push_region_args_for_target(pos, tgt_has_loop, n_loop_slots, &mut args);
            if let Some(m) = rg.checked_mask {
                args.push(m.into());
            }
            return (rg.member_bodies[target_idx], args);
        } else {
            let fe = rg
                .trampolines
                .get_or_create_fwd(pos.func, promoted.plan, target_idx);
            let prev_cur = pos.ins().iconst(types::I64, -(rg.member_idx as i64 + 1));
            let mut args = SmallBlockArgs::new();
            args.push(jl.into());
            args.push(prev_cur.into());
            promoted.push_jump_args(&mut args);
            page_cache.push_region_args_for_target(pos, tgt_has_loop, n_loop_slots, &mut args);
            if let Some(m) = rg.checked_mask {
                args.push(m.into());
            }
            return (fe, args);
        }
    }
    if target_idx > rg.member_idx && !no_budget && rg.ro_sealed
        && target_idx < 32
        && (rg.fwd_unchecked_mask & (1u32 << target_idx)) != 0
    {
        // Coalesced acyclic forward edge (`FLAG_COALESCE_FWD_BUDGET`): budget for
        // the entire unchecked forward DAG was pre-verified at entry / loop back-edge
        // (`req_jl = m.n_insn + dag_max[m] <= 128`), so skip `checked[target_idx]`
        // (`cmp` + `b.lo` + `stop_stub`) and jump straight into `member_bodies[target_idx]`!
        let next_jl = pos
            .ins()
            .iadd_imm_s(jl, -(rg.member_n_insns[target_idx] as i64));
        let mut args = SmallBlockArgs::new();
        args.push(next_jl.into());
        promoted.push_jump_args(&mut args);
        page_cache.push_region_args_for_target(pos, tgt_has_loop, n_loop_slots, &mut args);
        if let Some(m) = rg.checked_mask {
            args.push(m.into());
        }
        return (rg.member_bodies[target_idx], args);
    }
    // Unified `checked[target_idx]` trampoline for BOTH forward and back-edges when
    // `!no_budget` (identical `jl <u n_insn` check!) and for `no_budget` back-edges.
    let ce = rg
        .trampolines
        .get_or_create_checked(pos.func, promoted.plan, target_idx);
    let prev_cur = pos.ins().iconst(types::I64, -(rg.member_idx as i64 + 1));
    let mut args = SmallBlockArgs::new();
    args.push(jl.into());
    args.push(prev_cur.into());
    promoted.push_jump_args(&mut args);
    page_cache.push_region_args_for_target(pos, tgt_has_loop, n_loop_slots, &mut args);
    if let Some(m) = rg.checked_mask {
        args.push(m.into());
    }
    (ce, args)
}

pub(crate) fn emit_jump_to_region_member(
    pos: &mut FuncCursor<'_>,
    rg: &mut RegionMemberFlow<'_>,
    target_idx: usize,
    jl: Value,
    promoted: &PromotedState<'_>,
    page_cache: &PageCacheState,
    no_budget: bool,
) {
    let (dst, args) =
        prepare_region_member_jump(pos, rg, target_idx, jl, promoted, page_cache, no_budget);
    pos.ins().jump(dst, &args);
}

fn emit_indirect_bsearch_rec(
    pos: &mut FuncCursor<'_>,
    pc_val: Value,
    targets: &[(u64, usize)],
    out_blk: cranelift_codegen::ir::Block,
    trampolines: &mut RegionTrampolines,
    plan: &PromotedPlan,
    hit_args_no_loop: &[BlockArg],
    hit_args_with_loop: &[BlockArg],
) {
    if targets.is_empty() {
        pos.ins().jump(out_blk, &[]);
        return;
    }
    if targets.len() <= 3 {
        for (k, &(tpc, midx)) in targets.iter().enumerate() {
            let eq = pos.ins().icmp_imm_s(IntCC::Equal, pc_val, tpc as i64);
            let ce = trampolines.get_or_create_checked(pos.func, plan, midx);
            let hit_args = if trampolines.member_has_sw_loop(midx) {
                hit_args_with_loop
            } else {
                hit_args_no_loop
            };
            if k + 1 < targets.len() {
                let next_blk = pos.func.dfg.make_block();
                pos.func.layout.append_block(next_blk);
                pos.ins().brif(eq, ce, hit_args, next_blk, &[]);
                pos.goto_bottom(next_blk);
            } else {
                pos.ins().brif(eq, ce, hit_args, out_blk, &[]);
            }
        }
        return;
    }
    let mid = targets.len() / 2;
    let (mid_pc, mid_idx) = targets[mid];
    let eq = pos.ins().icmp_imm_s(IntCC::Equal, pc_val, mid_pc as i64);
    let ce = trampolines.get_or_create_checked(pos.func, plan, mid_idx);
    let hit_args = if trampolines.member_has_sw_loop(mid_idx) {
        hit_args_with_loop
    } else {
        hit_args_no_loop
    };
    let neq_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(neq_blk);
    pos.ins().brif(eq, ce, hit_args, neq_blk, &[]);

    pos.goto_bottom(neq_blk);
    let lt = pos
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThan, pc_val, mid_pc as i64);
    let lo_blk = pos.func.dfg.make_block();
    let hi_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(lo_blk);
    pos.func.layout.append_block(hi_blk);
    pos.ins().brif(lt, lo_blk, &[], hi_blk, &[]);

    pos.goto_bottom(lo_blk);
    emit_indirect_bsearch_rec(
        pos,
        pc_val,
        &targets[..mid],
        out_blk,
        trampolines,
        plan,
        hit_args_no_loop,
        hit_args_with_loop,
    );
    pos.goto_bottom(hi_blk);
    emit_indirect_bsearch_rec(
        pos,
        pc_val,
        &targets[mid + 1..],
        out_blk,
        trampolines,
        plan,
        hit_args_no_loop,
        hit_args_with_loop,
    );
}

/// Emit O(log N) balanced binary search over `sorted_targets` to dispatch
/// in-region `BR` (switch table) indirect branches directly to `checked[t]`
/// with zero redundant `hit_blk` wrapper blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_indirect_bsearch(
    pos: &mut FuncCursor<'_>,
    pc_val: Value,
    targets: &[(u64, usize)],
    out_blk: cranelift_codegen::ir::Block,
    trampolines: &mut RegionTrampolines,
    cur_jl: Value,
    prev_cur: Value,
    promoted: &PromotedState<'_>,
    page_cache: &PageCacheState,
    checked_mask: Option<Value>,
) {
    let n_slots = trampolines.n_sw_loop_slots;
    let mut hit_args_no_loop = SmallBlockArgs::new();
    hit_args_no_loop.push(cur_jl.into());
    hit_args_no_loop.push(prev_cur.into());
    promoted.push_jump_args(&mut hit_args_no_loop);
    page_cache.push_region_args_for_target(pos, false, n_slots, &mut hit_args_no_loop);
    if let Some(m) = checked_mask {
        hit_args_no_loop.push(m.into());
    }

    let hit_args_with_loop = if n_slots > 0 {
        let mut args = SmallBlockArgs::new();
        args.push(cur_jl.into());
        args.push(prev_cur.into());
        promoted.push_jump_args(&mut args);
        page_cache.push_region_args_for_target(pos, true, n_slots, &mut args);
        if let Some(m) = checked_mask {
            args.push(m.into());
        }
        args
    } else {
        hit_args_no_loop
    };

    emit_indirect_bsearch_rec(
        pos,
        pc_val,
        targets,
        out_blk,
        trampolines,
        promoted.plan,
        &hit_args_no_loop,
        &hit_args_with_loop,
    );
}

/// Compute the `!ro_sealed` `Block.op`/`Block.tgen`/`tlb_x` staleness predicate
/// for `mem`: returns a non-zero boolean `Value` iff `Block.op != mem.expected_op`
/// or `Block.tgen` matches neither way of the 2-way `tlb_x` set for `mem.start_pc >> 12`.
pub(crate) fn emit_non_ro_is_stale(
    pos: &mut FuncCursor<'_>,
    ctx_ptr: Value,
    mem: &DecodedMemberV2,
    trusted_mem: MemFlagsData,
) -> Value {
    let cpu_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_CPU_PTR_OFF);
    let blk_ptr = pos.ins().iadd_imm_s(cpu_ptr, mem.block_off as i64);
    let op_tgen = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_BLOCK_OP_TGEN_OFF);
    let op_off = pos.ins().band_imm_s(op_tgen, 0xffff_ffff);
    let tgen_off = pos.ins().ushr_imm_u(op_tgen, 32);

    let op_ptr = pos.ins().iadd(blk_ptr, op_off);
    let mb_op = pos.ins().load(types::I32, trusted_mem, op_ptr, 0);
    let op_bad = pos
        .ins()
        .icmp_imm_s(IntCC::NotEqual, mb_op, (mem.expected_op as i32) as i64);

    let tgen_ptr = pos.ins().iadd(blk_ptr, tgen_off);
    let tgen = pos.ins().load(types::I64, trusted_mem, tgen_ptr, 0);

    let tlb_x_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_TLB_X_PTR_OFF);
    let set_mask = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_XTLB_SET_MASK_OFF);
    let stride_gen = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_XTLB_STRIDE_GEN_OFF);
    let sizeof_xtlb = pos.ins().band_imm_s(stride_gen, 0xffff_ffff);
    let xtlb_gen_off = pos.ins().ushr_imm_u(stride_gen, 32);

    let pc_vpn = pos.ins().iconst(types::I64, (mem.start_pc >> 12) as i64);
    let xset = pos.ins().band(pc_vpn, set_mask);
    let two_xset = pos.ins().ishl_imm_u(xset, 1);
    let way0_off = pos.ins().imul(two_xset, sizeof_xtlb);
    let way0_ptr = pos.ins().iadd(tlb_x_ptr, way0_off);
    let g0_ptr = pos.ins().iadd(way0_ptr, xtlb_gen_off);
    let g0 = pos.ins().load(types::I64, trusted_mem, g0_ptr, 0);
    let g1_ptr = pos.ins().iadd(g0_ptr, sizeof_xtlb);
    let g1 = pos.ins().load(types::I64, trusted_mem, g1_ptr, 0);

    let ne0 = pos.ins().icmp(IntCC::NotEqual, tgen, g0);
    let ne1 = pos.ins().icmp(IntCC::NotEqual, tgen, g1);
    let tgen_bad = pos.ins().band(ne0, ne1);
    pos.ins().bor(op_bad, tgen_bad)
}

/// Emit the `!ro_sealed` per-region-call `checked_mask` + `Block.op`/`Block.tgen`/`tlb_x`
/// staleness check on cross-member transition into `member_idx`.
///
/// Fast path: single bit test `(cur_mask & (1 << member_idx)) != 0` skips the memory
/// check once `member_idx` has been validated during this region invocation.
/// Cold check path: loads `Block.op` and `Block.tgen` from `cpu_ptr + block_off` and
/// both 2-way `tlb_x` generation slots; jumps to `stop_blk` (before budget decrement)
/// if stale, otherwise sets bit `member_idx` in `checked_mask` and continues.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_non_ro_stale_check(
    pos: &mut FuncCursor<'_>,
    ctx_ptr: Value,
    mem: &DecodedMemberV2,
    member_idx: usize,
    cur_mask: Value,
    stop_blk: cranelift_codegen::ir::Block,
    stop_args: &[BlockArg],
    trusted_mem: MemFlagsData,
) -> Value {
    let bit = ((1u32 << (member_idx as u32)) as i32) as i64;
    let masked = pos.ins().band_imm_s(cur_mask, bit);
    let already_ok = pos.ins().icmp_imm_s(IntCC::NotEqual, masked, 0);
    let valid_blk = pos.func.dfg.make_block();
    let new_mask = pos.func.dfg.append_block_param(valid_blk, types::I32);
    let stale_check_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(valid_blk);
    pos.func.layout.append_block(stale_check_blk);
    pos.func.layout.set_cold(stale_check_blk);

    pos.ins()
        .brif(already_ok, valid_blk, &[cur_mask.into()], stale_check_blk, &[]);

    pos.goto_bottom(stale_check_blk);
    let is_stale = emit_non_ro_is_stale(pos, ctx_ptr, mem, trusted_mem);

    let updated_mask = pos.ins().bor_imm_s(cur_mask, bit);
    pos.ins()
        .brif(is_stale, stop_blk, stop_args, valid_blk, &[updated_mask.into()]);

    pos.goto_bottom(valid_blk);
    new_mask
}

/// Shared hot direct native `CallConv::Tail` dispatch sequence:
/// decrements budget, packs `(entry_m << 56) | next_jl`, updates `*cur_slot_ptr`
/// and `ctx.cur_fn`, and performs `return_call_indirect`.
#[allow(clippy::too_many_arguments)]
fn emit_tail_call_dispatch(
    pos: &mut FuncCursor<'_>,
    sig_ref: SigRef,
    ctx_ptr: Value,
    target_fn: Value,
    entry_ptr: Value,
    cur_jl: Value,
    en: Value,
    target_ninsn: Value,
    pt: PassthroughRegs,
    trusted_mem: MemFlagsData,
) {
    let next_jl = pos.ins().isub(cur_jl, target_ninsn);
    let em_hi = pos.ins().ishl_imm_u(en, 56);
    let next_jl_entry = pos.ins().bor(em_hi, next_jl);
    let slot_w = pos
        .ins()
        .load(types::I32, trusted_mem, entry_ptr, TL_SLOT_WORD_OFF);
    let cs_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_CUR_SLOT_PTR_OFF);
    pos.ins().store(trusted_mem, slot_w, cs_ptr, 0);
    pos.ins()
        .store(trusted_mem, target_fn, ctx_ptr, CTX_CUR_FN_OFF);
    pos.ins().return_call_indirect(
        sig_ref,
        target_fn,
        &[ctx_ptr, next_jl_entry, pt.sp, pt.fp, pt.x0, pt.x1],
    );
}

/// Write a 4-field `TailLink` entry into `ctx.ras[ras_top & 3]`, advance
/// `ras_top = (ras_top + 1) & 3`, and saturate `ras_depth = min(ras_depth + 1, 4)`.
#[allow(clippy::too_many_arguments)]
fn emit_ras_write_and_advance(
    pos: &mut FuncCursor<'_>,
    ctx_ptr: Value,
    tfn: Value,
    tpc: Value,
    en: Value,
    sw: Value,
    trusted_mem: MemFlagsData,
) {
    let top = pos
        .ins()
        .load(types::I32, trusted_mem, ctx_ptr, CTX_RAS_TOP_OFF);
    let slot_idx = pos.ins().band_imm_s(top, 3);
    let idx64 = pos.ins().uextend(types::I64, slot_idx);
    let byte_off = pos.ins().ishl_imm_u(idx64, 5);
    let entry_base = pos.ins().iadd(ctx_ptr, byte_off);

    pos.ins()
        .store(trusted_mem, tfn, entry_base, CTX_RAS_OFF + TL_TARGET_FN_OFF);
    pos.ins()
        .store(trusted_mem, tpc, entry_base, CTX_RAS_OFF + TL_TARGET_PC_OFF);
    pos.ins().store(
        trusted_mem,
        en,
        entry_base,
        CTX_RAS_OFF + TL_ENTRY_NINSN_OFF,
    );
    pos.ins()
        .store(trusted_mem, sw, entry_base, CTX_RAS_OFF + TL_SLOT_WORD_OFF);

    let top_plus1 = pos.ins().iadd_imm_s(top, 1);
    let next_top = pos.ins().band_imm_s(top_plus1, 3);
    pos.ins()
        .store(trusted_mem, next_top, ctx_ptr, CTX_RAS_TOP_OFF);
    let depth = pos
        .ins()
        .load(types::I32, trusted_mem, ctx_ptr, CTX_RAS_DEPTH_OFF);
    let depth_plus1 = pos.ins().iadd_imm_s(depth, 1);
    let lt4 = pos.ins().icmp_imm_s(IntCC::UnsignedLessThan, depth, 4);
    let four = pos.ins().iconst(types::I32, 4);
    let new_depth = pos.ins().select(lt4, depth_plus1, four);
    pos.ins()
        .store(trusted_mem, new_depth, ctx_ptr, CTX_RAS_DEPTH_OFF);
}

pub(crate) enum CurTag {
    Const(i64),
    #[allow(dead_code)]
    Dyn(Value),
}

/// Shared per-function / per-region pure native tail-call epilogue
/// (`(link_ptr: I64, cur_jl: I64, [cur_tag: I64], sp, fp, x0, x1)`).
///
/// Static `TailLink` slots always hold their exact runtime `target_pc` at
/// `TL_TARGET_PC_OFF`, so `target_pc` is loaded strictly inside the cold
/// `miss_blk` (zero `pc_param`, zero PC materialization at every static exit
/// site, and zero `target_pc` load on the hot direct tail-call path).
pub(crate) struct SharedTailExit {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) link_param: Value,
    pub(crate) jl_param: Value,
    pub(crate) tag_param: Option<Value>,
    pub(crate) pt_params: PassthroughRegs,
}

impl SharedTailExit {
    pub(crate) fn get_or_create<'a>(
        slot: &'a mut Option<Self>,
        func: &mut Function,
        has_cur_tag: bool,
    ) -> &'a Self {
        if slot.is_none() {
            let blk = func.dfg.make_block();
            let link_param = func.dfg.append_block_param(blk, types::I64);
            let jl_param = func.dfg.append_block_param(blk, types::I64);
            let tag_param = if has_cur_tag {
                Some(func.dfg.append_block_param(blk, types::I64))
            } else {
                None
            };
            let pt_params = PassthroughRegs::append_block_params(func, blk);
            *slot = Some(Self {
                blk,
                link_param,
                jl_param,
                tag_param,
                pt_params,
            });
        }
        slot.as_ref().unwrap()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_block(
        self,
        pos: &mut FuncCursor<'_>,
        sig_ref: SigRef,
        ctx_ptr: Value,
        x_ptr: Value,
        irqp_ptr: Option<Value>,
        is_cold: bool,
        trusted_mem: MemFlagsData,
    ) {
        pos.func.layout.append_block(self.blk);
        if is_cold {
            pos.func.layout.set_cold(self.blk);
        }
        pos.goto_bottom(self.blk);

        let link_v = self.link_param;
        let cur_jl = self.jl_param;
        let pt = self.pt_params;

        let check_jl_blk = pos.func.dfg.make_block();
        let tail_blk = pos.func.dfg.make_block();
        let miss_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(check_jl_blk);
        pos.func.layout.append_block(tail_blk);
        pos.func.layout.append_block(miss_blk);
        if is_cold {
            pos.func.layout.set_cold(check_jl_blk);
            pos.func.layout.set_cold(tail_blk);
        }
        pos.func.layout.set_cold(miss_blk);

        // Short-circuit step 1: single `cbz target_fn, miss_blk`.
        let target_fn = pos
            .ins()
            .load(types::I64, trusted_mem, link_v, TL_TARGET_FN_OFF);
        pos.ins()
            .brif(target_fn, check_jl_blk, &[], miss_blk, &[]);

        // Short-circuit step 2: `cmp cur_jl, target_ninsn; b.lo miss_blk`.
        pos.goto_bottom(check_jl_blk);
        let en = pos
            .ins()
            .load(types::I64, trusted_mem, link_v, TL_ENTRY_NINSN_OFF);
        let target_ninsn = pos.ins().ushr_imm_u(en, 32);
        let jl_ok = pos
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, cur_jl, target_ninsn);
        if let Some(ip) = irqp_ptr {
            let check_irq_blk = pos.func.dfg.make_block();
            pos.func.layout.append_block(check_irq_blk);
            if is_cold {
                pos.func.layout.set_cold(check_irq_blk);
            }
            pos.ins().brif(jl_ok, check_irq_blk, &[], miss_blk, &[]);
            pos.goto_bottom(check_irq_blk);
            let irq_w = pos.ins().load(types::I32, trusted_mem, ip, 0);
            pos.ins().brif(irq_w, miss_blk, &[], tail_blk, &[]);
        } else {
            pos.ins().brif(jl_ok, tail_blk, &[], miss_blk, &[]);
        }

        // Hot direct native tail-call path (v2 region target or ro_sealed v1:
        // `entry_m` is packed in bits 56..63 of `next_jl_entry`, and
        // `(sp, fp, x0, x1)` stay live in integer arg regs!).
        pos.goto_bottom(tail_blk);
        emit_tail_call_dispatch(
            pos,
            sig_ref,
            ctx_ptr,
            target_fn,
            link_v,
            cur_jl,
            en,
            target_ninsn,
            pt,
            trusted_mem,
        );

        // Cold miss path: flush passthrough regs, commit `*cur_ptr`, load `target_pc`
        // directly from `*(link_v + TL_TARGET_PC_OFF)`, store `regs.pc` and `ctx.pending_link`.
        pos.goto_bottom(miss_blk);
        pt.store_to_mem(pos, x_ptr, trusted_mem);
        if let Some(tag_v) = self.tag_param {
            emit_store_cur_tag(pos, ctx_ptr, tag_v, trusted_mem);
        } else {
            emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
        }
        let pc_val = pos
            .ins()
            .load(types::I64, trusted_mem, link_v, TL_TARGET_PC_OFF);
        pos.ins().store(trusted_mem, pc_val, x_ptr, SLOT_PC_OFF);
        pos.ins()
            .store(trusted_mem, link_v, ctx_ptr, CTX_PENDING_LINK_OFF);
        emit_return_code(pos, cur_jl, CODE_DONE);
    }
}

/// Shared per-region 2-way inline PIC epilogue for `TermIndirect` (`BLR`/`BR`
/// and `RET` RAS-miss):
/// `(link0_ptr: I64, npc: I64, cur_jl: I64, cur_tag: I64, sp, fp, x0, x1)`.
pub(crate) struct SharedPicExit {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) link0_param: Value,
    pub(crate) npc_param: Value,
    pub(crate) jl_param: Value,
    pub(crate) tag_param: Value,
    pub(crate) pt_params: PassthroughRegs,
}

impl SharedPicExit {
    pub(crate) fn get_or_create<'a>(slot: &'a mut Option<Self>, func: &mut Function) -> &'a Self {
        if slot.is_none() {
            let blk = func.dfg.make_block();
            let link0_param = func.dfg.append_block_param(blk, types::I64);
            let npc_param = func.dfg.append_block_param(blk, types::I64);
            let jl_param = func.dfg.append_block_param(blk, types::I64);
            let tag_param = func.dfg.append_block_param(blk, types::I64);
            let pt_params = PassthroughRegs::append_block_params(func, blk);
            *slot = Some(Self {
                blk,
                link0_param,
                npc_param,
                jl_param,
                tag_param,
                pt_params,
            });
        }
        slot.as_ref().unwrap()
    }
}

/// Shared per-region 4-entry software RAS pop epilogue for `RET`
/// (`TermIndirect` with `fl_signed`):
/// `(link0_ptr: I64, npc: I64, cur_jl: I64, cur_tag: I64, sp, fp, x0, x1)`.
pub(crate) struct SharedRasExit {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) link0_param: Value,
    pub(crate) npc_param: Value,
    pub(crate) jl_param: Value,
    pub(crate) tag_param: Value,
    pub(crate) pt_params: PassthroughRegs,
}

impl SharedRasExit {
    pub(crate) fn get_or_create<'a>(slot: &'a mut Option<Self>, func: &mut Function) -> &'a Self {
        if slot.is_none() {
            let blk = func.dfg.make_block();
            let link0_param = func.dfg.append_block_param(blk, types::I64);
            let npc_param = func.dfg.append_block_param(blk, types::I64);
            let jl_param = func.dfg.append_block_param(blk, types::I64);
            let tag_param = func.dfg.append_block_param(blk, types::I64);
            let pt_params = PassthroughRegs::append_block_params(func, blk);
            *slot = Some(Self {
                blk,
                link0_param,
                npc_param,
                jl_param,
                tag_param,
                pt_params,
            });
        }
        slot.as_ref().unwrap()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_shared_ras_and_pic_exits(
    pos: &mut FuncCursor<'_>,
    ras_opt: Option<SharedRasExit>,
    pic_opt: Option<SharedPicExit>,
    sig_ref: SigRef,
    ctx_ptr: Value,
    x_ptr: Value,
    irqp_ptr: Option<Value>,
    is_region: bool,
    is_cold: bool,
    trusted_mem: MemFlagsData,
) {
    let Some(pic) = pic_opt else {
        return;
    };

    // Shared tail-dispatch block for both RAS hits and 2-way PIC hits:
    // `(tfn: I64, entry_ptr: I64, cur_jl: I64, cur_tag: I64, npc: I64, sp, fp, x0, x1)`.
    let dispatch_blk = pos.func.dfg.make_block();
    let d_tfn = pos.func.dfg.append_block_param(dispatch_blk, types::I64);
    let d_entry = pos.func.dfg.append_block_param(dispatch_blk, types::I64);
    let d_jl = pos.func.dfg.append_block_param(dispatch_blk, types::I64);
    let d_tag = pos.func.dfg.append_block_param(dispatch_blk, types::I64);
    let d_npc = pos.func.dfg.append_block_param(dispatch_blk, types::I64);
    let d_pt = PassthroughRegs::append_block_params(pos.func, dispatch_blk);

    // Cold return-to-host block:
    // `(pending_ptr: I64, cur_jl: I64, cur_tag: I64, npc: I64, sp, fp, x0, x1)`.
    let miss_blk = pos.func.dfg.make_block();
    let m_pending = pos.func.dfg.append_block_param(miss_blk, types::I64);
    let m_jl = pos.func.dfg.append_block_param(miss_blk, types::I64);
    let m_tag = pos.func.dfg.append_block_param(miss_blk, types::I64);
    let m_npc = pos.func.dfg.append_block_param(miss_blk, types::I64);
    let m_pt = PassthroughRegs::append_block_params(pos.func, miss_blk);

    if let Some(ras) = ras_opt {
        pos.func.layout.append_block(ras.blk);
        if is_cold {
            pos.func.layout.set_cold(ras.blk);
        }
        pos.goto_bottom(ras.blk);
        let rpt = ras.pt_params;
        let pic_fallback_args: [BlockArg; 8] = [
            ras.link0_param.into(),
            ras.npc_param.into(),
            ras.jl_param.into(),
            ras.tag_param.into(),
            rpt.sp.into(),
            rpt.fp.into(),
            rpt.x0.into(),
            rpt.x1.into(),
        ];

        // Guard uninitialized `ctx.ras` slots: if `ras_depth == 0`, jump directly
        // to `SharedPicExit` without ever reading `ctx.ras`.
        let depth = pos
            .ins()
            .load(types::I32, trusted_mem, ctx_ptr, CTX_RAS_DEPTH_OFF);
        let has_depth = pos.ins().icmp_imm_s(IntCC::NotEqual, depth, 0);
        let ras_check_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(ras_check_blk);
        if is_cold {
            pos.func.layout.set_cold(ras_check_blk);
        }
        pos.ins()
            .brif(has_depth, ras_check_blk, &[], pic.blk, &pic_fallback_args);

        pos.goto_bottom(ras_check_blk);
        let top = pos
            .ins()
            .load(types::I32, trusted_mem, ctx_ptr, CTX_RAS_TOP_OFF);
        let prev_raw = pos.ins().iadd_imm_s(top, -1);
        let prev_top = pos.ins().band_imm_s(prev_raw, 3);
        let prev_u64 = pos.ins().uextend(types::I64, prev_top);
        let byte_off = pos.ins().ishl_imm_u(prev_u64, 5);
        let ras_base = pos.ins().iadd(ctx_ptr, byte_off);
        let entry_ptr = pos.ins().iadd_imm_s(ras_base, CTX_RAS_OFF as i64);

        let tpc = pos
            .ins()
            .load(types::I64, trusted_mem, entry_ptr, TL_TARGET_PC_OFF);
        let pc_ok = pos.ins().icmp(IntCC::Equal, tpc, ras.npc_param);

        let ras_fn_blk = pos.func.dfg.make_block();
        let ras_hit_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(ras_fn_blk);
        pos.func.layout.append_block(ras_hit_blk);
        if is_cold {
            pos.func.layout.set_cold(ras_fn_blk);
            pos.func.layout.set_cold(ras_hit_blk);
        }
        pos.ins()
            .brif(pc_ok, ras_fn_blk, &[], pic.blk, &pic_fallback_args);

        pos.goto_bottom(ras_fn_blk);
        let tfn = pos
            .ins()
            .load(types::I64, trusted_mem, entry_ptr, TL_TARGET_FN_OFF);
        pos.ins()
            .brif(tfn, ras_hit_blk, &[], pic.blk, &pic_fallback_args);

        pos.goto_bottom(ras_hit_blk);
        let new_depth = pos.ins().iadd_imm_s(depth, -1);
        pos.ins()
            .store(trusted_mem, prev_top, ctx_ptr, CTX_RAS_TOP_OFF);
        pos.ins()
            .store(trusted_mem, new_depth, ctx_ptr, CTX_RAS_DEPTH_OFF);
        pos.ins().jump(
            dispatch_blk,
            &[
                tfn.into(),
                entry_ptr.into(),
                ras.jl_param.into(),
                ras.tag_param.into(),
                ras.npc_param.into(),
                rpt.sp.into(),
                rpt.fp.into(),
                rpt.x0.into(),
                rpt.x1.into(),
            ],
        );
    }

    // Emit 2-way inline PIC check (slot 0 -> slot 1 -> cold miss).
    pos.func.layout.append_block(pic.blk);
    if is_cold {
        pos.func.layout.set_cold(pic.blk);
    }
    pos.goto_bottom(pic.blk);

    let link0 = pic.link0_param;
    let npc = pic.npc_param;
    let cur_jl = pic.jl_param;
    let cur_tag = pic.tag_param;
    let ppt = pic.pt_params;

    // Short-circuit 2-way inline PIC check: compare `tpc == npc` first so
    // non-matching slots skip loading `tfn` and avoid `cset+cset+and`.
    let tpc0 = pos
        .ins()
        .load(types::I64, trusted_mem, link0, TL_TARGET_PC_OFF);
    let pc0_ok = pos.ins().icmp(IntCC::Equal, tpc0, npc);

    let check0_fn_blk = pos.func.dfg.make_block();
    let check1_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(check0_fn_blk);
    pos.func.layout.append_block(check1_blk);
    if is_cold {
        pos.func.layout.set_cold(check0_fn_blk);
        pos.func.layout.set_cold(check1_blk);
    }
    pos.ins().brif(pc0_ok, check0_fn_blk, &[], check1_blk, &[]);

    pos.goto_bottom(check0_fn_blk);
    let tfn0 = pos
        .ins()
        .load(types::I64, trusted_mem, link0, TL_TARGET_FN_OFF);
    pos.ins().brif(
        tfn0,
        dispatch_blk,
        &[
            tfn0.into(),
            link0.into(),
            cur_jl.into(),
            cur_tag.into(),
            npc.into(),
            ppt.sp.into(),
            ppt.fp.into(),
            ppt.x0.into(),
            ppt.x1.into(),
        ],
        check1_blk,
        &[],
    );

    pos.goto_bottom(check1_blk);
    let link1 = pos.ins().iadd_imm_s(link0, 32);
    let tpc1 = pos
        .ins()
        .load(types::I64, trusted_mem, link1, TL_TARGET_PC_OFF);
    let pc1_ok = pos.ins().icmp(IntCC::Equal, tpc1, npc);

    let check1_fn_blk = pos.func.dfg.make_block();
    let pic_miss_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(check1_fn_blk);
    pos.func.layout.append_block(pic_miss_blk);
    if is_cold {
        pos.func.layout.set_cold(check1_fn_blk);
    }
    pos.func.layout.set_cold(pic_miss_blk);
    pos.ins()
        .brif(pc1_ok, check1_fn_blk, &[], pic_miss_blk, &[]);

    pos.goto_bottom(check1_fn_blk);
    let tfn1 = pos
        .ins()
        .load(types::I64, trusted_mem, link1, TL_TARGET_FN_OFF);
    pos.ins().brif(
        tfn1,
        dispatch_blk,
        &[
            tfn1.into(),
            link1.into(),
            cur_jl.into(),
            cur_tag.into(),
            npc.into(),
            ppt.sp.into(),
            ppt.fp.into(),
            ppt.x0.into(),
            ppt.x1.into(),
        ],
        pic_miss_blk,
        &[],
    );

    // On PIC miss: if either PIC slot is empty, preserve 2-way PIC warmup by
    // passing the empty slot (`link0` then `link1`) as `pending_link`. If BOTH
    // PIC slots are non-zero (proven 3+ target megamorphic indirect branch),
    // probe the per-vCPU 4-way set-associative (1024 sets x 4 ways) `native_xfer`
    // cache inline before falling back to host with `pending_link = null`.
    pos.goto_bottom(pic_miss_blk);
    let cold_fn0 = pos
        .ins()
        .load(types::I64, trusted_mem, link0, TL_TARGET_FN_OFF);
    let check_empty1_blk = pos.func.dfg.make_block();
    let nx_probe_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(check_empty1_blk);
    pos.func.layout.set_cold(check_empty1_blk);
    pos.func.layout.append_block(nx_probe_blk);
    pos.func.layout.set_cold(nx_probe_blk);
    pos.ins().brif(
        cold_fn0,
        check_empty1_blk,
        &[],
        miss_blk,
        &[
            link0.into(),
            cur_jl.into(),
            cur_tag.into(),
            npc.into(),
            ppt.sp.into(),
            ppt.fp.into(),
            ppt.x0.into(),
            ppt.x1.into(),
        ],
    );

    pos.goto_bottom(check_empty1_blk);
    let cold_fn1 = pos
        .ins()
        .load(types::I64, trusted_mem, link1, TL_TARGET_FN_OFF);
    pos.ins().brif(
        cold_fn1,
        nx_probe_blk,
        &[],
        miss_blk,
        &[
            link1.into(),
            cur_jl.into(),
            cur_tag.into(),
            npc.into(),
            ppt.sp.into(),
            ppt.fp.into(),
            ppt.x0.into(),
            ppt.x1.into(),
        ],
    );

    pos.goto_bottom(nx_probe_blk);
    let nx_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, ctx_ptr, CTX_NATIVE_XFER_PTR_OFF);
    let nx_null_pending = pos.ins().iconst(types::I64, 0);
    let nx_miss_args: [BlockArg; 8] = [
        nx_null_pending.into(),
        cur_jl.into(),
        cur_tag.into(),
        npc.into(),
        ppt.sp.into(),
        ppt.fp.into(),
        ppt.x0.into(),
        ppt.x1.into(),
    ];
    let nx_lookup_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(nx_lookup_blk);
    pos.func.layout.set_cold(nx_lookup_blk);
    pos.ins()
        .brif(nx_ptr, nx_lookup_blk, &[], miss_blk, &nx_miss_args);

    pos.goto_bottom(nx_lookup_blk);
    let s2 = pos.ins().ushr_imm_u(npc, 2);
    let s11 = pos.ins().ushr_imm_u(npc, 11);
    let s20 = pos.ins().ushr_imm_u(npc, 20);
    let x0 = pos.ins().bxor(s2, s11);
    let x = pos.ins().bxor(x0, s20);
    let set_idx = pos.ins().band_imm_s(x, NATIVE_XFER_SET_MASK as i64);
    let set_off = pos.ins().ishl_imm_u(set_idx, 7); // * 128 (4 ways * 32B TailLink)
    let nx_way0 = pos.ins().iadd(nx_ptr, set_off);
    for way in 0..4usize {
        let nx_way = if way == 0 {
            nx_way0
        } else {
            pos.ins().iadd_imm_s(nx_way0, (way as i64) * 32)
        };
        let ntpc = pos
            .ins()
            .load(types::I64, trusted_mem, nx_way, TL_TARGET_PC_OFF);
        let npc_ok = pos.ins().icmp(IntCC::Equal, ntpc, npc);
        let check_fn_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(check_fn_blk);
        pos.func.layout.set_cold(check_fn_blk);

        if way + 1 < 4 {
            let next_way_blk = pos.func.dfg.make_block();
            pos.func.layout.append_block(next_way_blk);
            pos.func.layout.set_cold(next_way_blk);
            pos.ins()
                .brif(npc_ok, check_fn_blk, &[], next_way_blk, &[]);
            pos.goto_bottom(check_fn_blk);
            let ntfn = pos
                .ins()
                .load(types::I64, trusted_mem, nx_way, TL_TARGET_FN_OFF);
            let hit_args: [BlockArg; 9] = [
                ntfn.into(),
                nx_way.into(),
                cur_jl.into(),
                cur_tag.into(),
                npc.into(),
                ppt.sp.into(),
                ppt.fp.into(),
                ppt.x0.into(),
                ppt.x1.into(),
            ];
            pos.ins()
                .brif(ntfn, dispatch_blk, &hit_args, next_way_blk, &[]);
            pos.goto_bottom(next_way_blk);
        } else {
            pos.ins()
                .brif(npc_ok, check_fn_blk, &[], miss_blk, &nx_miss_args);
            pos.goto_bottom(check_fn_blk);
            let ntfn = pos
                .ins()
                .load(types::I64, trusted_mem, nx_way, TL_TARGET_FN_OFF);
            let hit_args: [BlockArg; 9] = [
                ntfn.into(),
                nx_way.into(),
                cur_jl.into(),
                cur_tag.into(),
                npc.into(),
                ppt.sp.into(),
                ppt.fp.into(),
                ppt.x0.into(),
                ppt.x1.into(),
            ];
            pos.ins()
                .brif(ntfn, dispatch_blk, &hit_args, miss_blk, &nx_miss_args);
        }
    }

    // Shared tail-dispatch block: check budget (+ IRQ only if `no_budget`), update cur_slot + cur_fn, tail-call!
    pos.func.layout.append_block(dispatch_blk);
    if is_cold {
        pos.func.layout.set_cold(dispatch_blk);
    }
    pos.goto_bottom(dispatch_blk);
    let en = pos
        .ins()
        .load(types::I64, trusted_mem, d_entry, TL_ENTRY_NINSN_OFF);
    let target_ninsn = pos.ins().ushr_imm_u(en, 32);
    let jl_ok = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, d_jl, target_ninsn);
    let tail_go_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(tail_go_blk);
    if is_cold {
        pos.func.layout.set_cold(tail_go_blk);
    }
    let null_pending = pos.ins().iconst(types::I64, 0);
    let d_miss_args: [BlockArg; 8] = [
        null_pending.into(),
        d_jl.into(),
        d_tag.into(),
        d_npc.into(),
        d_pt.sp.into(),
        d_pt.fp.into(),
        d_pt.x0.into(),
        d_pt.x1.into(),
    ];
    if let Some(ip) = irqp_ptr {
        let check_irq_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(check_irq_blk);
        if is_cold {
            pos.func.layout.set_cold(check_irq_blk);
        }
        pos.ins()
            .brif(jl_ok, check_irq_blk, &[], miss_blk, &d_miss_args);
        pos.goto_bottom(check_irq_blk);
        let irq_w = pos.ins().load(types::I32, trusted_mem, ip, 0);
        pos.ins()
            .brif(irq_w, miss_blk, &d_miss_args, tail_go_blk, &[]);
    } else {
        pos.ins()
            .brif(jl_ok, tail_go_blk, &[], miss_blk, &d_miss_args);
    }

    pos.goto_bottom(tail_go_blk);
    emit_tail_call_dispatch(
        pos,
        sig_ref,
        ctx_ptr,
        d_tfn,
        d_entry,
        d_jl,
        en,
        target_ninsn,
        d_pt,
        trusted_mem,
    );

    // Cold return-to-host block: flush passthrough regs before returning!
    pos.func.layout.append_block(miss_blk);
    pos.func.layout.set_cold(miss_blk);
    pos.goto_bottom(miss_blk);
    m_pt.store_to_mem(pos, x_ptr, trusted_mem);
    if is_region {
        emit_store_cur_tag(pos, ctx_ptr, m_tag, trusted_mem);
    } else {
        emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
    }
    pos.ins().store(trusted_mem, m_npc, x_ptr, SLOT_PC_OFF);
    pos.ins()
        .store(trusted_mem, m_pending, ctx_ptr, CTX_PENDING_LINK_OFF);
    emit_return_code(pos, m_jl, CODE_DONE);
}

pub(crate) struct TailExitCtx {
    pub(crate) links: TailLinkBump,
    pub(crate) sig_ref: SigRef,
    pub(crate) ctx_ptr: Value,
    pub(crate) irqp_ptr: Option<Value>,
    pub(crate) is_region: bool,
    pub(crate) shared: Option<SharedTailExit>,
    pub(crate) shared_pic: Option<SharedPicExit>,
    pub(crate) shared_ras: Option<SharedRasExit>,
}

impl TailExitCtx {
    pub(crate) fn get_or_create_pic(&mut self, func: &mut Function) -> cranelift_codegen::ir::Block {
        SharedPicExit::get_or_create(&mut self.shared_pic, func).blk
    }

    pub(crate) fn get_or_create_ras(&mut self, func: &mut Function) -> cranelift_codegen::ir::Block {
        // Ensure `SharedPicExit` also exists because RAS miss falls through to PIC.
        let _ = SharedPicExit::get_or_create(&mut self.shared_pic, func);
        SharedRasExit::get_or_create(&mut self.shared_ras, func).blk
    }
}

/// Emit a 4-entry software RAS push on `BL` (`TermGoto` with `fl_w32`) or
/// `BLR` (`TermIndirect` with `fl_w32`) inside a `v2` region.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_ras_push(
    pos: &mut FuncCursor<'_>,
    pc_rel: &mut PcRelEmitter<'_>,
    tail: &mut TailExitCtx,
    rg: &RegionMemberFlow<'_>,
    ret_pc: u64,
    no_budget: bool,
    trusted_mem: MemFlagsData,
) {
    let ctx_ptr = tail.ctx_ptr;
    if let Some(&ret_m) = rg.pc_to_member.get(&ret_pc) {
        // Case A (Intra-region return): push `(self_fn, ret_pc, ret_m | (ret_ninsn << 32), *cur_slot_ptr)`.
        let cs_ptr = pos
            .ins()
            .load(types::I64, trusted_mem, ctx_ptr, CTX_CUR_SLOT_PTR_OFF);
        let cs_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, cs_ptr, 0);
        let push_blk = pos.func.dfg.make_block();
        let cont_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(push_blk);
        pos.func.layout.append_block(cont_blk);
        pos.ins().brif(cs_nz, push_blk, &[], cont_blk, &[]);

        pos.goto_bottom(push_blk);
        let self_fn = pos
            .ins()
            .load(types::I64, trusted_mem, ctx_ptr, CTX_CUR_FN_OFF);
        let own_sw32 = pos.ins().load(types::I32, trusted_mem, cs_ptr, 0);
        let own_sw64 = pos.ins().uextend(types::I64, own_sw32);

        let ret_ninsn = if no_budget {
            0u64
        } else {
            rg.member_n_insns[ret_m] as u64
        };
        let en_const = (ret_m as u64) | (ret_ninsn << 32);
        let ret_pc_v = pc_rel.emit_pc_va(pos, ret_pc);
        let en_v = pos.ins().iconst(types::I64, en_const as i64);
        emit_ras_write_and_advance(
            pos,
            ctx_ptr,
            self_fn,
            ret_pc_v,
            en_v,
            own_sw64,
            trusted_mem,
        );
        pos.ins().jump(cont_blk, &[]);

        pos.goto_bottom(cont_blk);
    } else {
        // Case B (Cross-region return): allocate a static `ret_link` so compile-time
        // pre-linking can populate it; if `ret_link.target_fn != 0`, copy all 4 u64s
        // into `ctx.ras[top & 3]` and advance `ras_top`.
        emit_ras_push_external(pos, tail, ret_pc, trusted_mem);
    }
}

/// Materialize a `TailLink` slot address as an `I64` CLIF value:
/// - `Direct(addr)`: immediate `iconst` (in-memory JIT fast path)
/// - `RelocIdx(idx)`: symbolic `GlobalValueData::Symbol` (`Reloc::Abs8`) for
///   position-independent `.kwbin` export
#[inline]
pub(crate) fn emit_tail_link_addr(pos: &mut FuncCursor<'_>, link_ref: TailLinkRef) -> Value {
    match link_ref {
        TailLinkRef::Direct(addr) => pos.ins().iconst(types::I64, addr as i64),
        TailLinkRef::RelocIdx(idx) => {
            let name_ref = pos
                .func
                .declare_imported_user_function(UserExternalName::new(TAIL_LINK_RELOC_NS, idx));
            let gv = pos.func.create_global_value(GlobalValueData::Symbol {
                name: ExternalName::user(name_ref),
                offset: Imm64::new(0),
                colocated: false,
                tls: false,
            });
            pos.ins().symbol_value(types::I64, gv)
        }
    }
}

/// Cross-region / `v1` software RAS push: allocate a static `ret_link` for
/// `ret_pc` so compile-time pre-linking can populate it; if `ret_link.target_fn != 0`,
/// copy all 4 u64s into `ctx.ras[top & 3]` and advance `ras_top`/`ras_depth`.
pub(crate) fn emit_ras_push_external(
    pos: &mut FuncCursor<'_>,
    tail: &mut TailExitCtx,
    ret_pc: u64,
    trusted_mem: MemFlagsData,
) {
    let ctx_ptr = tail.ctx_ptr;
    let ret_link_ref = tail.links.alloc_static(ret_pc);
    let rl_v = emit_tail_link_addr(pos, ret_link_ref);
    let rl_fn = pos
        .ins()
        .load(types::I64, trusted_mem, rl_v, TL_TARGET_FN_OFF);
    let has_fn = pos.ins().icmp_imm_s(IntCC::NotEqual, rl_fn, 0);
    let push_blk = pos.func.dfg.make_block();
    let cont_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(push_blk);
    pos.func.layout.append_block(cont_blk);
    pos.ins().brif(has_fn, push_blk, &[], cont_blk, &[]);

    pos.goto_bottom(push_blk);
    let rl_pc = pos
        .ins()
        .load(types::I64, trusted_mem, rl_v, TL_TARGET_PC_OFF);
    let rl_en = pos
        .ins()
        .load(types::I64, trusted_mem, rl_v, TL_ENTRY_NINSN_OFF);
    let rl_sw = pos
        .ins()
        .load(types::I64, trusted_mem, rl_v, TL_SLOT_WORD_OFF);
    emit_ras_write_and_advance(pos, ctx_ptr, rl_fn, rl_pc, rl_en, rl_sw, trusted_mem);
    pos.ins().jump(cont_blk, &[]);

    pos.goto_bottom(cont_blk);
}

/// Emit a jump to the per-function/per-region `SharedRasExit` (`is_ret`) or
/// `SharedPicExit` (`!is_ret`) epilogue after allocating a 2-way PIC link pair.
#[allow(clippy::too_many_arguments)]
fn emit_jump_pic_or_ras(
    pos: &mut FuncCursor<'_>,
    tail: &mut TailExitCtx,
    is_ret: bool,
    untagged: Value,
    cur_jl: Value,
    tag_imm: i64,
    pt: PassthroughRegs,
) {
    let link0_ref = tail.links.alloc_pair_dynamic();
    let link0_v = emit_tail_link_addr(pos, link0_ref);
    let tag_v = pos.ins().iconst(types::I64, tag_imm);
    let exit_blk = if is_ret {
        tail.get_or_create_ras(pos.func)
    } else {
        tail.get_or_create_pic(pos.func)
    };
    pos.ins().jump(
        exit_blk,
        &[
            link0_v.into(),
            untagged.into(),
            cur_jl.into(),
            tag_v.into(),
            pt.sp.into(),
            pt.fp.into(),
            pt.x0.into(),
            pt.x1.into(),
        ],
    );
}

/// Emit a unified static-PC exit transition for `TermGoto`, `TermCond` arms,
/// and non-terminated fallthroughs:
/// - In-region target -> `emit_jump_to_region_member`
/// - External with `tail_ctx` -> flush for tail, optional RAS push on `BL`, `emit_tail_link_exit`
/// - Otherwise -> flush to host, record `cur_tag`, store `target_pc`, return `CODE_DONE`
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_static_exit(
    pos: &mut FuncCursor<'_>,
    pc_rel: &mut PcRelEmitter<'_>,
    flow: &mut MemberFlow<'_>,
    tail_ctx: &mut Option<&mut TailExitCtx>,
    ctx_ptr: Value,
    x_ptr: Value,
    cur_jl: Value,
    target_pc: u64,
    is_bl_call: bool,
    promoted: &PromotedState<'_>,
    page_cache: &PageCacheState,
    trusted_mem: MemFlagsData,
) {
    let no_budget = flow.no_budget;
    let end_pc = flow.end_pc;
    let cur_tag = flow.cur_tag();
    if let Some(rg) = &mut flow.region {
        if let Some(&t_idx) = rg.pc_to_member.get(&target_pc) {
            emit_jump_to_region_member(pos, rg, t_idx, cur_jl, promoted, page_cache, no_budget);
        } else if let Some(tail) = tail_ctx.as_deref_mut() {
            promoted.flush_for_tail(pos, x_ptr, trusted_mem);
            if is_bl_call && rg.ro_sealed {
                emit_ras_push(pos, pc_rel, tail, rg, end_pc, no_budget, trusted_mem);
            }
            let pt = promoted.passthrough_or_reload(pos, x_ptr, trusted_mem);
            emit_tail_link_exit(
                pos,
                tail,
                cur_jl,
                target_pc,
                cur_tag.map(CurTag::Const),
                pt,
            );
        } else {
            emit_host_done_pc(
                pos,
                pc_rel,
                ctx_ptr,
                x_ptr,
                cur_jl,
                target_pc,
                cur_tag,
                promoted,
                trusted_mem,
            );
        }
    } else if let Some(tail) = tail_ctx.as_deref_mut() {
        promoted.flush_for_tail(pos, x_ptr, trusted_mem);
        if is_bl_call && flow.v1_ro_sealed {
            emit_ras_push_external(pos, tail, end_pc, trusted_mem);
        }
        let pt = promoted.passthrough_or_reload(pos, x_ptr, trusted_mem);
        emit_tail_link_exit(
            pos,
            tail,
            cur_jl,
            target_pc,
            None,
            pt,
        );
    } else {
        emit_host_done_pc(
            pos,
            pc_rel,
            ctx_ptr,
            x_ptr,
            cur_jl,
            target_pc,
            None,
            promoted,
            trusted_mem,
        );
    }
}

/// Emit the indirect-branch (`BR`/`BLR`/`RET`) exit state machine:
/// - Optional RAS push on `BLR` (`is_blr`)
/// - In-region shared binary-search dispatcher if present
/// - Else `SharedRasExit` (`is_ret`) / `SharedPicExit` (`!is_ret`) if tail-linked
/// - Else host `CODE_DONE` return with untagged target PC
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_indirect_exit(
    pos: &mut FuncCursor<'_>,
    pc_rel: &mut PcRelEmitter<'_>,
    flow: &mut MemberFlow<'_>,
    tail_ctx: &mut Option<&mut TailExitCtx>,
    ctx_ptr: Value,
    x_ptr: Value,
    cur_jl: Value,
    untagged: Value,
    is_blr: bool,
    is_ret: bool,
    promoted: &PromotedState<'_>,
    page_cache: &PageCacheState,
    trusted_mem: MemFlagsData,
) {
    let no_budget = flow.no_budget;
    let end_pc = flow.end_pc;
    let cur_tag = flow.cur_tag();
    if let Some(rg) = flow.region.as_mut() {
        if rg.ro_sealed && is_blr {
            if let Some(tail) = tail_ctx.as_deref_mut() {
                emit_ras_push(pos, pc_rel, tail, rg, end_pc, no_budget, trusted_mem);
            }
        }
        // Fast intra-region `RET` dispatch for inlined leaf callees: compare `untagged`
        // (X30) directly against the 1..=4 in-region `BL` return-site PCs BEFORE flushing
        // registers or entering `SharedRasExit` (zero register spill, zero RAS/TailLink,
        // zero LoopPage invalidation!). Only external callers fall through to `ext_blk`.
        if is_ret && !rg.in_region_ret_targets.is_empty() {
            let ret_tgts = rg.in_region_ret_targets;
            let member_pcs = rg.member_start_pcs;
            let ext_blk = pos.func.dfg.make_block();
            for (k, &ret_m) in ret_tgts.iter().enumerate() {
                let target_pc_v = pc_rel.emit_pc_va(pos, member_pcs[ret_m]);
                let eq = pos.ins().icmp(IntCC::Equal, untagged, target_pc_v);
                // Always route RET through `checked[ret_m]` so budget/IRQ/staleness stay exact.
                let ce = rg
                    .trampolines
                    .get_or_create_checked(pos.func, promoted.plan, ret_m);
                let prev_cur = pos.ins().iconst(types::I64, -(rg.member_idx as i64 + 1));
                let tgt_has_loop = rg.trampolines.member_has_sw_loop(ret_m);
                let n_loop_slots = rg.trampolines.n_sw_loop_slots;
                let mut hit_args = SmallBlockArgs::new();
                hit_args.push(cur_jl.into());
                hit_args.push(prev_cur.into());
                promoted.push_jump_args(&mut hit_args);
                page_cache.push_region_args_for_target(pos, tgt_has_loop, n_loop_slots, &mut hit_args);
                if let Some(m) = rg.checked_mask {
                    hit_args.push(m.into());
                }
                if k + 1 < ret_tgts.len() {
                    let next_blk = pos.func.dfg.make_block();
                    pos.func.layout.append_block(next_blk);
                    pos.ins().brif(eq, ce, &hit_args, next_blk, &[]);
                    pos.goto_bottom(next_blk);
                } else {
                    pos.ins().brif(eq, ce, &hit_args, ext_blk, &[]);
                }
            }
            pos.func.layout.append_block(ext_blk);
            pos.func.layout.set_cold(ext_blk);
            pos.goto_bottom(ext_blk);
            if let Some(tail) = tail_ctx.as_deref_mut() {
                promoted.flush_for_tail(pos, x_ptr, trusted_mem);
                let pt = promoted.passthrough_or_reload(pos, x_ptr, trusted_mem);
                emit_jump_pic_or_ras(
                    pos,
                    tail,
                    true,
                    untagged,
                    cur_jl,
                    -(rg.member_idx as i64 + 1),
                    pt,
                );
            } else {
                emit_host_done_pc_val(
                    pos,
                    ctx_ptr,
                    x_ptr,
                    cur_jl,
                    untagged,
                    cur_tag,
                    promoted,
                    trusted_mem,
                );
            }
            return;
        }
        // When `tail_ctx.is_some()`, `RET` routes straight to `SharedRasExit` and
        // `BLR` routes straight to `SharedPicExit`; ONLY `BR` (switch tables) uses
        // the in-region binary-search dispatcher!
        let bypass_bsearch = tail_ctx.is_some() && (is_ret || is_blr);
        if !bypass_bsearch {
            if let Some(ind_ref) = rg.shared_indirect {
                let prev_cur = pos.ins().iconst(types::I64, -(rg.member_idx as i64 + 1));
                let mut args = SmallBlockArgs::new();
                args.push(untagged.into());
                args.push(cur_jl.into());
                args.push(prev_cur.into());
                if ind_ref.has_link_param {
                    let tail = tail_ctx
                        .as_deref_mut()
                        .expect("tail_ctx present when ind_ref.has_link_param");
                    let link0_ref = tail.links.alloc_pair_dynamic();
                    let link0_v = emit_tail_link_addr(pos, link0_ref);
                    args.push(link0_v.into());
                }
                promoted.push_jump_args(&mut args);
                page_cache.push_region_args_for_target(
                    pos,
                    ind_ref.has_sw_loop_params,
                    rg.trampolines.n_sw_loop_slots,
                    &mut args,
                );
                if let Some(m) = rg.checked_mask {
                    args.push(m.into());
                }
                pos.ins().jump(ind_ref.blk, &args);
                return;
            }
        }
        if let Some(tail) = tail_ctx.as_deref_mut() {
            promoted.flush_for_tail(pos, x_ptr, trusted_mem);
            let pt = promoted.passthrough_or_reload(pos, x_ptr, trusted_mem);
            emit_jump_pic_or_ras(
                pos,
                tail,
                is_ret,
                untagged,
                cur_jl,
                -(rg.member_idx as i64 + 1),
                pt,
            );
        } else {
            emit_host_done_pc_val(
                pos,
                ctx_ptr,
                x_ptr,
                cur_jl,
                untagged,
                cur_tag,
                promoted,
                trusted_mem,
            );
        }
    } else if let Some(tail) = tail_ctx.as_deref_mut() {
        if flow.v1_ro_sealed && is_blr {
            emit_ras_push_external(pos, tail, end_pc, trusted_mem);
        }
        promoted.flush_for_tail(pos, x_ptr, trusted_mem);
        let pt = promoted.passthrough_or_reload(pos, x_ptr, trusted_mem);
        emit_jump_pic_or_ras(pos, tail, is_ret, untagged, cur_jl, -1, pt);
    } else {
        emit_host_done_pc_val(
            pos,
            ctx_ptr,
            x_ptr,
            cur_jl,
            untagged,
            None,
            promoted,
            trusted_mem,
        );
    }
}

/// Emit the `TermSvc` fast-path + fallback state machine:
/// - Flushes promoted registers and stores `flow.end_pc` to `regs.pc`
/// - When `syscall_sig_ref` is available and `ctx.syscall_fast_fn != 0`, invokes
///   the host fast-syscall callback; if handled (`!= 0`), reloads registers updated
///   by the syscall and continues intra-region, via `TailLink`, or returns `CODE_DONE`
/// - Otherwise falls back to returning `CODE_SYSCALL` to the host
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_svc_exit(
    pos: &mut FuncCursor<'_>,
    pc_rel: &mut PcRelEmitter<'_>,
    flow: &mut MemberFlow<'_>,
    tail_ctx: &mut Option<&mut TailExitCtx>,
    syscall_sig_ref: Option<SigRef>,
    ctx_ptr: Value,
    x_ptr: Value,
    cur_jl: Value,
    promoted: &PromotedState<'_>,
    page_cache: &PageCacheState,
    trusted_mem: MemFlagsData,
) {
    promoted.flush_to_host(pos, x_ptr, trusted_mem);
    let end_pc_u64 = flow.end_pc;
    let cur_tag = flow.cur_tag();
    let pc_v = pc_rel.emit_pc_va(pos, end_pc_u64);
    pos.ins().store(trusted_mem, pc_v, x_ptr, SLOT_PC_OFF);

    if let Some(c_sig_ref) = syscall_sig_ref {
        let fn_ptr = pos
            .ins()
            .load(types::I64, trusted_mem, ctx_ptr, CTX_SYSCALL_FAST_FN_OFF);
        let svc_call_blk = pos.func.dfg.make_block();
        let svc_handled_blk = pos.func.dfg.make_block();
        let svc_exit_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(svc_call_blk);
        pos.func.layout.append_block(svc_handled_blk);
        pos.func.layout.append_block(svc_exit_blk);
        pos.ins()
            .brif(fn_ptr, svc_call_blk, &[], svc_exit_blk, &[]);

        pos.goto_bottom(svc_call_blk);
        let call_inst = pos.ins().call_indirect(c_sig_ref, fn_ptr, &[ctx_ptr]);
        let handled = pos.func.dfg.inst_results(call_inst)[0];
        pos.ins()
            .brif(handled, svc_handled_blk, &[], svc_exit_blk, &[]);

        pos.goto_bottom(svc_handled_blk);
        if let Some(rg) = &mut flow.region {
            if let Some(&t_idx) = rg.pc_to_member.get(&end_pc_u64) {
                // Intra-region continuation: reload ALL promoted regs from `x_ptr`
                // (including `x0` updated by host syscall!) and enter `checked_entry[t_idx]`.
                let ce = rg
                    .trampolines
                    .get_or_create_checked(pos.func, promoted.plan, t_idx);
                let prev_cur = pos.ins().iconst(types::I64, -(rg.member_idx as i64 + 1));
                let mut args = SmallBlockArgs::new();
                args.push(cur_jl.into());
                args.push(prev_cur.into());
                promoted
                    .plan
                    .load_init(pos, x_ptr, None, trusted_mem, &mut args);
                page_cache.push_region_args_reset_sw_for_target(
                    pos,
                    rg.trampolines.member_has_sw_loop(t_idx),
                    rg.trampolines.n_sw_loop_slots,
                    &mut args,
                );
                if let Some(m) = rg.checked_mask {
                    args.push(m.into());
                }
                pos.ins().jump(ce, &args);
            } else if let Some(tail) = tail_ctx.as_deref_mut() {
                // Reload `(sp, fp, x0, x1)` from `x_ptr` (picking up syscall's
                // updated `x0` and avoiding caller-save spills across `call_indirect`).
                let post_pt = PassthroughRegs::load_from_mem(pos, x_ptr, trusted_mem);
                emit_tail_link_exit(
                    pos,
                    tail,
                    cur_jl,
                    end_pc_u64,
                    cur_tag.map(CurTag::Const),
                    post_pt,
                );
            } else {
                flow.write_cur_if_region(pos, ctx_ptr, trusted_mem);
                emit_return_code(pos, cur_jl, CODE_DONE);
            }
        } else if let Some(tail) = tail_ctx.as_deref_mut() {
            let post_pt = PassthroughRegs::load_from_mem(pos, x_ptr, trusted_mem);
            emit_tail_link_exit(
                pos,
                tail,
                cur_jl,
                end_pc_u64,
                None,
                post_pt,
            );
        } else {
            emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
            emit_return_code(pos, cur_jl, CODE_DONE);
        }

        pos.goto_bottom(svc_exit_blk);
    }

    flow.write_cur_on_exit(pos, ctx_ptr, trusted_mem);
    emit_return_code(pos, cur_jl, CODE_SYSCALL);
}

/// Emit a tiny jump to the per-function/per-region `SharedTailExit` epilogue.
/// Static `TailLink` slots permanently carry `target_pc` at `TL_TARGET_PC_OFF`,
/// so no `target_pc` immediate or `PcRel` relocation is emitted at the call site.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tail_link_exit(
    pos: &mut FuncCursor<'_>,
    tail: &mut TailExitCtx,
    cur_jl: Value,
    target_pc: u64,
    cur_tag: Option<CurTag>,
    pt: PassthroughRegs,
) {
    let link_ref = tail.links.alloc_static(target_pc);
    let link_v = emit_tail_link_addr(pos, link_ref);
    let has_cur = tail.is_region;
    let tag_arg = if has_cur {
        Some(match cur_tag {
            Some(CurTag::Const(c)) => pos.ins().iconst(types::I64, c),
            Some(CurTag::Dyn(v)) => v,
            None => pos.ins().iconst(types::I64, 0),
        })
    } else {
        None
    };
    let ste = SharedTailExit::get_or_create(&mut tail.shared, pos.func, has_cur);
    let blk = ste.blk;
    if let Some(tv) = tag_arg {
        pos.ins().jump(
            blk,
            &[
                link_v.into(),
                cur_jl.into(),
                tv.into(),
                pt.sp.into(),
                pt.fp.into(),
                pt.x0.into(),
                pt.x1.into(),
            ],
        );
    } else {
        pos.ins().jump(
            blk,
            &[
                link_v.into(),
                cur_jl.into(),
                pt.sp.into(),
                pt.fp.into(),
                pt.x0.into(),
                pt.x1.into(),
            ],
        );
    }
}


/// Shared per-region cold budget/IRQ/staleness stop block (`CODE_DONE_STOP`).
/// Receives `(cur_jl: I64, prev_cur: I64, start_pc: I64, rw_written_x..., rw_written_v...)`
/// so all member trampolines share ONE flush+return epilogue instead of duplicating
/// up to 32-57 separate `stop_blk`s per region!
pub(crate) struct SharedStopExit {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) jl_param: Value,
    pub(crate) prev_cur_param: Value,
    pub(crate) pc_param: Value,
    pub(crate) written_x_slots: SmallSlotList,
    pub(crate) x_params: [Option<Value>; 32],
    pub(crate) written_v_slots: SmallSlotList,
    pub(crate) v_params: [Option<Value>; 32],
}

impl SharedStopExit {
    pub(crate) fn get_or_create<'a>(
        slot: &'a mut Option<Self>,
        func: &mut Function,
        plan: &PromotedPlan,
    ) -> &'a Self {
        if slot.is_none() {
            let blk = func.dfg.make_block();
            let jl_param = func.dfg.append_block_param(blk, types::I64);
            let prev_cur_param = func.dfg.append_block_param(blk, types::I64);
            let pc_param = func.dfg.append_block_param(blk, types::I64);
            let mut written_x_slots = SmallSlotList::new();
            let mut x_params = [None; 32];
            for &s in &plan.rw_x_slots {
                if is_passthrough_x(s) || plan.written_x[s as usize] {
                    let idx = written_x_slots.len();
                    written_x_slots.push(s);
                    x_params[idx] = Some(func.dfg.append_block_param(blk, types::I64));
                }
            }
            let mut written_v_slots = SmallSlotList::new();
            let mut v_params = [None; 32];
            for &s in &plan.rw_v_slots {
                if plan.written_v[s as usize] {
                    let idx = written_v_slots.len();
                    written_v_slots.push(s);
                    v_params[idx] = Some(func.dfg.append_block_param(blk, types::I8X16));
                }
            }
            *slot = Some(Self {
                blk,
                jl_param,
                prev_cur_param,
                pc_param,
                written_x_slots,
                x_params,
                written_v_slots,
                v_params,
            });
        }
        slot.as_ref().unwrap()
    }

    pub(crate) fn build_args(
        &self,
        cur_jl: Value,
        prev_cur: Value,
        start_pc: Value,
        promoted: &PromotedState<'_>,
    ) -> SmallBlockArgs {
        let mut args = SmallBlockArgs::new();
        args.push(cur_jl.into());
        args.push(prev_cur.into());
        args.push(start_pc.into());
        for &s in &self.written_x_slots {
            args.push(
                promoted.cur_x[s as usize]
                    .expect("promoted written x slot")
                    .into(),
            );
        }
        for &s in &self.written_v_slots {
            args.push(
                promoted.cur_v[s as usize]
                    .expect("promoted written v slot")
                    .into(),
            );
        }
        args
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_block(
        self,
        pos: &mut FuncCursor<'_>,
        ctx_ptr: Value,
        x_ptr: Value,
        plan: &PromotedPlan,
        entry_ro_x: &[Option<Value>; 36],
        trusted_mem: MemFlagsData,
    ) {
        pos.func.layout.append_block(self.blk);
        pos.func.layout.set_cold(self.blk);
        pos.goto_bottom(self.blk);
        for (i, &s) in self.written_x_slots.iter().enumerate() {
            let val = self.x_params[i].expect("stop x param");
            pos.ins().store(trusted_mem, val, x_ptr, (s as i32) * 8);
        }
        for &s in &plan.ro_x_slots {
            if is_passthrough_x(s) {
                if let Some(val) = entry_ro_x[s as usize] {
                    pos.ins().store(trusted_mem, val, x_ptr, (s as i32) * 8);
                }
            }
        }
        for (i, &s) in self.written_v_slots.iter().enumerate() {
            let val = self.v_params[i].expect("stop v param");
            pos.ins()
                .store(trusted_mem, val, x_ptr, SLOT_V0_OFF + (s as i32) * 16);
        }
        emit_store_cur_tag(pos, ctx_ptr, self.prev_cur_param, trusted_mem);
        pos.ins()
            .store(trusted_mem, self.pc_param, x_ptr, SLOT_PC_OFF);
        emit_return_code(pos, self.jl_param, CODE_DONE_STOP);
    }
}

/// Shared per-function / per-region cold hand-back block.
/// Receives `(op_k_or_packed: I64, cur_jl: I64, rw_written_x..., rw_written_v...)`
/// so every memory/atomic/exact-FP guard across an entire `v2` region shares a
/// single flush+return epilogue while preserving exact register values and exact
/// `cur_tag = -(m + 1)` packed into `((-(m + 1)) << 8) | (op_k & 0xff)`.
pub(crate) struct SharedHandback {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) op_k_param: Value,
    pub(crate) jl_param: Value,
    pub(crate) written_x_slots: SmallSlotList,
    pub(crate) x_params: [Option<Value>; 32],
    pub(crate) written_v_slots: SmallSlotList,
    pub(crate) v_params: [Option<Value>; 32],
}

impl SharedHandback {
    pub(crate) fn get_or_create<'a>(
        slot: &'a mut Option<Self>,
        func: &mut Function,
        plan: &PromotedPlan,
    ) -> &'a Self {
        if slot.is_none() {
            let blk = func.dfg.make_block();
            let op_k_param = func.dfg.append_block_param(blk, types::I64);
            let jl_param = func.dfg.append_block_param(blk, types::I64);
            let mut written_x_slots = SmallSlotList::new();
            let mut x_params = [None; 32];
            for &s in &plan.rw_x_slots {
                if is_passthrough_x(s) || plan.written_x[s as usize] {
                    let idx = written_x_slots.len();
                    written_x_slots.push(s);
                    x_params[idx] = Some(func.dfg.append_block_param(blk, types::I64));
                }
            }
            let mut written_v_slots = SmallSlotList::new();
            let mut v_params = [None; 32];
            for &s in &plan.rw_v_slots {
                if plan.written_v[s as usize] {
                    let idx = written_v_slots.len();
                    written_v_slots.push(s);
                    v_params[idx] = Some(func.dfg.append_block_param(blk, types::I8X16));
                }
            }
            *slot = Some(Self {
                blk,
                op_k_param,
                jl_param,
                written_x_slots,
                x_params,
                written_v_slots,
                v_params,
            });
        }
        slot.as_ref().unwrap()
    }

    pub(crate) fn build_args(
        &self,
        op_k_val: Value,
        cur_jl: Value,
        promoted: &PromotedState<'_>,
    ) -> SmallBlockArgs {
        let mut args = SmallBlockArgs::new();
        args.push(op_k_val.into());
        args.push(cur_jl.into());
        for &s in &self.written_x_slots {
            args.push(
                promoted.cur_x[s as usize]
                    .expect("promoted written x slot")
                    .into(),
            );
        }
        for &s in &self.written_v_slots {
            args.push(
                promoted.cur_v[s as usize]
                    .expect("promoted written v slot")
                    .into(),
            );
        }
        args
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_block(
        self,
        pos: &mut FuncCursor<'_>,
        ctx_ptr: Value,
        x_ptr: Value,
        is_region: bool,
        plan: &PromotedPlan,
        entry_ro_x: &[Option<Value>; 36],
        trusted_mem: MemFlagsData,
    ) {
        pos.func.layout.append_block(self.blk);
        pos.func.layout.set_cold(self.blk);
        pos.goto_bottom(self.blk);
        for (i, &s) in self.written_x_slots.iter().enumerate() {
            let val = self.x_params[i].expect("hb x param");
            pos.ins().store(trusted_mem, val, x_ptr, (s as i32) * 8);
        }
        for &s in &plan.ro_x_slots {
            if is_passthrough_x(s) {
                if let Some(val) = entry_ro_x[s as usize] {
                    pos.ins().store(trusted_mem, val, x_ptr, (s as i32) * 8);
                }
            }
        }
        for (i, &s) in self.written_v_slots.iter().enumerate() {
            let val = self.v_params[i].expect("hb v param");
            pos.ins()
                .store(trusted_mem, val, x_ptr, SLOT_V0_OFF + (s as i32) * 16);
        }
        if is_region {
            let tag = pos.ins().sshr_imm_u(self.op_k_param, 8);
            let op_k = pos.ins().band_imm_s(self.op_k_param, 0xff);
            emit_store_cur_tag(pos, ctx_ptr, tag, trusted_mem);
            let shifted = pos.ins().ishl_imm_u(self.jl_param, 8);
            let res = pos.ins().bor(shifted, op_k);
            pos.ins().return_(&[res]);
        } else {
            emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
            let shifted = pos.ins().ishl_imm_u(self.jl_param, 8);
            let res = pos.ins().bor(shifted, self.op_k_param);
            pos.ins().return_(&[res]);
        }
    }
}


/// Emit single-branch hand-back on `fail_nz != 0` via the shared per-member
/// `member_hb_blk` (through a tiny cold flag-pack stub when `live_flags != NO_VAL`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_single_branch_handback(
    pos: &mut FuncCursor<'_>,
    fail_nz: Value,
    x_ptr: Value,
    cur_jl: Value,
    op_k: i64,
    live_flags: u16,
    flags_repr: &[Option<LazyFlag>],
    promoted: &PromotedState<'_>,
    shared_hb: &mut Option<SharedHandback>,
    trusted_mem: MemFlagsData,
) -> Result<(), WireError> {
    let fast_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(fast_blk);

    if live_flags == NO_VAL {
        let op_k_val = pos.ins().iconst(types::I64, op_k);
        let hb = SharedHandback::get_or_create(shared_hb, pos.func, promoted.plan);
        let hb_blk = hb.blk;
        let hb_args = hb.build_args(op_k_val, cur_jl, promoted);
        pos.ins().brif(fail_nz, hb_blk, &hb_args, fast_blk, &[]);
    } else {
        let flag_stub = pos.func.dfg.make_block();
        pos.func.layout.append_block(flag_stub);
        pos.func.layout.set_cold(flag_stub);
        pos.ins().brif(fail_nz, flag_stub, &[], fast_blk, &[]);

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
    Ok(())
}

