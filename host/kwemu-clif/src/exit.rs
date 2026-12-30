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
    CODE_DONE, CODE_SYSCALL, CTX_BLOCK_OP_TGEN_OFF, CTX_CPU_PTR_OFF, CTX_CUR_FN_OFF,
    CTX_CUR_PTR_OFF, CTX_CUR_SLOT_PTR_OFF, CTX_NATIVE_XFER_PTR_OFF, CTX_PENDING_LINK_OFF,
    CTX_RAS_DEPTH_OFF, CTX_RAS_OFF, CTX_RAS_TOP_OFF, CTX_SYSCALL_FAST_FN_OFF, CTX_TLB_X_PTR_OFF,
    CTX_XTLB_SET_MASK_OFF, CTX_XTLB_STRIDE_GEN_OFF, NATIVE_XFER_MASK, SLOT_NZCV_OFF, SLOT_PC_OFF,
    SLOT_V0_OFF, TL_ENTRY_NINSN_OFF, TL_SLOT_WORD_OFF, TL_TARGET_FN_OFF, TL_TARGET_PC_OFF,
};
use crate::arena::{PC_REL_RELOC_NS, TAIL_LINK_RELOC_NS, TailLinkBump, TailLinkRef};
use crate::builder::emit_pack_nzcv;
use crate::plan::{
    LazyFlag, PageCacheState, PassthroughRegs, PromotedPlan, PromotedState, is_passthrough_x,
};
use crate::wire::{DecodedMemberV2, NO_VAL, WireError};

/// Emits guest PC values either directly as immediate `iconst` (`Direct`) or as
/// deduplicated `PC_REL_RELOC_NS` symbolic relocations (`Relocatable`) so the
/// compiled machine code can be rebased to any ASLR `new_pc_base` with matching
/// page offset (`(new_pc_base & 0xfff) == (pc_base & 0xfff)`).
pub(crate) enum PcRelEmitter {
    Direct {
        pc_base: u64,
    },
    Relocatable {
        pc_base: u64,
        deltas: Vec<u64>,
        dedup: HashMap<u64, GlobalValue>,
    },
}

impl PcRelEmitter {
    pub(crate) fn new(pc_base: u64, relocatable: bool) -> Self {
        if relocatable {
            Self::Relocatable {
                pc_base,
                deltas: Vec::new(),
                dedup: HashMap::new(),
            }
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
            Self::Relocatable { deltas, dedup, .. } => {
                let gv = if let Some(&gv) = dedup.get(&delta) {
                    gv
                } else {
                    let idx = deltas.len() as u32;
                    deltas.push(delta);
                    let name_ref = pos
                        .func
                        .declare_imported_user_function(UserExternalName::new(PC_REL_RELOC_NS, idx));
                    let gv = pos.func.create_global_value(GlobalValueData::Symbol {
                        name: ExternalName::user(name_ref),
                        offset: Imm64::new(0),
                        colocated: false,
                        tls: false,
                    });
                    dedup.insert(delta, gv);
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

    pub(crate) fn into_deltas(self) -> Vec<u64> {
        match self {
            Self::Direct { .. } => Vec::new(),
            Self::Relocatable { deltas, .. } => deltas,
        }
    }
}

pub(crate) type TrampolineEntry = (
    cranelift_codegen::ir::Block,
    Value,
    Value,
    [Option<Value>; 36],
    [Option<Value>; 32],
    [Option<Value>; 2],
    Option<Value>,
);


pub(crate) struct RegionTrampolines {
    pub(crate) checked: Vec<Option<TrampolineEntry>>,
    pub(crate) fwd: Vec<Option<TrampolineEntry>>,
    pub(crate) use_sp_cache: bool,
    pub(crate) use_fp_cache: bool,
    pub(crate) track_checked_mask: bool,
}

impl RegionTrampolines {
    pub(crate) fn new(
        n_members: usize,
        use_sp_cache: bool,
        use_fp_cache: bool,
        track_checked_mask: bool,
    ) -> Self {
        Self {
            checked: vec![None; n_members],
            fwd: vec![None; n_members],
            use_sp_cache,
            use_fp_cache,
            track_checked_mask,
        }
    }

    pub(crate) fn append_page_params(
        &self,
        func: &mut Function,
        blk: cranelift_codegen::ir::Block,
    ) -> [Option<Value>; 2] {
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
        [sp, fp]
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

    fn make_trampoline_entry(&self, func: &mut Function, plan: &PromotedPlan) -> TrampolineEntry {
        let blk = func.dfg.make_block();
        let jl = func.dfg.append_block_param(blk, types::I64);
        let prev_cur = func.dfg.append_block_param(blk, types::I64);
        let (px, pv_reg) = plan.append_block_params(func, blk);
        let pv = self.append_page_params(func, blk);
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
        let entry = self.make_trampoline_entry(func, plan);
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
        let entry = self.make_trampoline_entry(func, plan);
        let blk = entry.0;
        self.fwd[idx] = Some(entry);
        blk
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SharedIndirectRef {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) has_link_param: bool,
    pub(crate) has_is_ret_param: bool,
}

pub(crate) struct RegionMemberFlow<'a> {
    pub(crate) member_idx: usize,
    pub(crate) ro_sealed: bool,
    pub(crate) checked_mask: Option<Value>,
    pub(crate) member_bodies: &'a [cranelift_codegen::ir::Block],
    pub(crate) member_n_insns: &'a [u16],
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
    pc_rel: &mut PcRelEmitter,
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

pub(crate) fn emit_jump_to_region_member(
    pos: &mut FuncCursor<'_>,
    rg: &mut RegionMemberFlow<'_>,
    target_idx: usize,
    jl: Value,
    promoted: &PromotedState<'_>,
    page_cache: &PageCacheState,
    no_budget: bool,
) {
    if target_idx > rg.member_idx {
        // Strictly forward edge in RPO order: cannot close a cycle without a
        // back-edge or indirect branch, so skip the `*irqp != 0` poll.
        // Note: when `!rg.ro_sealed`, we MUST still go through `fwd` for the
        // `checked_mask` + `Block.op`/`tgen` staleness check even if `no_budget`.
        if no_budget && rg.ro_sealed {
            let mut args: Vec<BlockArg> =
                Vec::with_capacity(4 + promoted.plan.x_slots.len() + promoted.plan.v_slots.len());
            args.push(jl.into());
            promoted.push_jump_args(&mut args);
            page_cache.push_region_args(&mut args);
            if let Some(m) = rg.checked_mask {
                args.push(m.into());
            }
            pos.ins().jump(rg.member_bodies[target_idx], &args);
        } else {
            let fe = rg
                .trampolines
                .get_or_create_fwd(pos.func, promoted.plan, target_idx);
            let prev_cur = pos.ins().iconst(types::I64, -(rg.member_idx as i64 + 1));
            let mut args: Vec<BlockArg> =
                Vec::with_capacity(5 + promoted.plan.x_slots.len() + promoted.plan.v_slots.len());
            args.push(jl.into());
            args.push(prev_cur.into());
            promoted.push_jump_args(&mut args);
            page_cache.push_region_args(&mut args);
            if let Some(m) = rg.checked_mask {
                args.push(m.into());
            }
            pos.ins().jump(fe, &args);
        }
    } else {
        // Back-edge (t <= m): full `*irqp != 0` + budget (+ `!ro_sealed` staleness) check.
        let ce = rg
            .trampolines
            .get_or_create_checked(pos.func, promoted.plan, target_idx);
        let prev_cur = pos.ins().iconst(types::I64, -(rg.member_idx as i64 + 1));
        let mut args: Vec<BlockArg> =
            Vec::with_capacity(5 + promoted.plan.x_slots.len() + promoted.plan.v_slots.len());
        args.push(jl.into());
        args.push(prev_cur.into());
        promoted.push_jump_args(&mut args);
        page_cache.push_region_args(&mut args);
        if let Some(m) = rg.checked_mask {
            args.push(m.into());
        }
        pos.ins().jump(ce, &args);
    }
}

/// Emit O(log N) balanced binary search over `sorted_targets` to dispatch
/// in-region `RET` / `BR` indirect branches directly to `checked_entries[t]`.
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
    let emit_hit =
        |pos: &mut FuncCursor<'_>, trampolines: &mut RegionTrampolines, midx: usize| {
            let ce = trampolines.get_or_create_checked(pos.func, promoted.plan, midx);
            let mut args: Vec<BlockArg> =
                Vec::with_capacity(5 + promoted.plan.x_slots.len() + promoted.plan.v_slots.len());
            args.push(cur_jl.into());
            args.push(prev_cur.into());
            promoted.push_jump_args(&mut args);
            page_cache.push_region_args(&mut args);
            if let Some(m) = checked_mask {
                args.push(m.into());
            }
            pos.ins().jump(ce, &args);
        };
    if targets.is_empty() {
        pos.ins().jump(out_blk, &[]);
        return;
    }
    if targets.len() <= 3 {
        for &(tpc, midx) in targets {
            let eq = pos.ins().icmp_imm_s(IntCC::Equal, pc_val, tpc as i64);
            let hit_blk = pos.func.dfg.make_block();
            let next_blk = pos.func.dfg.make_block();
            pos.func.layout.append_block(hit_blk);
            pos.func.layout.append_block(next_blk);
            pos.ins().brif(eq, hit_blk, &[], next_blk, &[]);
            pos.goto_bottom(hit_blk);
            emit_hit(pos, trampolines, midx);
            pos.goto_bottom(next_blk);
        }
        pos.ins().jump(out_blk, &[]);
        return;
    }
    let mid = targets.len() / 2;
    let (mid_pc, mid_idx) = targets[mid];
    let eq = pos.ins().icmp_imm_s(IntCC::Equal, pc_val, mid_pc as i64);
    let hit_blk = pos.func.dfg.make_block();
    let neq_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(hit_blk);
    pos.func.layout.append_block(neq_blk);
    pos.ins().brif(eq, hit_blk, &[], neq_blk, &[]);

    pos.goto_bottom(hit_blk);
    emit_hit(pos, trampolines, mid_idx);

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
    emit_indirect_bsearch(
        pos,
        pc_val,
        &targets[..mid],
        out_blk,
        trampolines,
        cur_jl,
        prev_cur,
        promoted,
        page_cache,
        checked_mask,
    );
    pos.goto_bottom(hi_blk);
    emit_indirect_bsearch(
        pos,
        pc_val,
        &targets[mid + 1..],
        out_blk,
        trampolines,
        cur_jl,
        prev_cur,
        promoted,
        page_cache,
        checked_mask,
    );
}

/// Emit the `!ro_sealed` per-region-call `checked_mask` + `Block.op`/`Block.tgen`/`tlb_x`
/// staleness check on cross-member transition into `member_idx`.
///
/// Fast path: single bit test `(cur_mask & (1 << member_idx)) != 0` skips the memory
/// check once `member_idx` has been validated during this region invocation.
/// Cold check path: loads `Block.op` and `Block.tgen` from `cpu_ptr + block_off` and
/// both 2-way `tlb_x` generation slots; jumps to `stop_blk` (before budget decrement)
/// if stale, otherwise sets bit `member_idx` in `checked_mask` and continues.
pub(crate) fn emit_non_ro_stale_check(
    pos: &mut FuncCursor<'_>,
    ctx_ptr: Value,
    mem: &DecodedMemberV2,
    member_idx: usize,
    cur_mask: Value,
    stop_blk: cranelift_codegen::ir::Block,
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
    let is_stale = pos.ins().bor(op_bad, tgen_bad);

    let updated_mask = pos.ins().bor_imm_s(cur_mask, bit);
    pos.ins()
        .brif(is_stale, stop_blk, &[], valid_blk, &[updated_mask.into()]);

    pos.goto_bottom(valid_blk);
    new_mask
}

/// Probe a 32-byte `TailLink` slot at `slot_ptr` against `expected_pc`.
/// Returns `(target_fn, hit_cond)` where `hit_cond = (target_fn != 0) && (target_pc == expected_pc)`.
#[inline]
fn emit_link_slot_match(
    pos: &mut FuncCursor<'_>,
    slot_ptr: Value,
    expected_pc: Value,
    trusted_mem: MemFlagsData,
) -> (Value, Value) {
    let tfn = pos
        .ins()
        .load(types::I64, trusted_mem, slot_ptr, TL_TARGET_FN_OFF);
    let tpc = pos
        .ins()
        .load(types::I64, trusted_mem, slot_ptr, TL_TARGET_PC_OFF);
    let fn_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, tfn, 0);
    let pc_ok = pos.ins().icmp(IntCC::Equal, tpc, expected_pc);
    let hit = pos.ins().band(fn_nz, pc_ok);
    (tfn, hit)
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

pub(crate) enum TailTarget {
    Static(u64),
    Dynamic(Value),
}

pub(crate) enum CurTag {
    Const(i64),
    Dyn(Value),
}

/// Shared per-function / per-region pure native tail-call epilogue
/// (`(link_ptr: I64, cur_jl: I64, [cur_tag: I64], target_pc: I64)`).
///
/// Deduplicating all external exits into ONE shared 3-block epilogue eliminates
/// ~40 blocks and ~500 CLIF instructions per 16-member region (zero compile-time
/// or I-cache bloat) while keeping hot cross-region jumps at a direct native
/// `return_call_indirect` (`br x_target` on ARM64).
pub(crate) struct SharedTailExit {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) link_param: Value,
    pub(crate) jl_param: Value,
    pub(crate) tag_param: Option<Value>,
    pub(crate) pc_param: Value,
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
            let pc_param = func.dfg.append_block_param(blk, types::I64);
            let pt_params = PassthroughRegs::append_block_params(func, blk);
            *slot = Some(Self {
                blk,
                link_param,
                jl_param,
                tag_param,
                pc_param,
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
        trusted_mem: MemFlagsData,
    ) {
        pos.func.layout.append_block(self.blk);
        pos.goto_bottom(self.blk);

        let link_v = self.link_param;
        let cur_jl = self.jl_param;
        let pc_val = self.pc_param;
        let pt = self.pt_params;

        let (target_fn, c1) = emit_link_slot_match(pos, link_v, pc_val, trusted_mem);
        let en = pos
            .ins()
            .load(types::I64, trusted_mem, link_v, TL_ENTRY_NINSN_OFF);
        let target_ninsn = pos.ins().ushr_imm_u(en, 32);
        let jl_ok = pos
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, cur_jl, target_ninsn);
        let can_tail = if let Some(ip) = irqp_ptr {
            let irq_w = pos.ins().load(types::I32, trusted_mem, ip, 0);
            let irq_ok = pos.ins().icmp_imm_s(IntCC::Equal, irq_w, 0);
            let c2 = pos.ins().band(irq_ok, jl_ok);
            pos.ins().band(c1, c2)
        } else {
            pos.ins().band(c1, jl_ok)
        };

        let tail_blk = pos.func.dfg.make_block();
        let miss_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(tail_blk);
        pos.func.layout.append_block(miss_blk);
        pos.func.layout.set_cold(miss_blk);
        pos.ins().brif(can_tail, tail_blk, &[], miss_blk, &[]);

        // Hot direct native tail-call path (v2 region target only: target always
        // writes its own `-(m+1)` to `*cur_ptr`, `entry_m` is packed in bits 56..63
        // of `next_jl_entry`, and `(sp, fp, x0, x1)` stay live in integer arg regs!).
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

        // Cold miss path: flush passthrough regs, commit `*cur_ptr`, `regs.pc`, `ctx.pending_link`.
        pos.goto_bottom(miss_blk);
        pt.store_to_mem(pos, x_ptr, trusted_mem);
        if let Some(tag_v) = self.tag_param {
            emit_store_cur_tag(pos, ctx_ptr, tag_v, trusted_mem);
        } else {
            emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
        }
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

        let (tfn, ras_hit) = emit_link_slot_match(pos, entry_ptr, ras.npc_param, trusted_mem);

        let ras_hit_blk = pos.func.dfg.make_block();
        pos.func.layout.append_block(ras_hit_blk);
        pos.ins()
            .brif(ras_hit, ras_hit_blk, &[], pic.blk, &pic_fallback_args);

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
    pos.goto_bottom(pic.blk);

    let link0 = pic.link0_param;
    let npc = pic.npc_param;
    let cur_jl = pic.jl_param;
    let cur_tag = pic.tag_param;
    let ppt = pic.pt_params;

    let (tfn0, hit0) = emit_link_slot_match(pos, link0, npc, trusted_mem);

    let check1_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(check1_blk);
    pos.ins().brif(
        hit0,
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
    let (tfn1, hit1) = emit_link_slot_match(pos, link1, npc, trusted_mem);

    let pic_miss_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(pic_miss_blk);
    pos.func.layout.set_cold(pic_miss_blk);
    pos.ins().brif(
        hit1,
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
    // probe the per-vCPU 2048-entry direct-mapped `native_xfer` cache inline
    // before falling back to host with `pending_link = null`.
    pos.goto_bottom(pic_miss_blk);
    let fn0_is_zero = pos.ins().icmp_imm_s(IntCC::Equal, tfn0, 0);
    let fn1_is_zero = pos.ins().icmp_imm_s(IntCC::Equal, tfn1, 0);
    let has_empty = pos.ins().bor(fn0_is_zero, fn1_is_zero);

    let pic_fill_miss_blk = pos.func.dfg.make_block();
    let nx_probe_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(pic_fill_miss_blk);
    pos.func.layout.set_cold(pic_fill_miss_blk);
    pos.func.layout.append_block(nx_probe_blk);
    pos.func.layout.set_cold(nx_probe_blk);
    pos.ins()
        .brif(has_empty, pic_fill_miss_blk, &[], nx_probe_blk, &[]);

    pos.goto_bottom(pic_fill_miss_blk);
    let pending = pos.ins().select(fn0_is_zero, link0, link1);
    pos.ins().jump(
        miss_blk,
        &[
            pending.into(),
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
    let s13 = pos.ins().ushr_imm_u(npc, 13);
    let x = pos.ins().bxor(s2, s13);
    let idx = pos.ins().band_imm_s(x, NATIVE_XFER_MASK as i64);
    let off = pos.ins().ishl_imm_u(idx, 5); // * 32 (sizeof TailLink)
    let nx_entry = pos.ins().iadd(nx_ptr, off);
    let (ntfn, nx_hit) = emit_link_slot_match(pos, nx_entry, npc, trusted_mem);
    pos.ins().brif(
        nx_hit,
        dispatch_blk,
        &[
            ntfn.into(),
            nx_entry.into(),
            cur_jl.into(),
            cur_tag.into(),
            npc.into(),
            ppt.sp.into(),
            ppt.fp.into(),
            ppt.x0.into(),
            ppt.x1.into(),
        ],
        miss_blk,
        &nx_miss_args,
    );

    // Shared tail-dispatch block: check budget (+ IRQ only if `no_budget`), update cur_slot + cur_fn, tail-call!
    pos.func.layout.append_block(dispatch_blk);
    pos.goto_bottom(dispatch_blk);
    let en = pos
        .ins()
        .load(types::I64, trusted_mem, d_entry, TL_ENTRY_NINSN_OFF);
    let target_ninsn = pos.ins().ushr_imm_u(en, 32);
    let jl_ok = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, d_jl, target_ninsn);
    let can_go = if let Some(ip) = irqp_ptr {
        let irq_w = pos.ins().load(types::I32, trusted_mem, ip, 0);
        let irq_ok = pos.ins().icmp_imm_s(IntCC::Equal, irq_w, 0);
        pos.ins().band(irq_ok, jl_ok)
    } else {
        jl_ok
    };

    let tail_go_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(tail_go_blk);
    let null_pending = pos.ins().iconst(types::I64, 0);
    pos.ins().brif(
        can_go,
        tail_go_blk,
        &[],
        miss_blk,
        &[
            null_pending.into(),
            d_jl.into(),
            d_tag.into(),
            d_npc.into(),
            d_pt.sp.into(),
            d_pt.fp.into(),
            d_pt.x0.into(),
            d_pt.x1.into(),
        ],
    );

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
    pc_rel: &mut PcRelEmitter,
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
    pc_rel: &mut PcRelEmitter,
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
            emit_tail_link_exit(
                pos,
                pc_rel,
                tail,
                cur_jl,
                TailTarget::Static(target_pc),
                cur_tag.map(CurTag::Const),
                promoted.passthrough(),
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
        emit_tail_link_exit(
            pos,
            pc_rel,
            tail,
            cur_jl,
            TailTarget::Static(target_pc),
            None,
            promoted.passthrough(),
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
    pc_rel: &mut PcRelEmitter,
    flow: &MemberFlow<'_>,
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
    if let Some(rg) = &flow.region {
        if rg.ro_sealed && is_blr {
            if let Some(tail) = tail_ctx.as_deref_mut() {
                emit_ras_push(pos, pc_rel, tail, rg, end_pc, no_budget, trusted_mem);
            }
        }
        if let Some(ind_ref) = rg.shared_indirect {
            let prev_cur = pos.ins().iconst(types::I64, -(rg.member_idx as i64 + 1));
            let mut args: Vec<BlockArg> = Vec::with_capacity(
                8 + promoted.plan.x_slots.len() + promoted.plan.v_slots.len(),
            );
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
                if ind_ref.has_is_ret_param {
                    let is_ret_v = pos.ins().iconst(types::I32, if is_ret { 1 } else { 0 });
                    args.push(is_ret_v.into());
                }
            }
            promoted.push_jump_args(&mut args);
            page_cache.push_region_args(&mut args);
            if let Some(m) = rg.checked_mask {
                args.push(m.into());
            }
            pos.ins().jump(ind_ref.blk, &args);
        } else if let Some(tail) = tail_ctx.as_deref_mut() {
            promoted.flush_for_tail(pos, x_ptr, trusted_mem);
            emit_jump_pic_or_ras(
                pos,
                tail,
                is_ret,
                untagged,
                cur_jl,
                -(rg.member_idx as i64 + 1),
                promoted.passthrough(),
            );
        } else {
            emit_host_done_pc_val(
                pos,
                ctx_ptr,
                x_ptr,
                cur_jl,
                untagged,
                flow.cur_tag(),
                promoted,
                trusted_mem,
            );
        }
    } else if let Some(tail) = tail_ctx.as_deref_mut() {
        if flow.v1_ro_sealed && is_blr {
            emit_ras_push_external(pos, tail, end_pc, trusted_mem);
        }
        promoted.flush_for_tail(pos, x_ptr, trusted_mem);
        emit_jump_pic_or_ras(
            pos,
            tail,
            is_ret,
            untagged,
            cur_jl,
            -1,
            promoted.passthrough(),
        );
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
    pc_rel: &mut PcRelEmitter,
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
                let mut args: Vec<BlockArg> = Vec::with_capacity(
                    5 + promoted.plan.x_slots.len() + promoted.plan.v_slots.len(),
                );
                args.push(cur_jl.into());
                args.push(prev_cur.into());
                promoted
                    .plan
                    .load_init(pos, x_ptr, None, trusted_mem, &mut args);
                page_cache.push_region_args(&mut args);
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
                    pc_rel,
                    tail,
                    cur_jl,
                    TailTarget::Static(end_pc_u64),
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
                pc_rel,
                tail,
                cur_jl,
                TailTarget::Static(end_pc_u64),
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
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_tail_link_exit(
    pos: &mut FuncCursor<'_>,
    pc_rel: &mut PcRelEmitter,
    tail: &mut TailExitCtx,
    cur_jl: Value,
    target: TailTarget,
    cur_tag: Option<CurTag>,
    pt: PassthroughRegs,
) {
    let link_ref = match target {
        TailTarget::Static(pc) => tail.links.alloc_static(pc),
        TailTarget::Dynamic(_) => tail.links.alloc_dynamic(),
    };
    let link_v = emit_tail_link_addr(pos, link_ref);
    let pc_v = match target {
        TailTarget::Static(pc) => pc_rel.emit_pc_va(pos, pc),
        TailTarget::Dynamic(v) => v,
    };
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
                pc_v.into(),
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
                pc_v.into(),
                pt.sp.into(),
                pt.fp.into(),
                pt.x0.into(),
                pt.x1.into(),
            ],
        );
    }
}


/// Shared per-member cold hand-back block (`member_hb_blk`).
/// Receives `(op_k: I64, cur_jl: I64, written_promoted_x..., written_promoted_v...)`
/// so every memory/atomic guard in a member shares a single flush+return epilogue
/// while preserving exact register values at each guard site.
pub(crate) struct SharedHandback {
    pub(crate) blk: cranelift_codegen::ir::Block,
    pub(crate) op_k_param: Value,
    pub(crate) jl_param: Value,
    pub(crate) written_x_slots: Vec<u8>,
    pub(crate) x_params: Vec<Value>,
    pub(crate) written_v_slots: Vec<u8>,
    pub(crate) v_params: Vec<Value>,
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
            let mut written_x_slots = Vec::new();
            let mut x_params = Vec::new();
            for &s in &plan.x_slots {
                if is_passthrough_x(s) || plan.written_x[s as usize] {
                    written_x_slots.push(s);
                    x_params.push(func.dfg.append_block_param(blk, types::I64));
                }
            }
            let mut written_v_slots = Vec::new();
            let mut v_params = Vec::new();
            for &s in &plan.v_slots {
                if plan.written_v[s as usize] {
                    written_v_slots.push(s);
                    v_params.push(func.dfg.append_block_param(blk, types::I8X16));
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
    ) -> Vec<BlockArg> {
        let mut args =
            Vec::with_capacity(2 + self.written_x_slots.len() + self.written_v_slots.len());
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

    pub(crate) fn emit_block(
        self,
        pos: &mut FuncCursor<'_>,
        ctx_ptr: Value,
        x_ptr: Value,
        cur_tag: Option<i64>,
        trusted_mem: MemFlagsData,
    ) {
        pos.func.layout.append_block(self.blk);
        pos.func.layout.set_cold(self.blk);
        pos.goto_bottom(self.blk);
        for (&s, &val) in self.written_x_slots.iter().zip(self.x_params.iter()) {
            pos.ins().store(trusted_mem, val, x_ptr, (s as i32) * 8);
        }
        for (&s, &val) in self.written_v_slots.iter().zip(self.v_params.iter()) {
            pos.ins()
                .store(trusted_mem, val, x_ptr, SLOT_V0_OFF + (s as i32) * 16);
        }
        if let Some(tag) = cur_tag {
            emit_store_cur_tag_imm(pos, ctx_ptr, tag, trusted_mem);
        } else {
            emit_v1_store_cur_neg1_if_nonnull(pos, ctx_ptr, trusted_mem);
        }
        let shifted = pos.ins().ishl_imm_u(self.jl_param, 8);
        let res = pos.ins().bor(shifted, self.op_k_param);
        pos.ins().return_(&[res]);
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

