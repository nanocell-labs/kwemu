// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Register promotion, passthrough GPRs, page-cache state, induction-variable
//! loop memory planning, and affine/coalesced hardware permission guard planning.

use cranelift_codegen::cursor::FuncCursor;
use cranelift_codegen::ir::{BlockArg, Function, InstBuilder, MemFlagsData, Value, types};
use std::collections::HashMap;
use std::ops::Deref;

use crate::abi::{SLOT_FP, SLOT_SP, SLOT_V0_OFF};
use crate::wire::{
    DecodedMemberV2, IrOp, MEM_PAIR_HI, MEM_PAIR_LO, MEM_SZ_MASK, NO_VAL, WireInst,
};

/// Stack-inline register slot list (`len <= 32`) replacing heap `Vec<u8>`s in
/// `PromotedPlan`, `SharedStopExit`, and `SharedHandback`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SmallSlotList {
    buf: [u8; 32],
    len: u8,
}

impl Default for SmallSlotList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmallSlotList {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            buf: [0u8; 32],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn from_slice(s: &[u8]) -> Self {
        debug_assert!(s.len() <= 32);
        let mut out = Self::new();
        out.buf[..s.len()].copy_from_slice(s);
        out.len = s.len() as u8;
        out
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len as usize]
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf[..self.len as usize]
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(crate) fn push(&mut self, v: u8) {
        debug_assert!((self.len as usize) < 32);
        self.buf[self.len as usize] = v;
        self.len += 1;
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, s: &[u8]) {
        let cur = self.len as usize;
        debug_assert!(cur + s.len() <= 32);
        self.buf[cur..cur + s.len()].copy_from_slice(s);
        self.len = (cur + s.len()) as u8;
    }

    #[inline]
    pub(crate) fn sort_unstable(&mut self) {
        self.as_mut_slice().sort_unstable();
    }

    #[inline]
    pub(crate) fn contains(&self, v: &u8) -> bool {
        self.as_slice().contains(v)
    }

    #[inline]
    pub(crate) fn iter(&self) -> std::slice::Iter<'_, u8> {
        self.as_slice().iter()
    }
}

impl Deref for SmallSlotList {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a SmallSlotList {
    type Item = &'a u8;
    type IntoIter = std::slice::Iter<'a, u8>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl PartialEq<Vec<u8>> for SmallSlotList {
    fn eq(&self, other: &Vec<u8>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<&[u8]> for SmallSlotList {
    fn eq(&self, other: &&[u8]) -> bool {
        self.as_slice() == *other
    }
}

/// Stack-backed `BlockArg` list (`capacity = 64`) eliminating all per-jump and
/// per-handback `Vec<BlockArg>` heap allocations (max args <= 40 in all paths).
#[derive(Clone, Copy)]
pub(crate) struct SmallBlockArgs {
    buf: [BlockArg; 64],
    len: usize,
}

impl Default for SmallBlockArgs {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmallBlockArgs {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            buf: [BlockArg::TryCallRet(0); 64],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub(crate) fn push(&mut self, arg: BlockArg) {
        debug_assert!(self.len < 64);
        self.buf[self.len] = arg;
        self.len += 1;
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, s: &[BlockArg]) {
        debug_assert!(self.len + s.len() <= 64);
        self.buf[self.len..self.len + s.len()].copy_from_slice(s);
        self.len += s.len();
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[BlockArg] {
        &self.buf[..self.len]
    }
}

impl Deref for SmallBlockArgs {
    type Target = [BlockArg];
    #[inline]
    fn deref(&self) -> &[BlockArg] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a SmallBlockArgs {
    type Item = &'a BlockArg;
    type IntoIter = std::slice::Iter<'a, BlockArg>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Hot guest GPR slots passed directly in `CallConv::Tail` integer argument
/// registers (`x0`, `x1`, `fp=x29`, `sp=x31`). Authoritative values live in
/// SSA registers across tail chains and are flushed to `x_ptr` on every host return.
pub(crate) const PASSTHROUGH_X_SLOTS: [u8; 4] = [0, 1, 29, 31];

#[inline]
pub(crate) fn is_passthrough_x(slot: u8) -> bool {
    matches!(slot, 0 | 1 | 29 | 31)
}

#[derive(Clone, Copy)]
pub(crate) struct PassthroughRegs {
    pub(crate) sp: Value, // guest X31
    pub(crate) fp: Value, // guest X29
    pub(crate) x0: Value, // guest X0
    pub(crate) x1: Value, // guest X1
}

impl PassthroughRegs {
    #[inline]
    pub(crate) fn get(self, slot: u8) -> Option<Value> {
        match slot {
            0 => Some(self.x0),
            1 => Some(self.x1),
            29 => Some(self.fp),
            31 => Some(self.sp),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn push_args(self, out: &mut SmallBlockArgs) {
        out.push(self.sp.into());
        out.push(self.fp.into());
        out.push(self.x0.into());
        out.push(self.x1.into());
    }

    pub(crate) fn append_block_params(func: &mut Function, blk: cranelift_codegen::ir::Block) -> Self {
        let sp = func.dfg.append_block_param(blk, types::I64);
        let fp = func.dfg.append_block_param(blk, types::I64);
        let x0 = func.dfg.append_block_param(blk, types::I64);
        let x1 = func.dfg.append_block_param(blk, types::I64);
        Self { sp, fp, x0, x1 }
    }

    pub(crate) fn store_to_mem(self, pos: &mut FuncCursor<'_>, x_ptr: Value, trusted_mem: MemFlagsData) {
        pos.ins().store(trusted_mem, self.sp, x_ptr, 31 * 8);
        pos.ins().store(trusted_mem, self.fp, x_ptr, 29 * 8);
        pos.ins().store(trusted_mem, self.x0, x_ptr, 0);
        pos.ins().store(trusted_mem, self.x1, x_ptr, 8);
    }

    pub(crate) fn load_from_mem(pos: &mut FuncCursor<'_>, x_ptr: Value, trusted_mem: MemFlagsData) -> Self {
        let sp = pos.ins().load(types::I64, trusted_mem, x_ptr, 31 * 8);
        let fp = pos.ins().load(types::I64, trusted_mem, x_ptr, 29 * 8);
        let x0 = pos.ins().load(types::I64, trusted_mem, x_ptr, 0);
        let x1 = pos.ins().load(types::I64, trusted_mem, x_ptr, 8);
        Self { sp, fp, x0, x1 }
    }
}


#[derive(Debug, Clone, Copy)]
pub(crate) enum FlagRhs {
    Val(Value),
    Const(i64),
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum LazyFlag {
    Sub { a: Value, b: FlagRhs, w32: bool },
    Add { a: Value, b: FlagRhs, w32: bool },
    Logic { res: Value, w32: bool },
    Ccmp { cond: Value, cond_ir: u16, inner: usize, def_nzcv4: u8 },
    Exact { nzcv64: Value },
    Fcmp { a: Value, b: Value },
}

/// Tracks GPR (`x[0..31]`/`sp`) and V128 (`v[0..31]`, covering `V`/`D`/`S`)
/// slots promoted to Cranelift SSA block parameters across a `self_loop` or
/// `KWIR` v2 multi-block region, eliminating per-iteration/per-block `x_ptr`
/// memory traffic.
///
/// Read-only promoted slots (`ro_x_slots` / `ro_v_slots`, where `!written_*`)
/// are loaded ONCE in `entry` (dominating every block in the function) and
/// omitted from all formal block parameters and jump arguments; only mutable
/// slots (`rw_x_slots` / `rw_v_slots`) are threaded as block params.
pub(crate) struct PromotedPlan {
    pub(crate) x_slots: SmallSlotList,
    pub(crate) rw_x_slots: SmallSlotList,
    pub(crate) ro_x_slots: SmallSlotList,
    pub(crate) written_x: [bool; 36],
    pub(crate) v_slots: SmallSlotList,
    pub(crate) rw_v_slots: SmallSlotList,
    pub(crate) ro_v_slots: SmallSlotList,
    pub(crate) written_v: [bool; 32],
}

impl PromotedPlan {
    pub(crate) fn passthrough_from_stream(insts: &[WireInst]) -> Self {
        let mut written_x = [false; 36];
        for wi in insts {
            if wi.fl_dead() || wi.op == IrOp::Nop {
                continue;
            }
            if wi.op == IrOp::SetX && is_passthrough_x(wi.aux) {
                written_x[wi.aux as usize] = true;
            }
        }
        let x_slots = SmallSlotList::from_slice(&PASSTHROUGH_X_SLOTS);
        let mut rw_x_slots = SmallSlotList::new();
        let mut ro_x_slots = SmallSlotList::new();
        for &s in &x_slots {
            if written_x[s as usize] {
                rw_x_slots.push(s);
            } else {
                ro_x_slots.push(s);
            }
        }
        Self {
            x_slots,
            rw_x_slots,
            ro_x_slots,
            written_x,
            v_slots: SmallSlotList::new(),
            rw_v_slots: SmallSlotList::new(),
            ro_v_slots: SmallSlotList::new(),
            written_v: [false; 32],
        }
    }

    pub(crate) fn from_streams<'a>(
        streams: impl Iterator<Item = &'a [WireInst]>,
        max_x: usize,
        max_v: usize,
        min_count: u32,
        force_passthrough: bool,
        in_loop_mask: u32,
    ) -> Self {
        let mut x_cnt = [0u32; 36];
        let mut x_loop_cnt = [0u32; 36];
        let mut x_member_mask = [0u32; 36];
        let mut x_distinct = [0u16; 36];
        let mut written_x = [false; 36];
        let mut v_cnt = [0u32; 32];
        let mut v_loop_cnt = [0u32; 32];
        let mut v_member_mask = [0u32; 32];
        let mut v_distinct = [0u16; 32];
        let mut written_v = [false; 32];
        let mut n_members: usize = 0;

        for (m, insts) in streams.enumerate() {
            n_members += 1;
            let m_bit = 1u32 << m.min(31);
            let m_in_loop = m < 32 && (in_loop_mask & (1u32 << m)) != 0;
            let mut seen_x = 0u64;
            let mut seen_v = 0u32;

            for wi in insts {
                if wi.fl_dead() || wi.op == IrOp::Nop {
                    continue;
                }
                match wi.op {
                    IrOp::GetX => {
                        if wi.aux <= SLOT_SP {
                            let idx = wi.aux as usize;
                            x_cnt[idx] = x_cnt[idx].saturating_add(1);
                            if m_in_loop {
                                x_loop_cnt[idx] = x_loop_cnt[idx].saturating_add(1);
                            }
                            x_member_mask[idx] |= m_bit;
                            let sbit = 1u64 << idx;
                            if (seen_x & sbit) == 0 {
                                seen_x |= sbit;
                                x_distinct[idx] = x_distinct[idx].saturating_add(1);
                            }
                        }
                    }
                    IrOp::SetX => {
                        if wi.aux <= SLOT_SP {
                            let idx = wi.aux as usize;
                            x_cnt[idx] = x_cnt[idx].saturating_add(1);
                            if m_in_loop {
                                x_loop_cnt[idx] = x_loop_cnt[idx].saturating_add(1);
                            }
                            x_member_mask[idx] |= m_bit;
                            let sbit = 1u64 << idx;
                            if (seen_x & sbit) == 0 {
                                seen_x |= sbit;
                                x_distinct[idx] = x_distinct[idx].saturating_add(1);
                            }
                            written_x[idx] = true;
                        }
                    }
                    IrOp::GetV | IrOp::GetF32 | IrOp::GetF64 => {
                        if wi.aux < 32 {
                            let idx = wi.aux as usize;
                            v_cnt[idx] = v_cnt[idx].saturating_add(1);
                            if m_in_loop {
                                v_loop_cnt[idx] = v_loop_cnt[idx].saturating_add(1);
                            }
                            v_member_mask[idx] |= m_bit;
                            let sbit = 1u32 << idx;
                            if (seen_v & sbit) == 0 {
                                seen_v |= sbit;
                                v_distinct[idx] = v_distinct[idx].saturating_add(1);
                            }
                        }
                    }
                    IrOp::SetV | IrOp::SetF32 | IrOp::SetF64 => {
                        if wi.aux < 32 {
                            let idx = wi.aux as usize;
                            v_cnt[idx] = v_cnt[idx].saturating_add(1);
                            if m_in_loop {
                                v_loop_cnt[idx] = v_loop_cnt[idx].saturating_add(1);
                            }
                            v_member_mask[idx] |= m_bit;
                            let sbit = 1u32 << idx;
                            if (seen_v & sbit) == 0 {
                                seen_v |= sbit;
                                v_distinct[idx] = v_distinct[idx].saturating_add(1);
                            }
                            written_v[idx] = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        let multi_member = n_members > 1;
        let score_key = |loop_uses: u32, distinct: u16, total_uses: u32| -> (bool, bool, u32) {
            (
                loop_uses > 0,
                distinct >= 2,
                loop_uses.saturating_mul(4).saturating_add(total_uses),
            )
        };

        let x_slots = if force_passthrough {
            // Always reserve the 4 `CallConv::Tail` passthrough registers `[0, 1, 29, 31]`
            // first, then fill remaining slots up to `max_x` with the highest-ranked
            // loop/cross-member GPRs.
            let extra_max_x = max_x.saturating_sub(PASSTHROUGH_X_SLOTS.len());
            let mut x_cands = [((false, false, 0u32), 0u8); 32];
            let mut x_cands_len = 0usize;
            for s in 0..=SLOT_SP {
                if is_passthrough_x(s) {
                    continue;
                }
                let idx = s as usize;
                let c = x_cnt[idx];
                if c < min_count {
                    continue;
                }
                if multi_member
                    && x_distinct[idx] < 2
                    && (x_member_mask[idx] & in_loop_mask) == 0
                {
                    continue;
                }
                x_cands[x_cands_len] = (score_key(x_loop_cnt[idx], x_distinct[idx], c), s);
                x_cands_len += 1;
            }
            if x_cands_len > extra_max_x {
                x_cands[..x_cands_len]
                    .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                x_cands_len = extra_max_x;
            }
            let mut slots = SmallSlotList::from_slice(&PASSTHROUGH_X_SLOTS);
            for &(_, s) in &x_cands[..x_cands_len] {
                slots.push(s);
            }
            slots.sort_unstable();
            slots
        } else {
            // For `v1 self_loop`s, promote ONLY GPRs actually referenced in the loop
            // body so unused passthrough regs (`sp`, `fp`, `x0`, `x1`) never occupy
            // live registers across `loop_head` (they are flushed once in the prologue
            // and reloaded only inside cold loop-exit blocks).
            let mut x_cands = [((false, false, 0u32), 0u8); 32];
            let mut x_cands_len = 0usize;
            for s in 0..=SLOT_SP {
                let idx = s as usize;
                let c = x_cnt[idx];
                if c < min_count {
                    continue;
                }
                if multi_member
                    && x_distinct[idx] < 2
                    && (x_member_mask[idx] & in_loop_mask) == 0
                {
                    continue;
                }
                x_cands[x_cands_len] = (score_key(x_loop_cnt[idx], x_distinct[idx], c), s);
                x_cands_len += 1;
            }
            if x_cands_len > max_x {
                x_cands[..x_cands_len].sort_unstable_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| (!is_passthrough_x(a.1)).cmp(&!is_passthrough_x(b.1)))
                        .then_with(|| a.1.cmp(&b.1))
                });
                x_cands_len = max_x;
            }
            let mut slots = SmallSlotList::new();
            for &(_, s) in &x_cands[..x_cands_len] {
                slots.push(s);
            }
            slots.sort_unstable();
            slots
        };

        let mut v_cands = [((false, false, 0u32), 0u8); 32];
        let mut v_cands_len = 0usize;
        for s in 0..32u8 {
            let idx = s as usize;
            let c = v_cnt[idx];
            if c < min_count {
                continue;
            }
            if multi_member && v_distinct[idx] < 2 && (v_member_mask[idx] & in_loop_mask) == 0 {
                continue;
            }
            v_cands[v_cands_len] = (score_key(v_loop_cnt[idx], v_distinct[idx], c), s);
            v_cands_len += 1;
        }
        if v_cands_len > max_v {
            v_cands[..v_cands_len]
                .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            v_cands_len = max_v;
        }
        let mut v_slots = SmallSlotList::new();
        for &(_, s) in &v_cands[..v_cands_len] {
            v_slots.push(s);
        }
        v_slots.sort_unstable();

        let mut rw_x_slots = SmallSlotList::new();
        let mut ro_x_slots = SmallSlotList::new();
        for &s in &x_slots {
            if written_x[s as usize] {
                rw_x_slots.push(s);
            } else {
                ro_x_slots.push(s);
            }
        }
        let mut rw_v_slots = SmallSlotList::new();
        let mut ro_v_slots = SmallSlotList::new();
        for &s in &v_slots {
            if written_v[s as usize] {
                rw_v_slots.push(s);
            } else {
                ro_v_slots.push(s);
            }
        }

        Self {
            x_slots,
            rw_x_slots,
            ro_x_slots,
            written_x,
            v_slots,
            rw_v_slots,
            ro_v_slots,
            written_v,
        }
    }

    /// Promote all slots to `rw` (used when an intra-region `TermSvc` fast-path
    /// reloads all promoted registers from `x_ptr` after invoking host syscall).
    pub(crate) fn force_all_rw(&mut self) {
        self.rw_x_slots.clear();
        self.rw_x_slots.extend_from_slice(&self.x_slots);
        self.ro_x_slots.clear();
        self.rw_v_slots.clear();
        self.rw_v_slots.extend_from_slice(&self.v_slots);
        self.ro_v_slots.clear();
    }

    #[inline]
    pub(crate) fn has_x(&self, slot: u8) -> bool {
        self.x_slots.binary_search(&slot).is_ok()
    }

    /// Load read-only promoted slots ONCE in `entry` (dominating every block in
    /// the function, requiring zero block params or jump args).
    pub(crate) fn load_ro_init(
        &self,
        pos: &mut FuncCursor<'_>,
        x_ptr: Value,
        in_pt: Option<PassthroughRegs>,
        trusted_mem: MemFlagsData,
    ) -> ([Option<Value>; 36], [Option<Value>; 32]) {
        let mut ro_x = [None; 36];
        let mut ro_v = [None; 32];
        for &s in &self.ro_x_slots {
            let v = if let Some(v) = in_pt.and_then(|pt| pt.get(s)) {
                v
            } else {
                pos.ins().load(types::I64, trusted_mem, x_ptr, (s as i32) * 8)
            };
            ro_x[s as usize] = Some(v);
        }
        for &s in &self.ro_v_slots {
            let v = pos.ins().load(
                types::I8X16,
                trusted_mem,
                x_ptr,
                SLOT_V0_OFF + (s as i32) * 16,
            );
            ro_v[s as usize] = Some(v);
        }
        (ro_x, ro_v)
    }

    /// Load mutable (`rw`) promoted slots into `out` for initial block-arg passing.
    pub(crate) fn load_init(
        &self,
        pos: &mut FuncCursor<'_>,
        x_ptr: Value,
        in_pt: Option<PassthroughRegs>,
        trusted_mem: MemFlagsData,
        out: &mut SmallBlockArgs,
    ) {
        for &s in &self.rw_x_slots {
            if let Some(v) = in_pt.and_then(|pt| pt.get(s)) {
                out.push(v.into());
            } else {
                let v = pos.ins().load(types::I64, trusted_mem, x_ptr, (s as i32) * 8);
                out.push(v.into());
            }
        }
        for &s in &self.rw_v_slots {
            let v = pos
                .ins()
                .load(types::I8X16, trusted_mem, x_ptr, SLOT_V0_OFF + (s as i32) * 16);
            out.push(v.into());
        }
    }

    /// Append formal block parameters ONLY for mutable (`rw`) promoted slots.
    pub(crate) fn append_block_params(
        &self,
        func: &mut Function,
        blk: cranelift_codegen::ir::Block,
    ) -> ([Option<Value>; 36], [Option<Value>; 32]) {
        let mut cur_x = [None; 36];
        let mut cur_v = [None; 32];
        for &s in &self.rw_x_slots {
            cur_x[s as usize] = Some(func.dfg.append_block_param(blk, types::I64));
        }
        for &s in &self.rw_v_slots {
            cur_v[s as usize] = Some(func.dfg.append_block_param(blk, types::I8X16));
        }
        (cur_x, cur_v)
    }
}

pub(crate) struct PromotedState<'a> {
    pub(crate) plan: &'a PromotedPlan,
    pub(crate) cur_x: [Option<Value>; 36],
    pub(crate) cur_v: [Option<Value>; 32],
}

impl<'a> PromotedState<'a> {
    /// Construct a block's `PromotedState` by starting from `entry`'s dominating
    /// read-only values and overlaying the block's mutable (`rw`) formal params.
    #[inline]
    pub(crate) fn from_overlay(
        plan: &'a PromotedPlan,
        entry_ro_x: &[Option<Value>; 36],
        entry_ro_v: &[Option<Value>; 32],
        rw_x: [Option<Value>; 36],
        rw_v: [Option<Value>; 32],
    ) -> Self {
        let mut cur_x = *entry_ro_x;
        for &s in &plan.rw_x_slots {
            cur_x[s as usize] = rw_x[s as usize];
        }
        let mut cur_v = *entry_ro_v;
        for &s in &plan.rw_v_slots {
            cur_v[s as usize] = rw_v[s as usize];
        }
        Self { plan, cur_x, cur_v }
    }

    /// Build `PassthroughRegs` for a native tail-call exit: uses the promoted SSA
    /// value directly when `cur_x[slot]` is `Some(v)`, or reloads it from `x_ptr`
    /// right in the cold exit block when `cur_x[slot]` is `None` (e.g. an unused
    /// passthrough reg on a `v1 self_loop` that was flushed once in the prologue
    /// to avoid stealing live registers across `loop_head`).
    #[inline]
    pub(crate) fn passthrough_or_reload(
        &self,
        pos: &mut FuncCursor<'_>,
        x_ptr: Value,
        trusted_mem: MemFlagsData,
    ) -> PassthroughRegs {
        let get_or_load = |pos: &mut FuncCursor<'_>, slot: u8| -> Value {
            if let Some(v) = self.cur_x[slot as usize] {
                v
            } else {
                pos.ins()
                    .load(types::I64, trusted_mem, x_ptr, (slot as i32) * 8)
            }
        };
        PassthroughRegs {
            sp: get_or_load(pos, 31),
            fp: get_or_load(pos, 29),
            x0: get_or_load(pos, 0),
            x1: get_or_load(pos, 1),
        }
    }

    /// Flush ALL promoted state required before returning to host:
    /// ALWAYS stores the 4 passthrough regs `(sp, fp, x0, x1)` (even if unmodified
    /// in this function, since an earlier tail-caller in the chain may have updated
    /// them in registers) plus all written non-passthrough promoted X/V regs.
    pub(crate) fn flush_to_host(&self, pos: &mut FuncCursor<'_>, x_ptr: Value, trusted_mem: MemFlagsData) {
        for &s in &self.plan.x_slots {
            let idx = s as usize;
            if is_passthrough_x(s) || self.plan.written_x[idx] {
                if let Some(v) = self.cur_x[idx] {
                    pos.ins().store(trusted_mem, v, x_ptr, (s as i32) * 8);
                }
            }
        }
        for &s in &self.plan.v_slots {
            let idx = s as usize;
            if self.plan.written_v[idx] {
                if let Some(v) = self.cur_v[idx] {
                    pos.ins()
                        .store(trusted_mem, v, x_ptr, SLOT_V0_OFF + (s as i32) * 16);
                }
            }
        }
    }

    /// Flush ONLY non-passthrough promoted X regs and V regs before a native-to-native
    /// `CallConv::Tail` transition (passthrough regs stay in native argument registers!).
    pub(crate) fn flush_for_tail(&self, pos: &mut FuncCursor<'_>, x_ptr: Value, trusted_mem: MemFlagsData) {
        for &s in &self.plan.x_slots {
            let idx = s as usize;
            if !is_passthrough_x(s) && self.plan.written_x[idx] {
                if let Some(v) = self.cur_x[idx] {
                    pos.ins().store(trusted_mem, v, x_ptr, (s as i32) * 8);
                }
            }
        }
        for &s in &self.plan.v_slots {
            let idx = s as usize;
            if self.plan.written_v[idx] {
                if let Some(v) = self.cur_v[idx] {
                    pos.ins()
                        .store(trusted_mem, v, x_ptr, SLOT_V0_OFF + (s as i32) * 16);
                }
            }
        }
    }

    pub(crate) fn push_jump_args(&self, out: &mut SmallBlockArgs) {
        for &s in &self.plan.rw_x_slots {
            out.push(self.cur_x[s as usize].expect("promoted rw x slot").into());
        }
        for &s in &self.plan.rw_v_slots {
            out.push(self.cur_v[s as usize].expect("promoted rw v slot").into());
        }
    }
}


pub(crate) const MAX_SELF_LOOP_PAGE_WINDOWS: usize = 4;
/// Unmatchable page-base sentinel (`bit 11 = 1`): every masked page base
/// (`va & (!0xfff | (pow2 - 1))` for `pow2 <= 16`, or `va & !0xfff`) clears
/// bit 11, so `masked == PAGE_BASE_SENTINEL` is mathematically impossible for
/// all `2^64` guest VAs!
pub(crate) const PAGE_BASE_SENTINEL: i64 = 0x800;

/// Bucket key for `v2` region loop-carried SW D-TLB page cache (`LoopPage`):
/// separates reads from writes (for 100% SMC safety) and stack/frame (`SP`/`FP`)
/// from general/heap bases so e.g. heap-read + stack-read or heap-read + heap-write
/// never thrash each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SwLoopSlotKey {
    pub(crate) is_write: bool,
    pub(crate) is_sp_fp: bool,
}

/// Active loop-carried SW D-TLB `(page_va, base_diff)` slot in a `v2` region.
#[derive(Clone, Copy)]
pub(crate) struct RegionSwLoopSlot {
    pub(crate) key: SwLoopSlotKey,
    pub(crate) page_va: Value,
    pub(crate) base_diff: Value,
}

pub(crate) const MAX_SW_LOOP_SLOTS: usize = 3;

/// Combined region-wide page-cache block parameters for `v2` regions
/// (`HwMmu` SP/FP page windows and `SwDtlb` loop-carried up-to-3-slot `LoopPage`).
#[derive(Clone, Copy, Default)]
pub(crate) struct RegionPageParams {
    pub(crate) vpns: [Option<Value>; 2],
    pub(crate) sw_loop: [Option<RegionSwLoopSlot>; MAX_SW_LOOP_SLOTS],
}

/// Per-direction (read or write) 1-entry Software D-TLB page cache state.
#[derive(Clone, Copy)]
pub(crate) enum SwDirCache {
    /// Disabled (single access in non-loop block, or covered by `ivPlan`).
    Disabled,
    /// Straight-line block / v2 member with `>= 2` accesses in this direction,
    /// prior to the first access (first access fills `PageBase` directly with
    /// zero hit-check branch).
    ColdInit,
    /// Straight-line block / v2 member after `>= 1` access: `page_va` is a
    /// guaranteed valid 4 KiB-aligned guest page base (`page_va & 0xfff == 0`),
    /// and `base_diff = (mem0_ptr + page_host_off) - page_va`.
    PageBase { page_va: Value, base_diff: Value },
    /// Loop-carried 1-entry cache (`v1 self_loop` or `v2` `LoopPage` slot):
    /// `page_va` starts at `PAGE_BASE_SENTINEL` (`0x800`, bit 11 = 1) and
    /// transitions to a verified 4 KiB-aligned guest page base (`& 0xfff == 0`)
    /// with `base_diff = page_host_ptr - page_va`.
    LoopVpn { page_va: Value, base_diff: Value },
}

pub(crate) struct PageCacheState {
    /// For `v1 self_loop` (`HwMmu` fallback non-constant stride): `(guard_inst_idx, cur_cached_page)`.
    pub(crate) loop_windows: Vec<(usize, Value)>,
    /// For `v2 region`: region-wide RW page-window cache for `[SP (x31), FP (x29)]`.
    pub(crate) region_vpns: [Option<Value>; 2],
    /// For `v2 region` (`SwDtlb` with intra-region loops): up to 3 region-wide
    /// loop-carried `(page_va, base_diff)` slots keyed by `(is_write, is_sp_fp)`.
    pub(crate) region_sw_loop: [Option<RegionSwLoopSlot>; MAX_SW_LOOP_SLOTS],
    /// True iff the current `v2` member lies inside an intra-region loop (only
    /// looping members read/update `region_sw_loop`; non-looping members forward
    /// the params unchanged with zero extra refill blocks).
    pub(crate) region_sw_loop_active: bool,
    /// For `v1 self_loop` (`ivPlan` monotonic constant stride): decremented safe-iter counter.
    pub(crate) iv_rem: Option<Value>,
    /// When true, all `HwMmu` memory guards in `body_blk` are covered by the loop-head `ivPlan` probe.
    pub(crate) iv_skip_all_guards: bool,
    /// For `v1 self_loop` (`ivPlan`, both `HwMmu` and `SwDtlb`): per-site
    /// effective base deltas (`gva_ptr` on `hw_perm` hit, `page_host_ptr - page_va`
    /// on `SwDtlb` hit).
    pub(crate) iv_sw_diffs: Vec<Value>,
    /// For `v1 self_loop` (`ivPlan`, both `HwMmu` and `SwDtlb`): maps each IR
    /// inst index to its `IvSite` index.
    pub(crate) iv_inst_to_site: Vec<Option<usize>>,
    /// Per-block / `self_loop`-carried 1-entry SW D-TLB read page cache.
    pub(crate) sw_r_cache: SwDirCache,
    /// Per-block / `self_loop`-carried 1-entry SW D-TLB write page cache.
    pub(crate) sw_w_cache: SwDirCache,
    /// Intra-member same-base `(is_write, base_ir_val)` SW D-TLB page cache
    /// (up to 4 slots, strictly member-local — zero cross-member block params!).
    pub(crate) sw_same_base: Vec<((bool, u16), SwDirCache)>,
}

impl PageCacheState {
    pub(crate) fn empty() -> Self {
        Self {
            loop_windows: Vec::new(),
            region_vpns: [None; 2],
            region_sw_loop: [None; MAX_SW_LOOP_SLOTS],
            region_sw_loop_active: false,
            iv_rem: None,
            iv_skip_all_guards: false,
            iv_sw_diffs: Vec::new(),
            iv_inst_to_site: Vec::new(),
            sw_r_cache: SwDirCache::Disabled,
            sw_w_cache: SwDirCache::Disabled,
            sw_same_base: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn from_region_params(p: RegionPageParams, sw_loop_active: bool) -> Self {
        Self {
            region_vpns: p.vpns,
            region_sw_loop: p.sw_loop,
            region_sw_loop_active: sw_loop_active,
            ..Self::empty()
        }
    }

    #[inline]
    pub(crate) fn iv_sw_site(&self, inst_i: usize) -> Option<usize> {
        if self.iv_sw_diffs.is_empty() {
            None
        } else {
            self.iv_inst_to_site.get(inst_i).copied().flatten()
        }
    }

    pub(crate) fn push_region_args(&self, out: &mut SmallBlockArgs) {
        for v in self.region_vpns.into_iter().flatten() {
            out.push(v.into());
        }
        for slot in self.region_sw_loop.into_iter().flatten() {
            out.push(slot.page_va.into());
            out.push(slot.base_diff.into());
        }
    }

    /// Push region page args targeting a member that may or may not carry
    /// `LoopPage` params: forwards live `region_sw_loop` slots on loop-to-loop
    /// edges, initializes `(PAGE_BASE_SENTINEL, 0)` on non-loop-to-loop entry
    /// edges, and omits `LoopPage` args entirely on edges leaving a loop!
    pub(crate) fn push_region_args_for_target(
        &self,
        pos: &mut FuncCursor<'_>,
        target_has_sw_loop: bool,
        n_sw_loop_slots: usize,
        out: &mut SmallBlockArgs,
    ) {
        for v in self.region_vpns.into_iter().flatten() {
            out.push(v.into());
        }
        if target_has_sw_loop {
            if self.region_sw_loop.iter().any(|s| s.is_some()) {
                for slot in self.region_sw_loop.into_iter().flatten() {
                    out.push(slot.page_va.into());
                    out.push(slot.base_diff.into());
                }
            } else if n_sw_loop_slots > 0 {
                let sentinel = pos.ins().iconst(types::I64, PAGE_BASE_SENTINEL);
                let zero = pos.ins().iconst(types::I64, 0);
                for _ in 0..n_sw_loop_slots {
                    out.push(sentinel.into());
                    out.push(zero.into());
                }
            }
        }
    }

    /// Push region page args after a host `TermSvc` call, resetting any active
    /// `region_vpns` / `region_sw_loop` slots to `(PAGE_BASE_SENTINEL, 0)` so
    /// syscalls that remap/unmap guest pages (`mmap`/`munmap`/`mprotect`) never
    /// leave stale `LoopPage` or `SP`/`FP` page-cache entries live.
    pub(crate) fn push_region_args_reset_sw_for_target(
        &self,
        pos: &mut FuncCursor<'_>,
        target_has_sw_loop: bool,
        n_sw_loop_slots: usize,
        out: &mut SmallBlockArgs,
    ) {
        let has_vpns = self.region_vpns.iter().any(|v| v.is_some());
        let need_loop = target_has_sw_loop && n_sw_loop_slots > 0;
        if has_vpns || need_loop {
            let sentinel = pos.ins().iconst(types::I64, PAGE_BASE_SENTINEL);
            for _ in self.region_vpns.into_iter().flatten() {
                out.push(sentinel.into());
            }
            if need_loop {
                let zero = pos.ins().iconst(types::I64, 0);
                for _ in 0..n_sw_loop_slots {
                    out.push(sentinel.into());
                    out.push(zero.into());
                }
            }
        }
    }

    pub(crate) fn push_loop_args(&self, out: &mut SmallBlockArgs) {
        if let Some(rem) = self.iv_rem {
            out.push(rem.into());
            for &diff in &self.iv_sw_diffs {
                out.push(diff.into());
            }
        } else if matches!(self.sw_r_cache, SwDirCache::LoopVpn { .. })
            || matches!(self.sw_w_cache, SwDirCache::LoopVpn { .. })
        {
            if let SwDirCache::LoopVpn { page_va, base_diff } = self.sw_r_cache {
                out.push(page_va.into());
                out.push(base_diff.into());
            }
            if let SwDirCache::LoopVpn { page_va, base_diff } = self.sw_w_cache {
                out.push(page_va.into());
                out.push(base_diff.into());
            }
        } else {
            for &(_, v) in &self.loop_windows {
                out.push(v.into());
            }
        }
    }
}

/// Scan instruction stream(s) for whether any non-dead SW D-TLB read
/// (`MemLoad`/`MemLoadV`/`AtomicLoad`/`AtomicRmw`/`AtomicCas`) or write
/// (`MemStore`/`MemStoreV`/`AtomicStore`/`AtomicRmw`/`AtomicCas`) exists.
pub(crate) fn scan_sw_dtlb_rw<'a>(streams: impl Iterator<Item = &'a [WireInst]>) -> (bool, bool) {
    let mut has_r = false;
    let mut has_w = false;
    for insts in streams {
        for wi in insts {
            if wi.fl_dead() || wi.op == IrOp::Nop {
                continue;
            }
            match wi.op {
                IrOp::MemLoad | IrOp::MemLoadV | IrOp::AtomicLoad => has_r = true,
                IrOp::MemStore | IrOp::MemStoreV | IrOp::AtomicStore => has_w = true,
                IrOp::AtomicRmw | IrOp::AtomicCas => {
                    has_r = true;
                    has_w = true;
                }
                _ => {}
            }
            if has_r && has_w {
                return (true, true);
            }
        }
    }
    (has_r, has_w)
}

/// Return true iff `va_inst`'s affine base in `insts` is `GetX(SLOT_SP | SLOT_FP)`.
#[inline]
pub(crate) fn is_sp_fp_base(insts: &[WireInst], affine: &[(u16, i64)], va_inst: u16) -> bool {
    let base_inst = affine[va_inst as usize].0;
    let bwi = &insts[base_inst as usize];
    !bwi.fl_dead() && bwi.op == IrOp::GetX && (bwi.aux == SLOT_SP || bwi.aux == SLOT_FP)
}

/// Identify every member `m` (`0..n_members`, `n_members <= 32`) of a `v2`
/// region that can reach itself via intra-region edges (`TermGoto`, `TermCond`,
/// `SideExit`, `TermSvc`, or non-terminated fallthrough).
/// Returns a 32-bit bitmask with bit `m` set iff member `m` lies in an
/// intra-region loop.
/// Compact inline list of up to 4 intra-region `RET` return-site member indices
/// reachable from an inlined leaf callee's `TermIndirect(is_ret)` block.
#[derive(Clone, Copy, Default)]
pub(crate) struct SmallRetTargets {
    pub(crate) targets: [usize; 4],
    pub(crate) len: u8,
}

impl SmallRetTargets {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[usize] {
        &self.targets[..self.len as usize]
    }

    #[inline]
    pub(crate) fn push_unique(&mut self, m: usize) -> bool {
        let cur = &self.targets[..self.len as usize];
        if cur.contains(&m) {
            return true;
        }
        if (self.len as usize) < self.targets.len() {
            self.targets[self.len as usize] = m;
            self.len += 1;
            true
        } else {
            false
        }
    }
}

/// For every member `r` ending in `RET` (`TermIndirect` with `fl_signed()`),
/// find the in-region return sites (`caller.end_pc()`) of all in-region `BL`
/// callers whose target callee reaches `r` through non-`BL`/non-`RET` edges.
///
/// Enables zero-spill, zero-RAS, zero-TailLink intra-region `BL` -> leaf -> `RET`
/// execution (e.g. `tok_lp` -> `parse_string` / `parse_int` -> `after_bl`).
pub(crate) fn compute_v2_in_region_ret_targets(
    members: &[DecodedMemberV2],
    pc_to_member: &HashMap<u64, usize>,
) -> Vec<SmallRetTargets> {
    let n = members.len();
    let mut out = vec![SmallRetTargets::default(); n];
    if n < 2 || n > 32 {
        return out;
    }

    // Build non-BL intra-region adjacency + record (callee_m, ret_m) from in-region BLs
    // + identify RET members.
    let mut non_bl_adj = [0u32; 32];
    let mut is_ret_member = 0u32;
    let mut bl_calls: Vec<(usize, usize)> = Vec::new();
    for (u, mem) in members.iter().enumerate() {
        let mut terminated = false;
        for wi in &mem.insts {
            if wi.fl_dead() || wi.op == IrOp::Nop {
                continue;
            }
            match wi.op {
                IrOp::SideExit => {
                    let tgt = mem.imms[wi.aux16 as usize];
                    if let Some(&v) = pc_to_member.get(&tgt) {
                        non_bl_adj[u] |= 1u32 << v;
                    }
                }
                IrOp::TermGoto => {
                    let tgt = mem.imms[wi.aux16 as usize];
                    if wi.fl_w32() {
                        // Direct `BL`: record (callee_m, ret_m) if BOTH callee and return site are in-region.
                        if let (Some(&callee_m), Some(&ret_m)) =
                            (pc_to_member.get(&tgt), pc_to_member.get(&mem.end_pc()))
                        {
                            bl_calls.push((callee_m, ret_m));
                        }
                    } else if let Some(&v) = pc_to_member.get(&tgt) {
                        non_bl_adj[u] |= 1u32 << v;
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermCond => {
                    let taken = mem.imms[wi.aux16 as usize];
                    if let Some(&v) = pc_to_member.get(&taken) {
                        non_bl_adj[u] |= 1u32 << v;
                    }
                    if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                        non_bl_adj[u] |= 1u32 << v;
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermIndirect => {
                    if wi.fl_signed() {
                        is_ret_member |= 1u32 << u;
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermSvc => {
                    if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                        non_bl_adj[u] |= 1u32 << v;
                    }
                    terminated = true;
                    break;
                }
                _ => {}
            }
        }
        if !terminated && !mem.partial_handback() {
            if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                non_bl_adj[u] |= 1u32 << v;
            }
        }
    }

    if bl_calls.is_empty() || is_ret_member == 0 {
        return out;
    }

    let mut overflowed = 0u32;
    for &(callee_m, ret_m) in &bl_calls {
        let mut reach = 1u32 << callee_m;
        let mut frontier = reach;
        while frontier != 0 {
            let mut next = 0u32;
            let mut f = frontier;
            while f != 0 {
                let v = f.trailing_zeros() as usize;
                f &= f - 1;
                next |= non_bl_adj[v];
            }
            frontier = next & !reach;
            reach |= frontier;
        }
        let mut rets = reach & is_ret_member;
        while rets != 0 {
            let r = rets.trailing_zeros() as usize;
            rets &= rets - 1;
            if !out[r].push_unique(ret_m) {
                overflowed |= 1u32 << r;
            }
        }
    }
    // If any RET member had >4 callers in-region, clear it so it falls back cleanly to RAS.
    while overflowed != 0 {
        let r = overflowed.trailing_zeros() as usize;
        overflowed &= overflowed - 1;
        out[r].len = 0;
    }
    out
}

pub(crate) fn find_v2_loop_members(
    members: &[DecodedMemberV2],
    pc_to_member: &HashMap<u64, usize>,
    in_region_rets: &[SmallRetTargets],
) -> u32 {
    let n = members.len();
    if n == 0 || n > 32 {
        return 0;
    }
    let mut adj = [0u32; 32];
    for (u, mem) in members.iter().enumerate() {
        let mut terminated = false;
        for wi in &mem.insts {
            if wi.fl_dead() || wi.op == IrOp::Nop {
                continue;
            }
            match wi.op {
                IrOp::SideExit => {
                    let tgt = mem.imms[wi.aux16 as usize];
                    if let Some(&v) = pc_to_member.get(&tgt) {
                        adj[u] |= 1u32 << v;
                    }
                }
                IrOp::TermGoto => {
                    let tgt = mem.imms[wi.aux16 as usize];
                    if let Some(&v) = pc_to_member.get(&tgt) {
                        adj[u] |= 1u32 << v;
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermCond => {
                    let taken = mem.imms[wi.aux16 as usize];
                    if let Some(&v) = pc_to_member.get(&taken) {
                        adj[u] |= 1u32 << v;
                    }
                    if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                        adj[u] |= 1u32 << v;
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermIndirect => {
                    if wi.fl_signed()
                        && let Some(rt) = in_region_rets.get(u)
                    {
                        for &v in rt.as_slice() {
                            adj[u] |= 1u32 << v;
                        }
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermSvc => {
                    if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                        adj[u] |= 1u32 << v;
                    }
                    terminated = true;
                    break;
                }
                _ => {}
            }
        }
        if !terminated && !mem.partial_handback() {
            if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                adj[u] |= 1u32 << v;
            }
        }
    }

    let mut in_loop = 0u32;
    for u in 0..n {
        let mut reach = adj[u];
        let mut frontier = reach;
        while frontier != 0 {
            let mut next = 0u32;
            let mut f = frontier;
            while f != 0 {
                let v = f.trailing_zeros() as usize;
                f &= f - 1;
                next |= adj[v];
            }
            frontier = next & !reach;
            reach |= frontier;
        }
        if (reach & (1u32 << u)) != 0 {
            in_loop |= 1u32 << u;
        }
    }
    in_loop
}

/// Cross-block acyclic forward budget coalescing plan for `FLAG_COALESCE_FWD_BUDGET`
/// `ro_sealed` budgeted `v2` regions (`tier.zig` guarantees `left >= 128` on entry):
/// - `must_check` bitmask: members that MUST run `checked[m]` (back-edge/self-loop
///   targets, indirect `BR`/in-region `RET` targets, `TermSvc` continuations, and
///   any member promoted to keep `member.n_insn + dag_max[m] <= 128`).
/// - `dag_max[m]`: tight upper bound on total instructions of any unchecked forward
///   path starting after member `m` completes (`members[m].n_insn + dag_max[m] <= 128`).
#[derive(Clone, Copy)]
pub(crate) struct FwdBudgetPlan {
    pub(crate) must_check: u32,
    pub(crate) dag_max: [u16; 32],
}

impl FwdBudgetPlan {
    pub(crate) const fn disabled() -> Self {
        Self {
            must_check: u32::MAX,
            dag_max: [0; 32],
        }
    }

    #[inline]
    pub(crate) fn unchecked_mask(&self) -> u32 {
        !self.must_check
    }

    #[inline]
    pub(crate) fn has_any_dag_check(&self, n_members: usize) -> bool {
        self.dag_max[..n_members.min(32)].iter().any(|&d| d > 0)
    }
}

pub(crate) const FWD_BUDGET_CEILING: u16 = 128;

pub(crate) fn compute_v2_fwd_budget_plan(
    members: &[DecodedMemberV2],
    pc_to_member: &HashMap<u64, usize>,
    in_region_rets: &[SmallRetTargets],
    enabled: bool,
) -> FwdBudgetPlan {
    let n = members.len();
    if !enabled || n < 2 || n > 32 {
        return FwdBudgetPlan::disabled();
    }
    let mut fwd_adj = [0u32; 32];
    let mut must_check = 0u32;
    let mut has_br = false;

    for (u, mem) in members.iter().enumerate() {
        let mut terminated = false;
        for wi in &mem.insts {
            if wi.fl_dead() || wi.op == IrOp::Nop {
                continue;
            }
            match wi.op {
                IrOp::SideExit => {
                    let tgt = mem.imms[wi.aux16 as usize];
                    if let Some(&v) = pc_to_member.get(&tgt) {
                        if v > u {
                            fwd_adj[u] |= 1u32 << v;
                        } else {
                            must_check |= 1u32 << v;
                        }
                    }
                }
                IrOp::TermGoto => {
                    let tgt = mem.imms[wi.aux16 as usize];
                    if let Some(&v) = pc_to_member.get(&tgt) {
                        if v > u {
                            fwd_adj[u] |= 1u32 << v;
                        } else {
                            must_check |= 1u32 << v;
                        }
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermCond => {
                    let taken = mem.imms[wi.aux16 as usize];
                    if let Some(&v) = pc_to_member.get(&taken) {
                        if v > u {
                            fwd_adj[u] |= 1u32 << v;
                        } else {
                            must_check |= 1u32 << v;
                        }
                    }
                    if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                        if v > u {
                            fwd_adj[u] |= 1u32 << v;
                        } else {
                            must_check |= 1u32 << v;
                        }
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermIndirect => {
                    if wi.fl_signed() {
                        if let Some(rt) = in_region_rets.get(u) {
                            for &v in rt.as_slice() {
                                must_check |= 1u32 << v;
                            }
                        }
                    } else if !wi.fl_w32() {
                        has_br = true;
                    }
                    terminated = true;
                    break;
                }
                IrOp::TermSvc => {
                    if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                        must_check |= 1u32 << v;
                    }
                    terminated = true;
                    break;
                }
                _ => {}
            }
        }
        if !terminated && !mem.partial_handback() {
            if let Some(&v) = pc_to_member.get(&mem.end_pc()) {
                if v > u {
                    fwd_adj[u] |= 1u32 << v;
                } else {
                    must_check |= 1u32 << v;
                }
            }
        }
    }

    // If the region has an indirect `BR` (switch table), every member is a potential
    // indirect target via `shared_indirect_blk` (which routes through `checked[m]`),
    // so keep `must_check` conservative only for `BR` regions? No: `shared_indirect_blk`
    // ALREADY routes through `checked[m]`, which checks `req_jl = m.n_insn + dag_max[m]`!
    // Still, keeping `dag_max` accurate works identically even with `has_br`!
    let _ = has_br;

    // Pass 1 (bottom-up): promote any forward target `v` whose unchecked chain would
    // push `members[u].n_insn + cand > FWD_BUDGET_CEILING`.
    let mut dag_max = [0u16; 32];
    for u in (0..n).rev() {
        let cap = FWD_BUDGET_CEILING.saturating_sub(members[u].n_insn);
        let mut mask = fwd_adj[u];
        while mask != 0 {
            let v = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if (must_check & (1u32 << v)) != 0 {
                continue;
            }
            let cand = members[v].n_insn.saturating_add(dag_max[v]);
            if cand > cap {
                must_check |= 1u32 << v;
            } else if cand > dag_max[u] {
                dag_max[u] = cand;
            }
        }
    }

    // Pass 2 (bottom-up): tighten `dag_max` after all promotions settled.
    dag_max = [0u16; 32];
    for u in (0..n).rev() {
        let mut mask = fwd_adj[u];
        while mask != 0 {
            let v = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if (must_check & (1u32 << v)) != 0 {
                continue;
            }
            let cand = members[v].n_insn.saturating_add(dag_max[v]);
            if cand > dag_max[u] {
                dag_max[u] = cand;
            }
        }
        debug_assert!(members[u].n_insn.saturating_add(dag_max[u]) <= FWD_BUDGET_CEILING);
    }

    FwdBudgetPlan { must_check, dag_max }
}

/// Select up to 3 highest-count `(is_write, is_sp_fp)` SW D-TLB loop-cache
/// buckets across intra-region looping members (`in_loop_mask`).
///
/// Always selects up to 2 non-zero buckets; activates the 3rd slot ONLY when
/// 3 distinct buckets appear in `in_loop_mask` AND at least one of:
/// - `promoted_x_len <= 10` (low register pressure),
/// - the 3rd bucket has `>= 2` loop accesses, or
/// - covering the 3rd bucket eliminates `need_entry_r` or `need_entry_w`
///   (freeing permanent `mem0_ptr`/`tlb_ptr` entry registers!).
pub(crate) fn plan_v2_sw_loop_slots(
    members: &[DecodedMemberV2],
    member_guards: &[MemberGuardBuf],
    in_loop_mask: u32,
    promoted_x_len: usize,
) -> [Option<SwLoopSlotKey>; MAX_SW_LOOP_SLOTS] {
    if in_loop_mask == 0 {
        return [None; MAX_SW_LOOP_SLOTS];
    }
    // Buckets: 0=(R, heap), 1=(W, heap), 2=(R, sp/fp), 3=(W, sp/fp).
    let keys = [
        SwLoopSlotKey { is_write: false, is_sp_fp: false },
        SwLoopSlotKey { is_write: true, is_sp_fp: false },
        SwLoopSlotKey { is_write: false, is_sp_fp: true },
        SwLoopSlotKey { is_write: true, is_sp_fp: true },
    ];
    let mut counts = [0u32; 4];
    let mut non_loop_or_atomic_r = false;
    let mut non_loop_or_atomic_w = false;
    for (m, mem) in members.iter().enumerate() {
        let is_loop_m = (in_loop_mask & (1u32 << m)) != 0;
        let affine_opt = member_guards[m]
            .valid
            .then_some(member_guards[m].affine.as_slice());
        for wi in &mem.insts {
            if wi.fl_dead() || wi.op == IrOp::Nop {
                continue;
            }
            match wi.op {
                IrOp::AtomicLoad => {
                    non_loop_or_atomic_r = true;
                    continue;
                }
                IrOp::AtomicStore => {
                    non_loop_or_atomic_w = true;
                    continue;
                }
                IrOp::AtomicRmw | IrOp::AtomicCas => {
                    non_loop_or_atomic_r = true;
                    non_loop_or_atomic_w = true;
                    continue;
                }
                IrOp::MemLoad | IrOp::MemLoadV | IrOp::MemStore | IrOp::MemStoreV => {
                    if (wi.aux16 & MEM_PAIR_HI) != 0 || wi.a == NO_VAL {
                        continue;
                    }
                    let is_write = matches!(wi.op, IrOp::MemStore | IrOp::MemStoreV);
                    if !is_loop_m {
                        if is_write {
                            non_loop_or_atomic_w = true;
                        } else {
                            non_loop_or_atomic_r = true;
                        }
                        continue;
                    }
                    if let Some(affine) = affine_opt {
                        let is_sp_fp = is_sp_fp_base(&mem.insts, affine, wi.a);
                        let idx = (is_sp_fp as usize) * 2 + (is_write as usize);
                        counts[idx] = counts[idx].saturating_add(1);
                    } else if is_write {
                        non_loop_or_atomic_w = true;
                    } else {
                        non_loop_or_atomic_r = true;
                    }
                }
                _ => continue,
            }
        }
    }

    let mut ranked: [(u32, usize); 4] = [
        (counts[0], 0),
        (counts[1], 1),
        (counts[2], 2),
        (counts[3], 3),
    ];
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut out = [None; MAX_SW_LOOP_SLOTS];
    for slot in 0..2 {
        let (cnt, idx) = ranked[slot];
        if cnt == 0 {
            return out;
        }
        out[slot] = Some(keys[idx]);
    }

    let (cnt3, idx3) = ranked[2];
    if cnt3 >= 1 {
        let key3 = keys[idx3];
        let eliminates_entry_dir = if key3.is_write {
            // Other write bucket is idx3 ^ 2; if it has 0 accesses (or is already
            // in out[0..2]) and no non-loop/atomic writes exist, adding key3
            // eliminates `need_entry_w`!
            let other_w_idx = idx3 ^ 2;
            let other_w_covered =
                counts[other_w_idx] == 0 || out[..2].contains(&Some(keys[other_w_idx]));
            !non_loop_or_atomic_w && other_w_covered
        } else {
            let other_r_idx = idx3 ^ 2;
            let other_r_covered =
                counts[other_r_idx] == 0 || out[..2].contains(&Some(keys[other_r_idx]));
            !non_loop_or_atomic_r && other_r_covered
        };
        if promoted_x_len <= 10 || cnt3 >= 2 || eliminates_entry_dir {
            out[2] = Some(key3);
        }
    }
    out
}

/// Count non-dead, non-`MEM_PAIR_HI` normal loads and stores (excluding atomics)
/// in a member stream to decide whether to activate SW D-TLB 1-entry page caches.
pub(crate) fn count_sw_dtlb_mem_ops(insts: &[WireInst]) -> (usize, usize) {
    let mut r_cnt = 0usize;
    let mut w_cnt = 0usize;
    for wi in insts {
        if wi.fl_dead() || wi.op == IrOp::Nop || (wi.aux16 & MEM_PAIR_HI) != 0 || wi.a == NO_VAL {
            continue;
        }
        match wi.op {
            IrOp::MemLoad | IrOp::MemLoadV => r_cnt += 1,
            IrOp::MemStore | IrOp::MemStoreV => w_cnt += 1,
            _ => {}
        }
    }
    (r_cnt, w_cnt)
}

/// Pure affine/shift address expression tree for `ivPlan` loop-head probing.
#[derive(Debug, Clone)]
pub(crate) enum IvAddrExpr {
    Reg(u8),
    Const(i64),
    Add(Box<IvAddrExpr>, Box<IvAddrExpr>),
    Sub(Box<IvAddrExpr>, Box<IvAddrExpr>),
    Shl(Box<IvAddrExpr>, u8),
}

#[derive(Debug, Clone)]
pub(crate) struct IvSite {
    pub(crate) expr: IvAddrExpr,
    pub(crate) extra_off: i64,
    pub(crate) check_sz: u64,
    pub(crate) req_mask: i64,
    pub(crate) stride: i64,
}

#[derive(Debug, Clone)]
pub(crate) struct SelfLoopIvPlan {
    pub(crate) sites: Vec<IvSite>,
    pub(crate) inst_to_site: Vec<Option<usize>>,
}

pub(crate) fn parse_iv_addr_expr(
    imms: &[u64],
    insts: &[WireInst],
    reg_stride: &[Option<i64>; 32],
    write_cnt: &[u8; 32],
    write_inst_idx: &[usize; 32],
    idx: u16,
    depth: u8,
) -> Option<(IvAddrExpr, i64)> {
    if idx == NO_VAL || depth > 8 {
        return None;
    }
    let wi = &insts[idx as usize];
    if wi.fl_dead() {
        return None;
    }
    match wi.op {
        IrOp::GetX => {
            if wi.aux <= SLOT_SP {
                let r = wi.aux as usize;
                if write_cnt[r] > 0 && (idx as usize) >= write_inst_idx[r] {
                    return None;
                }
                let st = reg_stride[r]?;
                Some((IvAddrExpr::Reg(wi.aux), st))
            } else {
                None
            }
        }
        IrOp::K64 => Some((IvAddrExpr::Const(imms[wi.aux16 as usize] as i64), 0)),
        IrOp::Add64 => {
            let (ea, sa) = parse_iv_addr_expr(
                imms,
                insts,
                reg_stride,
                write_cnt,
                write_inst_idx,
                wi.a,
                depth + 1,
            )?;
            let (eb, sb) = parse_iv_addr_expr(
                imms,
                insts,
                reg_stride,
                write_cnt,
                write_inst_idx,
                wi.b,
                depth + 1,
            )?;
            Some((
                IvAddrExpr::Add(Box::new(ea), Box::new(eb)),
                sa.checked_add(sb)?,
            ))
        }
        IrOp::Sub64 => {
            let (ea, sa) = parse_iv_addr_expr(
                imms,
                insts,
                reg_stride,
                write_cnt,
                write_inst_idx,
                wi.a,
                depth + 1,
            )?;
            let (eb, sb) = parse_iv_addr_expr(
                imms,
                insts,
                reg_stride,
                write_cnt,
                write_inst_idx,
                wi.b,
                depth + 1,
            )?;
            Some((
                IvAddrExpr::Sub(Box::new(ea), Box::new(eb)),
                sa.checked_sub(sb)?,
            ))
        }
        IrOp::Shl64 => {
            let bwi = if wi.b != NO_VAL {
                &insts[wi.b as usize]
            } else {
                return None;
            };
            if bwi.fl_dead() || bwi.op != IrOp::K64 {
                return None;
            }
            let sh = imms[bwi.aux16 as usize];
            if sh > 4 {
                return None;
            }
            let (ea, sa) = parse_iv_addr_expr(
                imms,
                insts,
                reg_stride,
                write_cnt,
                write_inst_idx,
                wi.a,
                depth + 1,
            )?;
            let s_sh = sa.checked_mul(1i64 << sh)?;
            Some((IvAddrExpr::Shl(Box::new(ea), sh as u8), s_sh))
        }
        _ => None,
    }
}

/// Analyze a straight-line `v1 self_loop` for monotonic constant-stride memory
/// induction variables (`1..=2` active guard sites, `|stride| <= 512`, at least
/// one strided site). Enables a single `cbz safe_rem, probe_blk` at loop head
/// with ZERO per-access checks inside the loop body!
pub(crate) fn analyze_self_loop_iv_plan(
    imms: &[u64],
    insts: &[WireInst],
    plans: &[GuardPlan],
) -> Option<SelfLoopIvPlan> {
    let mut write_cnt = [0u8; 32];
    let mut write_val = [NO_VAL; 32];
    let mut write_inst_idx = [usize::MAX; 32];
    for (idx, wi) in insts.iter().enumerate() {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        match wi.op {
            IrOp::SideExit
            | IrOp::TermSvc
            | IrOp::AtomicLoad
            | IrOp::AtomicStore
            | IrOp::AtomicRmw
            | IrOp::AtomicCas => return None,
            IrOp::SetX => {
                if wi.aux <= SLOT_SP {
                    let r = wi.aux as usize;
                    write_cnt[r] = write_cnt[r].saturating_add(1);
                    write_val[r] = wi.a;
                    if write_inst_idx[r] == usize::MAX {
                        write_inst_idx[r] = idx;
                    }
                }
            }
            _ => {}
        }
    }

    // Identify per-GPR constant per-iteration stride.
    let mut reg_stride: [Option<i64>; 32] = [None; 32];
    for r in 0..32usize {
        if write_cnt[r] == 0 {
            reg_stride[r] = Some(0);
        } else if write_cnt[r] == 1 && write_val[r] != NO_VAL {
            let vwi = &insts[write_val[r] as usize];
            if vwi.fl_dead() || vwi.a == NO_VAL || vwi.b == NO_VAL {
                continue;
            }
            let awi = &insts[vwi.a as usize];
            let bwi = &insts[vwi.b as usize];
            match vwi.op {
                IrOp::Add64 => {
                    if !awi.fl_dead()
                        && awi.op == IrOp::GetX
                        && awi.aux as usize == r
                        && !bwi.fl_dead()
                        && bwi.op == IrOp::K64
                    {
                        reg_stride[r] = Some(imms[bwi.aux16 as usize] as i64);
                    } else if !bwi.fl_dead()
                        && bwi.op == IrOp::GetX
                        && bwi.aux as usize == r
                        && !awi.fl_dead()
                        && awi.op == IrOp::K64
                    {
                        reg_stride[r] = Some(imms[awi.aux16 as usize] as i64);
                    }
                }
                IrOp::Sub64 => {
                    if !awi.fl_dead()
                        && awi.op == IrOp::GetX
                        && awi.aux as usize == r
                        && !bwi.fl_dead()
                        && bwi.op == IrOp::K64
                    {
                        if let Some(neg) = (imms[bwi.aux16 as usize] as i64).checked_neg() {
                            reg_stride[r] = Some(neg);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut sites = Vec::new();
    let mut inst_to_site = vec![None; insts.len()];
    for (i, wi) in insts.iter().enumerate() {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        if !matches!(
            wi.op,
            IrOp::MemLoad | IrOp::MemStore | IrOp::MemLoadV | IrOp::MemStoreV
        ) || (wi.aux16 & MEM_PAIR_HI) != 0
            || wi.a == NO_VAL
        {
            continue;
        }
        let (va_idx, extra_off, check_sz, req_mask) = match plans[i] {
            GuardPlan::Skip { leader } => {
                let s = inst_to_site[leader]?;
                inst_to_site[i] = Some(s);
                continue;
            }
            GuardPlan::Normal => {
                let is_vec = matches!(wi.op, IrOp::MemLoadV | IrOp::MemStoreV);
                let sz_log2 = if is_vec {
                    wi.aux16 & 7
                } else {
                    wi.aux16 & MEM_SZ_MASK
                };
                if is_vec && sz_log2 > 4 {
                    return None;
                }
                let size = 1u64 << sz_log2;
                let check_sz = if (wi.aux16 & MEM_PAIR_LO) != 0 {
                    size * 2
                } else {
                    size
                };
                let req = match wi.op {
                    IrOp::MemLoad | IrOp::MemLoadV => 1,
                    IrOp::MemStore | IrOp::MemStoreV => 2,
                    _ => unreachable!(),
                };
                (wi.a, 0i64, check_sz, req)
            }
            GuardPlan::Coalesced {
                base_inst,
                min_off,
                span,
                req_mask,
                ..
            } => (base_inst, min_off, span, req_mask),
        };
        if check_sz == 0 || check_sz > 1024 {
            return None;
        }
        let (expr, stride) = parse_iv_addr_expr(
            imms,
            insts,
            &reg_stride,
            &write_cnt,
            &write_inst_idx,
            va_idx,
            0,
        )?;
        if stride.unsigned_abs() > 512 {
            return None;
        }
        let site_idx = sites.len();
        sites.push(IvSite {
            expr,
            extra_off,
            check_sz,
            req_mask,
            stride,
        });
        if sites.len() > 2 {
            return None;
        }
        inst_to_site[i] = Some(site_idx);
    }

    if sites.is_empty() || !sites.iter().any(|s| s.stride != 0) {
        return None;
    }
    Some(SelfLoopIvPlan {
        sites,
        inst_to_site,
    })
}

pub(crate) fn eval_iv_addr_expr(
    pos: &mut FuncCursor<'_>,
    expr: &IvAddrExpr,
    promoted: &PromotedState<'_>,
    x_ptr: Value,
    trusted_mem: MemFlagsData,
) -> Value {
    match expr {
        IvAddrExpr::Reg(r) => {
            if let Some(v) = promoted.cur_x[*r as usize] {
                v
            } else {
                pos.ins()
                    .load(types::I64, trusted_mem, x_ptr, (*r as i32) * 8)
            }
        }
        IvAddrExpr::Const(k) => pos.ins().iconst(types::I64, *k),
        IvAddrExpr::Add(a, b) => {
            let va = eval_iv_addr_expr(pos, a, promoted, x_ptr, trusted_mem);
            let vb = eval_iv_addr_expr(pos, b, promoted, x_ptr, trusted_mem);
            pos.ins().iadd(va, vb)
        }
        IvAddrExpr::Sub(a, b) => {
            let va = eval_iv_addr_expr(pos, a, promoted, x_ptr, trusted_mem);
            let vb = eval_iv_addr_expr(pos, b, promoted, x_ptr, trusted_mem);
            pos.ins().isub(va, vb)
        }
        IvAddrExpr::Shl(a, sh) => {
            let va = eval_iv_addr_expr(pos, a, promoted, x_ptr, trusted_mem);
            pos.ins().ishl_imm_u(va, *sh as i64)
        }
    }
}


#[derive(Debug, Clone, Copy)]
pub(crate) enum GuardPlan {
    /// Emit normal per-instruction `hw_perm` guard.
    Normal,
    /// Emit a single coalesced guard covering `[base + min_off, base + min_off + span)`
    /// with combined `req_mask` (1=R, 2=W, 3=R|W).
    /// `req_align` is the max power-of-2 member access width (`<= 32`), and
    /// `member_aligned` is true iff every member's `(off - min_off)` is a multiple
    /// of its own access width (allowing safe non-contiguous 2-page SW D-TLB split
    /// whenever `va_lo` is aligned to `req_align`).
    Coalesced {
        base_inst: u16,
        min_off: i64,
        span: u64,
        req_mask: i64,
        req_align: u8,
        member_aligned: bool,
    },
    /// Already covered by an earlier `Coalesced` guard (`leader` inst index)
    /// in the same straight-line segment.
    Skip { leader: usize },
}

/// Reusable per-member guard planning output buffer (retains `affine` and
/// `plans` `Vec` capacities across compilations).
#[derive(Default)]
pub(crate) struct MemberGuardBuf {
    pub(crate) valid: bool,
    pub(crate) affine: Vec<(u16, i64)>,
    pub(crate) plans: Vec<GuardPlan>,
}

#[derive(Default)]
struct HwSpanCluster {
    base_inst: u16,
    first_inst: usize,
    min_off: i128,
    max_end: i128,
    req_mask: i64,
    members: Vec<usize>,
}

#[derive(Default)]
struct SwSpanCluster {
    base_inst: u16,
    is_write: bool,
    max_span: u64,
    first_inst: usize,
    min_off: i128,
    max_end: i128,
    /// `(inst_idx, off, check_sz)` for every member in the cluster.
    members: Vec<(usize, i128, u64)>,
}

/// Reusable scratch storage for `plan_hw_perm_guards_into` and
/// `plan_sw_dtlb_guards_into`, recycling active cluster lists and per-cluster
/// `members` `Vec`s with zero heap allocations after warmup.
#[derive(Default)]
pub(crate) struct GuardScratch {
    hw_active: Vec<HwSpanCluster>,
    hw_spare: Vec<HwSpanCluster>,
    sw_active: Vec<SwSpanCluster>,
    sw_spare: Vec<SwSpanCluster>,
}

/// Pass 1 of address analysis: SSA affine expression folding (`Add64`/`Sub64`
/// with `K64`) mapping each SSA instruction index to `(base_ir_val, const_off)`
/// into reusable `affine`.
pub(crate) fn analyze_affine_addrs_into(
    imms: &[u64],
    insts: &[WireInst],
    affine: &mut Vec<(u16, i64)>,
) {
    let n = insts.len();
    affine.clear();
    affine.reserve(n);
    for i in 0..n {
        affine.push((i as u16, 0i64));
    }

    for (i, wi) in insts.iter().enumerate() {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        match wi.op {
            IrOp::Add64 => {
                if wi.a != NO_VAL && wi.b != NO_VAL {
                    let a_idx = wi.a as usize;
                    let b_idx = wi.b as usize;
                    let b_wi = &insts[b_idx];
                    let a_wi = &insts[a_idx];
                    if !b_wi.fl_dead() && b_wi.op == IrOp::K64 {
                        let imm = imms[b_wi.aux16 as usize] as i64;
                        let (base, off) = affine[a_idx];
                        if let Some(new_off) = off.checked_add(imm) {
                            affine[i] = (base, new_off);
                        }
                    } else if !a_wi.fl_dead() && a_wi.op == IrOp::K64 {
                        let imm = imms[a_wi.aux16 as usize] as i64;
                        let (base, off) = affine[b_idx];
                        if let Some(new_off) = off.checked_add(imm) {
                            affine[i] = (base, new_off);
                        }
                    }
                }
            }
            IrOp::Sub64 => {
                if wi.a != NO_VAL && wi.b != NO_VAL {
                    let a_idx = wi.a as usize;
                    let b_idx = wi.b as usize;
                    let b_wi = &insts[b_idx];
                    if !b_wi.fl_dead() && b_wi.op == IrOp::K64 {
                        let imm = imms[b_wi.aux16 as usize] as i64;
                        let (base, off) = affine[a_idx];
                        if let Some(new_off) = off.checked_sub(imm) {
                            affine[i] = (base, new_off);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

/// Pass 1 of address analysis returning an owned `Vec` (convenience wrapper).
pub(crate) fn analyze_affine_addrs(imms: &[u64], insts: &[WireInst]) -> Vec<(u16, i64)> {
    let mut affine = Vec::with_capacity(insts.len());
    analyze_affine_addrs_into(imms, insts, &mut affine);
    affine
}

/// Zero-allocation `hw_perm` guard planner writing into reusable `affine`,
/// `plans`, and `scratch`.
///
/// When `split_rw == true` (used for `HwMmu` `v2` looping members with
/// `LoopPage`), read (`req_bit = 1`) and write (`req_bit = 2`) clusters are
/// kept strictly separate so every `GuardPlan` maps cleanly to a single
/// `(is_write, is_sp_fp)` `LoopPage` slot while preserving W-only page safety
/// and SMC `code_flag` bit 63 separation.
pub(crate) fn plan_hw_perm_guards_into(
    imms: &[u64],
    insts: &[WireInst],
    split_rw: bool,
    scratch: &mut GuardScratch,
    affine: &mut Vec<(u16, i64)>,
    plans: &mut Vec<GuardPlan>,
) {
    let n = insts.len();
    analyze_affine_addrs_into(imms, insts, affine);
    plans.clear();
    plans.resize(n, GuardPlan::Normal);

    let commit_cluster = |cl: &HwSpanCluster, plans: &mut [GuardPlan]| {
        if cl.members.len() >= 2 && cl.max_end > cl.min_off {
            let span = (cl.max_end - cl.min_off) as u64;
            if span <= 1024 {
                plans[cl.first_inst] = GuardPlan::Coalesced {
                    base_inst: cl.base_inst,
                    min_off: cl.min_off as i64,
                    span,
                    req_mask: cl.req_mask,
                    req_align: 1,
                    member_aligned: false,
                };
                for &m_idx in &cl.members[1..] {
                    plans[m_idx] = GuardPlan::Skip {
                        leader: cl.first_inst,
                    };
                }
            }
        }
    };

    scratch.hw_spare.extend(scratch.hw_active.drain(..));
    for (i, wi) in insts.iter().enumerate() {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        match wi.op {
            IrOp::SideExit
            | IrOp::TermGoto
            | IrOp::TermCond
            | IrOp::TermIndirect
            | IrOp::TermSvc
            | IrOp::AtomicLoad
            | IrOp::AtomicStore
            | IrOp::AtomicRmw
            | IrOp::AtomicCas
            | IrOp::RefundJl => {
                for cl in scratch.hw_active.drain(..) {
                    commit_cluster(&cl, plans);
                    scratch.hw_spare.push(cl);
                }
            }
            IrOp::MemLoad | IrOp::MemStore | IrOp::MemLoadV | IrOp::MemStoreV => {
                if (wi.aux16 & MEM_PAIR_HI) != 0 || wi.a == NO_VAL {
                    continue;
                }
                let is_vec = matches!(wi.op, IrOp::MemLoadV | IrOp::MemStoreV);
                let sz_log2 = if is_vec {
                    wi.aux16 & 7
                } else {
                    wi.aux16 & MEM_SZ_MASK
                };
                if is_vec && sz_log2 > 4 {
                    continue;
                }
                let size = 1u64 << sz_log2;
                let check_sz = if (wi.aux16 & MEM_PAIR_LO) != 0 {
                    size * 2
                } else {
                    size
                };
                let req_bit = match wi.op {
                    IrOp::MemLoad | IrOp::MemLoadV => 1,
                    IrOp::MemStore | IrOp::MemStoreV => 2,
                    _ => unreachable!(),
                };
                let (base_inst, off_i64) = affine[wi.a as usize];
                let off = off_i64 as i128;
                let end = off + (check_sz as i128);

                if let Some(cl) = scratch
                    .hw_active
                    .iter_mut()
                    .find(|c| c.base_inst == base_inst && (!split_rw || c.req_mask == req_bit))
                {
                    let new_min = cl.min_off.min(off);
                    let new_max = cl.max_end.max(end);
                    if new_max > new_min && (new_max - new_min) <= 1024 {
                        cl.min_off = new_min;
                        cl.max_end = new_max;
                        cl.req_mask |= req_bit;
                        cl.members.push(i);
                    } else {
                        commit_cluster(cl, plans);
                        cl.base_inst = base_inst;
                        cl.first_inst = i;
                        cl.min_off = off;
                        cl.max_end = end;
                        cl.req_mask = req_bit;
                        cl.members.clear();
                        cl.members.push(i);
                    }
                } else {
                    let mut cl = scratch.hw_spare.pop().unwrap_or_default();
                    cl.base_inst = base_inst;
                    cl.first_inst = i;
                    cl.min_off = off;
                    cl.max_end = end;
                    cl.req_mask = req_bit;
                    cl.members.clear();
                    cl.members.push(i);
                    scratch.hw_active.push(cl);
                }
            }
            _ => {}
        }
    }
    for cl in scratch.hw_active.drain(..) {
        commit_cluster(&cl, plans);
        scratch.hw_spare.push(cl);
    }
}

/// Coalesce same-base `hw_perm` guards within each straight-line segment (between
/// `SideExit`/`Term*`/`Atomic*`/`RefundJl` barriers) whose combined span is `<= 1024`.
pub(crate) fn plan_hw_perm_guards(imms: &[u64], insts: &[WireInst]) -> (Vec<(u16, i64)>, Vec<GuardPlan>) {
    let mut scratch = GuardScratch::default();
    let mut affine = Vec::with_capacity(insts.len());
    let mut plans = Vec::with_capacity(insts.len());
    plan_hw_perm_guards_into(imms, insts, false, &mut scratch, &mut affine, &mut plans);
    (affine, plans)
}

/// Zero-allocation straight-line same-base SW D-TLB span coalescing planner
/// writing into reusable `affine`, `plans`, and `scratch`.
pub(crate) fn plan_sw_dtlb_guards_into(
    imms: &[u64],
    insts: &[WireInst],
    scratch: &mut GuardScratch,
    affine: &mut Vec<(u16, i64)>,
    plans: &mut Vec<GuardPlan>,
) {
    let n = insts.len();
    analyze_affine_addrs_into(imms, insts, affine);
    plans.clear();
    plans.resize(n, GuardPlan::Normal);

    let commit_cluster = |cl: &SwSpanCluster, plans: &mut [GuardPlan]| {
        if cl.members.len() >= 2 && cl.max_end > cl.min_off {
            let span_i128 = cl.max_end - cl.min_off;
            if span_i128 > 0 && span_i128 <= cl.max_span as i128 {
                let span = span_i128 as u64;
                let mut max_align = 1u64;
                let mut all_aligned = true;
                for &(_, m_off, m_sz) in &cl.members {
                    if m_sz > max_align {
                        max_align = m_sz;
                    }
                    let rel = (m_off - cl.min_off) as u64;
                    if !m_sz.is_power_of_two() || m_sz > 32 || (rel & (m_sz - 1)) != 0 {
                        all_aligned = false;
                    }
                }
                let req_align = if all_aligned && max_align.is_power_of_two() && max_align <= 32 {
                    max_align as u8
                } else {
                    all_aligned = false;
                    1
                };
                plans[cl.first_inst] = GuardPlan::Coalesced {
                    base_inst: cl.base_inst,
                    min_off: cl.min_off as i64,
                    span,
                    req_mask: if cl.is_write { 2 } else { 1 },
                    req_align,
                    member_aligned: all_aligned,
                };
                for &(m_idx, _, _) in &cl.members[1..] {
                    plans[m_idx] = GuardPlan::Skip {
                        leader: cl.first_inst,
                    };
                }
            }
        }
    };

    scratch.sw_spare.extend(scratch.sw_active.drain(..));
    for (i, wi) in insts.iter().enumerate() {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        match wi.op {
            IrOp::SideExit
            | IrOp::TermGoto
            | IrOp::TermCond
            | IrOp::TermIndirect
            | IrOp::TermSvc
            | IrOp::AtomicLoad
            | IrOp::AtomicStore
            | IrOp::AtomicRmw
            | IrOp::AtomicCas
            | IrOp::RefundJl
            | IrOp::LegacyOp => {
                for cl in scratch.sw_active.drain(..) {
                    commit_cluster(&cl, plans);
                    scratch.sw_spare.push(cl);
                }
            }
            IrOp::MemLoad | IrOp::MemStore | IrOp::MemLoadV | IrOp::MemStoreV => {
                if (wi.aux16 & MEM_PAIR_HI) != 0 || wi.a == NO_VAL {
                    continue;
                }
                let is_vec = matches!(wi.op, IrOp::MemLoadV | IrOp::MemStoreV);
                let sz_log2 = if is_vec {
                    wi.aux16 & 7
                } else {
                    wi.aux16 & MEM_SZ_MASK
                };
                if is_vec && sz_log2 > 4 {
                    continue;
                }
                let size = 1u64 << sz_log2;
                let check_sz = if (wi.aux16 & MEM_PAIR_LO) != 0 {
                    size * 2
                } else {
                    size
                };
                let is_write = matches!(wi.op, IrOp::MemStore | IrOp::MemStoreV);
                let (base_inst, off_i64) = affine[wi.a as usize];
                let off = off_i64 as i128;
                let end = off + (check_sz as i128);
                let bwi = &insts[base_inst as usize];
                let max_span: u64 = if !bwi.fl_dead()
                    && bwi.op == IrOp::GetX
                    && (bwi.aux == SLOT_SP || bwi.aux == SLOT_FP)
                {
                    256
                } else {
                    64
                };

                if let Some(cl) = scratch
                    .sw_active
                    .iter_mut()
                    .find(|c| c.base_inst == base_inst && c.is_write == is_write)
                {
                    let new_min = cl.min_off.min(off);
                    let new_max = cl.max_end.max(end);
                    if new_max > new_min && (new_max - new_min) <= cl.max_span as i128 {
                        cl.min_off = new_min;
                        cl.max_end = new_max;
                        cl.members.push((i, off, check_sz));
                    } else {
                        commit_cluster(cl, plans);
                        cl.base_inst = base_inst;
                        cl.is_write = is_write;
                        cl.max_span = max_span;
                        cl.first_inst = i;
                        cl.min_off = off;
                        cl.max_end = end;
                        cl.members.clear();
                        cl.members.push((i, off, check_sz));
                    }
                } else {
                    let mut cl = scratch.sw_spare.pop().unwrap_or_default();
                    cl.base_inst = base_inst;
                    cl.is_write = is_write;
                    cl.max_span = max_span;
                    cl.first_inst = i;
                    cl.min_off = off;
                    cl.max_end = end;
                    cl.members.clear();
                    cl.members.push((i, off, check_sz));
                    scratch.sw_active.push(cl);
                }
            }
            _ => {}
        }
    }
    for cl in scratch.sw_active.drain(..) {
        commit_cluster(&cl, plans);
        scratch.sw_spare.push(cl);
    }
}

/// Straight-line same-base SW D-TLB span coalescing planner returning owned `Vec`s.
pub(crate) fn plan_sw_dtlb_guards(
    imms: &[u64],
    insts: &[WireInst],
) -> (Vec<(u16, i64)>, Vec<GuardPlan>) {
    let mut scratch = GuardScratch::default();
    let mut affine = Vec::with_capacity(insts.len());
    let mut plans = Vec::with_capacity(insts.len());
    plan_sw_dtlb_guards_into(imms, insts, &mut scratch, &mut affine, &mut plans);
    (affine, plans)
}

pub(crate) fn collect_self_loop_window_insts(insts: &[WireInst], plans: &[GuardPlan]) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, wi) in insts.iter().enumerate() {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        if matches!(
            wi.op,
            IrOp::MemLoad | IrOp::MemStore | IrOp::MemLoadV | IrOp::MemStoreV
        ) && (wi.aux16 & MEM_PAIR_HI) == 0
            && wi.a != NO_VAL
            && !matches!(plans[i], GuardPlan::Skip { .. })
        {
            out.push(i);
            if out.len() >= MAX_SELF_LOOP_PAGE_WINDOWS {
                break;
            }
        }
    }
    out
}

pub(crate) fn count_sp_fp_guard_sites(
    insts: &[WireInst],
    affine: &[(u16, i64)],
    plans: &[GuardPlan],
) -> (usize, usize) {
    let mut sp = 0usize;
    let mut fp = 0usize;
    for (i, wi) in insts.iter().enumerate() {
        if wi.fl_dead() || wi.op == IrOp::Nop {
            continue;
        }
        if matches!(
            wi.op,
            IrOp::MemLoad | IrOp::MemStore | IrOp::MemLoadV | IrOp::MemStoreV
        ) && (wi.aux16 & MEM_PAIR_HI) == 0
            && wi.a != NO_VAL
            && !matches!(plans[i], GuardPlan::Skip { .. })
        {
            let base_inst = match plans[i] {
                GuardPlan::Coalesced { base_inst, .. } => base_inst,
                GuardPlan::Normal => affine[wi.a as usize].0,
                GuardPlan::Skip { .. } => continue,
            };
            let bwi = &insts[base_inst as usize];
            if !bwi.fl_dead() && bwi.op == IrOp::GetX {
                if bwi.aux == SLOT_SP {
                    sp += 1;
                } else if bwi.aux == SLOT_FP {
                    fp += 1;
                }
            }
        }
    }
    (sp, fp)
}

