// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Register promotion, passthrough GPRs, page-cache state, induction-variable
//! loop memory planning, and affine/coalesced hardware permission guard planning.

use cranelift_codegen::cursor::FuncCursor;
use cranelift_codegen::ir::{BlockArg, Function, InstBuilder, MemFlagsData, Value, types};

use crate::abi::{SLOT_FP, SLOT_SP, SLOT_V0_OFF};
use crate::wire::{
    IrOp, MEM_PAIR_HI, MEM_PAIR_LO, MEM_SZ_MASK, NO_VAL, WireInst,
};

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
    pub(crate) fn push_args(self, out: &mut Vec<BlockArg>) {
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
pub(crate) enum LazyFlag {
    Sub { a: Value, b: Value, w32: bool },
    Add { a: Value, b: Value, w32: bool },
    Logic { res: Value, w32: bool },
    Ccmp { cond: Value, inner: usize, def_nzcv4: u8 },
    Exact { nzcv64: Value },
    Fcmp { a: Value, b: Value },
}

/// Tracks GPR (`x[0..31]`/`sp`) and V128 (`v[0..31]`, covering `V`/`D`/`S`)
/// slots promoted to Cranelift SSA block parameters across a `self_loop` or
/// `KWIR` v2 multi-block region, eliminating per-iteration/per-block `x_ptr`
/// memory traffic.
pub(crate) struct PromotedPlan {
    pub(crate) x_slots: Vec<u8>,
    pub(crate) written_x: [bool; 36],
    pub(crate) v_slots: Vec<u8>,
    pub(crate) written_v: [bool; 32],
}

impl PromotedPlan {
    pub(crate) fn passthrough_only() -> Self {
        Self {
            x_slots: PASSTHROUGH_X_SLOTS.to_vec(),
            written_x: [false; 36],
            v_slots: Vec::new(),
            written_v: [false; 32],
        }
    }

    pub(crate) fn from_streams<'a>(
        streams: impl Iterator<Item = &'a [WireInst]>,
        max_x: usize,
        max_v: usize,
        min_count: u32,
    ) -> Self {
        let mut x_cnt = [0u32; 36];
        let mut written_x = [false; 36];
        let mut v_cnt = [0u32; 32];
        let mut written_v = [false; 32];

        for insts in streams {
            for wi in insts {
                if wi.fl_dead() || wi.op == IrOp::Nop {
                    continue;
                }
                match wi.op {
                    IrOp::GetX => {
                        if wi.aux <= SLOT_SP {
                            x_cnt[wi.aux as usize] = x_cnt[wi.aux as usize].saturating_add(1);
                        }
                    }
                    IrOp::SetX => {
                        if wi.aux <= SLOT_SP {
                            x_cnt[wi.aux as usize] = x_cnt[wi.aux as usize].saturating_add(1);
                            written_x[wi.aux as usize] = true;
                        }
                    }
                    IrOp::GetV | IrOp::GetF32 | IrOp::GetF64 => {
                        if wi.aux < 32 {
                            v_cnt[wi.aux as usize] = v_cnt[wi.aux as usize].saturating_add(1);
                        }
                    }
                    IrOp::SetV | IrOp::SetF32 | IrOp::SetF64 => {
                        if wi.aux < 32 {
                            v_cnt[wi.aux as usize] = v_cnt[wi.aux as usize].saturating_add(1);
                            written_v[wi.aux as usize] = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        // Always reserve the 4 `CallConv::Tail` passthrough registers `[0, 1, 29, 31]`
        // first, then fill remaining slots up to `max_x` with the hottest other GPRs.
        let extra_max_x = max_x.saturating_sub(PASSTHROUGH_X_SLOTS.len());
        let mut x_pairs: Vec<(u32, u8)> = (0..=SLOT_SP)
            .filter_map(|s| {
                if is_passthrough_x(s) {
                    return None;
                }
                let c = x_cnt[s as usize];
                if c >= min_count { Some((c, s)) } else { None }
            })
            .collect();
        if x_pairs.len() > extra_max_x {
            x_pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            x_pairs.truncate(extra_max_x);
        }
        let mut x_slots: Vec<u8> =
            Vec::with_capacity(PASSTHROUGH_X_SLOTS.len() + x_pairs.len());
        x_slots.extend_from_slice(&PASSTHROUGH_X_SLOTS);
        x_slots.extend(x_pairs.into_iter().map(|(_, s)| s));
        x_slots.sort_unstable();

        let mut v_pairs: Vec<(u32, u8)> = (0..32u8)
            .filter_map(|s| {
                let c = v_cnt[s as usize];
                if c >= min_count { Some((c, s)) } else { None }
            })
            .collect();
        if v_pairs.len() > max_v {
            v_pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            v_pairs.truncate(max_v);
        }
        let mut v_slots: Vec<u8> = v_pairs.into_iter().map(|(_, s)| s).collect();
        v_slots.sort_unstable();

        Self {
            x_slots,
            written_x,
            v_slots,
            written_v,
        }
    }

    pub(crate) fn load_init(
        &self,
        pos: &mut FuncCursor<'_>,
        x_ptr: Value,
        in_pt: Option<PassthroughRegs>,
        trusted_mem: MemFlagsData,
        out: &mut Vec<BlockArg>,
    ) {
        for &s in &self.x_slots {
            if let Some(v) = in_pt.and_then(|pt| pt.get(s)) {
                out.push(v.into());
            } else {
                let v = pos.ins().load(types::I64, trusted_mem, x_ptr, (s as i32) * 8);
                out.push(v.into());
            }
        }
        for &s in &self.v_slots {
            let v = pos
                .ins()
                .load(types::I8X16, trusted_mem, x_ptr, SLOT_V0_OFF + (s as i32) * 16);
            out.push(v.into());
        }
    }

    pub(crate) fn append_block_params(
        &self,
        func: &mut Function,
        blk: cranelift_codegen::ir::Block,
    ) -> ([Option<Value>; 36], [Option<Value>; 32]) {
        let mut cur_x = [None; 36];
        let mut cur_v = [None; 32];
        for &s in &self.x_slots {
            cur_x[s as usize] = Some(func.dfg.append_block_param(blk, types::I64));
        }
        for &s in &self.v_slots {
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
    #[inline]
    pub(crate) fn passthrough(&self) -> PassthroughRegs {
        PassthroughRegs {
            sp: self.cur_x[31].expect("passthrough sp"),
            fp: self.cur_x[29].expect("passthrough fp"),
            x0: self.cur_x[0].expect("passthrough x0"),
            x1: self.cur_x[1].expect("passthrough x1"),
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

    pub(crate) fn push_jump_args(&self, out: &mut Vec<BlockArg>) {
        for &s in &self.plan.x_slots {
            out.push(self.cur_x[s as usize].expect("promoted x slot").into());
        }
        for &s in &self.plan.v_slots {
            out.push(self.cur_v[s as usize].expect("promoted v slot").into());
        }
    }
}


pub(crate) const MAX_SELF_LOOP_PAGE_WINDOWS: usize = 4;
/// Unmatchable page-base sentinel (`bit 11 = 1`): every masked page base
/// (`va & (!0xfff | (pow2 - 1))` for `pow2 <= 16`, or `va & !0xfff`) clears
/// bit 11, so `masked == PAGE_BASE_SENTINEL` is mathematically impossible for
/// all `2^64` guest VAs!
pub(crate) const PAGE_BASE_SENTINEL: i64 = 0x800;

/// Unmatchable 52-bit VPN sentinel (`u64::MAX`, top 12 bits = 1): `va >> 12`
/// always clears bits `[63:52]`, so `(va >> 12) == SW_VPN_SENTINEL` is
/// mathematically impossible for all `2^64` guest VAs!
pub(crate) const SW_VPN_SENTINEL: i64 = -1;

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
    /// `v1 self_loop` loop-carried 1-entry cache: `vpn` starts at
    /// `SW_VPN_SENTINEL` (`u64::MAX`), and `base_diff = page_host_ptr - page_va`.
    LoopVpn { vpn: Value, base_diff: Value },
}

pub(crate) struct PageCacheState {
    /// For `v1 self_loop` (`HwMmu` fallback non-constant stride): `(guard_inst_idx, cur_cached_page)`.
    pub(crate) loop_windows: Vec<(usize, Value)>,
    /// For `v2 region`: region-wide RW page-window cache for `[SP (x31), FP (x29)]`.
    pub(crate) region_vpns: [Option<Value>; 2],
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
    pub(crate) fn iv_sw_site(&self, inst_i: usize) -> Option<usize> {
        if self.iv_sw_diffs.is_empty() {
            None
        } else {
            self.iv_inst_to_site.get(inst_i).copied().flatten()
        }
    }

    pub(crate) fn push_region_args(&self, out: &mut Vec<BlockArg>) {
        for v in self.region_vpns.into_iter().flatten() {
            out.push(v.into());
        }
    }

    pub(crate) fn push_loop_args(&self, out: &mut Vec<BlockArg>) {
        if let Some(rem) = self.iv_rem {
            out.push(rem.into());
            for &diff in &self.iv_sw_diffs {
                out.push(diff.into());
            }
        } else if matches!(self.sw_r_cache, SwDirCache::LoopVpn { .. })
            || matches!(self.sw_w_cache, SwDirCache::LoopVpn { .. })
        {
            if let SwDirCache::LoopVpn { vpn, base_diff } = self.sw_r_cache {
                out.push(vpn.into());
                out.push(base_diff.into());
            }
            if let SwDirCache::LoopVpn { vpn, base_diff } = self.sw_w_cache {
                out.push(vpn.into());
                out.push(base_diff.into());
            }
        } else {
            for &(_, v) in &self.loop_windows {
                out.push(v.into());
            }
        }
    }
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
    /// Emit a single coalesced `hw_perm` guard covering `[base + min_off, base + min_off + span)`
    /// with combined `req_mask` (1=R, 2=W, 3=R|W).
    Coalesced {
        base_inst: u16,
        min_off: i64,
        span: u64,
        req_mask: i64,
    },
    /// Already covered by an earlier `Coalesced` guard (`leader` inst index)
    /// in the same straight-line segment.
    Skip { leader: usize },
}

/// Pre-scan `insts` to identify SSA affine address expressions (`base + off`) and
/// Pass 1 of address analysis: SSA affine expression folding (`Add64`/`Sub64`
/// with `K64`) mapping each SSA instruction index to `(base_ir_val, const_off)`.
pub(crate) fn analyze_affine_addrs(imms: &[u64], insts: &[WireInst]) -> Vec<(u16, i64)> {
    let n = insts.len();
    let mut affine: Vec<(u16, i64)> = (0..n).map(|i| (i as u16, 0i64)).collect();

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
    affine
}

/// coalesce same-base `hw_perm` guards within each straight-line segment (between
/// `SideExit`/`Term*`/`Atomic*`/`RefundJl` barriers) whose combined span is `<= 1024`.
pub(crate) fn plan_hw_perm_guards(imms: &[u64], insts: &[WireInst]) -> (Vec<(u16, i64)>, Vec<GuardPlan>) {
    let n = insts.len();
    let affine = analyze_affine_addrs(imms, insts);
    let mut plans = vec![GuardPlan::Normal; n];

    // Pass 2: straight-line same-base span clustering.
    struct SpanCluster {
        base_inst: u16,
        first_inst: usize,
        min_off: i128,
        max_end: i128,
        req_mask: i64,
        members: Vec<usize>,
    }

    let commit_cluster = |cl: &SpanCluster, plans: &mut [GuardPlan]| {
        if cl.members.len() >= 2 && cl.max_end > cl.min_off {
            let span = (cl.max_end - cl.min_off) as u64;
            if span <= 1024 {
                plans[cl.first_inst] = GuardPlan::Coalesced {
                    base_inst: cl.base_inst,
                    min_off: cl.min_off as i64,
                    span,
                    req_mask: cl.req_mask,
                };
                for &m_idx in &cl.members[1..] {
                    plans[m_idx] = GuardPlan::Skip {
                        leader: cl.first_inst,
                    };
                }
            }
        }
    };

    let mut active: Vec<SpanCluster> = Vec::new();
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
                for cl in &active {
                    commit_cluster(cl, &mut plans);
                }
                active.clear();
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

                if let Some(cl) = active.iter_mut().find(|c| c.base_inst == base_inst) {
                    let new_min = cl.min_off.min(off);
                    let new_max = cl.max_end.max(end);
                    if new_max > new_min && (new_max - new_min) <= 1024 {
                        cl.min_off = new_min;
                        cl.max_end = new_max;
                        cl.req_mask |= req_bit;
                        cl.members.push(i);
                    } else {
                        commit_cluster(cl, &mut plans);
                        *cl = SpanCluster {
                            base_inst,
                            first_inst: i,
                            min_off: off,
                            max_end: end,
                            req_mask: req_bit,
                            members: vec![i],
                        };
                    }
                } else {
                    active.push(SpanCluster {
                        base_inst,
                        first_inst: i,
                        min_off: off,
                        max_end: end,
                        req_mask: req_bit,
                        members: vec![i],
                    });
                }
            }
            _ => {}
        }
    }
    for cl in &active {
        commit_cluster(cl, &mut plans);
    }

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

