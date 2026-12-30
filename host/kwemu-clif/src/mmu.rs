// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Guest memory access & MMU lowering: hardware permission guards, cold SW D-TLB
//! fallback, page-cached translation, coalesced guards, and alignment checks.

use cranelift_codegen::cursor::{Cursor, FuncCursor};
use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{BlockArg, InstBuilder, MemFlagsData, Value, types};

use crate::abi::{
    CTX_MEM0_PTR_OFF, CTX_MEM0_SAFE_LIMIT_OFF, CTX_TLB_R_PTR_OFF, CTX_TLB_W_PTR_OFF, SLOT_FP,
    SLOT_NZCV_OFF, SLOT_SP,
};
use crate::builder::emit_pack_nzcv;
use crate::exit::{SharedHandback, emit_single_branch_handback};
use crate::plan::{
    GuardPlan, LazyFlag, PAGE_BASE_SENTINEL, PageCacheState, PromotedState, SwDirCache,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_planned_mem_guard(
    pos: &mut FuncCursor<'_>,
    inst_i: usize,
    wi_a: u16,
    v_va: Value,
    default_check_sz: u64,
    default_req_mask: i64,
    insts: &[WireInst],
    vals: &[Option<Value>],
    affine: &[(u16, i64)],
    plan: GuardPlan,
    coalesced_bases: &mut [Option<Value>],
    page_cache: &mut PageCacheState,
    full_hw_perm: bool,
    va_limit_is_4gib: bool,
    ctx_ptr: Value,
    gva_ptr: Value,
    perm_ptr: Value,
    va_limit: Value,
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
    if page_cache.iv_skip_all_guards {
        if let Some(site_idx) = page_cache.iv_sw_site(inst_i) {
            return Ok(page_cache.iv_sw_diffs[site_idx]);
        }
        return Ok(gva_ptr);
    }
    let is_coalesced_leader = matches!(plan, GuardPlan::Coalesced { .. });
    let (guard_va, check_sz, req_mask, base_inst) = match plan {
        GuardPlan::Skip { leader } => {
            return coalesced_bases[leader].ok_or(WireError::TypeMismatch {
                inst: inst_i,
                expected: "coalesced_base",
            });
        }
        GuardPlan::Normal => (
            v_va,
            default_check_sz,
            default_req_mask,
            affine[wi_a as usize].0,
        ),
        GuardPlan::Coalesced {
            base_inst,
            min_off,
            span,
            req_mask,
        } => {
            let cur_off = affine[wi_a as usize].1;
            let guard_va = if min_off == cur_off {
                v_va
            } else {
                let base_val = vals[base_inst as usize].ok_or(WireError::TypeMismatch {
                    inst: inst_i,
                    expected: "value",
                })?;
                if min_off == 0 {
                    base_val
                } else {
                    pos.ins().iadd_imm_s(base_val, min_off)
                }
            };
            (guard_va, span, req_mask, base_inst)
        }
    };

    // Tier 1A: `v1 self_loop` per-site page-window cache.
    if let Some(slot_pos) = page_cache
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
        if is_coalesced_leader {
            coalesced_bases[inst_i] = Some(eff_base);
        }
        return Ok(eff_base);
    }

    // Tier 1B: `v2 region` region-wide `SP` (x31) / `FP` (x29) RW page-window cache.
    let bwi = &insts[base_inst as usize];
    if !bwi.fl_dead() && bwi.op == IrOp::GetX {
        let region_slot = if bwi.aux == SLOT_SP {
            Some(0usize)
        } else if bwi.aux == SLOT_FP {
            Some(1usize)
        } else {
            None
        };
        if let Some(rs) = region_slot {
            if let Some(cur_vpn) = page_cache.region_vpns[rs] {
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
                if is_coalesced_leader {
                    coalesced_bases[inst_i] = Some(eff_base);
                }
                return Ok(eff_base);
            }
        }
    }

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
    let eff_base = eff_base_opt.expect("ColdSwFallback returns eff_base");
    if is_coalesced_leader {
        coalesced_bases[inst_i] = Some(eff_base);
    }
    Ok(eff_base)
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
        (flag_stub, Vec::new(), Some(flag_stub))
    };

    // 1. Load `tlb_ptr` (`tlb_w_ptr` for write / R|W groups, `tlb_r_ptr` for read-only).
    let tlb_off = if (req_mask & 2) != 0 {
        CTX_TLB_W_PTR_OFF
    } else {
        CTX_TLB_R_PTR_OFF
    };
    let tlb_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, sw.ctx_ptr, tlb_off);

    // 2. Reject null `tlb_ptr` (e.g. standalone `HwMmu` tests), 4 KiB straddles,
    //    and misaligned atomics before dereferencing `tlb_ptr`.
    let mut early_fail = pos.ins().icmp_imm_s(IntCC::Equal, tlb_ptr, 0);
    if check_size > 1 {
        if require_aligned {
            debug_assert!(check_size.is_power_of_two() && check_size <= 4096);
            // Natural power-of-2 alignment (<= 4096) guarantees zero 4 KiB straddle.
            let mis = pos.ins().band_imm_s(va, (check_size - 1) as i64);
            let mis_nz = pos.ins().icmp_imm_s(IntCC::NotEqual, mis, 0);
            early_fail = pos.ins().bor(early_fail, mis_nz);
        } else {
            let page_off = pos.ins().band_imm_s(va, 0xfff);
            let straddle = pos.ins().icmp_imm_s(
                IntCC::UnsignedGreaterThan,
                page_off,
                (4096 - check_size) as i64,
            );
            early_fail = pos.ins().bor(early_fail, straddle);
        }
    }

    let probe_sw_blk = pos.func.dfg.make_block();
    pos.func.layout.append_block(probe_sw_blk);
    pos.func.layout.set_cold(probe_sw_blk);
    pos.ins()
        .brif(early_fail, hb_target_blk, &hb_target_args, probe_sw_blk, &[]);

    // 3. Probe the 16384-entry SW D-TLB using `kwemu.dtlbIdx`'s exact hash
    //    matching `emit_sw_dtlb_translate`:
    //    `byte_off = ((va >> 8) ^ ((va >> 15) & 0x3f000)) & 0x3fff0`.
    pos.goto_bottom(probe_sw_blk);
    let lo = pos.ins().ushr_imm_u(va, 8);
    let hi_raw = pos.ins().ushr_imm_u(va, 15);
    let hi = pos.ins().band_imm_s(hi_raw, 0x3f000);
    let xored = pos.ins().bxor(lo, hi);
    let byte_off = pos.ins().band_imm_s(xored, 0x3fff0);
    let entry_ptr = pos.ins().iadd(tlb_ptr, byte_off);

    let tag = pos.ins().load(types::I64, trusted_mem, entry_ptr, 0);
    let vpn = pos.ins().ushr_imm_u(va, 12);
    // For writes, `code_flag` (bit 63) in `tlb_w.tag` automatically makes `tag != vpn`.
    let tag_miss = pos.ins().icmp(IntCC::NotEqual, tag, vpn);

    // 4. Load `mem0_ptr` and `mem0_safe_limit` strictly inside this cold block,
    //    compute `host_off`, and verify `[host_off, host_off + check_size)` fits in `mem0`.
    let mem0_ptr = pos
        .ins()
        .load(types::I64, trusted_mem, sw.ctx_ptr, CTX_MEM0_PTR_OFF);
    let mem0_safe_limit =
        pos.ins()
            .load(types::I64, trusted_mem, sw.ctx_ptr, CTX_MEM0_SAFE_LIMIT_OFF);

    let (oob, cold_base) = if sw.full_page {
        let page_va = pos.ins().band_imm_s(va, !0xfffi64);
        let page_host_off = if sw.is_mem32 {
            let add32 = pos.ins().load(types::I32, trusted_mem, entry_ptr, 8);
            let page_va32 = pos.ins().ireduce(types::I32, page_va);
            let off32 = pos.ins().iadd(add32, page_va32);
            pos.ins().uextend(types::I64, off32)
        } else {
            let add64 = pos.ins().load(types::I64, trusted_mem, entry_ptr, 8);
            pos.ins().iadd(add64, page_va)
        };
        let k4079 = pos.ins().iconst(types::I64, 4079);
        let has_4k = pos.ins().icmp_imm_s(
            IntCC::UnsignedGreaterThanOrEqual,
            mem0_safe_limit,
            4080,
        );
        let sub4079 = pos.ins().isub(mem0_safe_limit, k4079);
        let zero64 = pos.ins().iconst(types::I64, 0);
        let mem0_page_excl = pos.ins().select(has_4k, sub4079, zero64);
        let oob = pos.ins().icmp(
            IntCC::UnsignedGreaterThanOrEqual,
            page_host_off,
            mem0_page_excl,
        );
        let page_ptr = pos.ins().iadd(mem0_ptr, page_host_off);
        let cold_base = pos.ins().isub(page_ptr, page_va);
        (oob, cold_base)
    } else {
        let host_off = if sw.is_mem32 {
            let add32 = pos.ins().load(types::I32, trusted_mem, entry_ptr, 8);
            let va32 = pos.ins().ireduce(types::I32, va);
            let off32 = pos.ins().iadd(add32, va32);
            pos.ins().uextend(types::I64, off32)
        } else {
            let add64 = pos.ins().load(types::I64, trusted_mem, entry_ptr, 8);
            pos.ins().iadd(add64, va)
        };

        let oob = if check_size <= 16 {
            pos.ins()
                .icmp(IntCC::UnsignedGreaterThan, host_off, mem0_safe_limit)
        } else {
            let extra = (check_size - 16) as i64;
            let too_small =
                pos.ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, mem0_safe_limit, extra);
            let max_off = pos.ins().iadd_imm_s(mem0_safe_limit, -extra);
            let past_end = pos.ins().icmp(IntCC::UnsignedGreaterThan, host_off, max_off);
            pos.ins().bor(too_small, past_end)
        };
        let host_addr = pos.ins().iadd(mem0_ptr, host_off);
        let cold_base = pos.ins().isub(host_addr, va);
        (oob, cold_base)
    };

    let sw_fail = pos.ins().bor(tag_miss, oob);
    if sw.want_hw_hit_flag {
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

            let (eff_base_opt, is_hw_hit_opt, ok_fast_args): (
                Option<Value>,
                Option<Value>,
                Vec<BlockArg>,
            ) = if let Some(sw) = sw_fallback {
                let eb = pos.func.dfg.append_block_param(ok_blk, types::I64);
                if sw.want_hw_hit_flag {
                    let hit = pos.func.dfg.append_block_param(ok_blk, types::I8);
                    let one8 = pos.ins().iconst(types::I8, 1);
                    (Some(eb), Some(hit), vec![sw.gva_ptr.into(), one8.into()])
                } else {
                    (Some(eb), None, vec![sw.gva_ptr.into()])
                }
            } else {
                (None, None, Vec::new())
            };

            pos.ins()
                .brif(fail_nz, cold_refine_blk, &[], ok_blk, &ok_fast_args);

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
                    .brif(refine_fail, cold_sw_blk, &[], ok_blk, &ok_fast_args);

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

    let mut oob = pos
        .ins()
        .icmp(IntCC::UnsignedGreaterThan, host_off, mem0_safe_limit);
    if check_size > 16 {
        let hi_off = pos.ins().iadd_imm_s(host_off, (check_size - 16) as i64);
        let oob_hi = pos
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, hi_off, mem0_safe_limit);
        oob = pos.ins().bor(oob, oob_hi);
    }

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
/// - `LoopVpn`: `v1 self_loop` loop-carried 1-entry cache; `vpn != cached_vpn`
///   (plus straddle check when `check_size > 1`) + `base_diff + va`.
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
            vpn: cached_vpn,
            base_diff: cached_base_diff,
        } => {
            let hit_blk = pos.func.dfg.make_block();
            let cur_vpn = pos.func.dfg.append_block_param(hit_blk, types::I64);
            let cur_base_diff = pos.func.dfg.append_block_param(hit_blk, types::I64);
            let miss_blk = pos.func.dfg.make_block();
            pos.func.layout.append_block(hit_blk);
            pos.func.layout.append_block(miss_blk);
            pos.func.layout.set_cold(miss_blk);

            let vpn = pos.ins().ushr_imm_u(va, 12);
            let vpn_miss = pos.ins().icmp(IntCC::NotEqual, vpn, cached_vpn);
            let (miss, straddle_fail) = if check_size > 1 {
                let off = pos.ins().band_imm_s(va, 0xfff);
                let sf = pos.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    off,
                    (4096 - check_size) as i64,
                );
                (pos.ins().bor(vpn_miss, sf), Some(sf))
            } else {
                (vpn_miss, None)
            };
            pos.ins().brif(
                miss,
                miss_blk,
                &[],
                hit_blk,
                &[cached_vpn.into(), cached_base_diff.into()],
            );

            pos.goto_bottom(miss_blk);
            // Load SW D-TLB metadata strictly inside the cold `miss_blk` so
            // `mem0_ptr`/`mem0_page_excl`/`tlb_ptr` do NOT occupy live registers
            // across the hot `self_loop` body!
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
            let page_va = pos.ins().band_imm_s(va, !0xfffi64);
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
                .jump(hit_blk, &[vpn.into(), new_base_diff.into()]);

            pos.goto_bottom(hit_blk);
            *cache = SwDirCache::LoopVpn {
                vpn: cur_vpn,
                base_diff: cur_base_diff,
            };
            Ok(pos.ins().iadd(cur_base_diff, va))
        }
    }
}

/// Unified SW D-TLB address translation for normal (`MemLoad`/`MemStore`/
/// `MemLoadV`/`MemStoreV`) ops:
/// 1. `ivPlan` zero-check `base_diff + va` (`v1 self_loop` constant-stride)
/// 2. Intra-member same-base `(is_write, base_ir_val)` page cache (`v2` regions
///    & straight-line `v1` blocks, count >= 2 per base)
/// 3. Loop-carried `LoopVpn` cache (`v1 self_loop` non-constant-stride)
/// 4. Direct `emit_sw_dtlb_translate` (count-1 unrelated bases: 0 thrashing!)
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_sw_dtlb_access(
    pos: &mut FuncCursor<'_>,
    inst_i: usize,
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
    if let Some(site_idx) = page_cache.iv_sw_site(inst_i) {
        return Ok(pos.ins().iadd(page_cache.iv_sw_diffs[site_idx], va));
    }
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

