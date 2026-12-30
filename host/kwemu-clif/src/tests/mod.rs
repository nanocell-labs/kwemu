// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Unit tests for `kwemu-clif`, organized thematically.

use crate::*;

mod audit_and_reloc;
mod fp_simd;
mod mmu_atomic;
mod non_ro_and_hybrid;
mod region_tail;
mod v1_core;

pub(super) fn encode_test_wire(
    insts: &[WireInst],
    imms: &[u64],
    pc_base: u64,
    end_pc_offset: u16,
    n_insn: u16,
    flags: u16,
) -> Vec<u8> {
    encode_test_wire_full(insts, imms, pc_base, 0, end_pc_offset, 0, n_insn, flags)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_test_wire_full(
    insts: &[WireInst],
    imms: &[u64],
    pc_base: u64,
    start_pc_offset: u16,
    end_pc_offset: u16,
    handback_op: u16,
    n_insn: u16,
    flags: u16,
) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(KWIR_HEADER_SIZE + imms.len() * 8 + insts.len() * KWIR_INST_SIZE);
    out.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
    out.extend_from_slice(&KWIR_VERSION.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&(insts.len() as u16).to_le_bytes());
    out.extend_from_slice(&(imms.len() as u16).to_le_bytes());
    out.extend_from_slice(&n_insn.to_le_bytes());
    out.extend_from_slice(&end_pc_offset.to_le_bytes());
    out.extend_from_slice(&pc_base.to_le_bytes());
    out.extend_from_slice(&start_pc_offset.to_le_bytes());
    out.extend_from_slice(&handback_op.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // hw_perm_off
    out.extend_from_slice(&1u32.to_le_bytes()); // read_mask
    out.extend_from_slice(&1u32.to_le_bytes()); // write_mask
    for &imm in imms {
        out.extend_from_slice(&imm.to_le_bytes());
    }
    for wi in insts {
        out.push(wi.op as u8);
        out.push(wi.ty as u8);
        out.push(wi.fl);
        out.push(wi.aux);
        out.extend_from_slice(&wi.a.to_le_bytes());
        out.extend_from_slice(&wi.b.to_le_bytes());
        out.extend_from_slice(&wi.c.to_le_bytes());
        out.extend_from_slice(&wi.aux16.to_le_bytes());
    }
    out
}

pub(super) fn make_ctx(regs: &mut [u64; 40]) -> NativeCtx {
    NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        ..Default::default()
    }
}

pub(super) fn wi(op: IrOp, ty: IrTy, aux: u8, a: u16, b: u16, c: u16, aux16: u16) -> WireInst {
    WireInst {
        op,
        ty,
        fl: 0,
        aux,
        a,
        b,
        c,
        aux16,
    }
}


pub(super) fn encode_test_region_v2(
    flags: u16,
    members_data: &[(&[u64], &[WireInst], u64, u16, u16)],
) -> Vec<u8> {
    let n_members = members_data.len();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
    bytes.extend_from_slice(&flags.to_le_bytes());
    bytes.extend_from_slice(&(n_members as u16).to_le_bytes());
    bytes.extend_from_slice(&0u16.to_le_bytes()); // reserved
    bytes.extend_from_slice(&0u32.to_le_bytes()); // hw_perm_off
    bytes.extend_from_slice(&0x4000_0000u64.to_le_bytes()); // pc_base
    bytes.extend_from_slice(&64u32.to_le_bytes()); // cur_entry_off
    bytes.extend_from_slice(&72u32.to_le_bytes()); // cur_off

    let mut cur_off = KWIR_V2_HEADER_SIZE + n_members * KWIR_V2_MEMBER_SIZE;
    for &(imms, insts, spc, end_off, n_insn) in members_data {
        bytes.extend_from_slice(&0u16.to_le_bytes()); // flags
        bytes.extend_from_slice(&(insts.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&(imms.len() as u16).to_le_bytes());
        bytes.extend_from_slice(&n_insn.to_le_bytes());
        bytes.extend_from_slice(&end_off.to_le_bytes());
        bytes.extend_from_slice(&0u16.to_le_bytes()); // handback_op
        bytes.extend_from_slice(&0u32.to_le_bytes()); // expected_op
        bytes.extend_from_slice(&spc.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes()); // block_off
        bytes.extend_from_slice(&(cur_off as u32).to_le_bytes());
        cur_off += imms.len() * 8 + insts.len() * KWIR_INST_SIZE;
    }
    for &(imms, insts, _, _, _) in members_data {
        for &imm in imms {
            bytes.extend_from_slice(&imm.to_le_bytes());
        }
        for wi in insts {
            bytes.push(wi.op as u8);
            bytes.push(wi.ty as u8);
            bytes.push(wi.fl);
            bytes.push(wi.aux);
            bytes.extend_from_slice(&wi.a.to_le_bytes());
            bytes.extend_from_slice(&wi.b.to_le_bytes());
            bytes.extend_from_slice(&wi.c.to_le_bytes());
            bytes.extend_from_slice(&wi.aux16.to_le_bytes());
        }
    }
    bytes
}



#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TestTlbEntry {
    pub(super) tag: u64,
    pub(super) add: u64,
}

pub(super) fn test_dtlb_idx(vpn: u64) -> usize {
    ((vpn ^ ((vpn >> 15) << 8)) & 0x3fff) as usize
}

pub(super) fn make_empty_tlb() -> Vec<TestTlbEntry> {
    vec![
        TestTlbEntry {
            tag: u64::MAX,
            add: 0,
        };
        16384
    ]
}

pub(super) fn map_tlb_page(tlb: &mut [TestTlbEntry], guest_va_page: u64, host_off: u64, code_flag: bool) {
    let vpn = guest_va_page >> 12;
    let idx = test_dtlb_idx(vpn);
    tlb[idx] = TestTlbEntry {
        tag: vpn | if code_flag { 1u64 << 63 } else { 0 },
        add: host_off.wrapping_sub(guest_va_page),
    };
}

