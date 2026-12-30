// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs

use super::*;
use crate::abi::*;
use crate::arena::*;
use crate::builder::*;
use crate::wire::*;
use cranelift_codegen::isa::CallConv;

#[test]
fn executes_kwir_v2_multi_block_region_cfg_and_indirect_dispatch() {
    // 3-member ping-pong + indirect return region:
    //   M0 (0x4000_0000, n_insn=2): X1 += X0; goto M1 (0x4000_0010)
    //   M1 (0x4000_0010, n_insn=3): X0 -= 1; if X0 != 0 goto M0 else goto M2 (0x4000_0020)
    //   M2 (0x4000_0020, n_insn=1): TermIndirect(X30) -> dispatches to M0 if X30==M0 else exits
    let m0_imms = [0x4000_0010u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 1, 0, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
    ];

    let m1_imms = [1u64, 0u64, 0x4000_0000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),
        wi(IrOp::TermCond, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 2),
    ];

    let m2_imms: [u64; 0] = [];
    let m2_insts = [
        wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
    ];

    let members_data: [(&[u64], &[WireInst], u64, u16, u16); 3] = [
        (&m0_imms, &m0_insts, 0x4000_0000, 0x10, 2),
        (&m1_imms, &m1_insts, 0x4000_0010, 0x10, 3),
        (&m2_imms, &m2_insts, 0x4000_0020, 0x04, 1),
    ];

    let mut bytes = Vec::new();
    // 32-byte region header
    bytes.extend_from_slice(&KWIR_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&KWIR_VERSION_V2.to_le_bytes());
    bytes.extend_from_slice(&FLAG_RO_SEALED.to_le_bytes());
    bytes.extend_from_slice(&3u16.to_le_bytes()); // n_members
    bytes.extend_from_slice(&0u16.to_le_bytes()); // reserved
    bytes.extend_from_slice(&0u32.to_le_bytes()); // hw_perm_off
    bytes.extend_from_slice(&0x4000_0000u64.to_le_bytes()); // pc_base
    bytes.extend_from_slice(&64u32.to_le_bytes()); // cur_entry_off
    bytes.extend_from_slice(&72u32.to_le_bytes()); // cur_off

    let mut cur_off = KWIR_V2_HEADER_SIZE + 3 * KWIR_V2_MEMBER_SIZE;
    for &(imms, insts, spc, end_off, n_insn) in &members_data {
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
    for &(imms, insts, _, _, _) in &members_data {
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

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile kwir v2");
    assert!(blk.is_region);
    assert_eq!(blk.n_members, 3);

    // Enter M0 with X0 = 5, X1 = 0, X30 = 0x5000_0000 (external exit).
    // M0(entry) -> M1(-3) -> M0(-2) -> M1(-3) -> ... (5 iterations of M0+M1, then M2(-1) -> exit)
    // Budget consumed: 4*2 (M0) + 5*3 (M1) + 1 (M2) = 24 -> jl_left = 100 - 24 = 76.
    let mut regs = [0u64; 100];
    regs[0] = 5;
    regs[1] = 0;
    regs[30] = 0x5000_0000;
    let mut cur_val: i64 = 0;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_entry: 0,
        cur_ptr: &mut cur_val as *mut i64,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(ret, (76 << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[1], 15); // 5+4+3+2+1
    assert_eq!(regs[32], 0x5000_0000);
    assert_eq!(cur_val, -3); // exited from M2 -> -(2 + 1)

    // Test entry via cur_entry = 2 with X30 pointing IN-REGION to M0 (0x4000_0000),
    // with budget = 4 so M2 -> M0(-2) -> M1(budget 2 < 3 -> CODE_DONE_STOP with cur = -1)!
    regs[0] = 3;
    regs[1] = 10;
    regs[30] = 0x4000_0000;
    cur_val = 0;
    let mut ctx2 = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_entry: 2,
        cur_ptr: &mut cur_val as *mut i64,
        ..Default::default()
    };
    let ret2 = unsafe { compiler.call_block(blk.func, &mut ctx2, 4) };
    assert_eq!(ret2, (2 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[1], 13); // M0 ran once!
    assert_eq!(regs[32], 0x4000_0010); // stopped before M1
    assert_eq!(cur_val, -1); // prev_cur = M0 -> -(0 + 1)
}


#[test]
fn v2_region_elides_irq_poll_on_forward_edges_and_preserves_back_edge_irq_and_budget() {
    // 3-member region (NO TermIndirect):
    //   M0 (0x4000_0000, n_insn=2): X1 += X0; goto M1 (forward edge 0 -> 1)
    //   M1 (0x4000_0010, n_insn=3): X0 -= 1; if X0 != 0 goto M0 (back-edge 1 -> 0) else fallthrough M2 (forward 1 -> 2)
    //   M2 (0x4000_0020, n_insn=4): X1 += 100; goto external 0x5000_0000
    let m0_imms = [0x4000_0010u64];
    let m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 1, 0, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
    ];

    let m1_imms = [1u64, 0u64, 0x4000_0000u64];
    let m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 2, 4, NO_VAL, 0),
        wi(IrOp::TermCond, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 2),
    ];

    let m2_imms = [100u64, 0x5000_0000u64];
    let m2_insts = [
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];

    let members_data: [(&[u64], &[WireInst], u64, u16, u16); 3] = [
        (&m0_imms, &m0_insts, 0x4000_0000, 0x10, 2),
        (&m1_imms, &m1_insts, 0x4000_0010, 0x10, 3),
        (&m2_imms, &m2_insts, 0x4000_0020, 0x08, 4),
    ];

    let bytes = encode_test_region_v2(FLAG_RO_SEALED, &members_data);

    // Verify CLIF: in budgeted mode (`!FLAG_NO_BUDGET`), `*irqp` polling is
    // folded out completely (0 `irqp_ptr` selects/loads; budget underflow
    // returns to host/Wasm which immediately checks `*irqp`).
    let (func, _hdr) =
        build_clif_region_v2(&bytes, 0, CallConv::SystemV).expect("build v2 clif");
    let entry_blk = func.layout.entry_block().expect("entry");
    let has_irqp_select = func.layout.block_insts(entry_blk).any(|inst| {
        func.dfg.insts[inst].opcode() == cranelift_codegen::ir::Opcode::Select
    });
    assert!(
        !has_irqp_select,
        "budgeted v2 region must elide irqp_ptr prologue & back-edge polling"
    );

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk = compiler.compile_kwir(&bytes).expect("compile v2");

    // Case 1: Normal completion (X0=4, X1=0, jl=100, irq=0)
    // Budget used: 4*3 (M1) + 3*2 (M0) + 1*4 (M2) = 22 -> jl_left = 78.
    let mut regs = [0u64; 100];
    regs[0] = 4;
    regs[1] = 0;
    let mut cur_val: i64 = 0;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_entry: 0,
        cur_ptr: &mut cur_val as *mut i64,
        ..Default::default()
    };
    let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 100) };
    assert_eq!(ret, (78 << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[1], 110); // (4+3+2+1) + 100
    assert_eq!(regs[32], 0x5000_0000);
    assert_eq!(cur_val, -3);

    // Case 2: Budget exhaustion on forward edge M1 -> M2 (`fwd_entry[2]` checks `2 < 4`).
    regs[0] = 1;
    regs[1] = 0;
    cur_val = 0;
    let ret_budget = unsafe { compiler.call_block(blk.func, &mut ctx, 5) };
    assert_eq!(ret_budget, (2 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[1], 1);
    assert_eq!(regs[32], 0x4000_0020);
    assert_eq!(cur_val, -2); // prev_cur = M1

    // Case 3: Budget exhaustion on back-edge M1 -> M0 (`checked_entry[0]` checks `1 < 2`).
    regs[0] = 5;
    regs[1] = 0;
    cur_val = 0;
    let ret_back_budget = unsafe { compiler.call_block(blk.func, &mut ctx, 4) };
    assert_eq!(ret_back_budget, (1 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 4);
    assert_eq!(regs[1], 5);
    assert_eq!(regs[32], 0x4000_0000);
    assert_eq!(cur_val, -2); // prev_cur = M1

    // Case 4: `FLAG_NO_BUDGET` region -> forward edges jump directly to `member_bodies[t]`
    // (fewer CLIF blocks than budgeted version) while ONLY back-edge target M0 polls `*irqp`!
    let bytes_nb = encode_test_region_v2(FLAG_RO_SEALED | FLAG_NO_BUDGET, &members_data);
    let (func_nb, _) =
        build_clif_region_v2(&bytes_nb, 1, CallConv::SystemV).expect("build v2 no_budget");
    assert!(
        func_nb.layout.blocks().count() < func.layout.blocks().count(),
        "no_budget forward edges must jump directly to member_bodies without fwd_entries"
    );
    let nb_entry = func_nb.layout.entry_block().expect("nb entry");
    let nb_irqp_val = func_nb
        .layout
        .block_insts(nb_entry)
        .find_map(|inst| {
            if func_nb.dfg.insts[inst].opcode() == cranelift_codegen::ir::Opcode::Select {
                Some(func_nb.dfg.first_result(inst))
            } else {
                None
            }
        })
        .expect("irqp_ptr select in no_budget entry");
    let mut nb_irqp_loads = 0usize;
    for blk_id in func_nb.layout.blocks() {
        for inst in func_nb.layout.block_insts(blk_id) {
            let op = func_nb.dfg.insts[inst].opcode();
            if op.can_load() && func_nb.dfg.inst_args(inst).contains(&nb_irqp_val) {
                nb_irqp_loads += 1;
            }
        }
    }
    assert_eq!(
        nb_irqp_loads, 1,
        "no_budget region must poll irqp_ptr ONLY on back-edge target M0"
    );
    let blk_nb = compiler.compile_kwir(&bytes_nb).expect("compile v2 no_budget");

    regs[0] = 4;
    regs[1] = 0;
    cur_val = 0;
    irq.store(0, std::sync::atomic::Ordering::Relaxed);
    let ret_nb = unsafe { compiler.call_block(blk_nb.func, &mut ctx, 100) };
    assert_eq!(ret_nb, (100 << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[1], 110);
    assert_eq!(cur_val, -3);

    regs[0] = 5;
    regs[1] = 0;
    cur_val = 0;
    irq.store(1, std::sync::atomic::Ordering::Relaxed);
    let ret_nb_irq = unsafe { compiler.call_block(blk_nb.func, &mut ctx, 100) };
    assert_eq!(ret_nb_irq, (100 << 8) | CODE_DONE_STOP);
    assert_eq!(regs[0], 4);
    assert_eq!(regs[1], 5);
    assert_eq!(regs[32], 0x4000_0000);
    assert_eq!(cur_val, -2);
}


#[test]
fn direct_native_tail_call_chains_across_regions_and_unlinks_on_eviction() {
    // Region A (0x4000_0000, 1 member): X1 += X0; X0 -= 1; if X0 != 0 goto Region B (0x4000_1000) else exit 0x5000_0000
    // Region B (0x4000_1000, 2 members, indirect RET via X30 -> 0x4000_0000):
    //   M0 (0x4000_1000): X1 += 10; goto M1 (0x4000_1010)
    //   M1 (0x4000_1010): TermIndirect(X30)
    let ra_imms = [1u64, 0u64, 0x4000_1000u64];
    let ra_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 1, 0, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 0, 4, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 5, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Cmp64, IrTy::I32, IrCmp::Ne as u8, 5, 7, NO_VAL, 0),
        wi(IrOp::TermCond, IrTy::Void, 0, 8, NO_VAL, NO_VAL, 2),
    ];
    let ra_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&ra_imms, &ra_insts, 0x4000_0000, 0x0020, 3)],
    );

    let rb_m0_imms = [10u64, 0x4000_1010u64];
    let rb_m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let rb_m1_imms: [u64; 0] = [];
    let rb_m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
    ];
    let rb_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[
            (&rb_m0_imms, &rb_m0_insts, 0x4000_1000, 0x10, 2),
            (&rb_m1_imms, &rb_m1_insts, 0x4000_1010, 0x04, 1),
        ],
    );

    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk_a = compiler.compile_kwir(&ra_bytes).expect("compile region A");
    let blk_b = compiler.compile_kwir(&rb_bytes).expect("compile region B");

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0;
    let mut cur_entry_val: u32 = 0;
    let mut cur_slot_val: u32 = 0x8001;
    let mut slot_ref = [0u8; 16];
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_entry: 0,
        npool_max: 16,
        cur_ptr: &mut cur_val as *mut i64,
        cur_entry_ptr: &mut cur_entry_val as *mut u32,
        cur_slot_ptr: &mut cur_slot_val as *mut u32,
        slot_ref_ptr: slot_ref.as_mut_ptr(),
        cpu_guest_addr: 0x10_0000,
        pending_link: std::ptr::null_mut(),
        ..Default::default()
    };

    // Step 1: Unlinked run of A (X0=5) -> returns CODE_DONE with pending_link -> patch A->B!
    regs[0] = 5;
    regs[1] = 0;
    regs[30] = 0x4000_0000;
    let r1 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100_000) };
    assert_eq!(r1, (100_000 << 8) | CODE_DONE);
    assert_eq!(regs[32], 0x4000_1000);
    let link_a_to_b = ctx.pending_link;
    assert!(!link_a_to_b.is_null());
    unsafe {
        (*link_a_to_b).target_pc = 0x4000_1000;
        (*link_a_to_b).entry_and_ninsn = 0u64 | (2u64 << 32); // entry 0, n_insn = 2
        (*link_a_to_b).slot_word = 0x8002u64;
        (*link_a_to_b).target_fn = blk_b.func as usize;
    }

    // Step 2: Run A again -> tail-calls directly into B -> B exits unlinked on RET -> patch B->A!
    ctx.pending_link = std::ptr::null_mut();
    let r2 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100_000) };
    assert_eq!(r2, ((100_000 - 2 - 1) << 8) | CODE_DONE);
    assert_eq!(regs[32], 0x4000_0000);
    assert_eq!(cur_slot_val, 0x8002);
    let link_b_to_a = ctx.pending_link;
    assert!(!link_b_to_a.is_null());
    unsafe {
        (*link_b_to_a).target_pc = 0x4000_0000;
        (*link_b_to_a).entry_and_ninsn = 0u64 | (3u64 << 32); // entry 0, n_insn = 3
        (*link_b_to_a).slot_word = 0x8001u64;
        (*link_b_to_a).target_fn = blk_a.func as usize;
    }

    // Step 3: Run 10,000 ping-pong A <-> B hops PURELY in native tail calls (0 stack growth)!
    regs[0] = 5_000;
    regs[1] = 0;
    regs[30] = 0x4000_0000;
    ctx.pending_link = std::ptr::null_mut();
    ctx.cur_entry = 0;
    let r3 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 1_000_000) };
    // 4999 trips A->B (2+1=3 jl) + 4999 trips B->A (3 jl) = 4999 * 6 = 29,994 jl consumed!
    assert_eq!(r3, ((1_000_000 - 4999 * 6) << 8) | CODE_DONE);
    assert_eq!(regs[0], 0);
    assert_eq!(regs[1], 5_000 * 5_001 / 2 + 4_999 * 10);
    assert_eq!(regs[32], 0x4000_0020);
    assert_eq!(cur_slot_val, 0x8001);

    // Step 4: Simulate SMC / eviction unlink (`clear_link_range`) -> A immediately returns cleanly!
    compiler.clear_link_range(blk_a.link_start, blk_a.link_end);
    regs[0] = 5;
    regs[1] = 0;
    ctx.pending_link = std::ptr::null_mut();
    let r4 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100_000) };
    assert_eq!(r4, (100_000 << 8) | CODE_DONE);
    assert_eq!(regs[0], 4);
    assert_eq!(regs[32], 0x4000_1000);
}


#[test]
fn ras_push_and_pop_direct_tail_return() {
    // v2 Region A:
    //   M0 (0x4000_0000, end_pc = 0x4000_0010, n_insn = 2):
    //     X30 = 0x4000_0010; BL 0x4000_1000 (TermGoto with FL_W32) -> pushes M1 onto RAS!
    //   M1 (0x4000_0010, end_pc = 0x4000_0020, n_insn = 3):
    //     X0 = X0 + 100; goto 0x4000_9999 (unlinked external exit -> stops cleanly)
    // v2 Region B (1-member leaf function):
    //   M0 (0x4000_1000, end_pc = 0x4000_1008, n_insn = 2):
    //     X0 = X0 + 7; RET X30 (TermIndirect with FL_SIGNED) -> pops RAS back to A.M1!
    let mut bl_goto = wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1);
    bl_goto.fl = FL_W32;
    let ra_m0_imms = [0x4000_0010u64, 0x4000_1000u64];
    let ra_m0_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 30, 0, NO_VAL, NO_VAL, 0),
        bl_goto,
    ];
    let ra_m1_imms = [100u64, 0x4000_9999u64];
    let ra_m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let ra_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[
            (&ra_m0_imms, &ra_m0_insts, 0x4000_0000, 0x10, 2),
            (&ra_m1_imms, &ra_m1_insts, 0x4000_0010, 0x10, 3),
        ],
    );

    let mut ret_ind = wi(IrOp::TermIndirect, IrTy::Void, 0, 4, NO_VAL, NO_VAL, 0);
    ret_ind.fl = FL_SIGNED;
    let rb_m0_imms = [7u64];
    let rb_m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
        ret_ind,
    ];
    let rb_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&rb_m0_imms, &rb_m0_insts, 0x4000_1000, 0x08, 2)],
    );

    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk_b = compiler.compile_kwir(&rb_bytes).expect("compile region B");
    let blk_a = compiler.compile_kwir(&ra_bytes).expect("compile region A");

    // Pre-link A's `BL 0x4000_1000` -> B (leave B's RET PIC completely unlinked!).
    let patched = compiler.prelink_range(blk_a.link_start, blk_a.link_end, |pc| {
        if pc == 0x4000_1000 {
            Some((2, blk_b.func as usize, 0, 2, 0x8002))
        } else {
            None
        }
    });
    assert_eq!(patched.len(), 1);

    let mut regs = [0u64; 40];
    regs[0] = 5;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0;
    let mut cur_slot_val: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_entry: 0,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot_val as *mut u32,
        ..Default::default()
    };

    // Execute A.M0 -> BL (pushes A.M1 to RAS, tail-calls B.M0) -> B.M0 (+7, RET pops RAS,
    // tail-calls A.M1 with 0 host round-trips!) -> A.M1 (+100, exits unlinked at 0x4000_9999).
    let ret = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    // Budget consumed: 2 (entering B.M0) + 3 (returning to A.M1) = 5 -> 95 remaining.
    assert_eq!(ret, (95 << 8) | CODE_DONE);
    assert_eq!(regs[0], 112); // 5 + 7 + 100
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot_val, 0x8001); // restored to A's slot_word by RAS pop!
    assert_eq!(ctx.cur_fn, blk_a.func as usize);
    assert_eq!(ctx.ras_top, 0); // pushed 1, popped 1 -> back to 0!
    // Also verify B's RET PIC slots are STILL completely unlinked (0 host round-trips for RET)!
    assert_ne!(ctx.pending_link, std::ptr::null_mut());
    unsafe {
        assert_eq!((*ctx.pending_link).target_pc, 0x4000_9999);
    }
    // Check B's link slots were never touched:
    for idx in blk_b.link_start..blk_b.link_end {
        let p = compiler.tail_links.ptr_at_mut(idx as usize);
        unsafe {
            assert_eq!((*p).target_fn, 0, "B's RET PIC must stay unused on RAS hit");
        }
    }
}

#[test]
fn two_way_pic_hits_two_targets_without_thrashing() {
    // v2 Region D (dispatcher with TermIndirect BR X2):
    //   M0 (0x4000_0000): BR X2 (unlinked 2-way PIC)
    // v2 Region B (target 1 at 0x4000_1000):
    //   M0: X0 += 10; goto 0x4000_9001 (unlinked stop)
    // v2 Region C (target 2 at 0x4000_2000):
    //   M0: X0 += 20; goto 0x4000_9002 (unlinked stop)
    let rd_imms: [u64; 0] = [];
    let rd_insts = [
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermIndirect, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
    ];
    let rd_bytes =
        encode_test_region_v2(FLAG_RO_SEALED, &[(&rd_imms, &rd_insts, 0x4000_0000, 0x04, 1)]);

    let make_target = |start_pc: u64, delta: u64, stop_pc: u64| {
        let imms = [delta, stop_pc];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        ];
        encode_test_region_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x10, 2)])
    };
    let rb_bytes = make_target(0x4000_1000, 10, 0x4000_9001);
    let rc_bytes = make_target(0x4000_2000, 20, 0x4000_9002);

    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk_d = compiler.compile_kwir(&rd_bytes).expect("compile D");
    let blk_b = compiler.compile_kwir(&rb_bytes).expect("compile B");
    let blk_c = compiler.compile_kwir(&rc_bytes).expect("compile C");
    assert_eq!(blk_d.link_end - blk_d.link_start, 2, "2-way PIC pair");

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0;
    let mut cur_slot_val: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_entry: 0,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot_val as *mut u32,
        ..Default::default()
    };

    // 1. First miss to B -> populates slot 0.
    regs[2] = 0x4000_1000;
    ctx.pending_link = std::ptr::null_mut();
    let r1 = unsafe { compiler.call_block(blk_d.func, &mut ctx, 100) };
    assert_eq!(r1, (100 << 8) | CODE_DONE);
    let slot0 = ctx.pending_link;
    assert!(!slot0.is_null());
    unsafe {
        (*slot0).target_pc = 0x4000_1000;
        (*slot0).entry_and_ninsn = 0u64 | (2u64 << 32);
        (*slot0).slot_word = 0x8002;
        (*slot0).target_fn = blk_b.func as usize;
    }

    // 2. First miss to C -> populates slot 1 (slot0 + 1) WITHOUT overwriting slot 0!
    regs[2] = 0x4000_2000;
    ctx.pending_link = std::ptr::null_mut();
    let r2 = unsafe { compiler.call_block(blk_d.func, &mut ctx, 100) };
    assert_eq!(r2, (100 << 8) | CODE_DONE);
    let slot1 = ctx.pending_link;
    assert_eq!(slot1, unsafe { slot0.add(1) });
    unsafe {
        (*slot1).target_pc = 0x4000_2000;
        (*slot1).entry_and_ninsn = 0u64 | (2u64 << 32);
        (*slot1).slot_word = 0x8003;
        (*slot1).target_fn = blk_c.func as usize;
    }

    // 3. Alternate B and C 20 times: EVERY dispatch hits 2-way inline PIC directly
    //    (lands inside B or C with jl decremented by 2, never returning from D!).
    regs[0] = 0;
    for iter in 0..20 {
        let to_b = iter % 2 == 0;
        regs[2] = if to_b { 0x4000_1000 } else { 0x4000_2000 };
        ctx.pending_link = std::ptr::null_mut();
        let r = unsafe { compiler.call_block(blk_d.func, &mut ctx, 100) };
        assert_eq!(r, (98 << 8) | CODE_DONE);
        assert_eq!(regs[32], if to_b { 0x4000_9001 } else { 0x4000_9002 });
        assert_eq!(cur_slot_val, if to_b { 0x8002 } else { 0x8003 });
        unsafe {
            assert_eq!(
                (*ctx.pending_link).target_pc,
                if to_b { 0x4000_9001 } else { 0x4000_9002 }
            );
        }
    }
    assert_eq!(regs[0], 10 * 10 + 10 * 20);
}

#[test]
fn tail_link_pool_recycles_ranges_and_prelinks() {
    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");

    // Target region T at 0x4000_5000.
    let rt_imms = [42u64, 0x4000_9999u64];
    let rt_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let rt_bytes =
        encode_test_region_v2(FLAG_RO_SEALED, &[(&rt_imms, &rt_insts, 0x4000_5000, 0x08, 2)]);
    let blk_t = compiler.compile_kwir(&rt_bytes).expect("compile T");

    // Compile + free 6,000 regions (each allocating 2 TailLinks = 12,000 total > 4,096 chunk size):
    // With recycling via `free_block`, chunk_count MUST stay bounded at 1!
    for i in 0..6_000u64 {
        let imms = [0x4000_5000u64, 0x4000_6000u64];
        let insts = [
            wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::TermCond, IrTy::Void, 0, 0, NO_VAL, NO_VAL, 0),
        ];
        let bytes = encode_test_region_v2(
            FLAG_RO_SEALED,
            &[(&imms, &insts, 0x5000_0000 + i * 16, 0x08, 2)],
        );
        let blk = compiler.compile_kwir(&bytes).expect("compile loop region");
        assert_eq!(blk.link_end - blk.link_start, 2);

        // Verify `prelink_range` patches the static `0x4000_5000` edge immediately!
        if i == 0 || i == 5_999 {
            let patched = compiler.prelink_range(blk.link_start, blk.link_end, |pc| {
                if pc == 0x4000_5000 {
                    Some((1, blk_t.func as usize, 0, 2, 0x8001))
                } else {
                    None
                }
            });
            assert_eq!(patched.len(), 1);
            assert_eq!(patched[0].0, 1);

            let mut regs = [0u64; 40];
            regs[1] = 1; // take branch to 0x4000_5000
            let irq = std::sync::atomic::AtomicU32::new(0);
            let mut cur_val: i64 = 0;
            let mut cur_slot_val: u32 = 0x8002;
            let mut ctx = NativeCtx {
                x_ptr: regs.as_mut_ptr() as *mut u8,
                irqp_ptr: irq.as_ptr() as *const u8,
                cur_entry: 0,
                cur_ptr: &mut cur_val as *mut i64,
                cur_slot_ptr: &mut cur_slot_val as *mut u32,
                ..Default::default()
            };
            let ret = unsafe { compiler.call_block(blk.func, &mut ctx, 50) };
            assert_eq!(ret, (48 << 8) | CODE_DONE);
            assert_eq!(regs[0], 42);
            assert_eq!(regs[32], 0x4000_9999);
            assert_eq!(cur_slot_val, 0x8001);
        }

        assert!(compiler.free_block(blk.func, blk.code_len));
    }

    assert_eq!(
        compiler.tail_links().chunk_count(),
        1,
        "TailLinkPool must recycle freed ranges without growing chunks"
    );
}

#[test]
fn speed_recompiler_hot_swap_and_refcounted_link_ranges() {
    let tuning = NativeJitTuning {
        opt_level: "none",
        full_hw_perm: true,
        ..NativeJitTuning::default()
    };
    let mut compiler = NativeJitCompiler::with_tuning(tuning).expect("init Tier-0 compiler");
    let speed_isa =
        NativeJitCompiler::build_speed_isa(tuning).expect("build speed TargetIsa");
    let mut recompiler = SpeedRecompiler::new(tuning).expect("init SpeedRecompiler");

    // Target region T at 0x4000_5000: X0 += 7; goto 0x4000_9999.
    let rt_imms = [7u64, 0x4000_9999u64];
    let rt_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let rt_bytes =
        encode_test_region_v2(FLAG_RO_SEALED, &[(&rt_imms, &rt_insts, 0x4000_5000, 0x08, 2)]);
    let blk_t = compiler.compile_kwir(&rt_bytes).expect("compile T");

    // Caller region A: M0 adds 10 to X0 and branches to 0x4000_5000 if X1 != 0 else 0x4000_6000.
    let ra_imms = [10u64, 0x4000_5000u64];
    let ra_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermCond, IrTy::Void, 0, 4, NO_VAL, NO_VAL, 1),
    ];
    let ra_bytes =
        encode_test_region_v2(FLAG_RO_SEALED, &[(&ra_imms, &ra_insts, 0x4000_1000, 0x10, 3)]);
    let blk_a0 = compiler.compile_kwir(&ra_bytes).expect("compile Tier-0 A");
    assert_eq!(blk_a0.link_end - blk_a0.link_start, 2);

    // Pre-link A's 0x4000_5000 edge -> T BEFORE recompiling at speed.
    let patched = compiler.prelink_range(blk_a0.link_start, blk_a0.link_end, |pc| {
        if pc == 0x4000_5000 {
            Some((1, blk_t.func as usize, 0, 2, 0x8001))
        } else {
            None
        }
    });
    assert_eq!(patched.len(), 1);

    let (link_base, link_len) = compiler
        .link_range_base_ptr(blk_a0.link_start, blk_a0.link_end)
        .expect("live link range");
    assert_eq!(link_len, 2);

    // Mismatched link count must cleanly return Err (never panic).
    assert!(
        compile_kwir_to_bytes_with_existing_links(&*speed_isa, tuning, &ra_bytes, link_base, 1)
            .is_err()
    );

    // Recompile via both standalone function and SpeedRecompiler on a background thread!
    let ra_bytes_bg = ra_bytes.clone();
    let link_base_addr = link_base as usize;
    let code_from_fn = std::thread::spawn(move || {
        compile_kwir_to_bytes_with_existing_links(
            &*speed_isa,
            tuning,
            &ra_bytes_bg,
            link_base_addr as *mut TailLink,
            link_len,
        )
        .expect("bg compile_kwir_to_bytes_with_existing_links")
    })
    .join()
    .unwrap();
    let code_from_recomp = recompiler
        .recompile_with_existing_links(&ra_bytes, link_base, link_len)
        .expect("SpeedRecompiler::recompile_with_existing_links");
    assert!(!code_from_fn.is_empty());
    assert_eq!(code_from_fn.len(), code_from_recomp.len());

    // Install Tier-1 code sharing [link_start, link_end).
    let blk_a1 = compiler
        .install_precompiled_code(&code_from_recomp, blk_a0)
        .expect("install Tier-1 A");
    assert_ne!(blk_a1.func as usize, blk_a0.func as usize);
    assert_eq!((blk_a1.link_start, blk_a1.link_end), (blk_a0.link_start, blk_a0.link_end));
    assert_eq!(
        compiler.link_range_refs.get(&(blk_a0.link_start, blk_a0.link_end)),
        Some(&2)
    );

    // Free Tier-0 FIRST: shared TailLink range MUST stay alive and pre-linked for Tier-1!
    assert!(compiler.free_block(blk_a0.func, blk_a0.code_len));
    assert_eq!(
        compiler.link_range_refs.get(&(blk_a1.link_start, blk_a1.link_end)),
        Some(&1)
    );

    // Execute Tier-1 A: must immediately tail-call T via the existing pre-linked TailLink!
    let mut regs = [0u64; 40];
    regs[0] = 5;
    regs[1] = 1;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0;
    let mut cur_slot_val: u32 = 0x8002;
    let mut ctx = NativeCtx::new_fast(
        regs.as_mut_ptr() as *mut u8,
        std::ptr::null_mut(),
        std::ptr::null(),
        0,
        irq.as_ptr() as *const u8,
        0,
        0,
        &mut cur_val as *mut i64,
        std::ptr::null_mut(),
        &mut cur_slot_val as *mut u32,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
        0,
        std::ptr::null(),
        std::ptr::null(),
        blk_a1.func as usize,
    );
    let ret = unsafe { compiler.call_block(blk_a1.func, &mut ctx, 50) };
    assert_eq!(ret, (48 << 8) | CODE_DONE);
    assert_eq!(regs[0], 22); // 5 + 10 + 7
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot_val, 0x8001);

    // Free Tier-1: now link_range_refs drops to 0 and range is recycled!
    assert!(compiler.free_block(blk_a1.func, blk_a1.code_len));
    assert!(!compiler.link_range_refs.contains_key(&(blk_a1.link_start, blk_a1.link_end)));
    assert!(
        compiler.install_precompiled_code(&code_from_recomp, blk_a0).is_err(),
        "stale freed link range must be rejected"
    );

    // Also verify reverse free order (Tier-1 freed BEFORE Tier-0):
    let blk_b0 = compiler.compile_kwir(&ra_bytes).expect("compile Tier-0 B");
    let (lb_b, ll_b) = compiler
        .link_range_base_ptr(blk_b0.link_start, blk_b0.link_end)
        .expect("live B range");
    let code_b1 = recompiler
        .recompile_with_existing_links(&ra_bytes, lb_b, ll_b)
        .expect("recompile B");
    let blk_b1 = compiler
        .install_precompiled_code(&code_b1, blk_b0)
        .expect("install Tier-1 B");
    assert!(compiler.free_block(blk_b1.func, blk_b1.code_len));
    assert_eq!(
        compiler.link_range_refs.get(&(blk_b0.link_start, blk_b0.link_end)),
        Some(&1)
    );
    assert!(compiler.free_block(blk_b0.func, blk_b0.code_len));
    assert!(!compiler.link_range_refs.contains_key(&(blk_b0.link_start, blk_b0.link_end)));
}

#[test]
fn ras_depth_zero_never_reads_uninitialized_ras_slots() {
    // Region A (caller):
    //   M0 (0x4000_0000): X30 = 0x4000_0010; BL 0x4000_1000
    //   M1 (0x4000_0010): X0 += 100; goto 0x4000_9999
    let mut bl_goto = wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1);
    bl_goto.fl = FL_W32;
    let ra_m0_imms = [0x4000_0010u64, 0x4000_1000u64];
    let ra_m0_insts = [
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 30, 0, NO_VAL, NO_VAL, 0),
        bl_goto,
    ];
    let ra_m1_imms = [100u64, 0x4000_9999u64];
    let ra_m1_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 1),
    ];
    let ra_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[
            (&ra_m0_imms, &ra_m0_insts, 0x4000_0000, 0x10, 2),
            (&ra_m1_imms, &ra_m1_insts, 0x4000_0010, 0x10, 3),
        ],
    );

    // Region B (callee with RET X30): X0 += 7; RET X30
    let mut ret_ind = wi(IrOp::TermIndirect, IrTy::Void, 0, 4, NO_VAL, NO_VAL, 0);
    ret_ind.fl = FL_SIGNED;
    let rb_m0_imms = [7u64];
    let rb_m0_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 30, NO_VAL, NO_VAL, NO_VAL, 0),
        ret_ind,
    ];
    let rb_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&rb_m0_imms, &rb_m0_insts, 0x4000_1000, 0x08, 2)],
    );

    let mut compiler = NativeJitCompiler::new("none").expect("init compiler");
    let blk_b = compiler.compile_kwir(&rb_bytes).expect("compile B");
    let blk_a = compiler.compile_kwir(&ra_bytes).expect("compile A");
    let patched = compiler.prelink_range(blk_a.link_start, blk_a.link_end, |pc| {
        if pc == 0x4000_1000 {
            Some((2, blk_b.func as usize, 0, 2, 0x8002))
        } else {
            None
        }
    });
    assert_eq!(patched.len(), 1);

    // 1. Poison ALL 4 `ctx.ras` slots with a bogus non-zero `target_fn` (0xDEAD_BEEF)
    //    and matching `target_pc = 0x4000_0010` while `ras_depth == 0`.
    //    Calling B directly MUST NOT read `ctx.ras` (would crash jumping to 0xDEAD_BEEF!)
    //    and MUST fall through cleanly to `SharedPicExit`!
    let mut regs = [0u64; 40];
    regs[0] = 1;
    regs[30] = 0x4000_0010;
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0;
    let mut cur_slot_val: u32 = 0x8002;
    let mut ctx = NativeCtx::new_fast(
        regs.as_mut_ptr() as *mut u8,
        std::ptr::null_mut(),
        std::ptr::null(),
        0,
        irq.as_ptr() as *const u8,
        0,
        0,
        &mut cur_val as *mut i64,
        std::ptr::null_mut(),
        &mut cur_slot_val as *mut u32,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
        0,
        std::ptr::null(),
        std::ptr::null(),
        blk_b.func as usize,
    );
    for slot in &mut ctx.ras {
        slot.write(TailLink {
            target_fn: 0xDEAD_BEEF_CAFE_0000usize,
            target_pc: 0x4000_0010,
            entry_and_ninsn: 1,
            slot_word: 0x8001,
        });
    }
    assert_eq!(ctx.ras_depth, 0);
    let r_miss = unsafe { compiler.call_block(blk_b.func, &mut ctx, 100) };
    assert_eq!(r_miss, (100 << 8) | CODE_DONE);
    assert_eq!(regs[0], 8); // 1 + 7 (did NOT jump to poisoned RAS entry!)
    assert_eq!(regs[32], 0x4000_0010);
    assert_eq!(ctx.ras_depth, 0);
    assert!(!ctx.pending_link.is_null());

    // 2. Now execute A -> BL B -> RET A.M1: pushes valid entry (`ras_depth` 0 -> 1),
    //    pops on RET (`ras_depth` 1 -> 0), never touches other poisoned slots!
    regs[0] = 5;
    cur_slot_val = 0x8001;
    ctx.cur_entry = 0;
    ctx.pending_link = std::ptr::null_mut();
    let r_hit = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r_hit, (95 << 8) | CODE_DONE);
    assert_eq!(regs[0], 112); // 5 + 7 + 100
    assert_eq!(cur_slot_val, 0x8001);
    assert_eq!(ctx.ras_top, 0);
    assert_eq!(ctx.ras_depth, 0);

    // 3. Subsequent direct call to B with `ras_depth == 0` must AGAIN skip poisoned RAS!
    regs[0] = 2;
    regs[30] = 0x4000_0010;
    ctx.cur_entry = 0;
    ctx.pending_link = std::ptr::null_mut();
    let r_miss2 = unsafe { compiler.call_block(blk_b.func, &mut ctx, 100) };
    assert_eq!(r_miss2, (100 << 8) | CODE_DONE);
    assert_eq!(regs[0], 9);
    assert_eq!(ctx.ras_depth, 0);
}


#[test]
fn tail_call_6param_hot_reg_passthrough_flushes_on_unmodified_callee_return_and_handback() {
    // Region A (0x4000_0000): updates ALL 4 passthrough regs (sp=X31, fp=X29, x0=X0, x1=X1)
    //   sp += 16; fp += 32; x0 += 100; x1 += 200; goto B (0x4000_1000)
    let ra_imms = [16u64, 32u64, 100u64, 200u64, 0x4000_1000u64];
    let ra_insts = [
        wi(IrOp::GetX, IrTy::I64, 31, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 31, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 29, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 29, 6, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
        wi(IrOp::Add64, IrTy::I64, 0, 8, 9, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 10, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3),
        wi(IrOp::Add64, IrTy::I64, 0, 12, 13, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 14, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 4),
    ];
    let ra_bytes =
        encode_test_region_v2(FLAG_RO_SEALED, &[(&ra_imms, &ra_insts, 0x4000_0000, 0x20, 4)]);

    // Region B (0x4000_1000): NEVER reads or writes sp/fp/x0/x1!
    //   Loads *(u64*)[X2] -> X4 (triggers SharedHandback if X2 unmapped!),
    //   then jumps to C (0x4000_2000; or returns to host via miss_blk if unlinked!).
    let rb_imms = [0x4000_2000u64];
    let rb_insts = [
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::MemLoad, IrTy::I64, 0, 0, NO_VAL, NO_VAL, 3),
        wi(IrOp::SetX, IrTy::Void, 4, 1, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
    ];
    let mut rb_bytes = encode_test_region_v2(
        FLAG_RO_SEALED | FLAG_HAS_MEM | FLAG_HW_MMU,
        &[(&rb_imms, &rb_insts, 0x4000_1000, 0x10, 2)],
    );
    rb_bytes[12..16].copy_from_slice(&128u32.to_le_bytes()); // non-zero hw_perm_off

    // Region C (0x4000_2000): reads sp, fp, x0, x1 directly from Tail args -> X3 = sp+fp+x0+x1; exit!
    let rc_imms = [0x4000_9999u64];
    let rc_insts = [
        wi(IrOp::GetX, IrTy::I64, 31, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 29, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 2, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 5, 3, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 3, 6, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 0),
    ];
    let rc_bytes =
        encode_test_region_v2(FLAG_RO_SEALED, &[(&rc_imms, &rc_insts, 0x4000_2000, 0x14, 3)]);

    // CLIF verification on Region A & C:
    // - Region C entry must have ZERO loads from x_ptr for [0, 1, 29, 31].
    // - Region A with tail links must have ZERO irqp_ptr loads and ZERO x_ptr stores on hot tail path.
    let mut pool = TailLinkPool::new();
    let (func_a, _) = build_clif_region_v2_with_opts(
        &ra_bytes,
        0,
        CallConv::Tail,
        BuildOpts::default(),
        Some(&mut pool),
    )
    .expect("build A CLIF");
    let ir_a = func_a.display().to_string();
    assert!(
        ir_a.contains("return_call_indirect"),
        "Region A must emit direct tail call:\n{ir_a}"
    );
    // Entry block of A must NOT load x_ptr+0, +8, +232, +248 (passthrough comes in args!).
    let entry_a = func_a.layout.entry_block().expect("entry A");
    let x_ptr_a = func_a
        .dfg
        .first_result(func_a.layout.first_inst(entry_a).expect("x_ptr load"));
    for inst in func_a.layout.block_insts(entry_a) {
        let op = func_a.dfg.insts[inst].opcode();
        if op.can_load() {
            assert!(
                !func_a.dfg.inst_args(inst).contains(&x_ptr_a),
                "entry must not load passthrough regs from x_ptr: {}",
                func_a.dfg.display_inst(inst)
            );
        }
    }

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk_c = compiler.compile_kwir(&rc_bytes).expect("compile C");
    let blk_b = compiler.compile_kwir(&rb_bytes).expect("compile B");
    let blk_a = compiler.compile_kwir(&ra_bytes).expect("compile A");

    // Prelink A -> B ONLY (leave B -> C unlinked first!).
    assert_eq!(
        compiler
            .prelink_range(blk_a.link_start, blk_a.link_end, |pc| {
                if pc == 0x4000_1000 {
                    Some((2, blk_b.func as usize, 0, 2, 0x8002))
                } else {
                    None
                }
            })
            .len(),
        1
    );

    let mut gva = vec![0u8; 8192];
    gva[0x100..0x108].copy_from_slice(&0xCAFE_BABEu64.to_le_bytes());
    let mut hw_perm = [0u8; 4];
    hw_perm[0] = 0x01; // page 0 readable
    hw_perm[1] = 0x00; // page 1 unmapped -> forces SharedHandback in B!

    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0;
    let mut cur_slot_val: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        guest_va_ptr: gva.as_mut_ptr(),
        hw_perm_ptr: hw_perm.as_ptr(),
        hw_va_limit: gva.len() as u64,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_entry: 0,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot_val as *mut u32,
        ..Default::default()
    };

    // Case 1: A -> (tail) B -> (unlinked miss_blk host return!).
    // B never touched sp/fp/x0/x1, yet ALL 4 modified by A MUST be flushed to `regs`!
    regs[31] = 0x8000;
    regs[29] = 0x7000;
    regs[0] = 1;
    regs[1] = 2;
    regs[2] = 0x100; // mapped
    let r1 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r1, (98 << 8) | CODE_DONE);
    assert_eq!(regs[31], 0x8010);
    assert_eq!(regs[29], 0x7020);
    assert_eq!(regs[0], 101);
    assert_eq!(regs[1], 202);
    assert_eq!(regs[4], 0xCAFE_BABE);
    assert_eq!(regs[32], 0x4000_2000);

    // Case 2: A -> (tail) B -> (SharedHandback on unmapped X2=0x1000!).
    // B never touched sp/fp/x0/x1, yet SharedHandback MUST flush all 4 modified by A!
    regs[31] = 0x8000;
    regs[29] = 0x7000;
    regs[0] = 10;
    regs[1] = 20;
    regs[2] = 0x1000; // unmapped!
    regs[4] = 0;
    let r2 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r2, (98 << 8) | 0); // hand-back at op 0 inside B
    assert_eq!(regs[31], 0x8010);
    assert_eq!(regs[29], 0x7020);
    assert_eq!(regs[0], 110);
    assert_eq!(regs[1], 220);
    assert_eq!(regs[4], 0);

    // Case 3: Prelink B -> C; run full 3-region tail chain A -> B -> C!
    // C reads live (sp, fp, x0, x1) purely from registers even though B ignored them!
    assert_eq!(
        compiler
            .prelink_range(blk_b.link_start, blk_b.link_end, |pc| {
                if pc == 0x4000_2000 {
                    Some((3, blk_c.func as usize, 0, 3, 0x8003))
                } else {
                    None
                }
            })
            .len(),
        1
    );
    regs[31] = 0x8000;
    regs[29] = 0x7000;
    regs[0] = 10;
    regs[1] = 20;
    regs[2] = 0x100;
    regs[3] = 0;
    let r3 = unsafe { compiler.call_block(blk_a.func, &mut ctx, 100) };
    assert_eq!(r3, (95 << 8) | CODE_DONE); // -2 (B) -3 (C) = 95
    assert_eq!(regs[31], 0x8010);
    assert_eq!(regs[29], 0x7020);
    assert_eq!(regs[0], 110);
    assert_eq!(regs[1], 220);
    assert_eq!(regs[3], 0x8010 + 0x7020 + 110 + 220);
    assert_eq!(regs[32], 0x4000_9999);
    assert_eq!(cur_slot_val, 0x8003);
}


#[test]
fn megamorphic_pic_miss_probes_native_xfer_and_stays_in_native_code() {
    let make_target_region = |k: u64, start_pc: u64, exit_pc: u64| -> Vec<u8> {
        let add_x0 = 100 * (k + 1);
        let add_x1 = 1000 * (k + 1);
        let add_fp = 32 * (k + 1);
        let sub_sp = 32 * (k + 1);
        let imms = [add_x0, add_x1, add_fp, sub_sp, exit_pc];
        let insts = [
            // X0 += add_x0
            wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
            // X1 += add_x1
            wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
            wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 0),
            // FP (X29) += add_fp
            wi(IrOp::GetX, IrTy::I64, 29, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
            wi(IrOp::Add64, IrTy::I64, 0, 8, 9, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 29, 10, NO_VAL, NO_VAL, 0),
            // SP (X31) -= sub_sp
            wi(IrOp::GetX, IrTy::I64, 31, NO_VAL, NO_VAL, NO_VAL, 0),
            wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 3),
            wi(IrOp::Sub64, IrTy::I64, 0, 12, 13, NO_VAL, 0),
            wi(IrOp::SetX, IrTy::Void, 31, 14, NO_VAL, NO_VAL, 0),
            // Exit to unlinked `exit_pc`
            wi(IrOp::TermGoto, IrTy::Void, 0, NO_VAL, NO_VAL, NO_VAL, 4),
        ];
        encode_test_region_v2(FLAG_RO_SEALED, &[(&imms, &insts, start_pc, 0x20, 3)])
    };

    // Megamorphic dispatcher (`v2`, `FLAG_RO_SEALED`, start 0x5000_0000, n_insn = 2):
    //   X0 += 1; X1 += 2; FP += 16; SP -= 16; BR X2
    let disp_imms = [1u64, 2u64, 16u64];
    let disp_insts = [
        wi(IrOp::GetX, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Add64, IrTy::I64, 0, 0, 1, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 0, 2, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 1, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 1),
        wi(IrOp::Add64, IrTy::I64, 0, 4, 5, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 1, 6, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 29, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::K64, IrTy::I64, 0, NO_VAL, NO_VAL, NO_VAL, 2),
        wi(IrOp::Add64, IrTy::I64, 0, 8, 9, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 29, 10, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 31, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::Sub64, IrTy::I64, 0, 12, 9, NO_VAL, 0),
        wi(IrOp::SetX, IrTy::Void, 31, 13, NO_VAL, NO_VAL, 0),
        wi(IrOp::GetX, IrTy::I64, 2, NO_VAL, NO_VAL, NO_VAL, 0),
        wi(IrOp::TermIndirect, IrTy::Void, 0, 15, NO_VAL, NO_VAL, 0),
    ];
    let disp_bytes = encode_test_region_v2(
        FLAG_RO_SEALED,
        &[(&disp_imms, &disp_insts, 0x5000_0000, 0x20, 2)],
    );

    // Verify CLIF of a `v2` region entry block has 0 loads of `CTX_CUR_PTR_OFF`!
    {
        let mut pool = TailLinkPool::new();
        let (clif_disp, _, _, _, _) = build_clif_region_v2_inner(
            &disp_bytes,
            0,
            CallConv::Tail,
            BuildOpts::default(),
            Some(TailLinkSource::Pool(&mut pool)),
            None,
        )
        .expect("build v2 dispatcher CLIF");
        let entry_blk = clif_disp.layout.entry_block().expect("entry block");
        let ctx_param = clif_disp.dfg.block_params(entry_blk)[0];
        for inst in clif_disp.layout.block_insts(entry_blk) {
            if let cranelift_codegen::ir::InstructionData::Load {
                arg, offset, ..
            } = clif_disp.dfg.insts[inst]
            {
                assert!(
                    !(arg == ctx_param && i32::from(offset) == CTX_CUR_PTR_OFF),
                    "v2 entry block must NOT load CTX_CUR_PTR_OFF"
                );
            }
        }
    }

    let target_pcs = [
        0x5000_1000u64,
        0x5000_2000u64,
        0x5000_3000u64,
        0x5000_4000u64,
    ];
    let exit_pcs = [
        0x5000_9000u64,
        0x5000_9100u64,
        0x5000_9200u64,
        0x5000_9300u64,
    ];
    let unpop_pc = 0x5000_5000u64;

    let mut compiler = NativeJitCompiler::new("speed").expect("init compiler");
    let blk_disp = compiler.compile_kwir(&disp_bytes).expect("compile disp");
    let target_blks: Vec<_> = (0..4)
        .map(|k| {
            let bytes = make_target_region(k as u64, target_pcs[k], exit_pcs[k]);
            compiler.compile_kwir(&bytes).expect("compile target")
        })
        .collect();

    let mut native_xfer = vec![TailLink::default(); NATIVE_XFER_LEN];
    let mut regs = [0u64; 40];
    let irq = std::sync::atomic::AtomicU32::new(0);
    let mut cur_val: i64 = 0x1234_5678;
    let mut cur_slot_val: u32 = 0x8001;
    let mut ctx = NativeCtx {
        x_ptr: regs.as_mut_ptr() as *mut u8,
        irqp_ptr: irq.as_ptr() as *const u8,
        cur_ptr: &mut cur_val as *mut i64,
        cur_slot_ptr: &mut cur_slot_val as *mut u32,
        native_xfer_ptr: native_xfer.as_ptr(),
        ..Default::default()
    };

    // Step 1: Warm up PIC slot 0 (T0) and PIC slot 1 (T1).
    regs.fill(0);
    regs[2] = target_pcs[0];
    ctx.pending_link = std::ptr::null_mut();
    cur_val = 0;
    let r0 = unsafe { compiler.call_block(blk_disp.func, &mut ctx, 100) };
    assert_eq!(r0, (100 << 8) | CODE_DONE);
    assert_eq!(regs[32], target_pcs[0]);
    assert_eq!(cur_val, -1);
    let link0 = ctx.pending_link;
    assert!(!link0.is_null(), "PIC slot 0 must be returned on first miss");
    unsafe {
        *link0 = TailLink {
            target_fn: target_blks[0].func as usize,
            target_pc: target_pcs[0],
            entry_and_ninsn: 3u64 << 32,
            slot_word: 0x8010,
        };
    }

    regs.fill(0);
    regs[2] = target_pcs[1];
    ctx.pending_link = std::ptr::null_mut();
    cur_val = 0;
    let r1 = unsafe { compiler.call_block(blk_disp.func, &mut ctx, 100) };
    assert_eq!(r1, (100 << 8) | CODE_DONE);
    assert_eq!(regs[32], target_pcs[1]);
    assert_eq!(cur_val, -1);
    let link1 = ctx.pending_link;
    assert!(!link1.is_null(), "PIC slot 1 must be returned on second miss");
    assert_eq!(link1, unsafe { link0.add(1) });
    unsafe {
        *link1 = TailLink {
            target_fn: target_blks[1].func as usize,
            target_pc: target_pcs[1],
            entry_and_ninsn: 3u64 << 32,
            slot_word: 0x8011,
        };
    }

    // Step 2: Populate `native_xfer` for T2 and T3.
    for k in 2..4 {
        let idx = native_xfer_idx(target_pcs[k]);
        native_xfer[idx] = TailLink {
            target_fn: target_blks[k].func as usize,
            target_pc: target_pcs[k],
            entry_and_ninsn: 3u64 << 32,
            slot_word: 0x8010 + k as u64,
        };
    }

    // Step 3: ALL 4 targets (T0 via PIC0, T1 via PIC1, T2 & T3 via native_xfer)
    // execute with ZERO intermediate host returns and exact (X0, X1, FP, SP) passthrough!
    for k in 0..4 {
        regs.fill(0);
        regs[0] = 10 + k as u64;
        regs[1] = 20 + k as u64;
        regs[2] = target_pcs[k];
        regs[29] = 0x2000;
        regs[31] = 0x8000;
        cur_val = 0x5555;
        cur_slot_val = 0x8001;
        ctx.pending_link = std::ptr::null_mut();

        let ret = unsafe { compiler.call_block(blk_disp.func, &mut ctx, 100) };
        assert_eq!(
            ret,
            ((100 - 3) << 8) | CODE_DONE,
            "target T{k} must tail-call directly with 0 host returns"
        );
        assert_eq!(regs[32], exit_pcs[k], "target T{k} final exit PC");
        assert_eq!(cur_slot_val, 0x8010 + k as u32, "target T{k} cur_slot");
        assert_eq!(cur_val, -1, "target T{k} must write its own -1 to *cur_ptr");
        assert_eq!(regs[0], (10 + k as u64) + 1 + 100 * (k as u64 + 1));
        assert_eq!(regs[1], (20 + k as u64) + 2 + 1000 * (k as u64 + 1));
        assert_eq!(regs[29], 0x2000 + 16 + 32 * (k as u64 + 1));
        assert_eq!(regs[31], 0x8000 - 16 - 32 * (k as u64 + 1));
    }

    // Step 4: Unpopulated 5th target T4 returns cleanly to host with
    // `ctx.pending_link.is_null()`, leaving PIC slots 0 & 1 intact and unthrashed!
    regs.fill(0);
    regs[0] = 42;
    regs[1] = 99;
    regs[2] = unpop_pc;
    regs[29] = 0x3000;
    regs[31] = 0x9000;
    cur_val = 0x5555;
    cur_slot_val = 0x8001;
    ctx.pending_link = link0; // sentinel to verify overwrite with null
    let r4 = unsafe { compiler.call_block(blk_disp.func, &mut ctx, 100) };
    assert_eq!(r4, (100 << 8) | CODE_DONE);
    assert!(
        ctx.pending_link.is_null(),
        "megamorphic native_xfer miss must set pending_link = null"
    );
    assert_eq!(regs[32], unpop_pc);
    assert_eq!(cur_val, -1);
    assert_eq!(cur_slot_val, 0x8001);
    assert_eq!(regs[0], 43);
    assert_eq!(regs[1], 101);
    assert_eq!(regs[29], 0x3010);
    assert_eq!(regs[31], 0x8ff0);
    unsafe {
        assert_eq!((*link0).target_fn, target_blks[0].func as usize);
        assert_eq!((*link0).target_pc, target_pcs[0]);
        assert_eq!((*link1).target_fn, target_blks[1].func as usize);
        assert_eq!((*link1).target_pc, target_pcs[1]);
    }

    // Step 5: Null `native_xfer_ptr` on a full 2-way PIC miss also returns cleanly
    // with `ctx.pending_link.is_null()`.
    ctx.native_xfer_ptr = std::ptr::null();
    ctx.pending_link = link0;
    regs[2] = target_pcs[2];
    cur_val = 0x7777;
    let r_null = unsafe { compiler.call_block(blk_disp.func, &mut ctx, 100) };
    assert_eq!(r_null, (100 << 8) | CODE_DONE);
    assert!(ctx.pending_link.is_null());
    assert_eq!(regs[32], target_pcs[2]);
    assert_eq!(cur_val, -1);
}

