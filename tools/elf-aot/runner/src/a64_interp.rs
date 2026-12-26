// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Clean, exact AArch64 single-instruction fallback interpreter operating directly
//! on `kw_regs` (`mem0` at `regs_ptr`) and guest linear memory (`mem1`).
//!
//! Used ONLY for:
//!   - `env.step_fallback(pc, regs_ptr, perm_base)` on rare unlifted instructions
//!   - `env.dispatch_call(target_pc, regs_ptr, perm_base)` for unlifted functions
//!   - `run-elf-interp` independent validation against `kwemu-harness`

use crate::syscall::{
    SyscallState, reg_get_fpcr, reg_get_fpsr, reg_get_nzcv, reg_get_pc, reg_get_sp,
    reg_get_tpidr, reg_get_v, reg_get_x, reg_set_fpcr, reg_set_fpsr, reg_set_nzcv, reg_set_pc,
    reg_set_sp, reg_set_tpidr, reg_set_v, reg_set_x,
};
use wasmtime::{Result, bail};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    Continue,
    Exited(i32),
}

#[inline]
fn sext(val: u64, bits: u32) -> i64 {
    let sh = 64 - bits;
    ((val << sh) as i64) >> sh
}

#[inline]
fn cond_holds(cond: u32, nzcv: u32) -> bool {
    let n = ((nzcv >> 31) & 1) != 0;
    let z = ((nzcv >> 30) & 1) != 0;
    let c = ((nzcv >> 29) & 1) != 0;
    let v = ((nzcv >> 28) & 1) != 0;
    let base = match cond >> 1 {
        0 => z,              // EQ / NE
        1 => c,              // CS / CC
        2 => n,              // MI / PL
        3 => v,              // VS / VC
        4 => c && !z,        // HI / LS
        5 => n == v,         // GE / LT
        6 => (n == v) && !z, // GT / LE
        _ => true,           // AL / NV
    };
    if (cond & 1) != 0 && (cond >> 1) != 7 {
        !base
    } else {
        base
    }
}

#[inline]
fn add_with_carry(sf: bool, a: u64, b: u64, carry_in: bool) -> (u64, u32) {
    if sf {
        let (s1, c1) = a.overflowing_add(b);
        let (res, c2) = s1.overflowing_add(u64::from(carry_in));
        let n = (res >> 63) as u32;
        let z = u32::from(res == 0);
        let c = u32::from(c1 || c2);
        let v = u32::from((((a ^ res) & (b ^ res)) >> 63) != 0);
        (res, (n << 31) | (z << 30) | (c << 29) | (v << 28))
    } else {
        let a32 = a as u32;
        let b32 = b as u32;
        let (s1, c1) = a32.overflowing_add(b32);
        let (res, c2) = s1.overflowing_add(u32::from(carry_in));
        let n = res >> 31;
        let z = u32::from(res == 0);
        let c = u32::from(c1 || c2);
        let v = u32::from((((a32 ^ res) & (b32 ^ res)) >> 31) != 0);
        (res as u64, (n << 31) | (z << 30) | (c << 29) | (v << 28))
    }
}

#[inline]
fn decode_bitmasks(n_bit: u32, imms: u32, immr: u32, reg_size: u32) -> (u64, u64) {
    let combined = (n_bit << 6) | ((!imms) & 0x3f);
    let len = 31 - combined.leading_zeros();
    let levels = (1u32 << len) - 1;
    let s = imms & levels;
    let r = immr & levels;
    let esize = 1u32 << len;
    let welem: u64 = if s + 1 == 64 {
        u64::MAX
    } else {
        (1u64 << (s + 1)) - 1
    };
    let wrot = if r == 0 || esize == 1 {
        welem
    } else {
        let mask = if esize == 64 {
            u64::MAX
        } else {
            (1u64 << esize) - 1
        };
        ((welem >> r) | (welem << (esize - r))) & mask
    };
    let diff = s.wrapping_sub(r) & levels;
    let telem: u64 = if diff + 1 == 64 {
        u64::MAX
    } else {
        (1u64 << (diff + 1)) - 1
    };
    let replicate = |mut elem: u64| -> u64 {
        let mut sz = esize;
        while sz < reg_size {
            elem |= elem << sz;
            sz <<= 1;
        }
        if reg_size == 32 {
            elem & 0xffff_ffff
        } else {
            elem
        }
    };
    (replicate(wrot), replicate(telem))
}

#[inline]
fn ror_val(sf: bool, val: u64, shift: u32) -> u64 {
    if sf {
        val.rotate_right(shift & 63)
    } else {
        (val as u32).rotate_right(shift & 31) as u64
    }
}

#[inline]
fn shift_reg(sf: bool, val: u64, shift_type: u32, amt: u32) -> u64 {
    if sf {
        let a = amt & 63;
        match shift_type {
            0 => val.wrapping_shl(a),
            1 => val.wrapping_shr(a),
            2 => ((val as i64).wrapping_shr(a)) as u64,
            _ => val.rotate_right(a),
        }
    } else {
        let v = val as u32;
        let a = amt & 31;
        (match shift_type {
            0 => v.wrapping_shl(a),
            1 => v.wrapping_shr(a),
            2 => ((v as i32).wrapping_shr(a)) as u32,
            _ => v.rotate_right(a),
        }) as u64
    }
}

#[inline]
fn extend_reg(val: u64, option: u32, shift: u32) -> u64 {
    let ext = match option {
        0 => (val as u8) as u64,               // UXTB
        1 => (val as u16) as u64,              // UXTH
        2 => (val as u32) as u64,              // UXTW
        3 => val,                              // UXTX
        4 => ((val as i8) as i64) as u64,      // SXTB
        5 => ((val as i16) as i64) as u64,     // SXTH
        6 => ((val as i32) as i64) as u64,     // SXTW
        _ => val,                              // SXTX
    };
    ext.wrapping_shl(shift)
}

#[inline]
fn read_mem<const N: usize>(mem1: &[u8], addr: u64) -> Result<[u8; N]> {
    let a = addr as usize;
    if a.checked_add(N).is_none_or(|e| e > mem1.len()) {
        bail!("guest memory read out of bounds at {addr:#x} (len={N})");
    }
    Ok(mem1[a..a + N].try_into().unwrap())
}

#[inline]
fn write_mem(mem1: &mut [u8], addr: u64, bytes: &[u8]) -> Result<()> {
    let a = addr as usize;
    if a.checked_add(bytes.len()).is_none_or(|e| e > mem1.len()) {
        bail!("guest memory write out of bounds at {addr:#x} (len={})", bytes.len());
    }
    mem1[a..a + bytes.len()].copy_from_slice(bytes);
    Ok(())
}

#[inline]
fn get_xn_or_sp(mem0: &[u8], regs_ptr: usize, r: usize) -> u64 {
    if r == 31 {
        reg_get_sp(mem0, regs_ptr)
    } else {
        reg_get_x(mem0, regs_ptr, r)
    }
}

#[inline]
fn set_xd_or_sp(mem0: &mut [u8], regs_ptr: usize, sf: bool, r: usize, val: u64) {
    let v = if sf { val } else { val & 0xffff_ffff };
    if r == 31 {
        reg_set_sp(mem0, regs_ptr, v);
    } else {
        reg_set_x(mem0, regs_ptr, r, v);
    }
}

#[inline]
fn set_xd(mem0: &mut [u8], regs_ptr: usize, sf: bool, r: usize, val: u64) {
    if r != 31 {
        let v = if sf { val } else { val & 0xffff_ffff };
        reg_set_x(mem0, regs_ptr, r, v);
    }
}

#[inline]
fn fmov_imm8_f64(imm8: u32) -> f64 {
    let sign = ((imm8 >> 7) & 1) as u64;
    let exp_b = ((imm8 >> 6) & 1) as u64;
    let exp_low = ((imm8 >> 4) & 3) as u64;
    let frac = (imm8 & 0xf) as u64;
    let not_b = exp_b ^ 1;
    let exp = (not_b << 10) | (if exp_b != 0 { 0xff << 2 } else { 0 }) | exp_low;
    let bits = (sign << 63) | (exp << 52) | (frac << 48);
    f64::from_bits(bits)
}

#[inline]
fn fmov_imm8_f32(imm8: u32) -> f32 {
    let sign = (imm8 >> 7) & 1;
    let exp_b = (imm8 >> 6) & 1;
    let exp_low = (imm8 >> 4) & 3;
    let frac = imm8 & 0xf;
    let not_b = exp_b ^ 1;
    let exp = (not_b << 7) | (if exp_b != 0 { 0x1f << 2 } else { 0 }) | exp_low;
    let bits = (sign << 31) | (exp << 23) | (frac << 19);
    f32::from_bits(bits)
}

/// Execute ONE AArch64 instruction at `kw_regs.pc` in `mem0` against `mem1`.
pub fn step_one(
    mem0: &mut [u8],
    mem1: &mut [u8],
    regs_ptr: usize,
    sys: &mut SyscallState,
) -> Result<StepOutcome> {
    let pc = reg_get_pc(mem0, regs_ptr);
    let insn = u32::from_le_bytes(read_mem::<4>(mem1, pc)?);
    let next_pc = pc.wrapping_add(4);
    reg_set_pc(mem0, regs_ptr, next_pc);

    let op0 = (insn >> 25) & 0xf;

    match op0 {
        // Data Processing -- Immediate (100x)
        0b1000 | 0b1001 => exec_dp_imm(mem0, regs_ptr, pc, insn)?,
        // Branches, Exception Generating and System instructions (101x)
        0b1010 | 0b1011 => return exec_branch_sys(mem0, mem1, regs_ptr, pc, insn, sys),
        // Loads and Stores (x1x0)
        0b0100 | 0b0110 | 0b1100 | 0b1110 => exec_ldst(mem0, mem1, regs_ptr, pc, insn)?,
        // Data Processing -- Register (x101)
        0b0101 | 0b1101 => exec_dp_reg(mem0, regs_ptr, insn)?,
        // Data Processing -- Scalar Floating-Point and Advanced SIMD (x111)
        0b0111 | 0b1111 => exec_fp_simd(mem0, regs_ptr, insn)?,
        _ => bail!("unimplemented AArch64 op0={op0:#b} insn={insn:#010x} at pc={pc:#x}"),
    }

    Ok(StepOutcome::Continue)
}

fn exec_dp_imm(mem0: &mut [u8], regs_ptr: usize, pc: u64, insn: u32) -> Result<()> {
    let op = (insn >> 23) & 7;
    let sf = (insn >> 31) != 0;
    let rd = (insn & 31) as usize;
    let rn = ((insn >> 5) & 31) as usize;

    match op {
        // PC-rel addressing: ADR / ADRP
        0 | 1 => {
            let immlo = ((insn >> 29) & 3) as u64;
            let immhi = ((insn >> 5) & 0x7ffff) as u64;
            let imm = sext((immhi << 2) | immlo, 21);
            let res = if sf {
                ((pc & !0xfff) as i64).wrapping_add(imm << 12) as u64
            } else {
                (pc as i64).wrapping_add(imm) as u64
            };
            reg_set_x(mem0, regs_ptr, rd, res);
        }
        // Add/subtract (immediate)
        2 | 3 => {
            let sub = ((insn >> 30) & 1) != 0;
            let setflags = ((insn >> 29) & 1) != 0;
            let sh = (insn >> 22) & 3;
            let imm12 = ((insn >> 10) & 0xfff) as u64;
            let imm = if sh == 1 { imm12 << 12 } else { imm12 };
            let op1 = get_xn_or_sp(mem0, regs_ptr, rn);
            let (op2, carry) = if sub { (!imm, true) } else { (imm, false) };
            let (res, nzcv) = add_with_carry(sf, op1, op2, carry);
            if setflags {
                reg_set_nzcv(mem0, regs_ptr, nzcv);
                set_xd(mem0, regs_ptr, sf, rd, res);
            } else {
                set_xd_or_sp(mem0, regs_ptr, sf, rd, res);
            }
        }
        // Logical (immediate)
        4 => {
            let opc = (insn >> 29) & 3;
            let n_bit = (insn >> 22) & 1;
            let immr = (insn >> 16) & 0x3f;
            let imms = (insn >> 10) & 0x3f;
            let (imm, _) = decode_bitmasks(n_bit, imms, immr, if sf { 64 } else { 32 });
            let op1 = reg_get_x(mem0, regs_ptr, rn);
            let op1 = if sf { op1 } else { op1 & 0xffff_ffff };
            let res = match opc {
                0 | 3 => op1 & imm,
                1 => op1 | imm,
                _ => op1 ^ imm,
            };
            if opc == 3 {
                let n = if sf { (res >> 63) as u32 } else { (res as u32) >> 31 };
                let z = u32::from(if sf { res == 0 } else { (res as u32) == 0 });
                reg_set_nzcv(mem0, regs_ptr, (n << 31) | (z << 30));
                set_xd(mem0, regs_ptr, sf, rd, res);
            } else {
                set_xd_or_sp(mem0, regs_ptr, sf, rd, res);
            }
        }
        // Move wide (immediate): MOVN / MOVZ / MOVK
        5 => {
            let opc = (insn >> 29) & 3;
            let hw = ((insn >> 21) & 3) * 16;
            let imm16 = ((insn >> 5) & 0xffff) as u64;
            let res = match opc {
                0 => {
                    // MOVN
                    let v = !(imm16 << hw);
                    if sf { v } else { v & 0xffff_ffff }
                }
                2 => imm16 << hw, // MOVZ
                3 => {
                    // MOVK
                    let cur = reg_get_x(mem0, regs_ptr, rd);
                    let mask = !(0xffffu64 << hw);
                    let v = (cur & mask) | (imm16 << hw);
                    if sf { v } else { v & 0xffff_ffff }
                }
                _ => bail!("invalid move wide opc={opc} insn={insn:#010x}"),
            };
            set_xd(mem0, regs_ptr, sf, rd, res);
        }
        // Bitfield: SBFM / BFM / UBFM
        6 => {
            let opc = (insn >> 29) & 3;
            let n_bit = (insn >> 22) & 1;
            let immr = (insn >> 16) & 0x3f;
            let imms = (insn >> 10) & 0x3f;
            let reg_size = if sf { 64 } else { 32 };
            let (wmask, tmask) = decode_bitmasks(n_bit, imms, immr, reg_size);
            let src = reg_get_x(mem0, regs_ptr, rn);
            let src = if sf { src } else { src & 0xffff_ffff };
            let dst = if opc == 1 {
                let d = reg_get_x(mem0, regs_ptr, rd);
                if sf { d } else { d & 0xffff_ffff }
            } else {
                0
            };
            let bot = (dst & !wmask) | (ror_val(sf, src, immr) & wmask);
            let res = if opc == 0 {
                // SBFM: sign-extend bit `imms` of src
                let sign_bit = (src >> imms) & 1;
                let top = if sign_bit != 0 {
                    if sf { u64::MAX } else { 0xffff_ffff }
                } else {
                    0
                };
                (top & !tmask) | (bot & tmask)
            } else if opc == 1 {
                // BFM
                (dst & !tmask) | (bot & tmask)
            } else {
                // UBFM
                bot & tmask
            };
            set_xd(mem0, regs_ptr, sf, rd, res);
        }
        // Extract: EXTR
        _ => {
            let rm = ((insn >> 16) & 31) as usize;
            let imms = (insn >> 10) & 0x3f;
            let op1 = reg_get_x(mem0, regs_ptr, rn);
            let op2 = reg_get_x(mem0, regs_ptr, rm);
            let res = if sf {
                if imms == 0 {
                    op2
                } else {
                    (op2 >> imms) | (op1 << (64 - imms))
                }
            } else {
                let c = ((op1 & 0xffff_ffff) << 32) | (op2 & 0xffff_ffff);
                (c >> (imms & 31)) & 0xffff_ffff
            };
            set_xd(mem0, regs_ptr, sf, rd, res);
        }
    }
    Ok(())
}

fn exec_branch_sys(
    mem0: &mut [u8],
    mem1: &mut [u8],
    regs_ptr: usize,
    pc: u64,
    insn: u32,
    sys: &mut SyscallState,
) -> Result<StepOutcome> {
    let op0 = (insn >> 29) & 7;
    let op1 = (insn >> 22) & 0xf;

    // Unconditional branch (immediate): B / BL
    if (op0 & 3) == 0 && ((insn >> 26) & 0x1f) == 0b00101 {
        let is_bl = (insn >> 31) != 0;
        let imm26 = sext((insn & 0x03ff_ffff) as u64, 26) << 2;
        if is_bl {
            reg_set_x(mem0, regs_ptr, 30, pc.wrapping_add(4));
        }
        reg_set_pc(mem0, regs_ptr, (pc as i64).wrapping_add(imm26) as u64);
        return Ok(StepOutcome::Continue);
    }

    // Compare and branch (immediate): CBZ / CBNZ
    if (insn & 0x7e00_0000) == 0x3400_0000 {
        let sf = (insn >> 31) != 0;
        let is_nz = ((insn >> 24) & 1) != 0;
        let rt = (insn & 31) as usize;
        let imm19 = sext(((insn >> 5) & 0x7ffff) as u64, 19) << 2;
        let v = reg_get_x(mem0, regs_ptr, rt);
        let zero = if sf { v == 0 } else { (v as u32) == 0 };
        if zero != is_nz {
            reg_set_pc(mem0, regs_ptr, (pc as i64).wrapping_add(imm19) as u64);
        }
        return Ok(StepOutcome::Continue);
    }

    // Test and branch (immediate): TBZ / TBNZ
    if (insn & 0x7e00_0000) == 0x3600_0000 {
        let b5 = (insn >> 31) & 1;
        let b40 = (insn >> 19) & 0x1f;
        let bit = (b5 << 5) | b40;
        let is_nz = ((insn >> 24) & 1) != 0;
        let rt = (insn & 31) as usize;
        let imm14 = sext(((insn >> 5) & 0x3fff) as u64, 14) << 2;
        let set = ((reg_get_x(mem0, regs_ptr, rt) >> bit) & 1) != 0;
        if set == is_nz {
            reg_set_pc(mem0, regs_ptr, (pc as i64).wrapping_add(imm14) as u64);
        }
        return Ok(StepOutcome::Continue);
    }

    // Conditional branch (immediate): B.cond
    if (insn & 0xff00_0010) == 0x5400_0000 {
        let cond = insn & 0xf;
        let imm19 = sext(((insn >> 5) & 0x7ffff) as u64, 19) << 2;
        if cond_holds(cond, reg_get_nzcv(mem0, regs_ptr)) {
            reg_set_pc(mem0, regs_ptr, (pc as i64).wrapping_add(imm19) as u64);
        }
        return Ok(StepOutcome::Continue);
    }

    // Exception generation: SVC / BRK
    if (insn & 0xff00_0000) == 0xd400_0000 {
        let opc = (insn >> 21) & 7;
        let ll = insn & 3;
        if opc == 0 && ll == 1 {
            // SVC #imm16
            if sys.handle_syscall(mem0, mem1, regs_ptr) {
                return Ok(StepOutcome::Exited(sys.exit_code.unwrap_or(0)));
            }
            return Ok(StepOutcome::Continue);
        }
        bail!("exception insn {insn:#010x} at pc={pc:#x}");
    }

    // Unconditional branch (register): BR / BLR / RET
    if (insn & 0xfe00_0000) == 0xd600_0000 {
        let opc = (insn >> 21) & 0xf;
        let rn = ((insn >> 5) & 31) as usize;
        let target = reg_get_x(mem0, regs_ptr, rn);
        match opc {
            0 => reg_set_pc(mem0, regs_ptr, target), // BR
            1 => {
                // BLR
                reg_set_x(mem0, regs_ptr, 30, pc.wrapping_add(4));
                reg_set_pc(mem0, regs_ptr, target);
            }
            2 => reg_set_pc(mem0, regs_ptr, target), // RET
            _ => bail!("unsupported branch-reg opc={opc} insn={insn:#010x}"),
        }
        return Ok(StepOutcome::Continue);
    }

    // System instructions (0xd5......)
    if (insn & 0xffc0_0000) == 0xd500_0000 {
        // Hints, barriers, CLREX: NOP, YIELD, DMB, DSB, ISB, CLREX, etc.
        if (insn & 0xffff_f000) == 0xd503_2000 || (insn & 0xffff_f000) == 0xd503_3000 {
            return Ok(StepOutcome::Continue);
        }
        // DC ZVA (0xd50b7420 | Rt)
        if (insn & 0xffff_ffe0) == 0xd50b_7420 {
            let rt = (insn & 31) as usize;
            let addr = reg_get_x(mem0, regs_ptr, rt) & !63;
            write_mem(mem1, addr, &[0u8; 64])?;
            return Ok(StepOutcome::Continue);
        }
        // MSR / MRS
        let l = (insn >> 21) & 1;
        let sysreg = (insn >> 5) & 0x7fff;
        let rt = (insn & 31) as usize;
        if l == 1 {
            // MRS Xt, sysreg
            let val = match sysreg {
                0x5e82 => reg_get_tpidr(mem0, regs_ptr), // TPIDR_EL0
                0x5a10 => reg_get_nzcv(mem0, regs_ptr) as u64, // NZCV
                0x5a20 => reg_get_fpcr(mem0, regs_ptr) as u64, // FPCR
                0x5a21 => reg_get_fpsr(mem0, regs_ptr) as u64, // FPSR
                0x5801 => 0x8444_c004,                   // CTR_EL0
                0x5807 => 4,                             // DCZID_EL0 (64B block)
                0x5f00 => 24_000_000,                    // CNTFRQ_EL0
                0x5f01 | 0x5f02 => sys.fake_clock_ns,    // CNTPCT / CNTVCT_EL0
                _ => 0,
            };
            reg_set_x(mem0, regs_ptr, rt, val);
            return Ok(StepOutcome::Continue);
        } else {
            // MSR sysreg, Xt
            let val = reg_get_x(mem0, regs_ptr, rt);
            match sysreg {
                0x5e82 => reg_set_tpidr(mem0, regs_ptr, val),
                0x5a10 => reg_set_nzcv(mem0, regs_ptr, val as u32),
                0x5a20 => reg_set_fpcr(mem0, regs_ptr, val as u32),
                0x5a21 => reg_set_fpsr(mem0, regs_ptr, val as u32),
                _ => {}
            }
            return Ok(StepOutcome::Continue);
        }
    }

    bail!("unimplemented branch/sys op0={op0} op1={op1} insn={insn:#010x} at pc={pc:#x}")
}

fn exec_ldst(
    mem0: &mut [u8],
    mem1: &mut [u8],
    regs_ptr: usize,
    pc: u64,
    insn: u32,
) -> Result<()> {
    let op0 = (insn >> 28) & 0xf;
    let op1 = (insn >> 26) & 1;
    let op2 = (insn >> 23) & 3;

    // 1. Load/Store Exclusive & Load-Acquire/Store-Release (op0=x000, op1=0, op2=00/01)
    if (op0 & 3) == 0 && op1 == 0 && ((insn >> 24) & 1) == 0 {
        let size = (insn >> 30) & 3;
        let o2 = (insn >> 23) & 1;
        let l = (insn >> 22) & 1;
        let o1 = (insn >> 21) & 1;
        let rs = ((insn >> 16) & 31) as usize;
        let rt2 = ((insn >> 10) & 31) as usize;
        let rn = ((insn >> 5) & 31) as usize;
        let rt = (insn & 31) as usize;
        let addr = get_xn_or_sp(mem0, regs_ptr, rn);

        // CAS / CASP (o2=0, bit23=0 -> actually bit21=1, bit23=0 is LDXP/STXP; CAS has bit23=1, o1=1)
        if o2 == 1 && o1 == 1 {
            // CAS{A,L,AL}{B,H,W,X}
            let cmp = reg_get_x(mem0, regs_ptr, rs);
            let newv = reg_get_x(mem0, regs_ptr, rt);
            match size {
                0 => {
                    let old = read_mem::<1>(mem1, addr)?[0] as u64;
                    if old == (cmp & 0xff) {
                        write_mem(mem1, addr, &[newv as u8])?;
                    }
                    reg_set_x(mem0, regs_ptr, rs, old);
                }
                1 => {
                    let old = u16::from_le_bytes(read_mem::<2>(mem1, addr)?) as u64;
                    if old == (cmp & 0xffff) {
                        write_mem(mem1, addr, &(newv as u16).to_le_bytes())?;
                    }
                    reg_set_x(mem0, regs_ptr, rs, old);
                }
                2 => {
                    let old = u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u64;
                    if old == (cmp & 0xffff_ffff) {
                        write_mem(mem1, addr, &(newv as u32).to_le_bytes())?;
                    }
                    reg_set_x(mem0, regs_ptr, rs, old);
                }
                _ => {
                    let old = u64::from_le_bytes(read_mem::<8>(mem1, addr)?);
                    if old == cmp {
                        write_mem(mem1, addr, &newv.to_le_bytes())?;
                    }
                    reg_set_x(mem0, regs_ptr, rs, old);
                }
            }
            return Ok(());
        }

        if o1 == 1 && o2 == 0 {
            // LDXP / STXP
            let is64 = (size & 1) != 0;
            if l == 1 {
                if is64 {
                    let v1 = u64::from_le_bytes(read_mem::<8>(mem1, addr)?);
                    let v2 = u64::from_le_bytes(read_mem::<8>(mem1, addr + 8)?);
                    reg_set_x(mem0, regs_ptr, rt, v1);
                    reg_set_x(mem0, regs_ptr, rt2, v2);
                } else {
                    let v1 = u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u64;
                    let v2 = u32::from_le_bytes(read_mem::<4>(mem1, addr + 4)?) as u64;
                    reg_set_x(mem0, regs_ptr, rt, v1);
                    reg_set_x(mem0, regs_ptr, rt2, v2);
                }
            } else {
                let v1 = reg_get_x(mem0, regs_ptr, rt);
                let v2 = reg_get_x(mem0, regs_ptr, rt2);
                if is64 {
                    write_mem(mem1, addr, &v1.to_le_bytes())?;
                    write_mem(mem1, addr + 8, &v2.to_le_bytes())?;
                } else {
                    write_mem(mem1, addr, &(v1 as u32).to_le_bytes())?;
                    write_mem(mem1, addr + 4, &(v2 as u32).to_le_bytes())?;
                }
                reg_set_x(mem0, regs_ptr, rs, 0); // exclusive store succeeded
            }
            return Ok(());
        }

        // Single-register LDXR/STXR/LDAR/STLR/LDAXR/STLXR
        if l == 1 {
            let v = match size {
                0 => read_mem::<1>(mem1, addr)?[0] as u64,
                1 => u16::from_le_bytes(read_mem::<2>(mem1, addr)?) as u64,
                2 => u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u64,
                _ => u64::from_le_bytes(read_mem::<8>(mem1, addr)?),
            };
            reg_set_x(mem0, regs_ptr, rt, v);
        } else {
            let v = reg_get_x(mem0, regs_ptr, rt);
            match size {
                0 => write_mem(mem1, addr, &[v as u8])?,
                1 => write_mem(mem1, addr, &(v as u16).to_le_bytes())?,
                2 => write_mem(mem1, addr, &(v as u32).to_le_bytes())?,
                _ => write_mem(mem1, addr, &v.to_le_bytes())?,
            }
            if o2 == 0 {
                reg_set_x(mem0, regs_ptr, rs, 0); // STXR status = 0 (success)
            }
        }
        return Ok(());
    }

    // 2. Load register (literal): op0=xx01, op2=0x
    if (op0 & 3) == 1 && (op2 & 2) == 0 {
        let opc = (insn >> 30) & 3;
        let is_vec = op1 != 0;
        let rt = (insn & 31) as usize;
        let imm19 = sext(((insn >> 5) & 0x7ffff) as u64, 19) << 2;
        let addr = (pc as i64).wrapping_add(imm19) as u64;
        if is_vec {
            let v: u128 = match opc {
                0 => u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u128,
                1 => u64::from_le_bytes(read_mem::<8>(mem1, addr)?) as u128,
                2 => u128::from_le_bytes(read_mem::<16>(mem1, addr)?),
                _ => bail!("invalid literal vec opc={opc}"),
            };
            reg_set_v(mem0, regs_ptr, rt, v);
        } else {
            match opc {
                0 => reg_set_x(mem0, regs_ptr, rt, u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u64),
                1 => reg_set_x(mem0, regs_ptr, rt, u64::from_le_bytes(read_mem::<8>(mem1, addr)?)),
                2 => reg_set_x(mem0, regs_ptr, rt, (i32::from_le_bytes(read_mem::<4>(mem1, addr)?) as i64) as u64),
                _ => {} // PRFM literal = nop
            }
        }
        return Ok(());
    }

    // 3. Load/Store Pair (LDP/STP/LDNP/STNP/LDPSW): op0=xx10
    if (op0 & 3) == 2 {
        let opc = (insn >> 30) & 3;
        let is_vec = op1 != 0;
        let l = ((insn >> 22) & 1) != 0;
        let imm7 = sext(((insn >> 15) & 0x7f) as u64, 7);
        let rt2 = ((insn >> 10) & 31) as usize;
        let rn = ((insn >> 5) & 31) as usize;
        let rt = (insn & 31) as usize;

        let scale = if is_vec {
            2 + opc
        } else {
            2 + (opc >> 1)
        };
        let dbytes = 1u64 << scale;
        let off = imm7 << scale;
        let base = get_xn_or_sp(mem0, regs_ptr, rn);
        let (addr, wb_addr) = match op2 {
            0 => (base.wrapping_add(off as u64), None),                 // LDNP/STNP
            1 => (base, Some(base.wrapping_add(off as u64))),           // post-index
            2 => (base.wrapping_add(off as u64), None),                 // signed offset
            _ => {
                let a = base.wrapping_add(off as u64);
                (a, Some(a))                                            // pre-index
            }
        };

        if is_vec {
            if l {
                let (v1, v2) = match dbytes {
                    4 => (
                        u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u128,
                        u32::from_le_bytes(read_mem::<4>(mem1, addr + 4)?) as u128,
                    ),
                    8 => (
                        u64::from_le_bytes(read_mem::<8>(mem1, addr)?) as u128,
                        u64::from_le_bytes(read_mem::<8>(mem1, addr + 8)?) as u128,
                    ),
                    _ => (
                        u128::from_le_bytes(read_mem::<16>(mem1, addr)?),
                        u128::from_le_bytes(read_mem::<16>(mem1, addr + 16)?),
                    ),
                };
                reg_set_v(mem0, regs_ptr, rt, v1);
                reg_set_v(mem0, regs_ptr, rt2, v2);
            } else {
                let v1 = reg_get_v(mem0, regs_ptr, rt);
                let v2 = reg_get_v(mem0, regs_ptr, rt2);
                match dbytes {
                    4 => {
                        write_mem(mem1, addr, &(v1 as u32).to_le_bytes())?;
                        write_mem(mem1, addr + 4, &(v2 as u32).to_le_bytes())?;
                    }
                    8 => {
                        write_mem(mem1, addr, &(v1 as u64).to_le_bytes())?;
                        write_mem(mem1, addr + 8, &(v2 as u64).to_le_bytes())?;
                    }
                    _ => {
                        write_mem(mem1, addr, &v1.to_le_bytes())?;
                        write_mem(mem1, addr + 16, &v2.to_le_bytes())?;
                    }
                }
            }
        } else if l {
            match opc {
                0 => {
                    let v1 = u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u64;
                    let v2 = u32::from_le_bytes(read_mem::<4>(mem1, addr + 4)?) as u64;
                    reg_set_x(mem0, regs_ptr, rt, v1);
                    reg_set_x(mem0, regs_ptr, rt2, v2);
                }
                1 => {
                    // LDPSW
                    let v1 = (i32::from_le_bytes(read_mem::<4>(mem1, addr)?) as i64) as u64;
                    let v2 = (i32::from_le_bytes(read_mem::<4>(mem1, addr + 4)?) as i64) as u64;
                    reg_set_x(mem0, regs_ptr, rt, v1);
                    reg_set_x(mem0, regs_ptr, rt2, v2);
                }
                _ => {
                    let v1 = u64::from_le_bytes(read_mem::<8>(mem1, addr)?);
                    let v2 = u64::from_le_bytes(read_mem::<8>(mem1, addr + 8)?);
                    reg_set_x(mem0, regs_ptr, rt, v1);
                    reg_set_x(mem0, regs_ptr, rt2, v2);
                }
            }
        } else {
            let v1 = reg_get_x(mem0, regs_ptr, rt);
            let v2 = reg_get_x(mem0, regs_ptr, rt2);
            if opc == 0 {
                write_mem(mem1, addr, &(v1 as u32).to_le_bytes())?;
                write_mem(mem1, addr + 4, &(v2 as u32).to_le_bytes())?;
            } else {
                write_mem(mem1, addr, &v1.to_le_bytes())?;
                write_mem(mem1, addr + 8, &v2.to_le_bytes())?;
            }
        }

        if let Some(wb) = wb_addr {
            set_xd_or_sp(mem0, regs_ptr, true, rn, wb);
        }
        return Ok(());
    }

    // 4. AdvSIMD LD1/ST1 single/multiple structures (op0=0x00, op1=1)
    if (op0 & 3) == 0 && op1 == 1 {
        return exec_simd_ldst(mem0, mem1, regs_ptr, insn);
    }

    // 5. Load/Store Register (unscaled, pre/post-index, reg-offset, unsigned imm, LSE atomics): op0=xx11
    if (op0 & 3) == 3 {
        let size = (insn >> 30) & 3;
        let is_vec = op1 != 0;
        let opc = (insn >> 22) & 3;
        let rn = ((insn >> 5) & 31) as usize;
        let rt = (insn & 31) as usize;
        let base = get_xn_or_sp(mem0, regs_ptr, rn);

        // LSE atomic memory ops (op2 == 0, bit21 == 1, bit11..10 == 00, !is_vec)
        if !is_vec && (op2 & 2) == 0 && ((insn >> 21) & 1) == 1 && ((insn >> 10) & 3) == 0 {
            let rs = ((insn >> 16) & 31) as usize;
            let op_atomic = (insn >> 12) & 0xf;
            let sval = reg_get_x(mem0, regs_ptr, rs);
            let old = match size {
                0 => read_mem::<1>(mem1, base)?[0] as u64,
                1 => u16::from_le_bytes(read_mem::<2>(mem1, base)?) as u64,
                2 => u32::from_le_bytes(read_mem::<4>(mem1, base)?) as u64,
                _ => u64::from_le_bytes(read_mem::<8>(mem1, base)?),
            };
            let mask = if size == 3 { u64::MAX } else { (1u64 << (8 << size)) - 1 };
            let newv = match op_atomic {
                0 => old.wrapping_add(sval),                 // LDADD
                1 => old & !sval,                            // LDCLR
                2 => old ^ sval,                             // LDEOR
                3 => old | sval,                             // LDSET
                8 => sval,                                   // SWP
                4 => {
                    let a = sext(old, 8 << size);
                    let b = sext(sval, 8 << size);
                    if a > b { old } else { sval }
                }
                5 => {
                    let a = sext(old, 8 << size);
                    let b = sext(sval, 8 << size);
                    if a < b { old } else { sval }
                }
                6 => if (old & mask) > (sval & mask) { old } else { sval },
                7 => if (old & mask) < (sval & mask) { old } else { sval },
                _ => bail!("unimplemented LSE atomic op={op_atomic} insn={insn:#010x}"),
            };
            match size {
                0 => write_mem(mem1, base, &[newv as u8])?,
                1 => write_mem(mem1, base, &(newv as u16).to_le_bytes())?,
                2 => write_mem(mem1, base, &(newv as u32).to_le_bytes())?,
                _ => write_mem(mem1, base, &newv.to_le_bytes())?,
            }
            reg_set_x(mem0, regs_ptr, rt, old);
            return Ok(());
        }

        // Compute scale (bytes = 1 << scale)
        let scale = if is_vec && (opc & 2) != 0 {
            4u32 // 128-bit Q register (size=0, opc=2/3)
        } else {
            size
        };

        let (addr, wb_addr) = if (op2 & 2) != 0 {
            // Unsigned immediate
            let imm12 = ((insn >> 10) & 0xfff) as u64;
            (base.wrapping_add(imm12 << scale), None)
        } else if ((insn >> 21) & 1) == 1 && ((insn >> 10) & 3) == 2 {
            // Register offset
            let rm = ((insn >> 16) & 31) as usize;
            let opt = (insn >> 13) & 7;
            let s_bit = (insn >> 12) & 1;
            let shift = if s_bit != 0 { scale } else { 0 };
            let off = extend_reg(reg_get_x(mem0, regs_ptr, rm), opt, shift);
            (base.wrapping_add(off), None)
        } else {
            // Unscaled / post-index / pre-index
            let imm9 = sext(((insn >> 12) & 0x1ff) as u64, 9) as u64;
            let mode = (insn >> 10) & 3;
            match mode {
                0 | 2 => (base.wrapping_add(imm9), None),
                1 => (base, Some(base.wrapping_add(imm9))),
                _ => {
                    let a = base.wrapping_add(imm9);
                    (a, Some(a))
                }
            }
        };

        if is_vec {
            let is_load = (opc & 1) != 0;
            if is_load {
                let v: u128 = match scale {
                    0 => read_mem::<1>(mem1, addr)?[0] as u128,
                    1 => u16::from_le_bytes(read_mem::<2>(mem1, addr)?) as u128,
                    2 => u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u128,
                    3 => u64::from_le_bytes(read_mem::<8>(mem1, addr)?) as u128,
                    _ => u128::from_le_bytes(read_mem::<16>(mem1, addr)?),
                };
                reg_set_v(mem0, regs_ptr, rt, v);
            } else {
                let v = reg_get_v(mem0, regs_ptr, rt);
                match scale {
                    0 => write_mem(mem1, addr, &[v as u8])?,
                    1 => write_mem(mem1, addr, &(v as u16).to_le_bytes())?,
                    2 => write_mem(mem1, addr, &(v as u32).to_le_bytes())?,
                    3 => write_mem(mem1, addr, &(v as u64).to_le_bytes())?,
                    _ => write_mem(mem1, addr, &v.to_le_bytes())?,
                }
            }
        } else {
            // PRFM (size=3, opc=2) = nop
            if size == 3 && opc == 2 {
                return Ok(());
            }
            if opc == 0 {
                // STR
                let v = reg_get_x(mem0, regs_ptr, rt);
                match size {
                    0 => write_mem(mem1, addr, &[v as u8])?,
                    1 => write_mem(mem1, addr, &(v as u16).to_le_bytes())?,
                    2 => write_mem(mem1, addr, &(v as u32).to_le_bytes())?,
                    _ => write_mem(mem1, addr, &v.to_le_bytes())?,
                }
            } else if opc == 1 {
                // LDR unsigned
                let v = match size {
                    0 => read_mem::<1>(mem1, addr)?[0] as u64,
                    1 => u16::from_le_bytes(read_mem::<2>(mem1, addr)?) as u64,
                    2 => u32::from_le_bytes(read_mem::<4>(mem1, addr)?) as u64,
                    _ => u64::from_le_bytes(read_mem::<8>(mem1, addr)?),
                };
                reg_set_x(mem0, regs_ptr, rt, v);
            } else {
                // LDRS{B,H,W} (opc == 2 -> 64-bit dst, opc == 3 -> 32-bit dst)
                let signed = match size {
                    0 => (read_mem::<1>(mem1, addr)?[0] as i8) as i64 as u64,
                    1 => (i16::from_le_bytes(read_mem::<2>(mem1, addr)?) as i64) as u64,
                    _ => (i32::from_le_bytes(read_mem::<4>(mem1, addr)?) as i64) as u64,
                };
                set_xd(mem0, regs_ptr, opc == 2, rt, signed);
            }
        }

        if let Some(wb) = wb_addr {
            set_xd_or_sp(mem0, regs_ptr, true, rn, wb);
        }
        return Ok(());
    }

    bail!("unimplemented ldst insn={insn:#010x} at pc={pc:#x}")
}

fn exec_simd_ldst(mem0: &mut [u8], mem1: &mut [u8], regs_ptr: usize, insn: u32) -> Result<()> {
    let q = ((insn >> 30) & 1) != 0;
    let l = ((insn >> 22) & 1) != 0;
    let rn = ((insn >> 5) & 31) as usize;
    let rt = (insn & 31) as usize;
    let bytes = if q { 16usize } else { 8usize };
    let post_idx = ((insn >> 23) & 1) != 0;
    let base = get_xn_or_sp(mem0, regs_ptr, rn);

    // Single structure load/store / replicate: bit 24 == 1 (0x0d00_0000 / 0x4d00_0000)
    if ((insn >> 24) & 1) != 0 {
        let r_bit = ((insn >> 21) & 1) != 0;
        let opcode = (insn >> 13) & 7;
        let s_bit = (insn >> 12) & 1;
        let size = (insn >> 10) & 3;
        // LD1R (l=1, opcode=6, r=0)
        if l && opcode == 6 && !r_bit {
            let esz = 1usize << size;
            let mut elem = [0u8; 8];
            for k in 0..esz {
                elem[k] = read_mem::<1>(mem1, base + k as u64)?[0];
            }
            let mut dst = [0u8; 16];
            for i in (0..bytes).step_by(esz) {
                dst[i..i + esz].copy_from_slice(&elem[0..esz]);
            }
            reg_set_v(mem0, regs_ptr, rt, u128::from_le_bytes(dst));
            if post_idx {
                let rm = ((insn >> 16) & 31) as usize;
                let delta = if rm == 31 { esz as u64 } else { reg_get_x(mem0, regs_ptr, rm) };
                set_xd_or_sp(mem0, regs_ptr, true, rn, base.wrapping_add(delta));
            }
            return Ok(());
        }
        // LD1/ST1 single lane (opcode 0, 2, 4)
        let (esz, idx) = match opcode {
            0 => (1usize, (((if q { 1 } else { 0 }) << 3) | (s_bit << 2) | size) as usize),
            2 => (2usize, (((if q { 1 } else { 0 }) << 2) | (s_bit << 1) | (size >> 1)) as usize),
            4 if (size & 1) == 0 => (4usize, (((if q { 1 } else { 0 }) << 1) | s_bit) as usize),
            4 => (8usize, usize::from(q)),
            _ => bail!("unimplemented SIMD single-struct opcode={opcode} insn={insn:#010x}"),
        };
        if l {
            let mut dst = reg_get_v(mem0, regs_ptr, rt).to_le_bytes();
            for k in 0..esz {
                dst[idx * esz + k] = read_mem::<1>(mem1, base + k as u64)?[0];
            }
            reg_set_v(mem0, regs_ptr, rt, u128::from_le_bytes(dst));
        } else {
            let src = reg_get_v(mem0, regs_ptr, rt).to_le_bytes();
            write_mem(mem1, base, &src[idx * esz..idx * esz + esz])?;
        }
        if post_idx {
            let rm = ((insn >> 16) & 31) as usize;
            let delta = if rm == 31 { esz as u64 } else { reg_get_x(mem0, regs_ptr, rm) };
            set_xd_or_sp(mem0, regs_ptr, true, rn, base.wrapping_add(delta));
        }
        return Ok(());
    }

    // Multiple structures: LD1..4 / ST1..4
    let opcode = (insn >> 12) & 0xf;
    let size = (insn >> 10) & 3;
    let esz = 1usize << size;
    let (regs, interleaved) = match opcode {
        0x7 => (1usize, false), // LD1/ST1 (1 reg)
        0xa => (2, false),      // LD1/ST1 (2 regs)
        0x6 => (3, false),      // LD1/ST1 (3 regs)
        0x2 => (4, false),      // LD1/ST1 (4 regs)
        0x8 => (2, true),       // LD2/ST2
        0x4 => (3, true),       // LD3/ST3
        0x0 => (4, true),       // LD4/ST4
        _ => bail!("unimplemented SIMD LD/ST opcode={opcode:#x} insn={insn:#010x}"),
    };

    if !interleaved {
        for i in 0..regs {
            let r = (rt + i) & 31;
            let a = base.wrapping_add((i * bytes) as u64);
            if l {
                let v = if q {
                    u128::from_le_bytes(read_mem::<16>(mem1, a)?)
                } else {
                    u64::from_le_bytes(read_mem::<8>(mem1, a)?) as u128
                };
                reg_set_v(mem0, regs_ptr, r, v);
            } else {
                let v = reg_get_v(mem0, regs_ptr, r);
                if q {
                    write_mem(mem1, a, &v.to_le_bytes())?;
                } else {
                    write_mem(mem1, a, &(v as u64).to_le_bytes())?;
                }
            }
        }
    } else {
        let elems = bytes / esz;
        if l {
            let mut vecs = [[0u8; 16]; 4];
            let mut off = 0u64;
            for e in 0..elems {
                for r in 0..regs {
                    for k in 0..esz {
                        vecs[r][e * esz + k] = read_mem::<1>(mem1, base + off + k as u64)?[0];
                    }
                    off += esz as u64;
                }
            }
            for r in 0..regs {
                reg_set_v(mem0, regs_ptr, (rt + r) & 31, u128::from_le_bytes(vecs[r]));
            }
        } else {
            let mut vecs = [[0u8; 16]; 4];
            for r in 0..regs {
                vecs[r] = reg_get_v(mem0, regs_ptr, (rt + r) & 31).to_le_bytes();
            }
            let mut off = 0u64;
            for e in 0..elems {
                for r in 0..regs {
                    write_mem(mem1, base + off, &vecs[r][e * esz..e * esz + esz])?;
                    off += esz as u64;
                }
            }
        }
    }

    if post_idx {
        let rm = ((insn >> 16) & 31) as usize;
        let delta = if rm == 31 {
            (bytes * regs) as u64
        } else {
            reg_get_x(mem0, regs_ptr, rm)
        };
        set_xd_or_sp(mem0, regs_ptr, true, rn, base.wrapping_add(delta));
    }
    Ok(())
}

fn exec_dp_reg(mem0: &mut [u8], regs_ptr: usize, insn: u32) -> Result<()> {
    let sf = (insn >> 31) != 0;
    let op1 = (insn >> 28) & 1;
    let op2 = (insn >> 21) & 0xf;
    let rd = (insn & 31) as usize;
    let rn = ((insn >> 5) & 31) as usize;
    let rm = ((insn >> 16) & 31) as usize;

    // Logical (shifted register): op1=0, op2=0xxx
    if op1 == 0 && (op2 & 8) == 0 {
        let opc = (insn >> 29) & 3;
        let shift = (insn >> 22) & 3;
        let n_inv = ((insn >> 21) & 1) != 0;
        let imm6 = (insn >> 10) & 0x3f;
        let a = reg_get_x(mem0, regs_ptr, rn);
        let a = if sf { a } else { a & 0xffff_ffff };
        let mut b = shift_reg(sf, reg_get_x(mem0, regs_ptr, rm), shift, imm6);
        if n_inv {
            b = if sf { !b } else { (!b) & 0xffff_ffff };
        }
        let res = match opc {
            0 | 3 => a & b,
            1 => a | b,
            _ => a ^ b,
        };
        if opc == 3 {
            let n = if sf { (res >> 63) as u32 } else { (res as u32) >> 31 };
            let z = u32::from(if sf { res == 0 } else { (res as u32) == 0 });
            reg_set_nzcv(mem0, regs_ptr, (n << 31) | (z << 30));
        }
        set_xd(mem0, regs_ptr, sf, rd, res);
        return Ok(());
    }

    // Add/subtract (shifted register): op1=0, op2=1xx0
    if op1 == 0 && (op2 & 9) == 8 {
        let sub = ((insn >> 30) & 1) != 0;
        let setflags = ((insn >> 29) & 1) != 0;
        let shift = (insn >> 22) & 3;
        let imm6 = (insn >> 10) & 0x3f;
        let op1v = reg_get_x(mem0, regs_ptr, rn);
        let op2v = shift_reg(sf, reg_get_x(mem0, regs_ptr, rm), shift, imm6);
        let (b, carry) = if sub { (!op2v, true) } else { (op2v, false) };
        let (res, nzcv) = add_with_carry(sf, op1v, b, carry);
        if setflags {
            reg_set_nzcv(mem0, regs_ptr, nzcv);
        }
        set_xd(mem0, regs_ptr, sf, rd, res);
        return Ok(());
    }

    // Add/subtract (extended register): op1=0, op2=1001
    if op1 == 0 && (op2 & 9) == 9 {
        let sub = ((insn >> 30) & 1) != 0;
        let setflags = ((insn >> 29) & 1) != 0;
        let opt = (insn >> 13) & 7;
        let imm3 = (insn >> 10) & 7;
        let op1v = get_xn_or_sp(mem0, regs_ptr, rn);
        let op2v = extend_reg(reg_get_x(mem0, regs_ptr, rm), opt, imm3);
        let (b, carry) = if sub { (!op2v, true) } else { (op2v, false) };
        let (res, nzcv) = add_with_carry(sf, op1v, b, carry);
        if setflags {
            reg_set_nzcv(mem0, regs_ptr, nzcv);
            set_xd(mem0, regs_ptr, sf, rd, res);
        } else {
            set_xd_or_sp(mem0, regs_ptr, sf, rd, res);
        }
        return Ok(());
    }

    // op1 == 1:
    // Add/sub with carry: op2 == 0
    if op2 == 0 {
        let sub = ((insn >> 30) & 1) != 0;
        let setflags = ((insn >> 29) & 1) != 0;
        let c_in = ((reg_get_nzcv(mem0, regs_ptr) >> 29) & 1) != 0;
        let a = reg_get_x(mem0, regs_ptr, rn);
        let b = reg_get_x(mem0, regs_ptr, rm);
        let (res, nzcv) = add_with_carry(sf, a, if sub { !b } else { b }, c_in);
        if setflags {
            reg_set_nzcv(mem0, regs_ptr, nzcv);
        }
        set_xd(mem0, regs_ptr, sf, rd, res);
        return Ok(());
    }

    // Conditional compare (reg/imm): op2 == 2
    if op2 == 2 {
        let sub = ((insn >> 30) & 1) != 0;
        let is_imm = ((insn >> 11) & 1) != 0;
        let cond = (insn >> 12) & 0xf;
        let nzcv_imm = (insn & 0xf) << 28;
        if cond_holds(cond, reg_get_nzcv(mem0, regs_ptr)) {
            let a = reg_get_x(mem0, regs_ptr, rn);
            let b = if is_imm {
                ((insn >> 16) & 31) as u64
            } else {
                reg_get_x(mem0, regs_ptr, rm)
            };
            let (_, nzcv) = add_with_carry(sf, a, if sub { !b } else { b }, sub);
            reg_set_nzcv(mem0, regs_ptr, nzcv);
        } else {
            reg_set_nzcv(mem0, regs_ptr, nzcv_imm);
        }
        return Ok(());
    }

    // Conditional select: CSEL / CSINC / CSINV / CSNEG (op2 == 4)
    if op2 == 4 {
        let inv = ((insn >> 30) & 1) != 0;
        let inc = ((insn >> 10) & 1) != 0;
        let cond = (insn >> 12) & 0xf;
        let res = if cond_holds(cond, reg_get_nzcv(mem0, regs_ptr)) {
            reg_get_x(mem0, regs_ptr, rn)
        } else {
            let mut v = reg_get_x(mem0, regs_ptr, rm);
            if inv {
                v = !v;
            }
            if inc {
                v = v.wrapping_add(1);
            }
            v
        };
        set_xd(mem0, regs_ptr, sf, rd, res);
        return Ok(());
    }

    // Data-processing (2 source / 1 source): op2 == 6
    if op2 == 6 {
        let s = ((insn >> 30) & 1) != 0;
        if !s {
            // 2-source: UDIV, SDIV, LSLV, LSRV, ASRV, RORV
            let opcode = (insn >> 10) & 0x3f;
            let a = reg_get_x(mem0, regs_ptr, rn);
            let b = reg_get_x(mem0, regs_ptr, rm);
            let res = match opcode {
                2 => {
                    // UDIV
                    if sf {
                        if b == 0 { 0 } else { a / b }
                    } else {
                        let b32 = b as u32;
                        if b32 == 0 { 0 } else { ((a as u32) / b32) as u64 }
                    }
                }
                3 => {
                    // SDIV
                    if sf {
                        let ai = a as i64;
                        let bi = b as i64;
                        if bi == 0 { 0 } else { ai.wrapping_div(bi) as u64 }
                    } else {
                        let ai = a as i32;
                        let bi = b as i32;
                        if bi == 0 { 0 } else { (ai.wrapping_div(bi) as u32) as u64 }
                    }
                }
                8 => shift_reg(sf, a, 0, b as u32),  // LSLV
                9 => shift_reg(sf, a, 1, b as u32),  // LSRV
                10 => shift_reg(sf, a, 2, b as u32), // ASRV
                11 => shift_reg(sf, a, 3, b as u32), // RORV
                _ => bail!("unimplemented dp 2-src opcode={opcode} insn={insn:#010x}"),
            };
            set_xd(mem0, regs_ptr, sf, rd, res);
            return Ok(());
        } else {
            // 1-source: RBIT, REV16, REV32, REV, CLZ, CLS
            let opcode = (insn >> 10) & 0x3f;
            let a = reg_get_x(mem0, regs_ptr, rn);
            let res = match opcode {
                0 => {
                    if sf { a.reverse_bits() } else { (a as u32).reverse_bits() as u64 }
                }
                1 => {
                    // REV16
                    if sf {
                        let bs = a.to_le_bytes();
                        u64::from_le_bytes([bs[1], bs[0], bs[3], bs[2], bs[5], bs[4], bs[7], bs[6]])
                    } else {
                        let bs = (a as u32).to_le_bytes();
                        u32::from_le_bytes([bs[1], bs[0], bs[3], bs[2]]) as u64
                    }
                }
                2 => {
                    // REV32 (or REV for 32-bit)
                    if sf {
                        let lo = (a as u32).swap_bytes() as u64;
                        let hi = ((a >> 32) as u32).swap_bytes() as u64;
                        (hi << 32) | lo
                    } else {
                        (a as u32).swap_bytes() as u64
                    }
                }
                3 => a.swap_bytes(), // REV64
                4 => {
                    if sf { a.leading_zeros() as u64 } else { (a as u32).leading_zeros() as u64 }
                }
                5 => {
                    // CLS
                    if sf {
                        let v = if (a as i64) < 0 { !a } else { a };
                        v.leading_zeros().saturating_sub(1) as u64
                    } else {
                        let a32 = a as u32;
                        let v = if (a32 as i32) < 0 { !a32 } else { a32 };
                        v.leading_zeros().saturating_sub(1) as u64
                    }
                }
                _ => bail!("unimplemented dp 1-src opcode={opcode} insn={insn:#010x}"),
            };
            set_xd(mem0, regs_ptr, sf, rd, res);
            return Ok(());
        }
    }

    // Data-processing (3 source): op2 >= 8 (MADD, MSUB, SMADDL, SMSUBL, SMULH, UMADDL, UMSUBL, UMULH)
    if (op2 & 8) != 0 {
        let op31 = (insn >> 21) & 7;
        let o0 = ((insn >> 15) & 1) != 0;
        let ra = ((insn >> 10) & 31) as usize;
        let an = reg_get_x(mem0, regs_ptr, rn);
        let am = reg_get_x(mem0, regs_ptr, rm);
        let aa = reg_get_x(mem0, regs_ptr, ra);
        let res = match (op31, o0) {
            (0, false) => aa.wrapping_add(an.wrapping_mul(am)),
            (0, true) => aa.wrapping_sub(an.wrapping_mul(am)),
            (1, false) => {
                let p = ((an as i32) as i64).wrapping_mul((am as i32) as i64) as u64;
                aa.wrapping_add(p)
            }
            (1, true) => {
                let p = ((an as i32) as i64).wrapping_mul((am as i32) as i64) as u64;
                aa.wrapping_sub(p)
            }
            (2, false) => (((an as i64 as i128) * (am as i64 as i128)) >> 64) as u64, // SMULH
            (5, false) => aa.wrapping_add((an as u32 as u64).wrapping_mul(am as u32 as u64)),
            (5, true) => aa.wrapping_sub((an as u32 as u64).wrapping_mul(am as u32 as u64)),
            (6, false) => (((an as u128) * (am as u128)) >> 64) as u64, // UMULH
            _ => bail!("unimplemented dp 3-src op31={op31} o0={o0} insn={insn:#010x}"),
        };
        set_xd(mem0, regs_ptr, sf, rd, res);
        return Ok(());
    }

    bail!("unimplemented dp_reg insn={insn:#010x}")
}

fn exec_fp_simd(mem0: &mut [u8], regs_ptr: usize, insn: u32) -> Result<()> {
    let op0 = (insn >> 28) & 0xf;
    // Scalar FP instructions have bit 28 == 1 (op0 = 0001, 0011, 0101, 0111, 1001, 1011, 1101, 1111 -> actually (insn & 0x5f00_0000) == 0x1e00_0000 or 0x1f00_0000)
    if (insn & 0x5f00_0000) == 0x1e00_0000 {
        return exec_scalar_fp(mem0, regs_ptr, insn);
    }
    if (insn & 0x5f00_0000) == 0x1f00_0000 {
        // FP 3-source: FMADD / FMSUB / FNMADD / FNMSUB
        let ftype = (insn >> 22) & 3;
        let o1 = ((insn >> 21) & 1) != 0;
        let o0 = ((insn >> 15) & 1) != 0;
        let rm = ((insn >> 16) & 31) as usize;
        let ra = ((insn >> 10) & 31) as usize;
        let rn = ((insn >> 5) & 31) as usize;
        let rd = (insn & 31) as usize;
        if ftype == 1 {
            let a = f64::from_bits(reg_get_v(mem0, regs_ptr, ra) as u64);
            let n = f64::from_bits(reg_get_v(mem0, regs_ptr, rn) as u64);
            let m = f64::from_bits(reg_get_v(mem0, regs_ptr, rm) as u64);
            let (a, n) = match (o1, o0) {
                (false, false) => (a, n),
                (false, true) => (a, -n),
                (true, false) => (-a, -n),
                (true, true) => (-a, n),
            };
            let res = n.mul_add(m, a);
            reg_set_v(mem0, regs_ptr, rd, res.to_bits() as u128);
        } else {
            let a = f32::from_bits(reg_get_v(mem0, regs_ptr, ra) as u32);
            let n = f32::from_bits(reg_get_v(mem0, regs_ptr, rn) as u32);
            let m = f32::from_bits(reg_get_v(mem0, regs_ptr, rm) as u32);
            let (a, n) = match (o1, o0) {
                (false, false) => (a, n),
                (false, true) => (a, -n),
                (true, false) => (-a, -n),
                (true, true) => (-a, n),
            };
            let res = n.mul_add(m, a);
            reg_set_v(mem0, regs_ptr, rd, res.to_bits() as u128);
        }
        return Ok(());
    }

    // AdvSIMD scalar (bit 30 == 1, bit 28 == 1, bit 27..24 == 1110 -> 0x5e.. / 0x7e..)
    if (insn & 0x5f00_0000) == 0x5e00_0000 {
        return exec_advsimd_scalar(mem0, regs_ptr, insn);
    }

    // AdvSIMD (bit 28 == 0)
    if (op0 & 1) == 0 {
        return exec_advsimd(mem0, regs_ptr, insn);
    }

    bail!("unimplemented fp/simd insn={insn:#010x}")
}

fn exec_scalar_fp(mem0: &mut [u8], regs_ptr: usize, insn: u32) -> Result<()> {
    let sf = (insn >> 31) != 0;
    let ftype = (insn >> 22) & 3;
    let rd = (insn & 31) as usize;
    let rn = ((insn >> 5) & 31) as usize;
    let rm = ((insn >> 16) & 31) as usize;

    // Bit 21 == 0 -> Conversion between FP and fixed-point
    if ((insn >> 21) & 1) == 0 {
        let rmode = (insn >> 19) & 3;
        let opcode = (insn >> 16) & 7;
        let scale = 64 - ((insn >> 10) & 0x3f);
        let scale_f64 = (scale as i32) as f64;
        if opcode == 2 || opcode == 3 {
            // SCVTF / UCVTF fixed-point
            let raw = reg_get_x(mem0, regs_ptr, rn);
            let val = if opcode == 2 {
                if sf { raw as i64 as f64 } else { raw as i32 as f64 }
            } else if sf {
                raw as f64
            } else {
                (raw as u32) as f64
            };
            let res = val / 2.0f64.powf(scale_f64);
            if ftype == 1 {
                reg_set_v(mem0, regs_ptr, rd, res.to_bits() as u128);
            } else {
                reg_set_v(mem0, regs_ptr, rd, (res as f32).to_bits() as u128);
            }
            return Ok(());
        } else if rmode == 3 && (opcode == 0 || opcode == 1) {
            // FCVTZS / FCVTZU fixed-point
            let f = if ftype == 1 {
                f64::from_bits(reg_get_v(mem0, regs_ptr, rn) as u64)
            } else {
                f32::from_bits(reg_get_v(mem0, regs_ptr, rn) as u32) as f64
            } * 2.0f64.powf(scale_f64);
            let res = fp_to_int(f, sf, opcode == 0);
            set_xd(mem0, regs_ptr, sf, rd, res);
            return Ok(());
        }
        bail!("unimplemented scalar fp fixed-pt insn={insn:#010x}");
    }

    let low6 = (insn >> 10) & 0x3f;

    // Conversion between FP and integer (bit 15..10 == 000000)
    if low6 == 0 {
        let rmode = (insn >> 19) & 3;
        let opcode = (insn >> 16) & 7;
        match (rmode, opcode) {
            (0, 2) | (0, 3) => {
                // SCVTF / UCVTF
                let raw = reg_get_x(mem0, regs_ptr, rn);
                if ftype == 1 {
                    let v = if opcode == 2 {
                        if sf { raw as i64 as f64 } else { raw as i32 as f64 }
                    } else if sf {
                        raw as f64
                    } else {
                        (raw as u32) as f64
                    };
                    reg_set_v(mem0, regs_ptr, rd, v.to_bits() as u128);
                } else {
                    let v = if opcode == 2 {
                        if sf { raw as i64 as f32 } else { raw as i32 as f32 }
                    } else if sf {
                        raw as f32
                    } else {
                        (raw as u32) as f32
                    };
                    reg_set_v(mem0, regs_ptr, rd, v.to_bits() as u128);
                }
            }
            (0, 6) => {
                // FMOV Xd/Wd, Dn/Sn
                let v = reg_get_v(mem0, regs_ptr, rn) as u64;
                set_xd(mem0, regs_ptr, sf, rd, v);
            }
            (0, 7) => {
                // FMOV Dd/Sd, Xn/Wn
                let v = reg_get_x(mem0, regs_ptr, rn);
                let bits = if ftype == 1 { v as u128 } else { (v & 0xffff_ffff) as u128 };
                reg_set_v(mem0, regs_ptr, rd, bits);
            }
            (1, 6) => {
                // FMOV Xd, Vn.D[1]
                let v = (reg_get_v(mem0, regs_ptr, rn) >> 64) as u64;
                reg_set_x(mem0, regs_ptr, rd, v);
            }
            (1, 7) => {
                // FMOV Vd.D[1], Xn
                let cur = reg_get_v(mem0, regs_ptr, rd) & 0xffff_ffff_ffff_ffff;
                let hi = (reg_get_x(mem0, regs_ptr, rn) as u128) << 64;
                reg_set_v(mem0, regs_ptr, rd, cur | hi);
            }
            (_, 0) | (_, 1) | (_, 4) | (_, 5) => {
                // FCVT{N,P,M,Z,A}{S,U}
                let f = if ftype == 1 {
                    f64::from_bits(reg_get_v(mem0, regs_ptr, rn) as u64)
                } else {
                    f32::from_bits(reg_get_v(mem0, regs_ptr, rn) as u32) as f64
                };
                let adj = match (rmode, opcode & 4) {
                    (0, 0) => f.round_ties_even(),
                    (0, 4) => f.round(),
                    (1, 0) => f.ceil(),
                    (2, 0) => f.floor(),
                    _ => f.trunc(),
                };
                let is_signed = (opcode & 1) == 0;
                set_xd(mem0, regs_ptr, sf, rd, fp_to_int(adj, sf, is_signed));
            }
            _ => bail!("unimplemented fp<->int rmode={rmode} opcode={opcode} insn={insn:#010x}"),
        }
        return Ok(());
    }

    // FP immediate: FMOV (low3 == 100 -> bit 12..10 == 100)
    if (insn & 0x0000_1fe0) == 0x0000_1000 {
        let imm8 = (insn >> 13) & 0xff;
        if ftype == 1 {
            reg_set_v(mem0, regs_ptr, rd, fmov_imm8_f64(imm8).to_bits() as u128);
        } else {
            reg_set_v(mem0, regs_ptr, rd, fmov_imm8_f32(imm8).to_bits() as u128);
        }
        return Ok(());
    }

    // FP compare: FCMP / FCMPE (bit 13..10 == 1000)
    if (insn & 0x0000_3c00) == 0x0000_2000 {
        let with_zero = ((insn >> 3) & 1) != 0;
        let nzcv = if ftype == 1 {
            let a = f64::from_bits(reg_get_v(mem0, regs_ptr, rn) as u64);
            let b = if with_zero { 0.0 } else { f64::from_bits(reg_get_v(mem0, regs_ptr, rm) as u64) };
            fp_cmp_nzcv(a, b)
        } else {
            let a = f32::from_bits(reg_get_v(mem0, regs_ptr, rn) as u32) as f64;
            let b = if with_zero { 0.0 } else { f32::from_bits(reg_get_v(mem0, regs_ptr, rm) as u32) as f64 };
            fp_cmp_nzcv(a, b)
        };
        reg_set_nzcv(mem0, regs_ptr, nzcv);
        return Ok(());
    }

    // FP conditional compare: FCCMP / FCCMPE (bit 11..10 == 01)
    if (insn & 0x0000_0c00) == 0x0000_0400 {
        let cond = (insn >> 12) & 0xf;
        let nzcv_imm = (insn & 0xf) << 28;
        if cond_holds(cond, reg_get_nzcv(mem0, regs_ptr)) {
            let nzcv = if ftype == 1 {
                fp_cmp_nzcv(
                    f64::from_bits(reg_get_v(mem0, regs_ptr, rn) as u64),
                    f64::from_bits(reg_get_v(mem0, regs_ptr, rm) as u64),
                )
            } else {
                fp_cmp_nzcv(
                    f32::from_bits(reg_get_v(mem0, regs_ptr, rn) as u32) as f64,
                    f32::from_bits(reg_get_v(mem0, regs_ptr, rm) as u32) as f64,
                )
            };
            reg_set_nzcv(mem0, regs_ptr, nzcv);
        } else {
            reg_set_nzcv(mem0, regs_ptr, nzcv_imm);
        }
        return Ok(());
    }

    // FP conditional select: FCSEL (bit 11..10 == 11)
    if (insn & 0x0000_0c00) == 0x0000_0c00 {
        let cond = (insn >> 12) & 0xf;
        let src = if cond_holds(cond, reg_get_nzcv(mem0, regs_ptr)) { rn } else { rm };
        let v = reg_get_v(mem0, regs_ptr, src);
        let out = if ftype == 1 { v & 0xffff_ffff_ffff_ffff } else { v & 0xffff_ffff };
        reg_set_v(mem0, regs_ptr, rd, out);
        return Ok(());
    }

    // FP 2-source (bit 11..10 == 10)
    if (insn & 0x0000_0c00) == 0x0000_0800 {
        let op = (insn >> 12) & 0xf;
        if ftype == 1 {
            let a = f64::from_bits(reg_get_v(mem0, regs_ptr, rn) as u64);
            let b = f64::from_bits(reg_get_v(mem0, regs_ptr, rm) as u64);
            let res = match op {
                0 => a * b,
                1 => a / b,
                2 => a + b,
                3 => a - b,
                4 | 6 => a.max(b),
                5 | 7 => a.min(b),
                8 => -(a * b),
                _ => bail!("unimplemented fp2 op={op} insn={insn:#010x}"),
            };
            reg_set_v(mem0, regs_ptr, rd, res.to_bits() as u128);
        } else {
            let a = f32::from_bits(reg_get_v(mem0, regs_ptr, rn) as u32);
            let b = f32::from_bits(reg_get_v(mem0, regs_ptr, rm) as u32);
            let res = match op {
                0 => a * b,
                1 => a / b,
                2 => a + b,
                3 => a - b,
                4 | 6 => a.max(b),
                5 | 7 => a.min(b),
                8 => -(a * b),
                _ => bail!("unimplemented fp2 op={op} insn={insn:#010x}"),
            };
            reg_set_v(mem0, regs_ptr, rd, res.to_bits() as u128);
        }
        return Ok(());
    }

    // FP 1-source (bit 14..10 == 10000)
    if (insn & 0x0000_7c00) == 0x0000_4000 {
        let op = (insn >> 15) & 0x3f;
        if op == 4 || op == 5 {
            // FCVT between f32 and f64
            if ftype == 0 && op == 5 {
                let a = f32::from_bits(reg_get_v(mem0, regs_ptr, rn) as u32);
                reg_set_v(mem0, regs_ptr, rd, (a as f64).to_bits() as u128);
            } else if ftype == 1 && op == 4 {
                let a = f64::from_bits(reg_get_v(mem0, regs_ptr, rn) as u64);
                reg_set_v(mem0, regs_ptr, rd, (a as f32).to_bits() as u128);
            } else {
                bail!("unimplemented fcvt ftype={ftype} op={op}");
            }
            return Ok(());
        }
        if ftype == 1 {
            let a = f64::from_bits(reg_get_v(mem0, regs_ptr, rn) as u64);
            let res = match op {
                0 => a,
                1 => a.abs(),
                2 => -a,
                3 => a.sqrt(),
                8 | 14 | 15 => a.round_ties_even(),
                9 => a.ceil(),
                10 => a.floor(),
                11 => a.trunc(),
                12 => a.round(),
                _ => bail!("unimplemented fp1 op={op} insn={insn:#010x}"),
            };
            reg_set_v(mem0, regs_ptr, rd, res.to_bits() as u128);
        } else {
            let a = f32::from_bits(reg_get_v(mem0, regs_ptr, rn) as u32);
            let res = match op {
                0 => a,
                1 => a.abs(),
                2 => -a,
                3 => a.sqrt(),
                8 | 14 | 15 => a.round_ties_even(),
                9 => a.ceil(),
                10 => a.floor(),
                11 => a.trunc(),
                12 => a.round(),
                _ => bail!("unimplemented fp1 op={op} insn={insn:#010x}"),
            };
            reg_set_v(mem0, regs_ptr, rd, res.to_bits() as u128);
        }
        return Ok(());
    }

    bail!("unimplemented scalar fp insn={insn:#010x}")
}

#[inline]
fn fp_cmp_nzcv(a: f64, b: f64) -> u32 {
    if a.is_nan() || b.is_nan() {
        0x3000_0000 // C=1, V=1
    } else if a == b {
        0x6000_0000 // Z=1, C=1
    } else if a < b {
        0x8000_0000 // N=1
    } else {
        0x2000_0000 // C=1
    }
}

#[inline]
fn fp_to_int(f: f64, sf: bool, signed: bool) -> u64 {
    if f.is_nan() {
        return 0;
    }
    if signed {
        if sf {
            if f >= (i64::MAX as f64) {
                i64::MAX as u64
            } else if f <= (i64::MIN as f64) {
                i64::MIN as u64
            } else {
                (f as i64) as u64
            }
        } else if f >= (i32::MAX as f64) {
            i32::MAX as u32 as u64
        } else if f <= (i32::MIN as f64) {
            i32::MIN as u32 as u64
        } else {
            (f as i32 as u32) as u64
        }
    } else if f <= 0.0 {
        0
    } else if sf {
        if f >= (u64::MAX as f64) { u64::MAX } else { f as u64 }
    } else if f >= (u32::MAX as f64) {
        u32::MAX as u64
    } else {
        (f as u32) as u64
    }
}

fn exec_advsimd(mem0: &mut [u8], regs_ptr: usize, insn: u32) -> Result<()> {
    let q = ((insn >> 30) & 1) != 0;
    let rd = (insn & 31) as usize;
    let rn = ((insn >> 5) & 31) as usize;
    let rm = ((insn >> 16) & 31) as usize;
    let lanes_bytes = if q { 16usize } else { 8usize };

    // AdvSIMD copy: DUP / INS / UMOV / SMOV (bit 28..21 == 01110_000, bit 10 == 1)
    if (insn & 0x1fe0_0400) == 0x0e00_0400 {
        let imm5 = (insn >> 16) & 0x1f;
        let imm4 = (insn >> 11) & 0xf;
        let op = ((insn >> 29) & 1) != 0;
        let esz_log = imm5.trailing_zeros().min(3);
        let esz = 1usize << esz_log;
        let idx = (imm5 >> (esz_log + 1)) as usize;

        if !op && imm4 == 0 {
            // DUP Vd.T, Vn.Ts[idx]
            let src = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
            let mut dst = [0u8; 16];
            for i in (0..lanes_bytes).step_by(esz) {
                dst[i..i + esz].copy_from_slice(&src[idx * esz..(idx + 1) * esz]);
            }
            reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(dst));
            return Ok(());
        }
        if !op && imm4 == 1 {
            // DUP Vd.T, Rn
            let val = reg_get_x(mem0, regs_ptr, rn).to_le_bytes();
            let mut dst = [0u8; 16];
            for i in (0..lanes_bytes).step_by(esz) {
                dst[i..i + esz].copy_from_slice(&val[0..esz]);
            }
            reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(dst));
            return Ok(());
        }
        if !op && imm4 == 3 {
            // INS Vd.Ts[idx], Rn
            let mut dst = reg_get_v(mem0, regs_ptr, rd).to_le_bytes();
            let val = reg_get_x(mem0, regs_ptr, rn).to_le_bytes();
            dst[idx * esz..(idx + 1) * esz].copy_from_slice(&val[0..esz]);
            reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(dst));
            return Ok(());
        }
        if !op && (imm4 == 5 || imm4 == 7) {
            // SMOV (5) / UMOV (7)
            let src = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
            let raw = match esz {
                1 => src[idx] as u64,
                2 => u16::from_le_bytes(src[idx * 2..idx * 2 + 2].try_into().unwrap()) as u64,
                4 => u32::from_le_bytes(src[idx * 4..idx * 4 + 4].try_into().unwrap()) as u64,
                _ => u64::from_le_bytes(src[idx * 8..idx * 8 + 8].try_into().unwrap()),
            };
            let v = if imm4 == 5 {
                sext(raw, (esz * 8) as u32) as u64
            } else {
                raw
            };
            set_xd(mem0, regs_ptr, q, rd, v);
            return Ok(());
        }
        if op {
            // INS Vd.Ts[dst_idx], Vn.Ts[src_idx]
            let src_idx = (imm4 >> esz_log) as usize;
            let src = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
            let mut dst = reg_get_v(mem0, regs_ptr, rd).to_le_bytes();
            dst[idx * esz..(idx + 1) * esz].copy_from_slice(&src[src_idx * esz..(src_idx + 1) * esz]);
            reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(dst));
            return Ok(());
        }
    }

    // AdvSIMD modified immediate: MOVI / MVNI / ORR / BIC / FMOV
    if (insn & 0x1ff8_0400) == 0x0f00_0400 {
        let op = ((insn >> 29) & 1) != 0;
        let cmode = (insn >> 12) & 0xf;
        let abc = (insn >> 16) & 7;
        let defgh = (insn >> 5) & 0x1f;
        let imm8 = ((abc << 5) | defgh) as u8;
        let cur_d = reg_get_v(mem0, regs_ptr, rd);
        let mask128 = if q { u128::MAX } else { u64::MAX as u128 };
        let expand64 = |v64: u64| -> u128 {
            if q { ((v64 as u128) << 64) | (v64 as u128) } else { v64 as u128 }
        };
        let res: u128 = match (op, cmode) {
            (false, 0) | (false, 2) | (false, 4) | (false, 6) => {
                let w = (imm8 as u32) << ((cmode >> 1) * 8);
                expand64(((w as u64) << 32) | (w as u64))
            }
            (false, 1) | (false, 3) | (false, 5) | (false, 7) => {
                let w = (imm8 as u32) << ((cmode >> 1) * 8);
                (cur_d | expand64(((w as u64) << 32) | (w as u64))) & mask128 // ORR 2S/4S
            }
            (false, 8) | (false, 10) => {
                let h = ((imm8 as u16) << (if cmode == 10 { 8 } else { 0 })) as u64;
                expand64(h | (h << 16) | (h << 32) | (h << 48))
            }
            (false, 9) | (false, 11) => {
                let h = ((imm8 as u16) << (if cmode == 11 { 8 } else { 0 })) as u64;
                (cur_d | expand64(h | (h << 16) | (h << 32) | (h << 48))) & mask128 // ORR 4H/8H
            }
            (false, 12) | (false, 13) => {
                let sh = if cmode == 12 { 8 } else { 16 };
                let w = ((imm8 as u32) << sh) | ((1u32 << sh) - 1);
                expand64(((w as u64) << 32) | (w as u64))
            }
            (false, 14) => expand64(u64::from_le_bytes([imm8; 8])),
            (false, 15) => {
                let w = fmov_imm8_f32(imm8 as u32).to_bits();
                expand64(((w as u64) << 32) | (w as u64))
            }
            (true, 0) | (true, 2) | (true, 4) | (true, 6) => {
                let w = !((imm8 as u32) << ((cmode >> 1) * 8));
                expand64(((w as u64) << 32) | (w as u64))
            }
            (true, 1) | (true, 3) | (true, 5) | (true, 7) => {
                let w = (imm8 as u32) << ((cmode >> 1) * 8);
                (cur_d & !expand64(((w as u64) << 32) | (w as u64))) & mask128 // BIC 2S/4S
            }
            (true, 8) | (true, 10) => {
                let h = (!((imm8 as u16) << (if cmode == 10 { 8 } else { 0 }))) as u64;
                expand64(h | (h << 16) | (h << 32) | (h << 48)) // MVNI 4H/8H
            }
            (true, 9) | (true, 11) => {
                let h = ((imm8 as u16) << (if cmode == 11 { 8 } else { 0 })) as u64;
                (cur_d & !expand64(h | (h << 16) | (h << 32) | (h << 48))) & mask128 // BIC 4H/8H
            }
            (true, 12) | (true, 13) => {
                let sh = if cmode == 12 { 8 } else { 16 };
                let w = !(((imm8 as u32) << sh) | ((1u32 << sh) - 1));
                expand64(((w as u64) << 32) | (w as u64))
            }
            (true, 14) => {
                let mut v = 0u64;
                for b in 0..8 {
                    if ((imm8 >> b) & 1) != 0 {
                        v |= 0xffu64 << (b * 8);
                    }
                }
                expand64(v)
            }
            (true, 15) => expand64(fmov_imm8_f64(imm8 as u32).to_bits()),
            _ => bail!("unimplemented SIMD MOVI op={op} cmode={cmode} insn={insn:#010x}"),
        };
        reg_set_v(mem0, regs_ptr, rd, res);
        return Ok(());
    }

    // AdvSIMD shift by immediate (bit 28..23 = 011110, immh != 0, bit 10 = 1)
    if (insn & 0x1f80_0400) == 0x0f00_0400 {
        let u = ((insn >> 29) & 1) != 0;
        let immh = (insn >> 19) & 0xf;
        let immb = (insn >> 16) & 7;
        let opcode = (insn >> 11) & 0x1f;
        if immh != 0 {
            let esz_log = 31 - immh.leading_zeros();
            let esz = 1usize << esz_log;
            let ebits = (esz * 8) as u32;
            let immh_immb = (immh << 3) | immb;
            let ab = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
            let mut ob = [0u8; 16];
            for i in (0..lanes_bytes).step_by(esz) {
                let va = u64_from_slice(&ab[i..i + esz]);
                let r = match (u, opcode) {
                    (false, 0x0a) => {
                        // SHL
                        let sh = immh_immb - ebits;
                        va.wrapping_shl(sh)
                    }
                    (true, 0x00) => {
                        // USHR
                        let sh = 2 * ebits - immh_immb;
                        if sh >= ebits { 0 } else { va >> sh }
                    }
                    (false, 0x00) => {
                        // SSHR
                        let sh = 2 * ebits - immh_immb;
                        let sa = sext(va, ebits);
                        (if sh >= ebits { sa >> 63 } else { sa >> sh }) as u64
                    }
                    (true, 0x08) => {
                        // SRI
                        let sh = 2 * ebits - immh_immb;
                        let cur = u64_from_slice(&reg_get_v(mem0, regs_ptr, rd).to_le_bytes()[i..i + esz]);
                        let keep_mask = if sh >= ebits { u64::MAX } else { !((1u64 << (ebits - sh)) - 1) };
                        let ins = if sh >= ebits { 0 } else { va >> sh };
                        (cur & keep_mask) | ins
                    }
                    (true, 0x0a) => {
                        // SLI
                        let sh = immh_immb - ebits;
                        let cur = u64_from_slice(&reg_get_v(mem0, regs_ptr, rd).to_le_bytes()[i..i + esz]);
                        let keep_mask = if sh == 0 { 0 } else { (1u64 << sh) - 1 };
                        (cur & keep_mask) | va.wrapping_shl(sh)
                    }
                    (false, 0x10) => {
                        // SHRN / SHRN2 (narrowing right shift)
                        let sh = 2 * ebits - immh_immb;
                        let mut out_b = if q { reg_get_v(mem0, regs_ptr, rd).to_le_bytes() } else { [0u8; 16] };
                        let dst_off = if q { 8 } else { 0 };
                        let src_esz = esz * 2;
                        let n_elems = 8 / esz;
                        for k in 0..n_elems {
                            let v = u64_from_slice(&ab[k * src_esz..(k + 1) * src_esz]);
                            let r = v >> sh;
                            out_b[dst_off + k * esz..dst_off + (k + 1) * esz].copy_from_slice(&r.to_le_bytes()[0..esz]);
                        }
                        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(out_b));
                        return Ok(());
                    }
                    (false, 0x14) | (true, 0x14) => {
                        // SSHLL / SSHLL2 / USHLL / USHLL2 (including SXTL / UXTL when sh == 0)
                        let sh = immh_immb - ebits;
                        let src_off = if q { 8 } else { 0 };
                        let dst_esz = esz * 2;
                        let n_elems = 8 / esz;
                        let mut out_b = [0u8; 16];
                        for k in 0..n_elems {
                            let raw = u64_from_slice(&ab[src_off + k * esz..src_off + (k + 1) * esz]);
                            let ext = if !u { sext(raw, ebits) as u64 } else { raw };
                            let r = ext.wrapping_shl(sh);
                            out_b[k * dst_esz..(k + 1) * dst_esz].copy_from_slice(&r.to_le_bytes()[0..dst_esz]);
                        }
                        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(out_b));
                        return Ok(());
                    }
                    _ => bail!("unimplemented SIMD shift-imm u={u} op={opcode:#x} insn={insn:#010x}"),
                };
                ob[i..i + esz].copy_from_slice(&r.to_le_bytes()[0..esz]);
            }
            reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
            return Ok(());
        }
    }

    // AdvSIMD vector x indexed element (bit 28..24 = 01111, bit 10 = 0): FMUL/FMLA/FMLS/MUL/MLA/MLS
    if (insn & 0x1f00_0400) == 0x0f00_0000 {
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let l = (insn >> 21) & 1;
        let m = (insn >> 20) & 1;
        let rm_lo = ((insn >> 16) & 0xf) as usize;
        let opcode = (insn >> 12) & 0xf;
        let h = (insn >> 11) & 1;
        let ab = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
        let db = reg_get_v(mem0, regs_ptr, rd).to_le_bytes();
        let mut ob = [0u8; 16];
        // FP indexed element: opcode = 9 (FMUL), 1 (FMLA), 5 (FMLS)
        if !u && (opcode == 9 || opcode == 1 || opcode == 5) {
            let rm_idx = ((m as usize) << 4) | rm_lo;
            let bb = reg_get_v(mem0, regs_ptr, rm_idx).to_le_bytes();
            let is_f64 = (size & 1) != 0;
            if is_f64 {
                let lane = h as usize;
                let fb = f64::from_bits(u64_from_slice(&bb[lane * 8..lane * 8 + 8]));
                for i in (0..lanes_bytes).step_by(8) {
                    let fa = f64::from_bits(u64_from_slice(&ab[i..i + 8]));
                    let fd = f64::from_bits(u64_from_slice(&db[i..i + 8]));
                    let fr = match opcode {
                        9 => fa * fb,
                        1 => fa.mul_add(fb, fd),
                        _ => (-fa).mul_add(fb, fd),
                    };
                    ob[i..i + 8].copy_from_slice(&fr.to_bits().to_le_bytes());
                }
            } else {
                let lane = ((h << 1) | l) as usize;
                let fb = f32::from_bits(u64_from_slice(&bb[lane * 4..lane * 4 + 4]) as u32);
                for i in (0..lanes_bytes).step_by(4) {
                    let fa = f32::from_bits(u64_from_slice(&ab[i..i + 4]) as u32);
                    let fd = f32::from_bits(u64_from_slice(&db[i..i + 4]) as u32);
                    let fr = match opcode {
                        9 => fa * fb,
                        1 => fa.mul_add(fb, fd),
                        _ => (-fa).mul_add(fb, fd),
                    };
                    ob[i..i + 4].copy_from_slice(&fr.to_bits().to_le_bytes());
                }
            }
            reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
            return Ok(());
        }
        // Integer MUL (op=8), MLA (op=0), MLS (op=4) by element
        if opcode == 8 || opcode == 0 || opcode == 4 {
            let esz = 1usize << size;
            let (rm_idx, lane) = if size == 1 {
                (rm_lo, ((h << 2) | (l << 1) | m) as usize)
            } else {
                (((m as usize) << 4) | rm_lo, ((h << 1) | l) as usize)
            };
            let bb = reg_get_v(mem0, regs_ptr, rm_idx).to_le_bytes();
            let vb = u64_from_slice(&bb[lane * esz..(lane + 1) * esz]);
            for i in (0..lanes_bytes).step_by(esz) {
                let va = u64_from_slice(&ab[i..i + esz]);
                let vd = u64_from_slice(&db[i..i + esz]);
                let r = match opcode {
                    8 => va.wrapping_mul(vb),
                    0 => vd.wrapping_add(va.wrapping_mul(vb)),
                    _ => vd.wrapping_sub(va.wrapping_mul(vb)),
                };
                ob[i..i + esz].copy_from_slice(&r.to_le_bytes()[0..esz]);
            }
            reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
            return Ok(());
        }
    }

    // AdvSIMD permute: UZP1 / TRN1 / ZIP1 / UZP2 / TRN2 / ZIP2 (0x0e00_0800)
    if (insn & 0xbf20_8c00) == 0x0e00_0800 {
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 12) & 7;
        let esz = 1usize << size;
        let elems = lanes_bytes / esz;
        let ab = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
        let bb = reg_get_v(mem0, regs_ptr, rm).to_le_bytes();
        let mut ob = [0u8; 16];
        match opcode {
            1 => {
                // UZP1
                let half = elems / 2;
                for i in 0..half {
                    ob[i * esz..(i + 1) * esz].copy_from_slice(&ab[(2 * i) * esz..(2 * i + 1) * esz]);
                    ob[(half + i) * esz..(half + i + 1) * esz].copy_from_slice(&bb[(2 * i) * esz..(2 * i + 1) * esz]);
                }
            }
            5 => {
                // UZP2
                let half = elems / 2;
                for i in 0..half {
                    ob[i * esz..(i + 1) * esz].copy_from_slice(&ab[(2 * i + 1) * esz..(2 * i + 2) * esz]);
                    ob[(half + i) * esz..(half + i + 1) * esz].copy_from_slice(&bb[(2 * i + 1) * esz..(2 * i + 2) * esz]);
                }
            }
            2 => {
                // TRN1
                for i in (0..elems).step_by(2) {
                    ob[i * esz..(i + 1) * esz].copy_from_slice(&ab[i * esz..(i + 1) * esz]);
                    ob[(i + 1) * esz..(i + 2) * esz].copy_from_slice(&bb[i * esz..(i + 1) * esz]);
                }
            }
            6 => {
                // TRN2
                for i in (0..elems).step_by(2) {
                    ob[i * esz..(i + 1) * esz].copy_from_slice(&ab[(i + 1) * esz..(i + 2) * esz]);
                    ob[(i + 1) * esz..(i + 2) * esz].copy_from_slice(&bb[(i + 1) * esz..(i + 2) * esz]);
                }
            }
            3 => {
                // ZIP1
                let half = elems / 2;
                for i in 0..half {
                    ob[(2 * i) * esz..(2 * i + 1) * esz].copy_from_slice(&ab[i * esz..(i + 1) * esz]);
                    ob[(2 * i + 1) * esz..(2 * i + 2) * esz].copy_from_slice(&bb[i * esz..(i + 1) * esz]);
                }
            }
            7 => {
                // ZIP2
                let half = elems / 2;
                for i in 0..half {
                    ob[(2 * i) * esz..(2 * i + 1) * esz].copy_from_slice(&ab[(half + i) * esz..(half + i + 1) * esz]);
                    ob[(2 * i + 1) * esz..(2 * i + 2) * esz].copy_from_slice(&bb[(half + i) * esz..(half + i + 1) * esz]);
                }
            }
            _ => bail!("unimplemented SIMD permute opcode={opcode} insn={insn:#010x}"),
        }
        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
        return Ok(());
    }

    // AdvSIMD three different: SADDL/UADDL/SADDW/UADDW/SSUBL/USUBL/SSUBW/USUBW/SMULL/UMULL/SMLAL/UMLAL
    if (insn & 0x1f20_0c00) == 0x0e20_0000 {
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 12) & 0xf;
        let esz = 1usize << size;
        let dst_esz = esz * 2;
        let ebits = (esz * 8) as u32;
        let n_elems = 8 / esz;
        let src_off = if q { 8 } else { 0 };
        let ab = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
        let bb = reg_get_v(mem0, regs_ptr, rm).to_le_bytes();
        let db = reg_get_v(mem0, regs_ptr, rd).to_le_bytes();
        let mut ob = [0u8; 16];
        let ext = |raw: u64| -> u64 { if u { raw } else { sext(raw, ebits) as u64 } };
        for k in 0..n_elems {
            let r = match opcode {
                0x0 => {
                    // SADDL / UADDL
                    let a = ext(u64_from_slice(&ab[src_off + k * esz..src_off + (k + 1) * esz]));
                    let b = ext(u64_from_slice(&bb[src_off + k * esz..src_off + (k + 1) * esz]));
                    a.wrapping_add(b)
                }
                0x1 => {
                    // SADDW / UADDW (wide Rn + narrow Rm)
                    let a = u64_from_slice(&ab[k * dst_esz..(k + 1) * dst_esz]);
                    let b = ext(u64_from_slice(&bb[src_off + k * esz..src_off + (k + 1) * esz]));
                    a.wrapping_add(b)
                }
                0x2 => {
                    // SSUBL / USUBL
                    let a = ext(u64_from_slice(&ab[src_off + k * esz..src_off + (k + 1) * esz]));
                    let b = ext(u64_from_slice(&bb[src_off + k * esz..src_off + (k + 1) * esz]));
                    a.wrapping_sub(b)
                }
                0x3 => {
                    // SSUBW / USUBW
                    let a = u64_from_slice(&ab[k * dst_esz..(k + 1) * dst_esz]);
                    let b = ext(u64_from_slice(&bb[src_off + k * esz..src_off + (k + 1) * esz]));
                    a.wrapping_sub(b)
                }
                0x8 => {
                    // SMLAL / UMLAL
                    let d = u64_from_slice(&db[k * dst_esz..(k + 1) * dst_esz]);
                    let a = ext(u64_from_slice(&ab[src_off + k * esz..src_off + (k + 1) * esz]));
                    let b = ext(u64_from_slice(&bb[src_off + k * esz..src_off + (k + 1) * esz]));
                    d.wrapping_add(a.wrapping_mul(b))
                }
                0xa => {
                    // SMLSL / UMLSL
                    let d = u64_from_slice(&db[k * dst_esz..(k + 1) * dst_esz]);
                    let a = ext(u64_from_slice(&ab[src_off + k * esz..src_off + (k + 1) * esz]));
                    let b = ext(u64_from_slice(&bb[src_off + k * esz..src_off + (k + 1) * esz]));
                    d.wrapping_sub(a.wrapping_mul(b))
                }
                0xc => {
                    // SMULL / UMULL
                    let a = ext(u64_from_slice(&ab[src_off + k * esz..src_off + (k + 1) * esz]));
                    let b = ext(u64_from_slice(&bb[src_off + k * esz..src_off + (k + 1) * esz]));
                    a.wrapping_mul(b)
                }
                _ => bail!("unimplemented SIMD 3-diff u={u} op={opcode:#x} insn={insn:#010x}"),
            };
            ob[k * dst_esz..(k + 1) * dst_esz].copy_from_slice(&r.to_le_bytes()[0..dst_esz]);
        }
        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
        return Ok(());
    }

    // AdvSIMD three same (bit 28..24 = 01110, bit 21 = 1, bit 10 = 1)
    if (insn & 0x1f20_0400) == 0x0e20_0400 {
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 11) & 0x1f;
        let a = reg_get_v(mem0, regs_ptr, rn);
        let b = reg_get_v(mem0, regs_ptr, rm);
        let d = reg_get_v(mem0, regs_ptr, rd);
        let mask128 = if q { u128::MAX } else { u64::MAX as u128 };

        // Bitwise ops: opcode == 3
        if opcode == 3 {
            let res = match (u, size) {
                (false, 0) => a & b,                 // AND
                (false, 1) => a & !b,                // BIC
                (false, 2) => a | b,                 // ORR / MOV
                (false, 3) => a | !b,                // ORN
                (true, 0) => a ^ b,                  // EOR
                (true, 1) => (a & d) | (b & !d),     // BSL
                (true, 2) => (a & b) | (d & !b),     // BIT
                _ => (d & b) | (a & !b),             // BIF
            };
            reg_set_v(mem0, regs_ptr, rd, res & mask128);
            return Ok(());
        }

        // Vector FP three-same: FADD (u=0,op=26), FSUB (u=0,op=26,sz>=2), FMUL (u=1,op=27), FDIV (u=1,op=31), FMLA (u=0,op=25)
        if opcode == 25 || opcode == 26 || opcode == 27 || opcode == 31 {
            let is_f64 = (size & 1) != 0;
            let sz_hi = (size >> 1) != 0;
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            let db = d.to_le_bytes();
            let mut ob = [0u8; 16];
            if is_f64 {
                for i in (0..lanes_bytes).step_by(8) {
                    let fa = f64::from_bits(u64_from_slice(&ab[i..i + 8]));
                    let fb = f64::from_bits(u64_from_slice(&bb[i..i + 8]));
                    let fd = f64::from_bits(u64_from_slice(&db[i..i + 8]));
                    let fr = match (u, sz_hi, opcode) {
                        (false, false, 26) => fa + fb,
                        (false, true, 26) => fa - fb,
                        (true, false, 27) => fa * fb,
                        (true, false, 31) => fa / fb,
                        (false, false, 25) => fa.mul_add(fb, fd),
                        (false, true, 25) => (-fa).mul_add(fb, fd),
                        _ => bail!("unimplemented SIMD FP3 f64 u={u} sz={size} op={opcode} insn={insn:#010x}"),
                    };
                    ob[i..i + 8].copy_from_slice(&fr.to_bits().to_le_bytes());
                }
            } else {
                for i in (0..lanes_bytes).step_by(4) {
                    let fa = f32::from_bits(u64_from_slice(&ab[i..i + 4]) as u32);
                    let fb = f32::from_bits(u64_from_slice(&bb[i..i + 4]) as u32);
                    let fd = f32::from_bits(u64_from_slice(&db[i..i + 4]) as u32);
                    let fr = match (u, sz_hi, opcode) {
                        (false, false, 26) => fa + fb,
                        (false, true, 26) => fa - fb,
                        (true, false, 27) => fa * fb,
                        (true, false, 31) => fa / fb,
                        (false, false, 25) => fa.mul_add(fb, fd),
                        (false, true, 25) => (-fa).mul_add(fb, fd),
                        _ => bail!("unimplemented SIMD FP3 f32 u={u} sz={size} op={opcode} insn={insn:#010x}"),
                    };
                    ob[i..i + 4].copy_from_slice(&fr.to_bits().to_le_bytes());
                }
            }
            reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
            return Ok(());
        }

        // Integer lane-wise three-same
        let ab = a.to_le_bytes();
        let bb = b.to_le_bytes();
        let db = d.to_le_bytes();
        let mut ob = [0u8; 16];
        let esz = 1usize << size;
        let ebits = (esz * 8) as u32;
        for i in (0..lanes_bytes).step_by(esz) {
            let va = u64_from_slice(&ab[i..i + esz]);
            let vb = u64_from_slice(&bb[i..i + esz]);
            let vd = u64_from_slice(&db[i..i + esz]);
            let r = match (u, opcode) {
                (false, 16) => va.wrapping_add(vb),                                          // ADD
                (true, 16) => va.wrapping_sub(vb),                                           // SUB
                (true, 17) => if va == vb { u64::MAX } else { 0 },                           // CMEQ
                (false, 17) => if (va & vb) != 0 { u64::MAX } else { 0 },                    // CMTST
                (false, 6) => if sext(va, ebits) > sext(vb, ebits) { u64::MAX } else { 0 },  // CMGT
                (false, 7) => if sext(va, ebits) >= sext(vb, ebits) { u64::MAX } else { 0 }, // CMGE
                (true, 6) => if va > vb { u64::MAX } else { 0 },                             // CMHI
                (true, 7) => if va >= vb { u64::MAX } else { 0 },                            // CMHS
                (false, 12) => sext(va, ebits).max(sext(vb, ebits)) as u64,                  // SMAX
                (false, 13) => sext(va, ebits).min(sext(vb, ebits)) as u64,                  // SMIN
                (true, 12) => va.max(vb),                                                    // UMAX
                (true, 13) => va.min(vb),                                                    // UMIN
                (false, 19) => va.wrapping_mul(vb),                                          // MUL
                (false, 18) => vd.wrapping_add(va.wrapping_mul(vb)),                         // MLA
                (true, 18) => vd.wrapping_sub(va.wrapping_mul(vb)),                          // MLS
                (true, 8) => {
                    // USHL
                    let sh = (vb as u8) as i8;
                    if sh >= 0 {
                        if (sh as u32) >= ebits { 0 } else { va.wrapping_shl(sh as u32) }
                    } else {
                        let rsh = (-sh) as u32;
                        if rsh >= ebits { 0 } else { va >> rsh }
                    }
                }
                (false, 8) => {
                    // SSHL
                    let sh = (vb as u8) as i8;
                    let sa = sext(va, ebits);
                    if sh >= 0 {
                        if (sh as u32) >= ebits { 0 } else { va.wrapping_shl(sh as u32) }
                    } else {
                        let rsh = (-sh) as u32;
                        (if rsh >= ebits { sa >> 63 } else { sa >> rsh }) as u64
                    }
                }
                (false, 23) => {
                    // ADDP (pairwise)
                    let elem_idx = i / esz;
                    let half = (lanes_bytes / esz) / 2;
                    let (src, idx2) = if elem_idx < half { (&ab, elem_idx * 2) } else { (&bb, (elem_idx - half) * 2) };
                    let x = u64_from_slice(&src[idx2 * esz..(idx2 + 1) * esz]);
                    let y = u64_from_slice(&src[(idx2 + 1) * esz..(idx2 + 2) * esz]);
                    x.wrapping_add(y)
                }
                _ => bail!("unimplemented SIMD 3-same u={u} op={opcode} insn={insn:#010x}"),
            };
            ob[i..i + esz].copy_from_slice(&r.to_le_bytes()[0..esz]);
        }
        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
        return Ok(());
    }

    // AdvSIMD across lanes: UMINV / UMAXV / ADDV (0x0e30_0800)
    if (insn & 0x1f3e_0c00) == 0x0e30_0800 {
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 12) & 0x1f;
        let ab = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
        let esz = 1usize << size;
        let mut acc: u64 = match (u, opcode) {
            (true, 0x1a) => u64::MAX, // UMINV
            (true, 0x0a) => 0,        // UMAXV
            (false, 0x1b) => 0,       // ADDV
            _ => bail!("unimplemented SIMD across-lanes u={u} op={opcode:#x}"),
        };
        for i in (0..lanes_bytes).step_by(esz) {
            let v = u64_from_slice(&ab[i..i + esz]);
            acc = match (u, opcode) {
                (true, 0x1a) => acc.min(v),
                (true, 0x0a) => acc.max(v),
                (false, 0x1b) => acc.wrapping_add(v),
                _ => unreachable!(),
            };
        }
        let mask = if esz == 8 { u64::MAX } else { (1u64 << (esz * 8)) - 1 };
        reg_set_v(mem0, regs_ptr, rd, (acc & mask) as u128);
        return Ok(());
    }

    // AdvSIMD EXT (0x2e00_0000)
    if (insn & 0xbf20_8400) == 0x2e00_0000 {
        let imm4 = ((insn >> 11) & 0xf) as usize;
        let a = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
        let b = reg_get_v(mem0, regs_ptr, rm).to_le_bytes();
        let mut concat = [0u8; 32];
        concat[0..lanes_bytes].copy_from_slice(&a[0..lanes_bytes]);
        concat[lanes_bytes..lanes_bytes * 2].copy_from_slice(&b[0..lanes_bytes]);
        let mut out = [0u8; 16];
        out[0..lanes_bytes].copy_from_slice(&concat[imm4..imm4 + lanes_bytes]);
        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(out));
        return Ok(());
    }

    // AdvSIMD TBL / TBX (0x0e00_0000, bit 29=0, bit 23..21=000, bit 15=0, bit 11..10=00)
    if (insn & 0x3fe0_8c00) == 0x0e00_0000 {
        let len = (((insn >> 13) & 3) + 1) as usize;
        let is_tbx = ((insn >> 12) & 1) != 0;
        let mut tbl = [0u8; 64];
        for r in 0..len {
            tbl[r * 16..(r + 1) * 16].copy_from_slice(&reg_get_v(mem0, regs_ptr, (rn + r) & 31).to_le_bytes());
        }
        let idxs = reg_get_v(mem0, regs_ptr, rm).to_le_bytes();
        let mut ob = if is_tbx { reg_get_v(mem0, regs_ptr, rd).to_le_bytes() } else { [0u8; 16] };
        if !q {
            for k in 8..16 {
                ob[k] = 0;
            }
        }
        let limit = len * 16;
        for i in 0..lanes_bytes {
            let idx = idxs[i] as usize;
            if idx < limit {
                ob[i] = tbl[idx];
            } else if !is_tbx {
                ob[i] = 0;
            }
        }
        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
        return Ok(());
    }

    // AdvSIMD two-reg misc: CMEQ #0, NOT/MVN, CNT, REV64, REV32, REV16, ABS, NEG, XTN/XTN2, SHLL
    if (insn & 0x1f3e_0c00) == 0x0e20_0800 {
        let u = ((insn >> 29) & 1) != 0;
        let size = (insn >> 22) & 3;
        let opcode = (insn >> 12) & 0x1f;
        let a = reg_get_v(mem0, regs_ptr, rn);
        let ab = a.to_le_bytes();
        let mut ob = [0u8; 16];
        let mask128 = if q { u128::MAX } else { u64::MAX as u128 };
        let esz = 1usize << size;
        let ebits = (esz * 8) as u32;
        match (u, opcode) {
            (false, 0) => {
                // REV64
                for blk in (0..lanes_bytes).step_by(8) {
                    let n_e = 8 / esz;
                    for k in 0..n_e {
                        ob[blk + k * esz..blk + (k + 1) * esz]
                            .copy_from_slice(&ab[blk + (n_e - 1 - k) * esz..blk + (n_e - k) * esz]);
                    }
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            (true, 0) => {
                // REV32
                for blk in (0..lanes_bytes).step_by(4) {
                    let n_e = 4 / esz;
                    for k in 0..n_e {
                        ob[blk + k * esz..blk + (k + 1) * esz]
                            .copy_from_slice(&ab[blk + (n_e - 1 - k) * esz..blk + (n_e - k) * esz]);
                    }
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            (false, 1) => {
                // REV16
                for blk in (0..lanes_bytes).step_by(2) {
                    ob[blk] = ab[blk + 1];
                    ob[blk + 1] = ab[blk];
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            (true, 5) => {
                // NOT / MVN
                reg_set_v(mem0, regs_ptr, rd, (!a) & mask128);
                return Ok(());
            }
            (false, 5) => {
                // CNT (popcount per byte)
                for i in 0..lanes_bytes {
                    ob[i] = ab[i].count_ones() as u8;
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            (false, 9) | (false, 8) | (true, 8) | (true, 9) | (false, 10) => {
                // CMEQ #0 (0,9), CMGT #0 (0,8), CMGE #0 (1,8), CMLE #0 (1,9), CMLT #0 (0,10)
                for i in (0..lanes_bytes).step_by(esz) {
                    let s = sext(u64_from_slice(&ab[i..i + esz]), ebits);
                    let cond = match (u, opcode) {
                        (false, 9) => s == 0,
                        (false, 8) => s > 0,
                        (true, 8) => s >= 0,
                        (true, 9) => s <= 0,
                        (false, 10) => s < 0,
                        _ => unreachable!(),
                    };
                    let r = if cond { u64::MAX } else { 0 };
                    ob[i..i + esz].copy_from_slice(&r.to_le_bytes()[0..esz]);
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            (false, 11) | (true, 11) => {
                // ABS (0,11) / NEG (1,11)
                for i in (0..lanes_bytes).step_by(esz) {
                    let s = sext(u64_from_slice(&ab[i..i + esz]), ebits);
                    let r = if !u { s.wrapping_abs() as u64 } else { s.wrapping_neg() as u64 };
                    ob[i..i + esz].copy_from_slice(&r.to_le_bytes()[0..esz]);
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            (false, 18) => {
                // XTN / XTN2
                let mut out_b = if q { reg_get_v(mem0, regs_ptr, rd).to_le_bytes() } else { [0u8; 16] };
                let dst_off = if q { 8 } else { 0 };
                let src_esz = esz * 2;
                let n_elems = 8 / esz;
                for k in 0..n_elems {
                    out_b[dst_off + k * esz..dst_off + (k + 1) * esz]
                        .copy_from_slice(&ab[k * src_esz..k * src_esz + esz]);
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(out_b));
                return Ok(());
            }
            (true, 19) => {
                // SHLL / SHLL2
                let src_off = if q { 8 } else { 0 };
                let dst_esz = esz * 2;
                let n_elems = 8 / esz;
                for k in 0..n_elems {
                    let v = u64_from_slice(&ab[src_off + k * esz..src_off + (k + 1) * esz]);
                    let r = v.wrapping_shl(ebits);
                    ob[k * dst_esz..(k + 1) * dst_esz].copy_from_slice(&r.to_le_bytes()[0..dst_esz]);
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            (_, 29) => {
                // SCVTF (u=0) / UCVTF (u=1) vector
                let is_f64 = (size & 1) != 0;
                if is_f64 {
                    for i in (0..lanes_bytes).step_by(8) {
                        let raw = u64_from_slice(&ab[i..i + 8]);
                        let f = if !u { (raw as i64) as f64 } else { raw as f64 };
                        ob[i..i + 8].copy_from_slice(&f.to_bits().to_le_bytes());
                    }
                } else {
                    for i in (0..lanes_bytes).step_by(4) {
                        let raw = u64_from_slice(&ab[i..i + 4]) as u32;
                        let f = if !u { (raw as i32) as f32 } else { raw as f32 };
                        ob[i..i + 4].copy_from_slice(&f.to_bits().to_le_bytes());
                    }
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            (_, 27) if (size & 2) != 0 => {
                // FCVTZS (u=0) / FCVTZU (u=1) vector
                let is_f64 = (size & 1) != 0;
                if is_f64 {
                    for i in (0..lanes_bytes).step_by(8) {
                        let f = f64::from_bits(u64_from_slice(&ab[i..i + 8]));
                        let r = fp_to_int(f.trunc(), true, !u);
                        ob[i..i + 8].copy_from_slice(&r.to_le_bytes());
                    }
                } else {
                    for i in (0..lanes_bytes).step_by(4) {
                        let f = f32::from_bits(u64_from_slice(&ab[i..i + 4]) as u32) as f64;
                        let r = fp_to_int(f.trunc(), false, !u) as u32;
                        ob[i..i + 4].copy_from_slice(&r.to_le_bytes());
                    }
                }
                reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(ob));
                return Ok(());
            }
            _ => {}
        }
    }

    // AdvSIMD DotProd vector: SDOT/UDOT Vd.{2S,4S}, Vn.{8B,16B}, Vm.{8B,16B}
    // 0 Q U 01110 10 0 Rm 100101 Rn Rd
    if (insn & 0x9fe0_fc00) == 0x0e80_9400 {
        let u = ((insn >> 29) & 1) != 0;
        let a = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
        let b = reg_get_v(mem0, regs_ptr, rm).to_le_bytes();
        let d = reg_get_v(mem0, regs_ptr, rd).to_le_bytes();
        let mut out = [0u8; 16];
        let elems = if q { 4 } else { 2 };
        for i in 0..elems {
            let mut acc = u32::from_le_bytes([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]);
            for k in 0..4 {
                let prod = if u {
                    (a[i * 4 + k] as u32).wrapping_mul(b[i * 4 + k] as u32)
                } else {
                    ((a[i * 4 + k] as i8 as i32).wrapping_mul(b[i * 4 + k] as i8 as i32)) as u32
                };
                acc = acc.wrapping_add(prod);
            }
            out[i * 4..i * 4 + 4].copy_from_slice(&acc.to_le_bytes());
        }
        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(out));
        return Ok(());
    }

    // AdvSIMD DotProd by-element: SDOT/UDOT Vd.{2S,4S}, Vn.{8B,16B}, Vm.4B[index]
    // 0 Q U 01111 10 L M Rm(3:0) 1110 H 0 Rn Rd
    if (insn & 0x9fc0_f400) == 0x0f80_e000 {
        let u = ((insn >> 29) & 1) != 0;
        let l = (insn >> 21) & 1;
        let m = (insn >> 20) & 1;
        let h = (insn >> 11) & 1;
        let rm_idx = ((m << 4) | ((insn >> 16) & 0xf)) as usize;
        let lane = ((h << 1) | l) as usize;
        let a = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
        let b = reg_get_v(mem0, regs_ptr, rm_idx).to_le_bytes();
        let d = reg_get_v(mem0, regs_ptr, rd).to_le_bytes();
        let mut out = [0u8; 16];
        let elems = if q { 4 } else { 2 };
        for i in 0..elems {
            let mut acc = u32::from_le_bytes([d[i * 4], d[i * 4 + 1], d[i * 4 + 2], d[i * 4 + 3]]);
            for k in 0..4 {
                let prod = if u {
                    (a[i * 4 + k] as u32).wrapping_mul(b[lane * 4 + k] as u32)
                } else {
                    ((a[i * 4 + k] as i8 as i32).wrapping_mul(b[lane * 4 + k] as i8 as i32)) as u32
                };
                acc = acc.wrapping_add(prod);
            }
            out[i * 4..i * 4 + 4].copy_from_slice(&acc.to_le_bytes());
        }
        reg_set_v(mem0, regs_ptr, rd, u128::from_le_bytes(out));
        return Ok(());
    }

    bail!("unimplemented AdvSIMD insn={insn:#010x}")
}

fn exec_advsimd_scalar(mem0: &mut [u8], regs_ptr: usize, insn: u32) -> Result<()> {
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 3;
    let rd = (insn & 31) as usize;
    let rn = ((insn >> 5) & 31) as usize;
    let rm = ((insn >> 16) & 31) as usize;

    // Scalar two-reg misc: 0x5e20_0800 (SCVTF, UCVTF, FCVTZS, FCVTZU, ABS, NEG, CMEQ #0)
    if (insn & 0xdf3e_0c00) == 0x5e20_0800 {
        let opcode = (insn >> 12) & 0x1f;
        let a = reg_get_v(mem0, regs_ptr, rn) as u64;
        match (u, opcode) {
            (_, 29) => {
                // SCVTF / UCVTF scalar (size&1 == 1 -> f64, else f32)
                let is_f64 = (size & 1) != 0;
                if is_f64 {
                    let f = if !u { (a as i64) as f64 } else { a as f64 };
                    reg_set_v(mem0, regs_ptr, rd, f.to_bits() as u128);
                } else {
                    let f = if !u { (a as i32) as f32 } else { (a as u32) as f32 };
                    reg_set_v(mem0, regs_ptr, rd, f.to_bits() as u128);
                }
                return Ok(());
            }
            (_, 27) if (size & 2) != 0 => {
                // FCVTZS / FCVTZU scalar
                let is_f64 = (size & 1) != 0;
                let f = if is_f64 {
                    f64::from_bits(a)
                } else {
                    f32::from_bits(a as u32) as f64
                };
                let r = fp_to_int(f.trunc(), is_f64, !u);
                reg_set_v(mem0, regs_ptr, rd, r as u128);
                return Ok(());
            }
            (false, 11) => {
                reg_set_v(mem0, regs_ptr, rd, (a as i64).wrapping_abs() as u64 as u128);
                return Ok(());
            }
            (true, 11) => {
                reg_set_v(mem0, regs_ptr, rd, (a as i64).wrapping_neg() as u64 as u128);
                return Ok(());
            }
            _ => {}
        }
    }

    // Scalar pairwise: ADDP Dd, Vn.2D (0x5eb1_b800) / FADDP Sd, Vn.2S (0x7e30_d800) / FADDP Dd, Vn.2D (0x7e70_d800)
    if (insn & 0xff3e_fc00) == 0x5e31_b800 {
        let v = reg_get_v(mem0, regs_ptr, rn);
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        reg_set_v(mem0, regs_ptr, rd, lo.wrapping_add(hi) as u128);
        return Ok(());
    }
    if (insn & 0xffbe_fc00) == 0x7e30_d800 {
        let is_f64 = ((insn >> 22) & 1) != 0;
        let v = reg_get_v(mem0, regs_ptr, rn);
        if is_f64 {
            let a = f64::from_bits(v as u64);
            let b = f64::from_bits((v >> 64) as u64);
            reg_set_v(mem0, regs_ptr, rd, (a + b).to_bits() as u128);
        } else {
            let a = f32::from_bits(v as u32);
            let b = f32::from_bits((v >> 32) as u32);
            reg_set_v(mem0, regs_ptr, rd, (a + b).to_bits() as u128);
        }
        return Ok(());
    }

    // Scalar three-same: ADD/SUB/CMEQ Dd, Dn, Dm (0x5e20_0400)
    if (insn & 0xdf20_0400) == 0x5e20_0400 {
        let opcode = (insn >> 11) & 0x1f;
        let a = reg_get_v(mem0, regs_ptr, rn) as u64;
        let b = reg_get_v(mem0, regs_ptr, rm) as u64;
        let r = match (u, opcode) {
            (false, 16) => a.wrapping_add(b),
            (true, 16) => a.wrapping_sub(b),
            (true, 17) => if a == b { u64::MAX } else { 0 },
            _ => bail!("unimplemented AdvSIMD scalar 3-same u={u} op={opcode} insn={insn:#010x}"),
        };
        reg_set_v(mem0, regs_ptr, rd, r as u128);
        return Ok(());
    }

    // Scalar copy: DUP Dd/Sd/Hd/Bd, Vn.Ts[idx] (0x5e00_0400)
    if (insn & 0xffe0_fc00) == 0x5e00_0400 {
        let imm5 = (insn >> 16) & 0x1f;
        let esz_log = imm5.trailing_zeros().min(3);
        let esz = 1usize << esz_log;
        let idx = (imm5 >> (esz_log + 1)) as usize;
        let src = reg_get_v(mem0, regs_ptr, rn).to_le_bytes();
        let val = u64_from_slice(&src[idx * esz..(idx + 1) * esz]);
        reg_set_v(mem0, regs_ptr, rd, val as u128);
        return Ok(());
    }

    bail!("unimplemented AdvSIMD scalar insn={insn:#010x}")
}

#[inline]
fn u64_from_slice(s: &[u8]) -> u64 {
    match s.len() {
        1 => s[0] as u64,
        2 => u16::from_le_bytes([s[0], s[1]]) as u64,
        4 => u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u64,
        _ => u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmask_decode_matches_arm64() {
        // AND SP, X0, #-16 -> N=1, immr=0, imms=59 => 0xffff_ffff_ffff_fff0? Wait:
        // 0x927cec1f => N=1, immr=60, imms=59 => ~0xf = 0xfffffffffffffff0!
        let insn: u32 = 0x927c_ec1f;
        let n = (insn >> 22) & 1;
        let immr = (insn >> 16) & 0x3f;
        let imms = (insn >> 10) & 0x3f;
        let (imm, _) = decode_bitmasks(n, imms, immr, 64);
        assert_eq!(imm, !0xfu64);
    }

    #[test]
    fn step_basic_add_and_svc_exit() {
        let mut mem0 = vec![0u8; 4096];
        let mut mem1 = vec![0u8; 65536];
        // 0x1000: movz x0, #42       (0xd2800540)
        // 0x1004: movz x8, #94       (0xd2800bc8)  // exit_group
        // 0x1008: svc #0             (0xd4000001)
        mem1[0x1000..0x1004].copy_from_slice(&0xd280_0540u32.to_le_bytes());
        mem1[0x1004..0x1008].copy_from_slice(&0xd280_0bc8u32.to_le_bytes());
        mem1[0x1008..0x100c].copy_from_slice(&0xd400_0001u32.to_le_bytes());

        reg_set_pc(&mut mem0, 0, 0x1000);
        let mut sys = SyscallState::new(0x4000, 0x8000);
        assert_eq!(step_one(&mut mem0, &mut mem1, 0, &mut sys).unwrap(), StepOutcome::Continue);
        assert_eq!(reg_get_x(&mem0, 0, 0), 42);
        assert_eq!(step_one(&mut mem0, &mut mem1, 0, &mut sys).unwrap(), StepOutcome::Continue);
        assert_eq!(reg_get_x(&mem0, 0, 8), 94);
        assert_eq!(step_one(&mut mem0, &mut mem1, 0, &mut sys).unwrap(), StepOutcome::Exited(42));
    }
}
