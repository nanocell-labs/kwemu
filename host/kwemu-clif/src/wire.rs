// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! KWIR v1 / v2 wire format definitions, constants, and single-pass decoder/validator.

use cranelift_codegen::ir::condcodes::IntCC;
use std::fmt;

use crate::abi::{SLOT_SP, SLOT_TPIDR};

pub const KWIR_MAGIC: u32 = 0x5249_574B; // "KWIR" LE
pub const KWIR_VERSION: u16 = 1;
pub const KWIR_VERSION_V2: u16 = 2;
pub const KWIR_HEADER_SIZE: usize = 40;
pub const KWIR_V2_HEADER_SIZE: usize = 32;
pub const KWIR_V2_MEMBER_SIZE: usize = 32;
pub const KWIR_V2_MAX_MEMBERS: usize = 32;
pub const KWIR_V2_MAX_TOTAL_INST: usize = 4096;
pub const KWIR_INST_SIZE: usize = 12;
pub const KWIR_MAX_INST: usize = 512;
pub const KWIR_MAX_IMM: usize = 160;
pub const NO_VAL: u16 = 0xffff;

pub const FLAG_SELF_LOOP: u16 = 1 << 0;
pub const FLAG_HAS_MEM: u16 = 1 << 1;
pub const FLAG_HW_MMU: u16 = 1 << 2;
pub const FLAG_NO_BUDGET: u16 = 1 << 3;
pub const FLAG_PARTIAL_HANDBACK: u16 = 1 << 4;
pub const FLAG_RO_SEALED: u16 = 1 << 5;
pub const FLAG_UP: u16 = 1 << 6;
pub const FLAG_MEM32: u16 = 1 << 7;
pub const FLAG_FP_EXACT: u16 = 1 << 8;
pub const FLAG_PIC_PC: u16 = 1 << 9;
pub const FLAG_COALESCE_FWD_BUDGET: u16 = 1 << 10;
pub const FLAG_HW_MMU_GUARD_PAGE: u16 = 1 << 11;

pub(crate) const MEM_SZ_MASK: u16 = 3;
pub(crate) const MEM_SIGNED: u16 = 1 << 2;
pub(crate) const MEM_W32_MASK: u16 = 1 << 3;
pub(crate) const MEM_PAIR_LO: u16 = 1 << 4;
pub(crate) const MEM_PAIR_HI: u16 = 1 << 5;

pub(crate) const FL_DEAD: u8 = 1 << 0;
pub(crate) const FL_SIDE_FX: u8 = 1 << 2;
pub(crate) const FL_W32: u8 = 1 << 3;
pub(crate) const FL_SIGNED: u8 = 1 << 4;
pub(crate) const FL_SUB: u8 = 1 << 5;


/// `ir.Ty` matching `src/a64/jit/ir.zig`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrTy {
    Void = 0,
    I32 = 1,
    I64 = 2,
    F32 = 3,
    F64 = 4,
    V128 = 5,
    Flags = 6,
}

impl IrTy {
    pub(crate) fn from_u8(v: u8) -> Result<Self, WireError> {
        match v {
            0 => Ok(Self::Void),
            1 => Ok(Self::I32),
            2 => Ok(Self::I64),
            3 => Ok(Self::F32),
            4 => Ok(Self::F64),
            5 => Ok(Self::V128),
            6 => Ok(Self::Flags),
            _ => Err(WireError::InvalidType(v)),
        }
    }
}

/// `ir.Cmp` matching `src/a64/jit/ir.zig`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrCmp {
    Eq = 0,
    Ne = 1,
    LtS = 2,
    LtU = 3,
    GtS = 4,
    GtU = 5,
    LeS = 6,
    LeU = 7,
    GeS = 8,
    GeU = 9,
}

impl IrCmp {
    pub(crate) fn from_u8(v: u8) -> Result<Self, WireError> {
        match v {
            0 => Ok(Self::Eq),
            1 => Ok(Self::Ne),
            2 => Ok(Self::LtS),
            3 => Ok(Self::LtU),
            4 => Ok(Self::GtS),
            5 => Ok(Self::GtU),
            6 => Ok(Self::LeS),
            7 => Ok(Self::LeU),
            8 => Ok(Self::GeS),
            9 => Ok(Self::GeU),
            _ => Err(WireError::InvalidCmp(v)),
        }
    }

    pub(crate) fn to_int_cc(self) -> IntCC {
        match self {
            Self::Eq => IntCC::Equal,
            Self::Ne => IntCC::NotEqual,
            Self::LtS => IntCC::SignedLessThan,
            Self::LtU => IntCC::UnsignedLessThan,
            Self::GtS => IntCC::SignedGreaterThan,
            Self::GtU => IntCC::UnsignedGreaterThan,
            Self::LeS => IntCC::SignedLessThanOrEqual,
            Self::LeU => IntCC::UnsignedLessThanOrEqual,
            Self::GeS => IntCC::SignedGreaterThanOrEqual,
            Self::GeU => IntCC::UnsignedGreaterThanOrEqual,
        }
    }
}

/// `ir.Op` matching `src/a64/jit/ir.zig` byte-for-byte.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrOp {
    Nop = 0,
    K32 = 1,
    K64 = 2,
    PcRel = 3,
    GetX = 4,
    SetX = 5,
    GetNzcv = 6,
    SetNzcv = 7,
    Add32 = 8,
    Sub32 = 9,
    Mul32 = 10,
    And32 = 11,
    Or32 = 12,
    Xor32 = 13,
    Shl32 = 14,
    ShrU32 = 15,
    ShrS32 = 16,
    Rotr32 = 17,
    Clz32 = 18,
    Ctz32 = 19,
    Udiv32 = 20,
    Sdiv32 = 21,
    Eqz32 = 22,
    Cmp32 = 23,
    Sel32 = 24,
    Add64 = 25,
    Sub64 = 26,
    Mul64 = 27,
    Mulhu64 = 28,
    Mulhs64 = 29,
    And64 = 30,
    Or64 = 31,
    Xor64 = 32,
    Shl64 = 33,
    ShrU64 = 34,
    ShrS64 = 35,
    Rotr64 = 36,
    Clz64 = 37,
    Ctz64 = 38,
    Udiv64 = 39,
    Sdiv64 = 40,
    Eqz64 = 41,
    Cmp64 = 42,
    Sel64 = 43,
    Wrap32 = 44,
    Zext32 = 45,
    Sext32 = 46,
    Sext8_64 = 47,
    Sext16_64 = 48,
    Sext32_64 = 49,
    Rev1 = 50,
    FlagsSub = 51,
    FlagsAdd = 52,
    FlagsLogic = 53,
    FlagsCcmp = 54,
    FlagsExact = 55,
    TestCond = 56,
    PackNzcv = 57,
    MemLoad = 58,
    MemStore = 59,
    LegacyOp = 60,
    SideExit = 61,
    RefundJl = 62,
    TermGoto = 63,
    TermCond = 64,
    TermIndirect = 65,
    // Wave 1: V-register state, V-memory, SVC, and Scalar FP
    GetV = 66,
    SetV = 67,
    GetF32 = 68,
    SetF32 = 69,
    GetF64 = 70,
    SetF64 = 71,
    MemLoadV = 72,
    MemStoreV = 73,
    TermSvc = 74,
    BitcastIF = 75,
    BitcastFI = 76,
    Fadd = 77,
    Fsub = 78,
    Fmul = 79,
    Fdiv = 80,
    Fsqrt = 81,
    Fabs = 82,
    Fneg = 83,
    Fma = 84,
    Fsel = 85,
    Fcvt = 86,
    FcvtFromInt = 87,
    FcvtToInt = 88,
    FlagsFcmp = 89,
    // Wave 2: AdvSIMD v128
    VconstSplat64 = 90,
    VdupX = 91,
    Vextract64 = 92,
    Vins64 = 93,
    VbitBin = 94,
    Vbsl = 95,
    Vnot = 96,
    VintBin = 97,
    VfpBin = 98,
    VshiftImm = 99,
    VzeroHi = 100,
    // Wave 3: LSE Atomics
    AtomicLoad = 101,
    AtomicStore = 102,
    AtomicRmw = 103,
    AtomicCas = 104,
    // Wave 2B: Expanded AdvSIMD v128 ops
    Vconst128 = 105,
    Vshuffle = 106,
    Vswizzle = 107,
    VextractLane = 108,
    VinsLane = 109,
    VintUn = 110,
    Vwiden = 111,
    Vextmul = 112,
    VextaddP = 113,
    Vacross = 114,
    Vdot = 115,
    VshlReg = 116,
    VqBin = 117,
    VqUn = 118,
    VqNarrow = 119,
    VfpFma = 120,
    VfpUn = 121,
    Vsha256 = 122,
}

impl IrOp {
    pub(crate) fn from_u8(v: u8) -> Result<Self, WireError> {
        if v > Self::Vsha256 as u8 {
            return Err(WireError::InvalidOpcode(v));
        }
        // Safety: contiguous repr(u8) enum 0..=122 verified above.
        Ok(unsafe { std::mem::transmute::<u8, IrOp>(v) })
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WireHeader {
    pub flags: u16,
    pub n_inst: u16,
    pub n_imm: u16,
    pub n_insn: u16,
    pub end_pc_offset: u16,
    pub start_pc_offset: u16,
    pub handback_op: u16,
    pub hw_perm_off: u32,
    pub pc_base: u64,
    pub read_mask: u32,
    pub write_mask: u32,
}

impl WireHeader {
    #[inline]
    pub fn block_end_pc(&self) -> u64 {
        self.pc_base.wrapping_add(self.end_pc_offset as u64)
    }

    #[inline]
    pub fn block_start_pc(&self) -> u64 {
        self.pc_base.wrapping_add(self.start_pc_offset as u64)
    }

    #[inline]
    pub fn is_self_loop(&self) -> bool {
        (self.flags & FLAG_SELF_LOOP) != 0
    }

    #[inline]
    pub fn has_mem(&self) -> bool {
        (self.flags & FLAG_HAS_MEM) != 0
    }

    #[inline]
    pub fn is_hw_mmu(&self) -> bool {
        (self.flags & FLAG_HW_MMU) != 0
    }

    #[inline]
    pub fn no_budget(&self) -> bool {
        (self.flags & FLAG_NO_BUDGET) != 0
    }

    #[inline]
    pub fn partial_handback(&self) -> bool {
        (self.flags & FLAG_PARTIAL_HANDBACK) != 0
    }

    #[inline]
    pub fn is_up(&self) -> bool {
        (self.flags & FLAG_UP) != 0
    }

    #[inline]
    pub fn is_mem32(&self) -> bool {
        (self.flags & FLAG_MEM32) != 0
    }

    #[inline]
    pub fn ro_sealed(&self) -> bool {
        (self.flags & FLAG_RO_SEALED) != 0
    }

    #[inline]
    pub fn is_fp_exact(&self) -> bool {
        (self.flags & FLAG_FP_EXACT) != 0
    }

    #[inline]
    pub fn pic_pc(&self) -> bool {
        (self.flags & FLAG_PIC_PC) != 0
    }
    #[inline]
    pub fn coalesce_fwd_budget(&self) -> bool {
        (self.flags & FLAG_COALESCE_FWD_BUDGET) != 0
    }
    #[inline]
    pub fn hw_mmu_guard_page(&self) -> bool {
        (self.flags & FLAG_HW_MMU_GUARD_PAGE) != 0
    }
}

#[inline]
pub(crate) fn is_exact_fp_op(op: IrOp) -> bool {
    matches!(
        op,
        IrOp::Fadd
            | IrOp::Fsub
            | IrOp::Fmul
            | IrOp::Fdiv
            | IrOp::Fsqrt
            | IrOp::Fma
            | IrOp::Fcvt
            | IrOp::FcvtFromInt
            | IrOp::FcvtToInt
            | IrOp::FlagsFcmp
            | IrOp::VfpBin
            | IrOp::VfpFma
            | IrOp::VfpUn
    )
}

#[inline]
pub(crate) fn host_has_fma() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        true
    }
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireInst {
    pub op: IrOp,
    pub ty: IrTy,
    pub fl: u8,
    pub aux: u8,
    pub a: u16,
    pub b: u16,
    pub c: u16,
    pub aux16: u16,
}

impl WireInst {
    #[inline]
    pub(crate) fn fl_dead(&self) -> bool {
        (self.fl & FL_DEAD) != 0
    }
    #[inline]
    pub(crate) fn fl_side_fx(&self) -> bool {
        (self.fl & FL_SIDE_FX) != 0
    }
    #[inline]
    pub(crate) fn fl_w32(&self) -> bool {
        (self.fl & FL_W32) != 0
    }
    #[inline]
    pub(crate) fn fl_signed(&self) -> bool {
        (self.fl & FL_SIGNED) != 0
    }
    #[inline]
    pub(crate) fn fl_sub(&self) -> bool {
        (self.fl & FL_SUB) != 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    Truncated,
    BadMagic(u32),
    BadVersion(u16),
    TooManyInsts(u16),
    TooManyImms(u16),
    InvalidOpcode(u8),
    InvalidType(u8),
    InvalidCmp(u8),
    UnsupportedOp(u8),
    OperandOutOfOrder { inst: usize, val: u16 },
    MissingOperand { inst: usize, slot: &'static str },
    ImmOutOfBounds { inst: usize, idx: u16 },
    InvalidRegSlot { inst: usize, slot: u8 },
    InvalidMemSize { inst: usize, sz_log2: u16 },
    TypeMismatch { inst: usize, expected: &'static str },
    UnsupportedInSlice(u8),
    CodegenError(String),
    ArenaAllocFailed,
    InvalidRegionHeader(&'static str),
    InvalidMemberDesc { member: usize, reason: &'static str },
    DuplicateMemberPc(u64),
    TooManyRegionInsts(usize),
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for WireError {}

#[inline]
pub(crate) fn rd_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
pub(crate) fn rd_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
pub(crate) fn rd_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

/// Decoded single-pass snapshot of a `KWIR` v1 buffer.
/// Copying out once guarantees no TOCTOU re-reads from shared Wasm memory.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DecodedWire {
    pub header: WireHeader,
    pub imms: Vec<u64>,
    pub insts: Vec<WireInst>,
}

/// Decoded `KWIR` v2 region header (32 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegionHeaderV2 {
    pub flags: u16,
    pub n_members: u16,
    pub hw_perm_off: u32,
    pub pc_base: u64,
    pub cur_entry_off: u32,
    pub cur_off: u32,
}

impl RegionHeaderV2 {
    #[inline]
    pub fn has_mem(&self) -> bool {
        (self.flags & FLAG_HAS_MEM) != 0
    }
    #[inline]
    pub fn is_hw_mmu(&self) -> bool {
        (self.flags & FLAG_HW_MMU) != 0
    }
    #[inline]
    pub fn no_budget(&self) -> bool {
        (self.flags & FLAG_NO_BUDGET) != 0
    }
    #[inline]
    pub fn ro_sealed(&self) -> bool {
        (self.flags & FLAG_RO_SEALED) != 0
    }
    #[inline]
    pub fn is_up(&self) -> bool {
        (self.flags & FLAG_UP) != 0
    }
    #[inline]
    pub fn is_mem32(&self) -> bool {
        (self.flags & FLAG_MEM32) != 0
    }
    #[inline]
    pub fn is_fp_exact(&self) -> bool {
        (self.flags & FLAG_FP_EXACT) != 0
    }
    #[inline]
    pub fn pic_pc(&self) -> bool {
        (self.flags & FLAG_PIC_PC) != 0
    }
    #[inline]
    pub fn coalesce_fwd_budget(&self) -> bool {
        (self.flags & FLAG_COALESCE_FWD_BUDGET) != 0
    }
    #[inline]
    pub fn hw_mmu_guard_page(&self) -> bool {
        (self.flags & FLAG_HW_MMU_GUARD_PAGE) != 0
    }
}

/// Decoded `KWIR` v2 member descriptor + verified payload.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DecodedMemberV2 {
    pub flags: u16,
    pub n_insn: u16,
    pub end_pc_offset: u16,
    pub handback_op: u16,
    pub expected_op: u32,
    pub start_pc: u64,
    pub block_off: u32,
    pub imms: Vec<u64>,
    pub insts: Vec<WireInst>,
}

impl DecodedMemberV2 {
    #[inline]
    pub fn partial_handback(&self) -> bool {
        (self.flags & FLAG_PARTIAL_HANDBACK) != 0
    }
    #[inline]
    pub fn ro_sealed(&self) -> bool {
        (self.flags & FLAG_RO_SEALED) != 0
    }

    #[inline]
    pub fn is_fp_exact(&self) -> bool {
        (self.flags & FLAG_FP_EXACT) != 0
    }
    #[inline]
    pub fn end_pc(&self) -> u64 {
        self.start_pc
            .wrapping_add((self.end_pc_offset as i16) as i64 as u64)
    }
}

/// Decoded single-pass snapshot of a `KWIR` v2 multi-block region.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct DecodedRegionV2 {
    pub header: RegionHeaderV2,
    pub members: Vec<DecodedMemberV2>,
}

/// Reusable scratch storage for zero-allocation `decode_and_verify_into` /
/// `decode_and_verify_v2_into` calls across repeated compilations.
#[derive(Default)]
pub struct WireScratch {
    pub(crate) produced_ty: Vec<IrTy>,
    pub(crate) v1: DecodedWire,
    pub(crate) v2: DecodedRegionV2,
    pub(crate) spare_members: Vec<DecodedMemberV2>,
}

pub(crate) fn decode_member_stream_into(
    bytes: &[u8],
    imm_off: usize,
    n_imm: u16,
    n_inst: u16,
    region_n_insn: Option<u16>,
    allow_mem: bool,
    imms: &mut Vec<u64>,
    insts: &mut Vec<WireInst>,
    produced_ty: &mut Vec<IrTy>,
) -> Result<(), WireError> {
    if n_inst as usize > KWIR_MAX_INST {
        return Err(WireError::TooManyInsts(n_inst));
    }
    if n_imm as usize > KWIR_MAX_IMM {
        return Err(WireError::TooManyImms(n_imm));
    }
    let inst_off = imm_off
        .checked_add(n_imm as usize * 8)
        .ok_or(WireError::Truncated)?;
    let total = inst_off
        .checked_add(n_inst as usize * KWIR_INST_SIZE)
        .ok_or(WireError::Truncated)?;
    if bytes.len() < total {
        return Err(WireError::Truncated);
    }

    imms.clear();
    imms.reserve(n_imm as usize);
    for i in 0..n_imm as usize {
        imms.push(rd_u64(bytes, imm_off + i * 8));
    }

    insts.clear();
    insts.reserve(n_inst as usize);
    produced_ty.clear();
    produced_ty.reserve(n_inst as usize);
    let mut total_refund: u32 = 0;

    for i in 0..n_inst as usize {
        let base = inst_off + i * KWIR_INST_SIZE;
        let op = IrOp::from_u8(bytes[base])?;
        let ty = IrTy::from_u8(bytes[base + 1])?;
        let fl = bytes[base + 2];
        let aux = bytes[base + 3];
        let a = rd_u16(bytes, base + 4);
        let b = rd_u16(bytes, base + 6);
        let c = rd_u16(bytes, base + 8);
        let aux16 = rd_u16(bytes, base + 10);

        let is_dead = (fl & FL_DEAD) != 0 || op == IrOp::Nop;
        let mut actual_ty = IrTy::Void;
        if !is_dead {
            if op == IrOp::LegacyOp {
                return Err(WireError::UnsupportedOp(op as u8));
            }
            let check_val = |v: u16| -> Result<(), WireError> {
                if v != NO_VAL && v as usize >= i {
                    return Err(WireError::OperandOutOfOrder { inst: i, val: v });
                }
                Ok(())
            };
            let need_ty = |v: u16, expected: IrTy, exp_name: &'static str| -> Result<(), WireError> {
                if v == NO_VAL {
                    return Err(WireError::MissingOperand {
                        inst: i,
                        slot: exp_name,
                    });
                }
                if v as usize >= i {
                    return Err(WireError::OperandOutOfOrder { inst: i, val: v });
                }
                if produced_ty[v as usize] != expected {
                    return Err(WireError::TypeMismatch {
                        inst: i,
                        expected: exp_name,
                    });
                }
                Ok(())
            };
            let need_int = |v: u16, exp_name: &'static str| -> Result<(), WireError> {
                if v == NO_VAL {
                    return Err(WireError::MissingOperand {
                        inst: i,
                        slot: exp_name,
                    });
                }
                if v as usize >= i {
                    return Err(WireError::OperandOutOfOrder { inst: i, val: v });
                }
                if !matches!(produced_ty[v as usize], IrTy::I32 | IrTy::I64) {
                    return Err(WireError::TypeMismatch {
                        inst: i,
                        expected: exp_name,
                    });
                }
                Ok(())
            };
            let opt_flags = |v: u16| -> Result<(), WireError> {
                if v == NO_VAL {
                    return Ok(());
                }
                if v as usize >= i {
                    return Err(WireError::OperandOutOfOrder { inst: i, val: v });
                }
                if produced_ty[v as usize] != IrTy::Flags {
                    return Err(WireError::TypeMismatch {
                        inst: i,
                        expected: "flags",
                    });
                }
                Ok(())
            };
            let opt_v128 = |v: u16| -> Result<(), WireError> {
                if v == NO_VAL {
                    return Ok(());
                }
                if v as usize >= i {
                    return Err(WireError::OperandOutOfOrder { inst: i, val: v });
                }
                if produced_ty[v as usize] != IrTy::V128 {
                    return Err(WireError::TypeMismatch {
                        inst: i,
                        expected: "v128",
                    });
                }
                Ok(())
            };
            let check_op_idx = |op_k: u8| -> Result<(), WireError> {
                if op_k >= 64 {
                    return Err(WireError::InvalidRegionHeader("op index >= 64"));
                }
                if let Some(n_insn) = region_n_insn {
                    if (op_k as u16) >= n_insn {
                        return Err(WireError::InvalidRegionHeader(
                            "op index >= member n_insn",
                        ));
                    }
                }
                Ok(())
            };

            if !matches!(
                op,
                IrOp::Nop
                    | IrOp::K32
                    | IrOp::K64
                    | IrOp::PcRel
                    | IrOp::GetX
                    | IrOp::GetNzcv
                    | IrOp::TermGoto
                    | IrOp::GetV
                    | IrOp::GetF32
                    | IrOp::GetF64
                    | IrOp::TermSvc
                    | IrOp::VconstSplat64
                    | IrOp::Vconst128
            ) {
                check_val(a)?;
            }
            if matches!(
                op,
                IrOp::Add32
                    | IrOp::Sub32
                    | IrOp::Mul32
                    | IrOp::And32
                    | IrOp::Or32
                    | IrOp::Xor32
                    | IrOp::Shl32
                    | IrOp::ShrU32
                    | IrOp::ShrS32
                    | IrOp::Rotr32
                    | IrOp::Udiv32
                    | IrOp::Sdiv32
                    | IrOp::Cmp32
                    | IrOp::Sel32
                    | IrOp::Add64
                    | IrOp::Sub64
                    | IrOp::Mul64
                    | IrOp::Mulhu64
                    | IrOp::Mulhs64
                    | IrOp::And64
                    | IrOp::Or64
                    | IrOp::Xor64
                    | IrOp::Shl64
                    | IrOp::ShrU64
                    | IrOp::ShrS64
                    | IrOp::Rotr64
                    | IrOp::Udiv64
                    | IrOp::Sdiv64
                    | IrOp::Cmp64
                    | IrOp::Sel64
                    | IrOp::FlagsSub
                    | IrOp::FlagsAdd
                    | IrOp::FlagsCcmp
                    | IrOp::MemLoad
                    | IrOp::MemStore
                    | IrOp::SideExit
                    | IrOp::TermGoto
                    | IrOp::TermCond
                    | IrOp::TermIndirect
                    | IrOp::MemLoadV
                    | IrOp::MemStoreV
                    | IrOp::TermSvc
                    | IrOp::Fadd
                    | IrOp::Fsub
                    | IrOp::Fmul
                    | IrOp::Fdiv
                    | IrOp::Fma
                    | IrOp::Fsel
                    | IrOp::FlagsFcmp
                    | IrOp::Vins64
                    | IrOp::VbitBin
                    | IrOp::Vbsl
                    | IrOp::VintBin
                    | IrOp::VfpBin
                    | IrOp::AtomicLoad
                    | IrOp::AtomicStore
                    | IrOp::AtomicRmw
                    | IrOp::AtomicCas
                    | IrOp::Vshuffle
                    | IrOp::Vswizzle
                    | IrOp::VinsLane
                    | IrOp::Vextmul
                    | IrOp::Vdot
                    | IrOp::VshlReg
                    | IrOp::VqBin
                    | IrOp::VqNarrow
                    | IrOp::VfpFma
                    | IrOp::VfpUn
                    | IrOp::Vsha256
            ) {
                check_val(b)?;
            }
            if matches!(
                op,
                IrOp::Sel32
                    | IrOp::Sel64
                    | IrOp::MemStore
                    | IrOp::MemStoreV
                    | IrOp::Fma
                    | IrOp::Fsel
                    | IrOp::Vbsl
                    | IrOp::AtomicStore
                    | IrOp::AtomicRmw
                    | IrOp::AtomicCas
                    | IrOp::Vdot
                    | IrOp::VqBin
                    | IrOp::VfpFma
                    | IrOp::Vsha256
            ) {
                check_val(c)?;
            }

            let is_w32 = (fl & FL_W32) != 0;

            match op {
                IrOp::K64
                | IrOp::PcRel
                | IrOp::SideExit
                | IrOp::TermGoto
                | IrOp::TermCond
                | IrOp::VconstSplat64 => {
                    if aux16 >= n_imm {
                        return Err(WireError::ImmOutOfBounds { inst: i, idx: aux16 });
                    }
                    if op == IrOp::SideExit {
                        check_op_idx(aux)?;
                    }
                }
                IrOp::Vconst128 => {
                    if (aux16 as usize) + 1 >= n_imm as usize {
                        return Err(WireError::ImmOutOfBounds { inst: i, idx: aux16 });
                    }
                }
                IrOp::Vshuffle => {
                    if (aux16 as usize) + 1 >= n_imm as usize {
                        return Err(WireError::ImmOutOfBounds { inst: i, idx: aux16 });
                    }
                    let lo = imms[aux16 as usize].to_le_bytes();
                    let hi = imms[aux16 as usize + 1].to_le_bytes();
                    if lo.iter().chain(hi.iter()).any(|&m| m >= 32) {
                        return Err(WireError::InvalidRegionHeader(
                            "vshuffle mask byte >= 32",
                        ));
                    }
                }
                IrOp::VextractLane | IrOp::VinsLane => {
                    let elem = aux & 3;
                    let lane = aux >> 2;
                    if lane >= (16 >> elem) {
                        return Err(WireError::InvalidRegionHeader(
                            "vector lane out of bounds",
                        ));
                    }
                }
                IrOp::GetX | IrOp::SetX => {
                    if aux > SLOT_SP && aux != SLOT_TPIDR {
                        return Err(WireError::InvalidRegSlot { inst: i, slot: aux });
                    }
                }
                IrOp::GetV | IrOp::SetV | IrOp::GetF32 | IrOp::SetF32 | IrOp::GetF64 | IrOp::SetF64 => {
                    if aux >= 32 {
                        return Err(WireError::InvalidRegSlot { inst: i, slot: aux });
                    }
                }
                IrOp::Cmp32 | IrOp::Cmp64 => {
                    let _ = IrCmp::from_u8(aux)?;
                }
                IrOp::MemLoad | IrOp::MemStore => {
                    if !allow_mem {
                        return Err(WireError::UnsupportedInSlice(op as u8));
                    }
                    check_op_idx(aux)?;
                    if (aux16 & (MEM_PAIR_LO | MEM_PAIR_HI)) == (MEM_PAIR_LO | MEM_PAIR_HI) {
                        return Err(WireError::InvalidMemSize {
                            inst: i,
                            sz_log2: aux16,
                        });
                    }
                    let sz = aux16 & 3;
                    if sz > 3 || (op == IrOp::MemLoad && is_w32 && sz == 3) {
                        return Err(WireError::InvalidMemSize {
                            inst: i,
                            sz_log2: sz,
                        });
                    }
                }
                IrOp::AtomicLoad | IrOp::AtomicStore | IrOp::AtomicRmw | IrOp::AtomicCas => {
                    if !allow_mem {
                        return Err(WireError::UnsupportedInSlice(op as u8));
                    }
                    check_op_idx(aux)?;
                    let sz = aux16 & 3;
                    if sz > 3 {
                        return Err(WireError::InvalidMemSize {
                            inst: i,
                            sz_log2: sz,
                        });
                    }
                }
                IrOp::MemLoadV | IrOp::MemStoreV => {
                    if !allow_mem {
                        return Err(WireError::UnsupportedInSlice(op as u8));
                    }
                    check_op_idx(aux)?;
                    if (aux16 & (MEM_PAIR_LO | MEM_PAIR_HI)) == (MEM_PAIR_LO | MEM_PAIR_HI) {
                        return Err(WireError::InvalidMemSize {
                            inst: i,
                            sz_log2: aux16,
                        });
                    }
                    let sz = aux16 & 7;
                    if sz > 4 {
                        return Err(WireError::InvalidMemSize {
                            inst: i,
                            sz_log2: sz,
                        });
                    }
                }
                IrOp::Vsha256 => {
                    if ty != IrTy::V128 {
                        return Err(WireError::TypeMismatch {
                            inst: i,
                            expected: "v128",
                        });
                    }
                    if aux > 3 {
                        return Err(WireError::UnsupportedInSlice(op as u8));
                    }
                    if aux == 2 && c != NO_VAL {
                        return Err(WireError::InvalidRegionHeader(
                            "vsha256 su0 requires c == NO_VAL",
                        ));
                    }
                }
                IrOp::RefundJl => {
                    total_refund = total_refund.saturating_add(aux as u32);
                    if let Some(n_insn) = region_n_insn {
                        if total_refund >= n_insn as u32 {
                            return Err(WireError::InvalidRegionHeader(
                                "cumulative RefundJl >= n_insn",
                            ));
                        }
                    }
                }
                _ => {
                    if (fl & FL_SIDE_FX) != 0 && is_exact_fp_op(op) && aux16 >= 64 {
                        return Err(WireError::InvalidRegionHeader("exact FP op_k >= 64"));
                    }
                }
            }

            // Strict SSA operand type validation & produced `IrTy` derivation so
            // malformed KWIR streams always return `Err(WireError::TypeMismatch)`
            // instead of panicking Cranelift in release builds.
            actual_ty = match op {
                IrOp::Nop => IrTy::Void,
                IrOp::K32 => IrTy::I32,
                IrOp::K64 | IrOp::PcRel | IrOp::GetX | IrOp::GetNzcv => IrTy::I64,
                IrOp::SetX | IrOp::SetNzcv => {
                    need_ty(a, IrTy::I64, "i64")?;
                    IrTy::Void
                }
                IrOp::Add32
                | IrOp::Sub32
                | IrOp::Mul32
                | IrOp::And32
                | IrOp::Or32
                | IrOp::Xor32
                | IrOp::Shl32
                | IrOp::ShrU32
                | IrOp::ShrS32
                | IrOp::Rotr32
                | IrOp::Udiv32
                | IrOp::Sdiv32
                | IrOp::Cmp32 => {
                    need_ty(a, IrTy::I32, "i32")?;
                    need_ty(b, IrTy::I32, "i32")?;
                    IrTy::I32
                }
                IrOp::Clz32 | IrOp::Ctz32 | IrOp::Eqz32 => {
                    need_ty(a, IrTy::I32, "i32")?;
                    IrTy::I32
                }
                IrOp::Sel32 => {
                    need_ty(a, IrTy::I32, "i32")?;
                    need_ty(b, IrTy::I32, "i32")?;
                    need_int(c, "int cond")?;
                    IrTy::I32
                }
                IrOp::Add64
                | IrOp::Sub64
                | IrOp::Mul64
                | IrOp::Mulhu64
                | IrOp::Mulhs64
                | IrOp::And64
                | IrOp::Or64
                | IrOp::Xor64
                | IrOp::Shl64
                | IrOp::ShrU64
                | IrOp::ShrS64
                | IrOp::Rotr64
                | IrOp::Udiv64
                | IrOp::Sdiv64 => {
                    need_ty(a, IrTy::I64, "i64")?;
                    need_ty(b, IrTy::I64, "i64")?;
                    IrTy::I64
                }
                IrOp::Clz64 | IrOp::Ctz64 => {
                    need_ty(a, IrTy::I64, "i64")?;
                    IrTy::I64
                }
                IrOp::Eqz64 => {
                    need_ty(a, IrTy::I64, "i64")?;
                    IrTy::I32
                }
                IrOp::Cmp64 => {
                    need_ty(a, IrTy::I64, "i64")?;
                    need_ty(b, IrTy::I64, "i64")?;
                    IrTy::I32
                }
                IrOp::Sel64 => {
                    need_ty(a, IrTy::I64, "i64")?;
                    need_ty(b, IrTy::I64, "i64")?;
                    need_int(c, "int cond")?;
                    IrTy::I64
                }
                IrOp::Wrap32 => {
                    need_ty(a, IrTy::I64, "i64")?;
                    IrTy::I32
                }
                IrOp::Zext32 | IrOp::Sext32 => {
                    need_ty(a, IrTy::I32, "i32")?;
                    IrTy::I64
                }
                IrOp::Sext8_64 | IrOp::Sext16_64 | IrOp::Sext32_64 | IrOp::Rev1 => {
                    need_ty(a, IrTy::I64, "i64")?;
                    IrTy::I64
                }
                IrOp::FlagsSub | IrOp::FlagsAdd => {
                    let ety = if is_w32 { IrTy::I32 } else { IrTy::I64 };
                    let ename = if is_w32 { "i32" } else { "i64" };
                    need_ty(a, ety, ename)?;
                    need_ty(b, ety, ename)?;
                    IrTy::Flags
                }
                IrOp::FlagsLogic => {
                    let ety = if is_w32 { IrTy::I32 } else { IrTy::I64 };
                    let ename = if is_w32 { "i32" } else { "i64" };
                    need_ty(a, ety, ename)?;
                    IrTy::Flags
                }
                IrOp::FlagsCcmp => {
                    need_int(a, "int cond")?;
                    need_ty(b, IrTy::Flags, "flags")?;
                    IrTy::Flags
                }
                IrOp::FlagsExact => {
                    need_ty(a, IrTy::I64, "i64")?;
                    IrTy::Flags
                }
                IrOp::TestCond => {
                    need_ty(a, IrTy::Flags, "flags")?;
                    IrTy::I32
                }
                IrOp::PackNzcv => {
                    need_ty(a, IrTy::Flags, "flags")?;
                    IrTy::I64
                }
                IrOp::MemLoad => {
                    if (aux16 & MEM_PAIR_HI) == 0 {
                        need_ty(a, IrTy::I64, "i64")?;
                    }
                    opt_flags(b)?;
                    if is_w32 { IrTy::I32 } else { IrTy::I64 }
                }
                IrOp::MemStore => {
                    if (aux16 & MEM_PAIR_HI) == 0 {
                        need_ty(a, IrTy::I64, "i64")?;
                    }
                    if (aux16 & 3) == 3 {
                        need_ty(b, IrTy::I64, "i64")?;
                    } else {
                        need_int(b, "int")?;
                    }
                    opt_flags(c)?;
                    IrTy::Void
                }
                IrOp::SideExit | IrOp::TermCond => {
                    need_int(a, "int cond")?;
                    opt_flags(b)?;
                    IrTy::Void
                }
                IrOp::RefundJl => {
                    need_int(a, "int cond")?;
                    IrTy::Void
                }
                IrOp::TermGoto | IrOp::TermSvc => {
                    opt_flags(b)?;
                    IrTy::Void
                }
                IrOp::TermIndirect => {
                    need_ty(a, IrTy::I64, "i64")?;
                    opt_flags(b)?;
                    IrTy::Void
                }
                IrOp::GetV | IrOp::VconstSplat64 | IrOp::Vconst128 => IrTy::V128,
                IrOp::SetV => {
                    need_ty(a, IrTy::V128, "v128")?;
                    IrTy::Void
                }
                IrOp::GetF32 => IrTy::F32,
                IrOp::SetF32 => {
                    need_ty(a, IrTy::F32, "f32")?;
                    IrTy::Void
                }
                IrOp::GetF64 => IrTy::F64,
                IrOp::SetF64 => {
                    need_ty(a, IrTy::F64, "f64")?;
                    IrTy::Void
                }
                IrOp::MemLoadV => {
                    if (aux16 & MEM_PAIR_HI) == 0 {
                        need_ty(a, IrTy::I64, "i64")?;
                    }
                    opt_flags(b)?;
                    IrTy::V128
                }
                IrOp::MemStoreV => {
                    if (aux16 & MEM_PAIR_HI) == 0 {
                        need_ty(a, IrTy::I64, "i64")?;
                    }
                    need_ty(b, IrTy::V128, "v128")?;
                    opt_flags(c)?;
                    IrTy::Void
                }
                IrOp::BitcastIF => {
                    if is_w32 {
                        need_ty(a, IrTy::I32, "i32")?;
                        IrTy::F32
                    } else {
                        need_ty(a, IrTy::I64, "i64")?;
                        IrTy::F64
                    }
                }
                IrOp::BitcastFI => {
                    if is_w32 {
                        need_ty(a, IrTy::F32, "f32")?;
                        IrTy::I32
                    } else {
                        need_ty(a, IrTy::F64, "f64")?;
                        IrTy::I64
                    }
                }
                IrOp::Fadd | IrOp::Fsub | IrOp::Fmul | IrOp::Fdiv => {
                    let fty = if is_w32 { IrTy::F32 } else { IrTy::F64 };
                    let fname = if is_w32 { "f32" } else { "f64" };
                    need_ty(a, fty, fname)?;
                    need_ty(b, fty, fname)?;
                    fty
                }
                IrOp::Fsqrt | IrOp::Fabs | IrOp::Fneg => {
                    let fty = if is_w32 { IrTy::F32 } else { IrTy::F64 };
                    let fname = if is_w32 { "f32" } else { "f64" };
                    need_ty(a, fty, fname)?;
                    fty
                }
                IrOp::Fma => {
                    let fty = if is_w32 { IrTy::F32 } else { IrTy::F64 };
                    let fname = if is_w32 { "f32" } else { "f64" };
                    need_ty(a, fty, fname)?;
                    need_ty(b, fty, fname)?;
                    need_ty(c, fty, fname)?;
                    fty
                }
                IrOp::Fsel => {
                    let fty = if is_w32 { IrTy::F32 } else { IrTy::F64 };
                    let fname = if is_w32 { "f32" } else { "f64" };
                    need_ty(a, fty, fname)?;
                    need_ty(b, fty, fname)?;
                    need_int(c, "int cond")?;
                    fty
                }
                IrOp::Fcvt => {
                    if is_w32 {
                        need_ty(a, IrTy::F64, "f64")?;
                        IrTy::F32
                    } else {
                        need_ty(a, IrTy::F32, "f32")?;
                        IrTy::F64
                    }
                }
                IrOp::FcvtFromInt => {
                    need_ty(a, IrTy::I64, "i64")?;
                    if is_w32 { IrTy::F32 } else { IrTy::F64 }
                }
                IrOp::FcvtToInt => {
                    let fty = if is_w32 { IrTy::F32 } else { IrTy::F64 };
                    let fname = if is_w32 { "f32" } else { "f64" };
                    need_ty(a, fty, fname)?;
                    IrTy::I64
                }
                IrOp::FlagsFcmp => {
                    let fty = if is_w32 { IrTy::F32 } else { IrTy::F64 };
                    let fname = if is_w32 { "f32" } else { "f64" };
                    need_ty(a, fty, fname)?;
                    need_ty(b, fty, fname)?;
                    IrTy::Flags
                }
                IrOp::VdupX => {
                    need_ty(a, IrTy::I64, "i64")?;
                    IrTy::V128
                }
                IrOp::Vextract64 | IrOp::VextractLane => {
                    need_ty(a, IrTy::V128, "v128")?;
                    IrTy::I64
                }
                IrOp::Vins64 | IrOp::VinsLane => {
                    need_ty(a, IrTy::V128, "v128")?;
                    need_ty(b, IrTy::I64, "i64")?;
                    IrTy::V128
                }
                IrOp::VbitBin
                | IrOp::VintBin
                | IrOp::VfpBin
                | IrOp::Vshuffle
                | IrOp::Vswizzle
                | IrOp::Vextmul
                | IrOp::VshlReg => {
                    need_ty(a, IrTy::V128, "v128")?;
                    need_ty(b, IrTy::V128, "v128")?;
                    IrTy::V128
                }
                IrOp::Vbsl | IrOp::Vdot | IrOp::VfpFma => {
                    need_ty(a, IrTy::V128, "v128")?;
                    need_ty(b, IrTy::V128, "v128")?;
                    need_ty(c, IrTy::V128, "v128")?;
                    IrTy::V128
                }
                IrOp::Vnot
                | IrOp::VzeroHi
                | IrOp::VshiftImm
                | IrOp::VintUn
                | IrOp::Vwiden
                | IrOp::VextaddP
                | IrOp::Vacross
                | IrOp::VqUn => {
                    need_ty(a, IrTy::V128, "v128")?;
                    IrTy::V128
                }
                IrOp::VqBin => {
                    need_ty(a, IrTy::V128, "v128")?;
                    need_ty(b, IrTy::V128, "v128")?;
                    opt_v128(c)?;
                    IrTy::V128
                }
                IrOp::VqNarrow | IrOp::VfpUn => {
                    need_ty(a, IrTy::V128, "v128")?;
                    opt_v128(b)?;
                    IrTy::V128
                }
                IrOp::Vsha256 => {
                    need_ty(a, IrTy::V128, "v128")?;
                    need_ty(b, IrTy::V128, "v128")?;
                    if aux != 2 {
                        need_ty(c, IrTy::V128, "v128")?;
                    }
                    IrTy::V128
                }
                IrOp::AtomicLoad => {
                    need_ty(a, IrTy::I64, "i64")?;
                    opt_flags(b)?;
                    IrTy::I64
                }
                IrOp::AtomicStore => {
                    need_ty(a, IrTy::I64, "i64")?;
                    if (aux16 & 3) == 3 {
                        need_ty(b, IrTy::I64, "i64")?;
                    } else {
                        need_int(b, "int")?;
                    }
                    opt_flags(c)?;
                    IrTy::Void
                }
                IrOp::AtomicRmw => {
                    need_ty(a, IrTy::I64, "i64")?;
                    need_ty(b, IrTy::I64, "i64")?;
                    opt_flags(c)?;
                    IrTy::I64
                }
                IrOp::AtomicCas => {
                    need_ty(a, IrTy::I64, "i64")?;
                    need_ty(b, IrTy::I64, "i64")?;
                    need_ty(c, IrTy::I64, "i64")?;
                    IrTy::I64
                }
                IrOp::LegacyOp => unreachable!(),
            };
        }

        produced_ty.push(actual_ty);
        insts.push(WireInst {
            op,
            ty,
            fl,
            aux,
            a,
            b,
            c,
            aux16,
        });
    }

    Ok(())
}

/// Zero-allocation single-pass parse + safety verification of a `KWIR` v1 byte
/// stream into reusable `scratch`.
pub fn decode_and_verify_into<'a>(
    bytes: &[u8],
    scratch: &'a mut WireScratch,
) -> Result<&'a DecodedWire, WireError> {
    if bytes.len() < KWIR_HEADER_SIZE {
        return Err(WireError::Truncated);
    }
    let magic = rd_u32(bytes, 0);
    if magic != KWIR_MAGIC {
        return Err(WireError::BadMagic(magic));
    }
    let version = rd_u16(bytes, 4);
    if version != KWIR_VERSION {
        return Err(WireError::BadVersion(version));
    }
    let flags = rd_u16(bytes, 6);
    let allowed_flags = FLAG_SELF_LOOP
        | FLAG_HAS_MEM
        | FLAG_HW_MMU
        | FLAG_NO_BUDGET
        | FLAG_PARTIAL_HANDBACK
        | FLAG_RO_SEALED
        | FLAG_UP
        | FLAG_MEM32
        | FLAG_FP_EXACT
        | FLAG_PIC_PC
        | FLAG_HW_MMU_GUARD_PAGE;
    if (flags & !allowed_flags) != 0 {
        return Err(WireError::InvalidRegionHeader("unknown v1 flags"));
    }
    let n_inst = rd_u16(bytes, 8);
    let n_imm = rd_u16(bytes, 10);
    let n_insn = rd_u16(bytes, 12);
    if n_insn == 0 {
        return Err(WireError::InvalidRegionHeader("v1 n_insn == 0"));
    }
    let end_pc_offset = rd_u16(bytes, 14);

    let header = WireHeader {
        flags,
        n_inst,
        n_imm,
        n_insn,
        end_pc_offset,
        pc_base: rd_u64(bytes, 16),
        start_pc_offset: rd_u16(bytes, 24),
        handback_op: rd_u16(bytes, 26),
        hw_perm_off: rd_u32(bytes, 28),
        read_mask: rd_u32(bytes, 32),
        write_mask: rd_u32(bytes, 36),
    };
    if (flags & FLAG_PARTIAL_HANDBACK) != 0 && (header.handback_op & 0xff) >= 64 {
        return Err(WireError::InvalidRegionHeader("v1 handback_op >= 64"));
    }

    decode_member_stream_into(
        bytes,
        KWIR_HEADER_SIZE,
        n_imm,
        n_inst,
        Some(n_insn),
        true,
        &mut scratch.v1.imms,
        &mut scratch.v1.insts,
        &mut scratch.produced_ty,
    )?;
    scratch.v1.header = header;

    Ok(&scratch.v1)
}

/// Single-pass parse + safety verification of a `KWIR` v1 byte stream.
pub fn decode_and_verify(bytes: &[u8]) -> Result<DecodedWire, WireError> {
    let mut scratch = WireScratch::default();
    decode_and_verify_into(bytes, &mut scratch)?;
    Ok(scratch.v1)
}

/// Zero-allocation single-pass parse + security verification of a `KWIR` v2
/// multi-block region into reusable `scratch` (recycling per-member `imms` and
/// `insts` buffers across invocations).
pub fn decode_and_verify_v2_into<'a>(
    bytes: &[u8],
    scratch: &'a mut WireScratch,
) -> Result<&'a DecodedRegionV2, WireError> {
    if bytes.len() < KWIR_V2_HEADER_SIZE {
        return Err(WireError::Truncated);
    }
    let magic = rd_u32(bytes, 0);
    if magic != KWIR_MAGIC {
        return Err(WireError::BadMagic(magic));
    }
    let version = rd_u16(bytes, 4);
    if version != KWIR_VERSION_V2 {
        return Err(WireError::BadVersion(version));
    }
    let flags = rd_u16(bytes, 6);
    let allowed_flags = FLAG_HAS_MEM
        | FLAG_HW_MMU
        | FLAG_NO_BUDGET
        | FLAG_RO_SEALED
        | FLAG_UP
        | FLAG_MEM32
        | FLAG_FP_EXACT
        | FLAG_PIC_PC
        | FLAG_COALESCE_FWD_BUDGET
        | FLAG_HW_MMU_GUARD_PAGE;
    if (flags & !allowed_flags) != 0 {
        return Err(WireError::InvalidRegionHeader("unknown region flags"));
    }
    let n_members = rd_u16(bytes, 8);
    let reserved = rd_u16(bytes, 10);
    if reserved != 0 {
        return Err(WireError::InvalidRegionHeader("non-zero reserved field"));
    }
    if n_members == 0 || n_members as usize > KWIR_V2_MAX_MEMBERS {
        return Err(WireError::InvalidRegionHeader("n_members out of 1..=32"));
    }
    let hw_perm_off = rd_u32(bytes, 12);
    let pc_base = rd_u64(bytes, 16);
    let cur_entry_off = rd_u32(bytes, 24);
    let cur_off = rd_u32(bytes, 28);
    if (flags & FLAG_HAS_MEM) != 0 && (flags & FLAG_HW_MMU) != 0 && hw_perm_off == 0 {
        return Err(WireError::InvalidRegionHeader(
            "hw_mmu with has_mem requires hw_perm_off",
        ));
    }

    let header = RegionHeaderV2 {
        flags,
        n_members,
        hw_perm_off,
        pc_base,
        cur_entry_off,
        cur_off,
    };

    let desc_end = KWIR_V2_HEADER_SIZE + (n_members as usize) * KWIR_V2_MEMBER_SIZE;
    if bytes.len() < desc_end {
        return Err(WireError::Truncated);
    }

    scratch.spare_members.extend(scratch.v2.members.drain(..));
    scratch.v2.header = header;
    scratch.v2.members.reserve(n_members as usize);
    let mut seen_pcs = [0u64; KWIR_V2_MAX_MEMBERS];
    let mut cursor = desc_end;
    let mut total_inst: usize = 0;

    for m in 0..n_members as usize {
        let base = KWIR_V2_HEADER_SIZE + m * KWIR_V2_MEMBER_SIZE;
        let m_flags = rd_u16(bytes, base);
        let n_inst = rd_u16(bytes, base + 2);
        let n_imm = rd_u16(bytes, base + 4);
        let n_insn = rd_u16(bytes, base + 6);
        let end_pc_offset = rd_u16(bytes, base + 8);
        let handback_op = rd_u16(bytes, base + 10);
        let expected_op = rd_u32(bytes, base + 12);
        let start_pc = rd_u64(bytes, base + 16);
        let block_off = rd_u32(bytes, base + 24);
        let stream_off = rd_u32(bytes, base + 28) as usize;

        let allowed_member_flags =
            FLAG_HAS_MEM | FLAG_PARTIAL_HANDBACK | FLAG_RO_SEALED | FLAG_FP_EXACT;
        if (m_flags & !allowed_member_flags) != 0 {
            return Err(WireError::InvalidMemberDesc {
                member: m,
                reason: "unknown member flags",
            });
        }
        if n_insn == 0 {
            return Err(WireError::InvalidMemberDesc {
                member: m,
                reason: "n_insn == 0",
            });
        }
        if !header.ro_sealed() && (block_off & 7) != 0 {
            return Err(WireError::InvalidMemberDesc {
                member: m,
                reason: "unaligned block_off for !ro_sealed member",
            });
        }
        if (m_flags & FLAG_PARTIAL_HANDBACK) != 0 && (handback_op & 0xff) >= 64 {
            return Err(WireError::InvalidMemberDesc {
                member: m,
                reason: "handback_op >= 64",
            });
        }
        if stream_off != cursor {
            return Err(WireError::InvalidMemberDesc {
                member: m,
                reason: "non-contiguous stream_off",
            });
        }
        if seen_pcs[..m].contains(&start_pc) {
            return Err(WireError::DuplicateMemberPc(start_pc));
        }
        seen_pcs[m] = start_pc;

        total_inst = total_inst.saturating_add(n_inst as usize);
        if total_inst > KWIR_V2_MAX_TOTAL_INST {
            return Err(WireError::TooManyRegionInsts(total_inst));
        }

        let mut mem = scratch.spare_members.pop().unwrap_or_default();
        if let Err(e) = decode_member_stream_into(
            bytes,
            stream_off,
            n_imm,
            n_inst,
            Some(n_insn),
            header.has_mem(),
            &mut mem.imms,
            &mut mem.insts,
            &mut scratch.produced_ty,
        ) {
            scratch.spare_members.push(mem);
            return Err(e);
        }
        cursor = stream_off + (n_imm as usize) * 8 + (n_inst as usize) * KWIR_INST_SIZE;

        mem.flags = m_flags;
        mem.n_insn = n_insn;
        mem.end_pc_offset = end_pc_offset;
        mem.handback_op = handback_op;
        mem.expected_op = expected_op;
        mem.start_pc = start_pc;
        mem.block_off = block_off;
        scratch.v2.members.push(mem);
    }

    Ok(&scratch.v2)
}

/// Single-pass parse + security verification of a `KWIR` v2 multi-block region.
pub fn decode_and_verify_v2(bytes: &[u8]) -> Result<DecodedRegionV2, WireError> {
    let mut scratch = WireScratch::default();
    decode_and_verify_v2_into(bytes, &mut scratch)?;
    Ok(scratch.v2)
}

/// Metadata extracted while streaming canonical ASLR-normalized `KWIR` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CanonicalKwirMeta {
    pub pc_relocatable: bool,
    pub pc_base: u64,
    pub is_region: bool,
    pub ro_sealed: bool,
}

struct StackSink<F: FnMut(&[u8])> {
    buf: [u8; 2048],
    len: usize,
    sink: F,
}

impl<F: FnMut(&[u8])> StackSink<F> {
    #[inline]
    fn new(sink: F) -> Self {
        Self {
            buf: [0u8; 2048],
            len: 0,
            sink,
        }
    }

    #[inline]
    fn write(&mut self, data: &[u8]) {
        if self.len + data.len() > self.buf.len() {
            if self.len > 0 {
                (self.sink)(&self.buf[..self.len]);
                self.len = 0;
            }
            if data.len() >= self.buf.len() {
                (self.sink)(data);
                return;
            }
        }
        self.buf[self.len..self.len + data.len()].copy_from_slice(data);
        self.len += data.len();
    }

    #[inline]
    fn finish(mut self) {
        if self.len > 0 {
            (self.sink)(&self.buf[..self.len]);
            self.len = 0;
        }
    }
}

fn validate_and_count_raw_inst_stream(
    bytes: &[u8],
    imm_off: usize,
    n_imm: u16,
    n_inst: u16,
) -> Result<(usize, usize, u16), WireError> {
    if n_inst as usize > KWIR_MAX_INST {
        return Err(WireError::TooManyInsts(n_inst));
    }
    if n_imm as usize > KWIR_MAX_IMM {
        return Err(WireError::TooManyImms(n_imm));
    }
    let inst_off = imm_off
        .checked_add(n_imm as usize * 8)
        .ok_or(WireError::Truncated)?;
    let total = inst_off
        .checked_add(n_inst as usize * KWIR_INST_SIZE)
        .ok_or(WireError::Truncated)?;
    if bytes.len() < total {
        return Err(WireError::Truncated);
    }

    let mut live_count = 0u16;
    for i in 0..n_inst as usize {
        let base = inst_off + i * KWIR_INST_SIZE;
        let op = IrOp::from_u8(bytes[base])?;
        let _ = IrTy::from_u8(bytes[base + 1])?;
        let fl = bytes[base + 2];
        if (fl & FL_DEAD) != 0 || op == IrOp::Nop {
            continue;
        }
        if op == IrOp::LegacyOp {
            return Err(WireError::UnsupportedOp(op as u8));
        }
        let aux16 = rd_u16(bytes, base + 10);
        match op {
            IrOp::K64
            | IrOp::PcRel
            | IrOp::SideExit
            | IrOp::TermGoto
            | IrOp::TermCond
            | IrOp::VconstSplat64 => {
                if aux16 >= n_imm {
                    return Err(WireError::ImmOutOfBounds { inst: i, idx: aux16 });
                }
            }
            IrOp::Vconst128 | IrOp::Vshuffle => {
                if (aux16 as usize) + 1 >= n_imm as usize {
                    return Err(WireError::ImmOutOfBounds { inst: i, idx: aux16 });
                }
            }
            _ => {}
        }
        live_count += 1;
    }
    Ok((inst_off, total, live_count))
}

fn stream_canonical_raw_inst_stream<F: FnMut(&[u8])>(
    bytes: &[u8],
    imm_off: usize,
    inst_off: usize,
    n_inst: u16,
    live_count: u16,
    pc_base: u64,
    pc_relocatable: bool,
    out: &mut StackSink<F>,
) {
    out.write(&live_count.to_le_bytes());
    for i in 0..n_inst as usize {
        let base = inst_off + i * KWIR_INST_SIZE;
        let fl = bytes[base + 2];
        let op_byte = bytes[base];
        if (fl & FL_DEAD) != 0 || op_byte == IrOp::Nop as u8 {
            continue;
        }
        // Safety: `validate_and_count_raw_inst_stream` already validated `op_byte <= Vsha256`.
        let op = unsafe { std::mem::transmute::<u8, IrOp>(op_byte) };
        // Bytes `[base..base + 10]` are already `[op, ty, fl, aux, a_le16, b_le16, c_le16]`.
        out.write(&bytes[base..base + 10]);

        match op {
            IrOp::K64 | IrOp::VconstSplat64 | IrOp::PcRel => {
                let aux16 = rd_u16(bytes, base + 10) as usize;
                let ioff = imm_off + aux16 * 8;
                out.write(&bytes[ioff..ioff + 8]);
            }
            IrOp::Vconst128 | IrOp::Vshuffle => {
                let aux16 = rd_u16(bytes, base + 10) as usize;
                let ioff = imm_off + aux16 * 8;
                out.write(&bytes[ioff..ioff + 16]);
            }
            IrOp::SideExit | IrOp::TermGoto | IrOp::TermCond => {
                let aux16 = rd_u16(bytes, base + 10) as usize;
                let ioff = imm_off + aux16 * 8;
                if pc_relocatable {
                    let val = rd_u64(bytes, ioff).wrapping_sub(pc_base);
                    out.write(&val.to_le_bytes());
                } else {
                    out.write(&bytes[ioff..ioff + 8]);
                }
            }
            _ => {
                out.write(&bytes[base + 10..base + 12]);
            }
        }
    }
}

/// Stream a deterministic, ASLR-normalized canonical representation of a
/// verified `KWIR` v1 or v2 wire buffer into `sink` (e.g. `Sha256::update`)
/// directly from `&[u8]` with ZERO heap allocations.
///
/// Eligibility for `pc_base` normalization (`pc_relocatable`):
/// - v1: `header.pic_pc()`
/// - v2: `header.pic_pc() && header.ro_sealed()` (non-`ro_sealed` v2 regions
///   bake `block_off`/`expected_op`/`start_pc >> 12` into machine code and
///   must NOT be normalized).
pub fn feed_canonical_kwir_bytes(
    bytes: &[u8],
    sink: impl FnMut(&[u8]),
) -> Result<CanonicalKwirMeta, WireError> {
    if bytes.len() < 6 {
        return Err(WireError::Truncated);
    }
    let magic = rd_u32(bytes, 0);
    if magic != KWIR_MAGIC {
        return Err(WireError::BadMagic(magic));
    }
    let version = rd_u16(bytes, 4);

    match version {
        KWIR_VERSION => {
            if bytes.len() < KWIR_HEADER_SIZE {
                return Err(WireError::Truncated);
            }
            let flags = rd_u16(bytes, 6);
            let allowed_flags = FLAG_SELF_LOOP
                | FLAG_HAS_MEM
                | FLAG_HW_MMU
                | FLAG_NO_BUDGET
                | FLAG_PARTIAL_HANDBACK
                | FLAG_RO_SEALED
                | FLAG_UP
                | FLAG_MEM32
                | FLAG_FP_EXACT
                | FLAG_PIC_PC;
            if (flags & !allowed_flags) != 0 {
                return Err(WireError::InvalidRegionHeader("unknown v1 flags"));
            }
            let n_inst = rd_u16(bytes, 8);
            let n_imm = rd_u16(bytes, 10);
            let n_insn = rd_u16(bytes, 12);
            if n_insn == 0 {
                return Err(WireError::InvalidRegionHeader("v1 n_insn == 0"));
            }
            let end_pc_offset = rd_u16(bytes, 14);
            let pc_base = rd_u64(bytes, 16);
            let start_pc_offset = rd_u16(bytes, 24);
            let handback_op = rd_u16(bytes, 26);
            let hw_perm_off = rd_u32(bytes, 28);
            let read_mask = rd_u32(bytes, 32);
            let write_mask = rd_u32(bytes, 36);
            if (flags & FLAG_PARTIAL_HANDBACK) != 0 && (handback_op & 0xff) >= 64 {
                return Err(WireError::InvalidRegionHeader("v1 handback_op >= 64"));
            }

            let (inst_off, _total, live_count) =
                validate_and_count_raw_inst_stream(bytes, KWIR_HEADER_SIZE, n_imm, n_inst)?;

            let pc_relocatable = (flags & FLAG_PIC_PC) != 0;
            let ro_sealed = (flags & FLAG_RO_SEALED) != 0;
            let pc_key = if pc_relocatable {
                pc_base & 0xfff
            } else {
                pc_base
            };

            let mut out = StackSink::new(sink);
            out.write(b"kwir-canon-v1");
            out.write(&KWIR_VERSION.to_le_bytes());
            out.write(&flags.to_le_bytes());
            out.write(&n_insn.to_le_bytes());
            out.write(&end_pc_offset.to_le_bytes());
            out.write(&start_pc_offset.to_le_bytes());
            out.write(&handback_op.to_le_bytes());
            out.write(&hw_perm_off.to_le_bytes());
            out.write(&pc_key.to_le_bytes());
            out.write(&read_mask.to_le_bytes());
            out.write(&write_mask.to_le_bytes());

            stream_canonical_raw_inst_stream(
                bytes,
                KWIR_HEADER_SIZE,
                inst_off,
                n_inst,
                live_count,
                pc_base,
                pc_relocatable,
                &mut out,
            );
            out.finish();

            Ok(CanonicalKwirMeta {
                pc_relocatable,
                pc_base,
                is_region: false,
                ro_sealed,
            })
        }
        KWIR_VERSION_V2 => {
            if bytes.len() < KWIR_V2_HEADER_SIZE {
                return Err(WireError::Truncated);
            }
            let flags = rd_u16(bytes, 6);
            let allowed_flags = FLAG_HAS_MEM
                | FLAG_HW_MMU
                | FLAG_NO_BUDGET
                | FLAG_RO_SEALED
                | FLAG_UP
                | FLAG_MEM32
                | FLAG_FP_EXACT
                | FLAG_PIC_PC
                | FLAG_COALESCE_FWD_BUDGET
                | FLAG_HW_MMU_GUARD_PAGE;
            if (flags & !allowed_flags) != 0 {
                return Err(WireError::InvalidRegionHeader("unknown region flags"));
            }
            let n_members = rd_u16(bytes, 8);
            let reserved = rd_u16(bytes, 10);
            if reserved != 0 {
                return Err(WireError::InvalidRegionHeader("non-zero reserved field"));
            }
            if n_members == 0 || n_members as usize > KWIR_V2_MAX_MEMBERS {
                return Err(WireError::InvalidRegionHeader("n_members out of 1..=32"));
            }
            let hw_perm_off = rd_u32(bytes, 12);
            let pc_base = rd_u64(bytes, 16);
            let cur_entry_off = rd_u32(bytes, 24);
            let cur_off = rd_u32(bytes, 28);
            if (flags & FLAG_HAS_MEM) != 0 && (flags & FLAG_HW_MMU) != 0 && hw_perm_off == 0 {
                return Err(WireError::InvalidRegionHeader(
                    "hw_mmu with has_mem requires hw_perm_off",
                ));
            }
            let desc_end = KWIR_V2_HEADER_SIZE + (n_members as usize) * KWIR_V2_MEMBER_SIZE;
            if bytes.len() < desc_end {
                return Err(WireError::Truncated);
            }

            let ro_sealed = (flags & FLAG_RO_SEALED) != 0;
            let pc_relocatable = (flags & FLAG_PIC_PC) != 0 && ro_sealed;
            let pc_key = if pc_relocatable {
                pc_base & 0xfff
            } else {
                pc_base
            };

            // Pass 1: validate every member descriptor + stream bounds/opcodes on stack
            // before emitting any bytes to `sink`.
            let mut seen_pcs = [0u64; KWIR_V2_MAX_MEMBERS];
            let mut member_inst_offs = [0usize; KWIR_V2_MAX_MEMBERS];
            let mut member_live_counts = [0u16; KWIR_V2_MAX_MEMBERS];
            let mut cursor = desc_end;
            let mut total_inst = 0usize;

            for m in 0..n_members as usize {
                let base = KWIR_V2_HEADER_SIZE + m * KWIR_V2_MEMBER_SIZE;
                let m_flags = rd_u16(bytes, base);
                let n_inst = rd_u16(bytes, base + 2);
                let n_imm = rd_u16(bytes, base + 4);
                let n_insn = rd_u16(bytes, base + 6);
                let handback_op = rd_u16(bytes, base + 10);
                let start_pc = rd_u64(bytes, base + 16);
                let block_off = rd_u32(bytes, base + 24);
                let stream_off = rd_u32(bytes, base + 28) as usize;

                let allowed_member_flags =
                    FLAG_HAS_MEM | FLAG_PARTIAL_HANDBACK | FLAG_RO_SEALED | FLAG_FP_EXACT;
                if (m_flags & !allowed_member_flags) != 0 {
                    return Err(WireError::InvalidMemberDesc {
                        member: m,
                        reason: "unknown member flags",
                    });
                }
                if n_insn == 0 {
                    return Err(WireError::InvalidMemberDesc {
                        member: m,
                        reason: "n_insn == 0",
                    });
                }
                if !ro_sealed && (block_off & 7) != 0 {
                    return Err(WireError::InvalidMemberDesc {
                        member: m,
                        reason: "unaligned block_off for !ro_sealed member",
                    });
                }
                if (m_flags & FLAG_PARTIAL_HANDBACK) != 0 && (handback_op & 0xff) >= 64 {
                    return Err(WireError::InvalidMemberDesc {
                        member: m,
                        reason: "handback_op >= 64",
                    });
                }
                if stream_off != cursor {
                    return Err(WireError::InvalidMemberDesc {
                        member: m,
                        reason: "non-contiguous stream_off",
                    });
                }
                if seen_pcs[..m].contains(&start_pc) {
                    return Err(WireError::DuplicateMemberPc(start_pc));
                }
                seen_pcs[m] = start_pc;

                total_inst = total_inst.saturating_add(n_inst as usize);
                if total_inst > KWIR_V2_MAX_TOTAL_INST {
                    return Err(WireError::TooManyRegionInsts(total_inst));
                }

                let (inst_off, next_cursor, live_count) =
                    validate_and_count_raw_inst_stream(bytes, stream_off, n_imm, n_inst)?;
                member_inst_offs[m] = inst_off;
                member_live_counts[m] = live_count;
                cursor = next_cursor;
            }

            // Pass 2: stream canonical bytes through the 2048-byte stack buffer.
            let mut out = StackSink::new(sink);
            out.write(b"kwir-canon-v1");
            out.write(&KWIR_VERSION_V2.to_le_bytes());
            out.write(&flags.to_le_bytes());
            out.write(&n_members.to_le_bytes());
            out.write(&hw_perm_off.to_le_bytes());
            out.write(&pc_key.to_le_bytes());
            out.write(&cur_entry_off.to_le_bytes());
            out.write(&cur_off.to_le_bytes());

            for m in 0..n_members as usize {
                let base = KWIR_V2_HEADER_SIZE + m * KWIR_V2_MEMBER_SIZE;
                let m_flags = rd_u16(bytes, base);
                let n_inst = rd_u16(bytes, base + 2);
                let n_insn = rd_u16(bytes, base + 6);
                let end_pc_offset = rd_u16(bytes, base + 8);
                let handback_op = rd_u16(bytes, base + 10);
                let expected_op = if ro_sealed { 0 } else { rd_u32(bytes, base + 12) };
                let start_pc = rd_u64(bytes, base + 16);
                let block_off = if ro_sealed { 0 } else { rd_u32(bytes, base + 24) };
                let stream_off = rd_u32(bytes, base + 28) as usize;
                let start_pc_key = if pc_relocatable {
                    start_pc.wrapping_sub(pc_base)
                } else {
                    start_pc
                };

                out.write(&m_flags.to_le_bytes());
                out.write(&n_insn.to_le_bytes());
                out.write(&end_pc_offset.to_le_bytes());
                out.write(&handback_op.to_le_bytes());
                out.write(&expected_op.to_le_bytes());
                out.write(&start_pc_key.to_le_bytes());
                out.write(&block_off.to_le_bytes());

                stream_canonical_raw_inst_stream(
                    bytes,
                    stream_off,
                    member_inst_offs[m],
                    n_inst,
                    member_live_counts[m],
                    pc_base,
                    pc_relocatable,
                    &mut out,
                );
            }
            out.finish();

            Ok(CanonicalKwirMeta {
                pc_relocatable,
                pc_base,
                is_region: true,
                ro_sealed,
            })
        }
        other => Err(WireError::BadVersion(other)),
    }
}

