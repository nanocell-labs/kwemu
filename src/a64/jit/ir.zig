// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 Pooya Parsa <pooya@pi0.io>
//! Flat SSA micro-op IR for the A64 -> Wasm JIT.
//!
//! Design goals (QEMU TCG + Dynarmic + ARMeilleure tailored to WebAssembly):
//!  - Zero heap allocation: fixed-capacity flat arrays living in `Emit.x.ir`
//!    inside `struct kw_cpu` (`EmitArea`). Reset is O(1) (`len = 0`, no
//!    `memset`/`memcpy`).
//!  - Strongly typed values (`i32`, `i64`, `f32`, `f64`, `v128`, `flags`) so
//!    32-bit W-mode A64 code narrows cleanly to native Wasm `i32` ops and
//!    scalar FP code stays unboxed in `f32`/`f64` instead of boxing to `v128`.
//!  - Explicit architectural state ops (`get_x`/`set_x`, `get_d`/`set_d`,
//!    `get_s`/`set_s`, `get_nzcv`/`set_nzcv`) separated from pure computation,
//!    enabling SSA forwarding, dead-store elimination, constant folding,
//!    known-zero bitmask (`zmask`) tracking, and stack treeification.
//!  - Clean `legacy_op` barrier for complex AdvSIMD/crypto/atomic instructions
//!    so the IR layer can be verified against the entire test suite on day one
//!    and expanded incrementally.

const std = @import("std");

pub const Val = u16;
pub const no_val: Val = 0xffff;
pub const max_inst: usize = 512;
pub const max_imm: usize = 160;
pub const max_iv: usize = 128;
pub const no_iv: u8 = 0xff;

pub const Interval = struct {
    lo: u64,
    hi: u64,
};

/// Interval lattice scratch table (lives inside `IrBuf` in `cpu.priv.emit`,
/// off the 16 KiB unguarded Linux kernel stack).
pub const IvStorage = struct {
    idx: [max_inst]u8 = undefined,
    pool: [max_iv]Interval = undefined,
    len: u8 = 0,
};

/// Sentinel stored in `IrBuf.loc[v]` when value `v` is treeified (emitted
/// inline onto the Wasm operand stack at its single use, needing no local).
pub const loc_tree: u16 = 0xfffe;
pub const loc_none: u16 = 0xffff;

pub const Ty = enum(u3) {
    void,
    i32,
    i64,
    f32,
    f64,
    v128,
    flags,
};

pub const Cmp = enum(u8) {
    eq,
    ne,
    lt_s,
    lt_u,
    gt_s,
    gt_u,
    le_s,
    le_u,
    ge_s,
    ge_u,

    pub fn invert(self: Cmp) Cmp {
        return switch (self) {
            .eq => .ne,
            .ne => .eq,
            .lt_s => .ge_s,
            .lt_u => .ge_u,
            .gt_s => .le_s,
            .gt_u => .le_u,
            .le_s => .gt_s,
            .le_u => .gt_u,
            .ge_s => .lt_s,
            .ge_u => .lt_u,
        };
    }

    pub fn swap(self: Cmp) Cmp {
        return switch (self) {
            .eq => .eq,
            .ne => .ne,
            .lt_s => .gt_s,
            .lt_u => .gt_u,
            .gt_s => .lt_s,
            .gt_u => .lt_u,
            .le_s => .ge_s,
            .le_u => .ge_u,
            .ge_s => .le_s,
            .ge_u => .le_u,
        };
    }
};

pub const InstFlags = packed struct(u8) {
    dead: bool = false,
    tree: bool = false,
    side_fx: bool = false,
    w32: bool = false,
    signed: bool = false,
    sub: bool = false,
    /// Used by `legacy_op` / barriers that clobber all state (e.g. generic call).
    clobber_all: bool = false,
    _pad: u1 = 0,
};

pub const mem_sz_mask: u16 = 3; // 0=1B, 1=2B, 2=4B, 3=8B
pub const mem_signed: u16 = 1 << 2; // LDRSB/LDRSH/LDRSW/LDPSW
pub const mem_w32_mask: u16 = 1 << 3; // LDRSB W / LDRSH W (sign-ext then mask to 32)
pub const mem_pair_lo: u16 = 1 << 4; // first half of lifted LDP/STP pair (checks 2*size)
pub const mem_pair_hi: u16 = 1 << 5; // second half of lifted LDP/STP pair (reuses base, no check)

pub const Op = enum(u8) {
    nop,

    // ---- Constants --------------------------------------------------------
    /// `i32` constant: low 16 bits in `a`, high 16 bits in `b`.
    k32,
    /// `i64` constant: `imm64[aux16]`.
    k64,
    /// PC-base-relative `i64` guest VA: `pc_base +% imm64[aux16]`.
    pc_rel,

    // ---- Explicit architectural state -------------------------------------
    /// Read X0..X30, SP (31), or TPIDR_EL0 (35) from its Wasm local -> `i64`.
    get_x,
    /// Write `a: i64` to guest slot `aux` -> `void`.
    set_x,
    /// Read architectural NZCV (`l_nzcv`) -> `i64`.
    get_nzcv,
    /// Write `a: i64` to `l_nzcv` -> `void`.
    set_nzcv,

    // ---- Pure 32-bit integer ops (`i32`) ----------------------------------
    add32,
    sub32,
    mul32,
    and32,
    or32,
    xor32,
    shl32,
    shr_u32,
    shr_s32,
    rotr32,
    clz32,
    ctz32,
    udiv32,
    sdiv32,
    eqz32,
    /// `aux = @intFromEnum(Cmp)`.
    cmp32,
    /// `c ? a : b` (`a, b, c: i32`).
    sel32,

    // ---- Pure 64-bit integer ops (`i64`) ----------------------------------
    add64,
    sub64,
    mul64,
    mulhu64,
    mulhs64,
    and64,
    or64,
    xor64,
    shl64,
    shr_u64,
    shr_s64,
    rotr64,
    clz64,
    ctz64,
    udiv64,
    sdiv64,
    eqz64,
    /// `aux = @intFromEnum(Cmp)` -> `i32`.
    cmp64,
    /// `c ? a : b` (`a, b: i64`, `c: i32`).
    sel64,

    // ---- Width & sign conversions -----------------------------------------
    wrap32, // i64 -> i32
    zext32, // i32 -> i64 (unsigned)
    sext32, // i32 -> i64 (signed)
    sext8_64, // i64 -> i64 (i64.extend8_s)
    sext16_64, // i64 -> i64 (i64.extend16_s)
    sext32_64, // i64 -> i64 (i64.extend32_s)
    /// RBIT/REV16/REV32/REV/CLS (`aux = rev1 kind 0..5`, `fl.w32`).
    rev1,

    // ---- First-class lazy NZCV flags (`flags`) ----------------------------
    /// Lazy flags of `a - b` (`fl.w32`: 32-bit operands; else 64-bit).
    flags_sub,
    /// Lazy flags of `a + b` (`fl.w32`: 32-bit operands; else 64-bit).
    flags_add,
    /// Lazy flags of logical result `a` (`fl.w32`: 32-bit; else 64-bit).
    flags_logic,
    /// CCMP/CCMN: if `a: i32` != 0 then `b: flags` else `aux` (def u4).
    flags_ccmp,
    /// Exact NZCV word in `a: i64`.
    flags_exact,
    /// Evaluate A64 condition mask `aux16` on `a: flags` -> `i32`.
    test_cond,
    /// Pack `a: flags` into architectural NZCV word (bits 31..28) -> `i64`.
    pack_nzcv,

    // ---- First-class SSA memory ops ---------------------------------------
    /// Scalar integer load at member op index `aux`:
    ///  - `a`: SSA `i64` virtual address (`va`)
    ///  - `b`: live lazy `flags` (`no_val` if clean/not needed)
    ///  - `aux16`: `log2(size) | (signed << 2) | (w32_mask << 3)`
    ///  - `fl.sub`: true iff plan guarantees no TLB/perm fault (`no_fault`)
    ///  - `fl.w32`: true iff narrowed to native `i32.load*` (`ty == .i32`)
    mem_load,
    /// Scalar integer store at member op index `aux`:
    ///  - `a`: SSA `i64` virtual address (`va`)
    ///  - `b`: SSA store value (`i64`, or `i32` when `fl.w32`)
    ///  - `c`: live lazy `flags` (`no_val` if clean/not needed)
    ///  - `aux16`: `log2(size)`
    ///  - `fl.sub`: true iff plan guarantees no TLB/perm fault (`no_fault`)
    ///  - `fl.w32`: true iff narrowed to native `i32.store*`
    mem_store,

    // ---- Legacy / escape-hatch barrier ------------------------------------
    /// Delegates member op index `aux` (`aux16` = pc low/index) to the
    /// existing family emitter (`mem`, `branch`, `vec`, `atomic`, `crc`,
    /// `generic`), acting as a precise barrier for dirty registers & flags.
    legacy_op,

    // ---- Control flow (lifted side-exits & terminators) -------------------
    /// Conditional side exit at member op index `aux`: if `a: i32` != 0,
    /// leave to target `imm64[aux16]`. `b` holds live `flags` (or `no_val`).
    side_exit,
    /// Branchless budget refund for an if-converted short diamond: if `a: i32` != 0,
    /// add `aux` (skipped guest insns) back to `l_jl`. No-op under `cap_no_budget`.
    refund_jl,
    /// Unconditional branch / goto terminator (`aux` = op_k, target `imm64[aux16]`,
    /// `fl.sub` = is_self_loop). `b` holds live `flags`.
    term_goto,
    /// Conditional terminator (`a: i32` taken, `aux` = op_k, target `imm64[aux16]`,
    /// `fl.sub` = is_self_loop). `b` holds live `flags`.
    term_cond,
    /// Indirect branch terminator (`a: i64` raw target, `aux` = op_k, `fl.w32` = is_blr,
    /// `fl.signed` = is_ret). `b` holds live `flags`.
    term_indirect,

    // ---- Wave 1: V-register state, V-memory, SVC, and Scalar FP -----------
    /// Read V0..V31 (`aux = 0..31`) -> `v128`.
    get_v,
    /// Write `a: v128` to V0..V31 (`aux = 0..31`).
    set_v,
    /// Read S0..S31 (`aux = 0..31`) -> `f32`.
    get_f32,
    /// Write `a: f32` to S0..S31 (`aux = 0..31`, zero-extending upper 96 bits).
    set_f32,
    /// Read D0..D31 (`aux = 0..31`) -> `f64`.
    get_f64,
    /// Write `a: f64` to D0..D31 (`aux = 0..31`, zero-extending upper 64 bits).
    set_f64,
    /// Vector/FP load (`aux` = op_k, `a` = va, `b` = live flags,
    /// `aux16` = `sz_log2 (0..4: 1B..16B) | pair_lo | pair_hi`) -> `v128`.
    mem_load_v,
    /// Vector/FP store (`aux` = op_k, `a` = va, `b` = `v128`, `c` = live flags,
    /// `aux16` = `sz_log2 (0..4: 1B..16B) | pair_lo | pair_hi`) -> `void`.
    mem_store_v,
    /// Syscall terminator (`SVC`): pack live `b` flags, store `block_end_pc`,
    /// return `(jl << 8) | code_syscall (67)`.
    term_svc,
    /// Bitcast int -> float (`fl.w32`: i32->f32 else i64->f64).
    bitcast_i_f,
    /// Bitcast float -> int (`fl.w32`: f32->i32 else f64->i64).
    bitcast_f_i,
    /// Scalar FP binary ops (`fl.w32`: f32 else f64).
    fadd,
    fsub,
    fmul,
    fdiv,
    /// Scalar FP unary ops (`fl.w32`: f32 else f64).
    fsqrt,
    fabs,
    fneg,
    /// Scalar fused multiply-add: `a * b + c` (`fl.w32`: f32 else f64).
    fma,
    /// Scalar FP select: `c ? a : b` (`fl.w32`: f32 else f64, `c: i32`).
    fsel,
    /// Scalar FP width convert (`fl.w32`: true = f64->f32, false = f32->f64).
    fcvt,
    /// Int -> FP (`fl.w32`: dst f32, `fl.signed`: signed, `aux`: src 32-bit if 1).
    fcvt_from_int,
    /// FP -> Int truncating/saturating (`fl.w32`: src f32, `fl.signed`: signed, `aux`: dst 32-bit if 1).
    fcvt_to_int,
    /// Scalar FP compare -> lazy `flags` (`fl.w32`: f32 else f64).
    flags_fcmp,

    // ---- Wave 2: AdvSIMD `v128` ops ---------------------------------------
    /// `v128` 64-bit immediate splat (`imm64[aux16]`; `aux`: 1 = both halves, 0 = lo only).
    vconst_splat64,
    /// Duplicate GPR `a: i64` into `v128` lanes (`aux = sz_log2 (0..3) | (q << 4)`).
    vdup_x,
    /// Extract 64-bit lane `aux` (0 or 1) from `a: v128` -> `i64`.
    vextract64,
    /// Replace 64-bit lane `aux` (0 or 1) of `a: v128` with `b: i64` -> `v128`.
    vins64,
    /// Bitwise vector binary (`aux`: 0=AND, 1=BIC, 2=ORR, 3=ORN, 4=EOR).
    vbit_bin,
    /// Bitwise select: `(a & b) | (~a & c)` (`BSL`).
    vbsl,
    /// Bitwise NOT (`v128`).
    vnot,
    /// Integer vector binary (`aux = elem_log2 (0..3) | (subop << 2)`, `fl.w32 = !q`).
    vint_bin,
    /// FP vector binary (`aux = (is_f64 << 4) | subop`, `fl.w32 = !q`).
    vfp_bin,
    /// Vector immediate shift (`aux = elem_log2 | (kind << 2)`, `aux16 = shift`, `fl.w32 = !q`).
    vshift_imm,
    /// Zero upper 64 bits of `a: v128`.
    vzero_hi,

    // ---- Wave 3: LSE Atomics ----------------------------------------------
    /// Aligned atomic load (`LDAR`/`LDAPUR`, `aux` = op_k, `a` = va, `b` = live flags, `aux16` = sz|ext).
    atomic_load,
    /// Aligned atomic store (`STLR`/`STLUR`, `aux` = op_k, `a` = va, `b` = val, `c` = live flags, `aux16` = sz).
    atomic_store,
    /// Aligned LSE RMW (`LDADD`/`LDCLR`/`LDEOR`/`LDSET`/`LDSMAX`/`LDSMIN`/`LDUMAX`/`LDUMIN`/`SWP`).
    /// `aux` = op_k, `a` = va, `b` = operand, `c` = live flags, `aux16 = sz_log2 | (lse_op << 2)`.
    atomic_rmw,
    /// Aligned LSE CAS (`aux` = op_k, `a` = va, `b` = expected, `c` = new_val, `aux16 = sz_log2`).
    atomic_cas,

    // ---- Wave 2B: Expanded AdvSIMD `v128` ops (KWIR) ----------------------
    /// 128-bit vector constant: `lo = imm64[aux16]`, `hi = imm64[aux16 + 1]`.
    vconst128,
    /// 16-byte shuffle of `(a: v128, b: v128)` by 16-byte mask in `imm64[aux16..aux16+2]`.
    /// `fl.w32 = !q` (zero upper 64 bits).
    vshuffle,
    /// Byte table lookup `i8x16.swizzle(a: v128, b: v128)` (index >= 16 -> 0).
    /// `fl.w32 = !q` (zero upper 64 bits).
    vswizzle,
    /// Extract lane `aux >> 2` of element `aux & 3` (0=B,1=H,2=S,3=D) from `a: v128` -> `i64`.
    /// `fl.signed`: sign-extend lane; `fl.w32`: zero-extend low 32 bits after sign-ext (`SMOV Wd`).
    vextract_lane,
    /// Insert low `8 << (aux & 3)` bits of `b: i64` into lane `aux >> 2` of `a: v128` -> `v128`.
    vins_lane,
    /// Integer vector unary (`aux = elem_log2 (0..3) | (subop << 2)`, `fl.w32 = !q`).
    /// subop: 0=abs, 1=neg, 2=cnt(popcnt B), 3=rbit(B), 4=clz(B/H/S), 5=cls(B/H/S).
    vint_un,
    /// Widen half of `a: v128` (`aux = narrow_elem (0..2) | (high << 2) | (unsigned << 3)`).
    vwiden,
    /// Widening multiply of half of `(a, b)` (`aux = narrow_elem (0..2) | (high << 2) | (unsigned << 3)`).
    vextmul,
    /// Pairwise widening add (`aux = narrow_elem (0..1) | (unsigned << 2)`, `fl.w32 = !q`).
    vextadd_p,
    /// Across-lane integer reduction (`aux = elem (0..2) | (kind << 2)`, `fl.w32 = !q`).
    /// kind: 0=addv, 1=smaxv, 2=sminv, 3=umaxv, 4=uminv, 5=saddlv, 6=uaddlv.
    vacross,
    /// Dot product accumulate: `a + dot4(b, c)` per 32-bit lane (`aux`: 0=SDOT, 1=UDOT; `fl.w32 = !q`).
    vdot,
    /// Register variable shift `[SU][R]SHL` (`aux = elem (0..3) | (signed << 2) | (round << 3)`, `fl.w32 = !q`).
    vshl_reg,
    /// Saturating binary/ternary (`fl.side_fx = true` for `FPSR.QC`; `aux = elem | (subop << 2)`).
    /// subop: 0=sqadd, 1=uqadd, 2=sqsub, 3=uqsub, 4=sqdmulh, 5=sqrdmulh, 6=sqdmull, 7=sqdmlal, 8=sqdmlsl.
    /// `fl.w32 = !q`, `fl.sub = is_scalar`, `fl.signed = is_high_half` (subops 6..8). `c = Vd` for 7..8 else `no_val`.
    vq_bin,
    /// Saturating unary/shift (`fl.side_fx = true` for `FPSR.QC`; `aux = elem | (subop << 2)`, `aux16 = sh`).
    /// subop: 0=sqabs, 1=sqneg, 2=sqshl, 3=uqshl, 4=sqshlu. `fl.w32 = !q`, `fl.sub = is_scalar`.
    vq_un,
    /// Saturating narrow (`fl.side_fx = true` for `FPSR.QC`; `aux = narrow_elem (0..2) | (x << 2)`, `aux16 = sh`).
    /// `x` bits: bit0=src_signed, bit1=dst_signed, bit2=round, bit3=scalar.
    /// `fl.w32 = !q`; when `!fl.w32` (`q == true`), `b = Vd` preserves low 64 bits; else `b = no_val`.
    vq_narrow,
    /// Vector FP fused multiply-add `c ± a*b` (`aux = (is_f64 << 4) | subop(0=fma,1=fnma)`).
    /// `fl.w32 = !q`, `fl.sub = is_scalar`, `fl.side_fx = exact`, `aux16 = op_k`.
    vfp_fma,
    /// Vector FP unary/rint/cvt/across (`aux = (is_f64 << 5) | subop(0..25)`).
    /// `fl.w32 = !q`, `fl.sub = is_scalar`, `fl.signed = high_half` (fcvtl2/fcvtn2),
    /// `fl.side_fx = exact`, `aux16 = op_k`. `b = Vd` only for fcvtn2 (`subop==21 && fl.signed`), else `no_val`.
    vfp_un,
    /// ARMv8 Crypto SHA-256 (`aux`: 0=SHA256H, 1=SHA256H2, 2=SHA256SU0, 3=SHA256SU1).
    /// Pure (`fl.side_fx = false`), type `.v128`: `a = Vd`, `b = Vn`, `c = Vm` (`no_val` for `SHA256SU0`).
    vsha256,
};

/// 12-byte compact flat IR instruction.
pub const Inst = struct {
    op: Op,
    ty: Ty,
    fl: InstFlags = .{},
    aux: u8 = 0,
    a: Val = no_val,
    b: Val = no_val,
    c: Val = no_val,
    aux16: u16 = 0,

    pub inline fn isPure(self: Inst) bool {
        return !self.fl.side_fx and self.op != .nop;
    }
};

/// Per-instruction operand last-use death flags (Zig `Liveness.zig`-inspired).
/// `dead_a`/`dead_b`/`dead_c` is true iff this instruction is the final
/// evaluation-order consumer of operand `a`/`b`/`c` (including through
/// transitive treeified subexpressions), enabling O(1) immediate local
/// recycling and stackification without growing `@sizeOf(Inst) > 12`.
pub const TombBits = packed struct(u8) {
    dead_a: bool = false,
    dead_b: bool = false,
    dead_c: bool = false,
    /// True iff the instruction's result is dead immediately after evaluation
    /// (either `uses == 0`, or single-use treeified inline).
    self_dead: bool = false,
    _pad: u4 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Inst) == 12);
    std.debug.assert(@sizeOf(TombBits) == 1);
    std.debug.assert(@intFromEnum(Op.vsha256) == 122);
}

/// Fixed-capacity flat IR buffer for one member (lives in `Emit.x.ir`).
/// Large arrays are left `undefined` until written so `Emit.init` never emits
/// a bulk `memset`/`memcpy` call on wasm64.
pub const IrBuf = struct {
    len: u16 = 0,
    n_imm: u16 = 0,
    overflow: bool = false,
    insts: [max_inst]Inst = undefined,
    imm64: [max_imm]u64 = undefined,
    /// Known-zero bitmask per SSA value: bit i == 0 guarantees bit i of value v
    /// is ALWAYS 0 at runtime (bit i == 1 means bit i may be 0 or 1).
    zmask: [max_inst]u64 = undefined,
    /// Consumer count per SSA value (populated by backward DCE pass).
    uses: [max_inst]u16 = undefined,
    /// Assigned Wasm local index, `loc_tree`, or `loc_none` (populated by lowerer).
    loc: [max_inst]u16 = undefined,
    /// Exact per-instruction operand last-use death flags (populated by `opt.backward`).
    tomb: [max_inst]TombBits = undefined,
    /// Per-op X0..X30/SP read & write bitmasks for `.legacy_op` (indexed by `inst.aux`),
    /// enabling `safeToSink` and coalescing across non-clobbering loads/stores/pure SIMD ops.
    op_rmask: [66]u32 = undefined,
    op_wmask: [66]u32 = undefined,
    /// Interval lattice scratch used by `opt.forward` (kept in `IrBuf` off the kernel stack).
    iv: IvStorage = .{},

    pub inline fn reset(self: *IrBuf) void {
        self.len = 0;
        self.n_imm = 0;
        self.overflow = false;
    }

    pub fn addImm(self: *IrBuf, v: u64) u16 {
        // Small linear dedup keeps the constant pool tiny (typically < 16 entries).
        for (0..self.n_imm) |i| {
            if (self.imm64[i] == v) return @intCast(i);
        }
        if (self.n_imm >= max_imm) {
            self.overflow = true;
            return 0;
        }
        const idx = self.n_imm;
        self.imm64[idx] = v;
        self.n_imm += 1;
        return idx;
    }

    /// Append or deduplicate a consecutive `(lo, hi)` 128-bit pair in `imm64[]`,
    /// returning the base index `idx` such that `imm64[idx] == lo` and `imm64[idx + 1] == hi`.
    pub fn addImmPair(self: *IrBuf, lo: u64, hi: u64) u16 {
        if (self.n_imm >= 2) {
            for (0..self.n_imm - 1) |i| {
                if (self.imm64[i] == lo and self.imm64[i + 1] == hi) return @intCast(i);
            }
        }
        if (self.n_imm + 2 > max_imm) {
            self.overflow = true;
            return 0;
        }
        const idx = self.n_imm;
        self.imm64[idx] = lo;
        self.imm64[idx + 1] = hi;
        self.n_imm += 2;
        return idx;
    }

    pub inline fn immOf(self: *const IrBuf, inst: Inst) u64 {
        return self.imm64[inst.aux16];
    }

    pub inline fn k32Val(inst: Inst) i32 {
        const u: u32 = @as(u32, inst.a) | (@as(u32, inst.b) << 16);
        return @bitCast(u);
    }

    pub fn append(self: *IrBuf, inst: Inst) Val {
        if (self.len >= max_inst) {
            self.overflow = true;
            return 0;
        }
        const id = self.len;
        self.insts[id] = inst;
        self.len += 1;
        return id;
    }

    pub fn k32(self: *IrBuf, v: i32) Val {
        const u: u32 = @bitCast(v);
        return self.append(.{
            .op = .k32,
            .ty = .i32,
            .a = @truncate(u),
            .b = @truncate(u >> 16),
        });
    }

    pub fn k64(self: *IrBuf, v: u64) Val {
        const idx = self.addImm(v);
        return self.append(.{
            .op = .k64,
            .ty = .i64,
            .aux16 = idx,
        });
    }

    pub fn pcRel(self: *IrBuf, delta: u64) Val {
        const idx = self.addImm(delta);
        return self.append(.{
            .op = .pc_rel,
            .ty = .i64,
            .aux16 = idx,
        });
    }

    pub fn un(self: *IrBuf, op: Op, ty: Ty, a: Val) Val {
        return self.append(.{ .op = op, .ty = ty, .a = a });
    }

    pub fn bin(self: *IrBuf, op: Op, ty: Ty, a: Val, b: Val) Val {
        return self.append(.{ .op = op, .ty = ty, .a = a, .b = b });
    }

    pub fn tri(self: *IrBuf, op: Op, ty: Ty, a: Val, b: Val, c: Val) Val {
        return self.append(.{ .op = op, .ty = ty, .a = a, .b = b, .c = c });
    }

    pub fn cmp32(self: *IrBuf, cc: Cmp, a: Val, b: Val) Val {
        return self.append(.{ .op = .cmp32, .ty = .i32, .aux = @intFromEnum(cc), .a = a, .b = b });
    }

    pub fn cmp64(self: *IrBuf, cc: Cmp, a: Val, b: Val) Val {
        return self.append(.{ .op = .cmp64, .ty = .i32, .aux = @intFromEnum(cc), .a = a, .b = b });
    }

    pub fn getX(self: *IrBuf, slot: u8) Val {
        return self.append(.{ .op = .get_x, .ty = .i64, .aux = slot });
    }

    pub fn setX(self: *IrBuf, slot: u8, v: Val) Val {
        return self.append(.{ .op = .set_x, .ty = .void, .fl = .{ .side_fx = true }, .aux = slot, .a = v });
    }

    pub fn getNzcv(self: *IrBuf) Val {
        return self.append(.{ .op = .get_nzcv, .ty = .i64 });
    }

    pub fn setNzcv(self: *IrBuf, v: Val) Val {
        return self.append(.{ .op = .set_nzcv, .ty = .void, .fl = .{ .side_fx = true }, .a = v });
    }

    /// Whether instruction `v` is a compile-time constant, returning its u64 value.
    pub fn constVal(self: *const IrBuf, v: Val) ?u64 {
        if (v == no_val or v >= self.len) return null;
        const inst = self.insts[v];
        return switch (inst.op) {
            .k64 => self.immOf(inst),
            .k32 => @as(u32, @bitCast(k32Val(inst))),
            else => null,
        };
    }

    pub const op_has_a: u8 = 1 << 0;
    pub const op_has_b: u8 = 1 << 1;
    pub const op_has_c: u8 = 1 << 2;
    pub const op_comm: u8 = 1 << 3;
    pub const op_gvn: u8 = 1 << 4;

    /// Compact 1-byte-per-op property table (`hasA`, `hasB`, `hasC`, commutative, GVN-eligible),
    /// replacing dozens of switch dispatches per IR instruction across `opt.zig`.
    pub const op_info: [@typeInfo(Op).@"enum".fields.len]u8 = blk: {
        var t: [@typeInfo(Op).@"enum".fields.len]u8 = @splat(0);
        for (@typeInfo(Op).@"enum".fields, 0..) |f, idx| {
            const op: Op = @enumFromInt(f.value);
            var m: u8 = 0;
            const ha = switch (op) {
                .nop, .k32, .k64, .pc_rel, .get_x, .get_nzcv, .legacy_op, .term_goto,
                .get_v, .get_f32, .get_f64, .term_svc, .vconst_splat64, .vconst128 => false,
                else => true,
            };
            const hb = switch (op) {
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .udiv32, .sdiv32, .cmp32, .sel32,
                .add64, .sub64, .mul64, .mulhu64, .mulhs64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .udiv64, .sdiv64, .cmp64, .sel64,
                .flags_sub, .flags_add, .flags_ccmp, .mem_load, .mem_store, .legacy_op, .side_exit, .term_goto, .term_cond, .term_indirect,
                .mem_load_v, .mem_store_v, .term_svc, .fadd, .fsub, .fmul, .fdiv, .fma, .fsel, .flags_fcmp,
                .vins64, .vbit_bin, .vbsl, .vint_bin, .vfp_bin,
                .atomic_load, .atomic_store, .atomic_rmw, .atomic_cas,
                .vshuffle, .vswizzle, .vins_lane, .vextmul, .vdot, .vshl_reg, .vq_bin, .vq_narrow, .vfp_fma, .vfp_un, .vsha256 => true,
                else => false,
            };
            const hc = switch (op) {
                .sel32, .sel64, .mem_store, .mem_store_v, .fma, .fsel, .vbsl,
                .atomic_store, .atomic_rmw, .atomic_cas,
                .vdot, .vq_bin, .vfp_fma, .vsha256 => true,
                else => false,
            };
            const cm = switch (op) {
                .add32, .mul32, .and32, .or32, .xor32, .add64, .mul64, .and64, .or64, .xor64 => true,
                else => false,
            };
            const gv = switch (op) {
                .k32, .k64,
                .add32, .sub32, .mul32, .and32, .or32, .xor32, .shl32, .shr_u32, .shr_s32, .rotr32, .clz32, .ctz32, .eqz32, .cmp32, .sel32,
                .add64, .sub64, .mul64, .and64, .or64, .xor64, .shl64, .shr_u64, .shr_s64, .rotr64, .clz64, .ctz64, .eqz64, .cmp64, .sel64,
                .wrap32, .zext32, .sext32, .sext8_64, .sext16_64, .sext32_64, .rev1 => true,
                else => false,
            };
            if (ha) m |= op_has_a;
            if (hb) m |= op_has_b;
            if (hc) m |= op_has_c;
            if (cm) m |= op_comm;
            if (gv) m |= op_gvn;
            t[idx] = m;
        }
        break :blk t;
    };

    /// Whether `inst` takes operand `a` as a `Val` (not encoded immediate).
    pub inline fn hasA(op: Op) bool {
        return (op_info[@intFromEnum(op)] & op_has_a) != 0;
    }
    pub inline fn hasB(op: Op) bool {
        return (op_info[@intFromEnum(op)] & op_has_b) != 0;
    }
    pub inline fn hasC(op: Op) bool {
        return (op_info[@intFromEnum(op)] & op_has_c) != 0;
    }
    pub inline fn isCommutative(op: Op) bool {
        return (op_info[@intFromEnum(op)] & op_comm) != 0;
    }
    pub inline fn isGvnEligible(op: Op) bool {
        return (op_info[@intFromEnum(op)] & op_gvn) != 0;
    }
};
