// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! `NativeJitCompiler`, `SpeedRecompiler`, ISA configuration, and precompiled code installation.

use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::control::ControlPlane;
use cranelift_codegen::ir::ExternalName;
use cranelift_codegen::isa::{CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::{Context, RelocTarget};
use std::collections::HashMap;
use std::sync::Arc;

use crate::abi::{
    NativeBlockFn, NativeCtx, TailEntryTrampoline, compile_tail_entry_trampoline,
};
use crate::arena::{
    NativeCodeArena, PC_REL_RELOC_NS, PcRelReloc, RelocLinkTarget, TAIL_LINK_CHUNK_LEN,
    TAIL_LINK_RELOC_NS, TailLink, TailLinkPool, TailLinkReloc, TailLinkSource,
    patch_pc_rel_relocations, patch_relocations,
};
use crate::builder::{BuildOpts, build_clif_function_inner, build_clif_region_v2_inner};
use crate::wire::{
    IrOp, KWIR_MAGIC, KWIR_VERSION, KWIR_VERSION_V2, WireError, decode_and_verify, rd_u16, rd_u32,
    rd_u64,
};

/// Magic bytes for serialized position-independent `RelocatableKwirArtifact` (`.kwbin`).
pub const KWRA_MAGIC: [u8; 4] = *b"KWRA";
/// Binary format version for `RelocatableKwirArtifact`.
pub const KWRA_VERSION: u32 = 2;
const KWRA_HEADER_SIZE: usize = 56;
const KWRA_MAX_CODE_LEN: usize = 16 * 1024 * 1024;
const KWRA_MAX_RELOCS: usize = 65_536;

const KWRA_FLAG_IS_REGION: u16 = 1 << 0;
const KWRA_FLAG_NO_BUDGET: u16 = 1 << 1;
const KWRA_FLAG_HAS_MEM: u16 = 1 << 2;
const KWRA_FLAG_IS_HW_MMU: u16 = 1 << 3;
const KWRA_FLAG_IS_SELF_LOOP: u16 = 1 << 4;
const KWRA_FLAG_HAS_SIDE_EXIT: u16 = 1 << 5;
const KWRA_FLAG_RO_SEALED: u16 = 1 << 6;
const KWRA_FLAG_PC_RELOCATABLE: u16 = 1 << 7;
const KWRA_ALLOWED_FLAGS: u16 = KWRA_FLAG_IS_REGION
    | KWRA_FLAG_NO_BUDGET
    | KWRA_FLAG_HAS_MEM
    | KWRA_FLAG_IS_HW_MMU
    | KWRA_FLAG_IS_SELF_LOOP
    | KWRA_FLAG_HAS_SIDE_EXIT
    | KWRA_FLAG_RO_SEALED
    | KWRA_FLAG_PC_RELOCATABLE;

/// Position-independent compiled native machine code artifact with `TailLink`
/// and ASLR `pc_base`-relative relocation tables, suitable for `.kwbin` disk
/// caching across process restarts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelocatableKwirArtifact {
    pub n_insn: u16,
    pub is_region: bool,
    pub n_members: u16,
    pub no_budget: bool,
    pub has_mem: bool,
    pub is_hw_mmu: bool,
    pub is_self_loop: bool,
    pub has_side_exit: bool,
    pub ro_sealed: bool,
    pub pc_relocatable: bool,
    /// `compiled_pc_base & 0xfff` when `pc_relocatable == true`, else exact `compiled_pc_base`.
    pub pc_base: u64,
    pub hw_perm_off: u32,
    pub cur_entry_off: u32,
    pub cur_off: u32,
    pub max_block_off: u32,
    pub link_targets: Vec<RelocLinkTarget>,
    pub relocs: Vec<TailLinkReloc>,
    pub pc_relocs: Vec<PcRelReloc>,
    pub code: Vec<u8>,
}

impl RelocatableKwirArtifact {
    /// Number of contiguous `TailLink` slots required when installing this artifact.
    #[inline]
    pub fn link_count(&self) -> usize {
        self.link_targets.len()
    }

    #[inline]
    pub fn is_pc_relocatable(&self) -> bool {
        self.pc_relocatable
    }

    #[inline]
    pub fn is_ro_sealed(&self) -> bool {
        self.ro_sealed
    }

    #[inline]
    pub fn is_region(&self) -> bool {
        self.is_region
    }

    #[inline]
    pub fn code_len(&self) -> usize {
        self.code.len()
    }

    #[inline]
    pub fn pc_base(&self) -> u64 {
        self.pc_base
    }

    /// Serialize into deterministic little-endian `KWRA` v2 binary format.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut flags = 0u16;
        if self.is_region {
            flags |= KWRA_FLAG_IS_REGION;
        }
        if self.no_budget {
            flags |= KWRA_FLAG_NO_BUDGET;
        }
        if self.has_mem {
            flags |= KWRA_FLAG_HAS_MEM;
        }
        if self.is_hw_mmu {
            flags |= KWRA_FLAG_IS_HW_MMU;
        }
        if self.is_self_loop {
            flags |= KWRA_FLAG_IS_SELF_LOOP;
        }
        if self.has_side_exit {
            flags |= KWRA_FLAG_HAS_SIDE_EXIT;
        }
        if self.ro_sealed {
            flags |= KWRA_FLAG_RO_SEALED;
        }
        if self.pc_relocatable {
            flags |= KWRA_FLAG_PC_RELOCATABLE;
        }

        let total = KWRA_HEADER_SIZE
            + self.link_targets.len() * 9
            + self.relocs.len() * 16
            + self.pc_relocs.len() * 12
            + self.code.len();
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&KWRA_MAGIC);
        out.extend_from_slice(&KWRA_VERSION.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&self.n_insn.to_le_bytes());
        out.extend_from_slice(&self.n_members.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // reserved
        out.extend_from_slice(&self.hw_perm_off.to_le_bytes());
        out.extend_from_slice(&self.cur_entry_off.to_le_bytes());
        out.extend_from_slice(&self.cur_off.to_le_bytes());
        out.extend_from_slice(&self.max_block_off.to_le_bytes());
        out.extend_from_slice(&(self.link_targets.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.relocs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.pc_relocs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.code.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.pc_base.to_le_bytes());

        for &target in &self.link_targets {
            match target {
                RelocLinkTarget::Dynamic => {
                    out.push(0u8);
                    out.extend_from_slice(&0u64.to_le_bytes());
                }
                RelocLinkTarget::PcRel(delta) => {
                    out.push(1u8);
                    out.extend_from_slice(&delta.to_le_bytes());
                }
            }
        }
        for r in &self.relocs {
            out.extend_from_slice(&r.code_offset.to_le_bytes());
            out.extend_from_slice(&r.link_index.to_le_bytes());
            out.extend_from_slice(&r.addend.to_le_bytes());
        }
        for r in &self.pc_relocs {
            out.extend_from_slice(&r.code_offset.to_le_bytes());
            out.extend_from_slice(&r.delta.to_le_bytes());
        }
        out.extend_from_slice(&self.code);
        out
    }

    /// Deserialize and strictly bounds-check a `KWRA` v2 binary artifact.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < KWRA_HEADER_SIZE {
            return Err(WireError::Truncated);
        }
        if bytes[0..4] != KWRA_MAGIC {
            return Err(WireError::BadMagic(rd_u32(bytes, 0)));
        }
        let version = rd_u32(bytes, 4);
        if version != KWRA_VERSION {
            return Err(WireError::BadVersion(version as u16));
        }
        let flags = rd_u16(bytes, 8);
        if (flags & !KWRA_ALLOWED_FLAGS) != 0 {
            return Err(WireError::InvalidRegionHeader("unknown KWRA flags"));
        }
        let n_insn = rd_u16(bytes, 10);
        let n_members = rd_u16(bytes, 12);
        let reserved16 = rd_u16(bytes, 14);
        let hw_perm_off = rd_u32(bytes, 16);
        let cur_entry_off = rd_u32(bytes, 20);
        let cur_off = rd_u32(bytes, 24);
        let max_block_off = rd_u32(bytes, 28);
        let link_count = rd_u32(bytes, 32) as usize;
        let reloc_count = rd_u32(bytes, 36) as usize;
        let pc_reloc_count = rd_u32(bytes, 40) as usize;
        let code_len = rd_u32(bytes, 44) as usize;
        let pc_base = rd_u64(bytes, 48);

        if reserved16 != 0 {
            return Err(WireError::InvalidRegionHeader("non-zero KWRA reserved field"));
        }
        if code_len == 0 || code_len > KWRA_MAX_CODE_LEN {
            return Err(WireError::InvalidRegionHeader("KWRA code_len out of range"));
        }
        if link_count > TAIL_LINK_CHUNK_LEN {
            return Err(WireError::InvalidRegionHeader("KWRA link_count exceeds chunk"));
        }
        if reloc_count > KWRA_MAX_RELOCS {
            return Err(WireError::InvalidRegionHeader("KWRA reloc_count too large"));
        }
        if pc_reloc_count > KWRA_MAX_RELOCS {
            return Err(WireError::InvalidRegionHeader("KWRA pc_reloc_count too large"));
        }
        if reloc_count > 0 && link_count == 0 {
            return Err(WireError::InvalidRegionHeader(
                "KWRA relocs present with link_count == 0",
            ));
        }
        let pc_relocatable = (flags & KWRA_FLAG_PC_RELOCATABLE) != 0;
        if !pc_relocatable && pc_reloc_count > 0 {
            return Err(WireError::InvalidRegionHeader(
                "KWRA pc_relocs present without PC_RELOCATABLE flag",
            ));
        }
        if pc_relocatable && (pc_base & !0xfff) != 0 {
            return Err(WireError::InvalidRegionHeader(
                "KWRA pc_relocatable artifact pc_base must be page offset <= 0xfff",
            ));
        }

        let targets_bytes = link_count
            .checked_mul(9)
            .ok_or(WireError::Truncated)?;
        let relocs_bytes = reloc_count
            .checked_mul(16)
            .ok_or(WireError::Truncated)?;
        let pc_relocs_bytes = pc_reloc_count
            .checked_mul(12)
            .ok_or(WireError::Truncated)?;
        let expected_total = KWRA_HEADER_SIZE
            .checked_add(targets_bytes)
            .and_then(|v| v.checked_add(relocs_bytes))
            .and_then(|v| v.checked_add(pc_relocs_bytes))
            .and_then(|v| v.checked_add(code_len))
            .ok_or(WireError::Truncated)?;
        if bytes.len() != expected_total {
            return Err(WireError::Truncated);
        }

        let mut off = KWRA_HEADER_SIZE;
        let mut link_targets = Vec::with_capacity(link_count);
        for _ in 0..link_count {
            let kind = bytes[off];
            let val = rd_u64(bytes, off + 1);
            off += 9;
            match kind {
                0 => {
                    if val != 0 {
                        return Err(WireError::InvalidRegionHeader(
                            "KWRA Dynamic link target has non-zero payload",
                        ));
                    }
                    link_targets.push(RelocLinkTarget::Dynamic);
                }
                1 => link_targets.push(RelocLinkTarget::PcRel(val)),
                _ => {
                    return Err(WireError::InvalidRegionHeader(
                        "unknown KWRA link target kind",
                    ));
                }
            }
        }
        let mut relocs = Vec::with_capacity(reloc_count);
        for _ in 0..reloc_count {
            let code_offset = rd_u32(bytes, off);
            let link_index = rd_u32(bytes, off + 4);
            let addend = rd_u64(bytes, off + 8) as i64;
            off += 16;
            if (link_index as usize) >= link_count {
                return Err(WireError::InvalidRegionHeader("KWRA reloc link_index OOB"));
            }
            if (code_offset as usize)
                .checked_add(8)
                .is_none_or(|end| end > code_len)
            {
                return Err(WireError::InvalidRegionHeader("KWRA reloc code_offset OOB"));
            }
            relocs.push(TailLinkReloc {
                code_offset,
                link_index,
                addend,
            });
        }
        let mut pc_relocs = Vec::with_capacity(pc_reloc_count);
        for _ in 0..pc_reloc_count {
            let code_offset = rd_u32(bytes, off);
            let delta = rd_u64(bytes, off + 4);
            off += 12;
            if (code_offset as usize)
                .checked_add(8)
                .is_none_or(|end| end > code_len)
            {
                return Err(WireError::InvalidRegionHeader(
                    "KWRA pc_reloc code_offset OOB",
                ));
            }
            pc_relocs.push(PcRelReloc { code_offset, delta });
        }
        let code = bytes[off..off + code_len].to_vec();

        Ok(Self {
            n_insn,
            is_region: (flags & KWRA_FLAG_IS_REGION) != 0,
            n_members,
            no_budget: (flags & KWRA_FLAG_NO_BUDGET) != 0,
            has_mem: (flags & KWRA_FLAG_HAS_MEM) != 0,
            is_hw_mmu: (flags & KWRA_FLAG_IS_HW_MMU) != 0,
            is_self_loop: (flags & KWRA_FLAG_IS_SELF_LOOP) != 0,
            has_side_exit: (flags & KWRA_FLAG_HAS_SIDE_EXIT) != 0,
            ro_sealed: (flags & KWRA_FLAG_RO_SEALED) != 0,
            pc_relocatable,
            pc_base,
            hw_perm_off,
            cur_entry_off,
            cur_off,
            max_block_off,
            link_targets,
            relocs,
            pc_relocs,
            code,
        })
    }
}

/// Deterministic 128-bit FNV-1a-based fingerprint (32 lowercase hex chars) over
/// host arch/OS, Cranelift version, KWIR ABI version, host ISA CPU features,
/// and all codegen-affecting `NativeJitTuning` parameters.
pub(crate) fn compute_isa_abi_fingerprint(
    isa: &dyn TargetIsa,
    tuning: NativeJitTuning,
    effective_opt_level: &str,
    sw_same_base_cache: bool,
) -> String {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 ^= (b as u64).wrapping_add(0x9e);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3).rotate_left(7);
        }
        h1 ^= 0xff;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 ^= 0x55;
        h2 = h2.wrapping_mul(0x0000_0100_0000_01b3);
    };

    feed(b"kwemu-clif-abi-v1");
    feed(host_triple_name().as_bytes());
    feed(b"cranelift-0.139.1");
    feed(effective_opt_level.as_bytes());
    feed(tuning.regalloc.as_bytes());
    feed(&[
        tuning.alias_analysis as u8,
        tuning.licm as u8,
        tuning.unwind_info as u8,
        tuning.preserve_frame_pointers as u8,
        tuning.enable_probestack as u8,
        tuning.spectre_mitigations as u8,
        tuning.pauth as u8,
        tuning.func_align_log2,
        tuning.bb_padding_log2_minus_one,
        tuning.full_hw_perm as u8,
        tuning.va_limit_is_4gib as u8,
        tuning.v1_tail_links as u8,
        sw_same_base_cache as u8,
    ]);
    for flag in isa.isa_flags() {
        feed(flag.name.as_bytes());
        feed(flag.value_string().as_bytes());
    }
    format!("{h1:016x}{h2:016x}")
}

fn extract_relocs(
    ctx: &Context,
    relocs: &[cranelift_codegen::MachReloc],
    link_count: usize,
    pc_rel_deltas: &[u64],
    code_len: usize,
) -> Result<(Vec<TailLinkReloc>, Vec<PcRelReloc>), WireError> {
    let mut tail_relocs = Vec::new();
    let mut pc_relocs = Vec::new();
    let user_funcs = &ctx.func.params.user_named_funcs();
    for r in relocs {
        if r.kind != Reloc::Abs8 {
            return Err(WireError::CodegenError(format!(
                "unsupported relocation kind {:?} in relocatable KWIR block",
                r.kind
            )));
        }
        let RelocTarget::ExternalName(ExternalName::User(uref)) = r.target else {
            return Err(WireError::CodegenError(format!(
                "unexpected relocation target {:?} in relocatable KWIR block",
                r.target
            )));
        };
        if (r.offset as usize)
            .checked_add(8)
            .is_none_or(|end| end > code_len)
        {
            return Err(WireError::CodegenError(format!(
                "relocation offset {}+8 out of bounds (code_len {code_len})",
                r.offset
            )));
        }
        let ext = &user_funcs[uref];
        match ext.namespace {
            TAIL_LINK_RELOC_NS => {
                if (ext.index as usize) >= link_count {
                    return Err(WireError::CodegenError(format!(
                        "relocation link index {} out of bounds (count {link_count})",
                        ext.index
                    )));
                }
                tail_relocs.push(TailLinkReloc {
                    code_offset: r.offset,
                    link_index: ext.index,
                    addend: r.addend,
                });
            }
            PC_REL_RELOC_NS => {
                let Some(&base_delta) = pc_rel_deltas.get(ext.index as usize) else {
                    return Err(WireError::CodegenError(format!(
                        "pc_rel relocation index {} out of bounds (count {})",
                        ext.index,
                        pc_rel_deltas.len()
                    )));
                };
                pc_relocs.push(PcRelReloc {
                    code_offset: r.offset,
                    delta: base_delta.wrapping_add(r.addend as u64),
                });
            }
            other => {
                return Err(WireError::CodegenError(format!(
                    "unexpected external symbol namespace {other} in relocatable KWIR block"
                )));
            }
        }
    }
    Ok((tail_relocs, pc_relocs))
}

/// Metadata returned by `NativeJitCompiler::compile_kwir`.
#[derive(Debug, Clone, Copy)]
pub struct CompiledNativeBlock {
    pub func: NativeBlockFn,
    pub code_len: usize,
    pub has_mem: bool,
    pub is_hw_mmu: bool,
    pub is_self_loop: bool,
    pub has_side_exit: bool,
    pub hw_perm_off: u32,
    pub is_region: bool,
    pub n_members: u16,
    pub cur_entry_off: u32,
    pub cur_off: u32,
    pub n_insn: u16,
    pub no_budget: bool,
    pub ro_sealed: bool,
    pub max_block_off: u32,
    pub link_start: u32,
    pub link_end: u32,
}


/// Tunable Cranelift pass & ISA codegen parameters for `NativeJitCompiler`.
#[derive(Debug, Clone, Copy)]
pub struct NativeJitTuning {
    pub opt_level: &'static str,
    pub regalloc: &'static str,
    pub alias_analysis: bool,
    pub licm: bool,
    pub enable_verifier: bool,
    pub unwind_info: bool,
    pub preserve_frame_pointers: bool,
    pub enable_probestack: bool,
    pub spectre_mitigations: bool,
    pub pauth: bool,
    pub func_align_log2: u8,
    pub bb_padding_log2_minus_one: u8,
    /// True when the runtime guarantees `hw_perm` is `(1 << 20) + 2` bytes with
    /// a 2-byte zero sentinel at `1 << 20` and `hw_va_limit <= (1 << 32)`,
    /// enabling single-branch `uload16` guards with zero mapped-straddle hand-backs.
    pub full_hw_perm: bool,
    /// True when the runtime additionally guarantees `hw_va_limit == (1 << 32)`
    /// (4 GiB exact aperture), replacing `cmp va, va_limit` with `(va >> 32) | perm_fail`
    /// (`orr xF, xP, xVa, lsr #32` on ARM64). Defaults to `false` so unit tests with
    /// smaller apertures remain valid without changing `va_limit`.
    pub va_limit_is_4gib: bool,
    /// Opt-in `TailLink` emission for straight-line `v1` single blocks (`!is_self_loop()`,
    /// both `ro_sealed` and `!ro_sealed`). `v1 self_loop`s are always excluded to avoid
    /// `regalloc2::ion` spill pressure on tight inner loops (e.g. DGEMM / SHA-256).
    /// Defaults to `false`.
    pub v1_tail_links: bool,
}

impl Default for NativeJitTuning {
    fn default() -> Self {
        Self {
            // Zig `opt.zig` (`for_wire`) already performs SSA forwarding, constant
            // folding, lazy flag folding, 32-bit narrowing, and DCE/DSE. Skipping
            // Cranelift's egraph pass (`none`) while keeping `backtracking` regalloc2
            // cuts compile time by ~25-45% and avoids LICM register-pressure spills.
            opt_level: "none",
            regalloc: "backtracking",
            alias_analysis: true,
            licm: true,
            enable_verifier: cfg!(debug_assertions),
            unwind_info: false,
            preserve_frame_pointers: false,
            enable_probestack: false,
            spectre_mitigations: false,
            pauth: false,
            func_align_log2: 4,
            bb_padding_log2_minus_one: 0,
            full_hw_perm: false,
            va_limit_is_4gib: false,
            v1_tail_links: false,
        }
    }
}


/// Host target triple string for `cranelift_codegen::isa::lookup_by_name`.
pub(crate) fn host_triple_name() -> &'static str {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        "aarch64-apple-darwin"
    }
    #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
    {
        "x86_64-apple-darwin"
    }
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        "aarch64-unknown-linux-gnu"
    }
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        "x86_64-unknown-linux-gnu"
    }
    #[cfg(all(target_arch = "x86_64", target_os = "windows"))]
    {
        "x86_64-pc-windows-msvc"
    }
    #[cfg(all(target_arch = "aarch64", target_os = "windows"))]
    {
        "aarch64-pc-windows-msvc"
    }
}

/// Reusable direct `KWIR` -> Cranelift -> native machine code compiler.
/// Keeps a primary `TargetIsa` (default `none + backtracking` for fast v2
/// region compilation), an optional `speed` `TargetIsa` for tiny hot `v1`
/// `self_loop`s (`<= 128` insts), a host `extern "C"` -> `CallConv::Tail`
/// entry trampoline, a stable-address `TailLinkPool`, one reusable
/// `cranelift_codegen::Context`, and one `NativeCodeArena`.
pub struct NativeJitCompiler {
    pub(crate) isa: Arc<dyn TargetIsa>,
    pub(crate) isa_speed: Option<Arc<dyn TargetIsa>>,
    pub(crate) ctx: Context,
    pub(crate) ctrl: ControlPlane,
    pub(crate) arena: NativeCodeArena,
    pub(crate) tail_entry: TailEntryTrampoline,
    pub(crate) tail_links: TailLinkPool,
    /// Maps live compiled native block `func as usize` -> `(link_start, link_end)`
    /// so `free_block` automatically recycles the block's `TailLink` range when
    /// all blocks sharing that range (Tier-0 + Tier-1) have been freed.
    pub(crate) block_links: HashMap<usize, (u32, u32)>,
    /// Reference count per live `(link_start, link_end)` range so Tier-0 and
    /// hot-swapped Tier-1 code can safely share one contiguous `TailLink` slice
    /// with 100% zero-UAF recycling in any free order.
    pub(crate) link_range_refs: HashMap<(u32, u32), u32>,
    pub(crate) tuning: NativeJitTuning,
    pub(crate) func_align_log2: u8,
    pub(crate) full_hw_perm: bool,
    pub(crate) va_limit_is_4gib: bool,
    pub(crate) next_id: u32,
}


pub(crate) fn build_target_isa(
    tuning: NativeJitTuning,
    opt_level: &str,
) -> Result<Arc<dyn TargetIsa>, WireError> {
    let mut flag_builder = settings::builder();
    let set = |b: &mut settings::Builder, k: &str, v: &str| -> Result<(), WireError> {
        b.set(k, v)
            .map_err(|e| WireError::CodegenError(format!("{k}={v}: {e}")))
    };
    set(&mut flag_builder, "opt_level", opt_level)?;
    set(&mut flag_builder, "regalloc_algorithm", tuning.regalloc)?;
    set(
        &mut flag_builder,
        "enable_alias_analysis",
        if tuning.alias_analysis { "true" } else { "false" },
    )?;
    set(
        &mut flag_builder,
        "enable_licm",
        if tuning.licm { "true" } else { "false" },
    )?;
    set(
        &mut flag_builder,
        "enable_verifier",
        if tuning.enable_verifier { "true" } else { "false" },
    )?;
    set(
        &mut flag_builder,
        "unwind_info",
        if tuning.unwind_info { "true" } else { "false" },
    )?;
    set(
        &mut flag_builder,
        "preserve_frame_pointers",
        if tuning.preserve_frame_pointers {
            "true"
        } else {
            "false"
        },
    )?;
    set(
        &mut flag_builder,
        "enable_probestack",
        if tuning.enable_probestack {
            "true"
        } else {
            "false"
        },
    )?;
    let spec_str = if tuning.spectre_mitigations {
        "true"
    } else {
        "false"
    };
    set(
        &mut flag_builder,
        "enable_heap_access_spectre_mitigation",
        spec_str,
    )?;
    set(
        &mut flag_builder,
        "enable_table_access_spectre_mitigation",
        spec_str,
    )?;
    if tuning.func_align_log2 > 0 {
        let align_s = tuning.func_align_log2.to_string();
        set(&mut flag_builder, "log2_min_function_alignment", &align_s)?;
    }
    if tuning.bb_padding_log2_minus_one > 0 {
        let pad_s = tuning.bb_padding_log2_minus_one.to_string();
        set(&mut flag_builder, "bb_padding_log2_minus_one", &pad_s)?;
    }

    let flags = settings::Flags::new(flag_builder);
    let mut isa_builder = cranelift_codegen::isa::lookup_by_name(host_triple_name())
        .map_err(|e| WireError::CodegenError(e.to_string()))?;

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("lse") {
            let _ = isa_builder.set("has_lse", "true");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let _ = isa_builder.set("has_dotprod", "true");
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            let _ = isa_builder.set("has_i8mm", "true");
        }
        if std::arch::is_aarch64_feature_detected!("fp16") {
            let _ = isa_builder.set("has_fp16", "true");
        }
        if !tuning.pauth {
            let _ = isa_builder.set("sign_return_address", "false");
        }
        if !tuning.spectre_mitigations {
            let _ = isa_builder.set("use_csdb", "false");
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        for (feat, flag) in [
            (std::arch::is_x86_feature_detected!("sse3"), "has_sse3"),
            (std::arch::is_x86_feature_detected!("ssse3"), "has_ssse3"),
            (std::arch::is_x86_feature_detected!("sse4.1"), "has_sse41"),
            (std::arch::is_x86_feature_detected!("sse4.2"), "has_sse42"),
            (std::arch::is_x86_feature_detected!("popcnt"), "has_popcnt"),
            (std::arch::is_x86_feature_detected!("avx"), "has_avx"),
            (std::arch::is_x86_feature_detected!("avx2"), "has_avx2"),
            (std::arch::is_x86_feature_detected!("bmi1"), "has_bmi1"),
            (std::arch::is_x86_feature_detected!("bmi2"), "has_bmi2"),
            (std::arch::is_x86_feature_detected!("fma"), "has_fma"),
            (std::arch::is_x86_feature_detected!("lzcnt"), "has_lzcnt"),
        ] {
            if feat {
                let _ = isa_builder.set(flag, "true");
            }
        }
    }

    isa_builder
        .finish(flags)
        .map_err(|e| WireError::CodegenError(e.to_string()))
}

impl NativeJitCompiler {
    pub fn new(opt_level: &str) -> Result<Self, WireError> {
        let opt_static = match opt_level {
            "none" => "none",
            "speed_and_size" => "speed_and_size",
            _ => "speed",
        };
        Self::with_tuning(NativeJitTuning {
            opt_level: opt_static,
            ..NativeJitTuning::default()
        })
    }

    /// Build a standalone `opt_level = "speed"` `TargetIsa` (with alias analysis,
    /// LICM, and backtracking regalloc enabled) for background Tier-1 recompilation.
    pub fn build_speed_isa(tuning: NativeJitTuning) -> Result<Arc<dyn TargetIsa>, WireError> {
        let speed_tuning = NativeJitTuning {
            opt_level: "speed",
            regalloc: "backtracking",
            alias_analysis: true,
            licm: true,
            ..tuning
        };
        build_target_isa(speed_tuning, "speed")
    }

    pub fn with_tuning(tuning: NativeJitTuning) -> Result<Self, WireError> {
        let isa = build_target_isa(tuning, tuning.opt_level)?;
        let isa_speed: Option<Arc<dyn TargetIsa>> = None;
        let mut ctx = Context::new();
        let mut ctrl = ControlPlane::default();
        let mut arena = NativeCodeArena::new();
        let tail_entry = compile_tail_entry_trampoline(&*isa, &mut ctx, &mut ctrl, &mut arena)?;

        Ok(Self {
            isa,
            isa_speed,
            ctx,
            ctrl,
            arena,
            tail_entry,
            tail_links: TailLinkPool::new(),
            block_links: HashMap::new(),
            link_range_refs: HashMap::new(),
            tuning,
            func_align_log2: tuning.func_align_log2,
            full_hw_perm: tuning.full_hw_perm,
            va_limit_is_4gib: tuning.va_limit_is_4gib,
            next_id: 0,
        })
    }

    /// Tuning parameters used by this compiler.
    #[inline]
    pub fn tuning(&self) -> NativeJitTuning {
        self.tuning
    }

    /// Deterministic 32-hex-char ISA/ABI/tuning fingerprint for `.kwbin` cache keying.
    pub fn isa_abi_fingerprint(&self) -> String {
        compute_isa_abi_fingerprint(
            &*self.isa,
            self.tuning,
            self.tuning.opt_level,
            self.tuning.opt_level == "speed",
        )
    }

    /// Compile a `KWIR` v1/v2 stream into BOTH a live executable `CompiledNativeBlock`
    /// AND a position-independent `RelocatableKwirArtifact` in a SINGLE Cranelift
    /// compilation pass (zero double-compilation).
    pub fn compile_kwir_relocatable(
        &mut self,
        bytes: &[u8],
    ) -> Result<(CompiledNativeBlock, RelocatableKwirArtifact), WireError> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let sw_same_base_cache = self.tuning.opt_level == "speed";
        let (artifact, compiled_pc_base) = compile_kwir_relocatable_inner(
            &*self.isa,
            self.isa_speed.as_deref(),
            &mut self.ctx,
            &mut self.ctrl,
            self.tuning,
            sw_same_base_cache,
            id,
            bytes,
        )?;
        let blk = self.install_relocatable_artifact_at(&artifact, compiled_pc_base)?;
        Ok((blk, artifact))
    }

    fn validate_install_pc_base(
        artifact: &RelocatableKwirArtifact,
        new_pc_base: u64,
    ) -> Result<(), WireError> {
        if artifact.is_pc_relocatable() {
            if (new_pc_base & 0xfff) != (artifact.pc_base & 0xfff) {
                return Err(WireError::CodegenError(format!(
                    "install_relocatable_artifact_at: page offset mismatch (new_pc_base={new_pc_base:#x}, expected page offset={:#x})",
                    artifact.pc_base & 0xfff
                )));
            }
        } else if new_pc_base != artifact.pc_base {
            return Err(WireError::CodegenError(format!(
                "install_relocatable_artifact_at: non-relocatable pc_base mismatch (new_pc_base={new_pc_base:#x}, artifact.pc_base={:#x})",
                artifact.pc_base
            )));
        }
        Ok(())
    }

    /// Install a previously serialized `RelocatableKwirArtifact` at guest base
    /// `new_pc_base` into this compiler's `NativeCodeArena` and `TailLinkPool`,
    /// allocating fresh contiguous `TailLink` slots, patching both `TailLinkReloc`s
    /// and `PcRelReloc`s, and enforcing W^X + icache flush.
    pub fn install_relocatable_artifact_at(
        &mut self,
        artifact: &RelocatableKwirArtifact,
        new_pc_base: u64,
    ) -> Result<CompiledNativeBlock, WireError> {
        if artifact.code.is_empty() {
            return Err(WireError::CodegenError(
                "install_relocatable_artifact_at: empty code buffer".into(),
            ));
        }
        Self::validate_install_pc_base(artifact, new_pc_base)?;
        let link_count = artifact.link_targets.len();
        if link_count > TAIL_LINK_CHUNK_LEN {
            return Err(WireError::CodegenError(format!(
                "install_relocatable_artifact_at: link_count {link_count} exceeds chunk size"
            )));
        }
        let (link_start, link_end, link_base) = if link_count > 0 {
            let (s, base) = self.tail_links.alloc_contiguous(link_count);
            for (i, &target) in artifact.link_targets.iter().enumerate() {
                let target_pc = match target {
                    RelocLinkTarget::Dynamic => 0,
                    RelocLinkTarget::PcRel(delta) => new_pc_base.wrapping_add(delta),
                };
                unsafe {
                    *base.add(i) = TailLink {
                        target_fn: 0,
                        target_pc,
                        entry_and_ninsn: 0,
                        slot_word: 0,
                    };
                }
            }
            (s, s + link_count as u32, base as usize)
        } else {
            (0, 0, 0)
        };

        let emit_res = if artifact.relocs.is_empty() && artifact.pc_relocs.is_empty() {
            self.arena
                .emit_code_aligned(&artifact.code, self.func_align_log2)
        } else {
            let mut patched = artifact.code.clone();
            if let Err(e) =
                patch_relocations(&mut patched, link_base, link_count, &artifact.relocs)
                    .and_then(|()| {
                        patch_pc_rel_relocations(&mut patched, new_pc_base, &artifact.pc_relocs)
                    })
            {
                if link_start < link_end {
                    self.tail_links.free_range(link_start, link_end);
                }
                return Err(e);
            }
            self.arena.emit_code_aligned(&patched, self.func_align_log2)
        };

        let func_ptr = match emit_res {
            Ok(fp) => fp,
            Err(e) => {
                if link_start < link_end {
                    self.tail_links.free_range(link_start, link_end);
                }
                return Err(e);
            }
        };
        if link_start < link_end {
            let range = (link_start, link_end);
            self.block_links.insert(func_ptr as usize, range);
            *self.link_range_refs.entry(range).or_insert(0) += 1;
        }
        Ok(CompiledNativeBlock {
            func: func_ptr,
            code_len: artifact.code.len(),
            has_mem: artifact.has_mem,
            is_hw_mmu: artifact.is_hw_mmu,
            is_self_loop: artifact.is_self_loop,
            has_side_exit: artifact.has_side_exit,
            hw_perm_off: artifact.hw_perm_off,
            is_region: artifact.is_region,
            n_members: artifact.n_members,
            cur_entry_off: artifact.cur_entry_off,
            cur_off: artifact.cur_off,
            n_insn: artifact.n_insn,
            no_budget: artifact.no_budget,
            ro_sealed: artifact.ro_sealed,
            max_block_off: artifact.max_block_off,
            link_start,
            link_end,
        })
    }

    /// Install a previously serialized `RelocatableKwirArtifact` at its stored
    /// `artifact.pc_base` (backward-compatible wrapper around `install_relocatable_artifact_at`).
    pub fn install_relocatable_artifact(
        &mut self,
        artifact: &RelocatableKwirArtifact,
    ) -> Result<CompiledNativeBlock, WireError> {
        self.install_relocatable_artifact_at(artifact, artifact.pc_base)
    }

    /// Install a `RelocatableKwirArtifact` (e.g. from `SpeedRecompiler::recompile_relocatable`)
    /// at guest base `new_pc_base` by patching both `TailLinkReloc`s and `PcRelReloc`s
    /// against an existing live `template`'s contiguous `[link_start, link_end)` range
    /// and sharing its refcount.
    pub fn install_relocatable_artifact_with_existing_links_at(
        &mut self,
        artifact: &RelocatableKwirArtifact,
        template: CompiledNativeBlock,
        new_pc_base: u64,
    ) -> Result<CompiledNativeBlock, WireError> {
        if artifact.code.is_empty() {
            return Err(WireError::CodegenError(
                "install_relocatable_artifact_with_existing_links_at: empty code buffer".into(),
            ));
        }
        Self::validate_install_pc_base(artifact, new_pc_base)?;
        let range = (template.link_start, template.link_end);
        let (base, len) = self.link_range_base_ptr(range.0, range.1).ok_or_else(|| {
            WireError::CodegenError(
                "install_relocatable_artifact_with_existing_links_at: template link range not live"
                    .into(),
            )
        })?;
        if len != artifact.link_targets.len() {
            return Err(WireError::CodegenError(format!(
                "install_relocatable_artifact_with_existing_links_at: link count mismatch (artifact {}, template {len})",
                artifact.link_targets.len()
            )));
        }
        if artifact.relocs.is_empty() && artifact.pc_relocs.is_empty() {
            return self.install_precompiled_code(&artifact.code, template);
        }
        let mut patched = artifact.code.clone();
        patch_relocations(&mut patched, base as usize, len, &artifact.relocs)?;
        patch_pc_rel_relocations(&mut patched, new_pc_base, &artifact.pc_relocs)?;
        self.install_precompiled_code(&patched, template)
    }

    /// Install a `RelocatableKwirArtifact` against an existing live `template`'s
    /// contiguous `[link_start, link_end)` range at `artifact.pc_base`
    /// (backward-compatible wrapper around `install_relocatable_artifact_with_existing_links_at`).
    pub fn install_relocatable_artifact_with_existing_links(
        &mut self,
        artifact: &RelocatableKwirArtifact,
        template: CompiledNativeBlock,
    ) -> Result<CompiledNativeBlock, WireError> {
        self.install_relocatable_artifact_with_existing_links_at(
            artifact,
            template,
            artifact.pc_base,
        )
    }

    /// Snapshot the contiguous `(base_ptr, count)` of a live `[start, end)` link range
    /// for lock-free background Tier-1 recompilation.
    #[inline]
    pub fn link_range_base_ptr(&self, start: u32, end: u32) -> Option<(*mut TailLink, usize)> {
        if start < end && !self.link_range_refs.contains_key(&(start, end)) {
            return None;
        }
        self.tail_links.range_base_ptr(start, end)
    }

    /// Emit precompiled Tier-1 machine code bytes (produced off-thread by
    /// `compile_kwir_to_bytes_with_existing_links` / `SpeedRecompiler`) into the
    /// executable arena with proper W^X + icache flush, retaining a shared refcount
    /// on `template.link_start..template.link_end` so `TailLinkPool` never frees
    /// the link range until BOTH Tier-0 and Tier-1 blocks are freed via `free_block`.
    pub fn install_precompiled_code(
        &mut self,
        code: &[u8],
        template: CompiledNativeBlock,
    ) -> Result<CompiledNativeBlock, WireError> {
        let range = (template.link_start, template.link_end);
        if range.0 < range.1 && !self.link_range_refs.contains_key(&range) {
            return Err(WireError::CodegenError(
                "install_precompiled_code: template link range is no longer live".into(),
            ));
        }
        let func_ptr = self.arena.emit_code_aligned(code, self.func_align_log2)?;
        if range.0 < range.1 {
            self.block_links.insert(func_ptr as usize, range);
            *self.link_range_refs.entry(range).or_insert(0) += 1;
        }
        Ok(CompiledNativeBlock {
            func: func_ptr,
            code_len: code.len(),
            ..template
        })
    }

    /// Host `extern "C"` -> `CallConv::Tail` entry trampoline.
    #[inline]
    pub fn entry_trampoline(&self) -> TailEntryTrampoline {
        self.tail_entry
    }

    /// Invoke a compiled `CallConv::Tail` native block safely from Rust.
    #[inline]
    pub unsafe fn call_block(
        &self,
        func: NativeBlockFn,
        ctx: &mut NativeCtx,
        jl: i64,
    ) -> i64 {
        ctx.cur_fn = func as usize;
        let entry_m = ctx.cur_entry;
        unsafe { (self.tail_entry)(func, ctx as *mut NativeCtx, jl, entry_m) }
    }

    /// Clear outgoing `TailLink`s for a block's link range (e.g. on eviction or
    /// `kwir_cache` reuse into an open region slot).
    pub fn clear_link_range(&mut self, start: u32, end: u32) {
        self.tail_links.clear_range(start, end);
    }

    /// Compile-time pre-linking: patch every unlinked static `TailLink` in
    /// `[start, end)` whose `target_pc != 0` resolves via `resolve(target_pc)`
    /// to `(tidx, target_fn, entry_m, eff_ninsn, slot_word)`.
    ///
    /// Returns all newly patched `(tidx, link_ptr as usize)` pairs so the host
    /// can register them in `slot_incoming_links` for 100% SMC safety.
    pub fn prelink_range<F>(&mut self, start: u32, end: u32, mut resolve: F) -> Vec<(u32, usize)>
    where
        F: FnMut(u64) -> Option<(u32, usize, u32, u32, u32)>,
    {
        let mut patched = Vec::new();
        let s = (start as usize).min(self.tail_links.len);
        let e = (end as usize).min(self.tail_links.len);
        for idx in s..e {
            let link_ptr = self.tail_links.ptr_at_mut(idx);
            unsafe {
                let tpc = (*link_ptr).target_pc;
                let tfn = std::sync::atomic::AtomicUsize::from_ptr(&raw mut (*link_ptr).target_fn)
                    .load(std::sync::atomic::Ordering::Acquire);
                if tpc != 0 && tfn == 0 {
                    if let Some((tidx, target_fn, entry_m, eff_ninsn, slot_word)) = resolve(tpc) {
                        if target_fn != 0 {
                            (*link_ptr).entry_and_ninsn =
                                u64::from(entry_m) | (u64::from(eff_ninsn) << 32);
                            (*link_ptr).slot_word = u64::from(slot_word);
                            std::sync::atomic::AtomicUsize::from_ptr(
                                &raw mut (*link_ptr).target_fn,
                            )
                            .store(target_fn, std::sync::atomic::Ordering::Release);
                            patched.push((tidx, link_ptr as usize));
                        }
                    }
                }
            }
        }
        patched
    }

    /// Reclaim a compiled native block's code memory back to the arena's
    /// size-class free list (or directly to the OS for large `> 64 KiB` blocks)
    /// and automatically recycle its `TailLink` range back to `TailLinkPool`.
    ///
    /// # Safety contract
    /// Caller must ensure `func` is no longer referenced by any active dispatch
    /// slot, `TailLink`, or cache entry and is not currently executing.
    pub fn free_block(&mut self, func: NativeBlockFn, code_len: usize) -> bool {
        if let Some(range @ (ls, le)) = self.block_links.remove(&(func as usize)) {
            let should_free = match self.link_range_refs.get_mut(&range) {
                Some(rc) if *rc > 1 => {
                    *rc -= 1;
                    false
                }
                _ => {
                    self.link_range_refs.remove(&range);
                    true
                }
            };
            if should_free {
                self.tail_links.free_range(ls, le);
            }
        }
        self.arena.free_code(func, code_len)
    }

    /// Read-only access to the underlying `NativeCodeArena` (for stats/tests).
    #[inline]
    pub fn arena(&self) -> &NativeCodeArena {
        &self.arena
    }

    /// Read-only access to the underlying `TailLinkPool` (for stats/tests).
    #[inline]
    pub fn tail_links(&self) -> &TailLinkPool {
        &self.tail_links
    }

    /// Compile a `KWIR` v1 single-block or `KWIR` v2 multi-block region byte
    /// stream directly to executable native machine code (`CallConv::Tail`).
    pub fn compile_kwir(&mut self, bytes: &[u8]) -> Result<CompiledNativeBlock, WireError> {
        if bytes.len() < 6 {
            return Err(WireError::Truncated);
        }
        let magic = rd_u32(bytes, 0);
        if magic != KWIR_MAGIC {
            return Err(WireError::BadMagic(magic));
        }
        let version = rd_u16(bytes, 4);
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let opts = BuildOpts {
            full_hw_perm: self.full_hw_perm,
            va_limit_is_4gib: self.va_limit_is_4gib,
            sw_same_base_cache: self.tuning.opt_level == "speed",
        };

        let (
            func,
            has_mem,
            is_hw_mmu,
            is_self_loop,
            has_side_exit,
            hw_perm_off,
            is_region,
            n_members,
            cur_entry_off,
            cur_off,
            n_insn,
            no_budget,
            ro_sealed,
            max_block_off,
            use_speed_isa,
            link_start,
            link_end,
        ) = match version {
            KWIR_VERSION => {
                let wire_chk = decode_and_verify(bytes)?;
                let has_se = wire_chk
                    .insts
                    .iter()
                    .any(|wi| !wi.fl_dead() && wi.op == IrOp::SideExit);
                let v1_tail = if self.tuning.v1_tail_links && !wire_chk.header.is_self_loop() {
                    Some(TailLinkSource::Pool(&mut self.tail_links))
                } else {
                    None
                };
                let (f, hdr, ls, le) = build_clif_function_inner(
                    bytes,
                    id,
                    CallConv::Tail,
                    opts,
                    v1_tail,
                    None,
                )?;
                let use_speed = hdr.is_self_loop() && hdr.n_inst <= 128;
                (
                    f,
                    hdr.has_mem(),
                    hdr.is_hw_mmu(),
                    hdr.is_self_loop(),
                    has_se,
                    hdr.hw_perm_off,
                    false,
                    1,
                    0,
                    0,
                    hdr.n_insn,
                    hdr.no_budget(),
                    hdr.ro_sealed(),
                    0u32,
                    use_speed,
                    ls,
                    le,
                )
            }
            KWIR_VERSION_V2 => {
                let (f, hdr, ls, le, max_boff) = build_clif_region_v2_inner(
                    bytes,
                    id,
                    CallConv::Tail,
                    opts,
                    Some(TailLinkSource::Pool(&mut self.tail_links)),
                    None,
                )?;
                (
                    f,
                    hdr.has_mem(),
                    hdr.is_hw_mmu(),
                    false,
                    false,
                    hdr.hw_perm_off,
                    true,
                    hdr.n_members,
                    hdr.cur_entry_off,
                    hdr.cur_off,
                    0,
                    hdr.no_budget(),
                    hdr.ro_sealed(),
                    max_boff,
                    false,
                    ls,
                    le,
                )
            }
            other => return Err(WireError::BadVersion(other)),
        };

        self.ctx.clear();
        self.ctx.func = func;
        let active_isa: &dyn TargetIsa = if use_speed_isa {
            self.isa_speed.as_deref().unwrap_or(&*self.isa)
        } else {
            &*self.isa
        };
        let compiled = match self.ctx.compile(active_isa, &mut self.ctrl) {
            Ok(c) => c,
            Err(e) => {
                if link_start < link_end {
                    self.tail_links.free_range(link_start, link_end);
                }
                return Err(WireError::CodegenError(format!("{e:?}")));
            }
        };

        let code_bytes = compiled.code_buffer();
        if !compiled.buffer.relocs().is_empty() {
            if link_start < link_end {
                self.tail_links.free_range(link_start, link_end);
            }
            return Err(WireError::CodegenError(
                "unexpected external relocation in pure KWIR block".into(),
            ));
        }
        let code_len = code_bytes.len();
        let func_ptr = match self.arena.emit_code_aligned(code_bytes, self.func_align_log2) {
            Ok(fp) => fp,
            Err(e) => {
                if link_start < link_end {
                    self.tail_links.free_range(link_start, link_end);
                }
                return Err(e);
            }
        };
        if link_start < link_end {
            let range = (link_start, link_end);
            self.block_links.insert(func_ptr as usize, range);
            *self.link_range_refs.entry(range).or_insert(0) += 1;
        }
        Ok(CompiledNativeBlock {
            func: func_ptr,
            code_len,
            has_mem,
            is_hw_mmu,
            is_self_loop,
            has_side_exit,
            hw_perm_off,
            is_region,
            n_members,
            cur_entry_off,
            cur_off,
            n_insn,
            no_budget,
            ro_sealed,
            max_block_off,
            link_start,
            link_end,
        })
    }
}

pub(crate) fn compile_kwir_to_bytes_inner(
    isa: &dyn TargetIsa,
    ctx: &mut Context,
    ctrl: &mut ControlPlane,
    tuning: NativeJitTuning,
    func_id: u32,
    wire_bytes: &[u8],
    existing_link_base: *mut TailLink,
    existing_link_len: usize,
) -> Result<Vec<u8>, WireError> {
    if wire_bytes.len() < 6 {
        return Err(WireError::Truncated);
    }
    let magic = rd_u32(wire_bytes, 0);
    if magic != KWIR_MAGIC {
        return Err(WireError::BadMagic(magic));
    }
    let version = rd_u16(wire_bytes, 4);
    let opts = BuildOpts {
        full_hw_perm: tuning.full_hw_perm,
        va_limit_is_4gib: tuning.va_limit_is_4gib,
        sw_same_base_cache: isa.flags().opt_level() == settings::OptLevel::Speed
            || tuning.opt_level == "speed",
    };
    let link_src = TailLinkSource::Existing {
        base: existing_link_base,
        len: existing_link_len,
    };
    let func = match version {
        KWIR_VERSION => {
            let wire_chk = decode_and_verify(wire_bytes)?;
            let use_v1_tail = tuning.v1_tail_links && !wire_chk.header.is_self_loop();
            if !use_v1_tail && existing_link_len != 0 {
                return Err(WireError::CodegenError(format!(
                    "existing TailLink count mismatch: v1 tail links disabled, got {existing_link_len}"
                )));
            }
            let (f, _, _, _) = build_clif_function_inner(
                wire_bytes,
                func_id,
                CallConv::Tail,
                opts,
                if use_v1_tail { Some(link_src) } else { None },
                None,
            )?;
            f
        }
        KWIR_VERSION_V2 => {
            let (f, _, _, _, _) = build_clif_region_v2_inner(
                wire_bytes,
                func_id,
                CallConv::Tail,
                opts,
                Some(link_src),
                None,
            )?;
            f
        }
        other => return Err(WireError::BadVersion(other)),
    };

    ctx.clear();
    ctx.func = func;
    let compiled = ctx
        .compile(isa, ctrl)
        .map_err(|e| WireError::CodegenError(format!("{e:?}")))?;
    if !compiled.buffer.relocs().is_empty() {
        return Err(WireError::CodegenError(
            "unexpected external relocation in pure KWIR block".into(),
        ));
    }
    Ok(compiled.code_buffer().to_vec())
}

/// Pure, thread-safe recompilation of an existing `KWIR` v1/v2 stream using a
/// caller-supplied `TargetIsa` (e.g. `NativeJitCompiler::build_speed_isa`) and
/// the exact contiguous `TailLink` slice `[existing_link_base .. existing_link_base + existing_link_len)`
/// allocated during Tier-0 compilation.
///
/// Strictly read-only with respect to `TailLinkPool` and `NativeCodeArena`
/// (zero locks required; never dereferences or mutates any `TailLink` fields).
pub fn compile_kwir_to_bytes_with_existing_links(
    isa: &dyn TargetIsa,
    tuning: NativeJitTuning,
    wire_bytes: &[u8],
    existing_link_base: *mut TailLink,
    existing_link_len: usize,
) -> Result<Vec<u8>, WireError> {
    let mut ctx = Context::new();
    let mut ctrl = ControlPlane::default();
    compile_kwir_to_bytes_inner(
        isa,
        &mut ctx,
        &mut ctrl,
        tuning,
        0x8000_0000,
        wire_bytes,
        existing_link_base,
        existing_link_len,
    )
}

/// Worker-owned Tier-1 `opt_level = "speed"` recompiler that reuses one
/// `TargetIsa`, `cranelift_codegen::Context`, and `ControlPlane` across
/// background recompilation jobs with zero locks on `NativeJitCompiler`.
pub struct SpeedRecompiler {
    pub(crate) isa: Arc<dyn TargetIsa>,
    pub(crate) ctx: Context,
    pub(crate) ctrl: ControlPlane,
    pub(crate) tuning: NativeJitTuning,
    pub(crate) next_id: u32,
}

impl SpeedRecompiler {
    pub fn new(tuning: NativeJitTuning) -> Result<Self, WireError> {
        let isa = NativeJitCompiler::build_speed_isa(tuning)?;
        Ok(Self {
            isa,
            ctx: Context::new(),
            ctrl: ControlPlane::default(),
            tuning,
            next_id: 0x8000_0000,
        })
    }

    #[inline]
    pub fn isa(&self) -> &Arc<dyn TargetIsa> {
        &self.isa
    }

    /// Deterministic 32-hex-char ISA/ABI/tuning fingerprint for Tier-1 `.kwbin` cache keying.
    pub fn isa_abi_fingerprint(&self) -> String {
        compute_isa_abi_fingerprint(&*self.isa, self.tuning, "speed", true)
    }

    /// Recompile `wire_bytes` at `opt_level = "speed"`, binding the exact same
    /// contiguous `TailLink` addresses `[existing_link_base .. existing_link_base + existing_link_len)`.
    pub fn recompile_with_existing_links(
        &mut self,
        wire_bytes: &[u8],
        existing_link_base: *mut TailLink,
        existing_link_len: usize,
    ) -> Result<Vec<u8>, WireError> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        compile_kwir_to_bytes_inner(
            &*self.isa,
            &mut self.ctx,
            &mut self.ctrl,
            self.tuning,
            id,
            wire_bytes,
            existing_link_base,
            existing_link_len,
        )
    }

    /// Recompile `wire_bytes` at `opt_level = "speed"` into a position-independent
    /// `RelocatableKwirArtifact` suitable for `.kwbin` persistence and live hot-swap.
    pub fn recompile_relocatable(
        &mut self,
        wire_bytes: &[u8],
    ) -> Result<RelocatableKwirArtifact, WireError> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let (artifact, _compiled_pc_base) = compile_kwir_relocatable_inner(
            &*self.isa,
            None,
            &mut self.ctx,
            &mut self.ctrl,
            self.tuning,
            true,
            id,
            wire_bytes,
        )?;
        Ok(artifact)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_kwir_relocatable_inner(
    isa: &dyn TargetIsa,
    isa_speed: Option<&dyn TargetIsa>,
    ctx: &mut Context,
    ctrl: &mut ControlPlane,
    tuning: NativeJitTuning,
    sw_same_base_cache: bool,
    func_id: u32,
    wire_bytes: &[u8],
) -> Result<(RelocatableKwirArtifact, u64), WireError> {
    if wire_bytes.len() < 6 {
        return Err(WireError::Truncated);
    }
    let magic = rd_u32(wire_bytes, 0);
    if magic != KWIR_MAGIC {
        return Err(WireError::BadMagic(magic));
    }
    let version = rd_u16(wire_bytes, 4);
    let opts = BuildOpts {
        full_hw_perm: tuning.full_hw_perm,
        va_limit_is_4gib: tuning.va_limit_is_4gib,
        sw_same_base_cache,
    };

    let mut link_targets: Vec<RelocLinkTarget> = Vec::new();
    let mut pc_rel_deltas: Vec<u64> = Vec::new();
    let (
        func,
        has_mem,
        is_hw_mmu,
        is_self_loop,
        has_side_exit,
        hw_perm_off,
        is_region,
        n_members,
        cur_entry_off,
        cur_off,
        n_insn,
        no_budget,
        ro_sealed,
        pc_relocatable,
        compiled_pc_base,
        max_block_off,
        use_speed_isa,
    ) = match version {
        KWIR_VERSION => {
            let wire_chk = decode_and_verify(wire_bytes)?;
            let has_se = wire_chk
                .insts
                .iter()
                .any(|wi| !wi.fl_dead() && wi.op == IrOp::SideExit);
            let v1_tail = if tuning.v1_tail_links && !wire_chk.header.is_self_loop() {
                Some(TailLinkSource::Relocatable {
                    link_targets: &mut link_targets,
                })
            } else {
                None
            };
            let (f, hdr, _, _) = build_clif_function_inner(
                wire_bytes,
                func_id,
                CallConv::Tail,
                opts,
                v1_tail,
                Some(&mut pc_rel_deltas),
            )?;
            let use_speed = hdr.is_self_loop() && hdr.n_inst <= 128;
            (
                f,
                hdr.has_mem(),
                hdr.is_hw_mmu(),
                hdr.is_self_loop(),
                has_se,
                hdr.hw_perm_off,
                false,
                1,
                0,
                0,
                hdr.n_insn,
                hdr.no_budget(),
                hdr.ro_sealed(),
                hdr.pic_pc(),
                hdr.pc_base,
                0u32,
                use_speed,
            )
        }
        KWIR_VERSION_V2 => {
            let (f, hdr, _, _, max_boff) = build_clif_region_v2_inner(
                wire_bytes,
                func_id,
                CallConv::Tail,
                opts,
                Some(TailLinkSource::Relocatable {
                    link_targets: &mut link_targets,
                }),
                Some(&mut pc_rel_deltas),
            )?;
            (
                f,
                hdr.has_mem(),
                hdr.is_hw_mmu(),
                false,
                false,
                hdr.hw_perm_off,
                true,
                hdr.n_members,
                hdr.cur_entry_off,
                hdr.cur_off,
                0,
                hdr.no_budget(),
                hdr.ro_sealed(),
                hdr.pic_pc() && hdr.ro_sealed(),
                hdr.pc_base,
                max_boff,
                false,
            )
        }
        other => return Err(WireError::BadVersion(other)),
    };

    ctx.clear();
    ctx.func = func;
    let active_isa: &dyn TargetIsa = if use_speed_isa {
        isa_speed.unwrap_or(isa)
    } else {
        isa
    };
    let (code, mach_relocs) = {
        let compiled = ctx
            .compile(active_isa, ctrl)
            .map_err(|e| WireError::CodegenError(format!("{e:?}")))?;
        (
            compiled.code_buffer().to_vec(),
            compiled.buffer.relocs().to_vec(),
        )
    };
    let (relocs, pc_relocs) = extract_relocs(
        ctx,
        &mach_relocs,
        link_targets.len(),
        &pc_rel_deltas,
        code.len(),
    )?;
    let artifact_pc_base = if pc_relocatable {
        compiled_pc_base & 0xfff
    } else {
        compiled_pc_base
    };
    Ok((
        RelocatableKwirArtifact {
            n_insn,
            is_region,
            n_members,
            no_budget,
            has_mem,
            is_hw_mmu,
            is_self_loop,
            has_side_exit,
            ro_sealed,
            pc_relocatable,
            pc_base: artifact_pc_base,
            hw_perm_off,
            cur_entry_off,
            cur_off,
            max_block_off,
            link_targets,
            relocs,
            pc_relocs,
            code,
        },
        compiled_pc_base,
    ))
}

