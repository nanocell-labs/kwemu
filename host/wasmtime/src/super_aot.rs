// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Super-Module AOT Linker for `kwemu-wasmtime`.
//!
//! Merges `N` relocatable kwemu JIT `.wasm` micro-modules into a single unified
//! Super-Module `.wasm` (and `.cwasm` via stock Wasmtime `Engine::precompile_module`):
//! - Deduplicates the type section and unifies imports (`env.memory` mem 0,
//!   optional `env.guest_va` mem 1 `memory32`, optional `env.table` table 0)
//!   into a single `VMContext`.
//! - Orders modules using Tarjan SCC + weighted Pettis-Hansen hot-chain
//!   clustering (matching `tools/pgo-profile.mjs`) to maximize L1i locality and
//!   fall-throughs.
//! - Rewires resolved constant-PC inter-module `chainOut` (`tailCallSlot`) exits
//!   from `return_call_indirect` into direct Wasm `return_call`:
//!   - **Per-target `$g_tidx_j` SMC & clock-eviction witness guard**: EVERY direct
//!     `return_call $f_target` and leaf `BL` `call $f_leaf` checks
//!     `$tidx_local == $g_tidx_j` and falls back to `return_call_indirect` when
//!     `clear_slot()` invalidates a slot (on `mprotect`/SMC upgrade OR pool clock
//!     eviction + recompile), guaranteeing zero stale execution against live
//!     `cpu.jit.cur`/`cur_slot`. RO-sealed provenance (`ro_sealed`) is determined
//!     strictly from the explicit `"kwemu.ro"` custom section.
//!   - **Direct `BL`/`RET` -> native Wasm `call`/`return` pairing** (Apple M5
//!     Hardware RAS): pairs constant-PC `BL` call-sites targeting pure-leaf `RET`
//!     callees into `$g_tidx`-guarded native Wasm `call $f_callee` + fast callee
//!     `return` (skipping callee `chainOut` and `return_call_indirect`), then
//!     resumes at `ret_pc` via guarded direct `return_call $f_cont`, while
//!     preserving exact `x30`, `l_jl` budget, `EV_BUDGET`/side-exit unwinding,
//!     and depth-1 stack safety.
//! - Remaps and preserves Wasm 3.0 `metadata.code.branch_hint` custom sections
//!   with exact byte offsets across ULEB growth and direct-call insertion.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;
use wasm_encoder::reencode::{self, Reencode};
use wasm_encoder::{
    BlockType, BranchHint as EncBranchHint, BranchHints, CodeSection, ConstExpr, CustomSection,
    ElementSection, Elements, EntityType, ExportKind, ExportSection, Function, FunctionSection,
    GlobalSection, GlobalType, HeapType, ImportSection, Instruction, MemArg,
    MemArgTarget as EncMemArgTarget, MemoryType, Module as EncModule, RefType, Section,
    TableSection, TableType, TypeSection, ValType,
};
use wasmparser::{
    CompositeInnerType, ExternalKind, KnownCustom, MemArgTarget as ParseMemArgTarget, Operator,
    Parser, Payload, TypeRef,
};
use wasmtime::error::Context;
use wasmtime::{Extern, ExternType, Func, Global, Instance, Memory, Module, Result, Store, Table, bail};

// kwemu JIT core locals & exit result codes (`src/emu/jitcore.zig`).
const L_NPC: u32 = 4;
const L_CODE: u32 = 5;
const L_CUR: u32 = 9;
const CODE_DONE: u64 = 64;
const CODE_DONE_SIDE: u64 = 65;
const CODE_DONE_STOP: u64 = 66;
const CODE_SYSCALL: u64 = 67;
const CODE_RETRY: u64 = 68;
const CODE_CHAIN: u64 = 69;
const CODE_V2_XFER: u64 = 70;
/// Private Super-Module internal return code signaling a normal matched `RET`
/// from a native Wasm `call` (never emitted by `jitcore.zig`).
const CODE_LEAF_RET: u64 = 71;
const CODE_SIDE: u64 = 128;

/// Sentinel stored in `$g_leaf_ret_pc` when NOT inside a native `BL`/`RET` call.
/// Because AArch64 `untag(v) = v & ((v << 8) >>s 8)` always forces bits 56..63
/// equal to bit 55, `0x0100_0000_0000_0000` (bit 56 = 1, bit 55 = 0) can NEVER
/// equal any untagged `l_npc`.
const LEAF_RET_NONE: i64 = 0x0100_0000_0000_0000;

/// Maximum native Wasm `call` depth for pure-leaf `BL`/`RET` pairing is strictly 1
/// (enforced by checking `$g_leaf_ret_pc == LEAF_RET_NONE` — zero depth counter global!).
/// Small self-contained leaf regions up to this size are eligible even with 1 caller;
/// larger pure-leaf regions require >= 2 distinct callers (polymorphic `RET` where
/// Apple M5's hardware RAS beats indirect BTB prediction).
const SMALL_LEAF_MAX_BYTES: usize = 512;

/// Custom section emitted by `jitcore.zig` (`CAP_RO_ZERO_SMC`) on RO-sealed modules.
const RO_SEALED_CUSTOM_SECTION: &str = "kwemu.ro";

/// Custom section name for `kwemu` fragment-to-function provenance metadata (`"kwemu.fn"` v1).
pub const KWEMU_FN_SECTION_NAME: &str = "kwemu.fn";
/// Magic header bytes inside `"kwemu.fn"` custom section payload (`*b"KWFN"`).
pub const KWEMU_FN_MAGIC: [u8; 4] = *b"KWFN";
/// Wire format version for `"kwemu.fn"` custom section payload.
pub const KWEMU_FN_VERSION: u8 = 1;
const KWEMU_FN_HEADER_LEN: usize = 32;

/// Fragment metadata flag: complete standalone guest function.
pub const FN_FLAG_COMPLETE: u8 = 1 << 0;
/// Fragment metadata flag: partial fragment of a guest function (`fn_entry_pc`).
pub const FN_FLAG_FRAGMENT: u8 = 1 << 1;
/// Fragment metadata flag: cold fragment eligible for outlining outside hot core.
pub const FN_FLAG_COLD_OUTLINE: u8 = 1 << 2;
/// Fragment metadata flag: read-only sealed `.text` provenance.
pub const FN_FLAG_RO_SEALED: u8 = 1 << 3;

/// Default maximum summed Wasm code bytes in one stitched function (48 KiB).
pub const DEFAULT_MAX_MERGED_FN_BYTES: usize = 48 * 1024;
/// Default maximum summed guest instructions in one stitched function.
pub const DEFAULT_MAX_MERGED_FN_INSNS: u32 = 1000;
/// Default maximum fragments stitched into one unified function.
pub const DEFAULT_MAX_FRAGMENTS_PER_FN: usize = 32;

/// Prefix placed on `InputModule::sha256` by [`InputModule::from_aot_wasm`] so offline
/// Whole-ELF AOT modules are recognized without altering `InputModule`'s public fields.
const AOT_SHA256_PREFIX: &str = "aot:";

pub const SUPER_MANIFEST_VERSION: u32 = 3;

/// Decoded provenance metadata from a `"kwemu.fn"` Wasm custom section (v1, little-endian)
/// or an inferred single-entry fallback for legacy micro-modules without `"kwemu.fn"`.
///
/// Exact v1 binary wire format (payload bytes inside custom section `"kwemu.fn"`):
/// - `0..4`: `magic = b"KWFN"`
/// - `4`: `version = 1`
/// - `5`: `flags` (`FN_FLAG_COMPLETE`, `FN_FLAG_FRAGMENT`, `FN_FLAG_COLD_OUTLINE`, `FN_FLAG_RO_SEALED`)
/// - `6..8`: `reserved = 0` (`u16` LE)
/// - `8..16`: `fn_entry_pc: u64` LE
/// - `16..24`: `entry_pc: u64` LE
/// - `24..28`: `insn_count: u32` LE
/// - `28..30`: `n_members: u16` LE
/// - `30..32`: `n_internal_exits: u16` LE
/// - `32..`: `member_pcs: [u64; n_members]` LE followed by `internal_exit_pcs: [u64; n_internal_exits]` LE
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FnFragmentMeta {
    pub version: u8,
    pub flags: u8,
    pub fn_entry_pc: u64,
    pub entry_pc: u64,
    pub insn_count: u32,
    pub member_pcs: Vec<u64>,
    pub internal_exit_pcs: Vec<u64>,
    /// `true` if decoded from an explicit `"kwemu.fn"` custom section; `false` if inferred
    /// for a legacy micro-module without `"kwemu.fn"`.
    pub explicit_section: bool,
}

#[allow(dead_code)]
impl FnFragmentMeta {
    /// Parse a `"kwemu.fn"` v1 custom section payload (exact little-endian wire format).
    pub fn parse_payload(data: &[u8]) -> Result<Self> {
        if data.len() < KWEMU_FN_HEADER_LEN {
            bail!(
                "kwemu.fn payload too short: {} bytes (need at least {KWEMU_FN_HEADER_LEN})",
                data.len()
            );
        }
        if data[0..4] != KWEMU_FN_MAGIC {
            bail!("kwemu.fn invalid magic: {:?}", &data[0..4]);
        }
        let version = data[4];
        if version != KWEMU_FN_VERSION {
            bail!("kwemu.fn unsupported version {version} (expected {KWEMU_FN_VERSION})");
        }
        let flags = data[5];
        let reserved = u16::from_le_bytes([data[6], data[7]]);
        if reserved != 0 {
            bail!("kwemu.fn non-zero reserved field: 0x{reserved:04x}");
        }
        let fn_entry_pc = u64::from_le_bytes(data[8..16].try_into().unwrap());
        let entry_pc = u64::from_le_bytes(data[16..24].try_into().unwrap());
        let insn_count = u32::from_le_bytes(data[24..28].try_into().unwrap());
        let n_members = u16::from_le_bytes([data[28], data[29]]) as usize;
        let n_internal_exits = u16::from_le_bytes([data[30], data[31]]) as usize;

        let total_pcs = n_members
            .checked_add(n_internal_exits)
            .context("kwemu.fn pc count overflow")?;
        let expected_len = total_pcs
            .checked_mul(8)
            .and_then(|n| n.checked_add(KWEMU_FN_HEADER_LEN))
            .context("kwemu.fn payload length overflow")?;
        if data.len() != expected_len {
            bail!(
                "kwemu.fn payload length mismatch: got {}, expected {expected_len} (n_members={n_members}, n_internal_exits={n_internal_exits})",
                data.len()
            );
        }

        let mut cursor = KWEMU_FN_HEADER_LEN;
        let mut member_pcs = Vec::with_capacity(n_members);
        for _ in 0..n_members {
            member_pcs.push(u64::from_le_bytes(
                data[cursor..cursor + 8].try_into().unwrap(),
            ));
            cursor += 8;
        }
        let mut internal_exit_pcs = Vec::with_capacity(n_internal_exits);
        for _ in 0..n_internal_exits {
            internal_exit_pcs.push(u64::from_le_bytes(
                data[cursor..cursor + 8].try_into().unwrap(),
            ));
            cursor += 8;
        }

        Ok(Self {
            version,
            flags,
            fn_entry_pc,
            entry_pc,
            insn_count,
            member_pcs,
            internal_exit_pcs,
            explicit_section: true,
        })
    }

    /// Encode this metadata into the exact `"kwemu.fn"` v1 binary payload.
    pub fn encode_payload(&self) -> Result<Vec<u8>> {
        if self.version != KWEMU_FN_VERSION {
            bail!(
                "kwemu.fn cannot encode unsupported version {} (expected {KWEMU_FN_VERSION})",
                self.version
            );
        }
        let n_members = u16::try_from(self.member_pcs.len())
            .map_err(|_| wasmtime::format_err!("kwemu.fn member_pcs count exceeds u16::MAX"))?;
        let n_internal_exits = u16::try_from(self.internal_exit_pcs.len()).map_err(|_| {
            wasmtime::format_err!("kwemu.fn internal_exit_pcs count exceeds u16::MAX")
        })?;

        let total_len =
            KWEMU_FN_HEADER_LEN + 8 * (self.member_pcs.len() + self.internal_exit_pcs.len());
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&KWEMU_FN_MAGIC);
        out.push(self.version);
        out.push(self.flags);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.fn_entry_pc.to_le_bytes());
        out.extend_from_slice(&self.entry_pc.to_le_bytes());
        out.extend_from_slice(&self.insn_count.to_le_bytes());
        out.extend_from_slice(&n_members.to_le_bytes());
        out.extend_from_slice(&n_internal_exits.to_le_bytes());
        for &pc in &self.member_pcs {
            out.extend_from_slice(&pc.to_le_bytes());
        }
        for &pc in &self.internal_exit_pcs {
            out.extend_from_slice(&pc.to_le_bytes());
        }
        Ok(out)
    }

    /// Build a `wasm_encoder::CustomSection` ready to append to a Wasm module.
    pub fn encode_custom_section(&self) -> Result<CustomSection<'static>> {
        let payload = self.encode_payload()?;
        Ok(CustomSection {
            name: Cow::Borrowed(KWEMU_FN_SECTION_NAME),
            data: Cow::Owned(payload),
        })
    }

    /// Construct an inferred single-entry fallback for legacy blocks lacking `"kwemu.fn"`.
    pub fn inferred_legacy(own_pcs: &[u64], code_bytes: usize) -> Self {
        let entry_pc = own_pcs.first().copied().unwrap_or(0);
        Self {
            version: KWEMU_FN_VERSION,
            flags: FN_FLAG_COMPLETE,
            fn_entry_pc: entry_pc,
            entry_pc,
            insn_count: (code_bytes / 16).max(1) as u32,
            member_pcs: own_pcs.to_vec(),
            internal_exit_pcs: Vec::new(),
            explicit_section: false,
        }
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        (self.flags & FN_FLAG_COMPLETE) != 0
    }

    #[inline]
    pub fn is_fragment(&self) -> bool {
        (self.flags & FN_FLAG_FRAGMENT) != 0
    }

    #[inline]
    pub fn is_cold_outline(&self) -> bool {
        (self.flags & FN_FLAG_COLD_OUTLINE) != 0
    }

    #[inline]
    pub fn is_ro_sealed(&self) -> bool {
        (self.flags & FN_FLAG_RO_SEALED) != 0
    }
}

/// Lightweight scan extracting the `"kwemu.fn"` custom section (if present) from raw Wasm bytes.
#[allow(dead_code)]
pub fn parse_fn_meta_from_wasm(wasm_bytes: &[u8]) -> Result<Option<FnFragmentMeta>> {
    for payload in Parser::new(0).parse_all(wasm_bytes) {
        let payload = payload.context("wasmparser scan error")?;
        if let Payload::CustomSection(reader) = payload
            && reader.name() == KWEMU_FN_SECTION_NAME
        {
            return FnFragmentMeta::parse_payload(reader.data()).map(Some);
        }
    }
    Ok(None)
}

/// Append a valid `"kwemu.fn"` Wasm custom section to the end of `wasm_bytes` without
/// altering Code section or `metadata.code.branch_hint` offsets.
#[allow(dead_code)]
pub fn append_fn_meta_section(wasm_bytes: &[u8], meta: &FnFragmentMeta) -> Result<Vec<u8>> {
    let sec = meta.encode_custom_section()?;
    let mut out = Vec::with_capacity(wasm_bytes.len() + sec.data.len() + 16);
    out.extend_from_slice(wasm_bytes);
    sec.append_to(&mut out);
    Ok(out)
}

/// Tiered function-size budget governing Fragment-to-Function stitching so giant functions
/// split cleanly into Hot-Core + Cold-Outlined helpers without triggering Cranelift
/// `regalloc2` spikes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuperMergeBudget {
    /// Maximum summed Wasm code bytes in one stitched function (default: 48 KiB).
    pub max_merged_fn_bytes: usize,
    /// Maximum summed guest instructions in one stitched function (default: 1000).
    pub max_merged_fn_insns: u32,
    /// Maximum fragments stitched into a single unified function (default: 32).
    pub max_fragments_per_fn: usize,
}

impl Default for SuperMergeBudget {
    fn default() -> Self {
        Self {
            max_merged_fn_bytes: DEFAULT_MAX_MERGED_FN_BYTES,
            max_merged_fn_insns: DEFAULT_MAX_MERGED_FN_INSNS,
            max_fragments_per_fn: DEFAULT_MAX_FRAGMENTS_PER_FN,
        }
    }
}

/// Mapping of a preserved named function or global export from a merged offline Whole-ELF
/// AOT module inside a unified Super-Module.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AotExportEntry {
    pub module_idx: u32,
    pub orig_name: String,
    pub export_name: String,
}

/// Default number of hot AArch64 GPRs promoted to Wasm register parameters in
/// Super-Modules (`K = 3` -> `jl` + 3 GPRs = 4 `i64` params = `x4..x7` in
/// Cranelift AArch64 `tail` CC, zero stack spills).
pub const DEFAULT_SUPER_REG_ABI_K: usize = 3;

/// Maximum number of hot AArch64 GPRs promoted to Wasm register parameters in
/// Super-Modules (`K = 0..=8`).
pub const MAX_SUPER_REG_ABI_K: usize = 8;

static GLOBAL_REG_ABI_K: AtomicUsize = AtomicUsize::new(DEFAULT_SUPER_REG_ABI_K);
static GLOBAL_REG_ABI_ADAPTIVE: AtomicBool = AtomicBool::new(false);

/// Configure the process-wide Super-Module Reg-ABI register count `K` (`0..=8`; `0` disables).
pub fn set_reg_abi_k(k: usize) {
    GLOBAL_REG_ABI_K.store(k.min(MAX_SUPER_REG_ABI_K), Ordering::Relaxed);
}

/// Read the currently configured Super-Module Reg-ABI register count `K`.
pub fn get_reg_abi_k() -> usize {
    GLOBAL_REG_ABI_K.load(Ordering::Relaxed)
}

/// Enable or disable process-wide adaptive profitability-gated Reg-ABI `K` selection (`0..=8`).
pub fn set_reg_abi_adaptive(enabled: bool) {
    GLOBAL_REG_ABI_ADAPTIVE.store(enabled, Ordering::Relaxed);
}

/// Read whether process-wide adaptive Reg-ABI `K` selection is enabled.
pub fn get_reg_abi_adaptive() -> bool {
    GLOBAL_REG_ABI_ADAPTIVE.load(Ordering::Relaxed)
}

/// Runtime PGO feedback profile fed from `runner.rs` (either derived from live cold-run
/// compilation/slot-residency traces or harvested from exact instrumented Super-Module counters).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SuperPgoProfile {
    /// Observed or trace-weighted execution counts per module SHA-256 hex.
    #[serde(default)]
    pub module_hits: HashMap<String, u64>,
    /// Observed or trace-weighted directed edge counts keyed by `"{src_pc:x}->{dst_pc:x}"`.
    #[serde(default)]
    pub edge_counts: HashMap<String, u64>,
    /// Observed or trace-weighted fragment entry counts keyed by fragment `entry_pc`.
    #[serde(default)]
    pub frag_hits: HashMap<u64, u64>,
    /// `true` when populated from exact runtime counter globals in an instrumented Super-Module.
    #[serde(default)]
    pub exact_counters: bool,
}

impl SuperPgoProfile {
    #[inline]
    pub fn edge_key(src_pc: u64, dst_pc: u64) -> String {
        format!("{src_pc:x}->{dst_pc:x}")
    }

    #[inline]
    pub fn edge_count(&self, src_pc: u64, dst_pc: u64) -> u64 {
        self.edge_counts
            .get(&Self::edge_key(src_pc, dst_pc))
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    pub fn module_weight(&self, sha256: &str) -> u64 {
        self.module_hits.get(sha256).copied().unwrap_or(0)
    }

    #[inline]
    pub fn frag_weight(&self, entry_pc: u64) -> u64 {
        self.frag_hits.get(&entry_pc).copied().unwrap_or(0)
    }

    /// Build a runtime trace PGO profile from `runner.rs` cold-run collection order and
    /// slot residency (early `compile_idx` = crossed kwemu's hotness threshold earliest!).
    pub fn from_collection_trace(
        inputs: &[InputModule],
        resident_hashes: &HashSet<String>,
        total_compiles: u64,
    ) -> Self {
        let mut prof = Self::default();
        if inputs.is_empty() {
            return prof;
        }
        let max_idx = inputs
            .iter()
            .map(|m| m.compile_idx)
            .max()
            .unwrap_or(1)
            .max(1) as f64;
        let scale = (total_compiles.max(inputs.len() as u64) as f64).clamp(16.0, 4096.0);
        for inp in inputs {
            let earliness = 1.0 - (inp.compile_idx as f64) / (max_idx + 1.0);
            // Exponentially weight earliest-compiled modules (which crossed kwemu's hot counter first)
            // and boost modules that remained resident in the JIT table at exit.
            let mut w = ((1.0 + 7.0 * earliness * earliness) * scale / 16.0).round() as u64;
            if resident_hashes.contains(&inp.sha256) {
                w = w.saturating_mul(2);
            }
            prof.module_hits.insert(inp.sha256.clone(), w.max(1));
        }
        prof
    }
}

/// Input relocatable Wasm module to be linked into a Super-Module.
#[derive(Debug, Clone)]
pub struct InputModule {
    pub sha256: String,
    pub wasm_bytes: Vec<u8>,
    pub compile_idx: usize,
}

impl InputModule {
    pub fn from_bytes(wasm_bytes: Vec<u8>, compile_idx: usize) -> Self {
        let sha256 = hex::encode(Sha256::digest(&wasm_bytes));
        Self {
            sha256,
            wasm_bytes,
            compile_idx,
        }
    }

    /// Construct an input representing an offline Whole-ELF `.kw-aot.wasm` module to be
    /// merged into ONE unified Super-Module alongside online JIT blocks and fragments.
    #[allow(dead_code)]
    pub fn from_aot_wasm(name: impl AsRef<str>, wasm_bytes: Vec<u8>) -> Self {
        let digest = hex::encode(Sha256::digest(&wasm_bytes));
        let clean_name = name.as_ref().trim();
        let sha256 = if clean_name.is_empty() {
            format!("{AOT_SHA256_PREFIX}{digest}")
        } else {
            format!("{AOT_SHA256_PREFIX}{clean_name}:{digest}")
        };
        Self {
            sha256,
            wasm_bytes,
            compile_idx: 0,
        }
    }

    /// Returns `true` if this input was constructed via [`Self::from_aot_wasm`].
    #[inline]
    pub fn is_aot_wasm(&self) -> bool {
        self.sha256.starts_with(AOT_SHA256_PREFIX)
    }
}

/// Options controlling Super-Module linking and optimization.
#[derive(Debug, Clone)]
pub struct SuperLinkOptions {
    /// Maximum direct-call guard branches per `chainOut` site (default: 4).
    pub max_direct_targets: usize,
    /// Enable Tarjan SCC + Pettis-Hansen hot-chain PGO module ordering (default: true).
    pub pgo_layout: bool,
    /// Rewrite resolved constant-PC `return_call_indirect` into guarded direct `return_call` (default: true).
    pub direct_calls: bool,
    /// Enable adaptive profitability-gated `K` selection up to `reg_abi_k` (default: false
    /// for fixed-K callers; enabled automatically via CLI default / `set_reg_abi_adaptive(true)`).
    pub adaptive_reg_abi: bool,
    /// Synthesize and refine Wasm 3.0 `metadata.code.branch_hint` annotations across stitched,
    /// direct-call, wrapper, and cold-exit branches (default: true).
    pub synthesize_branch_hints: bool,
    /// Optional runtime PGO profile feeding real observed module/edge/fragment counts.
    pub pgo_profile: Option<SuperPgoProfile>,
    /// Emit lightweight exported `pgo_m*` / `pgo_e*` `i64` runtime transition counters for
    /// 2-pass exact PGO harvesting (default: false; never enabled in final optimized `.cwasm`).
    pub instrument_pgo_counters: bool,
}

impl Default for SuperLinkOptions {
    fn default() -> Self {
        Self {
            max_direct_targets: 4,
            pgo_layout: true,
            direct_calls: true,
            adaptive_reg_abi: false,
            synthesize_branch_hints: true,
            pgo_profile: None,
            instrument_pgo_counters: false,
        }
    }
}

/// Telemetry emitted by `link_super_module` and stored in `SuperAotManifest`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SuperLinkStats {
    pub input_modules: usize,
    pub unique_modules: usize,
    pub merged_modules: usize,
    pub skipped_incompatible: usize,
    pub total_functions: usize,
    pub types_raw: usize,
    pub types_dedup: usize,
    pub branch_hints_in: usize,
    pub branch_hints_out: usize,
    #[serde(default)]
    pub branch_hints_synthesized: usize,
    #[serde(default)]
    pub reg_abi_adaptive: bool,
    #[serde(default)]
    pub pgo_profile_edges: usize,
    #[serde(default)]
    pub pgo_exact_counters: bool,
    pub scc_count: usize,
    pub multi_node_sccs: usize,
    pub const_exit_sites: usize,
    pub resolved_edges: usize,
    pub rewritten_chain_sites: usize,
    pub direct_call_guards: usize,
    #[serde(default)]
    pub ro_sealed_modules: usize,
    #[serde(default)]
    pub ro_uncond_return_calls: usize,
    #[serde(default)]
    pub ro_pc_direct_calls: usize,
    #[serde(default)]
    pub bl_native_call_sites: usize,
    #[serde(default)]
    pub ret_fast_return_funcs: usize,
    #[serde(default)]
    pub reg_abi_k: usize,
    #[serde(default)]
    pub reg_abi_slots: Vec<u8>,
    #[serde(default)]
    pub reg_abi_pro_loads_elim: usize,
    #[serde(default)]
    pub reg_abi_epi_stores_elim: usize,
    #[serde(default)]
    pub reg_abi_direct_calls_promoted: usize,
    #[serde(default)]
    pub reg_abi_bl_calls_promoted: usize,
    #[serde(default)]
    pub reg_abi_indirect_tramps: usize,
    #[serde(default)]
    pub reg_abi_call_refs: usize,
    pub naive_mean_span_bytes: f64,
    pub pgo_mean_span_bytes: f64,
    pub naive_within_64k_pct: f64,
    pub pgo_within_64k_pct: f64,
    pub naive_adjacent_edges: usize,
    pub pgo_adjacent_edges: usize,
    pub raw_wasm_bytes: usize,
    pub super_wasm_bytes: usize,
    pub link_ms: f64,
    #[serde(default)]
    pub fn_groups_detected: usize,
    #[serde(default)]
    pub fragments_reassembled: usize,
    #[serde(default)]
    pub functions_stitched: usize,
    #[serde(default)]
    pub hot_cold_outlined_fns: usize,
    #[serde(default)]
    pub intra_fn_hops_eliminated: usize,
    #[serde(default)]
    pub aot_seeded_modules: usize,
}

/// Result of linking N micro-modules into 1 unified Super-Module `.wasm`.
#[derive(Debug, Clone)]
pub struct SuperLinkOutput {
    pub super_wasm: Vec<u8>,
    /// Ordered SHA-256 hex hashes matching exports `f0..f{N-1}` and globals `g0..g{N-1}`.
    pub ordered_hashes: Vec<String>,
    pub is_mem32: bool,
    pub has_guest_va: bool,
    pub has_table: bool,
    /// Preserved named function exports from any merged offline Whole-ELF AOT modules.
    #[allow(dead_code)]
    pub aot_func_exports: Vec<AotExportEntry>,
    /// Preserved named global exports from any merged offline Whole-ELF AOT modules.
    #[allow(dead_code)]
    pub aot_global_exports: Vec<AotExportEntry>,
    /// Exported PGO counter globals `(global_name, src_pc, dst_pc)` when `instrument_pgo_counters` is true.
    #[allow(dead_code)]
    pub pgo_edge_map: Vec<(String, u64, u64)>,
    /// Exported module-entry PGO counter globals `(global_name, sha256, entry_pc)`.
    #[allow(dead_code)]
    pub pgo_module_map: Vec<(String, String, u64)>,
    pub pgo_instrumented: bool,
    pub stats: SuperLinkStats,
}

/// On-disk JSON manifest paired with `super-*.cwasm`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperAotManifest {
    pub version: u32,
    pub caps: u32,
    pub is_mem32: bool,
    pub has_guest_va: bool,
    pub has_table: bool,
    pub engine_fingerprint: String,
    pub hashes: Vec<String>,
    #[serde(default)]
    pub pgo_instrumented: bool,
    #[serde(default)]
    pub pgo_edge_map: Vec<(String, u64, u64)>,
    #[serde(default)]
    pub pgo_module_map: Vec<(String, String, u64)>,
    pub stats: SuperLinkStats,
}

/// Live instantiated Super-Module bound to a single harness `Store`.
pub struct SuperModuleRuntime {
    /// Maps member SHA-256 hex -> `(member_idx, entry_func f{j}, slot_witness_global g{j})`.
    pub entries: HashMap<String, (u32, Func, Global)>,
    /// Tracks which active JIT table slot currently holds a Super-Module member's witness global
    /// so `kw_host_jit_free(slot)` or slot overwrite resets `$g_tidx_j = 0` atomically.
    pub slot_to_global: HashMap<u32, Global>,
    /// Preserved named function exports from any merged offline Whole-ELF AOT modules.
    #[allow(dead_code)]
    pub aot_funcs: HashMap<String, Func>,
    /// Preserved named global exports from any merged offline Whole-ELF AOT modules.
    #[allow(dead_code)]
    pub aot_globals: HashMap<String, Global>,
}

impl SuperModuleRuntime {
    /// Instantiate a precompiled Super-Module `Module` ONCE against the harness's
    /// `memory`, optional `guest_va` (`CAP_HW_MMU`), and optional `table`, caching
    /// all `f0..f{N-1}` and `g0..g{N-1}` exports in `O(N)` microseconds.
    pub fn instantiate<T>(
        store: &mut Store<T>,
        module: &Module,
        manifest: &SuperAotManifest,
        memory: Memory,
        guest_va: Option<Memory>,
        table: Option<Table>,
    ) -> Result<Self> {
        let mut imports_vec = Vec::with_capacity(3);
        for imp in module.imports() {
            match (imp.module(), imp.name()) {
                ("env", "memory") => imports_vec.push(Extern::Memory(memory)),
                ("env", "guest_va") => {
                    let Some(mem1) = guest_va else {
                        bail!("super-module imports env.guest_va but hardware MMU is not active");
                    };
                    imports_vec.push(Extern::Memory(mem1));
                }
                ("env", "table") => {
                    let Some(tbl) = table else {
                        bail!("super-module imports env.table but harness has no indirect table");
                    };
                    imports_vec.push(Extern::Table(tbl));
                }
                (m, n) => bail!("unexpected super-module import {m}.{n}"),
            }
        }

        let instance = Instance::new(&mut *store, module, &imports_vec)
            .context("failed to instantiate super-module")?;

        let mut entries = HashMap::with_capacity(manifest.hashes.len());
        let mut member_export_names: HashSet<String> =
            HashSet::with_capacity(manifest.hashes.len() * 2);
        for (j, hash) in manifest.hashes.iter().enumerate() {
            let f_name = format!("f{j}");
            let g_name = format!("g{j}");
            let func = instance
                .get_func(&mut *store, &f_name)
                .with_context(|| format!("super-module missing export '{f_name}'"))?;
            let global = instance
                .get_global(&mut *store, &g_name)
                .with_context(|| format!("super-module missing export '{g_name}'"))?;
            member_export_names.insert(f_name);
            member_export_names.insert(g_name);
            entries.insert(hash.clone(), (j as u32, func, global));
        }

        let mut aot_funcs = HashMap::new();
        let mut aot_globals = HashMap::new();
        for exp in module.exports() {
            let name = exp.name();
            if member_export_names.contains(name) {
                continue;
            }
            match exp.ty() {
                ExternType::Func(_) => {
                    if let Some(func) = instance.get_func(&mut *store, name) {
                        aot_funcs.insert(name.to_string(), func);
                    }
                }
                ExternType::Global(_) => {
                    if let Some(global) = instance.get_global(&mut *store, name) {
                        aot_globals.insert(name.to_string(), global);
                    }
                }
                _ => {}
            }
        }

        Ok(Self {
            entries,
            slot_to_global: HashMap::new(),
            aot_funcs,
            aot_globals,
        })
    }

    /// O(1) lookup of a merged offline AOT exported function by export name.
    #[allow(dead_code)]
    pub fn lookup_aot_func(&self, name: &str) -> Option<Func> {
        self.aot_funcs.get(name).copied()
    }

    /// O(1) lookup of a merged offline AOT exported global by export name.
    #[allow(dead_code)]
    pub fn lookup_aot_global(&self, name: &str) -> Option<Global> {
        self.aot_globals.get(name).copied()
    }

    /// Harvest exact runtime module & directed-edge execution counters from an
    /// instrumented Super-Module right after guest execution finishes.
    #[allow(dead_code)]
    pub fn harvest_pgo_profile<T>(
        &self,
        mut store: impl wasmtime::AsContextMut<Data = T>,
        manifest: &SuperAotManifest,
    ) -> SuperPgoProfile {
        let mut prof = SuperPgoProfile {
            exact_counters: true,
            ..Default::default()
        };
        for (g_name, sha, entry_pc) in &manifest.pgo_module_map {
            if let Some(g) = self.aot_globals.get(g_name)
                && let wasmtime::Val::I64(v) = g.get(&mut store)
                && v > 0
            {
                let cnt = v as u64;
                *prof.module_hits.entry(sha.clone()).or_insert(0) += cnt;
                if *entry_pc != 0 {
                    *prof.frag_hits.entry(*entry_pc).or_insert(0) += cnt;
                }
            }
        }
        for (g_name, src_pc, dst_pc) in &manifest.pgo_edge_map {
            if let Some(g) = self.aot_globals.get(g_name)
                && let wasmtime::Val::I64(v) = g.get(&mut store)
                && v > 0
            {
                let cnt = v as u64;
                *prof
                    .edge_counts
                    .entry(SuperPgoProfile::edge_key(*src_pc, *dst_pc))
                    .or_insert(0) += cnt;
            }
        }
        prof
    }

    /// Clear any previous Super-Module witness global associated with `slot`.
    /// Must be called on BOTH `kw_host_jit_free(slot)` AND before overwriting `slot`.
    #[cfg(test)]
    pub fn clear_slot<T>(&mut self, mut store: impl wasmtime::AsContextMut<Data = T>, slot: u32) {
        if let Some(old_global) = self.slot_to_global.remove(&slot) {
            if matches!(old_global.get(&mut store), wasmtime::Val::I32(v) if v == slot as i32) {
                let _ = old_global.set(&mut store, wasmtime::Val::I32(0));
            }
        }
    }

    /// Bind a Super-Module member into `slot` (updating its `$g_tidx_j` witness global).
    #[cfg(test)]
    pub fn bind_slot<T>(
        &mut self,
        mut store: impl wasmtime::AsContextMut<Data = T>,
        slot: u32,
        global: Global,
    ) {
        // Guard slot != 0 because 0 is the uninstalled/invalidated sentinel.
        if slot > 0 && slot <= i32::MAX as u32 {
            if global.set(&mut store, wasmtime::Val::I32(slot as i32)).is_ok() {
                self.slot_to_global.insert(slot, global);
            }
        }
    }
}

// ---- Internal Parsing & Analysis Structures ----------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CanonFuncType {
    params: Vec<ValType>,
    results: Vec<ValType>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModKind {
    RegionV2,
    RegionV1,
    SelfLoop,
    SingleBlock,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExitKind {
    Done,
    Select,
    Side,
    Syscall,
}

impl ExitKind {
    fn weight(self) -> f64 {
        match self {
            ExitKind::Done => 3.0,
            ExitKind::Select => 2.0,
            ExitKind::Side => 1.0,
            ExitKind::Syscall => 0.5,
        }
    }
}

#[derive(Debug, Clone)]
struct RawEdge {
    fn_idx: usize,
    target_pc: u64,
    kind: ExitKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlSite {
    fn_idx: usize,
    target_pc: u64,
    ret_pc: u64,
}

fn untag_a64_pc(v: u64) -> u64 {
    let sign_ext = (((v as i64) << 8) >> 8) as u64;
    v & sign_ext
}

struct ParsedGlobal {
    ty: GlobalType,
    init_expr: ConstExpr,
}

struct ParsedActiveElem {
    table_index: u32,
    offset_expr: ConstExpr,
    func_indices: Vec<u32>,
}

struct ParsedFuncBody {
    locals: Vec<(u32, ValType)>,
    total_locals: u32,
    body_bytes_len: usize,
    /// Byte offset of body start in original module (for relative branch-hint offsets).
    body_start: u64,
    /// Raw slice range in `InputModule::wasm_bytes` for re-parsing operators during emit.
    body_range: std::ops::Range<usize>,
    /// If `Some`, emit a synthetic default-zero stub body (for offline AOT imported helpers).
    stub_results: Option<Vec<ValType>>,
}

struct ParsedModule {
    sha256: String,
    compile_idx: usize,
    wasm_bytes: Vec<u8>,
    mem0_ty: Option<MemoryType>,
    guest_va_ty: Option<MemoryType>,
    table_ty: Option<TableType>,
    local_tables: Vec<TableType>,
    active_elems: Vec<ParsedActiveElem>,
    types: Vec<CanonFuncType>,
    func_type_indices: Vec<u32>,
    entry_func_idx: u32,
    is_aot_module: bool,
    exported_funcs: Vec<(String, u32)>,
    exported_globals: Vec<(String, u32)>,
    fn_meta: FnFragmentMeta,
    globals: Vec<ParsedGlobal>,
    /// `local_func_idx -> (old_rel_offset -> taken)`
    branch_hints: HashMap<u32, HashMap<u32, bool>>,
    total_branch_hints: usize,
    code_bytes: usize,
    bodies: Vec<ParsedFuncBody>,
    kind: ModKind,
    has_loop: bool,
    /// True if this module carries the explicit `"kwemu.ro"` custom section or `FN_FLAG_RO_SEALED`.
    ro_sealed: bool,
    own_pcs: Vec<u64>,
    raw_edges: Vec<RawEdge>,
    /// Constant-PC `BL` call-sites (`x30 = ret_pc`, `l_npc = target_pc`, `l_code = CODE_DONE`).
    bl_sites: Vec<BlSite>,
    /// Per-function flag: contains a `RET` (`BR X30`) exit.
    fn_has_ret: Vec<bool>,
    /// Per-function flag: contains any dynamic/indirect/partial-select exit that can reach `chainOut`.
    fn_has_dyn_exit: Vec<bool>,
    /// Per-function set of constant PCs reached via non-`BL` chainable exits.
    fn_non_bl_exits: Vec<HashSet<u64>>,
}

#[derive(Debug, Clone)]
enum AbsVal {
    Dyn,
    Const(u64),
    LNpc,
    Select(Option<u64>, Option<u64>),
}

impl AbsVal {
    fn as_const(&self) -> Option<u64> {
        match *self {
            AbsVal::Const(v) => Some(v),
            _ => None,
        }
    }
}

struct ControlFrame {
    base: usize,
    n_results: usize,
}

struct IdentityReencode;

impl Reencode for IdentityReencode {
    type Error = std::convert::Infallible;
}

struct SuperReencoder<'a> {
    func_base: u32,
    global_base: u32,
    table_base: u32,
    has_imported_table: bool,
    type_map: &'a [u32],
}

impl<'a> Reencode for SuperReencoder<'a> {
    type Error = std::convert::Infallible;

    fn function_index(&mut self, func: u32) -> std::result::Result<u32, reencode::Error<Self::Error>> {
        Ok(self.func_base + func)
    }

    fn global_index(&mut self, global: u32) -> std::result::Result<u32, reencode::Error<Self::Error>> {
        Ok(self.global_base + global)
    }

    fn type_index(&mut self, ty: u32) -> std::result::Result<u32, reencode::Error<Self::Error>> {
        Ok(self.type_map[ty as usize])
    }

    fn memory_index(&mut self, memory: u32) -> std::result::Result<u32, reencode::Error<Self::Error>> {
        Ok(memory)
    }

    fn table_index(&mut self, table: u32) -> std::result::Result<u32, reencode::Error<Self::Error>> {
        if !self.has_imported_table {
            Ok(self.table_base + table)
        } else if table == 0 {
            Ok(0)
        } else {
            Ok(self.table_base + (table - 1))
        }
    }
}

fn convert_val_type(vt: wasmparser::ValType) -> Result<ValType> {
    let mut id = IdentityReencode;
    reencode::utils::val_type(&mut id, vt)
        .map_err(|e| wasmtime::format_err!("unsupported val type: {e}"))
}

fn unify_memory_type(base: &mut MemoryType, incoming: MemoryType) -> bool {
    if base.memory64 != incoming.memory64
        || base.shared != incoming.shared
        || base.page_size_log2 != incoming.page_size_log2
    {
        return false;
    }
    if incoming.shared && incoming.maximum.is_none() {
        return false;
    }
    base.minimum = base.minimum.min(incoming.minimum);
    base.maximum = match (base.maximum, incoming.maximum) {
        (Some(a), Some(b)) => Some(a.max(b)),
        _ if base.shared => return false,
        _ => None,
    };
    true
}

fn unify_table_type(base: &mut TableType, incoming: TableType) -> bool {
    if base.table64 != incoming.table64
        || base.shared != incoming.shared
        || base.element_type != incoming.element_type
    {
        return false;
    }
    base.minimum = base.minimum.min(incoming.minimum);
    base.maximum = match (base.maximum, incoming.maximum) {
        (Some(a), Some(b)) => Some(a.max(b)),
        _ => None,
    };
    true
}

fn parse_single_module(input: &InputModule) -> Result<ParsedModule> {
    let bytes = &input.wasm_bytes;
    let is_explicit_aot = input.is_aot_wasm();
    let mut id_re = IdentityReencode;

    let mut types: Vec<CanonFuncType> = Vec::new();
    let mut aot_imp_func_types: Vec<u32> = Vec::new();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut mem0_ty: Option<MemoryType> = None;
    let mut guest_va_ty: Option<MemoryType> = None;
    let mut table_ty: Option<TableType> = None;
    let mut local_tables: Vec<TableType> = Vec::new();
    let mut active_elems: Vec<ParsedActiveElem> = Vec::new();
    let mut globals: Vec<ParsedGlobal> = Vec::new();
    let mut entry_func_idx: Option<u32> = None;
    let mut exported_funcs: Vec<(String, u32)> = Vec::new();
    let mut exported_globals: Vec<(String, u32)> = Vec::new();
    let mut explicit_fn_meta: Option<FnFragmentMeta> = None;
    let mut branch_hints: HashMap<u32, HashMap<u32, bool>> = HashMap::new();
    let mut total_branch_hints = 0usize;
    let mut code_bytes = 0usize;
    let mut bodies: Vec<ParsedFuncBody> = Vec::new();
    let mut has_ro_custom_section = false;

    for payload in Parser::new(0).parse_all(bytes) {
        let payload = payload.context("wasmparser parse error")?;
        match payload {
            Payload::TypeSection(reader) => {
                for rec_group in reader {
                    let rec_group = rec_group?;
                    for sub_ty in rec_group.into_types() {
                        match sub_ty.composite_type.inner {
                            CompositeInnerType::Func(func_ty) => {
                                let mut params = Vec::with_capacity(func_ty.params().len());
                                for &p in func_ty.params() {
                                    params.push(convert_val_type(p)?);
                                }
                                let mut results = Vec::with_capacity(func_ty.results().len());
                                for &r in func_ty.results() {
                                    results.push(convert_val_type(r)?);
                                }
                                types.push(CanonFuncType { params, results });
                            }
                            _ => bail!("non-function type in JIT module"),
                        }
                    }
                }
            }
            Payload::ImportSection(reader) => {
                let mut mem_count = 0u32;
                let mut table_count = 0u32;
                for imp in reader.into_imports() {
                    let imp = imp?;
                    match (imp.module, imp.name, imp.ty) {
                        ("env", "memory", TypeRef::Memory(mty)) if mem_count == 0 => {
                            mem0_ty = Some(reencode::utils::memory_type(&mut id_re, mty));
                            mem_count += 1;
                        }
                        ("env", "guest_va", TypeRef::Memory(mty)) if mem_count == 1 => {
                            guest_va_ty = Some(reencode::utils::memory_type(&mut id_re, mty));
                            mem_count += 1;
                        }
                        ("env", "table", TypeRef::Table(tty)) if table_count == 0 => {
                            let enc_ty = reencode::utils::table_type(&mut id_re, tty)
                                .map_err(|e| wasmtime::format_err!("table type reencode: {e}"))?;
                            table_ty = Some(enc_ty);
                            table_count += 1;
                        }
                        (_, _, TypeRef::Func(ty_idx)) if is_explicit_aot => {
                            aot_imp_func_types.push(ty_idx);
                        }
                        (m, n, _) => {
                            bail!("incompatible import {m}.{n} in JIT module");
                        }
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                for ty_idx in reader {
                    func_type_indices.push(ty_idx?);
                }
            }
            Payload::TableSection(reader) if is_explicit_aot => {
                for tbl in reader {
                    let tbl = tbl?;
                    let enc_ty = reencode::utils::table_type(&mut id_re, tbl.ty)
                        .map_err(|e| wasmtime::format_err!("aot table type reencode: {e}"))?;
                    local_tables.push(enc_ty);
                }
            }
            Payload::ElementSection(reader) if is_explicit_aot => {
                for elem in reader {
                    let elem = elem?;
                    match elem.kind {
                        wasmparser::ElementKind::Active {
                            table_index,
                            offset_expr,
                        } => {
                            let enc_off = reencode::utils::const_expr(&mut id_re, offset_expr)
                                .map_err(|e| wasmtime::format_err!("aot elem offset: {e}"))?;
                            let mut func_indices = Vec::new();
                            match elem.items {
                                wasmparser::ElementItems::Functions(fr) => {
                                    for fi in fr {
                                        func_indices.push(fi?);
                                    }
                                }
                                wasmparser::ElementItems::Expressions(_, er) => {
                                    for expr in er {
                                        let expr = expr?;
                                        let mut ops = expr.get_operators_reader();
                                        if let Ok(Operator::RefFunc { function_index }) = ops.read()
                                        {
                                            func_indices.push(function_index);
                                        } else {
                                            bail!("unsupported non-funcref expression in AOT element segment");
                                        }
                                    }
                                }
                            }
                            active_elems.push(ParsedActiveElem {
                                table_index: table_index.unwrap_or(0),
                                offset_expr: enc_off,
                                func_indices,
                            });
                        }
                        wasmparser::ElementKind::Declared => {}
                        wasmparser::ElementKind::Passive => {
                            bail!("unsupported passive element segment in AOT module");
                        }
                    }
                }
            }
            Payload::TableSection(_)
            | Payload::MemorySection(_)
            | Payload::StartSection { .. }
            | Payload::ElementSection(_)
            | Payload::DataSection(_)
            | Payload::TagSection(_) => {
                bail!("unsupported non-relocatable section in JIT module");
            }
            Payload::GlobalSection(reader) => {
                for g in reader {
                    let g = g?;
                    let ty = reencode::utils::global_type(&mut id_re, g.ty)
                        .map_err(|e| wasmtime::format_err!("global type reencode: {e}"))?;
                    let init_expr = reencode::utils::const_expr(&mut id_re, g.init_expr)
                        .map_err(|e| wasmtime::format_err!("const expr reencode: {e}"))?;
                    globals.push(ParsedGlobal { ty, init_expr });
                }
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp?;
                    match exp.kind {
                        ExternalKind::Func => {
                            if exp.name == "f" {
                                entry_func_idx = Some(exp.index);
                            }
                            exported_funcs.push((exp.name.to_string(), exp.index));
                        }
                        ExternalKind::Global => {
                            exported_globals.push((exp.name.to_string(), exp.index));
                        }
                        _ => {}
                    }
                }
            }
            Payload::CustomSection(reader) => {
                if reader.name() == RO_SEALED_CUSTOM_SECTION {
                    if reader.data().first().copied().unwrap_or(0) != 0 {
                        has_ro_custom_section = true;
                    }
                } else if reader.name() == KWEMU_FN_SECTION_NAME {
                    explicit_fn_meta = Some(FnFragmentMeta::parse_payload(reader.data())?);
                } else if let KnownCustom::BranchHints(hints_reader) = reader.as_known() {
                    for bhf in hints_reader {
                        let bhf = bhf?;
                        let entry = branch_hints.entry(bhf.func).or_default();
                        for hint in bhf.hints {
                            let hint = hint?;
                            entry.insert(hint.func_offset, hint.taken);
                            total_branch_hints += 1;
                        }
                    }
                }
            }
            Payload::CodeSectionStart { size, .. } => {
                code_bytes = size as usize;
            }
            Payload::CodeSectionEntry(body) => {
                let mut locals = Vec::new();
                let mut total_locals = 0u32;
                let locals_reader = body.get_locals_reader()?;
                for item in locals_reader {
                    let (count, vt) = item?;
                    locals.push((count, convert_val_type(vt)?));
                    total_locals = total_locals.saturating_add(count);
                }
                let range = body.range();
                let body_start = range.start;
                let body_range = (range.start as usize)..(range.end as usize);
                let body_bytes_len = body_range.len();
                bodies.push(ParsedFuncBody {
                    locals,
                    total_locals,
                    body_bytes_len,
                    body_start,
                    body_range,
                    stub_results: None,
                });
            }
            _ => {}
        }
    }

    if !aot_imp_func_types.is_empty() {
        let mut new_fti = Vec::with_capacity(aot_imp_func_types.len() + func_type_indices.len());
        let mut new_bodies = Vec::with_capacity(aot_imp_func_types.len() + bodies.len());
        for &ty_idx in &aot_imp_func_types {
            let results = types
                .get(ty_idx as usize)
                .map(|t| t.results.clone())
                .ok_or_else(|| {
                    wasmtime::format_err!("AOT imported func type index {ty_idx} out of range")
                })?;
            new_fti.push(ty_idx);
            new_bodies.push(ParsedFuncBody {
                locals: Vec::new(),
                total_locals: 0,
                body_bytes_len: 0,
                body_start: 0,
                body_range: 0..0,
                stub_results: Some(results),
            });
        }
        new_fti.extend(func_type_indices);
        new_bodies.extend(bodies);
        func_type_indices = new_fti;
        bodies = new_bodies;
    }

    let is_aot_module =
        is_explicit_aot || (entry_func_idx.is_none() && !exported_funcs.is_empty());
    let Some(entry_func_idx) = entry_func_idx.or_else(|| {
        if is_aot_module {
            exported_funcs.first().map(|(_, idx)| *idx)
        } else {
            None
        }
    }) else {
        bail!("JIT/AOT module missing exported function");
    };
    if !is_aot_module && mem0_ty.is_none() {
        bail!("JIT module missing env.memory import");
    }
    if func_type_indices.len() != bodies.len() || bodies.is_empty() {
        bail!("JIT/AOT module function/code section mismatch");
    }
    if (entry_func_idx as usize) >= bodies.len() {
        bail!("JIT/AOT module exported entry index {entry_func_idx} out of range");
    }

    // Analyze PCs, constant-PC exits, `BL` call-sites, `RET` exits, and RO-sealed metadata.
    let mut exact_own_pcs: HashSet<u64> = HashSet::new();
    let mut stop_pcs: HashSet<u64> = HashSet::new();
    let mut target_if_pcs: HashSet<u64> = HashSet::new();
    let mut handback_pcs: Vec<(u64, u64)> = Vec::new();
    let mut raw_exit_sites: Vec<(usize, ExitKind, Vec<u64>)> = Vec::new();
    let mut bl_sites: Vec<BlSite> = Vec::new();
    let mut fn_has_ret = vec![false; bodies.len()];
    let mut fn_has_dyn_exit = vec![false; bodies.len()];
    let mut fn_non_bl_exits: Vec<HashSet<u64>> = vec![HashSet::new(); bodies.len()];
    let mut has_loop = false;
    let mut has_br_table = false;

    for (fi, fb) in bodies.iter().enumerate() {
        if is_aot_module || fb.stub_results.is_some() {
            continue;
        }
        let fn_ty_idx = func_type_indices[fi] as usize;
        let fn_params = types.get(fn_ty_idx).map_or(0, |t| t.params.len() as u32);
        let fn_results = types.get(fn_ty_idx).map_or(0, |t| t.results.len());
        let max_valid_local = fn_params.saturating_add(fb.total_locals);
        let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(
            &bytes[fb.body_range.clone()],
            fb.body_start,
        ));
        let ops_vec: Vec<Operator<'_>> = body
            .get_operators_reader()?
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for op in &ops_vec {
            match *op {
                Operator::LocalGet { local_index }
                | Operator::LocalSet { local_index }
                | Operator::LocalTee { local_index }
                    if local_index >= max_valid_local =>
                {
                    bail!(
                        "invalid local index {local_index} >= {max_valid_local} in input module func {fi}"
                    );
                }
                _ => {}
            }
        }

        // Pre-scan function body for `l_x32`, `x30` locals (offset 240 on mem 0),
        // and `RET` (`br x30` untag sequence).
        let mut x_ptr_locals: HashSet<u32> = HashSet::new();
        x_ptr_locals.insert(0);
        for w in ops_vec.windows(3) {
            if let (
                Operator::LocalGet { local_index: 0 },
                Operator::I32WrapI64,
                Operator::LocalSet { local_index },
            ) = (&w[0], &w[1], &w[2])
            {
                x_ptr_locals.insert(*local_index);
            }
        }

        let mut x30_load_locals: HashSet<u32> = HashSet::new();
        let mut x30_store_locals: HashSet<u32> = HashSet::new();
        for i in 0..ops_vec.len() {
            if i + 2 < ops_vec.len() {
                if let (
                    Operator::LocalGet { local_index: base },
                    Operator::I64Load { memarg },
                    Operator::LocalSet { local_index: dst },
                ) = (&ops_vec[i], &ops_vec[i + 1], &ops_vec[i + 2])
                {
                    if x_ptr_locals.contains(base)
                        && memarg.offset == 240
                        && memarg.target == ParseMemArgTarget::Memory(0)
                    {
                        x30_load_locals.insert(*dst);
                    }
                }
                if let (
                    Operator::LocalGet { local_index: base },
                    Operator::LocalGet { local_index: src },
                    Operator::I64Store { memarg },
                ) = (&ops_vec[i], &ops_vec[i + 1], &ops_vec[i + 2])
                {
                    if x_ptr_locals.contains(base)
                        && memarg.offset == 240
                        && memarg.target == ParseMemArgTarget::Memory(0)
                    {
                        x30_store_locals.insert(*src);
                    }
                }
            }
            // Detect `branch.zig` untag sequence on `x30` (`RET`):
            // local.get $x30; local.tee 4; i64.const 8; i64.shl; i64.const 8; i64.shr_s;
            // local.get 4; i64.and; local.set 4; i64.const 64; local.set 5
            if i + 10 < ops_vec.len() {
                if let (
                    Operator::LocalGet { local_index: src },
                    Operator::LocalTee {
                        local_index: L_NPC,
                    },
                    Operator::I64Const { value: 8 },
                    Operator::I64Shl,
                    Operator::I64Const { value: 8 },
                    Operator::I64ShrS,
                    Operator::LocalGet {
                        local_index: L_NPC,
                    },
                    Operator::I64And,
                    Operator::LocalSet {
                        local_index: L_NPC,
                    },
                    Operator::I64Const { value: 64 },
                    Operator::LocalSet {
                        local_index: L_CODE,
                    },
                ) = (
                    &ops_vec[i],
                    &ops_vec[i + 1],
                    &ops_vec[i + 2],
                    &ops_vec[i + 3],
                    &ops_vec[i + 4],
                    &ops_vec[i + 5],
                    &ops_vec[i + 6],
                    &ops_vec[i + 7],
                    &ops_vec[i + 8],
                    &ops_vec[i + 9],
                    &ops_vec[i + 10],
                ) {
                    if x30_load_locals.contains(src) || x30_store_locals.contains(src) {
                        fn_has_ret[fi] = true;
                    }
                }
            }
        }

        let mut stack: Vec<AbsVal> = Vec::with_capacity(32);
        let mut frames: Vec<ControlFrame> = vec![ControlFrame {
            base: 0,
            n_results: fn_results,
        }];
        let mut pending_npc: Option<AbsVal> = None;
        let mut pending_x30: Option<u64> = None;

        let pop1 = |stack: &mut Vec<AbsVal>, frames: &[ControlFrame]| -> AbsVal {
            let base = frames.last().map_or(0, |f| f.base);
            if stack.len() > base {
                stack.pop().unwrap_or(AbsVal::Dyn)
            } else {
                AbsVal::Dyn
            }
        };

        let mut commit_exit = |npc: &AbsVal, code_val: &AbsVal, x30_pc: Option<u64>| {
            let Some(code_num) = code_val.as_const() else {
                fn_has_dyn_exit[fi] = true;
                return;
            };
            let mut targets = Vec::new();
            let mut is_select = false;
            let mut has_unknown_arm = false;
            match *npc {
                AbsVal::Const(pc) => targets.push(pc),
                AbsVal::Select(a, b) => {
                    is_select = true;
                    if let Some(pa) = a {
                        targets.push(pa);
                    } else {
                        has_unknown_arm = true;
                    }
                    if let Some(pb) = b {
                        targets.push(pb);
                    } else {
                        has_unknown_arm = true;
                    }
                }
                _ => {
                    has_unknown_arm = true;
                }
            }
            if code_num == CODE_DONE_STOP || code_num == CODE_RETRY {
                for &pc in &targets {
                    stop_pcs.insert(pc);
                    exact_own_pcs.insert(pc);
                }
                return;
            }
            if code_num == CODE_V2_XFER {
                for &pc in &targets {
                    exact_own_pcs.insert(pc);
                }
                return;
            }
            if code_num == CODE_CHAIN {
                return;
            }
            if code_num < CODE_DONE {
                for &pc in &targets {
                    handback_pcs.push((pc, code_num));
                }
                return;
            }
            if code_num == CODE_SYSCALL {
                if !targets.is_empty() {
                    raw_exit_sites.push((fi, ExitKind::Syscall, targets));
                }
                return;
            }
            // Chainable exit (`CODE_DONE`, `CODE_DONE_SIDE`, or `>= CODE_SIDE`).
            if has_unknown_arm {
                fn_has_dyn_exit[fi] = true;
            }
            if targets.is_empty() {
                return;
            }
            let mut is_bl = false;
            if code_num == CODE_DONE && !is_select && targets.len() == 1 {
                if let Some(ret_pc) = x30_pc {
                    let target_pc = targets[0];
                    if ret_pc != target_pc
                        && (ret_pc & 3) == 0
                        && untag_a64_pc(ret_pc) == ret_pc
                    {
                        bl_sites.push(BlSite {
                            fn_idx: fi,
                            target_pc,
                            ret_pc,
                        });
                        is_bl = true;
                    }
                }
            }
            for &pc in &targets {
                if !is_bl {
                    fn_non_bl_exits[fi].insert(pc);
                }
            }
            let kind = if code_num == CODE_DONE_SIDE || code_num >= CODE_SIDE {
                ExitKind::Side
            } else if is_select {
                ExitKind::Select
            } else {
                ExitKind::Done
            };
            raw_exit_sites.push((fi, kind, targets));
        };

        for op in &ops_vec {
            match *op {
                Operator::Unreachable | Operator::Return => {
                    if let Some(top) = frames.last() {
                        stack.truncate(top.base);
                    }
                    pending_npc = None;
                    pending_x30 = None;
                }
                Operator::Nop => {}
                Operator::Block { blockty }
                | Operator::Loop { blockty }
                | Operator::If { blockty } => {
                    if matches!(op, Operator::If { .. }) {
                        pop1(&mut stack, &frames);
                    }
                    if matches!(op, Operator::Loop { .. }) {
                        has_loop = true;
                    }
                    let (np, nr) = match blockty {
                        wasmparser::BlockType::Empty => (0, 0),
                        wasmparser::BlockType::Type(_) => (0, 1),
                        wasmparser::BlockType::FuncType(idx) => types
                            .get(idx as usize)
                            .map_or((0, 0), |t| (t.params.len(), t.results.len())),
                    };
                    let base = stack.len().saturating_sub(np);
                    frames.push(ControlFrame {
                        base,
                        n_results: nr,
                    });
                    pending_npc = None;
                    pending_x30 = None;
                }
                Operator::Else => {
                    if let Some(top) = frames.last() {
                        stack.truncate(top.base);
                    }
                    pending_npc = None;
                    pending_x30 = None;
                }
                Operator::End => {
                    if let Some(fin) = frames.pop() {
                        stack.truncate(fin.base);
                        for _ in 0..fin.n_results {
                            stack.push(AbsVal::Dyn);
                        }
                    }
                    pending_npc = None;
                    pending_x30 = None;
                }
                Operator::Br { .. } => {
                    if let Some(top) = frames.last() {
                        stack.truncate(top.base);
                    }
                    pending_npc = None;
                    pending_x30 = None;
                }
                Operator::BrIf { .. } => {
                    pop1(&mut stack, &frames);
                    pending_npc = None;
                    pending_x30 = None;
                }
                Operator::BrTable { .. } => {
                    has_br_table = true;
                    if let Some(top) = frames.last() {
                        stack.truncate(top.base);
                    }
                    pending_npc = None;
                    pending_x30 = None;
                }
                Operator::Call { function_index } | Operator::ReturnCall { function_index } => {
                    let (np, nr) = func_type_indices
                        .get(function_index as usize)
                        .and_then(|&ti| types.get(ti as usize))
                        .map_or((0, 0), |t| (t.params.len(), t.results.len()));
                    for _ in 0..np {
                        pop1(&mut stack, &frames);
                    }
                    if matches!(op, Operator::ReturnCall { .. }) {
                        if let Some(top) = frames.last() {
                            stack.truncate(top.base);
                        }
                        pending_npc = None;
                        pending_x30 = None;
                    } else {
                        for _ in 0..nr {
                            stack.push(AbsVal::Dyn);
                        }
                    }
                }
                Operator::CallIndirect { type_index, .. }
                | Operator::ReturnCallIndirect { type_index, .. } => {
                    let (np, nr) = types
                        .get(type_index as usize)
                        .map_or((0, 0), |t| (t.params.len(), t.results.len()));
                    for _ in 0..(np + 1) {
                        pop1(&mut stack, &frames);
                    }
                    if matches!(op, Operator::ReturnCallIndirect { .. }) {
                        if let Some(top) = frames.last() {
                            stack.truncate(top.base);
                        }
                        pending_npc = None;
                        pending_x30 = None;
                    } else {
                        for _ in 0..nr {
                            stack.push(AbsVal::Dyn);
                        }
                    }
                }
                Operator::Drop => {
                    pop1(&mut stack, &frames);
                }
                Operator::Select | Operator::TypedSelect { .. } => {
                    let _cond = pop1(&mut stack, &frames);
                    let b = pop1(&mut stack, &frames);
                    let a = pop1(&mut stack, &frames);
                    stack.push(AbsVal::Select(a.as_const(), b.as_const()));
                }
                Operator::LocalGet { local_index } => {
                    if local_index == L_NPC {
                        stack.push(AbsVal::LNpc);
                    } else {
                        stack.push(AbsVal::Dyn);
                    }
                }
                Operator::LocalSet { local_index } => {
                    let val = pop1(&mut stack, &frames);
                    if x30_store_locals.contains(&local_index) {
                        pending_x30 = val.as_const();
                    }
                    if local_index == L_NPC {
                        pending_npc = Some(val);
                    } else if local_index == L_CODE {
                        if let Some(ref npc) = pending_npc {
                            commit_exit(npc, &val, pending_x30);
                        }
                        pending_npc = None;
                        pending_x30 = None;
                    }
                }
                Operator::LocalTee { local_index } => {
                    let val = pop1(&mut stack, &frames);
                    if x30_store_locals.contains(&local_index) {
                        pending_x30 = val.as_const();
                    }
                    if local_index == L_NPC {
                        pending_npc = Some(val.clone());
                    } else if local_index == L_CODE {
                        if let Some(ref npc) = pending_npc {
                            commit_exit(npc, &val, pending_x30);
                        }
                        pending_npc = None;
                        pending_x30 = None;
                    }
                    stack.push(val);
                }
                Operator::I64Const { value } => {
                    stack.push(AbsVal::Const(value as u64));
                }
                Operator::I64Eq => {
                    let rhs = pop1(&mut stack, &frames);
                    let lhs = pop1(&mut stack, &frames);
                    match (&lhs, &rhs) {
                        (AbsVal::LNpc, AbsVal::Const(pc)) | (AbsVal::Const(pc), AbsVal::LNpc) => {
                            target_if_pcs.insert(*pc);
                        }
                        _ => {}
                    }
                    stack.push(AbsVal::Dyn);
                }
                Operator::GlobalGet { .. }
                | Operator::I32Const { .. }
                | Operator::F32Const { .. }
                | Operator::F64Const { .. }
                | Operator::V128Const { .. }
                | Operator::MemorySize { .. }
                | Operator::RefNull { .. }
                | Operator::RefFunc { .. } => {
                    stack.push(AbsVal::Dyn);
                }
                Operator::GlobalSet { .. } => {
                    pop1(&mut stack, &frames);
                }
                // Stores pop 2
                Operator::I32Store { .. }
                | Operator::I64Store { .. }
                | Operator::F32Store { .. }
                | Operator::F64Store { .. }
                | Operator::I32Store8 { .. }
                | Operator::I32Store16 { .. }
                | Operator::I64Store8 { .. }
                | Operator::I64Store16 { .. }
                | Operator::I64Store32 { .. }
                | Operator::V128Store { .. }
                | Operator::V128Store8Lane { .. }
                | Operator::V128Store16Lane { .. }
                | Operator::V128Store32Lane { .. }
                | Operator::V128Store64Lane { .. }
                | Operator::TableSet { .. } => {
                    pop1(&mut stack, &frames);
                    pop1(&mut stack, &frames);
                }
                Operator::MemoryCopy { .. }
                | Operator::MemoryFill { .. }
                | Operator::TableCopy { .. }
                | Operator::TableFill { .. } => {
                    pop1(&mut stack, &frames);
                    pop1(&mut stack, &frames);
                    pop1(&mut stack, &frames);
                }
                // Wide arithmetic (2 -> 2 or 4 -> 2)
                Operator::I64Add128 | Operator::I64Sub128 => {
                    for _ in 0..4 {
                        pop1(&mut stack, &frames);
                    }
                    stack.push(AbsVal::Dyn);
                    stack.push(AbsVal::Dyn);
                }
                Operator::I64MulWideS | Operator::I64MulWideU => {
                    pop1(&mut stack, &frames);
                    pop1(&mut stack, &frames);
                    stack.push(AbsVal::Dyn);
                    stack.push(AbsVal::Dyn);
                }
                // Ternary SIMD (3 -> 1)
                Operator::V128Bitselect
                | Operator::F32x4RelaxedMadd
                | Operator::F32x4RelaxedNmadd
                | Operator::F64x2RelaxedMadd
                | Operator::F64x2RelaxedNmadd
                | Operator::I8x16RelaxedLaneselect
                | Operator::I16x8RelaxedLaneselect
                | Operator::I32x4RelaxedLaneselect
                | Operator::I64x2RelaxedLaneselect
                | Operator::I32x4RelaxedDotI8x16I7x16AddS => {
                    pop1(&mut stack, &frames);
                    pop1(&mut stack, &frames);
                    pop1(&mut stack, &frames);
                    stack.push(AbsVal::Dyn);
                }
                // Unary loads/conversions/checks (1 -> 1)
                Operator::I32Load { .. }
                | Operator::I64Load { .. }
                | Operator::F32Load { .. }
                | Operator::F64Load { .. }
                | Operator::I32Load8S { .. }
                | Operator::I32Load8U { .. }
                | Operator::I32Load16S { .. }
                | Operator::I32Load16U { .. }
                | Operator::I64Load8S { .. }
                | Operator::I64Load8U { .. }
                | Operator::I64Load16S { .. }
                | Operator::I64Load16U { .. }
                | Operator::I64Load32S { .. }
                | Operator::I64Load32U { .. }
                | Operator::V128Load { .. }
                | Operator::V128Load8x8S { .. }
                | Operator::V128Load8x8U { .. }
                | Operator::V128Load16x4S { .. }
                | Operator::V128Load16x4U { .. }
                | Operator::V128Load32x2S { .. }
                | Operator::V128Load32x2U { .. }
                | Operator::V128Load8Splat { .. }
                | Operator::V128Load16Splat { .. }
                | Operator::V128Load32Splat { .. }
                | Operator::V128Load64Splat { .. }
                | Operator::V128Load32Zero { .. }
                | Operator::V128Load64Zero { .. }
                | Operator::I32Eqz
                | Operator::I64Eqz
                | Operator::I32Clz
                | Operator::I32Ctz
                | Operator::I32Popcnt
                | Operator::I64Clz
                | Operator::I64Ctz
                | Operator::I64Popcnt
                | Operator::I32WrapI64
                | Operator::I64ExtendI32S
                | Operator::I64ExtendI32U
                | Operator::I32Extend8S
                | Operator::I32Extend16S
                | Operator::I64Extend8S
                | Operator::I64Extend16S
                | Operator::I64Extend32S
                | Operator::F32Abs
                | Operator::F32Neg
                | Operator::F32Ceil
                | Operator::F32Floor
                | Operator::F32Trunc
                | Operator::F32Nearest
                | Operator::F32Sqrt
                | Operator::F64Abs
                | Operator::F64Neg
                | Operator::F64Ceil
                | Operator::F64Floor
                | Operator::F64Trunc
                | Operator::F64Nearest
                | Operator::F64Sqrt
                | Operator::I32TruncF32S
                | Operator::I32TruncF32U
                | Operator::I32TruncF64S
                | Operator::I32TruncF64U
                | Operator::I64TruncF32S
                | Operator::I64TruncF32U
                | Operator::I64TruncF64S
                | Operator::I64TruncF64U
                | Operator::I32TruncSatF32S
                | Operator::I32TruncSatF32U
                | Operator::I32TruncSatF64S
                | Operator::I32TruncSatF64U
                | Operator::I64TruncSatF32S
                | Operator::I64TruncSatF32U
                | Operator::I64TruncSatF64S
                | Operator::I64TruncSatF64U
                | Operator::F32ConvertI32S
                | Operator::F32ConvertI32U
                | Operator::F32ConvertI64S
                | Operator::F32ConvertI64U
                | Operator::F32DemoteF64
                | Operator::F64ConvertI32S
                | Operator::F64ConvertI32U
                | Operator::F64ConvertI64S
                | Operator::F64ConvertI64U
                | Operator::F64PromoteF32
                | Operator::I32ReinterpretF32
                | Operator::I64ReinterpretF64
                | Operator::F32ReinterpretI32
                | Operator::F64ReinterpretI64
                | Operator::RefIsNull
                | Operator::TableGet { .. }
                | Operator::MemoryGrow { .. } => {
                    pop1(&mut stack, &frames);
                    stack.push(AbsVal::Dyn);
                }
                // Default binary ops (2 -> 1)
                _ => {
                    pop1(&mut stack, &frames);
                    pop1(&mut stack, &frames);
                    stack.push(AbsVal::Dyn);
                }
            }
        }
    }

    exact_own_pcs.extend(target_if_pcs.iter().copied());

    // Infer entry PC from handback if no stop/v2_xfer/targetIf PCs were present.
    if exact_own_pcs.is_empty() && !handback_pcs.is_empty() {
        let mut best: Option<u64> = None;
        for &(pc, op_idx) in &handback_pcs {
            if op_idx == 0 {
                best = Some(pc);
                break;
            }
            let cand = pc.wrapping_sub(4u64.wrapping_mul(op_idx));
            if best.map_or(true, |b| cand < b) {
                best = Some(cand);
            }
        }
        if let Some(pc) = best {
            exact_own_pcs.insert(pc);
        }
    }

    let is_v2 = bodies.len() > 1
        && func_type_indices.iter().all(|&t| t == 0)
        && bodies[0].total_locals == 0;
    let kind = if is_v2 {
        ModKind::RegionV2
    } else if stop_pcs.len() >= 2 || has_br_table || target_if_pcs.len() >= 2 {
        ModKind::RegionV1
    } else if stop_pcs.len() == 1 && has_loop {
        ModKind::SelfLoop
    } else {
        ModKind::SingleBlock
    };

    // Determine RO-sealed provenance strictly from the explicit `"kwemu.ro"` custom section
    // or `"kwemu.fn"` `FN_FLAG_RO_SEALED` bit (never inferred heuristically).
    let ro_sealed =
        has_ro_custom_section || explicit_fn_meta.as_ref().is_some_and(|m| m.is_ro_sealed());

    // Merge explicit `"kwemu.fn"` own PCs so PC-ownership resolution sees every fragment PC.
    if let Some(ref meta) = explicit_fn_meta {
        if meta.entry_pc != 0 {
            exact_own_pcs.insert(meta.entry_pc);
        }
        for &pc in &meta.member_pcs {
            exact_own_pcs.insert(pc);
        }
    }

    let mut own_pcs: Vec<u64> = exact_own_pcs.iter().copied().collect();
    own_pcs.sort_unstable();

    let mut raw_edges = Vec::new();
    let mut seen_entry_targets: HashSet<u64> = HashSet::new();
    for (fn_idx, kind, targets) in raw_exit_sites {
        for target_pc in targets {
            if !exact_own_pcs.contains(&target_pc) {
                if fn_idx == entry_func_idx as usize {
                    seen_entry_targets.insert(target_pc);
                }
                raw_edges.push(RawEdge {
                    fn_idx,
                    target_pc,
                    kind,
                });
            }
        }
    }

    let fn_meta = if let Some(meta) = explicit_fn_meta {
        for &exit_pc in &meta.internal_exit_pcs {
            if !exact_own_pcs.contains(&exit_pc) && seen_entry_targets.insert(exit_pc) {
                raw_edges.push(RawEdge {
                    fn_idx: entry_func_idx as usize,
                    target_pc: exit_pc,
                    kind: ExitKind::Done,
                });
            }
        }
        meta
    } else {
        FnFragmentMeta::inferred_legacy(&own_pcs, code_bytes)
    };

    Ok(ParsedModule {
        sha256: input.sha256.clone(),
        compile_idx: input.compile_idx,
        wasm_bytes: input.wasm_bytes.clone(),
        mem0_ty,
        guest_va_ty,
        table_ty,
        local_tables,
        active_elems,
        types,
        func_type_indices,
        entry_func_idx,
        is_aot_module,
        exported_funcs,
        exported_globals,
        fn_meta,
        globals,
        branch_hints,
        total_branch_hints,
        code_bytes,
        bodies,
        kind,
        has_loop,
        ro_sealed,
        own_pcs,
        raw_edges,
        bl_sites,
        fn_has_ret,
        fn_has_dyn_exit,
        fn_non_bl_exits,
    })
}

// ---- Tarjan SCC & Pettis-Hansen PGO Layout (matching tools/pgo-profile.mjs) --

#[derive(Debug, Clone)]
struct WeightedEdge {
    to: usize,
    count: usize,
    weight: f64,
}

fn compute_tarjan_scc(n: usize, adj: &[Vec<WeightedEdge>]) -> Vec<Vec<usize>> {
    let mut next_index = 0i32;
    let mut indices = vec![-1i32; n];
    let mut lowlink = vec![0i32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::with_capacity(n);
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    // Iterative Tarjan avoids recursion overflow on large module graphs.
    for start in 0..n {
        if indices[start] != -1 {
            continue;
        }
        let mut call_stack: Vec<(usize, usize)> = vec![(start, 0)];
        indices[start] = next_index;
        lowlink[start] = next_index;
        next_index += 1;
        stack.push(start);
        on_stack[start] = true;

        while let Some(frame) = call_stack.last_mut() {
            let u = frame.0;
            if frame.1 < adj[u].len() {
                let v = adj[u][frame.1].to;
                frame.1 += 1;
                if indices[v] == -1 {
                    indices[v] = next_index;
                    lowlink[v] = next_index;
                    next_index += 1;
                    stack.push(v);
                    on_stack[v] = true;
                    call_stack.push((v, 0));
                } else if on_stack[v] && indices[v] < lowlink[u] {
                    lowlink[u] = indices[v];
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    if lowlink[u] < lowlink[parent] {
                        lowlink[parent] = lowlink[u];
                    }
                }
                if lowlink[u] == indices[u] {
                    let mut comp = Vec::new();
                    while let Some(w) = stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == u {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }
    sccs
}

struct LayoutMetrics {
    mean_span_bytes: f64,
    within_64k_pct: f64,
    adjacent_edges: usize,
}

fn eval_layout_metrics(
    modules: &[ParsedModule],
    adj: &[Vec<WeightedEdge>],
    order: &[usize],
) -> LayoutMetrics {
    let n = modules.len();
    let mut offset = vec![0.0f64; n];
    let mut pos_of = vec![0usize; n];
    let mut cursor = 0.0f64;
    for (pos, &idx) in order.iter().enumerate() {
        pos_of[idx] = pos;
        let sz = modules[idx].code_bytes.max(1) as f64;
        offset[idx] = cursor + sz * 0.5;
        cursor += sz;
    }

    let mut span_sum = 0.0f64;
    let mut total_edges = 0usize;
    let mut within_64k = 0usize;
    let mut adjacent = 0usize;

    for u in 0..n {
        for e in &adj[u] {
            let dist = (offset[e.to] - offset[u]).abs();
            span_sum += dist * (e.count as f64);
            total_edges += e.count;
            if dist <= 65536.0 {
                within_64k += e.count;
            }
            if pos_of[e.to].abs_diff(pos_of[u]) == 1 {
                adjacent += e.count;
            }
        }
    }

    if total_edges == 0 {
        LayoutMetrics {
            mean_span_bytes: 0.0,
            within_64k_pct: 100.0,
            adjacent_edges: 0,
        }
    } else {
        LayoutMetrics {
            mean_span_bytes: span_sum / (total_edges as f64),
            within_64k_pct: (within_64k as f64) * 100.0 / (total_edges as f64),
            adjacent_edges: adjacent,
        }
    }
}

struct PgoPlan {
    order: Vec<usize>,
    /// Per-module PGO heat score indexed by `orig_idx`.
    heat: Vec<f64>,
    /// Maps guest PC -> latest owning module index in `modules` (pre-reordering).
    latest_pc_owner: HashMap<u64, usize>,
    scc_count: usize,
    multi_node_sccs: usize,
    const_exit_sites: usize,
    resolved_edges: usize,
    naive_metrics: LayoutMetrics,
    pgo_metrics: LayoutMetrics,
}

fn compute_pgo_layout(
    modules: &[ParsedModule],
    enable_pgo: bool,
    pgo_profile: Option<&SuperPgoProfile>,
) -> PgoPlan {
    let n = modules.len();

    // Map each PC to its latest chronological owning module (highest compile_idx),
    // and track growth generations for superseded warmup modules.
    let mut latest_pc_owner: HashMap<u64, usize> = HashMap::new();
    for (i, m) in modules.iter().enumerate() {
        for &pc in &m.own_pcs {
            latest_pc_owner.insert(pc, i);
        }
    }

    let mut superseded = vec![false; n];
    let mut growth_generations = vec![1usize; n];
    for (i, m) in modules.iter().enumerate() {
        if m.own_pcs.is_empty() {
            continue;
        }
        let mut all_covered_later = true;
        let mut targets = HashSet::new();
        for &pc in &m.own_pcs {
            match latest_pc_owner.get(&pc) {
                Some(&latest) if latest > i => {
                    targets.insert(latest);
                }
                _ => {
                    all_covered_later = false;
                    break;
                }
            }
        }
        if all_covered_later {
            superseded[i] = true;
            for t in targets {
                growth_generations[t] += 1;
            }
        }
    }

    // Build inter-module edge map.
    let mut adj_map: Vec<BTreeMap<usize, (usize, f64)>> = vec![BTreeMap::new(); n];
    let mut const_exit_sites = 0usize;
    let mut resolved_edges = 0usize;

    for (u, m) in modules.iter().enumerate() {
        let src_pc = m.fn_meta.entry_pc;
        for edge in &m.raw_edges {
            const_exit_sites += 1;
            if let Some(&v) = latest_pc_owner.get(&edge.target_pc) {
                if v != u {
                    resolved_edges += 1;
                    let ent = adj_map[u].entry(v).or_insert((0, 0.0));
                    ent.0 += 1;
                    let mut ew = edge.kind.weight();
                    if let Some(prof) = pgo_profile {
                        let obs = prof.edge_count(src_pc, edge.target_pc);
                        if obs > 0 {
                            ew *= 1.0 + (1.0 + obs as f64).log2() * if prof.exact_counters { 4.0 } else { 1.5 };
                        }
                    }
                    ent.1 += ew;
                }
            }
        }
    }

    let mut in_deg = vec![0usize; n];
    let mut out_deg = vec![0usize; n];
    for (u, m) in adj_map.iter().enumerate() {
        for (&v, &(cnt, _)) in m {
            out_deg[u] += cnt;
            in_deg[v] += cnt;
        }
    }

    let max_compile_idx = modules
        .iter()
        .map(|m| m.compile_idx)
        .max()
        .unwrap_or(1)
        .max(1) as f64;
    let mut heat = vec![1.0f64; n];
    for (u, m) in modules.iter().enumerate() {
        let kind_bonus = match m.kind {
            ModKind::RegionV2 => 4.0,
            ModKind::RegionV1 => 3.5,
            ModKind::SelfLoop => 3.0,
            ModKind::SingleBlock => 1.0,
        };
        let earliness_bonus = 1.0 + 1.5 * (1.0 - (m.compile_idx as f64) / (max_compile_idx + 1.0));
        let growth_bonus = 1.0 + 0.85 * (growth_generations[u].saturating_sub(1) as f64);
        let loop_bonus = if m.has_loop { 1.5 } else { 1.0 };
        let degree_bonus = 1.0 + ((1 + in_deg[u] * 2 + out_deg[u]) as f64).log2();
        let member_bonus = 1.0 + 0.25 * (m.own_pcs.len().clamp(1, 16) as f64);
        let mut score =
            kind_bonus * earliness_bonus * growth_bonus * loop_bonus * degree_bonus * member_bonus;
        // Keep superseded warmup modules in the Super-Module for 100% cache hits,
        // but sink them to the cold tail so steady-state regions stay tightly packed in L1i.
        if superseded[u] {
            score *= 0.1;
        }
        if let Some(prof) = pgo_profile {
            let mw = prof.module_weight(&m.sha256);
            let fw = prof.frag_weight(m.fn_meta.entry_pc);
            let obs = mw.max(fw);
            if obs > 0 {
                let boost = 1.0 + (1.0 + obs as f64).log2() * if prof.exact_counters { 3.0 } else { 1.0 };
                score *= boost;
            } else if prof.exact_counters && !prof.module_hits.is_empty() {
                // Observed 0 executions in exact runtime profile: keep cold!
                score *= 0.25;
            }
        }
        heat[u] = score;
    }

    let adj: Vec<Vec<WeightedEdge>> = (0..n)
        .map(|u| {
            let mut edges: Vec<WeightedEdge> = adj_map[u]
                .iter()
                .map(|(&v, &(count, base_w))| WeightedEdge {
                    to: v,
                    count,
                    weight: base_w * (heat[u] * heat[v]).sqrt(),
                })
                .collect();
            edges.sort_by(|a, b| {
                b.weight
                    .total_cmp(&a.weight)
                    .then_with(|| b.count.cmp(&a.count))
                    .then_with(|| a.to.cmp(&b.to))
            });
            edges
        })
        .collect();

    let sccs = compute_tarjan_scc(n, &adj);
    let scc_count = sccs.len();
    let multi_node_sccs = sccs.iter().filter(|c| c.len() > 1).count();
    let naive_order: Vec<usize> = (0..n).collect();
    let naive_metrics = eval_layout_metrics(modules, &adj, &naive_order);

    if !enable_pgo || n <= 1 {
        let pgo_metrics = eval_layout_metrics(modules, &adj, &naive_order);
        return PgoPlan {
            order: naive_order,
            heat,
            latest_pc_owner,
            scc_count,
            multi_node_sccs,
            const_exit_sites,
            resolved_edges,
            naive_metrics,
            pgo_metrics,
        };
    }

    let mut node_scc = vec![0usize; n];
    for (sid, comp) in sccs.iter().enumerate() {
        for &u in comp {
            node_scc[u] = sid;
        }
    }

    let mut scc_heat = vec![0.0f64; scc_count];
    let mut scc_adj: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); scc_count];
    let mut scc_rev_adj: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); scc_count];
    for (sid, comp) in sccs.iter().enumerate() {
        let mut h = 0.0f64;
        for &u in comp {
            h += heat[u];
            for e in &adj[u] {
                let tsid = node_scc[e.to];
                if tsid == sid {
                    h += e.weight * 0.5;
                } else {
                    *scc_adj[sid].entry(tsid).or_insert(0.0) += e.weight;
                    *scc_rev_adj[tsid].entry(sid).or_insert(0.0) += e.weight;
                }
            }
        }
        scc_heat[sid] = h;
    }

    let mut sccs_by_heat: Vec<usize> = (0..scc_count).collect();
    sccs_by_heat.sort_by(|&a, &b| {
        scc_heat[b]
            .total_cmp(&scc_heat[a])
            .then_with(|| sccs[b].len().cmp(&sccs[a].len()))
            .then_with(|| a.cmp(&b))
    });

    // Pettis-Hansen hot-chain SCC ordering (prefers heaviest unplaced outgoing successor,
    // falling back to heaviest unplaced incoming caller so hot callers stay adjacent).
    let mut scc_placed = vec![false; scc_count];
    let mut scc_order = Vec::with_capacity(scc_count);
    for seed in sccs_by_heat {
        if scc_placed[seed] {
            continue;
        }
        let mut cur = Some(seed);
        while let Some(c) = cur {
            if scc_placed[c] {
                break;
            }
            scc_placed[c] = true;
            scc_order.push(c);
            let mut best_next = None;
            let mut best_w = -1.0f64;
            for (&next_sid, &w) in &scc_adj[c] {
                if !scc_placed[next_sid] && w > best_w {
                    best_w = w;
                    best_next = Some(next_sid);
                }
            }
            if best_next.is_none() {
                for (&prev_sid, &w) in &scc_rev_adj[c] {
                    if !scc_placed[prev_sid] && w > best_w {
                        best_w = w;
                        best_next = Some(prev_sid);
                    }
                }
            }
            cur = best_next;
        }
    }

    // Weighted greedy hot-chain DFS inside each SCC.
    let mut final_order = Vec::with_capacity(n);
    let mut node_visited = vec![false; n];
    for sid in scc_order {
        let mut comp = sccs[sid].clone();
        let in_comp: HashSet<usize> = comp.iter().copied().collect();
        comp.sort_by(|&a, &b| {
            heat[b]
                .total_cmp(&heat[a])
                .then_with(|| modules[a].compile_idx.cmp(&modules[b].compile_idx))
        });
        for start_node in comp {
            if node_visited[start_node] {
                continue;
            }
            let mut dfs_stack = vec![start_node];
            while let Some(u) = dfs_stack.pop() {
                if node_visited[u] {
                    continue;
                }
                node_visited[u] = true;
                final_order.push(u);
                // Push in reverse weight order so heaviest successor is popped immediately next.
                let nexts: Vec<usize> = adj[u]
                    .iter()
                    .filter(|e| in_comp.contains(&e.to) && !node_visited[e.to])
                    .map(|e| e.to)
                    .collect();
                for &v in nexts.iter().rev() {
                    dfs_stack.push(v);
                }
            }
        }
    }

    let pgo_metrics = eval_layout_metrics(modules, &adj, &final_order);
    PgoPlan {
        order: final_order,
        heat,
        latest_pc_owner,
        scc_count,
        multi_node_sccs,
        const_exit_sites,
        resolved_edges,
        naive_metrics,
        pgo_metrics,
    }
}

// ---- tailCallSlot Pattern Matcher & Super-Module Emitter ---------------------

struct TailCallMatch {
    len: usize,
    lt_local: u32,
    type_index: u32,
    has_i32_wrap: bool,
}

struct ChainOutBlock {
    block_start: usize,
    block_end: usize,
    tail_idx: usize,
    tail_match: TailCallMatch,
    depth_at_tail: u32,
}

struct RegionExitInfo {
    x_ptr_local: u32,
    /// Present for RegionV2 / RegionV1 (`cur` store right after `x[32] = l_npc`).
    cur_store: Option<RegionCurStore>,
}

struct RegionCurStore {
    is_v2_guarded: bool,
    start_idx: usize,
    end_idx: usize,
    cpu_ptr_local: u32,
    cur_memarg: MemArg,
}

#[derive(Debug, Clone)]
struct BlResolved {
    target_pc: u64,
    ret_pc: u64,
    callee_ord: usize,
    cont_ord: usize,
    need_x30_check: bool,
}

/// Match kwemu's `Emit.tailCallSlot(lt)` sequence (`src/emu/jitcore.zig:3171`):
/// `local.get 0; local.get 1; local.get 2; local.get 3; local.get $lt; i64.const 48; i64.shr_u; [i32.wrap_i64]; return_call_indirect type 0 table 0`
fn match_tail_call_slot(ops: &[(Operator<'_>, u32)], i: usize) -> Option<TailCallMatch> {
    if i + 8 > ops.len() {
        return None;
    }
    if !matches!(ops[i].0, Operator::LocalGet { local_index: 0 })
        || !matches!(ops[i + 1].0, Operator::LocalGet { local_index: 1 })
        || !matches!(ops[i + 2].0, Operator::LocalGet { local_index: 2 })
        || !matches!(ops[i + 3].0, Operator::LocalGet { local_index: 3 })
    {
        return None;
    }
    let Operator::LocalGet {
        local_index: lt_local,
    } = ops[i + 4].0
    else {
        return None;
    };
    if !matches!(ops[i + 5].0, Operator::I64Const { value: 48 })
        || !matches!(ops[i + 6].0, Operator::I64ShrU)
    {
        return None;
    }
    if i + 9 <= ops.len() && matches!(ops[i + 7].0, Operator::I32WrapI64) {
        if let Operator::ReturnCallIndirect {
            type_index,
            table_index: 0,
        } = ops[i + 8].0
        {
            return Some(TailCallMatch {
                len: 9,
                lt_local,
                type_index,
                has_i32_wrap: true,
            });
        }
    }
    if let Operator::ReturnCallIndirect {
        type_index,
        table_index: 0,
    } = ops[i + 7].0
    {
        return Some(TailCallMatch {
            len: 8,
            lt_local,
            type_index,
            has_i32_wrap: false,
        });
    }
    None
}

/// Match `Emit.chainOut`'s `block $leave ... end` wrapper (`src/emu/jitcore.zig:2952`)
/// containing `tailCallSlot(lt)` and verify no branch inside escapes `block $leave`.
fn match_chain_out_block(ops: &[(Operator<'_>, u32)]) -> Option<ChainOutBlock> {
    for start in 0..ops.len() {
        if start + 7 >= ops.len() {
            break;
        }
        if !matches!(
            (
                &ops[start].0,
                &ops[start + 1].0,
                &ops[start + 2].0,
                &ops[start + 3].0,
                &ops[start + 4].0,
                &ops[start + 5].0,
                &ops[start + 6].0,
            ),
            (
                Operator::Block {
                    blockty: wasmparser::BlockType::Empty
                },
                Operator::LocalGet {
                    local_index: L_CODE
                },
                Operator::I64Const { value: 64 },
                Operator::I64Sub,
                Operator::I64Const { value: 2 },
                Operator::I64GeU,
                Operator::BrIf { relative_depth: 0 },
            )
        ) {
            continue;
        }

        let mut depth: i32 = 0; // 0 inside `block $leave`
        let mut escaped = false;
        let mut found_tail: Option<(usize, TailCallMatch, u32)> = None;
        let mut block_end = None;

        let mut k = start + 1;
        while k < ops.len() {
            if found_tail.is_none() {
                if let Some(tm) = match_tail_call_slot(ops, k) {
                    found_tail = Some((k, tm, depth as u32));
                }
            }
            match &ops[k].0 {
                Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => {
                    depth += 1;
                }
                Operator::End => {
                    if depth == 0 {
                        block_end = Some(k);
                        break;
                    }
                    depth -= 1;
                }
                Operator::Br { relative_depth } | Operator::BrIf { relative_depth } => {
                    if *relative_depth as i32 > depth {
                        escaped = true;
                        break;
                    }
                }
                Operator::BrTable { targets } => {
                    if targets.default() as i32 > depth {
                        escaped = true;
                        break;
                    }
                    for t in targets.targets() {
                        if t.map_or(true, |d| d as i32 > depth) {
                            escaped = true;
                            break;
                        }
                    }
                    if escaped {
                        break;
                    }
                }
                _ => {}
            }
            k += 1;
        }

        if !escaped {
            if let (Some(be), Some((tail_idx, tail_match, depth_at_tail))) = (block_end, found_tail)
            {
                return Some(ChainOutBlock {
                    block_start: start,
                    block_end: be,
                    tail_idx,
                    tail_match,
                    depth_at_tail,
                });
            }
        }
    }
    None
}

/// Extract `x_ptr_local` (from `x[32] = l_npc`) and optional `regionExit` `cpu.jit.cur` store
/// immediately following `chainOut`'s `block $leave` `end`.
fn match_region_exit(ops: &[(Operator<'_>, u32)], after_end: usize) -> Option<RegionExitInfo> {
    let mut id_re = IdentityReencode;
    // Scan a tiny window after `block_end` (tolerates optional `statCx` counter increment).
    let scan_limit = (after_end + 16).min(ops.len());
    let mut x_ptr_local = None;
    let mut next_idx = after_end;
    for i in after_end..scan_limit {
        if i + 2 >= ops.len() {
            break;
        }
        if let (
            Operator::LocalGet { local_index: xp },
            Operator::LocalGet {
                local_index: L_NPC,
            },
            Operator::I64Store { memarg },
        ) = (&ops[i].0, &ops[i + 1].0, &ops[i + 2].0)
        {
            if memarg.offset == 256 && memarg.target == ParseMemArgTarget::Memory(0) {
                x_ptr_local = Some(*xp);
                next_idx = i + 3;
                break;
            }
        }
    }
    let x_ptr_local = x_ptr_local?;

    // Check for v2 guarded `regionExit`:
    // local.get 9; i64.const 0; i64.ne; if; local.get $cpu_ptr; local.get 1; local.get 9; i64.add; i64.store $ma; end
    let mut cur_store = None;
    if next_idx + 9 < ops.len() {
        if let (
            Operator::LocalGet { local_index: L_CUR },
            Operator::I64Const { value: 0 },
            Operator::I64Ne,
            Operator::If {
                blockty: wasmparser::BlockType::Empty,
            },
            Operator::LocalGet {
                local_index: cpu_ptr_local,
            },
            Operator::LocalGet { local_index: 1 },
            Operator::LocalGet { local_index: L_CUR },
            Operator::I64Add,
            Operator::I64Store { memarg },
            Operator::End,
        ) = (
            &ops[next_idx].0,
            &ops[next_idx + 1].0,
            &ops[next_idx + 2].0,
            &ops[next_idx + 3].0,
            &ops[next_idx + 4].0,
            &ops[next_idx + 5].0,
            &ops[next_idx + 6].0,
            &ops[next_idx + 7].0,
            &ops[next_idx + 8].0,
            &ops[next_idx + 9].0,
        ) {
            if memarg.target == ParseMemArgTarget::Memory(0) {
                if let Ok(enc_ma) = reencode::utils::mem_arg(&mut id_re, *memarg) {
                    cur_store = Some(RegionCurStore {
                        is_v2_guarded: true,
                        start_idx: next_idx,
                        end_idx: next_idx + 10,
                        cpu_ptr_local: *cpu_ptr_local,
                        cur_memarg: enc_ma,
                    });
                }
            }
        }
    }
    // Check for v1 unguarded `regionExit`:
    // local.get $cpu_ptr; local.get 1; local.get 9; i64.add; i64.store $ma
    if cur_store.is_none() && next_idx + 4 < ops.len() {
        if let (
            Operator::LocalGet {
                local_index: cpu_ptr_local,
            },
            Operator::LocalGet { local_index: 1 },
            Operator::LocalGet { local_index: L_CUR },
            Operator::I64Add,
            Operator::I64Store { memarg },
        ) = (
            &ops[next_idx].0,
            &ops[next_idx + 1].0,
            &ops[next_idx + 2].0,
            &ops[next_idx + 3].0,
            &ops[next_idx + 4].0,
        ) {
            if memarg.target == ParseMemArgTarget::Memory(0) {
                if let Ok(enc_ma) = reencode::utils::mem_arg(&mut id_re, *memarg) {
                    cur_store = Some(RegionCurStore {
                        is_v2_guarded: false,
                        start_idx: next_idx,
                        end_idx: next_idx + 5,
                        cpu_ptr_local: *cpu_ptr_local,
                        cur_memarg: enc_ma,
                    });
                }
            }
        }
    }

    Some(RegionExitInfo {
        x_ptr_local,
        cur_store,
    })
}

fn is_kwemu_entry_type(ty: &CanonFuncType) -> bool {
    ty.params == [ValType::I64, ValType::I64, ValType::I64, ValType::I64]
        && ty.results == [ValType::I64]
}

// ---- Fragment-to-Function Reassembly (`reassemble_fn_groups`) ----------------

struct StitchedFnGroup {
    group_id: usize,
    #[allow(dead_code)]
    fn_entry_pc: u64,
    /// Ordered module indices (`ord_j`) stitched into this unified function (`len >= 2`).
    hot_core_ord: Vec<usize>,
    /// Ordered module indices (`ord_j`) outlined as individual helper functions (over budget
    /// or explicitly tagged `FN_FLAG_COLD_OUTLINE`).
    #[allow(dead_code)]
    cold_outlined_ord: Vec<usize>,
}

struct FnReassemblyPlan {
    groups: Vec<StitchedFnGroup>,
    /// Maps `ord_j -> (group_idx, frag_idx_within_hot_core)` for every stitched non-dispatcher fragment.
    ord_to_stitched: HashMap<usize, (usize, u32)>,
    /// Ordered module indices (`ord_j`) that are `RegionV2` dispatchers belonging to a stitched
    /// group — kept as standalone 0-local leaf dispatchers (never sucked into a giant stitched frame!).
    v2_disp_ords: HashSet<usize>,
    fn_groups_detected: usize,
    fragments_reassembled: usize,
    functions_stitched: usize,
    hot_cold_outlined_fns: usize,
}

/// Maximum number of non-promoted `cpu.x[]` registers cached in intra-function shadow
/// locals inside a single stitched `$fn_merged` function (keeps Cranelift register
/// pressure lean and avoids spill-code bloat).
const MAX_STITCHED_SHADOW_REGS: usize = 8;

/// Metadata passed from `emit_stitched_fn_group` to `promote_super_module_reg_abi` so
/// stitched functions participate directly in K=3 Reg-ABI promotion with zero spills,
/// zero dead `$rvalid`/`$rdirty` branches on promoted regs, and full `cpu == 0` warmup support.
struct StitchedFuncMeta {
    /// `(gpr_slot, orig_rx_local)` for every register cached in this stitched function.
    cached_regs: Vec<(u8, u32)>,
    /// `(gpr_slot, start_op, end_op_inclusive)` for every shadow-cached `I64Load`
    /// (`local.set $tmp_addr; local.get $rvalid; ... end`) sequence.
    cached_load_sites: Vec<(u8, usize, usize)>,
    /// `(gpr_slot, start_op, end_op_inclusive)` for every shadow-cached `I64Store`
    /// `$rvalid`/`$rdirty` bitmask update tail after `local.set $rx; drop`.
    cached_store_tail_sites: Vec<(u8, usize, usize)>,
    /// `(gpr_slot, start_op, end_op_inclusive)` for every per-reg flush arm inside
    /// `emit_flush_dirty_regs`.
    cached_flush_arms: Vec<(u8, usize, usize)>,
    /// `(start_op, end_op_inclusive)` for every entire `if ($rdirty) { ... $rdirty = 0 }`
    /// block (deleted completely if ALL writable cached regs get promoted to Reg-ABI!).
    flush_blocks: Vec<(usize, usize)>,
    /// `(gpr_slot, op_idx)` for every uncached direct `I64Load` on `LX` offset `8*slot`.
    direct_load_sites: Vec<(u8, usize)>,
    /// `(gpr_slot, op_idx)` for every uncached direct `I64Store` on `LX` offset `8*slot`.
    direct_store_sites: Vec<(u8, usize)>,
    /// `(start_op, end_op_inclusive)` for every fragment's leading `if (cpu == 0) { ... }` guard.
    cpu_zero_guard_ranges: Vec<(usize, usize)>,
    read_mask: u32,
    write_mask: u32,
    disqualified_mask: u32,
    fragment_count: usize,
}

#[derive(Default)]
struct RegAbiLinkContext {
    stitched_funcs: HashMap<u32, StitchedFuncMeta>,
    stitched_shims: HashSet<u32>,
    shim_to_stitched: HashMap<u32, u32>,
    aot_funcs: HashSet<u32>,
    /// Per-function PGO execution heat indexed by global function index in the base Super-Module.
    fn_heat: Vec<f64>,
}

fn can_stitch_fragment(pm: &ParsedModule) -> bool {
    if pm.is_aot_module || !pm.fn_meta.is_fragment() || pm.fn_meta.fn_entry_pc == 0 {
        return false;
    }
    let entry_fi = pm.entry_func_idx as usize;
    let Some(&ty_idx) = pm.func_type_indices.get(entry_fi) else {
        return false;
    };
    let Some(ty) = pm.types.get(ty_idx as usize) else {
        return false;
    };
    if !is_kwemu_entry_type(ty) {
        return false;
    }
    // Reject non-nullable ref locals (cannot be zero-initialized if live-in across loop).
    for &(_, vt) in &pm.bodies[entry_fi].locals {
        if let ValType::Ref(rt) = vt
            && !rt.nullable
        {
            return false;
        }
    }
    true
}

fn is_module_v2_dispatcher(pm: &ParsedModule) -> bool {
    let fi = pm.entry_func_idx as usize;
    let Some(fb) = pm.bodies.get(fi) else {
        return false;
    };
    if fb.total_locals != 0 || pm.kind != ModKind::RegionV2 {
        return false;
    }
    let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(
        &pm.wasm_bytes[fb.body_range.clone()],
        fb.body_start,
    ));
    let Ok(reader) = body.get_operators_reader() else {
        return false;
    };
    let mut has_br_table = false;
    let mut has_return_call = false;
    for op in reader {
        if let Ok(op) = op {
            match op {
                Operator::BrTable { .. } => has_br_table = true,
                Operator::ReturnCall { .. } => has_return_call = true,
                _ => {}
            }
            if has_br_table && has_return_call {
                return true;
            }
        }
    }
    false
}

/// Group input `FN_FLAG_FRAGMENT` modules sharing the same `fn_entry_pc` (`>= 2` fragments),
/// enforce `budget`, and partition over-budget giant functions into Hot-Core (stitched) +
/// Cold-Outlined helper functions.
fn reassemble_fn_groups(
    parsed_all: &[ParsedModule],
    plan: &PgoPlan,
    orig_to_ordered: &[usize],
    budget: SuperMergeBudget,
    pgo_profile: Option<&SuperPgoProfile>,
) -> FnReassemblyPlan {
    let mut result = FnReassemblyPlan {
        groups: Vec::new(),
        ord_to_stitched: HashMap::new(),
        v2_disp_ords: HashSet::new(),
        fn_groups_detected: 0,
        fragments_reassembled: 0,
        functions_stitched: 0,
        hot_cold_outlined_fns: 0,
    };

    let mut by_fn: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let pm = &parsed_all[orig_idx];
        if can_stitch_fragment(pm) {
            by_fn.entry(pm.fn_meta.fn_entry_pc).or_default().push(ord_j);
        }
    }

    for (fn_entry_pc, mut members) in by_fn {
        if members.len() < 2 {
            continue;
        }
        result.fn_groups_detected += 1;

        let member_set: HashSet<usize> = members.iter().copied().collect();
        let mut intra_in_deg: HashMap<usize, usize> = HashMap::with_capacity(members.len());
        for &src_ord in &members {
            let src_orig = plan.order[src_ord];
            for edge in &parsed_all[src_orig].raw_edges {
                if let Some(&dst_orig) = plan.latest_pc_owner.get(&edge.target_pc) {
                    let dst_ord = orig_to_ordered[dst_orig];
                    if dst_ord != src_ord && member_set.contains(&dst_ord) {
                        *intra_in_deg.entry(dst_ord).or_insert(0) += 1;
                    }
                }
            }
        }

        // Prioritize entry fragment first, then non-cold fragments by PGO runtime heat,
        // intra-group incoming edges, earliest compile_idx, and entry_pc for deterministic layout.
        members.sort_by(|&a, &b| {
            let orig_a = plan.order[a];
            let orig_b = plan.order[b];
            let pa = &parsed_all[orig_a];
            let pb = &parsed_all[orig_b];
            let a_is_entry = pa.fn_meta.entry_pc == fn_entry_pc && !pa.fn_meta.is_cold_outline();
            let b_is_entry = pb.fn_meta.entry_pc == fn_entry_pc && !pb.fn_meta.is_cold_outline();
            let a_pgo = pgo_profile.map_or(0, |p| {
                p.frag_weight(pa.fn_meta.entry_pc).max(p.module_weight(&pa.sha256))
            });
            let b_pgo = pgo_profile.map_or(0, |p| {
                p.frag_weight(pb.fn_meta.entry_pc).max(p.module_weight(&pb.sha256))
            });
            b_is_entry
                .cmp(&a_is_entry)
                .then_with(|| pa.fn_meta.is_cold_outline().cmp(&pb.fn_meta.is_cold_outline()))
                .then_with(|| b_pgo.cmp(&a_pgo))
                .then_with(|| {
                    intra_in_deg
                        .get(&b)
                        .copied()
                        .unwrap_or(0)
                        .cmp(&intra_in_deg.get(&a).copied().unwrap_or(0))
                })
                .then_with(|| plan.heat[orig_b].total_cmp(&plan.heat[orig_a]))
                .then_with(|| pa.compile_idx.cmp(&pb.compile_idx))
                .then_with(|| pa.fn_meta.entry_pc.cmp(&pb.fn_meta.entry_pc))
        });

        let mut hot_core_all = Vec::new();
        let mut cold_outlined_ord = Vec::new();
        let mut used_bytes = 0usize;
        let mut used_insns = 0u32;

        for ord_j in members {
            let pm = &parsed_all[plan.order[ord_j]];
            let frag_bytes = pm.bodies[pm.entry_func_idx as usize].body_bytes_len.max(1);
            let frag_insns = pm.fn_meta.insn_count;
            let fits_budget = !pm.fn_meta.is_cold_outline()
                && hot_core_all.len() < budget.max_fragments_per_fn
                && used_bytes.saturating_add(frag_bytes) <= budget.max_merged_fn_bytes
                && used_insns.saturating_add(frag_insns) <= budget.max_merged_fn_insns;
            if fits_budget {
                used_bytes = used_bytes.saturating_add(frag_bytes);
                used_insns = used_insns.saturating_add(frag_insns);
                hot_core_all.push(ord_j);
            } else {
                cold_outlined_ord.push(ord_j);
            }
        }

        result.hot_cold_outlined_fns += cold_outlined_ord.len();

        if hot_core_all.len() >= 2 {
            // Keep `RegionV2` 0-local dispatchers as standalone leaf functions so hot region
            // entries never pay a giant stitched-function frame + double `br_table` overhead!
            let mut non_disp_ord = Vec::with_capacity(hot_core_all.len());
            let mut group_v2_disps = Vec::new();
            for &ord_j in &hot_core_all {
                if is_module_v2_dispatcher(&parsed_all[plan.order[ord_j]]) {
                    group_v2_disps.push(ord_j);
                } else {
                    non_disp_ord.push(ord_j);
                }
            }
            if non_disp_ord.is_empty() {
                continue;
            }
            for ord_j in group_v2_disps {
                result.v2_disp_ords.insert(ord_j);
            }
            let group_id = result.groups.len();
            for (frag_k, &ord_j) in non_disp_ord.iter().enumerate() {
                result
                    .ord_to_stitched
                    .insert(ord_j, (group_id, frag_k as u32));
            }
            result.functions_stitched += 1;
            result.fragments_reassembled += hot_core_all.len();
            result.groups.push(StitchedFnGroup {
                group_id,
                fn_entry_pc,
                hot_core_ord: non_disp_ord,
                cold_outlined_ord,
            });
        }
    }

    result
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StackOrigin {
    Other,
    LX,
    LXDerived,
    LCpu,
    LCpuNonNeg,
    LIrq,
    SmallNonNeg,
}

#[derive(Default)]
struct PtrLocalAliases {
    x32: HashSet<u32>,
    cpu32: HashSet<u32>,
    irq32: HashSet<u32>,
    param0_mutated: bool,
    param1_mutated: bool,
    param2_mutated: bool,
}

fn detect_leading_cpu_zero_guard(ops: &[(Operator<'_>, u32)]) -> Option<usize> {
    if ops.len() < 6
        || !matches!(ops[0].0, Operator::LocalGet { local_index: 1 })
        || !matches!(ops[1].0, Operator::I64Eqz)
        || !matches!(
            ops[2].0,
            Operator::If {
                blockty: wasmparser::BlockType::Empty
            }
        )
    {
        return None;
    }
    let mut d = 1i32;
    for (j, (op, _)) in ops.iter().enumerate().skip(3) {
        match op {
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => d += 1,
            Operator::End => {
                d -= 1;
                if d == 0 {
                    return Some(j);
                }
            }
            _ => {}
        }
    }
    None
}

fn is_v2_dispatcher_fragment(ops: &[(Operator<'_>, u32)], total_locals: u32) -> bool {
    total_locals == 0
        && ops.iter().any(|(o, _)| matches!(o, Operator::BrTable { .. }))
        && ops
            .iter()
            .any(|(o, _)| matches!(o, Operator::ReturnCall { .. }))
}

fn find_ptr_aliases(ops: &[(Operator<'_>, u32)]) -> PtrLocalAliases {
    let mut aliases = PtrLocalAliases::default();
    let mut write_counts: HashMap<u32, usize> = HashMap::new();
    for (op, _) in ops {
        match *op {
            Operator::LocalSet { local_index } | Operator::LocalTee { local_index } => {
                *write_counts.entry(local_index).or_insert(0) += 1;
                if local_index == 0 {
                    aliases.param0_mutated = true;
                } else if local_index == 1 {
                    aliases.param1_mutated = true;
                } else if local_index == 2 {
                    aliases.param2_mutated = true;
                }
            }
            _ => {}
        }
    }
    for i in 2..ops.len() {
        let local_idx = match ops[i].0 {
            Operator::LocalSet { local_index } | Operator::LocalTee { local_index } => local_index,
            _ => continue,
        };
        if local_idx < 4 || write_counts.get(&local_idx).copied().unwrap_or(0) != 1 {
            continue;
        }
        if !matches!(ops[i - 1].0, Operator::I32WrapI64) {
            continue;
        }
        match ops[i - 2].0 {
            Operator::LocalGet { local_index: 0 } if !aliases.param0_mutated => {
                aliases.x32.insert(local_idx);
            }
            Operator::LocalGet { local_index: 1 } if !aliases.param1_mutated => {
                aliases.cpu32.insert(local_idx);
            }
            Operator::LocalGet { local_index: 2 } if !aliases.param2_mutated => {
                aliases.irq32.insert(local_idx);
            }
            _ => {}
        }
    }
    aliases
}

fn pop_origin(stack: &mut Vec<StackOrigin>, frames: &[ControlFrame]) -> StackOrigin {
    let base = frames.last().map_or(0, |f| f.base);
    if stack.len() > base {
        stack.pop().unwrap_or(StackOrigin::Other)
    } else {
        StackOrigin::Other
    }
}

fn peek_origin_from_top(
    stack: &[StackOrigin],
    frames: &[ControlFrame],
    depth: usize,
) -> StackOrigin {
    let base = frames.last().map_or(0, |f| f.base);
    if stack.len() > base + depth {
        stack[stack.len() - 1 - depth]
    } else {
        StackOrigin::Other
    }
}

fn step_stack_origin(
    op: &Operator<'_>,
    stack: &mut Vec<StackOrigin>,
    frames: &mut Vec<ControlFrame>,
    types: &[CanonFuncType],
    func_type_indices: &[u32],
    aliases: &PtrLocalAliases,
    x_escaped: &mut bool,
) {
    let is_lx_tainted = |o: StackOrigin| matches!(o, StackOrigin::LX | StackOrigin::LXDerived);
    match *op {
        Operator::Unreachable | Operator::Return => {
            if let Some(top) = frames.last() {
                stack.truncate(top.base);
            }
        }
        Operator::Nop | Operator::AtomicFence { .. } => {}
        Operator::Block { blockty } | Operator::Loop { blockty } | Operator::If { blockty } => {
            if matches!(op, Operator::If { .. }) {
                pop_origin(stack, frames);
            }
            let (np, nr) = match blockty {
                wasmparser::BlockType::Empty => (0, 0),
                wasmparser::BlockType::Type(_) => (0, 1),
                wasmparser::BlockType::FuncType(idx) => types
                    .get(idx as usize)
                    .map_or((0, 0), |t| (t.params.len(), t.results.len())),
            };
            let base = stack.len().saturating_sub(np);
            frames.push(ControlFrame {
                base,
                n_results: nr,
            });
        }
        Operator::Else => {
            if let Some(top) = frames.last() {
                if top.base < stack.len()
                    && stack[top.base..].iter().any(|&o| is_lx_tainted(o))
                {
                    *x_escaped = true;
                }
                stack.truncate(top.base);
            }
        }
        Operator::End => {
            if let Some(fin) = frames.pop() {
                if fin.base < stack.len()
                    && stack[fin.base..].iter().any(|&o| is_lx_tainted(o))
                {
                    *x_escaped = true;
                }
                stack.truncate(fin.base);
                for _ in 0..fin.n_results {
                    stack.push(StackOrigin::Other);
                }
            }
        }
        Operator::Br { .. } | Operator::BrTable { .. } => {
            if let Some(top) = frames.last() {
                if top.base < stack.len()
                    && stack[top.base..].iter().any(|&o| is_lx_tainted(o))
                {
                    *x_escaped = true;
                }
                stack.truncate(top.base);
            }
        }
        Operator::BrIf { relative_depth } => {
            pop_origin(stack, frames);
            let target_idx = frames.len().saturating_sub(1 + relative_depth as usize);
            if let Some(target) = frames.get(target_idx)
                && target.n_results > 0
            {
                let start = stack.len().saturating_sub(target.n_results);
                if stack[start..].iter().any(|&o| is_lx_tainted(o)) {
                    *x_escaped = true;
                }
            }
        }
        Operator::Call { function_index } | Operator::ReturnCall { function_index } => {
            let (np, nr) = func_type_indices
                .get(function_index as usize)
                .and_then(|&ti| types.get(ti as usize))
                .map_or((0, 0), |t| (t.params.len(), t.results.len()));
            for _ in 0..np {
                pop_origin(stack, frames);
            }
            if matches!(op, Operator::ReturnCall { .. }) {
                if let Some(top) = frames.last() {
                    stack.truncate(top.base);
                }
            } else {
                for _ in 0..nr {
                    stack.push(StackOrigin::Other);
                }
            }
        }
        Operator::CallIndirect { type_index, .. }
        | Operator::ReturnCallIndirect { type_index, .. } => {
            let (np, nr) = types
                .get(type_index as usize)
                .map_or((0, 0), |t| (t.params.len(), t.results.len()));
            for _ in 0..(np + 1) {
                pop_origin(stack, frames);
            }
            if matches!(op, Operator::ReturnCallIndirect { .. }) {
                if let Some(top) = frames.last() {
                    stack.truncate(top.base);
                }
            } else {
                for _ in 0..nr {
                    stack.push(StackOrigin::Other);
                }
            }
        }
        Operator::Drop => {
            pop_origin(stack, frames);
        }
        Operator::Select | Operator::TypedSelect { .. } => {
            let _c = pop_origin(stack, frames);
            let b = pop_origin(stack, frames);
            let a = pop_origin(stack, frames);
            if is_lx_tainted(a) || is_lx_tainted(b) {
                stack.push(StackOrigin::LXDerived);
            } else {
                stack.push(StackOrigin::Other);
            }
        }
        Operator::LocalGet { local_index } => {
            let orig = if local_index == 0 && !aliases.param0_mutated {
                StackOrigin::LX
            } else if local_index == 1 && !aliases.param1_mutated {
                StackOrigin::LCpu
            } else if local_index == 2 && !aliases.param2_mutated {
                StackOrigin::LIrq
            } else if aliases.x32.contains(&local_index) {
                StackOrigin::LX
            } else if aliases.cpu32.contains(&local_index) {
                StackOrigin::LCpu
            } else if aliases.irq32.contains(&local_index) {
                StackOrigin::LIrq
            } else {
                StackOrigin::Other
            };
            stack.push(orig);
        }
        Operator::LocalSet { local_index } => {
            let v = pop_origin(stack, frames);
            if is_lx_tainted(v) && !aliases.x32.contains(&local_index) {
                *x_escaped = true;
            }
        }
        Operator::GlobalSet { .. } => {
            let v = pop_origin(stack, frames);
            if is_lx_tainted(v) {
                *x_escaped = true;
            }
        }
        Operator::LocalTee { local_index } => {
            let v = pop_origin(stack, frames);
            if is_lx_tainted(v) && !aliases.x32.contains(&local_index) {
                *x_escaped = true;
            }
            stack.push(v);
        }
        Operator::I32WrapI64 => {
            let v = pop_origin(stack, frames);
            let out = match v {
                StackOrigin::LX
                | StackOrigin::LXDerived
                | StackOrigin::LCpu
                | StackOrigin::LCpuNonNeg
                | StackOrigin::LIrq
                | StackOrigin::SmallNonNeg => v,
                StackOrigin::Other => StackOrigin::Other,
            };
            stack.push(out);
        }
        Operator::I32Const { value } => {
            if (0..0x0100_0000).contains(&value) {
                stack.push(StackOrigin::SmallNonNeg);
            } else {
                stack.push(StackOrigin::Other);
            }
        }
        Operator::I64Const { value } => {
            if (0..0x0100_0000).contains(&value) {
                stack.push(StackOrigin::SmallNonNeg);
            } else {
                stack.push(StackOrigin::Other);
            }
        }
        Operator::I32And | Operator::I64And => {
            let b = pop_origin(stack, frames);
            let a = pop_origin(stack, frames);
            if is_lx_tainted(a) || is_lx_tainted(b) {
                stack.push(StackOrigin::LXDerived);
            } else if a == StackOrigin::SmallNonNeg || b == StackOrigin::SmallNonNeg {
                stack.push(StackOrigin::SmallNonNeg);
            } else {
                stack.push(StackOrigin::Other);
            }
        }
        Operator::I32Add | Operator::I64Add => {
            let b = pop_origin(stack, frames);
            let a = pop_origin(stack, frames);
            let is_cpu = |o| matches!(o, StackOrigin::LCpu | StackOrigin::LCpuNonNeg);
            if is_lx_tainted(a) || is_lx_tainted(b) {
                stack.push(StackOrigin::LXDerived);
            } else if (is_cpu(a) && b == StackOrigin::SmallNonNeg)
                || (is_cpu(b) && a == StackOrigin::SmallNonNeg)
            {
                stack.push(StackOrigin::LCpuNonNeg);
            } else {
                stack.push(StackOrigin::Other);
            }
        }
        Operator::GlobalGet { .. }
        | Operator::F32Const { .. }
        | Operator::F64Const { .. }
        | Operator::V128Const { .. }
        | Operator::MemorySize { .. }
        | Operator::RefNull { .. }
        | Operator::RefFunc { .. } => {
            stack.push(StackOrigin::Other);
        }
        Operator::I32Store { .. }
        | Operator::I64Store { .. }
        | Operator::F32Store { .. }
        | Operator::F64Store { .. }
        | Operator::I32Store8 { .. }
        | Operator::I32Store16 { .. }
        | Operator::I64Store8 { .. }
        | Operator::I64Store16 { .. }
        | Operator::I64Store32 { .. }
        | Operator::I32AtomicStore { .. }
        | Operator::I64AtomicStore { .. }
        | Operator::I32AtomicStore8 { .. }
        | Operator::I32AtomicStore16 { .. }
        | Operator::I64AtomicStore8 { .. }
        | Operator::I64AtomicStore16 { .. }
        | Operator::I64AtomicStore32 { .. }
        | Operator::V128Store { .. }
        | Operator::V128Store8Lane { .. }
        | Operator::V128Store16Lane { .. }
        | Operator::V128Store32Lane { .. }
        | Operator::V128Store64Lane { .. }
        | Operator::TableSet { .. } => {
            pop_origin(stack, frames);
            pop_origin(stack, frames);
        }
        Operator::MemoryCopy { .. }
        | Operator::MemoryFill { .. }
        | Operator::TableCopy { .. }
        | Operator::TableFill { .. } => {
            pop_origin(stack, frames);
            pop_origin(stack, frames);
            pop_origin(stack, frames);
        }
        Operator::I64Add128 | Operator::I64Sub128 => {
            for _ in 0..4 {
                pop_origin(stack, frames);
            }
            stack.push(StackOrigin::Other);
            stack.push(StackOrigin::Other);
        }
        Operator::I64MulWideS | Operator::I64MulWideU => {
            pop_origin(stack, frames);
            pop_origin(stack, frames);
            stack.push(StackOrigin::Other);
            stack.push(StackOrigin::Other);
        }
        Operator::V128Bitselect
        | Operator::F32x4RelaxedMadd
        | Operator::F32x4RelaxedNmadd
        | Operator::F64x2RelaxedMadd
        | Operator::F64x2RelaxedNmadd
        | Operator::I8x16RelaxedLaneselect
        | Operator::I16x8RelaxedLaneselect
        | Operator::I32x4RelaxedLaneselect
        | Operator::I64x2RelaxedLaneselect
        | Operator::I32x4RelaxedDotI8x16I7x16AddS
        | Operator::I32AtomicRmwCmpxchg { .. }
        | Operator::I64AtomicRmwCmpxchg { .. }
        | Operator::I32AtomicRmw8CmpxchgU { .. }
        | Operator::I32AtomicRmw16CmpxchgU { .. }
        | Operator::I64AtomicRmw8CmpxchgU { .. }
        | Operator::I64AtomicRmw16CmpxchgU { .. }
        | Operator::I64AtomicRmw32CmpxchgU { .. } => {
            pop_origin(stack, frames);
            pop_origin(stack, frames);
            pop_origin(stack, frames);
            stack.push(StackOrigin::Other);
        }
        Operator::I32Load { .. }
        | Operator::I64Load { .. }
        | Operator::F32Load { .. }
        | Operator::F64Load { .. }
        | Operator::I32Load8S { .. }
        | Operator::I32Load8U { .. }
        | Operator::I32Load16S { .. }
        | Operator::I32Load16U { .. }
        | Operator::I64Load8S { .. }
        | Operator::I64Load8U { .. }
        | Operator::I64Load16S { .. }
        | Operator::I64Load16U { .. }
        | Operator::I64Load32S { .. }
        | Operator::I64Load32U { .. }
        | Operator::I32AtomicLoad { .. }
        | Operator::I64AtomicLoad { .. }
        | Operator::I32AtomicLoad8U { .. }
        | Operator::I32AtomicLoad16U { .. }
        | Operator::I64AtomicLoad8U { .. }
        | Operator::I64AtomicLoad16U { .. }
        | Operator::I64AtomicLoad32U { .. }
        | Operator::V128Load { .. }
        | Operator::V128Load8x8S { .. }
        | Operator::V128Load8x8U { .. }
        | Operator::V128Load16x4S { .. }
        | Operator::V128Load16x4U { .. }
        | Operator::V128Load32x2S { .. }
        | Operator::V128Load32x2U { .. }
        | Operator::V128Load8Splat { .. }
        | Operator::V128Load16Splat { .. }
        | Operator::V128Load32Splat { .. }
        | Operator::V128Load64Splat { .. }
        | Operator::V128Load32Zero { .. }
        | Operator::V128Load64Zero { .. }
        | Operator::I32Eqz
        | Operator::I64Eqz
        | Operator::I32Clz
        | Operator::I32Ctz
        | Operator::I32Popcnt
        | Operator::I64Clz
        | Operator::I64Ctz
        | Operator::I64Popcnt
        | Operator::I64ExtendI32S
        | Operator::I64ExtendI32U
        | Operator::I32Extend8S
        | Operator::I32Extend16S
        | Operator::I64Extend8S
        | Operator::I64Extend16S
        | Operator::I64Extend32S
        | Operator::F32Abs
        | Operator::F32Neg
        | Operator::F32Ceil
        | Operator::F32Floor
        | Operator::F32Trunc
        | Operator::F32Nearest
        | Operator::F32Sqrt
        | Operator::F64Abs
        | Operator::F64Neg
        | Operator::F64Ceil
        | Operator::F64Floor
        | Operator::F64Trunc
        | Operator::F64Nearest
        | Operator::F64Sqrt
        | Operator::I32TruncF32S
        | Operator::I32TruncF32U
        | Operator::I32TruncF64S
        | Operator::I32TruncF64U
        | Operator::I64TruncF32S
        | Operator::I64TruncF32U
        | Operator::I64TruncF64S
        | Operator::I64TruncF64U
        | Operator::I32TruncSatF32S
        | Operator::I32TruncSatF32U
        | Operator::I32TruncSatF64S
        | Operator::I32TruncSatF64U
        | Operator::I64TruncSatF32S
        | Operator::I64TruncSatF32U
        | Operator::I64TruncSatF64S
        | Operator::I64TruncSatF64U
        | Operator::F32ConvertI32S
        | Operator::F32ConvertI32U
        | Operator::F32ConvertI64S
        | Operator::F32ConvertI64U
        | Operator::F32DemoteF64
        | Operator::F64ConvertI32S
        | Operator::F64ConvertI32U
        | Operator::F64ConvertI64S
        | Operator::F64ConvertI64U
        | Operator::F64PromoteF32
        | Operator::I32ReinterpretF32
        | Operator::I64ReinterpretF64
        | Operator::F32ReinterpretI32
        | Operator::F64ReinterpretI64
        | Operator::RefIsNull
        | Operator::TableGet { .. }
        | Operator::MemoryGrow { .. } => {
            let a = pop_origin(stack, frames);
            let is_mem_load = matches!(
                op,
                Operator::I32Load { .. }
                    | Operator::I64Load { .. }
                    | Operator::F32Load { .. }
                    | Operator::F64Load { .. }
                    | Operator::I32Load8S { .. }
                    | Operator::I32Load8U { .. }
                    | Operator::I32Load16S { .. }
                    | Operator::I32Load16U { .. }
                    | Operator::I64Load8S { .. }
                    | Operator::I64Load8U { .. }
                    | Operator::I64Load16S { .. }
                    | Operator::I64Load16U { .. }
                    | Operator::I64Load32S { .. }
                    | Operator::I64Load32U { .. }
                    | Operator::I32AtomicLoad { .. }
                    | Operator::I64AtomicLoad { .. }
                    | Operator::I32AtomicLoad8U { .. }
                    | Operator::I32AtomicLoad16U { .. }
                    | Operator::I64AtomicLoad8U { .. }
                    | Operator::I64AtomicLoad16U { .. }
                    | Operator::I64AtomicLoad32U { .. }
                    | Operator::V128Load { .. }
                    | Operator::V128Load8x8S { .. }
                    | Operator::V128Load8x8U { .. }
                    | Operator::V128Load16x4S { .. }
                    | Operator::V128Load16x4U { .. }
                    | Operator::V128Load32x2S { .. }
                    | Operator::V128Load32x2U { .. }
                    | Operator::V128Load8Splat { .. }
                    | Operator::V128Load16Splat { .. }
                    | Operator::V128Load32Splat { .. }
                    | Operator::V128Load64Splat { .. }
                    | Operator::V128Load32Zero { .. }
                    | Operator::V128Load64Zero { .. }
            );
            if !is_mem_load && is_lx_tainted(a) {
                stack.push(StackOrigin::LXDerived);
            } else {
                stack.push(StackOrigin::Other);
            }
        }
        _ => {
            let b = pop_origin(stack, frames);
            let a = pop_origin(stack, frames);
            if is_lx_tainted(a) || is_lx_tainted(b) {
                stack.push(StackOrigin::LXDerived);
            } else {
                stack.push(StackOrigin::Other);
            }
        }
    }
}

fn memarg_of_mem_op(op: &Operator<'_>) -> Option<(wasmparser::MemArg, bool, bool)> {
    match *op {
        Operator::I64Load { memarg }
        | Operator::I32Load { memarg }
        | Operator::F32Load { memarg }
        | Operator::F64Load { memarg }
        | Operator::I32Load8S { memarg }
        | Operator::I32Load8U { memarg }
        | Operator::I32Load16S { memarg }
        | Operator::I32Load16U { memarg }
        | Operator::I64Load8S { memarg }
        | Operator::I64Load8U { memarg }
        | Operator::I64Load16S { memarg }
        | Operator::I64Load16U { memarg }
        | Operator::I64Load32S { memarg }
        | Operator::I64Load32U { memarg }
        | Operator::V128Load { memarg }
        | Operator::V128Load8x8S { memarg }
        | Operator::V128Load8x8U { memarg }
        | Operator::V128Load16x4S { memarg }
        | Operator::V128Load16x4U { memarg }
        | Operator::V128Load32x2S { memarg }
        | Operator::V128Load32x2U { memarg }
        | Operator::V128Load8Splat { memarg }
        | Operator::V128Load16Splat { memarg }
        | Operator::V128Load32Splat { memarg }
        | Operator::V128Load64Splat { memarg }
        | Operator::V128Load32Zero { memarg }
        | Operator::V128Load64Zero { memarg } => Some((memarg, false, false)),
        Operator::I64Store { memarg }
        | Operator::I32Store { memarg }
        | Operator::F32Store { memarg }
        | Operator::F64Store { memarg }
        | Operator::I32Store8 { memarg }
        | Operator::I32Store16 { memarg }
        | Operator::I64Store8 { memarg }
        | Operator::I64Store16 { memarg }
        | Operator::I64Store32 { memarg }
        | Operator::V128Store { memarg }
        | Operator::V128Store8Lane { memarg, .. }
        | Operator::V128Store16Lane { memarg, .. }
        | Operator::V128Store32Lane { memarg, .. }
        | Operator::V128Store64Lane { memarg, .. } => Some((memarg, true, false)),
        Operator::I32AtomicLoad { memarg }
        | Operator::I64AtomicLoad { memarg }
        | Operator::I32AtomicLoad8U { memarg }
        | Operator::I32AtomicLoad16U { memarg }
        | Operator::I64AtomicLoad8U { memarg }
        | Operator::I64AtomicLoad16U { memarg }
        | Operator::I64AtomicLoad32U { memarg } => Some((memarg, false, true)),
        Operator::I32AtomicStore { memarg }
        | Operator::I64AtomicStore { memarg }
        | Operator::I32AtomicStore8 { memarg }
        | Operator::I32AtomicStore16 { memarg }
        | Operator::I64AtomicStore8 { memarg }
        | Operator::I64AtomicStore16 { memarg }
        | Operator::I64AtomicStore32 { memarg }
        | Operator::I32AtomicRmwAdd { memarg }
        | Operator::I64AtomicRmwAdd { memarg }
        | Operator::I32AtomicRmw8AddU { memarg }
        | Operator::I32AtomicRmw16AddU { memarg }
        | Operator::I64AtomicRmw8AddU { memarg }
        | Operator::I64AtomicRmw16AddU { memarg }
        | Operator::I64AtomicRmw32AddU { memarg }
        | Operator::I32AtomicRmwSub { memarg }
        | Operator::I64AtomicRmwSub { memarg }
        | Operator::I32AtomicRmw8SubU { memarg }
        | Operator::I32AtomicRmw16SubU { memarg }
        | Operator::I64AtomicRmw8SubU { memarg }
        | Operator::I64AtomicRmw16SubU { memarg }
        | Operator::I64AtomicRmw32SubU { memarg }
        | Operator::I32AtomicRmwAnd { memarg }
        | Operator::I64AtomicRmwAnd { memarg }
        | Operator::I32AtomicRmw8AndU { memarg }
        | Operator::I32AtomicRmw16AndU { memarg }
        | Operator::I64AtomicRmw8AndU { memarg }
        | Operator::I64AtomicRmw16AndU { memarg }
        | Operator::I64AtomicRmw32AndU { memarg }
        | Operator::I32AtomicRmwOr { memarg }
        | Operator::I64AtomicRmwOr { memarg }
        | Operator::I32AtomicRmw8OrU { memarg }
        | Operator::I32AtomicRmw16OrU { memarg }
        | Operator::I64AtomicRmw8OrU { memarg }
        | Operator::I64AtomicRmw16OrU { memarg }
        | Operator::I64AtomicRmw32OrU { memarg }
        | Operator::I32AtomicRmwXor { memarg }
        | Operator::I64AtomicRmwXor { memarg }
        | Operator::I32AtomicRmw8XorU { memarg }
        | Operator::I32AtomicRmw16XorU { memarg }
        | Operator::I64AtomicRmw8XorU { memarg }
        | Operator::I64AtomicRmw16XorU { memarg }
        | Operator::I64AtomicRmw32XorU { memarg }
        | Operator::I32AtomicRmwXchg { memarg }
        | Operator::I64AtomicRmwXchg { memarg }
        | Operator::I32AtomicRmw8XchgU { memarg }
        | Operator::I32AtomicRmw16XchgU { memarg }
        | Operator::I64AtomicRmw8XchgU { memarg }
        | Operator::I64AtomicRmw16XchgU { memarg }
        | Operator::I64AtomicRmw32XchgU { memarg }
        | Operator::I32AtomicRmwCmpxchg { memarg }
        | Operator::I64AtomicRmwCmpxchg { memarg }
        | Operator::I32AtomicRmw8CmpxchgU { memarg }
        | Operator::I32AtomicRmw16CmpxchgU { memarg }
        | Operator::I64AtomicRmw8CmpxchgU { memarg }
        | Operator::I64AtomicRmw16CmpxchgU { memarg }
        | Operator::I64AtomicRmw32CmpxchgU { memarg } => Some((memarg, true, true)),
        _ => None,
    }
}

fn is_disjoint_from_cpu_x(origin: StackOrigin, memarg: wasmparser::MemArg) -> bool {
    if memarg.target != ParseMemArgTarget::Memory(0) {
        return true;
    }
    match origin {
        StackOrigin::LX | StackOrigin::LCpu | StackOrigin::LCpuNonNeg => memarg.offset >= 256,
        StackOrigin::LXDerived => false,
        StackOrigin::LIrq | StackOrigin::SmallNonNeg | StackOrigin::Other => true,
    }
}

fn cpu_x_reg_slot(origin: StackOrigin, memarg: wasmparser::MemArg) -> Option<u32> {
    if memarg.target == ParseMemArgTarget::Memory(0)
        && origin == StackOrigin::LX
        && memarg.offset < 256
        && memarg.offset.is_multiple_of(8)
    {
        Some((memarg.offset / 8) as u32)
    } else {
        None
    }
}

struct FnGroupRegCacheAnalysis {
    r_shared: Vec<u32>,
    read_mask: u32,
    write_mask: u32,
    unsafe_mask: u32,
    reg_abi_disqualified_mask: u32,
}

fn analyze_fn_group_reg_cache(
    parsed_all: &[ParsedModule],
    plan: &PgoPlan,
    hot_core_ord: &[usize],
    has_memory: bool,
) -> Result<FnGroupRegCacheAnalysis> {
    if !has_memory {
        return Ok(FnGroupRegCacheAnalysis {
            r_shared: Vec::new(),
            read_mask: 0,
            write_mask: 0,
            unsafe_mask: 0,
            reg_abi_disqualified_mask: u32::MAX,
        });
    }
    let mut read_mask = 0u32;
    let mut write_mask = 0u32;
    let mut unsafe_mask = 0u32;
    let mut reg_abi_disqualified_mask = 0u32;
    let mut frag_touch_count = [0usize; 32];
    let mut total_access_count = [0usize; 32];

    for &ord_j in hot_core_ord {
        let pm = &parsed_all[plan.order[ord_j]];
        let fi = pm.entry_func_idx as usize;
        let fb = &pm.bodies[fi];
        let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(
            &pm.wasm_bytes[fb.body_range.clone()],
            fb.body_start,
        ));
        let mut ops: Vec<(Operator<'_>, u32)> = Vec::with_capacity(fb.body_bytes_len / 2);
        for item in body.get_operators_reader()?.into_iter_with_offsets() {
            let (op, abs_off) = item?;
            ops.push((op, (abs_off - fb.body_start) as u32));
        }
        let aliases = find_ptr_aliases(&ops);
        if aliases.param0_mutated {
            return Ok(FnGroupRegCacheAnalysis {
                r_shared: Vec::new(),
                read_mask: 0,
                write_mask: 0,
                unsafe_mask: u32::MAX,
                reg_abi_disqualified_mask: u32::MAX,
            });
        }

        let guard_end = detect_leading_cpu_zero_guard(&ops);
        let mut stack: Vec<StackOrigin> = Vec::with_capacity(32);
        let mut frames: Vec<ControlFrame> = vec![ControlFrame {
            base: 0,
            n_results: 1,
        }];
        let mut x_escaped = false;
        let mut frag_seen = 0u32;

        for (op_idx, (op, _)) in ops.iter().enumerate() {
            let in_guard = guard_end.is_some_and(|ge| op_idx <= ge);
            if !in_guard {
                match *op {
                    Operator::I64Load { memarg } => {
                        let addr = peek_origin_from_top(&stack, &frames, 0);
                        if let Some(r) = cpu_x_reg_slot(addr, memarg) {
                            let bit = 1u32 << r;
                            read_mask |= bit;
                            frag_seen |= bit;
                            total_access_count[r as usize] += 1;
                        } else if !is_disjoint_from_cpu_x(addr, memarg) {
                            if addr == StackOrigin::LXDerived {
                                reg_abi_disqualified_mask = u32::MAX;
                            } else {
                                unsafe_mask |= overlapping_gpr_mask(memarg.offset, 8);
                            }
                        }
                    }
                    Operator::I64Store { memarg } => {
                        let addr = peek_origin_from_top(&stack, &frames, 1);
                        if let Some(r) = cpu_x_reg_slot(addr, memarg) {
                            let bit = 1u32 << r;
                            write_mask |= bit;
                            frag_seen |= bit;
                            total_access_count[r as usize] += 1;
                        } else if !is_disjoint_from_cpu_x(addr, memarg) {
                            if addr == StackOrigin::LXDerived {
                                reg_abi_disqualified_mask = u32::MAX;
                            } else {
                                unsafe_mask |= overlapping_gpr_mask(memarg.offset, 8);
                            }
                        }
                    }
                    Operator::MemoryCopy { dst_mem, src_mem } => {
                        if dst_mem == 0 || src_mem == 0 {
                            reg_abi_disqualified_mask = u32::MAX;
                        }
                    }
                    Operator::MemoryFill { mem } => {
                        if mem == 0 {
                            reg_abi_disqualified_mask = u32::MAX;
                        }
                    }
                    _ => {
                        if let Some((memarg, is_store, _is_atomic)) = memarg_of_mem_op(op)
                            && memarg.target == ParseMemArgTarget::Memory(0)
                        {
                            let addr =
                                peek_origin_from_top(&stack, &frames, usize::from(is_store));
                            if !is_disjoint_from_cpu_x(addr, memarg) {
                                if addr == StackOrigin::LXDerived {
                                    reg_abi_disqualified_mask = u32::MAX;
                                } else {
                                    let width = classify_mem_op(op).map_or(16, |(_, _, _, _, w)| w);
                                    unsafe_mask |= overlapping_gpr_mask(memarg.offset, width);
                                }
                            }
                        }
                    }
                }
            }
            step_stack_origin(
                op,
                &mut stack,
                &mut frames,
                &pm.types,
                &pm.func_type_indices,
                &aliases,
                &mut x_escaped,
            );
        }
        if x_escaped {
            return Ok(FnGroupRegCacheAnalysis {
                r_shared: Vec::new(),
                read_mask: 0,
                write_mask: 0,
                unsafe_mask: u32::MAX,
                reg_abi_disqualified_mask: u32::MAX,
            });
        }
        for r in 0..32usize {
            if (frag_seen & (1u32 << r)) != 0 {
                frag_touch_count[r] += 1;
            }
        }
    }

    reg_abi_disqualified_mask |= unsafe_mask;

    // Only enable the `$rvalid`/`$rdirty` shadow cache if there are >= 2 fragments AND
    // at least 1 intra-group edge between them; otherwise `$rvalid` is always 0 at entry
    // and `$rdirty` is always flushed on exit (zero hits, pure branch bloat).
    let group_set: HashSet<usize> = hot_core_ord.iter().copied().collect();
    let has_intra_edge = hot_core_ord.len() >= 2
        && hot_core_ord.iter().any(|&src_ord| {
            let src_orig = plan.order[src_ord];
            parsed_all[src_orig].raw_edges.iter().any(|e| {
                plan.latest_pc_owner
                    .get(&e.target_pc)
                    .is_some_and(|&dst_orig| {
                        dst_orig != src_orig
                            && plan
                                .order
                                .iter()
                                .position(|&o| o == dst_orig)
                                .is_some_and(|dst_ord| group_set.contains(&dst_ord))
                    })
            })
        });

    // Cache only clean registers accessed across >= 2 distinct fragments (and capped to
    // MAX_STITCHED_SHADOW_REGS) so Cranelift register pressure stays tight and flush code
    // stays minimal. (Promoted K=1..8 Reg-ABI registers are fused directly in promote_super_module_reg_abi
    // regardless of whether they were in r_shared!)
    let mut r_shared: Vec<u32> = Vec::new();
    if has_intra_edge {
        let mut cands: Vec<(u32, bool, usize, usize)> = Vec::new();
        for r in 0..32u32 {
            let bit = 1u32 << r;
            if (unsafe_mask & bit) != 0 {
                continue;
            }
            if frag_touch_count[r as usize] >= 2 {
                let rw = (read_mask & bit) != 0 && (write_mask & bit) != 0;
                cands.push((
                    r,
                    rw,
                    frag_touch_count[r as usize],
                    total_access_count[r as usize],
                ));
            }
        }
        cands.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });
        cands.truncate(MAX_STITCHED_SHADOW_REGS);
        r_shared = cands.into_iter().map(|(r, _, _, _)| r).collect();
        r_shared.sort_unstable();
    }

    Ok(FnGroupRegCacheAnalysis {
        r_shared,
        read_mask,
        write_mask,
        unsafe_mask,
        reg_abi_disqualified_mask,
    })
}

fn find_live_in_declared_locals(ops: &[(Operator<'_>, u32)], param_count: u32) -> Vec<u32> {
    let mut definitely_written: HashSet<u32> = HashSet::new();
    let mut live_in: HashSet<u32> = HashSet::new();
    let mut in_straight_line = true;

    // Skip past any leading `if (cpu == 0) { ... return 0; }` warmup guard: its taken arm
    // returns immediately and never mutates fragment locals on the fallthrough path.
    let start_idx = if let Some(guard_end) = detect_leading_cpu_zero_guard(ops) {
        for (op, _) in &ops[..=guard_end] {
            if let Operator::LocalGet { local_index } = *op
                && local_index >= param_count
            {
                live_in.insert(local_index);
            }
        }
        guard_end + 1
    } else {
        0
    };

    for (op, _) in &ops[start_idx..] {
        match *op {
            Operator::LocalGet { local_index } => {
                if local_index >= param_count && !definitely_written.contains(&local_index) {
                    live_in.insert(local_index);
                }
            }
            Operator::LocalSet { local_index } | Operator::LocalTee { local_index } => {
                if in_straight_line && local_index >= param_count {
                    definitely_written.insert(local_index);
                }
            }
            Operator::Block { .. }
            | Operator::Loop { .. }
            | Operator::If { .. }
            | Operator::Else
            | Operator::Br { .. }
            | Operator::BrIf { .. }
            | Operator::BrTable { .. }
            | Operator::Return
            | Operator::ReturnCall { .. }
            | Operator::ReturnCallIndirect { .. }
            | Operator::Unreachable => {
                in_straight_line = false;
            }
            _ => {}
        }
    }
    let mut out: Vec<u32> = live_in.into_iter().collect();
    out.sort_unstable();
    out
}

struct CountingFunc {
    func: Function,
    op_count: usize,
}

impl CountingFunc {
    fn new<I>(locals: I) -> Self
    where
        I: IntoIterator<Item = (u32, ValType)>,
        I::IntoIter: ExactSizeIterator,
    {
        Self {
            func: Function::new(locals),
            op_count: 0,
        }
    }

    #[inline]
    fn push(&mut self, inst: &Instruction<'_>) -> usize {
        let idx = self.op_count;
        self.func.instruction(inst);
        self.op_count += 1;
        idx
    }

    #[inline]
    fn byte_len(&self) -> usize {
        self.func.byte_len()
    }

    fn into_inner(self) -> Function {
        self.func
    }
}

fn emit_zero_local(func: &mut CountingFunc, local_idx: u32, vt: ValType) {
    match vt {
        ValType::I32 => {
            func.push(&Instruction::I32Const(0));
        }
        ValType::I64 => {
            func.push(&Instruction::I64Const(0));
        }
        ValType::F32 => {
            func.push(&Instruction::F32Const(0.0f32.into()));
        }
        ValType::F64 => {
            func.push(&Instruction::F64Const(0.0f64.into()));
        }
        ValType::V128 => {
            func.push(&Instruction::V128Const(0));
        }
        ValType::Ref(rt) => {
            func.push(&Instruction::RefNull(rt.heap_type));
        }
    }
    func.push(&Instruction::LocalSet(local_idx));
}

fn remap_local_inst<'a>(inst: Instruction<'a>, local_map: &[u32]) -> Result<Instruction<'a>> {
    let map = |l: u32| -> Result<u32> {
        local_map
            .get(l as usize)
            .copied()
            .ok_or_else(|| wasmtime::format_err!("stitched local index {l} out of range {}", local_map.len()))
    };
    Ok(match inst {
        Instruction::LocalGet(l) => Instruction::LocalGet(map(l)?),
        Instruction::LocalSet(l) => Instruction::LocalSet(map(l)?),
        Instruction::LocalTee(l) => Instruction::LocalTee(map(l)?),
        other => other,
    })
}

fn emit_flush_dirty_regs(
    func: &mut CountingFunc,
    is_mem32: bool,
    rdirty_local: u32,
    r_shared_writable: &[(u32, u32)],
    cached_flush_arms: &mut Vec<(u8, usize, usize)>,
    flush_blocks: &mut Vec<(usize, usize)>,
    hints: Option<&mut Vec<EncBranchHint>>,
    synthesized_count: &mut usize,
    unlikely_outer: bool,
) {
    if r_shared_writable.is_empty() {
        return;
    }
    let blk_start = func.push(&Instruction::LocalGet(rdirty_local));
    if unlikely_outer && let Some(h) = hints {
        h.push(EncBranchHint {
            branch_func_offset: func.byte_len() as u32,
            branch_hint_value: 0,
        });
        *synthesized_count += 1;
    }
    func.push(&Instruction::If(BlockType::Empty));
    for &(reg, rx_local) in r_shared_writable {
        let mask = (1u32 << reg) as i32;
        let arm_start = func.push(&Instruction::LocalGet(rdirty_local));
        func.push(&Instruction::I32Const(mask));
        func.push(&Instruction::I32And);
        func.push(&Instruction::If(BlockType::Empty));
        func.push(&Instruction::LocalGet(0));
        if is_mem32 {
            func.push(&Instruction::I32WrapI64);
        }
        func.push(&Instruction::LocalGet(rx_local));
        func.push(&Instruction::I64Store(MemArg {
            offset: u64::from(reg) * 8,
            align: 3,
            target: EncMemArgTarget::Memory(0),
            ordering: None,
        }));
        let arm_end = func.push(&Instruction::End);
        cached_flush_arms.push((reg as u8, arm_start, arm_end));
    }
    func.push(&Instruction::I32Const(0));
    func.push(&Instruction::LocalSet(rdirty_local));
    let blk_end = func.push(&Instruction::End);
    flush_blocks.push((blk_start, blk_end));
}

struct StitchedEmitContext<'a> {
    parsed_all: &'a [ParsedModule],
    plan: &'a PgoPlan,
    orig_to_ordered: &'a [usize],
    per_ord_type_map: &'a [Vec<u32>],
    dedup_types: &'a [CanonFuncType],
    func_base: &'a [u32],
    global_base: &'a [u32],
    table_base: &'a [u32],
    entry_func_global: &'a [u32],
    ord_to_stitched: &'a HashMap<usize, (usize, u32)>,
    opts: &'a SuperLinkOptions,
    has_memory: bool,
    is_mem32: bool,
    has_table: bool,
    any_input_branch_hints: bool,
}

struct StitchedEmitResult {
    func: Function,
    hints: Vec<EncBranchHint>,
    branch_hints_synthesized: usize,
    rewritten_chain_sites: usize,
    direct_call_guards: usize,
    intra_fn_hops_eliminated: usize,
    meta: StitchedFuncMeta,
}

/// Emit ONE unified Wasm function `$fn_merged_{group_id}` stitching all fragments in
/// `group.hot_core_ord` via a flat `loop + br_table` dispatcher, shared typed local pool,
/// zero-spill `cpu.x[]` register shadow cache, SMC-safe `$g_tidx` intra-function `br $dispatch`
/// rewrites, and guarded direct `return_call` to cold-outlined / external targets.
fn emit_stitched_fn_group(
    group: &StitchedFnGroup,
    ctx: &StitchedEmitContext<'_>,
) -> Result<StitchedEmitResult> {
    let m_count = group.hot_core_ord.len();
    let reg_analysis = analyze_fn_group_reg_cache(
        ctx.parsed_all,
        ctx.plan,
        &group.hot_core_ord,
        ctx.has_memory,
    )?;
    let r_shared = &reg_analysis.r_shared;

    // Build shared typed local pool across all M fragments
    // (params 0..3 = kwemu i64x4, param 4 = $frag_idx: i32).
    let mut max_by_type: Vec<(ValType, u32)> = Vec::new();
    let mut frag_local_types: Vec<Vec<ValType>> = Vec::with_capacity(m_count);

    for &ord_j in &group.hot_core_ord {
        let pm = &ctx.parsed_all[ctx.plan.order[ord_j]];
        let fb = &pm.bodies[pm.entry_func_idx as usize];
        let mut expanded = Vec::with_capacity(fb.total_locals as usize);
        let mut counts: HashMap<ValType, u32> = HashMap::new();
        for &(cnt, vt) in &fb.locals {
            for _ in 0..cnt {
                expanded.push(vt);
            }
            *counts.entry(vt).or_insert(0) += cnt;
        }
        for (vt, cnt) in counts {
            if let Some(slot) = max_by_type.iter_mut().find(|(t, _)| *t == vt) {
                slot.1 = slot.1.max(cnt);
            } else {
                max_by_type.push((vt, cnt));
            }
        }
        frag_local_types.push(expanded);
    }

    // Assign contiguous local indices starting at index 5.
    let mut next_local = 5u32;
    let mut type_pool_base: HashMap<ValType, u32> = HashMap::new();
    let mut declared_locals: Vec<(u32, ValType)> = Vec::new();
    for &(vt, cnt) in &max_by_type {
        if cnt > 0 {
            type_pool_base.insert(vt, next_local);
            declared_locals.push((cnt, vt));
            next_local += cnt;
        }
    }

    let mut local_maps: Vec<Vec<u32>> = Vec::with_capacity(m_count);
    for expanded in &frag_local_types {
        let mut map = Vec::with_capacity(4 + expanded.len());
        map.extend_from_slice(&[0, 1, 2, 3]);
        let mut used: HashMap<ValType, u32> = HashMap::new();
        for &vt in expanded {
            let offset = used.entry(vt).or_insert(0);
            let idx = type_pool_base[&vt] + *offset;
            *offset += 1;
            map.push(idx);
        }
        local_maps.push(map);
    }

    // Scratch local for `tailCallSlot` table-slot index extraction.
    let tidx_local = next_local;
    declared_locals.push((1, ValType::I32));
    next_local += 1;

    // Optional zero-spill `cpu.x[]` register shadow cache locals.
    let mut rvalid_local = 0u32;
    let mut rdirty_local = 0u32;
    let mut tmp_addr_local = 0u32;
    let mut r_shared_locals: Vec<(u32, u32)> = Vec::with_capacity(r_shared.len());
    let mut r_shared_writable: Vec<(u32, u32)> = Vec::with_capacity(r_shared.len());
    let mut reg_to_local: HashMap<u32, u32> = HashMap::with_capacity(r_shared.len());
    if !r_shared.is_empty() {
        rvalid_local = next_local;
        rdirty_local = next_local + 1;
        declared_locals.push((2, ValType::I32));
        next_local += 2;

        tmp_addr_local = next_local;
        declared_locals.push((1, if ctx.is_mem32 { ValType::I32 } else { ValType::I64 }));
        next_local += 1;

        declared_locals.push((r_shared.len() as u32, ValType::I64));
        for &r in r_shared {
            r_shared_locals.push((r, next_local));
            if (reg_analysis.write_mask & (1u32 << r)) != 0 {
                r_shared_writable.push((r, next_local));
            }
            reg_to_local.insert(r, next_local);
            next_local += 1;
        }
    }

    let mut func = CountingFunc::new(declared_locals);
    let mut new_hints: Vec<EncBranchHint> = Vec::new();
    let mut branch_hints_synthesized = 0usize;
    let mut rewritten_chain_sites = 0usize;
    let mut direct_call_guards = 0usize;
    let mut intra_fn_hops_eliminated = 0usize;
    let mut cached_load_sites: Vec<(u8, usize, usize)> = Vec::new();
    let mut cached_store_tail_sites: Vec<(u8, usize, usize)> = Vec::new();
    let mut cached_flush_arms: Vec<(u8, usize, usize)> = Vec::new();
    let mut flush_blocks: Vec<(usize, usize)> = Vec::new();
    let mut direct_load_sites: Vec<(u8, usize)> = Vec::new();
    let mut direct_store_sites: Vec<(u8, usize)> = Vec::new();
    let mut cpu_zero_guard_ranges: Vec<(usize, usize)> = Vec::new();
    let use_dispatch_loop = m_count >= 2;
    let synth_hints = ctx.opts.synthesize_branch_hints
        && (ctx.any_input_branch_hints || ctx.opts.pgo_profile.is_some());

    // Emit outer `loop $dispatch` + nested `block $case_{M-1} .. block $case_0` + `br_table`
    // only when >= 2 non-dispatcher fragments are stitched into this function.
    if use_dispatch_loop {
        func.push(&Instruction::Loop(BlockType::Empty));
        for _ in 0..m_count {
            func.push(&Instruction::Block(BlockType::Empty));
        }
        func.push(&Instruction::LocalGet(4)); // $frag_idx
        let br_targets: Vec<u32> = (0..m_count as u32).collect();
        func.push(&Instruction::BrTable(br_targets.into(), 0));
    }

    for (frag_k, &ord_j) in group.hot_core_ord.iter().enumerate() {
        let orig_idx = ctx.plan.order[ord_j];
        let pm = &ctx.parsed_all[orig_idx];
        let fi = pm.entry_func_idx as usize;
        let fb = &pm.bodies[fi];
        let tmap = &ctx.per_ord_type_map[ord_j];
        let lmap = &local_maps[frag_k];
        let old_fn_hints = pm.branch_hints.get(&(fi as u32));

        let mut reencoder = SuperReencoder {
            func_base: ctx.func_base[ord_j],
            global_base: ctx.global_base[ord_j],
            table_base: ctx.table_base[ord_j],
            has_imported_table: pm.table_ty.is_some(),
            type_map: tmap,
        };

        // Close `$case_{frag_k}` so execution lands at Fragment `frag_k`.
        if use_dispatch_loop {
            func.push(&Instruction::End);
        }

        // Parse fragment operators with relative offsets.
        let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(
            &pm.wasm_bytes[fb.body_range.clone()],
            fb.body_start,
        ));
        let mut ops: Vec<(Operator<'_>, u32)> = Vec::with_capacity(fb.body_bytes_len / 2);
        for item in body.get_operators_reader()?.into_iter_with_offsets() {
            let (op, abs_off) = item?;
            ops.push((op, (abs_off - fb.body_start) as u32));
        }

        let guard_end = detect_leading_cpu_zero_guard(&ops);
        let frag_is_v2_disp = is_v2_dispatcher_fragment(&ops, fb.total_locals);

        // Zero-initialize any declared locals that may be read before written across the
        // intra-function dispatch loop (unnecessary when `use_dispatch_loop == false` since
        // Wasm already zero-initializes all locals on function entry!).
        if use_dispatch_loop {
            for live_l in find_live_in_declared_locals(&ops, 4) {
                let decl_idx = (live_l - 4) as usize;
                if let Some(&vt) = frag_local_types[frag_k].get(decl_idx) {
                    emit_zero_local(&mut func, lmap[live_l as usize], vt);
                }
            }
        }

        // Rank target modules for this fragment using PGO edge weights, prioritizing same-group
        // intra-function targets first so intra-function hops are never truncated out.
        let src_pc = pm.fn_meta.entry_pc;
        let mut target_map: BTreeMap<usize, (bool, usize, f64)> = BTreeMap::new();
        if ctx.opts.direct_calls && ctx.has_table && ctx.opts.max_direct_targets > 0 {
            for edge in &pm.raw_edges {
                if edge.fn_idx == fi
                    && let Some(&target_orig) = ctx.plan.latest_pc_owner.get(&edge.target_pc)
                    && target_orig != orig_idx
                {
                    let target_ord = ctx.orig_to_ordered[target_orig];
                    let same_group = use_dispatch_loop
                        && ctx
                            .ord_to_stitched
                            .get(&target_ord)
                            .is_some_and(|&(gid, _)| gid == group.group_id);
                    let ent = target_map.entry(target_ord).or_insert((same_group, 0, 0.0));
                    ent.1 += 1;
                    let mut ew = edge.kind.weight() * ctx.plan.heat[target_orig].sqrt().max(1.0);
                    if let Some(ref prof) = ctx.opts.pgo_profile {
                        let obs = prof.edge_count(src_pc, edge.target_pc);
                        if obs > 0 {
                            ew *= 1.0 + (1.0 + obs as f64).log2() * if prof.exact_counters { 4.0 } else { 1.5 };
                        }
                    }
                    ent.2 += ew;
                }
            }
        }
        let mut ranked_targets: Vec<(usize, bool, usize, f64)> = target_map
            .into_iter()
            .map(|(tm, (same_g, cnt, w))| (tm, same_g, cnt, w))
            .collect();
        ranked_targets.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| b.3.total_cmp(&a.3))
                .then_with(|| b.2.cmp(&a.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        let max_intra = ctx.opts.max_direct_targets.max(m_count);
        let mut intra_targets: Vec<(usize, u32, f64)> = Vec::new();
        let mut ext_targets: Vec<(usize, f64)> = Vec::new();
        for (tm, same_g, _, w) in ranked_targets {
            if same_g {
                if intra_targets.len() < max_intra
                    && let Some(&(_, dst_frag_idx)) = ctx.ord_to_stitched.get(&tm)
                {
                    intra_targets.push((tm, dst_frag_idx, w));
                }
            } else if ext_targets.len() < ctx.opts.max_direct_targets {
                ext_targets.push((tm, w));
            }
        }
        let total_target_w: f64 = intra_targets.iter().map(|t| t.2).sum::<f64>()
            + ext_targets.iter().map(|t| t.1).sum::<f64>();
        let has_targets = !intra_targets.is_empty() || !ext_targets.is_empty();

        // For non-dispatcher fragments with raw `ReturnCall`/`ReturnCallIndirect` (not rewritten
        // by `match_tail_call_slot`), locate their preceding `local.get 0; local.get 1; local.get 2`
        // prefix so we flush dirty regs BEFORE `local.get 0` (keeping `local.get 0..2` contiguous
        // for `promote_super_module_reg_abi`!).
        let mut flush_before_op: HashSet<usize> = HashSet::new();
        let mut rc_pre_flushed: HashSet<usize> = HashSet::new();
        if !r_shared_writable.is_empty() && !frag_is_v2_disp {
            let body_op_len = ops.len().saturating_sub(1);
            let mut scan = 0usize;
            while scan < body_op_len {
                if has_targets
                    && let Some(m) = match_tail_call_slot(&ops, scan)
                {
                    let mapped_ti = tmap[m.type_index as usize];
                    if ctx
                        .dedup_types
                        .get(mapped_ti as usize)
                        .is_some_and(is_kwemu_entry_type)
                    {
                        scan += m.len;
                        continue;
                    }
                }
                if guard_end.is_none_or(|ge| scan > ge)
                    && matches!(
                        ops[scan].0,
                        Operator::ReturnCall { .. } | Operator::ReturnCallIndirect { .. }
                    )
                {
                    let max_back = scan.min(12);
                    for back in 3..=max_back {
                        let p = scan - back;
                        if ((p + 3)..scan).any(|q| is_control_flow_boundary(&ops[q].0)) {
                            break;
                        }
                        if matches!(ops[p].0, Operator::LocalGet { local_index: 0 })
                            && matches!(ops[p + 1].0, Operator::LocalGet { local_index: 1 })
                            && matches!(ops[p + 2].0, Operator::LocalGet { local_index: 2 })
                        {
                            flush_before_op.insert(p);
                            rc_pre_flushed.insert(scan);
                            break;
                        }
                    }
                }
                scan += 1;
            }
        }

        // Wrap Fragment `frag_k`'s body in `block (result i64)` so all internal branch depths
        // remain 100% unchanged and function-level `br` exits straight to `flush + return`!
        func.push(&Instruction::Block(BlockType::Result(ValType::I64)));

        // If this is a pure `RegionV2` dispatcher with no leading `cpu == 0` guard, flush
        // dirty regs ONCE at fragment entry instead of before each of its `return_call` arms.
        if frag_is_v2_disp && guard_end.is_none() {
            emit_flush_dirty_regs(
                &mut func,
                ctx.is_mem32,
                rdirty_local,
                &r_shared_writable,
                &mut cached_flush_arms,
                &mut flush_blocks,
                if synth_hints { Some(&mut new_hints) } else { None },
                &mut branch_hints_synthesized,
                true,
            );
        }

        let aliases = find_ptr_aliases(&ops);
        let mut origin_stack: Vec<StackOrigin> = Vec::with_capacity(32);
        let mut origin_frames: Vec<ControlFrame> = vec![ControlFrame {
            base: 0,
            n_results: 1,
        }];
        let mut inner_d = 0usize;
        let mut x_escaped_unused = false;
        let mut cur_guard_emit_start: Option<usize> = None;

        // Emit all operators except the final function-closing `End`.
        let body_op_len = ops.len().saturating_sub(1);
        let mut idx = 0usize;
        while idx < body_op_len {
            let in_guard = guard_end.is_some_and(|ge| idx <= ge);
            if idx == 0 && guard_end.is_some() {
                cur_guard_emit_start = Some(func.op_count);
            }

            if !in_guard && flush_before_op.contains(&idx) {
                emit_flush_dirty_regs(
                    &mut func,
                    ctx.is_mem32,
                    rdirty_local,
                    &r_shared_writable,
                    &mut cached_flush_arms,
                    &mut flush_blocks,
                    None,
                    &mut branch_hints_synthesized,
                    false,
                );
            }

            if !in_guard
                && has_targets
                && let Some(m) = match_tail_call_slot(&ops, idx)
            {
                let mapped_ti = tmap[m.type_index as usize];
                if ctx
                    .dedup_types
                    .get(mapped_ti as usize)
                    .is_some_and(is_kwemu_entry_type)
                {
                    // Extract 16-bit table slot index using the fragment's remapped `lt` local.
                    func.push(&Instruction::LocalGet(lmap[m.lt_local as usize]));
                    func.push(&Instruction::I64Const(48));
                    func.push(&Instruction::I64ShrU);
                    func.push(&Instruction::I32WrapI64);
                    func.push(&Instruction::LocalSet(tidx_local));

                    // 1. Intra-function targets: ZERO-SPILL, ZERO-CALL `local.set $frag_idx; br $dispatch`!
                    //    Protected by SMC witness global `$g_tidx_{tm_ord}` so `clear_slot()` cleanly
                    //    flushes dirty cached registers and falls back to `env.table`!
                    let dispatch_depth = ((inner_d + 1) + (m_count - frag_k)) as u32;
                    for (t_pos, &(tm_ord, dst_frag_idx, tw)) in intra_targets.iter().enumerate() {
                        func.push(&Instruction::LocalGet(tidx_local));
                        func.push(&Instruction::GlobalGet(tm_ord as u32));
                        func.push(&Instruction::I32Eq);
                        let if_off = func.byte_len() as u32;
                        if synth_hints {
                            let is_single = intra_targets.len() == 1 && ext_targets.is_empty();
                            let is_dom = t_pos == 0 && total_target_w > 0.0 && tw >= 0.65 * total_target_w;
                            let is_cold = t_pos > 0 && total_target_w > 0.0 && tw <= 0.15 * total_target_w;
                            if is_single || is_dom {
                                new_hints.push(EncBranchHint {
                                    branch_func_offset: if_off,
                                    branch_hint_value: 1,
                                });
                                branch_hints_synthesized += 1;
                            } else if is_cold {
                                new_hints.push(EncBranchHint {
                                    branch_func_offset: if_off,
                                    branch_hint_value: 0,
                                });
                                branch_hints_synthesized += 1;
                            }
                        }
                        func.push(&Instruction::If(BlockType::Empty));
                        func.push(&Instruction::I32Const(dst_frag_idx as i32));
                        func.push(&Instruction::LocalSet(4)); // $frag_idx
                        func.push(&Instruction::Br(dispatch_depth));
                        func.push(&Instruction::End);
                        intra_fn_hops_eliminated += 1;
                        direct_call_guards += 1;
                    }

                    // 2. Leaving `$fn_merged` (external direct call or SMC fallback): flush dirty `cpu.x[]`!
                    emit_flush_dirty_regs(
                        &mut func,
                        ctx.is_mem32,
                        rdirty_local,
                        &r_shared_writable,
                        &mut cached_flush_arms,
                        &mut flush_blocks,
                        if synth_hints && !intra_targets.is_empty() {
                            Some(&mut new_hints)
                        } else {
                            None
                        },
                        &mut branch_hints_synthesized,
                        !intra_targets.is_empty(),
                    );

                    // 3. External / Cold-Outlined targets inside the same Super-Module via direct `return_call`.
                    for (t_pos, &(tm_ord, tw)) in ext_targets.iter().enumerate() {
                        func.push(&Instruction::LocalGet(tidx_local));
                        func.push(&Instruction::GlobalGet(tm_ord as u32));
                        func.push(&Instruction::I32Eq);
                        let if_off = func.byte_len() as u32;
                        if synth_hints {
                            let is_single = intra_targets.is_empty() && ext_targets.len() == 1;
                            let is_dom = intra_targets.is_empty()
                                && t_pos == 0
                                && total_target_w > 0.0
                                && tw >= 0.65 * total_target_w;
                            let is_cold = (!intra_targets.is_empty() || t_pos > 0)
                                && total_target_w > 0.0
                                && tw <= 0.15 * total_target_w;
                            if is_single || is_dom {
                                new_hints.push(EncBranchHint {
                                    branch_func_offset: if_off,
                                    branch_hint_value: 1,
                                });
                                branch_hints_synthesized += 1;
                            } else if is_cold {
                                new_hints.push(EncBranchHint {
                                    branch_func_offset: if_off,
                                    branch_hint_value: 0,
                                });
                                branch_hints_synthesized += 1;
                            }
                        }
                        func.push(&Instruction::If(BlockType::Empty));
                        func.push(&Instruction::LocalGet(0));
                        func.push(&Instruction::LocalGet(1));
                        func.push(&Instruction::LocalGet(2));
                        func.push(&Instruction::LocalGet(3));
                        func.push(&Instruction::ReturnCall(ctx.entry_func_global[tm_ord]));
                        func.push(&Instruction::End);
                        direct_call_guards += 1;
                    }

                    // 4. Fallback `return_call_indirect` for SMC-invalidated / evicted / dynamic targets.
                    func.push(&Instruction::LocalGet(0));
                    func.push(&Instruction::LocalGet(1));
                    func.push(&Instruction::LocalGet(2));
                    func.push(&Instruction::LocalGet(3));
                    func.push(&Instruction::LocalGet(tidx_local));
                    if !m.has_i32_wrap {
                        func.push(&Instruction::I64ExtendI32U);
                    }
                    func.push(&Instruction::ReturnCallIndirect {
                        type_index: mapped_ti,
                        table_index: 0,
                    });

                    rewritten_chain_sites += 1;
                    if let Some(top) = origin_frames.last() {
                        origin_stack.truncate(top.base);
                    }
                    idx += m.len;
                    continue;
                }
            }

            let (ref op, old_rel_off) = ops[idx];
            let mut emitted_custom = false;
            let mut direct_load_slot: Option<u8> = None;
            let mut direct_store_slot: Option<u8> = None;

            if !in_guard && !frag_is_v2_disp {
                match *op {
                    Operator::I64Load { memarg } => {
                        let addr = peek_origin_from_top(&origin_stack, &origin_frames, 0);
                        if let Some(r) = cpu_x_reg_slot(addr, memarg) {
                            if let Some(&rx_local) = reg_to_local.get(&r) {
                                let mask = (1u32 << r) as i32;
                                let s_op = func.push(&Instruction::LocalSet(tmp_addr_local));
                                func.push(&Instruction::LocalGet(rvalid_local));
                                func.push(&Instruction::I32Const(mask));
                                func.push(&Instruction::I32And);
                                if synth_hints {
                                    new_hints.push(EncBranchHint {
                                        branch_func_offset: func.byte_len() as u32,
                                        branch_hint_value: 1,
                                    });
                                    branch_hints_synthesized += 1;
                                }
                                func.push(&Instruction::If(BlockType::Result(ValType::I64)));
                                func.push(&Instruction::LocalGet(rx_local));
                                func.push(&Instruction::Else);
                                func.push(&Instruction::LocalGet(tmp_addr_local));
                                func.push(&Instruction::I64Load(MemArg {
                                    offset: memarg.offset,
                                    align: u32::from(memarg.align),
                                    target: EncMemArgTarget::Memory(0),
                                    ordering: None,
                                }));
                                func.push(&Instruction::LocalTee(rx_local));
                                func.push(&Instruction::LocalGet(rvalid_local));
                                func.push(&Instruction::I32Const(mask));
                                func.push(&Instruction::I32Or);
                                func.push(&Instruction::LocalSet(rvalid_local));
                                let e_op = func.push(&Instruction::End);
                                cached_load_sites.push((r as u8, s_op, e_op));
                                emitted_custom = true;
                            } else if (reg_analysis.unsafe_mask & (1u32 << r)) == 0 {
                                direct_load_slot = Some(r as u8);
                            }
                        } else if !r_shared_locals.is_empty()
                            && !is_disjoint_from_cpu_x(addr, memarg)
                        {
                            emit_flush_dirty_regs(
                                &mut func,
                                ctx.is_mem32,
                                rdirty_local,
                                &r_shared_writable,
                                &mut cached_flush_arms,
                                &mut flush_blocks,
                                None,
                                &mut branch_hints_synthesized,
                                false,
                            );
                        }
                    }
                    Operator::I64Store { memarg } => {
                        let addr = peek_origin_from_top(&origin_stack, &origin_frames, 1);
                        if let Some(r) = cpu_x_reg_slot(addr, memarg) {
                            if let Some(&rx_local) = reg_to_local.get(&r) {
                                let mask = (1u32 << r) as i32;
                                func.push(&Instruction::LocalSet(rx_local));
                                func.push(&Instruction::Drop);
                                let tail_s = func.push(&Instruction::LocalGet(rvalid_local));
                                func.push(&Instruction::I32Const(mask));
                                func.push(&Instruction::I32Or);
                                func.push(&Instruction::LocalSet(rvalid_local));
                                func.push(&Instruction::LocalGet(rdirty_local));
                                func.push(&Instruction::I32Const(mask));
                                func.push(&Instruction::I32Or);
                                let tail_e = func.push(&Instruction::LocalSet(rdirty_local));
                                cached_store_tail_sites.push((r as u8, tail_s, tail_e));
                                emitted_custom = true;
                            } else if (reg_analysis.unsafe_mask & (1u32 << r)) == 0 {
                                direct_store_slot = Some(r as u8);
                            }
                        } else if !r_shared_locals.is_empty()
                            && !is_disjoint_from_cpu_x(addr, memarg)
                        {
                            emit_flush_dirty_regs(
                                &mut func,
                                ctx.is_mem32,
                                rdirty_local,
                                &r_shared_writable,
                                &mut cached_flush_arms,
                                &mut flush_blocks,
                                None,
                                &mut branch_hints_synthesized,
                                false,
                            );
                            func.push(&Instruction::I32Const(0));
                            func.push(&Instruction::LocalSet(rvalid_local));
                        }
                    }
                    Operator::Return => {
                        emit_flush_dirty_regs(
                            &mut func,
                            ctx.is_mem32,
                            rdirty_local,
                            &r_shared_writable,
                            &mut cached_flush_arms,
                            &mut flush_blocks,
                            None,
                            &mut branch_hints_synthesized,
                            false,
                        );
                    }
                    Operator::ReturnCall { .. } | Operator::ReturnCallIndirect { .. } => {
                        if !rc_pre_flushed.contains(&idx) {
                            emit_flush_dirty_regs(
                                &mut func,
                                ctx.is_mem32,
                                rdirty_local,
                                &r_shared_writable,
                                &mut cached_flush_arms,
                                &mut flush_blocks,
                                None,
                                &mut branch_hints_synthesized,
                                false,
                            );
                        }
                    }
                    Operator::Call { .. } | Operator::CallIndirect { .. } => {
                        if !r_shared_locals.is_empty() {
                            emit_flush_dirty_regs(
                                &mut func,
                                ctx.is_mem32,
                                rdirty_local,
                                &r_shared_writable,
                                &mut cached_flush_arms,
                                &mut flush_blocks,
                                None,
                                &mut branch_hints_synthesized,
                                false,
                            );
                            func.push(&Instruction::I32Const(0));
                            func.push(&Instruction::LocalSet(rvalid_local));
                        }
                    }
                    Operator::MemoryCopy { dst_mem, src_mem } => {
                        if !r_shared_locals.is_empty() && (dst_mem == 0 || src_mem == 0) {
                            emit_flush_dirty_regs(
                                &mut func,
                                ctx.is_mem32,
                                rdirty_local,
                                &r_shared_writable,
                                &mut cached_flush_arms,
                                &mut flush_blocks,
                                None,
                                &mut branch_hints_synthesized,
                                false,
                            );
                            func.push(&Instruction::I32Const(0));
                            func.push(&Instruction::LocalSet(rvalid_local));
                        }
                    }
                    Operator::MemoryFill { mem } => {
                        if !r_shared_locals.is_empty() && mem == 0 {
                            emit_flush_dirty_regs(
                                &mut func,
                                ctx.is_mem32,
                                rdirty_local,
                                &r_shared_writable,
                                &mut cached_flush_arms,
                                &mut flush_blocks,
                                None,
                                &mut branch_hints_synthesized,
                                false,
                            );
                            func.push(&Instruction::I32Const(0));
                            func.push(&Instruction::LocalSet(rvalid_local));
                        }
                    }
                    _ => {
                        if !r_shared_locals.is_empty()
                            && let Some((memarg, is_store, _is_atomic)) = memarg_of_mem_op(op)
                            && !is_disjoint_from_cpu_x(
                                peek_origin_from_top(&origin_stack, &origin_frames, usize::from(is_store)),
                                memarg,
                            )
                        {
                            let addr = peek_origin_from_top(
                                &origin_stack,
                                &origin_frames,
                                usize::from(is_store),
                            );
                            let unshared_x = addr == StackOrigin::LX
                                && memarg.offset < 256
                                && !reg_to_local.contains_key(&((memarg.offset / 8) as u32));
                            if !unshared_x {
                                emit_flush_dirty_regs(
                                    &mut func,
                                    ctx.is_mem32,
                                    rdirty_local,
                                    &r_shared_writable,
                                    &mut cached_flush_arms,
                                    &mut flush_blocks,
                                    None,
                                    &mut branch_hints_synthesized,
                                    false,
                                );
                                if is_store {
                                    func.push(&Instruction::I32Const(0));
                                    func.push(&Instruction::LocalSet(rvalid_local));
                                }
                            }
                        }
                    }
                }
            }

            if !emitted_custom {
                let new_rel_off = func.byte_len() as u32;
                let mut pushed_hint = false;
                if let Some(map) = old_fn_hints
                    && let Some(&taken) = map.get(&old_rel_off)
                {
                    new_hints.push(EncBranchHint {
                        branch_func_offset: new_rel_off,
                        branch_hint_value: if taken { 1 } else { 0 },
                    });
                    pushed_hint = true;
                }
                if !pushed_hint && synth_hints && idx == 2 && guard_end.is_some() {
                    new_hints.push(EncBranchHint {
                        branch_func_offset: new_rel_off,
                        branch_hint_value: 0,
                    });
                    branch_hints_synthesized += 1;
                }
                let enc_inst = reencoder
                    .instruction(op.clone())
                    .map_err(|e| wasmtime::format_err!("reencode stitched instruction error: {e}"))?;
                let mapped_inst = remap_local_inst(enc_inst, lmap)?;
                let emitted_op_idx = func.push(&mapped_inst);
                if let Some(slot) = direct_load_slot {
                    direct_load_sites.push((slot, emitted_op_idx));
                }
                if let Some(slot) = direct_store_slot {
                    direct_store_sites.push((slot, emitted_op_idx));
                }
            }

            if Some(idx) == guard_end {
                if let Some(g_start) = cur_guard_emit_start.take() {
                    cpu_zero_guard_ranges.push((g_start, func.op_count - 1));
                }
                // For pure `RegionV2` dispatchers, flush dirty regs ONCE right after the
                // `cpu == 0` guard instead of before every `return_call $sub_k` arm.
                if frag_is_v2_disp {
                    emit_flush_dirty_regs(
                        &mut func,
                        ctx.is_mem32,
                        rdirty_local,
                        &r_shared_writable,
                        &mut cached_flush_arms,
                        &mut flush_blocks,
                        if synth_hints { Some(&mut new_hints) } else { None },
                        &mut branch_hints_synthesized,
                        true,
                    );
                }
            }

            match *op {
                Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => {
                    inner_d += 1;
                }
                Operator::End => {
                    inner_d = inner_d.saturating_sub(1);
                }
                _ => {}
            }
            step_stack_origin(
                op,
                &mut origin_stack,
                &mut origin_frames,
                &pm.types,
                &pm.func_type_indices,
                &aliases,
                &mut x_escaped_unused,
            );
            idx += 1;
        }

        // Close Fragment `frag_k`'s `block (result i64)`, flush dirty `cpu.x[]`, and return!
        func.push(&Instruction::End);
        emit_flush_dirty_regs(
            &mut func,
            ctx.is_mem32,
            rdirty_local,
            &r_shared_writable,
            &mut cached_flush_arms,
            &mut flush_blocks,
            None,
            &mut branch_hints_synthesized,
            false,
        );
        if use_dispatch_loop {
            func.push(&Instruction::Return);
        }
    }

    // Close `loop $dispatch` (if used) and close `$fn_merged_{group_id}`.
    if use_dispatch_loop {
        func.push(&Instruction::End);
        func.push(&Instruction::Unreachable);
    }
    func.push(&Instruction::End);

    let cached_regs: Vec<(u8, u32)> = r_shared_locals
        .iter()
        .map(|&(reg, rx_l)| (reg as u8, rx_l))
        .collect();

    Ok(StitchedEmitResult {
        func: func.into_inner(),
        hints: new_hints,
        branch_hints_synthesized,
        rewritten_chain_sites,
        direct_call_guards,
        intra_fn_hops_eliminated,
        meta: StitchedFuncMeta {
            cached_regs,
            cached_load_sites,
            cached_store_tail_sites,
            cached_flush_arms,
            flush_blocks,
            direct_load_sites,
            direct_store_sites,
            cpu_zero_guard_ranges,
            read_mask: reg_analysis.read_mask,
            write_mask: reg_analysis.write_mask,
            disqualified_mask: reg_analysis.reg_abi_disqualified_mask,
            fragment_count: m_count,
        },
    })
}

/// Link `N` relocatable kwemu JIT `.wasm` modules into 1 unified Super-Module `.wasm`,
/// using the currently configured Reg-ABI width (`get_reg_abi_k()`).
pub fn link_super_module(
    inputs: &[InputModule],
    opts: &SuperLinkOptions,
) -> Result<SuperLinkOutput> {
    link_super_module_with_reg_abi(inputs, opts, get_reg_abi_k())
}

/// Link `N` relocatable kwemu JIT `.wasm` modules into 1 unified Super-Module `.wasm`
/// with explicit Reg-ABI register width `reg_abi_k` (`0` disables, `1..=4` promotes top `K` GPRs)
/// and the default tiered fragment-stitching budget (`SuperMergeBudget::default()`).
pub fn link_super_module_with_reg_abi(
    inputs: &[InputModule],
    opts: &SuperLinkOptions,
    reg_abi_k: usize,
) -> Result<SuperLinkOutput> {
    link_super_module_with_budget(inputs, opts, reg_abi_k, SuperMergeBudget::default())
}

/// Link `N` relocatable kwemu JIT `.wasm` modules (plus optional offline Whole-ELF AOT modules)
/// into 1 unified Super-Module `.wasm` with explicit Reg-ABI width `reg_abi_k` and explicit
/// tiered fragment-stitching [`SuperMergeBudget`].
pub fn link_super_module_with_budget(
    inputs: &[InputModule],
    opts: &SuperLinkOptions,
    reg_abi_k: usize,
    budget: SuperMergeBudget,
) -> Result<SuperLinkOutput> {
    let t0 = Instant::now();
    if inputs.is_empty() {
        bail!("cannot link empty module list into super-module");
    }

    // Deduplicate by SHA-256 preserving earliest compile_idx, then sort chronologically.
    let mut unique_inputs: Vec<&InputModule> = Vec::with_capacity(inputs.len());
    let mut seen_hashes: HashSet<&str> = HashSet::with_capacity(inputs.len());
    for inp in inputs {
        if seen_hashes.insert(inp.sha256.as_str()) {
            unique_inputs.push(inp);
        }
    }
    unique_inputs.sort_by_key(|m| m.compile_idx);

    let mut parsed_all: Vec<ParsedModule> = Vec::with_capacity(unique_inputs.len());
    let mut skipped_incompatible = 0usize;
    let mut canon_mem0: Option<MemoryType> = None;
    let mut guest_va_ty: Option<MemoryType> = None;
    let mut table_ty: Option<TableType> = None;

    for inp in &unique_inputs {
        match parse_single_module(inp) {
            Ok(pm) => {
                let mut next_mem0 = canon_mem0;
                let mut next_gva = guest_va_ty;
                let mut next_table = table_ty;
                let mut compatible = true;

                if let Some(m0) = pm.mem0_ty {
                    if let Some(ref mut base_m0) = next_mem0 {
                        if !unify_memory_type(base_m0, m0) {
                            compatible = false;
                        }
                    } else {
                        next_mem0 = Some(m0);
                    }
                }
                if compatible
                    && let Some(gva) = pm.guest_va_ty
                {
                    if next_mem0.is_none() {
                        compatible = false;
                    } else if let Some(ref mut existing) = next_gva {
                        if !unify_memory_type(existing, gva) {
                            compatible = false;
                        }
                    } else {
                        next_gva = Some(gva);
                    }
                }
                if compatible
                    && let Some(tty) = pm.table_ty
                {
                    if let Some(ref mut existing) = next_table {
                        if !unify_table_type(existing, tty) {
                            compatible = false;
                        }
                    } else {
                        next_table = Some(tty);
                    }
                }
                if !compatible {
                    skipped_incompatible += 1;
                    continue;
                }
                canon_mem0 = next_mem0;
                guest_va_ty = next_gva;
                table_ty = next_table;
                parsed_all.push(pm);
            }
            Err(_) => {
                skipped_incompatible += 1;
            }
        }
    }

    if parsed_all.is_empty() {
        bail!("no compatible relocatable JIT/AOT modules found to merge");
    }
    let n = parsed_all.len();
    let has_memory = canon_mem0.is_some();
    let is_mem32 = canon_mem0.is_none_or(|m| !m.memory64);
    let has_guest_va = guest_va_ty.is_some();
    let has_table = table_ty.is_some();
    let raw_wasm_bytes: usize = parsed_all.iter().map(|m| m.wasm_bytes.len()).sum();
    let aot_seeded_modules = parsed_all.iter().filter(|m| m.is_aot_module).count();

    // Step 1: Compute Tarjan SCC + Pettis-Hansen PGO layout + PC owner multiplicity.
    let plan = compute_pgo_layout(&parsed_all, opts.pgo_layout, opts.pgo_profile.as_ref());
    let mut orig_to_ordered = vec![0usize; n];
    for (ord_pos, &orig_idx) in plan.order.iter().enumerate() {
        orig_to_ordered[orig_idx] = ord_pos;
    }

    // Step 1b: Group `"kwemu.fn"` fragments by `fn_entry_pc` and partition Hot-Core vs Cold-Outlined
    // BEFORE BL/RET pairing and K=1..8 Reg-ABI promotion.
    let reassembly = reassemble_fn_groups(
        &parsed_all,
        &plan,
        &orig_to_ordered,
        budget,
        opts.pgo_profile.as_ref(),
    );

    // Track ALL owning modules per PC (chronological) so we only emit RO zero-guard
    // direct calls for PCs with a single unique owner (never superseded by warmup growth).
    let mut pc_owner_count: HashMap<u64, usize> = HashMap::new();
    for pm in &parsed_all {
        for &pc in &pm.own_pcs {
            *pc_owner_count.entry(pc).or_insert(0) += 1;
        }
    }

    let ro_sealed_modules = parsed_all.iter().filter(|m| m.ro_sealed).count();

    // Pre-pass: identify eligible pure-leaf `BL`/`RET` native-call pairs across the Super-Module.
    // A callee module `tm` is eligible if:
    //   - It has at least one `RET` (`BR X30`) function (`mod_has_ret[tm]`),
    //   - It is a pure leaf (`!mod_has_cross_bl[tm]`, so Cranelift compiles it as a 100% leaf
    //     function with 0 callee-saved register spills and 0 stack-limit check!),
    //   - Either it has >= 2 distinct `ret_pc` callers across the Super-Module (polymorphic `RET`
    //     where Apple M5's hardware RAS avoids indirect BTB mispredicts) OR it is a small
    //     self-contained leaf (`code_bytes <= SMALL_LEAF_MAX_BYTES`).
    // On the caller side, only non-loop functions emit native `call $f_leaf` so hot inner loops
    // stay Cranelift leaf functions without callee-saved spill prologues.
    let mod_has_ret: Vec<bool> = plan
        .order
        .iter()
        .map(|&orig_idx| parsed_all[orig_idx].fn_has_ret.iter().any(|&r| r))
        .collect();
    let mod_has_cross_bl: Vec<bool> = plan
        .order
        .iter()
        .map(|&orig_idx| {
            parsed_all[orig_idx].bl_sites.iter().any(|s| {
                plan.latest_pc_owner
                    .get(&s.target_pc)
                    .is_some_and(|&t| t != orig_idx)
            })
        })
        .collect();
    let mut callee_distinct_rets: Vec<HashSet<u64>> = vec![HashSet::new(); n];
    for pm in &parsed_all {
        for site in &pm.bl_sites {
            if let Some(&callee_orig) = plan.latest_pc_owner.get(&site.target_pc) {
                let callee_ord = orig_to_ordered[callee_orig];
                callee_distinct_rets[callee_ord].insert(site.ret_pc);
            }
        }
    }
    let mut per_ord_bl_resolved: Vec<Vec<Vec<BlResolved>>> = Vec::with_capacity(n);
    let mut callee_gets_native_call = vec![false; n];
    let mut any_bl_native_calls = false;

    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let pm = &parsed_all[orig_idx];
        let mut fn_bl_list: Vec<Vec<BlResolved>> = vec![Vec::new(); pm.bodies.len()];
        if opts.direct_calls
            && has_table
            && opts.max_direct_targets > 0
            && !pm.is_aot_module
            && !reassembly.ord_to_stitched.contains_key(&ord_j)
        {
            // Group unique `(target_pc, ret_pc)` pairs per function.
            let mut per_fn_pairs: Vec<BTreeMap<(u64, u64), usize>> =
                vec![BTreeMap::new(); pm.bodies.len()];
            let mut per_fn_target_ret_set: Vec<HashMap<u64, HashSet<u64>>> =
                vec![HashMap::new(); pm.bodies.len()];
            for site in &pm.bl_sites {
                *per_fn_pairs[site.fn_idx]
                    .entry((site.target_pc, site.ret_pc))
                    .or_insert(0) += 1;
                per_fn_target_ret_set[site.fn_idx]
                    .entry(site.target_pc)
                    .or_default()
                    .insert(site.ret_pc);
            }

            for fi in 0..pm.bodies.len() {
                if per_fn_pairs[fi].is_empty() {
                    continue;
                }
                let mut candidates: Vec<(usize, BlResolved)> = Vec::new();
                for (&(target_pc, ret_pc), &cnt) in &per_fn_pairs[fi] {
                    let Some(&callee_orig) = plan.latest_pc_owner.get(&target_pc) else {
                        continue;
                    };
                    let callee_ord = orig_to_ordered[callee_orig];
                    if !mod_has_ret[callee_ord]
                        || mod_has_cross_bl[callee_ord]
                        || parsed_all[callee_orig].is_aot_module
                        || reassembly.ord_to_stitched.contains_key(&callee_ord)
                    {
                        continue;
                    }
                    let is_polymorphic = callee_distinct_rets[callee_ord].len() >= 2;
                    let is_small_leaf = parsed_all[callee_orig].code_bytes <= SMALL_LEAF_MAX_BYTES;
                    if !is_polymorphic && !is_small_leaf {
                        continue;
                    }
                    let Some(&cont_orig) = plan.latest_pc_owner.get(&ret_pc) else {
                        continue;
                    };
                    let cont_ord = orig_to_ordered[cont_orig];
                    let distinct_rets = per_fn_target_ret_set[fi]
                        .get(&target_pc)
                        .map_or(0, |s| s.len());
                    let has_non_bl = pm.fn_non_bl_exits[fi].contains(&target_pc);
                    // Also check `x30 == ret_pc` if `fi` has any dynamic/indirect exit (e.g. `BR`)
                    // that could reach `target_pc` with a different `x30` (`[P2-2]`).
                    let need_x30_check =
                        distinct_rets > 1 || has_non_bl || pm.fn_has_dyn_exit[fi];
                    candidates.push((
                        cnt,
                        BlResolved {
                            target_pc,
                            ret_pc,
                            callee_ord,
                            cont_ord,
                            need_x30_check,
                        },
                    ));
                }
                candidates.sort_by(|a, b| {
                    b.0.cmp(&a.0)
                        .then_with(|| a.1.callee_ord.cmp(&b.1.callee_ord))
                        .then_with(|| a.1.target_pc.cmp(&b.1.target_pc))
                });
                candidates.truncate(opts.max_direct_targets.min(4));
                if !candidates.is_empty() && pm.kind != ModKind::SelfLoop {
                    // Only commit `BL` sites on non-self-loop functions that contain a clean
                    // `chainOut` `block $leave` (keeps tight single-block self-loops as pure
                    // Cranelift leaf functions!).
                    let fb = &pm.bodies[fi];
                    let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(
                        &pm.wasm_bytes[fb.body_range.clone()],
                        fb.body_start,
                    ));
                    let mut ops_tmp: Vec<(Operator<'_>, u32)> = Vec::new();
                    if let Ok(reader) = body.get_operators_reader() {
                        for item in reader.into_iter_with_offsets() {
                            if let Ok((op, abs_off)) = item {
                                ops_tmp.push((op, (abs_off - fb.body_start) as u32));
                            }
                        }
                    }
                    if let Some(cblk) = match_chain_out_block(&ops_tmp) {
                        let reg_exit = match_region_exit(&ops_tmp, cblk.block_end + 1);
                        let mapped_ti_ok = pm
                            .types
                            .get(cblk.tail_match.type_index as usize)
                            .is_some_and(is_kwemu_entry_type);
                        // For RegionV1, require `reg_exit.cur_store` so we can guard `l_cur != 0`.
                        let v1_ok = pm.kind != ModKind::RegionV1
                            || reg_exit
                                .as_ref()
                                .and_then(|r| r.cur_store.as_ref())
                                .is_some();
                        if mapped_ti_ok && v1_ok {
                            for (_, bl) in candidates {
                                if bl.need_x30_check && reg_exit.is_none() {
                                    continue;
                                }
                                callee_gets_native_call[bl.callee_ord] = true;
                                any_bl_native_calls = true;
                                fn_bl_list[fi].push(bl);
                            }
                        }
                    }
                }
            }
        }
        let _ = ord_j;
        per_ord_bl_resolved.push(fn_bl_list);
    }

    // Step 2: Deduplicate Type Section (ensuring kwemu entry sig `(i64*4)->i64` is Type 0).
    let mut dedup_types: Vec<CanonFuncType> = Vec::new();
    let mut type_to_id: HashMap<CanonFuncType, u32> = HashMap::new();
    let kwemu_entry_sig = CanonFuncType {
        params: vec![ValType::I64, ValType::I64, ValType::I64, ValType::I64],
        results: vec![ValType::I64],
    };
    let mut types_raw = 0usize;

    // Seed Type 0 with kwemu entry signature if any module uses it.
    if parsed_all
        .iter()
        .any(|m| m.types.iter().any(is_kwemu_entry_type))
    {
        type_to_id.insert(kwemu_entry_sig.clone(), 0);
        dedup_types.push(kwemu_entry_sig);
    }

    let mut per_ord_type_map: Vec<Vec<u32>> = Vec::with_capacity(n);
    for &orig_idx in &plan.order {
        let pm = &parsed_all[orig_idx];
        types_raw += pm.types.len();
        let mut map = Vec::with_capacity(pm.types.len());
        for t in &pm.types {
            let id = if let Some(&existing) = type_to_id.get(t) {
                existing
            } else {
                let new_id = dedup_types.len() as u32;
                dedup_types.push(t.clone());
                type_to_id.insert(t.clone(), new_id);
                new_id
            };
            map.push(id);
        }
        per_ord_type_map.push(map);
    }

    // Register stitched dispatcher signature `(i64, i64, i64, i64, i32) -> i64` only when needed.
    let stitched_fn_type_id = if !reassembly.groups.is_empty() {
        let stitched_sig = CanonFuncType {
            params: vec![
                ValType::I64,
                ValType::I64,
                ValType::I64,
                ValType::I64,
                ValType::I32,
            ],
            results: vec![ValType::I64],
        };
        if let Some(&existing) = type_to_id.get(&stitched_sig) {
            Some(existing)
        } else {
            let new_id = dedup_types.len() as u32;
            dedup_types.push(stitched_sig.clone());
            type_to_id.insert(stitched_sig, new_id);
            Some(new_id)
        }
    } else {
        None
    };

    // Step 3: Assign unified function bases, stitched function indices, global bases, table bases, and entrypoints.
    let mut func_base: Vec<u32> = Vec::with_capacity(n);
    let mut entry_func_global: Vec<u32> = Vec::with_capacity(n);
    let mut global_base: Vec<u32> = Vec::with_capacity(n);
    let mut table_base: Vec<u32> = Vec::with_capacity(n);
    let mut total_functions = 0u32;
    let mut next_table = if has_table { 1u32 } else { 0u32 };
    // Globals 0..N-1 are `$g_tidx_0..$g_tidx_{N-1}`.
    // When native pure-leaf `BL`/`RET` calls are active:
    //   Global N = `$g_leaf_ret_pc` (mut i64 = LEAF_RET_NONE; depth strictly <= 1!)
    let g_leaf_ret_pc = n as u32;
    let mut next_global = if any_bl_native_calls {
        (n + 1) as u32
    } else {
        n as u32
    };

    for &orig_idx in &plan.order {
        let pm = &parsed_all[orig_idx];
        func_base.push(total_functions);
        entry_func_global.push(total_functions + pm.entry_func_idx);
        total_functions += pm.bodies.len() as u32;
        global_base.push(next_global);
        next_global += pm.globals.len() as u32;
        table_base.push(next_table);
        next_table += pm.local_tables.len() as u32;
    }

    let stitched_fn_base = total_functions;
    total_functions += reassembly.groups.len() as u32;

    // Step 4: Build Sections: Type, Import, Function, Table, Global, Export, Element.
    let mut type_sec = TypeSection::new();
    for t in &dedup_types {
        type_sec
            .ty()
            .function(t.params.iter().copied(), t.results.iter().copied());
    }

    let mut import_sec = ImportSection::new();
    if let Some(mem0_ty) = canon_mem0 {
        import_sec.import("env", "memory", EntityType::Memory(mem0_ty));
    }
    if let Some(gva) = guest_va_ty {
        import_sec.import("env", "guest_va", EntityType::Memory(gva));
    }
    if let Some(tty) = table_ty {
        import_sec.import("env", "table", EntityType::Table(tty));
    }

    let mut func_sec = FunctionSection::new();
    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let pm = &parsed_all[orig_idx];
        let tmap = &per_ord_type_map[ord_j];
        for &old_ti in &pm.func_type_indices {
            func_sec.function(tmap[old_ti as usize]);
        }
    }
    if let Some(stitched_ty) = stitched_fn_type_id {
        for _ in &reassembly.groups {
            func_sec.function(stitched_ty);
        }
    }

    let mut table_sec = TableSection::new();
    let mut elem_sec = ElementSection::new();
    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let pm = &parsed_all[orig_idx];
        for &lt in &pm.local_tables {
            table_sec.table(lt);
        }
        for elem in &pm.active_elems {
            let mapped_tbl = if pm.table_ty.is_some() {
                if elem.table_index == 0 {
                    0
                } else {
                    table_base[ord_j] + (elem.table_index - 1)
                }
            } else {
                table_base[ord_j] + elem.table_index
            };
            let mapped_funcs: Vec<u32> = elem
                .func_indices
                .iter()
                .map(|&fi| func_base[ord_j] + fi)
                .collect();
            elem_sec.active(
                Some(mapped_tbl),
                &elem.offset_expr,
                Elements::Functions(Cow::Owned(mapped_funcs)),
            );
        }
    }

    let mut global_sec = GlobalSection::new();
    for _ in 0..n {
        global_sec.global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i32_const(0),
        );
    }
    if any_bl_native_calls {
        global_sec.global(
            GlobalType {
                val_type: ValType::I64,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i64_const(LEAF_RET_NONE),
        );
    }
    for &orig_idx in &plan.order {
        for g in &parsed_all[orig_idx].globals {
            global_sec.global(g.ty, &g.init_expr);
        }
    }

    let mut export_sec = ExportSection::new();
    let mut used_export_names: HashSet<String> = HashSet::with_capacity(n * 2);
    let mut ordered_hashes = Vec::with_capacity(n);
    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let f_name = format!("f{ord_j}");
        let g_name = format!("g{ord_j}");
        export_sec.export(&f_name, ExportKind::Func, entry_func_global[ord_j]);
        export_sec.export(&g_name, ExportKind::Global, ord_j as u32);
        used_export_names.insert(f_name);
        used_export_names.insert(g_name);
        ordered_hashes.push(parsed_all[orig_idx].sha256.clone());
    }

    // Preserve named function and global exports from any merged offline Whole-ELF AOT modules.
    let mut aot_func_exports: Vec<AotExportEntry> = Vec::new();
    let mut aot_global_exports: Vec<AotExportEntry> = Vec::new();
    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let pm = &parsed_all[orig_idx];
        if !pm.is_aot_module {
            continue;
        }
        for (orig_name, local_fn_idx) in &pm.exported_funcs {
            let export_name = if used_export_names.insert(orig_name.clone()) {
                orig_name.clone()
            } else {
                let mut cand = format!("aot{ord_j}_{orig_name}");
                let mut suffix = 1u32;
                while !used_export_names.insert(cand.clone()) {
                    cand = format!("aot{ord_j}_{orig_name}_{suffix}");
                    suffix += 1;
                }
                cand
            };
            export_sec.export(
                &export_name,
                ExportKind::Func,
                func_base[ord_j] + *local_fn_idx,
            );
            aot_func_exports.push(AotExportEntry {
                module_idx: ord_j as u32,
                orig_name: orig_name.clone(),
                export_name,
            });
        }
        for (orig_name, local_g_idx) in &pm.exported_globals {
            let export_name = if used_export_names.insert(orig_name.clone()) {
                orig_name.clone()
            } else {
                let mut cand = format!("aot{ord_j}_{orig_name}");
                let mut suffix = 1u32;
                while !used_export_names.insert(cand.clone()) {
                    cand = format!("aot{ord_j}_{orig_name}_{suffix}");
                    suffix += 1;
                }
                cand
            };
            export_sec.export(
                &export_name,
                ExportKind::Global,
                global_base[ord_j] + *local_g_idx,
            );
            aot_global_exports.push(AotExportEntry {
                module_idx: ord_j as u32,
                orig_name: orig_name.clone(),
                export_name,
            });
        }
    }

    // Optional PGO runtime counter globals (`pgo_m0..pgo_m{N-1}` + `pgo_e0..`) when
    // `opts.instrument_pgo_counters` is enabled for 2-pass exact PGO harvesting.
    let mut pgo_module_globals: Vec<u32> = Vec::new();
    let mut pgo_module_map: Vec<(String, String, u64)> = Vec::new();
    let mut pgo_edge_map: Vec<(String, u64, u64)> = Vec::new();
    let mut next_pgo_global = next_global;
    if opts.instrument_pgo_counters {
        for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
            let g_idx = next_pgo_global;
            next_pgo_global += 1;
            global_sec.global(
                GlobalType {
                    val_type: ValType::I64,
                    mutable: true,
                    shared: false,
                },
                &ConstExpr::i64_const(0),
            );
            let g_name = format!("pgo_m{ord_j}");
            used_export_names.insert(g_name.clone());
            export_sec.export(&g_name, ExportKind::Global, g_idx);
            pgo_module_globals.push(g_idx);
            pgo_module_map.push((
                g_name,
                parsed_all[orig_idx].sha256.clone(),
                parsed_all[orig_idx].fn_meta.entry_pc,
            ));
        }
    }

    // Step 5: Emit CodeSection + remapped `metadata.code.branch_hint` section.
    let any_input_branch_hints = parsed_all.iter().any(|m| m.total_branch_hints > 0);
    let synth_hints =
        opts.synthesize_branch_hints && (any_input_branch_hints || opts.pgo_profile.is_some());
    let branch_hints_in: usize = parsed_all.iter().map(|m| m.total_branch_hints).sum();
    let mut branch_hints_out = 0usize;
    let mut branch_hints_synthesized = 0usize;
    let mut rewritten_chain_sites = 0usize;
    let mut direct_call_guards = 0usize;
    let mut intra_fn_hops_eliminated = 0usize;
    let ro_uncond_return_calls = 0usize;
    let mut ro_pc_direct_calls = 0usize;
    let mut bl_native_call_sites = 0usize;
    let mut ret_fast_return_funcs = 0usize;

    let mut reg_ctx = RegAbiLinkContext {
        fn_heat: vec![1.0; total_functions as usize],
        ..Default::default()
    };
    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let h = plan.heat[orig_idx];
        let base = func_base[ord_j] as usize;
        for fi in 0..parsed_all[orig_idx].bodies.len() {
            if base + fi < reg_ctx.fn_heat.len() {
                reg_ctx.fn_heat[base + fi] = h;
            }
        }
    }
    for group in &reassembly.groups {
        let g_idx = (stitched_fn_base + group.group_id as u32) as usize;
        if g_idx < reg_ctx.fn_heat.len() {
            let max_h = group
                .hot_core_ord
                .iter()
                .map(|&ord_j| plan.heat[plan.order[ord_j]])
                .fold(1.0f64, f64::max);
            reg_ctx.fn_heat[g_idx] = max_h;
        }
    }
    let mut code_sec = CodeSection::new();
    let mut branch_hints_sec = BranchHints::new();

    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let pm = &parsed_all[orig_idx];
        let tmap = &per_ord_type_map[ord_j];
        let mut reencoder = SuperReencoder {
            func_base: func_base[ord_j],
            global_base: global_base[ord_j],
            table_base: table_base[ord_j],
            has_imported_table: pm.table_ty.is_some(),
            type_map: tmap,
        };

        // Aggregate resolved target modules and distinct exit PCs per function in this module,
        // weighted by PGO edge counts & target heat so the hottest target is always tested FIRST!
        let src_pc = pm.fn_meta.entry_pc;
        let mut per_fn_targets: Vec<BTreeMap<usize, (usize, f64)>> =
            vec![BTreeMap::new(); pm.bodies.len()];
        let mut per_fn_target_pcs: Vec<HashMap<usize, HashSet<u64>>> =
            vec![HashMap::new(); pm.bodies.len()];
        if opts.direct_calls && has_table && opts.max_direct_targets > 0 && !pm.is_aot_module {
            for edge in &pm.raw_edges {
                if let Some(&target_orig) = plan.latest_pc_owner.get(&edge.target_pc) {
                    if target_orig != orig_idx {
                        let target_ord = orig_to_ordered[target_orig];
                        let ent = per_fn_targets[edge.fn_idx]
                            .entry(target_ord)
                            .or_insert((0, 0.0));
                        ent.0 += 1;
                        let mut ew = edge.kind.weight() * plan.heat[target_orig].sqrt().max(1.0);
                        if let Some(ref prof) = opts.pgo_profile {
                            let obs = prof.edge_count(src_pc, edge.target_pc);
                            if obs > 0 {
                                ew *= 1.0 + (1.0 + obs as f64).log2() * if prof.exact_counters { 4.0 } else { 1.5 };
                            }
                        }
                        ent.1 += ew;
                        per_fn_target_pcs[edge.fn_idx]
                            .entry(target_ord)
                            .or_default()
                            .insert(edge.target_pc);
                    }
                }
            }
            // Ensure post-`BL` continuation modules (even when `cont_ord == ord_j`!) get top
            // direct-call priority so Iteration 2 after native `RET` never hits `return_call_indirect`.
            for fi in 0..pm.bodies.len() {
                for bl in &per_ord_bl_resolved[ord_j][fi] {
                    let ent = per_fn_targets[fi].entry(bl.cont_ord).or_insert((0, 0.0));
                    ent.0 += 1;
                    ent.1 += 10.0;
                    per_fn_target_pcs[fi]
                        .entry(bl.cont_ord)
                        .or_default()
                        .insert(bl.ret_pc);
                    // Also keep callee in direct `return_call` targets for depth >= MAX fallback.
                    let cent = per_fn_targets[fi].entry(bl.callee_ord).or_insert((0, 0.0));
                    cent.0 += 1;
                    cent.1 += 5.0;
                    per_fn_target_pcs[fi]
                        .entry(bl.callee_ord)
                        .or_default()
                        .insert(bl.target_pc);
                }
            }
        }

        for (fi, fb) in pm.bodies.iter().enumerate() {
            let global_func_idx = func_base[ord_j] + (fi as u32);
            if pm.is_aot_module {
                reg_ctx.aot_funcs.insert(global_func_idx);
            }
            if let Some(ref stub_results) = fb.stub_results {
                let mut stub = Function::new(Vec::<(u32, ValType)>::new());
                for &vt in stub_results {
                    match vt {
                        ValType::I32 => {
                            stub.instruction(&Instruction::I32Const(0));
                        }
                        ValType::I64 => {
                            stub.instruction(&Instruction::I64Const(0));
                        }
                        ValType::F32 => {
                            stub.instruction(&Instruction::F32Const(0.0f32.into()));
                        }
                        ValType::F64 => {
                            stub.instruction(&Instruction::F64Const(0.0f64.into()));
                        }
                        ValType::V128 => {
                            stub.instruction(&Instruction::V128Const(0));
                        }
                        ValType::Ref(rt) => {
                            stub.instruction(&Instruction::RefNull(rt.heap_type));
                        }
                    }
                }
                stub.instruction(&Instruction::End);
                code_sec.function(&stub);
                continue;
            }

            // If this entry function was stitched into a unified `$fn_merged_{gid}`, emit a
            // thin ABI-compatible external entry trampoline (`return_call $fn_merged_{gid}`)
            // compatible with `env.table`, `$g_tidx` SMC checks, and K=3 Reg-ABI promotion.
            if fi == pm.entry_func_idx as usize
                && let Some(&(group_id, frag_idx)) = reassembly.ord_to_stitched.get(&ord_j)
            {
                let stitched_target = stitched_fn_base + (group_id as u32);
                let mut tramp = Function::new(Vec::<(u32, ValType)>::new());
                tramp.instruction(&Instruction::LocalGet(0));
                tramp.instruction(&Instruction::LocalGet(1));
                tramp.instruction(&Instruction::LocalGet(2));
                tramp.instruction(&Instruction::LocalGet(3));
                tramp.instruction(&Instruction::I32Const(frag_idx as i32));
                tramp.instruction(&Instruction::ReturnCall(stitched_target));
                tramp.instruction(&Instruction::End);
                code_sec.function(&tramp);
                reg_ctx.stitched_shims.insert(global_func_idx);
                reg_ctx
                    .shim_to_stitched
                    .insert(global_func_idx, stitched_target);
                continue;
            }

            let old_fn_hints = pm.branch_hints.get(&(fi as u32));
            let bl_list = &per_ord_bl_resolved[ord_j][fi];

            // Rank top-K direct target modules for this function.
            let mut ranked_targets: Vec<(usize, usize, f64)> = per_fn_targets[fi]
                .iter()
                .map(|(&tm, &(cnt, w))| (tm, cnt, w))
                .collect();
            ranked_targets.sort_by(|a, b| {
                b.2.total_cmp(&a.2)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.0.cmp(&b.0))
            });
            // Keep at least `max_direct_targets`, expanding slightly if needed for `BL` continuations.
            let cap_targets = opts.max_direct_targets.max(bl_list.len() * 2);
            ranked_targets.truncate(cap_targets);
            let total_target_w: f64 = ranked_targets.iter().map(|(_, _, w)| *w).sum();
            let target_mods_weighted: Vec<(usize, f64)> =
                ranked_targets.into_iter().map(|(tm, _, w)| (tm, w)).collect();
            let target_mods: Vec<usize> = target_mods_weighted.iter().map(|(tm, _)| *tm).collect();

            // Identify RO-sealed targets reached from `fi` via a single unique-owner constant PC `P`.
            // Every direct `return_call $f_{tm}` ALWAYS checks `$tidx_local == $g_tidx_{tm}` (and
            // falls back to `return_call_indirect`) so `clear_slot()` on SMC upgrade OR pool clock
            // eviction + recompile can NEVER jump into a stale `$f_{tm}` (`[P0-2]`).
            let mut target_ro_unique_pc: HashMap<usize, u64> = HashMap::new();
            for &tm in &target_mods {
                let tgt_orig = plan.order[tm];
                if !parsed_all[tgt_orig].ro_sealed {
                    continue;
                }
                if let Some(pcs) = per_fn_target_pcs[fi].get(&tm) {
                    if pcs.len() == 1 {
                        let pc = *pcs.iter().next().unwrap();
                        if pc_owner_count.get(&pc).copied().unwrap_or(0) == 1 {
                            target_ro_unique_pc.insert(tm, pc);
                        }
                    }
                }
            }

            // Parse all operators with relative offsets.
            let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(
                &pm.wasm_bytes[fb.body_range.clone()],
                fb.body_start,
            ));
            let ops_reader = body.get_operators_reader()?;
            let mut ops: Vec<(Operator<'_>, u32)> = Vec::with_capacity(fb.body_bytes_len / 2);
            for item in ops_reader.into_iter_with_offsets() {
                let (op, abs_off) = item?;
                let rel_off = (abs_off - fb.body_start) as u32;
                ops.push((op, rel_off));
            }

            // Match `chainOut` block and trailing `regionExit` (needed for `BL` caller loop
            // and `RET` callee fast-return).
            let chain_blk = match_chain_out_block(&ops);
            let reg_exit = chain_blk
                .as_ref()
                .and_then(|cb| match_region_exit(&ops, cb.block_end + 1));

            let emit_ret_fast_return =
                any_bl_native_calls && callee_gets_native_call[ord_j] && pm.fn_has_ret[fi] && chain_blk.is_some();
            let emit_bl_caller_loop = !bl_list.is_empty() && chain_blk.is_some();

            // Detect whether any `tailCallSlot` matches will be rewritten in this function.
            let mut has_rewritable_chain = false;
            if !target_mods.is_empty() || emit_bl_caller_loop {
                let mut k = 0;
                while k < ops.len() {
                    if let Some(m) = match_tail_call_slot(&ops, k) {
                        let mapped_ti = tmap[m.type_index as usize] as usize;
                        if dedup_types
                            .get(mapped_ti)
                            .is_some_and(is_kwemu_entry_type)
                        {
                            has_rewritable_chain = true;
                            break;
                        }
                        k += m.len;
                    } else {
                        k += 1;
                    }
                }
            }

            let mut locals = fb.locals.clone();
            let fn_param_count = pm.types[pm.func_type_indices[fi] as usize].params.len() as u32;
            let mut next_local = fn_param_count + fb.total_locals;
            let tidx_local = if has_rewritable_chain {
                let l = next_local;
                next_local += 1;
                locals.push((1, ValType::I32));
                l
            } else {
                0
            };
            let call_res_local = if emit_bl_caller_loop {
                let l = next_local;
                locals.push((1, ValType::I64));
                l
            } else {
                0
            };

            let mut func = Function::new(locals);
            let mut new_hints: Vec<EncBranchHint> = Vec::new();

            let chain_start_idx = chain_blk.as_ref().map(|c| c.block_start);
            let chain_end_idx = chain_blk.as_ref().map(|c| c.block_end);
            let chain_tail_idx = chain_blk.as_ref().map(|c| c.tail_idx);
            let chain_depth_at_tail = chain_blk.as_ref().map_or(0, |c| c.depth_at_tail);

            // For `RegionV1` callers with `BL` loop: wrap unguarded `regionExit` in `if (l_cur != 0)`.
            let wrap_v1_cur_store = if emit_bl_caller_loop && pm.kind == ModKind::RegionV1 {
                reg_exit.as_ref().and_then(|r| {
                    r.cur_store
                        .as_ref()
                        .filter(|cs| !cs.is_v2_guarded)
                        .map(|cs| (cs.start_idx, cs.end_idx))
                })
            } else {
                None
            };

            if emit_ret_fast_return {
                ret_fast_return_funcs += 1;
            }

            let guard_end_fn = detect_leading_cpu_zero_guard(&ops);
            let pgo_mod_cnt_global = if opts.instrument_pgo_counters
                && fi == pm.entry_func_idx as usize
                && !pm.is_aot_module
                && ord_j < pgo_module_globals.len()
            {
                Some(pgo_module_globals[ord_j])
            } else {
                None
            };
            let pgo_mod_inc_at = if pgo_mod_cnt_global.is_some() {
                Some(guard_end_fn.map_or(0, |ge| ge + 1))
            } else {
                None
            };

            let mut idx = 0usize;
            while idx < ops.len() {
                // Optional exact PGO module-entry counter increment (zero overhead when disabled).
                if Some(idx) == pgo_mod_inc_at
                    && let Some(g_cnt) = pgo_mod_cnt_global
                {
                    func.instruction(&Instruction::GlobalGet(g_cnt));
                    func.instruction(&Instruction::I64Const(1));
                    func.instruction(&Instruction::I64Add);
                    func.instruction(&Instruction::GlobalSet(g_cnt));
                }

                // Before `chainOut`'s `block $leave`:
                // 1. Callee fast-return (`RET` -> native Wasm `return` via Apple M5 Hardware RAS!)
                // 2. Caller `loop $chain_loop` header (for `BL` post-call continuation!)
                if Some(idx) == chain_start_idx {
                    if emit_ret_fast_return {
                        // Fast check: l_npc == $g_leaf_ret_pc (single compare when not in native call!)
                        func.instruction(&Instruction::LocalGet(L_NPC));
                        func.instruction(&Instruction::GlobalGet(g_leaf_ret_pc));
                        func.instruction(&Instruction::I64Eq);
                        func.instruction(&Instruction::If(BlockType::Empty));
                        func.instruction(&Instruction::LocalGet(L_CODE));
                        func.instruction(&Instruction::I64Const(CODE_DONE as i64));
                        func.instruction(&Instruction::I64Eq);
                        func.instruction(&Instruction::If(BlockType::Empty));
                        // Preserve exact `cpu.jit.cur` for multi-member regions before returning.
                        if let Some(ref rx) = reg_exit {
                            if let Some(ref cs) = rx.cur_store {
                                func.instruction(&Instruction::LocalGet(L_CUR));
                                func.instruction(&Instruction::I64Const(0));
                                func.instruction(&Instruction::I64Ne);
                                func.instruction(&Instruction::If(BlockType::Empty));
                                func.instruction(&Instruction::LocalGet(cs.cpu_ptr_local));
                                func.instruction(&Instruction::LocalGet(1));
                                func.instruction(&Instruction::LocalGet(L_CUR));
                                func.instruction(&Instruction::I64Add);
                                func.instruction(&Instruction::I64Store(cs.cur_memarg));
                                func.instruction(&Instruction::End);
                            }
                        }
                        func.instruction(&Instruction::LocalGet(3));
                        func.instruction(&Instruction::I64Const(8));
                        func.instruction(&Instruction::I64Shl);
                        func.instruction(&Instruction::I64Const(CODE_LEAF_RET as i64));
                        func.instruction(&Instruction::I64Or);
                        func.instruction(&Instruction::Return);
                        func.instruction(&Instruction::End);
                        func.instruction(&Instruction::End);
                    }
                    if emit_bl_caller_loop {
                        func.instruction(&Instruction::Loop(BlockType::Empty));
                    }
                }

                // Wrap `RegionV1`'s unguarded `regionExit` in `if (l_cur != 0)` so setting
                // `l_cur = 0` after `call $f_callee` preserves the callee's `cpu.jit.cur` on miss.
                if let Some((cs_start, _)) = wrap_v1_cur_store {
                    if idx == cs_start {
                        func.instruction(&Instruction::LocalGet(L_CUR));
                        func.instruction(&Instruction::I64Const(0));
                        func.instruction(&Instruction::I64Ne);
                        if synth_hints {
                            new_hints.push(EncBranchHint {
                                branch_func_offset: func.byte_len() as u32,
                                branch_hint_value: 1,
                            });
                            branch_hints_synthesized += 1;
                        }
                        func.instruction(&Instruction::If(BlockType::Empty));
                    }
                }

                if has_rewritable_chain {
                    if let Some(m) = match_tail_call_slot(&ops, idx) {
                        let mapped_ti = tmap[m.type_index as usize];
                        if dedup_types
                            .get(mapped_ti as usize)
                            .is_some_and(is_kwemu_entry_type)
                        {
                            // Always extract 16-bit table slot index into scratch `$tidx_local`
                            // so EVERY direct `call` / `return_call` validates `$tidx_local == $g_tidx`!
                            func.instruction(&Instruction::LocalGet(m.lt_local));
                            func.instruction(&Instruction::I64Const(48));
                            func.instruction(&Instruction::I64ShrU);
                            func.instruction(&Instruction::I32WrapI64);
                            func.instruction(&Instruction::LocalSet(tidx_local));

                            // Direct `BL`/`RET` -> Native Wasm `call` (Apple M5 Hardware RAS!).
                            // Single-global depth-1 protocol: `$g_leaf_ret_pc == LEAF_RET_NONE`,
                            // ALWAYS guarded by `$tidx_local == $g_tidx_{callee}` (`[P0-2]`).
                            if emit_bl_caller_loop && Some(idx) == chain_tail_idx {
                                let br_depth_to_loop = chain_depth_at_tail + 2;
                                for bl in bl_list {
                                    // 1. `l_npc == target_pc`
                                    func.instruction(&Instruction::LocalGet(L_NPC));
                                    func.instruction(&Instruction::I64Const(bl.target_pc as i64));
                                    func.instruction(&Instruction::I64Eq);
                                    // 2. Live slot witness guard: `$tidx_local == $g_tidx_{callee}`
                                    func.instruction(&Instruction::LocalGet(tidx_local));
                                    func.instruction(&Instruction::GlobalGet(
                                        bl.callee_ord as u32,
                                    ));
                                    func.instruction(&Instruction::I32Eq);
                                    func.instruction(&Instruction::I32And);
                                    // 3. Depth-1 guard: `$g_leaf_ret_pc == LEAF_RET_NONE` (0 depth counter!)
                                    func.instruction(&Instruction::GlobalGet(g_leaf_ret_pc));
                                    func.instruction(&Instruction::I64Const(LEAF_RET_NONE));
                                    func.instruction(&Instruction::I64Eq);
                                    func.instruction(&Instruction::I32And);
                                    // 4. Optional `x30 == ret_pc` verification when multiple paths or
                                    //    dynamic exits can reach `target_pc` (`[P2-2]`).
                                    if bl.need_x30_check {
                                        let xp = reg_exit.as_ref().unwrap().x_ptr_local;
                                        func.instruction(&Instruction::LocalGet(xp));
                                        func.instruction(&Instruction::I64Load(MemArg {
                                            offset: 240,
                                            align: 3,
                                            target: EncMemArgTarget::Memory(0),
                                            ordering: None,
                                        }));
                                        func.instruction(&Instruction::I64Const(bl.ret_pc as i64));
                                        func.instruction(&Instruction::I64Eq);
                                        func.instruction(&Instruction::I32And);
                                    }

                                    let bl_if_off = func.byte_len() as u32;
                                    if bl_list.len() == 1
                                        && target_mods.len() <= 2
                                        && any_input_branch_hints
                                    {
                                        new_hints.push(EncBranchHint {
                                            branch_func_offset: bl_if_off,
                                            branch_hint_value: 1,
                                        });
                                    }
                                    func.instruction(&Instruction::If(BlockType::Empty));

                                    // Arm `$g_leaf_ret_pc = bl.ret_pc`
                                    func.instruction(&Instruction::I64Const(bl.ret_pc as i64));
                                    func.instruction(&Instruction::GlobalSet(g_leaf_ret_pc));

                                    // Native Wasm `call $f_leaf` -> Apple M5 `BL` (RAS push!)
                                    func.instruction(&Instruction::LocalGet(0));
                                    func.instruction(&Instruction::LocalGet(1));
                                    func.instruction(&Instruction::LocalGet(2));
                                    func.instruction(&Instruction::LocalGet(3));
                                    func.instruction(&Instruction::Call(
                                        entry_func_global[bl.callee_ord],
                                    ));
                                    func.instruction(&Instruction::LocalSet(call_res_local));

                                    // Disarm `$g_leaf_ret_pc = LEAF_RET_NONE` unconditionally!
                                    func.instruction(&Instruction::I64Const(LEAF_RET_NONE));
                                    func.instruction(&Instruction::GlobalSet(g_leaf_ret_pc));

                                    // Abnormal exit check (`code != CODE_LEAF_RET`): unwind cleanly!
                                    func.instruction(&Instruction::LocalGet(call_res_local));
                                    func.instruction(&Instruction::I64Const(0xff));
                                    func.instruction(&Instruction::I64And);
                                    func.instruction(&Instruction::I64Const(CODE_LEAF_RET as i64));
                                    func.instruction(&Instruction::I64Ne);
                                    let abn_if_off = func.byte_len() as u32;
                                    if any_input_branch_hints {
                                        new_hints.push(EncBranchHint {
                                            branch_func_offset: abn_if_off,
                                            branch_hint_value: 0,
                                        });
                                    }
                                    func.instruction(&Instruction::If(BlockType::Empty));
                                    func.instruction(&Instruction::LocalGet(call_res_local));
                                    func.instruction(&Instruction::Return);
                                    func.instruction(&Instruction::End);

                                    // Matched `RET` via Apple M5 Hardware RAS!
                                    // Unpack remaining `l_jl`, set `l_npc = ret_pc`, `l_code = CODE_DONE`,
                                    // clear `l_cur = 0` on region callers, and branch to `$chain_loop`!
                                    func.instruction(&Instruction::LocalGet(call_res_local));
                                    func.instruction(&Instruction::I64Const(8));
                                    func.instruction(&Instruction::I64ShrU);
                                    func.instruction(&Instruction::LocalSet(3));
                                    func.instruction(&Instruction::I64Const(bl.ret_pc as i64));
                                    func.instruction(&Instruction::LocalSet(L_NPC));
                                    func.instruction(&Instruction::I64Const(CODE_DONE as i64));
                                    func.instruction(&Instruction::LocalSet(L_CODE));
                                    if pm.kind == ModKind::RegionV2 || pm.kind == ModKind::RegionV1
                                    {
                                        func.instruction(&Instruction::I64Const(0));
                                        func.instruction(&Instruction::LocalSet(L_CUR));
                                    }
                                    func.instruction(&Instruction::Br(br_depth_to_loop));
                                    func.instruction(&Instruction::End);

                                    bl_native_call_sites += 1;
                                }
                            }

                            // Guarded direct `return_call $f_{tm}` for each matched target module:
                            // ALWAYS verifies `$tidx_local == $g_tidx_{tm}` so `clear_slot()` on
                            // SMC upgrade OR pool clock eviction + recompile falls back cleanly!
                            for (t_pos, &(tm, tw)) in target_mods_weighted.iter().enumerate() {
                                func.instruction(&Instruction::LocalGet(tidx_local));
                                func.instruction(&Instruction::GlobalGet(tm as u32));
                                func.instruction(&Instruction::I32Eq);
                                if target_ro_unique_pc.contains_key(&tm) {
                                    ro_pc_direct_calls += 1;
                                }
                                direct_call_guards += 1;
                                let if_off = func.byte_len() as u32;
                                // Hint LIKELY (1) on single-target sites OR when PGO shows the
                                // first target strictly dominates; hint UNLIKELY (0) on cold
                                // trailing guards so Cranelift keeps hot paths straight-line!
                                if target_mods_weighted.len() == 1 && any_input_branch_hints {
                                    new_hints.push(EncBranchHint {
                                        branch_func_offset: if_off,
                                        branch_hint_value: 1,
                                    });
                                } else if synth_hints && target_mods_weighted.len() > 1 {
                                    if t_pos == 0 && total_target_w > 0.0 && tw >= 0.65 * total_target_w {
                                        new_hints.push(EncBranchHint {
                                            branch_func_offset: if_off,
                                            branch_hint_value: 1,
                                        });
                                        branch_hints_synthesized += 1;
                                    } else if t_pos > 0 && total_target_w > 0.0 && tw <= 0.15 * total_target_w {
                                        new_hints.push(EncBranchHint {
                                            branch_func_offset: if_off,
                                            branch_hint_value: 0,
                                        });
                                        branch_hints_synthesized += 1;
                                    }
                                }
                                func.instruction(&Instruction::If(BlockType::Empty));
                                // Optional exact PGO edge counter increment (when instrumenting).
                                if opts.instrument_pgo_counters && pgo_edge_map.len() < 2048 {
                                    let dst_pc = per_fn_target_pcs[fi]
                                        .get(&tm)
                                        .and_then(|s| s.iter().copied().min())
                                        .unwrap_or_else(|| {
                                            parsed_all[plan.order[tm]].fn_meta.entry_pc
                                        });
                                    let eid = pgo_edge_map.len();
                                    let g_idx = next_pgo_global;
                                    next_pgo_global += 1;
                                    global_sec.global(
                                        GlobalType {
                                            val_type: ValType::I64,
                                            mutable: true,
                                            shared: false,
                                        },
                                        &ConstExpr::i64_const(0),
                                    );
                                    let g_name = format!("pgo_e{eid}");
                                    used_export_names.insert(g_name.clone());
                                    export_sec.export(&g_name, ExportKind::Global, g_idx);
                                    pgo_edge_map.push((g_name, src_pc, dst_pc));
                                    func.instruction(&Instruction::GlobalGet(g_idx));
                                    func.instruction(&Instruction::I64Const(1));
                                    func.instruction(&Instruction::I64Add);
                                    func.instruction(&Instruction::GlobalSet(g_idx));
                                }
                                func.instruction(&Instruction::LocalGet(0));
                                func.instruction(&Instruction::LocalGet(1));
                                func.instruction(&Instruction::LocalGet(2));
                                func.instruction(&Instruction::LocalGet(3));
                                func.instruction(&Instruction::ReturnCall(entry_func_global[tm]));
                                func.instruction(&Instruction::End);
                            }

                            // Always emit `return_call_indirect` fallback (handles unloaded,
                            // clock-evicted/recompiled, SMC-upgraded, or dynamic targets safely!).
                            func.instruction(&Instruction::LocalGet(0));
                            func.instruction(&Instruction::LocalGet(1));
                            func.instruction(&Instruction::LocalGet(2));
                            func.instruction(&Instruction::LocalGet(3));
                            func.instruction(&Instruction::LocalGet(tidx_local));
                            if !m.has_i32_wrap {
                                func.instruction(&Instruction::I64ExtendI32U);
                            }
                            func.instruction(&Instruction::ReturnCallIndirect {
                                type_index: mapped_ti,
                                table_index: 0,
                            });

                            rewritten_chain_sites += 1;
                            idx += m.len;
                            continue;
                        }
                    }
                }

                let (ref op, old_rel_off) = ops[idx];
                let new_rel_off = func.byte_len() as u32;
                let mut pushed_hint = false;
                if let Some(map) = old_fn_hints {
                    if let Some(&taken) = map.get(&old_rel_off) {
                        new_hints.push(EncBranchHint {
                            branch_func_offset: new_rel_off,
                            branch_hint_value: if taken { 1 } else { 0 },
                        });
                        pushed_hint = true;
                    }
                }
                if !pushed_hint && synth_hints && idx == 2 && guard_end_fn.is_some() {
                    new_hints.push(EncBranchHint {
                        branch_func_offset: new_rel_off,
                        branch_hint_value: 0,
                    });
                    branch_hints_synthesized += 1;
                }
                let enc_inst = reencoder
                    .instruction(op.clone())
                    .map_err(|e| wasmtime::format_err!("reencode instruction error: {e}"))?;
                func.instruction(&enc_inst);

                // Close `loop $chain_loop` right after `block $leave`'s closing `end`.
                if emit_bl_caller_loop && Some(idx) == chain_end_idx {
                    func.instruction(&Instruction::End);
                }

                idx += 1;

                // Close `if (l_cur != 0)` right after `RegionV1`'s unguarded `regionExit`.
                if let Some((_, cs_end)) = wrap_v1_cur_store {
                    if idx == cs_end {
                        func.instruction(&Instruction::End);
                    }
                }
            }

            if !new_hints.is_empty() {
                branch_hints_out += new_hints.len();
                branch_hints_sec.function_hints(global_func_idx, new_hints);
            }
            code_sec.function(&func);
        }
    }

    // Step 5b: Emit unified stitched functions `$fn_merged_{group_id}` in ascending func index order.
    if !reassembly.groups.is_empty() {
        let emit_ctx = StitchedEmitContext {
            parsed_all: &parsed_all,
            plan: &plan,
            orig_to_ordered: &orig_to_ordered,
            per_ord_type_map: &per_ord_type_map,
            dedup_types: &dedup_types,
            func_base: &func_base,
            global_base: &global_base,
            table_base: &table_base,
            entry_func_global: &entry_func_global,
            ord_to_stitched: &reassembly.ord_to_stitched,
            opts,
            has_memory,
            is_mem32,
            has_table,
            any_input_branch_hints,
        };
        for group in &reassembly.groups {
            let global_func_idx = stitched_fn_base + (group.group_id as u32);
            let emitted = emit_stitched_fn_group(group, &emit_ctx)?;
            rewritten_chain_sites += emitted.rewritten_chain_sites;
            direct_call_guards += emitted.direct_call_guards;
            intra_fn_hops_eliminated += emitted.intra_fn_hops_eliminated;
            branch_hints_synthesized += emitted.branch_hints_synthesized;
            if !emitted.hints.is_empty() {
                branch_hints_out += emitted.hints.len();
                branch_hints_sec.function_hints(global_func_idx, emitted.hints);
            }
            reg_ctx.stitched_funcs.insert(global_func_idx, emitted.meta);
            code_sec.function(&emitted.func);
        }
    }

    let mut module = EncModule::new();
    module.section(&type_sec);
    if !import_sec.is_empty() {
        module.section(&import_sec);
    }
    module.section(&func_sec);
    if !table_sec.is_empty() {
        module.section(&table_sec);
    }
    module.section(&global_sec);
    module.section(&export_sec);
    if !elem_sec.is_empty() {
        module.section(&elem_sec);
    }
    if !branch_hints_sec.is_empty() {
        module.section(&branch_hints_sec);
    }
    module.section(&code_sec);

    let mut super_wasm = module.finish();
    let mut reg_abi_stats = RegAbiPromoStats::default();
    let use_adaptive_reg_abi = opts.adaptive_reg_abi || get_reg_abi_adaptive();
    let effective_max_k = if reg_abi_k == 0 {
        0
    } else if use_adaptive_reg_abi {
        reg_abi_k.max(MAX_SUPER_REG_ABI_K).min(MAX_SUPER_REG_ABI_K)
    } else {
        reg_abi_k.min(MAX_SUPER_REG_ABI_K)
    };
    if effective_max_k > 0
        && opts.direct_calls
        && !opts.instrument_pgo_counters
        && let Some(mem0_ty) = canon_mem0
    {
        if let Some((promoted_wasm, pstats)) = promote_super_module_reg_abi(
            &super_wasm,
            mem0_ty,
            guest_va_ty,
            table_ty,
            effective_max_k,
            use_adaptive_reg_abi,
            opts.synthesize_branch_hints,
            &reg_ctx,
        )? {
            super_wasm = promoted_wasm;
            branch_hints_out = pstats.branch_hints_out;
            branch_hints_synthesized += pstats.branch_hints_synthesized;
            total_functions = pstats.total_functions as u32;
            reg_abi_stats = pstats;
        }
    }
    let link_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let pgo_profile_edges = opts
        .pgo_profile
        .as_ref()
        .map_or(0, |p| p.edge_counts.len() + p.module_hits.len());
    let pgo_exact_counters = opts
        .pgo_profile
        .as_ref()
        .is_some_and(|p| p.exact_counters);

    let stats = SuperLinkStats {
        input_modules: inputs.len(),
        unique_modules: unique_inputs.len(),
        merged_modules: n,
        skipped_incompatible,
        total_functions: total_functions as usize,
        types_raw,
        types_dedup: dedup_types.len() + reg_abi_stats.added_types,
        branch_hints_in,
        branch_hints_out,
        branch_hints_synthesized,
        reg_abi_adaptive: use_adaptive_reg_abi,
        pgo_profile_edges,
        pgo_exact_counters,
        scc_count: plan.scc_count,
        multi_node_sccs: plan.multi_node_sccs,
        const_exit_sites: plan.const_exit_sites,
        resolved_edges: plan.resolved_edges,
        rewritten_chain_sites,
        direct_call_guards,
        ro_sealed_modules,
        ro_uncond_return_calls,
        ro_pc_direct_calls,
        bl_native_call_sites,
        ret_fast_return_funcs,
        reg_abi_k: reg_abi_stats.slots.len(),
        reg_abi_slots: reg_abi_stats.slots,
        reg_abi_pro_loads_elim: reg_abi_stats.pro_loads_elim,
        reg_abi_epi_stores_elim: reg_abi_stats.epi_stores_elim,
        reg_abi_direct_calls_promoted: reg_abi_stats.direct_calls_promoted,
        reg_abi_bl_calls_promoted: reg_abi_stats.bl_calls_promoted,
        reg_abi_indirect_tramps: reg_abi_stats.indirect_tramps,
        reg_abi_call_refs: reg_abi_stats.call_refs,
        naive_mean_span_bytes: plan.naive_metrics.mean_span_bytes,
        pgo_mean_span_bytes: plan.pgo_metrics.mean_span_bytes,
        naive_within_64k_pct: plan.naive_metrics.within_64k_pct,
        pgo_within_64k_pct: plan.pgo_metrics.within_64k_pct,
        naive_adjacent_edges: plan.naive_metrics.adjacent_edges,
        pgo_adjacent_edges: plan.pgo_metrics.adjacent_edges,
        raw_wasm_bytes,
        super_wasm_bytes: super_wasm.len(),
        link_ms,
        fn_groups_detected: reassembly.fn_groups_detected,
        fragments_reassembled: reassembly.fragments_reassembled,
        functions_stitched: reassembly.functions_stitched,
        hot_cold_outlined_fns: reassembly.hot_cold_outlined_fns,
        intra_fn_hops_eliminated,
        aot_seeded_modules,
    };

    Ok(SuperLinkOutput {
        super_wasm,
        ordered_hashes,
        is_mem32,
        has_guest_va,
        has_table,
        aot_func_exports,
        aot_global_exports,
        pgo_edge_map,
        pgo_module_map,
        pgo_instrumented: opts.instrument_pgo_counters,
        stats,
    })
}

// ---- Multi-Value / Register-Passing ABI Super-Module Promoter ----------------

#[derive(Debug, Clone, Default)]
struct RegAbiPromoStats {
    slots: Vec<u8>,
    pro_loads_elim: usize,
    epi_stores_elim: usize,
    direct_calls_promoted: usize,
    bl_calls_promoted: usize,
    indirect_tramps: usize,
    call_refs: usize,
    added_types: usize,
    total_functions: usize,
    branch_hints_out: usize,
    branch_hints_synthesized: usize,
}

#[derive(Debug, Clone, Copy)]
struct RegAccessSite {
    slot: u8,
    local_idx: u32,
    op_start_idx: usize,
}

struct RegAbiFuncInfo {
    is_v2_dispatcher: bool,
    dispatch_targets: Vec<u32>,
    x_ptr_local: Option<u32>,
    cpu_zero_guard_range: Option<(usize, usize)>,
    can_strip_cpu_zero_guard: bool,
    has_cpu_zero_guard: bool,
    has_loop: bool,
    call_indirect_count: usize,
    rci_count: usize,
    prologue_loads: Vec<RegAccessSite>,
    epilogue_stores: Vec<RegAccessSite>,
    /// `slot -> bound_local` (consistent across prologue & epilogue)
    bound_locals: [Option<u32>; 32],
    /// `(local_get_xp_idx, i64_load_240_idx)` for `BL` `need_x30_check`
    x30_guard_loads: Vec<(usize, usize)>,
    /// Direct internal call edges (`ReturnCall` / `Call` outside `cpu == 0` guard)
    direct_callees: Vec<u32>,
    /// Any GPR slots accessed via `x_ptr` in an unsafe/non-local-bound pattern
    disqualified_mask: u32,
}

/// Return `(is_load, is_store, mem_idx, offset, width_bytes)` for any memory load/store operator.
fn classify_mem_op(op: &Operator<'_>) -> Option<(bool, bool, u32, u64, u64)> {
    let mem_idx = |ma: &wasmparser::MemArg| match ma.target {
        ParseMemArgTarget::Memory(m) => m,
        _ => u32::MAX,
    };
    match op {
        Operator::I32Load8S { memarg }
        | Operator::I32Load8U { memarg }
        | Operator::I64Load8S { memarg }
        | Operator::I64Load8U { memarg } => Some((true, false, mem_idx(memarg), memarg.offset, 1)),
        Operator::I32Load16S { memarg }
        | Operator::I32Load16U { memarg }
        | Operator::I64Load16S { memarg }
        | Operator::I64Load16U { memarg } => Some((true, false, mem_idx(memarg), memarg.offset, 2)),
        Operator::I32Load { memarg }
        | Operator::F32Load { memarg }
        | Operator::I64Load32S { memarg }
        | Operator::I64Load32U { memarg } => Some((true, false, mem_idx(memarg), memarg.offset, 4)),
        Operator::I64Load { memarg } | Operator::F64Load { memarg } => {
            Some((true, false, mem_idx(memarg), memarg.offset, 8))
        }
        Operator::V128Load { memarg }
        | Operator::V128Load8x8S { memarg }
        | Operator::V128Load8x8U { memarg }
        | Operator::V128Load16x4S { memarg }
        | Operator::V128Load16x4U { memarg }
        | Operator::V128Load32x2S { memarg }
        | Operator::V128Load32x2U { memarg }
        | Operator::V128Load8Splat { memarg }
        | Operator::V128Load16Splat { memarg }
        | Operator::V128Load32Splat { memarg }
        | Operator::V128Load64Splat { memarg }
        | Operator::V128Load32Zero { memarg }
        | Operator::V128Load64Zero { memarg }
        | Operator::V128Load8Lane { memarg, .. }
        | Operator::V128Load16Lane { memarg, .. }
        | Operator::V128Load32Lane { memarg, .. }
        | Operator::V128Load64Lane { memarg, .. } => {
            Some((true, false, mem_idx(memarg), memarg.offset, 16))
        }
        Operator::I32Store8 { memarg } | Operator::I64Store8 { memarg } => {
            Some((false, true, mem_idx(memarg), memarg.offset, 1))
        }
        Operator::I32Store16 { memarg } | Operator::I64Store16 { memarg } => {
            Some((false, true, mem_idx(memarg), memarg.offset, 2))
        }
        Operator::I32Store { memarg }
        | Operator::F32Store { memarg }
        | Operator::I64Store32 { memarg } => Some((false, true, mem_idx(memarg), memarg.offset, 4)),
        Operator::I64Store { memarg } | Operator::F64Store { memarg } => {
            Some((false, true, mem_idx(memarg), memarg.offset, 8))
        }
        Operator::V128Store { memarg }
        | Operator::V128Store8Lane { memarg, .. }
        | Operator::V128Store16Lane { memarg, .. }
        | Operator::V128Store32Lane { memarg, .. }
        | Operator::V128Store64Lane { memarg, .. } => {
            Some((false, true, mem_idx(memarg), memarg.offset, 16))
        }
        _ => None,
    }
}

fn overlapping_gpr_mask(offset: u64, width: u64) -> u32 {
    if offset >= 256 || width == 0 {
        return 0;
    }
    let end = offset.saturating_add(width).min(256);
    let first = (offset / 8) as u32;
    let last = ((end - 1) / 8) as u32;
    let mut mask = 0u32;
    for s in first..=last.min(31) {
        mask |= 1u32 << s;
    }
    mask
}

/// Approximate operand stack `(pops, pushes)` for straight-line Wasm operators inside
/// a `LocalGet(xp) ... <store>` expression scan. Returns `None` on control-flow ops.
fn expr_stack_delta(op: &Operator<'_>) -> Option<(usize, usize)> {
    match op {
        Operator::Nop => Some((0, 0)),
        Operator::LocalGet { .. }
        | Operator::GlobalGet { .. }
        | Operator::I32Const { .. }
        | Operator::I64Const { .. }
        | Operator::F32Const { .. }
        | Operator::F64Const { .. }
        | Operator::V128Const { .. }
        | Operator::MemorySize { .. }
        | Operator::RefNull { .. }
        | Operator::RefFunc { .. } => Some((0, 1)),
        Operator::LocalSet { .. } | Operator::GlobalSet { .. } | Operator::Drop => Some((1, 0)),
        Operator::LocalTee { .. } => Some((1, 1)),
        Operator::Select | Operator::TypedSelect { .. } => Some((3, 1)),
        Operator::I64Add128 | Operator::I64Sub128 => Some((4, 2)),
        Operator::I64MulWideS | Operator::I64MulWideU => Some((2, 2)),
        Operator::V128Bitselect
        | Operator::F32x4RelaxedMadd
        | Operator::F32x4RelaxedNmadd
        | Operator::F64x2RelaxedMadd
        | Operator::F64x2RelaxedNmadd
        | Operator::I8x16RelaxedLaneselect
        | Operator::I16x8RelaxedLaneselect
        | Operator::I32x4RelaxedLaneselect
        | Operator::I64x2RelaxedLaneselect
        | Operator::I32x4RelaxedDotI8x16I7x16AddS => Some((3, 1)),
        Operator::MemoryCopy { .. }
        | Operator::MemoryFill { .. }
        | Operator::TableCopy { .. }
        | Operator::TableFill { .. } => Some((3, 0)),
        Operator::Block { .. }
        | Operator::Loop { .. }
        | Operator::If { .. }
        | Operator::Else
        | Operator::End
        | Operator::Br { .. }
        | Operator::BrIf { .. }
        | Operator::BrTable { .. }
        | Operator::Return
        | Operator::Unreachable
        | Operator::Call { .. }
        | Operator::CallIndirect { .. }
        | Operator::ReturnCall { .. }
        | Operator::ReturnCallIndirect { .. } => None,
        _ => {
            if let Some((is_load, is_store, _, _, _)) = classify_mem_op(op) {
                if is_load {
                    return Some((1, 1));
                }
                if is_store {
                    return Some((2, 0));
                }
            }
            // Unary vs binary scalar/SIMD ops
            match op {
                Operator::I32Eqz
                | Operator::I64Eqz
                | Operator::I32Clz
                | Operator::I32Ctz
                | Operator::I32Popcnt
                | Operator::I64Clz
                | Operator::I64Ctz
                | Operator::I64Popcnt
                | Operator::I32WrapI64
                | Operator::I64ExtendI32S
                | Operator::I64ExtendI32U
                | Operator::I32Extend8S
                | Operator::I32Extend16S
                | Operator::I64Extend8S
                | Operator::I64Extend16S
                | Operator::I64Extend32S
                | Operator::F32Abs
                | Operator::F32Neg
                | Operator::F32Ceil
                | Operator::F32Floor
                | Operator::F32Trunc
                | Operator::F32Nearest
                | Operator::F32Sqrt
                | Operator::F64Abs
                | Operator::F64Neg
                | Operator::F64Ceil
                | Operator::F64Floor
                | Operator::F64Trunc
                | Operator::F64Nearest
                | Operator::F64Sqrt
                | Operator::I32TruncF32S
                | Operator::I32TruncF32U
                | Operator::I32TruncF64S
                | Operator::I32TruncF64U
                | Operator::I64TruncF32S
                | Operator::I64TruncF32U
                | Operator::I64TruncF64S
                | Operator::I64TruncF64U
                | Operator::I32TruncSatF32S
                | Operator::I32TruncSatF32U
                | Operator::I32TruncSatF64S
                | Operator::I32TruncSatF64U
                | Operator::I64TruncSatF32S
                | Operator::I64TruncSatF32U
                | Operator::I64TruncSatF64S
                | Operator::I64TruncSatF64U
                | Operator::F32ConvertI32S
                | Operator::F32ConvertI32U
                | Operator::F32ConvertI64S
                | Operator::F32ConvertI64U
                | Operator::F32DemoteF64
                | Operator::F64ConvertI32S
                | Operator::F64ConvertI32U
                | Operator::F64ConvertI64S
                | Operator::F64ConvertI64U
                | Operator::F64PromoteF32
                | Operator::I32ReinterpretF32
                | Operator::I64ReinterpretF64
                | Operator::F32ReinterpretI32
                | Operator::F64ReinterpretI64
                | Operator::RefIsNull
                | Operator::TableGet { .. }
                | Operator::MemoryGrow { .. }
                | Operator::V128Not
                | Operator::V128AnyTrue
                | Operator::I8x16Splat
                | Operator::I16x8Splat
                | Operator::I32x4Splat
                | Operator::I64x2Splat
                | Operator::F32x4Splat
                | Operator::F64x2Splat
                | Operator::I8x16ExtractLaneS { .. }
                | Operator::I8x16ExtractLaneU { .. }
                | Operator::I16x8ExtractLaneS { .. }
                | Operator::I16x8ExtractLaneU { .. }
                | Operator::I32x4ExtractLane { .. }
                | Operator::I64x2ExtractLane { .. }
                | Operator::F32x4ExtractLane { .. }
                | Operator::F64x2ExtractLane { .. }
                | Operator::I8x16Abs
                | Operator::I8x16Neg
                | Operator::I8x16Popcnt
                | Operator::I8x16AllTrue
                | Operator::I8x16Bitmask
                | Operator::I16x8Abs
                | Operator::I16x8Neg
                | Operator::I16x8AllTrue
                | Operator::I16x8Bitmask
                | Operator::I32x4Abs
                | Operator::I32x4Neg
                | Operator::I32x4AllTrue
                | Operator::I32x4Bitmask
                | Operator::I64x2Abs
                | Operator::I64x2Neg
                | Operator::I64x2AllTrue
                | Operator::I64x2Bitmask
                | Operator::F32x4Abs
                | Operator::F32x4Neg
                | Operator::F32x4Sqrt
                | Operator::F32x4Ceil
                | Operator::F32x4Floor
                | Operator::F32x4Trunc
                | Operator::F32x4Nearest
                | Operator::F64x2Abs
                | Operator::F64x2Neg
                | Operator::F64x2Sqrt
                | Operator::F64x2Ceil
                | Operator::F64x2Floor
                | Operator::F64x2Trunc
                | Operator::F64x2Nearest
                | Operator::I16x8ExtendLowI8x16S
                | Operator::I16x8ExtendHighI8x16S
                | Operator::I16x8ExtendLowI8x16U
                | Operator::I16x8ExtendHighI8x16U
                | Operator::I32x4ExtendLowI16x8S
                | Operator::I32x4ExtendHighI16x8S
                | Operator::I32x4ExtendLowI16x8U
                | Operator::I32x4ExtendHighI16x8U
                | Operator::I64x2ExtendLowI32x4S
                | Operator::I64x2ExtendHighI32x4S
                | Operator::I64x2ExtendLowI32x4U
                | Operator::I64x2ExtendHighI32x4U
                | Operator::I32x4TruncSatF32x4S
                | Operator::I32x4TruncSatF32x4U
                | Operator::F32x4ConvertI32x4S
                | Operator::F32x4ConvertI32x4U
                | Operator::I32x4TruncSatF64x2SZero
                | Operator::I32x4TruncSatF64x2UZero
                | Operator::F64x2ConvertLowI32x4S
                | Operator::F64x2ConvertLowI32x4U
                | Operator::F32x4DemoteF64x2Zero
                | Operator::F64x2PromoteLowF32x4
                | Operator::I16x8ExtAddPairwiseI8x16S
                | Operator::I16x8ExtAddPairwiseI8x16U
                | Operator::I32x4ExtAddPairwiseI16x8S
                | Operator::I32x4ExtAddPairwiseI16x8U => Some((1, 1)),
                _ => Some((2, 1)),
            }
        }
    }
}

fn analyze_reg_abi_func(
    ops: &[(Operator<'_>, u32)],
    total_declared_locals: u32,
    is_mem32: bool,
) -> RegAbiFuncInfo {
    let mut info = RegAbiFuncInfo {
        is_v2_dispatcher: false,
        dispatch_targets: Vec::new(),
        x_ptr_local: if is_mem32 { None } else { Some(0) },
        cpu_zero_guard_range: None,
        can_strip_cpu_zero_guard: false,
        has_cpu_zero_guard: false,
        has_loop: false,
        call_indirect_count: 0,
        rci_count: 0,
        prologue_loads: Vec::new(),
        epilogue_stores: Vec::new(),
        bound_locals: [None; 32],
        x30_guard_loads: Vec::new(),
        direct_callees: Vec::new(),
        disqualified_mask: 0,
    };

    // Compute structured control depth per operator.
    let mut depths = vec![0i32; ops.len()];
    let mut d = 0i32;
    for (i, (op, _)) in ops.iter().enumerate() {
        match op {
            Operator::Block { .. } | Operator::Loop { .. } | Operator::If { .. } => {
                depths[i] = d;
                d += 1;
            }
            Operator::Else => {
                depths[i] = (d - 1).max(0);
            }
            Operator::End => {
                d = (d - 1).max(0);
                depths[i] = d;
            }
            _ => {
                depths[i] = d;
            }
        }
    }

    // Detect leading `if (cpu == 0) { ... return 0; }` warmup guard at ops[0..].
    if ops.len() >= 6
        && matches!(ops[0].0, Operator::LocalGet { local_index: 1 })
        && matches!(ops[1].0, Operator::I64Eqz)
        && matches!(
            ops[2].0,
            Operator::If {
                blockty: wasmparser::BlockType::Empty
            }
        )
    {
        if let Some(end_idx) = (3..ops.len()).find(|&j| {
            matches!(ops[j].0, Operator::End) && depths[j] == 0
        }) {
            info.cpu_zero_guard_range = Some((0, end_idx));
            info.has_cpu_zero_guard = true;
            if end_idx == 5
                && matches!(ops[3].0, Operator::I64Const { value: 0 })
                && matches!(ops[4].0, Operator::Return)
            {
                info.can_strip_cpu_zero_guard = true;
            }
        }
    }

    // Detect `RegionV2` dispatcher (`0` declared locals, `br_table`, `return_call`).
    let has_br_table = ops.iter().any(|(o, _)| matches!(o, Operator::BrTable { .. }));
    let has_return_call = ops
        .iter()
        .any(|(o, _)| matches!(o, Operator::ReturnCall { .. }));
    if total_declared_locals == 0 && has_br_table && has_return_call {
        info.is_v2_dispatcher = true;
        let mut seen = HashSet::new();
        for (o, _) in ops {
            if let Operator::ReturnCall { function_index } = *o {
                if seen.insert(function_index) {
                    info.dispatch_targets.push(function_index);
                }
            }
        }
        return info;
    }

    // Detect `x_ptr_local` (`l_x32`) in mem32 workers.
    let mut cpu_ptr_local = if is_mem32 { None } else { Some(1u32) };
    let mut irq_ptr_local = if is_mem32 { None } else { Some(2u32) };
    if is_mem32 {
        let limit = ops.len().min(45);
        for i in 0..limit.saturating_sub(2) {
            if let (
                Operator::LocalGet { local_index: src },
                Operator::I32WrapI64,
                Operator::LocalSet { local_index: dst },
            ) = (&ops[i].0, &ops[i + 1].0, &ops[i + 2].0)
            {
                match *src {
                    0 if info.x_ptr_local.is_none() => info.x_ptr_local = Some(*dst),
                    1 if cpu_ptr_local.is_none() => cpu_ptr_local = Some(*dst),
                    2 if irq_ptr_local.is_none() => irq_ptr_local = Some(*dst),
                    _ => {}
                }
            }
        }
    }

    // Collect direct internal call edges & boundary cost metrics (outside `cpu == 0` guard).
    let guard_end = info.cpu_zero_guard_range.map_or(0, |(_, e)| e + 1);
    for (i, (o, _)) in ops.iter().enumerate() {
        if i < guard_end {
            continue;
        }
        match *o {
            Operator::ReturnCall { function_index } | Operator::Call { function_index } => {
                info.direct_callees.push(function_index);
            }
            Operator::CallIndirect { .. } => {
                info.call_indirect_count += 1;
            }
            Operator::ReturnCallIndirect { .. } => {
                info.rci_count += 1;
            }
            Operator::Loop { .. } => {
                info.has_loop = true;
            }
            _ => {}
        }
    }

    let Some(xp) = info.x_ptr_local else {
        // Without a dedicated `l_x32` local in mem32 mode, any direct `mem0` load/store
        // touching offsets `0..256` (e.g. inline `local.get 0; i32.wrap_i64; i64.load/store`)
        // must disqualify those GPR slots so Reg-ABI never serves stale memory or overwrites them.
        for (op, _) in ops {
            if let Some((is_l, is_s, m, off, w)) = classify_mem_op(op) {
                if (is_l || is_s) && m == 0 && off < 256 {
                    info.disqualified_mask |= overlapping_gpr_mask(off, w);
                }
            }
        }
        return info;
    };

    // Locate main outer `block` (depth 0 -> 1) after any leading `cpu == 0` guard.
    let mut main_block_start: Option<usize> = None;
    let mut main_block_end: Option<usize> = None;
    for i in guard_end..ops.len() {
        if depths[i] == 0 && matches!(ops[i].0, Operator::Block { .. }) {
            if let Some(end_idx) = ((i + 1)..ops.len())
                .find(|&j| depths[j] == 0 && matches!(ops[j].0, Operator::End))
            {
                main_block_start = Some(i);
                main_block_end = Some(end_idx);
            }
            break;
        }
    }

    // Verify `main_block_start` is a genuine body block (not `chainOut`'s `block $leave`).
    // In `chainOut`, `block $leave` begins with `local.get 5; i64.const 64; i64.sub; i64.const 2; i64.ge_u; br_if 0`.
    if let Some(ms) = main_block_start {
        if ms + 6 < ops.len()
            && matches!(
                (
                    &ops[ms + 1].0,
                    &ops[ms + 2].0,
                    &ops[ms + 3].0,
                    &ops[ms + 4].0,
                    &ops[ms + 5].0,
                    &ops[ms + 6].0,
                ),
                (
                    Operator::LocalGet { local_index: L_CODE },
                    Operator::I64Const { value: 64 },
                    Operator::I64Sub,
                    Operator::I64Const { value: 2 },
                    Operator::I64GeU,
                    Operator::BrIf { relative_depth: 0 },
                )
            )
        {
            main_block_start = None;
            main_block_end = None;
        }
    }

    let (Some(ms), Some(me)) = (main_block_start, main_block_end) else {
        // Without a canonical body `block ... end`, treat all `x_ptr` GPR accesses as unsafe.
        for (i, (op, _)) in ops.iter().enumerate() {
            if let Some((is_l, is_s, m, off, w)) = classify_mem_op(op) {
                if (is_l || is_s) && m == 0 && off < 256 {
                    // Conservatively check if xp was used nearby
                    let back = i.saturating_sub(6);
                    if (back..i)
                        .any(|j| matches!(ops[j].0, Operator::LocalGet { local_index } if local_index == xp))
                    {
                        info.disqualified_mask |= overlapping_gpr_mask(off, w);
                    }
                }
            }
        }
        return info;
    };

    // Scan depth-0 prologue loads (`guard_end .. ms`).
    let mut seen_pro_slot = 0u32;
    let mut i = guard_end;
    while i + 2 < ms {
        if depths[i] == 0 && depths[i + 1] == 0 && depths[i + 2] == 0 {
            if let (
                Operator::LocalGet { local_index: base },
                Operator::I64Load { memarg },
                Operator::LocalSet { local_index: dst },
            ) = (&ops[i].0, &ops[i + 1].0, &ops[i + 2].0)
            {
                if *base == xp
                    && memarg.target == ParseMemArgTarget::Memory(0)
                    && memarg.offset <= 248
                    && (memarg.offset & 7) == 0
                {
                    let slot = (memarg.offset >> 3) as u8;
                    let bit = 1u32 << slot;
                    if (seen_pro_slot & bit) != 0 {
                        info.disqualified_mask |= bit;
                    } else {
                        seen_pro_slot |= bit;
                        info.prologue_loads.push(RegAccessSite {
                            slot,
                            local_idx: *dst,
                            op_start_idx: i,
                        });
                        info.bound_locals[slot as usize] = Some(*dst);
                    }
                    i += 3;
                    continue;
                }
            }
        }
        i += 1;
    }

    // Find end of epilogue (`me + 1 .. epilogue_end`).
    let mut epilogue_end = ops.len();
    for j in (me + 1)..ops.len() {
        if depths[j] == 0 && matches!(ops[j].0, Operator::Block { .. } | Operator::Loop { .. }) {
            epilogue_end = j;
            break;
        }
        if depths[j] == 0
            && j + 2 < ops.len()
            && matches!(ops[j].0, Operator::LocalGet { local_index: L_CODE })
            && matches!(ops[j + 1].0, Operator::I64Const { value: 70 })
            && matches!(ops[j + 2].0, Operator::I64Eq)
        {
            epilogue_end = j;
            break;
        }
        if depths[j] == 0
            && j + 2 < ops.len()
            && matches!(ops[j].0, Operator::LocalGet { local_index } if local_index == xp)
            && matches!(ops[j + 1].0, Operator::LocalGet { local_index: L_NPC })
            && matches!(
                ops[j + 2].0,
                Operator::I64Store { memarg }
                if memarg.target == ParseMemArgTarget::Memory(0) && memarg.offset == 256
            )
        {
            epilogue_end = j;
            break;
        }
    }

    // Scan depth-0 epilogue stores (`me + 1 .. epilogue_end`).
    let mut seen_epi_slot = 0u32;
    let mut j = me + 1;
    while j + 2 < epilogue_end {
        if depths[j] == 0 && depths[j + 1] == 0 && depths[j + 2] == 0 {
            if let (
                Operator::LocalGet { local_index: base },
                Operator::LocalGet { local_index: src },
                Operator::I64Store { memarg },
            ) = (&ops[j].0, &ops[j + 1].0, &ops[j + 2].0)
            {
                if *base == xp
                    && memarg.target == ParseMemArgTarget::Memory(0)
                    && memarg.offset <= 248
                    && (memarg.offset & 7) == 0
                {
                    let slot = (memarg.offset >> 3) as u8;
                    let bit = 1u32 << slot;
                    if (seen_epi_slot & bit) != 0 {
                        info.disqualified_mask |= bit;
                    } else {
                        seen_epi_slot |= bit;
                        if let Some(prev_l) = info.bound_locals[slot as usize] {
                            if prev_l != *src {
                                info.disqualified_mask |= bit;
                            }
                        } else {
                            info.bound_locals[slot as usize] = Some(*src);
                        }
                        info.epilogue_stores.push(RegAccessSite {
                            slot,
                            local_idx: *src,
                            op_start_idx: j,
                        });
                    }
                    j += 3;
                    continue;
                }
            }
        }
        j += 1;
    }

    // Collect locals referenced after `epilogue_end` (e.g. `l_npc`, `l_code`, `l_cur`, `lt`,
    // `l_cpu32`) so compact Wave 16 `locals.zig` GPR allocation (which can place a genuine GPR
    // in local 9 when `l_cur` is compacted/moved!) is never spuriously disqualified!
    let mut post_epilogue_locals: HashSet<u32> = HashSet::new();
    for (op, _) in &ops[epilogue_end..] {
        match *op {
            Operator::LocalGet { local_index }
            | Operator::LocalSet { local_index }
            | Operator::LocalTee { local_index } => {
                post_epilogue_locals.insert(local_index);
            }
            _ => {}
        }
    }

    // Validate bound local uniqueness & non-collision with core/pointer/post-epilogue locals.
    let mut local_to_slot: HashMap<u32, u8> = HashMap::new();
    for slot in 0..32usize {
        if let Some(l) = info.bound_locals[slot] {
            let bit = 1u32 << slot;
            if l <= 3
                || l == L_NPC
                || l == L_CODE
                || post_epilogue_locals.contains(&l)
                || Some(l) == info.x_ptr_local
                || Some(l) == cpu_ptr_local
                || Some(l) == irq_ptr_local
            {
                info.disqualified_mask |= bit;
                continue;
            }
            if let Some(&other_slot) = local_to_slot.get(&l) {
                info.disqualified_mask |= bit | (1u32 << other_slot);
            } else {
                local_to_slot.insert(l, slot as u8);
            }
        }
    }

    // Audit EVERY `LocalGet(xp)` use in the function for safety!
    let mut k = 0usize;
    while k < ops.len() {
        if matches!(ops[k].0, Operator::LocalGet { local_index } if local_index == xp) {
            // In mem64, `LocalGet(0)` is also passed to `Call`/`ReturnCall`/`CallIndirect`/`ReturnCallIndirect`.
            if !is_mem32 && k + 2 < ops.len() {
                if matches!(ops[k + 1].0, Operator::LocalGet { local_index: 1 }) {
                    k += 1;
                    continue;
                }
            }

            // Pattern A: `LocalGet(xp); <mem0 Load>`
            if k + 1 < ops.len() {
                if let Some((true, false, m, off, w)) = classify_mem_op(&ops[k + 1].0) {
                    if m == 0 && off < 256 {
                        let aligned_i64 = matches!(ops[k + 1].0, Operator::I64Load { .. })
                            && off <= 248
                            && (off & 7) == 0;
                        let slot = (off >> 3) as usize;
                        let is_bound_load = aligned_i64
                            && k + 2 < ops.len()
                            && matches!(
                                ops[k + 2].0,
                                Operator::LocalSet { local_index }
                                if info.bound_locals[slot] == Some(local_index)
                            );
                        let is_x30_guard = aligned_i64
                            && slot == 30
                            && k > me
                            && k + 3 < ops.len()
                            && matches!(ops[k + 2].0, Operator::I64Const { .. })
                            && matches!(ops[k + 3].0, Operator::I64Eq);
                        if is_x30_guard {
                            info.x30_guard_loads.push((k, k + 1));
                        } else if !is_bound_load {
                            info.disqualified_mask |= overlapping_gpr_mask(off, w);
                        }
                    }
                    k += 2;
                    continue;
                }
            }

            // Pattern B: `LocalGet(xp); LocalGet(val); <mem0 Store>`
            if k + 2 < ops.len() {
                if let (
                    Operator::LocalGet { local_index: val },
                    Some((false, true, m, off, w)),
                ) = (&ops[k + 1].0, classify_mem_op(&ops[k + 2].0))
                {
                    if m == 0 && off < 256 {
                        let aligned_i64 = matches!(ops[k + 2].0, Operator::I64Store { .. })
                            && off <= 248
                            && (off & 7) == 0;
                        let slot = (off >> 3) as usize;
                        let is_bound_store =
                            aligned_i64 && info.bound_locals[slot] == Some(*val);
                        if !is_bound_store {
                            info.disqualified_mask |= overlapping_gpr_mask(off, w);
                        }
                    }
                    k += 3;
                    continue;
                }
            }

            // Pattern C: `LocalGet(xp); <value expr>; <consumer>`
            // Track stack height starting at 1 (the pushed `xp`); when an op consumes the
            // bottom element (height_before - pops == 0), inspect that consumer!
            let mut h: usize = 1;
            let mut p = k + 1;
            let mut resolved = false;
            while p < ops.len() && p < k + 48 {
                let op = &ops[p].0;
                if let Some((pops, pushes)) = expr_stack_delta(op) {
                    if pops >= h {
                        // This op consumes `xp`!
                        if let Some((false, true, m, off, w)) = classify_mem_op(op) {
                            if m == 0 && off < 256 {
                                info.disqualified_mask |= overlapping_gpr_mask(off, w);
                            }
                            resolved = true;
                        } else if let Some((true, false, m, off, w)) = classify_mem_op(op) {
                            if m == 0 && off < 256 {
                                info.disqualified_mask |= overlapping_gpr_mask(off, w);
                            }
                            resolved = true;
                        } else {
                            // `xp` used in arithmetic / local.set / unknown consumer!
                            info.disqualified_mask = u32::MAX;
                            resolved = true;
                        }
                        break;
                    }
                    h = h - pops + pushes;
                } else {
                    // Control flow or call before consuming `xp`: safe only for mem64 calls.
                    if !is_mem32
                        && matches!(
                            op,
                            Operator::Call { .. }
                                | Operator::CallIndirect { .. }
                                | Operator::ReturnCall { .. }
                                | Operator::ReturnCallIndirect { .. }
                        )
                    {
                        resolved = true;
                    } else {
                        info.disqualified_mask = u32::MAX;
                        resolved = true;
                    }
                    break;
                }
                p += 1;
            }
            if !resolved {
                info.disqualified_mask = u32::MAX;
            }
        }
        k += 1;
    }

    info
}

fn select_reg_abi_slots(
    analyses: &[RegAbiFuncInfo],
    reg_ctx: &RegAbiLinkContext,
    max_k: usize,
    adaptive: bool,
) -> Vec<u8> {
    if max_k == 0 || analyses.is_empty() {
        return Vec::new();
    }
    let cap_k = max_k.min(MAX_SUPER_REG_ABI_K);
    let mut disqualified = 0u32;
    for (fi, a) in analyses.iter().enumerate() {
        let f_idx = fi as u32;
        if reg_ctx.aot_funcs.contains(&f_idx) || reg_ctx.stitched_shims.contains(&f_idx) {
            continue;
        }
        if let Some(smeta) = reg_ctx.stitched_funcs.get(&f_idx) {
            disqualified |= smeta.disqualified_mask;
        } else {
            disqualified |= a.disqualified_mask;
        }
    }

    let fn_weight = |fi: usize| -> f64 {
        reg_ctx
            .fn_heat
            .get(fi)
            .copied()
            .unwrap_or(1.0)
            .max(0.25)
    };

    let mut load_mask = vec![0u32; analyses.len()];
    let mut store_mask = vec![0u32; analyses.len()];
    let mut gain = [0.0f64; 32];
    let mut touched_heat = [0.0f64; 32];
    let mut total_hot_heat = 0.0f64;
    let mut total_loop_heat = 0.0f64;
    let mut total_ci_heat = 0.0f64;
    let mut total_edge_heat = 0.0f64;

    for (fi, a) in analyses.iter().enumerate() {
        let f_idx = fi as u32;
        if reg_ctx.aot_funcs.contains(&f_idx) || reg_ctx.stitched_shims.contains(&f_idx) {
            continue;
        }
        let w_f = fn_weight(fi);
        if let Some(smeta) = reg_ctx.stitched_funcs.get(&f_idx) {
            let frag_w = smeta.fragment_count.max(1) as f64;
            let sw = w_f * frag_w;
            total_hot_heat += sw;
            total_edge_heat += sw;
            for slot in 0..32u8 {
                let bit = 1u32 << slot;
                if (smeta.disqualified_mask & bit) != 0 {
                    continue;
                }
                let rd = (smeta.read_mask & bit) != 0;
                let wr = (smeta.write_mask & bit) != 0;
                if rd || wr {
                    touched_heat[slot as usize] += sw;
                }
                if rd {
                    load_mask[fi] |= bit;
                    gain[slot as usize] += 1.2 * sw;
                }
                if wr {
                    store_mask[fi] |= bit;
                    gain[slot as usize] += 1.2 * sw;
                }
                if rd && wr {
                    gain[slot as usize] += 0.6 * sw;
                }
            }
            continue;
        }
        if a.is_v2_dispatcher {
            continue;
        }
        total_hot_heat += w_f;
        if a.has_loop {
            total_loop_heat += w_f;
        }
        if a.call_indirect_count > 0 {
            total_ci_heat += w_f * (a.call_indirect_count.min(4) as f64);
        }
        let mut seen_f = 0u32;
        for pl in &a.prologue_loads {
            let bit = 1u32 << pl.slot;
            load_mask[fi] |= bit;
            seen_f |= bit;
            gain[pl.slot as usize] += 0.15 * w_f;
        }
        for es in &a.epilogue_stores {
            let bit = 1u32 << es.slot;
            store_mask[fi] |= bit;
            seen_f |= bit;
            gain[es.slot as usize] += 0.15 * w_f;
        }
        if !a.x30_guard_loads.is_empty() {
            gain[30] += 0.5 * w_f * (a.x30_guard_loads.len() as f64);
            seen_f |= 1u32 << 30;
        }
        for slot in 0..32usize {
            if (seen_f & (1u32 << slot)) != 0 {
                touched_heat[slot] += w_f;
            }
        }
    }

    // Score hot direct inter-function edges (where eliminating caller store + callee load
    // also removes cross-block store-to-load forwarding stalls!).
    for (fi, a) in analyses.iter().enumerate() {
        let f_idx = fi as u32;
        if a.is_v2_dispatcher
            || reg_ctx.aot_funcs.contains(&f_idx)
            || reg_ctx.stitched_shims.contains(&f_idx)
        {
            continue;
        }
        let w_src = fn_weight(fi);
        let s_mask = store_mask[fi];
        for &callee in &a.direct_callees {
            let ci = callee as usize;
            if ci >= analyses.len() || reg_ctx.aot_funcs.contains(&callee) {
                continue;
            }
            if analyses[ci].is_v2_dispatcher && !analyses[ci].dispatch_targets.is_empty() {
                let inv_n = 1.0 / (analyses[ci].dispatch_targets.len() as f64);
                for &dt in &analyses[ci].dispatch_targets {
                    let di = dt as usize;
                    if di >= analyses.len() {
                        continue;
                    }
                    let w = (w_src * fn_weight(di)).sqrt() * inv_n;
                    total_edge_heat += w;
                    let d_mask = load_mask[di];
                    for slot in 0..32usize {
                        let bit = 1u32 << slot;
                        let st = (s_mask & bit) != 0;
                        let ld = (d_mask & bit) != 0;
                        if st {
                            gain[slot] += w;
                        }
                        if ld {
                            gain[slot] += w;
                        }
                        if st && ld {
                            gain[slot] += 0.65 * w;
                        }
                    }
                }
            } else {
                let w = (w_src * fn_weight(ci)).sqrt();
                total_edge_heat += w;
                let d_mask = load_mask[ci];
                for slot in 0..32usize {
                    let bit = 1u32 << slot;
                    let st = (s_mask & bit) != 0;
                    let ld = (d_mask & bit) != 0;
                    if st {
                        gain[slot] += w;
                    }
                    if ld {
                        gain[slot] += w;
                    }
                    if st && ld {
                        gain[slot] += 0.65 * w;
                    }
                }
            }
        }
    }

    // Per-slot boundary & register-pressure cost:
    // - Carrying an unused promoted reg across hot loops steals a Cranelift host register.
    // - Every `CallIndirect` helper call spills + reloads every promoted reg (2 mem ops/reg).
    let mut ranked: Vec<(u8, f64, f64)> = (0..32u8)
        .filter(|&s| (disqualified & (1u32 << s)) == 0 && gain[s as usize] > 0.0)
        .map(|s| {
            let g = gain[s as usize];
            let cov = if total_hot_heat > 0.0 {
                (touched_heat[s as usize] / total_hot_heat).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Unused hot-loop pressure + helper CallIndirect spill/reload overhead per slot.
            let pressure_cost = (1.0 - cov) * total_loop_heat * 0.12;
            let helper_cost = total_ci_heat * 0.08;
            let net = g - pressure_cost - helper_cost;
            (s, net, g)
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    if !adaptive {
        ranked.truncate(cap_k);
        return ranked.into_iter().map(|(s, _, _)| s).collect();
    }

    // Adaptive profitability-gated K selection (`0..=cap_k`):
    // - Slots 0..=4 (`K = 1..=5`) fit inside AArch64 Cranelift `tail` CC integer arg registers
    //   (`x2 = jl`, `x3..x7 = r0..r4`, zero tail-call stack args!).
    // - Slots 5..=7 (`K = 6..=8`) cross into tail-call stack args (and increase live register
    //   pressure across non-touching hot loops), so require BOTH high marginal net savings
    //   relative to the top slot AND high hot-code coverage before promoting `K = 6..=8`!
    let edge_norm = total_edge_heat.max(total_hot_heat).max(1.0);
    let top_net = ranked.first().map_or(0.0, |r| r.1).max(1e-9);
    let mut chosen: Vec<u8> = Vec::with_capacity(cap_k);
    let mut cum_net = 0.0f64;
    for (rank, &(slot, net, raw_gain)) in ranked.iter().take(cap_k).enumerate() {
        let cov = if total_hot_heat > 0.0 {
            (touched_heat[slot as usize] / total_hot_heat).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (marginal_bar, min_rel_top, min_cov) = match rank {
            0..=2 => (edge_norm * 0.08, 0.25, 0.18),
            3..=4 => (edge_norm * 0.16, 0.45, 0.35),
            5 => (edge_norm * 0.32, 0.72, 0.58),
            6 => (edge_norm * 0.55, 0.86, 0.80),
            _ => (edge_norm * 0.70, 0.92, 0.88),
        };
        if net > marginal_bar
            && net >= top_net * min_rel_top
            && cov >= min_cov
            && raw_gain > 0.0
        {
            chosen.push(slot);
            cum_net += net;
        } else {
            break;
        }
    }

    // Global profitability gate: hoisting `(x, cpu, irqp)` to globals costs ~1-2 `vmctx` loads per
    // function entry; only enable Reg-ABI when cumulative promoted savings exceed that fixed entry cost!
    let fixed_entry_cost = total_hot_heat * 0.18;
    if cum_net <= fixed_entry_cost {
        return Vec::new();
    }
    chosen
}

fn is_control_flow_boundary(op: &Operator<'_>) -> bool {
    matches!(
        op,
        Operator::Block { .. }
            | Operator::Loop { .. }
            | Operator::If { .. }
            | Operator::Else
            | Operator::End
            | Operator::Br { .. }
            | Operator::BrIf { .. }
            | Operator::BrTable { .. }
            | Operator::Return
            | Operator::Unreachable
            | Operator::Call { .. }
            | Operator::CallIndirect { .. }
            | Operator::ReturnCall { .. }
            | Operator::ReturnCallIndirect { .. }
    )
}

/// Promote a linked Super-Module `.wasm` to Register-Passing ABI (`1-ctx` + top `K` PGO GPRs):
/// - Hoists `(x, cpu, irqp)` into private mutable Super-Module globals synced once at entry
///   by thin legacy wrappers `f0..f{M-1}` (`(i64*4) -> i64`, tail-calling internal `$r_entry`).
/// - Rewrites all internal functions `0..N-1` to `(i64 jl, i64 r0, ..., i64 r{K-1}) -> i64`,
///   binding promoted GPR locals directly to incoming parameters `1..=K` and deleting their
///   prologue `mem0` loads and epilogue `mem0` stores.
/// - Rewrites direct `return_call $target` (`v2_xfer`, `v2` dispatcher, `chainOut`) to pass
///   `(jl, r0..r{K-1})` directly in registers (ZERO `mem0` round-trips!).
/// - Rewrites cold `return_call_indirect` to tail-call 1 shared `$cold_indirect_tramp` which
///   spills `r0..r{K-1}` to `mem0` and executes `return_call_indirect (type 0, table 0)` (O(1)
///   tail-call stack depth even across millions of indirect `BR` hops!).
/// - Preserves 100% exactness for `BL`/`RET` native `call` (including `need_x30_check` rewrite,
///   abnormal-exit bare `return`, and matched `CODE_LEAF_RET` reload), `call_indirect` helpers
///   (`jitGeneric`/`jitFp`/`jitWindowFill`/`jitLoadSplit`), SMC `clear_slot()`, `memory 1`
///   (`env.guest_va`), and `metadata.code.branch_hint` offsets.
///
/// Returns `Ok(None)` when no eligible GPRs exist or the module contains an unrecognized call
/// shape (safely preserving the untouched base Super-Module).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FuncPromoKind {
    Standard,
    StitchedShim,
    Stitched,
    KeepAsIs,
}

fn promote_super_module_reg_abi(
    base_wasm: &[u8],
    mem0_ty: MemoryType,
    guest_va_ty: Option<MemoryType>,
    table_ty: Option<TableType>,
    max_k: usize,
    adaptive: bool,
    synthesize_branch_hints: bool,
    reg_ctx: &RegAbiLinkContext,
) -> Result<Option<(Vec<u8>, RegAbiPromoStats)>> {
    let is_mem32 = !mem0_ty.memory64;
    let has_table = table_ty.is_some();
    let table64 = table_ty.is_some_and(|t| t.table64);
    let mut id_re = IdentityReencode;

    // 1. Parse base linked Super-Module sections.
    let mut types: Vec<CanonFuncType> = Vec::new();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut existing_tables: Vec<TableType> = Vec::new();
    let mut existing_elems: Vec<ParsedActiveElem> = Vec::new();
    let mut globals: Vec<ParsedGlobal> = Vec::new();
    let mut exports: Vec<(String, ExternalKind, u32)> = Vec::new();
    let mut branch_hints: HashMap<u32, HashMap<u32, bool>> = HashMap::new();
    let mut any_input_hints = false;
    let mut bodies: Vec<(Vec<(u32, ValType)>, u32, Vec<(Operator<'_>, u32)>)> = Vec::new();

    for payload in Parser::new(0).parse_all(base_wasm) {
        let payload = payload.context("reg-abi parser error")?;
        match payload {
            Payload::TypeSection(reader) => {
                for rec_group in reader {
                    for sub_ty in rec_group?.into_types() {
                        match sub_ty.composite_type.inner {
                            CompositeInnerType::Func(ft) => {
                                let mut params = Vec::with_capacity(ft.params().len());
                                for &p in ft.params() {
                                    params.push(convert_val_type(p)?);
                                }
                                let mut results = Vec::with_capacity(ft.results().len());
                                for &r in ft.results() {
                                    results.push(convert_val_type(r)?);
                                }
                                types.push(CanonFuncType { params, results });
                            }
                            _ => return Ok(None),
                        }
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                for ti in reader {
                    func_type_indices.push(ti?);
                }
            }
            Payload::TableSection(reader) => {
                for tbl in reader {
                    let tbl = tbl?;
                    let enc_ty = reencode::utils::table_type(&mut id_re, tbl.ty)
                        .map_err(|e| wasmtime::format_err!("reg-abi table type: {e}"))?;
                    existing_tables.push(enc_ty);
                }
            }
            Payload::ElementSection(reader) => {
                for elem in reader {
                    let elem = elem?;
                    if let wasmparser::ElementKind::Active {
                        table_index,
                        offset_expr,
                    } = elem.kind
                    {
                        let enc_off = reencode::utils::const_expr(&mut id_re, offset_expr)
                            .map_err(|e| wasmtime::format_err!("reg-abi elem offset: {e}"))?;
                        let mut func_indices = Vec::new();
                        match elem.items {
                            wasmparser::ElementItems::Functions(fr) => {
                                for fi in fr {
                                    func_indices.push(fi?);
                                }
                            }
                            wasmparser::ElementItems::Expressions(_, er) => {
                                for expr in er {
                                    let expr = expr?;
                                    let mut ops = expr.get_operators_reader();
                                    if let Ok(Operator::RefFunc { function_index }) = ops.read() {
                                        func_indices.push(function_index);
                                    } else {
                                        return Ok(None);
                                    }
                                }
                            }
                        }
                        existing_elems.push(ParsedActiveElem {
                            table_index: table_index.unwrap_or(0),
                            offset_expr: enc_off,
                            func_indices,
                        });
                    }
                }
            }
            Payload::GlobalSection(reader) => {
                for g in reader {
                    let g = g?;
                    let ty = reencode::utils::global_type(&mut id_re, g.ty)
                        .map_err(|e| wasmtime::format_err!("reg-abi global type: {e}"))?;
                    let init_expr = reencode::utils::const_expr(&mut id_re, g.init_expr)
                        .map_err(|e| wasmtime::format_err!("reg-abi global init: {e}"))?;
                    globals.push(ParsedGlobal { ty, init_expr });
                }
            }
            Payload::ExportSection(reader) => {
                for exp in reader {
                    let exp = exp?;
                    exports.push((exp.name.to_string(), exp.kind, exp.index));
                }
            }
            Payload::CustomSection(reader) => {
                if let KnownCustom::BranchHints(hints_reader) = reader.as_known() {
                    for bhf in hints_reader {
                        let bhf = bhf?;
                        let entry = branch_hints.entry(bhf.func).or_default();
                        for hint in bhf.hints {
                            let hint = hint?;
                            entry.insert(hint.func_offset, hint.taken);
                            any_input_hints = true;
                        }
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                let mut locals = Vec::new();
                let mut total_locals = 0u32;
                for item in body.get_locals_reader()? {
                    let (count, vt) = item?;
                    locals.push((count, convert_val_type(vt)?));
                    total_locals = total_locals.saturating_add(count);
                }
                let body_start = body.range().start;
                let mut ops = Vec::new();
                for item in body.get_operators_reader()?.into_iter_with_offsets() {
                    let (op, abs_off) = item?;
                    ops.push((op, (abs_off - body_start) as u32));
                }
                bodies.push((locals, total_locals, ops));
            }
            _ => {}
        }
    }

    let n_funcs = bodies.len();
    if n_funcs == 0 || func_type_indices.len() != n_funcs {
        return Ok(None);
    }
    if !types.first().is_some_and(is_kwemu_entry_type) {
        return Ok(None);
    }

    // Classify every function: Standard kwemu worker, StitchedShim, Stitched `$fn_merged`,
    // or KeepAsIs (offline AOT / non-kwemu helper functions preserved intact).
    let mut func_kinds = Vec::with_capacity(n_funcs);
    let mut any_stitched_func = false;
    let mut any_promoted_func = false;
    for fi in 0..n_funcs {
        let f_idx = fi as u32;
        let kind = if reg_ctx.aot_funcs.contains(&f_idx) {
            FuncPromoKind::KeepAsIs
        } else if reg_ctx.stitched_funcs.contains_key(&f_idx) {
            any_stitched_func = true;
            any_promoted_func = true;
            FuncPromoKind::Stitched
        } else if reg_ctx.stitched_shims.contains(&f_idx) {
            any_promoted_func = true;
            FuncPromoKind::StitchedShim
        } else if func_type_indices[fi] == 0 {
            any_promoted_func = true;
            FuncPromoKind::Standard
        } else {
            FuncPromoKind::KeepAsIs
        };
        func_kinds.push(kind);
    }
    if !any_promoted_func {
        return Ok(None);
    }

    // 2. Analyze every Standard function & select top-K PGO GPRs (including stitched groups).
    let analyses: Vec<RegAbiFuncInfo> = bodies
        .iter()
        .enumerate()
        .map(|(fi, (_, total_l, ops))| match func_kinds[fi] {
            FuncPromoKind::Standard => analyze_reg_abi_func(ops, *total_l, is_mem32),
            _ => RegAbiFuncInfo {
                is_v2_dispatcher: false,
                dispatch_targets: Vec::new(),
                x_ptr_local: None,
                cpu_zero_guard_range: None,
                can_strip_cpu_zero_guard: false,
                has_cpu_zero_guard: false,
                has_loop: false,
                call_indirect_count: 0,
                rci_count: 0,
                prologue_loads: Vec::new(),
                epilogue_stores: Vec::new(),
                bound_locals: [None; 32],
                x30_guard_loads: Vec::new(),
                direct_callees: Vec::new(),
                disqualified_mask: 0,
            },
        })
        .collect();
    let selected_regs = select_reg_abi_slots(&analyses, reg_ctx, max_k, adaptive);
    if selected_regs.is_empty() {
        return Ok(None);
    }

    let k = selected_regs.len();
    let ctx_params: u32 = 1; // Standard/Shim: param 0 = jl; params 1..=k = promoted GPRs
    let mut reg_to_param: [Option<u32>; 32] = [None; 32];
    for (idx, &slot) in selected_regs.iter().enumerate() {
        reg_to_param[slot as usize] = Some(ctx_params + idx as u32);
    }

    // 3. Assign new type(s), globals, thin wrappers, and optional private `$reg_table`
    //    for ZERO-spill Reg-ABI indirect dispatch across polymorphic `RET` / `BR` switch tables!
    const REG_TABLE_LEN: u32 = 4096;
    let use_reg_table = has_table && !table64 && is_mem32;
    let reg_table_idx: u32 = u32::from(has_table) + (existing_tables.len() as u32);
    let reg_type_idx = types.len() as u32;
    let reg_stitched_type_idx = reg_type_idx + 1;
    let added_types = if any_stitched_func { 2usize } else { 1usize };

    let orig_glob_count = globals.len() as u32;
    let (g_x32, g_x64, g_cpu64, g_irq64, g_rt_tidx) = if is_mem32 {
        (
            orig_glob_count,
            orig_glob_count + 3,
            orig_glob_count + 4,
            orig_glob_count + 5,
            orig_glob_count + 6,
        )
    } else {
        (0, orig_glob_count, orig_glob_count + 1, orig_glob_count + 2, 0)
    };

    let exported_globals_by_name: HashMap<&str, u32> = exports
        .iter()
        .filter(|(_, kind, _)| *kind == ExternalKind::Global)
        .map(|(name, _, idx)| (name.as_str(), *idx))
        .collect();
    // Only promoted exported functions (`Standard` / `StitchedShim`) receive a thin legacy
    // `(i64*4)->i64` wrapper and private `$reg_table` stub; `KeepAsIs` (AOT) exports stay direct!
    let exported_funcs: Vec<(String, u32, Option<u32>)> = exports
        .iter()
        .filter(|(_, kind, idx)| {
            *kind == ExternalKind::Func
                && matches!(
                    func_kinds.get(*idx as usize),
                    Some(FuncPromoKind::Standard | FuncPromoKind::StitchedShim)
                )
        })
        .map(|(name, _, idx)| {
            let g_witness = name
                .strip_prefix('f')
                .and_then(|suffix| exported_globals_by_name.get(format!("g{suffix}").as_str()))
                .copied();
            (name.clone(), *idx, g_witness)
        })
        .collect();
    let rt_miss_idx = (n_funcs + exported_funcs.len()) as u32;
    let rt_stub_base = rt_miss_idx + 1;
    let total_functions = n_funcs
        + exported_funcs.len()
        + if use_reg_table {
            1 + exported_funcs.len()
        } else {
            0
        };

    let ma_reg = |slot: u8| MemArg {
        offset: (slot as u64) * 8,
        align: 3,
        target: EncMemArgTarget::Memory(0),
        ordering: None,
    };

    let emit_x_ptr = |func: &mut Function| {
        if is_mem32 {
            func.instruction(&Instruction::GlobalGet(g_x32));
        } else {
            func.instruction(&Instruction::GlobalGet(g_x64));
        }
    };
    let emit_push_promoted_from = |func: &mut Function, reg_base: u32| {
        for i in 0..k {
            func.instruction(&Instruction::LocalGet(reg_base + i as u32));
        }
    };
    // Cache `g_x32` ONCE into `spill_x32_local` (when `k >= 2` in mem32) so K=4..8
    // spills/reloads don't emit K redundant `vmctx` global loads!
    let emit_cold_spill_from = |func: &mut Function, reg_base: u32, spill_x32: Option<u32>| {
        if let Some(lx) = spill_x32 {
            func.instruction(&Instruction::GlobalGet(g_x32));
            func.instruction(&Instruction::LocalSet(lx));
            for (i, &slot) in selected_regs.iter().enumerate() {
                func.instruction(&Instruction::LocalGet(lx));
                func.instruction(&Instruction::LocalGet(reg_base + i as u32));
                func.instruction(&Instruction::I64Store(ma_reg(slot)));
            }
        } else {
            for (i, &slot) in selected_regs.iter().enumerate() {
                emit_x_ptr(func);
                func.instruction(&Instruction::LocalGet(reg_base + i as u32));
                func.instruction(&Instruction::I64Store(ma_reg(slot)));
            }
        }
    };
    let emit_cold_reload_into_from = |func: &mut Function, reg_base: u32, spill_x32: Option<u32>| {
        if let Some(lx) = spill_x32 {
            func.instruction(&Instruction::GlobalGet(g_x32));
            func.instruction(&Instruction::LocalSet(lx));
            for (i, &slot) in selected_regs.iter().enumerate() {
                func.instruction(&Instruction::LocalGet(lx));
                func.instruction(&Instruction::I64Load(ma_reg(slot)));
                func.instruction(&Instruction::LocalSet(reg_base + i as u32));
            }
        } else {
            for (i, &slot) in selected_regs.iter().enumerate() {
                emit_x_ptr(func);
                func.instruction(&Instruction::I64Load(ma_reg(slot)));
                func.instruction(&Instruction::LocalSet(reg_base + i as u32));
            }
        }
    };

    // 4. Rewrite all internal function bodies `0 .. n_funcs - 1`.
    let mut stats = RegAbiPromoStats {
        slots: selected_regs.clone(),
        added_types,
        total_functions,
        ..Default::default()
    };

    let mut code_sec = CodeSection::new();
    let mut branch_hints_sec = BranchHints::new();

    for fi in 0..n_funcs {
        let (ref orig_locals, total_decl, ref ops) = bodies[fi];
        let old_fn_hints = branch_hints.get(&(fi as u32));
        let fkind = func_kinds[fi];

        // Preserve `KeepAsIs` (offline AOT / non-kwemu) functions verbatim with exact branch hints!
        if fkind == FuncPromoKind::KeepAsIs {
            let mut func = Function::new(orig_locals.clone());
            let mut new_hints: Vec<EncBranchHint> = Vec::new();
            for (op, old_rel_off) in ops {
                let new_rel_off = func.byte_len() as u32;
                if let Some(map) = old_fn_hints
                    && let Some(&taken) = map.get(old_rel_off)
                {
                    new_hints.push(EncBranchHint {
                        branch_func_offset: new_rel_off,
                        branch_hint_value: if taken { 1 } else { 0 },
                    });
                }
                let enc_inst = id_re
                    .instruction(op.clone())
                    .map_err(|e| wasmtime::format_err!("reg-abi keep-as-is reencode: {e}"))?;
                func.instruction(&enc_inst);
            }
            if !new_hints.is_empty() {
                stats.branch_hints_out += new_hints.len();
                branch_hints_sec.function_hints(fi as u32, new_hints);
            }
            code_sec.function(&func);
            continue;
        }

        let an = &analyses[fi];
        let is_stitched = fkind == FuncPromoKind::Stitched;
        let reg_base = if is_stitched { 2u32 } else { ctx_params };

        // Build local index mapping:
        //   Standard/Shim: orig param 3 (jl) -> 0; new params 1..=K = regs; orig locals 4.. -> l + (1+K) - 4
        //   Stitched:      orig param 3 (jl) -> 0; orig param 4 (frag_idx) -> 1; new params 2..=1+K = regs;
        //                  orig locals 5.. -> (l - 5) + (2 + K)
        let mut orig_to_new: HashMap<u32, u32> = HashMap::with_capacity(total_decl as usize + 4);
        orig_to_new.insert(3, 0);
        if is_stitched {
            orig_to_new.insert(4, 1);
            for l in 5..(5 + total_decl) {
                orig_to_new.insert(l, (l - 5) + reg_base + (k as u32));
            }
        } else {
            let local_shift: i32 = (reg_base as i32 + k as i32) - 4;
            for l in 4..(4 + total_decl) {
                orig_to_new.insert(l, (l as i32 + local_shift) as u32);
            }
        }

        let mut skip_ops: HashSet<usize> = HashSet::new();
        let mut stitched_load_drop_get: HashMap<usize, u32> = HashMap::new();
        let mut stitched_store_set_drop: HashMap<usize, u32> = HashMap::new();
        let stitched_meta = if is_stitched {
            reg_ctx.stitched_funcs.get(&(fi as u32))
        } else {
            None
        };

        // For Stitched `$fn_merged_{gid}`:
        // - Bind promoted cached shadow locals `$rx_r` directly to incoming params `2..=1+K`
        //   AND strip their dead `$rvalid`/`$rdirty` branches and flush arms!
        // - Fuse uncached direct `cpu.x[r]` loads/stores for promoted K=3 regs directly into
        //   `Drop; LocalGet($p_r)` / `LocalSet($p_r); Drop` with ZERO mem0 round-trips!
        if let Some(smeta) = stitched_meta {
            for &(slot, orig_rx) in &smeta.cached_regs {
                if let Some(p_std) = reg_to_param[slot as usize] {
                    let p_stitched = p_std - ctx_params + reg_base;
                    orig_to_new.insert(orig_rx, p_stitched);
                }
            }
            for &(slot, s_op, e_op) in &smeta.cached_load_sites {
                if let Some(p_std) = reg_to_param[slot as usize] {
                    let p_stitched = p_std - ctx_params + reg_base;
                    stitched_load_drop_get.insert(s_op, p_stitched);
                    for s in (s_op + 1)..=e_op {
                        skip_ops.insert(s);
                    }
                    stats.pro_loads_elim += 1;
                }
            }
            for &(slot, s_op, e_op) in &smeta.cached_store_tail_sites {
                if reg_to_param[slot as usize].is_some() {
                    for s in s_op..=e_op {
                        skip_ops.insert(s);
                    }
                    stats.epi_stores_elim += 1;
                }
            }
            for &(slot, s_op, e_op) in &smeta.cached_flush_arms {
                if reg_to_param[slot as usize].is_some() {
                    for s in s_op..=e_op {
                        skip_ops.insert(s);
                    }
                }
            }
            let any_unpromoted_writable = smeta.cached_regs.iter().any(|&(slot, _)| {
                (smeta.write_mask & (1u32 << slot)) != 0
                    && reg_to_param[slot as usize].is_none()
            });
            if !any_unpromoted_writable {
                for &(fb_s, fb_e) in &smeta.flush_blocks {
                    for s in fb_s..=fb_e {
                        skip_ops.insert(s);
                    }
                }
            }
            for &(slot, op_idx) in &smeta.direct_load_sites {
                if let Some(p_std) = reg_to_param[slot as usize] {
                    let p_stitched = p_std - ctx_params + reg_base;
                    stitched_load_drop_get.insert(op_idx, p_stitched);
                    stats.pro_loads_elim += 1;
                }
            }
            for &(slot, op_idx) in &smeta.direct_store_sites {
                if let Some(p_std) = reg_to_param[slot as usize] {
                    let p_stitched = p_std - ctx_params + reg_base;
                    stitched_store_set_drop.insert(op_idx, p_stitched);
                    stats.epi_stores_elim += 1;
                }
            }
            // Every external entry into a stitched function goes through a `StitchedShim`
            // wrapper that already handles `if (cpu == 0) return 0;`, so fragment-level
            // `if (cpu == 0)` warmup guards inside `$fn_merged` are dead on all hot paths!
            for &(g_s, g_e) in &smeta.cpu_zero_guard_ranges {
                for s in g_s..=g_e {
                    skip_ops.insert(s);
                }
            }
        }

        // Bind promoted GPR locals directly to incoming parameters `1..=K`,
        // deleting their depth-0 prologue loads and epilogue stores.
        if fkind == FuncPromoKind::Standard && !an.is_v2_dispatcher {
            for pl in &an.prologue_loads {
                if let Some(p_idx) = reg_to_param[pl.slot as usize] {
                    skip_ops.insert(pl.op_start_idx);
                    skip_ops.insert(pl.op_start_idx + 1);
                    skip_ops.insert(pl.op_start_idx + 2);
                    orig_to_new.insert(pl.local_idx, p_idx);
                    stats.pro_loads_elim += 1;
                }
            }
            for es in &an.epilogue_stores {
                if let Some(p_idx) = reg_to_param[es.slot as usize] {
                    skip_ops.insert(es.op_start_idx);
                    skip_ops.insert(es.op_start_idx + 1);
                    skip_ops.insert(es.op_start_idx + 2);
                    orig_to_new.insert(es.local_idx, p_idx);
                    stats.epi_stores_elim += 1;
                }
            }
        }

        // Strip redundant 6-op `if (cpu == 0) return 0;` guard at top of internal workers
        // (thin entry wrappers `f0..f{M-1}` execute it once on entry).
        if an.can_strip_cpu_zero_guard {
            for s in 0..6 {
                skip_ops.insert(s);
            }
        }

        // Rewrite `initPtrs` (`local.get 0/1/2; i32.wrap_i64; local.set $p32`).
        let mut init_ptr_rewrite: HashMap<usize, u32> = HashMap::new();
        let mut sunk_ptr_local: HashMap<u32, u32> = HashMap::new();
        if is_mem32 && fkind == FuncPromoKind::Standard && !an.is_v2_dispatcher {
            let limit = ops.len().min(45);
            for i in 0..limit.saturating_sub(2) {
                if skip_ops.contains(&i) {
                    continue;
                }
                if let (
                    Operator::LocalGet { local_index: src },
                    Operator::I32WrapI64,
                    Operator::LocalSet { local_index: dst },
                ) = (&ops[i].0, &ops[i + 1].0, &ops[i + 2].0)
                {
                    if *src <= 2 {
                        let mut writes = 0usize;
                        let mut reads = 0usize;
                        let mut loop_reads = 0usize;
                        let mut block_stack: Vec<bool> = Vec::new();
                        let mut in_loops = 0usize;
                        for (q, (qop, _)) in ops.iter().enumerate() {
                            match *qop {
                                Operator::Loop { .. } => {
                                    block_stack.push(true);
                                    in_loops += 1;
                                }
                                Operator::Block { .. } | Operator::If { .. } => {
                                    block_stack.push(false);
                                }
                                Operator::End => {
                                    if block_stack.pop() == Some(true) {
                                        in_loops = in_loops.saturating_sub(1);
                                    }
                                }
                                _ => {}
                            }
                            if skip_ops.contains(&q) {
                                continue;
                            }
                            match *qop {
                                Operator::LocalSet { local_index }
                                | Operator::LocalTee { local_index }
                                    if local_index == *dst =>
                                {
                                    writes += 1;
                                }
                                Operator::LocalGet { local_index } if local_index == *dst => {
                                    reads += 1;
                                    if in_loops > 0 {
                                        loop_reads += 1;
                                    }
                                }
                                _ => {}
                            }
                        }
                        // Only sink into `GlobalGet` when read at most once outside all loops!
                        // Otherwise load ONCE at prologue into the local so Cranelift keeps
                        // `l_x32` / `l_cpu32` / `l_irq32` in registers across loops!
                        let should_sink = writes == 1 && reads <= 1 && loop_reads == 0;
                        if should_sink {
                            skip_ops.insert(i);
                            skip_ops.insert(i + 1);
                            skip_ops.insert(i + 2);
                            sunk_ptr_local.insert(*dst, g_x32 + *src);
                        } else {
                            init_ptr_rewrite.insert(i, g_x32 + *src);
                            skip_ops.insert(i + 1);
                        }
                    }
                }
            }
        }

        // Rewrite `BL` `need_x30_check` (`local.get $xp; i64.load 240`) -> `local.get $p_{x30}`
        // whenever slot 30 (`x30`) is promoted (so we read the live parameter, not stale mem0!).
        let mut x30_guard_rewrite: HashMap<usize, u32> = HashMap::new();
        if let Some(p30) = reg_to_param[30] {
            for &(get_idx, load_idx) in &an.x30_guard_loads {
                x30_guard_rewrite.insert(get_idx, p30);
                skip_ops.insert(load_idx);
            }
        }

        // Locate and mark ctx-arg triples (`local.get 0, 1, 2` or warmup `i64.const 0 * 3`)
        // to strip before every promoted `Call`, `ReturnCall`, and `ReturnCallIndirect`.
        let mut ctx_drop_at: HashSet<usize> = HashSet::new();
        let mut bl_abnormal_returns: HashSet<usize> = HashSet::new();
        let mut bl_reload_after_end: HashSet<usize> = HashSet::new();

        let is_in_cpu_guard = |op_i: usize| -> bool {
            an.cpu_zero_guard_range
                .is_some_and(|(s, e)| op_i >= s && op_i <= e)
                || stitched_meta.is_some_and(|sm| {
                    sm.cpu_zero_guard_ranges
                        .iter()
                        .any(|&(s, e)| op_i >= s && op_i <= e)
                })
        };

        for i in 0..ops.len() {
            if skip_ops.contains(&i) {
                continue;
            }
            let in_cpu_guard = is_in_cpu_guard(i);
            match ops[i].0 {
                Operator::Call { function_index }
                | Operator::ReturnCall { function_index }
                    if func_kinds
                        .get(function_index as usize)
                        .is_some_and(|&fk| fk == FuncPromoKind::KeepAsIs) =>
                {
                    // Calling an unpromoted (`KeepAsIs` / AOT) function: keep `(x, cpu, irqp, jl)`
                    // args intact (they rewrite to `global.get g_x64..g_irq64`) and spill/reload!
                }
                Operator::Call { .. }
                | Operator::ReturnCall { .. }
                | Operator::ReturnCallIndirect { .. } => {
                    let is_rci = matches!(ops[i].0, Operator::ReturnCallIndirect { .. });
                    let mut found = false;
                    if !is_rci
                        && in_cpu_guard
                        && i >= 4
                        && matches!(ops[i - 4].0, Operator::I64Const { value: 0 })
                        && matches!(ops[i - 3].0, Operator::I64Const { value: 0 })
                        && matches!(ops[i - 2].0, Operator::I64Const { value: 0 })
                        && matches!(ops[i - 1].0, Operator::I64Const { value: 0 })
                    {
                        ctx_drop_at.insert(i - 4);
                        ctx_drop_at.insert(i - 3);
                        ctx_drop_at.insert(i - 2);
                        found = true;
                    } else {
                        let max_back = i.min(12);
                        for back in 3..=max_back {
                            let p = i - back;
                            if ((p + 3)..i).any(|q| is_control_flow_boundary(&ops[q].0)) {
                                break;
                            }
                            if matches!(ops[p].0, Operator::LocalGet { local_index: 0 })
                                && matches!(ops[p + 1].0, Operator::LocalGet { local_index: 1 })
                                && matches!(ops[p + 2].0, Operator::LocalGet { local_index: 2 })
                            {
                                ctx_drop_at.insert(p);
                                ctx_drop_at.insert(p + 1);
                                ctx_drop_at.insert(p + 2);
                                found = true;
                                break;
                            }
                        }
                    }
                    if !found {
                        return Ok(None);
                    }

                    // For non-warmup `Call`: recognize either `BL` native call pattern or
                    // tail-position `call $c; return` (`--no-tail`).
                    if matches!(ops[i].0, Operator::Call { .. }) && !in_cpu_guard {
                        if i + 12 < ops.len()
                            && matches!(ops[i + 1].0, Operator::LocalSet { .. })
                            && matches!(ops[i + 2].0, Operator::I64Const { value } if value == LEAF_RET_NONE)
                            && matches!(ops[i + 3].0, Operator::GlobalSet { .. })
                            && matches!(ops[i + 4].0, Operator::LocalGet { .. })
                            && matches!(ops[i + 5].0, Operator::I64Const { value: 0xff })
                            && matches!(ops[i + 6].0, Operator::I64And)
                            && matches!(ops[i + 7].0, Operator::I64Const { value: 71 })
                            && matches!(ops[i + 8].0, Operator::I64Ne)
                            && matches!(ops[i + 9].0, Operator::If { .. })
                            && matches!(ops[i + 10].0, Operator::LocalGet { .. })
                            && matches!(ops[i + 11].0, Operator::Return)
                            && matches!(ops[i + 12].0, Operator::End)
                        {
                            bl_abnormal_returns.insert(i + 11);
                            bl_reload_after_end.insert(i + 12);
                        } else if i + 1 < ops.len() && matches!(ops[i + 1].0, Operator::Return) {
                            bl_abnormal_returns.insert(i + 1);
                        } else {
                            return Ok(None);
                        }
                    }
                }
                _ => {}
            }
        }

        // In mem32 stitched functions, fold `local.get 0..=2; i32.wrap_i64` -> `global.get g_x32+src`.
        if is_mem32 && is_stitched {
            for i in 0..ops.len().saturating_sub(1) {
                if skip_ops.contains(&i)
                    || skip_ops.contains(&(i + 1))
                    || ctx_drop_at.contains(&i)
                    || ctx_drop_at.contains(&(i + 1))
                {
                    continue;
                }
                if let (
                    Operator::LocalGet { local_index: src },
                    Operator::I32WrapI64,
                ) = (&ops[i].0, &ops[i + 1].0)
                    && *src <= 2
                {
                    init_ptr_rewrite.insert(i, g_x32 + *src);
                    skip_ops.insert(i + 1);
                }
            }
        }

        // Elide pure `LocalGet` immediately before `stitched_load_drop_get` (`Drop; LocalGet(p)`).
        let mut stitched_load_pure_get: HashMap<usize, u32> = HashMap::new();
        if is_stitched && !stitched_load_drop_get.is_empty() {
            let keys: Vec<(usize, u32)> =
                stitched_load_drop_get.iter().map(|(&k, &v)| (k, v)).collect();
            for (op_i, p_stitched) in keys {
                if op_i > 0
                    && matches!(ops[op_i - 1].0, Operator::LocalGet { .. })
                    && !skip_ops.contains(&(op_i - 1))
                    && !ctx_drop_at.contains(&(op_i - 1))
                    && !init_ptr_rewrite.contains_key(&(op_i - 1))
                {
                    skip_ops.insert(op_i - 1);
                    stitched_load_drop_get.remove(&op_i);
                    stitched_load_pure_get.insert(op_i, p_stitched);
                }
            }
        }

        let falls_through_to_end = ops.len() >= 2
            && !matches!(
                ops[ops.len() - 2].0,
                Operator::ReturnCall { .. }
                    | Operator::ReturnCallIndirect { .. }
                    | Operator::Return
                    | Operator::Unreachable
            );

        let has_rci = ops
            .iter()
            .any(|(o, _)| matches!(o, Operator::ReturnCallIndirect { .. }));
        let needs_spill_x32 = is_mem32
            && k >= 2
            && (falls_through_to_end
                || has_rci
                || ops.iter().any(|(o, _)| {
                    matches!(
                        o,
                        Operator::Return | Operator::CallIndirect { .. } | Operator::Call { .. }
                    )
                }));
        let mut new_locals = orig_locals.clone();
        let mut next_new_local = reg_base + (k as u32) + total_decl;
        let (l_rci_jl, l_rci_tidx) = if has_rci {
            new_locals.push((1, ValType::I64));
            new_locals.push((1, if table64 { ValType::I64 } else { ValType::I32 }));
            let pair = (next_new_local, next_new_local + 1);
            next_new_local += 2;
            pair
        } else {
            (0, 0)
        };
        let spill_x32 = if needs_spill_x32 {
            new_locals.push((1, ValType::I32));
            let l = next_new_local;
            Some(l)
        } else {
            None
        };

        let mut func = Function::new(new_locals);
        let mut new_hints: Vec<EncBranchHint> = Vec::new();

        for (idx, (op, old_rel_off)) in ops.iter().enumerate() {
            if skip_ops.contains(&idx) || ctx_drop_at.contains(&idx) {
                continue;
            }

            let new_rel_off = func.byte_len() as u32;
            if let Some(map) = old_fn_hints {
                if let Some(&taken) = map.get(old_rel_off) {
                    new_hints.push(EncBranchHint {
                        branch_func_offset: new_rel_off,
                        branch_hint_value: if taken { 1 } else { 0 },
                    });
                }
            }

            if let Some(&p_idx) = stitched_load_pure_get.get(&idx) {
                func.instruction(&Instruction::LocalGet(p_idx));
                continue;
            }
            if let Some(&p_idx) = stitched_load_drop_get.get(&idx) {
                func.instruction(&Instruction::Drop);
                func.instruction(&Instruction::LocalGet(p_idx));
                continue;
            }
            if let Some(&p_idx) = stitched_store_set_drop.get(&idx) {
                func.instruction(&Instruction::LocalSet(p_idx));
                func.instruction(&Instruction::Drop);
                continue;
            }

            if let Some(&g_idx) = init_ptr_rewrite.get(&idx) {
                func.instruction(&Instruction::GlobalGet(g_idx));
                continue;
            }
            if let Some(&p_idx) = x30_guard_rewrite.get(&idx) {
                func.instruction(&Instruction::LocalGet(p_idx));
                continue;
            }

            // Final closing `end` of the function.
            if idx == ops.len() - 1 && matches!(op, Operator::End) {
                if falls_through_to_end {
                    emit_cold_spill_from(&mut func, reg_base, spill_x32);
                }
                func.instruction(&Instruction::End);
                continue;
            }

            let in_cpu_guard = is_in_cpu_guard(idx);

            match *op {
                Operator::Return => {
                    if !in_cpu_guard && !bl_abnormal_returns.contains(&idx) {
                        emit_cold_spill_from(&mut func, reg_base, spill_x32);
                    }
                    func.instruction(&Instruction::Return);
                }
                Operator::ReturnCall { function_index } => {
                    if func_kinds
                        .get(function_index as usize)
                        .is_some_and(|&fk| fk == FuncPromoKind::KeepAsIs)
                    {
                        emit_cold_spill_from(&mut func, reg_base, spill_x32);
                        func.instruction(&Instruction::ReturnCall(function_index));
                    } else {
                        emit_push_promoted_from(&mut func, reg_base);
                        func.instruction(&Instruction::ReturnCall(function_index));
                        stats.direct_calls_promoted += 1;
                    }
                }
                Operator::Call { function_index } => {
                    if func_kinds
                        .get(function_index as usize)
                        .is_some_and(|&fk| fk == FuncPromoKind::KeepAsIs)
                    {
                        emit_cold_spill_from(&mut func, reg_base, spill_x32);
                        func.instruction(&Instruction::Call(function_index));
                        emit_cold_reload_into_from(&mut func, reg_base, spill_x32);
                    } else if in_cpu_guard {
                        for _ in 0..k {
                            func.instruction(&Instruction::I64Const(0));
                        }
                        func.instruction(&Instruction::Call(function_index));
                    } else {
                        emit_push_promoted_from(&mut func, reg_base);
                        func.instruction(&Instruction::Call(function_index));
                        stats.bl_calls_promoted += 1;
                    }
                }
                Operator::ReturnCallIndirect {
                    type_index,
                    table_index,
                } => {
                    if !has_table {
                        return Ok(None);
                    }
                    // Stack holds `(jl: i64, tidx: i32_or_i64)`.
                    func.instruction(&Instruction::LocalSet(l_rci_tidx));
                    func.instruction(&Instruction::LocalSet(l_rci_jl));
                    if use_reg_table {
                        func.instruction(&Instruction::LocalGet(l_rci_tidx));
                        func.instruction(&Instruction::I32Const(REG_TABLE_LEN as i32));
                        func.instruction(&Instruction::I32LtU);
                        if any_input_hints {
                            new_hints.push(EncBranchHint {
                                branch_func_offset: func.byte_len() as u32,
                                branch_hint_value: 1,
                            });
                        }
                        func.instruction(&Instruction::If(BlockType::Empty));
                        func.instruction(&Instruction::LocalGet(l_rci_tidx));
                        func.instruction(&Instruction::GlobalSet(g_rt_tidx));
                        func.instruction(&Instruction::LocalGet(l_rci_jl));
                        emit_push_promoted_from(&mut func, reg_base);
                        func.instruction(&Instruction::LocalGet(l_rci_tidx));
                        func.instruction(&Instruction::TableGet(reg_table_idx));
                        func.instruction(&Instruction::ReturnCallRef(reg_type_idx));
                        func.instruction(&Instruction::End);
                        stats.call_refs += 1;
                    }
                    emit_cold_spill_from(&mut func, reg_base, spill_x32);
                    func.instruction(&Instruction::GlobalGet(g_x64));
                    func.instruction(&Instruction::GlobalGet(g_cpu64));
                    func.instruction(&Instruction::GlobalGet(g_irq64));
                    func.instruction(&Instruction::LocalGet(l_rci_jl));
                    func.instruction(&Instruction::LocalGet(l_rci_tidx));
                    func.instruction(&Instruction::ReturnCallIndirect {
                        type_index,
                        table_index,
                    });
                    stats.indirect_tramps += 1;
                }
                Operator::CallIndirect {
                    type_index,
                    table_index,
                } => {
                    emit_cold_spill_from(&mut func, reg_base, spill_x32);
                    func.instruction(&Instruction::CallIndirect {
                        type_index,
                        table_index,
                    });
                    emit_cold_reload_into_from(&mut func, reg_base, spill_x32);
                }
                Operator::LocalGet { local_index } => {
                    if local_index <= 2 {
                        func.instruction(&Instruction::GlobalGet(g_x64 + local_index));
                    } else if let Some(&g_idx) = sunk_ptr_local.get(&local_index) {
                        func.instruction(&Instruction::GlobalGet(g_idx));
                    } else {
                        let Some(&nl) = orig_to_new.get(&local_index) else {
                            return Ok(None);
                        };
                        func.instruction(&Instruction::LocalGet(nl));
                    }
                }
                Operator::LocalSet { local_index } => {
                    if local_index <= 2 {
                        return Ok(None);
                    }
                    let Some(&nl) = orig_to_new.get(&local_index) else {
                        return Ok(None);
                    };
                    func.instruction(&Instruction::LocalSet(nl));
                }
                Operator::LocalTee { local_index } => {
                    if local_index <= 2 {
                        return Ok(None);
                    }
                    let Some(&nl) = orig_to_new.get(&local_index) else {
                        return Ok(None);
                    };
                    func.instruction(&Instruction::LocalTee(nl));
                }
                _ => {
                    let enc_inst = id_re
                        .instruction(op.clone())
                        .map_err(|e| wasmtime::format_err!("reg-abi reencode error: {e}"))?;
                    func.instruction(&enc_inst);
                }
            }

            if bl_reload_after_end.contains(&idx) {
                emit_cold_reload_into_from(&mut func, reg_base, spill_x32);
            }
        }

        if !new_hints.is_empty() {
            stats.branch_hints_out += new_hints.len();
            branch_hints_sec.function_hints(fi as u32, new_hints);
        }
        code_sec.function(&func);
    }

    // 5. Emit thin legacy entry wrappers `f0..f{M-1}` (`type 0: (x, cpu, irqp, jl) -> i64`).
    // Each wrapper syncs globals, populates private `$reg_table` on entry, loads K promoted
    // GPRs ONCE from `mem0`, and tail-calls (`return_call`) `$target_fn` (ZERO stack frame!).
    for (w_off, (_, target_fn, g_witness)) in exported_funcs.iter().enumerate() {
        let wrapper_idx = (n_funcs + w_off) as u32;
        let target_has_cpu_guard = analyses
            .get(*target_fn as usize)
            .is_some_and(|a| a.has_cpu_zero_guard)
            || reg_ctx.shim_to_stitched.get(target_fn).is_some_and(|st_fn| {
                reg_ctx
                    .stitched_funcs
                    .get(st_fn)
                    .is_some_and(|sm| !sm.cpu_zero_guard_ranges.is_empty())
            });
        let mut func = if is_mem32 {
            Function::new([(1, ValType::I32)]) // local 4 = l_x32
        } else {
            Function::new(std::iter::empty::<(u32, ValType)>())
        };
        let mut w_hints = Vec::new();

        if is_mem32 {
            func.instruction(&Instruction::LocalGet(0));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::LocalSet(4));
        }

        // Single cold branch handles `cpu == 0` warmup and syncing the 6 globals
        // (private `$reg_table` is pre-initialized to non-null `ref.func $rt_miss` at instantiation!).
        func.instruction(&Instruction::LocalGet(0));
        func.instruction(&Instruction::GlobalGet(g_x64));
        func.instruction(&Instruction::I64Xor);
        func.instruction(&Instruction::LocalGet(1));
        func.instruction(&Instruction::GlobalGet(g_cpu64));
        func.instruction(&Instruction::I64Xor);
        func.instruction(&Instruction::I64Or);
        func.instruction(&Instruction::LocalGet(2));
        func.instruction(&Instruction::GlobalGet(g_irq64));
        func.instruction(&Instruction::I64Xor);
        func.instruction(&Instruction::I64Or);
        func.instruction(&Instruction::I64Const(0));
        func.instruction(&Instruction::I64Ne);
        if any_input_hints {
            w_hints.push(EncBranchHint {
                branch_func_offset: func.byte_len() as u32,
                branch_hint_value: 0,
            });
        }
        func.instruction(&Instruction::If(BlockType::Empty));
        if target_has_cpu_guard {
            func.instruction(&Instruction::LocalGet(1));
            func.instruction(&Instruction::I64Eqz);
            if any_input_hints {
                w_hints.push(EncBranchHint {
                    branch_func_offset: func.byte_len() as u32,
                    branch_hint_value: 0,
                });
            }
            func.instruction(&Instruction::If(BlockType::Empty));
            func.instruction(&Instruction::I64Const(0));
            func.instruction(&Instruction::Return);
            func.instruction(&Instruction::End);
        }
        if is_mem32 {
            func.instruction(&Instruction::LocalGet(4));
            func.instruction(&Instruction::GlobalSet(g_x32));
            func.instruction(&Instruction::LocalGet(1));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::GlobalSet(g_x32 + 1));
            func.instruction(&Instruction::LocalGet(2));
            func.instruction(&Instruction::I32WrapI64);
            func.instruction(&Instruction::GlobalSet(g_x32 + 2));
        }
        func.instruction(&Instruction::LocalGet(0));
        func.instruction(&Instruction::GlobalSet(g_x64));
        func.instruction(&Instruction::LocalGet(1));
        func.instruction(&Instruction::GlobalSet(g_cpu64));
        func.instruction(&Instruction::LocalGet(2));
        func.instruction(&Instruction::GlobalSet(g_irq64));
        func.instruction(&Instruction::End);

        // Register `$rt_j` in private `$reg_table[$g_tidx_j]` so all future indirect `RET`/`BR`
        // hops targeting this slot stay 100% in Reg-ABI (zero mem0 spill/reload!).
        if use_reg_table {
            if let Some(gw) = *g_witness {
                let rt_j = rt_stub_base + w_off as u32;
                func.instruction(&Instruction::GlobalGet(gw));
                func.instruction(&Instruction::I32Const(1));
                func.instruction(&Instruction::I32Sub);
                func.instruction(&Instruction::I32Const((REG_TABLE_LEN - 1) as i32));
                func.instruction(&Instruction::I32LtU);
                if any_input_hints && synthesize_branch_hints {
                    w_hints.push(EncBranchHint {
                        branch_func_offset: func.byte_len() as u32,
                        branch_hint_value: 1,
                    });
                    stats.branch_hints_synthesized += 1;
                }
                func.instruction(&Instruction::If(BlockType::Empty));
                func.instruction(&Instruction::GlobalGet(gw));
                func.instruction(&Instruction::RefFunc(rt_j));
                func.instruction(&Instruction::TableSet(reg_table_idx));
                func.instruction(&Instruction::End);
            }
        }

        // Push `(jl, r0..r{K-1})` and tail-call `$target_fn`!
        func.instruction(&Instruction::LocalGet(3));
        for &slot in &selected_regs {
            if is_mem32 {
                func.instruction(&Instruction::LocalGet(4));
            } else {
                func.instruction(&Instruction::LocalGet(0));
            }
            func.instruction(&Instruction::I64Load(ma_reg(slot)));
        }
        func.instruction(&Instruction::ReturnCall(*target_fn));
        func.instruction(&Instruction::End);

        if !w_hints.is_empty() {
            stats.branch_hints_out += w_hints.len();
            branch_hints_sec.function_hints(wrapper_idx, w_hints);
        }
        code_sec.function(&func);
    }

    // 5B. Emit `$rt_miss` + `$rt_0..$rt_{M-1}` for private `$reg_table` (table 1):
    //     - `$rt_miss`: spills K regs to `mem0` and tail-calls `env.table[$g_rt_tidx]`.
    //     - `$rt_j`: verifies `$g_tidx_j == $g_rt_tidx` (100% SMC `clear_slot()` safety!)
    //       and tail-calls `$r_j` directly with ZERO `mem0` spill/reload; on mismatch, resets
    //       `table 1[$g_rt_tidx] = $rt_miss` and tail-calls `$rt_miss`!
    if use_reg_table {
        // `$rt_miss`
        {
            let l_xptr = (1 + k) as u32;
            let mut func = Function::new([(1, ValType::I32)]);
            func.instruction(&Instruction::GlobalGet(g_x32));
            func.instruction(&Instruction::LocalSet(l_xptr));
            for (i, &slot) in selected_regs.iter().enumerate() {
                func.instruction(&Instruction::LocalGet(l_xptr));
                func.instruction(&Instruction::LocalGet(1 + i as u32));
                func.instruction(&Instruction::I64Store(ma_reg(slot)));
            }
            func.instruction(&Instruction::GlobalGet(g_x64));
            func.instruction(&Instruction::GlobalGet(g_cpu64));
            func.instruction(&Instruction::GlobalGet(g_irq64));
            func.instruction(&Instruction::LocalGet(0));
            func.instruction(&Instruction::GlobalGet(g_rt_tidx));
            func.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            func.instruction(&Instruction::End);
            code_sec.function(&func);
        }

        // `$rt_0 .. $rt_{M-1}`
        for (w_off, (_, target_fn, g_witness)) in exported_funcs.iter().enumerate() {
            let stub_idx = rt_stub_base + w_off as u32;
            let mut func = Function::new(std::iter::empty::<(u32, ValType)>());
            let mut s_hints = Vec::new();
            if let Some(gw) = *g_witness {
                func.instruction(&Instruction::GlobalGet(gw));
                func.instruction(&Instruction::GlobalGet(g_rt_tidx));
                func.instruction(&Instruction::I32Eq);
                if any_input_hints {
                    s_hints.push(EncBranchHint {
                        branch_func_offset: func.byte_len() as u32,
                        branch_hint_value: 1,
                    });
                }
                func.instruction(&Instruction::If(BlockType::Empty));
                func.instruction(&Instruction::LocalGet(0));
                emit_push_promoted_from(&mut func, ctx_params);
                func.instruction(&Instruction::ReturnCall(*target_fn));
                func.instruction(&Instruction::End);

                // SMC / clock-eviction fallback: clear stale slot in `$reg_table` & tail-call `$rt_miss`!
                func.instruction(&Instruction::GlobalGet(g_rt_tidx));
                func.instruction(&Instruction::RefFunc(rt_miss_idx));
                func.instruction(&Instruction::TableSet(reg_table_idx));
            }
            func.instruction(&Instruction::LocalGet(0));
            emit_push_promoted_from(&mut func, ctx_params);
            func.instruction(&Instruction::ReturnCall(rt_miss_idx));
            func.instruction(&Instruction::End);
            if !s_hints.is_empty() {
                stats.branch_hints_out += s_hints.len();
                branch_hints_sec.function_hints(stub_idx, s_hints);
            }
            code_sec.function(&func);
        }
    }

    // 6. Assemble final promoted Super-Module binary.
    let mut type_sec = TypeSection::new();
    for t in &types {
        type_sec
            .ty()
            .function(t.params.iter().copied(), t.results.iter().copied());
    }
    let reg_params = vec![ValType::I64; (ctx_params as usize) + k];
    type_sec.ty().function(reg_params, [ValType::I64]);
    if any_stitched_func {
        let mut stitched_params = Vec::with_capacity(2 + k);
        stitched_params.push(ValType::I64); // jl
        stitched_params.push(ValType::I32); // frag_idx
        stitched_params.extend(std::iter::repeat_n(ValType::I64, k));
        type_sec.ty().function(stitched_params, [ValType::I64]);
    }

    let mut import_sec = ImportSection::new();
    import_sec.import("env", "memory", EntityType::Memory(mem0_ty));
    if let Some(gva) = guest_va_ty {
        import_sec.import("env", "guest_va", EntityType::Memory(gva));
    }
    if let Some(tty) = table_ty {
        import_sec.import("env", "table", EntityType::Table(tty));
    }

    let mut func_sec = FunctionSection::new();
    for fi in 0..n_funcs {
        match func_kinds[fi] {
            FuncPromoKind::Standard | FuncPromoKind::StitchedShim => {
                func_sec.function(reg_type_idx);
            }
            FuncPromoKind::Stitched => {
                func_sec.function(reg_stitched_type_idx);
            }
            FuncPromoKind::KeepAsIs => {
                func_sec.function(func_type_indices[fi]);
            }
        }
    }
    for _ in 0..exported_funcs.len() {
        func_sec.function(0);
    }
    if use_reg_table {
        func_sec.function(reg_type_idx); // $rt_miss
        for _ in 0..exported_funcs.len() {
            func_sec.function(reg_type_idx); // $rt_0 .. $rt_{M-1}
        }
    }

    let mut table_sec = TableSection::new();
    for &lt in &existing_tables {
        table_sec.table(lt);
    }
    if use_reg_table {
        // Non-null typed `(table 4096 4096 (ref $reg_type_idx) (ref.func $rt_miss))`:
        // eliminates runtime null checks, type-id checks, and lazy `table.fill` warmup!
        table_sec.table_with_init(
            TableType {
                element_type: RefType {
                    nullable: false,
                    heap_type: HeapType::Concrete(reg_type_idx),
                },
                minimum: REG_TABLE_LEN as u64,
                maximum: Some(REG_TABLE_LEN as u64),
                table64: false,
                shared: false,
            },
            &ConstExpr::ref_func(rt_miss_idx),
        );
    }

    let mut global_sec = GlobalSection::new();
    for g in &globals {
        global_sec.global(g.ty, &g.init_expr);
    }
    if is_mem32 {
        for _ in 0..3 {
            global_sec.global(
                GlobalType {
                    val_type: ValType::I32,
                    mutable: true,
                    shared: false,
                },
                &ConstExpr::i32_const(0),
            );
        }
    }
    // Initialize `$g_x64 = 0`, `$g_cpu64 = -1` (sentinel so first entry ALWAYS syncs globals
    // and checks `cpu == 0`!), `$g_irq64 = 0`.
    global_sec.global(
        GlobalType {
            val_type: ValType::I64,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i64_const(0),
    );
    global_sec.global(
        GlobalType {
            val_type: ValType::I64,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i64_const(-1),
    );
    global_sec.global(
        GlobalType {
            val_type: ValType::I64,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i64_const(0),
    );
    if use_reg_table {
        // `$g_rt_tidx`
        global_sec.global(
            GlobalType {
                val_type: ValType::I32,
                mutable: true,
                shared: false,
            },
            &ConstExpr::i32_const(0),
        );
    }

    let mut export_sec = ExportSection::new();
    let mut wrapper_cursor = n_funcs as u32;
    for (name, kind, idx) in &exports {
        match *kind {
            ExternalKind::Func => {
                if matches!(
                    func_kinds.get(*idx as usize),
                    Some(FuncPromoKind::Standard | FuncPromoKind::StitchedShim)
                ) {
                    export_sec.export(name, ExportKind::Func, wrapper_cursor);
                    wrapper_cursor += 1;
                } else {
                    export_sec.export(name, ExportKind::Func, *idx);
                }
            }
            ExternalKind::Global => {
                export_sec.export(name, ExportKind::Global, *idx);
            }
            ExternalKind::Table => {
                export_sec.export(name, ExportKind::Table, *idx);
            }
            ExternalKind::Memory => {
                export_sec.export(name, ExportKind::Memory, *idx);
            }
            _ => {}
        }
    }

    let mut elem_sec = ElementSection::new();
    for elem in &existing_elems {
        elem_sec.active(
            Some(elem.table_index),
            &elem.offset_expr,
            Elements::Functions(Cow::Borrowed(&elem.func_indices)),
        );
    }
    let mut declared_refs: Vec<u32> = Vec::new();
    if use_reg_table {
        declared_refs.push(rt_miss_idx);
        for w_off in 0..exported_funcs.len() {
            declared_refs.push(rt_stub_base + w_off as u32);
        }
        elem_sec.declared(Elements::Functions(std::borrow::Cow::Borrowed(
            &declared_refs,
        )));
    }

    let mut out_mod = EncModule::new();
    out_mod.section(&type_sec);
    out_mod.section(&import_sec);
    out_mod.section(&func_sec);
    if !table_sec.is_empty() {
        out_mod.section(&table_sec);
    }
    out_mod.section(&global_sec);
    out_mod.section(&export_sec);
    if !elem_sec.is_empty() {
        out_mod.section(&elem_sec);
    }
    if !branch_hints_sec.is_empty() {
        out_mod.section(&branch_hints_sec);
    }
    out_mod.section(&code_sec);

    Ok(Some((out_mod.finish(), stats)))
}

/// Load all `.wasm` micro-modules from a directory (sorted naturally by trailing numeric
/// index or filename, skipping any previously generated `super*.wasm` or `harness*.wasm`).
pub fn load_wasm_dir(dir: &Path) -> Result<Vec<InputModule>> {
    let mut entries: Vec<(usize, String, std::path::PathBuf)> = Vec::new();
    for ent in std::fs::read_dir(dir)
        .with_context(|| format!("failed to read directory {}", dir.display()))?
    {
        let ent = ent?;
        let path = ent.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        if ext != "wasm" {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        if stem.starts_with("super") || stem.starts_with("harness") {
            continue;
        }
        let num_suffix = stem
            .rsplit(|c: char| !c.is_ascii_digit())
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(usize::MAX);
        entries.push((num_suffix, stem, path));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut inputs = Vec::with_capacity(entries.len());
    for (idx, (_, _, path)) in entries.into_iter().enumerate() {
        let bytes = std::fs::read(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        inputs.push(InputModule::from_bytes(bytes, idx));
    }
    Ok(inputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{CompilerKind, EngineTuning, InliningArg, OptLevelArg, RegallocArg, build_engine};
    use crate::jit_host::count_branch_hints;
    use wasm_encoder::{CustomSection, RefType};
    use wasmtime::{MemoryType as WtMemType, TableType as WtTableType};

    /// Build a synthetic kwemu-style relocatable micro-module with:
    /// - `env.memory` (mem 0, memory32)
    /// - optional `env.guest_va` (mem 1, memory32 65536..65536)
    /// - optional `env.table` (table 0, funcref)
    /// - own entry PC `own_pc` (encoded via `code_done_stop = 66` when `Some`)
    /// - optional `chainOut` exiting to `target_pc` (with `tailCallSlot` using `lt = local 10`)
    /// - optional `mem1` load/store test ops
    /// - optional `branch_hint` on an `if` instruction
    fn build_synthetic_module(
        own_pc: Option<u64>,
        exit_targets: &[u64],
        return_val: i64,
        with_guest_va: bool,
        with_table: bool,
        with_branch_hint: bool,
    ) -> Vec<u8> {
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );

        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        if with_guest_va {
            imports.import(
                "env",
                "guest_va",
                EntityType::Memory(MemoryType {
                    minimum: 65536,
                    maximum: Some(65536),
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
        }
        if with_table {
            imports.import(
                "env",
                "table",
                EntityType::Table(TableType {
                    element_type: RefType::FUNCREF,
                    minimum: 0,
                    maximum: None,
                    table64: false,
                    shared: false,
                }),
            );
        }

        let mut funcs = FunctionSection::new();
        funcs.function(0);

        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);

        // Locals: params 0..3 (i64), locals 4..10 (i64) -> l_npc=4, l_code=5, lt=10.
        let mut body = Function::new([(7, ValType::I64)]);
        let mut hints = Vec::new();

        // Optional `code_done_stop` marker so PC extractor knows our exact entry PC.
        if let Some(pc) = own_pc {
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::I64Eqz);
            if with_branch_hint {
                hints.push(EncBranchHint {
                    branch_func_offset: body.byte_len() as u32,
                    branch_hint_value: 0,
                });
            }
            body.instruction(&Instruction::If(BlockType::Empty));
            body.instruction(&Instruction::I64Const(pc as i64));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
            body.instruction(&Instruction::I64Const(0));
            body.instruction(&Instruction::Return);
            body.instruction(&Instruction::End);
        }

        // Optional mem0 + mem1 (`env.guest_va`) load/store to verify multi-memory preservation.
        if with_guest_va {
            body.instruction(&Instruction::I32Const(0));
            body.instruction(&Instruction::I32Const(0));
            body.instruction(&Instruction::I64Load(MemArg {
                offset: 8,
                align: 3,
                target: EncMemArgTarget::Memory(1),
                ordering: None,
            }));
            body.instruction(&Instruction::I64Store(MemArg {
                offset: 16,
                align: 3,
                target: EncMemArgTarget::Memory(0),
                ordering: None,
            }));
        }

        // If exit_targets is non-empty and we have a table, emit constant-PC exit(s) + `tailCallSlot`.
        // Runtime trigger: param 0 (`x`) holds `lt` (table_slot << 48); if `x != 0`, chain out!
        if !exit_targets.is_empty() && with_table {
            for &tpc in exit_targets {
                body.instruction(&Instruction::I64Const(tpc as i64));
                body.instruction(&Instruction::LocalSet(L_NPC));
                body.instruction(&Instruction::I64Const(CODE_DONE as i64));
                body.instruction(&Instruction::LocalSet(L_CODE));
            }
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::I64Const(0));
            body.instruction(&Instruction::I64Ne);
            if with_branch_hint {
                hints.push(EncBranchHint {
                    branch_func_offset: body.byte_len() as u32,
                    branch_hint_value: 1,
                });
            }
            body.instruction(&Instruction::If(BlockType::Empty));
            // Put `param 0` into `lt` (local 10), then emit exact `tailCallSlot(10)`.
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalSet(10));
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(10));
            body.instruction(&Instruction::I64Const(48));
            body.instruction(&Instruction::I64ShrU);
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            body.instruction(&Instruction::End);
        }

        body.instruction(&Instruction::I64Const(return_val));
        body.instruction(&Instruction::End);

        let mut code = CodeSection::new();
        code.function(&body);

        let mut bh_sec = BranchHints::new();
        if !hints.is_empty() {
            bh_sec.function_hints(0, hints);
        }

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        if !bh_sec.is_empty() {
            m.section(&bh_sec);
        }
        m.section(&code);
        m.finish()
    }

    fn test_cranelift_engine(branch_hinting: bool) -> wasmtime::Engine {
        build_engine(
            CompilerKind::Cranelift,
            EngineTuning {
                opt_level: OptLevelArg::Speed,
                regalloc: RegallocArg::Backtracking,
                inlining: InliningArg::No,
                enable_branch_hinting: branch_hinting,
                unwind_info: false,
                address_map: true,
                table_lazy_init: false,
                guard_before_memory: true,
                memory_init_cow: true,
                alias_analysis: true,
                licm: true,
                func_align_log2: 0,
                spectre_mitigations: false,
                pauth: true,
                parallel_compilation: true,
                pooling: false,
            },
        )
        .expect("build cranelift engine")
    }

    #[test]
    fn test_multi_memory_mem1_preserved() {
        let m0 = build_synthetic_module(Some(0x1000), &[0x2000], 11, true, true, true);
        let m1 = build_synthetic_module(Some(0x2000), &[], 22, true, true, true);
        let inputs = vec![
            InputModule::from_bytes(m0, 0),
            InputModule::from_bytes(m1, 1),
        ];

        let out = link_super_module(&inputs, &SuperLinkOptions::default()).unwrap();
        assert!(out.is_mem32);
        assert!(out.has_guest_va);
        assert!(out.has_table);
        assert_eq!(out.stats.merged_modules, 2);
        assert_eq!(out.stats.types_dedup, 1);

        // Verify `env.guest_va` import at memory 1 and `memarg.memory == 1` preserved.
        let mut saw_mem0 = false;
        let mut saw_mem1 = false;
        let mut mem1_loads = 0usize;
        for payload in Parser::new(0).parse_all(&out.super_wasm) {
            match payload.unwrap() {
                Payload::ImportSection(r) => {
                    for imp in r.into_imports() {
                        let imp = imp.unwrap();
                        if imp.module == "env" && imp.name == "memory" {
                            saw_mem0 = true;
                        }
                        if imp.module == "env" && imp.name == "guest_va" {
                            saw_mem1 = true;
                        }
                    }
                }
                Payload::CodeSectionEntry(body) => {
                    for op in body.get_operators_reader().unwrap() {
                        if let Operator::I64Load { memarg } = op.unwrap() {
                            if memarg.target == ParseMemArgTarget::Memory(1) {
                                mem1_loads += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        assert!(saw_mem0);
        assert!(saw_mem1);
        assert_eq!(mem1_loads, 2);

        // Verify Wasmtime Cranelift compiles it cleanly with multi-memory + branch hinting.
        let engine = test_cranelift_engine(true);
        let compiled = Module::new(&engine, &out.super_wasm).expect("wasmtime compile");
        assert!(compiled.imports().any(|i| i.module() == "env" && i.name() == "guest_va"));
    }

    #[test]
    fn test_branch_hints_remapped_across_uleb_growth_and_direct_call() {
        // 135 modules forces function indices >= 128 (2-byte ULEB128 encoding in `return_call`).
        let mut inputs = Vec::new();
        for i in 0..135u64 {
            let pc = 0x10000 + i * 0x100;
            let next_pc = 0x10000 + ((i + 1) % 135) * 0x100;
            let bytes = build_synthetic_module(Some(pc), &[next_pc], i as i64, false, true, true);
            inputs.push(InputModule::from_bytes(bytes, i as usize));
        }

        let out = link_super_module(&inputs, &SuperLinkOptions::default()).unwrap();
        assert_eq!(out.stats.merged_modules, 135);
        assert_eq!(out.stats.rewritten_chain_sites, 135);
        assert_eq!(out.stats.direct_call_guards, 135);
        // Each module had 2 original branch hints + 1 new LIKELY hint on the direct-call `if`.
        assert_eq!(out.stats.branch_hints_in, 270);
        assert_eq!(out.stats.branch_hints_out, 405);

        // Strict binary validator (`jit_host::count_branch_hints`) checks every single
        // offset points to an actual `if` (0x04) or `br_if` (0x0d) in strictly ascending order!
        let counted = count_branch_hints(&out.super_wasm).expect("branch hints must validate");
        assert_eq!(counted, 405);

        let engine = test_cranelift_engine(true);
        Module::new(&engine, &out.super_wasm).expect("wasmtime compile 135-mod super-module");
    }

    #[test]
    fn test_direct_return_call_and_smc_invalidation_runtime() {
        let m0 = build_synthetic_module(Some(0x1000), &[0x2000], 0xaaaa, false, true, true);
        let m1 = build_synthetic_module(Some(0x2000), &[], 0x1111, false, true, true);
        let h0 = hex::encode(Sha256::digest(&m0));
        let h1 = hex::encode(Sha256::digest(&m1));
        let inputs = vec![
            InputModule::from_bytes(m0, 0),
            InputModule::from_bytes(m1, 1),
        ];

        let out = link_super_module(&inputs, &SuperLinkOptions::default()).unwrap();
        assert_eq!(out.stats.rewritten_chain_sites, 1);
        assert_eq!(out.stats.direct_call_guards, 1);

        // Confirm an actual `ReturnCall` instruction was emitted.
        let mut direct_rc_count = 0usize;
        for payload in Parser::new(0).parse_all(&out.super_wasm) {
            if let Payload::CodeSectionEntry(body) = payload.unwrap() {
                for op in body.get_operators_reader().unwrap() {
                    if matches!(op.unwrap(), Operator::ReturnCall { .. }) {
                        direct_rc_count += 1;
                    }
                }
            }
        }
        assert_eq!(direct_rc_count, 1);

        // Instantiate and execute in real Wasmtime Store!
        let engine = test_cranelift_engine(true);
        let module = Module::new(&engine, &out.super_wasm).unwrap();
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
        let table = Table::new(
            &mut store,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();

        let manifest = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: false,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out.ordered_hashes.clone(),
            pgo_instrumented: out.pgo_instrumented,
            pgo_edge_map: out.pgo_edge_map.clone(),
            pgo_module_map: out.pgo_module_map.clone(),
            stats: out.stats.clone(),
        };
        let mut rt = SuperModuleRuntime::instantiate(
            &mut store,
            &module,
            &manifest,
            memory,
            None,
            Some(table),
        )
        .unwrap();

        let (_, f0, g0) = rt.entries[&h0].clone();
        let (_, f1, g1) = rt.entries[&h1].clone();

        // Install f0 -> slot 1, f1 -> slot 2.
        table.set(&mut store, 1, wasmtime::Ref::Func(Some(f0))).unwrap();
        rt.bind_slot(&mut store, 1, g0);
        table.set(&mut store, 2, wasmtime::Ref::Func(Some(f1))).unwrap();
        rt.bind_slot(&mut store, 2, g1);

        let f0_typed = f0.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
        // 1. Direct `return_call` fast path: `g1 == 2`, `x = (2 << 48)` -> returns 0x1111!
        let res1 = f0_typed.call(&mut store, (2i64 << 48, 0, 0, 1)).unwrap();
        assert_eq!(res1, 0x1111);

        // 2. Prove direct call REALLY bypassed table when g1 == 2:
        //    Temporarily replace table[2] with a sentinel returning 0x9999 WITHOUT clearing g1:
        //    because g1 still equals 2, the direct `return_call $f1` fires and still returns 0x1111!
        let smc_new_fn = Func::wrap(
            &mut store,
            |_: i64, _: i64, _: i64, _: i64| -> i64 { 0x2222 },
        );
        table
            .set(&mut store, 2, wasmtime::Ref::Func(Some(smc_new_fn)))
            .unwrap();
        let res_direct_proof = f0_typed.call(&mut store, (2i64 << 48, 0, 0, 1)).unwrap();
        assert_eq!(res_direct_proof, 0x1111, "direct return_call should bypass env.table while g1 == 2");

        // 3. Now perform proper SMC invalidation (`clear_slot(2)` resets `$g_tidx_1 = 0`):
        //    The SAME call with `lt = (2 << 48)` MUST fall back to `return_call_indirect`
        //    and execute `smc_new_fn`, returning `0x2222` with ZERO stale code!
        rt.clear_slot(&mut store, 2);
        let res_after_smc = f0_typed.call(&mut store, (2i64 << 48, 0, 0, 1)).unwrap();
        assert_eq!(res_after_smc, 0x2222, "SMC invalidation must reset witness global and fall back to table");
    }

    #[test]
    fn test_pgo_tarjan_scc_pettis_hansen_layout() {
        // M0, M1: cold isolated modules. M2 -> M3 -> M4 <-> M5 (hot cycle at end of compile order).
        let m0 = build_synthetic_module(Some(0x1000), &[], 0, false, true, false);
        let m1 = build_synthetic_module(Some(0x2000), &[], 1, false, true, false);
        let m2 = build_synthetic_module(Some(0x3000), &[0x4000, 0x4000], 2, false, true, false);
        let m3 = build_synthetic_module(Some(0x4000), &[0x5000, 0x5000], 3, false, true, false);
        let m4 = build_synthetic_module(Some(0x5000), &[0x6000, 0x6000, 0x6000], 4, false, true, false);
        let m5 = build_synthetic_module(Some(0x6000), &[0x5000, 0x5000, 0x5000], 5, false, true, false);

        let h4 = hex::encode(Sha256::digest(&m4));
        let h5 = hex::encode(Sha256::digest(&m5));

        // Scramble naive compile order so hot cycle {M4, M5} and chain M2 -> M3 -> M4
        // are separated by cold isolated modules M0, M1.
        let inputs = vec![
            InputModule::from_bytes(m4, 0),
            InputModule::from_bytes(m0, 1),
            InputModule::from_bytes(m2, 2),
            InputModule::from_bytes(m1, 3),
            InputModule::from_bytes(m5, 4),
            InputModule::from_bytes(m3, 5),
        ];

        let out = link_super_module(&inputs, &SuperLinkOptions::default()).unwrap();
        assert_eq!(out.stats.merged_modules, 6);
        assert_eq!(out.stats.multi_node_sccs, 1);
        assert_eq!(out.stats.scc_count, 5); // {M4,M5} + 4 singletons
        // Hot cycle {M4, M5} should be placed adjacent!
        let pos4 = out.ordered_hashes.iter().position(|h| h == &h4).unwrap();
        let pos5 = out.ordered_hashes.iter().position(|h| h == &h5).unwrap();
        assert_eq!(pos4.abs_diff(pos5), 1, "hot SCC cycle members must be adjacent");
        assert!(
            out.stats.pgo_mean_span_bytes < out.stats.naive_mean_span_bytes,
            "expected PGO mean span ({}) < naive mean span ({})",
            out.stats.pgo_mean_span_bytes,
            out.stats.naive_mean_span_bytes
        );
    }

    fn attach_ro_sealed_section(wasm: &[u8]) -> Vec<u8> {
        let mut out = wasm.to_vec();
        let sec = CustomSection {
            name: std::borrow::Cow::Borrowed(RO_SEALED_CUSTOM_SECTION),
            data: std::borrow::Cow::Borrowed(&[1u8]),
        };
        wasm_encoder::Section::append_to(&sec, &mut out);
        out
    }

    #[test]
    fn test_ro_sealed_guarded_return_call_and_clear_slot_fallback() {
        // Two RO-sealed modules (m_ro_caller -> m_ro_callee, with `"kwemu.ro"`) AND two
        // writable/SMC modules (m_smc_caller -> m_smc_callee, no `"kwemu.ro"`) linked together.
        // Every direct `return_call` MUST retain `$tidx_local == $g_tidx` + `return_call_indirect`
        // fallback so `clear_slot()` on SMC upgrade OR clock eviction never runs stale `$f_{tm}`.
        let m_ro_caller = attach_ro_sealed_section(&build_synthetic_module(
            Some(0x10000),
            &[0x11000],
            0x0001,
            false,
            true,
            true,
        ));
        let m_ro_callee = attach_ro_sealed_section(&build_synthetic_module(
            Some(0x11000),
            &[],
            0x7777,
            false,
            true,
            true,
        ));
        let m_smc_caller =
            build_synthetic_module(Some(0x20000), &[0x21000], 0x0002, false, true, true);
        let m_smc_callee = build_synthetic_module(Some(0x21000), &[], 0x3333, false, true, true);

        // Also include a RegionV1-like module with 2 stop PCs and NO `"kwemu.ro"` section
        // to prove `ro_sealed` is strictly driven by `"kwemu.ro"` (never heuristic!).
        let m_region_no_ro = {
            let mut types = TypeSection::new();
            types.ty().function(
                [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
                [ValType::I64],
            );
            let mut imports = ImportSection::new();
            imports.import(
                "env",
                "memory",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: None,
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "table",
                EntityType::Table(TableType {
                    element_type: RefType::FUNCREF,
                    minimum: 0,
                    maximum: None,
                    table64: false,
                    shared: false,
                }),
            );
            let mut funcs = FunctionSection::new();
            funcs.function(0);
            let mut exports = ExportSection::new();
            exports.export("f", ExportKind::Func, 0);
            let mut body = Function::new([(7, ValType::I64)]);
            for pc in [0x50000u64, 0x50010u64] {
                body.instruction(&Instruction::I64Const(pc as i64));
                body.instruction(&Instruction::LocalSet(L_NPC));
                body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
                body.instruction(&Instruction::LocalSet(L_CODE));
            }
            body.instruction(&Instruction::I64Const(0));
            body.instruction(&Instruction::End);
            let mut code = CodeSection::new();
            code.function(&body);
            let mut m = EncModule::new();
            m.section(&types);
            m.section(&imports);
            m.section(&funcs);
            m.section(&exports);
            m.section(&code);
            m.finish()
        };

        let h_ro_caller = hex::encode(Sha256::digest(&m_ro_caller));
        let h_ro_callee = hex::encode(Sha256::digest(&m_ro_callee));
        let h_smc_caller = hex::encode(Sha256::digest(&m_smc_caller));
        let h_smc_callee = hex::encode(Sha256::digest(&m_smc_callee));

        let inputs = vec![
            InputModule::from_bytes(m_ro_caller, 0),
            InputModule::from_bytes(m_ro_callee, 1),
            InputModule::from_bytes(m_smc_caller, 2),
            InputModule::from_bytes(m_smc_callee, 3),
            InputModule::from_bytes(m_region_no_ro, 4),
        ];

        let out = link_super_module(&inputs, &SuperLinkOptions::default()).unwrap();
        assert_eq!(
            out.stats.ro_sealed_modules, 2,
            "only modules with explicit \"kwemu.ro\" custom section may be marked ro_sealed"
        );
        assert_eq!(
            out.stats.ro_uncond_return_calls, 0,
            "no unguarded direct return_call may bypass $g_tidx witness"
        );
        assert_eq!(out.stats.ro_pc_direct_calls, 1);
        assert_eq!(out.stats.direct_call_guards, 2);
        assert_eq!(out.stats.rewritten_chain_sites, 2);

        // Validate branch hints strictly.
        let bh = count_branch_hints(&out.super_wasm).expect("branch hints must validate");
        assert_eq!(bh, out.stats.branch_hints_out as u64);

        // Inspect per-function Wasm instructions:
        // BOTH RO caller and SMC caller MUST have 1 ReturnCall, 1 GlobalGet, 1 ReturnCallIndirect!
        let ro_caller_ord = out
            .ordered_hashes
            .iter()
            .position(|h| h == &h_ro_caller)
            .unwrap();
        let smc_caller_ord = out
            .ordered_hashes
            .iter()
            .position(|h| h == &h_smc_caller)
            .unwrap();
        let mut func_idx = 0usize;
        for payload in Parser::new(0).parse_all(&out.super_wasm) {
            if let Payload::CodeSectionEntry(body) = payload.unwrap() {
                let mut n_rc = 0;
                let mut n_rci = 0;
                let mut n_gg = 0;
                for op in body.get_operators_reader().unwrap() {
                    match op.unwrap() {
                        Operator::ReturnCall { .. } => n_rc += 1,
                        Operator::ReturnCallIndirect { .. } => n_rci += 1,
                        Operator::GlobalGet { .. } => n_gg += 1,
                        _ => {}
                    }
                }
                if func_idx == ro_caller_ord {
                    assert_eq!(n_rc, 1, "RO->RO must emit guarded direct return_call");
                    assert_eq!(n_gg, 1, "RO->RO must keep $g_tidx witness check");
                    assert_eq!(n_rci, 1, "RO->RO must keep return_call_indirect fallback");
                } else if func_idx == smc_caller_ord {
                    assert_eq!(n_rc, 1, "SMC->SMC must emit guarded direct return_call");
                    assert_eq!(n_gg, 1, "SMC->SMC must keep $g_tidx SMC witness load");
                    assert_eq!(n_rci, 1, "SMC->SMC must keep return_call_indirect fallback");
                }
                func_idx += 1;
            }
        }

        // Live Wasmtime runtime verification!
        let engine = test_cranelift_engine(true);
        let module = Module::new(&engine, &out.super_wasm).unwrap();
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
        let table = Table::new(
            &mut store,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();
        let manifest = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: false,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out.ordered_hashes.clone(),
            pgo_instrumented: out.pgo_instrumented,
            pgo_edge_map: out.pgo_edge_map.clone(),
            pgo_module_map: out.pgo_module_map.clone(),
            stats: out.stats.clone(),
        };
        let mut rt = SuperModuleRuntime::instantiate(
            &mut store,
            &module,
            &manifest,
            memory,
            None,
            Some(table),
        )
        .unwrap();

        let (_, f_ro_caller, g_ro_caller) = rt.entries[&h_ro_caller].clone();
        let (_, f_ro_callee, g_ro_callee) = rt.entries[&h_ro_callee].clone();
        let (_, f_smc_caller, g_smc_caller) = rt.entries[&h_smc_caller].clone();
        let (_, f_smc_callee, g_smc_callee) = rt.entries[&h_smc_callee].clone();

        // Bind RO caller (slot 1) and RO callee (slot 2).
        table
            .set(&mut store, 1, wasmtime::Ref::Func(Some(f_ro_caller)))
            .unwrap();
        rt.bind_slot(&mut store, 1, g_ro_caller);
        table
            .set(&mut store, 2, wasmtime::Ref::Func(Some(f_ro_callee)))
            .unwrap();
        rt.bind_slot(&mut store, 2, g_ro_callee);
        // Bind SMC caller (slot 3) and SMC callee (slot 4).
        table
            .set(&mut store, 3, wasmtime::Ref::Func(Some(f_smc_caller)))
            .unwrap();
        rt.bind_slot(&mut store, 3, g_smc_caller);
        table
            .set(&mut store, 4, wasmtime::Ref::Func(Some(f_smc_callee)))
            .unwrap();
        rt.bind_slot(&mut store, 4, g_smc_callee);

        // 1. RO caller hits guarded direct return_call -> returns 0x7777!
        let f_ro = f_ro_caller
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        assert_eq!(f_ro.call(&mut store, (2i64 << 48, 0, 0, 1)).unwrap(), 0x7777);

        // 2. Evicting/upgrading RO callee via `clear_slot(2)` MUST fall back to
        //    `return_call_indirect` and invoke the replacement function (0x8888),
        //    NEVER executing stale `$f_ro_callee` (`[P0-2]`)!
        let replaced_ro = Func::wrap(
            &mut store,
            |_: i64, _: i64, _: i64, _: i64| -> i64 { 0x8888 },
        );
        rt.clear_slot(&mut store, 2);
        table
            .set(&mut store, 2, wasmtime::Ref::Func(Some(replaced_ro)))
            .unwrap();
        assert_eq!(
            f_ro.call(&mut store, (2i64 << 48, 0, 0, 1)).unwrap(),
            0x8888,
            "RO-sealed target slot must fall back cleanly to return_call_indirect after clear_slot"
        );

        // 3. SMC caller hits guarded direct call -> returns 0x3333!
        let f_smc = f_smc_caller
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        assert_eq!(
            f_smc.call(&mut store, (4i64 << 48, 0, 0, 1)).unwrap(),
            0x3333
        );

        // 4. SMC invalidation via `clear_slot(4)` + installing patched code -> falls back to 0x4444!
        let patched_smc = Func::wrap(
            &mut store,
            |_: i64, _: i64, _: i64, _: i64| -> i64 { 0x4444 },
        );
        rt.clear_slot(&mut store, 4);
        table
            .set(&mut store, 4, wasmtime::Ref::Func(Some(patched_smc)))
            .unwrap();
        assert_eq!(
            f_smc.call(&mut store, (4i64 << 48, 0, 0, 1)).unwrap(),
            0x4444,
            "writable/SMC module must fall back cleanly after clear_slot"
        );
    }

    /// Build a kwemu-accurate module with `block $leave` `chainOut` + `x[32]=l_npc` epilogue
    /// for testing `BL`/`RET` native Wasm `call` / `return` pairing.
    ///
    /// Layout in linear memory 0 (`x = 0`, `cpu = 0x1000`):
    /// - `[0]` = `regs.x[0]` (accumulator)
    /// - `[240]` = `regs.x[30]` (link register)
    /// - `[256]` = `regs.pc` (`x[32]`)
    /// - `[cpu + 0]` = mini 2-entry `xfer` table:
    ///   - entry 0: `[cpu + 0] = pc0`, `[cpu + 8] = info0` (`(tidx << 48) | (ninsn << 24)`)
    ///   - entry 1: `[cpu + 16] = pc1`, `[cpu + 24] = info1`
    fn build_bl_ret_module(
        kind: &str,
        own_pc: u64,
        target_pc: u64,
        ret_pc: u64,
        ro_sealed: bool,
    ) -> Vec<u8> {
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "table",
            EntityType::Table(TableType {
                element_type: RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);

        // Locals:
        //   0..3 = params (x, cpu, irqp, l_jl)
        //   4 = l_npc, 5 = l_code, 6 = l_va (ninsn), 7..9 = core, 10 = lt, 11 = x30_local
        //   12 = l_x32 (i32), 13 = l_cpu32 (i32)
        let mut body = Function::new([(8, ValType::I64), (2, ValType::I32)]);
        let mut hints = Vec::new();
        let ma = |off: u64| MemArg {
            offset: off,
            align: 3,
            target: EncMemArgTarget::Memory(0),
            ordering: None,
        };

        // Init l_x32 (12) and l_cpu32 (13).
        body.instruction(&Instruction::LocalGet(0));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(12));
        body.instruction(&Instruction::LocalGet(1));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(13));

        // Own PC marker via `code_done_stop = 66` (cold path when `cpu == 0`).
        body.instruction(&Instruction::LocalGet(1));
        body.instruction(&Instruction::I64Eqz);
        hints.push(EncBranchHint {
            branch_func_offset: body.byte_len() as u32,
            branch_hint_value: 0,
        });
        body.instruction(&Instruction::If(BlockType::Empty));
        body.instruction(&Instruction::I64Const(own_pc as i64));
        body.instruction(&Instruction::LocalSet(L_NPC));
        body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
        body.instruction(&Instruction::LocalSet(L_CODE));
        body.instruction(&Instruction::I64Const(0));
        body.instruction(&Instruction::Return);
        body.instruction(&Instruction::End);

        match kind {
            "caller" => {
                // Simulate `BL target_pc` (sets x30_local = ret_pc, stores to [x+240],
                // sets l_npc = target_pc, l_code = CODE_DONE).
                body.instruction(&Instruction::I64Const(ret_pc as i64));
                body.instruction(&Instruction::LocalSet(11));
                body.instruction(&Instruction::I64Const(target_pc as i64));
                body.instruction(&Instruction::LocalSet(L_NPC));
                body.instruction(&Instruction::I64Const(CODE_DONE as i64));
                body.instruction(&Instruction::LocalSet(L_CODE));
                // Epilogue: store x30 to [l_x32 + 240].
                body.instruction(&Instruction::LocalGet(12));
                body.instruction(&Instruction::LocalGet(11));
                body.instruction(&Instruction::I64Store(ma(240)));
            }
            "leaf" => {
                // Prologue: load x30 from [l_x32 + 240] into local 11.
                body.instruction(&Instruction::LocalGet(12));
                body.instruction(&Instruction::I64Load(ma(240)));
                body.instruction(&Instruction::LocalSet(11));
                // If l_jl < 10 -> simulate EV_BUDGET (`CODE_DONE_STOP = 66`)!
                body.instruction(&Instruction::LocalGet(3));
                body.instruction(&Instruction::I64Const(10));
                body.instruction(&Instruction::I64LtU);
                hints.push(EncBranchHint {
                    branch_func_offset: body.byte_len() as u32,
                    branch_hint_value: 0,
                });
                body.instruction(&Instruction::If(BlockType::Empty));
                body.instruction(&Instruction::I64Const(own_pc as i64));
                body.instruction(&Instruction::LocalSet(L_NPC));
                body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
                body.instruction(&Instruction::LocalSet(L_CODE));
                body.instruction(&Instruction::Else);
                // Normal leaf body: regs.x[0] += 100, l_jl -= 3, then `RET` (untag x30 -> l_npc)!
                body.instruction(&Instruction::LocalGet(12));
                body.instruction(&Instruction::LocalGet(12));
                body.instruction(&Instruction::I64Load(ma(0)));
                body.instruction(&Instruction::I64Const(100));
                body.instruction(&Instruction::I64Add);
                body.instruction(&Instruction::I64Store(ma(0)));
                body.instruction(&Instruction::LocalGet(3));
                body.instruction(&Instruction::I64Const(3));
                body.instruction(&Instruction::I64Sub);
                body.instruction(&Instruction::LocalSet(3));
                // Exact `branch.zig` untag(x30) + CODE_DONE sequence:
                body.instruction(&Instruction::LocalGet(11));
                body.instruction(&Instruction::LocalTee(L_NPC));
                body.instruction(&Instruction::I64Const(8));
                body.instruction(&Instruction::I64Shl);
                body.instruction(&Instruction::I64Const(8));
                body.instruction(&Instruction::I64ShrS);
                body.instruction(&Instruction::LocalGet(L_NPC));
                body.instruction(&Instruction::I64And);
                body.instruction(&Instruction::LocalSet(L_NPC));
                body.instruction(&Instruction::I64Const(CODE_DONE as i64));
                body.instruction(&Instruction::LocalSet(L_CODE));
                body.instruction(&Instruction::End);
            }
            "cont" => {
                // Continuation at `ret_pc`: regs.x[0] += 7, return `(l_jl << 8) | CODE_DONE`.
                body.instruction(&Instruction::LocalGet(12));
                body.instruction(&Instruction::LocalGet(12));
                body.instruction(&Instruction::I64Load(ma(0)));
                body.instruction(&Instruction::I64Const(7));
                body.instruction(&Instruction::I64Add);
                body.instruction(&Instruction::I64Store(ma(0)));
                body.instruction(&Instruction::LocalGet(3));
                body.instruction(&Instruction::I64Const(8));
                body.instruction(&Instruction::I64Shl);
                body.instruction(&Instruction::I64Const(CODE_DONE as i64));
                body.instruction(&Instruction::I64Or);
                body.instruction(&Instruction::End);
            }
            _ => unreachable!(),
        }

        if kind == "caller" || kind == "leaf" {
            // Exact `chainOut` `block $leave` matching `jitcore.zig`:
            body.instruction(&Instruction::Block(BlockType::Empty));
            body.instruction(&Instruction::LocalGet(L_CODE));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::I64Sub);
            body.instruction(&Instruction::I64Const(2));
            body.instruction(&Instruction::I64GeU);
            hints.push(EncBranchHint {
                branch_func_offset: body.byte_len() as u32,
                branch_hint_value: 0,
            });
            body.instruction(&Instruction::BrIf(0));

            if kind == "leaf" {
                // If `leaf` ever executes `chainOut` instead of fast native `return`,
                // poison `regs.x[0] += 90000` so the test immediately catches any failure to
                // take the native Wasm `return` (RAS) path!
                body.instruction(&Instruction::LocalGet(12));
                body.instruction(&Instruction::LocalGet(12));
                body.instruction(&Instruction::I64Load(ma(0)));
                body.instruction(&Instruction::I64Const(90000));
                body.instruction(&Instruction::I64Add);
                body.instruction(&Instruction::I64Store(ma(0)));
            }

            // Mini 2-entry `xfer` probe at `[cpu + 0..32]`
            body.instruction(&Instruction::LocalGet(13));
            body.instruction(&Instruction::I64Load(ma(0)));
            body.instruction(&Instruction::LocalGet(L_NPC));
            body.instruction(&Instruction::I64Eq);
            body.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            body.instruction(&Instruction::LocalGet(13));
            body.instruction(&Instruction::I64Load(ma(8)));
            body.instruction(&Instruction::Else);
            body.instruction(&Instruction::LocalGet(13));
            body.instruction(&Instruction::I64Load(ma(16)));
            body.instruction(&Instruction::LocalGet(L_NPC));
            body.instruction(&Instruction::I64Ne);
            body.instruction(&Instruction::BrIf(1));
            body.instruction(&Instruction::LocalGet(13));
            body.instruction(&Instruction::I64Load(ma(24)));
            body.instruction(&Instruction::End);
            body.instruction(&Instruction::LocalSet(10)); // lt

            // Charge target ninsn = (lt >> 24) & 0xff against l_jl
            body.instruction(&Instruction::LocalGet(10));
            body.instruction(&Instruction::I64Const(24));
            body.instruction(&Instruction::I64ShrU);
            body.instruction(&Instruction::I64Const(0xff));
            body.instruction(&Instruction::I64And);
            body.instruction(&Instruction::LocalSet(6));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(6));
            body.instruction(&Instruction::I64LtU);
            body.instruction(&Instruction::BrIf(0));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(6));
            body.instruction(&Instruction::I64Sub);
            body.instruction(&Instruction::LocalSet(3));

            // Exact `tailCallSlot(10)`:
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(10));
            body.instruction(&Instruction::I64Const(48));
            body.instruction(&Instruction::I64ShrU);
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            body.instruction(&Instruction::End); // end block $leave

            // Epilogue fallback: store x[32] = l_npc, return (l_jl << 8) | l_code
            body.instruction(&Instruction::LocalGet(12));
            body.instruction(&Instruction::LocalGet(L_NPC));
            body.instruction(&Instruction::I64Store(ma(256)));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::I64Const(8));
            body.instruction(&Instruction::I64Shl);
            body.instruction(&Instruction::LocalGet(L_CODE));
            body.instruction(&Instruction::I64Or);
            body.instruction(&Instruction::End);
        }

        let mut code = CodeSection::new();
        code.function(&body);
        let mut bh_sec = BranchHints::new();
        if !hints.is_empty() {
            bh_sec.function_hints(0, hints);
        }
        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        if !bh_sec.is_empty() {
            m.section(&bh_sec);
        }
        m.section(&code);
        let bytes = m.finish();
        if ro_sealed {
            attach_ro_sealed_section(&bytes)
        } else {
            bytes
        }
    }

    #[test]
    fn test_bl_ret_native_wasm_call_and_abnormal_exit_parity() {
        let m_caller = build_bl_ret_module("caller", 0x1000, 0x2000, 0x1004, false);
        let m_leaf = build_bl_ret_module("leaf", 0x2000, 0, 0, false);
        let m_cont = build_bl_ret_module("cont", 0x1004, 0, 0, false);

        let h_caller = hex::encode(Sha256::digest(&m_caller));
        let h_leaf = hex::encode(Sha256::digest(&m_leaf));
        let h_cont = hex::encode(Sha256::digest(&m_cont));

        let inputs = vec![
            InputModule::from_bytes(m_caller, 0),
            InputModule::from_bytes(m_leaf, 1),
            InputModule::from_bytes(m_cont, 2),
        ];

        let out = link_super_module(&inputs, &SuperLinkOptions::default()).unwrap();
        assert_eq!(out.stats.bl_native_call_sites, 1);
        assert_eq!(out.stats.ret_fast_return_funcs, 1);

        // Verify strict branch hint validation AND that a real native Wasm `Call` was emitted!
        let bh = count_branch_hints(&out.super_wasm).expect("branch hints must validate");
        assert_eq!(bh, out.stats.branch_hints_out as u64);
        let mut saw_native_call = false;
        for payload in Parser::new(0).parse_all(&out.super_wasm) {
            if let Payload::CodeSectionEntry(body) = payload.unwrap() {
                for op in body.get_operators_reader().unwrap() {
                    if matches!(op.unwrap(), Operator::Call { .. }) {
                        saw_native_call = true;
                    }
                }
            }
        }
        assert!(
            saw_native_call,
            "BL/RET pairing must emit native Wasm `call` (hardware RAS)"
        );

        // Instantiate and run live in Wasmtime!
        let engine = test_cranelift_engine(true);
        let module = Module::new(&engine, &out.super_wasm).unwrap();
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
        let table = Table::new(
            &mut store,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();
        let manifest = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: false,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out.ordered_hashes.clone(),
            pgo_instrumented: out.pgo_instrumented,
            pgo_edge_map: out.pgo_edge_map.clone(),
            pgo_module_map: out.pgo_module_map.clone(),
            stats: out.stats.clone(),
        };
        let mut rt = SuperModuleRuntime::instantiate(
            &mut store,
            &module,
            &manifest,
            memory,
            None,
            Some(table),
        )
        .unwrap();

        let (_, f_caller, g_caller) = rt.entries[&h_caller].clone();
        let (_, f_leaf, g_leaf) = rt.entries[&h_leaf].clone();
        let (_, f_cont, g_cont) = rt.entries[&h_cont].clone();

        table
            .set(&mut store, 1, wasmtime::Ref::Func(Some(f_caller)))
            .unwrap();
        rt.bind_slot(&mut store, 1, g_caller);
        table
            .set(&mut store, 2, wasmtime::Ref::Func(Some(f_leaf)))
            .unwrap();
        rt.bind_slot(&mut store, 2, g_leaf);
        table
            .set(&mut store, 3, wasmtime::Ref::Func(Some(f_cont)))
            .unwrap();
        rt.bind_slot(&mut store, 3, g_cont);

        // Populate mini `xfer` table at `cpu = 0x1000`:
        //   entry 0: pc = 0x2000 (leaf), slot = 2, ninsn = 5
        //   entry 1: pc = 0x1004 (cont), slot = 3, ninsn = 2
        let cpu_addr: usize = 0x1000;
        {
            let mem = memory.data_mut(&mut store);
            let info_leaf: u64 = (2u64 << 48) | (5u64 << 24);
            let info_cont: u64 = (3u64 << 48) | (2u64 << 24);
            mem[cpu_addr..cpu_addr + 8].copy_from_slice(&0x2000u64.to_le_bytes());
            mem[cpu_addr + 8..cpu_addr + 16].copy_from_slice(&info_leaf.to_le_bytes());
            mem[cpu_addr + 16..cpu_addr + 24].copy_from_slice(&0x1004u64.to_le_bytes());
            mem[cpu_addr + 24..cpu_addr + 32].copy_from_slice(&info_cont.to_le_bytes());
        }

        let caller_typed = f_caller
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();

        // 1. Normal BL -> leaf RET (native RAS!) -> continuation:
        //    jl: 100 - 5 (leaf entry) - 3 (leaf body) - 2 (cont entry) = 90
        //    regs.x[0]: 0 + 100 (leaf) + 7 (cont) = 107 (NO +90000 poison from leaf's chainOut!)
        //    regs.x[30]: 0x1004 (exact architectural x30!)
        let res1 = caller_typed
            .call(&mut store, (0, cpu_addr as i64, 0x2000, 100))
            .unwrap();
        assert_eq!(res1, (90i64 << 8) | (CODE_DONE as i64));
        {
            let mem = memory.data(&store);
            let x0 = u64::from_le_bytes(mem[0..8].try_into().unwrap());
            let x30 = u64::from_le_bytes(mem[240..248].try_into().unwrap());
            assert_eq!(
                x0, 107,
                "leaf must return via native Wasm return (skipping leaf chainOut poison)"
            );
            assert_eq!(x30, 0x1004, "exact x30 link address must be preserved");
        }

        // 2. Callee abnormal exit (`EV_BUDGET` -> `CODE_DONE_STOP = 66`):
        //    jl = 12 -> caller charges 5 -> leaf enters with jl = 7 < 10 -> returns `(7 << 8) | 66`
        //    with `x[32] = 0x2000`, and cleanly restores `$g_leaf_ret_pc` & `$g_call_depth`!
        memory.data_mut(&mut store)[0..8].copy_from_slice(&0u64.to_le_bytes());
        let res_budget = caller_typed
            .call(&mut store, (0, cpu_addr as i64, 0x2000, 12))
            .unwrap();
        assert_eq!(res_budget, (7i64 << 8) | (CODE_DONE_STOP as i64));
        {
            let mem = memory.data(&store);
            let pc = u64::from_le_bytes(mem[256..264].try_into().unwrap());
            assert_eq!(pc, 0x2000, "EV_BUDGET exit must preserve exact callee PC");
        }

        // 3. Re-run normal call after abnormal unwind to verify `$g_leaf_ret_pc` & `$g_call_depth`
        //    were cleanly restored (zero state leak!).
        memory.data_mut(&mut store)[0..8].copy_from_slice(&0u64.to_le_bytes());
        let res2 = caller_typed
            .call(&mut store, (0, cpu_addr as i64, 0x2000, 100))
            .unwrap();
        assert_eq!(res2, (90i64 << 8) | (CODE_DONE as i64));
        let x0_after = u64::from_le_bytes(memory.data(&store)[0..8].try_into().unwrap());
        assert_eq!(x0_after, 107);

        // 4. SMC invalidation (`clear_slot(2)` on writable leaf callee):
        //    Must bypass native `call $f_leaf` and fall back to `return_call_indirect`!
        let smc_leaf = Func::wrap(
            &mut store,
            |_: i64, _: i64, _: i64, _: i64| -> i64 { 0x5555 },
        );
        rt.clear_slot(&mut store, 2);
        table
            .set(&mut store, 2, wasmtime::Ref::Func(Some(smc_leaf)))
            .unwrap();
        let res_smc = caller_typed
            .call(&mut store, (0, cpu_addr as i64, 0x2000, 100))
            .unwrap();
        assert_eq!(
            res_smc, 0x5555,
            "SMC invalidation on writable leaf callee must bypass native call and use env.table"
        );
    }

    #[test]
    fn test_ro_sealed_two_target_guarded_dispatch_and_eviction_fallback() {
        // An RO-sealed caller exiting to TWO unique-owner RO-sealed callees MUST keep
        // `$g_tidx` witness guards AND `return_call_indirect` fallback so clock eviction
        // or `mprotect` SMC upgrade (`clear_slot`) never jumps into stale `$f0`/`$f1`.
        let m_caller = attach_ro_sealed_section(&build_synthetic_module(
            Some(0x30000),
            &[0x31000, 0x32000],
            0x0001,
            false,
            true,
            true,
        ));
        let m_t0 = attach_ro_sealed_section(&build_synthetic_module(
            Some(0x31000),
            &[],
            0xaaaa,
            false,
            true,
            true,
        ));
        let m_t1 = attach_ro_sealed_section(&build_synthetic_module(
            Some(0x32000),
            &[],
            0xbbbb,
            false,
            true,
            true,
        ));

        let h_caller = hex::encode(Sha256::digest(&m_caller));
        let h_t0 = hex::encode(Sha256::digest(&m_t0));
        let h_t1 = hex::encode(Sha256::digest(&m_t1));
        let inputs = vec![
            InputModule::from_bytes(m_caller, 0),
            InputModule::from_bytes(m_t0, 1),
            InputModule::from_bytes(m_t1, 2),
        ];

        let out = link_super_module(&inputs, &SuperLinkOptions::default()).unwrap();
        assert_eq!(out.stats.ro_sealed_modules, 3);
        assert_eq!(out.stats.ro_uncond_return_calls, 0);
        assert_eq!(out.stats.ro_pc_direct_calls, 2);
        assert_eq!(out.stats.direct_call_guards, 2);
        assert_eq!(
            count_branch_hints(&out.super_wasm).expect("valid branch hints"),
            out.stats.branch_hints_out as u64
        );

        let caller_ord = out
            .ordered_hashes
            .iter()
            .position(|h| h == &h_caller)
            .unwrap();
        let mut fi = 0usize;
        for payload in Parser::new(0).parse_all(&out.super_wasm) {
            if let Payload::CodeSectionEntry(body) = payload.unwrap() {
                if fi == caller_ord {
                    let mut n_rc = 0;
                    let mut n_rci = 0;
                    let mut n_gg = 0;
                    for op in body.get_operators_reader().unwrap() {
                        match op.unwrap() {
                            Operator::ReturnCall { .. } => n_rc += 1,
                            Operator::ReturnCallIndirect { .. } => n_rci += 1,
                            Operator::GlobalGet { .. } => n_gg += 1,
                            _ => {}
                        }
                    }
                    assert_eq!(n_rc, 2, "two-target RO caller must emit 2 guarded return_calls");
                    assert_eq!(n_gg, 2, "two-target RO caller must guard both targets via $g_tidx");
                    assert_eq!(
                        n_rci, 1,
                        "two-target RO caller must keep return_call_indirect fallback"
                    );
                }
                fi += 1;
            }
        }

        // Live runtime check: clearing either RO slot falls back to `return_call_indirect`!
        let engine = test_cranelift_engine(true);
        let module = Module::new(&engine, &out.super_wasm).unwrap();
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
        let table = Table::new(
            &mut store,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();
        let manifest = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: false,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out.ordered_hashes.clone(),
            pgo_instrumented: out.pgo_instrumented,
            pgo_edge_map: out.pgo_edge_map.clone(),
            pgo_module_map: out.pgo_module_map.clone(),
            stats: out.stats.clone(),
        };
        let mut rt = SuperModuleRuntime::instantiate(
            &mut store,
            &module,
            &manifest,
            memory,
            None,
            Some(table),
        )
        .unwrap();
        let (_, f_caller, g_caller) = rt.entries[&h_caller].clone();
        let (_, f_t0, g_t0) = rt.entries[&h_t0].clone();
        let (_, f_t1, g_t1) = rt.entries[&h_t1].clone();
        table.set(&mut store, 1, wasmtime::Ref::Func(Some(f_caller))).unwrap();
        rt.bind_slot(&mut store, 1, g_caller);
        table.set(&mut store, 2, wasmtime::Ref::Func(Some(f_t0))).unwrap();
        rt.bind_slot(&mut store, 2, g_t0);
        table.set(&mut store, 3, wasmtime::Ref::Func(Some(f_t1))).unwrap();
        rt.bind_slot(&mut store, 3, g_t1);

        let caller_fn = f_caller
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        assert_eq!(caller_fn.call(&mut store, (2i64 << 48, 0, 0, 1)).unwrap(), 0xaaaa);
        assert_eq!(caller_fn.call(&mut store, (3i64 << 48, 0, 0, 1)).unwrap(), 0xbbbb);

        // Evict slot 3 -> must fall back cleanly to replacement in table[3]!
        let repl_t1 = Func::wrap(&mut store, |_: i64, _: i64, _: i64, _: i64| -> i64 { 0xcccc });
        rt.clear_slot(&mut store, 3);
        table.set(&mut store, 3, wasmtime::Ref::Func(Some(repl_t1))).unwrap();
        assert_eq!(caller_fn.call(&mut store, (3i64 << 48, 0, 0, 1)).unwrap(), 0xcccc);
    }

    #[test]
    fn test_bl_ret_ro_callee_clear_slot_and_dyn_exit_x30_guard() {
        // 1. Verify `[P0-2]` on an RO-sealed leaf callee (`ro_sealed = true`):
        //    `clear_slot()` MUST bypass native `call $f_leaf` and fall back to `return_call_indirect`.
        let m_caller = build_bl_ret_module("caller", 0x1000, 0x2000, 0x1004, true);
        let m_leaf = build_bl_ret_module("leaf", 0x2000, 0, 0, true);
        let m_cont = build_bl_ret_module("cont", 0x1004, 0, 0, true);
        let h_caller = hex::encode(Sha256::digest(&m_caller));
        let h_leaf = hex::encode(Sha256::digest(&m_leaf));
        let h_cont = hex::encode(Sha256::digest(&m_cont));

        let out = link_super_module(
            &[
                InputModule::from_bytes(m_caller, 0),
                InputModule::from_bytes(m_leaf.clone(), 1),
                InputModule::from_bytes(m_cont.clone(), 2),
            ],
            &SuperLinkOptions::default(),
        )
        .unwrap();
        assert_eq!(out.stats.ro_sealed_modules, 3);
        assert_eq!(out.stats.bl_native_call_sites, 1);

        let engine = test_cranelift_engine(true);
        let module = Module::new(&engine, &out.super_wasm).unwrap();
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
        let table = Table::new(
            &mut store,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();
        let manifest = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: false,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out.ordered_hashes.clone(),
            pgo_instrumented: out.pgo_instrumented,
            pgo_edge_map: out.pgo_edge_map.clone(),
            pgo_module_map: out.pgo_module_map.clone(),
            stats: out.stats.clone(),
        };
        let mut rt = SuperModuleRuntime::instantiate(
            &mut store,
            &module,
            &manifest,
            memory,
            None,
            Some(table),
        )
        .unwrap();
        let (_, f_caller, g_caller) = rt.entries[&h_caller].clone();
        let (_, f_leaf, g_leaf) = rt.entries[&h_leaf].clone();
        let (_, f_cont, g_cont) = rt.entries[&h_cont].clone();
        table.set(&mut store, 1, wasmtime::Ref::Func(Some(f_caller))).unwrap();
        rt.bind_slot(&mut store, 1, g_caller);
        table.set(&mut store, 2, wasmtime::Ref::Func(Some(f_leaf))).unwrap();
        rt.bind_slot(&mut store, 2, g_leaf);
        table.set(&mut store, 3, wasmtime::Ref::Func(Some(f_cont))).unwrap();
        rt.bind_slot(&mut store, 3, g_cont);

        let cpu_addr: usize = 0x1000;
        {
            let mem = memory.data_mut(&mut store);
            let info_leaf: u64 = (2u64 << 48) | (5u64 << 24);
            let info_cont: u64 = (3u64 << 48) | (2u64 << 24);
            mem[cpu_addr..cpu_addr + 8].copy_from_slice(&0x2000u64.to_le_bytes());
            mem[cpu_addr + 8..cpu_addr + 16].copy_from_slice(&info_leaf.to_le_bytes());
            mem[cpu_addr + 16..cpu_addr + 24].copy_from_slice(&0x1004u64.to_le_bytes());
            mem[cpu_addr + 24..cpu_addr + 32].copy_from_slice(&info_cont.to_le_bytes());
        }
        let caller_typed = f_caller
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap();
        // Native BL/RET works while slot 2 is bound.
        assert_eq!(
            caller_typed.call(&mut store, (0, cpu_addr as i64, 0x2000, 100)).unwrap(),
            (90i64 << 8) | (CODE_DONE as i64)
        );
        // After `clear_slot(2)` on the RO-sealed leaf callee, must fall back to table[2]!
        let repl_leaf = Func::wrap(&mut store, |_: i64, _: i64, _: i64, _: i64| -> i64 { 0x9999 });
        rt.clear_slot(&mut store, 2);
        table.set(&mut store, 2, wasmtime::Ref::Func(Some(repl_leaf))).unwrap();
        assert_eq!(
            caller_typed.call(&mut store, (0, cpu_addr as i64, 0x2000, 100)).unwrap(),
            0x9999,
            "RO-sealed leaf callee must fall back cleanly to return_call_indirect after clear_slot"
        );

        // 2. Verify `[P2-2]`: when a caller function also contains a dynamic/indirect exit
        //    (`fn_has_dyn_exit == true`), `need_x30_check` MUST emit `i64.load offset=240`
        //    before taking the native `BL` `call`!
        let m_dyn_caller = {
            let mut types = TypeSection::new();
            types.ty().function(
                [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
                [ValType::I64],
            );
            let mut imports = ImportSection::new();
            imports.import(
                "env",
                "memory",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: None,
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "table",
                EntityType::Table(TableType {
                    element_type: RefType::FUNCREF,
                    minimum: 0,
                    maximum: None,
                    table64: false,
                    shared: false,
                }),
            );
            let mut funcs = FunctionSection::new();
            funcs.function(0);
            let mut exports = ExportSection::new();
            exports.export("f", ExportKind::Func, 0);
            let mut body = Function::new([(8, ValType::I64), (2, ValType::I32)]);
            let ma = |off: u64| MemArg {
                offset: off,
                align: 3,
                target: EncMemArgTarget::Memory(0),
                ordering: None,
            };
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::LocalSet(12));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::LocalSet(13));
            // Dynamic exit branch (`l_npc = local.get 2; l_code = 64`) -> sets `fn_has_dyn_exit = true`
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::I64Eqz);
            body.instruction(&Instruction::If(BlockType::Empty));
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
            body.instruction(&Instruction::Else);
            // Constant BL path: x30 = 0x1004, target = 0x2000
            body.instruction(&Instruction::I64Const(0x1004));
            body.instruction(&Instruction::LocalSet(11));
            body.instruction(&Instruction::I64Const(0x2000));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
            body.instruction(&Instruction::LocalGet(12));
            body.instruction(&Instruction::LocalGet(11));
            body.instruction(&Instruction::I64Store(ma(240)));
            body.instruction(&Instruction::End);
            // `chainOut` `block $leave` + `tailCallSlot(10)`
            body.instruction(&Instruction::Block(BlockType::Empty));
            body.instruction(&Instruction::LocalGet(L_CODE));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::I64Sub);
            body.instruction(&Instruction::I64Const(2));
            body.instruction(&Instruction::I64GeU);
            body.instruction(&Instruction::BrIf(0));
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(10));
            body.instruction(&Instruction::I64Const(48));
            body.instruction(&Instruction::I64ShrU);
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            body.instruction(&Instruction::End);
            body.instruction(&Instruction::LocalGet(12));
            body.instruction(&Instruction::LocalGet(L_NPC));
            body.instruction(&Instruction::I64Store(ma(256)));
            body.instruction(&Instruction::I64Const(0));
            body.instruction(&Instruction::End);
            let mut code = CodeSection::new();
            code.function(&body);
            let mut m = EncModule::new();
            m.section(&types);
            m.section(&imports);
            m.section(&funcs);
            m.section(&exports);
            m.section(&code);
            m.finish()
        };
        let h_dyn = hex::encode(Sha256::digest(&m_dyn_caller));
        let out_dyn = link_super_module(
            &[
                InputModule::from_bytes(m_dyn_caller, 0),
                InputModule::from_bytes(m_leaf, 1),
                InputModule::from_bytes(m_cont, 2),
            ],
            &SuperLinkOptions::default(),
        )
        .unwrap();
        assert_eq!(out_dyn.stats.bl_native_call_sites, 1);
        let dyn_ord = out_dyn
            .ordered_hashes
            .iter()
            .position(|h| h == &h_dyn)
            .unwrap();
        let mut fi = 0usize;
        let mut saw_x30_load_guard = false;
        for payload in Parser::new(0).parse_all(&out_dyn.super_wasm) {
            if let Payload::CodeSectionEntry(body) = payload.unwrap() {
                if fi == dyn_ord {
                    for op in body.get_operators_reader().unwrap() {
                        if let Operator::I64Load { memarg } = op.unwrap() {
                            if memarg.offset == 240
                                && memarg.target == ParseMemArgTarget::Memory(0)
                            {
                                saw_x30_load_guard = true;
                            }
                        }
                    }
                }
                fi += 1;
            }
        }
        assert!(
            saw_x30_load_guard,
            "[P2-2] caller with dynamic exit must emit i64.load offset=240 x30 guard before native BL call"
        );
    }

    /// Build a kwemu-accurate `mem32` module with canonical:
    /// - `if (cpu == 0) return 0;` warmup guard
    /// - `initPtrs` (`l_x32 = 16`, `l_cpu32 = 17`, `l_irq32 = 18`)
    /// - depth-0 prologue loads for `gpr_slots` into locals `11..11+gpr_slots.len()`
    /// - outer `block ... end` body adding `deltas[i]` to each GPR (plus optional `call_indirect` helper)
    /// - depth-0 epilogue stores for `gpr_slots`
    /// - optional `chainOut` `block $leave` with 2-entry mini `xfer` lookup at `[cpu + 0..32]`
    ///   and `tailCallSlot(10)`
    /// - optional `mem1` (`env.guest_va`) load/store
    fn build_reg_abi_worker(
        own_pc: u64,
        gpr_slots: &[u8],
        deltas: &[i64],
        next_pc: Option<u64>,
        with_guest_va: bool,
        helper_slot: Option<i32>,
    ) -> Vec<u8> {
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        if with_guest_va {
            imports.import(
                "env",
                "guest_va",
                EntityType::Memory(MemoryType {
                    minimum: 65536,
                    maximum: Some(65536),
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
        }
        imports.import(
            "env",
            "table",
            EntityType::Table(TableType {
                element_type: RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);

        // Locals:
        //   0..3 = params (x, cpu, irqp, jl)
        //   4..10 = core (l_npc=4, l_code=5, l_va=6, 7..9, lt=10)
        //   11..15 = up to 5 GPR locals (i64)
        //   16 = l_x32 (i32), 17 = l_cpu32 (i32), 18 = l_irq32 (i32)
        let mut body = Function::new([(12, ValType::I64), (3, ValType::I32)]);
        let mut hints = Vec::new();
        let ma = |off: u64| MemArg {
            offset: off,
            align: 3,
            target: EncMemArgTarget::Memory(0),
            ordering: None,
        };

        // Exact 6-op `if (cpu == 0) return 0;` warmup guard.
        body.instruction(&Instruction::LocalGet(1));
        body.instruction(&Instruction::I64Eqz);
        hints.push(EncBranchHint {
            branch_func_offset: body.byte_len() as u32,
            branch_hint_value: 0,
        });
        body.instruction(&Instruction::If(BlockType::Empty));
        body.instruction(&Instruction::I64Const(0));
        body.instruction(&Instruction::Return);
        body.instruction(&Instruction::End);

        // `initPtrs`
        body.instruction(&Instruction::LocalGet(0));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(16));
        body.instruction(&Instruction::LocalGet(1));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(17));
        body.instruction(&Instruction::LocalGet(2));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(18));

        // Depth-0 prologue loads.
        for (i, &slot) in gpr_slots.iter().enumerate() {
            body.instruction(&Instruction::LocalGet(16));
            body.instruction(&Instruction::I64Load(ma((slot as u64) * 8)));
            body.instruction(&Instruction::LocalSet(11 + i as u32));
        }

        // Main outer `block` (depth 0 -> 1)
        body.instruction(&Instruction::Block(BlockType::Empty));
        // Own-PC marker via `code_done_stop = 66` when `jl == 0`
        body.instruction(&Instruction::LocalGet(3));
        body.instruction(&Instruction::I64Eqz);
        hints.push(EncBranchHint {
            branch_func_offset: body.byte_len() as u32,
            branch_hint_value: 0,
        });
        body.instruction(&Instruction::If(BlockType::Empty));
        body.instruction(&Instruction::I64Const(own_pc as i64));
        body.instruction(&Instruction::LocalSet(L_NPC));
        body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
        body.instruction(&Instruction::LocalSet(L_CODE));
        body.instruction(&Instruction::Br(1));
        body.instruction(&Instruction::End);

        // Mutate GPR locals by `deltas`.
        for (i, &delta) in deltas.iter().enumerate() {
            if delta != 0 {
                body.instruction(&Instruction::LocalGet(11 + i as u32));
                body.instruction(&Instruction::I64Const(delta));
                body.instruction(&Instruction::I64Add);
                body.instruction(&Instruction::LocalSet(11 + i as u32));
            }
        }

        // Optional `mem1` (`env.guest_va`) load/store.
        if with_guest_va {
            body.instruction(&Instruction::I32Const(0));
            body.instruction(&Instruction::I32Const(0));
            body.instruction(&Instruction::I64Load(MemArg {
                offset: 8,
                align: 3,
                target: EncMemArgTarget::Memory(1),
                ordering: None,
            }));
            body.instruction(&Instruction::I64Store(MemArg {
                offset: 512,
                align: 3,
                target: EncMemArgTarget::Memory(0),
                ordering: None,
            }));
        }

        // Optional `call_indirect` helper (simulating `opexec.jitGeneric`: spill -> call -> reload).
        // If helper returns != 0 -> hand-back (`l_code = 1`, `l_npc = own_pc + 4`, `br 0`).
        // If helper returns == 0 -> add +1 to GPR 0 after helper to confirm reloaded value!
        if let Some(hslot) = helper_slot {
            for (i, &slot) in gpr_slots.iter().enumerate() {
                body.instruction(&Instruction::LocalGet(16));
                body.instruction(&Instruction::LocalGet(11 + i as u32));
                body.instruction(&Instruction::I64Store(ma((slot as u64) * 8)));
            }
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::I64Const(0x1234));
            body.instruction(&Instruction::I64Const(own_pc as i64));
            body.instruction(&Instruction::I32Const(hslot));
            body.instruction(&Instruction::CallIndirect {
                type_index: 0,
                table_index: 0,
            });
            for (i, &slot) in gpr_slots.iter().enumerate() {
                body.instruction(&Instruction::LocalGet(16));
                body.instruction(&Instruction::I64Load(ma((slot as u64) * 8)));
                body.instruction(&Instruction::LocalSet(11 + i as u32));
            }
            body.instruction(&Instruction::I64Const(0));
            body.instruction(&Instruction::I64Ne);
            hints.push(EncBranchHint {
                branch_func_offset: body.byte_len() as u32,
                branch_hint_value: 0,
            });
            body.instruction(&Instruction::If(BlockType::Empty));
            body.instruction(&Instruction::I64Const((own_pc + 4) as i64));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(1)); // handback op index 1
            body.instruction(&Instruction::LocalSet(L_CODE));
            body.instruction(&Instruction::Br(1));
            body.instruction(&Instruction::End);
            if !gpr_slots.is_empty() {
                body.instruction(&Instruction::LocalGet(11));
                body.instruction(&Instruction::I64Const(1));
                body.instruction(&Instruction::I64Add);
                body.instruction(&Instruction::LocalSet(11));
            }
        }

        // Set exit PC + code.
        if let Some(npc) = next_pc {
            body.instruction(&Instruction::I64Const(npc as i64));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
        } else {
            body.instruction(&Instruction::I64Const((own_pc + 4) as i64));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
        }
        body.instruction(&Instruction::End); // end main outer `block`

        // Depth-0 epilogue stores.
        for (i, &slot) in gpr_slots.iter().enumerate() {
            body.instruction(&Instruction::LocalGet(16));
            body.instruction(&Instruction::LocalGet(11 + i as u32));
            body.instruction(&Instruction::I64Store(ma((slot as u64) * 8)));
        }

        // `chainOut` `block $leave` with mini 2-entry `xfer` probe at `[cpu + 0..32]`.
        if next_pc.is_some() {
            body.instruction(&Instruction::Block(BlockType::Empty));
            body.instruction(&Instruction::LocalGet(L_CODE));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::I64Sub);
            body.instruction(&Instruction::I64Const(2));
            body.instruction(&Instruction::I64GeU);
            hints.push(EncBranchHint {
                branch_func_offset: body.byte_len() as u32,
                branch_hint_value: 0,
            });
            body.instruction(&Instruction::BrIf(0));

            // Mini 2-entry xfer probe: [cpu+0]=pc0, [cpu+8]=info0; [cpu+16]=pc1, [cpu+24]=info1
            body.instruction(&Instruction::LocalGet(17));
            body.instruction(&Instruction::I64Load(ma(0)));
            body.instruction(&Instruction::LocalGet(L_NPC));
            body.instruction(&Instruction::I64Eq);
            body.instruction(&Instruction::If(BlockType::Result(ValType::I64)));
            body.instruction(&Instruction::LocalGet(17));
            body.instruction(&Instruction::I64Load(ma(8)));
            body.instruction(&Instruction::Else);
            body.instruction(&Instruction::LocalGet(17));
            body.instruction(&Instruction::I64Load(ma(16)));
            body.instruction(&Instruction::LocalGet(L_NPC));
            body.instruction(&Instruction::I64Ne);
            body.instruction(&Instruction::BrIf(1));
            body.instruction(&Instruction::LocalGet(17));
            body.instruction(&Instruction::I64Load(ma(24)));
            body.instruction(&Instruction::End);
            body.instruction(&Instruction::LocalSet(10));

            // Decrement `jl` by 1
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::I64Const(1));
            body.instruction(&Instruction::I64Sub);
            body.instruction(&Instruction::LocalSet(3));

            // Exact `tailCallSlot(10)`:
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(10));
            body.instruction(&Instruction::I64Const(48));
            body.instruction(&Instruction::I64ShrU);
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            body.instruction(&Instruction::End);
        }

        // Store `pc` (`x[32]`) and return `(jl << 8) | l_code`.
        body.instruction(&Instruction::LocalGet(16));
        body.instruction(&Instruction::LocalGet(L_NPC));
        body.instruction(&Instruction::I64Store(ma(256)));
        body.instruction(&Instruction::LocalGet(3));
        body.instruction(&Instruction::I64Const(8));
        body.instruction(&Instruction::I64Shl);
        body.instruction(&Instruction::LocalGet(L_CODE));
        body.instruction(&Instruction::I64Or);
        body.instruction(&Instruction::End);

        let mut code = CodeSection::new();
        code.function(&body);
        let mut bh_sec = BranchHints::new();
        bh_sec.function_hints(0, hints);
        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        m.section(&bh_sec);
        m.section(&code);
        m.finish()
    }

    #[test]
    fn test_reg_abi_k3_direct_return_call_and_smc_clear_slot_fallback() {
        assert_eq!(SUPER_MANIFEST_VERSION, 3);
        // 4 GPRs: x8, x30, x0 (top-3 promoted), plus x19 (4th, stays in mem0).
        let slots = [8u8, 30, 0, 19];
        let m0 = build_reg_abi_worker(0x1000, &slots, &[10, 20, 30, 40], Some(0x2000), false, None);
        let m1 = build_reg_abi_worker(0x2000, &slots, &[100, 200, 300, 400], Some(0x3000), false, None);
        let m2 = build_reg_abi_worker(0x3000, &slots, &[1, 2, 3, 4], None, false, None);
        let h0 = hex::encode(Sha256::digest(&m0));
        let h1 = hex::encode(Sha256::digest(&m1));
        let h2 = hex::encode(Sha256::digest(&m2));

        let inputs = vec![
            InputModule::from_bytes(m0, 0),
            InputModule::from_bytes(m1, 1),
            InputModule::from_bytes(m2, 2),
        ];

        let out_k0 = link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 0).unwrap();
        let out_k3 = link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 3).unwrap();

        assert_eq!(out_k0.stats.reg_abi_k, 0);
        assert_eq!(out_k3.stats.reg_abi_k, 3);
        assert!(out_k3.stats.reg_abi_pro_loads_elim >= 9, "3 funcs * 3 promoted GPR prologue loads");
        assert!(out_k3.stats.reg_abi_epi_stores_elim >= 9, "3 funcs * 3 promoted GPR epilogue stores");
        assert!(out_k3.stats.reg_abi_direct_calls_promoted >= 2);
        assert_eq!(
            count_branch_hints(&out_k3.super_wasm).expect("valid branch hints after Reg-ABI"),
            out_k3.stats.branch_hints_out as u64
        );

        let engine = test_cranelift_engine(true);
        let run_chain = |out: &SuperLinkOutput, clear_mid: bool| -> (i64, [u64; 4], u64) {
            let module = Module::new(&engine, &out.super_wasm).unwrap();
            let mut store = Store::new(&engine, ());
            let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
            let table = Table::new(
                &mut store,
                WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
                wasmtime::Ref::Func(None),
            )
            .unwrap();
            let manifest = SuperAotManifest {
                version: SUPER_MANIFEST_VERSION,
                caps: 0,
                is_mem32: true,
                has_guest_va: false,
                has_table: true,
                engine_fingerprint: "test".into(),
                hashes: out.ordered_hashes.clone(),
                pgo_instrumented: out.pgo_instrumented,
                pgo_edge_map: out.pgo_edge_map.clone(),
                pgo_module_map: out.pgo_module_map.clone(),
                stats: out.stats.clone(),
            };
            let mut rt = SuperModuleRuntime::instantiate(
                &mut store,
                &module,
                &manifest,
                memory,
                None,
                Some(table),
            )
            .unwrap();
            let (_, f0, g0) = rt.entries[&h0].clone();
            let (_, f1, g1) = rt.entries[&h1].clone();
            let (_, f2, g2) = rt.entries[&h2].clone();
            table.set(&mut store, 1, wasmtime::Ref::Func(Some(f0))).unwrap();
            rt.bind_slot(&mut store, 1, g0);
            table.set(&mut store, 2, wasmtime::Ref::Func(Some(f1))).unwrap();
            rt.bind_slot(&mut store, 2, g1);
            table.set(&mut store, 3, wasmtime::Ref::Func(Some(f2))).unwrap();
            rt.bind_slot(&mut store, 3, g2);

            let f0_t = f0.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
            // Warmup call `f0(0, 0, 0, 0)` must return 0 cleanly without corrupting mem0!
            assert_eq!(f0_t.call(&mut store, (0, 0, 0, 0)).unwrap(), 0);

            // Set initial registers at `x = 0x100`, xfer table at `cpu = 0x1000`.
            let x_addr = 0x100usize;
            let cpu_addr = 0x1000usize;
            {
                let mem = memory.data_mut(&mut store);
                for (idx, &slot) in slots.iter().enumerate() {
                    let off = x_addr + (slot as usize) * 8;
                    let init_v = 1000u64 * (idx as u64 + 1);
                    mem[off..off + 8].copy_from_slice(&init_v.to_le_bytes());
                }
                mem[cpu_addr..cpu_addr + 8].copy_from_slice(&0x2000u64.to_le_bytes());
                mem[cpu_addr + 8..cpu_addr + 16].copy_from_slice(&(2u64 << 48).to_le_bytes());
                mem[cpu_addr + 16..cpu_addr + 24].copy_from_slice(&0x3000u64.to_le_bytes());
                mem[cpu_addr + 24..cpu_addr + 32].copy_from_slice(&(3u64 << 48).to_le_bytes());
            }

            if clear_mid {
                // SMC invalidation on slot 2: replace `table[2]` with a host callback that
                // reads the flushed GPRs from `mem0`, adds +777 to x8, and returns sentinel!
                let mem_clone = memory;
                let smc_repl = Func::wrap(
                    &mut store,
                    move |mut caller: wasmtime::Caller<'_, ()>, x: i64, _cpu: i64, _irq: i64, jl: i64| -> i64 {
                        let base = x as usize;
                        let data = mem_clone.data_mut(&mut caller);
                        let x8 = u64::from_le_bytes(data[base + 64..base + 72].try_into().unwrap());
                        data[base + 64..base + 72].copy_from_slice(&(x8 + 777).to_le_bytes());
                        (jl << 8) | 0x55
                    },
                );
                rt.clear_slot(&mut store, 2);
                table.set(&mut store, 2, wasmtime::Ref::Func(Some(smc_repl))).unwrap();
            }

            let ret = f0_t
                .call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 50))
                .unwrap();
            let data = memory.data(&store);
            let mut out_regs = [0u64; 4];
            for (idx, &slot) in slots.iter().enumerate() {
                let off = x_addr + (slot as usize) * 8;
                out_regs[idx] = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            }
            let pc = u64::from_le_bytes(data[x_addr + 256..x_addr + 264].try_into().unwrap());
            (ret, out_regs, pc)
        };

        // 1. Direct `return_call` chain: exact bit-for-bit parity between K=0 and K=3!
        let (r0, regs0, pc0) = run_chain(&out_k0, false);
        let (r3, regs3, pc3) = run_chain(&out_k3, false);
        assert_eq!(r3, r0);
        assert_eq!(regs3, regs0);
        assert_eq!(regs3, [1111, 2222, 3333, 4444]);
        assert_eq!(pc3, pc0);
        assert_eq!(pc3, 0x3004);

        // 2. SMC `clear_slot(2)` fallback: K=3 must flush promoted regs to mem0 before
        //    entering replacement function in `env.table[2]`, matching K=0 bit-for-bit!
        let (sr0, sregs0, _) = run_chain(&out_k0, true);
        let (sr3, sregs3, _) = run_chain(&out_k3, true);
        assert_eq!(sr3, sr0);
        assert_eq!(sregs3, sregs0);
        assert_eq!(sregs3, [1010 + 777, 2020, 3030, 4040]);
    }

    #[test]
    fn test_reg_abi_call_indirect_helper_spill_reload_and_handback() {
        let slots = [8u8, 30, 0];
        let m0 = build_reg_abi_worker(0x4000, &slots, &[5, 6, 7], None, false, Some(5));
        let h0 = hex::encode(Sha256::digest(&m0));
        let inputs = vec![InputModule::from_bytes(m0, 0)];

        let out_k0 = link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 0).unwrap();
        let out_k3 = link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 3).unwrap();
        assert_eq!(out_k3.stats.reg_abi_k, 3);
        assert_eq!(
            count_branch_hints(&out_k3.super_wasm).expect("valid branch hints"),
            out_k3.stats.branch_hints_out as u64
        );

        let engine = test_cranelift_engine(true);
        let run_case = |out: &SuperLinkOutput, helper_ret: i64| -> (i64, [u64; 3], u64) {
            let module = Module::new(&engine, &out.super_wasm).unwrap();
            let mut store = Store::new(&engine, ());
            let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
            let table = Table::new(
                &mut store,
                WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
                wasmtime::Ref::Func(None),
            )
            .unwrap();
            let manifest = SuperAotManifest {
                version: SUPER_MANIFEST_VERSION,
                caps: 0,
                is_mem32: true,
                has_guest_va: false,
                has_table: true,
                engine_fingerprint: "test".into(),
                hashes: out.ordered_hashes.clone(),
                pgo_instrumented: out.pgo_instrumented,
                pgo_edge_map: out.pgo_edge_map.clone(),
                pgo_module_map: out.pgo_module_map.clone(),
                stats: out.stats.clone(),
            };
            let mut rt = SuperModuleRuntime::instantiate(
                &mut store,
                &module,
                &manifest,
                memory,
                None,
                Some(table),
            )
            .unwrap();
            let (_, f0, g0) = rt.entries[&h0].clone();
            table.set(&mut store, 1, wasmtime::Ref::Func(Some(f0))).unwrap();
            rt.bind_slot(&mut store, 1, g0);

            // Install helper at `table[5]`: verifies spilled regs in mem0, mutates them, returns `helper_ret`.
            let mem_c = memory;
            let helper = Func::wrap(
                &mut store,
                move |mut caller: wasmtime::Caller<'_, ()>, x: i64, _cpu: i64, _raw: i64, _pc: i64| -> i64 {
                    let base = x as usize;
                    let data = mem_c.data_mut(&mut caller);
                    let x8 = u64::from_le_bytes(data[base + 64..base + 72].try_into().unwrap());
                    let x30 = u64::from_le_bytes(data[base + 240..base + 248].try_into().unwrap());
                    let x0 = u64::from_le_bytes(data[base..base + 8].try_into().unwrap());
                    assert_eq!((x8, x30, x0), (105, 206, 307), "call_indirect helper must see spilled promoted GPRs");
                    data[base + 64..base + 72].copy_from_slice(&(x8 + 1000).to_le_bytes());
                    data[base + 240..base + 248].copy_from_slice(&(x30 + 2000).to_le_bytes());
                    data[base..base + 8].copy_from_slice(&(x0 + 3000).to_le_bytes());
                    helper_ret
                },
            );
            table.set(&mut store, 5, wasmtime::Ref::Func(Some(helper))).unwrap();

            let x_addr = 0x100usize;
            {
                let data = memory.data_mut(&mut store);
                data[x_addr + 64..x_addr + 72].copy_from_slice(&100u64.to_le_bytes());
                data[x_addr + 240..x_addr + 248].copy_from_slice(&200u64.to_le_bytes());
                data[x_addr..x_addr + 8].copy_from_slice(&300u64.to_le_bytes());
            }
            let f0_t = f0.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
            let ret = f0_t.call(&mut store, (x_addr as i64, 0x1000, 0x2000, 20)).unwrap();
            let data = memory.data(&store);
            let regs = [
                u64::from_le_bytes(data[x_addr + 64..x_addr + 72].try_into().unwrap()),
                u64::from_le_bytes(data[x_addr + 240..x_addr + 248].try_into().unwrap()),
                u64::from_le_bytes(data[x_addr..x_addr + 8].try_into().unwrap()),
            ];
            let pc = u64::from_le_bytes(data[x_addr + 256..x_addr + 264].try_into().unwrap());
            (ret, regs, pc)
        };

        // 1. Helper returns 0 (continue -> reloads promoted regs, adds +1 to x8 -> 1106):
        assert_eq!(run_case(&out_k3, 0), run_case(&out_k0, 0));
        assert_eq!(run_case(&out_k3, 0).1, [1106, 2206, 3307]);
        // 2. Helper returns 1 (handback -> l_code=1, preserves helper-modified regs [1105, 2206, 3307]):
        assert_eq!(run_case(&out_k3, 1), run_case(&out_k0, 1));
        assert_eq!(run_case(&out_k3, 1).1, [1105, 2206, 3307]);
    }

    #[test]
    fn test_reg_abi_v2_dispatcher_and_k0_k3_k4_parity() {
        // Build a synthetic RegionV2 module:
        //   func 0 = dispatcher (0 locals, cpu==0 warmup calling clusters 1 & 2, br_table -> return_call)
        //   func 1 = cluster 1 (adds +10/+20/+30/+40 to x8/x30/x0/x19, then v2_xfer return_call func 2)
        //   func 2 = cluster 2 (adds +1/+2/+3/+4 to x8/x30/x0/x19, then exits!)
        let slots = [8u8, 30, 0, 19];
        let ma = |off: u64| MemArg {
            offset: off,
            align: 3,
            target: EncMemArgTarget::Memory(0),
            ordering: None,
        };
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "table",
            EntityType::Table(TableType {
                element_type: RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        funcs.function(0);
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);

        // func 0: v2 dispatcher
        let mut disp = Function::new(std::iter::empty::<(u32, ValType)>());
        let mut disp_hints = Vec::new();
        disp.instruction(&Instruction::LocalGet(1));
        disp.instruction(&Instruction::I64Eqz);
        disp_hints.push(EncBranchHint {
            branch_func_offset: disp.byte_len() as u32,
            branch_hint_value: 0,
        });
        disp.instruction(&Instruction::If(BlockType::Empty));
        for target in [1u32, 2] {
            for _ in 0..4 {
                disp.instruction(&Instruction::I64Const(0));
            }
            disp.instruction(&Instruction::Call(target));
            disp.instruction(&Instruction::Drop);
        }
        disp.instruction(&Instruction::I64Const(0));
        disp.instruction(&Instruction::Return);
        disp.instruction(&Instruction::End);
        disp.instruction(&Instruction::Block(BlockType::Empty));
        disp.instruction(&Instruction::Block(BlockType::Empty));
        disp.instruction(&Instruction::LocalGet(1));
        disp.instruction(&Instruction::I32WrapI64);
        disp.instruction(&Instruction::I32Load8U(MemArg {
            offset: 0,
            align: 0,
            target: EncMemArgTarget::Memory(0),
            ordering: None,
        }));
        disp.instruction(&Instruction::BrTable(std::borrow::Cow::Borrowed(&[0, 1]), 0));
        disp.instruction(&Instruction::End);
        disp.instruction(&Instruction::LocalGet(0));
        disp.instruction(&Instruction::LocalGet(1));
        disp.instruction(&Instruction::LocalGet(2));
        disp.instruction(&Instruction::LocalGet(3));
        disp.instruction(&Instruction::ReturnCall(1));
        disp.instruction(&Instruction::End);
        disp.instruction(&Instruction::LocalGet(0));
        disp.instruction(&Instruction::LocalGet(1));
        disp.instruction(&Instruction::LocalGet(2));
        disp.instruction(&Instruction::LocalGet(3));
        disp.instruction(&Instruction::ReturnCall(2));
        disp.instruction(&Instruction::End);

        let build_cluster = |deltas: [i64; 4], xfer_target: Option<u32>| -> Function {
            let mut f = Function::new([(12, ValType::I64), (3, ValType::I32)]);
            // Exact 6-op `if (cpu == 0) return 0;` warmup guard (matching `jitcore.zig`).
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64Eqz);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::Return);
            f.instruction(&Instruction::End);
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(16));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(17));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(18));
            for (i, &s) in slots.iter().enumerate() {
                f.instruction(&Instruction::LocalGet(16));
                f.instruction(&Instruction::I64Load(ma((s as u64) * 8)));
                f.instruction(&Instruction::LocalSet(11 + i as u32));
            }
            f.instruction(&Instruction::Block(BlockType::Empty));
            for (i, &d) in deltas.iter().enumerate() {
                f.instruction(&Instruction::LocalGet(11 + i as u32));
                f.instruction(&Instruction::I64Const(d));
                f.instruction(&Instruction::I64Add);
                f.instruction(&Instruction::LocalSet(11 + i as u32));
            }
            f.instruction(&Instruction::I64Const(if xfer_target.is_some() { CODE_V2_XFER as i64 } else { CODE_DONE_STOP as i64 }));
            f.instruction(&Instruction::LocalSet(L_CODE));
            f.instruction(&Instruction::I64Const(0x9000));
            f.instruction(&Instruction::LocalSet(L_NPC));
            f.instruction(&Instruction::End);
            for (i, &s) in slots.iter().enumerate() {
                f.instruction(&Instruction::LocalGet(16));
                f.instruction(&Instruction::LocalGet(11 + i as u32));
                f.instruction(&Instruction::I64Store(ma((s as u64) * 8)));
            }
            if let Some(tgt) = xfer_target {
                f.instruction(&Instruction::LocalGet(L_CODE));
                f.instruction(&Instruction::I64Const(CODE_V2_XFER as i64));
                f.instruction(&Instruction::I64Eq);
                f.instruction(&Instruction::If(BlockType::Empty));
                f.instruction(&Instruction::LocalGet(0));
                f.instruction(&Instruction::LocalGet(1));
                f.instruction(&Instruction::LocalGet(2));
                f.instruction(&Instruction::LocalGet(3));
                f.instruction(&Instruction::ReturnCall(tgt));
                f.instruction(&Instruction::End);
            }
            f.instruction(&Instruction::LocalGet(16));
            f.instruction(&Instruction::LocalGet(L_NPC));
            f.instruction(&Instruction::I64Store(ma(256)));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::I64Const(8));
            f.instruction(&Instruction::I64Shl);
            f.instruction(&Instruction::LocalGet(L_CODE));
            f.instruction(&Instruction::I64Or);
            f.instruction(&Instruction::End);
            f
        };

        let mut code = CodeSection::new();
        code.function(&disp);
        code.function(&build_cluster([10, 20, 30, 40], Some(2)));
        code.function(&build_cluster([1, 2, 3, 4], None));
        let mut bh = BranchHints::new();
        bh.function_hints(0, disp_hints);
        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        m.section(&bh);
        m.section(&code);
        let v2_bytes = m.finish();
        let hv2 = hex::encode(Sha256::digest(&v2_bytes));
        let inputs = vec![InputModule::from_bytes(v2_bytes, 0)];

        let engine = test_cranelift_engine(true);
        let mut expected = None;
        for k in [0usize, 3, 4] {
            let out = link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), k).unwrap();
            assert_eq!(out.stats.reg_abi_k, k);
            assert_eq!(
                count_branch_hints(&out.super_wasm).expect("valid branch hints"),
                out.stats.branch_hints_out as u64
            );
            let module = Module::new(&engine, &out.super_wasm).unwrap();
            let mut store = Store::new(&engine, ());
            let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
            let table = Table::new(
                &mut store,
                WtTableType::new(wasmtime::RefType::FUNCREF, 8, None).unwrap(),
                wasmtime::Ref::Func(None),
            )
            .unwrap();
            let manifest = SuperAotManifest {
                version: SUPER_MANIFEST_VERSION,
                caps: 0,
                is_mem32: true,
                has_guest_va: false,
                has_table: true,
                engine_fingerprint: "test".into(),
                hashes: out.ordered_hashes.clone(),
                pgo_instrumented: out.pgo_instrumented,
                pgo_edge_map: out.pgo_edge_map.clone(),
                pgo_module_map: out.pgo_module_map.clone(),
                stats: out.stats.clone(),
            };
            let mut rt = SuperModuleRuntime::instantiate(
                &mut store,
                &module,
                &manifest,
                memory,
                None,
                Some(table),
            )
            .unwrap();
            let (_, f0, g0) = rt.entries[&hv2].clone();
            table.set(&mut store, 1, wasmtime::Ref::Func(Some(f0))).unwrap();
            rt.bind_slot(&mut store, 1, g0);

            let f0_t = f0.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
            // Warmup call must return 0 and leave mem0[0] untouched!
            memory.data_mut(&mut store)[0..8].copy_from_slice(&0xdead_beefu64.to_le_bytes());
            assert_eq!(f0_t.call(&mut store, (0, 0, 0, 0)).unwrap(), 0);
            assert_eq!(
                u64::from_le_bytes(memory.data(&store)[0..8].try_into().unwrap()),
                0xdead_beef
            );

            let x_addr = 0x100usize;
            {
                let data = memory.data_mut(&mut store);
                for (i, &s) in slots.iter().enumerate() {
                    let off = x_addr + (s as usize) * 8;
                    data[off..off + 8].copy_from_slice(&(500u64 * (i as u64 + 1)).to_le_bytes());
                }
                data[0x1000] = 0; // dispatch to cluster 1 -> v2_xfer -> cluster 2
            }
            let ret = f0_t.call(&mut store, (x_addr as i64, 0x1000, 0x2000, 99)).unwrap();
            let data = memory.data(&store);
            let mut out_regs = [0u64; 4];
            for (i, &s) in slots.iter().enumerate() {
                let off = x_addr + (s as usize) * 8;
                out_regs[i] = u64::from_le_bytes(data[off..off + 8].try_into().unwrap());
            }
            assert_eq!(out_regs, [511, 1022, 1533, 2044]);
            if let Some(exp) = expected {
                assert_eq!((ret, out_regs), exp, "K={k} must match K=0 bit-for-bit");
            } else {
                expected = Some((ret, out_regs));
            }
        }
    }

    #[test]
    fn test_reg_abi_mem1_guest_va_preserved_and_global_config() {
        let slots = [8u8, 30, 0];
        let m0 = build_reg_abi_worker(0x7000, &slots, &[1, 2, 3], Some(0x8000), true, None);
        let m1 = build_reg_abi_worker(0x8000, &slots, &[4, 5, 6], None, true, None);
        let inputs = vec![
            InputModule::from_bytes(m0, 0),
            InputModule::from_bytes(m1, 1),
        ];

        // Verify default config & explicit K=0 vs K=3 link without mutating global state across parallel tests.
        assert_eq!(DEFAULT_SUPER_REG_ABI_K, 3);
        assert_eq!(get_reg_abi_k(), DEFAULT_SUPER_REG_ABI_K);
        let out0 = link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 0).unwrap();
        assert_eq!(out0.stats.reg_abi_k, 0);

        let out3 = link_super_module(&inputs, &SuperLinkOptions::default()).unwrap();
        assert_eq!(out3.stats.reg_abi_k, 3);
        assert!(out3.has_guest_va);
        assert_eq!(
            count_branch_hints(&out3.super_wasm).expect("valid branch hints"),
            out3.stats.branch_hints_out as u64
        );

        // Verify `env.guest_va` (memory 1) import & `memarg.memory == 1` preserved!
        let mut saw_mem1_load = 0usize;
        for payload in Parser::new(0).parse_all(&out3.super_wasm) {
            if let Payload::CodeSectionEntry(body) = payload.unwrap() {
                for op in body.get_operators_reader().unwrap() {
                    if let Operator::I64Load { memarg } = op.unwrap() {
                        if memarg.target == ParseMemArgTarget::Memory(1) {
                            saw_mem1_load += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(saw_mem1_load, 2);

        let engine = test_cranelift_engine(true);
        let compiled = Module::new(&engine, &out3.super_wasm).expect("compile mem1 + reg-abi");
        assert!(compiled.imports().any(|i| i.module() == "env" && i.name() == "guest_va"));
    }

    #[test]
    fn test_reg_abi_private_reg_table_indirect_dispatch_and_clear_slot_invalidation() {
        // Test that indirect jumps (`return_call_indirect` missing static direct targets)
        // hit private `$reg_table` (table 1) on the 2nd hop AND immediately invalidate via
        // `$rt_j`'s `$g_tidx_j == $g_rt_tidx` witness check when `clear_slot()` runs!
        let slots = [8u8, 30, 0];
        // `m_entry` exits to unknown target PC `0x9999` (NOT in `latest_pc_owner`, so NO static
        // direct `return_call` guard — forces `return_call_indirect` through private table 1!).
        let m_entry = build_reg_abi_worker(0x1000, &slots, &[10, 20, 30], Some(0x9999), false, None);
        let m_target = build_reg_abi_worker(0x2000, &slots, &[1, 2, 3], None, false, None);
        let h_entry = hex::encode(Sha256::digest(&m_entry));
        let h_target = hex::encode(Sha256::digest(&m_target));
        let inputs = vec![
            InputModule::from_bytes(m_entry, 0),
            InputModule::from_bytes(m_target, 1),
        ];

        let out = link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 3).unwrap();
        assert_eq!(out.stats.reg_abi_k, 3);
        assert_eq!(out.stats.reg_abi_indirect_tramps, 1);
        assert_eq!(out.stats.reg_abi_call_refs, 1);
        assert_eq!(
            count_branch_hints(&out.super_wasm).expect("valid branch hints"),
            out.stats.branch_hints_out as u64
        );

        // Validate against full Wasm3 feature set (`wasm-tools validate --features all`)
        // and verify private `$reg_table` is non-null typed `(ref $sig)` using `table.get`
        // + `return_call_ref` with ZERO `table.fill` and ZERO `return_call_indirect` on table 1.
        wasmparser::Validator::new_with_features(wasmparser::WasmFeatures::all())
            .validate_all(&out.super_wasm)
            .expect("typed call_ref super-module must validate with --features all");
        let mut saw_non_null_reg_table = false;
        let mut saw_return_call_ref = 0usize;
        let mut saw_table1_rci = 0usize;
        let mut saw_table_fill = 0usize;
        for payload in Parser::new(0).parse_all(&out.super_wasm) {
            match payload.unwrap() {
                Payload::TableSection(reader) => {
                    for tbl in reader {
                        let t = tbl.unwrap();
                        if !t.ty.element_type.is_nullable() {
                            saw_non_null_reg_table = true;
                        }
                    }
                }
                Payload::CodeSectionEntry(body) => {
                    for op in body.get_operators_reader().unwrap() {
                        match op.unwrap() {
                            Operator::ReturnCallRef { .. } => saw_return_call_ref += 1,
                            Operator::ReturnCallIndirect { table_index: 1, .. } => {
                                saw_table1_rci += 1;
                            }
                            Operator::TableFill { .. } => saw_table_fill += 1,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        assert!(saw_non_null_reg_table, "private $reg_table must be non-null (ref $sig)");
        assert_eq!(saw_return_call_ref, 1, "indirect reg_table dispatch must use return_call_ref");
        assert_eq!(saw_table1_rci, 0, "table 1 must not use return_call_indirect");
        assert_eq!(saw_table_fill, 0, "table_with_init eliminates runtime table.fill");

        let engine = test_cranelift_engine(true);
        let module = Module::new(&engine, &out.super_wasm).unwrap();
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
        let table = Table::new(
            &mut store,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();
        let manifest = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: false,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out.ordered_hashes.clone(),
            pgo_instrumented: out.pgo_instrumented,
            pgo_edge_map: out.pgo_edge_map.clone(),
            pgo_module_map: out.pgo_module_map.clone(),
            stats: out.stats.clone(),
        };
        let mut rt = SuperModuleRuntime::instantiate(
            &mut store,
            &module,
            &manifest,
            memory,
            None,
            Some(table),
        )
        .unwrap();
        let (_, f_entry, g_entry) = rt.entries[&h_entry].clone();
        let (_, f_target, g_target) = rt.entries[&h_target].clone();
        table.set(&mut store, 1, wasmtime::Ref::Func(Some(f_entry))).unwrap();
        rt.bind_slot(&mut store, 1, g_entry);
        table.set(&mut store, 2, wasmtime::Ref::Func(Some(f_target))).unwrap();
        rt.bind_slot(&mut store, 2, g_target);

        let x_addr = 0x100usize;
        let cpu_addr = 0x1000usize;
        let f_entry_t = f_entry.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
        let reset_mem = |store: &mut Store<()>| {
            let mem = memory.data_mut(store);
            mem[x_addr + 64..x_addr + 72].copy_from_slice(&100u64.to_le_bytes());
            mem[x_addr + 240..x_addr + 248].copy_from_slice(&200u64.to_le_bytes());
            mem[x_addr..x_addr + 8].copy_from_slice(&300u64.to_le_bytes());
            mem[cpu_addr..cpu_addr + 8].copy_from_slice(&0x9999u64.to_le_bytes());
            mem[cpu_addr + 8..cpu_addr + 16].copy_from_slice(&(2u64 << 48).to_le_bytes());
        };

        // Call 1: populates private `table 1[2] = $rt_target` via `$rt_miss` -> `f_target`!
        reset_mem(&mut store);
        let r1 = f_entry_t.call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 50)).unwrap();
        assert_eq!(r1, (49i64 << 8) | (CODE_DONE_STOP as i64));
        {
            let mem = memory.data(&store);
            assert_eq!(u64::from_le_bytes(mem[x_addr + 64..x_addr + 72].try_into().unwrap()), 111);
            assert_eq!(u64::from_le_bytes(mem[x_addr + 240..x_addr + 248].try_into().unwrap()), 222);
            assert_eq!(u64::from_le_bytes(mem[x_addr..x_addr + 8].try_into().unwrap()), 333);
        }

        // Call 2: prove private `table 1[2]` fast Reg-ABI path ACTUALLY bypasses `env.table[2]`
        // while `$g_tidx_target == 2`!
        let mem_c = memory;
        let smc_fn = Func::wrap(
            &mut store,
            move |mut caller: wasmtime::Caller<'_, ()>, x: i64, _: i64, _: i64, jl: i64| -> i64 {
                let b = x as usize;
                let data = mem_c.data_mut(&mut caller);
                let x8 = u64::from_le_bytes(data[b + 64..b + 72].try_into().unwrap());
                data[b + 64..b + 72].copy_from_slice(&(x8 + 5000).to_le_bytes());
                (jl << 8) | 0x77
            },
        );
        table.set(&mut store, 2, wasmtime::Ref::Func(Some(smc_fn))).unwrap();
        reset_mem(&mut store);
        let r2 = f_entry_t.call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 50)).unwrap();
        assert_eq!(r2, (49i64 << 8) | (CODE_DONE_STOP as i64), "table 1 fast Reg-ABI path must fire while g_tidx == 2");

        // Call 3: perform proper SMC invalidation (`clear_slot(2)` resets `$g_tidx_target = 0`)!
        // `$rt_target` MUST see `$g_tidx_target != 2`, reset `table 1[2] = $rt_miss`, flush
        // promoted regs to `mem0`, and tail-call `smc_fn` via `env.table[2]`!
        rt.clear_slot(&mut store, 2);
        reset_mem(&mut store);
        let r3 = f_entry_t.call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 50)).unwrap();
        assert_eq!(r3, (49i64 << 8) | 0x77, "clear_slot must invalidate private table 1 stub and invoke replacement");
        let x8_after_smc = u64::from_le_bytes(memory.data(&store)[x_addr + 64..x_addr + 72].try_into().unwrap());
        assert_eq!(x8_after_smc, 100 + 10 + 5000, "promoted x8 must be flushed to mem0 before replacement runs");
    }

    // ---- Wave 14 Tests: `"kwemu.fn"` Wire Format, Fragment-to-Function Stitching,
    //      Zero-Spill `cpu.x[]` Cache + K=3 Reg-ABI + SMC `clear_slot()`,
    //      Hot-Core / Cold-Outlined Budget Split, and Unified AOT + Online JIT Merge ----

    #[derive(Clone, Copy)]
    enum FragRegOp {
        Add(i64),
        Mul(i64),
    }

    /// Build a canonical kwemu `mem32` fragment module carrying `"kwemu.fn"` (`FN_FLAG_FRAGMENT`),
    /// with `initPtrs` (`l_x32 = 16`, `l_cpu32 = 17`, `l_irq32 = 18`), depth-0 prologue loads for
    /// `gpr_slots` into locals `11..11+gpr_slots.len()`, outer `block ... end` applying `ops`,
    /// depth-0 epilogue stores, optional `xfer` slot load from `l_cpu32 + xfer_off` (`>= 256`,
    /// provably disjoint from `cpu.x[]`) + `tailCallSlot(10)`, optional `env.guest_va`, and
    /// Wasm 3.0 `metadata.code.branch_hint`.
    #[allow(clippy::too_many_arguments)]
    fn build_fn_fragment_worker(
        fn_entry_pc: u64,
        entry_pc: u64,
        gpr_slots: &[u8],
        reg_ops: &[FragRegOp],
        next_exit_pc: Option<u64>,
        xfer_slot_off: Option<u64>,
        insn_count: u32,
        extra_flags: u8,
        with_guest_va: bool,
        with_branch_hint: bool,
    ) -> Vec<u8> {
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        if with_guest_va {
            imports.import(
                "env",
                "guest_va",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: Some(65536),
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
        }
        imports.import(
            "env",
            "table",
            EntityType::Table(TableType {
                element_type: RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);

        // Locals:
        //   0..3 = params (x, cpu, irqp, jl)
        //   4..10 = core (l_npc=4, l_code=5, l_va=6, 7..9, lt=10)
        //   11..15 = up to 5 GPR locals (i64)
        //   16 = l_x32 (i32), 17 = l_cpu32 (i32), 18 = l_irq32 (i32)
        let mut body = Function::new([(12, ValType::I64), (3, ValType::I32)]);
        let mut hints = Vec::new();
        let ma = |off: u64| MemArg {
            offset: off,
            align: 3,
            target: EncMemArgTarget::Memory(0),
            ordering: None,
        };

        // `initPtrs`
        body.instruction(&Instruction::LocalGet(0));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(16));
        body.instruction(&Instruction::LocalGet(1));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(17));
        body.instruction(&Instruction::LocalGet(2));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(18));

        // Depth-0 prologue loads.
        for (i, &slot) in gpr_slots.iter().enumerate() {
            body.instruction(&Instruction::LocalGet(16));
            body.instruction(&Instruction::I64Load(ma((slot as u64) * 8)));
            body.instruction(&Instruction::LocalSet(11 + i as u32));
        }

        // Main outer `block` (depth 0 -> 1)
        body.instruction(&Instruction::Block(BlockType::Empty));
        // Own-PC stop guard when `jl == 0`
        body.instruction(&Instruction::LocalGet(3));
        body.instruction(&Instruction::I64Eqz);
        if with_branch_hint {
            hints.push(EncBranchHint {
                branch_func_offset: body.byte_len() as u32,
                branch_hint_value: 0,
            });
        }
        body.instruction(&Instruction::If(BlockType::Empty));
        body.instruction(&Instruction::I64Const(entry_pc as i64));
        body.instruction(&Instruction::LocalSet(L_NPC));
        body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
        body.instruction(&Instruction::LocalSet(L_CODE));
        body.instruction(&Instruction::Br(1));
        body.instruction(&Instruction::End);

        // Apply `reg_ops` to each GPR local.
        for (i, &rop) in reg_ops.iter().enumerate() {
            body.instruction(&Instruction::LocalGet(11 + i as u32));
            match rop {
                FragRegOp::Add(k) => {
                    body.instruction(&Instruction::I64Const(k));
                    body.instruction(&Instruction::I64Add);
                }
                FragRegOp::Mul(k) => {
                    body.instruction(&Instruction::I64Const(k));
                    body.instruction(&Instruction::I64Mul);
                }
            }
            body.instruction(&Instruction::LocalSet(11 + i as u32));
        }

        if let Some(npc) = next_exit_pc {
            body.instruction(&Instruction::I64Const(npc as i64));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
        } else {
            body.instruction(&Instruction::I64Const((entry_pc + 4) as i64));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
        }
        body.instruction(&Instruction::End); // end main outer `block`

        // Depth-0 epilogue stores.
        for (i, &slot) in gpr_slots.iter().enumerate() {
            body.instruction(&Instruction::LocalGet(16));
            body.instruction(&Instruction::LocalGet(11 + i as u32));
            body.instruction(&Instruction::I64Store(ma((slot as u64) * 8)));
        }

        // Optional chain exit loading `lt` from `l_cpu32 + xfer_off` (>= 256, disjoint from `cpu.x[]`).
        if let (Some(_target_pc), Some(xfer_off)) = (next_exit_pc, xfer_slot_off) {
            body.instruction(&Instruction::LocalGet(17));
            body.instruction(&Instruction::I64Load(ma(xfer_off)));
            body.instruction(&Instruction::LocalTee(10));
            body.instruction(&Instruction::I64Const(0));
            body.instruction(&Instruction::I64Ne);
            if with_branch_hint {
                hints.push(EncBranchHint {
                    branch_func_offset: body.byte_len() as u32,
                    branch_hint_value: 1,
                });
            }
            body.instruction(&Instruction::If(BlockType::Empty));
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(10));
            body.instruction(&Instruction::I64Const(48));
            body.instruction(&Instruction::I64ShrU);
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            body.instruction(&Instruction::End);
        }

        // Terminal return: return updated `gpr_slots[0]` (`local 11`).
        body.instruction(&Instruction::LocalGet(11));
        body.instruction(&Instruction::End);

        let mut code = CodeSection::new();
        code.function(&body);
        let mut bh_sec = BranchHints::new();
        if !hints.is_empty() {
            bh_sec.function_hints(0, hints);
        }

        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        if !bh_sec.is_empty() {
            m.section(&bh_sec);
        }
        m.section(&code);
        let raw_wasm = m.finish();

        let meta = FnFragmentMeta {
            version: KWEMU_FN_VERSION,
            flags: FN_FLAG_FRAGMENT | extra_flags,
            fn_entry_pc,
            entry_pc,
            insn_count,
            member_pcs: vec![entry_pc],
            internal_exit_pcs: next_exit_pc.into_iter().collect(),
            explicit_section: true,
        };
        append_fn_meta_section(&raw_wasm, &meta).unwrap()
    }

    #[test]
    fn test_kwemu_fn_custom_section_wire_roundtrip_and_legacy_fallback() {
        let meta = FnFragmentMeta {
            version: KWEMU_FN_VERSION,
            flags: FN_FLAG_FRAGMENT | FN_FLAG_RO_SEALED,
            fn_entry_pc: 0x0000_0000_0040_1000,
            entry_pc: 0x0000_0000_0040_1080,
            insn_count: 42,
            member_pcs: vec![0x40_1080, 0x40_10a0, 0x40_10c0],
            internal_exit_pcs: vec![0x40_1100, 0x40_1140],
            explicit_section: true,
        };

        let payload = meta.encode_payload().unwrap();
        assert_eq!(payload.len(), 32 + 8 * (3 + 2));
        assert_eq!(&payload[0..4], b"KWFN");
        assert_eq!(payload[4], 1);
        assert_eq!(payload[5], FN_FLAG_FRAGMENT | FN_FLAG_RO_SEALED);
        assert_eq!(&payload[6..8], &[0, 0]);
        assert_eq!(
            u64::from_le_bytes(payload[8..16].try_into().unwrap()),
            0x40_1000
        );
        assert_eq!(
            u64::from_le_bytes(payload[16..24].try_into().unwrap()),
            0x40_1080
        );
        assert_eq!(
            u32::from_le_bytes(payload[24..28].try_into().unwrap()),
            42
        );
        assert_eq!(u16::from_le_bytes(payload[28..30].try_into().unwrap()), 3);
        assert_eq!(u16::from_le_bytes(payload[30..32].try_into().unwrap()), 2);

        let decoded = FnFragmentMeta::parse_payload(&payload).unwrap();
        assert_eq!(decoded, meta);
        assert!(decoded.is_fragment());
        assert!(decoded.is_ro_sealed());
        assert!(!decoded.is_complete());
        assert!(!decoded.is_cold_outline());

        // Roundtrip embedded in a real Wasm module with `metadata.code.branch_hint` untouched.
        let base_wasm = build_synthetic_module(Some(0x40_1080), &[], 99, false, true, true);
        assert!(parse_fn_meta_from_wasm(&base_wasm).unwrap().is_none());
        let tagged_wasm = append_fn_meta_section(&base_wasm, &meta).unwrap();
        assert_eq!(
            count_branch_hints(&tagged_wasm).unwrap(),
            count_branch_hints(&base_wasm).unwrap()
        );
        let parsed = parse_fn_meta_from_wasm(&tagged_wasm)
            .unwrap()
            .expect("kwemu.fn section must be decoded");
        assert_eq!(parsed, meta);

        // `FN_FLAG_RO_SEALED` propagates `ro_sealed == true` in `parse_single_module`.
        let parsed_mod = parse_single_module(&InputModule::from_bytes(tagged_wasm, 0)).unwrap();
        assert!(parsed_mod.ro_sealed);
        assert!(parsed_mod.fn_meta.explicit_section);

        // Corrupt payloads must fail cleanly.
        let mut bad_magic = payload.clone();
        bad_magic[0] = b'X';
        assert!(FnFragmentMeta::parse_payload(&bad_magic).is_err());

        let mut bad_ver = payload.clone();
        bad_ver[4] = 2;
        assert!(FnFragmentMeta::parse_payload(&bad_ver).is_err());

        let mut bad_res = payload.clone();
        bad_res[6] = 1;
        assert!(FnFragmentMeta::parse_payload(&bad_res).is_err());

        assert!(FnFragmentMeta::parse_payload(&payload[..payload.len() - 4]).is_err());
        let mut extra_tail = payload.clone();
        extra_tail.push(0);
        assert!(FnFragmentMeta::parse_payload(&extra_tail).is_err());

        // Legacy module without `"kwemu.fn"` falls back cleanly (`explicit_section == false`).
        let legacy_mod = parse_single_module(&InputModule::from_bytes(base_wasm, 0)).unwrap();
        assert!(!legacy_mod.fn_meta.explicit_section);
        assert!(legacy_mod.fn_meta.is_complete());
        assert!(!legacy_mod.fn_meta.is_fragment());
        assert_eq!(legacy_mod.fn_meta.entry_pc, 0x40_1080);
    }

    #[test]
    fn test_three_fragments_stitch_zero_spill_with_k3_reg_abi_and_smc_clear_slot() {
        let fn_pc = 0x4_0000;
        let slots = [0u8, 8, 30, 19]; // Top 3 promoted by K=3 Reg-ABI + x19 cached in shadow local!
        let f0_wasm = build_fn_fragment_worker(
            fn_pc,
            0x4_0000,
            &slots,
            &[
                FragRegOp::Add(10),
                FragRegOp::Add(1),
                FragRegOp::Add(2),
                FragRegOp::Add(3),
            ],
            Some(0x4_0040),
            Some(512),
            20,
            0,
            false,
            true,
        );
        let f1_wasm = build_fn_fragment_worker(
            fn_pc,
            0x4_0040,
            &slots,
            &[
                FragRegOp::Mul(3),
                FragRegOp::Add(10),
                FragRegOp::Add(20),
                FragRegOp::Add(30),
            ],
            Some(0x4_0080),
            Some(520),
            25,
            0,
            false,
            true,
        );
        let f2_wasm = build_fn_fragment_worker(
            fn_pc,
            0x4_0080,
            &slots,
            &[
                FragRegOp::Add(7),
                FragRegOp::Add(100),
                FragRegOp::Add(200),
                FragRegOp::Add(300),
            ],
            None,
            None,
            15,
            0,
            false,
            true,
        );
        let h0 = hex::encode(Sha256::digest(&f0_wasm));
        let h1 = hex::encode(Sha256::digest(&f1_wasm));
        let h2 = hex::encode(Sha256::digest(&f2_wasm));

        let inputs = vec![
            InputModule::from_bytes(f0_wasm, 0),
            InputModule::from_bytes(f1_wasm, 1),
            InputModule::from_bytes(f2_wasm, 2),
        ];

        let out_k0 =
            link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 0).unwrap();
        let out_k3 =
            link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 3).unwrap();

        for out in [&out_k0, &out_k3] {
            assert_eq!(out.stats.merged_modules, 3);
            assert_eq!(out.stats.fn_groups_detected, 1);
            assert_eq!(out.stats.fragments_reassembled, 3);
            assert_eq!(out.stats.functions_stitched, 1);
            assert_eq!(out.stats.hot_cold_outlined_fns, 0);
            assert_eq!(out.stats.intra_fn_hops_eliminated, 2);
            assert_eq!(
                count_branch_hints(&out.super_wasm).expect("branch hints must validate"),
                out.stats.branch_hints_out as u64
            );
        }
        assert_eq!(out_k0.stats.reg_abi_k, 0);
        assert_eq!(out_k0.stats.total_functions, 4); // 3 thin shims + 1 unified stitched fn
        assert_eq!(out_k3.stats.reg_abi_k, 3);
        assert!(out_k3.stats.reg_abi_pro_loads_elim >= 9);
        assert!(out_k3.stats.reg_abi_epi_stores_elim >= 9);

        // Verify statically on K=3 stitched function (func index 3):
        // - f0..f2 internal shims tail-call func 3 ($fn_merged_0)
        // - func 3 uses `loop + br_table + 2 br`, ZERO inter-fragment `return_call`, and ZERO
        //   `i64.store offset=0` before the first intra-function `br` (zero-spill `cpu.x[]`!)
        let mut fn_idx = 0usize;
        let mut saw_loop = false;
        let mut saw_br_table = false;
        let mut stitched_return_calls = 0usize;
        let mut stitched_br_dispatch = 0usize;
        let mut stores_before_first_br = 0usize;
        let mut saw_first_dispatch_br = false;
        for payload in Parser::new(0).parse_all(&out_k3.super_wasm) {
            if let Payload::CodeSectionEntry(body) = payload.unwrap() {
                let ops: Vec<Operator<'_>> = body
                    .get_operators_reader()
                    .unwrap()
                    .into_iter()
                    .collect::<std::result::Result<_, _>>()
                    .unwrap();
                if fn_idx < 3 {
                    assert!(
                        ops.iter()
                            .any(|op| matches!(op, Operator::ReturnCall { function_index: 3 })),
                        "shim func {fn_idx} must tail-call unified stitched func 3"
                    );
                } else if fn_idx == 3 {
                    for op in &ops {
                        match op {
                            Operator::Loop { .. } => saw_loop = true,
                            Operator::BrTable { .. } => saw_br_table = true,
                            Operator::ReturnCall { .. } => stitched_return_calls += 1,
                            Operator::Br { relative_depth } if *relative_depth >= 2 => {
                                stitched_br_dispatch += 1;
                                saw_first_dispatch_br = true;
                            }
                            Operator::I64Store { memarg }
                                if !saw_first_dispatch_br
                                    && memarg.target == ParseMemArgTarget::Memory(0)
                                    && memarg.offset == 0 =>
                            {
                                stores_before_first_br += 1;
                            }
                            _ => {}
                        }
                    }
                }
                fn_idx += 1;
            }
        }
        assert!(saw_loop && saw_br_table);
        assert_eq!(stitched_return_calls, 0);
        assert_eq!(stitched_br_dispatch, 2);
        assert_eq!(
            stores_before_first_br, 0,
            "zero-spill shadow cache + K=3 Reg-ABI must eliminate cpu.x[0] store before intra-fn br"
        );

        // Live Wasmtime 52.0.1 execution (precompile + deserialize + run) for BOTH K=0 and K=3!
        let engine = test_cranelift_engine(true);
        let run_live = |out: &SuperLinkOutput| -> (i64, [u64; 4], i64, i64, [u64; 4]) {
            let cwasm = engine.precompile_module(&out.super_wasm).unwrap();
            let module = unsafe { Module::deserialize(&engine, &cwasm) }.unwrap();
            let mut store = Store::new(&engine, ());
            let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
            let table = Table::new(
                &mut store,
                WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
                wasmtime::Ref::Func(None),
            )
            .unwrap();
            let manifest = SuperAotManifest {
                version: SUPER_MANIFEST_VERSION,
                caps: 0,
                is_mem32: true,
                has_guest_va: false,
                has_table: true,
                engine_fingerprint: "test".into(),
                hashes: out.ordered_hashes.clone(),
                pgo_instrumented: out.pgo_instrumented,
                pgo_edge_map: out.pgo_edge_map.clone(),
                pgo_module_map: out.pgo_module_map.clone(),
                stats: out.stats.clone(),
            };
            let mut rt = SuperModuleRuntime::instantiate(
                &mut store,
                &module,
                &manifest,
                memory,
                None,
                Some(table),
            )
            .unwrap();

            let (_, f0, g0) = rt.entries[&h0].clone();
            let (_, f1, g1) = rt.entries[&h1].clone();
            let (_, f2, g2) = rt.entries[&h2].clone();
            table
                .set(&mut store, 1, wasmtime::Ref::Func(Some(f0)))
                .unwrap();
            rt.bind_slot(&mut store, 1, g0);
            table
                .set(&mut store, 2, wasmtime::Ref::Func(Some(f1)))
                .unwrap();
            rt.bind_slot(&mut store, 2, g1);
            table
                .set(&mut store, 3, wasmtime::Ref::Func(Some(f2)))
                .unwrap();
            rt.bind_slot(&mut store, 3, g2);

            let x_addr = 0x100usize;
            let cpu_addr = 0x1000usize;
            let init_state = |store: &mut Store<()>, x0_init: u64| {
                let mem = memory.data_mut(store);
                mem[x_addr..x_addr + 8].copy_from_slice(&x0_init.to_le_bytes());
                mem[x_addr + 64..x_addr + 72].copy_from_slice(&1000u64.to_le_bytes());
                mem[x_addr + 240..x_addr + 248].copy_from_slice(&2000u64.to_le_bytes());
                mem[x_addr + 152..x_addr + 160].copy_from_slice(&3000u64.to_le_bytes());
                mem[cpu_addr + 512..cpu_addr + 520]
                    .copy_from_slice(&(2u64 << 48).to_le_bytes());
                mem[cpu_addr + 520..cpu_addr + 528]
                    .copy_from_slice(&(3u64 << 48).to_le_bytes());
            };
            let read_regs = |store: &Store<()>| -> [u64; 4] {
                let mem = memory.data(store);
                [
                    u64::from_le_bytes(mem[x_addr..x_addr + 8].try_into().unwrap()),
                    u64::from_le_bytes(mem[x_addr + 64..x_addr + 72].try_into().unwrap()),
                    u64::from_le_bytes(mem[x_addr + 240..x_addr + 248].try_into().unwrap()),
                    u64::from_le_bytes(mem[x_addr + 152..x_addr + 160].try_into().unwrap()),
                ]
            };

            let f0_t = f0.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
            let f1_t = f1.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();

            // 1. Full 3-fragment stitched execution: x0 = 5 -> +10 (15) -> *3 (45) -> +7 (52)!
            init_state(&mut store, 5);
            let res_full = f0_t
                .call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 1))
                .unwrap();
            let regs_full = read_regs(&store);

            // 2. Direct external entry into middle fragment f1: x0 = 10 -> *3 (30) -> +7 (37)!
            init_state(&mut store, 10);
            let res_mid = f1_t
                .call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 1))
                .unwrap();

            // 3. Prove stitched `br $dispatch` bypasses `env.table[2]` while `$g_tidx` == 2!
            let smc_sentinel = Func::wrap(
                &mut store,
                |_: i64, _: i64, _: i64, _: i64| -> i64 { 0xDEAD },
            );
            table
                .set(&mut store, 2, wasmtime::Ref::Func(Some(smc_sentinel)))
                .unwrap();
            init_state(&mut store, 5);
            assert_eq!(
                f0_t.call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 1))
                    .unwrap(),
                52,
                "stitched intra-fn br must bypass env.table while witness global is valid"
            );

            // 4. SMC invalidation via `clear_slot(2)`:
            //    f0 MUST flush BOTH K=3 promoted GPRs AND cached x19 to `env.memory` and fall
            //    back to `env.table[2]` returning `0xDEAD`!
            rt.clear_slot(&mut store, 2);
            init_state(&mut store, 5);
            let res_smc = f0_t
                .call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 1))
                .unwrap();
            let regs_smc = read_regs(&store);

            (res_full, regs_full, res_mid, res_smc, regs_smc)
        };

        let r0 = run_live(&out_k0);
        let r3 = run_live(&out_k3);
        assert_eq!(r3, r0, "K=3 Reg-ABI + stitched function must match K=0 bit-for-bit");
        assert_eq!(r3.0, 52);
        assert_eq!(r3.1, [52, 1111, 2222, 3333]);
        assert_eq!(r3.2, 37);
        assert_eq!(r3.3, 0xDEAD);
        assert_eq!(
            r3.4,
            [15, 1001, 2002, 3003],
            "SMC fallback must flush all promoted & shadow-cached GPRs from Frag 0 to mem0"
        );
    }

    #[test]
    fn test_over_budget_fn_splits_hot_core_and_cold_outlined_with_k3_reg_abi_live() {
        // 5 fragments of 350 insns each (1750 > default 1000 insn budget):
        // Hot-Core stitches Frag 0 + Frag 1 (700 <= 1000);
        // Cold-Outlined keeps Frag 2, 3, 4 as individual K=3 Reg-ABI helpers wired via
        // guarded direct `return_call`.
        let fn_pc = 0x8_0000;
        let slots = [0u8, 8, 30, 19];
        let specs = [
            (0x8_0000u64, Some(0x8_0100), Some(512u64), 1i64, 0u8),
            (0x8_0100, Some(0x8_0200), Some(520), 2, 0),
            (0x8_0200, Some(0x8_0300), Some(528), 4, 0),
            (0x8_0300, Some(0x8_0400), Some(536), 8, 0),
            (0x8_0400, None, None, 16, FN_FLAG_COLD_OUTLINE),
        ];
        let mut inputs = Vec::new();
        let mut hashes = Vec::new();
        for (i, &(pc, next_pc, xfer_off, delta, flags)) in specs.iter().enumerate() {
            let bytes = build_fn_fragment_worker(
                fn_pc,
                pc,
                &slots,
                &[
                    FragRegOp::Add(delta),
                    FragRegOp::Add(delta * 10),
                    FragRegOp::Add(delta * 100),
                    FragRegOp::Add(delta * 1000),
                ],
                next_pc,
                xfer_off,
                350,
                flags,
                false,
                true,
            );
            hashes.push(hex::encode(Sha256::digest(&bytes)));
            inputs.push(InputModule::from_bytes(bytes, i));
        }

        let out_k0 =
            link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 0).unwrap();
        let out_k3 =
            link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 3).unwrap();

        for out in [&out_k0, &out_k3] {
            assert_eq!(out.stats.fn_groups_detected, 1);
            assert_eq!(out.stats.functions_stitched, 1);
            assert_eq!(
                out.stats.fragments_reassembled, 2,
                "Hot-Core must stop at 2*350=700 <= 1000 insns"
            );
            assert_eq!(
                out.stats.hot_cold_outlined_fns, 3,
                "Remaining 3 fragments must be cold-outlined"
            );
            assert_eq!(out.stats.intra_fn_hops_eliminated, 1);
            assert!(out.stats.direct_call_guards >= 4);
            assert_eq!(
                count_branch_hints(&out.super_wasm).expect("valid branch hints"),
                out.stats.branch_hints_out as u64
            );
        }
        assert_eq!(out_k3.stats.reg_abi_k, 3);

        // Live Wasmtime 52.0.1 execution end-to-end across Hot-Core (0->1) + Cold-Outlined (2->3->4)
        // verifying exact K=0 vs K=3 parity AND SMC `clear_slot(3)` on Cold-Outlined Frag 2!
        let engine = test_cranelift_engine(true);
        let run_split = |out: &SuperLinkOutput| -> (i64, [u64; 4], i64, [u64; 4]) {
            let module = Module::new(&engine, &out.super_wasm).unwrap();
            let mut store = Store::new(&engine, ());
            let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
            let table = Table::new(
                &mut store,
                WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
                wasmtime::Ref::Func(None),
            )
            .unwrap();
            let manifest = SuperAotManifest {
                version: SUPER_MANIFEST_VERSION,
                caps: 0,
                is_mem32: true,
                has_guest_va: false,
                has_table: true,
                engine_fingerprint: "test".into(),
                hashes: out.ordered_hashes.clone(),
                pgo_instrumented: out.pgo_instrumented,
                pgo_edge_map: out.pgo_edge_map.clone(),
                pgo_module_map: out.pgo_module_map.clone(),
                stats: out.stats.clone(),
            };
            let mut rt = SuperModuleRuntime::instantiate(
                &mut store,
                &module,
                &manifest,
                memory,
                None,
                Some(table),
            )
            .unwrap();

            let mut fns = Vec::new();
            for (i, h) in hashes.iter().enumerate() {
                let slot = (i + 1) as u32;
                let (_, func, global) = rt.entries[h].clone();
                table
                    .set(&mut store, u64::from(slot), wasmtime::Ref::Func(Some(func)))
                    .unwrap();
                rt.bind_slot(&mut store, slot, global);
                fns.push(func);
            }

            let x_addr = 0x100usize;
            let cpu_addr = 0x1000usize;
            let reset = |store: &mut Store<()>| {
                let mem = memory.data_mut(store);
                mem[x_addr..x_addr + 8].copy_from_slice(&1u64.to_le_bytes());
                mem[x_addr + 64..x_addr + 72].copy_from_slice(&0u64.to_le_bytes());
                mem[x_addr + 240..x_addr + 248].copy_from_slice(&0u64.to_le_bytes());
                mem[x_addr + 152..x_addr + 160].copy_from_slice(&0u64.to_le_bytes());
                mem[cpu_addr + 512..cpu_addr + 520]
                    .copy_from_slice(&(2u64 << 48).to_le_bytes());
                mem[cpu_addr + 520..cpu_addr + 528]
                    .copy_from_slice(&(3u64 << 48).to_le_bytes());
                mem[cpu_addr + 528..cpu_addr + 536]
                    .copy_from_slice(&(4u64 << 48).to_le_bytes());
                mem[cpu_addr + 536..cpu_addr + 544]
                    .copy_from_slice(&(5u64 << 48).to_le_bytes());
            };
            let read_regs = |store: &Store<()>| -> [u64; 4] {
                let mem = memory.data(store);
                [
                    u64::from_le_bytes(mem[x_addr..x_addr + 8].try_into().unwrap()),
                    u64::from_le_bytes(mem[x_addr + 64..x_addr + 72].try_into().unwrap()),
                    u64::from_le_bytes(mem[x_addr + 240..x_addr + 248].try_into().unwrap()),
                    u64::from_le_bytes(mem[x_addr + 152..x_addr + 160].try_into().unwrap()),
                ]
            };

            let f0_t = fns[0]
                .typed::<(i64, i64, i64, i64), i64>(&store)
                .unwrap();
            reset(&mut store);
            let res_full = f0_t
                .call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 1))
                .unwrap();
            let regs_full = read_regs(&store);

            // SMC invalidation on Cold-Outlined helper slot 3 (Frag 2)!
            let smc_cold = Func::wrap(
                &mut store,
                |_: i64, _: i64, _: i64, _: i64| -> i64 { 0xC01D },
            );
            table
                .set(&mut store, 3, wasmtime::Ref::Func(Some(smc_cold)))
                .unwrap();
            rt.clear_slot(&mut store, 3);
            reset(&mut store);
            let res_smc = f0_t
                .call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 1))
                .unwrap();
            let regs_smc = read_regs(&store);

            (res_full, regs_full, res_smc, regs_smc)
        };

        let s0 = run_split(&out_k0);
        let s3 = run_split(&out_k3);
        assert_eq!(s3, s0);
        // 1 + (1 + 2 + 4 + 8 + 16) = 32
        assert_eq!(s3.0, 32);
        assert_eq!(s3.1, [32, 310, 3100, 31000]);
        assert_eq!(s3.2, 0xC01D);
        // Frag 0 (+1) + Frag 1 (+2) = 4 flushed before Hot-Core -> Cold SMC fallback!
        assert_eq!(s3.3, [4, 30, 300, 3000]);

        // Also check `max_fragments_per_fn` and `max_merged_fn_bytes` caps via `link_super_module_with_budget`.
        let out_tight = link_super_module_with_budget(
            &inputs,
            &SuperLinkOptions::default(),
            3,
            SuperMergeBudget {
                max_merged_fn_bytes: 1024 * 1024,
                max_merged_fn_insns: 100_000,
                max_fragments_per_fn: 3,
            },
        )
        .unwrap();
        assert_eq!(out_tight.stats.fragments_reassembled, 3);
        assert_eq!(out_tight.stats.hot_cold_outlined_fns, 2);

        let out_byte_cap = link_super_module_with_budget(
            &inputs,
            &SuperLinkOptions::default(),
            3,
            SuperMergeBudget {
                max_merged_fn_bytes: 1,
                max_merged_fn_insns: 100_000,
                max_fragments_per_fn: 32,
            },
        )
        .unwrap();
        assert_eq!(out_byte_cap.stats.functions_stitched, 0);
        assert_eq!(out_byte_cap.stats.hot_cold_outlined_fns, 5);
    }

    #[test]
    fn test_unified_offline_aot_and_online_jit_merge_with_k3_reg_abi_live() {
        // Offline Whole-ELF `.kw-aot.wasm` module:
        // - imports `env.memory` (mem 0), `env.guest_va` (mem 1), `env.table` (table 0)
        // - exports mutable globals `g_seg_valid = 1` (i32) and `g_elf_base = 0` (i64)
        // - exports multi-signature functions `aot_add_and_store(i64, i64) -> i64` and `aot_mul(i64, i64) -> i64`
        let aot_wasm = {
            let mut types = TypeSection::new();
            types
                .ty()
                .function([ValType::I64, ValType::I64], [ValType::I64]);

            let mut imports = ImportSection::new();
            imports.import(
                "env",
                "memory",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: None,
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "guest_va",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: Some(65536),
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "table",
                EntityType::Table(TableType {
                    element_type: RefType::FUNCREF,
                    minimum: 0,
                    maximum: None,
                    table64: false,
                    shared: false,
                }),
            );

            let mut funcs = FunctionSection::new();
            funcs.function(0); // aot_add_and_store
            funcs.function(0); // aot_mul

            let mut globals = GlobalSection::new();
            globals.global(
                GlobalType {
                    val_type: ValType::I32,
                    mutable: true,
                    shared: false,
                },
                &ConstExpr::i32_const(1),
            );
            globals.global(
                GlobalType {
                    val_type: ValType::I64,
                    mutable: true,
                    shared: false,
                },
                &ConstExpr::i64_const(0),
            );

            let mut exports = ExportSection::new();
            exports.export("aot_add_and_store", ExportKind::Func, 0);
            exports.export("aot_mul", ExportKind::Func, 1);
            exports.export("g_seg_valid", ExportKind::Global, 0);
            exports.export("g_elf_base", ExportKind::Global, 1);

            // func 0: computes `a + b + guest_va[8]`, stores into `env.memory[0]` (`cpu.x[0]`), returns it.
            let mut f0 = Function::new([(1, ValType::I64)]);
            f0.instruction(&Instruction::LocalGet(0));
            f0.instruction(&Instruction::LocalGet(1));
            f0.instruction(&Instruction::I64Add);
            f0.instruction(&Instruction::I32Const(8));
            f0.instruction(&Instruction::I64Load(MemArg {
                offset: 0,
                align: 3,
                target: EncMemArgTarget::Memory(1),
                ordering: None,
            }));
            f0.instruction(&Instruction::I64Add);
            f0.instruction(&Instruction::LocalSet(2));
            f0.instruction(&Instruction::I32Const(0));
            f0.instruction(&Instruction::LocalGet(2));
            f0.instruction(&Instruction::I64Store(MemArg {
                offset: 0,
                align: 3,
                target: EncMemArgTarget::Memory(0),
                ordering: None,
            }));
            f0.instruction(&Instruction::LocalGet(2));
            f0.instruction(&Instruction::End);

            // func 1: returns `a * b` when `g_seg_valid != 0`, else -1.
            let mut f1 = Function::new(Vec::<(u32, ValType)>::new());
            f1.instruction(&Instruction::GlobalGet(0));
            f1.instruction(&Instruction::I32Eqz);
            f1.instruction(&Instruction::If(BlockType::Empty));
            f1.instruction(&Instruction::I64Const(-1));
            f1.instruction(&Instruction::Return);
            f1.instruction(&Instruction::End);
            f1.instruction(&Instruction::LocalGet(0));
            f1.instruction(&Instruction::LocalGet(1));
            f1.instruction(&Instruction::I64Mul);
            f1.instruction(&Instruction::End);

            let mut code = CodeSection::new();
            code.function(&f0);
            code.function(&f1);

            let mut m = EncModule::new();
            m.section(&types);
            m.section(&imports);
            m.section(&funcs);
            m.section(&globals);
            m.section(&exports);
            m.section(&code);
            m.finish()
        };

        // Two online JIT fragments (same `fn_entry_pc`) also importing `env.guest_va`!
        let fn_pc = 0x9_0000;
        let slots = [0u8, 8, 30];
        let jit0 = build_fn_fragment_worker(
            fn_pc,
            0x9_0000,
            &slots,
            &[FragRegOp::Add(10), FragRegOp::Add(1), FragRegOp::Add(2)],
            Some(0x9_0040),
            Some(512),
            18,
            0,
            true,
            true,
        );
        let jit1 = build_fn_fragment_worker(
            fn_pc,
            0x9_0040,
            &slots,
            &[FragRegOp::Mul(3), FragRegOp::Add(10), FragRegOp::Add(20)],
            None,
            None,
            22,
            0,
            true,
            true,
        );
        let h_jit0 = hex::encode(Sha256::digest(&jit0));
        let h_jit1 = hex::encode(Sha256::digest(&jit1));

        let aot_input = InputModule::from_aot_wasm("whole_elf", aot_wasm);
        assert!(aot_input.is_aot_wasm());
        let inputs = vec![
            aot_input,
            InputModule::from_bytes(jit0, 1),
            InputModule::from_bytes(jit1, 2),
        ];

        let out =
            link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 3).unwrap();
        assert_eq!(out.stats.merged_modules, 3);
        assert_eq!(out.stats.aot_seeded_modules, 1);
        assert_eq!(out.stats.fn_groups_detected, 1);
        assert_eq!(out.stats.functions_stitched, 1);
        assert_eq!(out.stats.fragments_reassembled, 2);
        assert_eq!(out.stats.intra_fn_hops_eliminated, 1);
        assert_eq!(out.stats.reg_abi_k, 3);
        assert!(out.has_guest_va);
        assert!(out.has_table);
        assert_eq!(out.aot_func_exports.len(), 2);
        assert_eq!(out.aot_global_exports.len(), 2);
        assert_eq!(
            count_branch_hints(&out.super_wasm).expect("valid branch hints"),
            out.stats.branch_hints_out as u64
        );

        // Precompile unified AOT+JIT Super-Module into ONE `.cwasm`, deserialize, and instantiate ONCE!
        let engine = test_cranelift_engine(true);
        let cwasm = engine.precompile_module(&out.super_wasm).unwrap();
        let module = unsafe { Module::deserialize(&engine, &cwasm) }.unwrap();
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
        let guest_va = Memory::new(&mut store, WtMemType::new(1, Some(65536)).unwrap()).unwrap();
        let table = Table::new(
            &mut store,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();

        // Seed `guest_va[8..16] = 2`.
        guest_va.data_mut(&mut store)[8..16].copy_from_slice(&2u64.to_le_bytes());

        let manifest = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: true,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out.ordered_hashes.clone(),
            pgo_instrumented: out.pgo_instrumented,
            pgo_edge_map: out.pgo_edge_map.clone(),
            pgo_module_map: out.pgo_module_map.clone(),
            stats: out.stats.clone(),
        };
        let mut rt = SuperModuleRuntime::instantiate(
            &mut store,
            &module,
            &manifest,
            memory,
            Some(guest_va),
            Some(table),
        )
        .unwrap();

        // Verify AOT exported globals inside the unified instance.
        let g_valid = rt.lookup_aot_global("g_seg_valid").expect("g_seg_valid");
        let g_base = rt.lookup_aot_global("g_elf_base").expect("g_elf_base");
        assert_eq!(g_valid.get(&mut store).unwrap_i32(), 1);
        g_base
            .set(&mut store, wasmtime::Val::I64(0x7f00_0000))
            .unwrap();
        assert_eq!(g_base.get(&mut store).unwrap_i64(), 0x7f00_0000);

        // 1. Execute offline AOT `aot_mul(6, 7) == 42`.
        let aot_mul = rt
            .lookup_aot_func("aot_mul")
            .expect("aot_mul")
            .typed::<(i64, i64), i64>(&store)
            .unwrap();
        assert_eq!(aot_mul.call(&mut store, (6, 7)).unwrap(), 42);

        // 2. Execute offline AOT `aot_add_and_store(1, 2)`:
        //    computes 1 + 2 + guest_va[8] (2) = 5 and writes `cpu.x[0] = 5` into `env.memory`!
        let aot_add = rt
            .lookup_aot_func("aot_add_and_store")
            .expect("aot_add_and_store")
            .typed::<(i64, i64), i64>(&store)
            .unwrap();
        assert_eq!(aot_add.call(&mut store, (1, 2)).unwrap(), 5);
        assert_eq!(
            u64::from_le_bytes(memory.data(&store)[0..8].try_into().unwrap()),
            5
        );

        // 3. Immediately invoke the online stitched K=3 Reg-ABI JIT function in the SAME Instance:
        //    reads `cpu.x[0] == 5` produced by AOT -> +10 (15) -> *3 (45)!
        let (_, f_jit0, g_jit0) = rt.entries[&h_jit0].clone();
        let (_, f_jit1, g_jit1) = rt.entries[&h_jit1].clone();
        table
            .set(&mut store, 1, wasmtime::Ref::Func(Some(f_jit0)))
            .unwrap();
        rt.bind_slot(&mut store, 1, g_jit0);
        table
            .set(&mut store, 2, wasmtime::Ref::Func(Some(f_jit1)))
            .unwrap();
        rt.bind_slot(&mut store, 2, g_jit1);
        memory.data_mut(&mut store)[512..520].copy_from_slice(&(2u64 << 48).to_le_bytes());

        let jit_res = f_jit0
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap()
            .call(&mut store, (0, 0, 0, 1))
            .unwrap();
        assert_eq!(jit_res, 45);
        assert_eq!(
            u64::from_le_bytes(memory.data(&store)[0..8].try_into().unwrap()),
            45
        );

        // 4. Invalidate AOT witness global `g_seg_valid = 0` -> `aot_mul` returns -1!
        g_valid.set(&mut store, wasmtime::Val::I32(0)).unwrap();
        assert_eq!(aot_mul.call(&mut store, (6, 7)).unwrap(), -1);
    }

    #[test]
    fn test_stitched_v2_dispatcher_and_hwperm_mem0_mem1_with_k3_reg_abi() {
        // Reproduces the exact real-world `e2e_sqlite` / `e2e_zstd` composition:
        // - Fragment 0: worker with leading `if (cpu == 0) return 0;` guard, `hw_perm`-style
        //   `mem0` `i32.load8_u` (offset=0, StackOrigin::Other), `memory.fill 1`, `memory.copy 1 1`,
        //   and K=3 GPR updates (`x0, x8, x30`) chaining to Fragment 1.
        // - Fragment 1: `RegionV2` dispatcher (`0` locals, leading `if (cpu == 0) { call sub; drop; return 0; }`,
        //   `br_table` -> `return_call $sub_worker`) where `$sub_worker` updates `x0, x8, x30`.
        let fn_pc = 0x50_0000u64;

        let frag0_wasm = {
            let mut types = TypeSection::new();
            types.ty().function(
                [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
                [ValType::I64],
            );
            let mut imports = ImportSection::new();
            imports.import(
                "env",
                "memory",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: None,
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "guest_va",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: Some(65536),
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "table",
                EntityType::Table(TableType {
                    element_type: RefType::FUNCREF,
                    minimum: 0,
                    maximum: None,
                    table64: false,
                    shared: false,
                }),
            );
            let mut funcs = FunctionSection::new();
            funcs.function(0);
            let mut exports = ExportSection::new();
            exports.export("f", ExportKind::Func, 0);

            // locals: 4=npc, 5=code, 6=r0, 7=r8, 8=r30, 9=lt(cur), 10=x32(i32), 11=cpu32(i32), 12=perm_ptr(i32)
            let mut f = Function::new([(6, ValType::I64), (3, ValType::I32)]);
            // Leading `if (cpu == 0) return 0;` warmup guard.
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I64Eqz);
            f.instruction(&Instruction::If(BlockType::Empty));
            f.instruction(&Instruction::I64Const(0));
            f.instruction(&Instruction::Return);
            f.instruction(&Instruction::End);

            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(10));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::LocalSet(11));

            // Prologue loads for x0, x8, x30.
            for (slot, dst) in [(0u64, 6u32), (8, 7), (30, 8)] {
                f.instruction(&Instruction::LocalGet(10));
                f.instruction(&Instruction::I64Load(MemArg {
                    offset: slot * 8,
                    align: 3,
                    target: EncMemArgTarget::Memory(0),
                    ordering: None,
                }));
                f.instruction(&Instruction::LocalSet(dst));
            }

            f.instruction(&Instruction::Block(BlockType::Empty));
            // `hw_perm`-style `mem0` `i32.load8_u` with offset=0 from computed `StackOrigin::Other` pointer!
            f.instruction(&Instruction::I32Const(0x800));
            f.instruction(&Instruction::LocalSet(12));
            f.instruction(&Instruction::LocalGet(12));
            f.instruction(&Instruction::I32Load8U(MemArg {
                offset: 0,
                align: 0,
                target: EncMemArgTarget::Memory(0),
                ordering: None,
            }));
            f.instruction(&Instruction::I64ExtendI32U);
            f.instruction(&Instruction::LocalGet(6));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::I64Const(10));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalSet(6));

            // `memory.fill 1` & `memory.copy 1 1` on `guest_va` (mem 1) must NOT disqualify Reg-ABI!
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32Const(0x5A));
            f.instruction(&Instruction::I32Const(8));
            f.instruction(&Instruction::MemoryFill(1));
            f.instruction(&Instruction::I32Const(16));
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32Const(8));
            f.instruction(&Instruction::MemoryCopy {
                src_mem: 1,
                dst_mem: 1,
            });

            f.instruction(&Instruction::LocalGet(7));
            f.instruction(&Instruction::I64Const(1));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalSet(7));
            f.instruction(&Instruction::LocalGet(8));
            f.instruction(&Instruction::I64Const(2));
            f.instruction(&Instruction::I64Add);
            f.instruction(&Instruction::LocalSet(8));
            f.instruction(&Instruction::End);

            // Epilogue stores for x0, x8, x30.
            for (slot, src) in [(0u64, 6u32), (8, 7), (30, 8)] {
                f.instruction(&Instruction::LocalGet(10));
                f.instruction(&Instruction::LocalGet(src));
                f.instruction(&Instruction::I64Store(MemArg {
                    offset: slot * 8,
                    align: 3,
                    target: EncMemArgTarget::Memory(0),
                    ordering: None,
                }));
            }

            // Chain out to Frag 1 via `tailCallSlot` (`cpu + 512`).
            f.instruction(&Instruction::LocalGet(11));
            f.instruction(&Instruction::I64Load(MemArg {
                offset: 512,
                align: 3,
                target: EncMemArgTarget::Memory(0),
                ordering: None,
            }));
            f.instruction(&Instruction::LocalSet(9));
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&Instruction::LocalGet(2));
            f.instruction(&Instruction::LocalGet(3));
            f.instruction(&Instruction::LocalGet(9));
            f.instruction(&Instruction::I64Const(48));
            f.instruction(&Instruction::I64ShrU);
            f.instruction(&Instruction::I32WrapI64);
            f.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            f.instruction(&Instruction::End);

            let mut code = CodeSection::new();
            code.function(&f);
            let mut m = EncModule::new();
            m.section(&types);
            m.section(&imports);
            m.section(&funcs);
            m.section(&exports);
            m.section(&code);
            let meta = FnFragmentMeta {
                version: KWEMU_FN_VERSION,
                flags: FN_FLAG_FRAGMENT | FN_FLAG_RO_SEALED,
                fn_entry_pc: fn_pc,
                entry_pc: fn_pc,
                insn_count: 16,
                member_pcs: vec![fn_pc],
                internal_exit_pcs: vec![fn_pc + 0x40],
                explicit_section: true,
            };
            append_fn_meta_section(&m.finish(), &meta).unwrap()
        };

        let frag1_v2_wasm = {
            let mut types = TypeSection::new();
            types.ty().function(
                [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
                [ValType::I64],
            );
            let mut imports = ImportSection::new();
            imports.import(
                "env",
                "memory",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: None,
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "guest_va",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: Some(65536),
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "table",
                EntityType::Table(TableType {
                    element_type: RefType::FUNCREF,
                    minimum: 0,
                    maximum: None,
                    table64: false,
                    shared: false,
                }),
            );
            let mut funcs = FunctionSection::new();
            funcs.function(0); // func 0: RegionV2 dispatcher (0 declared locals)
            funcs.function(0); // func 1: sub-worker
            let mut exports = ExportSection::new();
            exports.export("f", ExportKind::Func, 0);

            // func 0: RegionV2 dispatcher with `if (cpu == 0) { call 1; drop; return 0; }` + `br_table` -> `return_call 1`
            let mut disp = Function::new(Vec::<(u32, ValType)>::new());
            disp.instruction(&Instruction::LocalGet(1));
            disp.instruction(&Instruction::I64Eqz);
            disp.instruction(&Instruction::If(BlockType::Empty));
            disp.instruction(&Instruction::I64Const(0));
            disp.instruction(&Instruction::I64Const(0));
            disp.instruction(&Instruction::I64Const(0));
            disp.instruction(&Instruction::I64Const(0));
            disp.instruction(&Instruction::Call(1));
            disp.instruction(&Instruction::Drop);
            disp.instruction(&Instruction::I64Const(0));
            disp.instruction(&Instruction::Return);
            disp.instruction(&Instruction::End);
            disp.instruction(&Instruction::Block(BlockType::Empty));
            disp.instruction(&Instruction::I32Const(0));
            disp.instruction(&Instruction::BrTable(vec![0].into(), 0));
            disp.instruction(&Instruction::End);
            disp.instruction(&Instruction::LocalGet(0));
            disp.instruction(&Instruction::LocalGet(1));
            disp.instruction(&Instruction::LocalGet(2));
            disp.instruction(&Instruction::LocalGet(3));
            disp.instruction(&Instruction::ReturnCall(1));
            disp.instruction(&Instruction::End);

            // func 1: sub-worker (`x0 *= 2`, `x8 += 10`, `x30 += 20`, returns `x0`)
            let mut sub = Function::new([(6, ValType::I64), (1, ValType::I32)]);
            sub.instruction(&Instruction::LocalGet(1));
            sub.instruction(&Instruction::I64Eqz);
            sub.instruction(&Instruction::If(BlockType::Empty));
            sub.instruction(&Instruction::I64Const(0));
            sub.instruction(&Instruction::Return);
            sub.instruction(&Instruction::End);
            sub.instruction(&Instruction::LocalGet(0));
            sub.instruction(&Instruction::I32WrapI64);
            sub.instruction(&Instruction::LocalSet(10));
            for (slot, dst) in [(0u64, 6u32), (8, 7), (30, 8)] {
                sub.instruction(&Instruction::LocalGet(10));
                sub.instruction(&Instruction::I64Load(MemArg {
                    offset: slot * 8,
                    align: 3,
                    target: EncMemArgTarget::Memory(0),
                    ordering: None,
                }));
                sub.instruction(&Instruction::LocalSet(dst));
            }
            sub.instruction(&Instruction::Block(BlockType::Empty));
            sub.instruction(&Instruction::LocalGet(6));
            sub.instruction(&Instruction::I64Const(2));
            sub.instruction(&Instruction::I64Mul);
            sub.instruction(&Instruction::LocalSet(6));
            sub.instruction(&Instruction::LocalGet(7));
            sub.instruction(&Instruction::I64Const(10));
            sub.instruction(&Instruction::I64Add);
            sub.instruction(&Instruction::LocalSet(7));
            sub.instruction(&Instruction::LocalGet(8));
            sub.instruction(&Instruction::I64Const(20));
            sub.instruction(&Instruction::I64Add);
            sub.instruction(&Instruction::LocalSet(8));
            sub.instruction(&Instruction::End);
            for (slot, src) in [(0u64, 6u32), (8, 7), (30, 8)] {
                sub.instruction(&Instruction::LocalGet(10));
                sub.instruction(&Instruction::LocalGet(src));
                sub.instruction(&Instruction::I64Store(MemArg {
                    offset: slot * 8,
                    align: 3,
                    target: EncMemArgTarget::Memory(0),
                    ordering: None,
                }));
            }
            sub.instruction(&Instruction::LocalGet(6));
            sub.instruction(&Instruction::Return);
            sub.instruction(&Instruction::End);

            let mut code = CodeSection::new();
            code.function(&disp);
            code.function(&sub);
            let mut m = EncModule::new();
            m.section(&types);
            m.section(&imports);
            m.section(&funcs);
            m.section(&exports);
            m.section(&code);
            let meta = FnFragmentMeta {
                version: KWEMU_FN_VERSION,
                flags: FN_FLAG_FRAGMENT | FN_FLAG_RO_SEALED,
                fn_entry_pc: fn_pc,
                entry_pc: fn_pc + 0x40,
                insn_count: 14,
                member_pcs: vec![fn_pc + 0x40],
                internal_exit_pcs: Vec::new(),
                explicit_section: true,
            };
            append_fn_meta_section(&m.finish(), &meta).unwrap()
        };

        let h0 = hex::encode(Sha256::digest(&frag0_wasm));
        let h1 = hex::encode(Sha256::digest(&frag1_v2_wasm));
        let inputs = vec![
            InputModule::from_bytes(frag0_wasm, 0),
            InputModule::from_bytes(frag1_v2_wasm, 1),
        ];

        let out_k0 =
            link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 0).unwrap();
        let out_k3 =
            link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 3).unwrap();

        assert_eq!(out_k0.stats.functions_stitched, 1);
        assert_eq!(out_k0.stats.fragments_reassembled, 2);
        assert_eq!(out_k0.stats.reg_abi_k, 0);

        assert_eq!(out_k3.stats.functions_stitched, 1);
        assert_eq!(out_k3.stats.fragments_reassembled, 2);
        assert_eq!(out_k3.stats.reg_abi_k, 3);
        assert!(out_k3.stats.reg_abi_pro_loads_elim >= 6);
        assert!(out_k3.stats.reg_abi_epi_stores_elim >= 6);

        let engine = test_cranelift_engine(true);
        let run_case = |out: &SuperLinkOutput| -> (i64, i64, [u64; 3], u8) {
            let cwasm = engine.precompile_module(&out.super_wasm).unwrap();
            let module = unsafe { Module::deserialize(&engine, &cwasm) }.unwrap();
            let mut store = Store::new(&engine, ());
            let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
            let guest_va =
                Memory::new(&mut store, WtMemType::new(1, Some(65536)).unwrap()).unwrap();
            let table = Table::new(
                &mut store,
                WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
                wasmtime::Ref::Func(None),
            )
            .unwrap();
            let manifest = SuperAotManifest {
                version: SUPER_MANIFEST_VERSION,
                caps: 0,
                is_mem32: true,
                has_guest_va: true,
                has_table: true,
                engine_fingerprint: "test".into(),
                hashes: out.ordered_hashes.clone(),
                pgo_instrumented: out.pgo_instrumented,
                pgo_edge_map: out.pgo_edge_map.clone(),
                pgo_module_map: out.pgo_module_map.clone(),
                stats: out.stats.clone(),
            };
            let mut rt = SuperModuleRuntime::instantiate(
                &mut store,
                &module,
                &manifest,
                memory,
                Some(guest_va),
                Some(table),
            )
            .unwrap();

            let (_, f0, g0) = rt.entries[&h0].clone();
            let (_, f1, g1) = rt.entries[&h1].clone();
            table
                .set(&mut store, 1, wasmtime::Ref::Func(Some(f0)))
                .unwrap();
            rt.bind_slot(&mut store, 1, g0);
            table
                .set(&mut store, 2, wasmtime::Ref::Func(Some(f1)))
                .unwrap();
            rt.bind_slot(&mut store, 2, g1);

            let f0_t = f0.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
            let f1_t = f1.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();

            // 1. Warmup `cpu == 0` call must cleanly return 0 on both shims.
            let warm = f0_t.call(&mut store, (0, 0, 0, 0)).unwrap()
                + f1_t.call(&mut store, (0, 0, 0, 0)).unwrap();

            // 2. Real execution: x0=5, perm_byte[0x800]=3 -> (5+3+10)*2 = 36; x8: 100+1+10=111; x30: 200+2+20=222!
            let x_addr = 0x100usize;
            let cpu_addr = 0x1000usize;
            {
                let mem = memory.data_mut(&mut store);
                mem[x_addr..x_addr + 8].copy_from_slice(&5u64.to_le_bytes());
                mem[x_addr + 64..x_addr + 72].copy_from_slice(&100u64.to_le_bytes());
                mem[x_addr + 240..x_addr + 248].copy_from_slice(&200u64.to_le_bytes());
                mem[0x800] = 3;
                mem[cpu_addr + 512..cpu_addr + 520]
                    .copy_from_slice(&(2u64 << 48).to_le_bytes());
            }
            let res = f0_t
                .call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 1))
                .unwrap();
            let mem = memory.data(&store);
            let regs = [
                u64::from_le_bytes(mem[x_addr..x_addr + 8].try_into().unwrap()),
                u64::from_le_bytes(mem[x_addr + 64..x_addr + 72].try_into().unwrap()),
                u64::from_le_bytes(mem[x_addr + 240..x_addr + 248].try_into().unwrap()),
            ];
            let gva_byte = guest_va.data(&store)[16];
            (warm, res, regs, gva_byte)
        };

        let r0 = run_case(&out_k0);
        let r3 = run_case(&out_k3);
        assert_eq!(r3, r0);
        assert_eq!(r3, (0, 36, [36, 111, 222], 0x5A));
    }

    #[test]
    fn test_pack_mjs_whole_elf_aot_with_imports_and_private_table_merges_with_stitched_k3_jit() {
        // Offline `pack.mjs`-shaped `.kw-aot.wasm` module:
        // - imports `env.memory`, `env.guest_va`, and 3 helper funcs (`dispatch_call`, `handle_svc`, `step_fallback`)
        // - defines its own private `table 0` (funcref, 2..2) + active `element` segment
        // - calls its own lifted function indirectly via its private table AND reads `g_seg_valid`!
        let aot_pack_wasm = {
            let mut types = TypeSection::new();
            types
                .ty()
                .function([ValType::I64, ValType::I32, ValType::I32], [ValType::I32]); // type 0: helper
            types
                .ty()
                .function([ValType::I64, ValType::I64], [ValType::I64]); // type 1: lifted fn

            let mut imports = ImportSection::new();
            imports.import(
                "env",
                "memory",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: None,
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import(
                "env",
                "guest_va",
                EntityType::Memory(MemoryType {
                    minimum: 1,
                    maximum: None,
                    memory64: false,
                    shared: false,
                    page_size_log2: None,
                }),
            );
            imports.import("env", "dispatch_call", EntityType::Function(0));
            imports.import("env", "handle_svc", EntityType::Function(0));
            imports.import("env", "step_fallback", EntityType::Function(0));

            let mut funcs = FunctionSection::new();
            funcs.function(1); // func 3: leaf_add
            funcs.function(1); // func 4: aot_entry (indirect call into private table[0] -> func 3)

            let mut tables = TableSection::new();
            tables.table(TableType {
                element_type: RefType::FUNCREF,
                minimum: 2,
                maximum: Some(2),
                table64: false,
                shared: false,
            });

            let mut globals = GlobalSection::new();
            globals.global(
                GlobalType {
                    val_type: ValType::I32,
                    mutable: true,
                    shared: false,
                },
                &ConstExpr::i32_const(1),
            );

            let mut exports = ExportSection::new();
            exports.export("aot_entry", ExportKind::Func, 4);
            exports.export("g_seg_valid", ExportKind::Global, 0);

            let mut elems = ElementSection::new();
            elems.active(
                Some(0),
                &ConstExpr::i32_const(0),
                Elements::Functions(Cow::Borrowed(&[3u32, 4u32])),
            );

            // func 3: `a + b + 100`
            let mut f3 = Function::new(Vec::<(u32, ValType)>::new());
            f3.instruction(&Instruction::LocalGet(0));
            f3.instruction(&Instruction::LocalGet(1));
            f3.instruction(&Instruction::I64Add);
            f3.instruction(&Instruction::I64Const(100));
            f3.instruction(&Instruction::I64Add);
            f3.instruction(&Instruction::End);

            // func 4: call_indirect table 0 [0] (func 3) + stub call `dispatch_call` (func 0 -> 0)
            let mut f4 = Function::new(Vec::<(u32, ValType)>::new());
            f4.instruction(&Instruction::LocalGet(0));
            f4.instruction(&Instruction::LocalGet(1));
            f4.instruction(&Instruction::I32Const(0));
            f4.instruction(&Instruction::CallIndirect {
                type_index: 1,
                table_index: 0,
            });
            f4.instruction(&Instruction::I64Const(0));
            f4.instruction(&Instruction::I32Const(0));
            f4.instruction(&Instruction::I32Const(0));
            f4.instruction(&Instruction::Call(0));
            f4.instruction(&Instruction::I64ExtendI32U);
            f4.instruction(&Instruction::I64Add);
            f4.instruction(&Instruction::End);

            let mut code = CodeSection::new();
            code.function(&f3);
            code.function(&f4);

            let mut m = EncModule::new();
            m.section(&types);
            m.section(&imports);
            m.section(&funcs);
            m.section(&tables);
            m.section(&globals);
            m.section(&exports);
            m.section(&elems);
            m.section(&code);
            m.finish()
        };

        let fn_pc = 0xA0_0000;
        let slots = [0u8, 8, 30];
        let jit0 = build_fn_fragment_worker(
            fn_pc,
            fn_pc,
            &slots,
            &[FragRegOp::Add(7), FragRegOp::Add(1), FragRegOp::Add(2)],
            Some(fn_pc + 0x40),
            Some(512),
            18,
            0,
            true,
            true,
        );
        let jit1 = build_fn_fragment_worker(
            fn_pc,
            fn_pc + 0x40,
            &slots,
            &[FragRegOp::Mul(2), FragRegOp::Add(10), FragRegOp::Add(20)],
            None,
            None,
            20,
            0,
            true,
            true,
        );
        let h_jit0 = hex::encode(Sha256::digest(&jit0));
        let h_jit1 = hex::encode(Sha256::digest(&jit1));

        let inputs = vec![
            InputModule::from_aot_wasm("pack_mjs_test", aot_pack_wasm),
            InputModule::from_bytes(jit0, 1),
            InputModule::from_bytes(jit1, 2),
        ];

        let out =
            link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), 3).unwrap();
        assert_eq!(out.stats.aot_seeded_modules, 1);
        assert_eq!(out.stats.functions_stitched, 1);
        assert_eq!(out.stats.reg_abi_k, 3);

        let engine = test_cranelift_engine(true);
        let cwasm = engine.precompile_module(&out.super_wasm).unwrap();
        let module = unsafe { Module::deserialize(&engine, &cwasm) }.unwrap();
        let mut store = Store::new(&engine, ());
        let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
        let guest_va = Memory::new(&mut store, WtMemType::new(1, Some(65536)).unwrap()).unwrap();
        let table = Table::new(
            &mut store,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();
        let manifest = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: true,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out.ordered_hashes.clone(),
            pgo_instrumented: out.pgo_instrumented,
            pgo_edge_map: out.pgo_edge_map.clone(),
            pgo_module_map: out.pgo_module_map.clone(),
            stats: out.stats.clone(),
        };
        let mut rt = SuperModuleRuntime::instantiate(
            &mut store,
            &module,
            &manifest,
            memory,
            Some(guest_va),
            Some(table),
        )
        .unwrap();

        // AOT entry executes indirect call through its remapped private table cleanly!
        let aot_entry = rt
            .lookup_aot_func("aot_entry")
            .expect("aot_entry")
            .typed::<(i64, i64), i64>(&store)
            .unwrap();
        assert_eq!(aot_entry.call(&mut store, (5, 7)).unwrap(), 112);

        // Stitched K=3 Reg-ABI JIT fragments execute cleanly in the same unified Instance!
        let (_, f_jit0, g_jit0) = rt.entries[&h_jit0].clone();
        let (_, f_jit1, g_jit1) = rt.entries[&h_jit1].clone();
        table
            .set(&mut store, 1, wasmtime::Ref::Func(Some(f_jit0)))
            .unwrap();
        rt.bind_slot(&mut store, 1, g_jit0);
        table
            .set(&mut store, 2, wasmtime::Ref::Func(Some(f_jit1)))
            .unwrap();
        rt.bind_slot(&mut store, 2, g_jit1);
        memory.data_mut(&mut store)[0..8].copy_from_slice(&3u64.to_le_bytes());
        memory.data_mut(&mut store)[512..520].copy_from_slice(&(2u64 << 48).to_le_bytes());
        let jit_res = f_jit0
            .typed::<(i64, i64, i64, i64), i64>(&store)
            .unwrap()
            .call(&mut store, (0, 0, 0, 1))
            .unwrap();
        assert_eq!(jit_res, 20); // (3 + 7) * 2 = 20
    }

    /// Build a wide relocatable mem32 worker supporting up to 12 GPR slots, optional multi-target
    /// exits, optional `CallIndirect` helper calls, and optional `metadata.code.branch_hint`.
    fn build_wide_reg_abi_worker(
        own_pc: u64,
        gpr_slots: &[u8],
        deltas: &[i64],
        next_pcs: &[u64],
        helper_slots: &[i32],
    ) -> Vec<u8> {
        assert!(gpr_slots.len() <= 12);
        assert_eq!(gpr_slots.len(), deltas.len());
        let mut types = TypeSection::new();
        types.ty().function(
            [ValType::I64, ValType::I64, ValType::I64, ValType::I64],
            [ValType::I64],
        );
        if !helper_slots.is_empty() {
            types.ty().function([ValType::I64], []);
        }
        let mut imports = ImportSection::new();
        imports.import(
            "env",
            "memory",
            EntityType::Memory(MemoryType {
                minimum: 1,
                maximum: None,
                memory64: false,
                shared: false,
                page_size_log2: None,
            }),
        );
        imports.import(
            "env",
            "table",
            EntityType::Table(TableType {
                element_type: RefType::FUNCREF,
                minimum: 0,
                maximum: None,
                table64: false,
                shared: false,
            }),
        );
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);

        // Locals:
        //   0..3 = params (x, cpu, irqp, jl)
        //   4..10 = core (4=npc, 5=code, 6..9, 10=lt)
        //   11..22 = up to 12 GPR locals (i64)
        //   23 = l_x32 (i32), 24 = l_cpu32 (i32), 25 = l_irq32 (i32)
        let mut body = Function::new([(19, ValType::I64), (3, ValType::I32)]);
        let mut hints = Vec::new();
        let ma = |off: u64| MemArg {
            offset: off,
            align: 3,
            target: EncMemArgTarget::Memory(0),
            ordering: None,
        };

        // Warmup guard `if (cpu == 0) return 0;`.
        body.instruction(&Instruction::LocalGet(1));
        body.instruction(&Instruction::I64Eqz);
        hints.push(EncBranchHint {
            branch_func_offset: body.byte_len() as u32,
            branch_hint_value: 0,
        });
        body.instruction(&Instruction::If(BlockType::Empty));
        body.instruction(&Instruction::I64Const(0));
        body.instruction(&Instruction::Return);
        body.instruction(&Instruction::End);

        // `initPtrs`
        body.instruction(&Instruction::LocalGet(0));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(23));
        body.instruction(&Instruction::LocalGet(1));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(24));
        body.instruction(&Instruction::LocalGet(2));
        body.instruction(&Instruction::I32WrapI64);
        body.instruction(&Instruction::LocalSet(25));

        // Depth-0 prologue loads.
        for (i, &slot) in gpr_slots.iter().enumerate() {
            body.instruction(&Instruction::LocalGet(23));
            body.instruction(&Instruction::I64Load(ma((slot as u64) * 8)));
            body.instruction(&Instruction::LocalSet(11 + i as u32));
        }

        // Main outer `block` (depth 0 -> 1)
        body.instruction(&Instruction::Block(BlockType::Empty));
        body.instruction(&Instruction::LocalGet(3));
        body.instruction(&Instruction::I64Eqz);
        hints.push(EncBranchHint {
            branch_func_offset: body.byte_len() as u32,
            branch_hint_value: 0,
        });
        body.instruction(&Instruction::If(BlockType::Empty));
        body.instruction(&Instruction::I64Const(own_pc as i64));
        body.instruction(&Instruction::LocalSet(L_NPC));
        body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
        body.instruction(&Instruction::LocalSet(L_CODE));
        body.instruction(&Instruction::Br(1));
        body.instruction(&Instruction::End);

        for (i, &delta) in deltas.iter().enumerate() {
            if delta != 0 {
                body.instruction(&Instruction::LocalGet(11 + i as u32));
                body.instruction(&Instruction::I64Const(delta));
                body.instruction(&Instruction::I64Add);
                body.instruction(&Instruction::LocalSet(11 + i as u32));
            }
        }

        for &hslot in helper_slots {
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::I32Const(hslot));
            body.instruction(&Instruction::CallIndirect {
                type_index: 1,
                table_index: 0,
            });
        }

        if next_pcs.is_empty() {
            body.instruction(&Instruction::I64Const(own_pc as i64));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE_STOP as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
        } else if next_pcs.len() == 1 {
            body.instruction(&Instruction::I64Const(next_pcs[0] as i64));
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
        } else {
            // Select target 0 when `jl == 1`, else target 1 (allows driving arbitrary PGO ratios).
            body.instruction(&Instruction::I64Const(next_pcs[0] as i64));
            body.instruction(&Instruction::I64Const(next_pcs[1] as i64));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::I64Const(1));
            body.instruction(&Instruction::I64Eq);
            body.instruction(&Instruction::Select);
            body.instruction(&Instruction::LocalSet(L_NPC));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::LocalSet(L_CODE));
        }
        body.instruction(&Instruction::End);

        // Depth-0 epilogue stores.
        for (i, &slot) in gpr_slots.iter().enumerate() {
            body.instruction(&Instruction::LocalGet(23));
            body.instruction(&Instruction::LocalGet(11 + i as u32));
            body.instruction(&Instruction::I64Store(ma((slot as u64) * 8)));
        }

        // `chainOut` block (for next_pcs): read target table slot from `cpu[512 + (l_npc == next_pcs[0] ? 0 : 8)]`.
        if !next_pcs.is_empty() {
            body.instruction(&Instruction::Block(BlockType::Empty));
            body.instruction(&Instruction::LocalGet(L_CODE));
            body.instruction(&Instruction::I64Const(CODE_DONE as i64));
            body.instruction(&Instruction::I64Sub);
            body.instruction(&Instruction::I64Const(2));
            body.instruction(&Instruction::I64GeU);
            hints.push(EncBranchHint {
                branch_func_offset: body.byte_len() as u32,
                branch_hint_value: 0,
            });
            body.instruction(&Instruction::BrIf(0));
            if next_pcs.len() == 1 {
                body.instruction(&Instruction::LocalGet(24));
                body.instruction(&Instruction::I64Load(ma(512)));
                body.instruction(&Instruction::LocalSet(10));
            } else {
                body.instruction(&Instruction::LocalGet(24));
                body.instruction(&Instruction::I64Load(ma(512)));
                body.instruction(&Instruction::LocalGet(24));
                body.instruction(&Instruction::I64Load(ma(520)));
                body.instruction(&Instruction::LocalGet(3));
                body.instruction(&Instruction::I64Const(1));
                body.instruction(&Instruction::I64Eq);
                body.instruction(&Instruction::Select);
                body.instruction(&Instruction::LocalSet(10));
            }
            body.instruction(&Instruction::LocalGet(0));
            body.instruction(&Instruction::LocalGet(1));
            body.instruction(&Instruction::LocalGet(2));
            body.instruction(&Instruction::LocalGet(3));
            body.instruction(&Instruction::LocalGet(10));
            body.instruction(&Instruction::I64Const(48));
            body.instruction(&Instruction::I64ShrU);
            body.instruction(&Instruction::I32WrapI64);
            body.instruction(&Instruction::ReturnCallIndirect {
                type_index: 0,
                table_index: 0,
            });
            body.instruction(&Instruction::End);
        }

        body.instruction(&Instruction::LocalGet(23));
        body.instruction(&Instruction::LocalGet(L_NPC));
        body.instruction(&Instruction::I64Store(ma(256)));
        body.instruction(&Instruction::LocalGet(L_CODE));
        body.instruction(&Instruction::End);

        let mut code = CodeSection::new();
        code.function(&body);
        let mut bh = BranchHints::new();
        bh.function_hints(0, hints);
        let mut m = EncModule::new();
        m.section(&types);
        m.section(&imports);
        m.section(&funcs);
        m.section(&exports);
        m.section(&bh);
        m.section(&code);
        m.finish()
    }

    #[test]
    fn test_reg_abi_k6_and_k8_parity_and_helper_spill_reload() {
        let slots = [0u8, 1, 2, 3, 4, 5, 30, 31];
        let m0 = build_wide_reg_abi_worker(
            0x20_0000,
            &slots,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[0x20_1000],
            &[10], // `CallIndirect` helper at slot 10 mutates `x[31]` (`sp`) in mem0!
        );
        let m1 = build_wide_reg_abi_worker(
            0x20_1000,
            &slots,
            &[10, 20, 30, 40, 50, 60, 70, 80],
            &[],
            &[],
        );
        let h0 = hex::encode(Sha256::digest(&m0));
        let h1 = hex::encode(Sha256::digest(&m1));
        let inputs = vec![InputModule::from_bytes(m0, 0), InputModule::from_bytes(m1, 1)];
        let engine = test_cranelift_engine(true);

        let mut baseline: Option<[u64; 8]> = None;
        for &req_k in &[0usize, 3, 6, 8] {
            let out = link_super_module_with_reg_abi(&inputs, &SuperLinkOptions::default(), req_k)
                .unwrap();
            assert_eq!(out.stats.reg_abi_k, req_k);
            assert_eq!(
                count_branch_hints(&out.super_wasm).expect("valid branch hints"),
                out.stats.branch_hints_out as u64
            );
            if req_k >= 6 {
                assert!(out.stats.reg_abi_pro_loads_elim >= req_k * 2);
                assert!(out.stats.reg_abi_epi_stores_elim >= req_k * 2);
            }

            let cwasm = engine.precompile_module(&out.super_wasm).unwrap();
            let module = unsafe { Module::deserialize(&engine, &cwasm) }.unwrap();
            let mut store = Store::new(&engine, ());
            let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
            let table = Table::new(
                &mut store,
                WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
                wasmtime::Ref::Func(None),
            )
            .unwrap();
            let mem_copy = memory;
            let helper = Func::wrap(&mut store, move |mut caller: wasmtime::Caller<'_, ()>, x_ptr: i64| {
                let sp_off = (x_ptr as usize) + 31 * 8;
                let data = mem_copy.data_mut(&mut caller);
                let sp = u64::from_le_bytes(data[sp_off..sp_off + 8].try_into().unwrap());
                // Record observed `sp` from mem0 at scratch offset `0x500` (proves K=8 spilled
                // live `sp == 808` to mem0 before `CallIndirect`!).
                data[0x500..0x508].copy_from_slice(&sp.to_le_bytes());
            });
            table
                .set(&mut store, 10, wasmtime::Ref::Func(Some(helper)))
                .unwrap();

            let manifest = SuperAotManifest {
                version: SUPER_MANIFEST_VERSION,
                caps: 0,
                is_mem32: true,
                has_guest_va: false,
                has_table: true,
                engine_fingerprint: "test".into(),
                hashes: out.ordered_hashes.clone(),
                pgo_instrumented: out.pgo_instrumented,
                pgo_edge_map: out.pgo_edge_map.clone(),
                pgo_module_map: out.pgo_module_map.clone(),
                stats: out.stats.clone(),
            };
            let mut rt = SuperModuleRuntime::instantiate(
                &mut store,
                &module,
                &manifest,
                memory,
                None,
                Some(table),
            )
            .unwrap();
            let (_, f0, g0) = rt.entries[&h0].clone();
            let (_, f1, g1) = rt.entries[&h1].clone();
            table
                .set(&mut store, 1, wasmtime::Ref::Func(Some(f0)))
                .unwrap();
            rt.bind_slot(&mut store, 1, g0);
            table
                .set(&mut store, 2, wasmtime::Ref::Func(Some(f1)))
                .unwrap();
            rt.bind_slot(&mut store, 2, g1);

            let x_addr = 0x100usize;
            let cpu_addr = 0x1000usize;
            {
                let mem = memory.data_mut(&mut store);
                for (i, &s) in slots.iter().enumerate() {
                    let off = x_addr + (s as usize) * 8;
                    mem[off..off + 8].copy_from_slice(&((i as u64 + 1) * 100).to_le_bytes());
                }
                mem[cpu_addr + 512..cpu_addr + 520]
                    .copy_from_slice(&(2u64 << 48).to_le_bytes());
            }

            let f0_t = f0.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
            let rc = f0_t
                .call(&mut store, (x_addr as i64, cpu_addr as i64, 0x2000, 1))
                .unwrap();
            assert_eq!(rc, CODE_DONE_STOP as i64);

            let mem = memory.data(&store);
            let mut got = [0u64; 8];
            for (i, &s) in slots.iter().enumerate() {
                let off = x_addr + (s as usize) * 8;
                got[i] = u64::from_le_bytes(mem[off..off + 8].try_into().unwrap());
            }
            if let Some(ref exp) = baseline {
                assert_eq!(&got, exp, "K={req_k} register parity mismatch");
            } else {
                baseline = Some(got);
            }
            // Verify all 8 GPRs match K=0 baseline exactly (`sp` = 800 + 8 + 80 = 888) AND
            // for K=8 the helper observed spilled live `sp == 808` in mem0 before `CallIndirect`!
            assert_eq!(got[7], 888);
            if req_k == 8 {
                let helper_saw_sp = u64::from_le_bytes(mem[0x500..0x508].try_into().unwrap());
                assert_eq!(helper_saw_sp, 808);
            }
        }
    }

    #[test]
    fn test_reg_abi_adaptive_profitability_gating() {
        // 1. Hot 8-GPR chained cycle: adaptive mode promotes >= 4 hot registers.
        let slots = [0u8, 1, 2, 3, 4, 5, 30, 31];
        let m0 = build_wide_reg_abi_worker(0x30_0000, &slots, &[1; 8], &[0x30_1000], &[]);
        let m1 = build_wide_reg_abi_worker(0x30_1000, &slots, &[2; 8], &[0x30_0000], &[]);
        let opts_adapt = SuperLinkOptions {
            adaptive_reg_abi: true,
            ..SuperLinkOptions::default()
        };
        let out_hot =
            link_super_module_with_reg_abi(&[InputModule::from_bytes(m0, 0), InputModule::from_bytes(m1, 1)], &opts_adapt, MAX_SUPER_REG_ABI_K)
                .unwrap();
        assert!(out_hot.stats.reg_abi_adaptive);
        assert!(
            out_hot.stats.reg_abi_k >= 4 && out_hot.stats.reg_abi_k <= MAX_SUPER_REG_ABI_K,
            "expected adaptive K in 4..=8, got {}",
            out_hot.stats.reg_abi_k
        );

        // 2. Helper-dominated single-register cold module with 0 direct edges: profitability
        //    gating refuses unprofitable promotion (K == 0)!
        let m_cold = build_wide_reg_abi_worker(0x31_0000, &[0], &[1], &[], &[10, 10, 10, 10]);
        let out_cold =
            link_super_module_with_reg_abi(&[InputModule::from_bytes(m_cold, 0)], &opts_adapt, MAX_SUPER_REG_ABI_K)
                .unwrap();
        assert!(out_cold.stats.reg_abi_adaptive);
        assert_eq!(
            out_cold.stats.reg_abi_k, 0,
            "unprofitable CallIndirect-heavy 0-edge module should gate to K=0"
        );
    }

    #[test]
    fn test_pgo_counter_harvest_and_branch_hint_synthesis_recompilation() {
        let slots = [0u8, 8, 30];
        let m_disp = build_wide_reg_abi_worker(
            0x40_0000,
            &slots,
            &[1, 0, 0],
            &[0x40_1000, 0x40_2000],
            &[],
        );
        let m_cold = build_wide_reg_abi_worker(0x40_1000, &slots, &[10, 0, 0], &[], &[]);
        let m_hot = build_wide_reg_abi_worker(0x40_2000, &slots, &[100, 0, 0], &[], &[]);
        let h_disp = hex::encode(Sha256::digest(&m_disp));
        let h_cold = hex::encode(Sha256::digest(&m_cold));
        let h_hot = hex::encode(Sha256::digest(&m_hot));
        let inputs = vec![
            InputModule::from_bytes(m_disp, 0),
            InputModule::from_bytes(m_cold, 1),
            InputModule::from_bytes(m_hot, 2),
        ];

        // Pass 1: link with `instrument_pgo_counters = true`, run 20x to `m_hot` and 1x to `m_cold`.
        let opts_p1 = SuperLinkOptions {
            instrument_pgo_counters: true,
            ..SuperLinkOptions::default()
        };
        let out_p1 = link_super_module_with_reg_abi(&inputs, &opts_p1, 0).unwrap();
        assert!(out_p1.pgo_instrumented);
        assert!(!out_p1.pgo_edge_map.is_empty());
        assert_eq!(out_p1.pgo_module_map.len(), 3);

        let engine = test_cranelift_engine(true);
        let harvested = {
            let cwasm = engine.precompile_module(&out_p1.super_wasm).unwrap();
            let module = unsafe { Module::deserialize(&engine, &cwasm) }.unwrap();
            let mut store = Store::new(&engine, ());
            let memory = Memory::new(&mut store, WtMemType::new(1, None).unwrap()).unwrap();
            let table = Table::new(
                &mut store,
                WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
                wasmtime::Ref::Func(None),
            )
            .unwrap();
            let manifest = SuperAotManifest {
                version: SUPER_MANIFEST_VERSION,
                caps: 0,
                is_mem32: true,
                has_guest_va: false,
                has_table: true,
                engine_fingerprint: "test".into(),
                hashes: out_p1.ordered_hashes.clone(),
                pgo_instrumented: out_p1.pgo_instrumented,
                pgo_edge_map: out_p1.pgo_edge_map.clone(),
                pgo_module_map: out_p1.pgo_module_map.clone(),
                stats: out_p1.stats.clone(),
            };
            let mut rt = SuperModuleRuntime::instantiate(
                &mut store,
                &module,
                &manifest,
                memory,
                None,
                Some(table),
            )
            .unwrap();
            let (_, f_disp, g_disp) = rt.entries[&h_disp].clone();
            let (_, f_cold, g_cold) = rt.entries[&h_cold].clone();
            let (_, f_hot, g_hot) = rt.entries[&h_hot].clone();
            table.set(&mut store, 1, wasmtime::Ref::Func(Some(f_disp))).unwrap();
            rt.bind_slot(&mut store, 1, g_disp);
            table.set(&mut store, 2, wasmtime::Ref::Func(Some(f_cold))).unwrap();
            rt.bind_slot(&mut store, 2, g_cold);
            table.set(&mut store, 3, wasmtime::Ref::Func(Some(f_hot))).unwrap();
            rt.bind_slot(&mut store, 3, g_hot);

            let cpu_addr = 0x1000usize;
            {
                let mem = memory.data_mut(&mut store);
                mem[cpu_addr + 512..cpu_addr + 520].copy_from_slice(&(2u64 << 48).to_le_bytes());
                mem[cpu_addr + 520..cpu_addr + 528].copy_from_slice(&(3u64 << 48).to_le_bytes());
            }
            let f_t = f_disp.typed::<(i64, i64, i64, i64), i64>(&store).unwrap();
            // 1 call with jl=1 -> cold (0x40_1000)
            assert_eq!(f_t.call(&mut store, (0x100, cpu_addr as i64, 0x2000, 1)).unwrap(), CODE_DONE_STOP as i64);
            // 20 calls with jl=2 -> hot (0x40_2000)
            for _ in 0..20 {
                assert_eq!(f_t.call(&mut store, (0x100, cpu_addr as i64, 0x2000, 2)).unwrap(), CODE_DONE_STOP as i64);
            }
            rt.harvest_pgo_profile(&mut store, &manifest)
        };

        assert!(harvested.exact_counters);
        assert_eq!(harvested.module_weight(&h_disp), 21);
        assert_eq!(harvested.module_weight(&h_hot), 20);
        assert_eq!(harvested.module_weight(&h_cold), 1);
        assert_eq!(harvested.edge_count(0x40_0000, 0x40_2000), 20);
        assert_eq!(harvested.edge_count(0x40_0000, 0x40_1000), 1);

        // Pass 2: recompile zero-counter Super-Module with harvested exact PGO profile + K=3 Reg-ABI!
        let opts_p2 = SuperLinkOptions {
            pgo_profile: Some(harvested),
            synthesize_branch_hints: true,
            instrument_pgo_counters: false,
            ..SuperLinkOptions::default()
        };
        let out_p2 = link_super_module_with_reg_abi(&inputs, &opts_p2, 3).unwrap();
        assert!(!out_p2.pgo_instrumented);
        assert!(out_p2.stats.pgo_exact_counters);
        assert!(out_p2.stats.pgo_profile_edges >= 2);
        assert!(out_p2.stats.branch_hints_synthesized > 0);
        assert_eq!(out_p2.stats.reg_abi_k, 3);
        assert_eq!(
            count_branch_hints(&out_p2.super_wasm).expect("valid PGO branch hints"),
            out_p2.stats.branch_hints_out as u64
        );

        // Verify Wasmtime 52.0.1 compiles & runs the PGO-recompiled module with exact parity!
        let cwasm2 = engine.precompile_module(&out_p2.super_wasm).unwrap();
        let mod2 = unsafe { Module::deserialize(&engine, &cwasm2) }.unwrap();
        let mut store2 = Store::new(&engine, ());
        let mem2 = Memory::new(&mut store2, WtMemType::new(1, None).unwrap()).unwrap();
        let tbl2 = Table::new(
            &mut store2,
            WtTableType::new(wasmtime::RefType::FUNCREF, 16, None).unwrap(),
            wasmtime::Ref::Func(None),
        )
        .unwrap();
        let man2 = SuperAotManifest {
            version: SUPER_MANIFEST_VERSION,
            caps: 0,
            is_mem32: true,
            has_guest_va: false,
            has_table: true,
            engine_fingerprint: "test".into(),
            hashes: out_p2.ordered_hashes.clone(),
            pgo_instrumented: false,
            pgo_edge_map: Vec::new(),
            pgo_module_map: Vec::new(),
            stats: out_p2.stats.clone(),
        };
        let mut rt2 = SuperModuleRuntime::instantiate(&mut store2, &mod2, &man2, mem2, None, Some(tbl2)).unwrap();
        let (_, f_disp, g_disp) = rt2.entries[&h_disp].clone();
        let (_, f_cold, g_cold) = rt2.entries[&h_cold].clone();
        let (_, f_hot, g_hot) = rt2.entries[&h_hot].clone();
        tbl2.set(&mut store2, 1, wasmtime::Ref::Func(Some(f_disp))).unwrap();
        rt2.bind_slot(&mut store2, 1, g_disp);
        tbl2.set(&mut store2, 2, wasmtime::Ref::Func(Some(f_cold))).unwrap();
        rt2.bind_slot(&mut store2, 2, g_cold);
        tbl2.set(&mut store2, 3, wasmtime::Ref::Func(Some(f_hot))).unwrap();
        rt2.bind_slot(&mut store2, 3, g_hot);
        {
            let mem = mem2.data_mut(&mut store2);
            mem[0x100..0x108].copy_from_slice(&5u64.to_le_bytes());
            mem[0x1000 + 512..0x1000 + 520].copy_from_slice(&(2u64 << 48).to_le_bytes());
            mem[0x1000 + 520..0x1000 + 528].copy_from_slice(&(3u64 << 48).to_le_bytes());
        }
        let f_t2 = f_disp.typed::<(i64, i64, i64, i64), i64>(&store2).unwrap();
        assert_eq!(f_t2.call(&mut store2, (0x100, 0x1000, 0x2000, 2)).unwrap(), CODE_DONE_STOP as i64);
        let x0_final = u64::from_le_bytes(mem2.data(&store2)[0x100..0x108].try_into().unwrap());
        assert_eq!(x0_final, 5 + 1 + 100);
    }
}
