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
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;
use wasm_encoder::reencode::{self, Reencode};
use wasm_encoder::{
    BlockType, BranchHint as EncBranchHint, BranchHints, CodeSection, ConstExpr, EntityType,
    ExportKind, ExportSection, Function, FunctionSection, GlobalSection, GlobalType, ImportSection,
    Instruction, MemArg, MemArgTarget as EncMemArgTarget, MemoryType, Module as EncModule,
    TableType, TypeSection, ValType,
};
use wasmparser::{
    CompositeInnerType, ExternalKind, KnownCustom, MemArgTarget as ParseMemArgTarget, Operator,
    Parser, Payload, TypeRef,
};
use wasmtime::error::Context;
use wasmtime::{Extern, Func, Global, Instance, Memory, Module, Result, Store, Table, bail};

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

pub const SUPER_MANIFEST_VERSION: u32 = 2;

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
}

impl Default for SuperLinkOptions {
    fn default() -> Self {
        Self {
            max_direct_targets: 4,
            pgo_layout: true,
            direct_calls: true,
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
    pub naive_mean_span_bytes: f64,
    pub pgo_mean_span_bytes: f64,
    pub naive_within_64k_pct: f64,
    pub pgo_within_64k_pct: f64,
    pub naive_adjacent_edges: usize,
    pub pgo_adjacent_edges: usize,
    pub raw_wasm_bytes: usize,
    pub super_wasm_bytes: usize,
    pub link_ms: f64,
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
    pub stats: SuperLinkStats,
}

/// Live instantiated Super-Module bound to a single harness `Store`.
pub struct SuperModuleRuntime {
    /// Maps member SHA-256 hex -> `(member_idx, entry_func f{j}, slot_witness_global g{j})`.
    pub entries: HashMap<String, (u32, Func, Global)>,
    /// Tracks which active JIT table slot currently holds a Super-Module member's witness global
    /// so `kw_host_jit_free(slot)` or slot overwrite resets `$g_tidx_j = 0` atomically.
    pub slot_to_global: HashMap<u32, Global>,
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
        for (j, hash) in manifest.hashes.iter().enumerate() {
            let f_name = format!("f{j}");
            let g_name = format!("g{j}");
            let func = instance
                .get_func(&mut *store, &f_name)
                .with_context(|| format!("super-module missing export '{f_name}'"))?;
            let global = instance
                .get_global(&mut *store, &g_name)
                .with_context(|| format!("super-module missing export '{g_name}'"))?;
            entries.insert(hash.clone(), (j as u32, func, global));
        }

        Ok(Self {
            entries,
            slot_to_global: HashMap::new(),
        })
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

struct ParsedFuncBody {
    locals: Vec<(u32, ValType)>,
    total_locals: u32,
    body_bytes_len: usize,
    /// Byte offset of body start in original module (for relative branch-hint offsets).
    body_start: u64,
    /// Raw slice range in `InputModule::wasm_bytes` for re-parsing operators during emit.
    body_range: std::ops::Range<usize>,
}

struct ParsedModule {
    sha256: String,
    compile_idx: usize,
    wasm_bytes: Vec<u8>,
    mem0_ty: MemoryType,
    guest_va_ty: Option<MemoryType>,
    table_ty: Option<TableType>,
    types: Vec<CanonFuncType>,
    func_type_indices: Vec<u32>,
    entry_func_idx: u32,
    globals: Vec<ParsedGlobal>,
    /// `local_func_idx -> (old_rel_offset -> taken)`
    branch_hints: HashMap<u32, HashMap<u32, bool>>,
    total_branch_hints: usize,
    code_bytes: usize,
    bodies: Vec<ParsedFuncBody>,
    kind: ModKind,
    has_loop: bool,
    /// True if this module carries the explicit `"kwemu.ro"` custom section.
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
        Ok(table)
    }
}

fn convert_val_type(vt: wasmparser::ValType) -> Result<ValType> {
    let mut id = IdentityReencode;
    reencode::utils::val_type(&mut id, vt)
        .map_err(|e| wasmtime::format_err!("unsupported val type: {e}"))
}

fn parse_single_module(input: &InputModule) -> Result<ParsedModule> {
    let bytes = &input.wasm_bytes;
    let mut id_re = IdentityReencode;

    let mut types: Vec<CanonFuncType> = Vec::new();
    let mut func_type_indices: Vec<u32> = Vec::new();
    let mut mem0_ty: Option<MemoryType> = None;
    let mut guest_va_ty: Option<MemoryType> = None;
    let mut table_ty: Option<TableType> = None;
    let mut globals: Vec<ParsedGlobal> = Vec::new();
    let mut entry_func_idx: Option<u32> = None;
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
                    if exp.name == "f" && exp.kind == ExternalKind::Func {
                        entry_func_idx = Some(exp.index);
                    }
                }
            }
            Payload::CustomSection(reader) => {
                if reader.name() == RO_SEALED_CUSTOM_SECTION {
                    if reader.data().first().copied().unwrap_or(0) != 0 {
                        has_ro_custom_section = true;
                    }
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
                });
            }
            _ => {}
        }
    }

    let Some(mem0_ty) = mem0_ty else {
        bail!("JIT module missing env.memory import");
    };
    let Some(entry_func_idx) = entry_func_idx else {
        bail!("JIT module missing exported function 'f'");
    };
    if func_type_indices.len() != bodies.len() || bodies.is_empty() {
        bail!("JIT module function/code section mismatch");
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
        let fn_ty_idx = func_type_indices[fi] as usize;
        let fn_results = types.get(fn_ty_idx).map_or(0, |t| t.results.len());
        let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(
            &bytes[fb.body_range.clone()],
            fb.body_start,
        ));
        let ops_vec: Vec<Operator<'_>> = body
            .get_operators_reader()?
            .into_iter()
            .collect::<std::result::Result<Vec<_>, _>>()?;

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
    // emitted by `jitcore.zig` under `CAP_RO_ZERO_SMC` (never inferred heuristically).
    let ro_sealed = has_ro_custom_section;

    let mut own_pcs: Vec<u64> = exact_own_pcs.iter().copied().collect();
    own_pcs.sort_unstable();

    let mut raw_edges = Vec::new();
    for (fn_idx, kind, targets) in raw_exit_sites {
        for target_pc in targets {
            if !exact_own_pcs.contains(&target_pc) {
                raw_edges.push(RawEdge {
                    fn_idx,
                    target_pc,
                    kind,
                });
            }
        }
    }

    Ok(ParsedModule {
        sha256: input.sha256.clone(),
        compile_idx: input.compile_idx,
        wasm_bytes: input.wasm_bytes.clone(),
        mem0_ty,
        guest_va_ty,
        table_ty,
        types,
        func_type_indices,
        entry_func_idx,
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
    /// Maps guest PC -> latest owning module index in `modules` (pre-reordering).
    latest_pc_owner: HashMap<u64, usize>,
    scc_count: usize,
    multi_node_sccs: usize,
    const_exit_sites: usize,
    resolved_edges: usize,
    naive_metrics: LayoutMetrics,
    pgo_metrics: LayoutMetrics,
}

fn compute_pgo_layout(modules: &[ParsedModule], enable_pgo: bool) -> PgoPlan {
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
        for edge in &m.raw_edges {
            const_exit_sites += 1;
            if let Some(&v) = latest_pc_owner.get(&edge.target_pc) {
                if v != u {
                    resolved_edges += 1;
                    let ent = adj_map[u].entry(v).or_insert((0, 0.0));
                    ent.0 += 1;
                    ent.1 += edge.kind.weight();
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

/// Link `N` relocatable kwemu JIT `.wasm` modules into 1 unified Super-Module `.wasm`.
pub fn link_super_module(
    inputs: &[InputModule],
    opts: &SuperLinkOptions,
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
                if let Some(ref base_m0) = canon_mem0 {
                    if pm.mem0_ty.memory64 != base_m0.memory64 || pm.mem0_ty.shared != base_m0.shared
                    {
                        skipped_incompatible += 1;
                        continue;
                    }
                } else {
                    canon_mem0 = Some(pm.mem0_ty);
                }
                if let Some(gva) = pm.guest_va_ty {
                    if let Some(ref existing) = guest_va_ty {
                        if gva.memory64 != existing.memory64 || gva.minimum != existing.minimum {
                            skipped_incompatible += 1;
                            continue;
                        }
                    } else {
                        guest_va_ty = Some(gva);
                    }
                }
                if let Some(tty) = pm.table_ty {
                    if let Some(ref existing) = table_ty {
                        if tty.table64 != existing.table64 {
                            skipped_incompatible += 1;
                            continue;
                        }
                    } else {
                        table_ty = Some(tty);
                    }
                }
                parsed_all.push(pm);
            }
            Err(_) => {
                skipped_incompatible += 1;
            }
        }
    }

    let Some(mem0_ty) = canon_mem0 else {
        bail!("no compatible relocatable JIT modules found to merge");
    };
    let n = parsed_all.len();
    let is_mem32 = !mem0_ty.memory64;
    let has_guest_va = guest_va_ty.is_some();
    let has_table = table_ty.is_some();
    let raw_wasm_bytes: usize = parsed_all.iter().map(|m| m.wasm_bytes.len()).sum();

    // Step 1: Compute Tarjan SCC + Pettis-Hansen PGO layout + PC owner multiplicity.
    let plan = compute_pgo_layout(&parsed_all, opts.pgo_layout);
    let mut orig_to_ordered = vec![0usize; n];
    for (ord_pos, &orig_idx) in plan.order.iter().enumerate() {
        orig_to_ordered[orig_idx] = ord_pos;
    }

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
        if opts.direct_calls && has_table && opts.max_direct_targets > 0 {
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
                    if !mod_has_ret[callee_ord] || mod_has_cross_bl[callee_ord] {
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

    // Step 3: Assign unified function bases, global bases, and entrypoints.
    let mut func_base: Vec<u32> = Vec::with_capacity(n);
    let mut entry_func_global: Vec<u32> = Vec::with_capacity(n);
    let mut global_base: Vec<u32> = Vec::with_capacity(n);
    let mut total_functions = 0u32;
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
    }

    // Step 4: Build Sections: Type, Import, Function, Global, Export.
    let mut type_sec = TypeSection::new();
    for t in &dedup_types {
        type_sec
            .ty()
            .function(t.params.iter().copied(), t.results.iter().copied());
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
    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let pm = &parsed_all[orig_idx];
        let tmap = &per_ord_type_map[ord_j];
        for &old_ti in &pm.func_type_indices {
            func_sec.function(tmap[old_ti as usize]);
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
    let mut ordered_hashes = Vec::with_capacity(n);
    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        export_sec.export(&format!("f{ord_j}"), ExportKind::Func, entry_func_global[ord_j]);
        export_sec.export(&format!("g{ord_j}"), ExportKind::Global, ord_j as u32);
        ordered_hashes.push(parsed_all[orig_idx].sha256.clone());
    }

    // Step 5: Emit CodeSection + remapped `metadata.code.branch_hint` section.
    let any_input_branch_hints = parsed_all.iter().any(|m| m.total_branch_hints > 0);
    let branch_hints_in: usize = parsed_all.iter().map(|m| m.total_branch_hints).sum();
    let mut branch_hints_out = 0usize;
    let mut rewritten_chain_sites = 0usize;
    let mut direct_call_guards = 0usize;
    let ro_uncond_return_calls = 0usize;
    let mut ro_pc_direct_calls = 0usize;
    let mut bl_native_call_sites = 0usize;
    let mut ret_fast_return_funcs = 0usize;

    let mut code_sec = CodeSection::new();
    let mut branch_hints_sec = BranchHints::new();

    for (ord_j, &orig_idx) in plan.order.iter().enumerate() {
        let pm = &parsed_all[orig_idx];
        let tmap = &per_ord_type_map[ord_j];
        let mut reencoder = SuperReencoder {
            func_base: func_base[ord_j],
            global_base: global_base[ord_j],
            type_map: tmap,
        };

        // Aggregate resolved target modules and distinct exit PCs per function in this module.
        let mut per_fn_targets: Vec<BTreeMap<usize, (usize, f64)>> =
            vec![BTreeMap::new(); pm.bodies.len()];
        let mut per_fn_target_pcs: Vec<HashMap<usize, HashSet<u64>>> =
            vec![HashMap::new(); pm.bodies.len()];
        if opts.direct_calls && has_table && opts.max_direct_targets > 0 {
            for edge in &pm.raw_edges {
                if let Some(&target_orig) = plan.latest_pc_owner.get(&edge.target_pc) {
                    if target_orig != orig_idx {
                        let target_ord = orig_to_ordered[target_orig];
                        let ent = per_fn_targets[edge.fn_idx]
                            .entry(target_ord)
                            .or_insert((0, 0.0));
                        ent.0 += 1;
                        ent.1 += edge.kind.weight();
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
            let target_mods: Vec<usize> = ranked_targets.into_iter().map(|(tm, _, _)| tm).collect();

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

            let mut idx = 0usize;
            while idx < ops.len() {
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
                            for &tm in &target_mods {
                                func.instruction(&Instruction::LocalGet(tidx_local));
                                func.instruction(&Instruction::GlobalGet(tm as u32));
                                func.instruction(&Instruction::I32Eq);
                                if target_ro_unique_pc.contains_key(&tm) {
                                    ro_pc_direct_calls += 1;
                                }
                                direct_call_guards += 1;
                                let if_off = func.byte_len() as u32;
                                // For single-target sites, hint LIKELY (1) — NEVER 0 so
                                // Cranelift `Inlining::Yes` remains eligible!
                                if target_mods.len() == 1 && any_input_branch_hints {
                                    new_hints.push(EncBranchHint {
                                        branch_func_offset: if_off,
                                        branch_hint_value: 1,
                                    });
                                }
                                func.instruction(&Instruction::If(BlockType::Empty));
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
                if let Some(map) = old_fn_hints {
                    if let Some(&taken) = map.get(&old_rel_off) {
                        new_hints.push(EncBranchHint {
                            branch_func_offset: new_rel_off,
                            branch_hint_value: if taken { 1 } else { 0 },
                        });
                    }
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

    let mut module = EncModule::new();
    module.section(&type_sec);
    module.section(&import_sec);
    module.section(&func_sec);
    module.section(&global_sec);
    module.section(&export_sec);
    if !branch_hints_sec.is_empty() {
        module.section(&branch_hints_sec);
    }
    module.section(&code_sec);

    let super_wasm = module.finish();
    let link_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let stats = SuperLinkStats {
        input_modules: inputs.len(),
        unique_modules: unique_inputs.len(),
        merged_modules: n,
        skipped_incompatible,
        total_functions: total_functions as usize,
        types_raw,
        types_dedup: dedup_types.len(),
        branch_hints_in,
        branch_hints_out,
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
        naive_mean_span_bytes: plan.naive_metrics.mean_span_bytes,
        pgo_mean_span_bytes: plan.pgo_metrics.mean_span_bytes,
        naive_within_64k_pct: plan.naive_metrics.within_64k_pct,
        pgo_within_64k_pct: plan.pgo_metrics.within_64k_pct,
        naive_adjacent_edges: plan.naive_metrics.adjacent_edges,
        pgo_adjacent_edges: plan.pgo_metrics.adjacent_edges,
        raw_wasm_bytes,
        super_wasm_bytes: super_wasm.len(),
        link_ms,
    };

    Ok(SuperLinkOutput {
        super_wasm,
        ordered_hashes,
        is_mem32,
        has_guest_va,
        has_table,
        stats,
    })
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
}
