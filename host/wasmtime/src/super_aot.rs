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
//!   from `return_call_indirect` into direct Wasm `return_call`, guarded by
//!   per-module SMC-safe mutable globals `$g_tidx_j` (initialized to `0`, set to
//!   `slot` on install, reset to `0` on `kw_host_jit_free` or slot overwrite).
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
    Instruction, MemoryType, Module as EncModule, TableType, TypeSection, ValType,
};
use wasmparser::{
    CompositeInnerType, ExternalKind, KnownCustom, Operator, Parser, Payload, TypeRef,
};
use wasmtime::error::Context;
use wasmtime::{Extern, Func, Global, Instance, Memory, Module, Result, Store, Table, bail};

// kwemu JIT core locals & exit result codes (`src/emu/jitcore.zig`).
const L_NPC: u32 = 4;
const L_CODE: u32 = 5;
const CODE_DONE: u64 = 64;
const CODE_DONE_SIDE: u64 = 65;
const CODE_DONE_STOP: u64 = 66;
const CODE_SYSCALL: u64 = 67;
const CODE_RETRY: u64 = 68;
const CODE_CHAIN: u64 = 69;
const CODE_V2_XFER: u64 = 70;
const CODE_SIDE: u64 = 128;

pub const SUPER_MANIFEST_VERSION: u32 = 1;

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
    own_pcs: Vec<u64>,
    raw_edges: Vec<RawEdge>,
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
                if let KnownCustom::BranchHints(hints_reader) = reader.as_known() {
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

    // Analyze PCs and constant-PC exits across all function bodies.
    let mut exact_own_pcs: HashSet<u64> = HashSet::new();
    let mut stop_pcs: HashSet<u64> = HashSet::new();
    let mut target_if_pcs: HashSet<u64> = HashSet::new();
    let mut handback_pcs: Vec<(u64, u64)> = Vec::new();
    let mut raw_exit_sites: Vec<(usize, ExitKind, Vec<u64>)> = Vec::new();
    let mut has_loop = false;
    let mut has_br_table = false;

    for (fi, fb) in bodies.iter().enumerate() {
        let fn_ty_idx = func_type_indices[fi] as usize;
        let fn_results = types.get(fn_ty_idx).map_or(0, |t| t.results.len());
        let body = wasmparser::FunctionBody::new(wasmparser::BinaryReader::new(
            &bytes[fb.body_range.clone()],
            fb.body_start,
        ));
        let ops = body.get_operators_reader()?;

        let mut stack: Vec<AbsVal> = Vec::with_capacity(32);
        let mut frames: Vec<ControlFrame> = vec![ControlFrame {
            base: 0,
            n_results: fn_results,
        }];
        let mut pending_npc: Option<AbsVal> = None;

        let pop1 = |stack: &mut Vec<AbsVal>, frames: &[ControlFrame]| -> AbsVal {
            let base = frames.last().map_or(0, |f| f.base);
            if stack.len() > base {
                stack.pop().unwrap_or(AbsVal::Dyn)
            } else {
                AbsVal::Dyn
            }
        };

        let mut commit_exit = |npc: &AbsVal, code_val: &AbsVal| {
            let Some(code_num) = code_val.as_const() else {
                return;
            };
            let mut targets = Vec::new();
            let mut is_select = false;
            match *npc {
                AbsVal::Const(pc) => targets.push(pc),
                AbsVal::Select(a, b) => {
                    is_select = true;
                    if let Some(pa) = a {
                        targets.push(pa);
                    }
                    if let Some(pb) = b {
                        targets.push(pb);
                    }
                }
                _ => {}
            }
            if targets.is_empty() {
                return;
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
            let kind = if code_num == CODE_DONE_SIDE || code_num >= CODE_SIDE {
                ExitKind::Side
            } else if code_num == CODE_SYSCALL {
                ExitKind::Syscall
            } else if is_select {
                ExitKind::Select
            } else {
                ExitKind::Done
            };
            raw_exit_sites.push((fi, kind, targets));
        };

        for op_res in ops {
            let op = op_res?;
            match op {
                Operator::Unreachable | Operator::Return => {
                    if let Some(top) = frames.last() {
                        stack.truncate(top.base);
                    }
                    pending_npc = None;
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
                }
                Operator::Else => {
                    if let Some(top) = frames.last() {
                        stack.truncate(top.base);
                    }
                    pending_npc = None;
                }
                Operator::End => {
                    if let Some(fin) = frames.pop() {
                        stack.truncate(fin.base);
                        for _ in 0..fin.n_results {
                            stack.push(AbsVal::Dyn);
                        }
                    }
                    pending_npc = None;
                }
                Operator::Br { .. } => {
                    if let Some(top) = frames.last() {
                        stack.truncate(top.base);
                    }
                    pending_npc = None;
                }
                Operator::BrIf { .. } => {
                    pop1(&mut stack, &frames);
                    pending_npc = None;
                }
                Operator::BrTable { .. } => {
                    has_br_table = true;
                    if let Some(top) = frames.last() {
                        stack.truncate(top.base);
                    }
                    pending_npc = None;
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
                    if local_index == L_NPC {
                        pending_npc = Some(val);
                    } else if local_index == L_CODE {
                        if let Some(ref npc) = pending_npc {
                            commit_exit(npc, &val);
                        }
                        pending_npc = None;
                    }
                }
                Operator::LocalTee { local_index } => {
                    let val = pop1(&mut stack, &frames);
                    if local_index == L_NPC {
                        pending_npc = Some(val.clone());
                    } else if local_index == L_CODE {
                        if let Some(ref npc) = pending_npc {
                            commit_exit(npc, &val);
                        }
                        pending_npc = None;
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
        own_pcs,
        raw_edges,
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

    // Step 1: Compute Tarjan SCC + Pettis-Hansen PGO layout.
    let plan = compute_pgo_layout(&parsed_all, opts.pgo_layout);
    let mut orig_to_ordered = vec![0usize; n];
    for (ord_pos, &orig_idx) in plan.order.iter().enumerate() {
        orig_to_ordered[orig_idx] = ord_pos;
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
    let mut next_global = n as u32; // Globals 0..N-1 are `$g_tidx_0..$g_tidx_{N-1}`.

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

        // Aggregate resolved target modules per function in this module.
        let mut per_fn_targets: Vec<BTreeMap<usize, (usize, f64)>> =
            vec![BTreeMap::new(); pm.bodies.len()];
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
                    }
                }
            }
        }

        for (fi, fb) in pm.bodies.iter().enumerate() {
            let global_func_idx = func_base[ord_j] + (fi as u32);
            let old_fn_hints = pm.branch_hints.get(&(fi as u32));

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
            ranked_targets.truncate(opts.max_direct_targets);
            let target_mods: Vec<usize> = ranked_targets.into_iter().map(|(tm, _, _)| tm).collect();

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

            // Detect whether any `tailCallSlot` matches will be rewritten in this function.
            let mut has_rewritable_chain = false;
            if !target_mods.is_empty() {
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
            let tidx_local = fn_param_count + fb.total_locals;
            if has_rewritable_chain {
                locals.push((1, ValType::I32));
            }

            let mut func = Function::new(locals);
            let mut new_hints: Vec<EncBranchHint> = Vec::new();

            let mut idx = 0usize;
            while idx < ops.len() {
                if has_rewritable_chain {
                    if let Some(m) = match_tail_call_slot(&ops, idx) {
                        let mapped_ti = tmap[m.type_index as usize];
                        if dedup_types
                            .get(mapped_ti as usize)
                            .is_some_and(is_kwemu_entry_type)
                        {
                            // Extract 16-bit table slot index into scratch `$tidx_local`.
                            func.instruction(&Instruction::LocalGet(m.lt_local));
                            func.instruction(&Instruction::I64Const(48));
                            func.instruction(&Instruction::I64ShrU);
                            func.instruction(&Instruction::I32WrapI64);
                            func.instruction(&Instruction::LocalSet(tidx_local));

                            // Guarded direct `return_call $f_{tm}` for each matched target module.
                            for &tm in &target_mods {
                                func.instruction(&Instruction::LocalGet(tidx_local));
                                func.instruction(&Instruction::GlobalGet(tm as u32));
                                func.instruction(&Instruction::I32Eq);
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
                                direct_call_guards += 1;
                            }

                            // Fallback: original `return_call_indirect` (handles unloaded,
                            // evicted, SMC-replaced, or dynamic indirect targets safely!).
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
                idx += 1;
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
    use wasm_encoder::{MemArg, MemArgTarget as EncMemArgTarget, RefType};
    use wasmparser::MemArgTarget as ParseMemArgTarget;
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
}
