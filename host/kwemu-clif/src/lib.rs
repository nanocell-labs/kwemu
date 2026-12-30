// SPDX-License-Identifier: MIT
// Copyright (C) 2026 nanocell-labs
//! Phase 2 direct `KWIR` v1 -> Cranelift CLIF -> native machine code JIT.
//!
//! Bypasses Wasm stackification (`lower.zig` / `emit.zig`), Wasm bytecode
//! rewriting (`optimizeFnBody` / `finalizeFnBody`), `wasmparser::Validator`,
//! `wasmtime_cranelift::FuncTranslator`, and ELF `.cwasm` packaging /
//! `Instance::new`.
//!
//! Security contract:
//! - Single-pass decode: reads each input byte at most once (TOCTOU-safe).
//! - Strict SSA topological order: every operand `Val` must satisfy `Val < idx`.
//! - Rejects `legacy_op`, unknown opcodes/types, OOB immediates, invalid register
//!   slots, and non-sandboxed raw host addresses.
//! - Non-trapping AArch64 `UDIV`/`SDIV` semantics (div-by-0 -> 0, `INT_MIN/-1` -> `INT_MIN`)
//!   so compiled native blocks never raise hardware traps.

#![allow(dead_code)]

mod abi;
mod arena;
mod builder;
mod compiler;
mod exit;
mod lower_fp;
mod lower_simd;
mod mmu;
mod plan;
mod wire;

#[cfg(test)]
mod tests;

pub use abi::{
    NATIVE_XFER_LEN, NATIVE_XFER_MASK, NativeBlockFn, NativeCtx, TailEntryTrampoline,
    native_block_signature, native_xfer_idx,
};
pub use arena::{
    NativeCodeArena, PcRelReloc, RelocLinkTarget, TailLink, TailLinkPool, TailLinkReloc,
    patch_pc_rel_relocations, patch_relocations,
};
pub use builder::{
    BuildOpts, build_clif_function, build_clif_function_with_opts, build_clif_region_v2,
    build_clif_region_v2_with_opts,
};
pub use compiler::{
    CompiledNativeBlock, KWRA_MAGIC, KWRA_VERSION, NativeJitCompiler, NativeJitTuning,
    RelocatableKwirArtifact, SpeedRecompiler, compile_kwir_to_bytes_with_existing_links,
};
pub use wire::{
    CanonicalKwirMeta, DecodedMemberV2, DecodedRegionV2, DecodedWire, FLAG_FP_EXACT, FLAG_HAS_MEM,
    FLAG_HW_MMU, FLAG_MEM32, FLAG_NO_BUDGET, FLAG_PARTIAL_HANDBACK, FLAG_PIC_PC, FLAG_RO_SEALED,
    FLAG_SELF_LOOP, FLAG_UP, IrCmp, IrOp, IrTy, KWIR_HEADER_SIZE, KWIR_INST_SIZE, KWIR_MAGIC,
    KWIR_MAX_IMM, KWIR_MAX_INST, KWIR_V2_HEADER_SIZE, KWIR_V2_MAX_MEMBERS, KWIR_V2_MAX_TOTAL_INST,
    KWIR_V2_MEMBER_SIZE, KWIR_VERSION, KWIR_VERSION_V2, NO_VAL, RegionHeaderV2, WireError,
    WireHeader, WireInst, decode_and_verify, decode_and_verify_v2, feed_canonical_kwir_bytes,
};
