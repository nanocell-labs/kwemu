#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 kwemu contributors
# Build all static AArch64 corpus ELFs into zig-out/guest/corpus/<name>.elf in parallel.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
ZIG="${ZIG:-/Users/bigorangeqwq/projects/nanocell-labs/unkernel/vendor/toolchain/zig/zig}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/zig-out/guest/corpus}"
FORCE="${FORCE:-0}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)}"

mkdir -p "$OUT_DIR"

COMMON_H="$SCRIPT_DIR/corpus_common.h"

need_build() {
    local out="$1"
    shift
    if [ "$FORCE" = "1" ] || [ ! -f "$out" ]; then
        return 0
    fi
    for dep in "$@"; do
        if [ "$dep" -nt "$out" ]; then
            return 0
        fi
    done
    return 1
}

build_c() {
    local name="$1"
    local src="$SCRIPT_DIR/$2"
    local opt="$3"
    shift 3
    local out="$OUT_DIR/${name}.elf"
    if ! need_build "$out" "$src" "$COMMON_H" "$0"; then
        return 0
    fi
    echo "[cc $opt] $name"
    "$ZIG" cc --target=aarch64-linux-musl -static -std=gnu11 -Wall -Wextra -Wno-unused-parameter \
        "$opt" "$@" "$src" -lm -o "$out"
}

build_cpp() {
    local name="$1"
    local src="$SCRIPT_DIR/$2"
    local opt="$3"
    shift 3
    local out="$OUT_DIR/${name}.elf"
    if ! need_build "$out" "$src" "$0"; then
        return 0
    fi
    echo "[c++ $opt] $name"
    "$ZIG" c++ --target=aarch64-linux-musl -static -std=c++17 -Wall -Wextra -Wno-unused-parameter \
        "$opt" "$@" "$src" -lm -o "$out"
}

build_zig() {
    local name="$1"
    local src="$SCRIPT_DIR/$2"
    local opt="$3"
    local out="$OUT_DIR/${name}.elf"
    if ! need_build "$out" "$src" "$0"; then
        return 0
    fi
    echo "[zig $opt] $name"
    "$ZIG" build-exe -target aarch64-linux-musl -mcpu=generic "-O${opt}" -static \
        "$src" -femit-bin="$out"
}

# Warm zig's musl/libc++ cache once sequentially if any target is missing,
# avoiding concurrent cache-build contention across parallel jobs.
pids=()
run_job() {
    "$@" &
    pids+=($!)
    if [ "${#pids[@]}" -ge "$JOBS" ]; then
        wait "${pids[0]}"
        pids=("${pids[@]:1}")
    fi
}

# 1. Parsers & Text
run_job build_c json_parse      json_parse.c      -O2 -mcpu=generic
run_job build_c regex_nfa       regex_nfa.c       -O2 -mcpu=generic
run_job build_c utf8_base64     utf8_base64.c     -O3 -mcpu=generic

# 2. Compression & Encoding
run_job build_c lz77_codec      lz77_codec.c      -O2 -mcpu=generic
run_job build_c huffman         huffman.c         -O2 -mcpu=generic
run_job build_c bwt_rle         bwt_rle.c         -O2 -mcpu=generic

# 3. Crypto & Hashing
run_job build_c chacha_poly     chacha_poly.c     -O3 -mcpu=generic
run_job build_c blake2_sip      blake2_sip.c      -O2 -mcpu=generic+crc
run_job build_c bignum_rsa      bignum_rsa.c      -O2 -mcpu=generic

# 4. Algorithms & Data Structures
run_job build_c sort_suite      sort_suite.c      -O2 -mcpu=generic
run_job build_c graph_dijkstra  graph_dijkstra.c  -O2 -mcpu=generic
run_job build_c rbtree_hash     rbtree_hash.c     -O2 -mcpu=generic

# 5. Interpreters & Indirect-Branch Heavy
run_job build_c bytecode_vm     bytecode_vm.c     -O2 -mcpu=generic
run_job build_c bf_interp       bf_interp.c       -O2 -mcpu=generic
run_job build_c lisp_eval       lisp_eval.c       -O2 -mcpu=generic

# 6. Floating-Point, Scientific & Graphics
run_job build_c fft_radix2      fft_radix2.c      -O2 -mcpu=generic
run_job build_c gemm_lu         gemm_lu.c         -O3 -mcpu=generic
run_job build_c raytrace        raytrace.c        -O2 -mcpu=generic
run_job build_c nbody_mandel    nbody_mandel.c    -O2 -mcpu=generic

# 7. SIMD / NEON & Quantized ML
run_job build_c img_conv_simd   img_conv_simd.c   -O3 -mcpu=generic -fvectorize -fslp-vectorize
run_job build_c q8_matmul       q8_matmul.c       -O3 -mcpu=generic+dotprod -fvectorize -fslp-vectorize
run_job build_c mem_scan_simd   mem_scan_simd.c   -O3 -mcpu=generic -fvectorize -fslp-vectorize

# 8. Adversarial JIT / MMU / ABI / Multi-Language Stress
run_job build_c code_footprint  code_footprint.c  -O2 -mcpu=generic
run_job build_c page_straddle   page_straddle.c   -O2 -mcpu=generic
run_job build_c smc_icache      smc_icache.c      -O2 -mcpu=generic
run_job build_c bitfield_w32_o0 bitfield_w32.c    -O0 -mcpu=generic '-DTEST_NAME="bitfield_w32_o0"'
run_job build_c bitfield_w32_o2 bitfield_w32.c    -O2 -mcpu=generic '-DTEST_NAME="bitfield_w32_o2"'
run_job build_c protocol_fsm    protocol_fsm.c    -Os -mcpu=generic
run_job build_cpp cpp_stl_eh    cpp_stl_eh.cpp    -O2 -mcpu=generic
run_job build_zig zig_std_vec   zig_std_vec.zig   ReleaseFast

failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        failed=1
    fi
done
if [ "$failed" -ne 0 ]; then
    echo "corpus build FAILED" >&2
    exit 1
fi

echo "Built $(ls -1 "$OUT_DIR"/*.elf | wc -l | tr -d ' ') corpus ELFs in $OUT_DIR"
