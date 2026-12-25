#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 kwemu contributors
# Build real-world end-to-end AArch64 static musl ELF workloads into zig-out/guest/e2e/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/zig-out/guest/e2e}"
ZIG="${ZIG:-/Users/bigorangeqwq/projects/nanocell-labs/unkernel/vendor/toolchain/zig/zig}"

SQLITE3_SRC_DIR="${SQLITE3_SRC_DIR:-/Users/bigorangeqwq/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/libsqlite3-sys-0.35.0/sqlite3}"
QUICKJS_SRC_DIR="${QUICKJS_SRC_DIR:-/Users/bigorangeqwq/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/rquickjs-sys-0.15.0/quickjs}"
ZSTD_SRC_DIR="${ZSTD_SRC_DIR:-/Users/bigorangeqwq/.cargo/registry/src/index.crates.io-1949cf8c6b5b557f/zstd-sys-2.2.0+zstd.1.6.0/zstd/lib}"

FORCE=0
for arg in "$@"; do
  case "$arg" in
    --force|-f) FORCE=1 ;;
    *) echo "usage: $0 [--force]" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"

COMMON_FLAGS=(
  -target aarch64-linux-musl
  -static
  -s
  -I"$SCRIPT_DIR"
)

needs_build() {
  local out="$1"
  shift
  if [[ "$FORCE" -eq 1 || ! -f "$out" ]]; then
    return 0
  fi
  if [[ "$SCRIPT_DIR/e2e_common.h" -nt "$out" || "$SCRIPT_DIR/build.sh" -nt "$out" ]]; then
    return 0
  fi
  for src in "$@"; do
    if [[ "$src" -nt "$out" ]]; then
      return 0
    fi
  done
  return 1
}

build_self_contained() {
  local name="$1"
  local opt="$2"
  shift 2
  local src="$SCRIPT_DIR/$name.c"
  local out="$OUT_DIR/$name.elf"
  if ! needs_build "$out" "$src"; then
    echo "[skip] $name (up-to-date)"
    return 0
  fi
  echo "[build] $name ($opt)"
  "$ZIG" cc "${COMMON_FLAGS[@]}" "$opt" -Wall -Wextra -Wno-unused-function \
    "$src" "$@" -o "$out"
}

build_sqlite() {
  local out="$OUT_DIR/e2e_sqlite.elf"
  local src="$SCRIPT_DIR/e2e_sqlite.c"
  if [[ ! -f "$SQLITE3_SRC_DIR/sqlite3.c" || ! -f "$SQLITE3_SRC_DIR/sqlite3.h" ]]; then
    echo "[warn] skipping e2e_sqlite: sqlite3.c not found in $SQLITE3_SRC_DIR (set SQLITE3_SRC_DIR)" >&2
    return 0
  fi
  if ! needs_build "$out" "$src" "$SQLITE3_SRC_DIR/sqlite3.c"; then
    echo "[skip] e2e_sqlite (up-to-date)"
    return 0
  fi
  echo "[build] e2e_sqlite (SQLite3 -O2)"
  "$ZIG" cc "${COMMON_FLAGS[@]}" -O2 \
    -DSQLITE_OS_UNIX=1 \
    -DSQLITE_OS_OTHER=0 \
    -DSQLITE_THREADSAFE=0 \
    -DSQLITE_OMIT_LOAD_EXTENSION \
    -DSQLITE_OMIT_WAL \
    -DSQLITE_DQS=0 \
    -DSQLITE_DEFAULT_MEMSTATUS=0 \
    -Wno-unused-parameter -Wno-sign-compare \
    -I"$SQLITE3_SRC_DIR" \
    "$src" "$SQLITE3_SRC_DIR/sqlite3.c" -lm -o "$out"
}

build_quickjs() {
  local out="$OUT_DIR/e2e_quickjs.elf"
  local src="$SCRIPT_DIR/e2e_quickjs.c"
  if [[ ! -f "$QUICKJS_SRC_DIR/quickjs.c" || ! -f "$QUICKJS_SRC_DIR/quickjs.h" ]]; then
    echo "[warn] skipping e2e_quickjs: quickjs.c not found in $QUICKJS_SRC_DIR (set QUICKJS_SRC_DIR)" >&2
    return 0
  fi
  local qjs_srcs=(
    "$QUICKJS_SRC_DIR/quickjs.c"
    "$QUICKJS_SRC_DIR/libregexp.c"
    "$QUICKJS_SRC_DIR/libunicode.c"
    "$QUICKJS_SRC_DIR/dtoa.c"
  )
  if [[ -f "$QUICKJS_SRC_DIR/cutils.c" ]]; then
    qjs_srcs+=("$QUICKJS_SRC_DIR/cutils.c")
  fi
  if ! needs_build "$out" "$src" "${qjs_srcs[@]}"; then
    echo "[skip] e2e_quickjs (up-to-date)"
    return 0
  fi
  echo "[build] e2e_quickjs (QuickJS -O2)"
  "$ZIG" cc "${COMMON_FLAGS[@]}" -O2 \
    -D_GNU_SOURCE -DNDEBUG \
    -Wno-implicit-const-int-float-conversion \
    -Wno-unused-parameter -Wno-sign-compare -Wno-array-bounds \
    -I"$QUICKJS_SRC_DIR" \
    "$src" "${qjs_srcs[@]}" -lm -o "$out"
}

build_zstd() {
  local out="$OUT_DIR/e2e_zstd.elf"
  local src="$SCRIPT_DIR/e2e_zstd.c"
  if [[ ! -f "$ZSTD_SRC_DIR/zstd.h" || ! -d "$ZSTD_SRC_DIR/compress" ]]; then
    echo "[warn] skipping e2e_zstd: zstd lib not found in $ZSTD_SRC_DIR (set ZSTD_SRC_DIR)" >&2
    return 0
  fi
  local zstd_srcs=(
    "$ZSTD_SRC_DIR"/common/*.c
    "$ZSTD_SRC_DIR"/compress/*.c
    "$ZSTD_SRC_DIR"/decompress/*.c
  )
  if ! needs_build "$out" "$src" "${zstd_srcs[@]}"; then
    echo "[skip] e2e_zstd (up-to-date)"
    return 0
  fi
  echo "[build] e2e_zstd (Zstd 1.6.0 -O2)"
  "$ZIG" cc "${COMMON_FLAGS[@]}" -O2 \
    -DZSTD_DISABLE_ASM \
    -DZSTD_LEGACY_SUPPORT=0 \
    -Wno-unused-parameter -Wno-sign-compare \
    -I"$ZSTD_SRC_DIR" -I"$ZSTD_SRC_DIR/common" \
    "$src" "${zstd_srcs[@]}" -o "$out"
}

pids=()
build_sqlite & pids+=($!)
build_quickjs & pids+=($!)
build_zstd & pids+=($!)
build_self_contained e2e_compiler_vm -O2 & pids+=($!)
build_self_contained e2e_http_crypto_pipeline -O2 & pids+=($!)
build_self_contained e2e_graphics_png -O3 -lm & pids+=($!)
build_self_contained e2e_kv_engine -O2 & pids+=($!)
build_self_contained e2e_transformer -O3 -lm & pids+=($!)
build_self_contained e2e_chess -O2 & pids+=($!)

fail=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    fail=1
  fi
done
if [[ "$fail" -ne 0 ]]; then
  echo "[error] one or more E2E builds failed" >&2
  exit 1
fi

echo "[done] Built E2E ELFs in $OUT_DIR:"
ls -lh "$OUT_DIR"/*.elf
