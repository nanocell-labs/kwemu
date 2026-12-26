// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 nanocell-labs
//
// Wave 17 Correctness Guest 2: Stack-Slot SROA / Escape / Aliasing +
// Branching Tail-Calls, 500k Mutual Tail Recursion, Dynamic BLR PIC Switching
// & Cold Outlining Callee-Saved Register Preservation.

#include <alloca.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t fnv64(uint64_t h, uint64_t v) {
    h ^= v;
    return h * 0x100000001b3ULL;
}

// ---- Part 1: Stack-Slot SROA, Escape & Aliasing Edge Cases ----

__attribute__((noinline))
static void mutate_buf(uint8_t *buf, uint64_t iter) {
    for (int i = 0; i < 32; i++) {
        buf[i] = (uint8_t)((buf[i] ^ (uint8_t)(iter + (uint64_t)i * 13)) + 7);
    }
}

__attribute__((noinline))
static uint64_t test_mixed_escape(int iters) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < iters; i++) {
        // Non-escaped locals flanking an escaped stack buffer
        uint64_t a = 0x1122334455667788ULL ^ (uint64_t)i;
        uint64_t b = 0xdeadbeefcafebabeULL + (uint64_t)i * 3;
        uint8_t buf[32];
        for (int j = 0; j < 32; j++) buf[j] = (uint8_t)(i + j);
        mutate_buf(&buf[0], (uint64_t)i);
        // Verify non-escaped a, b are intact AND buf reflects callee mutation
        h = fnv64(h, a);
        h = fnv64(h, b);
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, &buf[0], 8);
        memcpy(&w1, &buf[8], 8);
        memcpy(&w2, &buf[16], 8);
        memcpy(&w3, &buf[24], 8);
        h = fnv64(h, w0 ^ w1 ^ w2 ^ w3);
    }
    return h;
}

struct Quad {
    uint64_t f0;
    uint64_t f1;
    uint64_t f2;
    uint64_t f3;
};

__attribute__((noinline))
static void mutate_cross_field(uint64_t *p0, uint64_t k) {
    // Pointer arithmetic crossing struct fields on caller stack
    p0[0] ^= k;
    p0[1] += k * 3;
    p0[2] ^= (k << 7) | (k >> 57);
    p0[3] -= k * 5;
}

__attribute__((noinline))
static void mutate_neg_index(uint64_t *mid, uint64_t k) {
    // Negative indexing off &arr[4] reaching arr[0..3] AND positive arr[4..7]!
    mid[-4] ^= k + 1;
    mid[-3] += k + 2;
    mid[-2] ^= k + 3;
    mid[-1] -= k + 4;
    mid[0] ^= k + 5;
    mid[1] += k + 6;
    mid[2] ^= k + 7;
    mid[3] -= k + 8;
}

__attribute__((noinline))
static void mutate_via_pp(uint64_t **pp, uint64_t k) {
    **pp = (**pp * 33ULL) ^ k;
}

__attribute__((noinline))
static uint64_t test_struct_and_neg_alias(int iters) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < iters; i++) {
        uint64_t guard = 0x55aa55aa00000000ULL | (uint64_t)i;
        struct Quad q = {10ULL + (uint64_t)i, 20ULL + (uint64_t)i, 30ULL + (uint64_t)i, 40ULL + (uint64_t)i};
        mutate_cross_field(&q.f0, (uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL);
        h = fnv64(h, q.f0);
        h = fnv64(h, q.f1);
        h = fnv64(h, q.f2);
        h = fnv64(h, q.f3);

        uint64_t arr[8];
        for (int j = 0; j < 8; j++) arr[j] = (uint64_t)(i * 8 + j) * 0x10001ULL;
        mutate_neg_index(&arr[4], (uint64_t)i * 17ULL + 9ULL);
        for (int j = 0; j < 8; j++) h = fnv64(h, arr[j]);

        uint64_t indirect = 0x12345678ULL + (uint64_t)i;
        uint64_t *ptr = &indirect;
        mutate_via_pp(&ptr, (uint64_t)i ^ 0xabcdefULL);
        h = fnv64(h, indirect);
        h = fnv64(h, guard);
    }
    return h;
}

__attribute__((noinline))
static uint64_t vla_helper(size_t n, uint64_t seed) {
    uint64_t fixed_pre = seed ^ 0x13579bdf2468ace0ULL;
    uint64_t *dyn = (uint64_t *)alloca(n * sizeof(uint64_t));
    volatile uint64_t vla[n];
    for (size_t i = 0; i < n; i++) {
        dyn[i] = seed + (uint64_t)i * 7ULL;
        vla[i] = (seed ^ 0x5a5a5a5aULL) + (uint64_t)i * 11ULL;
    }
    uint64_t acc = fixed_pre;
    for (size_t i = 0; i < n; i++) {
        acc = fnv64(acc, dyn[i] ^ vla[n - 1 - i]);
    }
    return acc ^ fixed_pre;
}

__attribute__((noinline))
static uint64_t test_alloca_vla(int iters) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < iters; i++) {
        size_t n = (size_t)((i % 19) + 3);
        h = fnv64(h, vla_helper(n, h ^ (uint64_t)i));
    }
    return h;
}

__attribute__((noinline))
static void do_longjmp_deep(jmp_buf *env, int depth, int val) {
    volatile uint64_t pad[4] = {(uint64_t)depth, (uint64_t)val, 0xaaaaULL, 0xbbbbULL};
    if (depth > 0) {
        do_longjmp_deep(env, depth - 1, val + (int)(pad[0] & 1));
    }
    longjmp(*env, val);
}

__attribute__((noinline))
static uint64_t test_setjmp_longjmp(int iters) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < iters; i++) {
        jmp_buf env;
        volatile uint64_t v_mut = 0x1000ULL + (uint64_t)i;
        uint64_t nv_const = 0x9988776655443322ULL ^ (uint64_t)i; // never modified after setjmp
        int rc = setjmp(env);
        if (rc == 0) {
            v_mut = v_mut * 3ULL + 7ULL;
            do_longjmp_deep(&env, (i & 3) + 1, (i & 15) + 1);
        } else {
            h = fnv64(h, v_mut);
            h = fnv64(h, nv_const);
            h = fnv64(h, (uint64_t)rc);
        }
    }
    return h;
}

__attribute__((noinline))
static uint64_t sum_varargs(int count, ...) {
    va_list ap;
    va_start(ap, count);
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < count; i++) {
        if ((i & 1) == 0) {
            uint64_t u = va_arg(ap, uint64_t);
            h = fnv64(h, u);
        } else {
            double d = va_arg(ap, double);
            uint64_t bits = 0;
            memcpy(&bits, &d, 8);
            h = fnv64(h, bits);
        }
    }
    va_end(ap);
    return h;
}

__attribute__((noinline))
static uint64_t test_varargs(int iters) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < iters; i++) {
        double d = (double)i * 0.25 + 1.5;
        // 20 varargs: overflows both x0..x7 GP register save area and d0..d7 FP save area onto stack!
        h = fnv64(h, sum_varargs(
            20,
            (uint64_t)(i + 1), d,
            (uint64_t)(i + 2), d * 2.0,
            (uint64_t)(i + 3), d * 3.0,
            (uint64_t)(i + 4), d * 4.0,
            (uint64_t)(i + 5), d * 5.0,
            (uint64_t)(i + 6), d * 6.0,
            (uint64_t)(i + 7), d * 7.0,
            (uint64_t)(i + 8), d * 8.0,
            (uint64_t)(i + 9), d * 9.0,
            (uint64_t)(i + 10), d * 10.0));
    }
    return h;
}

// ---- Part 2: Branching Tail-Calls, 500k Mutual Tail Recursion, Dynamic BLR PIC & Cold Outlining ----

// Explicit AArch64 asm:
//   - Direct sibling tail-call (`b tail_leaf_a`)
//   - Conditional tail-calls (`b.eq`, `b.lt`, `b.gt`)
//   - 500,000-step mutual tail recursion (`mutual_even` <-> `mutual_odd`) with ZERO stack growth!
extern uint64_t tail_dispatch_asm(uint64_t sel, uint64_t x);
extern uint64_t mutual_even_asm(uint64_t n, uint64_t acc);

__asm__(
    ".text\n"
    ".align 4\n"
    ".global tail_leaf_a\n"
    "tail_leaf_a:\n"
    "  add x0, x1, #0x111\n"
    "  eor x0, x0, x1, lsl #3\n"
    "  ret\n"
    ".align 4\n"
    ".global tail_leaf_b\n"
    "tail_leaf_b:\n"
    "  sub x0, x1, #0x222\n"
    "  ror x0, x0, #7\n"
    "  ret\n"
    ".align 4\n"
    ".global tail_leaf_c\n"
    "tail_leaf_c:\n"
    "  mul x0, x1, x1\n"
    "  add x0, x0, #0x333\n"
    "  ret\n"
    ".align 4\n"
    ".global tail_dispatch_asm\n"
    "tail_dispatch_asm:\n"
    "  cmp x0, #0\n"
    "  b.eq tail_leaf_a\n"     // conditional tail-call (B.eq)
    "  cmp x0, #1\n"
    "  b.eq tail_leaf_b\n"     // conditional tail-call (B.eq)
    "  b tail_leaf_c\n"        // unconditional sibling tail-call (B)
    ".align 4\n"
    ".global mutual_even_asm\n"
    "mutual_even_asm:\n"
    "  cbz x0, 1f\n"
    "  sub x0, x0, #1\n"
    "  add x1, x1, x0\n"
    "  eor x1, x1, x1, lsr #7\n"
    "  b mutual_odd_asm\n"     // sibling tail-call -> mutual_odd
    "1:\n"
    "  mov x0, x1\n"
    "  ret\n"
    ".align 4\n"
    ".global mutual_odd_asm\n"
    "mutual_odd_asm:\n"
    "  cbz x0, 2f\n"
    "  sub x0, x0, #1\n"
    "  eor x1, x1, x0\n"
    "  add x1, x1, #0x9e3\n"     // 12-bit imm
    "  b mutual_even_asm\n"    // sibling tail-call -> mutual_even
    "2:\n"
    "  mov x0, x1\n"
    "  ret\n"
);

typedef uint64_t (*pic_fn_t)(uint64_t x, uint64_t y);

__attribute__((noinline)) static uint64_t fn_a(uint64_t x, uint64_t y) { return (x + y) ^ 0x11111111ULL; }
__attribute__((noinline)) static uint64_t fn_b(uint64_t x, uint64_t y) { return (x * 3ULL - y) ^ 0x22222222ULL; }
__attribute__((noinline)) static uint64_t fn_c(uint64_t x, uint64_t y) { return ((x << 5) | (x >> 59)) + y + 0x33333333ULL; }
__attribute__((noinline)) static uint64_t fn_d(uint64_t x, uint64_t y) { return (x ^ (y * 7ULL)) + 0x44444444ULL; }
__attribute__((noinline)) static uint64_t fn_e(uint64_t x, uint64_t y) { return (x + (y >> 3)) * 13ULL ^ 0x55555555ULL; }

// Single hot BLR call site whose target switches after 5,000 calls per phase,
// then alternates rapidly every iteration to defeat monomorphic PIC caching!
__attribute__((noinline))
static uint64_t run_blr_pic_site(pic_fn_t volatile *slot, int iters, uint64_t seed) {
    uint64_t acc = seed;
    for (int i = 0; i < iters; i++) {
        pic_fn_t f = *slot;
        acc = f(acc, (uint64_t)i);
    }
    return acc;
}

__attribute__((noinline))
static uint64_t test_blr_pic_switching(void) {
    pic_fn_t fns[5] = {fn_a, fn_b, fn_c, fn_d, fn_e};
    volatile pic_fn_t slot = fn_a;
    uint64_t acc = 0xcbf29ce484222325ULL;
    // Phase 1..4: 5,000 calls each to fn_a, fn_b, fn_c, fn_d on the exact same BLR site
    for (int p = 0; p < 4; p++) {
        slot = fns[p];
        acc = run_blr_pic_site(&slot, 5000, acc);
    }
    // Phase 5: 10,000 megamorphic alternating calls across all 5 targets
    for (int i = 0; i < 10000; i++) {
        slot = fns[i % 5];
        pic_fn_t f = slot;
        acc = f(acc, (uint64_t)i ^ 0x7777ULL);
    }
    return acc;
}

// Cold error-return arm exercising callee-saved x19..x28 and d8..d15!
__attribute__((cold, noinline))
static uint64_t cold_error_path(uint64_t x, double d) {
    // Force pressure on callee-saved registers in the cold arm
    uint64_t r = x ^ 0xbadc0ffee0ddf00dULL;
    double fd = d * 1.125 + 3.5;
    uint64_t fb = 0;
    memcpy(&fb, &fd, 8);
    __asm__ volatile("" : "+r"(r), "+w"(fd) : : "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28",
                     "d8", "d9", "d10", "d11", "d12", "d13", "d14", "d15");
    return r ^ fb;
}

__attribute__((noinline, used))
static uint64_t hot_with_cold_arm(uint64_t x, int trigger_cold) {
    if (__builtin_expect(trigger_cold != 0, 0)) {
        return cold_error_path(x, (double)(x & 0xff) + 0.5);
    }
    return (x * 0x9e3779b97f4a7c15ULL) ^ (x >> 17);
}

extern uint64_t call_check_callee_saved(uint64_t arg0, int cold, uint64_t *out_res);

__asm__(
    ".text\n"
    ".align 4\n"
    ".global call_check_callee_saved\n"
    "call_check_callee_saved:\n"
    "  stp x29, x30, [sp, #-176]!\n"
    "  mov x29, sp\n"
    "  stp x19, x20, [sp, #16]\n"
    "  stp x21, x22, [sp, #32]\n"
    "  stp x23, x24, [sp, #48]\n"
    "  stp x25, x26, [sp, #64]\n"
    "  stp x27, x28, [sp, #80]\n"
    "  stp d8, d9, [sp, #96]\n"
    "  stp d10, d11, [sp, #112]\n"
    "  stp d12, d13, [sp, #128]\n"
    "  stp d14, d15, [sp, #144]\n"
    "  str x2, [sp, #160]\n"
    "  mov x19, #0x191\n"
    "  mov x20, #0x202\n"
    "  mov x21, #0x213\n"
    "  mov x22, #0x224\n"
    "  mov x23, #0x235\n"
    "  mov x24, #0x246\n"
    "  mov x25, #0x257\n"
    "  mov x26, #0x268\n"
    "  mov x27, #0x279\n"
    "  mov x28, #0x28a\n"
    "  fmov d8, x19\n"
    "  fmov d9, x20\n"
    "  fmov d10, x21\n"
    "  fmov d11, x22\n"
    "  fmov d12, x23\n"
    "  fmov d13, x24\n"
    "  fmov d14, x25\n"
    "  fmov d15, x26\n"
    "  bl hot_with_cold_arm\n"
    "  ldr x2, [sp, #160]\n"
    "  str x0, [x2]\n"
    "  mov x0, #0\n"
    "  cmp x19, #0x191\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x20, #0x202\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x21, #0x213\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x22, #0x224\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x23, #0x235\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x24, #0x246\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x25, #0x257\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x26, #0x268\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x27, #0x279\n" "  csinc x0, x0, x0, eq\n"
    "  cmp x28, #0x28a\n" "  csinc x0, x0, x0, eq\n"
    "  fmov x9, d8\n"  "  cmp x9, #0x191\n" "  csinc x0, x0, x0, eq\n"
    "  fmov x9, d9\n"  "  cmp x9, #0x202\n" "  csinc x0, x0, x0, eq\n"
    "  fmov x9, d10\n" "  cmp x9, #0x213\n" "  csinc x0, x0, x0, eq\n"
    "  fmov x9, d11\n" "  cmp x9, #0x224\n" "  csinc x0, x0, x0, eq\n"
    "  fmov x9, d12\n" "  cmp x9, #0x235\n" "  csinc x0, x0, x0, eq\n"
    "  fmov x9, d13\n" "  cmp x9, #0x246\n" "  csinc x0, x0, x0, eq\n"
    "  fmov x9, d14\n" "  cmp x9, #0x257\n" "  csinc x0, x0, x0, eq\n"
    "  fmov x9, d15\n" "  cmp x9, #0x268\n" "  csinc x0, x0, x0, eq\n"
    "  ldp d14, d15, [sp, #144]\n"
    "  ldp d12, d13, [sp, #128]\n"
    "  ldp d10, d11, [sp, #112]\n"
    "  ldp d8, d9, [sp, #96]\n"
    "  ldp x27, x28, [sp, #80]\n"
    "  ldp x25, x26, [sp, #64]\n"
    "  ldp x23, x24, [sp, #48]\n"
    "  ldp x21, x22, [sp, #32]\n"
    "  ldp x19, x20, [sp, #16]\n"
    "  ldp x29, x30, [sp], #176\n"
    "  ret\n"
);

// Verify ALL callee-saved x19..x28 and d8..d15 survive BOTH hot and cold exits!
__attribute__((noinline))
static uint64_t verify_callee_saved_across_cold(int iters) {
    uint64_t h = 0xcbf29ce484222325ULL;
    uint64_t ok = 1;
    for (int i = 0; i < iters; i++) {
        int cold = ((i % 1000) == 999);
        uint64_t res = 0;
        uint64_t bad = call_check_callee_saved(h ^ (uint64_t)i, cold, &res);
        if (bad != 0) ok = 0;
        h = fnv64(h, res);
    }
    return ok ? h : 0;
}

int main(void) {
    uint64_t h_sroa = test_mixed_escape(4000);
    uint64_t h_alias = test_struct_and_neg_alias(4000);
    uint64_t h_vla = test_alloca_vla(2000);
    uint64_t h_jmp = test_setjmp_longjmp(500);
    uint64_t h_va = test_varargs(2000);

    uint64_t h_tail = 0xcbf29ce484222325ULL;
    for (uint64_t i = 0; i < 6000; i++) {
        h_tail = fnv64(h_tail, tail_dispatch_asm(i % 3, i * 17ULL + 5ULL));
    }

    // 500,000-step mutual tail recursion (MUST NOT stack-overflow!)
    uint64_t sp0 = 0, sp1 = 0;
    __asm__ volatile("mov %0, sp" : "=r"(sp0));
    uint64_t h_mut = mutual_even_asm(500000ULL, 0x123456789abcdef0ULL);
    __asm__ volatile("mov %0, sp" : "=r"(sp1));
    if (sp0 != sp1) {
        printf("FAIL mutual_tail_sp_drift sp0=%llx sp1=%llx\n",
               (unsigned long long)sp0, (unsigned long long)sp1);
        return 2;
    }

    uint64_t h_pic = test_blr_pic_switching();
    uint64_t h_cold = verify_callee_saved_across_cold(6000);
    if (h_cold == 0) {
        printf("FAIL callee_saved_corrupted_across_cold\n");
        return 3;
    }

    printf("PASS sroa=%016llx alias=%016llx vla=%016llx jmp=%016llx va=%016llx tail=%016llx mut500k=%016llx pic=%016llx cold=%016llx\n",
           (unsigned long long)h_sroa, (unsigned long long)h_alias, (unsigned long long)h_vla,
           (unsigned long long)h_jmp, (unsigned long long)h_va, (unsigned long long)h_tail,
           (unsigned long long)h_mut, (unsigned long long)h_pic, (unsigned long long)h_cold);
    return 0;
}
