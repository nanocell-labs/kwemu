// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Multi-precision 512-bit BigInt arithmetic (__uint128_t, UMULH, ADCS/SBCS) & RSA modexp. */
#include "corpus_common.h"
#include <string.h>

#define LIMBS 8 /* 512-bit numbers */

typedef struct {
    uint64_t w[LIMBS];
} Big512;

typedef struct {
    uint64_t w[LIMBS * 2];
} Big1024;

/* Hardware ADCS carry chain */
static uint64_t big_add(Big512 *dst, const Big512 *a, const Big512 *b) {
    uint64_t carry = 0;
    __asm__ volatile (
        "adds %x[d0], %x[a0], %x[b0]\n\t"
        "adcs %x[d1], %x[a1], %x[b1]\n\t"
        "adcs %x[d2], %x[a2], %x[b2]\n\t"
        "adcs %x[d3], %x[a3], %x[b3]\n\t"
        "adcs %x[d4], %x[a4], %x[b4]\n\t"
        "adcs %x[d5], %x[a5], %x[b5]\n\t"
        "adcs %x[d6], %x[a6], %x[b6]\n\t"
        "adcs %x[d7], %x[a7], %x[b7]\n\t"
        "adc  %x[c],  xzr,    xzr\n\t"
        : [d0]"=&r"(dst->w[0]), [d1]"=&r"(dst->w[1]), [d2]"=&r"(dst->w[2]), [d3]"=&r"(dst->w[3]),
          [d4]"=&r"(dst->w[4]), [d5]"=&r"(dst->w[5]), [d6]"=&r"(dst->w[6]), [d7]"=&r"(dst->w[7]),
          [c]"=&r"(carry)
        : [a0]"r"(a->w[0]), [a1]"r"(a->w[1]), [a2]"r"(a->w[2]), [a3]"r"(a->w[3]),
          [a4]"r"(a->w[4]), [a5]"r"(a->w[5]), [a6]"r"(a->w[6]), [a7]"r"(a->w[7]),
          [b0]"r"(b->w[0]), [b1]"r"(b->w[1]), [b2]"r"(b->w[2]), [b3]"r"(b->w[3]),
          [b4]"r"(b->w[4]), [b5]"r"(b->w[5]), [b6]"r"(b->w[6]), [b7]"r"(b->w[7])
        : "cc"
    );
    return carry;
}

/* Hardware SBCS borrow chain (returns 1 if borrow occurred) */
static uint64_t big_sub(Big512 *dst, const Big512 *a, const Big512 *b) {
    uint64_t not_borrow = 0;
    __asm__ volatile (
        "subs %x[d0], %x[a0], %x[b0]\n\t"
        "sbcs %x[d1], %x[a1], %x[b1]\n\t"
        "sbcs %x[d2], %x[a2], %x[b2]\n\t"
        "sbcs %x[d3], %x[a3], %x[b3]\n\t"
        "sbcs %x[d4], %x[a4], %x[b4]\n\t"
        "sbcs %x[d5], %x[a5], %x[b5]\n\t"
        "sbcs %x[d6], %x[a6], %x[b6]\n\t"
        "sbcs %x[d7], %x[a7], %x[b7]\n\t"
        "cset %x[nb], cc\n\t"
        : [d0]"=&r"(dst->w[0]), [d1]"=&r"(dst->w[1]), [d2]"=&r"(dst->w[2]), [d3]"=&r"(dst->w[3]),
          [d4]"=&r"(dst->w[4]), [d5]"=&r"(dst->w[5]), [d6]"=&r"(dst->w[6]), [d7]"=&r"(dst->w[7]),
          [nb]"=&r"(not_borrow)
        : [a0]"r"(a->w[0]), [a1]"r"(a->w[1]), [a2]"r"(a->w[2]), [a3]"r"(a->w[3]),
          [a4]"r"(a->w[4]), [a5]"r"(a->w[5]), [a6]"r"(a->w[6]), [a7]"r"(a->w[7]),
          [b0]"r"(b->w[0]), [b1]"r"(b->w[1]), [b2]"r"(b->w[2]), [b3]"r"(b->w[3]),
          [b4]"r"(b->w[4]), [b5]"r"(b->w[5]), [b6]"r"(b->w[6]), [b7]"r"(b->w[7])
        : "cc"
    );
    return not_borrow; /* 1 if a < b (borrow) */
}

static int big_cmp(const Big512 *a, const Big512 *b) {
    for (int i = LIMBS - 1; i >= 0; i--) {
        if (a->w[i] < b->w[i]) return -1;
        if (a->w[i] > b->w[i]) return 1;
    }
    return 0;
}

/* Compute -n^{-1} mod 2^64 via Newton-Raphson */
static uint64_t mont_n0inv(uint64_t n0) {
    uint64_t x = n0;
    for (int i = 0; i < 6; i++) x *= 2 - n0 * x;
    return 0ULL - x;
}

/* CIOS Montgomery multiplication: res = a * b * R^{-1} mod n (uses __uint128_t -> UMULH/MUL) */
static void mont_mul(Big512 *res, const Big512 *a, const Big512 *b, const Big512 *n, uint64_t n0inv) {
    uint64_t t[LIMBS + 2] = {0};
    for (int i = 0; i < LIMBS; i++) {
        __uint128_t carry = 0;
        for (int j = 0; j < LIMBS; j++) {
            __uint128_t prod = (__uint128_t)a->w[j] * b->w[i] + t[j] + carry;
            t[j] = (uint64_t)prod;
            carry = prod >> 64;
        }
        __uint128_t s = (__uint128_t)t[LIMBS] + carry;
        t[LIMBS] = (uint64_t)s;
        t[LIMBS + 1] = (uint64_t)(s >> 64);

        uint64_t m = t[0] * n0inv;
        carry = ((__uint128_t)t[0] + (__uint128_t)m * n->w[0]) >> 64;
        for (int j = 1; j < LIMBS; j++) {
            __uint128_t prod = (__uint128_t)m * n->w[j] + t[j] + carry;
            t[j - 1] = (uint64_t)prod;
            carry = prod >> 64;
        }
        __uint128_t s2 = (__uint128_t)t[LIMBS] + carry;
        t[LIMBS - 1] = (uint64_t)s2;
        t[LIMBS] = t[LIMBS + 1] + (uint64_t)(s2 >> 64);
    }
    for (int i = 0; i < LIMBS; i++) res->w[i] = t[i];
    if (t[LIMBS] || big_cmp(res, n) >= 0) {
        Big512 tmp;
        big_sub(&tmp, res, n);
        *res = tmp;
    }
}

/* Compute R^2 mod n via repeated doubling */
static void mont_r2(Big512 *r2, const Big512 *n) {
    memset(r2, 0, sizeof(*r2));
    r2->w[0] = 1;
    for (int bit = 0; bit < 2 * 64 * LIMBS; bit++) {
        uint64_t c = big_add(r2, r2, r2);
        if (c || big_cmp(r2, n) >= 0) {
            Big512 tmp;
            big_sub(&tmp, r2, n);
            *r2 = tmp;
        }
    }
}

/* Modular exponentiation: out = base^exp mod n */
static void big_modexp(Big512 *out, const Big512 *base, const Big512 *exp, const Big512 *n) {
    uint64_t n0inv = mont_n0inv(n->w[0]);
    Big512 r2, a_m, acc, one;
    mont_r2(&r2, n);
    memset(&one, 0, sizeof(one));
    one.w[0] = 1;

    mont_mul(&a_m, base, &r2, n, n0inv);
    mont_mul(&acc, &one, &r2, n, n0inv);

    for (int limb = LIMBS - 1; limb >= 0; limb--) {
        uint64_t w = exp->w[limb];
        for (int b = 63; b >= 0; b--) {
            Big512 sq;
            mont_mul(&sq, &acc, &acc, n, n0inv);
            acc = sq;
            if ((w >> b) & 1ULL) {
                Big512 prod;
                mont_mul(&prod, &acc, &a_m, n, n0inv);
                acc = prod;
            }
        }
    }
    mont_mul(out, &acc, &one, n, n0inv);
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    uint64_t rng = 0x0123456789abcdefULL;
    uint64_t h = fnv_init();

    /* Fixed 512-bit safe-style odd modulus (prime p = 2^512 - 569, verified prime) */
    Big512 mod_p;
    for (int i = 0; i < LIMBS; i++) mod_p.w[i] = ~0ULL;
    mod_p.w[0] -= 568ULL; /* 2^512 - 569 */

    /* p - 1 for Fermat's Little Theorem: a^(p-1) mod p == 1 */
    Big512 pm1 = mod_p;
    pm1.w[0] -= 1ULL;

    /* Test ADCS/SBCS inverse identity */
    for (int i = 0; i < 64 * scale; i++) {
        Big512 a, b, s, d;
        for (int k = 0; k < LIMBS; k++) {
            a.w[k] = splitmix64(&rng);
            b.w[k] = splitmix64(&rng);
        }
        a.w[LIMBS - 1] &= (1ULL << 62) - 1;
        b.w[LIMBS - 1] &= (1ULL << 62) - 1;
        uint64_t c = big_add(&s, &a, &b);
        uint64_t br = big_sub(&d, &s, &b);
        if (c != 0 || br != 0 || memcmp(&d, &a, sizeof(a)) != 0) {
            fprintf(stderr, "FAIL add/sub identity\n");
            return 1;
        }
        h = fnv_bytes(h, s.w, sizeof(s.w));
    }

    /* Modular exponentiation: verify (a^e1)^e2 == a^(e1*e2) and Fermat a^(p-1) == 1 */
    int rounds = 3 * scale;
    for (int r = 0; r < rounds; r++) {
        Big512 base, e1, e2, e12, r1, r2, r3, ferm;
        memset(&e1, 0, sizeof(e1));
        memset(&e2, 0, sizeof(e2));
        memset(&e12, 0, sizeof(e12));
        for (int k = 0; k < LIMBS; k++) base.w[k] = splitmix64(&rng);
        base.w[LIMBS - 1] &= (1ULL << 60) - 1;
        if (base.w[0] == 0) base.w[0] = 3;

        /* Verify Fermat's Little Theorem on prime 2^512 - 569 */
        if (r == 0) {
            big_modexp(&ferm, &base, &pm1, &mod_p);
            if (ferm.w[0] != 1) { fprintf(stderr, "FAIL Fermat\n"); return 1; }
            for (int k = 1; k < LIMBS; k++) if (ferm.w[k] != 0) { fprintf(stderr, "FAIL Fermat hi\n"); return 1; }
        }

        uint64_t k1 = (splitmix64(&rng) | 1ULL) & 0xFFFFFFFFULL;
        uint64_t k2 = (splitmix64(&rng) | 1ULL) & 0xFFFFFFFFULL;
        e1.w[0] = k1;
        e2.w[0] = k2;
        e12.w[0] = k1 * k2;
        /* Full 512-bit exponent for heavy work */
        Big512 full_e;
        for (int k = 0; k < LIMBS; k++) full_e.w[k] = splitmix64(&rng);

        big_modexp(&r1, &base, &e1, &mod_p);
        big_modexp(&r2, &r1, &e2, &mod_p);
        big_modexp(&r3, &base, &e12, &mod_p);
        if (memcmp(&r2, &r3, sizeof(r2)) != 0) {
            fprintf(stderr, "FAIL modexp law r=%d\n", r);
            return 1;
        }
        big_modexp(&r1, &base, &full_e, &mod_p);
        h = fnv_bytes(h, r1.w, sizeof(r1.w));
        h = fnv_bytes(h, r2.w, sizeof(r2.w));
    }

    print_ok("bignum_rsa", h);
    return 0;
}
