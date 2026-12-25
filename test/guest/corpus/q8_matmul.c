// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Quantized Q8_0 GEMV/GEMM using AArch64 FEAT_DotProd (vdotq_s32 / vdotq_u32) + scalar verification. */
#include "corpus_common.h"
#include <arm_neon.h>
#include <math.h>
#include <string.h>

#define QK8 32

typedef struct {
    float d;           /* block scale */
    int8_t qs[QK8];    /* 32 int8 quantized weights */
} BlockQ8;

static void quantize_row_q8(const float *x, BlockQ8 *y, int k) {
    int nb = k / QK8;
    for (int b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (int i = 0; i < QK8; i++) {
            float a = fabsf(x[b * QK8 + i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = d ? (1.0f / d) : 0.0f;
        y[b].d = d;
        for (int i = 0; i < QK8; i++) {
            int v = (int)lroundf(x[b * QK8 + i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            y[b].qs[i] = (int8_t)v;
        }
    }
}

static float vec_dot_q8_scalar(int nb, const BlockQ8 *a, const BlockQ8 *b) {
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        int32_t s = 0;
        for (int j = 0; j < QK8; j++) s += (int32_t)a[i].qs[j] * (int32_t)b[i].qs[j];
        sum += (float)s * (a[i].d * b[i].d);
    }
    return sum;
}

static float vec_dot_q8_sdot(int nb, const BlockQ8 *a, const BlockQ8 *b) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= nb; i += 4) {
        int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a[i+0].qs), vld1q_s8(b[i+0].qs)),
                                 vld1q_s8(a[i+0].qs + 16), vld1q_s8(b[i+0].qs + 16));
        int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a[i+1].qs), vld1q_s8(b[i+1].qs)),
                                 vld1q_s8(a[i+1].qs + 16), vld1q_s8(b[i+1].qs + 16));
        int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a[i+2].qs), vld1q_s8(b[i+2].qs)),
                                 vld1q_s8(a[i+2].qs + 16), vld1q_s8(b[i+2].qs + 16));
        int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a[i+3].qs), vld1q_s8(b[i+3].qs)),
                                 vld1q_s8(a[i+3].qs + 16), vld1q_s8(b[i+3].qs + 16));
        int32x4_t sums = { vaddvq_s32(p0), vaddvq_s32(p1), vaddvq_s32(p2), vaddvq_s32(p3) };
        float32x4_t scales = { a[i+0].d * b[i+0].d, a[i+1].d * b[i+1].d,
                               a[i+2].d * b[i+2].d, a[i+3].d * b[i+3].d };
        acc = vmlaq_f32(acc, vcvtq_f32_s32(sums), scales);
    }
    float total = vaddvq_f32(acc);
    for (; i < nb; i++) {
        int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(a[i].qs), vld1q_s8(b[i].qs)),
                                vld1q_s8(a[i].qs + 16), vld1q_s8(b[i].qs + 16));
        total += (float)vaddvq_s32(p) * (a[i].d * b[i].d);
    }
    return total;
}

/* Also exercise UDOT (unsigned int8 dot product) */
static uint32_t udot_kernel(const uint8_t *a, const uint8_t *b, size_t n) {
    uint32x4_t acc = vdupq_n_u32(0);
    for (size_t i = 0; i + 16 <= n; i += 16) {
        acc = vdotq_u32(acc, vld1q_u8(a + i), vld1q_u8(b + i));
    }
    return vaddvq_u32(acc);
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const int M = 64, N = 32, K = 256;
    const int NB = K / QK8;

    float *fA = (float *)malloc((size_t)M * K * sizeof(float));
    float *fB = (float *)malloc((size_t)N * K * sizeof(float));
    BlockQ8 *qA = (BlockQ8 *)malloc((size_t)M * NB * sizeof(BlockQ8));
    BlockQ8 *qB = (BlockQ8 *)malloc((size_t)N * NB * sizeof(BlockQ8));
    float *out_sdot = (float *)malloc((size_t)M * N * sizeof(float));
    uint8_t *uA = (uint8_t *)malloc(4096);
    uint8_t *uB = (uint8_t *)malloc(4096);

    uint64_t rng = 0x76543210fedcba98ULL;
    uint64_t h = fnv_init();

    for (int i = 0; i < M * K; i++) fA[i] = ((float)(splitmix64(&rng) & 0xFFFF) / 32768.0f) - 1.0f;
    for (int i = 0; i < N * K; i++) fB[i] = ((float)(splitmix64(&rng) & 0xFFFF) / 32768.0f) - 1.0f;
    for (int i = 0; i < M; i++) quantize_row_q8(fA + i * K, qA + i * NB, K);
    for (int j = 0; j < N; j++) quantize_row_q8(fB + j * K, qB + j * NB, K);
    for (int i = 0; i < 4096; i++) {
        uA[i] = (uint8_t)splitmix64(&rng);
        uB[i] = (uint8_t)splitmix64(&rng);
    }

    /* Verify exact match between SDOT and scalar on first matrix */
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float v_sd = vec_dot_q8_sdot(NB, qA + i * NB, qB + j * NB);
            float v_sc = vec_dot_q8_scalar(NB, qA + i * NB, qB + j * NB);
            if (fabsf(v_sd - v_sc) > 1e-3f) {
                fprintf(stderr, "FAIL q8 sdot=%g scalar=%g\n", v_sd, v_sc);
                return 1;
            }
            out_sdot[i * N + j] = v_sd;
        }
    }

    /* Verify UDOT vs scalar */
    uint32_t u_hw = udot_kernel(uA, uB, 4096);
    uint32_t u_sw = 0;
    for (int i = 0; i < 4096; i++) u_sw += (uint32_t)uA[i] * (uint32_t)uB[i];
    if (u_hw != u_sw) {
        fprintf(stderr, "FAIL udot hw=%u sw=%u\n", u_hw, u_sw);
        return 1;
    }
    h = fnv_u64(h, u_hw);

    /* Scaled hot loop */
    int rounds = 12 * scale;
    for (int r = 0; r < rounds; r++) {
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < N; j++) {
                float v = vec_dot_q8_sdot(NB, qA + i * NB, qB + j * NB);
                out_sdot[i * N + j] = v;
            }
        }
        uint32_t ud = udot_kernel(uA, uB, 4096);
        h = fnv_u64(h, ud);
        /* Slightly perturb one block scale deterministically */
        qB[(r % N) * NB].qs[r & 31] ^= 3;
        for (int k = 0; k < M * N; k += 19) {
            h = fnv_u64(h, (uint64_t)llround((double)out_sdot[k] * 1000.0));
        }
    }

    free(fA); free(fB); free(qA); free(qB); free(out_sdot); free(uA); free(uB);
    print_ok("q8_matmul", h);
    return 0;
}
