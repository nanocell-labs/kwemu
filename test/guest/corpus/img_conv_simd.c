// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* NEON SIMD 2D image processing: 5x5 Gaussian blur, 3x3 Sobel edge, 3x3 box filter & 8x8 transpose. */
#include "corpus_common.h"
#include <arm_neon.h>
#include <string.h>

/* 5x5 Gaussian kernel [1 4 6 4 1] separable (div 256) */
static void gaussian_5x5_scalar(const uint8_t *src, uint8_t *dst, int w, int h) {
    uint16_t *tmp = (uint16_t *)malloc((size_t)w * (size_t)h * sizeof(uint16_t));
    for (int y = 0; y < h; y++) {
        const uint8_t *row = src + y * w;
        uint16_t *trow = tmp + y * w;
        for (int x = 0; x < w; x++) {
            int xm2 = x < 2 ? 0 : x - 2;
            int xm1 = x < 1 ? 0 : x - 1;
            int xp1 = x + 1 >= w ? w - 1 : x + 1;
            int xp2 = x + 2 >= w ? w - 1 : x + 2;
            trow[x] = (uint16_t)(row[xm2] + 4 * row[xm1] + 6 * row[x] + 4 * row[xp1] + row[xp2]);
        }
    }
    for (int y = 0; y < h; y++) {
        int ym2 = y < 2 ? 0 : y - 2;
        int ym1 = y < 1 ? 0 : y - 1;
        int yp1 = y + 1 >= h ? h - 1 : y + 1;
        int yp2 = y + 2 >= h ? h - 1 : y + 2;
        const uint16_t *r0 = tmp + ym2 * w, *r1 = tmp + ym1 * w, *r2 = tmp + y * w;
        const uint16_t *r3 = tmp + yp1 * w, *r4 = tmp + yp2 * w;
        uint8_t *drow = dst + y * w;
        for (int x = 0; x < w; x++) {
            uint32_t s = (uint32_t)r0[x] + 4u * r1[x] + 6u * r2[x] + 4u * r3[x] + r4[x] + 128u;
            drow[x] = (uint8_t)(s >> 8);
        }
    }
    free(tmp);
}

static void gaussian_5x5_neon(const uint8_t *src, uint8_t *dst, int w, int h) {
    uint16_t *tmp = (uint16_t *)malloc((size_t)w * (size_t)h * sizeof(uint16_t));
    for (int y = 0; y < h; y++) {
        const uint8_t *row = src + y * w;
        uint16_t *trow = tmp + y * w;
        for (int x = 0; x < 2; x++) {
            int xm2 = x < 2 ? 0 : x - 2, xm1 = x < 1 ? 0 : x - 1;
            trow[x] = (uint16_t)(row[xm2] + 4 * row[xm1] + 6 * row[x] + 4 * row[x + 1] + row[x + 2]);
        }
        int x = 2;
        for (; x + 8 <= w - 2; x += 8) {
            uint16x8_t v0 = vmovl_u8(vld1_u8(row + x - 2));
            uint16x8_t v1 = vmovl_u8(vld1_u8(row + x - 1));
            uint16x8_t v2 = vmovl_u8(vld1_u8(row + x));
            uint16x8_t v3 = vmovl_u8(vld1_u8(row + x + 1));
            uint16x8_t v4 = vmovl_u8(vld1_u8(row + x + 2));
            uint16x8_t s = vaddq_u16(v0, v4);
            s = vaddq_u16(s, vshlq_n_u16(vaddq_u16(v1, v3), 2));
            s = vmlaq_n_u16(s, v2, 6);
            vst1q_u16(trow + x, s);
        }
        for (; x < w; x++) {
            int xp1 = x + 1 >= w ? w - 1 : x + 1, xp2 = x + 2 >= w ? w - 1 : x + 2;
            trow[x] = (uint16_t)(row[x - 2] + 4 * row[x - 1] + 6 * row[x] + 4 * row[xp1] + row[xp2]);
        }
    }
    uint16x8_t c6 = vdupq_n_u16(6);
    uint16x8_t c128 = vdupq_n_u16(128);
    for (int y = 0; y < h; y++) {
        int ym2 = y < 2 ? 0 : y - 2, ym1 = y < 1 ? 0 : y - 1;
        int yp1 = y + 1 >= h ? h - 1 : y + 1, yp2 = y + 2 >= h ? h - 1 : y + 2;
        const uint16_t *r0 = tmp + ym2 * w, *r1 = tmp + ym1 * w, *r2 = tmp + y * w;
        const uint16_t *r3 = tmp + yp1 * w, *r4 = tmp + yp2 * w;
        uint8_t *drow = dst + y * w;
        int x = 0;
        for (; x + 8 <= w; x += 8) {
            uint16x8_t a = vaddq_u16(vld1q_u16(r0 + x), vld1q_u16(r4 + x));
            uint16x8_t b = vaddq_u16(vld1q_u16(r1 + x), vld1q_u16(r3 + x));
            uint16x8_t c = vld1q_u16(r2 + x);
            uint16x8_t sum = vaddq_u16(vaddq_u16(a, vshlq_n_u16(b, 2)), vaddq_u16(vmulq_u16(c, c6), c128));
            vst1_u8(drow + x, vshrn_n_u16(sum, 8));
        }
        for (; x < w; x++) {
            uint32_t s = (uint32_t)r0[x] + 4u * r1[x] + 6u * r2[x] + 4u * r3[x] + r4[x] + 128u;
            drow[x] = (uint8_t)(s >> 8);
        }
    }
    free(tmp);
}

/* 3x3 Sobel edge detector (L1 magnitude clamped to 255) */
static void sobel_3x3_neon(const uint8_t *src, uint8_t *dst, int w, int h) {
    memset(dst, 0, (size_t)w * (size_t)h);
    for (int y = 1; y < h - 1; y++) {
        const uint8_t *r0 = src + (y - 1) * w;
        const uint8_t *r1 = src + y * w;
        const uint8_t *r2 = src + (y + 1) * w;
        uint8_t *out = dst + y * w;
        int x = 1;
        for (; x + 8 <= w - 1; x += 8) {
            int16x8_t tl = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x - 1)));
            int16x8_t tc = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x)));
            int16x8_t tr = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r0 + x + 1)));
            int16x8_t ml = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + x - 1)));
            int16x8_t mr = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r1 + x + 1)));
            int16x8_t bl = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + x - 1)));
            int16x8_t bc = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + x)));
            int16x8_t br = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(r2 + x + 1)));

            int16x8_t gx = vsubq_s16(vaddq_s16(vaddq_s16(tr, br), vshlq_n_s16(mr, 1)),
                                     vaddq_s16(vaddq_s16(tl, bl), vshlq_n_s16(ml, 1)));
            int16x8_t gy = vsubq_s16(vaddq_s16(vaddq_s16(bl, br), vshlq_n_s16(bc, 1)),
                                     vaddq_s16(vaddq_s16(tl, tr), vshlq_n_s16(tc, 1)));
            uint16x8_t mag = vreinterpretq_u16_s16(vaddq_s16(vabsq_s16(gx), vabsq_s16(gy)));
            vst1_u8(out + x, vqmovn_u16(mag));
        }
        for (; x < w - 1; x++) {
            int gx = (r0[x+1] + 2*r1[x+1] + r2[x+1]) - (r0[x-1] + 2*r1[x-1] + r2[x-1]);
            int gy = (r2[x-1] + 2*r2[x] + r2[x+1]) - (r0[x-1] + 2*r0[x] + r0[x+1]);
            int m = (gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy);
            out[x] = (uint8_t)(m > 255 ? 255 : m);
        }
    }
}

/* 3x3 box filter (auto-vectorized by -O3) */
static void box_3x3(const uint8_t *src, uint8_t *dst, int w, int h) {
    for (int y = 1; y < h - 1; y++) {
        for (int x = 1; x < w - 1; x++) {
            unsigned s = src[(y-1)*w+x-1] + src[(y-1)*w+x] + src[(y-1)*w+x+1]
                       + src[y*w+x-1]     + src[y*w+x]     + src[y*w+x+1]
                       + src[(y+1)*w+x-1] + src[(y+1)*w+x] + src[(y+1)*w+x+1];
            dst[y * w + x] = (uint8_t)((s * 7282u) >> 16); /* ~s/9 */
        }
    }
}

/* NEON 8x8 byte matrix transpose */
static void transpose_8x8_neon(const uint8_t *src, uint8_t *dst, int stride_s, int stride_d) {
    uint8x8_t r0 = vld1_u8(src + 0 * stride_s);
    uint8x8_t r1 = vld1_u8(src + 1 * stride_s);
    uint8x8_t r2 = vld1_u8(src + 2 * stride_s);
    uint8x8_t r3 = vld1_u8(src + 3 * stride_s);
    uint8x8_t r4 = vld1_u8(src + 4 * stride_s);
    uint8x8_t r5 = vld1_u8(src + 5 * stride_s);
    uint8x8_t r6 = vld1_u8(src + 6 * stride_s);
    uint8x8_t r7 = vld1_u8(src + 7 * stride_s);

    uint8x8x2_t a0 = vtrn_u8(r0, r1), a1 = vtrn_u8(r2, r3);
    uint8x8x2_t a2 = vtrn_u8(r4, r5), a3 = vtrn_u8(r6, r7);

    uint16x4x2_t b0 = vtrn_u16(vreinterpret_u16_u8(a0.val[0]), vreinterpret_u16_u8(a1.val[0]));
    uint16x4x2_t b1 = vtrn_u16(vreinterpret_u16_u8(a0.val[1]), vreinterpret_u16_u8(a1.val[1]));
    uint16x4x2_t b2 = vtrn_u16(vreinterpret_u16_u8(a2.val[0]), vreinterpret_u16_u8(a3.val[0]));
    uint16x4x2_t b3 = vtrn_u16(vreinterpret_u16_u8(a2.val[1]), vreinterpret_u16_u8(a3.val[1]));

    uint32x2x2_t c0 = vtrn_u32(vreinterpret_u32_u16(b0.val[0]), vreinterpret_u32_u16(b2.val[0]));
    uint32x2x2_t c1 = vtrn_u32(vreinterpret_u32_u16(b1.val[0]), vreinterpret_u32_u16(b3.val[0]));
    uint32x2x2_t c2 = vtrn_u32(vreinterpret_u32_u16(b0.val[1]), vreinterpret_u32_u16(b2.val[1]));
    uint32x2x2_t c3 = vtrn_u32(vreinterpret_u32_u16(b1.val[1]), vreinterpret_u32_u16(b3.val[1]));

    vst1_u8(dst + 0 * stride_d, vreinterpret_u8_u32(c0.val[0]));
    vst1_u8(dst + 1 * stride_d, vreinterpret_u8_u32(c1.val[0]));
    vst1_u8(dst + 2 * stride_d, vreinterpret_u8_u32(c2.val[0]));
    vst1_u8(dst + 3 * stride_d, vreinterpret_u8_u32(c3.val[0]));
    vst1_u8(dst + 4 * stride_d, vreinterpret_u8_u32(c0.val[1]));
    vst1_u8(dst + 5 * stride_d, vreinterpret_u8_u32(c1.val[1]));
    vst1_u8(dst + 6 * stride_d, vreinterpret_u8_u32(c2.val[1]));
    vst1_u8(dst + 7 * stride_d, vreinterpret_u8_u32(c3.val[1]));
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const int W = 128, H = 128;
    const size_t SZ = (size_t)W * H;
    uint8_t *img = (uint8_t *)malloc(SZ);
    uint8_t *g_neon = (uint8_t *)malloc(SZ);
    uint8_t *g_ref = (uint8_t *)malloc(SZ);
    uint8_t *edge = (uint8_t *)malloc(SZ);
    uint8_t *box = (uint8_t *)malloc(SZ);
    uint8_t *tr1 = (uint8_t *)malloc(SZ);
    uint8_t *tr2 = (uint8_t *)malloc(SZ);

    uint64_t rng = 0x8877665544332211ULL;
    uint64_t h = fnv_init();

    for (int r = 0; r < 6 * scale; r++) {
        for (size_t i = 0; i < SZ; i += 8) {
            uint64_t v = splitmix64(&rng);
            memcpy(img + i, &v, 8);
        }
        gaussian_5x5_neon(img, g_neon, W, H);
        if (r == 0) {
            gaussian_5x5_scalar(img, g_ref, W, H);
            if (memcmp(g_neon, g_ref, SZ) != 0) {
                fprintf(stderr, "FAIL gaussian neon vs scalar mismatch\n");
                return 1;
            }
        }
        sobel_3x3_neon(g_neon, edge, W, H);
        memset(box, 0, SZ);
        box_3x3(edge, box, W, H);

        /* Tiled 8x8 transpose twice must recover original exactly */
        for (int ty = 0; ty < H; ty += 8)
            for (int tx = 0; tx < W; tx += 8)
                transpose_8x8_neon(box + ty * W + tx, tr1 + tx * H + ty, W, H);
        for (int ty = 0; ty < W; ty += 8)
            for (int tx = 0; tx < H; tx += 8)
                transpose_8x8_neon(tr1 + ty * H + tx, tr2 + tx * W + ty, H, W);
        if (memcmp(box, tr2, SZ) != 0) {
            fprintf(stderr, "FAIL transpose roundtrip\n");
            return 1;
        }
        h = fnv_bytes(h, g_neon, SZ);
        h = fnv_bytes(h, edge, SZ);
        h = fnv_bytes(h, tr1, SZ);
    }

    free(img); free(g_neon); free(g_ref); free(edge); free(box); free(tr1); free(tr2);
    print_ok("img_conv_simd", h);
    return 0;
}
