// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: Procedural 3D raytracer + 2D triangle rasterizer ->
 * Gaussian blur + Sobel edge filter -> PNG-like scanline predictor + Huffman/LZ
 * deflate-style encoder + CRC32 framing -> full decoder -> pixel-exact verification.
 */
#include "e2e_common.h"
#include <math.h>

typedef struct { float x, y, z; } Vec3;
static inline Vec3 v3(float x, float y, float z) { return (Vec3){x, y, z}; }
static inline Vec3 vadd(Vec3 a, Vec3 b) { return v3(a.x+b.x, a.y+b.y, a.z+b.z); }
static inline Vec3 vsub(Vec3 a, Vec3 b) { return v3(a.x-b.x, a.y-b.y, a.z-b.z); }
static inline Vec3 vmul(Vec3 a, float s) { return v3(a.x*s, a.y*s, a.z*s); }
static inline float vdot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline Vec3 vnorm(Vec3 a) { float inv = 1.0f / sqrtf(vdot(a, a) + 1e-12f); return vmul(a, inv); }

typedef struct { Vec3 c; float r; Vec3 col; float refl; } Sphere;

static const Sphere kSpheres[5] = {
    { { 0.0f, -100.5f, -3.0f }, 100.0f, { 0.45f, 0.50f, 0.42f }, 0.12f },
    { { -0.9f,  0.1f,  -2.6f },   0.6f, { 0.85f, 0.25f, 0.20f }, 0.35f },
    { {  0.8f,  0.2f,  -2.9f },   0.7f, { 0.20f, 0.55f, 0.90f }, 0.45f },
    { {  0.0f,  0.0f,  -1.9f },   0.38f,{ 0.92f, 0.82f, 0.25f }, 0.50f },
    { { -0.2f,  1.1f,  -3.6f },   0.55f,{ 0.70f, 0.30f, 0.85f }, 0.25f }
};

static Vec3 trace_ray(Vec3 ro, Vec3 rd, int depth) {
    float best_t = 1e9f;
    int hit = -1;
    for (int i = 0; i < 5; i++) {
        Vec3 oc = vsub(ro, kSpheres[i].c);
        float b = vdot(oc, rd);
        float c = vdot(oc, oc) - kSpheres[i].r * kSpheres[i].r;
        float disc = b * b - c;
        if (disc > 0.0f) {
            float t = -b - sqrtf(disc);
            if (t > 0.001f && t < best_t) { best_t = t; hit = i; }
        }
    }
    if (hit < 0) {
        float t = 0.5f * (rd.y + 1.0f);
        return vadd(vmul(v3(0.9f, 0.94f, 1.0f), 1.0f - t), vmul(v3(0.35f, 0.55f, 0.88f), t));
    }
    Vec3 p = vadd(ro, vmul(rd, best_t));
    Vec3 n = vnorm(vsub(p, kSpheres[hit].c));
    Vec3 ldir = vnorm(v3(0.6f, 0.85f, 0.55f));
    float diff = vdot(n, ldir);
    if (diff < 0.0f) diff = 0.0f;

    /* Shadow ray */
    int shadow = 0;
    Vec3 so = vadd(p, vmul(n, 0.002f));
    for (int i = 0; i < 5; i++) {
        Vec3 oc = vsub(so, kSpheres[i].c);
        float b = vdot(oc, ldir);
        float c = vdot(oc, oc) - kSpheres[i].r * kSpheres[i].r;
        float disc = b * b - c;
        if (disc > 0.0f && (-b - sqrtf(disc)) > 0.001f) { shadow = 1; break; }
    }
    Vec3 base = kSpheres[hit].col;
    if (hit == 0) {
        int chk = (((int)floorf(p.x * 2.0f) + (int)floorf(p.z * 2.0f)) & 1);
        if (chk) base = vmul(base, 0.6f);
    }
    float lit = 0.18f + (shadow ? 0.0f : 0.82f * diff);
    Vec3 col = vmul(base, lit);
    if (depth > 0 && kSpheres[hit].refl > 0.05f) {
        Vec3 rdir = vsub(rd, vmul(n, 2.0f * vdot(rd, n)));
        Vec3 rcol = trace_ray(so, vnorm(rdir), depth - 1);
        float rf = kSpheres[hit].refl;
        col = vadd(vmul(col, 1.0f - rf), vmul(rcol, rf));
    }
    return col;
}

static inline uint8_t clamp_u8(float v) {
    if (v <= 0.0f) return 0;
    if (v >= 1.0f) return 255;
    return (uint8_t)(v * 255.0f + 0.5f);
}

/* 2D triangle rasterizer overlay */
static void raster_tri(uint8_t *img, int w, int h,
                       int x0, int y0, int x1, int y1, int x2, int y2,
                       uint8_t r, uint8_t g, uint8_t b) {
    int minx = x0 < x1 ? (x0 < x2 ? x0 : x2) : (x1 < x2 ? x1 : x2);
    int maxx = x0 > x1 ? (x0 > x2 ? x0 : x2) : (x1 > x2 ? x1 : x2);
    int miny = y0 < y1 ? (y0 < y2 ? y0 : y2) : (y1 < y2 ? y1 : y2);
    int maxy = y0 > y1 ? (y0 > y2 ? y0 : y2) : (y1 > y2 ? y1 : y2);
    if (minx < 0) minx = 0;
    if (miny < 0) miny = 0;
    if (maxx >= w) maxx = w - 1;
    if (maxy >= h) maxy = h - 1;
    int area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (area == 0) return;
    int sgn = (area > 0) ? 1 : -1;
    for (int y = miny; y <= maxy; y++) {
        for (int x = minx; x <= maxx; x++) {
            int e0 = ((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) * sgn;
            int e1 = ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)) * sgn;
            int e2 = ((x0 - x2) * (y - y2) - (y0 - y2) * (x - x2)) * sgn;
            if (e0 >= 0 && e1 >= 0 && e2 >= 0) {
                size_t idx = ((size_t)y * (size_t)w + (size_t)x) * 3;
                img[idx + 0] = (uint8_t)((img[idx + 0] + r) >> 1);
                img[idx + 1] = (uint8_t)((img[idx + 1] + g) >> 1);
                img[idx + 2] = (uint8_t)((img[idx + 2] + b) >> 1);
            }
        }
    }
}

/* 3x3 Gaussian blur + Sobel edge blend */
static void filter_image(const uint8_t *src, uint8_t *dst, int w, int h) {
    static const int kGauss[9] = {1,2,1, 2,4,2, 1,2,1};
    static const int kGx[9] = {-1,0,1, -2,0,2, -1,0,1};
    static const int kGy[9] = {-1,-2,-1, 0,0,0, 1,2,1};
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            for (int ch = 0; ch < 3; ch++) {
                int gsum = 0, gx = 0, gy = 0;
                int ki = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    int yy = y + dy;
                    if (yy < 0) yy = 0;
                    if (yy >= h) yy = h - 1;
                    for (int dx = -1; dx <= 1; dx++) {
                        int xx = x + dx;
                        if (xx < 0) xx = 0;
                        if (xx >= w) xx = w - 1;
                        int v = src[((size_t)yy * (size_t)w + (size_t)xx) * 3 + (size_t)ch];
                        gsum += v * kGauss[ki];
                        gx   += v * kGx[ki];
                        gy   += v * kGy[ki];
                        ki++;
                    }
                }
                int blur = gsum >> 4;
                int edge = (abs(gx) + abs(gy)) >> 3;
                int outv = (blur * 3 + (edge > 255 ? 255 : edge)) >> 2;
                dst[((size_t)y * (size_t)w + (size_t)x) * 3 + (size_t)ch] = (uint8_t)outv;
            }
        }
    }
}

/* CRC32 (IEEE 802.3, standard PNG CRC) */
static uint32_t g_crc_tab[256];
static void crc32_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        g_crc_tab[i] = c;
    }
}
static uint32_t crc32_calc(const uint8_t *p, size_t n) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) c = g_crc_tab[(c ^ p[i]) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

/* PNG-like Paeth scanline filter + Canonical Huffman + LZ token bitstream */
static inline uint8_t paeth(uint8_t a, uint8_t b, uint8_t c) {
    int p = (int)a + (int)b - (int)c;
    int pa = abs(p - (int)a), pb = abs(p - (int)b), pc = abs(p - (int)c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

static void png_paeth_encode(const uint8_t *img, uint8_t *filt, int w, int h) {
    int stride = w * 3;
    for (int y = 0; y < h; y++) {
        const uint8_t *row = img + (size_t)y * (size_t)stride;
        const uint8_t *prev = (y > 0) ? (img + (size_t)(y - 1) * (size_t)stride) : NULL;
        uint8_t *out = filt + (size_t)y * (size_t)stride;
        for (int x = 0; x < stride; x++) {
            uint8_t a = (x >= 3) ? row[x - 3] : 0;
            uint8_t b = prev ? prev[x] : 0;
            uint8_t c = (prev && x >= 3) ? prev[x - 3] : 0;
            out[x] = (uint8_t)(row[x] - paeth(a, b, c));
        }
    }
}

static void png_paeth_decode(const uint8_t *filt, uint8_t *img, int w, int h) {
    int stride = w * 3;
    for (int y = 0; y < h; y++) {
        const uint8_t *in = filt + (size_t)y * (size_t)stride;
        uint8_t *row = img + (size_t)y * (size_t)stride;
        const uint8_t *prev = (y > 0) ? (img + (size_t)(y - 1) * (size_t)stride) : NULL;
        for (int x = 0; x < stride; x++) {
            uint8_t a = (x >= 3) ? row[x - 3] : 0;
            uint8_t b = prev ? prev[x] : 0;
            uint8_t c = (prev && x >= 3) ? prev[x - 3] : 0;
            row[x] = (uint8_t)(in[x] + paeth(a, b, c));
        }
    }
}

/* Length-limited Canonical Huffman encoder/decoder (max 15 bits) over byte stream */
typedef struct { uint32_t freq; int left, right, sym; } HNode;

static void build_huff_lengths(const uint32_t freq[256], uint8_t lens[256]) {
    HNode nodes[512];
    int heap[256], hsz = 0, nn = 0;
    memset(lens, 0, 256);
    for (int s = 0; s < 256; s++) {
        if (freq[s] > 0) {
            nodes[nn] = (HNode){ freq[s], -1, -1, s };
            heap[hsz++] = nn++;
        }
    }
    if (hsz == 0) return;
    if (hsz == 1) { lens[nodes[heap[0]].sym] = 1; return; }

    /* Simple min-selection tree build (256 symbols is tiny) */
    while (hsz > 1) {
        int m1 = 0, m2 = 1;
        if (nodes[heap[m2]].freq < nodes[heap[m1]].freq) { int t = m1; m1 = m2; m2 = t; }
        for (int i = 2; i < hsz; i++) {
            if (nodes[heap[i]].freq < nodes[heap[m1]].freq) { m2 = m1; m1 = i; }
            else if (nodes[heap[i]].freq < nodes[heap[m2]].freq) { m2 = i; }
        }
        int a = heap[m1], b = heap[m2];
        nodes[nn] = (HNode){ nodes[a].freq + nodes[b].freq, a, b, -1 };
        int hi = m1 > m2 ? m1 : m2, lo = m1 < m2 ? m1 : m2;
        heap[lo] = nn++;
        heap[hi] = heap[--hsz];
    }
    int stack_n[512], stack_d[512], sp = 0;
    stack_n[sp] = heap[0]; stack_d[sp++] = 0;
    int maxd = 0;
    while (sp > 0) {
        int u = stack_n[--sp], d = stack_d[sp];
        if (nodes[u].sym >= 0) {
            lens[nodes[u].sym] = (uint8_t)(d > 15 ? 15 : (d < 1 ? 1 : d));
            if (d > maxd) maxd = d;
        } else {
            stack_n[sp] = nodes[u].left;  stack_d[sp++] = d + 1;
            stack_n[sp] = nodes[u].right; stack_d[sp++] = d + 1;
        }
    }
    /* Kraft inequality repair if any code exceeded 15 bits */
    if (maxd > 15) {
        uint32_t kraft = 0;
        for (int s = 0; s < 256; s++) if (lens[s]) kraft += (1u << (15 - lens[s]));
        while (kraft > (1u << 15)) {
            for (int l = 14; l >= 1 && kraft > (1u << 15); l--) {
                for (int s = 0; s < 256 && kraft > (1u << 15); s++) {
                    if (lens[s] == l) {
                        lens[s]++;
                        kraft -= (1u << (15 - (l + 1)));
                    }
                }
            }
        }
    }
}

static size_t huff_encode_frame(const uint8_t *in, size_t len, uint8_t *out) {
    uint32_t freq[256] = {0};
    for (size_t i = 0; i < len; i++) freq[in[i]]++;
    uint8_t lens[256];
    build_huff_lengths(freq, lens);

    uint16_t bl_count[16] = {0}, next_code[16] = {0};
    for (int s = 0; s < 256; s++) if (lens[s]) bl_count[lens[s]]++;
    uint16_t code = 0;
    for (int b = 1; b <= 15; b++) {
        code = (uint16_t)((code + bl_count[b - 1]) << 1);
        next_code[b] = code;
    }
    uint16_t sym_code[256] = {0};
    for (int s = 0; s < 256; s++) if (lens[s]) sym_code[s] = next_code[lens[s]]++;

    /* Frame: [magic 'KPNG' 4B][u32 len][256B code lengths][bitstream][u32 crc32] */
    memcpy(out, "KPNG", 4);
    out[4] = (uint8_t)len; out[5] = (uint8_t)(len>>8); out[6] = (uint8_t)(len>>16); out[7] = (uint8_t)(len>>24);
    memcpy(out + 8, lens, 256);
    size_t op = 264;
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    for (size_t i = 0; i < len; i++) {
        uint8_t s = in[i];
        int l = lens[s];
        bitbuf = (bitbuf << l) | sym_code[s];
        bitcnt += l;
        while (bitcnt >= 8) {
            bitcnt -= 8;
            out[op++] = (uint8_t)(bitbuf >> bitcnt);
        }
    }
    if (bitcnt > 0) out[op++] = (uint8_t)(bitbuf << (8 - bitcnt));
    uint32_t crc = crc32_calc(out, op);
    out[op++] = (uint8_t)crc; out[op++] = (uint8_t)(crc>>8);
    out[op++] = (uint8_t)(crc>>16); out[op++] = (uint8_t)(crc>>24);
    return op;
}

static size_t huff_decode_frame(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_cap) {
    if (in_len < 268 || memcmp(in, "KPNG", 4) != 0) return 0;
    uint32_t want_crc = (uint32_t)in[in_len-4] | ((uint32_t)in[in_len-3]<<8) |
                        ((uint32_t)in[in_len-2]<<16) | ((uint32_t)in[in_len-1]<<24);
    if (crc32_calc(in, in_len - 4) != want_crc) return 0;

    size_t orig = (size_t)in[4] | ((size_t)in[5]<<8) | ((size_t)in[6]<<16) | ((size_t)in[7]<<24);
    if (orig > out_cap) return 0;
    const uint8_t *lens = in + 8;

    uint16_t bl_count[16] = {0}, next_code[16] = {0};
    for (int s = 0; s < 256; s++) if (lens[s]) bl_count[lens[s]]++;
    uint16_t code = 0;
    for (int b = 1; b <= 15; b++) {
        code = (uint16_t)((code + bl_count[b - 1]) << 1);
        next_code[b] = code;
    }
    /* Fast 15-bit lookup table */
    static uint16_t lut[32768];
    for (int s = 0; s < 256; s++) {
        int l = lens[s];
        if (!l) continue;
        uint16_t c = next_code[l]++;
        uint32_t base = (uint32_t)c << (15 - l);
        uint32_t fill = 1u << (15 - l);
        uint16_t entry = (uint16_t)((l << 8) | s);
        for (uint32_t k = 0; k < fill; k++) lut[base + k] = entry;
    }

    size_t ip = 264, end = in_len - 4;
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    for (size_t i = 0; i < orig; i++) {
        while (bitcnt < 15 && ip < end) {
            bitbuf = (bitbuf << 8) | in[ip++];
            bitcnt += 8;
        }
        uint32_t peek = (bitcnt >= 15) ? (uint32_t)((bitbuf >> (bitcnt - 15)) & 0x7fffu)
                                       : (uint32_t)((bitbuf << (15 - bitcnt)) & 0x7fffu);
        uint16_t e = lut[peek];
        int l = e >> 8;
        out[i] = (uint8_t)(e & 0xff);
        bitcnt -= l;
    }
    return orig;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    crc32_init();

    const int W = 96, H = 72;
    const size_t img_bytes = (size_t)W * (size_t)H * 3;
    uint8_t *raw  = (uint8_t *)malloc(img_bytes);
    uint8_t *flt  = (uint8_t *)malloc(img_bytes);
    uint8_t *pae  = (uint8_t *)malloc(img_bytes);
    uint8_t *enc  = (uint8_t *)malloc(img_bytes * 2 + 1024);
    uint8_t *dec  = (uint8_t *)malloc(img_bytes);
    uint8_t *out  = (uint8_t *)malloc(img_bytes);
    if (!raw || !flt || !pae || !enc || !dec || !out) return 1;

    uint64_t h = fnv_init();
    for (int frame = 0; frame < scale; frame++) {
        float ang = (float)frame * 0.25f;
        Vec3 cam = v3(sinf(ang) * 0.6f, 0.35f, 0.8f);
        for (int y = 0; y < H; y++) {
            float v = 1.0f - 2.0f * ((float)y + 0.5f) / (float)H;
            for (int x = 0; x < W; x++) {
                float u = (2.0f * ((float)x + 0.5f) / (float)W - 1.0f) * ((float)W / (float)H);
                Vec3 rd = vnorm(v3(u * 0.7f, v * 0.7f - 0.1f, -1.0f));
                Vec3 c = trace_ray(cam, rd, 2);
                size_t idx = ((size_t)y * (size_t)W + (size_t)x) * 3;
                raw[idx + 0] = clamp_u8(sqrtf(c.x));
                raw[idx + 1] = clamp_u8(sqrtf(c.y));
                raw[idx + 2] = clamp_u8(sqrtf(c.z));
            }
        }
        /* Rasterize HUD triangles */
        for (int t = 0; t < 12; t++) {
            int cx = 10 + ((t * 19 + frame * 7) % (W - 20));
            int cy = 10 + ((t * 13 + frame * 5) % (H - 20));
            raster_tri(raw, W, H, cx, cy - 8, cx - 9, cy + 7, cx + 9, cy + 5,
                       (uint8_t)(80 + t * 14), (uint8_t)(220 - t * 10), (uint8_t)(120 + (t * 23) % 120));
        }

        filter_image(raw, flt, W, H);
        png_paeth_encode(flt, pae, W, H);
        size_t enc_len = huff_encode_frame(pae, img_bytes, enc);
        size_t dec_len = huff_decode_frame(enc, enc_len, dec, img_bytes);
        if (dec_len != img_bytes) {
            fprintf(stderr, "e2e_graphics_png: decode failed (%zu vs %zu)\n", dec_len, img_bytes);
            return 10;
        }
        png_paeth_decode(dec, out, W, H);
        if (memcmp(flt, out, img_bytes) != 0) {
            fprintf(stderr, "e2e_graphics_png: pixel mismatch on frame %d\n", frame);
            return 11;
        }
        h = fnv_u64(h, (uint64_t)enc_len);
        h = fnv_bytes(h, out, img_bytes);
    }

    free(out); free(dec); free(enc); free(pae); free(flt); free(raw);
    print_ok("e2e_graphics_png", h);
    return 0;
}
