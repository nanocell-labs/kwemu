// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* RFC-3629 UTF-8 validator/decoder/encoder + Base64 standard & URL-safe round-trip. */
#include "corpus_common.h"
#include <string.h>

static int utf8_encode(uint32_t cp, uint8_t *out) {
    if (cp <= 0x7F) { out[0] = (uint8_t)cp; return 1; }
    if (cp <= 0x7FF) {
        out[0] = (uint8_t)(0xC0 | (cp >> 6));
        out[1] = (uint8_t)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp <= 0xFFFF) {
        out[0] = (uint8_t)(0xE0 | (cp >> 12));
        out[1] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (uint8_t)(0x80 | (cp & 0x3F));
        return 3;
    }
    if (cp <= 0x10FFFF) {
        out[0] = (uint8_t)(0xF0 | (cp >> 18));
        out[1] = (uint8_t)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (uint8_t)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (uint8_t)(0x80 | (cp & 0x3F));
        return 4;
    }
    return -1;
}

static int utf8_decode_one(const uint8_t *s, size_t len, uint32_t *cp_out) {
    if (len == 0) return -1;
    uint8_t b0 = s[0];
    if (b0 < 0x80) { *cp_out = b0; return 1; }
    if ((b0 & 0xE0) == 0xC0) {
        if (len < 2) return -1;
        uint8_t b1 = s[1];
        if ((b1 & 0xC0) != 0x80) return -1;
        uint32_t cp = ((uint32_t)(b0 & 0x1F) << 6) | (b1 & 0x3F);
        if (cp < 0x80) return -1; /* overlong */
        *cp_out = cp;
        return 2;
    }
    if ((b0 & 0xF0) == 0xE0) {
        if (len < 3) return -1;
        uint8_t b1 = s[1], b2 = s[2];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return -1;
        uint32_t cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (b2 & 0x3F);
        if (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF)) return -1; /* overlong or surrogate */
        *cp_out = cp;
        return 3;
    }
    if ((b0 & 0xF8) == 0xF0) {
        if (len < 4) return -1;
        uint8_t b1 = s[1], b2 = s[2], b3 = s[3];
        if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return -1;
        uint32_t cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) |
                      ((uint32_t)(b2 & 0x3F) << 6) | (b3 & 0x3F);
        if (cp < 0x10000 || cp > 0x10FFFF) return -1;
        *cp_out = cp;
        return 4;
    }
    return -1;
}

static const char B64_STD[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static const char B64_URL[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
static int8_t b64_dec_std[256];
static int8_t b64_dec_url[256];

static void init_b64_tables(void) {
    memset(b64_dec_std, -1, sizeof(b64_dec_std));
    memset(b64_dec_url, -1, sizeof(b64_dec_url));
    for (int i = 0; i < 64; i++) {
        b64_dec_std[(unsigned char)B64_STD[i]] = (int8_t)i;
        b64_dec_url[(unsigned char)B64_URL[i]] = (int8_t)i;
    }
}

static size_t b64_encode(const uint8_t *in, size_t len, char *out, const char *tbl) {
    size_t i = 0, o = 0;
    while (i + 3 <= len) {
        uint32_t v = ((uint32_t)in[i] << 16) | ((uint32_t)in[i + 1] << 8) | in[i + 2];
        out[o++] = tbl[(v >> 18) & 63];
        out[o++] = tbl[(v >> 12) & 63];
        out[o++] = tbl[(v >> 6) & 63];
        out[o++] = tbl[v & 63];
        i += 3;
    }
    size_t rem = len - i;
    if (rem == 1) {
        uint32_t v = (uint32_t)in[i] << 16;
        out[o++] = tbl[(v >> 18) & 63];
        out[o++] = tbl[(v >> 12) & 63];
        out[o++] = '=';
        out[o++] = '=';
    } else if (rem == 2) {
        uint32_t v = ((uint32_t)in[i] << 16) | ((uint32_t)in[i + 1] << 8);
        out[o++] = tbl[(v >> 18) & 63];
        out[o++] = tbl[(v >> 12) & 63];
        out[o++] = tbl[(v >> 6) & 63];
        out[o++] = '=';
    }
    return o;
}

static ssize_t b64_decode(const char *in, size_t len, uint8_t *out, const int8_t *dec) {
    if (len % 4 != 0) return -1;
    size_t o = 0;
    for (size_t i = 0; i < len; i += 4) {
        int a = dec[(unsigned char)in[i]];
        int b = dec[(unsigned char)in[i + 1]];
        if (a < 0 || b < 0) return -1;
        if (in[i + 2] == '=' && in[i + 3] == '=') {
            if (i + 4 != len) return -1;
            out[o++] = (uint8_t)((a << 2) | (b >> 4));
        } else if (in[i + 3] == '=') {
            if (i + 4 != len) return -1;
            int c = dec[(unsigned char)in[i + 2]];
            if (c < 0) return -1;
            out[o++] = (uint8_t)((a << 2) | (b >> 4));
            out[o++] = (uint8_t)(((b & 15) << 4) | (c >> 2));
        } else {
            int c = dec[(unsigned char)in[i + 2]];
            int d = dec[(unsigned char)in[i + 3]];
            if (c < 0 || d < 0) return -1;
            out[o++] = (uint8_t)((a << 2) | (b >> 4));
            out[o++] = (uint8_t)(((b & 15) << 4) | (c >> 2));
            out[o++] = (uint8_t)(((c & 3) << 6) | d);
        }
    }
    return (ssize_t)o;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    init_b64_tables();

    uint64_t h = fnv_init();
    uint64_t rng = 0xf00dbabe12345678ULL;

    /* Invalid UTF-8 sequences must all be rejected */
    static const uint8_t bad_u8[][4] = {
        { 0x80, 0, 0, 0 },             /* lone continuation */
        { 0xC0, 0xAF, 0, 0 },          /* overlong '/' */
        { 0xE0, 0x80, 0xAF, 0 },       /* overlong 3-byte */
        { 0xED, 0xA0, 0x80, 0 },       /* UTF-16 surrogate U+D800 */
        { 0xF4, 0x90, 0x80, 0x80 },    /* > U+10FFFF */
        { 0xF0, 0x82, 0x82, 0xAC },    /* overlong 4-byte */
    };
    static const size_t bad_len[] = { 1, 2, 3, 3, 4, 4 };
    for (size_t i = 0; i < 6; i++) {
        uint32_t cp = 0;
        if (utf8_decode_one(bad_u8[i], bad_len[i], &cp) >= 0) {
            fprintf(stderr, "FAIL invalid utf8 accepted %zu\n", i);
            return 1;
        }
        h = fnv_u64(h, i + 101);
    }

    const size_t N_CP = 4096;
    uint32_t *cps = (uint32_t *)malloc(N_CP * sizeof(uint32_t));
    uint8_t *utf8 = (uint8_t *)malloc(N_CP * 4 + 16);
    uint8_t *reenc = (uint8_t *)malloc(N_CP * 4 + 16);
    char *b64 = (char *)malloc(N_CP * 6 + 32);
    uint8_t *dec = (uint8_t *)malloc(N_CP * 4 + 16);

    int rounds = 16 * scale;
    for (int r = 0; r < rounds; r++) {
        size_t ulen = 0;
        for (size_t i = 0; i < N_CP; i++) {
            uint64_t x = splitmix64(&rng);
            uint32_t cp;
            switch (x & 3) {
                case 0: cp = (uint32_t)((x >> 2) % 0x80); break;
                case 1: cp = 0x80 + (uint32_t)((x >> 2) % (0x7FF - 0x80)); break;
                case 2:
                    cp = 0x800 + (uint32_t)((x >> 2) % (0xFFFF - 0x800));
                    if (cp >= 0xD800 && cp <= 0xDFFF) cp = 0xE000 + (cp & 0xFF);
                    break;
                default: cp = 0x10000 + (uint32_t)((x >> 2) % (0x10FFFF - 0x10000)); break;
            }
            cps[i] = cp;
            int n = utf8_encode(cp, utf8 + ulen);
            if (n < 0) return 1;
            ulen += (size_t)n;
        }

        /* Decode & re-encode check */
        size_t pos = 0, rlen = 0;
        for (size_t i = 0; i < N_CP; i++) {
            uint32_t cp = 0;
            int n = utf8_decode_one(utf8 + pos, ulen - pos, &cp);
            if (n < 0 || cp != cps[i]) {
                fprintf(stderr, "FAIL utf8 decode at %zu\n", i);
                return 1;
            }
            pos += (size_t)n;
            rlen += (size_t)utf8_encode(cp, reenc + rlen);
            h = fnv_u64(h, cp);
        }
        if (pos != ulen || rlen != ulen || memcmp(utf8, reenc, ulen) != 0) {
            fprintf(stderr, "FAIL utf8 roundtrip\n");
            return 1;
        }

        /* Base64 standard & URL-safe round-trip (varying tail mod 3) */
        size_t sublen = ulen - (size_t)(r % 3);
        const char *tbl = (r & 1) ? B64_URL : B64_STD;
        const int8_t *dtbl = (r & 1) ? b64_dec_url : b64_dec_std;
        size_t blen = b64_encode(utf8, sublen, b64, tbl);
        ssize_t dlen = b64_decode(b64, blen, dec, dtbl);
        if (dlen != (ssize_t)sublen || memcmp(utf8, dec, sublen) != 0) {
            fprintf(stderr, "FAIL b64 roundtrip r=%d\n", r);
            return 1;
        }
        h = fnv_bytes(h, b64, blen);
    }

    free(cps); free(utf8); free(reenc); free(b64); free(dec);
    print_ok("utf8_base64", h);
    return 0;
}
