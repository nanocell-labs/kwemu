// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: Zstandard 1.6.0 compression & decompression engine.
 * Exercises heterogeneous payloads (structured JSON, binary telemetry records,
 * repetitive logs, pseudo-random incompressible blocks) across levels 1, 3, 9,
 * streaming ZSTD_compressStream2 / ZSTD_decompressStream, and CDict/DDict API,
 * verifying byte-for-byte round-trip integrity on every single frame.
 */
#include "e2e_common.h"
#include "zstd.h"

static void fill_json_payload(uint8_t *buf, size_t len, uint64_t *rng) {
    static const char *kServices[6] = {"auth", "billing", "search", "ingest", "router", "worker"};
    static const char *kRegions[4] = {"iad", "fra", "sin", "sjc"};
    size_t pos = 0;
    uint32_t seq = 1;
    while (pos + 160 < len) {
        uint64_t r = splitmix64(rng);
        int n = snprintf((char *)buf + pos, len - pos,
            "{\"seq\":%u,\"svc\":\"%s\",\"reg\":\"%s\",\"ok\":%s,\"lat\":%u,\"bytes\":%u,\"hash\":\"%08x\"}\n",
            seq++, kServices[r % 6], kRegions[(r >> 4) & 3],
            ((r >> 8) & 7) ? "true" : "false",
            (unsigned)((r >> 12) % 450),
            (unsigned)((r >> 24) % 65536),
            (unsigned)(r >> 32));
        if (n <= 0) break;
        pos += (size_t)n;
    }
    while (pos < len) buf[pos++] = '\n';
}

static void fill_binary_records(uint8_t *buf, size_t len, uint64_t *rng) {
    /* 32-byte telemetry records with structured headers + delta-like fields */
    uint32_t ts = 1000000;
    for (size_t off = 0; off + 32 <= len; off += 32) {
        uint64_t r = splitmix64(rng);
        ts += (uint32_t)(r & 63) + 1;
        uint32_t rec[8];
        rec[0] = 0x54454c45U;
        rec[1] = ts;
        rec[2] = (uint32_t)(r & 0x1f); /* device id */
        rec[3] = (uint32_t)(((r >> 8) & 0x3ff) + 2000);
        rec[4] = (uint32_t)(((r >> 20) & 0xff) * 16);
        rec[5] = (uint32_t)((r >> 32) & 0xffff);
        rec[6] = rec[2] ^ rec[3] ^ 0xa5a55a5aU;
        rec[7] = (uint32_t)(off >> 5);
        memcpy(buf + off, rec, 32);
    }
    for (size_t i = (len & ~(size_t)31); i < len; i++) buf[i] = (uint8_t)i;
}

static void fill_logs_and_entropy(uint8_t *buf, size_t len, uint64_t *rng) {
    size_t half = (len * 3) / 4;
    size_t pos = 0;
    uint32_t line = 0;
    while (pos + 96 < half) {
        uint64_t r = splitmix64(rng);
        int n = snprintf((char *)buf + pos, half - pos,
            "2026-04-01T12:%02u:%02uZ [node-%02u] path=/api/v2/items/%u status=%u dur=%uus\n",
            (unsigned)((line / 60) % 60), (unsigned)(line % 60),
            (unsigned)(r & 15), (unsigned)((r >> 8) & 511),
            ((r >> 20) & 15) == 0 ? 503U : 200U,
            (unsigned)((r >> 24) & 4095));
        if (n <= 0) break;
        pos += (size_t)n;
        line++;
    }
    while (pos < half) buf[pos++] = ' ';
    /* Remaining 25% pseudo-random high-entropy data */
    for (size_t i = half; i < len; i++) {
        buf[i] = (uint8_t)(splitmix64(rng) & 0xff);
    }
}

static uint64_t run_oneshot(ZSTD_CCtx *cctx, ZSTD_DCtx *dctx,
                            const uint8_t *src, size_t src_len,
                            uint8_t *cmp, size_t cmp_cap,
                            uint8_t *dec, int level, uint64_t h) {
    size_t csz = ZSTD_compressCCtx(cctx, cmp, cmp_cap, src, src_len, level);
    if (ZSTD_isError(csz)) {
        fprintf(stderr, "e2e_zstd: compress L%d failed: %s\n", level, ZSTD_getErrorName(csz));
        exit(10);
    }
    unsigned long long fcs = ZSTD_getFrameContentSize(cmp, csz);
    if (fcs != src_len) {
        fprintf(stderr, "e2e_zstd: frame content size mismatch\n");
        exit(11);
    }
    size_t dsz = ZSTD_decompressDCtx(dctx, dec, src_len, cmp, csz);
    if (ZSTD_isError(dsz) || dsz != src_len) {
        fprintf(stderr, "e2e_zstd: decompress L%d failed: %s\n", level, ZSTD_getErrorName(dsz));
        exit(12);
    }
    if (memcmp(src, dec, src_len) != 0) {
        fprintf(stderr, "e2e_zstd: round-trip mismatch at L%d\n", level);
        exit(13);
    }
    h = fnv_u64(h, (uint64_t)csz);
    h = fnv_bytes(h, cmp, csz < 64 ? csz : 64);
    h = fnv_bytes(h, dec + src_len - 32, 32);
    return h;
}

static uint64_t run_streaming(ZSTD_CCtx *cctx, ZSTD_DCtx *dctx,
                              const uint8_t *src, size_t src_len,
                              uint8_t *cmp, size_t cmp_cap,
                              uint8_t *dec, int level, uint64_t h) {
    ZSTD_CCtx_reset(cctx, ZSTD_reset_session_only);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, level);
    ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);

    size_t chunk = 4096;
    size_t in_off = 0, out_off = 0;
    while (in_off < src_len) {
        size_t take = src_len - in_off;
        if (take > chunk) take = chunk;
        int last = (in_off + take == src_len);
        ZSTD_inBuffer inb = { src + in_off, take, 0 };
        ZSTD_EndDirective mode = last ? ZSTD_e_end : ZSTD_e_continue;
        size_t rem = 0;
        do {
            ZSTD_outBuffer outb = { cmp + out_off, cmp_cap - out_off, 0 };
            rem = ZSTD_compressStream2(cctx, &outb, &inb, mode);
            if (ZSTD_isError(rem)) {
                fprintf(stderr, "e2e_zstd: compressStream2 failed: %s\n", ZSTD_getErrorName(rem));
                exit(20);
            }
            out_off += outb.pos;
        } while (last ? (rem != 0) : (inb.pos != inb.size));
        in_off += take;
    }

    /* Streaming decompress in small slices */
    ZSTD_DCtx_reset(dctx, ZSTD_reset_session_only);
    size_t cin_off = 0, dec_off = 0;
    while (cin_off < out_off) {
        size_t take = out_off - cin_off;
        if (take > 2048) take = 2048;
        ZSTD_inBuffer inb = { cmp + cin_off, take, 0 };
        while (inb.pos < inb.size) {
            ZSTD_outBuffer outb = { dec + dec_off, src_len - dec_off, 0 };
            size_t r = ZSTD_decompressStream(dctx, &outb, &inb);
            if (ZSTD_isError(r)) {
                fprintf(stderr, "e2e_zstd: decompressStream failed: %s\n", ZSTD_getErrorName(r));
                exit(21);
            }
            dec_off += outb.pos;
        }
        cin_off += take;
    }

    if (dec_off != src_len || memcmp(src, dec, src_len) != 0) {
        fprintf(stderr, "e2e_zstd: streaming round-trip mismatch\n");
        exit(22);
    }
    h = fnv_u64(h, (uint64_t)out_off);
    h = fnv_bytes(h, cmp, out_off < 64 ? out_off : 64);
    return h;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);

    const size_t payload_len = 64 * 1024;
    const size_t cmp_cap = ZSTD_compressBound(payload_len) + 4096;

    uint8_t *p_json = (uint8_t *)malloc(payload_len);
    uint8_t *p_bin  = (uint8_t *)malloc(payload_len);
    uint8_t *p_log  = (uint8_t *)malloc(payload_len);
    uint8_t *cmp    = (uint8_t *)malloc(cmp_cap);
    uint8_t *dec    = (uint8_t *)malloc(payload_len);
    if (!p_json || !p_bin || !p_log || !cmp || !dec) return 1;

    uint64_t rng = 0x257d1600cafe4321ULL;
    fill_json_payload(p_json, payload_len, &rng);
    fill_binary_records(p_bin, payload_len, &rng);
    fill_logs_and_entropy(p_log, payload_len, &rng);

    ZSTD_CCtx *cctx = ZSTD_createCCtx();
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    if (!cctx || !dctx) return 2;

    /* Raw content dictionary built from first 8 KiB of JSON payload */
    const size_t dict_len = 8192;
    ZSTD_CDict *cdict = ZSTD_createCDict(p_json, dict_len, 3);
    ZSTD_DDict *ddict = ZSTD_createDDict(p_json, dict_len);
    if (!cdict || !ddict) return 3;

    uint64_t h = fnv_init();
    const uint8_t *payloads[3] = { p_json, p_bin, p_log };
    const int levels[3] = { 1, 3, 9 };

    for (int s = 0; s < scale; s++) {
        for (int p = 0; p < 3; p++) {
            for (int li = 0; li < 3; li++) {
                h = run_oneshot(cctx, dctx, payloads[p], payload_len, cmp, cmp_cap, dec, levels[li], h);
            }
        }
        /* Streaming API at level 3 with frame checksum */
        h = run_streaming(cctx, dctx, p_log, payload_len, cmp, cmp_cap, dec, 3, h);

        /* Dictionary compression/decompression over small JSON slices */
        for (size_t off = dict_len; off + 2048 <= payload_len; off += 4096) {
            size_t csz = ZSTD_compress_usingCDict(cctx, cmp, cmp_cap, p_json + off, 2048, cdict);
            if (ZSTD_isError(csz)) return 30;
            size_t dsz = ZSTD_decompress_usingDDict(dctx, dec, 2048, cmp, csz, ddict);
            if (ZSTD_isError(dsz) || dsz != 2048) return 31;
            if (memcmp(p_json + off, dec, 2048) != 0) return 32;
            h = fnv_u64(h, (uint64_t)csz);
            h = fnv_bytes(h, cmp, csz < 24 ? csz : 24);
        }
    }

    ZSTD_freeCDict(cdict);
    ZSTD_freeDDict(ddict);
    ZSTD_freeCCtx(cctx);
    ZSTD_freeDCtx(dctx);
    free(p_json);
    free(p_bin);
    free(p_log);
    free(cmp);
    free(dec);

    print_ok("e2e_zstd", h);
    return 0;
}
