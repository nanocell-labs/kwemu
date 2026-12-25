// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: In-memory LSM-tree KV storage engine.
 * Exercises CRC32-framed Write-Ahead Log (WAL), MemTable (sorted array / skip-insert),
 * Bloom filters (double-hashed bitsets), immutable SSTables with binary search,
 * multi-table merge compaction with tombstone GC, range scans, point lookups,
 * and simulated crash-recovery WAL replay, verified against an oracle table.
 */
#include "e2e_common.h"
#include <stddef.h>

#define KEY_LEN 16
#define VAL_LEN 32
#define BLOOM_BITS 4096
#define BLOOM_BYTES (BLOOM_BITS / 8)
#define MAX_SSTABLES 64

typedef struct {
    char key[KEY_LEN];
    uint8_t val[VAL_LEN];
    uint64_t seq;
    uint8_t tombstone;
} KVEntry;

typedef struct {
    KVEntry *entries;
    size_t count;
    size_t cap;
    uint8_t bloom[BLOOM_BYTES];
    char min_key[KEY_LEN];
    char max_key[KEY_LEN];
    int level;
} SSTable;

typedef struct {
    uint64_t seq;
    uint8_t op; /* 1=put, 2=del */
    char key[KEY_LEN];
    uint8_t val[VAL_LEN];
    uint32_t crc;
} WalRecord;

typedef struct {
    KVEntry *mem;
    size_t mem_count;
    size_t mem_cap;
    size_t mem_limit;

    SSTable *tables[MAX_SSTABLES];
    int ntables;

    WalRecord *wal;
    size_t wal_count;
    size_t wal_cap;

    uint64_t next_seq;
    uint64_t compactions;
    uint64_t bloom_rejects;
} LSM;

static uint32_t g_crc[256];
static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c & 1) ? (0x82f63b78u ^ (c >> 1)) : (c >> 1);
        g_crc[i] = c;
    }
}
static uint32_t crc32c(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) c = g_crc[(c ^ b[i]) & 0xff] ^ (c >> 8);
    return c ^ 0xffffffffu;
}

static uint64_t key_hash1(const char k[KEY_LEN]) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < KEY_LEN; i++) { h ^= (uint8_t)k[i]; h *= 0x100000001b3ULL; }
    return h;
}
static uint64_t key_hash2(const char k[KEY_LEN]) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < KEY_LEN; i++) { h = (h * 1315423911ULL) ^ ((uint8_t)k[i] + (h >> 2)); }
    return h | 1ULL;
}

static void bloom_add(uint8_t bloom[BLOOM_BYTES], const char k[KEY_LEN]) {
    uint64_t h1 = key_hash1(k), h2 = key_hash2(k);
    for (int i = 0; i < 5; i++) {
        uint32_t bit = (uint32_t)((h1 + (uint64_t)i * h2) & (BLOOM_BITS - 1));
        bloom[bit >> 3] |= (uint8_t)(1u << (bit & 7));
    }
}

static int bloom_may_contain(const uint8_t bloom[BLOOM_BYTES], const char k[KEY_LEN]) {
    uint64_t h1 = key_hash1(k), h2 = key_hash2(k);
    for (int i = 0; i < 5; i++) {
        uint32_t bit = (uint32_t)((h1 + (uint64_t)i * h2) & (BLOOM_BITS - 1));
        if (!(bloom[bit >> 3] & (uint8_t)(1u << (bit & 7)))) return 0;
    }
    return 1;
}

static int cmp_entry(const void *pa, const void *pb) {
    const KVEntry *a = (const KVEntry *)pa;
    const KVEntry *b = (const KVEntry *)pb;
    int c = memcmp(a->key, b->key, KEY_LEN);
    if (c != 0) return c;
    /* Newer sequence first */
    return (a->seq > b->seq) ? -1 : (a->seq < b->seq ? 1 : 0);
}

static SSTable *sstable_build(const KVEntry *src, size_t n, int level, int drop_tombstones) {
    KVEntry *tmp = (KVEntry *)malloc(sizeof(KVEntry) * (n ? n : 1));
    memcpy(tmp, src, sizeof(KVEntry) * n);
    qsort(tmp, n, sizeof(KVEntry), cmp_entry);

    SSTable *t = (SSTable *)calloc(1, sizeof(SSTable));
    t->entries = (KVEntry *)malloc(sizeof(KVEntry) * (n ? n : 1));
    t->cap = n;
    t->level = level;

    for (size_t i = 0; i < n; i++) {
        /* Deduplicate identical keys keeping highest seq */
        if (i > 0 && memcmp(tmp[i].key, tmp[i - 1].key, KEY_LEN) == 0) continue;
        if (drop_tombstones && tmp[i].tombstone) continue;
        t->entries[t->count++] = tmp[i];
        bloom_add(t->bloom, tmp[i].key);
    }
    free(tmp);
    if (t->count > 0) {
        memcpy(t->min_key, t->entries[0].key, KEY_LEN);
        memcpy(t->max_key, t->entries[t->count - 1].key, KEY_LEN);
    }
    return t;
}

static void sstable_free(SSTable *t) {
    if (!t) return;
    free(t->entries);
    free(t);
}

static void lsm_compact(LSM *db) {
    if (db->ntables < 4) return;
    size_t total = 0;
    for (int i = 0; i < db->ntables; i++) total += db->tables[i]->count;
    KVEntry *merged = (KVEntry *)malloc(sizeof(KVEntry) * (total ? total : 1));
    size_t pos = 0;
    for (int i = 0; i < db->ntables; i++) {
        memcpy(merged + pos, db->tables[i]->entries, sizeof(KVEntry) * db->tables[i]->count);
        pos += db->tables[i]->count;
        sstable_free(db->tables[i]);
        db->tables[i] = NULL;
    }
    db->ntables = 0;
    /* Full compaction to bottom level can drop tombstones safely */
    SSTable *base = sstable_build(merged, pos, 1, 1);
    free(merged);
    if (base->count > 0) {
        db->tables[db->ntables++] = base;
    } else {
        sstable_free(base);
    }
    db->compactions++;
}

static void lsm_flush(LSM *db) {
    if (db->mem_count == 0) return;
    if (db->ntables >= 6) lsm_compact(db);
    SSTable *t = sstable_build(db->mem, db->mem_count, 0, 0);
    db->tables[db->ntables++] = t;
    db->mem_count = 0;
    db->wal_count = 0; /* WAL checkpointed on flush */
}

static void lsm_write(LSM *db, const char key[KEY_LEN], const uint8_t val[VAL_LEN], uint8_t tombstone, int log_wal) {
    uint64_t seq = ++db->next_seq;
    if (log_wal) {
        if (db->wal_count == db->wal_cap) {
            db->wal_cap = db->wal_cap ? db->wal_cap * 2 : 512;
            db->wal = (WalRecord *)realloc(db->wal, sizeof(WalRecord) * db->wal_cap);
        }
        WalRecord rec;
        memset(&rec, 0, sizeof(rec));
        rec.seq = seq;
        rec.op = tombstone ? 2 : 1;
        memcpy(rec.key, key, KEY_LEN);
        if (!tombstone) memcpy(rec.val, val, VAL_LEN);
        rec.crc = crc32c(&rec, offsetof(WalRecord, crc));
        db->wal[db->wal_count++] = rec;
    }
    if (db->mem_count == db->mem_cap) {
        db->mem_cap = db->mem_cap ? db->mem_cap * 2 : 256;
        db->mem = (KVEntry *)realloc(db->mem, sizeof(KVEntry) * db->mem_cap);
    }
    KVEntry *e = &db->mem[db->mem_count++];
    memcpy(e->key, key, KEY_LEN);
    if (!tombstone) memcpy(e->val, val, VAL_LEN);
    else memset(e->val, 0, VAL_LEN);
    e->seq = seq;
    e->tombstone = tombstone;

    if (db->mem_count >= db->mem_limit) lsm_flush(db);
}

static int sstable_get(const SSTable *t, const char key[KEY_LEN], KVEntry *out, uint64_t *rejects) {
    if (t->count == 0) return 0;
    if (memcmp(key, t->min_key, KEY_LEN) < 0 || memcmp(key, t->max_key, KEY_LEN) > 0) return 0;
    if (!bloom_may_contain(t->bloom, key)) { (*rejects)++; return 0; }
    size_t lo = 0, hi = t->count;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        int c = memcmp(t->entries[mid].key, key, KEY_LEN);
        if (c == 0) { *out = t->entries[mid]; return 1; }
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return 0;
}

static int lsm_get(LSM *db, const char key[KEY_LEN], uint8_t out_val[VAL_LEN]) {
    /* 1. Scan MemTable backwards (newest first) */
    for (size_t i = db->mem_count; i > 0; i--) {
        const KVEntry *e = &db->mem[i - 1];
        if (memcmp(e->key, key, KEY_LEN) == 0) {
            if (e->tombstone) return 0;
            memcpy(out_val, e->val, VAL_LEN);
            return 1;
        }
    }
    /* 2. Search SSTables newest to oldest */
    KVEntry best;
    int found = 0;
    for (int i = db->ntables - 1; i >= 0; i--) {
        KVEntry cand;
        if (sstable_get(db->tables[i], key, &cand, &db->bloom_rejects)) {
            if (!found || cand.seq > best.seq) {
                best = cand;
                found = 1;
            }
        }
    }
    if (!found || best.tombstone) return 0;
    memcpy(out_val, best.val, VAL_LEN);
    return 1;
}

static uint64_t lsm_range_scan(LSM *db, const char lo[KEY_LEN], const char hi[KEY_LEN], uint64_t h) {
    /* Collect all matching entries from mem + SSTables, sort & dedupe */
    size_t cap = db->mem_count;
    for (int i = 0; i < db->ntables; i++) cap += db->tables[i]->count;
    KVEntry *all = (KVEntry *)malloc(sizeof(KVEntry) * (cap ? cap : 1));
    size_t n = 0;
    for (size_t i = 0; i < db->mem_count; i++) {
        if (memcmp(db->mem[i].key, lo, KEY_LEN) >= 0 && memcmp(db->mem[i].key, hi, KEY_LEN) <= 0)
            all[n++] = db->mem[i];
    }
    for (int t = 0; t < db->ntables; t++) {
        const SSTable *s = db->tables[t];
        if (s->count == 0 || memcmp(s->max_key, lo, KEY_LEN) < 0 || memcmp(s->min_key, hi, KEY_LEN) > 0) continue;
        for (size_t i = 0; i < s->count; i++) {
            int c1 = memcmp(s->entries[i].key, lo, KEY_LEN);
            if (c1 < 0) continue;
            if (memcmp(s->entries[i].key, hi, KEY_LEN) > 0) break;
            all[n++] = s->entries[i];
        }
    }
    qsort(all, n, sizeof(KVEntry), cmp_entry);
    uint32_t live = 0;
    for (size_t i = 0; i < n; i++) {
        if (i > 0 && memcmp(all[i].key, all[i - 1].key, KEY_LEN) == 0) continue;
        if (all[i].tombstone) continue;
        live++;
        h = fnv_bytes(h, all[i].key, KEY_LEN);
        h = fnv_bytes(h, all[i].val, VAL_LEN);
    }
    free(all);
    return fnv_u64(h, live);
}

static void make_key(char out[KEY_LEN], uint32_t id) {
    snprintf(out, KEY_LEN, "k:%05u:shard%02u", id, id % 16);
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    crc_init();

    const uint32_t keyspace = 1200;
    const int n_ops = 5500 * scale;

    /* Ground-truth oracle */
    uint8_t *oracle_present = (uint8_t *)calloc(keyspace, 1);
    uint8_t (*oracle_val)[VAL_LEN] = (uint8_t (*)[VAL_LEN])calloc(keyspace, VAL_LEN);
    if (!oracle_present || !oracle_val) return 1;

    LSM db;
    memset(&db, 0, sizeof(db));
    db.mem_limit = 220;

    uint64_t rng = 0x15a7b3c9d1e2f304ULL;
    uint64_t h = fnv_init();
    char kbuf[KEY_LEN];
    uint8_t vbuf[VAL_LEN], got[VAL_LEN];

    for (int op = 0; op < n_ops; op++) {
        uint64_t r = splitmix64(&rng);
        uint32_t id = (uint32_t)(r % keyspace);
        make_key(kbuf, id);
        unsigned action = (unsigned)((r >> 16) % 100);

        if (action < 52) {
            /* PUT */
            for (int j = 0; j < VAL_LEN; j += 8) {
                uint64_t w = splitmix64(&rng);
                memcpy(vbuf + j, &w, 8);
            }
            lsm_write(&db, kbuf, vbuf, 0, 1);
            oracle_present[id] = 1;
            memcpy(oracle_val[id], vbuf, VAL_LEN);
        } else if (action < 66) {
            /* DELETE */
            lsm_write(&db, kbuf, vbuf, 1, 1);
            oracle_present[id] = 0;
        } else {
            /* POINT GET + oracle check */
            int ok = lsm_get(&db, kbuf, got);
            if (ok != oracle_present[id]) {
                fprintf(stderr, "e2e_kv_engine: presence mismatch key=%u op=%d (%d vs %d)\n",
                        id, op, ok, oracle_present[id]);
                return 10;
            }
            if (ok) {
                if (memcmp(got, oracle_val[id], VAL_LEN) != 0) {
                    fprintf(stderr, "e2e_kv_engine: value mismatch key=%u op=%d\n", id, op);
                    return 11;
                }
                h = fnv_bytes(h, got, 8);
            } else {
                h = fnv_u64(h, id ^ 0xdeadULL);
            }
        }

        /* Periodic range scan */
        if ((op & 255) == 255) {
            uint32_t lo_id = (uint32_t)((r >> 32) % (keyspace - 64));
            char klo[KEY_LEN], khi[KEY_LEN];
            make_key(klo, lo_id);
            make_key(khi, lo_id + 64);
            h = lsm_range_scan(&db, klo, khi, h);
        }

        /* Simulated crash + WAL recovery replay halfway through */
        if (op == n_ops / 2) {
            /* Drop MemTable as if power failed, then verify CRC & replay WAL */
            db.mem_count = 0;
            for (size_t w = 0; w < db.wal_count; w++) {
                const WalRecord *rec = &db.wal[w];
                uint32_t calc = crc32c(rec, offsetof(WalRecord, crc));
                if (calc != rec->crc) {
                    fprintf(stderr, "e2e_kv_engine: WAL CRC error at %zu\n", w);
                    return 12;
                }
                KVEntry *e = &db.mem[db.mem_count++];
                memcpy(e->key, rec->key, KEY_LEN);
                memcpy(e->val, rec->val, VAL_LEN);
                e->seq = rec->seq;
                e->tombstone = (rec->op == 2) ? 1 : 0;
            }
            h = fnv_u64(h, db.wal_count);
        }
    }

    /* Final full verification against oracle across entire keyspace */
    uint32_t live_cnt = 0;
    for (uint32_t id = 0; id < keyspace; id++) {
        make_key(kbuf, id);
        int ok = lsm_get(&db, kbuf, got);
        if (ok != oracle_present[id]) return 20;
        if (ok) {
            if (memcmp(got, oracle_val[id], VAL_LEN) != 0) return 21;
            live_cnt++;
            h = fnv_bytes(h, got, VAL_LEN);
        }
    }
    h = fnv_u64(h, live_cnt);
    h = fnv_u64(h, db.compactions);
    h = fnv_u64(h, db.bloom_rejects);

    for (int i = 0; i < db.ntables; i++) sstable_free(db.tables[i]);
    free(db.mem);
    free(db.wal);
    free(oracle_val);
    free(oracle_present);

    print_ok("e2e_kv_engine", h);
    return 0;
}
