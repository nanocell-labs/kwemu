// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: SQLite3 in-memory OLTP + OLAP engine.
 * Exercises schema DDL, B-tree inserts/updates/deletes, secondary indexes,
 * multi-table JOINs, GROUP BY / HAVING / ORDER BY, recursive CTEs,
 * savepoints/transactions (COMMIT + ROLLBACK), and deterministic result hashing.
 */
#include "e2e_common.h"
#include "sqlite3.h"

static uint64_t g_vfs_rng = 0x243f6a8885a308d3ULL;
static int64_t g_vfs_time_ms = 1700000000000LL;

static int det_randomness(sqlite3_vfs *vfs, int nByte, char *zOut) {
    (void)vfs;
    for (int i = 0; i < nByte; i++) {
        zOut[i] = (char)(splitmix64(&g_vfs_rng) & 0xff);
    }
    return nByte;
}

static int det_current_time(sqlite3_vfs *vfs, double *prNow) {
    (void)vfs;
    g_vfs_time_ms += 7;
    *prNow = 2440587.5 + (double)g_vfs_time_ms / 86400000.0;
    return SQLITE_OK;
}

static int det_current_time64(sqlite3_vfs *vfs, sqlite3_int64 *piNow) {
    (void)vfs;
    g_vfs_time_ms += 7;
    *piNow = (sqlite3_int64)(24405875LL * 8640000LL) + g_vfs_time_ms;
    return SQLITE_OK;
}

static sqlite3_vfs g_det_vfs;

static void register_deterministic_vfs(void) {
    sqlite3_vfs *base = sqlite3_vfs_find(NULL);
    if (!base) {
        fprintf(stderr, "e2e_sqlite: no default VFS\n");
        exit(1);
    }
    g_det_vfs = *base;
    g_det_vfs.zName = "kwemu_det";
    g_det_vfs.xRandomness = det_randomness;
    g_det_vfs.xCurrentTime = det_current_time;
    g_det_vfs.xCurrentTimeInt64 = det_current_time64;
    if (sqlite3_vfs_register(&g_det_vfs, 1) != SQLITE_OK) {
        fprintf(stderr, "e2e_sqlite: vfs register failed\n");
        exit(1);
    }
}

static void exec_or_die(sqlite3 *db, const char *sql) {
    char *err = NULL;
    int rc = sqlite3_exec(db, sql, NULL, NULL, &err);
    if (rc != SQLITE_OK) {
        fprintf(stderr, "e2e_sqlite: SQL error (%d): %s\nSQL: %s\n", rc, err ? err : "", sql);
        sqlite3_free(err);
        exit(2);
    }
}

static uint64_t hash_query(sqlite3 *db, const char *sql, uint64_t h, int *out_rows) {
    sqlite3_stmt *st = NULL;
    int rc = sqlite3_prepare_v2(db, sql, -1, &st, NULL);
    if (rc != SQLITE_OK) {
        fprintf(stderr, "e2e_sqlite: prepare failed (%d): %s\n", rc, sqlite3_errmsg(db));
        exit(3);
    }
    int cols = sqlite3_column_count(st);
    int rows = 0;
    while ((rc = sqlite3_step(st)) == SQLITE_ROW) {
        rows++;
        for (int c = 0; c < cols; c++) {
            int t = sqlite3_column_type(st, c);
            h = fnv_u64(h, (uint64_t)t);
            switch (t) {
                case SQLITE_INTEGER:
                    h = fnv_i64(h, sqlite3_column_int64(st, c));
                    break;
                case SQLITE_FLOAT: {
                    double d = sqlite3_column_double(st, c);
                    int64_t q = (int64_t)(d * 1000.0 + (d >= 0 ? 0.5 : -0.5));
                    h = fnv_i64(h, q);
                    break;
                }
                case SQLITE_TEXT: {
                    const unsigned char *txt = sqlite3_column_text(st, c);
                    int len = sqlite3_column_bytes(st, c);
                    h = fnv_bytes(h, txt, (size_t)len);
                    break;
                }
                case SQLITE_BLOB: {
                    const void *b = sqlite3_column_blob(st, c);
                    int len = sqlite3_column_bytes(st, c);
                    h = fnv_bytes(h, b, (size_t)len);
                    break;
                }
                default:
                    h = fnv_u64(h, 0x55aa55aaULL);
                    break;
            }
        }
    }
    if (rc != SQLITE_DONE) {
        fprintf(stderr, "e2e_sqlite: step failed (%d): %s\n", rc, sqlite3_errmsg(db));
        exit(4);
    }
    sqlite3_finalize(st);
    if (out_rows) *out_rows = rows;
    return fnv_u64(h, (uint64_t)rows);
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);

    if (sqlite3_initialize() != SQLITE_OK) {
        fprintf(stderr, "e2e_sqlite: sqlite3_initialize failed\n");
        return 1;
    }
    register_deterministic_vfs();

    sqlite3 *db = NULL;
    if (sqlite3_open_v2(":memory:", &db, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, "kwemu_det") != SQLITE_OK) {
        fprintf(stderr, "e2e_sqlite: open failed: %s\n", db ? sqlite3_errmsg(db) : "oom");
        return 1;
    }

    exec_or_die(db,
        "PRAGMA page_size = 4096;"
        "PRAGMA cache_size = -4096;"
        "PRAGMA temp_store = MEMORY;"
        "PRAGMA synchronous = OFF;"
        "PRAGMA foreign_keys = ON;"
        "CREATE TABLE users ("
        "  id INTEGER PRIMARY KEY,"
        "  name TEXT NOT NULL,"
        "  region TEXT NOT NULL,"
        "  tier INTEGER NOT NULL,"
        "  credit INTEGER NOT NULL"
        ");"
        "CREATE TABLE items ("
        "  id INTEGER PRIMARY KEY,"
        "  sku TEXT NOT NULL UNIQUE,"
        "  category TEXT NOT NULL,"
        "  unit_cents INTEGER NOT NULL,"
        "  weight_g INTEGER NOT NULL"
        ");"
        "CREATE TABLE orders ("
        "  id INTEGER PRIMARY KEY,"
        "  user_id INTEGER NOT NULL REFERENCES users(id),"
        "  item_id INTEGER NOT NULL REFERENCES items(id),"
        "  qty INTEGER NOT NULL,"
        "  discount_bp INTEGER NOT NULL,"
        "  status TEXT NOT NULL,"
        "  created_day INTEGER NOT NULL"
        ");"
        "CREATE TABLE events ("
        "  id INTEGER PRIMARY KEY,"
        "  parent_id INTEGER,"
        "  user_id INTEGER NOT NULL,"
        "  kind TEXT NOT NULL,"
        "  payload TEXT NOT NULL,"
        "  score INTEGER NOT NULL"
        ");"
    );

    static const char *kRegions[6] = {"us-east", "us-west", "eu-central", "ap-south", "ap-east", "sa-east"};
    static const char *kCats[8] = {"compute", "storage", "network", "sensor", "optics", "battery", "chassis", "audio"};
    static const char *kStatus[4] = {"paid", "shipped", "pending", "refunded"};
    static const char *kEventKinds[5] = {"click", "view", "cart", "checkout", "review"};

    const int n_users = 180 * scale;
    const int n_items = 90 * scale;
    const int n_orders = 1100 * scale;
    const int n_events = 750 * scale;

    uint64_t rng = 0x51a7e123456789abULL;
    sqlite3_stmt *st = NULL;
    char buf[96];

    exec_or_die(db, "BEGIN TRANSACTION;");

    /* Insert users */
    if (sqlite3_prepare_v2(db, "INSERT INTO users(id,name,region,tier,credit) VALUES(?,?,?,?,?);", -1, &st, NULL) != SQLITE_OK) return 5;
    for (int i = 1; i <= n_users; i++) {
        uint64_t r = splitmix64(&rng);
        snprintf(buf, sizeof(buf), "user_%05d_%04x", i, (unsigned)(r & 0xffff));
        sqlite3_bind_int(st, 1, i);
        sqlite3_bind_text(st, 2, buf, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(st, 3, kRegions[(r >> 16) % 6], -1, SQLITE_STATIC);
        sqlite3_bind_int(st, 4, (int)((r >> 24) % 4) + 1);
        sqlite3_bind_int(st, 5, (int)((r >> 32) % 500000) + 1000);
        if (sqlite3_step(st) != SQLITE_DONE) return 6;
        sqlite3_reset(st);
    }
    sqlite3_finalize(st);

    /* Insert items */
    if (sqlite3_prepare_v2(db, "INSERT INTO items(id,sku,category,unit_cents,weight_g) VALUES(?,?,?,?,?);", -1, &st, NULL) != SQLITE_OK) return 7;
    for (int i = 1; i <= n_items; i++) {
        uint64_t r = splitmix64(&rng);
        snprintf(buf, sizeof(buf), "SKU-%04d-%03u", i, (unsigned)(r & 0x3ff));
        sqlite3_bind_int(st, 1, i);
        sqlite3_bind_text(st, 2, buf, -1, SQLITE_TRANSIENT);
        sqlite3_bind_text(st, 3, kCats[(r >> 12) % 8], -1, SQLITE_STATIC);
        sqlite3_bind_int(st, 4, (int)((r >> 20) % 25000) + 199);
        sqlite3_bind_int(st, 5, (int)((r >> 36) % 4500) + 25);
        if (sqlite3_step(st) != SQLITE_DONE) return 8;
        sqlite3_reset(st);
    }
    sqlite3_finalize(st);

    /* Insert orders */
    if (sqlite3_prepare_v2(db, "INSERT INTO orders(id,user_id,item_id,qty,discount_bp,status,created_day) VALUES(?,?,?,?,?,?,?);", -1, &st, NULL) != SQLITE_OK) return 9;
    for (int i = 1; i <= n_orders; i++) {
        uint64_t r = splitmix64(&rng);
        int uid = (int)(r % (uint64_t)n_users) + 1;
        int iid = (int)((r >> 16) % (uint64_t)n_items) + 1;
        int qty = (int)((r >> 32) % 12) + 1;
        int disc = (int)((r >> 40) % 2000);
        int st_idx = (int)((r >> 52) % 4);
        int day = (int)((r >> 56) % 90) + 1;
        sqlite3_bind_int(st, 1, i);
        sqlite3_bind_int(st, 2, uid);
        sqlite3_bind_int(st, 3, iid);
        sqlite3_bind_int(st, 4, qty);
        sqlite3_bind_int(st, 5, disc);
        sqlite3_bind_text(st, 6, kStatus[st_idx], -1, SQLITE_STATIC);
        sqlite3_bind_int(st, 7, day);
        if (sqlite3_step(st) != SQLITE_DONE) return 10;
        sqlite3_reset(st);
    }
    sqlite3_finalize(st);

    /* Insert hierarchical events (tree for WITH RECURSIVE) */
    if (sqlite3_prepare_v2(db, "INSERT INTO events(id,parent_id,user_id,kind,payload,score) VALUES(?,?,?,?,?,?);", -1, &st, NULL) != SQLITE_OK) return 11;
    for (int i = 1; i <= n_events; i++) {
        uint64_t r = splitmix64(&rng);
        int uid = (int)(r % (uint64_t)n_users) + 1;
        snprintf(buf, sizeof(buf), "k=%s;v=%08x;d=%u", kEventKinds[(r >> 10) % 5], (unsigned)(r >> 20), (unsigned)(i % 37));
        sqlite3_bind_int(st, 1, i);
        if (i <= 24) {
            sqlite3_bind_null(st, 2);
        } else {
            /* Deterministic DAG/tree parent strictly < i to prevent cycles */
            int pid = (i > 48) ? (i - 1 - (int)((r >> 14) % 24)) : (int)((r >> 14) % 24) + 1;
            sqlite3_bind_int(st, 2, pid);
        }
        sqlite3_bind_int(st, 3, uid);
        sqlite3_bind_text(st, 4, kEventKinds[(r >> 10) % 5], -1, SQLITE_STATIC);
        sqlite3_bind_text(st, 5, buf, -1, SQLITE_TRANSIENT);
        sqlite3_bind_int(st, 6, (int)((r >> 44) % 1000) - 200);
        if (sqlite3_step(st) != SQLITE_DONE) return 12;
        sqlite3_reset(st);
    }
    sqlite3_finalize(st);

    exec_or_die(db, "COMMIT;");

    /* Build secondary B-tree indexes */
    exec_or_die(db,
        "CREATE INDEX idx_users_region_tier ON users(region, tier);"
        "CREATE INDEX idx_orders_user ON orders(user_id, status);"
        "CREATE INDEX idx_orders_item_day ON orders(item_id, created_day);"
        "CREATE INDEX idx_events_parent ON events(parent_id);"
        "CREATE INDEX idx_events_user_kind ON events(user_id, kind);"
        "ANALYZE;"
    );

    uint64_t h = fnv_init();
    int rows = 0;

    /* Q1: Multi-table JOIN + GROUP BY + HAVING + ORDER BY */
    h = hash_query(db,
        "SELECT u.region, i.category, COUNT(*) AS cnt, "
        "       SUM(o.qty * i.unit_cents * (10000 - o.discount_bp) / 10000) AS net_cents, "
        "       AVG(o.qty * 1.0) AS avg_qty "
        "FROM orders o "
        "JOIN users u ON u.id = o.user_id "
        "JOIN items i ON i.id = o.item_id "
        "WHERE o.status IN ('paid', 'shipped') "
        "GROUP BY u.region, i.category "
        "HAVING cnt >= 3 "
        "ORDER BY net_cents DESC, u.region ASC, i.category ASC;",
        h, &rows);
    if (rows < 10) return 13;

    /* Q2: Correlated subquery + top spenders per tier */
    h = hash_query(db,
        "SELECT u.id, u.name, u.tier, SUM(o.qty * i.unit_cents) AS gross, "
        "       (SELECT COUNT(*) FROM events e WHERE e.user_id = u.id AND e.score > 0) AS pos_ev "
        "FROM users u "
        "JOIN orders o ON o.user_id = u.id "
        "JOIN items i ON i.id = o.item_id "
        "WHERE o.created_day BETWEEN 10 AND 75 "
        "GROUP BY u.id "
        "ORDER BY gross DESC, u.id ASC "
        "LIMIT 40;",
        h, &rows);
    if (rows == 0) return 14;

    /* Q3: Recursive CTE walking event ancestry trees */
    h = hash_query(db,
        "WITH RECURSIVE tree(id, root_id, depth, acc_score) AS ("
        "  SELECT id, id, 0, score FROM events WHERE parent_id IS NULL "
        "  UNION ALL "
        "  SELECT e.id, t.root_id, t.depth + 1, t.acc_score + e.score "
        "  FROM events e JOIN tree t ON e.parent_id = t.id "
        "  WHERE t.depth < 12"
        ") "
        "SELECT root_id, MAX(depth) AS max_d, COUNT(*) AS nodes, SUM(acc_score) AS total_s "
        "FROM tree GROUP BY root_id ORDER BY root_id ASC;",
        h, &rows);
    if (rows < 10) return 15;

    /* Q4: Transaction rollback test + committed updates/deletes */
    exec_or_die(db,
        "BEGIN;"
        "UPDATE orders SET status = 'refunded', discount_bp = 5000 WHERE created_day <= 30;"
        "DELETE FROM events WHERE score < 100;"
        "ROLLBACK;"
    );

    exec_or_die(db,
        "BEGIN;"
        "UPDATE orders SET status = 'shipped' WHERE status = 'pending' AND created_day <= 45;"
        "UPDATE users SET credit = credit + 2500 WHERE tier >= 3 AND region LIKE 'us-%';"
        "DELETE FROM orders WHERE status = 'refunded' AND (id % 5) = 0;"
        "COMMIT;"
    );

    /* Q5: Post-mutation verification + window function + LIKE filter */
    h = hash_query(db,
        "SELECT region, tier, cnt, total_credit, "
        "       SUM(total_credit) OVER (PARTITION BY region ORDER BY tier) AS running_credit "
        "FROM ("
        "  SELECT u.region, u.tier, COUNT(*) AS cnt, SUM(u.credit) AS total_credit "
        "  FROM users u "
        "  WHERE u.name LIKE 'user_%' "
        "  GROUP BY u.region, u.tier"
        ") ORDER BY region ASC, tier ASC;",
        h, &rows);
    if (rows == 0) return 16;

    /* Q6: Remaining order + event summary */
    h = hash_query(db,
        "SELECT o.status, COUNT(*), MIN(o.qty), MAX(o.qty), SUM(o.qty * i.weight_g) "
        "FROM orders o JOIN items i ON i.id = o.item_id "
        "GROUP BY o.status ORDER BY o.status ASC;",
        h, &rows);

    h = hash_query(db,
        "SELECT kind, COUNT(*), SUM(score) FROM events WHERE payload LIKE '%k=%' GROUP BY kind ORDER BY kind ASC;",
        h, &rows);

    /* Quick integrity check on B-trees */
    h = hash_query(db, "PRAGMA integrity_check;", h, &rows);

    sqlite3_close(db);
    sqlite3_shutdown();

    print_ok("e2e_sqlite", h);
    return 0;
}
