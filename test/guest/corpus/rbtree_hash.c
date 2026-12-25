// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Pointer-heavy Red-Black tree + Robin Hood open-addressing hash map cross-checked. */
#include "corpus_common.h"
#include <string.h>

/* ---- Classic Red-Black Tree ---- */
enum { RB_BLACK = 0, RB_RED = 1 };

typedef struct RBNode {
    uint64_t key;
    uint64_t val;
    struct RBNode *left, *right, *parent;
    uint8_t color;
} RBNode;

typedef struct {
    RBNode *root;
    RBNode *nil;
    size_t count;
} RBTree;

static void rb_rot_left(RBTree *t, RBNode *x) {
    RBNode *y = x->right;
    x->right = y->left;
    if (y->left != t->nil) y->left->parent = x;
    y->parent = x->parent;
    if (x->parent == t->nil) t->root = y;
    else if (x == x->parent->left) x->parent->left = y;
    else x->parent->right = y;
    y->left = x;
    x->parent = y;
}

static void rb_rot_right(RBTree *t, RBNode *y) {
    RBNode *x = y->left;
    y->left = x->right;
    if (x->right != t->nil) x->right->parent = y;
    x->parent = y->parent;
    if (y->parent == t->nil) t->root = x;
    else if (y == y->parent->right) y->parent->right = x;
    else y->parent->left = x;
    x->right = y;
    y->parent = x;
}

static void rb_insert_fix(RBTree *t, RBNode *z) {
    while (z->parent->color == RB_RED) {
        if (z->parent == z->parent->parent->left) {
            RBNode *y = z->parent->parent->right;
            if (y->color == RB_RED) {
                z->parent->color = RB_BLACK;
                y->color = RB_BLACK;
                z->parent->parent->color = RB_RED;
                z = z->parent->parent;
            } else {
                if (z == z->parent->right) { z = z->parent; rb_rot_left(t, z); }
                z->parent->color = RB_BLACK;
                z->parent->parent->color = RB_RED;
                rb_rot_right(t, z->parent->parent);
            }
        } else {
            RBNode *y = z->parent->parent->left;
            if (y->color == RB_RED) {
                z->parent->color = RB_BLACK;
                y->color = RB_BLACK;
                z->parent->parent->color = RB_RED;
                z = z->parent->parent;
            } else {
                if (z == z->parent->left) { z = z->parent; rb_rot_right(t, z); }
                z->parent->color = RB_BLACK;
                z->parent->parent->color = RB_RED;
                rb_rot_left(t, z->parent->parent);
            }
        }
    }
    t->root->color = RB_BLACK;
}

static RBNode *rb_find(const RBTree *t, uint64_t key) {
    RBNode *x = t->root;
    while (x != t->nil) {
        if (key == x->key) return x;
        x = (key < x->key) ? x->left : x->right;
    }
    return NULL;
}

static void rb_put(RBTree *t, RBNode *pool, size_t *pool_idx, uint64_t key, uint64_t val) {
    RBNode *y = t->nil, *x = t->root;
    while (x != t->nil) {
        y = x;
        if (key == x->key) { x->val = val; return; }
        x = (key < x->key) ? x->left : x->right;
    }
    RBNode *z = &pool[(*pool_idx)++];
    z->key = key; z->val = val;
    z->parent = y; z->left = t->nil; z->right = t->nil; z->color = RB_RED;
    if (y == t->nil) t->root = z;
    else if (key < y->key) y->left = z;
    else y->right = z;
    t->count++;
    rb_insert_fix(t, z);
}

static void rb_transplant(RBTree *t, RBNode *u, RBNode *v) {
    if (u->parent == t->nil) t->root = v;
    else if (u == u->parent->left) u->parent->left = v;
    else u->parent->right = v;
    v->parent = u->parent;
}

static RBNode *rb_min(const RBTree *t, RBNode *x) {
    while (x->left != t->nil) x = x->left;
    return x;
}

static void rb_delete_fix(RBTree *t, RBNode *x) {
    while (x != t->root && x->color == RB_BLACK) {
        if (x == x->parent->left) {
            RBNode *w = x->parent->right;
            if (w->color == RB_RED) {
                w->color = RB_BLACK; x->parent->color = RB_RED;
                rb_rot_left(t, x->parent); w = x->parent->right;
            }
            if (w->left->color == RB_BLACK && w->right->color == RB_BLACK) {
                w->color = RB_RED; x = x->parent;
            } else {
                if (w->right->color == RB_BLACK) {
                    w->left->color = RB_BLACK; w->color = RB_RED;
                    rb_rot_right(t, w); w = x->parent->right;
                }
                w->color = x->parent->color;
                x->parent->color = RB_BLACK; w->right->color = RB_BLACK;
                rb_rot_left(t, x->parent); x = t->root;
            }
        } else {
            RBNode *w = x->parent->left;
            if (w->color == RB_RED) {
                w->color = RB_BLACK; x->parent->color = RB_RED;
                rb_rot_right(t, x->parent); w = x->parent->left;
            }
            if (w->right->color == RB_BLACK && w->left->color == RB_BLACK) {
                w->color = RB_RED; x = x->parent;
            } else {
                if (w->left->color == RB_BLACK) {
                    w->right->color = RB_BLACK; w->color = RB_RED;
                    rb_rot_left(t, w); w = x->parent->left;
                }
                w->color = x->parent->color;
                x->parent->color = RB_BLACK; w->left->color = RB_BLACK;
                rb_rot_right(t, x->parent); x = t->root;
            }
        }
    }
    x->color = RB_BLACK;
}

static int rb_delete(RBTree *t, uint64_t key) {
    RBNode *z = rb_find(t, key);
    if (!z) return 0;
    RBNode *y = z, *x;
    uint8_t y_orig_color = y->color;
    if (z->left == t->nil) {
        x = z->right; rb_transplant(t, z, z->right);
    } else if (z->right == t->nil) {
        x = z->left; rb_transplant(t, z, z->left);
    } else {
        y = rb_min(t, z->right);
        y_orig_color = y->color;
        x = y->right;
        if (y->parent == z) x->parent = y;
        else {
            rb_transplant(t, y, y->right);
            y->right = z->right; y->right->parent = y;
        }
        rb_transplant(t, z, y);
        y->left = z->left; y->left->parent = y;
        y->color = z->color;
    }
    if (y_orig_color == RB_BLACK) rb_delete_fix(t, x);
    t->count--;
    return 1;
}

static int rb_verify(const RBTree *t, const RBNode *x, uint64_t *h, size_t *visited) {
    if (x == t->nil) return 1;
    if (x->color == RB_RED && (x->left->color == RB_RED || x->right->color == RB_RED)) return -1;
    int lb = rb_verify(t, x->left, h, visited);
    if (lb < 0) return -1;
    *h = fnv_u64(*h, x->key ^ x->val);
    (*visited)++;
    int rb = rb_verify(t, x->right, h, visited);
    if (rb < 0 || lb != rb) return -1;
    return lb + (x->color == RB_BLACK ? 1 : 0);
}

/* ---- Robin Hood Open-Addressing Hash Map ---- */
typedef struct {
    uint64_t key;
    uint64_t val;
    uint32_t dist; /* 0 = empty, >=1 = psl+1 */
} RHSlot;

typedef struct {
    RHSlot *slots;
    size_t cap;
    size_t count;
} RHMap;

static inline size_t rh_hash(uint64_t k, size_t mask) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return (size_t)k & mask;
}

static void rh_init(RHMap *m, size_t cap) {
    m->cap = cap;
    m->count = 0;
    m->slots = (RHSlot *)calloc(cap, sizeof(RHSlot));
}

static void rh_put(RHMap *m, uint64_t key, uint64_t val) {
    size_t mask = m->cap - 1;
    size_t idx = rh_hash(key, mask);
    uint32_t dist = 1;
    for (;;) {
        if (m->slots[idx].dist == 0) {
            m->slots[idx] = (RHSlot){ key, val, dist };
            m->count++;
            return;
        }
        if (m->slots[idx].key == key) {
            m->slots[idx].val = val;
            return;
        }
        if (m->slots[idx].dist < dist) {
            RHSlot tmp = m->slots[idx];
            m->slots[idx] = (RHSlot){ key, val, dist };
            key = tmp.key; val = tmp.val; dist = tmp.dist;
        }
        idx = (idx + 1) & mask;
        dist++;
    }
}

static int rh_get(const RHMap *m, uint64_t key, uint64_t *val_out) {
    size_t mask = m->cap - 1;
    size_t idx = rh_hash(key, mask);
    uint32_t dist = 1;
    for (;;) {
        if (m->slots[idx].dist == 0 || m->slots[idx].dist < dist) return 0;
        if (m->slots[idx].key == key) { *val_out = m->slots[idx].val; return 1; }
        idx = (idx + 1) & mask;
        dist++;
    }
}

static int rh_del(RHMap *m, uint64_t key) {
    size_t mask = m->cap - 1;
    size_t idx = rh_hash(key, mask);
    uint32_t dist = 1;
    for (;;) {
        if (m->slots[idx].dist == 0 || m->slots[idx].dist < dist) return 0;
        if (m->slots[idx].key == key) {
            /* Backward-shift deletion */
            for (;;) {
                size_t nxt = (idx + 1) & mask;
                if (m->slots[nxt].dist <= 1) {
                    m->slots[idx].dist = 0;
                    break;
                }
                m->slots[idx] = m->slots[nxt];
                m->slots[idx].dist--;
                idx = nxt;
            }
            m->count--;
            return 1;
        }
        idx = (idx + 1) & mask;
        dist++;
    }
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const size_t OPS = 16000;
    RBNode *pool = (RBNode *)malloc((OPS + 4) * sizeof(RBNode));
    RHMap hm;
    rh_init(&hm, 32768);

    uint64_t rng = 0x13579bdf2468ace0ULL;
    uint64_t h = fnv_init();

    for (int r = 0; r < 2 * scale; r++) {
        RBNode nil_node = { 0, 0, NULL, NULL, NULL, RB_BLACK };
        nil_node.left = nil_node.right = nil_node.parent = &nil_node;
        RBTree rb = { &nil_node, &nil_node, 0 };
        size_t pool_idx = 0;
        memset(hm.slots, 0, hm.cap * sizeof(RHSlot));
        hm.count = 0;

        for (size_t i = 0; i < OPS; i++) {
            uint64_t x = splitmix64(&rng);
            uint64_t key = x & 0x3FFFULL; /* 16K keyspace -> high churn & collisions */
            uint64_t val = splitmix64(&rng);
            int op = (int)((x >> 16) % 10);
            if (op < 5) {
                rb_put(&rb, pool, &pool_idx, key, val);
                rh_put(&hm, key, val);
            } else if (op < 7) {
                int d1 = rb_delete(&rb, key);
                int d2 = rh_del(&hm, key);
                if (d1 != d2) { fprintf(stderr, "FAIL delete mismatch\n"); return 1; }
            } else {
                RBNode *rn = rb_find(&rb, key);
                uint64_t hv = 0;
                int found = rh_get(&hm, key, &hv);
                if ((rn != NULL) != found || (found && rn->val != hv)) {
                    fprintf(stderr, "FAIL lookup mismatch\n");
                    return 1;
                }
                if (found) h = fnv_u64(h, hv);
            }
        }

        if (rb.count != hm.count) {
            fprintf(stderr, "FAIL count mismatch rb=%zu hm=%zu\n", rb.count, hm.count);
            return 1;
        }
        size_t visited = 0;
        int bh = rb_verify(&rb, rb.root, &h, &visited);
        if (bh < 0 || visited != rb.count) {
            fprintf(stderr, "FAIL rb invariant bh=%d visited=%zu count=%zu\n", bh, visited, rb.count);
            return 1;
        }
        /* Cross-check every live hash map entry exists in RB tree */
        for (size_t i = 0; i < hm.cap; i++) {
            if (hm.slots[i].dist > 0) {
                RBNode *rn = rb_find(&rb, hm.slots[i].key);
                if (!rn || rn->val != hm.slots[i].val) {
                    fprintf(stderr, "FAIL final cross-check\n");
                    return 1;
                }
            }
        }
        h = fnv_u64(h, (uint64_t)bh);
    }

    free(pool);
    free(hm.slots);
    print_ok("rbtree_hash", h);
    return 0;
}
