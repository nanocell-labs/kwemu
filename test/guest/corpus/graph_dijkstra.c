// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Sparse graph Dijkstra shortest paths + BFS + Tarjan SCC + Union-Find Kruskal MST. */
#include "corpus_common.h"
#include <string.h>

typedef struct {
    int to;
    uint32_t w;
    int next;
} Edge;

typedef struct {
    int u, v;
    uint32_t w;
} UEdge;

typedef struct {
    int V;
    int E;
    int *head;
    Edge *edges;
} Graph;

/* Binary min-heap for Dijkstra */
typedef struct {
    int node;
    uint64_t dist;
} HItem;

typedef struct {
    HItem *arr;
    int size;
} PQ;

static void pq_push(PQ *q, int node, uint64_t dist) {
    int i = q->size++;
    q->arr[i] = (HItem){ node, dist };
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (q->arr[i].dist < q->arr[p].dist) {
            HItem t = q->arr[i]; q->arr[i] = q->arr[p]; q->arr[p] = t;
            i = p;
        } else break;
    }
}

static HItem pq_pop(PQ *q) {
    HItem top = q->arr[0];
    q->arr[0] = q->arr[--q->size];
    int i = 0;
    for (;;) {
        int l = i * 2 + 1, r = l + 1, b = i;
        if (l < q->size && q->arr[l].dist < q->arr[b].dist) b = l;
        if (r < q->size && q->arr[r].dist < q->arr[b].dist) b = r;
        if (b == i) break;
        HItem t = q->arr[i]; q->arr[i] = q->arr[b]; q->arr[b] = t;
        i = b;
    }
    return top;
}

static uint64_t run_dijkstra(const Graph *g, int src, uint64_t *dist, HItem *heap_buf) {
    const uint64_t INF = ~0ULL >> 2;
    for (int i = 0; i < g->V; i++) dist[i] = INF;
    dist[src] = 0;
    PQ q = { heap_buf, 0 };
    pq_push(&q, src, 0);
    while (q.size > 0) {
        HItem it = pq_pop(&q);
        if (it.dist != dist[it.node]) continue;
        for (int e = g->head[it.node]; e >= 0; e = g->edges[e].next) {
            int v = g->edges[e].to;
            uint64_t nd = it.dist + g->edges[e].w;
            if (nd < dist[v]) {
                dist[v] = nd;
                pq_push(&q, v, nd);
            }
        }
    }
    uint64_t sum = 0;
    for (int i = 0; i < g->V; i++) {
        if (dist[i] < INF) sum += dist[i] ^ (uint64_t)i;
    }
    return sum;
}

static uint64_t run_bfs(const Graph *g, int src, int *hops, int *queue) {
    for (int i = 0; i < g->V; i++) hops[i] = -1;
    int qh = 0, qt = 0;
    hops[src] = 0;
    queue[qt++] = src;
    while (qh < qt) {
        int u = queue[qh++];
        for (int e = g->head[u]; e >= 0; e = g->edges[e].next) {
            int v = g->edges[e].to;
            if (hops[v] < 0) {
                hops[v] = hops[u] + 1;
                queue[qt++] = v;
            }
        }
    }
    uint64_t h = fnv_init();
    for (int i = 0; i < g->V; i++) h = fnv_u64(h, (uint64_t)(hops[i] + 2));
    return h;
}

/* Iterative-safe recursive Tarjan SCC */
typedef struct {
    const Graph *g;
    int *dfn, *low, *st, *comp;
    uint8_t *instack;
    int top, timer, scc_cnt;
} Tarjan;

static void tarjan_dfs(Tarjan *t, int u) {
    t->dfn[u] = t->low[u] = ++t->timer;
    t->st[t->top++] = u;
    t->instack[u] = 1;
    for (int e = t->g->head[u]; e >= 0; e = t->g->edges[e].next) {
        int v = t->g->edges[e].to;
        if (!t->dfn[v]) {
            tarjan_dfs(t, v);
            if (t->low[v] < t->low[u]) t->low[u] = t->low[v];
        } else if (t->instack[v]) {
            if (t->dfn[v] < t->low[u]) t->low[u] = t->dfn[v];
        }
    }
    if (t->low[u] == t->dfn[u]) {
        int cid = t->scc_cnt++;
        for (;;) {
            int x = t->st[--t->top];
            t->instack[x] = 0;
            t->comp[x] = cid;
            if (x == u) break;
        }
    }
}

/* Union-Find with path compression & rank */
static int uf_find(int *par, int x) {
    while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
    return x;
}

static int cmp_uedge(const void *pa, const void *pb) {
    const UEdge *a = (const UEdge *)pa, *b = (const UEdge *)pb;
    if (a->w != b->w) return (a->w < b->w) ? -1 : 1;
    if (a->u != b->u) return (a->u < b->u) ? -1 : 1;
    return (a->v < b->v) ? -1 : (a->v > b->v);
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const int V = 1500;
    const int E = V * 6;

    Graph g;
    g.V = V;
    g.head = (int *)malloc((size_t)V * sizeof(int));
    g.edges = (Edge *)malloc((size_t)E * sizeof(Edge));
    UEdge *uedges = (UEdge *)malloc((size_t)E * sizeof(UEdge));

    uint64_t *dist = (uint64_t *)malloc((size_t)V * sizeof(uint64_t));
    HItem *heap_buf = (HItem *)malloc((size_t)(E + V) * sizeof(HItem));
    int *hops = (int *)malloc((size_t)V * sizeof(int));
    int *queue = (int *)malloc((size_t)V * sizeof(int));
    int *dfn = (int *)malloc((size_t)V * sizeof(int));
    int *low = (int *)malloc((size_t)V * sizeof(int));
    int *st = (int *)malloc((size_t)V * sizeof(int));
    int *comp = (int *)malloc((size_t)V * sizeof(int));
    uint8_t *instack = (uint8_t *)malloc((size_t)V);
    int *par = (int *)malloc((size_t)V * sizeof(int));
    int *rnk = (int *)malloc((size_t)V * sizeof(int));

    uint64_t rng = 0x55aa112233445566ULL;
    uint64_t h = fnv_init();

    for (int r = 0; r < scale; r++) {
        for (int i = 0; i < V; i++) g.head[i] = -1;
        g.E = 0;
        for (int u = 0; u < V; u++) {
            for (int k = 0; k < 6; k++) {
                uint64_t x = splitmix64(&rng);
                int v = (k == 0) ? ((u + 1) % V) : (int)(x % (uint64_t)V);
                uint32_t w = 1U + (uint32_t)((x >> 16) % 1000U);
                int id = g.E++;
                g.edges[id] = (Edge){ v, w, g.head[u] };
                g.head[u] = id;
                uedges[id] = (UEdge){ u, v, w };
            }
        }

        /* Dijkstra from 4 sources + BFS reachability check */
        for (int s = 0; s < 4; s++) {
            int src = (r * 37 + s * 311) % V;
            uint64_t ds = run_dijkstra(&g, src, dist, heap_buf);
            uint64_t bh = run_bfs(&g, src, hops, queue);
            /* Verify reachability agreement between Dijkstra and BFS */
            const uint64_t INF = ~0ULL >> 2;
            for (int i = 0; i < V; i++) {
                if ((dist[i] < INF) != (hops[i] >= 0)) {
                    fprintf(stderr, "FAIL dijkstra/bfs reachability mismatch\n");
                    return 1;
                }
            }
            h = fnv_u64(h, ds);
            h = fnv_u64(h, bh);
        }

        /* Tarjan SCC */
        memset(dfn, 0, (size_t)V * sizeof(int));
        memset(instack, 0, (size_t)V);
        Tarjan tj = { &g, dfn, low, st, comp, instack, 0, 0, 0 };
        for (int i = 0; i < V; i++) if (!dfn[i]) tarjan_dfs(&tj, i);
        /* Because k==0 forms a full cycle u -> (u+1)%V, there must be exactly 1 SCC! */
        if (tj.scc_cnt != 1) {
            fprintf(stderr, "FAIL expected 1 SCC, got %d\n", tj.scc_cnt);
            return 1;
        }
        h = fnv_u64(h, (uint64_t)tj.scc_cnt);

        /* Kruskal MST via Union-Find */
        qsort(uedges, (size_t)g.E, sizeof(UEdge), cmp_uedge);
        for (int i = 0; i < V; i++) { par[i] = i; rnk[i] = 0; }
        uint64_t mst_weight = 0;
        int mst_edges = 0;
        for (int i = 0; i < g.E; i++) {
            int ru = uf_find(par, uedges[i].u);
            int rv = uf_find(par, uedges[i].v);
            if (ru != rv) {
                if (rnk[ru] < rnk[rv]) { int t = ru; ru = rv; rv = t; }
                par[rv] = ru;
                if (rnk[ru] == rnk[rv]) rnk[ru]++;
                mst_weight += uedges[i].w;
                if (++mst_edges == V - 1) break;
            }
        }
        if (mst_edges != V - 1) { fprintf(stderr, "FAIL MST incomplete\n"); return 1; }
        h = fnv_u64(h, mst_weight);
    }

    free(g.head); free(g.edges); free(uedges);
    free(dist); free(heap_buf); free(hops); free(queue);
    free(dfn); free(low); free(st); free(comp); free(instack);
    free(par); free(rnk);
    print_ok("graph_dijkstra", h);
    return 0;
}
