// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: Bitboard Chess Engine.
 * Exercises 64-bit bitboard manipulation (CTZ/POPCNT/shifts/masks), full legal move
 * generation (sliding rays, knights, kings, pawns, en passant, castling, promotions),
 * perft correctness check, iterative-deepening alpha-beta / PVS search with
 * quiescence search, MVV-LVA + killer move ordering, and Zobrist transposition table
 * across classic tactical & middlegame FEN positions.
 */
#include "e2e_common.h"

enum { PAWN = 0, KNIGHT, BISHOP, ROOK, QUEEN, KING, PIECE_NONE = 6 };
enum { WHITE = 0, BLACK = 1 };

typedef uint64_t BB;
/* Move encoding: from(6) | to(6)<<6 | promo(3)<<12 | flags(3)<<15 */
/* flags: 0=quiet, 1=cap, 2=ep, 3=castle, 4=promo, 5=promo_cap */
typedef uint32_t Move;
#define MK_MOVE(f,t,pr,fl) ((Move)((f) | ((t)<<6) | ((pr)<<12) | ((fl)<<15)))
#define MV_FROM(m) ((m) & 63u)
#define MV_TO(m)   (((m) >> 6) & 63u)
#define MV_PROM(m) (((m) >> 12) & 7u)
#define MV_FLAG(m) (((m) >> 15) & 7u)

typedef struct {
    BB bb[2][6];
    BB occ[2];
    BB all;
    uint8_t board[64]; /* color<<3 | piece, or 0xff */
    int side;
    uint8_t castle; /* 1=WK, 2=WQ, 4=BK, 8=BQ */
    int8_t ep;      /* -1 or 0..63 */
    uint64_t hash;
} Pos;

typedef struct {
    uint8_t cap_piece;
    uint8_t castle;
    int8_t ep;
    uint64_t hash;
} Undo;

static BB g_knight_att[64];
static BB g_king_att[64];
static BB g_pawn_att[2][64];
static uint64_t g_zob_psq[2][6][64];
static uint64_t g_zob_castle[16];
static uint64_t g_zob_ep[65];
static uint64_t g_zob_side;

#define TT_SIZE 65536
#define TT_MASK (TT_SIZE - 1)
typedef struct {
    uint64_t key;
    Move best;
    int16_t score;
    int8_t depth;
    uint8_t flag; /* 0=empty, 1=exact, 2=lower, 3=upper */
} TTEntry;
static TTEntry g_tt[TT_SIZE];

static Move g_killers[64][2];
static uint64_t g_nodes = 0;

static inline int lsb(BB b) { return __builtin_ctzll(b); }
static inline int popc(BB b) { return __builtin_popcountll(b); }

static void init_tables(void) {
    uint64_t rng = 0x98f107a2c3d4e5f6ULL;
    for (int c = 0; c < 2; c++)
        for (int p = 0; p < 6; p++)
            for (int sq = 0; sq < 64; sq++)
                g_zob_psq[c][p][sq] = splitmix64(&rng);
    for (int i = 0; i < 16; i++) g_zob_castle[i] = splitmix64(&rng);
    for (int i = 0; i < 65; i++) g_zob_ep[i] = splitmix64(&rng);
    g_zob_side = splitmix64(&rng);

    static const int kn_dr[8] = {-2,-2,-1,-1,1,1,2,2};
    static const int kn_df[8] = {-1,1,-2,2,-2,2,-1,1};
    for (int sq = 0; sq < 64; sq++) {
        int r = sq >> 3, f = sq & 7;
        BB ka = 0, ki = 0;
        for (int i = 0; i < 8; i++) {
            int nr = r + kn_dr[i], nf = f + kn_df[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) ka |= (1ULL << (nr * 8 + nf));
        }
        g_knight_att[sq] = ka;
        for (int dr = -1; dr <= 1; dr++) {
            for (int df = -1; df <= 1; df++) {
                if (!dr && !df) continue;
                int nr = r + dr, nf = f + df;
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) ki |= (1ULL << (nr * 8 + nf));
            }
        }
        g_king_att[sq] = ki;
        BB pw = 0, pb = 0;
        if (r < 7) {
            if (f > 0) pw |= (1ULL << ((r + 1) * 8 + f - 1));
            if (f < 7) pw |= (1ULL << ((r + 1) * 8 + f + 1));
        }
        if (r > 0) {
            if (f > 0) pb |= (1ULL << ((r - 1) * 8 + f - 1));
            if (f < 7) pb |= (1ULL << ((r - 1) * 8 + f + 1));
        }
        g_pawn_att[WHITE][sq] = pw;
        g_pawn_att[BLACK][sq] = pb;
    }
}

static BB rook_att(int sq, BB occ) {
    BB att = 0;
    int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1; nr < 8; nr++) { BB b = 1ULL << (nr*8+f); att |= b; if (occ & b) break; }
    for (int nr = r - 1; nr >= 0; nr--) { BB b = 1ULL << (nr*8+f); att |= b; if (occ & b) break; }
    for (int nf = f + 1; nf < 8; nf++) { BB b = 1ULL << (r*8+nf); att |= b; if (occ & b) break; }
    for (int nf = f - 1; nf >= 0; nf--) { BB b = 1ULL << (r*8+nf); att |= b; if (occ & b) break; }
    return att;
}

static BB bishop_att(int sq, BB occ) {
    BB att = 0;
    int r = sq >> 3, f = sq & 7;
    for (int nr=r+1, nf=f+1; nr<8 && nf<8; nr++, nf++) { BB b = 1ULL<<(nr*8+nf); att|=b; if (occ&b) break; }
    for (int nr=r+1, nf=f-1; nr<8 && nf>=0; nr++, nf--) { BB b = 1ULL<<(nr*8+nf); att|=b; if (occ&b) break; }
    for (int nr=r-1, nf=f+1; nr>=0 && nf<8; nr--, nf++) { BB b = 1ULL<<(nr*8+nf); att|=b; if (occ&b) break; }
    for (int nr=r-1, nf=f-1; nr>=0 && nf>=0; nr--, nf--) { BB b = 1ULL<<(nr*8+nf); att|=b; if (occ&b) break; }
    return att;
}

static int is_attacked(const Pos *p, int sq, int by) {
    if (g_pawn_att[by ^ 1][sq] & p->bb[by][PAWN]) return 1;
    if (g_knight_att[sq] & p->bb[by][KNIGHT]) return 1;
    if (g_king_att[sq] & p->bb[by][KING]) return 1;
    BB rq = p->bb[by][ROOK] | p->bb[by][QUEEN];
    if (rq && (rook_att(sq, p->all) & rq)) return 1;
    BB bq = p->bb[by][BISHOP] | p->bb[by][QUEEN];
    if (bq && (bishop_att(sq, p->all) & bq)) return 1;
    return 0;
}

static void pos_parse_fen(Pos *p, const char *fen) {
    memset(p, 0, sizeof(*p));
    memset(p->board, 0xff, sizeof(p->board));
    p->ep = -1;
    int r = 7, f = 0;
    const char *s = fen;
    while (*s && *s != ' ') {
        if (*s == '/') { r--; f = 0; }
        else if (*s >= '1' && *s <= '8') { f += (*s - '0'); }
        else {
            int c = (*s >= 'a') ? BLACK : WHITE;
            char ch = (*s >= 'a') ? (char)(*s - 'a' + 'A') : *s;
            int pc = PAWN;
            if (ch == 'N') pc = KNIGHT;
            else if (ch == 'B') pc = BISHOP;
            else if (ch == 'R') pc = ROOK;
            else if (ch == 'Q') pc = QUEEN;
            else if (ch == 'K') pc = KING;
            int sq = r * 8 + f;
            p->bb[c][pc] |= (1ULL << sq);
            p->occ[c] |= (1ULL << sq);
            p->board[sq] = (uint8_t)((c << 3) | pc);
            p->hash ^= g_zob_psq[c][pc][sq];
            f++;
        }
        s++;
    }
    p->all = p->occ[0] | p->occ[1];
    if (*s == ' ') s++;
    p->side = (*s == 'b') ? BLACK : WHITE;
    if (p->side == BLACK) p->hash ^= g_zob_side;
    while (*s && *s != ' ') s++;
    if (*s == ' ') s++;
    while (*s && *s != ' ') {
        if (*s == 'K') p->castle |= 1;
        else if (*s == 'Q') p->castle |= 2;
        else if (*s == 'k') p->castle |= 4;
        else if (*s == 'q') p->castle |= 8;
        s++;
    }
    p->hash ^= g_zob_castle[p->castle];
    if (*s == ' ') s++;
    if (*s >= 'a' && *s <= 'h' && s[1] >= '1' && s[1] <= '8') {
        p->ep = (int8_t)((s[1] - '1') * 8 + (*s - 'a'));
    }
    p->hash ^= g_zob_ep[p->ep + 1];
}

static const uint8_t kCastleMask[64] = {
    13,15,15,15,12,15,15,14, 15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
    15,15,15,15,15,15,15,15,  7,15,15,15, 3,15,15,11
};

static inline void put_piece(Pos *p, int c, int pc, int sq) {
    BB b = 1ULL << sq;
    p->bb[c][pc] |= b; p->occ[c] |= b; p->all |= b;
    p->board[sq] = (uint8_t)((c << 3) | pc);
    p->hash ^= g_zob_psq[c][pc][sq];
}
static inline void rem_piece(Pos *p, int c, int pc, int sq) {
    BB b = 1ULL << sq;
    p->bb[c][pc] &= ~b; p->occ[c] &= ~b; p->all &= ~b;
    p->board[sq] = 0xff;
    p->hash ^= g_zob_psq[c][pc][sq];
}

static int make_move(Pos *p, Move m, Undo *u) {
    int us = p->side, them = us ^ 1;
    int from = (int)MV_FROM(m), to = (int)MV_TO(m), fl = (int)MV_FLAG(m);
    int pc = p->board[from] & 7;
    u->castle = p->castle;
    u->ep = p->ep;
    u->hash = p->hash;
    u->cap_piece = PIECE_NONE;

    p->hash ^= g_zob_castle[p->castle];
    p->hash ^= g_zob_ep[p->ep + 1];
    p->ep = -1;

    if (fl == 1 || fl == 5) {
        u->cap_piece = p->board[to] & 7;
        rem_piece(p, them, u->cap_piece, to);
    } else if (fl == 2) {
        int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
        u->cap_piece = PAWN;
        rem_piece(p, them, PAWN, cap_sq);
    }

    rem_piece(p, us, pc, from);
    int place = (fl == 4 || fl == 5) ? (int)MV_PROM(m) : pc;
    put_piece(p, us, place, to);

    if (fl == 3) {
        if (to == 6) { rem_piece(p, WHITE, ROOK, 7); put_piece(p, WHITE, ROOK, 5); }
        else if (to == 2) { rem_piece(p, WHITE, ROOK, 0); put_piece(p, WHITE, ROOK, 3); }
        else if (to == 62) { rem_piece(p, BLACK, ROOK, 63); put_piece(p, BLACK, ROOK, 61); }
        else if (to == 58) { rem_piece(p, BLACK, ROOK, 56); put_piece(p, BLACK, ROOK, 59); }
    } else if (pc == PAWN && ((from ^ to) == 16)) {
        p->ep = (int8_t)((from + to) >> 1);
    }

    p->castle &= kCastleMask[from] & kCastleMask[to];
    p->hash ^= g_zob_castle[p->castle];
    p->hash ^= g_zob_ep[p->ep + 1];
    p->side = them;
    p->hash ^= g_zob_side;

    int ksq = lsb(p->bb[us][KING]);
    if (is_attacked(p, ksq, them)) {
        /* Unmake illegal move */
        p->side = us;
        rem_piece(p, us, place, to);
        put_piece(p, us, pc, from);
        if (fl == 1 || fl == 5) put_piece(p, them, u->cap_piece, to);
        else if (fl == 2) put_piece(p, them, PAWN, (us == WHITE) ? (to - 8) : (to + 8));
        else if (fl == 3) {
            if (to == 6) { rem_piece(p, WHITE, ROOK, 5); put_piece(p, WHITE, ROOK, 7); }
            else if (to == 2) { rem_piece(p, WHITE, ROOK, 3); put_piece(p, WHITE, ROOK, 0); }
            else if (to == 62) { rem_piece(p, BLACK, ROOK, 61); put_piece(p, BLACK, ROOK, 63); }
            else if (to == 58) { rem_piece(p, BLACK, ROOK, 59); put_piece(p, BLACK, ROOK, 56); }
        }
        p->castle = u->castle;
        p->ep = u->ep;
        p->hash = u->hash;
        return 0;
    }
    return 1;
}

static void unmake_move(Pos *p, Move m, const Undo *u) {
    int them = p->side, us = them ^ 1;
    int from = (int)MV_FROM(m), to = (int)MV_TO(m), fl = (int)MV_FLAG(m);
    int place = p->board[to] & 7;
    int pc = (fl == 4 || fl == 5) ? PAWN : place;
    p->side = us;
    rem_piece(p, us, place, to);
    put_piece(p, us, pc, from);
    if (fl == 1 || fl == 5) put_piece(p, them, u->cap_piece, to);
    else if (fl == 2) put_piece(p, them, PAWN, (us == WHITE) ? (to - 8) : (to + 8));
    else if (fl == 3) {
        if (to == 6) { rem_piece(p, WHITE, ROOK, 5); put_piece(p, WHITE, ROOK, 7); }
        else if (to == 2) { rem_piece(p, WHITE, ROOK, 3); put_piece(p, WHITE, ROOK, 0); }
        else if (to == 62) { rem_piece(p, BLACK, ROOK, 61); put_piece(p, BLACK, ROOK, 63); }
        else if (to == 58) { rem_piece(p, BLACK, ROOK, 59); put_piece(p, BLACK, ROOK, 56); }
    }
    p->castle = u->castle;
    p->ep = u->ep;
    p->hash = u->hash;
}

static int gen_moves(const Pos *p, Move *list, int caps_only) {
    int n = 0;
    int us = p->side, them = us ^ 1;
    BB enemy = p->occ[them], empty = ~p->all;

    /* Pawns */
    BB pawns = p->bb[us][PAWN];
    while (pawns) {
        int sq = lsb(pawns); pawns &= pawns - 1;
        int r = sq >> 3;
        int dir = (us == WHITE) ? 8 : -8;
        int promo_r = (us == WHITE) ? 6 : 1;
        int start_r = (us == WHITE) ? 1 : 6;
        if (!caps_only) {
            int to = sq + dir;
            if (empty & (1ULL << to)) {
                if (r == promo_r) {
                    list[n++] = MK_MOVE(sq, to, QUEEN, 4);
                    list[n++] = MK_MOVE(sq, to, ROOK, 4);
                    list[n++] = MK_MOVE(sq, to, BISHOP, 4);
                    list[n++] = MK_MOVE(sq, to, KNIGHT, 4);
                } else {
                    list[n++] = MK_MOVE(sq, to, 0, 0);
                    if (r == start_r && (empty & (1ULL << (to + dir))))
                        list[n++] = MK_MOVE(sq, to + dir, 0, 0);
                }
            }
        }
        BB caps = g_pawn_att[us][sq] & enemy;
        while (caps) {
            int to = lsb(caps); caps &= caps - 1;
            if (r == promo_r) {
                list[n++] = MK_MOVE(sq, to, QUEEN, 5);
                list[n++] = MK_MOVE(sq, to, ROOK, 5);
                list[n++] = MK_MOVE(sq, to, BISHOP, 5);
                list[n++] = MK_MOVE(sq, to, KNIGHT, 5);
            } else {
                list[n++] = MK_MOVE(sq, to, 0, 1);
            }
        }
        if (p->ep >= 0 && (g_pawn_att[us][sq] & (1ULL << p->ep))) {
            list[n++] = MK_MOVE(sq, p->ep, 0, 2);
        }
    }

    /* Knights, Bishops, Rooks, Queens, King */
    for (int pc = KNIGHT; pc <= KING; pc++) {
        BB b = p->bb[us][pc];
        while (b) {
            int sq = lsb(b); b &= b - 1;
            BB att = 0;
            if (pc == KNIGHT) att = g_knight_att[sq];
            else if (pc == BISHOP) att = bishop_att(sq, p->all);
            else if (pc == ROOK) att = rook_att(sq, p->all);
            else if (pc == QUEEN) att = bishop_att(sq, p->all) | rook_att(sq, p->all);
            else att = g_king_att[sq];
            att &= ~p->occ[us];
            BB caps = att & enemy;
            while (caps) { int to = lsb(caps); caps &= caps - 1; list[n++] = MK_MOVE(sq, to, 0, 1); }
            if (!caps_only) {
                BB quiets = att & empty;
                while (quiets) { int to = lsb(quiets); quiets &= quiets - 1; list[n++] = MK_MOVE(sq, to, 0, 0); }
            }
        }
    }

    /* Castling */
    if (!caps_only) {
        if (us == WHITE) {
            if ((p->castle & 1) && !(p->all & 0x60ULL) &&
                !is_attacked(p, 4, BLACK) && !is_attacked(p, 5, BLACK) && !is_attacked(p, 6, BLACK))
                list[n++] = MK_MOVE(4, 6, 0, 3);
            if ((p->castle & 2) && !(p->all & 0x0eULL) &&
                !is_attacked(p, 4, BLACK) && !is_attacked(p, 3, BLACK) && !is_attacked(p, 2, BLACK))
                list[n++] = MK_MOVE(4, 2, 0, 3);
        } else {
            if ((p->castle & 4) && !(p->all & (0x60ULL << 56)) &&
                !is_attacked(p, 60, WHITE) && !is_attacked(p, 61, WHITE) && !is_attacked(p, 62, WHITE))
                list[n++] = MK_MOVE(60, 62, 0, 3);
            if ((p->castle & 8) && !(p->all & (0x0eULL << 56)) &&
                !is_attacked(p, 60, WHITE) && !is_attacked(p, 59, WHITE) && !is_attacked(p, 58, WHITE))
                list[n++] = MK_MOVE(60, 58, 0, 3);
        }
    }
    return n;
}

static uint64_t perft(Pos *p, int depth) {
    if (depth == 0) return 1;
    Move list[256];
    int n = gen_moves(p, list, 0);
    uint64_t nodes = 0;
    for (int i = 0; i < n; i++) {
        Undo u;
        if (make_move(p, list[i], &u)) {
            nodes += perft(p, depth - 1);
            unmake_move(p, list[i], &u);
        }
    }
    return nodes;
}

static const int kMat[6] = { 100, 320, 330, 500, 900, 20000 };
static const int kPstCenter[64] = {
     0, 2, 4, 6, 6, 4, 2, 0,   2, 6,10,12,12,10, 6, 2,
     4,10,16,20,20,16,10, 4,   6,12,20,26,26,20,12, 6,
     6,12,20,26,26,20,12, 6,   4,10,16,20,20,16,10, 4,
     2, 6,10,12,12,10, 6, 2,   0, 2, 4, 6, 6, 4, 2, 0
};

static int eval_pos(const Pos *p) {
    int score = 0;
    for (int pc = 0; pc < 5; pc++) {
        score += (popc(p->bb[WHITE][pc]) - popc(p->bb[BLACK][pc])) * kMat[pc];
        BB w = p->bb[WHITE][pc];
        while (w) { int sq = lsb(w); w &= w - 1; score += kPstCenter[sq] + (pc == PAWN ? (sq >> 3) * 6 : 0); }
        BB b = p->bb[BLACK][pc];
        while (b) { int sq = lsb(b); b &= b - 1; score -= kPstCenter[sq] + (pc == PAWN ? (7 - (sq >> 3)) * 6 : 0); }
    }
    return (p->side == WHITE) ? score : -score;
}

static int score_move(const Pos *p, Move m, Move tt_move, int ply) {
    if (m == tt_move) return 1000000;
    int fl = (int)MV_FLAG(m);
    if (fl == 1 || fl == 5 || fl == 2) {
        int vic = (fl == 2) ? PAWN : (p->board[MV_TO(m)] & 7);
        int att = p->board[MV_FROM(m)] & 7;
        return 500000 + vic * 16 - att;
    }
    if (fl == 4) return 400000 + (int)MV_PROM(m);
    if (ply < 64) {
        if (m == g_killers[ply][0]) return 300000;
        if (m == g_killers[ply][1]) return 290000;
    }
    return kPstCenter[MV_TO(m)];
}

static void pick_next(Move *list, int *scores, int i, int n) {
    int best = i;
    for (int j = i + 1; j < n; j++) if (scores[j] > scores[best]) best = j;
    if (best != i) {
        Move tm = list[i]; list[i] = list[best]; list[best] = tm;
        int ts = scores[i]; scores[i] = scores[best]; scores[best] = ts;
    }
}

static int qsearch(Pos *p, int alpha, int beta, int ply) {
    g_nodes++;
    int stand = eval_pos(p);
    if (stand >= beta) return beta;
    if (stand > alpha) alpha = stand;
    if (ply >= 60) return alpha;

    Move list[128];
    int scores[128];
    int n = gen_moves(p, list, 1);
    for (int i = 0; i < n; i++) scores[i] = score_move(p, list[i], 0, ply);
    for (int i = 0; i < n; i++) {
        pick_next(list, scores, i, n);
        Undo u;
        if (!make_move(p, list[i], &u)) continue;
        int sc = -qsearch(p, -beta, -alpha, ply + 1);
        unmake_move(p, list[i], &u);
        if (sc >= beta) return beta;
        if (sc > alpha) alpha = sc;
    }
    return alpha;
}

static int alphabeta(Pos *p, int depth, int alpha, int beta, int ply) {
    if (depth <= 0) return qsearch(p, alpha, beta, ply);
    g_nodes++;

    int orig_alpha = alpha;
    TTEntry *tte = &g_tt[p->hash & TT_MASK];
    Move tt_move = 0;
    if (tte->key == p->hash && tte->flag != 0) {
        tt_move = tte->best;
        if (tte->depth >= depth && ply > 0) {
            if (tte->flag == 1) return tte->score;
            if (tte->flag == 2 && tte->score >= beta) return tte->score;
            if (tte->flag == 3 && tte->score <= alpha) return tte->score;
        }
    }

    Move list[256];
    int scores[256];
    int n = gen_moves(p, list, 0);
    for (int i = 0; i < n; i++) scores[i] = score_move(p, list[i], tt_move, ply);

    int legal = 0;
    int best_sc = -30000;
    Move best_m = 0;

    for (int i = 0; i < n; i++) {
        pick_next(list, scores, i, n);
        Move m = list[i];
        Undo u;
        if (!make_move(p, m, &u)) continue;
        legal++;
        int sc;
        if (legal == 1) {
            sc = -alphabeta(p, depth - 1, -beta, -alpha, ply + 1);
        } else {
            /* PVS zero-window probe */
            sc = -alphabeta(p, depth - 1, -alpha - 1, -alpha, ply + 1);
            if (sc > alpha && sc < beta)
                sc = -alphabeta(p, depth - 1, -beta, -alpha, ply + 1);
        }
        unmake_move(p, m, &u);
        if (sc > best_sc) {
            best_sc = sc;
            best_m = m;
            if (sc > alpha) {
                alpha = sc;
                if (alpha >= beta) {
                    if (MV_FLAG(m) == 0 && ply < 64) {
                        g_killers[ply][1] = g_killers[ply][0];
                        g_killers[ply][0] = m;
                    }
                    break;
                }
            }
        }
    }
    if (legal == 0) {
        int ksq = lsb(p->bb[p->side][KING]);
        return is_attacked(p, ksq, p->side ^ 1) ? (-29000 + ply) : 0;
    }

    tte->key = p->hash;
    tte->best = best_m;
    tte->score = (int16_t)best_sc;
    tte->depth = (int8_t)depth;
    tte->flag = (best_sc <= orig_alpha) ? 3 : (best_sc >= beta ? 2 : 1);
    return best_sc;
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    init_tables();

    /* Perft correctness check on starting position (perft(3) == 8902) & Kiwipete (perft(2) == 2039) */
    Pos pos;
    pos_parse_fen(&pos, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    uint64_t p3 = perft(&pos, 3);
    if (p3 != 8902) {
        fprintf(stderr, "e2e_chess: startpos perft(3) = %llu (want 8902)\n", (unsigned long long)p3);
        return 10;
    }
    pos_parse_fen(&pos, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    uint64_t kp2 = perft(&pos, 2);
    if (kp2 != 2039) {
        fprintf(stderr, "e2e_chess: kiwipete perft(2) = %llu (want 2039)\n", (unsigned long long)kp2);
        return 11;
    }

    static const char *kFens[4] = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bqk2r/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 6",
        "r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9",
        "2r3k1/1q1nbppp/r3p3/3pP3/pPpP4/P1Q2N2/2RN1PPP/2R4K b - b3 0 23"
    };

    /* Scale controls search depth & iterations:
     * scale=1 -> depth 3 across all 4 positions (fast verify ~30-50M insns)
     * scale=2 -> depth 4 across all 4 positions (~260M insns)
     * scale>=3 -> depth 4 repeated (scale-1) times (~520M+ insns) */
    int max_depth = (scale == 1) ? 3 : 4;
    int reps = (scale >= 3) ? (scale - 1) : 1;

    uint64_t h = fnv_init();
    h = fnv_u64(h, p3);
    h = fnv_u64(h, kp2);

    for (int rep = 0; rep < reps; rep++) {
        memset(g_tt, 0, sizeof(g_tt));
        memset(g_killers, 0, sizeof(g_killers));
        g_nodes = 0;
        for (int i = 0; i < 4; i++) {
            pos_parse_fen(&pos, kFens[i]);
            int sc = 0;
            for (int d = 1; d <= max_depth; d++) {
                sc = alphabeta(&pos, d, -30000, 30000, 0);
            }
            Move bm = g_tt[pos.hash & TT_MASK].best;
            h = fnv_i64(h, sc);
            h = fnv_u64(h, bm);
        }
        h = fnv_u64(h, g_nodes);
    }

    print_ok("e2e_chess", h);
    return 0;
}
