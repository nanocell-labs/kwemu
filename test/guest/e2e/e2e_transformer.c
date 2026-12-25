// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/*
 * Real-world E2E workload: llama2.c-style Transformer autoregressive inference.
 * Exercises RMSNorm, Rotary Positional Embeddings (RoPE), Multi-Head Grouped-Query
 * Attention (GQA) with KV-cache, SwiGLU feed-forward network, and both FP32 and
 * symmetric Q8_0 int8-quantized matrix-vector products, generating deterministic
 * token sequences and hashing logits + tokens.
 */
#include "e2e_common.h"
#include <math.h>

#define TF_DIM        192
#define TF_HIDDEN     512
#define TF_LAYERS     4
#define TF_HEADS      6
#define TF_KV_HEADS   2
#define TF_HEAD_DIM   (TF_DIM / TF_HEADS)
#define TF_KV_DIM     (TF_KV_HEADS * TF_HEAD_DIM)
#define TF_VOCAB      512
#define TF_MAX_SEQ    128
#define Q8_GROUP      32

typedef struct {
    int8_t *q;
    float  *s;
    int rows;
    int cols;
} Q8Mat;

static void q8_quantize_mat(Q8Mat *m, const float *src, int rows, int cols) {
    m->rows = rows;
    m->cols = cols;
    int n = rows * cols;
    m->q = (int8_t *)malloc((size_t)n);
    m->s = (float *)malloc((size_t)(n / Q8_GROUP) * sizeof(float));
    for (int g = 0; g < n / Q8_GROUP; g++) {
        const float *p = src + g * Q8_GROUP;
        float amax = 0.0f;
        for (int i = 0; i < Q8_GROUP; i++) {
            float a = fabsf(p[i]);
            if (a > amax) amax = a;
        }
        float scale = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / scale;
        m->s[g] = scale;
        for (int i = 0; i < Q8_GROUP; i++) {
            float v = p[i] * inv;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            m->q[g * Q8_GROUP + i] = (int8_t)iv;
        }
    }
}

static void q8_free(Q8Mat *m) { free(m->q); free(m->s); }

static void q8_quantize_vec(const float *x, int8_t *xq, float *xs, int n) {
    for (int g = 0; g < n / Q8_GROUP; g++) {
        const float *p = x + g * Q8_GROUP;
        float amax = 0.0f;
        for (int i = 0; i < Q8_GROUP; i++) {
            float a = fabsf(p[i]);
            if (a > amax) amax = a;
        }
        float scale = amax > 1e-8f ? (amax / 127.0f) : 1.0f;
        float inv = 1.0f / scale;
        xs[g] = scale;
        for (int i = 0; i < Q8_GROUP; i++) {
            float v = p[i] * inv;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            xq[g * Q8_GROUP + i] = (int8_t)iv;
        }
    }
}

static void matmul_q8(float *out, const int8_t *xq, const float *xs, const Q8Mat *w) {
    int rows = w->rows, cols = w->cols;
    int ng = cols / Q8_GROUP;
    for (int r = 0; r < rows; r++) {
        const int8_t *wq = w->q + (size_t)r * (size_t)cols;
        const float  *ws = w->s + (size_t)r * (size_t)ng;
        float sum = 0.0f;
        for (int g = 0; g < ng; g++) {
            int32_t acc = 0;
            int base = g * Q8_GROUP;
            for (int i = 0; i < Q8_GROUP; i++) {
                acc += (int32_t)wq[base + i] * (int32_t)xq[base + i];
            }
            sum += (float)acc * ws[g] * xs[g];
        }
        out[r] = sum;
    }
}

static void matmul_f32(float *out, const float *x, const float *w, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const float *wr = w + (size_t)r * (size_t)cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; c++) acc += wr[c] * x[c];
        out[r] = acc;
    }
}

static void rmsnorm(float *out, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) out[i] = w[i] * (x[i] * inv);
}

static void softmax(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); sum += x[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

typedef struct {
    float rms_att[TF_DIM];
    float rms_ffn[TF_DIM];
    Q8Mat wq; /* [DIM x DIM] */
    Q8Mat wk; /* [KV_DIM x DIM] */
    Q8Mat wv; /* [KV_DIM x DIM] */
    Q8Mat wo; /* [DIM x DIM] */
    Q8Mat w1; /* [HIDDEN x DIM] */
    Q8Mat w2; /* [DIM x HIDDEN] */
    Q8Mat w3; /* [HIDDEN x DIM] */
} Layer;

typedef struct {
    float *tok_emb; /* [VOCAB x DIM] */
    float rms_final[TF_DIM];
    float *wcls;    /* [VOCAB x DIM] FP32 classifier head */
    Layer layers[TF_LAYERS];
} Model;

static void fill_rand_f32(float *dst, int n, float scale, uint64_t *rng) {
    for (int i = 0; i < n; i++) {
        int32_t r = (int32_t)(splitmix64(rng) & 0xffffu) - 32768;
        dst[i] = ((float)r / 32768.0f) * scale;
    }
}

static void init_model(Model *m, uint64_t *rng) {
    m->tok_emb = (float *)malloc((size_t)TF_VOCAB * TF_DIM * sizeof(float));
    m->wcls    = (float *)malloc((size_t)TF_VOCAB * TF_DIM * sizeof(float));
    fill_rand_f32(m->tok_emb, TF_VOCAB * TF_DIM, 0.25f, rng);
    fill_rand_f32(m->wcls,    TF_VOCAB * TF_DIM, 0.15f, rng);
    for (int i = 0; i < TF_DIM; i++) m->rms_final[i] = 1.0f + 0.05f * sinf((float)i);

    float *tmp = (float *)malloc((size_t)TF_HIDDEN * TF_DIM * sizeof(float));
    for (int l = 0; l < TF_LAYERS; l++) {
        Layer *ly = &m->layers[l];
        for (int i = 0; i < TF_DIM; i++) {
            ly->rms_att[i] = 1.0f + 0.02f * cosf((float)(i + l * 7));
            ly->rms_ffn[i] = 1.0f + 0.02f * sinf((float)(i + l * 11));
        }
        fill_rand_f32(tmp, TF_DIM * TF_DIM, 0.12f, rng);     q8_quantize_mat(&ly->wq, tmp, TF_DIM, TF_DIM);
        fill_rand_f32(tmp, TF_KV_DIM * TF_DIM, 0.12f, rng);  q8_quantize_mat(&ly->wk, tmp, TF_KV_DIM, TF_DIM);
        fill_rand_f32(tmp, TF_KV_DIM * TF_DIM, 0.12f, rng);  q8_quantize_mat(&ly->wv, tmp, TF_KV_DIM, TF_DIM);
        fill_rand_f32(tmp, TF_DIM * TF_DIM, 0.12f, rng);     q8_quantize_mat(&ly->wo, tmp, TF_DIM, TF_DIM);
        fill_rand_f32(tmp, TF_HIDDEN * TF_DIM, 0.10f, rng);  q8_quantize_mat(&ly->w1, tmp, TF_HIDDEN, TF_DIM);
        fill_rand_f32(tmp, TF_DIM * TF_HIDDEN, 0.10f, rng);  q8_quantize_mat(&ly->w2, tmp, TF_DIM, TF_HIDDEN);
        fill_rand_f32(tmp, TF_HIDDEN * TF_DIM, 0.10f, rng);  q8_quantize_mat(&ly->w3, tmp, TF_HIDDEN, TF_DIM);
    }
    free(tmp);
}

static void free_model(Model *m) {
    for (int l = 0; l < TF_LAYERS; l++) {
        q8_free(&m->layers[l].wq); q8_free(&m->layers[l].wk);
        q8_free(&m->layers[l].wv); q8_free(&m->layers[l].wo);
        q8_free(&m->layers[l].w1); q8_free(&m->layers[l].w2);
        q8_free(&m->layers[l].w3);
    }
    free(m->tok_emb);
    free(m->wcls);
}

typedef struct {
    float x[TF_DIM];
    float xb[TF_DIM];
    float xb2[TF_DIM];
    float hb[TF_HIDDEN];
    float hb2[TF_HIDDEN];
    float q[TF_DIM];
    float att[TF_HEADS * TF_MAX_SEQ];
    float logits[TF_VOCAB];
    int8_t xq[TF_HIDDEN];
    float  xs[TF_HIDDEN / Q8_GROUP];
    float k_cache[TF_LAYERS * TF_MAX_SEQ * TF_KV_DIM];
    float v_cache[TF_LAYERS * TF_MAX_SEQ * TF_KV_DIM];
} RunState;

static void forward(const Model *m, RunState *s, int token, int pos) {
    memcpy(s->x, m->tok_emb + (size_t)token * TF_DIM, TF_DIM * sizeof(float));
    const int kv_mul = TF_HEADS / TF_KV_HEADS;

    for (int l = 0; l < TF_LAYERS; l++) {
        const Layer *ly = &m->layers[l];
        rmsnorm(s->xb, s->x, ly->rms_att, TF_DIM);
        q8_quantize_vec(s->xb, s->xq, s->xs, TF_DIM);

        size_t loff = (size_t)l * TF_MAX_SEQ * TF_KV_DIM + (size_t)pos * TF_KV_DIM;
        float *kc = s->k_cache + loff;
        float *vc = s->v_cache + loff;

        matmul_q8(s->q, s->xq, s->xs, &ly->wq);
        matmul_q8(kc,   s->xq, s->xs, &ly->wk);
        matmul_q8(vc,   s->xq, s->xs, &ly->wv);

        /* RoPE */
        for (int i = 0; i < TF_DIM; i += 2) {
            int head_dim = i % TF_HEAD_DIM;
            float freq = 1.0f / powf(10000.0f, (float)head_dim / (float)TF_HEAD_DIM);
            float val = (float)pos * freq;
            float fcr = cosf(val), fci = sinf(val);
            float q0 = s->q[i], q1 = s->q[i + 1];
            s->q[i]     = q0 * fcr - q1 * fci;
            s->q[i + 1] = q0 * fci + q1 * fcr;
            if (i < TF_KV_DIM) {
                float k0 = kc[i], k1 = kc[i + 1];
                kc[i]     = k0 * fcr - k1 * fci;
                kc[i + 1] = k0 * fci + k1 * fcr;
            }
        }

        /* Multi-head GQA */
        float inv_sqrt_d = 1.0f / sqrtf((float)TF_HEAD_DIM);
        for (int h = 0; h < TF_HEADS; h++) {
            float *qh = s->q + h * TF_HEAD_DIM;
            float *att = s->att + h * TF_MAX_SEQ;
            int kvh = h / kv_mul;
            for (int t = 0; t <= pos; t++) {
                float *kt = s->k_cache + (size_t)l * TF_MAX_SEQ * TF_KV_DIM + (size_t)t * TF_KV_DIM + kvh * TF_HEAD_DIM;
                float score = 0.0f;
                for (int i = 0; i < TF_HEAD_DIM; i++) score += qh[i] * kt[i];
                att[t] = score * inv_sqrt_d;
            }
            softmax(att, pos + 1);
            float *xbh = s->xb + h * TF_HEAD_DIM;
            memset(xbh, 0, TF_HEAD_DIM * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *vt = s->v_cache + (size_t)l * TF_MAX_SEQ * TF_KV_DIM + (size_t)t * TF_KV_DIM + kvh * TF_HEAD_DIM;
                float a = att[t];
                for (int i = 0; i < TF_HEAD_DIM; i++) xbh[i] += a * vt[i];
            }
        }

        /* Output projection + residual */
        q8_quantize_vec(s->xb, s->xq, s->xs, TF_DIM);
        matmul_q8(s->xb2, s->xq, s->xs, &ly->wo);
        for (int i = 0; i < TF_DIM; i++) s->x[i] += s->xb2[i];

        /* SwiGLU FFN */
        rmsnorm(s->xb, s->x, ly->rms_ffn, TF_DIM);
        q8_quantize_vec(s->xb, s->xq, s->xs, TF_DIM);
        matmul_q8(s->hb,  s->xq, s->xs, &ly->w1);
        matmul_q8(s->hb2, s->xq, s->xs, &ly->w3);
        for (int i = 0; i < TF_HIDDEN; i++) {
            float v = s->hb[i];
            v = v * (1.0f / (1.0f + expf(-v))); /* SiLU */
            s->hb[i] = v * s->hb2[i];
        }
        q8_quantize_vec(s->hb, s->xq, s->xs, TF_HIDDEN);
        matmul_q8(s->xb, s->xq, s->xs, &ly->w2);
        for (int i = 0; i < TF_DIM; i++) s->x[i] += s->xb[i];
    }

    rmsnorm(s->x, s->x, m->rms_final, TF_DIM);
    matmul_f32(s->logits, s->x, m->wcls, TF_VOCAB, TF_DIM);
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);

    uint64_t rng = 0x11a3a2026cafe777ULL;
    Model model;
    init_model(&model, &rng);

    RunState *state = (RunState *)calloc(1, sizeof(RunState));
    if (!state) return 1;

    uint64_t h = fnv_init();
    int total_tokens = 12 * scale;
    int token = 1;
    int pos = 0;

    for (int step = 0; step < total_tokens; step++) {
        forward(&model, state, token, pos);
        /* Deterministic argmax + quantized logit hash */
        int best = 0;
        float best_v = state->logits[0];
        for (int i = 0; i < TF_VOCAB; i++) {
            if (state->logits[i] > best_v) { best_v = state->logits[i]; best = i; }
            if ((i & 15) == 0) {
                int32_t q = (int32_t)(state->logits[i] * 1024.0f);
                h = fnv_u64(h, (uint64_t)(uint32_t)q);
            }
        }
        token = (best + step + 1) % TF_VOCAB;
        h = fnv_u64(h, (uint64_t)best);
        pos++;
        if (pos >= TF_MAX_SEQ) pos = 0;
    }

    free(state);
    free_model(&model);
    print_ok("e2e_transformer", h);
    return 0;
}
