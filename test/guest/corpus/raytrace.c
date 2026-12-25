// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Tiny recursive Whitted raytracer (spheres, checkerboard, shadows, reflections, Fresnel). */
#include "corpus_common.h"
#include <math.h>

typedef struct { double x, y, z; } Vec3;

static inline Vec3 vadd(Vec3 a, Vec3 b) { return (Vec3){ a.x + b.x, a.y + b.y, a.z + b.z }; }
static inline Vec3 vsub(Vec3 a, Vec3 b) { return (Vec3){ a.x - b.x, a.y - b.y, a.z - b.z }; }
static inline Vec3 vmul(Vec3 a, double s) { return (Vec3){ a.x * s, a.y * s, a.z * s }; }
static inline Vec3 vhad(Vec3 a, Vec3 b) { return (Vec3){ a.x * b.x, a.y * b.y, a.z * b.z }; }
static inline double vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 vnorm(Vec3 a) {
    double inv = 1.0 / sqrt(vdot(a, a));
    return vmul(a, inv);
}

typedef struct {
    Vec3 center;
    double radius;
    Vec3 color;
    double refl;
    double spec;
} Sphere;

static const Sphere SCENE[] = {
    { { -1.2, 0.0, -4.5 }, 1.0, { 0.85, 0.25, 0.25 }, 0.35, 64.0 },
    { {  1.1, 0.2, -3.8 }, 0.85,{ 0.20, 0.75, 0.35 }, 0.50, 96.0 },
    { {  0.0,-0.4, -2.6 }, 0.45,{ 0.25, 0.45, 0.90 }, 0.60, 128.0 },
    { {  0.3, 1.3, -5.2 }, 1.1, { 0.90, 0.80, 0.25 }, 0.25, 32.0 },
};
#define NSPHERES 4

static int intersect(Vec3 ro, Vec3 rd, double *t_out, Vec3 *n_out, Vec3 *col_out, double *refl_out, double *spec_out) {
    double best = 1e30;
    int hit = 0;
    /* Floor plane y = -1.0 */
    if (rd.y < -1e-6) {
        double t = (-1.0 - ro.y) / rd.y;
        if (t > 1e-4 && t < best) {
            best = t; hit = 1;
            Vec3 p = vadd(ro, vmul(rd, t));
            int chk = ((int)floor(p.x * 1.5) + (int)floor(p.z * 1.5)) & 1;
            *n_out = (Vec3){ 0, 1, 0 };
            *col_out = chk ? (Vec3){ 0.85, 0.85, 0.85 } : (Vec3){ 0.15, 0.15, 0.18 };
            *refl_out = 0.22;
            *spec_out = 16.0;
        }
    }
    for (int i = 0; i < NSPHERES; i++) {
        Vec3 oc = vsub(ro, SCENE[i].center);
        double b = vdot(oc, rd);
        double c = vdot(oc, oc) - SCENE[i].radius * SCENE[i].radius;
        double disc = b * b - c;
        if (disc > 0.0) {
            double s = sqrt(disc);
            double t = -b - s;
            if (t <= 1e-4) t = -b + s;
            if (t > 1e-4 && t < best) {
                best = t; hit = 1;
                Vec3 p = vadd(ro, vmul(rd, t));
                *n_out = vmul(vsub(p, SCENE[i].center), 1.0 / SCENE[i].radius);
                *col_out = SCENE[i].color;
                *refl_out = SCENE[i].refl;
                *spec_out = SCENE[i].spec;
            }
        }
    }
    *t_out = best;
    return hit;
}

static Vec3 trace(Vec3 ro, Vec3 rd, int depth) {
    double t, refl, spec;
    Vec3 n, col;
    if (!intersect(ro, rd, &t, &n, &col, &refl, &spec)) {
        double k = 0.5 * (rd.y + 1.0);
        return vadd(vmul((Vec3){ 0.8, 0.85, 0.95 }, 1.0 - k), vmul((Vec3){ 0.2, 0.35, 0.7 }, k));
    }
    Vec3 p = vadd(ro, vmul(rd, t));
    Vec3 lpos = { 4.0, 6.0, 2.0 };
    Vec3 ldir = vsub(lpos, p);
    double ldist = sqrt(vdot(ldir, ldir));
    ldir = vmul(ldir, 1.0 / ldist);

    /* Shadow ray */
    double st, sr, ss;
    Vec3 sn, sc;
    int shadowed = intersect(vadd(p, vmul(n, 1e-4)), ldir, &st, &sn, &sc, &sr, &ss) && st < ldist;

    Vec3 out = vmul(col, 0.15); /* ambient */
    if (!shadowed) {
        double diff = vdot(n, ldir);
        if (diff > 0.0) {
            out = vadd(out, vmul(col, diff * 0.85));
            Vec3 hvec = vnorm(vsub(ldir, rd));
            double ndh = vdot(n, hvec);
            if (ndh > 0.0) {
                double sp = pow(ndh, spec) * 0.6;
                out = vadd(out, (Vec3){ sp, sp, sp });
            }
        }
    }
    if (depth > 0 && refl > 0.0) {
        double ndv = -vdot(n, rd);
        if (ndv < 0.0) ndv = 0.0;
        /* Schlick Fresnel approximation */
        double om = 1.0 - ndv;
        double f = refl + (1.0 - refl) * (om * om * om * om * om);
        Vec3 rdir = vsub(rd, vmul(n, 2.0 * vdot(rd, n)));
        Vec3 rcol = trace(vadd(p, vmul(n, 1e-4)), vnorm(rdir), depth - 1);
        out = vadd(vmul(out, 1.0 - f), vmul(rcol, f));
    }
    return out;
}

static inline uint8_t to_u8(double v) {
    if (v <= 0.0) return 0;
    if (v >= 1.0) return 255;
    return (uint8_t)(sqrt(v) * 255.0 + 0.5);
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    const int W = 80;
    const int H = 60;
    uint8_t *fb = (uint8_t *)malloc((size_t)W * H * 3);
    uint64_t h = fnv_init();

    for (int f = 0; f < scale; f++) {
        double cam_x = -0.3 + 0.08 * (double)(f % 8);
        Vec3 ro = { cam_x, 0.35, 0.8 };
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                double u = ((double)x + 0.5) / (double)W * 2.0 - 1.0;
                double v = 1.0 - ((double)y + 0.5) / (double)H * 2.0;
                u *= (double)W / (double)H;
                Vec3 rd = vnorm((Vec3){ u * 0.6, v * 0.6 - 0.05, -1.0 });
                Vec3 c = trace(ro, rd, 3);
                size_t idx = ((size_t)y * W + (size_t)x) * 3;
                fb[idx + 0] = to_u8(c.x);
                fb[idx + 1] = to_u8(c.y);
                fb[idx + 2] = to_u8(c.z);
            }
        }
        /* Sanity: ensure image is non-trivial (not all black or uniform) */
        uint64_t sum = 0;
        for (size_t i = 0; i < (size_t)W * H * 3; i++) sum += fb[i];
        if (sum < 10000) { fprintf(stderr, "FAIL empty framebuffer\n"); return 1; }
        h = fnv_bytes(h, fb, (size_t)W * H * 3);
    }

    free(fb);
    print_ok("raytrace", h);
    return 0;
}
