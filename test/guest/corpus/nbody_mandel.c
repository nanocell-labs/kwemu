// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* Symplectic Velocity-Verlet N-body + Mandelbrot set + transcendental math kernels. */
#include "corpus_common.h"
#include <math.h>

typedef struct {
    double x, y, z;
    double vx, vy, vz;
    double ax, ay, az;
    double mass;
} Body;

static double compute_energy(const Body *b, int n) {
    double e = 0.0;
    for (int i = 0; i < n; i++) {
        e += 0.5 * b[i].mass * (b[i].vx * b[i].vx + b[i].vy * b[i].vy + b[i].vz * b[i].vz);
        for (int j = i + 1; j < n; j++) {
            double dx = b[i].x - b[j].x, dy = b[i].y - b[j].y, dz = b[i].z - b[j].z;
            double dist = sqrt(dx * dx + dy * dy + dz * dz + 0.05);
            e -= (b[i].mass * b[j].mass) / dist;
        }
    }
    return e;
}

static void compute_accel(Body *b, int n) {
    for (int i = 0; i < n; i++) { b[i].ax = b[i].ay = b[i].az = 0.0; }
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            double dx = b[j].x - b[i].x;
            double dy = b[j].y - b[i].y;
            double dz = b[j].z - b[i].z;
            double r2 = dx * dx + dy * dy + dz * dz + 0.05;
            double inv_r = 1.0 / sqrt(r2);
            double inv_r3 = inv_r * inv_r * inv_r;
            double fi = b[j].mass * inv_r3;
            double fj = b[i].mass * inv_r3;
            b[i].ax += dx * fi; b[i].ay += dy * fi; b[i].az += dz * fi;
            b[j].ax -= dx * fj; b[j].ay -= dy * fj; b[j].az -= dz * fj;
        }
    }
}

int main(int argc, char **argv) {
    int scale = parse_scale(argc, argv);
    uint64_t h = fnv_init();

    /* Part 1: Symplectic Velocity-Verlet N-body simulation */
    const int NB = 24;
    Body bodies[24];
    uint64_t rng = 0x5555aaaa3333ccccULL;
    for (int i = 0; i < NB; i++) {
        double ang = (double)i * (6.283185307179586 / (double)NB);
        double rad = 1.5 + 0.1 * (double)(i % 5);
        bodies[i].x = rad * cos(ang);
        bodies[i].y = rad * sin(ang);
        bodies[i].z = 0.2 * sin(ang * 3.0);
        bodies[i].vx = -0.4 * sin(ang);
        bodies[i].vy =  0.4 * cos(ang);
        bodies[i].vz = 0.05 * cos(ang * 2.0);
        bodies[i].mass = 0.1 + 0.02 * (double)(splitmix64(&rng) & 7);
    }
    compute_accel(bodies, NB);
    double e0 = compute_energy(bodies, NB);
    const double dt = 0.005;
    int steps = 120 * scale;
    for (int s = 0; s < steps; s++) {
        for (int i = 0; i < NB; i++) {
            bodies[i].vx += 0.5 * dt * bodies[i].ax;
            bodies[i].vy += 0.5 * dt * bodies[i].ay;
            bodies[i].vz += 0.5 * dt * bodies[i].az;
            bodies[i].x  += dt * bodies[i].vx;
            bodies[i].y  += dt * bodies[i].vy;
            bodies[i].z  += dt * bodies[i].vz;
        }
        compute_accel(bodies, NB);
        for (int i = 0; i < NB; i++) {
            bodies[i].vx += 0.5 * dt * bodies[i].ax;
            bodies[i].vy += 0.5 * dt * bodies[i].ay;
            bodies[i].vz += 0.5 * dt * bodies[i].az;
        }
    }
    double e1 = compute_energy(bodies, NB);
    if (fabs(e1 - e0) > 0.05) {
        fprintf(stderr, "FAIL energy drift e0=%g e1=%g\n", e0, e1);
        return 1;
    }
    for (int i = 0; i < NB; i++) {
        h = fnv_u64(h, (uint64_t)llround(bodies[i].x * 1e5));
        h = fnv_u64(h, (uint64_t)llround(bodies[i].y * 1e5));
    }

    /* Part 2: Mandelbrot set */
    const int MW = 96, MH = 64;
    for (int r = 0; r < scale; r++) {
        double shift = 0.002 * (double)r;
        uint64_t total_iter = 0;
        for (int py = 0; py < MH; py++) {
            double ci = -1.2 + 2.4 * (double)py / (double)MH;
            for (int px = 0; px < MW; px++) {
                double cr = -2.0 + 2.6 * (double)px / (double)MW + shift;
                double zr = 0.0, zi = 0.0;
                int it = 0;
                while (zr * zr + zi * zi <= 4.0 && it < 80) {
                    double nzr = zr * zr - zi * zi + cr;
                    zi = 2.0 * zr * zi + ci;
                    zr = nzr;
                    it++;
                }
                total_iter += (uint64_t)it;
                h = fnv_u64(h, (uint64_t)it);
            }
        }
        if (total_iter == 0) return 1;
    }

    /* Part 3: Transcendental math kernel */
    double acc = 0.0;
    for (int i = 1; i <= 2000 * scale; i++) {
        double x = (double)i * 0.00137;
        double s = sin(x), c = cos(x);
        double id = s * s + c * c;
        if (fabs(id - 1.0) > 1e-12) { fprintf(stderr, "FAIL trig identity\n"); return 1; }
        double ex = exp(fmod(x, 3.0));
        double lg = log(ex);
        if (fabs(lg - fmod(x, 3.0)) > 1e-12) { fprintf(stderr, "FAIL exp/log identity\n"); return 1; }
        acc += atan2(s, c) + sqrt(1.0 + lg);
    }
    h = fnv_u64(h, (uint64_t)llround(acc * 1e4));

    print_ok("nbody_mandel", h);
    return 0;
}
