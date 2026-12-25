// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 kwemu contributors
/* C++17 workload: virtual inheritance/vtables, templates, STL containers & try/catch unwinding. */
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

static inline uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
    return (h ^ v) * 0x100000001b3ULL;
}

/* Custom exception hierarchy for unwinding across nested frames */
struct DomainError : public std::runtime_error {
    int code;
    DomainError(const char *msg, int c) : std::runtime_error(msg), code(c) {}
};

struct OverflowError : public DomainError {
    OverflowError(int c) : DomainError("overflow", c) {}
};

/* Virtual inheritance + polymorphic vtable dispatch */
struct Node {
    uint64_t id;
    explicit Node(uint64_t i) : id(i) {}
    virtual ~Node() = default;
    virtual uint64_t eval(uint64_t x) const = 0;
    virtual int tag() const = 0;
};

struct Weighted : virtual public Node {
    uint64_t weight;
    Weighted(uint64_t i, uint64_t w) : Node(i), weight(w) {}
};

struct Biased : virtual public Node {
    uint64_t bias;
    Biased(uint64_t i, uint64_t b) : Node(i), bias(b) {}
};

struct AffineNode final : public Weighted, public Biased {
    AffineNode(uint64_t i, uint64_t w, uint64_t b)
        : Node(i), Weighted(i, w), Biased(i, b) {}
    uint64_t eval(uint64_t x) const override {
        return x * weight + bias + id;
    }
    int tag() const override { return 1; }
};

struct XorShiftNode final : public Node {
    unsigned shift;
    XorShiftNode(uint64_t i, unsigned s) : Node(i), shift(s) {}
    uint64_t eval(uint64_t x) const override {
        uint64_t y = x ^ (x >> shift);
        return y * 0x9e3779b97f4a7c15ULL ^ id;
    }
    int tag() const override { return 2; }
};

struct ThrowingNode final : public Node {
    uint64_t threshold;
    ThrowingNode(uint64_t i, uint64_t th) : Node(i), threshold(th) {}
    uint64_t eval(uint64_t x) const override {
        if ((x & 0xFF) == (threshold & 0xFF)) {
            throw OverflowError(static_cast<int>((x >> 8) & 1023));
        }
        return (x << 3) ^ (x >> 5) ^ id;
    }
    int tag() const override { return 3; }
};

/* Nested call chain to exercise DWARF .eh_frame unwinding + RAII destructors */
struct ScopeGuard {
    uint64_t &acc;
    uint64_t val;
    ScopeGuard(uint64_t &a, uint64_t v) : acc(a), val(v) {}
    ~ScopeGuard() { acc ^= val; }
};

__attribute__((noinline))
static uint64_t nested_eval(const Node &n, uint64_t x, int depth, uint64_t &raii_acc) {
    ScopeGuard g(raii_acc, (uint64_t)depth * 0x100000001b3ULL + 17);
    if (depth <= 0) return n.eval(x);
    return nested_eval(n, x ^ (uint64_t)depth, depth - 1, raii_acc) + (uint64_t)n.tag();
}

template <typename T>
struct Record {
    uint64_t key;
    T value;
    bool operator<(const Record &o) const {
        return key < o.key || (key == o.key && value < o.value);
    }
};

int main(int argc, char **argv) {
    int scale = 1;
    if (argc >= 2) {
        long v = std::strtol(argv[1], nullptr, 10);
        if (v >= 1 && v <= 1000) scale = static_cast<int>(v);
    }

    uint64_t rng = 0x1020304050607080ULL;
    uint64_t h = 0xcbf29ce484222325ULL;

    /* Build polymorphic node list */
    std::vector<std::unique_ptr<Node>> nodes;
    nodes.reserve(64);
    for (int i = 0; i < 64; i++) {
        uint64_t r = splitmix64(rng);
        if (i % 5 == 0) {
            nodes.push_back(std::make_unique<ThrowingNode>(r, r >> 16));
        } else if (i & 1) {
            nodes.push_back(std::make_unique<AffineNode>(r, (r >> 8) | 1ULL, r >> 24));
        } else {
            nodes.push_back(std::make_unique<XorShiftNode>(r, static_cast<unsigned>(1 + (r % 31))));
        }
    }

    uint64_t caught_count = 0;
    uint64_t raii_acc = 0;

    for (int r = 0; r < 2 * scale; r++) {
        std::vector<Record<uint64_t>> vec;
        vec.reserve(1024);
        std::unordered_map<uint64_t, uint64_t> umap;
        umap.reserve(1024);

        uint64_t x = splitmix64(rng);
        for (int i = 0; i < 1024; i++) {
            const Node &n = *nodes[static_cast<size_t>(i) % nodes.size()];
            try {
                x = nested_eval(n, x, 3, raii_acc);
            } catch (const OverflowError &e) {
                caught_count++;
                x ^= static_cast<uint64_t>(e.code) * 0x9e3779b97f4a7c15ULL;
            } catch (const DomainError &e) {
                x ^= static_cast<uint64_t>(e.code);
            }
            uint64_t k = (x >> 12) & 0x1FFFULL;
            vec.push_back({ k, x });
            umap[k] += x;
        }

        std::sort(vec.begin(), vec.end());
        for (size_t i = 1; i < vec.size(); i++) {
            if (vec[i] < vec[i - 1]) {
                std::fprintf(stderr, "FAIL cpp sort\n");
                return 1;
            }
        }

        /* Deterministic key-ordered lookup from unordered_map */
        std::vector<uint64_t> keys;
        keys.reserve(umap.size());
        for (const auto &kv : umap) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        for (uint64_t k : keys) {
            h = fnv_u64(h, k);
            h = fnv_u64(h, umap.at(k));
        }
        /* String formatting & manipulation */
        std::string s;
        s.reserve(256);
        for (int i = 0; i < 16; i++) {
            s += std::to_string(vec[static_cast<size_t>(i) * 63].key);
            s.push_back(':');
        }
        for (unsigned char c : s) h = fnv_u64(h, c);
    }

    h = fnv_u64(h, caught_count);
    h = fnv_u64(h, raii_acc);
    std::printf("OK cpp_stl_eh %016llx\n", static_cast<unsigned long long>(h));
    return 0;
}
