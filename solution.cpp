// Standalone Coin Counter v5 solution — heavily optimized pure C++17 (standard library only).
//
// Reads a 1000x1000 Baseline JPEG image from stdin (or a file path passed as argv[1])
// and outputs the total sum of Swedish 1, 5, and 10 SEK coins as a single integer.
//
// Key optimizations (algorithmically equivalent to Coin Counter v5):
// 1. Zero-copy SWAR 0xFF-skipping JPEG bit reader + 11-bit fused AC Huffman LUT +
//    even/odd butterfly 4x4 IDCT + specialized fast path for 4:2:0 MCUs.
// 2. Static/reusable BSS workspace (zero mmap/munmap/zero-fill overhead on single-shot runs).
// 3. 1-bit row-padded BitPlanes (fg, claimed_full, claimed_rim, vis) with word-level
//    skip, chord span popcount/set, and zero-bounds-check interior paths.
// 4. Interleaved CbCr chroma storage (halves chroma cache misses).
// 5. Fast rsqrt Hough voting into compact 16-bit fixed-point accumulator (500 KB) +
//    in-place 5x5 integer binomial smoothing with L1 ring buffer and zero-row skipping.
// 6. Templated score_cand<CheckClaimed> (no claimed_rim checks during Pass 1 init),
//    deferred chroma-mask evaluation, and exact mathematical early-exit bounds.
// 7. Chord-masked Pass 7 sampling + 256-bin histogram exact median/Q25.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <utility>
#include <vector>

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define CC_LIKELY(x)   __builtin_expect(!!(x), 1)
#define CC_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CC_FORCE_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define CC_LIKELY(x)   (x)
#define CC_UNLIKELY(x) (x)
#define CC_FORCE_INLINE __forceinline
#else
#define CC_LIKELY(x)   (x)
#define CC_UNLIKELY(x) (x)
#define CC_FORCE_INLINE inline
#endif

namespace {

constexpr double PI = 3.1415926535897932384626433832795;

constexpr int CLS_VALUES[3] = {1, 5, 10};
constexpr double CLS_WEIGHTS[3][4] = {
    { 0.181289,  0.182072,  0.112736, -0.018725},
    { 0.003473, -0.285409, -0.189526,  0.018339},
    {-0.184762,  0.103336,  0.076790,  0.000386}
};
constexpr double CLS_BIAS[3] = {-55.915716, 66.886959, -10.971243};
constexpr double CHROMA_PROTOS[3][2] = {
    {97.931, 158.708},
    {80.012, 140.852},
    {74.455, 153.642}
};

constexpr int BG_THRESH = 30;
constexpr int GRAD_THRESH_I2 = 1296;      // (4.5 * 8)^2, raw integer Sobel = 8 * gx
constexpr float GRAD_CAP_F = 176.0f;      // 22.0 * 8
constexpr float INV_GRAD_CAP_F = 1.0f / 176.0f;
constexpr float ACC_SCALE = 40.0f;        // 1.0 -> 40, 0.85 -> 34, 0.6 -> 24 (exact!)
constexpr int ACC_P1_THRESH_S = 12288;    // 1.2 * 40 * 256 (un-normalized 5x5 binomial sum)
constexpr float INV_ACC_SCALE_NORM = 1.0f / (40.0f * 256.0f);
constexpr int N_ANG = 48;
constexpr double P1_MIN_MM = 0.28;
constexpr int P1_MIN_NV = 5;
constexpr float P1_MIN_DIST_SQ_F = 20.25f;
constexpr float P1_CLOSE_DIST_SQ_F = 132.25f;
constexpr int P1_MIN_UFG = 25;
constexpr int P2_MIN_BLOB = 30;
constexpr int P2_MIN_COV = 20;
constexpr double P2_MIN_MM = 0.22;
constexpr int P2_MIN_NV = 3;
constexpr double INNER_RADIUS = 14.8;
constexpr double FILL_RADIUS = 15.0;
constexpr double CLAIM_RADIUS = 18.8;
constexpr double RIM_CLAIM_RADIUS = 17.4;
constexpr double INNER_FG_FILL_MIN = 0.985;
constexpr double RING_PAIRS[3][2] = {
    {16.3, 18.3},
    {15.8, 18.1},
    {15.6, 17.6}
};

constexpr int ZZ_INV[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

// Fixed-capacity BSS bounds for standard images up to 1024x1024 (half-res <= 512x512).
// Larger images transparently fall back to heap buffers.
constexpr int MAX_FAST_DIM = 512;
constexpr int MAX_FAST_WPR = 9; // (512 + 63)/64 + 1 sentinel zero word per row

struct GradI16 {
    int16_t gx;
    int16_t gy;
};

struct CbCr {
    uint8_t cb;
    uint8_t cr;
};

struct Offset2D {
    int16_t dy;
    int16_t dx;
};

struct Chord {
    int16_t dy;
    int16_t x_half;
};

struct OuterRingOffset {
    int16_t dy;
    int16_t dx;
    float rx;
    float ry;
};

struct RingSample {
    int16_t dyo, dxo;
    int16_t dyi, dxi;
    int16_t dym, dxm;
    float cao, sao;
    float cai, sai;
};

struct RingSoA {
    alignas(16) int32_t off_o[N_ANG];
    alignas(16) int32_t off_i[N_ANG];
    alignas(16) float cao[N_ANG];
    alignas(16) float sao[N_ANG];
    alignas(16) float cai[N_ANG];
    alignas(16) float sai[N_ANG];
    int16_t dyo[N_ANG];
    int16_t dxo[N_ANG];
    int16_t dyi[N_ANG];
    int16_t dxi[N_ANG];
    int16_t dym[N_ANG];
    int16_t dxm[N_ANG];
};

// Interleaved permutation of [0..47] in 4 strides of 12 for tight early-exit bounds
constexpr int ANG_PERM[N_ANG] = {
     0,  4,  8, 12, 16, 20, 24, 28, 32, 36, 40, 44,
     2,  6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46,
     1,  5,  9, 13, 17, 21, 25, 29, 33, 37, 41, 45,
     3,  7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47
};

struct Tables {
    int8_t zz_to_4x4[64];
    float k2;
    float a1, a3, b1, b3;
    std::vector<Chord> core_chords;
    std::vector<Chord> inner_chords;
    std::vector<Chord> inner16_chords;
    std::vector<Chord> fill_chords;
    std::vector<Chord> fill_chords_fast; // fail-fast order (equator first)
    std::vector<Chord> claim_chords;
    std::vector<Chord> rim_claim_chords;
    std::vector<Chord> excl198_chords;   // r = 19.8 exclusion disk for Step 7
    std::vector<Chord> excl182_chords;   // r = 18.2 exclusion disk for Step 7 Tier 3
    int fill_interior_tot = 0;
    int fill_interior_max_bg = 0;
    std::vector<OuterRingOffset> outer_ring_offs;
    std::array<std::array<RingSample, N_ANG>, 3> ring_tables;
    std::array<std::array<RingSample, N_ANG>, 3> ring_tables_perm;

    static std::vector<Chord> make_disk_chords(double rad) {
        std::vector<Chord> res;
        int r_int = static_cast<int>(std::ceil(rad));
        double r2 = rad * rad;
        for (int dy = -r_int; dy <= r_int; ++dy) {
            double rem = r2 - dy * dy;
            if (rem < 0.0) continue;
            int xh = static_cast<int>(std::floor(std::sqrt(rem)));
            while ((xh + 1) * (xh + 1) + dy * dy <= r2) ++xh;
            while (xh > 0 && xh * xh + dy * dy > r2) --xh;
            res.push_back({static_cast<int16_t>(dy), static_cast<int16_t>(xh)});
        }
        return res;
    }

    Tables() {
        for (int k = 0; k < 64; ++k) {
            int idx = ZZ_INV[k];
            int r = idx >> 3;
            int c = idx & 7;
            zz_to_4x4[k] = (r < 4 && c < 4) ? static_cast<int8_t>(r * 4 + c) : static_cast<int8_t>(-1);
        }

        const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
        double m4[4][4];
        for (int y = 0; y < 4; ++y) {
            for (int u = 0; u < 4; ++u) {
                double cu = (u == 0) ? inv_sqrt2 : 1.0;
                m4[y][u] = 0.5 * cu
                         * std::cos((2 * y + 1) * u * PI / 8.0)
                         * std::cos(u * PI / 16.0);
            }
        }
        const double c0 = m4[0][0];
        k2 = static_cast<float>(m4[0][2] / c0);
        a1 = static_cast<float>(m4[0][1] / c0);
        a3 = static_cast<float>(m4[0][3] / c0);
        b1 = static_cast<float>(m4[1][1] / c0);
        b3 = static_cast<float>(m4[1][3] / c0);

        core_chords = make_disk_chords(12.2);
        inner_chords = make_disk_chords(INNER_RADIUS);
        inner16_chords = make_disk_chords(16.0);
        fill_chords = make_disk_chords(FILL_RADIUS);
        claim_chords = make_disk_chords(CLAIM_RADIUS);
        rim_claim_chords = make_disk_chords(RIM_CLAIM_RADIUS);
        excl198_chords = make_disk_chords(19.8);
        excl182_chords = make_disk_chords(18.2);

        // Order fill chords so outer rim + equator check first (fastest rejection on non-solid peaks)
        fill_chords_fast = fill_chords;
        std::sort(fill_chords_fast.begin(), fill_chords_fast.end(), [](const Chord& a, const Chord& b) {
            auto key = [](int dy) {
                int ad = std::abs(dy);
                if (ad == 14) return 0;
                if (ad == 10) return 1;
                if (ad == 15) return 2;
                if (ad == 0)  return 3;
                if (ad == 12) return 4;
                if (ad == 7)  return 5;
                return 6 + ad;
            };
            int ka = key(a.dy), kb = key(b.dy);
            if (ka != kb) return ka < kb;
            return a.dy < b.dy;
        });

        for (const auto& ch : fill_chords) {
            fill_interior_tot += 2 * ch.x_half + 1;
        }
        fill_interior_max_bg = fill_interior_tot
            - static_cast<int>(std::ceil(fill_interior_tot * INNER_FG_FILL_MIN));

        for (int dy = -20; dy <= 20; ++dy) {
            for (int dx = -20; dx <= 20; ++dx) {
                int d2 = dy * dy + dx * dx;
                if (d2 >= 289 && d2 <= 385) {
                    double d = std::sqrt(static_cast<double>(d2));
                    outer_ring_offs.push_back({
                        static_cast<int16_t>(dy),
                        static_cast<int16_t>(dx),
                        static_cast<float>(dx / d),
                        static_cast<float>(dy / d)
                    });
                }
            }
        }

        constexpr double SC_O = 0.6 * 0.05 * 0.125;
        constexpr double SC_I = -0.4 * (1.0 / 15.0) * 0.125;
        for (int ti = 0; ti < 3; ++ti) {
            double r_in = RING_PAIRS[ti][0];
            double r_out = RING_PAIRS[ti][1];
            double r_mid = 0.5 * (r_in + r_out);
            for (int k = 0; k < N_ANG; ++k) {
                double ang = 2.0 * PI * k / N_ANG;
                double sa = std::sin(ang);
                double ca = std::cos(ang);
                ring_tables[ti][k] = {
                    static_cast<int16_t>(std::llround(r_out * sa)),
                    static_cast<int16_t>(std::llround(r_out * ca)),
                    static_cast<int16_t>(std::llround(r_in * sa)),
                    static_cast<int16_t>(std::llround(r_in * ca)),
                    static_cast<int16_t>(std::llround(r_mid * sa)),
                    static_cast<int16_t>(std::llround(r_mid * ca)),
                    static_cast<float>(ca * SC_O),
                    static_cast<float>(sa * SC_O),
                    static_cast<float>(ca * SC_I),
                    static_cast<float>(sa * SC_I)
                };
            }
            for (int p = 0; p < N_ANG; ++p) {
                ring_tables_perm[ti][p] = ring_tables[ti][ANG_PERM[p]];
            }
        }
    }
};

const Tables& get_tables() {
    static const Tables T;
    return T;
}

// Fast portable bit/math helpers
CC_FORCE_INLINE uint64_t read_be64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(v);
#elif defined(_MSC_VER)
    return _byteswap_uint64(v);
#else
    return ((v & 0x00000000000000FFULL) << 56) |
           ((v & 0x000000000000FF00ULL) << 40) |
           ((v & 0x0000000000FF0000ULL) << 24) |
           ((v & 0x00000000FF000000ULL) <<  8) |
           ((v & 0x000000FF00000000ULL) >>  8) |
           ((v & 0x0000FF0000000000ULL) >> 24) |
           ((v & 0x00FF000000000000ULL) >> 40) |
           ((v & 0xFF00000000000000ULL) >> 56);
#endif
}

CC_FORCE_INLINE bool has_byte_ff(uint64_t x) {
    return ((~x - 0x0101010101010101ULL) & x & 0x8080808080808080ULL) != 0ULL;
}

CC_FORCE_INLINE int popcnt64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    return static_cast<int>(__popcnt64(x));
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<int>((x * 0x0101010101010101ULL) >> 56);
#endif
}

CC_FORCE_INLINE int ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int n = 0;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++n; }
    return n;
#endif
}

CC_FORCE_INLINE float fast_rsqrt(float x) {
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
    __m128 vx = _mm_set_ss(x);
    __m128 yr = _mm_rsqrt_ss(vx);
    float y = _mm_cvtss_f32(yr);
    // One Newton-Raphson step -> ~23-bit IEEE float accuracy
    return y * (1.5f - 0.5f * x * y * y);
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Compute max circular contiguous run of 1-bits in a 48-bit mask
CC_FORCE_INLINE int max_circ_run_48(uint64_t mask) {
    constexpr uint64_t ALL48 = (1ULL << N_ANG) - 1ULL;
    if (mask == ALL48) return N_ANG;
    if (mask == 0ULL) return 0;
    int z = ctz64((~mask) & ALL48);
    uint64_t rot = ((mask >> z) | (mask << (N_ANG - z))) & ALL48;
    int best = 0;
    while (rot) {
        rot >>= ctz64(rot);
        int run = ctz64(~rot);
        if (run > best) best = run;
        rot >>= run;
    }
    return best;
}

// Huffman Table: 11-bit LUT (8 KB) for ~98% single-lookup decode
constexpr int LUT_BITS = 11;
constexpr int LUT_SIZE = 1 << LUT_BITS;
constexpr int LUT_SHIFT = 64 - LUT_BITS;

struct HuffTable {
    std::array<uint16_t, LUT_SIZE> lut{};
    // fast_ac: bits [0..4] = total_len (<= 11), [5..9] = run (16 = EOB), [16..31] = int16 val
    std::array<uint32_t, LUT_SIZE> fast_ac{};
    std::array<int32_t, 17> maxcode{};
    std::array<int32_t, 17> valoffset{};
    uint8_t symbols[256]{};
    int sym_count = 0;
    bool valid = false;

    void reset() {
        lut.fill(0);
        maxcode.fill(-1);
        valoffset.fill(0);
        sym_count = 0;
        valid = false;
    }
};

void build_huff_table(HuffTable& ht, const uint8_t counts[16], const uint8_t* syms, int total_syms, bool is_ac) {
    ht.lut.fill(0);
    if (is_ac) ht.fast_ac.fill(0);
    ht.maxcode.fill(-1);
    ht.valoffset.fill(0);
    ht.sym_count = std::min(total_syms, 256);
    std::memcpy(ht.symbols, syms, static_cast<size_t>(ht.sym_count));
    ht.valid = true;

    int32_t code = 0;
    int32_t idx = 0;
    for (int bits = 1; bits <= 16; ++bits) {
        int cnt = counts[bits - 1];
        if (cnt > 0) {
            ht.valoffset[bits] = idx - code;
            for (int j = 0; j < cnt; ++j) {
                uint8_t sym = (idx < ht.sym_count) ? ht.symbols[idx] : 0;
                if (bits <= LUT_BITS) {
                    int shift = LUT_BITS - bits;
                    int base = code << shift;
                    int span = 1 << shift;
                    uint16_t packed = static_cast<uint16_t>((static_cast<uint16_t>(sym) << 8) | bits);
                    uint16_t* lp = ht.lut.data() + base;
                    for (int pad = 0; pad < span; ++pad) lp[pad] = packed;
                    if (is_ac) {
                        uint32_t* fp = ht.fast_ac.data() + base;
                        if (sym == 0) {
                            uint32_t entry = static_cast<uint32_t>(bits) | (16U << 5);
                            for (int pad = 0; pad < span; ++pad) fp[pad] = entry;
                        } else {
                            int run = sym >> 4;
                            int sa = sym & 15;
                            int tot = bits + sa;
                            if (sa > 0 && tot <= LUT_BITS) {
                                int rem = LUT_BITS - tot;
                                int half = 1 << (sa - 1);
                                int neg_off = 1 - (1 << sa);
                                uint32_t hdr = static_cast<uint32_t>(tot) | (static_cast<uint32_t>(run) << 5);
                                for (int pad = 0; pad < span; ++pad) {
                                    int ext = pad >> rem;
                                    int val = (ext < half) ? (ext + neg_off) : ext;
                                    fp[pad] = hdr | (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(val))) << 16);
                                }
                            }
                        }
                    }
                }
                ++idx;
                ++code;
            }
            ht.maxcode[bits] = code - 1;
        } else {
            ht.maxcode[bits] = -1;
        }
        code <<= 1;
    }
}

struct BitReader {
    const uint8_t* ptr;
    const uint8_t* end;
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    bool hit_marker = false;

    void refill_slow() {
        while (bitcnt <= 56) {
            uint8_t b = 0;
            if (!hit_marker && ptr < end) {
                b = *ptr++;
                if (b == 0xFF) {
                    while (ptr < end && *ptr == 0xFF) ++ptr;
                    if (ptr >= end) {
                        hit_marker = true;
                        b = 0;
                    } else {
                        uint8_t m = *ptr;
                        if (m == 0x00) {
                            ++ptr;
                        } else {
                            ++ptr;
                            hit_marker = true;
                            b = 0;
                        }
                    }
                }
            }
            bitbuf |= static_cast<uint64_t>(b) << (56 - bitcnt);
            bitcnt += 8;
        }
    }

    CC_FORCE_INLINE void refill() {
        if (CC_LIKELY(!hit_marker && end - ptr >= 8)) {
            uint64_t w = read_be64(ptr);
            if (CC_LIKELY(!has_byte_ff(w))) {
                // Zero-mask MSB-aligned full-byte refill (valid for all bitcnt in 0..31)
                bitbuf |= (w >> (8 + (bitcnt & ~7))) << (8 - (bitcnt & 7));
                ptr += 7 - (bitcnt >> 3);
                bitcnt |= 56;
                return;
            }
        }
        refill_slow();
    }

    CC_FORCE_INLINE void ensure28() {
        if (bitcnt < 28) refill();
    }

    CC_FORCE_INLINE int32_t receive_extend(int s) {
        uint32_t top = static_cast<uint32_t>(bitbuf >> 32);
        int32_t v = static_cast<int32_t>(top >> (32 - s));
        bitbuf <<= s;
        bitcnt -= s;
        int32_t mask = ~(static_cast<int32_t>(top) >> 31);
        return v + (mask & (1 - (1 << s)));
    }

    uint8_t decode_slow(const HuffTable& ht) {
        for (int bl = LUT_BITS + 1; bl <= 16; ++bl) {
            uint32_t code = static_cast<uint32_t>(bitbuf >> (64 - bl));
            if (static_cast<int32_t>(code) <= ht.maxcode[bl]) {
                bitbuf <<= bl;
                bitcnt -= bl;
                int32_t si = static_cast<int32_t>(code) + ht.valoffset[bl];
                if (si >= 0 && si < ht.sym_count) return ht.symbols[si];
                return 0;
            }
        }
        return 0;
    }

    CC_FORCE_INLINE uint8_t decode_sym(const HuffTable& ht) {
        ensure28();
        uint16_t e = ht.lut[bitbuf >> LUT_SHIFT];
        if (CC_LIKELY(e != 0)) {
            int len = e & 0xFF;
            bitbuf <<= len;
            bitcnt -= len;
            return static_cast<uint8_t>(e >> 8);
        }
        return decode_slow(ht);
    }

    void restart() {
        if (!hit_marker) {
            while (ptr < end) {
                if (*ptr++ == 0xFF) {
                    while (ptr < end && *ptr == 0xFF) ++ptr;
                    if (ptr < end) {
                        uint8_t m = *ptr++;
                        if (m >= 0xD0 && m <= 0xD7) break;
                        if (m == 0x00) continue;
                        break;
                    }
                }
            }
        }
        hit_marker = false;
        bitbuf = 0;
        bitcnt = 0;
    }
};

// Reusable 1-bit row-padded BitPlane (extra zero word at end of each row eliminates bounds checks)
struct BitPlane {
    int W = 0, H = 0, wpr = 0;
    uint64_t* bits = nullptr;

    CC_FORCE_INLINE bool get(int y, int x) const {
        return (bits[y * wpr + (x >> 6)] >> (x & 63)) & 1ULL;
    }
    CC_FORCE_INLINE bool get_row(const uint64_t* row, int x) const {
        return (row[x >> 6] >> (x & 63)) & 1ULL;
    }
    CC_FORCE_INLINE void set_bit(int y, int x) {
        bits[y * wpr + (x >> 6)] |= (1ULL << (x & 63));
    }
    CC_FORCE_INLINE void set_span(int y, int x0, int x1) {
        uint64_t* row = bits + y * wpr;
        int w0 = x0 >> 6, w1 = x1 >> 6;
        uint64_t m0 = (~0ULL) << (x0 & 63);
        uint64_t m1 = (~0ULL) >> (63 - (x1 & 63));
        if (w0 == w1) row[w0] |= (m0 & m1);
        else { row[w0] |= m0; row[w1] |= m1; } // disk width <= 39 < 64 -> spans at most 2 words
    }
    // Fast span popcount for width <= 64 (disk chords are at most 39 px wide!)
    CC_FORCE_INLINE int count_span_narrow(int y, int x0, int width) const {
        const uint64_t* row = bits + y * wpr;
        int w0 = x0 >> 6, sh = x0 & 63;
        uint64_t bits64 = (row[w0] >> sh) | (sh ? (row[w0 + 1] << (64 - sh)) : 0ULL);
        uint64_t mask = (1ULL << width) - 1ULL;
        return popcnt64(bits64 & mask);
    }
    CC_FORCE_INLINE int count_unclaimed_narrow(const BitPlane& full, int y, int x0, int width) const {
        const uint64_t* rfg = bits + y * wpr;
        const uint64_t* rfl = full.bits + y * wpr;
        int w0 = x0 >> 6, sh = x0 & 63;
        uint64_t u0 = rfg[w0] & ~rfl[w0];
        uint64_t u1 = rfg[w0 + 1] & ~rfl[w0 + 1];
        uint64_t bits64 = (u0 >> sh) | (sh ? (u1 << (64 - sh)) : 0ULL);
        uint64_t mask = (1ULL << width) - 1ULL;
        return popcnt64(bits64 & mask);
    }
};

// Persistent BSS workspace — zero OS mmap/munmap, zero first-call memset!
struct Workspace {
    // Decode buffers (aligned for cache efficiency)
    uint8_t y_buf[MAX_FAST_DIM * MAX_FAST_DIM + 4096 * 4];
    uint8_t cb_buf[MAX_FAST_DIM * MAX_FAST_DIM + 4096 * 4];
    uint8_t cr_buf[MAX_FAST_DIM * MAX_FAST_DIM + 4096 * 4];
    CbCr cbcr[MAX_FAST_DIM * MAX_FAST_DIM];
    GradI16 grad[MAX_FAST_DIM * MAX_FAST_DIM];
    uint16_t acc[MAX_FAST_DIM * MAX_FAST_DIM];
    uint16_t acc_sm[MAX_FAST_DIM * MAX_FAST_DIM];
    uint64_t fg_bits[MAX_FAST_DIM * MAX_FAST_WPR];
    uint64_t cf_bits[MAX_FAST_DIM * MAX_FAST_WPR];
    uint64_t cr_bits[MAX_FAST_DIM * MAX_FAST_WPR];
    uint64_t vis_bits[MAX_FAST_DIM * MAX_FAST_WPR];
    uint8_t row_has_vote[MAX_FAST_DIM];
    uint8_t row_has_sm[MAX_FAST_DIM];
    HuffTable huff_dc[16];
    HuffTable huff_ac[16];

    // Dirty tracking so the very first call (cold CLI run) skips ALL memset!
    bool dirty = false;
    int prev_H = 0, prev_W = 0, prev_wpr = 0;

    // Heap fallback storage for rare oversized (> 1024x1024) images
    std::vector<uint8_t> hy, hcb, hcr;
    std::vector<CbCr> hcbcr;
    std::vector<GradI16> hgrad;
    std::vector<uint16_t> hacc, hacc_sm;
    std::vector<uint64_t> hfg, hcf, hcrb, hvis;
    std::vector<uint8_t> hrv, hrsm;

    // Reusable small working buffers
    std::vector<int> stack;
    std::vector<uint8_t> comp_dirty;
};

Workspace& get_ws() {
    static Workspace ws;
    return ws;
}

struct HalfImage {
    int W = 0, H = 0, y_stride = 0, c_stride = 0, c_sx = 0, c_sy = 0;
    uint8_t* y_ptr = nullptr;
    uint8_t* cb_ptr = nullptr;
    uint8_t* cr_ptr = nullptr;
    int n_scan = 0;
    bool ok = false;
};

CC_FORCE_INLINE uint8_t clamp_u8_f(float x) {
    int v = static_cast<int>(x);
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

CC_FORCE_INLINE void decode_block_4x4(
    BitReader& br, const HuffTable& dc_ht, const HuffTable& ac_ht,
    const float* qt_s, const int8_t zz_to_4x4[64],
    float k2, float a1, float a3, float b1, float b3,
    int& dc_pred, uint8_t* dst, int stride)
{
    uint8_t s = br.decode_sym(dc_ht);
    if (s) dc_pred += br.receive_extend(s);
    const float dc_val = dc_pred * qt_s[0] + 128.5f;

    float blk[16];
    bool has_ac = false;
    int k = 1;
    while (k <= 24) {
        br.ensure28();
        uint32_t fac = ac_ht.fast_ac[br.bitbuf >> LUT_SHIFT];
        if (CC_LIKELY(fac != 0)) {
            int tot = fac & 31U;
            int run = (fac >> 5) & 31U;
            br.bitbuf <<= tot;
            br.bitcnt -= tot;
            if (run == 16) { k = 64; break; }
            k += run;
            if (k <= 24) {
                int p4 = zz_to_4x4[k];
                if (p4 != -1) {
                    if (!has_ac) {
                        std::memset(blk, 0, sizeof(blk));
                        blk[0] = dc_val;
                        has_ac = true;
                    }
                    blk[p4] = static_cast<int16_t>(fac >> 16) * qt_s[k];
                }
            }
            ++k;
            continue;
        }
        uint16_t e = ac_ht.lut[br.bitbuf >> LUT_SHIFT];
        uint8_t rs;
        if (CC_LIKELY(e != 0)) {
            int len = e & 0xFF;
            br.bitbuf <<= len;
            br.bitcnt -= len;
            rs = static_cast<uint8_t>(e >> 8);
        } else {
            rs = br.decode_slow(ac_ht);
        }
        if (rs == 0) { k = 64; break; }
        k += rs >> 4;
        if (k >= 64) break;
        int sa = rs & 15;
        if (sa) {
            if (k <= 24) {
                int p4 = zz_to_4x4[k];
                if (p4 != -1) {
                    int32_t v = br.receive_extend(sa);
                    if (!has_ac) {
                        std::memset(blk, 0, sizeof(blk));
                        blk[0] = dc_val;
                        has_ac = true;
                    }
                    blk[p4] = v * qt_s[k];
                } else {
                    br.bitbuf <<= sa;
                    br.bitcnt -= sa;
                }
            } else {
                br.bitbuf <<= sa;
                br.bitcnt -= sa;
            }
        }
        ++k;
    }

    while (k < 64) {
        br.ensure28();
        uint32_t fac = ac_ht.fast_ac[br.bitbuf >> LUT_SHIFT];
        if (CC_LIKELY(fac != 0)) {
            int tot = fac & 31U;
            int run = (fac >> 5) & 31U;
            br.bitbuf <<= tot;
            br.bitcnt -= tot;
            if (run == 16) break;
            k += run + 1;
            continue;
        }
        uint16_t e = ac_ht.lut[br.bitbuf >> LUT_SHIFT];
        uint8_t rs;
        if (CC_LIKELY(e != 0)) {
            int len = e & 0xFF;
            br.bitbuf <<= len;
            br.bitcnt -= len;
            rs = static_cast<uint8_t>(e >> 8);
        } else {
            rs = br.decode_slow(ac_ht);
        }
        if (rs == 0) break;
        k += (rs >> 4) + 1;
        int sa = rs & 15;
        if (sa) { br.bitbuf <<= sa; br.bitcnt -= sa; }
    }

    if (CC_UNLIKELY(!dst)) return;

    if (!has_ac) {
        uint8_t uval = clamp_u8_f(dc_val);
        uint32_t u4 = static_cast<uint32_t>(uval) * 0x01010101U;
        std::memcpy(dst, &u4, 4);
        std::memcpy(dst + stride, &u4, 4);
        std::memcpy(dst + stride * 2, &u4, 4);
        std::memcpy(dst + stride * 3, &u4, 4);
        return;
    }

    float e0, e1, o0, o1;
    e0 = blk[0] + k2 * blk[2];   e1 = blk[0] - k2 * blk[2];
    o0 = a1 * blk[1] + a3 * blk[3]; o1 = b1 * blk[1] + b3 * blk[3];
    const float t00 = e0 + o0, t03 = e0 - o0, t01 = e1 + o1, t02 = e1 - o1;

    e0 = blk[4] + k2 * blk[6];   e1 = blk[4] - k2 * blk[6];
    o0 = a1 * blk[5] + a3 * blk[7]; o1 = b1 * blk[5] + b3 * blk[7];
    const float t10 = e0 + o0, t13 = e0 - o0, t11 = e1 + o1, t12 = e1 - o1;

    e0 = blk[8] + k2 * blk[10];  e1 = blk[8] - k2 * blk[10];
    o0 = a1 * blk[9] + a3 * blk[11]; o1 = b1 * blk[9] + b3 * blk[11];
    const float t20 = e0 + o0, t23 = e0 - o0, t21 = e1 + o1, t22 = e1 - o1;

    e0 = blk[12] + k2 * blk[14]; e1 = blk[12] - k2 * blk[14];
    o0 = a1 * blk[13] + a3 * blk[15]; o1 = b1 * blk[13] + b3 * blk[15];
    const float t30 = e0 + o0, t33 = e0 - o0, t31 = e1 + o1, t32 = e1 - o1;

    uint8_t* r0 = dst;
    uint8_t* r1 = dst + stride;
    uint8_t* r2 = dst + stride * 2;
    uint8_t* r3 = dst + stride * 3;

    e0 = t00 + k2 * t20; e1 = t00 - k2 * t20;
    o0 = a1 * t10 + a3 * t30; o1 = b1 * t10 + b3 * t30;
    r0[0] = clamp_u8_f(e0 + o0); r3[0] = clamp_u8_f(e0 - o0);
    r1[0] = clamp_u8_f(e1 + o1); r2[0] = clamp_u8_f(e1 - o1);

    e0 = t01 + k2 * t21; e1 = t01 - k2 * t21;
    o0 = a1 * t11 + a3 * t31; o1 = b1 * t11 + b3 * t31;
    r0[1] = clamp_u8_f(e0 + o0); r3[1] = clamp_u8_f(e0 - o0);
    r1[1] = clamp_u8_f(e1 + o1); r2[1] = clamp_u8_f(e1 - o1);

    e0 = t02 + k2 * t22; e1 = t02 - k2 * t22;
    o0 = a1 * t12 + a3 * t32; o1 = b1 * t12 + b3 * t32;
    r0[2] = clamp_u8_f(e0 + o0); r3[2] = clamp_u8_f(e0 - o0);
    r1[2] = clamp_u8_f(e1 + o1); r2[2] = clamp_u8_f(e1 - o1);

    e0 = t03 + k2 * t23; e1 = t03 - k2 * t23;
    o0 = a1 * t13 + a3 * t33; o1 = b1 * t13 + b3 * t33;
    r0[3] = clamp_u8_f(e0 + o0); r3[3] = clamp_u8_f(e0 - o0);
    r1[3] = clamp_u8_f(e1 + o1); r2[3] = clamp_u8_f(e1 - o1);
}

HalfImage decode_jpeg_half(const uint8_t* data, size_t n, Workspace& ws) {
    HalfImage img;
    if (n < 4 || data[0] != 0xFF || data[1] != 0xD8) return img;

    const Tables& T = get_tables();
    int qts[16][64] = {};
    bool qt_valid[16] = {};
    for (int t = 0; t < 16; ++t) { ws.huff_dc[t].valid = false; ws.huff_ac[t].valid = false; }

    int width = 0, height = 0;
    struct CompInfo { uint8_t cid; int h, v, qt_id; };
    struct ScanComp { uint8_t cid; int td, ta; };
    CompInfo comps[4];
    int n_comps = 0;
    ScanComp scan_comps[4];
    int n_scan = 0;
    int dri = 0;

    size_t i = 2;
    while (i < n) {
        if (data[i] != 0xFF) { ++i; continue; }
        while (i < n && data[i] == 0xFF) ++i;
        if (i >= n) break;
        uint8_t marker = data[i++];
        if (marker == 0xD9) break;
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
        if (i + 2 > n) break;
        size_t length = (static_cast<size_t>(data[i]) << 8) | static_cast<size_t>(data[i + 1]);
        if (length < 2 || i + length > n) break;
        const uint8_t* seg = data + i + 2;
        size_t seg_len = length - 2;
        i += length;

        if (marker == 0xDB) {
            size_t p = 0;
            while (p < seg_len) {
                uint8_t pq_tq = seg[p++];
                int tq = pq_tq & 0x0F;
                if ((pq_tq >> 4) == 0) {
                    if (p + 64 > seg_len) break;
                    for (int j = 0; j < 64; ++j) qts[tq][j] = seg[p + j];
                    qt_valid[tq] = true;
                    p += 64;
                } else {
                    if (p + 128 > seg_len) break;
                    for (int j = 0; j < 64; ++j) {
                        qts[tq][j] = (static_cast<int>(seg[p + 2 * j]) << 8)
                                   | static_cast<int>(seg[p + 2 * j + 1]);
                    }
                    qt_valid[tq] = true;
                    p += 128;
                }
            }
        } else if (marker == 0xC0) {
            if (seg_len < 6) return img;
            height = (static_cast<int>(seg[1]) << 8) | static_cast<int>(seg[2]);
            width = (static_cast<int>(seg[3]) << 8) | static_cast<int>(seg[4]);
            int nf = seg[5];
            if (nf <= 0 || nf > 4 || seg_len < static_cast<size_t>(6 + 3 * nf)) return img;
            n_comps = nf;
            for (int c = 0; c < nf; ++c) {
                comps[c] = {seg[6 + 3 * c], seg[7 + 3 * c] >> 4, seg[7 + 3 * c] & 0x0F, seg[8 + 3 * c]};
            }
        } else if (marker == 0xC4) {
            size_t p = 0;
            while (p + 17 <= seg_len) {
                uint8_t tc_th = seg[p++];
                uint8_t counts[16];
                int tot = 0;
                for (int b = 0; b < 16; ++b) { counts[b] = seg[p + b]; tot += counts[b]; }
                p += 16;
                if (p + static_cast<size_t>(tot) > seg_len) break;
                bool is_ac = (tc_th >> 4) != 0;
                int th = tc_th & 0x0F;
                if (!is_ac) build_huff_table(ws.huff_dc[th], counts, seg + p, tot, false);
                else        build_huff_table(ws.huff_ac[th], counts, seg + p, tot, true);
                p += static_cast<size_t>(tot);
            }
        } else if (marker == 0xDD) {
            if (seg_len >= 2) dri = (static_cast<int>(seg[0]) << 8) | static_cast<int>(seg[1]);
        } else if (marker == 0xDA) {
            if (seg_len < 1) return img;
            int ns = seg[0];
            if (ns <= 0 || ns > 4 || seg_len < static_cast<size_t>(1 + 2 * ns)) return img;
            n_scan = ns;
            for (int c = 0; c < ns; ++c) {
                scan_comps[c] = {seg[1 + 2 * c], seg[2 + 2 * c] >> 4, seg[2 + 2 * c] & 0x0F};
            }
            break;
        }
    }

    if (width <= 0 || height <= 0 || n_comps == 0 || n_scan == 0 || i >= n) return img;

    int max_h = 1, max_v = 1;
    for (int c = 0; c < n_comps; ++c) {
        if (comps[c].h > max_h) max_h = comps[c].h;
        if (comps[c].v > max_v) max_v = comps[c].v;
    }
    int mcu_w = (width + 8 * max_h - 1) / (8 * max_h);
    int mcu_h = (height + 8 * max_v - 1) / (8 * max_v);

    struct PlanEntry {
        int hs, vs;
        float qt_s[25];
        uint8_t* base_buf;
        int stride;
        const HuffTable* dc;
        const HuffTable* ac;
    };
    PlanEntry plan[4];
    for (int ci = 0; ci < n_scan; ++ci) {
        const auto& sc = scan_comps[ci];
        const CompInfo* match = nullptr;
        for (int c = 0; c < n_comps; ++c) if (comps[c].cid == sc.cid) { match = &comps[c]; break; }
        if (!match || !qt_valid[match->qt_id] || !ws.huff_dc[sc.td].valid || !ws.huff_ac[sc.ta].valid) return img;
        plan[ci].hs = match->h;
        plan[ci].vs = match->v;
        for (int k = 0; k < 25; ++k) plan[ci].qt_s[k] = static_cast<float>(qts[match->qt_id][k]) * 0.125f;
        plan[ci].dc = &ws.huff_dc[sc.td];
        plan[ci].ac = &ws.huff_ac[sc.ta];
    }

    int y_hs = plan[0].hs, y_vs = plan[0].vs;
    int c_hs = (n_scan > 1) ? plan[1].hs : 1;
    int c_vs = (n_scan > 1) ? plan[1].vs : 1;
    int y_stride = mcu_w * 4 * y_hs;
    int c_stride = mcu_w * 4 * c_hs;
    size_t y_sz = static_cast<size_t>(mcu_h * 4 * y_vs) * static_cast<size_t>(y_stride);
    size_t c_sz = static_cast<size_t>(mcu_h * 4 * c_vs) * static_cast<size_t>(c_stride);

    img.W = (width + 1) / 2;
    img.H = (height + 1) / 2;
    img.y_stride = y_stride;
    img.c_stride = c_stride;
    img.c_sx = (y_hs == 2 && c_hs == 1) ? 1 : 0;
    img.c_sy = (y_vs == 2 && c_vs == 1) ? 1 : 0;
    img.n_scan = n_scan;

    if (y_sz <= sizeof(ws.y_buf) && c_sz <= sizeof(ws.cb_buf)) {
        img.y_ptr = ws.y_buf;
        img.cb_ptr = ws.cb_buf;
        img.cr_ptr = ws.cr_buf;
    } else {
        ws.hy.resize(y_sz); ws.hcb.resize(c_sz); ws.hcr.resize(c_sz);
        img.y_ptr = ws.hy.data(); img.cb_ptr = ws.hcb.data(); img.cr_ptr = ws.hcr.data();
    }
    if (n_scan < 3) {
        std::memset(img.cb_ptr, 128, c_sz);
        std::memset(img.cr_ptr, 128, c_sz);
    }

    for (int ci = 0; ci < n_scan; ++ci) {
        if (ci == 0) { plan[ci].base_buf = img.y_ptr; plan[ci].stride = y_stride; }
        else if (ci == 1) { plan[ci].base_buf = img.cb_ptr; plan[ci].stride = c_stride; }
        else if (ci == 2) { plan[ci].base_buf = img.cr_ptr; plan[ci].stride = c_stride; }
        else { plan[ci].base_buf = nullptr; plan[ci].stride = 0; }
    }

    const float k2 = T.k2, a1 = T.a1, a3 = T.a3, b1 = T.b1, b3 = T.b3;
    BitReader br{data + i, data + n};
    int dc_pred[4] = {0, 0, 0, 0};

    // Fast unrolled specialization for the overwhelmingly common 4:2:0 Baseline JPEG (no DRI)
    if (n_scan == 3 && dri == 0 &&
        plan[0].hs == 2 && plan[0].vs == 2 &&
        plan[1].hs == 1 && plan[1].vs == 1 &&
        plan[2].hs == 1 && plan[2].vs == 1)
    {
        const HuffTable& ydc = *plan[0].dc; const HuffTable& yac = *plan[0].ac; const float* yqt = plan[0].qt_s;
        const HuffTable& bdc = *plan[1].dc; const HuffTable& bac = *plan[1].ac; const float* bqt = plan[1].qt_s;
        const HuffTable& rdc = *plan[2].dc; const HuffTable& rac = *plan[2].ac; const float* rqt = plan[2].qt_s;
        for (int my = 0; my < mcu_h; ++my) {
            uint8_t* yrow0 = img.y_ptr + static_cast<size_t>(my * 8) * y_stride;
            uint8_t* yrow1 = yrow0 + static_cast<size_t>(4) * y_stride;
            uint8_t* brow = img.cb_ptr + static_cast<size_t>(my * 4) * c_stride;
            uint8_t* rrow = img.cr_ptr + static_cast<size_t>(my * 4) * c_stride;
            for (int mx = 0; mx < mcu_w; ++mx) {
                uint8_t* yd0 = yrow0 + mx * 8;
                uint8_t* yd1 = yrow1 + mx * 8;
                decode_block_4x4(br, ydc, yac, yqt, T.zz_to_4x4, k2, a1, a3, b1, b3, dc_pred[0], yd0, y_stride);
                decode_block_4x4(br, ydc, yac, yqt, T.zz_to_4x4, k2, a1, a3, b1, b3, dc_pred[0], yd0 + 4, y_stride);
                decode_block_4x4(br, ydc, yac, yqt, T.zz_to_4x4, k2, a1, a3, b1, b3, dc_pred[0], yd1, y_stride);
                decode_block_4x4(br, ydc, yac, yqt, T.zz_to_4x4, k2, a1, a3, b1, b3, dc_pred[0], yd1 + 4, y_stride);
                decode_block_4x4(br, bdc, bac, bqt, T.zz_to_4x4, k2, a1, a3, b1, b3, dc_pred[1], brow + mx * 4, c_stride);
                decode_block_4x4(br, rdc, rac, rqt, T.zz_to_4x4, k2, a1, a3, b1, b3, dc_pred[2], rrow + mx * 4, c_stride);
            }
        }
        img.ok = true;
        return img;
    }

    int mcu_done = 0;
    for (int my = 0; my < mcu_h; ++my) {
        for (int mx = 0; mx < mcu_w; ++mx) {
            if (dri > 0 && mcu_done > 0 && (mcu_done % dri) == 0) {
                br.restart();
                dc_pred[0] = dc_pred[1] = dc_pred[2] = dc_pred[3] = 0;
            }
            ++mcu_done;
            for (int ci = 0; ci < n_scan; ++ci) {
                const auto& pe = plan[ci];
                for (int bv = 0; bv < pe.vs; ++bv) {
                    size_t row_base = static_cast<size_t>((my * pe.vs + bv) * 4) * pe.stride + static_cast<size_t>(mx * pe.hs * 4);
                    for (int bh = 0; bh < pe.hs; ++bh) {
                        uint8_t* dst = pe.base_buf ? (pe.base_buf + row_base + bh * 4) : nullptr;
                        decode_block_4x4(br, *pe.dc, *pe.ac, pe.qt_s, T.zz_to_4x4, k2, a1, a3, b1, b3, dc_pred[ci], dst, pe.stride);
                    }
                }
            }
        }
    }
    img.ok = true;
    return img;
}

struct ScoreResult {
    double mm;
    int nv;
    int ninb;
    int run;
};

struct Cand {
    float cy, cx, hv;
};

struct HeapItem {
    double neg_prio;
    int idx, ver;
    double mm;
    int nv, run;

    bool operator>(const HeapItem& o) const {
        if (neg_prio != o.neg_prio) return neg_prio > o.neg_prio;
        if (idx != o.idx) return idx > o.idx;
        if (ver != o.ver) return ver > o.ver;
        if (mm != o.mm) return mm > o.mm;
        if (nv != o.nv) return nv > o.nv;
        return run > o.run;
    }
};

struct LocalPt {
    uint16_t av;
    int16_t yy, xx;
};

int solve_jpeg_bytes(const uint8_t* data, size_t size) {
    const Tables& T = get_tables();
    Workspace& ws = get_ws();

    HalfImage img = decode_jpeg_half(data, size, ws);
    if (!img.ok || img.W < 4 || img.H < 4) return 0;

    const int W = img.W;
    const int H = img.H;
    const int Wm1 = W - 1;
    const int Hm1 = H - 1;
    const int Ys = img.y_stride;
    const int Cs = img.c_stride;
    const int c_sx = img.c_sx;
    const int c_sy = img.c_sy;
    const size_t N = static_cast<size_t>(H) * static_cast<size_t>(W);
    const int wpr = ((W + 63) >> 6) + 1; // +1 guaranteed zero sentinel word at end of each row
    const size_t bit_words = static_cast<size_t>(H) * static_cast<size_t>(wpr);

    const uint8_t* Y = img.y_ptr;
    const uint8_t* Cb_raw = img.cb_ptr;
    const uint8_t* Cr_raw = img.cr_ptr;

    const bool use_static = (W <= MAX_FAST_DIM && H <= MAX_FAST_DIM && wpr <= MAX_FAST_WPR);

    GradI16* grad = nullptr;
    uint16_t* acc = nullptr;
    uint16_t* acc_sm = nullptr;
    CbCr* cbcr = nullptr;
    uint8_t* row_has_vote = nullptr;
    uint8_t* row_has_sm = nullptr;
    BitPlane fg, claimed_full, claimed_rim, vis;

    if (use_static) {
        grad = ws.grad;
        acc = ws.acc;
        acc_sm = ws.acc_sm;
        cbcr = ws.cbcr;
        row_has_vote = ws.row_has_vote;
        row_has_sm = ws.row_has_sm;
        fg = {W, H, wpr, ws.fg_bits};
        claimed_full = {W, H, wpr, ws.cf_bits};
        claimed_rim = {W, H, wpr, ws.cr_bits};
        vis = {W, H, wpr, ws.vis_bits};
        if (ws.dirty) {
            std::memset(fg.bits, 0, bit_words * sizeof(uint64_t));
        }
        // Only clear full planes after fg early-out check below!
    } else {
        ws.hgrad.assign(N, {0, 0});
        ws.hacc.assign(N, 0);
        ws.hacc_sm.assign(N, 0);
        ws.hcbcr.resize(N);
        ws.hrv.assign(H, 0);
        ws.hrsm.assign(H, 0);
        ws.hfg.assign(bit_words, 0ULL);
        ws.hcf.assign(bit_words, 0ULL);
        ws.hcrb.assign(bit_words, 0ULL);
        ws.hvis.assign(bit_words, 0ULL);
        grad = ws.hgrad.data();
        acc = ws.hacc.data();
        acc_sm = ws.hacc_sm.data();
        cbcr = ws.hcbcr.data();
        row_has_vote = ws.hrv.data();
        row_has_sm = ws.hrsm.data();
        fg = {W, H, wpr, ws.hfg.data()};
        claimed_full = {W, H, wpr, ws.hcf.data()};
        claimed_rim = {W, H, wpr, ws.hcrb.data()};
        vis = {W, H, wpr, ws.hvis.data()};
    }

    // Step 2: Foreground bitplane + interleaved CbCr (for cache-local scoring & classification)
    const int cW = (W + (1 << c_sx) - 1) >> c_sx;
    const int cH = (H + (1 << c_sy) - 1) >> c_sy;
    const int cbcr_stride = cW;
    for (int cy = 0; cy < cH; ++cy) {
        const uint8_t* cb_r = Cb_raw + static_cast<size_t>(cy) * Cs;
        const uint8_t* cr_r = Cr_raw + static_cast<size_t>(cy) * Cs;
        CbCr* dst_r = cbcr + static_cast<size_t>(cy) * cbcr_stride;
        for (int cx = 0; cx < cW; ++cx) dst_r[cx] = {cb_r[cx], cr_r[cx]};
    }

    int fg_count = 0;
    int fg_min_y = H, fg_max_y = -1, fg_min_x = W, fg_max_x = -1;

    if (c_sx == 1 && c_sy == 1) {
        const int h_even = H & ~1;
        const int w_even = W & ~1;
        for (int y = 0; y < h_even; y += 2) {
            const uint8_t* yrow0 = Y + static_cast<size_t>(y) * Ys;
            const uint8_t* yrow1 = yrow0 + Ys;
            const CbCr* crow = cbcr + static_cast<size_t>(y >> 1) * cbcr_stride;
            uint64_t* brow0 = fg.bits + y * wpr;
            uint64_t* brow1 = brow0 + wpr;
            for (int x = 0; x < w_even; x += 2) {
                CbCr c = crow[x >> 1];
                int thr = 225 + 2 * (std::abs(static_cast<int>(c.cb) - 128)
                                   + std::abs(static_cast<int>(c.cr) - 128));
                int b00 = (yrow0[x] < thr);
                int b01 = (yrow0[x + 1] < thr);
                int b10 = (yrow1[x] < thr);
                int b11 = (yrow1[x + 1] < thr);
                if (b00 | b01 | b10 | b11) {
                    int wi = x >> 6, sh = x & 63;
                    brow0[wi] |= static_cast<uint64_t>(b00 | (b01 << 1)) << sh;
                    brow1[wi] |= static_cast<uint64_t>(b10 | (b11 << 1)) << sh;
                    fg_count += b00 + b01 + b10 + b11;
                    if (x < fg_min_x) fg_min_x = x;
                    if (x + 1 > fg_max_x) fg_max_x = x + 1;
                    if (b00 | b01) { if (y < fg_min_y) fg_min_y = y; if (y > fg_max_y) fg_max_y = y; }
                    if (b10 | b11) { if (y + 1 < fg_min_y) fg_min_y = y + 1; if (y + 1 > fg_max_y) fg_max_y = y + 1; }
                }
            }
            if (w_even < W) {
                int x = w_even;
                CbCr c = crow[x >> 1];
                int thr = 225 + 2 * (std::abs(static_cast<int>(c.cb) - 128)
                                   + std::abs(static_cast<int>(c.cr) - 128));
                if (yrow0[x] < thr) {
                    fg.set_bit(y, x); ++fg_count;
                    if (y < fg_min_y) fg_min_y = y; if (y > fg_max_y) fg_max_y = y;
                    if (x < fg_min_x) fg_min_x = x; if (x > fg_max_x) fg_max_x = x;
                }
                if (yrow1[x] < thr) {
                    fg.set_bit(y + 1, x); ++fg_count;
                    if (y + 1 < fg_min_y) fg_min_y = y + 1; if (y + 1 > fg_max_y) fg_max_y = y + 1;
                    if (x < fg_min_x) fg_min_x = x; if (x > fg_max_x) fg_max_x = x;
                }
            }
        }
        if (h_even < H) {
            int y = h_even;
            const uint8_t* yrow = Y + static_cast<size_t>(y) * Ys;
            const CbCr* crow = cbcr + static_cast<size_t>(y >> 1) * cbcr_stride;
            for (int x = 0; x < W; ++x) {
                CbCr c = crow[x >> 1];
                int thr = 225 + 2 * (std::abs(static_cast<int>(c.cb) - 128)
                                   + std::abs(static_cast<int>(c.cr) - 128));
                if (yrow[x] < thr) {
                    fg.set_bit(y, x); ++fg_count;
                    if (y < fg_min_y) fg_min_y = y; if (y > fg_max_y) fg_max_y = y;
                    if (x < fg_min_x) fg_min_x = x; if (x > fg_max_x) fg_max_x = x;
                }
            }
        }
    } else {
        for (int y = 0; y < H; ++y) {
            const uint8_t* yrow = Y + static_cast<size_t>(y) * Ys;
            const CbCr* crow = cbcr + static_cast<size_t>(y >> c_sy) * cbcr_stride;
            uint64_t* brow = fg.bits + y * wpr;
            for (int x = 0; x < W; ++x) {
                CbCr c = crow[x >> c_sx];
                int thr = 225 + 2 * (std::abs(static_cast<int>(c.cb) - 128)
                                   + std::abs(static_cast<int>(c.cr) - 128));
                if (yrow[x] < thr) {
                    brow[x >> 6] |= 1ULL << (x & 63);
                    ++fg_count;
                    if (y < fg_min_y) fg_min_y = y; if (y > fg_max_y) fg_max_y = y;
                    if (x < fg_min_x) fg_min_x = x; if (x > fg_max_x) fg_max_x = x;
                }
            }
        }
    }

    if (fg_count < 100) {
        if (use_static) {
            ws.dirty = true;
            ws.prev_H = H; ws.prev_W = W; ws.prev_wpr = wpr;
        }
        return 0;
    }

    if (use_static && ws.dirty) {
        size_t clr_N = static_cast<size_t>(std::max(H, ws.prev_H)) * static_cast<size_t>(std::max(W, ws.prev_W));
        clr_N = std::min(clr_N, static_cast<size_t>(MAX_FAST_DIM * MAX_FAST_DIM));
        std::memset(grad, 0, clr_N * sizeof(GradI16));
        std::memset(acc, 0, clr_N * sizeof(uint16_t));
        std::memset(acc_sm, 0, clr_N * sizeof(uint16_t));
        std::memset(row_has_vote, 0, MAX_FAST_DIM);
        std::memset(row_has_sm, 0, MAX_FAST_DIM);
        size_t clr_b = static_cast<size_t>(std::max(H, ws.prev_H)) * static_cast<size_t>(std::max(wpr, ws.prev_wpr));
        clr_b = std::min(clr_b, static_cast<size_t>(MAX_FAST_DIM * MAX_FAST_WPR));
        std::memset(claimed_full.bits, 0, clr_b * sizeof(uint64_t));
        std::memset(claimed_rim.bits, 0, clr_b * sizeof(uint64_t));
        std::memset(vis.bits, 0, clr_b * sizeof(uint64_t));
    }
    if (use_static) {
        ws.dirty = true;
        ws.prev_H = H; ws.prev_W = W; ws.prev_wpr = wpr;
    }

    // Step 3: Sobel gradient + fast rsqrt Hough voting into uint16_t accumulator
    const int sy0 = std::max(1, fg_min_y - 1);
    const int sy1 = std::min(H - 2, fg_max_y + 1);
    const int sx0 = std::max(1, fg_min_x - 1);
    const int sx1 = std::min(W - 2, fg_max_x + 1);
    const int w_start = sx0 >> 6;
    const int w_end = sx1 >> 6;

    for (int y = sy0; y <= sy1; ++y) {
        const uint8_t* ym1 = Y + static_cast<size_t>(y - 1) * Ys;
        const uint8_t* y0p = ym1 + Ys;
        const uint8_t* yp1 = y0p + Ys;
        const uint64_t* bm1 = fg.bits + (y - 1) * wpr;
        const uint64_t* b0p = bm1 + wpr;
        const uint64_t* bp1 = b0p + wpr;
        GradI16* grow = grad + static_cast<size_t>(y) * W;
        const bool y_safe = (y >= 19 && y < H - 19);
        const float fy = static_cast<float>(y) + 0.5f;

        for (int wi = w_start; wi <= w_end; ++wi) {
            uint64_t m = bm1[wi] | b0p[wi] | bp1[wi] | (b0p[wi] << 1) | (b0p[wi] >> 1);
            if (wi > 0) m |= (b0p[wi - 1] >> 63);
            m |= (b0p[wi + 1] << 63);
            if (m == 0ULL) continue;

            int x_lo = wi << 6;
            if (x_lo < sx0) m &= (~0ULL) << (sx0 - x_lo);
            if (x_lo + 63 > sx1) m &= (~0ULL) >> (x_lo + 63 - sx1);

            while (m != 0ULL) {
                int x = x_lo + ctz64(m);
                m &= m - 1ULL;

                int p00 = ym1[x - 1], p01 = ym1[x], p02 = ym1[x + 1];
                int p10 = y0p[x - 1],               p12 = y0p[x + 1];
                int p20 = yp1[x - 1], p21 = yp1[x], p22 = yp1[x + 1];
                int ix = (p02 + (p12 << 1) + p22) - (p00 + (p10 << 1) + p20);
                int iy = (p20 + (p21 << 1) + p22) - (p00 + (p01 << 1) + p02);
                grow[x] = {static_cast<int16_t>(ix), static_cast<int16_t>(iy)};

                int im2 = ix * ix + iy * iy;
                if (im2 > GRAD_THRESH_I2) {
                    float fm2 = static_cast<float>(im2);
                    float inv_m = fast_rsqrt(fm2);
                    float ux = ix * inv_m;
                    float uy = iy * inv_m;
                    float fm = fm2 * inv_m;
                    float wt = (fm >= GRAD_CAP_F) ? 1.0f : (fm * INV_GRAD_CAP_F);
                    uint16_t w10 = static_cast<uint16_t>(wt * 40.0f + 0.5f);
                    uint16_t w06 = static_cast<uint16_t>(wt * 24.0f + 0.5f);
                    uint16_t w85 = static_cast<uint16_t>(wt * 34.0f + 0.5f);
                    float fx = static_cast<float>(x) + 0.5f;

                    if (CC_LIKELY(y_safe && x >= 19 && x < W - 19)) {
                        int cy1 = static_cast<int>(fy - 17.5f * uy);
                        int cy2 = static_cast<int>(fy - 17.9f * uy);
                        int cy3 = static_cast<int>(fy - 18.3f * uy);
                        int cy4 = static_cast<int>(fy + 15.8f * uy);
                        int cy5 = static_cast<int>(fy + 16.4f * uy);
                        acc[cy1 * W + static_cast<int>(fx - 17.5f * ux)] += w06;
                        acc[cy2 * W + static_cast<int>(fx - 17.9f * ux)] += w10;
                        acc[cy3 * W + static_cast<int>(fx - 18.3f * ux)] += w10;
                        acc[cy4 * W + static_cast<int>(fx + 15.8f * ux)] += w85;
                        acc[cy5 * W + static_cast<int>(fx + 16.4f * ux)] += w85;
                        row_has_vote[cy1] = 1;
                        row_has_vote[cy2] = 1;
                        row_has_vote[cy3] = 1;
                        row_has_vote[cy4] = 1;
                        row_has_vote[cy5] = 1;
                    } else {
                        auto vote = [&](float dist, uint16_t w) {
                            int cx = static_cast<int>(fx + dist * ux);
                            int cy = static_cast<int>(fy + dist * uy);
                            if (static_cast<unsigned>(cx) < static_cast<unsigned>(W) &&
                                static_cast<unsigned>(cy) < static_cast<unsigned>(H)) {
                                acc[cy * W + cx] += w;
                                row_has_vote[cy] = 1;
                            }
                        };
                        vote(-17.5f, w06);
                        vote(-17.9f, w10);
                        vote(-18.3f, w10);
                        vote( 15.8f, w85);
                        vote( 16.4f, w85);
                    }
                }
            }
        }
    }

    // Step 4: Fast 5x5 integer binomial smoothing with L1 ring buffer & empty-row skipping!
    // Stores (sum + 128) >> 8 back? No — for maximum precision keep exact un-divided sum
    // scaled by 256? Wait: 40*256 = 10240 * max_density could exceed uint16! Instead
    // store rounded (sum) / 256 in acc_sm as uint16_t (scaled by 40, step 0.025, zero overflow)
    // — wait, keep `acc_sm` with scale = 40*16 = 640? No, 40*4 = 160 -> max < 40k.
    // Using `(sum) >> 6` keeps 1/640 resolution (~0.00625!), and max <= 160 * 400 = 64000?
    // Safe choice: keep float `acc_sm`? No, check `>> 8` with scale `40` (step 0.025) OR `>> 7` (scale 80, step 0.0125)!
    // Wait: peak threshold is 1.2 (96), neighbor threshold 5.0 (400), cap 14.0 (1120).
    // Even if a single pixel got 800 votes of wt=1.0, 800 * 80 = 64000 (safe in uint16_t, though avg smoothed is < 40 * 80 = 3200!).
    // So >> 7 (scale 80, 1/80 = 0.0125) NEVER overflows and has 8x finer precision than needed!
    {
        static constexpr int KERN_D[5] = {-2, -1, 0, 1, 2};
        static constexpr uint32_t KERN_W[5] = {1U, 4U, 6U, 4U, 1U};
        uint32_t ring_buf[5][MAX_FAST_DIM];
        std::vector<uint32_t> hring;
        uint32_t* ring[5];
        if (W <= MAX_FAST_DIM) {
            for (int r = 0; r < 5; ++r) ring[r] = ring_buf[r];
        } else {
            hring.assign(static_cast<size_t>(5) * W, 0U);
            for (int r = 0; r < 5; ++r) ring[r] = hring.data() + static_cast<size_t>(r) * W;
        }
        uint8_t ring_nz[5] = {0, 0, 0, 0, 0};

        int sm_y0 = std::max(0, fg_min_y - 22);
        int sm_y1 = std::min(H - 1, fg_max_y + 22);

        auto horiz_row = [&](int y) {
            int slot = y % 5;
            uint32_t* dst = ring[slot];
            if (!row_has_vote[y]) {
                ring_nz[slot] = 0;
                return;
            }
            ring_nz[slot] = 1;
            const uint16_t* src = acc + static_cast<size_t>(y) * W;
            // Zero dst first, then compute only near non-zero 4-uint16 chunks!
            std::memset(dst, 0, static_cast<size_t>(W) * sizeof(uint32_t));
            int x = 0;
            while (x + 4 <= W) {
                uint64_t w4;
                std::memcpy(&w4, src + x, 8);
                if (w4 == 0ULL) { x += 4; continue; }
                for (int k = 0; k < 4; ++k) {
                    uint32_t v = src[x + k];
                    if (v != 0U) {
                        int xx = x + k;
                        if (CC_LIKELY(xx >= 2 && xx < W - 2)) {
                            dst[xx - 2] += v;
                            dst[xx - 1] += v << 2;
                            dst[xx]     += v * 6U;
                            dst[xx + 1] += v << 2;
                            dst[xx + 2] += v;
                        } else {
                            for (int t = 0; t < 5; ++t) {
                                int tx = xx + KERN_D[t];
                                if (static_cast<unsigned>(tx) < static_cast<unsigned>(W)) {
                                    dst[tx] += KERN_W[t] * v;
                                }
                            }
                        }
                    }
                }
                x += 4;
            }
            for (; x < W; ++x) {
                uint32_t v = src[x];
                if (v != 0U) {
                    for (int t = 0; t < 5; ++t) {
                        int tx = x + KERN_D[t];
                        if (static_cast<unsigned>(tx) < static_cast<unsigned>(W)) dst[tx] += KERN_W[t] * v;
                    }
                }
            }
            // Apply exact border weight normalization (matches original horizontal pass)
            const int bx[4] = {0, 1, W - 2, W - 1};
            for (int b = 0; b < 4; ++b) {
                int xx = bx[b];
                uint32_t ws_h = 0;
                for (int t = 0; t < 5; ++t) {
                    int tx = xx + KERN_D[t];
                    if (static_cast<unsigned>(tx) < static_cast<unsigned>(W)) ws_h += KERN_W[t];
                }
                dst[xx] = (dst[xx] * 16U + (ws_h >> 1)) / ws_h;
            }
        };

        for (int y = sm_y0; y <= std::min(sm_y0 + 1, sm_y1); ++y) horiz_row(y);
        for (int y = sm_y0; y <= sm_y1; ++y) {
            if (y + 2 <= sm_y1) horiz_row(y + 2);
            int s0 = (y - 2 >= sm_y0) ? ((y - 2) % 5) : -1;
            int s1 = (y - 1 >= sm_y0) ? ((y - 1) % 5) : -1;
            int s2 = y % 5;
            int s3 = (y + 1 <= sm_y1) ? ((y + 1) % 5) : -1;
            int s4 = (y + 2 <= sm_y1) ? ((y + 2) % 5) : -1;
            bool any_nz = (s0 >= 0 && ring_nz[s0]) || (s1 >= 0 && ring_nz[s1]) ||
                          ring_nz[s2] || (s3 >= 0 && ring_nz[s3]) || (s4 >= 0 && ring_nz[s4]);
            if (!any_nz) continue;
            row_has_sm[y] = 1;
            uint16_t* out = acc_sm + static_cast<size_t>(y) * W;
            if (CC_LIKELY(y >= 2 && y < H - 2 && s0 >= 0 && s4 >= 0)) {
                uint32_t nz0 = ring_nz[s0], nz1 = ring_nz[s1], nz2 = ring_nz[s2], nz3 = ring_nz[s3], nz4 = ring_nz[s4];
                const uint32_t* r0 = ring[s0]; const uint32_t* r1 = ring[s1];
                const uint32_t* r2 = ring[s2]; const uint32_t* r3 = ring[s3]; const uint32_t* r4 = ring[s4];
                if (nz0 && nz1 && nz2 && nz3 && nz4) {
                    for (int x = 0; x < W; ++x) {
                        uint32_t v = r0[x] + (r1[x] << 2) + r2[x] * 6U + (r3[x] << 2) + r4[x];
                        out[x] = static_cast<uint16_t>((v + 64U) >> 7);
                    }
                } else {
                    for (int x = 0; x < W; ++x) {
                        uint32_t v = (nz0 ? r0[x] : 0U) + (nz1 ? (r1[x] << 2) : 0U) +
                                     (nz2 ? (r2[x] * 6U) : 0U) + (nz3 ? (r3[x] << 2) : 0U) +
                                     (nz4 ? r4[x] : 0U);
                        out[x] = static_cast<uint16_t>((v + 64U) >> 7);
                    }
                }
            } else {
                uint32_t ws_v = 0;
                const uint32_t* rptrs[5]; uint32_t rw[5]; int nr = 0;
                for (int t = 0; t < 5; ++t) {
                    int yy = y + KERN_D[t];
                    if (static_cast<unsigned>(yy) < static_cast<unsigned>(H)) {
                        ws_v += KERN_W[t];
                        if (yy >= sm_y0 && yy <= sm_y1 && ring_nz[yy % 5]) {
                            rptrs[nr] = ring[yy % 5]; rw[nr] = KERN_W[t]; ++nr;
                        }
                    }
                }
                // Scale = 40 * 16 (from horiz) * 16 (from vert) / 128 = 80 -> mul by 2 / ws_v
                for (int x = 0; x < W; ++x) {
                    uint32_t s = 0;
                    for (int t = 0; t < nr; ++t) s += rw[t] * rptrs[t][x];
                    out[x] = static_cast<uint16_t>((s * 2U + (ws_v >> 1)) / ws_v);
                }
            }
        }
    }

    // Precompute flat-offset SoA ring tables (in interleaved stride-4 early-exit order!)
    RingSoA rt[3];
    for (int ti = 0; ti < 3; ++ti) {
        for (int p = 0; p < N_ANG; ++p) {
            const auto& rs = T.ring_tables_perm[ti][p];
            rt[ti].off_o[p] = rs.dyo * W + rs.dxo;
            rt[ti].off_i[p] = rs.dyi * W + rs.dxi;
            rt[ti].cao[p] = rs.cao; rt[ti].sao[p] = rs.sao;
            rt[ti].cai[p] = rs.cai; rt[ti].sai[p] = rs.sai;
            rt[ti].dyo[p] = rs.dyo; rt[ti].dxo[p] = rs.dxo;
            rt[ti].dyi[p] = rs.dyi; rt[ti].dxi[p] = rs.dxi;
            rt[ti].dym[p] = rs.dym; rt[ti].dxm[p] = rs.dxm;
        }
    }

    // Ultra-fast templated score_cand:
    //   CheckClaimed=false (Pass 1 init): zero claimed_rim loads, nv==ninb, exact early-exit!
    //   CheckClaimed=true  (Pass 1 peel & Pass 2): checks claimed_rim, tracks nv.
    auto score_cand_unclaimed = [&](int cy_i, int cx_i, float min_mm_cut) -> ScoreResult {
        float best_mm = -1.0f;
        float cut = min_mm_cut;
        int best_nv = 0, best_ninb = 1, best_run = 0;
        const int base = cy_i * W + cx_i;
        const bool interior = (cy_i >= 20 && cy_i < H - 20 && cx_i >= 20 && cx_i < W - 20);

        for (int ti = 0; ti < 3; ++ti) {
            const auto& tbl = rt[ti];
            float s_tot = 0.0f;
            int ninb = 0;
            uint64_t good_mask = 0ULL;
            uint64_t chroma_mask = 0ULL;

            if (CC_LIKELY(interior)) {
                ninb = N_ANG;
                const float req = cut * 48.0f;
                bool aborted = false;
                // 4 chunks of 12 interleaved angles -> tight mathematical upper-bound early exit
                for (int blk = 0; blk < 4; ++blk) {
                    int p0 = blk * 12;
                    for (int p = p0; p < p0 + 12; ++p) {
                        const GradI16 go_v = grad[base + tbl.off_o[p]];
                        const GradI16 gi_v = grad[base + tbl.off_i[p]];
                        float so = go_v.gx * tbl.cao[p] + go_v.gy * tbl.sao[p];
                        so = (so > 0.6f) ? 0.6f : ((so < -0.3f) ? -0.3f : so);
                        float si = gi_v.gx * tbl.cai[p] + gi_v.gy * tbl.sai[p];
                        si = (si > 0.4f) ? 0.4f : ((si < -0.2f) ? -0.2f : si);
                        float sc = so + si;
                        s_tot += sc;
                        if (sc > 0.28f) good_mask |= (1ULL << p);
                        if (sc < 0.75f && (so > -0.06f || si > 0.053333335f)) {
                            chroma_mask |= (1ULL << p);
                        }
                    }
                    // Remaining angles can contribute at most 1.0 each; chroma_mask can add at most 0.32 each
                    int rem = 48 - (p0 + 12);
                    if (blk < 3) {
                        float max_poss = s_tot + static_cast<float>(rem) + static_cast<float>(popcnt64(chroma_mask)) * 0.32f;
                        if (max_poss <= req) { aborted = true; break; }
                    }
                }
                if (aborted) continue;

                // Evaluate chroma bonus ONLY if gradient-only score is close enough to beat `req`
                if (chroma_mask) {
                    float max_poss = s_tot + static_cast<float>(popcnt64(chroma_mask)) * 0.32f;
                    if (max_poss <= req) continue;
                    // Also track per-angle sc only for chroma candidates by recomputing just those few set bits
                    uint64_t cm = chroma_mask;
                    while (cm) {
                        int p = ctz64(cm);
                        cm &= cm - 1ULL;
                        int yo = cy_i + tbl.dyo[p], xo = cx_i + tbl.dxo[p];
                        int yi = cy_i + tbl.dyi[p], xi = cx_i + tbl.dxi[p];
                        CbCr co = cbcr[(yo >> c_sy) * cbcr_stride + (xo >> c_sx)];
                        CbCr ci_c = cbcr[(yi >> c_sy) * cbcr_stride + (xi >> c_sx)];
                        int cd = std::abs(static_cast<int>(co.cb) - static_cast<int>(ci_c.cb))
                               + std::abs(static_cast<int>(co.cr) - static_cast<int>(ci_c.cr));
                        if (cd >= 12) {
                            const GradI16 go_v = grad[base + tbl.off_o[p]];
                            const GradI16 gi_v = grad[base + tbl.off_i[p]];
                            float so = go_v.gx * tbl.cao[p] + go_v.gy * tbl.sao[p];
                            so = (so > 0.6f) ? 0.6f : ((so < -0.3f) ? -0.3f : so);
                            float si = gi_v.gx * tbl.cai[p] + gi_v.gy * tbl.sai[p];
                            si = (si > 0.4f) ? 0.4f : ((si < -0.2f) ? -0.2f : si);
                            float sc = so + si;
                            float bonus = (cd - 10) * 0.02f;
                            if (bonus > 0.32f) bonus = 0.32f;
                            float sc_new = std::min(1.0f, sc + bonus);
                            s_tot += (sc_new - sc);
                            if (sc_new > 0.28f) good_mask |= (1ULL << p);
                        }
                    }
                }
            } else {
                for (int p = 0; p < N_ANG; ++p) {
                    int yo = cy_i + tbl.dyo[p], xo = cx_i + tbl.dxo[p];
                    int yi = cy_i + tbl.dyi[p], xi = cx_i + tbl.dxi[p];
                    if (yo >= 1 && yo < Hm1 && xo >= 1 && xo < Wm1 &&
                        yi >= 1 && yi < Hm1 && xi >= 1 && xi < Wm1) {
                        ++ninb;
                        const GradI16 go_v = grad[base + tbl.off_o[p]];
                        const GradI16 gi_v = grad[base + tbl.off_i[p]];
                        float so = go_v.gx * tbl.cao[p] + go_v.gy * tbl.sao[p];
                        so = (so > 0.6f) ? 0.6f : ((so < -0.3f) ? -0.3f : so);
                        float si = gi_v.gx * tbl.cai[p] + gi_v.gy * tbl.sai[p];
                        si = (si > 0.4f) ? 0.4f : ((si < -0.2f) ? -0.2f : si);
                        float sc = so + si;
                        if (sc < 0.75f && (so > -0.06f || si > 0.053333335f)) {
                            CbCr co = cbcr[(yo >> c_sy) * cbcr_stride + (xo >> c_sx)];
                            CbCr ci_c = cbcr[(yi >> c_sy) * cbcr_stride + (xi >> c_sx)];
                            int cd = std::abs(static_cast<int>(co.cb) - static_cast<int>(ci_c.cb))
                                   + std::abs(static_cast<int>(co.cr) - static_cast<int>(ci_c.cr));
                            if (cd >= 12) {
                                float bonus = (cd - 10) * 0.02f;
                                if (bonus > 0.32f) bonus = 0.32f;
                                sc = std::min(1.0f, sc + bonus);
                            }
                        }
                        s_tot += sc;
                        if (sc > 0.28f) good_mask |= (1ULL << p);
                    }
                }
            }

            if (ninb >= P1_MIN_NV) {
                float mm = s_tot / static_cast<float>(ninb);
                if (mm > best_mm && mm > min_mm_cut) {
                    // Unpermute good_mask back to natural angular order 0..47
                    uint64_t nat = 0ULL;
                    uint64_t gm = good_mask;
                    while (gm) {
                        int p = ctz64(gm);
                        gm &= gm - 1ULL;
                        nat |= (1ULL << ANG_PERM[p]);
                    }
                    best_mm = mm;
                    cut = mm;
                    best_nv = ninb;
                    best_ninb = ninb;
                    best_run = max_circ_run_48(nat);
                }
            }
        }
        return {static_cast<double>(best_mm), best_nv, best_ninb, best_run};
    };

    auto score_cand_claimed = [&](int cy_i, int cx_i, int min_nv) -> ScoreResult {
        double best_mm = -1.0;
        int best_nv = 0, best_ninb = 1, best_run = 0;
        const int base = cy_i * W + cx_i;
        const bool interior = (cy_i >= 20 && cy_i < H - 20 && cx_i >= 20 && cx_i < W - 20);

        for (int ti = 0; ti < 3; ++ti) {
            const auto& tbl = rt[ti];
            int nv = 0, ninb = 0;
            float s_tot = 0.0f;
            uint64_t nat_good = 0ULL;

            if (CC_LIKELY(interior)) {
                ninb = N_ANG;
                for (int p = 0; p < N_ANG; ++p) {
                    int yo = cy_i + tbl.dyo[p], xo = cx_i + tbl.dxo[p];
                    if (!claimed_rim.get(cy_i + tbl.dym[p], cx_i + tbl.dxm[p]) &&
                        !claimed_rim.get(yo, xo)) {
                        ++nv;
                        const GradI16 go_v = grad[base + tbl.off_o[p]];
                        const GradI16 gi_v = grad[base + tbl.off_i[p]];
                        float so = go_v.gx * tbl.cao[p] + go_v.gy * tbl.sao[p];
                        so = (so > 0.6f) ? 0.6f : ((so < -0.3f) ? -0.3f : so);
                        float si = gi_v.gx * tbl.cai[p] + gi_v.gy * tbl.sai[p];
                        si = (si > 0.4f) ? 0.4f : ((si < -0.2f) ? -0.2f : si);
                        float sc = so + si;
                        if (sc < 0.75f && (so > -0.06f || si > 0.053333335f)) {
                            int yi = cy_i + tbl.dyi[p], xi = cx_i + tbl.dxi[p];
                            CbCr co = cbcr[(yo >> c_sy) * cbcr_stride + (xo >> c_sx)];
                            CbCr ci_c = cbcr[(yi >> c_sy) * cbcr_stride + (xi >> c_sx)];
                            int cd = std::abs(static_cast<int>(co.cb) - static_cast<int>(ci_c.cb))
                                   + std::abs(static_cast<int>(co.cr) - static_cast<int>(ci_c.cr));
                            if (cd >= 12) {
                                float bonus = (cd - 10) * 0.02f;
                                if (bonus > 0.32f) bonus = 0.32f;
                                sc = std::min(1.0f, sc + bonus);
                            }
                        }
                        s_tot += sc;
                        if (sc > 0.28f) nat_good |= (1ULL << ANG_PERM[p]);
                    }
                }
            } else {
                for (int p = 0; p < N_ANG; ++p) {
                    int yo = cy_i + tbl.dyo[p], xo = cx_i + tbl.dxo[p];
                    int yi = cy_i + tbl.dyi[p], xi = cx_i + tbl.dxi[p];
                    if (yo >= 1 && yo < Hm1 && xo >= 1 && xo < Wm1 &&
                        yi >= 1 && yi < Hm1 && xi >= 1 && xi < Wm1) {
                        ++ninb;
                        if (!claimed_rim.get(cy_i + tbl.dym[p], cx_i + tbl.dxm[p]) &&
                            !claimed_rim.get(yo, xo)) {
                            ++nv;
                            const GradI16 go_v = grad[base + tbl.off_o[p]];
                            const GradI16 gi_v = grad[base + tbl.off_i[p]];
                            float so = go_v.gx * tbl.cao[p] + go_v.gy * tbl.sao[p];
                            so = (so > 0.6f) ? 0.6f : ((so < -0.3f) ? -0.3f : so);
                            float si = gi_v.gx * tbl.cai[p] + gi_v.gy * tbl.sai[p];
                            si = (si > 0.4f) ? 0.4f : ((si < -0.2f) ? -0.2f : si);
                            float sc = so + si;
                            if (sc < 0.75f && (so > -0.06f || si > 0.053333335f)) {
                                CbCr co = cbcr[(yo >> c_sy) * cbcr_stride + (xo >> c_sx)];
                                CbCr ci_c = cbcr[(yi >> c_sy) * cbcr_stride + (xi >> c_sx)];
                                int cd = std::abs(static_cast<int>(co.cb) - static_cast<int>(ci_c.cb))
                                       + std::abs(static_cast<int>(co.cr) - static_cast<int>(ci_c.cr));
                                if (cd >= 12) {
                                    float bonus = (cd - 10) * 0.02f;
                                    if (bonus > 0.32f) bonus = 0.32f;
                                    sc = std::min(1.0f, sc + bonus);
                                }
                            }
                            s_tot += sc;
                            if (sc > 0.28f) nat_good |= (1ULL << ANG_PERM[p]);
                        }
                    }
                }
            }

            if (nv >= min_nv) {
                double mm = static_cast<double>(s_tot) / nv;
                if (mm > best_mm) {
                    best_mm = mm;
                    best_nv = nv;
                    best_ninb = ninb;
                    best_run = max_circ_run_48(nat_good);
                }
            }
        }
        return {best_mm, best_nv, best_ninb, best_run};
    };

    auto check_fg_fill_ok = [&](int cy_i, int cx_i) -> bool {
        if (CC_LIKELY(cy_i >= 15 && cy_i < H - 15 && cx_i >= 15 && cx_i < W - 15)) {
            int bg = 0;
            const int max_bg = T.fill_interior_max_bg;
            for (const auto& ch : T.fill_chords_fast) {
                int span = (ch.x_half << 1) + 1;
                bg += span - fg.count_span_narrow(cy_i + ch.dy, cx_i - ch.x_half, span);
                if (bg > max_bg) return false;
            }
            return true;
        }
        int inb_tot = 0, fg_tot = 0;
        for (const auto& ch : T.fill_chords) {
            int y = cy_i + ch.dy;
            if (static_cast<unsigned>(y) >= static_cast<unsigned>(H)) continue;
            int x0 = std::max(0, cx_i - ch.x_half);
            int x1 = std::min(Wm1, cx_i + ch.x_half);
            if (x0 <= x1) {
                int span = x1 - x0 + 1;
                inb_tot += span;
                fg_tot += fg.count_span_narrow(y, x0, span);
            }
        }
        return inb_tot > 0 && static_cast<double>(fg_tot) >= INNER_FG_FILL_MIN * inb_tot;
    };

    auto priority_key = [](double mm, int nv, int ninb, double hough_v) -> double {
        double hv_bonus = (hough_v >= 14.0) ? 1.0 : (hough_v / 14.0);
        return mm * (0.25 + 0.50 * (static_cast<double>(nv) / ninb) + 0.25 * hv_bonus);
    };

    // Scale constants for uint16_t acc_sm (1.0 -> 80)
    constexpr uint16_t TH_12 = 96;   // 1.2 * 80
    constexpr uint16_t TH_30 = 240;  // 3.0 * 80
    constexpr uint16_t TH_50 = 400;  // 5.0 * 80
    constexpr float INV_SM_SCALE = 1.0f / 80.0f;

    std::vector<Cand> cands;
    cands.reserve(1024);
    std::vector<int> dormant, still_dormant;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;

    // Word-by-word FG peak scan — skips all background pixels 64 at a time!
    for (int y = fg_min_y; y <= fg_max_y; ++y) {
        if (!row_has_sm[y]) continue;
        const uint64_t* frow = fg.bits + y * wpr;
        const uint16_t* srow = acc_sm + static_cast<size_t>(y) * W;
        const uint16_t* srow_m1 = (y > 0) ? (srow - W) : srow;
        const uint16_t* srow_p1 = (y < Hm1) ? (srow + W) : srow;

        for (int wi = (fg_min_x >> 6); wi <= (fg_max_x >> 6); ++wi) {
            uint64_t m = frow[wi];
            if (m == 0ULL) continue;
            int x_lo = wi << 6;
            while (m != 0ULL) {
                int x = x_lo + ctz64(m);
                m &= m - 1ULL;
                uint16_t v = srow[x];
                if (v <= TH_12) continue;

                int x0 = (x == 0) ? 0 : x - 1;
                int x1 = (x == Wm1) ? Wm1 : x + 1;
                if (srow_m1[x0] > v || srow_m1[x] > v || srow_m1[x1] > v ||
                    srow[x0] > v    ||                    srow[x1] > v    ||
                    srow_p1[x0] > v || srow_p1[x] > v || srow_p1[x1] > v) continue;

                int best_cy = y, best_cx = x;
                const bool try_nbrs = (v >= TH_50 || y <= 15 || y >= H - 16 || x <= 15 || x >= W - 16);
                // When v < 3.0 and not checking neighbors, candidates with mm < 0.25 are discarded!
                float min_cut = (v < TH_30 && !try_nbrs) ? 0.249999f : -1.5f;
                ScoreResult best{-2.0, 0, 1, 0};
                if (check_fg_fill_ok(y, x)) {
                    best = score_cand_unclaimed(y, x, min_cut);
                    if (best.mm > min_cut) min_cut = static_cast<float>(best.mm);
                }
                if (try_nbrs) {
                    // For neighbor loop, if we don't care about dormant < 0.25 when v < 3.0, keep min_cut
                    for (int dy = -1; dy <= 1; ++dy) {
                        int ny = y + dy;
                        if (static_cast<unsigned>(ny) >= static_cast<unsigned>(H)) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dy == 0 && dx == 0) continue;
                            int nx = x + dx;
                            if (static_cast<unsigned>(nx) >= static_cast<unsigned>(W)) continue;
                            if (!fg.get(ny, nx)) continue;
                            if (!check_fg_fill_ok(ny, nx)) continue;
                            ScoreResult sr = score_cand_unclaimed(ny, nx, min_cut);
                            if (sr.mm > best.mm) {
                                best = sr;
                                best_cy = ny;
                                best_cx = nx;
                                min_cut = static_cast<float>(sr.mm);
                            }
                        }
                    }
                }
                if (best.mm <= -1.5) continue;
                float hv = static_cast<float>(v) * INV_SM_SCALE;
                int cidx = static_cast<int>(cands.size());
                cands.push_back({static_cast<float>(best_cy), static_cast<float>(best_cx), hv});
                if (best.mm >= 0.25 && best.nv >= P1_MIN_NV) {
                    heap.push({-priority_key(best.mm, best.nv, best.ninb, hv),
                               cidx, 0, best.mm, best.nv, best.run});
                } else if (v >= TH_30) {
                    dormant.push_back(cidx);
                }
            }
        }
    }

    // Store accepted centers in SoA floats for fast linear distance scans
    std::vector<float> acc_y, acc_x;
    acc_y.reserve(512);
    acc_x.reserve(512);

    auto count_unclaimed_disk = [&](int cy_i, int cx_i) -> int {
        int ufg = 0;
        if (CC_LIKELY(cy_i >= 19 && cy_i < H - 19 && cx_i >= 19 && cx_i < W - 19)) {
            for (const auto& ch : T.claim_chords) {
                int span = (ch.x_half << 1) + 1;
                ufg += fg.count_unclaimed_narrow(claimed_full, cy_i + ch.dy, cx_i - ch.x_half, span);
            }
        } else {
            for (const auto& ch : T.claim_chords) {
                int y = cy_i + ch.dy;
                if (static_cast<unsigned>(y) >= static_cast<unsigned>(H)) continue;
                int x0 = std::max(0, cx_i - ch.x_half);
                int x1 = std::min(Wm1, cx_i + ch.x_half);
                if (x0 <= x1) ufg += fg.count_unclaimed_narrow(claimed_full, y, x0, x1 - x0 + 1);
            }
        }
        return ufg;
    };

    auto wake_dormant = [&](float ay, float ax) {
        if (dormant.empty()) return;
        still_dormant.clear();
        int cur_ver = static_cast<int>(acc_y.size());
        for (int cidx : dormant) {
            const Cand& c = cands[cidx];
            float dy = c.cy - ay, dx = c.cx - ax, d2 = dy * dy + dx * dx;
            if (d2 < P1_MIN_DIST_SQ_F) continue;
            if (d2 < 1681.0f) {
                ScoreResult sr = score_cand_claimed(static_cast<int>(c.cy + 0.5f),
                                                    static_cast<int>(c.cx + 0.5f), 4);
                if (sr.mm >= P1_MIN_MM && sr.nv >= 4) {
                    heap.push({-priority_key(sr.mm, sr.nv, sr.ninb, c.hv),
                               cidx, cur_ver, sr.mm, sr.nv, sr.run});
                } else {
                    still_dormant.push_back(cidx);
                }
            } else {
                still_dormant.push_back(cidx);
            }
        }
        dormant.swap(still_dormant);
    };

    // Callers guarantee check_fg_fill_ok(cy_i, cx_i) == true (fg is immutable!)
    auto accept_coin = [&](float cy, float cx, double mm_val, int run_val,
                           float hv_val, bool is_p2) -> bool {
        int cy_i = static_cast<int>(cy + 0.5f);
        int cx_i = static_cast<int>(cx + 0.5f);

        float min_d2 = 1e9f;
        const size_t na = acc_y.size();
        for (size_t k = 0; k < na; ++k) {
            float dy = cy - acc_y[k], dx = cx - acc_x[k];
            float d2 = dy * dy + dx * dx;
            if (d2 < min_d2) min_d2 = d2;
        }
        if (min_d2 < P1_MIN_DIST_SQ_F) return false;

        int ufg_full = count_unclaimed_disk(cy_i, cx_i);
        if (min_d2 < P1_CLOSE_DIST_SQ_F) {
            if (!is_p2) {
                if (ufg_full < 65 || run_val < 5 || mm_val < 0.45 || hv_val < 5.5f) return false;
            } else {
                if (ufg_full < 55 || run_val < 4 || mm_val < 0.28) return false;
            }
        } else if (ufg_full < P1_MIN_UFG) {
            return false;
        }

        acc_y.push_back(cy);
        acc_x.push_back(cx);
        if (CC_LIKELY(cy_i >= 19 && cy_i < H - 19 && cx_i >= 19 && cx_i < W - 19)) {
            for (const auto& ch : T.claim_chords) {
                claimed_full.set_span(cy_i + ch.dy, cx_i - ch.x_half, cx_i + ch.x_half);
            }
            for (const auto& ch : T.rim_claim_chords) {
                claimed_rim.set_span(cy_i + ch.dy, cx_i - ch.x_half, cx_i + ch.x_half);
            }
        } else {
            for (const auto& ch : T.claim_chords) {
                int y = cy_i + ch.dy;
                if (static_cast<unsigned>(y) >= static_cast<unsigned>(H)) continue;
                int x0 = std::max(0, cx_i - ch.x_half);
                int x1 = std::min(Wm1, cx_i + ch.x_half);
                if (x0 <= x1) claimed_full.set_span(y, x0, x1);
            }
            for (const auto& ch : T.rim_claim_chords) {
                int y = cy_i + ch.dy;
                if (static_cast<unsigned>(y) >= static_cast<unsigned>(H)) continue;
                int x0 = std::max(0, cx_i - ch.x_half);
                int x1 = std::min(Wm1, cx_i + ch.x_half);
                if (x0 <= x1) claimed_rim.set_span(y, x0, x1);
            }
        }

        const bool ring_interior = (cy_i >= 20 && cy_i < H - 20 && cx_i >= 20 && cx_i < W - 20);
        if (CC_LIKELY(ring_interior)) {
            for (const auto& off : T.outer_ring_offs) {
                int yy = cy_i + off.dy, xx = cx_i + off.dx;
                const GradI16 g = grad[yy * W + xx];
                int im2 = static_cast<int>(g.gx) * g.gx + static_cast<int>(g.gy) * g.gy;
                if (im2 > 1600) {
                    float dot = g.gx * off.rx + g.gy * off.ry;
                    if (dot > 0.0f && dot * dot > 0.4225f * static_cast<float>(im2)) {
                        claimed_rim.set_bit(yy, xx);
                    }
                }
            }
        } else {
            for (const auto& off : T.outer_ring_offs) {
                int yy = cy_i + off.dy, xx = cx_i + off.dx;
                if (static_cast<unsigned>(yy) < static_cast<unsigned>(H) &&
                    static_cast<unsigned>(xx) < static_cast<unsigned>(W)) {
                    const GradI16 g = grad[yy * W + xx];
                    int im2 = static_cast<int>(g.gx) * g.gx + static_cast<int>(g.gy) * g.gy;
                    if (im2 > 1600) {
                        float dot = g.gx * off.rx + g.gy * off.ry;
                        if (dot > 0.0f && dot * dot > 0.4225f * static_cast<float>(im2)) {
                            claimed_rim.set_bit(yy, xx);
                        }
                    }
                }
            }
        }
        wake_dormant(cy, cx);
        return true;
    };

    // Pass 1: Top-down lazy-heap peeling
    while (!heap.empty()) {
        HeapItem top = heap.top();
        heap.pop();
        const Cand& c = cands[top.idx];
        const size_t na = acc_y.size();
        bool too_close = false;
        for (size_t k = 0; k < na; ++k) {
            float dy = c.cy - acc_y[k];
            if (std::abs(dy) >= 4.5f) continue;
            float dx = c.cx - acc_x[k];
            if (dy * dy + dx * dx < P1_MIN_DIST_SQ_F) { too_close = true; break; }
        }
        if (too_close) continue;

        bool dirty = false;
        for (size_t k = static_cast<size_t>(top.ver); k < na; ++k) {
            float dy = c.cy - acc_y[k];
            if (std::abs(dy) >= 41.0f) continue;
            float dx = c.cx - acc_x[k];
            if (dy * dy + dx * dx < 1681.0f) { dirty = true; break; }
        }
        if (dirty) {
            ScoreResult sr = score_cand_claimed(static_cast<int>(c.cy + 0.5f),
                                                static_cast<int>(c.cx + 0.5f), 4);
            if (sr.mm >= P1_MIN_MM && sr.nv >= 4) {
                heap.push({-priority_key(sr.mm, sr.nv, sr.ninb, c.hv),
                           top.idx, static_cast<int>(na), sr.mm, sr.nv, sr.run});
            }
            continue;
        }
        if (top.mm < P1_MIN_MM) continue;
        accept_coin(c.cy, c.cx, top.mm, top.run, c.hv, false);
    }

    // Pass 2: Iterative Residual Explanation with cached connected components
    {
        struct Comp {
            int area, min_idx, min_y, max_y, min_x, max_x;
            double cy, cx;
            std::vector<int> pixels;
        };
        std::vector<int>& stack = ws.stack;
        stack.reserve(4096);
        std::vector<Comp> comps;
        std::vector<LocalPt> local_pts;
        local_pts.reserve(2048);

        auto bfs_seed = [&](int seed_idx) {
            stack.clear();
            stack.push_back(seed_idx);
            int sy0_c = seed_idx / W, sx0_c = seed_idx - sy0_c * W;
            vis.set_bit(sy0_c, sx0_c);
            int area = 0, min_idx = seed_idx;
            int min_y = sy0_c, max_y = sy0_c, min_x = sx0_c, max_x = sx0_c;
            int64_t sy = 0, sx = 0;
            Comp c;
            while (!stack.empty()) {
                int cur = stack.back();
                stack.pop_back();
                ++area;
                if (cur < min_idx) min_idx = cur;
                int cy_c = cur / W, cx_c = cur - cy_c * W;
                sy += cy_c; sx += cx_c;
                if (cy_c < min_y) min_y = cy_c;
                if (cy_c > max_y) max_y = cy_c;
                if (cx_c < min_x) min_x = cx_c;
                if (cx_c > max_x) max_x = cx_c;
                c.pixels.push_back(cur);

                auto try_push = [&](int ny, int nx, int ni) {
                    size_t off = static_cast<size_t>(ny) * wpr + (nx >> 6);
                    uint64_t bit = 1ULL << (nx & 63);
                    if (((fg.bits[off] & ~claimed_full.bits[off] & ~vis.bits[off]) & bit) != 0ULL) {
                        vis.bits[off] |= bit;
                        stack.push_back(ni);
                    }
                };
                if (cx_c > 0) try_push(cy_c, cx_c - 1, cur - 1);
                if (cx_c + 1 < W) try_push(cy_c, cx_c + 1, cur + 1);
                if (cy_c > 0) try_push(cy_c - 1, cx_c, cur - W);
                if (cy_c + 1 < H) try_push(cy_c + 1, cx_c, cur + W);
            }
            if (area >= P2_MIN_BLOB) {
                c.area = area; c.min_idx = min_idx;
                c.min_y = min_y; c.max_y = max_y;
                c.min_x = min_x; c.max_x = max_x;
                c.cy = static_cast<double>(sy) / area;
                c.cx = static_cast<double>(sx) / area;
                comps.push_back(std::move(c));
            }
        };

        for (int y = fg_min_y; y <= fg_max_y; ++y) {
            size_t row_off = static_cast<size_t>(y) * wpr;
            for (int wi = (fg_min_x >> 6); wi <= (fg_max_x >> 6); ++wi) {
                while (true) {
                    uint64_t m = fg.bits[row_off + wi] & ~claimed_full.bits[row_off + wi] & ~vis.bits[row_off + wi];
                    if (m == 0ULL) break;
                    bfs_seed(y * W + (wi << 6) + ctz64(m));
                }
            }
        }

        std::vector<int> dirty_pixels;
        for (int iter = 0; iter < 40 && !comps.empty(); ++iter) {
            int best_ci = 0;
            for (int ci = 1; ci < static_cast<int>(comps.size()); ++ci) {
                if (comps[ci].area > comps[best_ci].area ||
                    (comps[ci].area == comps[best_ci].area && comps[ci].min_idx < comps[best_ci].min_idx)) {
                    best_ci = ci;
                }
            }
            const int best_area = comps[best_ci].area;
            const double best_cy = comps[best_ci].cy;
            const double best_cx = comps[best_ci].cx;

            int y0 = std::max(0, static_cast<int>(best_cy) - 22);
            int y1 = std::min(H, static_cast<int>(best_cy) + 23);
            int x0 = std::max(0, static_cast<int>(best_cx) - 22);
            int x1 = std::min(W, static_cast<int>(best_cx) + 23);
            local_pts.clear();
            for (int yy = y0; yy < y1; ++yy) {
                double dy_b = yy - best_cy, dy_b2 = dy_b * dy_b;
                const uint64_t* frow = fg.bits + yy * wpr;
                const uint16_t* arow = acc_sm + static_cast<size_t>(yy) * W;
                for (int xx = x0; xx < x1; ++xx) {
                    double dx_b = xx - best_cx;
                    if (dy_b2 + dx_b * dx_b <= 484.0 && fg.get_row(frow, xx)) {
                        local_pts.push_back({arow[xx], static_cast<int16_t>(yy), static_cast<int16_t>(xx)});
                    }
                }
            }
            size_t limit = std::min<size_t>(120, local_pts.size());
            std::partial_sort(local_pts.begin(), local_pts.begin() + limit, local_pts.end(),
                [](const LocalPt& a, const LocalPt& b) {
                    if (a.av != b.av) return a.av > b.av;
                    if (a.yy != b.yy) return a.yy > b.yy;
                    return a.xx > b.xx;
                });

            bool has_best = false;
            double best_sc = 0.0, best_p2_mm = 0.0;
            float best_p2_y = 0.0f, best_p2_x = 0.0f, best_p2_av = 0.0f;
            int best_p2_run = 0;
            const size_t na = acc_y.size();

            for (size_t li = 0; li < limit; ++li) {
                const auto& pt = local_pts[li];
                float py = static_cast<float>(pt.yy), px = static_cast<float>(pt.xx);
                bool too_close = false;
                for (size_t k = 0; k < na; ++k) {
                    float dy = py - acc_y[k];
                    if (std::abs(dy) >= 5.0f) continue;
                    float dx = px - acc_x[k];
                    if (dy * dy + dx * dx < 25.0f) { too_close = true; break; }
                }
                if (too_close) continue;
                if (!check_fg_fill_ok(pt.yy, pt.xx)) continue;
                int cov = count_unclaimed_disk(pt.yy, pt.xx);
                if (cov < P2_MIN_COV) continue;
                ScoreResult sr = score_cand_claimed(pt.yy, pt.xx, P2_MIN_NV);
                if (sr.mm < P2_MIN_MM) continue;
                float avf = static_cast<float>(pt.av) * INV_SM_SCALE;
                double sc = sr.mm * 0.65 + (static_cast<double>(cov) / best_area) * 0.30 + 0.04 * avf;
                if (!has_best || sc > best_sc) {
                    has_best = true;
                    best_sc = sc;
                    best_p2_y = py; best_p2_x = px;
                    best_p2_mm = sr.mm; best_p2_run = sr.run; best_p2_av = avf;
                }
            }

            if (!has_best) break;
            if (!accept_coin(best_p2_y, best_p2_x, best_p2_mm, best_p2_run, best_p2_av, true)) break;

            int py_i = static_cast<int>(best_p2_y + 0.5f);
            int px_i = static_cast<int>(best_p2_x + 0.5f);
            int dy0 = py_i - 19, dy1 = py_i + 19, dx0 = px_i - 19, dx1 = px_i + 19;
            dirty_pixels.clear();
            int write_i = 0;
            for (int ci = 0; ci < static_cast<int>(comps.size()); ++ci) {
                Comp& c = comps[ci];
                if (c.max_y < dy0 || c.min_y > dy1 || c.max_x < dx0 || c.min_x > dx1) {
                    if (write_i != ci) comps[write_i] = std::move(c);
                    ++write_i;
                } else {
                    for (int p : c.pixels) {
                        int py = p / W, px = p - py * W;
                        vis.bits[static_cast<size_t>(py) * wpr + (px >> 6)] &= ~(1ULL << (px & 63));
                    }
                    dirty_pixels.insert(dirty_pixels.end(), c.pixels.begin(), c.pixels.end());
                }
            }
            comps.resize(write_i);
            for (int p : dirty_pixels) {
                int py = p / W, px = p - py * W;
                size_t off = static_cast<size_t>(py) * wpr + (px >> 6);
                uint64_t bit = 1ULL << (px & 63);
                if (((fg.bits[off] & ~claimed_full.bits[off] & ~vis.bits[off]) & bit) != 0ULL) {
                    bfs_seed(p);
                }
            }
        }
    }

    // Step 5b: Shifted-ghost redundancy pruning (local 39x39 bitmask + dirty-coin caching)
    size_t n_acc = acc_y.size();
    if (n_acc > 1) {
        auto full_rim_metrics = [&](int cy_i, int cx_i) -> std::pair<int, double> {
            int best_r = 0;
            double best_m = -1.0;
            const bool interior = (cy_i >= 20 && cy_i < H - 20 && cx_i >= 20 && cx_i < W - 20);
            const int base = cy_i * W + cx_i;
            for (int ti = 0; ti < 3; ++ti) {
                const auto& tbl = rt[ti];
                float s_tot = 0.0f;
                int ninb = 0;
                uint64_t nat_good = 0ULL;
                if (CC_LIKELY(interior)) {
                    ninb = N_ANG;
                    for (int p = 0; p < N_ANG; ++p) {
                        const GradI16 go_v = grad[base + tbl.off_o[p]];
                        const GradI16 gi_v = grad[base + tbl.off_i[p]];
                        float so = go_v.gx * tbl.cao[p] + go_v.gy * tbl.sao[p];
                        so = (so > 0.6f) ? 0.6f : ((so < -0.3f) ? -0.3f : so);
                        float si = gi_v.gx * tbl.cai[p] + gi_v.gy * tbl.sai[p];
                        si = (si > 0.4f) ? 0.4f : ((si < -0.2f) ? -0.2f : si);
                        float sc = so + si;
                        s_tot += sc;
                        if (sc > 0.28f) nat_good |= (1ULL << ANG_PERM[p]);
                    }
                } else {
                    for (int p = 0; p < N_ANG; ++p) {
                        int yo = cy_i + tbl.dyo[p], xo = cx_i + tbl.dxo[p];
                        int yi = cy_i + tbl.dyi[p], xi = cx_i + tbl.dxi[p];
                        if (yo >= 1 && yo < Hm1 && xo >= 1 && xo < Wm1 &&
                            yi >= 1 && yi < Hm1 && xi >= 1 && xi < Wm1) {
                            ++ninb;
                            const GradI16 go_v = grad[base + tbl.off_o[p]];
                            const GradI16 gi_v = grad[base + tbl.off_i[p]];
                            float so = go_v.gx * tbl.cao[p] + go_v.gy * tbl.sao[p];
                            so = (so > 0.6f) ? 0.6f : ((so < -0.3f) ? -0.3f : so);
                            float si = gi_v.gx * tbl.cai[p] + gi_v.gy * tbl.sai[p];
                            si = (si > 0.4f) ? 0.4f : ((si < -0.2f) ? -0.2f : si);
                            float sc = so + si;
                            s_tot += sc;
                            if (sc > 0.28f) nat_good |= (1ULL << ANG_PERM[p]);
                        }
                    }
                }
                int mxr = max_circ_run_48(nat_good);
                double avg = static_cast<double>(s_tot) / std::max(1, ninb);
                if (mxr > best_r || (mxr == best_r && avg > best_m)) {
                    best_r = mxr;
                    best_m = avg;
                }
            }
            return {best_r, best_m};
        };

        std::vector<uint8_t> keep_flags(n_acc, 1);
        std::vector<int> ic_y(n_acc), ic_x(n_acc);
        for (size_t i = 0; i < n_acc; ++i) {
            ic_y[i] = static_cast<int>(acc_y[i] + 0.5f);
            ic_x[i] = static_cast<int>(acc_x[i] + 0.5f);
        }
        // Track only coins that are dirty (initially all) and cache unique fg count
        std::vector<int> cached_uniq(n_acc, -1);
        std::vector<uint8_t> cached_bad_rim(n_acc, 2); // 2 = uncomputed
        std::vector<uint8_t>& need_recheck = ws.comp_dirty;
        need_recheck.assign(n_acc, 1);

        while (true) {
            int prune_idx = -1;
            int prune_uniq = 1000000000;
            for (size_t i = 0; i < n_acc; ++i) {
                if (!keep_flags[i]) continue;
                if (need_recheck[i]) {
                    need_recheck[i] = 0;
                    float yi = acc_y[i], xi = acc_x[i];
                    bool has_close = false;
                    for (size_t j = 0; j < n_acc; ++j) {
                        if (i != j && keep_flags[j]) {
                            float dy = yi - acc_y[j];
                            if (std::abs(dy) >= 12.0f) continue;
                            float dx = xi - acc_x[j];
                            if (dy * dy + dx * dx < 144.0f) { has_close = true; break; }
                        }
                    }
                    if (!has_close) {
                        cached_uniq[i] = 1000000;
                        continue;
                    }
                    int cy_i = ic_y[i], cx_i = ic_x[i];
                    int x_base = cx_i - 19;
                    uint64_t row_mask[39] = {};
                    for (const auto& ch : T.claim_chords) {
                        int y = cy_i + ch.dy;
                        if (static_cast<unsigned>(y) >= static_cast<unsigned>(H)) continue;
                        int gx0 = std::max(0, cx_i - ch.x_half);
                        int gx1 = std::min(Wm1, cx_i + ch.x_half);
                        if (gx0 > gx1) continue;
                        int len = gx1 - gx0 + 1;
                        uint64_t disk_m = (((1ULL << len) - 1ULL) << (gx0 - x_base));
                        const uint64_t* frow = fg.bits + y * wpr;
                        int w0 = gx0 >> 6, sh = gx0 & 63;
                        uint64_t fbits = (frow[w0] >> sh) | (sh ? (frow[w0 + 1] << (64 - sh)) : 0ULL);
                        row_mask[ch.dy + 19] = (fbits << (gx0 - x_base)) & disk_m;
                    }
                    for (size_t j = 0; j < n_acc; ++j) {
                        if (i == j || !keep_flags[j]) continue;
                        int ddy = ic_y[j] - cy_i;
                        if (std::abs(ddy) > 38) continue;
                        int ddx = ic_x[j] - cx_i;
                        if (ddy * ddy + ddx * ddx > 1444) continue;
                        int cx_j = ic_x[j], cy_j = ic_y[j];
                        for (const auto& ch : T.claim_chords) {
                            int li = (cy_j + ch.dy) - (cy_i - 19);
                            if (static_cast<unsigned>(li) >= 39U || row_mask[li] == 0ULL) continue;
                            int lx0 = (cx_j - ch.x_half) - x_base;
                            int lx1 = (cx_j + ch.x_half) - x_base;
                            if (lx1 < 0 || lx0 >= 39) continue;
                            if (lx0 < 0) lx0 = 0;
                            if (lx1 > 38) lx1 = 38;
                            row_mask[li] &= ~(((1ULL << (lx1 - lx0 + 1)) - 1ULL) << lx0);
                        }
                    }
                    int ufg_uniq = 0;
                    for (int li = 0; li < 39; ++li) {
                        if (row_mask[li]) ufg_uniq += popcnt64(row_mask[li]);
                    }
                    cached_uniq[i] = ufg_uniq;
                    if (ufg_uniq < 24 && cached_bad_rim[i] == 2) {
                        auto fm = full_rim_metrics(cy_i, cx_i);
                        cached_bad_rim[i] = (fm.first < 12 || fm.second < 0.50) ? 1 : 0;
                    }
                }
                if (cached_uniq[i] < 24 && cached_bad_rim[i] == 1 && cached_uniq[i] < prune_uniq) {
                    prune_uniq = cached_uniq[i];
                    prune_idx = static_cast<int>(i);
                }
            }
            if (prune_idx == -1) break;
            keep_flags[prune_idx] = 0;
            int py_i = ic_y[prune_idx], px_i = ic_x[prune_idx];
            for (size_t i = 0; i < n_acc; ++i) {
                if (keep_flags[i]) {
                    int ddy = ic_y[i] - py_i, ddx = ic_x[i] - px_i;
                    if (ddy * ddy + ddx * ddx <= 1444) need_recheck[i] = 1;
                }
            }
        }

        size_t w = 0;
        for (size_t i = 0; i < n_acc; ++i) {
            if (keep_flags[i]) { acc_y[w] = acc_y[i]; acc_x[w] = acc_x[i]; ++w; }
        }
        acc_y.resize(w);
        acc_x.resize(w);
        n_acc = w;
    }

    // Step 6: Pairwise z-order occlusion graph (fixed compact adjacency)
    std::vector<std::vector<std::pair<float, float>>> above_nbrs(n_acc);
    auto overlap_rim_score = [&](float ci_y, float ci_x, float other_y, float other_x) -> std::pair<double, int> {
        int cy_i = static_cast<int>(ci_y + 0.5f);
        int cx_i = static_cast<int>(ci_x + 0.5f);
        const int base = cy_i * W + cx_i;
        const bool interior = (cy_i >= 20 && cy_i < H - 20 && cx_i >= 20 && cx_i < W - 20);
        double best_s = -1.0;
        int best_cnt = 0;
        for (int ti = 0; ti < 3; ++ti) {
            const auto& tbl = rt[ti];
            int cnt = 0;
            float tot = 0.0f;
            for (int p = 0; p < N_ANG; ++p) {
                float dym_o = static_cast<float>(cy_i + tbl.dym[p]) - other_y;
                float dxm_o = static_cast<float>(cx_i + tbl.dxm[p]) - other_x;
                if (dym_o * dym_o + dxm_o * dxm_o < 282.24f) {
                    int yo = cy_i + tbl.dyo[p], xo = cx_i + tbl.dxo[p];
                    int yi = cy_i + tbl.dyi[p], xi = cx_i + tbl.dxi[p];
                    if (interior || (yo >= 1 && yo < Hm1 && xo >= 1 && xo < Wm1 &&
                                     yi >= 1 && yi < Hm1 && xi >= 1 && xi < Wm1)) {
                        ++cnt;
                        const GradI16 go_v = grad[base + tbl.off_o[p]];
                        const GradI16 gi_v = grad[base + tbl.off_i[p]];
                        float so = go_v.gx * tbl.cao[p] + go_v.gy * tbl.sao[p];
                        so = (so > 0.6f) ? 0.6f : ((so < -0.3f) ? -0.3f : so);
                        float si = gi_v.gx * tbl.cai[p] + gi_v.gy * tbl.sai[p];
                        si = (si > 0.4f) ? 0.4f : ((si < -0.2f) ? -0.2f : si);
                        float sc_o = so + si;
                        if (sc_o < 0.75f && (so > -0.06f || si > 0.053333335f)) {
                            CbCr co = cbcr[(yo >> c_sy) * cbcr_stride + (xo >> c_sx)];
                            CbCr ci_c = cbcr[(yi >> c_sy) * cbcr_stride + (xi >> c_sx)];
                            int cd = std::abs(static_cast<int>(co.cb) - static_cast<int>(ci_c.cb))
                                   + std::abs(static_cast<int>(co.cr) - static_cast<int>(ci_c.cr));
                            if (cd >= 12) {
                                float bonus = (cd - 10) * 0.02f;
                                if (bonus > 0.32f) bonus = 0.32f;
                                sc_o = std::min(1.0f, sc_o + bonus);
                            }
                        }
                        tot += sc_o;
                    }
                }
            }
            if (cnt > 0) {
                double avg = static_cast<double>(tot) / cnt;
                if (avg > best_s) { best_s = avg; best_cnt = cnt; }
            }
        }
        return {best_s, best_cnt};
    };

    for (size_t i = 0; i < n_acc; ++i) {
        float yi = acc_y[i], xi = acc_x[i];
        for (size_t j = i + 1; j < n_acc; ++j) {
            float yj = acc_y[j], xj = acc_x[j];
            float dy = yi - yj;
            if (std::abs(dy) > 37.1f) continue;
            float dx = xi - xj;
            if (dy * dy + dx * dx <= 1370.0f) {
                auto rsi = overlap_rim_score(yi, xi, yj, xj);
                auto rsj = overlap_rim_score(yj, xj, yi, xi);
                if (rsi.second > 0 && rsj.second > 0) {
                    if (rsi.first > rsj.first + 0.08) above_nbrs[j].push_back({yi, xi});
                    else if (rsj.first > rsi.first + 0.08) above_nbrs[i].push_back({yj, xj});
                    else { above_nbrs[i].push_back({yj, xj}); above_nbrs[j].push_back({yi, xi}); }
                } else {
                    above_nbrs[j].push_back({yi, xi});
                }
            }
        }
    }

    // Step 7: Occlusion-aware denomination classification using chord-bitmask sampling + 256-bin histograms!
    int total_sum = 0;

    auto hist_quantiles = [](const uint16_t h[256], int m, double& out_med, double* out_q25) {
        int mid = m >> 1;
        int q_idx = (m - 1) >> 2;
        int cum = 0;
        int lo = -1, hi = -1, qv = -1;
        for (int b = 0; b < 256; ++b) {
            uint16_t c = h[b];
            if (c == 0) continue;
            int prev = cum;
            cum += c;
            if (out_q25 && qv < 0 && cum > q_idx) qv = b;
            if (lo < 0 && cum >= mid) lo = b;
            if (cum > mid) { hi = b; break; }
            (void)prev;
        }
        out_med = (m & 1) ? static_cast<double>(hi) : 0.5 * (lo + hi);
        if (out_q25) *out_q25 = static_cast<double>(qv);
    };

    auto sample_chords = [&](const std::vector<Chord>& chords, int cy_i, int cx_i,
                             const std::vector<std::pair<float, float>>& ab,
                             bool check_block, double block_r2,
                             uint16_t hy[256], uint16_t hcb[256], uint16_t hcr[256]) -> int {
        std::memset(hy, 0, 256 * sizeof(uint16_t));
        std::memset(hcb, 0, 256 * sizeof(uint16_t));
        std::memset(hcr, 0, 256 * sizeof(uint16_t));
        int cnt = 0;
        int x_base = cx_i - 16; // max chord radius in Step 7 is 16.0 -> width <= 33 <= 64!

        for (const auto& ch : chords) {
            int y = cy_i + ch.dy;
            if (static_cast<unsigned>(y) >= static_cast<unsigned>(H)) continue;
            int gx0 = std::max(0, cx_i - ch.x_half);
            int gx1 = std::min(Wm1, cx_i + ch.x_half);
            if (gx0 > gx1) continue;
            int len = gx1 - gx0 + 1;
            const uint64_t* frow = fg.bits + y * wpr;
            int w0 = gx0 >> 6, sh = gx0 & 63;
            uint64_t fbits = (frow[w0] >> sh) | (sh ? (frow[w0 + 1] << (64 - sh)) : 0ULL);
            uint64_t row_m = (fbits << (gx0 - x_base)) & (((1ULL << len) - 1ULL) << (gx0 - x_base));
            if (row_m == 0ULL) continue;

            if (check_block) {
                for (const auto& nb : ab) {
                    double dy = static_cast<double>(y) - nb.first;
                    double rem = block_r2 - dy * dy;
                    if (rem < 0.0) continue;
                    double dxm = std::sqrt(rem);
                    int bx0 = static_cast<int>(std::ceil(nb.second - dxm));
                    int bx1 = static_cast<int>(std::floor(nb.second + dxm));
                    // Guard against FP boundary edge by checking exact inequality at endpoints
                    while ((bx0 - 1 - nb.second) * (bx0 - 1 - nb.second) <= rem) --bx0;
                    while ((bx0 - nb.second) * (bx0 - nb.second) > rem && bx0 <= bx1) ++bx0;
                    while ((bx1 + 1 - nb.second) * (bx1 + 1 - nb.second) <= rem) ++bx1;
                    while ((bx1 - nb.second) * (bx1 - nb.second) > rem && bx1 >= bx0) --bx1;
                    int lx0 = std::max(0, bx0 - x_base);
                    int lx1 = std::min(32, bx1 - x_base);
                    if (lx0 <= lx1) {
                        row_m &= ~(((1ULL << (lx1 - lx0 + 1)) - 1ULL) << lx0);
                        if (row_m == 0ULL) break;
                    }
                }
                if (row_m == 0ULL) continue;
            }

            const uint8_t* yrow = Y + static_cast<size_t>(y) * Ys;
            const CbCr* crow = cbcr + static_cast<size_t>(y >> c_sy) * cbcr_stride;
            while (row_m != 0ULL) {
                int lx = ctz64(row_m);
                row_m &= row_m - 1ULL;
                int xx = x_base + lx;
                ++hy[yrow[xx]];
                CbCr c = crow[xx >> c_sx];
                ++hcb[c.cb];
                ++hcr[c.cr];
                ++cnt;
            }
        }
        return cnt;
    };

    uint16_t hy[256], hcb[256], hcr[256];
    constexpr double excl_r2 = 19.8 * 19.8;
    for (size_t i = 0; i < n_acc; ++i) {
        int cy_i = static_cast<int>(acc_y[i] + 0.5f);
        int cx_i = static_cast<int>(acc_x[i] + 0.5f);
        const auto& ab = above_nbrs[i];
        bool has_ab = !ab.empty();

        int m = sample_chords(T.core_chords, cy_i, cx_i, ab, has_ab, excl_r2, hy, hcb, hcr);
        if (m < 14) m = sample_chords(T.inner_chords, cy_i, cx_i, ab, has_ab, excl_r2, hy, hcb, hcr);
        if (m < 8)  m = sample_chords(T.inner16_chords, cy_i, cx_i, ab, has_ab, 331.24, hy, hcb, hcr);
        if (m < 5)  m = sample_chords(T.inner_chords, cy_i, cx_i, ab, false, 0.0, hy, hcb, hcr);
        if (m == 0) continue;

        double med_y, med_cb, med_cr, q25_cr;
        hist_quantiles(hy, m, med_y, nullptr);
        hist_quantiles(hcb, m, med_cb, nullptr);
        hist_quantiles(hcr, m, med_cr, &q25_cr);

        double d_white_sq = (med_cb - 128.0) * (med_cb - 128.0)
                          + (med_cr - 128.0) * (med_cr - 128.0);
        double d_coin_sq = 1e30;
        for (int p = 0; p < 3; ++p) {
            double dcb = med_cb - CHROMA_PROTOS[p][0];
            double dcr = med_cr - CHROMA_PROTOS[p][1];
            double d2 = dcb * dcb + dcr * dcr;
            if (d2 < d_coin_sq) d_coin_sq = d2;
        }
        if (d_white_sq < d_coin_sq) continue;

        int val = CLS_VALUES[0];
        double best_z = -1e18;
        for (int k = 0; k < 3; ++k) {
            double z = CLS_WEIGHTS[k][0] * med_cb
                     + CLS_WEIGHTS[k][1] * med_cr
                     + CLS_WEIGHTS[k][2] * q25_cr
                     + CLS_WEIGHTS[k][3] * med_y
                     + CLS_BIAS[k];
            if (z > best_z) { best_z = z; val = CLS_VALUES[k]; }
        }
        total_sum += val;
    }

    return total_sum;
}

} // namespace

int main(int argc, char* argv[]) {
    std::vector<uint8_t> data;
    if (argc > 1) {
        std::FILE* fp = std::fopen(argv[1], "rb");
        if (!fp) return 1;
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (sz > 0) {
            data.resize(static_cast<size_t>(sz));
            size_t got = std::fread(data.data(), 1, static_cast<size_t>(sz), fp);
            data.resize(got);
        }
        std::fclose(fp);
    } else {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        constexpr size_t CHUNK = 65536;
        data.reserve(262144);
        size_t got = 0;
        uint8_t buf[CHUNK];
        while ((got = std::fread(buf, 1, CHUNK, stdin)) > 0) {
            data.insert(data.end(), buf, buf + got);
        }
    }

    std::printf("%d\n", solve_jpeg_bytes(data.data(), data.size()));
    return 0;
}
