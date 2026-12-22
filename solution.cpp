// Standalone Coin Counter v5 solution (pure C++17 standard library only).
//
// Reads a 1000x1000 Baseline JPEG image from stdin (or a file path passed as argv[1])
// and outputs the total sum of Swedish 1, 5, and 10 SEK coins as a single integer.
//
// Direct port of the Python Coin Counter v5 implementation:
// 1. Pure C++ 4x4-IDCT JPEG decoder supporting 4:2:0 / 4:2:2 / 4:4:4 and DRI/RST markers.
// 2. Weight-normalized border smoothing + Hough-weighted peeling priority.
// 3. Directional outer-rim edge claiming for closely overlapping crescent coins.
// 4. Contiguous-arc + full-disk unexplained crescent verification + solid-disk invariant.
// 5. Shifted-ghost redundancy pruning, pairwise z-order occlusion graph, and
//    occlusion-aware denomination classification.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <queue>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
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
constexpr double GRAD_THRESH_SQ = 20.25;
constexpr double GRAD_CAP = 22.0;
constexpr int N_ANG = 48;
constexpr double P1_MIN_MM = 0.28;
constexpr int P1_MIN_NV = 5;
constexpr double P1_MIN_DIST_SQ = 20.25;
constexpr double P1_CLOSE_DIST_SQ = 132.25;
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

struct Offset2D {
    int dy;
    int dx;
};

struct OuterRingOffset {
    int dy;
    int dx;
    double rx;
    double ry;
};

struct RingSample {
    int dyo, dxo;
    int dyi, dxi;
    int dym, dxm;
    double ca, sa;
};

struct Tables {
    int zz_to_4x4[64];
    double m4[4][4];
    int half_pow[17];
    int mask_pow[17];
    std::vector<Offset2D> core_offs;
    std::vector<Offset2D> inner_offs;
    std::vector<Offset2D> fill_offs;
    std::vector<Offset2D> claim_offs;
    std::vector<Offset2D> rim_claim_offs;
    std::vector<OuterRingOffset> outer_ring_offs;
    std::array<std::array<RingSample, N_ANG>, 3> ring_tables;

    static std::vector<Offset2D> make_disk_offsets(double rad) {
        std::vector<Offset2D> res;
        int r_int = static_cast<int>(std::ceil(rad));
        double r2 = rad * rad;
        for (int dy = -r_int; dy <= r_int; ++dy) {
            for (int dx = -r_int; dx <= r_int; ++dx) {
                if (dy * dy + dx * dx <= r2) {
                    res.push_back({dy, dx});
                }
            }
        }
        return res;
    }

    Tables() {
        for (int k = 0; k < 64; ++k) {
            int idx = ZZ_INV[k];
            int r = idx >> 3;
            int c = idx & 7;
            zz_to_4x4[k] = (r < 4 && c < 4) ? (r * 4 + c) : -1;
        }

        const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
        for (int y = 0; y < 4; ++y) {
            for (int u = 0; u < 4; ++u) {
                double cu = (u == 0) ? inv_sqrt2 : 1.0;
                m4[y][u] = 0.5 * cu
                    * std::cos((2 * y + 1) * u * PI / 8.0)
                    * std::cos(u * PI / 16.0);
            }
        }

        half_pow[0] = 0;
        mask_pow[0] = 0;
        for (int s = 1; s <= 16; ++s) {
            half_pow[s] = 1 << (s - 1);
            mask_pow[s] = (1 << s) - 1;
        }

        core_offs = make_disk_offsets(12.2);
        inner_offs = make_disk_offsets(INNER_RADIUS);
        fill_offs = make_disk_offsets(FILL_RADIUS);
        claim_offs = make_disk_offsets(CLAIM_RADIUS);
        rim_claim_offs = make_disk_offsets(RIM_CLAIM_RADIUS);

        for (int dy = -20; dy <= 20; ++dy) {
            for (int dx = -20; dx <= 20; ++dx) {
                int d2 = dy * dy + dx * dx;
                if (d2 >= 289 && d2 <= 385) {
                    double d = std::sqrt(static_cast<double>(d2));
                    outer_ring_offs.push_back({dy, dx, dx / d, dy / d});
                }
            }
        }

        for (int ti = 0; ti < 3; ++ti) {
            double r_in = RING_PAIRS[ti][0];
            double r_out = RING_PAIRS[ti][1];
            double r_mid = 0.5 * (r_in + r_out);
            for (int k = 0; k < N_ANG; ++k) {
                double ang = 2.0 * PI * k / N_ANG;
                double sa = std::sin(ang);
                double ca = std::cos(ang);
                ring_tables[ti][k] = {
                    static_cast<int>(std::llround(r_out * sa)),
                    static_cast<int>(std::llround(r_out * ca)),
                    static_cast<int>(std::llround(r_in * sa)),
                    static_cast<int>(std::llround(r_in * ca)),
                    static_cast<int>(std::llround(r_mid * sa)),
                    static_cast<int>(std::llround(r_mid * ca)),
                    ca,
                    sa
                };
            }
        }
    }
};

const Tables& get_tables() {
    static const Tables T;
    return T;
}

struct HuffLutEntry {
    uint8_t sym = 0;
    uint8_t len = 0; // 0 means invalid / fallback to slow canonical decode
};

struct HuffTable {
    std::array<HuffLutEntry, 1024> lut{};
    std::array<int32_t, 17> maxcode{};
    std::array<int32_t, 17> valoffset{};
    std::vector<uint8_t> symbols;
    bool valid = false;

    HuffTable() {
        maxcode.fill(-1);
        valoffset.fill(0);
    }
};

HuffTable build_huff_table(const uint8_t counts[16], const uint8_t* syms, int total_syms) {
    HuffTable ht;
    ht.symbols.assign(syms, syms + total_syms);
    ht.valid = true;

    int32_t code = 0;
    int32_t idx = 0;
    for (int bits = 1; bits <= 16; ++bits) {
        int cnt = counts[bits - 1];
        if (cnt > 0) {
            ht.valoffset[bits] = idx - code;
            for (int j = 0; j < cnt; ++j) {
                uint8_t sym = (idx < total_syms) ? syms[idx] : 0;
                if (bits <= 10) {
                    int shift = 10 - bits;
                    int base = code << shift;
                    int span = 1 << shift;
                    HuffLutEntry entry{sym, static_cast<uint8_t>(bits)};
                    for (int pad = 0; pad < span; ++pad) {
                        ht.lut[static_cast<size_t>(base | pad)] = entry;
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
    return ht;
}

inline void refill_bits(const uint8_t* ent, size_t ent_size, size_t& pos,
                        uint64_t& bitbuf, int& bitcnt) {
    uint64_t masked = (bitcnt > 0) ? (bitbuf & ((1ULL << bitcnt) - 1ULL)) : 0ULL;
    uint32_t chunk = 0;
    if (pos + 4 <= ent_size) {
        chunk = (static_cast<uint32_t>(ent[pos]) << 24)
              | (static_cast<uint32_t>(ent[pos + 1]) << 16)
              | (static_cast<uint32_t>(ent[pos + 2]) << 8)
              | static_cast<uint32_t>(ent[pos + 3]);
        pos += 4;
    } else {
        for (int b = 0; b < 4; ++b) {
            chunk <<= 8;
            if (pos < ent_size) {
                chunk |= ent[pos++];
            }
        }
    }
    bitbuf = (masked << 32) | chunk;
    bitcnt += 32;
}

inline uint8_t decode_huff_sym(const HuffTable& ht, const uint8_t* ent, size_t ent_size,
                               size_t& pos, uint64_t& bitbuf, int& bitcnt) {
    if (bitcnt < 26) {
        refill_bits(ent, ent_size, pos, bitbuf, bitcnt);
    }
    uint32_t peek = static_cast<uint32_t>((bitbuf >> (bitcnt - 10)) & 1023ULL);
    HuffLutEntry e = ht.lut[peek];
    if (e.len != 0) {
        bitcnt -= e.len;
        return e.sym;
    }
    for (int bl = 11; bl <= 16; ++bl) {
        uint32_t code = static_cast<uint32_t>((bitbuf >> (bitcnt - bl)) & ((1ULL << bl) - 1ULL));
        if (static_cast<int32_t>(code) <= ht.maxcode[bl]) {
            bitcnt -= bl;
            int32_t si = static_cast<int32_t>(code) + ht.valoffset[bl];
            if (si >= 0 && static_cast<size_t>(si) < ht.symbols.size()) {
                return ht.symbols[static_cast<size_t>(si)];
            }
            return 0;
        }
    }
    return 0;
}

std::vector<std::vector<uint8_t>> split_entropy_segments(const uint8_t* raw, size_t raw_len) {
    std::vector<std::vector<uint8_t>> segs;
    std::vector<uint8_t> cur;
    cur.reserve(raw_len + 32);

    size_t p = 0;
    while (p < raw_len) {
        uint8_t b = raw[p];
        if (b != 0xFF) {
            cur.push_back(b);
            ++p;
            continue;
        }
        while (p < raw_len && raw[p] == 0xFF) {
            ++p;
        }
        if (p >= raw_len) {
            break;
        }
        uint8_t m = raw[p];
        if (m == 0x00) {
            cur.push_back(0xFF);
            ++p;
        } else if (m >= 0xD0 && m <= 0xD7) {
            cur.resize(cur.size() + 32, 0);
            segs.push_back(std::move(cur));
            cur = std::vector<uint8_t>();
            cur.reserve(1024);
            ++p;
        } else {
            // EOI (0xD9) or next marker terminates entropy data
            break;
        }
    }
    cur.resize(cur.size() + 32, 0);
    segs.push_back(std::move(cur));
    return segs;
}

struct HalfImage {
    int W = 0;
    int H = 0;
    int y_stride = 0;
    int c_stride = 0;
    int c_sx = 0;
    int c_sy = 0;
    std::vector<uint8_t> y_buf;
    std::vector<uint8_t> cb_buf;
    std::vector<uint8_t> cr_buf;
};

HalfImage decode_jpeg_half(const uint8_t* data, size_t n) {
    HalfImage img;
    if (n < 4 || data[0] != 0xFF || data[1] != 0xD8) {
        return img;
    }

    const Tables& T = get_tables();

    std::array<std::array<int, 64>, 16> qts{};
    std::array<bool, 16> qt_valid{};
    std::array<HuffTable, 16> huff_dc{};
    std::array<HuffTable, 16> huff_ac{};

    int width = 0, height = 0;
    struct CompInfo {
        uint8_t cid;
        int h;
        int v;
        int qt_id;
    };
    struct ScanComp {
        uint8_t cid;
        int td;
        int ta;
    };
    std::vector<CompInfo> comps;
    std::vector<ScanComp> scan_comps;
    int dri = 0;

    size_t i = 2;
    while (i < n) {
        if (data[i] != 0xFF) {
            ++i;
            continue;
        }
        while (i < n && data[i] == 0xFF) {
            ++i;
        }
        if (i >= n) {
            break;
        }
        uint8_t marker = data[i++];
        if (marker == 0xD9) {
            break;
        }
        if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
            continue;
        }
        if (i + 2 > n) {
            break;
        }
        size_t length = (static_cast<size_t>(data[i]) << 8) | static_cast<size_t>(data[i + 1]);
        if (length < 2 || i + length > n) {
            break;
        }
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
            if (seg_len < static_cast<size_t>(6 + 3 * nf)) return img;
            comps.clear();
            for (int c = 0; c < nf; ++c) {
                comps.push_back({
                    seg[6 + 3 * c],
                    seg[7 + 3 * c] >> 4,
                    seg[7 + 3 * c] & 0x0F,
                    seg[8 + 3 * c]
                });
            }
        } else if (marker == 0xC4) {
            size_t p = 0;
            while (p + 17 <= seg_len) {
                uint8_t tc_th = seg[p++];
                uint8_t counts[16];
                int tot = 0;
                for (int b = 0; b < 16; ++b) {
                    counts[b] = seg[p + b];
                    tot += counts[b];
                }
                p += 16;
                if (p + static_cast<size_t>(tot) > seg_len) break;
                HuffTable tbl = build_huff_table(counts, seg + p, tot);
                p += static_cast<size_t>(tot);
                int th = tc_th & 0x0F;
                if ((tc_th >> 4) == 0) {
                    huff_dc[th] = std::move(tbl);
                } else {
                    huff_ac[th] = std::move(tbl);
                }
            }
        } else if (marker == 0xDD) {
            if (seg_len >= 2) {
                dri = (static_cast<int>(seg[0]) << 8) | static_cast<int>(seg[1]);
            }
        } else if (marker == 0xDA) {
            if (seg_len < 1) return img;
            int ns = seg[0];
            if (seg_len < static_cast<size_t>(1 + 2 * ns)) return img;
            scan_comps.clear();
            for (int c = 0; c < ns; ++c) {
                scan_comps.push_back({
                    seg[1 + 2 * c],
                    seg[2 + 2 * c] >> 4,
                    seg[2 + 2 * c] & 0x0F
                });
            }
            break;
        }
    }

    if (width <= 0 || height <= 0 || comps.empty() || scan_comps.empty() || i >= n) {
        return img;
    }

    auto ent_segs = split_entropy_segments(data + i, n - i);
    size_t seg_idx = 0;
    const uint8_t* ent = ent_segs[0].data();
    size_t ent_size = ent_segs[0].size();

    int max_h = 1, max_v = 1;
    for (const auto& c : comps) {
        if (c.h > max_h) max_h = c.h;
        if (c.v > max_v) max_v = c.v;
    }
    int mcu_w = (width + 8 * max_h - 1) / (8 * max_h);
    int mcu_h = (height + 8 * max_v - 1) / (8 * max_v);

    struct PlanEntry {
        int ci;
        int hs;
        int vs;
        const int* qt;
        const HuffTable* dc;
        const HuffTable* ac;
    };
    std::vector<PlanEntry> plan;
    plan.reserve(scan_comps.size());
    for (int ci = 0; ci < static_cast<int>(scan_comps.size()); ++ci) {
        const auto& sc = scan_comps[ci];
        const CompInfo* match = nullptr;
        for (const auto& c : comps) {
            if (c.cid == sc.cid) {
                match = &c;
                break;
            }
        }
        if (!match || match->qt_id < 0 || match->qt_id >= 16 || !qt_valid[match->qt_id]) return img;
        if (sc.td < 0 || sc.td >= 16 || !huff_dc[sc.td].valid) return img;
        if (sc.ta < 0 || sc.ta >= 16 || !huff_ac[sc.ta].valid) return img;
        plan.push_back({ci, match->h, match->v, qts[match->qt_id].data(),
                        &huff_dc[sc.td], &huff_ac[sc.ta]});
    }

    int y_hs = plan[0].hs;
    int y_vs = plan[0].vs;
    int c_hs = (plan.size() > 1) ? plan[1].hs : 1;
    int c_vs = (plan.size() > 1) ? plan[1].vs : 1;
    int c_sx = (y_hs == 2 && c_hs == 1) ? 1 : 0;
    int c_sy = (y_vs == 2 && c_vs == 1) ? 1 : 0;

    int y_stride = mcu_w * 4 * y_hs;
    int c_stride = mcu_w * 4 * c_hs;
    int y_rows = mcu_h * 4 * y_vs;
    int c_rows = mcu_h * 4 * c_vs;

    img.W = (width + 1) / 2;
    img.H = (height + 1) / 2;
    img.y_stride = y_stride;
    img.c_stride = c_stride;
    img.c_sx = c_sx;
    img.c_sy = c_sy;
    img.y_buf.assign(static_cast<size_t>(y_rows) * static_cast<size_t>(y_stride), 0);
    uint8_t chroma_init = (plan.size() < 3) ? 128 : 0;
    img.cb_buf.assign(static_cast<size_t>(c_rows) * static_cast<size_t>(c_stride), chroma_init);
    img.cr_buf.assign(static_cast<size_t>(c_rows) * static_cast<size_t>(c_stride), chroma_init);

    size_t pos = 0;
    uint64_t bitbuf = 0;
    int bitcnt = 0;
    std::vector<int> dc_pred(plan.size(), 0);

    const double m00 = T.m4[0][0], m01 = T.m4[0][1], m02 = T.m4[0][2], m03 = T.m4[0][3];
    const double m10 = T.m4[1][0], m11 = T.m4[1][1], m12 = T.m4[1][2], m13 = T.m4[1][3];
    const double m20 = T.m4[2][0], m21 = T.m4[2][1], m22 = T.m4[2][2], m23 = T.m4[2][3];
    const double m30 = T.m4[3][0], m31 = T.m4[3][1], m32 = T.m4[3][2], m33 = T.m4[3][3];

    int mcu_done = 0;
    for (int my = 0; my < mcu_h; ++my) {
        for (int mx = 0; mx < mcu_w; ++mx) {
            if (dri > 0 && mcu_done > 0 && (mcu_done % dri) == 0) {
                ++seg_idx;
                if (seg_idx < ent_segs.size()) {
                    ent = ent_segs[seg_idx].data();
                    ent_size = ent_segs[seg_idx].size();
                    pos = 0;
                    bitbuf = 0;
                    bitcnt = 0;
                    std::fill(dc_pred.begin(), dc_pred.end(), 0);
                }
            }
            ++mcu_done;

            for (const auto& pe : plan) {
                for (int bv = 0; bv < pe.vs; ++bv) {
                    for (int bh = 0; bh < pe.hs; ++bh) {
                        uint8_t s = decode_huff_sym(*pe.dc, ent, ent_size, pos, bitbuf, bitcnt);
                        if (s) {
                            if (bitcnt < static_cast<int>(s)) {
                                refill_bits(ent, ent_size, pos, bitbuf, bitcnt);
                            }
                            bitcnt -= s;
                            int v = static_cast<int>((bitbuf >> bitcnt) & static_cast<uint64_t>(T.mask_pow[s]));
                            if (v < T.half_pow[s]) {
                                v -= T.mask_pow[s];
                            }
                            dc_pred[pe.ci] += v;
                        }

                        int blk[16] = {};
                        blk[0] = dc_pred[pe.ci] * pe.qt[0];
                        bool has_ac = false;
                        int k = 1;
                        while (k < 64) {
                            uint8_t rs = decode_huff_sym(*pe.ac, ent, ent_size, pos, bitbuf, bitcnt);
                            if (rs == 0) {
                                break;
                            }
                            k += rs >> 4;
                            if (k >= 64) {
                                break;
                            }
                            uint8_t sa = rs & 15;
                            if (sa) {
                                if (bitcnt < static_cast<int>(sa)) {
                                    refill_bits(ent, ent_size, pos, bitbuf, bitcnt);
                                }
                                bitcnt -= sa;
                                int p4 = T.zz_to_4x4[k];
                                if (p4 != -1) {
                                    int v = static_cast<int>((bitbuf >> bitcnt) & static_cast<uint64_t>(T.mask_pow[sa]));
                                    if (v < T.half_pow[sa]) {
                                        v -= T.mask_pow[sa];
                                    }
                                    blk[p4] = v * pe.qt[k];
                                    has_ac = true;
                                }
                            }
                            ++k;
                        }

                        uint8_t* buf = nullptr;
                        int stride = 0;
                        if (pe.ci == 0) {
                            buf = img.y_buf.data();
                            stride = y_stride;
                        } else if (pe.ci == 1) {
                            buf = img.cb_buf.data();
                            stride = c_stride;
                        } else if (pe.ci == 2) {
                            buf = img.cr_buf.data();
                            stride = c_stride;
                        } else {
                            continue;
                        }

                        size_t base = static_cast<size_t>((my * pe.vs + bv) * 4) * static_cast<size_t>(stride)
                                    + static_cast<size_t>((mx * pe.hs + bh) * 4);

                        if (!has_ac) {
                            int val = static_cast<int>(blk[0] * 0.125 + 128.5);
                            uint8_t uval = static_cast<uint8_t>(val < 0 ? 0 : (val > 255 ? 255 : val));
                            buf[base] = buf[base + 1] = buf[base + 2] = buf[base + 3] = uval;
                            size_t r1 = base + static_cast<size_t>(stride);
                            buf[r1] = buf[r1 + 1] = buf[r1 + 2] = buf[r1 + 3] = uval;
                            size_t r2 = r1 + static_cast<size_t>(stride);
                            buf[r2] = buf[r2 + 1] = buf[r2 + 2] = buf[r2 + 3] = uval;
                            size_t r3 = r2 + static_cast<size_t>(stride);
                            buf[r3] = buf[r3 + 1] = buf[r3 + 2] = buf[r3 + 3] = uval;
                            continue;
                        }

                        const double b0 = blk[0],  b1 = blk[1],  b2 = blk[2],  b3 = blk[3];
                        const double b4 = blk[4],  b5 = blk[5],  b6 = blk[6],  b7 = blk[7];
                        const double b8 = blk[8],  b9 = blk[9],  b10 = blk[10], b11 = blk[11];
                        const double b12 = blk[12], b13 = blk[13], b14 = blk[14], b15 = blk[15];

                        const double t00 = m00 * b0 + m01 * b1 + m02 * b2 + m03 * b3;
                        const double t01 = m10 * b0 + m11 * b1 + m12 * b2 + m13 * b3;
                        const double t02 = m20 * b0 + m21 * b1 + m22 * b2 + m23 * b3;
                        const double t03 = m30 * b0 + m31 * b1 + m32 * b2 + m33 * b3;

                        const double t10 = m00 * b4 + m01 * b5 + m02 * b6 + m03 * b7;
                        const double t11 = m10 * b4 + m11 * b5 + m12 * b6 + m13 * b7;
                        const double t12 = m20 * b4 + m21 * b5 + m22 * b6 + m23 * b7;
                        const double t13 = m30 * b4 + m31 * b5 + m32 * b6 + m33 * b7;

                        const double t20 = m00 * b8 + m01 * b9 + m02 * b10 + m03 * b11;
                        const double t21 = m10 * b8 + m11 * b9 + m12 * b10 + m13 * b11;
                        const double t22 = m20 * b8 + m21 * b9 + m22 * b10 + m23 * b11;
                        const double t23 = m30 * b8 + m31 * b9 + m32 * b10 + m33 * b11;

                        const double t30 = m00 * b12 + m01 * b13 + m02 * b14 + m03 * b15;
                        const double t31 = m10 * b12 + m11 * b13 + m12 * b14 + m13 * b15;
                        const double t32 = m20 * b12 + m21 * b13 + m22 * b14 + m23 * b15;
                        const double t33 = m30 * b12 + m31 * b13 + m32 * b14 + m33 * b15;

                        auto clamp_u8 = [](double x) -> uint8_t {
                            int v = static_cast<int>(x + 128.5);
                            return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
                        };

                        for (int ri = 0; ri < 4; ++ri) {
                            double c0 = T.m4[ri][0];
                            double c1 = T.m4[ri][1];
                            double c2 = T.m4[ri][2];
                            double c3 = T.m4[ri][3];
                            size_t off = base + static_cast<size_t>(ri) * static_cast<size_t>(stride);
                            buf[off]     = clamp_u8(c0 * t00 + c1 * t10 + c2 * t20 + c3 * t30);
                            buf[off + 1] = clamp_u8(c0 * t01 + c1 * t11 + c2 * t21 + c3 * t31);
                            buf[off + 2] = clamp_u8(c0 * t02 + c1 * t12 + c2 * t22 + c3 * t32);
                            buf[off + 3] = clamp_u8(c0 * t03 + c1 * t13 + c2 * t23 + c3 * t33);
                        }
                    }
                }
            }
        }
    }

    return img;
}

struct Detection {
    double y;
    double x;
    int val;
};

struct ScoreResult {
    double mm;
    int nv;
    int ninb;
    int run;
};

struct Cand {
    double cy;
    double cx;
    double hv;
};

struct HeapItem {
    double neg_prio;
    int idx;
    int ver;
    double mm;
    int nv;
    int run;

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
    float av;
    int yy;
    int xx;
};

int solve_jpeg_bytes(const uint8_t* data, size_t size, std::vector<Detection>* details = nullptr) {
    if (details) details->clear();
    const Tables& T = get_tables();

    HalfImage img = decode_jpeg_half(data, size);
    const int W = img.W;
    const int H = img.H;
    if (W < 4 || H < 4) {
        return 0;
    }

    const int Ys = img.y_stride;
    const int Cs = img.c_stride;
    const int c_sx = img.c_sx;
    const int c_sy = img.c_sy;
    const uint8_t* Cb = img.cb_buf.data();
    const uint8_t* Cr = img.cr_buf.data();

    std::vector<uint8_t> y_flat_storage;
    const uint8_t* Y_flat = nullptr;
    if (Ys == W) {
        Y_flat = img.y_buf.data();
    } else {
        y_flat_storage.resize(static_cast<size_t>(H) * static_cast<size_t>(W));
        for (int y = 0; y < H; ++y) {
            std::copy_n(img.y_buf.data() + static_cast<size_t>(y) * static_cast<size_t>(Ys),
                        W,
                        y_flat_storage.data() + static_cast<size_t>(y) * static_cast<size_t>(W));
        }
        Y_flat = y_flat_storage.data();
    }

    const size_t N = static_cast<size_t>(H) * static_cast<size_t>(W);
    std::vector<uint8_t> fg(N, 0);
    std::vector<float> gx_arr(N, 0.0f);
    std::vector<float> gy_arr(N, 0.0f);
    std::vector<float> mag_arr(N, 0.0f);
    std::vector<float> acc(N, 0.0f);

    int fg_count = 0;
    for (int y = 0; y < H; ++y) {
        int row = y * W;
        int crow = (y >> c_sy) * Cs;
        for (int x = 0; x < W; ++x) {
            int yv = Y_flat[row + x];
            int cidx = crow + (x >> c_sx);
            int dist = (255 - yv) + 2 * std::abs(static_cast<int>(Cb[cidx]) - 128)
                                  + 2 * std::abs(static_cast<int>(Cr[cidx]) - 128);
            if (dist > BG_THRESH) {
                fg[row + x] = 1;
                ++fg_count;
            }
        }
    }

    if (fg_count < 100) {
        return 0;
    }

    const double inv_cap = 1.0 / GRAD_CAP;
    for (int y = 1; y < H - 1; ++y) {
        int rm1 = (y - 1) * W;
        int r0 = y * W;
        int rp1 = (y + 1) * W;
        for (int x = 1; x < W - 1; ++x) {
            if (!(fg[r0 + x] || fg[r0 + x - 1] || fg[r0 + x + 1] || fg[rm1 + x] || fg[rp1 + x])) {
                continue;
            }
            int p00 = Y_flat[rm1 + x - 1];
            int p01 = Y_flat[rm1 + x];
            int p02 = Y_flat[rm1 + x + 1];
            int p10 = Y_flat[r0 + x - 1];
            int p12 = Y_flat[r0 + x + 1];
            int p20 = Y_flat[rp1 + x - 1];
            int p21 = Y_flat[rp1 + x];
            int p22 = Y_flat[rp1 + x + 1];

            double gx = ((p02 + (p12 << 1) + p22) - (p00 + (p10 << 1) + p20)) * 0.125;
            double gy = ((p20 + (p21 << 1) + p22) - (p00 + (p01 << 1) + p02)) * 0.125;
            int idx = r0 + x;
            gx_arr[idx] = static_cast<float>(gx);
            gy_arr[idx] = static_cast<float>(gy);

            double m2 = gx * gx + gy * gy;
            if (m2 > GRAD_THRESH_SQ) {
                double m = std::sqrt(m2);
                mag_arr[idx] = static_cast<float>(m);
                double inv_m = 1.0 / m;
                double ux = gx * inv_m;
                double uy = gy * inv_m;
                double wt = (m >= GRAD_CAP) ? 1.0 : (m * inv_cap);

                int cx = static_cast<int>(x - 17.5 * ux + 0.5);
                int cy = static_cast<int>(y - 17.5 * uy + 0.5);
                if (cx >= 0 && cx < W && cy >= 0 && cy < H) {
                    acc[cy * W + cx] = static_cast<float>(acc[cy * W + cx] + 0.6 * wt);
                }
                cx = static_cast<int>(x - 17.9 * ux + 0.5);
                cy = static_cast<int>(y - 17.9 * uy + 0.5);
                if (cx >= 0 && cx < W && cy >= 0 && cy < H) {
                    acc[cy * W + cx] = static_cast<float>(acc[cy * W + cx] + wt);
                }
                cx = static_cast<int>(x - 18.3 * ux + 0.5);
                cy = static_cast<int>(y - 18.3 * uy + 0.5);
                if (cx >= 0 && cx < W && cy >= 0 && cy < H) {
                    acc[cy * W + cx] = static_cast<float>(acc[cy * W + cx] + wt);
                }
                double wi = 0.85 * wt;
                cx = static_cast<int>(x + 15.8 * ux + 0.5);
                cy = static_cast<int>(y + 15.8 * uy + 0.5);
                if (cx >= 0 && cx < W && cy >= 0 && cy < H) {
                    acc[cy * W + cx] = static_cast<float>(acc[cy * W + cx] + wi);
                }
                cx = static_cast<int>(x + 16.4 * ux + 0.5);
                cy = static_cast<int>(y + 16.4 * uy + 0.5);
                if (cx >= 0 && cx < W && cy >= 0 && cy < H) {
                    acc[cy * W + cx] = static_cast<float>(acc[cy * W + cx] + wi);
                }
            }
        }
    }

    static constexpr int KERN_D[5] = {-2, -1, 0, 1, 2};
    static constexpr double KERN_W[5] = {1.0, 4.0, 6.0, 4.0, 1.0};

    std::vector<float> tmp(N, 0.0f);
    for (int y = 0; y < H; ++y) {
        int r0 = y * W;
        for (int x = 2; x < W - 2; ++x) {
            double v = acc[r0 + x - 2] + 4.0 * acc[r0 + x - 1] + 6.0 * acc[r0 + x]
                     + 4.0 * acc[r0 + x + 1] + acc[r0 + x + 2];
            if (v > 0.0) {
                tmp[r0 + x] = static_cast<float>(v * 0.0625);
            }
        }
        int bx[4] = {0, 1, W - 2, W - 1};
        for (int b = 0; b < 4; ++b) {
            int x = bx[b];
            double s = 0.0, ws = 0.0;
            for (int t = 0; t < 5; ++t) {
                int xx = x + KERN_D[t];
                if (xx >= 0 && xx < W) {
                    s += KERN_W[t] * acc[r0 + xx];
                    ws += KERN_W[t];
                }
            }
            tmp[r0 + x] = static_cast<float>(s / ws);
        }
    }

    std::vector<float> acc_sm(N, 0.0f);
    int W2 = W + W;
    for (int y = 2; y < H - 2; ++y) {
        int r0 = y * W;
        for (int x = 0; x < W; ++x) {
            int i0 = r0 + x;
            double v = tmp[i0 - W2] + 4.0 * tmp[i0 - W] + 6.0 * tmp[i0]
                     + 4.0 * tmp[i0 + W] + tmp[i0 + W2];
            if (v > 0.0) {
                acc_sm[i0] = static_cast<float>(v * 0.0625);
            }
        }
    }
    int by[4] = {0, 1, H - 2, H - 1};
    for (int b = 0; b < 4; ++b) {
        int y = by[b];
        int r0 = y * W;
        for (int x = 0; x < W; ++x) {
            double s = 0.0, ws = 0.0;
            for (int t = 0; t < 5; ++t) {
                int yy = y + KERN_D[t];
                if (yy >= 0 && yy < H) {
                    s += KERN_W[t] * tmp[yy * W + x];
                    ws += KERN_W[t];
                }
            }
            acc_sm[r0 + x] = static_cast<float>(s / ws);
        }
    }

    std::vector<uint8_t> claimed_full(N, 0);
    std::vector<uint8_t> claimed_rim(N, 0);
    const int Wm1 = W - 1;
    const int Hm1 = H - 1;

    auto score_cand = [&](int cy_i, int cx_i, int min_nv) -> ScoreResult {
        double best_mm = -1.0;
        int best_nv = 0;
        int best_ninb = 1;
        int best_run = 0;
        for (int ti = 0; ti < 3; ++ti) {
            const auto& tbl = T.ring_tables[ti];
            int nv = 0;
            int ninb = 0;
            double s_tot = 0.0;
            int cur_run = 0;
            int max_run = 0;
            int first_run = 0;
            bool in_first = true;
            for (int k = 0; k < N_ANG; ++k) {
                const auto& rs = tbl[k];
                int yo = cy_i + rs.dyo;
                int xo = cx_i + rs.dxo;
                int yi = cy_i + rs.dyi;
                int xi = cx_i + rs.dxi;
                bool good_ang = false;
                if (yo >= 1 && yo < Hm1 && xo >= 1 && xo < Wm1
                 && yi >= 1 && yi < Hm1 && xi >= 1 && xi < Wm1) {
                    ++ninb;
                    int io = yo * W + xo;
                    int im_idx = (cy_i + rs.dym) * W + (cx_i + rs.dxm);
                    if (!claimed_rim[im_idx] && !claimed_rim[io]) {
                        ++nv;
                        int ii = yi * W + xi;
                        double go = gx_arr[io] * rs.ca + gy_arr[io] * rs.sa;
                        double gi = -(gx_arr[ii] * rs.ca + gy_arr[ii] * rs.sa);
                        double so = (go >= 20.0) ? 1.0 : ((go <= -10.0) ? -0.5 : (go * 0.05));
                        double si = (gi >= 15.0) ? 1.0 : ((gi <= -7.5) ? -0.5 : (gi * 0.0666666667));
                        double sc = 0.6 * so + 0.4 * si;
                        if (sc < 0.75 && (go > -2.0 || gi > 2.0)) {
                            int co = (yo >> c_sy) * Cs + (xo >> c_sx);
                            int ci_c = (yi >> c_sy) * Cs + (xi >> c_sx);
                            int cd = std::abs(static_cast<int>(Cb[co]) - static_cast<int>(Cb[ci_c]))
                                   + std::abs(static_cast<int>(Cr[co]) - static_cast<int>(Cr[ci_c]));
                            if (cd >= 12) {
                                sc = std::min(1.0, sc + std::min(0.32, (cd - 10) * 0.02));
                            }
                        }
                        s_tot += sc;
                        if (sc > 0.28) {
                            good_ang = true;
                        }
                    }
                }
                if (good_ang) {
                    ++cur_run;
                    if (cur_run > max_run) max_run = cur_run;
                } else {
                    if (in_first) {
                        first_run = cur_run;
                        in_first = false;
                    }
                    cur_run = 0;
                }
            }
            if (!in_first && cur_run + first_run > max_run) {
                max_run = cur_run + first_run;
            }
            if (nv >= min_nv) {
                double mm = s_tot / nv;
                if (mm > best_mm) {
                    best_mm = mm;
                    best_nv = nv;
                    best_ninb = ninb;
                    best_run = max_run;
                }
            }
        }
        return {best_mm, best_nv, best_ninb, best_run};
    };

    auto check_fg_fill = [&](int cy_i, int cx_i) -> double {
        int inb_tot = 0;
        int fg_tot = 0;
        for (const auto& off : T.fill_offs) {
            int yy = cy_i + off.dy;
            int xx = cx_i + off.dx;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                ++inb_tot;
                if (fg[yy * W + xx]) ++fg_tot;
            }
        }
        return (inb_tot > 0) ? (static_cast<double>(fg_tot) / inb_tot) : 0.0;
    };

    auto priority_key = [](double mm, int nv, int ninb, double hough_v) -> double {
        double hv_bonus = (hough_v >= 14.0) ? 1.0 : (hough_v / 14.0);
        return mm * (0.25 + 0.50 * (static_cast<double>(nv) / ninb) + 0.25 * hv_bonus);
    };

    std::vector<Cand> cands;
    std::vector<int> dormant;
    std::vector<int> still_dormant;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap;

    for (int y = 0; y < H; ++y) {
        int r0 = y * W;
        int y0 = (y == 0) ? 0 : y - 1;
        int y1 = (y == Hm1) ? Hm1 : y + 1;
        for (int x = 0; x < W; ++x) {
            int idx = r0 + x;
            if (!fg[idx]) continue;
            double v = acc_sm[idx];
            if (v <= 1.2) continue;
            int x0 = (x == 0) ? 0 : x - 1;
            int x1 = (x == Wm1) ? Wm1 : x + 1;
            bool is_max = true;
            for (int yy = y0; yy <= y1 && is_max; ++yy) {
                int rr = yy * W;
                for (int xx = x0; xx <= x1; ++xx) {
                    if (acc_sm[rr + xx] > v) {
                        is_max = false;
                        break;
                    }
                }
            }
            if (is_max) {
                int best_cy = y, best_cx = x;
                ScoreResult best{-2.0, 0, 1, 0};
                if (check_fg_fill(y, x) >= INNER_FG_FILL_MIN) {
                    best = score_cand(y, x, P1_MIN_NV);
                }
                if (v >= 5.0 || y <= 15 || y >= H - 16 || x <= 15 || x >= W - 16) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        int ny = y + dy;
                        if (ny < 0 || ny >= H) continue;
                        for (int dx = -1; dx <= 1; ++dx) {
                            if (dy == 0 && dx == 0) continue;
                            int nx = x + dx;
                            if (nx < 0 || nx >= W || !fg[ny * W + nx]) continue;
                            ScoreResult sr = score_cand(ny, nx, P1_MIN_NV);
                            if (sr.mm > best.mm && check_fg_fill(ny, nx) >= INNER_FG_FILL_MIN) {
                                best = sr;
                                best_cy = ny;
                                best_cx = nx;
                            }
                        }
                    }
                }
                if (best.mm <= -1.5) continue;
                int cidx = static_cast<int>(cands.size());
                cands.push_back({static_cast<double>(best_cy), static_cast<double>(best_cx), v});
                if (best.mm >= 0.25 && best.nv >= P1_MIN_NV) {
                    heap.push({-priority_key(best.mm, best.nv, best.ninb, v),
                               cidx, 0, best.mm, best.nv, best.run});
                } else if (v >= 3.0) {
                    dormant.push_back(cidx);
                }
            }
        }
    }

    std::vector<std::pair<double, double>> accepted;

    auto wake_dormant = [&](double ay, double ax) {
        if (dormant.empty()) return;
        still_dormant.clear();
        int cur_ver = static_cast<int>(accepted.size());
        for (int cidx : dormant) {
            const Cand& c = cands[cidx];
            double dy = c.cy - ay;
            double dx = c.cx - ax;
            double d2 = dy * dy + dx * dx;
            if (d2 < P1_MIN_DIST_SQ) continue;
            if (d2 < 1681.0) {
                ScoreResult sr = score_cand(static_cast<int>(c.cy + 0.5),
                                            static_cast<int>(c.cx + 0.5), 4);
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

    auto accept_coin = [&](double cy, double cx, double mm_val, int run_val,
                           double hv_val, bool is_p2) -> bool {
        int cy_i = static_cast<int>(cy + 0.5);
        int cx_i = static_cast<int>(cx + 0.5);
        if (check_fg_fill(cy_i, cx_i) < INNER_FG_FILL_MIN) {
            return false;
        }
        double min_d2 = 1e9;
        for (const auto& a : accepted) {
            double dy = cy - a.first;
            double dx = cx - a.second;
            double d2 = dy * dy + dx * dx;
            if (d2 < min_d2) min_d2 = d2;
        }
        if (min_d2 < P1_MIN_DIST_SQ) {
            return false;
        }

        int ufg_full = 0;
        for (const auto& off : T.claim_offs) {
            int yy = cy_i + off.dy;
            int xx = cx_i + off.dx;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                int ii = yy * W + xx;
                if (fg[ii] && !claimed_full[ii]) ++ufg_full;
            }
        }

        if (min_d2 < P1_CLOSE_DIST_SQ) {
            if (!is_p2) {
                if (ufg_full < 65 || run_val < 5 || mm_val < 0.45 || hv_val < 5.5) {
                    return false;
                }
            } else {
                if (ufg_full < 55 || run_val < 4 || mm_val < 0.28) {
                    return false;
                }
            }
        } else {
            if (ufg_full < P1_MIN_UFG) {
                return false;
            }
        }

        accepted.push_back({cy, cx});
        for (const auto& off : T.claim_offs) {
            int yy = cy_i + off.dy;
            int xx = cx_i + off.dx;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                claimed_full[yy * W + xx] = 1;
            }
        }
        for (const auto& off : T.rim_claim_offs) {
            int yy = cy_i + off.dy;
            int xx = cx_i + off.dx;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                claimed_rim[yy * W + xx] = 1;
            }
        }
        for (const auto& off : T.outer_ring_offs) {
            int yy = cy_i + off.dy;
            int xx = cx_i + off.dx;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                int ii = yy * W + xx;
                double m = mag_arr[ii];
                if (m > 5.0 && (gx_arr[ii] * off.rx + gy_arr[ii] * off.ry) > 0.65 * m) {
                    claimed_rim[ii] = 1;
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
        bool too_close = false;
        for (size_t k = 0; k < accepted.size(); ++k) {
            double dy = c.cy - accepted[k].first;
            double dx = c.cx - accepted[k].second;
            if (dy * dy + dx * dx < P1_MIN_DIST_SQ) {
                too_close = true;
                break;
            }
        }
        if (too_close) continue;

        bool dirty = false;
        for (size_t k = static_cast<size_t>(top.ver); k < accepted.size(); ++k) {
            double dy = c.cy - accepted[k].first;
            double dx = c.cx - accepted[k].second;
            if (dy * dy + dx * dx < 1681.0) {
                dirty = true;
                break;
            }
        }
        if (dirty) {
            ScoreResult sr = score_cand(static_cast<int>(c.cy + 0.5),
                                        static_cast<int>(c.cx + 0.5), 4);
            if (sr.mm >= P1_MIN_MM && sr.nv >= 4) {
                heap.push({-priority_key(sr.mm, sr.nv, sr.ninb, c.hv),
                           top.idx, static_cast<int>(accepted.size()), sr.mm, sr.nv, sr.run});
            }
            continue;
        }
        if (top.mm < P1_MIN_MM) continue;
        accept_coin(c.cy, c.cx, top.mm, top.run, c.hv, false);
    }

    // Pass 2: Iterative Residual Explanation
    std::vector<uint32_t> vis_gen(N, 0);
    uint32_t cur_gen = 0;
    std::vector<int> stack;
    stack.reserve(4096);
    std::vector<LocalPt> local_pts;
    local_pts.reserve(2048);

    for (int iter = 0; iter < 40; ++iter) {
        ++cur_gen;
        int best_area = 0;
        double best_cy = 0.0, best_cx = 0.0;
        for (int y = 0; y < H; ++y) {
            int r0 = y * W;
            for (int x = 0; x < W; ++x) {
                int idx = r0 + x;
                if (fg[idx] && !claimed_full[idx] && vis_gen[idx] != cur_gen) {
                    stack.clear();
                    stack.push_back(idx);
                    vis_gen[idx] = cur_gen;
                    int area = 0;
                    int64_t sy = 0, sx = 0;
                    while (!stack.empty()) {
                        int cur = stack.back();
                        stack.pop_back();
                        ++area;
                        int cy_c = cur / W;
                        int cx_c = cur - cy_c * W;
                        sy += cy_c;
                        sx += cx_c;
                        if (cx_c > 0) {
                            int ni = cur - 1;
                            if (fg[ni] && !claimed_full[ni] && vis_gen[ni] != cur_gen) {
                                vis_gen[ni] = cur_gen;
                                stack.push_back(ni);
                            }
                        }
                        if (cx_c + 1 < W) {
                            int ni = cur + 1;
                            if (fg[ni] && !claimed_full[ni] && vis_gen[ni] != cur_gen) {
                                vis_gen[ni] = cur_gen;
                                stack.push_back(ni);
                            }
                        }
                        if (cy_c > 0) {
                            int ni = cur - W;
                            if (fg[ni] && !claimed_full[ni] && vis_gen[ni] != cur_gen) {
                                vis_gen[ni] = cur_gen;
                                stack.push_back(ni);
                            }
                        }
                        if (cy_c + 1 < H) {
                            int ni = cur + W;
                            if (fg[ni] && !claimed_full[ni] && vis_gen[ni] != cur_gen) {
                                vis_gen[ni] = cur_gen;
                                stack.push_back(ni);
                            }
                        }
                    }
                    if (area >= P2_MIN_BLOB && area > best_area) {
                        best_area = area;
                        best_cy = static_cast<double>(sy) / area;
                        best_cx = static_cast<double>(sx) / area;
                    }
                }
            }
        }

        if (best_area < P2_MIN_BLOB) break;

        int y0 = std::max(0, static_cast<int>(best_cy) - 22);
        int y1 = std::min(H, static_cast<int>(best_cy) + 23);
        int x0 = std::max(0, static_cast<int>(best_cx) - 22);
        int x1 = std::min(W, static_cast<int>(best_cx) + 23);
        local_pts.clear();
        for (int yy = y0; yy < y1; ++yy) {
            double dy_b = yy - best_cy;
            double dy_b2 = dy_b * dy_b;
            int rr = yy * W;
            for (int xx = x0; xx < x1; ++xx) {
                double dx_b = xx - best_cx;
                if (dy_b2 + dx_b * dx_b <= 484.0 && fg[rr + xx]) {
                    local_pts.push_back({acc_sm[rr + xx], yy, xx});
                }
            }
        }
        std::sort(local_pts.begin(), local_pts.end(), [](const LocalPt& a, const LocalPt& b) {
            if (a.av != b.av) return a.av > b.av;
            if (a.yy != b.yy) return a.yy > b.yy;
            return a.xx > b.xx;
        });

        bool has_best = false;
        double best_sc = 0.0, best_p2_y = 0.0, best_p2_x = 0.0, best_p2_mm = 0.0, best_p2_av = 0.0;
        int best_p2_run = 0;

        size_t limit = std::min<size_t>(120, local_pts.size());
        for (size_t li = 0; li < limit; ++li) {
            const auto& pt = local_pts[li];
            bool too_close = false;
            for (const auto& a : accepted) {
                double dy = pt.yy - a.first;
                double dx = pt.xx - a.second;
                if (dy * dy + dx * dx < 25.0) {
                    too_close = true;
                    break;
                }
            }
            if (too_close) continue;
            if (check_fg_fill(pt.yy, pt.xx) < INNER_FG_FILL_MIN) continue;
            ScoreResult sr = score_cand(pt.yy, pt.xx, P2_MIN_NV);
            if (sr.mm < P2_MIN_MM) continue;
            int cov = 0;
            for (const auto& off : T.claim_offs) {
                int ry = pt.yy + off.dy;
                int rx = pt.xx + off.dx;
                if (ry >= 0 && ry < H && rx >= 0 && rx < W) {
                    int ii = ry * W + rx;
                    if (fg[ii] && !claimed_full[ii]) ++cov;
                }
            }
            if (cov >= P2_MIN_COV) {
                double sc = sr.mm * 0.65 + (static_cast<double>(cov) / best_area) * 0.30
                          + 0.04 * pt.av;
                if (!has_best || sc > best_sc) {
                    has_best = true;
                    best_sc = sc;
                    best_p2_y = static_cast<double>(pt.yy);
                    best_p2_x = static_cast<double>(pt.xx);
                    best_p2_mm = sr.mm;
                    best_p2_run = sr.run;
                    best_p2_av = pt.av;
                }
            }
        }

        if (!has_best) break;
        if (!accept_coin(best_p2_y, best_p2_x, best_p2_mm, best_p2_run, best_p2_av, true)) {
            break;
        }
    }

    // Step 5b: Shifted-ghost redundancy pruning
    if (accepted.size() > 1) {
        std::vector<uint16_t> cov_cnt(N, 0);
        for (const auto& a : accepted) {
            int cy_i = static_cast<int>(a.first + 0.5);
            int cx_i = static_cast<int>(a.second + 0.5);
            for (const auto& off : T.claim_offs) {
                int yy = cy_i + off.dy;
                int xx = cx_i + off.dx;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                    ++cov_cnt[yy * W + xx];
                }
            }
        }

        auto full_rim_metrics = [&](int cy_i, int cx_i) -> std::pair<int, double> {
            int best_r = 0;
            double best_m = -1.0;
            for (int ti = 0; ti < 3; ++ti) {
                const auto& tbl = T.ring_tables[ti];
                double s_tot = 0.0;
                int ninb = 0;
                int cur = 0, mxr = 0, fr = 0;
                bool in_f = true;
                for (int k = 0; k < N_ANG; ++k) {
                    const auto& rs = tbl[k];
                    int yo = cy_i + rs.dyo;
                    int xo = cx_i + rs.dxo;
                    int yi = cy_i + rs.dyi;
                    int xi = cx_i + rs.dxi;
                    bool good = false;
                    if (yo >= 1 && yo < Hm1 && xo >= 1 && xo < Wm1
                     && yi >= 1 && yi < Hm1 && xi >= 1 && xi < Wm1) {
                        ++ninb;
                        int io = yo * W + xo;
                        int ii = yi * W + xi;
                        double go = gx_arr[io] * rs.ca + gy_arr[io] * rs.sa;
                        double gi = -(gx_arr[ii] * rs.ca + gy_arr[ii] * rs.sa);
                        double so = (go >= 20.0) ? 1.0 : ((go <= -10.0) ? -0.5 : (go * 0.05));
                        double si = (gi >= 15.0) ? 1.0 : ((gi <= -7.5) ? -0.5 : (gi * 0.0666666667));
                        double sc = 0.6 * so + 0.4 * si;
                        s_tot += sc;
                        if (sc > 0.28) good = true;
                    }
                    if (good) {
                        ++cur;
                        if (cur > mxr) mxr = cur;
                    } else {
                        if (in_f) {
                            fr = cur;
                            in_f = false;
                        }
                        cur = 0;
                    }
                }
                if (!in_f && cur + fr > mxr) mxr = cur + fr;
                double avg = s_tot / std::max(1, ninb);
                if (mxr > best_r || (mxr == best_r && avg > best_m)) {
                    best_r = mxr;
                    best_m = avg;
                }
            }
            return {best_r, best_m};
        };

        std::vector<uint8_t> keep_flags(accepted.size(), 1);
        while (true) {
            int prune_idx = -1;
            int prune_uniq = 1000000000;
            for (size_t i = 0; i < accepted.size(); ++i) {
                if (!keep_flags[i]) continue;
                double yi = accepted[i].first;
                double xi = accepted[i].second;
                bool has_close = false;
                for (size_t j = 0; j < accepted.size(); ++j) {
                    if (i != j && keep_flags[j]) {
                        double dy = yi - accepted[j].first;
                        double dx = xi - accepted[j].second;
                        if (dy * dy + dx * dx < 144.0) {
                            has_close = true;
                            break;
                        }
                    }
                }
                if (!has_close) continue;
                int cy_i = static_cast<int>(yi + 0.5);
                int cx_i = static_cast<int>(xi + 0.5);
                int ufg_uniq = 0;
                for (const auto& off : T.claim_offs) {
                    int yy = cy_i + off.dy;
                    int xx = cx_i + off.dx;
                    if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                        int ii = yy * W + xx;
                        if (fg[ii] && cov_cnt[ii] == 1) ++ufg_uniq;
                    }
                }
                if (ufg_uniq < 24) {
                    auto fm = full_rim_metrics(cy_i, cx_i);
                    if (fm.first < 12 || fm.second < 0.50) {
                        if (ufg_uniq < prune_uniq) {
                            prune_uniq = ufg_uniq;
                            prune_idx = static_cast<int>(i);
                        }
                    }
                }
            }
            if (prune_idx == -1) break;
            keep_flags[prune_idx] = 0;
            int py_i = static_cast<int>(accepted[prune_idx].first + 0.5);
            int px_i = static_cast<int>(accepted[prune_idx].second + 0.5);
            for (const auto& off : T.claim_offs) {
                int yy = py_i + off.dy;
                int xx = px_i + off.dx;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                    --cov_cnt[yy * W + xx];
                }
            }
        }
        std::vector<std::pair<double, double>> filtered;
        filtered.reserve(accepted.size());
        for (size_t i = 0; i < accepted.size(); ++i) {
            if (keep_flags[i]) filtered.push_back(accepted[i]);
        }
        accepted.swap(filtered);
    }

    // Step 6: Pairwise z-order occlusion graph
    const size_t n_acc = accepted.size();
    std::vector<std::vector<std::pair<double, double>>> above_nbrs(n_acc);

    auto overlap_rim_score = [&](double ci_y, double ci_x,
                                 double other_y, double other_x) -> std::pair<double, int> {
        int cy_i = static_cast<int>(ci_y + 0.5);
        int cx_i = static_cast<int>(ci_x + 0.5);
        double best_s = -1.0;
        int best_cnt = 0;
        for (int ti = 0; ti < 3; ++ti) {
            const auto& tbl = T.ring_tables[ti];
            int cnt = 0;
            double tot = 0.0;
            for (int k = 0; k < N_ANG; ++k) {
                const auto& rs = tbl[k];
                int ym = cy_i + rs.dym;
                int xm = cx_i + rs.dxm;
                double dym_o = ym - other_y;
                double dxm_o = xm - other_x;
                if (dym_o * dym_o + dxm_o * dxm_o < 282.24) {
                    int yo = cy_i + rs.dyo;
                    int xo = cx_i + rs.dxo;
                    int yi = cy_i + rs.dyi;
                    int xi = cx_i + rs.dxi;
                    if (yo >= 1 && yo < Hm1 && xo >= 1 && xo < Wm1
                     && yi >= 1 && yi < Hm1 && xi >= 1 && xi < Wm1) {
                        ++cnt;
                        int io = yo * W + xo;
                        int ii = yi * W + xi;
                        double go = gx_arr[io] * rs.ca + gy_arr[io] * rs.sa;
                        double gi = -(gx_arr[ii] * rs.ca + gy_arr[ii] * rs.sa);
                        double so = (go >= 20.0) ? 1.0 : ((go <= -10.0) ? -0.5 : (go * 0.05));
                        double si = (gi >= 15.0) ? 1.0 : ((gi <= -7.5) ? -0.5 : (gi * 0.0666666667));
                        double sc_o = 0.6 * so + 0.4 * si;
                        if (sc_o < 0.75 && (go > -2.0 || gi > 2.0)) {
                            int co = (yo >> c_sy) * Cs + (xo >> c_sx);
                            int ci_c = (yi >> c_sy) * Cs + (xi >> c_sx);
                            int cd = std::abs(static_cast<int>(Cb[co]) - static_cast<int>(Cb[ci_c]))
                                   + std::abs(static_cast<int>(Cr[co]) - static_cast<int>(Cr[ci_c]));
                            if (cd >= 12) {
                                sc_o = std::min(1.0, sc_o + std::min(0.32, (cd - 10) * 0.02));
                            }
                        }
                        tot += sc_o;
                    }
                }
            }
            if (cnt > 0) {
                double avg = tot / cnt;
                if (avg > best_s) {
                    best_s = avg;
                    best_cnt = cnt;
                }
            }
        }
        return {best_s, best_cnt};
    };

    for (size_t i = 0; i < n_acc; ++i) {
        double yi = accepted[i].first;
        double xi = accepted[i].second;
        for (size_t j = i + 1; j < n_acc; ++j) {
            double yj = accepted[j].first;
            double xj = accepted[j].second;
            double dy = yi - yj;
            double dx = xi - xj;
            if (dy * dy + dx * dx <= 1370.0) {
                auto rsi = overlap_rim_score(yi, xi, yj, xj);
                auto rsj = overlap_rim_score(yj, xj, yi, xi);
                if (rsi.second > 0 && rsj.second > 0) {
                    if (rsi.first > rsj.first + 0.08) {
                        above_nbrs[j].push_back({yi, xi});
                    } else if (rsj.first > rsi.first + 0.08) {
                        above_nbrs[i].push_back({yj, xj});
                    } else {
                        above_nbrs[i].push_back({yj, xj});
                        above_nbrs[j].push_back({yi, xi});
                    }
                } else {
                    above_nbrs[j].push_back({yi, xi});
                }
            }
        }
    }

    // Step 7: Occlusion-aware denomination classification
    constexpr double excl_r2 = 19.8 * 19.8;
    int total_sum = 0;
    std::vector<uint8_t> ys, cbs, crs;
    ys.reserve(1024);
    cbs.reserve(1024);
    crs.reserve(1024);

    for (size_t i = 0; i < n_acc; ++i) {
        double cy = accepted[i].first;
        double cx = accepted[i].second;
        int cy_i = static_cast<int>(cy + 0.5);
        int cx_i = static_cast<int>(cx + 0.5);
        const auto& ab = above_nbrs[i];
        ys.clear();
        cbs.clear();
        crs.clear();

        // Tier 1: Pure interior core (r <= 12.2) strictly outside ABOVE neighbors
        for (const auto& off : T.core_offs) {
            int yy = cy_i + off.dy;
            int xx = cx_i + off.dx;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                int idx = yy * W + xx;
                if (fg[idx]) {
                    bool blocked = false;
                    for (const auto& nb : ab) {
                        double dy = yy - nb.first;
                        double dx = xx - nb.second;
                        if (dy * dy + dx * dx <= excl_r2) {
                            blocked = true;
                            break;
                        }
                    }
                    if (!blocked) {
                        ys.push_back(Y_flat[idx]);
                        int cidx = (yy >> c_sy) * Cs + (xx >> c_sx);
                        cbs.push_back(Cb[cidx]);
                        crs.push_back(Cr[cidx]);
                    }
                }
            }
        }

        // Tier 2: Expand to r <= 14.8 outside ABOVE neighbors if core is small
        if (ys.size() < 14) {
            ys.clear();
            cbs.clear();
            crs.clear();
            for (const auto& off : T.inner_offs) {
                int yy = cy_i + off.dy;
                int xx = cx_i + off.dx;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                    int idx = yy * W + xx;
                    if (fg[idx]) {
                        bool blocked = false;
                        for (const auto& nb : ab) {
                            double dy = yy - nb.first;
                            double dx = xx - nb.second;
                            if (dy * dy + dx * dx <= excl_r2) {
                                blocked = true;
                                break;
                            }
                        }
                        if (!blocked) {
                            ys.push_back(Y_flat[idx]);
                            int cidx = (yy >> c_sy) * Cs + (xx >> c_sx);
                            cbs.push_back(Cb[cidx]);
                            crs.push_back(Cr[cidx]);
                        }
                    }
                }
            }
        }

        // Tier 3: Narrow crescent fallback up to r <= 16.0 outside ABOVE neighbors (r > 18.2)
        if (ys.size() < 8) {
            ys.clear();
            cbs.clear();
            crs.clear();
            for (const auto& off : T.claim_offs) {
                if (off.dy * off.dy + off.dx * off.dx > 256) continue;
                int yy = cy_i + off.dy;
                int xx = cx_i + off.dx;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                    int idx = yy * W + xx;
                    if (fg[idx]) {
                        bool blocked = false;
                        for (const auto& nb : ab) {
                            double dy = yy - nb.first;
                            double dx = xx - nb.second;
                            if (dy * dy + dx * dx <= 331.24) {
                                blocked = true;
                                break;
                            }
                        }
                        if (!blocked) {
                            ys.push_back(Y_flat[idx]);
                            int cidx = (yy >> c_sy) * Cs + (xx >> c_sx);
                            cbs.push_back(Cb[cidx]);
                            crs.push_back(Cr[cidx]);
                        }
                    }
                }
            }
        }

        // Tier 4: Unoccluded fallback inside r <= 14.8
        if (ys.size() < 5) {
            for (const auto& off : T.inner_offs) {
                int yy = cy_i + off.dy;
                int xx = cx_i + off.dx;
                if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                    int idx = yy * W + xx;
                    if (fg[idx]) {
                        ys.push_back(Y_flat[idx]);
                        int cidx = (yy >> c_sy) * Cs + (xx >> c_sx);
                        cbs.push_back(Cb[cidx]);
                        crs.push_back(Cr[cidx]);
                    }
                }
            }
        }

        if (ys.empty()) continue;

        std::sort(ys.begin(), ys.end());
        std::sort(cbs.begin(), cbs.end());
        std::sort(crs.begin(), crs.end());

        size_t m = ys.size();
        size_t mid = m >> 1;
        double med_y  = (m & 1) ? static_cast<double>(ys[mid])  : 0.5 * (ys[mid - 1] + ys[mid]);
        double med_cb = (m & 1) ? static_cast<double>(cbs[mid]) : 0.5 * (cbs[mid - 1] + cbs[mid]);
        double med_cr = (m & 1) ? static_cast<double>(crs[mid]) : 0.5 * (crs[mid - 1] + crs[mid]);
        double q25_cr = static_cast<double>(crs[(m - 1) >> 2]);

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
            if (z > best_z) {
                best_z = z;
                val = CLS_VALUES[k];
            }
        }

        total_sum += val;
        if (details) {
            details->push_back({cy * 2.0, cx * 2.0, val});
        }
    }

    return total_sum;
}

} // namespace

int main(int argc, char* argv[]) {
    std::vector<uint8_t> data;
    if (argc > 1) {
        std::ifstream f(argv[1], std::ios::binary | std::ios::ate);
        if (!f) {
            return 1;
        }
        std::streamsize sz = f.tellg();
        if (sz > 0) {
            data.resize(static_cast<size_t>(sz));
            f.seekg(0, std::ios::beg);
            f.read(reinterpret_cast<char*>(data.data()), sz);
        }
    } else {
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
#endif
        uint8_t buf[65536];
        size_t got = 0;
        while ((got = std::fread(buf, 1, sizeof(buf), stdin)) > 0) {
            data.insert(data.end(), buf, buf + got);
        }
    }

    std::cout << solve_jpeg_bytes(data.data(), data.size()) << '\n';
    return 0;
}
