#!/usr/bin/env python3
"""Standalone Coin Counter v5 solution (pure Python 3 standard library only).

Reads a 1000x1000 Baseline JPEG image from stdin (or a file path passed as argv[1])
and outputs the total sum of Swedish 1, 5, and 10 SEK coins as a single integer.

Key v4 upgrades:
  1. Pure-Python 4x4-IDCT JPEG decoder supporting 4:2:0 / 4:2:2 / 4:4:4 and DRI/RST markers.
  2. Weight-normalized border smoothing + Hough-weighted peeling priority so strong true
     peaks always peel before weak border/seam ridges.
  3. Directional outer-rim edge claiming: when a top coin is peeled, its radially aligned
     outer rim edges (r in [17.0, 19.6]) are marked claimed so shifted ghosts cannot harvest
     its rim, while true closely-overlapping crescent coins (down to 10 px center distance)
     retain their own intact crescent rims and unexplained foreground area.
  4. Contiguous-arc + full-disk unexplained crescent verification for closely overlapping coins,
     plus solid-disk foreground invariant (fg_fill >= 0.985 at r <= 15.0).
  5. Pairwise z-order occlusion graph before denomination classification (excludes ONLY coins
     ABOVE coin i), plus crescent-aware fallback up to r <= 16.5 for narrow occluded coins.
"""
import array
import heapq
import math
import sys

CLS_VALUES = __CLS_VALUES__
CLS_WEIGHTS = __CLS_WEIGHTS__
CLS_BIAS = __CLS_BIAS__
CHROMA_PROTOS = __CHROMA_PROTOS__

BG_THRESH = __BG_THRESH__
GRAD_THRESH_SQ = __GRAD_THRESH_SQ__
GRAD_CAP = __GRAD_CAP__
N_ANG = __N_ANG__
P1_MIN_MM = __P1_MIN_MM__
P1_MIN_NV = __P1_MIN_NV__
P1_MIN_DIST_SQ = __P1_MIN_DIST_SQ__
P1_CLOSE_DIST_SQ = __P1_CLOSE_DIST_SQ__
P1_MIN_UFG = __P1_MIN_UFG__
P2_MIN_BLOB = __P2_MIN_BLOB__
P2_MIN_COV = __P2_MIN_COV__
P2_MIN_MM = __P2_MIN_MM__
P2_MIN_NV = __P2_MIN_NV__
INNER_RADIUS = __INNER_RADIUS__
FILL_RADIUS = __FILL_RADIUS__
CLAIM_RADIUS = __CLAIM_RADIUS__
RIM_CLAIM_RADIUS = __RIM_CLAIM_RADIUS__
INNER_FG_FILL_MIN = __INNER_FG_FILL_MIN__
RING_PAIRS = __RING_PAIRS__

_ZZ_INV = (
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
)
_ZZ_TO_4X4 = tuple(
    ((idx >> 3) * 4 + (idx & 7)) if ((idx >> 3) < 4 and (idx & 7) < 4) else -1
    for idx in _ZZ_INV
)
_M4 = tuple(
    tuple(
        0.5
        * (1.0 / math.sqrt(2.0) if u == 0 else 1.0)
        * math.cos((2 * y + 1) * u * math.pi / 8.0)
        * math.cos(u * math.pi / 16.0)
        for u in range(4)
    )
    for y in range(4)
)


def _build_huff_lut(counts, symbols):
    codes = {}
    code = 0
    idx = 0
    for bits in range(1, 17):
        for _ in range(counts[bits - 1]):
            codes[(code, bits)] = symbols[idx]
            idx += 1
            code += 1
        code <<= 1
    lut = [None] * 1024
    slow = {}
    for (c, bl), sym in codes.items():
        if bl <= 10:
            shift = 10 - bl
            base = c << shift
            entry = (sym, bl)
            for pad in range(1 << shift):
                lut[base | pad] = entry
        else:
            slow[(c, bl)] = sym
    return lut, slow


def _split_entropy_segments(raw: bytes):
    eoi = raw.find(b"\xff\xd9")
    if eoi != -1:
        raw = raw[:eoi]
    has_rst = False
    p = raw.find(b"\xff")
    n = len(raw)
    while p != -1 and p + 1 < n:
        b = raw[p + 1]
        if 0xD0 <= b <= 0xD7:
            has_rst = True
            break
        p = raw.find(b"\xff", p + 2)
    if not has_rst:
        return [raw.replace(b"\xff\x00", b"\xff") + b"\x00" * 16]

    segs = []
    start = 0
    p = raw.find(b"\xff")
    while p != -1 and p + 1 < n:
        b = raw[p + 1]
        if 0xD0 <= b <= 0xD7:
            segs.append(raw[start:p].replace(b"\xff\x00", b"\xff") + b"\x00" * 16)
            start = p + 2
            p = raw.find(b"\xff", start)
        elif b == 0x00:
            p = raw.find(b"\xff", p + 2)
        else:
            break
    segs.append(raw[start:].replace(b"\xff\x00", b"\xff") + b"\x00" * 16)
    return segs


def decode_jpeg_half(data: bytes):
    i = 2
    n = len(data)
    qts = {}
    huff_dc = {}
    huff_ac = {}
    width = height = 0
    comps = []
    scan_comps = []
    dri = 0

    while i < n:
        if data[i] != 0xFF:
            i += 1
            continue
        while i < n and data[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = data[i]
        i += 1
        if marker == 0xD9:
            break
        if marker in (0xD8, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        length = (data[i] << 8) | data[i + 1]
        seg = data[i + 2 : i + length]
        i += length
        if marker == 0xDB:
            p = 0
            while p < len(seg):
                pq_tq = seg[p]
                p += 1
                tq = pq_tq & 0xF
                if (pq_tq >> 4) == 0:
                    qts[tq] = list(seg[p : p + 64])
                    p += 64
                else:
                    qts[tq] = [(seg[p + 2 * j] << 8) | seg[p + 2 * j + 1] for j in range(64)]
                    p += 128
        elif marker == 0xC0:
            height = (seg[1] << 8) | seg[2]
            width = (seg[3] << 8) | seg[4]
            comps = [
                (seg[6 + 3 * c], seg[7 + 3 * c] >> 4, seg[7 + 3 * c] & 0xF, seg[8 + 3 * c])
                for c in range(seg[5])
            ]
        elif marker == 0xC4:
            p = 0
            while p < len(seg):
                tc_th = seg[p]
                p += 1
                counts = list(seg[p : p + 16])
                p += 16
                tot = sum(counts)
                syms = list(seg[p : p + tot])
                p += tot
                tbl = _build_huff_lut(counts, syms)
                if (tc_th >> 4) == 0:
                    huff_dc[tc_th & 0xF] = tbl
                else:
                    huff_ac[tc_th & 0xF] = tbl
        elif marker == 0xDD:
            dri = (seg[0] << 8) | seg[1]
        elif marker == 0xDA:
            scan_comps = [
                (seg[1 + 2 * c], seg[2 + 2 * c] >> 4, seg[2 + 2 * c] & 0xF)
                for c in range(seg[0])
            ]
            break

    ent_segs = _split_entropy_segments(data[i:])
    seg_idx = 0
    ent = ent_segs[0]

    max_h = max(c[1] for c in comps)
    max_v = max(c[2] for c in comps)
    mcu_w = (width + 8 * max_h - 1) // (8 * max_h)
    mcu_h = (height + 8 * max_v - 1) // (8 * max_v)

    comp_map = {c[0]: c for c in comps}
    plan = [
        (ci, comp_map[cid][1], comp_map[cid][2], qts[comp_map[cid][3]],
         huff_dc[td][0], huff_dc[td][1], huff_ac[ta][0], huff_ac[ta][1])
        for ci, (cid, td, ta) in enumerate(scan_comps)
    ]

    y_hs, y_vs = plan[0][1], plan[0][2]
    c_hs = plan[1][1] if len(plan) > 1 else 1
    c_vs = plan[1][2] if len(plan) > 1 else 1
    c_sx = 1 if (y_hs == 2 and c_hs == 1) else 0
    c_sy = 1 if (y_vs == 2 and c_vs == 1) else 0

    y_stride = mcu_w * 4 * y_hs
    c_stride = mcu_w * 4 * c_hs
    y_buf = bytearray(mcu_h * 4 * y_vs * y_stride)
    cb_buf = bytearray(mcu_h * 4 * c_vs * c_stride)
    cr_buf = bytearray(mcu_h * 4 * c_vs * c_stride)

    pos = 0
    bitbuf = 0
    bitcnt = 0
    dc_pred = [0] * len(plan)
    zz4 = _ZZ_TO_4X4
    m00, m01, m02, m03 = _M4[0]
    m10, m11, m12, m13 = _M4[1]
    m20, m21, m22, m23 = _M4[2]
    m30, m31, m32, m33 = _M4[3]
    half_pow = [0] + [1 << (s - 1) for s in range(1, 16)]
    mask_pow = [0] + [(1 << s) - 1 for s in range(1, 16)]

    mcu_done = 0
    for my in range(mcu_h):
        for mx in range(mcu_w):
            if dri > 0 and mcu_done > 0 and (mcu_done % dri) == 0:
                seg_idx += 1
                if seg_idx < len(ent_segs):
                    ent = ent_segs[seg_idx]
                    pos = 0
                    bitbuf = 0
                    bitcnt = 0
                    dc_pred = [0] * len(plan)
            mcu_done += 1

            for ci, hs, vs, qt, dc_lut, dc_slow, ac_lut, ac_slow in plan:
                for bv in range(vs):
                    for bh in range(hs):
                        if bitcnt < 26:
                            bitbuf = (
                                ((bitbuf & ((1 << bitcnt) - 1)) << 32)
                                | (ent[pos] << 24)
                                | (ent[pos + 1] << 16)
                                | (ent[pos + 2] << 8)
                                | ent[pos + 3]
                            )
                            pos += 4
                            bitcnt += 32
                        entry = dc_lut[(bitbuf >> (bitcnt - 10)) & 1023]
                        if entry is not None:
                            s, bl = entry
                            bitcnt -= bl
                        else:
                            bl = 11
                            while True:
                                sym = dc_slow.get(((bitbuf >> (bitcnt - bl)) & ((1 << bl) - 1), bl))
                                if sym is not None:
                                    s = sym
                                    bitcnt -= bl
                                    break
                                bl += 1
                        if s:
                            if bitcnt < s:
                                bitbuf = (
                                    ((bitbuf & ((1 << bitcnt) - 1)) << 32)
                                    | (ent[pos] << 24)
                                    | (ent[pos + 1] << 16)
                                    | (ent[pos + 2] << 8)
                                    | ent[pos + 3]
                                )
                                pos += 4
                                bitcnt += 32
                            bitcnt -= s
                            v = (bitbuf >> bitcnt) & mask_pow[s]
                            if v < half_pow[s]:
                                v -= mask_pow[s]
                            dc_pred[ci] += v

                        blk = [0] * 16
                        blk[0] = dc_pred[ci] * qt[0]
                        has_ac = False
                        k = 1
                        while k < 64:
                            if bitcnt < 26:
                                bitbuf = (
                                    ((bitbuf & ((1 << bitcnt) - 1)) << 32)
                                    | (ent[pos] << 24)
                                    | (ent[pos + 1] << 16)
                                    | (ent[pos + 2] << 8)
                                    | ent[pos + 3]
                                )
                                pos += 4
                                bitcnt += 32
                            entry = ac_lut[(bitbuf >> (bitcnt - 10)) & 1023]
                            if entry is not None:
                                rs, bl = entry
                                bitcnt -= bl
                            else:
                                bl = 11
                                while True:
                                    sym = ac_slow.get(((bitbuf >> (bitcnt - bl)) & ((1 << bl) - 1), bl))
                                    if sym is not None:
                                        rs = sym
                                        bitcnt -= bl
                                        break
                                    bl += 1
                            if rs == 0:
                                break
                            k += rs >> 4
                            s = rs & 15
                            if s:
                                if bitcnt < s:
                                    bitbuf = (
                                        ((bitbuf & ((1 << bitcnt) - 1)) << 32)
                                        | (ent[pos] << 24)
                                        | (ent[pos + 1] << 16)
                                        | (ent[pos + 2] << 8)
                                        | ent[pos + 3]
                                    )
                                    pos += 4
                                    bitcnt += 32
                                bitcnt -= s
                                p4 = zz4[k]
                                if p4 != -1:
                                    v = (bitbuf >> bitcnt) & mask_pow[s]
                                    if v < half_pow[s]:
                                        v -= mask_pow[s]
                                    blk[p4] = v * qt[k]
                                    has_ac = True
                            k += 1

                        if ci == 0:
                            buf = y_buf
                            stride = y_stride
                            base = ((my * vs + bv) * 4) * stride + (mx * hs + bh) * 4
                        elif ci == 1:
                            buf = cb_buf
                            stride = c_stride
                            base = ((my * vs + bv) * 4) * stride + (mx * hs + bh) * 4
                        else:
                            buf = cr_buf
                            stride = c_stride
                            base = ((my * vs + bv) * 4) * stride + (mx * hs + bh) * 4

                        if not has_ac:
                            val = int(blk[0] * 0.125 + 128.5)
                            val = 0 if val < 0 else (255 if val > 255 else val)
                            rb = bytes((val, val, val, val))
                            buf[base : base + 4] = rb
                            buf[base + stride : base + stride + 4] = rb
                            buf[base + 2 * stride : base + 2 * stride + 4] = rb
                            buf[base + 3 * stride : base + 3 * stride + 4] = rb
                            continue

                        b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15 = blk
                        t00 = m00 * b0 + m01 * b1 + m02 * b2 + m03 * b3
                        t01 = m10 * b0 + m11 * b1 + m12 * b2 + m13 * b3
                        t02 = m20 * b0 + m21 * b1 + m22 * b2 + m23 * b3
                        t03 = m30 * b0 + m31 * b1 + m32 * b2 + m33 * b3
                        t10 = m00 * b4 + m01 * b5 + m02 * b6 + m03 * b7
                        t11 = m10 * b4 + m11 * b5 + m12 * b6 + m13 * b7
                        t12 = m20 * b4 + m21 * b5 + m22 * b6 + m23 * b7
                        t13 = m30 * b4 + m31 * b5 + m32 * b6 + m33 * b7
                        t20 = m00 * b8 + m01 * b9 + m02 * b10 + m03 * b11
                        t21 = m10 * b8 + m11 * b9 + m12 * b10 + m13 * b11
                        t22 = m20 * b8 + m21 * b9 + m22 * b10 + m23 * b11
                        t23 = m30 * b8 + m31 * b9 + m32 * b10 + m33 * b11
                        t30 = m00 * b12 + m01 * b13 + m02 * b14 + m03 * b15
                        t31 = m10 * b12 + m11 * b13 + m12 * b14 + m13 * b15
                        t32 = m20 * b12 + m21 * b13 + m22 * b14 + m23 * b15
                        t33 = m30 * b12 + m31 * b13 + m32 * b14 + m33 * b15

                        for ri, (c0, c1, c2, c3) in enumerate((
                            (m00, m01, m02, m03),
                            (m10, m11, m12, m13),
                            (m20, m21, m22, m23),
                            (m30, m31, m32, m33),
                        )):
                            off = base + ri * stride
                            v0 = int(c0 * t00 + c1 * t10 + c2 * t20 + c3 * t30 + 128.5)
                            v1 = int(c0 * t01 + c1 * t11 + c2 * t21 + c3 * t31 + 128.5)
                            v2 = int(c0 * t02 + c1 * t12 + c2 * t22 + c3 * t32 + 128.5)
                            v3 = int(c0 * t03 + c1 * t13 + c2 * t23 + c3 * t33 + 128.5)
                            buf[off] = 0 if v0 < 0 else (255 if v0 > 255 else v0)
                            buf[off + 1] = 0 if v1 < 0 else (255 if v1 > 255 else v1)
                            buf[off + 2] = 0 if v2 < 0 else (255 if v2 > 255 else v2)
                            buf[off + 3] = 0 if v3 < 0 else (255 if v3 > 255 else v3)

    return (width + 1) // 2, (height + 1) // 2, y_buf, y_stride, cb_buf, cr_buf, c_stride, c_sx, c_sy


def _disk_offsets(rad):
    r_int = int(math.ceil(rad))
    r2 = rad * rad
    return tuple(
        (dy, dx)
        for dy in range(-r_int, r_int + 1)
        for dx in range(-r_int, r_int + 1)
        if dy * dy + dx * dx <= r2
    )


_CORE_OFFS = _disk_offsets(12.2)
_INNER_OFFS = _disk_offsets(INNER_RADIUS)
_FILL_OFFS = _disk_offsets(FILL_RADIUS)
_CLAIM_OFFS = _disk_offsets(CLAIM_RADIUS)
_RIM_CLAIM_OFFS = _disk_offsets(RIM_CLAIM_RADIUS)
_OUTER_RING_OFFS = tuple(
    (dy, dx, dx / math.sqrt(dy * dy + dx * dx), dy / math.sqrt(dy * dy + dx * dx))
    for dy in range(-20, 21)
    for dx in range(-20, 21)
    if 289 <= dy * dy + dx * dx <= 385
)

_RING_TABLES = tuple(
    tuple(
        (
            int(round(r_out * math.sin(2.0 * math.pi * k / N_ANG))),
            int(round(r_out * math.cos(2.0 * math.pi * k / N_ANG))),
            int(round(r_in * math.sin(2.0 * math.pi * k / N_ANG))),
            int(round(r_in * math.cos(2.0 * math.pi * k / N_ANG))),
            int(round(0.5 * (r_in + r_out) * math.sin(2.0 * math.pi * k / N_ANG))),
            int(round(0.5 * (r_in + r_out) * math.cos(2.0 * math.pi * k / N_ANG))),
            math.cos(2.0 * math.pi * k / N_ANG),
            math.sin(2.0 * math.pi * k / N_ANG),
        )
        for k in range(N_ANG)
    )
    for r_in, r_out in RING_PAIRS
)


def solve_jpeg_bytes(data: bytes, return_details: bool = False):
    W, H, Y_buf, Ys, Cb, Cr, Cs, c_sx, c_sy = decode_jpeg_half(data)

    if Ys == W:
        Y_flat = Y_buf[: H * W]
    else:
        Y_flat = bytearray(H * W)
        for y in range(H):
            Y_flat[y * W : (y + 1) * W] = Y_buf[y * Ys : y * Ys + W]

    fg = bytearray(H * W)
    gx_arr = array.array("f", [0.0]) * (H * W)
    gy_arr = array.array("f", [0.0]) * (H * W)
    mag_arr = array.array("f", [0.0]) * (H * W)
    acc = array.array("f", [0.0]) * (H * W)

    bg_t = BG_THRESH
    fg_count = 0
    for y in range(H):
        row = y * W
        crow = (y >> c_sy) * Cs
        for x in range(W):
            yv = Y_flat[row + x]
            cidx = crow + (x >> c_sx)
            if (255 - yv) + 2 * abs(Cb[cidx] - 128) + 2 * abs(Cr[cidx] - 128) > bg_t:
                fg[row + x] = 1
                fg_count += 1

    if fg_count < 100:
        return (0, []) if return_details else 0

    inv_cap = 1.0 / GRAD_CAP
    sqrt = math.sqrt
    for y in range(1, H - 1):
        rm1 = (y - 1) * W
        r0 = y * W
        rp1 = (y + 1) * W
        for x in range(1, W - 1):
            if not (fg[r0 + x] or fg[r0 + x - 1] or fg[r0 + x + 1] or fg[rm1 + x] or fg[rp1 + x]):
                continue
            p00 = Y_flat[rm1 + x - 1]
            p01 = Y_flat[rm1 + x]
            p02 = Y_flat[rm1 + x + 1]
            p10 = Y_flat[r0 + x - 1]
            p12 = Y_flat[r0 + x + 1]
            p20 = Y_flat[rp1 + x - 1]
            p21 = Y_flat[rp1 + x]
            p22 = Y_flat[rp1 + x + 1]

            gx = ((p02 + (p12 << 1) + p22) - (p00 + (p10 << 1) + p20)) * 0.125
            gy = ((p20 + (p21 << 1) + p22) - (p00 + (p01 << 1) + p02)) * 0.125
            idx = r0 + x
            gx_arr[idx] = gx
            gy_arr[idx] = gy

            m2 = gx * gx + gy * gy
            if m2 > GRAD_THRESH_SQ:
                m = sqrt(m2)
                mag_arr[idx] = m
                inv_m = 1.0 / m
                ux = gx * inv_m
                uy = gy * inv_m
                wt = 1.0 if m >= GRAD_CAP else m * inv_cap
                cx = int(x - 17.5 * ux + 0.5)
                cy = int(y - 17.5 * uy + 0.5)
                if 0 <= cx < W and 0 <= cy < H:
                    acc[cy * W + cx] += 0.6 * wt
                cx = int(x - 17.9 * ux + 0.5)
                cy = int(y - 17.9 * uy + 0.5)
                if 0 <= cx < W and 0 <= cy < H:
                    acc[cy * W + cx] += wt
                cx = int(x - 18.3 * ux + 0.5)
                cy = int(y - 18.3 * uy + 0.5)
                if 0 <= cx < W and 0 <= cy < H:
                    acc[cy * W + cx] += wt
                wi = 0.85 * wt
                cx = int(x + 15.8 * ux + 0.5)
                cy = int(y + 15.8 * uy + 0.5)
                if 0 <= cx < W and 0 <= cy < H:
                    acc[cy * W + cx] += wi
                cx = int(x + 16.4 * ux + 0.5)
                cy = int(y + 16.4 * uy + 0.5)
                if 0 <= cx < W and 0 <= cy < H:
                    acc[cy * W + cx] += wi

    tmp = array.array("f", [0.0]) * (H * W)
    for y in range(H):
        r0 = y * W
        for x in range(2, W - 2):
            v = acc[r0 + x - 2] + 4.0 * acc[r0 + x - 1] + 6.0 * acc[r0 + x] + 4.0 * acc[r0 + x + 1] + acc[r0 + x + 2]
            if v > 0.0:
                tmp[r0 + x] = v * 0.0625
        for x in (0, 1, W - 2, W - 1):
            s = ws = 0.0
            for dx, kw in ((-2, 1.0), (-1, 4.0), (0, 6.0), (1, 4.0), (2, 1.0)):
                xx = x + dx
                if 0 <= xx < W:
                    s += kw * acc[r0 + xx]
                    ws += kw
            tmp[r0 + x] = s / ws

    acc_sm = array.array("f", [0.0]) * (H * W)
    W2 = W + W
    for y in range(2, H - 2):
        r0 = y * W
        for x in range(W):
            i0 = r0 + x
            v = tmp[i0 - W2] + 4.0 * tmp[i0 - W] + 6.0 * tmp[i0] + 4.0 * tmp[i0 + W] + tmp[i0 + W2]
            if v > 0.0:
                acc_sm[i0] = v * 0.0625
    for y in (0, 1, H - 2, H - 1):
        r0 = y * W
        for x in range(W):
            s = ws = 0.0
            for dy, kw in ((-2, 1.0), (-1, 4.0), (0, 6.0), (1, 4.0), (2, 1.0)):
                yy = y + dy
                if 0 <= yy < H:
                    s += kw * tmp[yy * W + x]
                    ws += kw
            acc_sm[r0 + x] = s / ws

    claimed_full = bytearray(H * W)
    claimed_rim = bytearray(H * W)
    Wm1 = W - 1
    Hm1 = H - 1

    def score_cand(cy_i, cx_i, min_nv):
        best_mm = -1.0
        best_nv = 0
        best_ninb = 1
        best_run = 0
        for tbl in _RING_TABLES:
            nv = 0
            ninb = 0
            s_tot = 0.0
            cur_run = 0
            max_run = 0
            first_run = 0
            in_first = True
            for dyo, dxo, dyi, dxi, dym, dxm, ca, sa in tbl:
                yo = cy_i + dyo
                xo = cx_i + dxo
                yi = cy_i + dyi
                xi = cx_i + dxi
                good_ang = False
                if 1 <= yo < Hm1 and 1 <= xo < Wm1 and 1 <= yi < Hm1 and 1 <= xi < Wm1:
                    ninb += 1
                    io = yo * W + xo
                    im_idx = (cy_i + dym) * W + (cx_i + dxm)
                    if not claimed_rim[im_idx] and not claimed_rim[io]:
                        nv += 1
                        ii = yi * W + xi
                        go = gx_arr[io] * ca + gy_arr[io] * sa
                        gi = -(gx_arr[ii] * ca + gy_arr[ii] * sa)
                        so = 1.0 if go >= 20.0 else (-0.5 if go <= -10.0 else go * 0.05)
                        si = 1.0 if gi >= 15.0 else (-0.5 if gi <= -7.5 else gi * 0.0666666667)
                        sc = 0.6 * so + 0.4 * si
                        if sc < 0.75 and (go > -2.0 or gi > 2.0):
                            co = (yo >> c_sy) * Cs + (xo >> c_sx)
                            ci_c = (yi >> c_sy) * Cs + (xi >> c_sx)
                            cd = abs(Cb[co] - Cb[ci_c]) + abs(Cr[co] - Cr[ci_c])
                            if cd >= 12:
                                sc = min(1.0, sc + min(0.32, (cd - 10) * 0.02))
                        s_tot += sc
                        if sc > 0.28:
                            good_ang = True
                if good_ang:
                    cur_run += 1
                    if cur_run > max_run:
                        max_run = cur_run
                else:
                    if in_first:
                        first_run = cur_run
                        in_first = False
                    cur_run = 0
            if not in_first and cur_run + first_run > max_run:
                max_run = cur_run + first_run
            if nv >= min_nv:
                mm = s_tot / nv
                if mm > best_mm:
                    best_mm = mm
                    best_nv = nv
                    best_ninb = ninb
                    best_run = max_run
        return best_mm, best_nv, best_ninb, best_run

    def check_fg_fill(cy_i, cx_i):
        inb_tot = 0
        fg_tot = 0
        for dy, dx in _FILL_OFFS:
            yy = cy_i + dy
            xx = cx_i + dx
            if 0 <= yy < H and 0 <= xx < W:
                inb_tot += 1
                if fg[yy * W + xx]:
                    fg_tot += 1
        return (fg_tot / inb_tot) if inb_tot > 0 else 0.0

    def priority_key(mm, nv, ninb, hough_v):
        hv_bonus = 1.0 if hough_v >= 14.0 else (hough_v / 14.0)
        return mm * (0.25 + 0.50 * (nv / ninb) + 0.25 * hv_bonus)

    cands = []
    dormant = []
    heap = []
    for y in range(H):
        r0 = y * W
        y0 = 0 if y == 0 else y - 1
        y1 = Hm1 if y == Hm1 else y + 1
        for x in range(W):
            idx = r0 + x
            if not fg[idx]:
                continue
            v = acc_sm[idx]
            if v <= 1.2:
                continue
            x0 = 0 if x == 0 else x - 1
            x1 = Wm1 if x == Wm1 else x + 1
            is_max = True
            for yy in range(y0, y1 + 1):
                rr = yy * W
                for xx in range(x0, x1 + 1):
                    if acc_sm[rr + xx] > v:
                        is_max = False
                        break
                if not is_max:
                    break
            if is_max:
                best_cy, best_cx = y, x
                best_mm, best_nv, best_ninb, best_run = -2.0, 0, 1, 0
                if check_fg_fill(y, x) >= INNER_FG_FILL_MIN:
                    best_mm, best_nv, best_ninb, best_run = score_cand(y, x, P1_MIN_NV)
                if v >= 5.0 or y <= 15 or y >= H - 16 or x <= 15 or x >= W - 16:
                    for dy in (-1, 0, 1):
                        ny = y + dy
                        if not (0 <= ny < H):
                            continue
                        for dx in (-1, 0, 1):
                            if dy == 0 and dx == 0:
                                continue
                            nx = x + dx
                            if not (0 <= nx < W) or not fg[ny * W + nx]:
                                continue
                            mm_n, nv_n, ninb_n, run_n = score_cand(ny, nx, P1_MIN_NV)
                            if mm_n > best_mm and check_fg_fill(ny, nx) >= INNER_FG_FILL_MIN:
                                best_mm, best_nv, best_ninb, best_run = mm_n, nv_n, ninb_n, run_n
                                best_cy, best_cx = ny, nx
                if best_mm <= -1.5:
                    continue
                cidx = len(cands)
                cands.append((float(best_cy), float(best_cx), v))
                if best_mm >= 0.25 and best_nv >= P1_MIN_NV:
                    heapq.heappush(heap, (-priority_key(best_mm, best_nv, best_ninb, v), cidx, 0, best_mm, best_nv, best_run))
                elif v >= 3.0:
                    dormant.append(cidx)

    accepted = []

    def wake_dormant(ay, ax):
        nonlocal dormant
        if not dormant:
            return
        still_dormant = []
        cur_ver = len(accepted)
        for cidx in dormant:
            cy, cx, hv = cands[cidx]
            d2 = (cy - ay) ** 2 + (cx - ax) ** 2
            if d2 < P1_MIN_DIST_SQ:
                continue
            if d2 < 1681.0:
                mm, nv, ninb, run = score_cand(int(cy + 0.5), int(cx + 0.5), 4)
                if mm >= P1_MIN_MM and nv >= 4:
                    heapq.heappush(heap, (-priority_key(mm, nv, ninb, hv), cidx, cur_ver, mm, nv, run))
                else:
                    still_dormant.append(cidx)
            else:
                still_dormant.append(cidx)
        dormant = still_dormant

    def accept_coin(cy, cx, mm_val, run_val, hv_val, is_p2=False):
        cy_i = int(cy + 0.5)
        cx_i = int(cx + 0.5)
        if check_fg_fill(cy_i, cx_i) < INNER_FG_FILL_MIN:
            return False
        min_d2 = 1e9
        for ay, ax in accepted:
            d2 = (cy - ay) ** 2 + (cx - ax) ** 2
            if d2 < min_d2:
                min_d2 = d2
        if min_d2 < P1_MIN_DIST_SQ:
            return False

        ufg_full = 0
        for dy, dx in _CLAIM_OFFS:
            yy = cy_i + dy
            xx = cx_i + dx
            if 0 <= yy < H and 0 <= xx < W:
                ii = yy * W + xx
                if fg[ii] and not claimed_full[ii]:
                    ufg_full += 1

        if min_d2 < P1_CLOSE_DIST_SQ:
            if not is_p2:
                if ufg_full < 65 or run_val < 5 or mm_val < 0.45 or hv_val < 5.5:
                    return False
            else:
                if ufg_full < 55 or run_val < 4 or mm_val < 0.28:
                    return False
        else:
            if ufg_full < P1_MIN_UFG:
                return False

        accepted.append((cy, cx))
        for dy, dx in _CLAIM_OFFS:
            yy = cy_i + dy
            xx = cx_i + dx
            if 0 <= yy < H and 0 <= xx < W:
                claimed_full[yy * W + xx] = 1
        for dy, dx in _RIM_CLAIM_OFFS:
            yy = cy_i + dy
            xx = cx_i + dx
            if 0 <= yy < H and 0 <= xx < W:
                claimed_rim[yy * W + xx] = 1
        for dy, dx, rx, ry in _OUTER_RING_OFFS:
            yy = cy_i + dy
            xx = cx_i + dx
            if 0 <= yy < H and 0 <= xx < W:
                ii = yy * W + xx
                m = mag_arr[ii]
                if m > 5.0 and (gx_arr[ii] * rx + gy_arr[ii] * ry) > 0.65 * m:
                    claimed_rim[ii] = 1
        wake_dormant(cy, cx)
        return True

    # Pass 1: Top-down lazy-heap peeling
    while heap:
        _, idx, ver, mm, nv, run = heapq.heappop(heap)
        cy, cx, hv = cands[idx]
        too_close = False
        for k in range(len(accepted)):
            dy = cy - accepted[k][0]
            dx = cx - accepted[k][1]
            if dy * dy + dx * dx < P1_MIN_DIST_SQ:
                too_close = True
                break
        if too_close:
            continue
        dirty = False
        for k in range(ver, len(accepted)):
            dy = cy - accepted[k][0]
            dx = cx - accepted[k][1]
            if dy * dy + dx * dx < 1681.0:
                dirty = True
                break
        if dirty:
            nmm, nnv, nninb, nrun = score_cand(int(cy + 0.5), int(cx + 0.5), 4)
            if nmm >= P1_MIN_MM and nnv >= 4:
                heapq.heappush(heap, (-priority_key(nmm, nnv, nninb, hv), idx, len(accepted), nmm, nnv, nrun))
            continue
        if mm < P1_MIN_MM:
            continue
        accept_coin(cy, cx, mm, run, hv, is_p2=False)

    # Pass 2: Iterative Residual Explanation
    for _ in range(40):
        visited = bytearray(H * W)
        best_area = 0
        best_cy = best_cx = 0.0
        for y in range(H):
            r0 = y * W
            for x in range(W):
                idx = r0 + x
                if fg[idx] and not claimed_full[idx] and not visited[idx]:
                    stack = [idx]
                    visited[idx] = 1
                    area = 0
                    sy = sx = 0
                    while stack:
                        cur = stack.pop()
                        area += 1
                        cy_c, cx_c = divmod(cur, W)
                        sy += cy_c
                        sx += cx_c
                        if cx_c > 0:
                            ni = cur - 1
                            if fg[ni] and not claimed_full[ni] and not visited[ni]:
                                visited[ni] = 1
                                stack.append(ni)
                        if cx_c + 1 < W:
                            ni = cur + 1
                            if fg[ni] and not claimed_full[ni] and not visited[ni]:
                                visited[ni] = 1
                                stack.append(ni)
                        if cy_c > 0:
                            ni = cur - W
                            if fg[ni] and not claimed_full[ni] and not visited[ni]:
                                visited[ni] = 1
                                stack.append(ni)
                        if cy_c + 1 < H:
                            ni = cur + W
                            if fg[ni] and not claimed_full[ni] and not visited[ni]:
                                visited[ni] = 1
                                stack.append(ni)
                    if area >= P2_MIN_BLOB and area > best_area:
                        best_area = area
                        best_cy = sy / area
                        best_cx = sx / area

        if best_area < P2_MIN_BLOB:
            break

        y0 = max(0, int(best_cy) - 22)
        y1 = min(H, int(best_cy) + 23)
        x0 = max(0, int(best_cx) - 22)
        x1 = min(W, int(best_cx) + 23)
        local_pts = []
        for yy in range(y0, y1):
            dy_b = yy - best_cy
            dy_b2 = dy_b * dy_b
            rr = yy * W
            for xx in range(x0, x1):
                dx_b = xx - best_cx
                if dy_b2 + dx_b * dx_b <= 484.0 and fg[rr + xx]:
                    local_pts.append((acc_sm[rr + xx], yy, xx))
        local_pts.sort(reverse=True)

        best_cand = None
        for av, yy, xx in local_pts[:120]:
            too_close = False
            for ay, ax in accepted:
                if (yy - ay) ** 2 + (xx - ax) ** 2 < 25.0:
                    too_close = True
                    break
            if too_close:
                continue
            if check_fg_fill(yy, xx) < INNER_FG_FILL_MIN:
                continue
            mm, nv, _, run = score_cand(yy, xx, P2_MIN_NV)
            if mm < P2_MIN_MM:
                continue
            cov = 0
            for dy, dx in _CLAIM_OFFS:
                ry = yy + dy
                rx = xx + dx
                if 0 <= ry < H and 0 <= rx < W:
                    ii = ry * W + rx
                    if fg[ii] and not claimed_full[ii]:
                        cov += 1
            if cov >= P2_MIN_COV:
                sc = mm * 0.65 + (cov / best_area) * 0.30 + 0.04 * av
                if best_cand is None or sc > best_cand[0]:
                    best_cand = (sc, float(yy), float(xx), mm, run, av)

        if best_cand is None:
            break
        if not accept_coin(best_cand[1], best_cand[2], best_cand[3], best_cand[4], best_cand[5], is_p2=True):
            break

    # Step 5b: Shifted-ghost redundancy pruning
    # If a detected coin sits within 12 half-res px (24 full-res px) of another coin,
    # explains fewer than 24 unique foreground pixels on its own (leave-one-out), AND
    # is NOT an intact top coin (max_run < 12 or mm_all < 0.50), prune it as a shifted ghost.
    if len(accepted) > 1:
        cov_cnt = array.array("H", [0]) * (H * W)
        for cy, cx in accepted:
            cy_i = int(cy + 0.5)
            cx_i = int(cx + 0.5)
            for dy, dx in _CLAIM_OFFS:
                yy = cy_i + dy
                xx = cx_i + dx
                if 0 <= yy < H and 0 <= xx < W:
                    cov_cnt[yy * W + xx] += 1

        def _full_rim_metrics(cy_i, cx_i):
            best_r = 0
            best_m = -1.0
            for tbl in _RING_TABLES:
                s_tot = 0.0
                ninb = 0
                cur = mxr = fr = 0
                in_f = True
                for dyo, dxo, dyi, dxi, _, _, ca, sa in tbl:
                    yo = cy_i + dyo
                    xo = cx_i + dxo
                    yi = cy_i + dyi
                    xi = cx_i + dxi
                    good = False
                    if 1 <= yo < Hm1 and 1 <= xo < Wm1 and 1 <= yi < Hm1 and 1 <= xi < Wm1:
                        ninb += 1
                        io = yo * W + xo
                        ii = yi * W + xi
                        go = gx_arr[io] * ca + gy_arr[io] * sa
                        gi = -(gx_arr[ii] * ca + gy_arr[ii] * sa)
                        so = 1.0 if go >= 20.0 else (-0.5 if go <= -10.0 else go * 0.05)
                        si = 1.0 if gi >= 15.0 else (-0.5 if gi <= -7.5 else gi * 0.0666666667)
                        sc = 0.6 * so + 0.4 * si
                        s_tot += sc
                        if sc > 0.28:
                            good = True
                    if good:
                        cur += 1
                        if cur > mxr:
                            mxr = cur
                    else:
                        if in_f:
                            fr = cur
                            in_f = False
                        cur = 0
                if not in_f and cur + fr > mxr:
                    mxr = cur + fr
                avg = s_tot / max(1, ninb)
                if mxr > best_r or (mxr == best_r and avg > best_m):
                    best_r = mxr
                    best_m = avg
            return best_r, best_m

        keep_flags = [True] * len(accepted)
        while True:
            prune_idx = -1
            prune_uniq = 10**9
            for i in range(len(accepted)):
                if not keep_flags[i]:
                    continue
                yi, xi = accepted[i]
                has_close = False
                for j in range(len(accepted)):
                    if i != j and keep_flags[j]:
                        if (yi - accepted[j][0]) ** 2 + (xi - accepted[j][1]) ** 2 < 144.0:
                            has_close = True
                            break
                if not has_close:
                    continue
                cy_i = int(yi + 0.5)
                cx_i = int(xi + 0.5)
                ufg_uniq = 0
                for dy, dx in _CLAIM_OFFS:
                    yy = cy_i + dy
                    xx = cx_i + dx
                    if 0 <= yy < H and 0 <= xx < W:
                        ii = yy * W + xx
                        if fg[ii] and cov_cnt[ii] == 1:
                            ufg_uniq += 1
                if ufg_uniq < 24:
                    mxr, mm_all = _full_rim_metrics(cy_i, cx_i)
                    if mxr < 12 or mm_all < 0.50:
                        if ufg_uniq < prune_uniq:
                            prune_uniq = ufg_uniq
                            prune_idx = i
            if prune_idx == -1:
                break
            keep_flags[prune_idx] = False
            py, px = accepted[prune_idx]
            py_i = int(py + 0.5)
            px_i = int(px + 0.5)
            for dy, dx in _CLAIM_OFFS:
                yy = py_i + dy
                xx = px_i + dx
                if 0 <= yy < H and 0 <= xx < W:
                    cov_cnt[yy * W + xx] -= 1
        accepted = [accepted[i] for i in range(len(accepted)) if keep_flags[i]]

    # Step 6: Pairwise z-order occlusion graph
    n_acc = len(accepted)
    above_nbrs = [[] for _ in range(n_acc)]

    def overlap_rim_score(ci_y, ci_x, other_y, other_x):
        cy_i = int(ci_y + 0.5)
        cx_i = int(ci_x + 0.5)
        best_s = -1.0
        best_cnt = 0
        for tbl in _RING_TABLES:
            cnt = 0
            tot = 0.0
            for dyo, dxo, dyi, dxi, dym, dxm, ca, sa in tbl:
                ym = cy_i + dym
                xm = cx_i + dxm
                if (ym - other_y) ** 2 + (xm - other_x) ** 2 < 282.24:
                    yo = cy_i + dyo
                    xo = cx_i + dxo
                    yi = cy_i + dyi
                    xi = cx_i + dxi
                    if 1 <= yo < Hm1 and 1 <= xo < Wm1 and 1 <= yi < Hm1 and 1 <= xi < Wm1:
                        cnt += 1
                        io = yo * W + xo
                        ii = yi * W + xi
                        go = gx_arr[io] * ca + gy_arr[io] * sa
                        gi = -(gx_arr[ii] * ca + gy_arr[ii] * sa)
                        so = 1.0 if go >= 20.0 else (-0.5 if go <= -10.0 else go * 0.05)
                        si = 1.0 if gi >= 15.0 else (-0.5 if gi <= -7.5 else gi * 0.0666666667)
                        sc_o = 0.6 * so + 0.4 * si
                        if sc_o < 0.75 and (go > -2.0 or gi > 2.0):
                            co = (yo >> c_sy) * Cs + (xo >> c_sx)
                            ci_c = (yi >> c_sy) * Cs + (xi >> c_sx)
                            cd = abs(Cb[co] - Cb[ci_c]) + abs(Cr[co] - Cr[ci_c])
                            if cd >= 12:
                                sc_o = min(1.0, sc_o + min(0.32, (cd - 10) * 0.02))
                        tot += sc_o
            if cnt > 0:
                avg = tot / cnt
                if avg > best_s:
                    best_s = avg
                    best_cnt = cnt
        return best_s, best_cnt

    for i in range(n_acc):
        yi, xi = accepted[i]
        for j in range(i + 1, n_acc):
            yj, xj = accepted[j]
            d2 = (yi - yj) ** 2 + (xi - xj) ** 2
            if d2 <= 1370.0:
                si, ci = overlap_rim_score(yi, xi, yj, xj)
                sj, cj = overlap_rim_score(yj, xj, yi, xi)
                if ci > 0 and cj > 0:
                    if si > sj + 0.08:
                        above_nbrs[j].append((yi, xi))
                    elif sj > si + 0.08:
                        above_nbrs[i].append((yj, xj))
                    else:
                        above_nbrs[i].append((yj, xj))
                        above_nbrs[j].append((yi, xi))
                else:
                    above_nbrs[j].append((yi, xi))

    # Step 7: Occlusion-aware denomination classification
    excl_r2 = 19.8 * 19.8
    total_sum = 0
    final_dets = []
    for i in range(n_acc):
        cy, cx = accepted[i]
        cy_i = int(cy + 0.5)
        cx_i = int(cx + 0.5)
        ab = above_nbrs[i]
        ys = []
        cbs = []
        crs = []

        # Tier 1: Pure interior core (r <= 12.2) strictly outside ABOVE neighbors (r > 19.6)
        # Staying inside r <= 12.2 avoids 5 SEK's orange rim (r=13..15) that mimics 10 SEK.
        for dy, dx in _CORE_OFFS:
            yy = cy_i + dy
            xx = cx_i + dx
            if 0 <= yy < H and 0 <= xx < W:
                idx = yy * W + xx
                if fg[idx]:
                    blocked = False
                    for ny, nx in ab:
                        if (yy - ny) ** 2 + (xx - nx) ** 2 <= excl_r2:
                            blocked = True
                            break
                    if not blocked:
                        ys.append(Y_flat[idx])
                        cidx = (yy >> c_sy) * Cs + (xx >> c_sx)
                        cbs.append(Cb[cidx])
                        crs.append(Cr[cidx])

        # Tier 2: Expand to r <= 14.8 outside ABOVE neighbors (r > 19.6) if core is small
        if len(ys) < 14:
            ys.clear()
            cbs.clear()
            crs.clear()
            for dy, dx in _INNER_OFFS:
                yy = cy_i + dy
                xx = cx_i + dx
                if 0 <= yy < H and 0 <= xx < W:
                    idx = yy * W + xx
                    if fg[idx]:
                        blocked = False
                        for ny, nx in ab:
                            if (yy - ny) ** 2 + (xx - nx) ** 2 <= excl_r2:
                                blocked = True
                                break
                        if not blocked:
                            ys.append(Y_flat[idx])
                            cidx = (yy >> c_sy) * Cs + (xx >> c_sx)
                            cbs.append(Cb[cidx])
                            crs.append(Cr[cidx])

        # Tier 3: Narrow crescent fallback up to r <= 16.0 outside ABOVE neighbors (r > 18.2)
        if len(ys) < 8:
            ys.clear()
            cbs.clear()
            crs.clear()
            for dy, dx in _CLAIM_OFFS:
                if dy * dy + dx * dx > 256:
                    continue
                yy = cy_i + dy
                xx = cx_i + dx
                if 0 <= yy < H and 0 <= xx < W and fg[yy * W + xx]:
                    blocked = False
                    for ny, nx in ab:
                        if (yy - ny) ** 2 + (xx - nx) ** 2 <= 331.24:
                            blocked = True
                            break
                    if not blocked:
                        ys.append(Y_flat[yy * W + xx])
                        cidx = (yy >> c_sy) * Cs + (xx >> c_sx)
                        cbs.append(Cb[cidx])
                        crs.append(Cr[cidx])

        if len(ys) < 5:
            for dy, dx in _INNER_OFFS:
                yy = cy_i + dy
                xx = cx_i + dx
                if 0 <= yy < H and 0 <= xx < W and fg[yy * W + xx]:
                    ys.append(Y_flat[yy * W + xx])
                    cidx = (yy >> c_sy) * Cs + (xx >> c_sx)
                    cbs.append(Cb[cidx])
                    crs.append(Cr[cidx])

        if not ys:
            continue

        ys.sort()
        cbs.sort()
        crs.sort()
        m = len(ys)
        mid = m >> 1
        med_y = ys[mid] if (m & 1) else 0.5 * (ys[mid - 1] + ys[mid])
        med_cb = cbs[mid] if (m & 1) else 0.5 * (cbs[mid - 1] + cbs[mid])
        med_cr = crs[mid] if (m & 1) else 0.5 * (crs[mid - 1] + crs[mid])
        q25_cr = crs[(m - 1) >> 2]

        d_white_sq = (med_cb - 128.0) ** 2 + (med_cr - 128.0) ** 2
        d_coin_sq = min((med_cb - pcb) ** 2 + (med_cr - pcr) ** 2 for pcb, pcr in CHROMA_PROTOS)
        if d_white_sq < d_coin_sq:
            continue

        val = CLS_VALUES[0]
        best_z = -1e18
        for v, (w0, w1, w2, w3), b in zip(CLS_VALUES, CLS_WEIGHTS, CLS_BIAS):
            z = w0 * med_cb + w1 * med_cr + w2 * q25_cr + w3 * med_y + b
            if z > best_z:
                best_z = z
                val = v

        total_sum += val
        final_dets.append((cy * 2.0, cx * 2.0, val))

    if return_details:
        return total_sum, final_dets
    return total_sum


def main():
    if len(sys.argv) > 1:
        with open(sys.argv[1], "rb") as f:
            data = f.read()
    else:
        data = sys.stdin.buffer.read()
    print(solve_jpeg_bytes(data))


if __name__ == "__main__":
    main()
