"""Pure Python 3 Baseline JPEG half-resolution DCT decoder (zero external deps).

Decodes Baseline DCT (SOF0) YCbCr JPEG images (4:2:0, 4:2:2, or 4:4:4, with or
without DRI/RST restart markers) directly into:
  - Y  at half resolution (W/2 x H/2) via 4x4 scaled IDCT
  - Cb, Cr at chroma half-block resolution (4x4 IDCT per chroma 8x8 block)
    with exact chroma coordinate shifts (cb_sx, cb_sy) returned to the caller.

Dropping AC frequencies u >= 4 or v >= 4 acts as an exact frequency-domain
anti-aliasing low-pass filter that suppresses 8x8 JPEG blocking/ringing noise
while preserving coin rim geometry and color channels.
"""
import math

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
    """Split entropy-coded data at RST0-RST7 markers and unstuff FF 00 -> FF."""
    eoi = raw.find(b"\xff\xd9")
    if eoi != -1:
        raw = raw[:eoi]
    # Fast path: no restart markers present
    has_rst = False
    p = raw.find(b"\xff")
    while p != -1 and p + 1 < len(raw):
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
    n = len(raw)
    while p != -1 and p + 1 < n:
        b = raw[p + 1]
        if 0xD0 <= b <= 0xD7:
            segs.append(raw[start:p].replace(b"\xff\x00", b"\xff") + b"\x00" * 16)
            start = p + 2
            p = raw.find(b"\xff", start)
        elif b == 0x00:
            p = raw.find(b"\xff", p + 2)
        else:
            # Stop at unexpected marker
            break
    segs.append(raw[start:].replace(b"\xff\x00", b"\xff") + b"\x00" * 16)
    return segs


def decode_jpeg_half(data: bytes):
    """Decode JPEG bytes to (hw, hh, Y_buf, Y_stride, Cb_buf, Cr_buf, C_stride, c_sx, c_sy)."""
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
