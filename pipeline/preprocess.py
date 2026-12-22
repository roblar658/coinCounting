"""Preprocessing, denoising, and enhancement policy for Coin Counter."""
import numpy as np
from scipy import ndimage
from pipeline.jpeg_fast import decode_jpeg_half


def decode_to_arrays(jpeg_bytes: bytes):
    hw, hh, y_buf, ys, cb_buf, cr_buf, cs, c_sx, c_sy = decode_jpeg_half(jpeg_bytes)
    y = np.frombuffer(y_buf, dtype=np.uint8).reshape(-1, ys)[:hh, :hw].astype(np.float32)
    ch = (hh + (1 << c_sy) - 1) >> c_sy
    cw = (hw + (1 << c_sx) - 1) >> c_sx
    cb = np.frombuffer(cb_buf, dtype=np.uint8).reshape(-1, cs)[:ch, :cw].astype(np.float32)
    cr = np.frombuffer(cr_buf, dtype=np.uint8).reshape(-1, cs)[:ch, :cw].astype(np.float32)
    if c_sy:
        cb = np.repeat(cb, 1 << c_sy, axis=0)
        cr = np.repeat(cr, 1 << c_sy, axis=0)
    if c_sx:
        cb = np.repeat(cb, 1 << c_sx, axis=1)
        cr = np.repeat(cr, 1 << c_sx, axis=1)
    return y, cb[:hh, :hw], cr[:hh, :hw]


def build_foreground_mask(y: np.ndarray, cb_u: np.ndarray, cr_u: np.ndarray, bg_thresh: float = 30.0, min_cc_area: int = 12):
    dist = (255.0 - y) + 2.0 * np.abs(cb_u - 128.0) + 2.0 * np.abs(cr_u - 128.0)
    fg = dist > bg_thresh
    if min_cc_area > 1:
        lab, n = ndimage.label(fg)
        if n > 0:
            areas = ndimage.sum(fg, lab, range(1, n + 1))
            keep = np.zeros(n + 1, dtype=bool)
            for idx, a in enumerate(areas, 1):
                if a >= min_cc_area:
                    keep[idx] = True
            fg = keep[lab]
    return fg
