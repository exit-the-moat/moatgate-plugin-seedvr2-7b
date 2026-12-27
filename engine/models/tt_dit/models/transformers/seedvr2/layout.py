# SeedVR2 window layout for the Tenstorrent port (host side, pure torch/python).
# Token storage on the card = plain-window-major: windows sorted by shape group, tokens of a window in (t, h, w)
# order, each window padded to a multiple of 32 rows. Plain blocks read their groups as contiguous slices; shifted
# blocks gather rows into shifted-window order (ttnn.embedding) and scatter back with the inverse index list.
# Window arithmetic copied from upstream models/dit/window.py (Apache-2.0, ByteDance).
import math
from math import ceil
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

TILE = 32


def rup(x, m=TILE):
    return (x + m - 1) // m * m


def windows(size, shifted, nw=(4, 3, 3)):
    t, h, w = size
    rt, rh, rw = nw
    s = math.sqrt((45 * 80) / (h * w))
    RH, RW = round(h * s), round(w * s)
    wh, ww = ceil(RH / rh), ceil(RW / rw)
    wt = ceil(min(t, 30) / rt)
    out = []
    if not shifted:
        nt, nh, nw_ = ceil(t / wt), ceil(h / wh), ceil(w / ww)
        for iw in range(nw_):
            for ih in range(nh):
                for it in range(nt):
                    sl = (it * wt, min((it + 1) * wt, t), ih * wh, min((ih + 1) * wh, h), iw * ww, min((iw + 1) * ww, w))
                    if sl[1] > sl[0] and sl[3] > sl[2] and sl[5] > sl[4]:
                        out.append(sl)
    else:
        st, sh, sw = (0.5 if wt < t else 0), (0.5 if wh < h else 0), (0.5 if ww < w else 0)
        nt, nh, nw_ = ceil((t - st) / wt), ceil((h - sh) / wh), ceil((w - sw) / ww)
        nt, nh, nw_ = (nt + 1 if st else 1), (nh + 1 if sh else 1), (nw_ + 1 if sw else 1)
        for iw in range(nw_):
            for ih in range(nh):
                for it in range(nt):
                    sl = (max(int((it - st) * wt), 0), min(int((it - st + 1) * wt), t),
                          max(int((ih - sh) * wh), 0), min(int((ih - sh + 1) * wh), h),
                          max(int((iw - sw) * ww), 0), min(int((iw - sw + 1) * ww), w))
                    if sl[1] > sl[0] and sl[3] > sl[2] and sl[5] > sl[4]:
                        out.append(sl)
    return out


def win_shape(sl):
    return (sl[1] - sl[0], sl[3] - sl[2], sl[5] - sl[4])


def win_tokens(sl, T, H, W):
    """natural-order token ids of a window, in (t, h, w) order"""
    t = torch.arange(sl[0], sl[1])[:, None, None]
    h = torch.arange(sl[2], sl[3])[None, :, None]
    w = torch.arange(sl[4], sl[5])[None, None, :]
    return (t * H * W + h * W + w).reshape(-1)


@dataclass
class Group:
    shape: Tuple[int, int, int]
    n: int            # windows in the group
    L: int            # tokens per window (logical)
    Lp: int           # padded rows per window
    row0: int         # first row of the group in its layout


@dataclass
class Layout:
    """One window arrangement (plain or shifted) over a set of rows."""
    groups: List[Group]
    rows: int                       # total padded rows
    tok: torch.Tensor               # rows -> natural token id, -1 for pad rows
    n_windows: int


def make_layout(T, H, W, shifted, select=None) -> Layout:
    ws = windows((T, H, W), shifted)
    if select is not None:
        ws = [w for w in ws if select(w)]
    by = {}
    for sl in ws:
        by.setdefault(win_shape(sl), []).append(sl)
    groups, toks, row = [], [], 0
    for shp in sorted(by, key=lambda s: -s[0] * s[1] * s[2]):
        sls = by[shp]
        L = shp[0] * shp[1] * shp[2]
        Lp = rup(L)
        groups.append(Group(shp, len(sls), L, Lp, row))
        for sl in sls:
            tk = win_tokens(sl, T, H, W)
            toks.append(torch.cat([tk, torch.full((Lp - L,), -1, dtype=torch.long)]))
            row += Lp
    return Layout(groups, row, torch.cat(toks), len(ws))


def gather_index(dst: Layout, src: Layout, pad_to=None):
    """for each row of dst: the src row holding the same token (pad rows -> row 0)."""
    inv = torch.full((int(src.tok.max()) + 1,), -1, dtype=torch.long)
    m = src.tok >= 0
    inv[src.tok[m]] = torch.nonzero(m).squeeze(1)
    idx = torch.zeros(dst.rows, dtype=torch.long)
    md = dst.tok >= 0
    idx[md] = inv[dst.tok[md]]
    assert (idx[md] >= 0).all(), "dst needs a token src does not hold"
    return idx


# ---- RoPE ("pixel" frequencies of rotary_embedding_torch, 10 per axis, positions linspace(-1, 1) per window axis)
# Head-dim permutation folded into q/k weights: new dim i <- old 2i, new 64+i <- old 2i+1 (half-rotation form).
PERM = torch.tensor([2 * i for i in range(64)] + [2 * i + 1 for i in range(64)], dtype=torch.long)


def rope_cos_sin(freqs10, shape, Lp):
    t, h, w = shape

    def axis(n):
        pos = torch.linspace(-1.0, 1.0, n)
        return pos[:, None] * freqs10[None, :]          # n x 10

    ft, fh, fw = axis(t), axis(h), axis(w)
    ang = torch.zeros(t, h, w, 64)
    ang[..., 0:10] = ft[:, None, None, :]
    ang[..., 10:20] = fh[None, :, None, :]
    ang[..., 20:30] = fw[None, None, :, :]
    ang = ang.reshape(t * h * w, 64)
    cos = torch.cat([ang.cos(), ang.cos()], -1)
    sin = torch.cat([ang.sin(), ang.sin()], -1)
    pad = Lp - t * h * w
    if pad:
        cos = torch.cat([cos, torch.ones(pad, 128)])
        sin = torch.cat([sin, torch.zeros(pad, 128)])
    return cos, sin


def rot_half_matrix():
    """x @ R = cat(-x[64:], x[:64])"""
    R = torch.zeros(128, 128)
    for i in range(64):
        R[64 + i, i] = -1.0
        R[i, 64 + i] = 1.0
    return R
