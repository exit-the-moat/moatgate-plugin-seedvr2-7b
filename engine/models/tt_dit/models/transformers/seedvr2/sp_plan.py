# SeedVR2 window-aligned sequence parallel over 2 cards: which windows run where, and every gather index.
# Plain windows split at a time boundary (no exchange); shifted windows straddling the cut run on one card and borrow
# the other card's tokens (halo), their outputs go back. Group structures equalized with dummy windows (weight 0).
from dataclasses import dataclass
from typing import List

import torch

from .layout import Group, Layout, rup, win_shape, win_tokens, windows


@dataclass
class SPPlan:
    k: int
    plain: List[Layout]
    shift: List[Layout]
    rows_plain: int
    rows_shift: int
    send_idx: List[torch.Tensor]    # per card: its local plain rows the other card needs (len hmax, pad 0)
    shift_idx: List[torch.Tensor]   # per card: rows of [local plain | all-gathered sends] in its shifted order
    ret_idx: List[torch.Tensor]     # per card: its shifted rows holding the other card's tokens (len rmax, pad 0)
    plain_idx: List[torch.Tensor]   # per card: rows of [local shifted out | all-gathered returns] in plain order
    hmax: int
    rmax: int
    n_windows: int
    n_windows_shift: int
    wplain: List[List[torch.Tensor]]
    wshift: List[List[torch.Tensor]]


def _vol(w):
    s = win_shape(w)
    return s[0] * s[1] * s[2]


def _equalize(per_card_ws, T, H, W):
    shapes = sorted({win_shape(w) for ws in per_card_ws for w in ws}, key=lambda s: -s[0] * s[1] * s[2])
    count = {s: max(sum(1 for w in ws if win_shape(w) == s) for ws in per_card_ws) for s in shapes}
    lays, weights = [], []
    for ws in per_card_ws:
        groups, toks, wts, row = [], [], [], 0
        for s in shapes:
            mine = [w for w in ws if win_shape(w) == s]
            L = s[0] * s[1] * s[2]
            Lp = rup(L)
            groups.append(Group(s, count[s], L, Lp, row))
            for w in mine:
                tk = win_tokens(w, T, H, W)
                toks.append(torch.cat([tk, torch.full((Lp - L,), -1, dtype=torch.long)]))
            for _ in range(count[s] - len(mine)):
                toks.append(torch.full((Lp,), -1, dtype=torch.long))
            wts.append(torch.tensor([1.0] * len(mine) + [0.0] * (count[s] - len(mine))))
            row += count[s] * Lp
        lays.append(Layout(groups, row, torch.cat(toks), len(ws)))
        weights.append(wts)
    return lays, weights


def make_sp_plan(T, H, W, k=2) -> SPPlan:
    assert k == 2
    wp = windows((T, H, W), False)
    ws = windows((T, H, W), True)
    N = T * H * W
    starts = sorted({w[0] for w in wp})
    best = None
    for c in starts[1:]:
        n0 = sum(_vol(w) for w in wp if w[0] < c)
        if best is None or abs(2 * n0 - N) < best[0]:
            best = (abs(2 * n0 - N), c)
    cut = best[1]
    plain, wplain = _equalize([[w for w in wp if w[0] < cut], [w for w in wp if w[0] >= cut]], T, H, W)
    owner = torch.full((N,), -1, dtype=torch.long)
    lrow = torch.full((N,), -1, dtype=torch.long)
    for c in range(2):
        m = plain[c].tok >= 0
        owner[plain[c].tok[m]] = c
        lrow[plain[c].tok[m]] = torch.nonzero(m).squeeze(1)
    assert (owner >= 0).all()
    sw, load, strad = [[], []], [0, 0], []
    for w in ws:
        o = owner[win_tokens(w, T, H, W)]
        if (o == 0).all():
            sw[0].append(w); load[0] += o.numel()
        elif (o == 1).all():
            sw[1].append(w); load[1] += o.numel()
        else:
            strad.append(w)
    for w in sorted(strad, key=lambda w: -_vol(w)):
        c = 0 if load[0] <= load[1] else 1
        sw[c].append(w); load[c] += _vol(w)
    shift, wshift = _equalize(sw, T, H, W)
    rows_plain, rows_shift = plain[0].rows, shift[0].rows
    assert plain[1].rows == rows_plain and shift[1].rows == rows_shift
    need = []
    for c in range(2):
        t = shift[c].tok[shift[c].tok >= 0]
        need.append(t[owner[t] != c])
    hmax = rup(max(1, max(n.numel() for n in need)))
    send_idx, shift_idx = [None, None], [None, None]
    for c in range(2):
        si = torch.zeros(hmax, dtype=torch.long)
        si[: need[c].numel()] = lrow[need[c]]
        send_idx[1 - c] = si
    for c in range(2):
        o = 1 - c
        pos = torch.full((N,), -1, dtype=torch.long)
        pos[need[c]] = torch.arange(need[c].numel())
        tok = shift[c].tok
        idx = torch.zeros(rows_shift, dtype=torch.long)
        m = tok >= 0
        tm = tok[m]
        local = owner[tm] == c
        v = torch.where(local, lrow[tm], rows_plain + o * hmax + pos[tm])
        idx[m] = v
        shift_idx[c] = idx
    comp_row = [torch.full((N,), -1, dtype=torch.long) for _ in range(2)]
    for c in range(2):
        m = shift[c].tok >= 0
        comp_row[c][shift[c].tok[m]] = torch.nonzero(m).squeeze(1)
    ret_toks = []
    for c in range(2):
        t = shift[c].tok[shift[c].tok >= 0]
        ret_toks.append(t[owner[t] != c])
    rmax = rup(max(1, max(t.numel() for t in ret_toks)))
    ret_idx = []
    for c in range(2):
        ri = torch.zeros(rmax, dtype=torch.long)
        ri[: ret_toks[c].numel()] = comp_row[c][ret_toks[c]]
        ret_idx.append(ri)
    plain_idx = []
    for c in range(2):
        o = 1 - c
        rpos = torch.full((N,), -1, dtype=torch.long)
        rpos[ret_toks[o]] = torch.arange(ret_toks[o].numel())
        tok = plain[c].tok
        idx = torch.zeros(rows_plain, dtype=torch.long)
        m = tok >= 0
        tm = tok[m]
        here = comp_row[c][tm] >= 0
        idx[m] = torch.where(here, comp_row[c][tm], rows_shift + o * rmax + rpos[tm])
        plain_idx.append(idx)
    return SPPlan(2, plain, shift, rows_plain, rows_shift, send_idx, shift_idx, ret_idx, plain_idx, hmax, rmax,
                  len(wp), len(ws), wplain, wshift)


def check_sp_plan(p: SPPlan, N):
    loc = [torch.where(p.plain[c].tok >= 0, p.plain[c].tok, torch.full_like(p.plain[c].tok, -7)) for c in range(2)]
    ag = torch.cat([loc[c][p.send_idx[c]] for c in range(2)])
    for c in range(2):
        got = torch.cat([loc[c], ag])[p.shift_idx[c]]
        m = p.shift[c].tok >= 0
        assert (got[m] == p.shift[c].tok[m]).all(), f"shift gather wrong on card {c}"
    sout = [torch.where(p.shift[c].tok >= 0, p.shift[c].tok, torch.full_like(p.shift[c].tok, -9)) for c in range(2)]
    agr = torch.cat([sout[c][p.ret_idx[c]] for c in range(2)])
    for c in range(2):
        got = torch.cat([sout[c], agr])[p.plain_idx[c]]
        m = p.plain[c].tok >= 0
        assert (got[m] == p.plain[c].tok[m]).all(), f"return gather wrong on card {c}"
    cover = torch.zeros(N, dtype=torch.long)
    for c in range(2):
        t = p.shift[c].tok
        cover[t[t >= 0]] += 1
    assert (cover == 1).all()
    cover = torch.zeros(N, dtype=torch.long)
    for c in range(2):
        t = p.plain[c].tok
        cover[t[t >= 0]] += 1
    assert (cover == 1).all()
    return True
