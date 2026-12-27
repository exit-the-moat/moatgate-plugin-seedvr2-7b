# SeedVR2 VAE (SD3 VAE inflated to causal 3D, ByteDance-Seed/SeedVR, Apache-2.0) on Tenstorrent (ttnn).
# Port by Exit the Moat (worker vsr), Nov 2026. Whole clip unsliced (mathematically the causal path upstream slices
# with carried conv memory). Activations NTHWC: row-major for conv3d, tile [1, T, HW, C] for norms / adds.
# Weights come from the converted upstream state dict (vae_export.py: diffusers attention keys).
import math
import os

import torch
import ttnn

EPS = 1e-6
G = 32


def _rup(x, m=32):
    return (x + m - 1) // m * m


# conv3d blockings (C_in_block, C_out_block, T_out_block, H_out_block, W_out_block) by padded C_in
_BLOCK = {32: (32, 32, 1, 4, 8), 128: (128, 32, 1, 8, 8), 256: (128, 32, 1, 2, 2), 512: (256, 32, 1, 1, 1)}


import time as _time
from collections import defaultdict as _dd

PROF = _dd(float)
PROF_N = _dd(int)


def _prof(cat):
    """VSR_PROF=1: synchronize and accumulate wall time per category (diagnostics only)"""
    def deco(fn):
        def wrap(self, *a, **k):
            if not os.environ.get("VSR_PROF"):
                return fn(self, *a, **k)
            ttnn.synchronize_device(self.mesh); t0 = _time.time()
            r = fn(self, *a, **k)
            ttnn.synchronize_device(self.mesh)
            PROF[cat] += _time.time() - t0; PROF_N[cat] += 1
            return r
        return wrap
    return deco


def _pick_block(cinp, coutp, k):
    """conv3d blockings from the 30 Nov sweep on one p150a (sweep_conv.py; per-frame shapes of the 1080p decode).
    512->512 at 544x960: 2,365 -> 81 ms; 128->128 at 1088x1920: 70.5 -> 21.7 ms. Cout_block must divide Cout."""
    if os.environ.get("VSR_OLD_BLOCKS"):
        return _BLOCK.get(cinp, (min(cinp, 128), 32, 1, 1, 1))
    if k == (1, 1, 1):
        return (min(cinp, 128), min(coutp, 64), 1, 8, 8)
    if cinp >= 256 and coutp >= 256:
        return (64, 256, 1, 8, 4)
    if cinp == 256 and coutp == 128:
        return (128, 64, 1, 8, 8)
    if cinp == 128 and coutp == 128:
        return (128, 64, 1, 8, 16)
    if cinp == 128 and coutp == 256:
        return (128, 64, 1, 8, 8)
    if cinp == 32:
        return (32, min(coutp, 64), 1, 8, 8)
    return (min(cinp, 128), min(coutp, 32), 1, 8, 8)


def _block_override():
    """VSR_CONV_BLOCK='{"512x512x333": [64,256,1,8,4], "128": [...]}' (keys: Cin_pad x Cout_pad x kernel, or Cin_pad)"""
    import json as _json
    v = os.environ.get("VSR_CONV_BLOCK", "")
    return _json.loads(v) if v else {}


class VAETT:
    def __init__(self, mesh, sd, conv_dtype=ttnn.bfloat16, ccl=None):
        """ccl given (tt_dit CCLManager on a (1, k) mesh): activations split by image height over the k cards;
        conv halos via neighbor_pad, GroupNorm sums all-gathered, mid-attention K / V all-gathered."""
        self.ccl = ccl
        self.k = mesh.get_num_devices() if ccl is not None else 1
        self.mesh = mesh
        self.sd = sd
        self.dtype = conv_dtype
        self.rep = ttnn.ReplicateTensorToMesh(mesh) if mesh.get_num_devices() > 1 else None
        self.grid = mesh.compute_with_storage_grid_size()
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=False)
        self.ckc4 = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
            packer_l1_acc=False)
        self.conv = {}
        self.state = {}      # causal conv memory between time slices (upstream MemoryState.ACTIVE)
        self.slice_idx = 0
        self.vec = {}
        self.gmat = {}

    def mem_gb(self):
        try:
            mv = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
            return round(mv.total_bytes_allocated_per_bank * mv.num_banks / 2 ** 30, 2)
        except Exception as e:  # diagnostics only
            return str(e)[:60]

    def _cache_put(self, c5):
        """VSR_CACHE_BF8=1: keep the causal conv memory as BF8 tiles (half the DRAM; changes numerics slightly)"""
        if not os.environ.get("VSR_CACHE_BF8"):
            return c5
        n, t, h, w, c = self.shape5(c5)
        if h * w < int(os.environ.get("VSR_CACHE_BF8_MIN_PIX", "0")):   # small caches stay bf16 row-major
            return c5
        x = ttnn.to_layout(ttnn.reshape(c5, (1, t, h * w, c)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(c5)
        y = ttnn.typecast(x, ttnn.bfloat8_b); ttnn.deallocate(x)
        return y

    def _cache_get(self, name, h, w, c):
        v = self.state[name]
        if not os.environ.get("VSR_CACHE_BF8") or v.dtype != ttnn.bfloat8_b:
            return v
        t = int(v.shape[1])
        x = ttnn.typecast(v, ttnn.bfloat16)
        x2 = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT); ttnn.deallocate(x)
        return ttnn.reshape(x2, (1, t, h, w, c))

    def cache_gb(self):
        tot = 0
        for v in self.state.values():
            if isinstance(v, list):
                for f_ in v:
                    tot += math.prod(int(d) for d in f_.shape) * 2
                continue
            s = [int(d) for d in v.shape]
            tot += math.prod(s) * (1.0625 if v.dtype == ttnn.bfloat8_b else 2)
        return round(tot / 2 ** 30, 2)

    # ---------------- parameters (lazy, cached per name)
    def _t(self, x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=self.mesh, mesh_mapper=self.rep)

    def _conv_params(self, name):
        if name in self.conv:
            return self.conv[name]
        w = self.sd[name + ".weight"].float()
        b = self.sd.get(name + ".bias")
        b = b.float() if b is not None else torch.zeros(w.shape[0])
        cout, cin = w.shape[:2]
        cinp, coutp = _rup(cin), _rup(cout)
        if cinp != cin:
            w = torch.nn.functional.pad(w, (0, 0, 0, 0, 0, 0, 0, cinp - cin))
        if coutp != cout:
            w = torch.nn.functional.pad(w, (0, 0, 0, 0, 0, 0, 0, 0, 0, coutp - cout))
            b = torch.nn.functional.pad(b, (0, coutp - cout))
        blk = _pick_block(cinp, coutp, tuple(w.shape[2:]))
        ov = _block_override()
        key = f"{cinp}x{coutp}x{w.shape[2]}{w.shape[3]}{w.shape[4]}"
        if key in ov:
            blk = tuple(ov[key])
        elif f"{cinp}" in ov:
            blk = tuple(ov[f"{cinp}"])
        cfg = ttnn.Conv3dConfig(weights_dtype=self.dtype, output_layout=ttnn.ROW_MAJOR_LAYOUT,
                                C_in_block=blk[0], C_out_block=blk[1], T_out_block=blk[2], H_out_block=blk[3],
                                W_out_block=blk[4], compute_with_storage_grid_size=self.grid)
        wt = ttnn.from_torch(w, dtype=self.dtype, pad_value=0)
        wp = ttnn.experimental.prepare_conv3d_weights(weight_tensor=wt, C_in_block=blk[0], device=self.mesh)
        bt = self._t(b.reshape(1, -1), self.dtype)
        p = (wp, bt, cfg, cout, coutp, tuple(w.shape[2:]))
        self.conv[name] = p
        return p

    def _v(self, name):
        if name not in self.vec:
            self.vec[name] = self._t(self.sd[name].float().reshape(1, 1, 1, -1), ttnn.float32)
        return self.vec[name]

    def _G(self, C, hw):
        key = (C, hw)
        if key not in self.gmat:
            cg = C // G
            M = torch.zeros(C, C)
            for g in range(G):
                M[g * cg:(g + 1) * cg, g * cg:(g + 1) * cg] = 1.0 / (cg * hw)
            self.gmat[key] = self._t(M, ttnn.float32)
        return self.gmat[key]

    # ---------------- layout helpers
    @staticmethod
    def shape5(x):
        return [int(s) for s in x.shape]

    @_prof("layout")
    def to_tile(self, x5):
        """row-major [1,T,H,W,C] -> tile [1,T,H*W,C] (HW zero-padded to 32)"""
        n, t, h, w, c = self.shape5(x5)
        x = ttnn.reshape(x5, (1, t, h * w, c))
        return ttnn.to_layout(x, ttnn.TILE_LAYOUT)

    @_prof("layout")
    def to_rm(self, x4, t, h, w, c):
        x = ttnn.to_layout(x4, ttnn.ROW_MAJOR_LAYOUT)
        if x.shape[2] != h * w or x.shape[3] != c:
            x = ttnn.slice(x, (0, 0, 0, 0), (1, t, h * w, c))
        return ttnn.reshape(x, (1, t, h, w, c))

    # ---------------- ops
    @_prof("conv3d")
    def conv3d(self, x5, name, stride=(1, 1, 1), tpad=None, spatial_pad=None, manual_pad_rb=False):
        """causal conv: replicate the first frame (k_t - 1) times (upstream extend_head), zero spatial pad"""
        wp, bt, cfg, cout, coutp, k = self._conv_params(name)
        n, t, h, w, c = self.shape5(x5)
        x_in = x5
        if c != _rup(c):
            x5 = ttnn.pad(x5, [(0, 0), (0, 0), (0, 0), (0, 0), (0, _rup(c) - c)], 0.0)
        sp = ((k[1] - 1) // 2, (k[2] - 1) // 2) if spatial_pad is None else spatial_pad
        if self.k > 1 and sp[0] > 0 and not manual_pad_rb:   # rows from the neighbour cards, new frames only
            s5 = self.shape5(x5)
            x4 = self._halo(ttnn.reshape(x5, (s5[1], s5[2], s5[3], s5[4])), sp[0], sp[0])
            x5 = ttnn.reshape(x4, (1, int(x4.shape[0]), int(x4.shape[1]), s5[3], s5[4]))
            h = int(x4.shape[1])
            sp = (0, sp[1])
        tp = (k[0] - 1) if tpad is None else tpad
        keep = k[0] - stride[0]
        listmode = (tp > 0 and keep > 0 and int(x5.shape[1]) == 1 and not os.environ.get("VSR_CACHE_BF8")
                    and os.environ.get("VSR_STATE_LIST", "1") == "1")
        if listmode:   # frame-wise stages: the state is a list of 1-frame tensors (no slice copies)
            prev = self.state.get(name)
            if isinstance(prev, list):
                frames_ = prev + [x5]
            elif prev is not None:
                frames_ = [ttnn.slice(prev, (0, i, 0, 0, 0), (1, i + 1, h, w, int(x5.shape[4]))) for i in range(int(prev.shape[1]))] + [x5]
            else:
                frames_ = [x5] * (tp + 1)
            self.state[name] = frames_[-keep:]
            x5 = ttnn.concat(frames_[-(tp + 1):], dim=1)
        elif tp > 0:
            prev = self.state.get(name)
            if isinstance(prev, list):
                x5 = ttnn.concat(prev + [x5], dim=1)
            elif prev is not None:
                x5 = ttnn.concat([self._cache_get(name, h, w, int(x5.shape[4])), x5], dim=1)
            else:
                first = ttnn.slice(x5, (0, 0, 0, 0, 0), (1, 1, h, w, x5.shape[4]))
                x5 = ttnn.concat([first] * tp + [x5], dim=1)
            if keep > 0:
                tt_ = int(x5.shape[1])
                old = self.state.get(name)
                self.state[name] = self._cache_put(
                    ttnn.slice(x5, (0, tt_ - keep, 0, 0, 0), (1, tt_, h, w, int(x5.shape[4]))))
                if old is not None and not isinstance(old, list):
                    ttnn.deallocate(old)
        if manual_pad_rb:  # upstream Downsample3D: zero pad right / bottom by 1 (rank-4 pad; rank-5 pad dropped H)
            s5 = self.shape5(x5)
            x4 = ttnn.reshape(x5, (s5[1], s5[2], s5[3], s5[4]))
            if self.k > 1:   # bottom row comes from the card below (zero on the last card); right column local
                x4 = self._halo(x4, 0, 1)
                x4 = ttnn.pad(x4, [(0, 0), (0, 0), (0, 1), (0, 0)], 0.0)
            else:
                x4 = ttnn.pad(x4, [(0, 0), (0, 1), (0, 1), (0, 0)], 0.0)
            x5 = ttnn.reshape(x4, (1, int(x4.shape[0]), int(x4.shape[1]), int(x4.shape[2]), s5[4]))
        if manual_pad_rb:
            sp = ((k[1] - 1) // 2, (k[2] - 1) // 2) if spatial_pad is None else spatial_pad
        if os.environ.get("VSR_DEBUG") == "2":
            ttnn.synchronize_device(self.mesh)
            print("[vae] conv", name, self.shape5(x5), "k", k, "s", stride, "slice", self.slice_idx, flush=True)
        tb = int(os.environ.get("VSR_CONV_TBLOCK", "1"))
        t_out_all = (self.shape5(x5)[1] - k[0]) // stride[0] + 1
        if tb > 1 and t_out_all >= tb and k[0] == 3 and stride[0] == 1:   # time-blocked conv (never T block > T_out)
            cfg = ttnn.Conv3dConfig(weights_dtype=self.dtype, output_layout=ttnn.ROW_MAJOR_LAYOUT,
                                    C_in_block=cfg.C_in_block, C_out_block=cfg.C_out_block, T_out_block=tb,
                                    H_out_block=cfg.H_out_block, W_out_block=cfg.W_out_block,
                                    compute_with_storage_grid_size=self.grid)
        conv = lambda xi: ttnn.experimental.conv3d(
            input_tensor=xi, weight_tensor=wp, bias_tensor=bt, device=self.mesh, config=cfg,
            output_channels=coutp, kernel_size=k, stride=stride, padding=(0, sp[0], sp[1]), padding_mode="zeros",
            dtype=ttnn.bfloat16, groups=1, compute_kernel_config=self.ckc)
        s5 = self.shape5(x5)
        t_out = (s5[1] - k[0]) // stride[0] + 1
        fbytes = s5[2] * s5[3] * s5[4] * 2
        lim = float(os.environ.get("VSR_CONV_MB", "1536")) * 2 ** 20
        tc = max(1, int(lim // fbytes) - (k[0] - 1)) if stride[0] == 1 else max(1, int(lim // fbytes) // 2 - 1)
        if t_out > tc:  # chunk the output frames (each needs k_t input frames): bounds the conv's temporaries
            parts = []
            for o0 in range(0, t_out, tc):
                o1 = min(t_out, o0 + tc)
                xi = ttnn.slice(x5, (0, o0 * stride[0], 0, 0, 0), (1, (o1 - 1) * stride[0] + k[0], s5[2], s5[3], s5[4]))
                parts.append(conv(xi)); ttnn.deallocate(xi)
            if x5 is not x_in:
                ttnn.deallocate(x5)
            y = ttnn.concat(parts, dim=1)
            for p_ in parts:
                ttnn.deallocate(p_)
        else:
            if os.environ.get("VSR_PROF") == "2":
                ttnn.synchronize_device(self.mesh); t0_ = _time.time()
                y = conv(x5); ttnn.synchronize_device(self.mesh)
                key = f"conv {s5[4]}->{coutp} k{k[0]}{k[1]}{k[2]} s{stride[1]} {s5[2]}x{s5[3]} T{s5[1]}"
                PROF[key] += _time.time() - t0_; PROF_N[key] += 1
            else:
                y = conv(x5)
        if coutp != cout:
            s = self.shape5(y)
            y = ttnn.slice(y, (0, 0, 0, 0, 0), (s[0], s[1], s[2], s[3], cout))
        return y

    def _halo(self, x4, top, bottom):
        """[T, H_local, W, C] row-major -> rows from the neighbour cards prepended / appended (zeros at the ends)"""
        from models.tt_dit.parallel.config import vae_neighbor_pad
        return vae_neighbor_pad(self.ccl, x4, cluster_axis=1, dim=1, padding_left=top, padding_right=bottom,
                                padding_mode="zeros")

    def _allsum(self, x2d):
        """sum a small [r, C] tensor over the k cards"""
        if self.k == 1:
            return x2d
        r, c = int(x2d.shape[-2]), int(x2d.shape[-1])
        g = self.ccl.all_gather(ttnn.reshape(x2d, (1, 1, r, c)), dim=0, mesh_axis=1, use_hyperparams=False)
        return ttnn.reshape(ttnn.sum(g, dim=0, keepdim=True), (r, c))

    @_prof("groupnorm")
    def group_norm(self, x4, name, hw, silu):
        return self._group_norm(x4, name, hw, silu)

    def _ones(self, K):
        key = ("ones", K)
        if key not in self.gmat:
            self.gmat[key] = self._t(torch.ones(32, K), ttnn.bfloat16)
        return self.gmat[key]

    def _rowsum(self, x2d, R, C):
        """column sums of [R, C] -> [32, C] fp32 (row 0 used). Two-stage ttnn.sum (rows in nb blocks, partials in
        fp32): 1.6 ms vs 24 ms for the ones-matmul at 1088 x 1920 x 128, rel. error 6e-4 (bench_red2.py)."""
        nb = next((n for n in (64, 32, 16, 8, 4, 2) if R % (32 * n) == 0), 0)
        if nb == 0 or os.environ.get("VSR_GN_SUM") == "matmul":
            return ttnn.matmul(self._ones(R), x2d, compute_kernel_config=self.ckc4, dtype=ttnn.float32)
        t3 = ttnn.reshape(x2d, (nb, R // nb, C))
        a = ttnn.typecast(ttnn.sum(t3, dim=1, keepdim=True, compute_kernel_config=self.ckc4), ttnn.float32)
        b = ttnn.sum(a, dim=0, keepdim=True, compute_kernel_config=self.ckc4)   # [1, 1, C]
        return ttnn.reshape(b, (1, C))

    def _group_norm_mm(self, x4, name, hw, silu):
        """GroupNorm with the reductions as matmuls (ones[32, HW] @ x, fp32 accumulation), centered variance,
        everything else in bf16: ~5 passes over the activation instead of fp32 copies. Per frame."""
        C, T, R = int(x4.shape[3]), int(x4.shape[1]), int(x4.shape[2])
        Rp = _rup(R)
        ones = self._ones(R)  # logical width R; tile padding of ones and x is zero
        Gm = self._G(C, hw * self.k)
        outs = []
        for f in range(T):
            xf = x4 if T == 1 else ttnn.slice(x4, (0, f, 0, 0), (1, f + 1, R, C))
            xf = ttnn.reshape(xf, (R, C))
            s1 = self._allsum(self._rowsum(xf, R, C))  # [r, C] fp32, row 0 = column sums
            mean = ttnn.matmul(ttnn.slice(s1, (0, 0), (1, C)), Gm, compute_kernel_config=self.ckc4)  # [1, C] fp32
            d = ttnn.subtract(xf, ttnn.typecast(mean, ttnn.bfloat16))
            d2 = ttnn.multiply(d, d)
            s2 = self._allsum(self._rowsum(d2, R, C))
            ttnn.deallocate(d2)
            var = ttnn.matmul(ttnn.slice(s2, (0, 0), (1, C)), Gm, compute_kernel_config=self.ckc4)
            scale = ttnn.multiply(ttnn.rsqrt(ttnn.add(var, EPS)), ttnn.reshape(self._v(name + ".weight"), (1, C)))
            y = ttnn.multiply(d, ttnn.typecast(scale, ttnn.bfloat16)); ttnn.deallocate(d)
            y2 = ttnn.add(y, ttnn.typecast(ttnn.reshape(self._v(name + ".bias"), (1, C)), ttnn.bfloat16)); ttnn.deallocate(y)
            if silu:
                y3 = ttnn.silu(y2); ttnn.deallocate(y2); y2 = y3
            outs.append(ttnn.reshape(y2, (1, 1, R, C)))
        if T == 1:
            return outs[0]
        out = ttnn.concat(outs, dim=1)
        for o in outs:
            ttnn.deallocate(o)
        return out

    def _group_norm(self, x4, name, hw, silu):
        if os.environ.get("VSR_GN", "mm") == "mm":
            return self._group_norm_mm(x4, name, hw, silu)
        """x4 tile [1,T,HWp,C] bf16 -> GroupNorm(32) per frame, stats in fp32, processed in row chunks so the fp32
        temporaries stay small (pass 1: sums per chunk; pass 2: normalize per chunk). Pad rows are zero."""
        C, T, R = int(x4.shape[3]), int(x4.shape[1]), int(x4.shape[2])
        lim = float(os.environ.get("VSR_GN_MB", "256")) * 2 ** 20
        rc = max(32, int(lim // (T * C * 4)) // 32 * 32)
        bounds = [(r0, min(R, r0 + rc)) for r0 in range(0, R, rc)]
        s1 = s2 = None
        for r0, r1 in bounds:
            xs = x4 if len(bounds) == 1 else ttnn.slice(x4, (0, 0, r0, 0), (1, T, r1, C))
            xf = ttnn.typecast(xs, ttnn.float32)
            a = ttnn.sum(xf, dim=2, keepdim=True)
            x2 = ttnn.multiply(xf, xf); ttnn.deallocate(xf)
            b = ttnn.sum(x2, dim=2, keepdim=True); ttnn.deallocate(x2)
            if xs is not x4:
                ttnn.deallocate(xs)
            s1 = a if s1 is None else ttnn.add(s1, a)
            s2 = b if s2 is None else ttnn.add(s2, b)
        Gm = self._G(C, hw)
        mean = ttnn.matmul(s1, Gm, compute_kernel_config=self.ckc4)
        ex2 = ttnn.matmul(s2, Gm, compute_kernel_config=self.ckc4)
        var = ttnn.subtract(ex2, ttnn.multiply(mean, mean))
        inv = ttnn.rsqrt(ttnn.add(var, EPS))
        scale = ttnn.multiply(inv, self._v(name + ".weight"))
        shift = ttnn.subtract(self._v(name + ".bias"), ttnn.multiply(mean, scale))
        outs = []
        for r0, r1 in bounds:
            xs = x4 if len(bounds) == 1 else ttnn.slice(x4, (0, 0, r0, 0), (1, T, r1, C))
            xf = ttnn.typecast(xs, ttnn.float32)
            if xs is not x4:
                ttnn.deallocate(xs)
            y = ttnn.multiply(xf, scale); ttnn.deallocate(xf)
            y2 = ttnn.add(y, shift); ttnn.deallocate(y)
            if silu:
                y3 = ttnn.silu(y2); ttnn.deallocate(y2); y2 = y3
            outs.append(ttnn.typecast(y2, ttnn.bfloat16)); ttnn.deallocate(y2)
        if len(outs) == 1:
            return outs[0]
        out = ttnn.concat(outs, dim=2)
        for o in outs:
            ttnn.deallocate(o)
        return out

    def resnet(self, x5, pre):
        n, t, h, w, c = self.shape5(x5)
        xt = self.to_tile(x5)
        y = self.group_norm(xt, pre + ".norm1", h * w, True)
        y5 = self.to_rm(y, t, h, w, c); ttnn.deallocate(y)
        y5 = self.conv3d(y5, pre + ".conv1")
        co = int(y5.shape[4])
        yt = self.to_tile(y5); ttnn.deallocate(y5)
        y = self.group_norm(yt, pre + ".norm2", h * w, True); ttnn.deallocate(yt)
        y5 = self.to_rm(y, t, h, w, co); ttnn.deallocate(y)
        y5 = self.conv3d(y5, pre + ".conv2")
        yt = self.to_tile(y5); ttnn.deallocate(y5)
        if (pre + ".conv_shortcut.weight") in self.sd:
            s5 = self.conv3d(x5, pre + ".conv_shortcut")
            st = self.to_tile(s5); ttnn.deallocate(s5); ttnn.deallocate(xt)
            xt = st
        out = ttnn.add(xt, yt); ttnn.deallocate(xt); ttnn.deallocate(yt)
        return self.to_rm(out, t, h, w, co)

    @_prof("attention")
    def attention(self, x5, pre):
        """diffusers Attention (_from_deprecated_attn_block): GN, single 512-d head per frame, residual"""
        n, t, h, w, c = self.shape5(x5)
        xt = self.to_tile(x5)
        y = self.group_norm(xt, pre + ".group_norm", h * w, False)
        hw = h * w
        lin = lambda a, k: ttnn.linear(a, self._lw(pre + f".{k}.weight"), bias=self._lb(pre + f".{k}.bias"),
                                       compute_kernel_config=self.ckc)
        q, k_, v = lin(y, "to_q"), lin(y, "to_k"), lin(y, "to_v"); ttnn.deallocate(y)
        scale = 1.0 / math.sqrt(c)
        outs = []
        chunk = int(os.environ.get("VSR_VAE_ATT_CHUNK", "2048"))
        hp1 = _rup(hw)
        if hp1 != hw:  # make padding explicit: zero k/v rows + a -inf column mask on the scores
            k_ = ttnn.pad(k_, [(0, 0), (0, 0), (0, hp1 - hw), (0, 0)], 0.0)
            v = ttnn.pad(v, [(0, 0), (0, 0), (0, hp1 - hw), (0, 0)], 0.0)
        if self.k > 1:   # keys / values from every card (each card keeps its own query rows)
            k2 = self.ccl.all_gather(k_, dim=2, mesh_axis=1, use_hyperparams=False); ttnn.deallocate(k_); k_ = k2
            v2 = self.ccl.all_gather(v, dim=2, mesh_axis=1, use_hyperparams=False); ttnn.deallocate(v); v = v2
        hp = hp1 * self.k
        if hp1 != hw:
            m = torch.zeros(1, 1, 1, hp)
            for c_ in range(self.k):
                m[..., c_ * hp1 + hw:(c_ + 1) * hp1] = -1e9
            mask = self._t(m, ttnn.float32)
        else:
            mask = None
        for f in range(t):
            qf = ttnn.slice(q, (0, f, 0, 0), (1, f + 1, hw, c))
            kf = ttnn.slice(k_, (0, f, 0, 0), (1, f + 1, hp, c))
            vf = ttnn.slice(v, (0, f, 0, 0), (1, f + 1, hp, c))
            kT = ttnn.transpose(kf, -2, -1)
            parts = []
            for r0 in range(0, hw, chunk):
                qc = ttnn.slice(qf, (0, 0, r0, 0), (1, 1, min(hw, r0 + chunk), c))
                sc = ttnn.matmul(qc, kT, compute_kernel_config=self.ckc4, dtype=ttnn.float32)
                sc = ttnn.multiply(sc, scale)
                if mask is not None:
                    sc = ttnn.add(sc, mask)
                pr = ttnn.softmax(sc, dim=-1, numeric_stable=True)
                o = ttnn.matmul(ttnn.typecast(pr, ttnn.bfloat16), vf, compute_kernel_config=self.ckc)
                parts.append(o)
            outs.append(parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=2))
        o = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=1)
        o = lin(o, "to_out.0")
        out = ttnn.add(xt, o); ttnn.deallocate(xt); ttnn.deallocate(o)
        return self.to_rm(out, t, h, w, c)

    def _lw(self, name):
        if name not in self.vec:
            self.vec[name] = self._t(self.sd[name].float().T)
        return self.vec[name]

    def _lb(self, name):
        if name not in self.vec:
            self.vec[name] = self._t(self.sd[name].float().reshape(1, -1))
        return self.vec[name]

    @_prof("upsample")
    def upsample(self, x5, pre, temporal):
        """upscale_conv (1x1x1, C -> 8C or 4C) + rearrange 'b (x y z c) f h w -> b c (f z) (h x) (w y)'; remove_head.
        Frame by frame (the 8C intermediate is large at 1080p)."""
        n, t, h, w, c = self.shape5(x5)
        z = 2 if temporal else 1
        frames = []
        for f in range(t):
            xf = ttnn.slice(x5, (0, f, 0, 0, 0), (1, f + 1, h, w, c))
            xt = self.to_tile(xf); ttnn.deallocate(xf)
            u = ttnn.linear(xt, self._lw(pre + ".upscale_conv.weight_2d"), bias=self._lb(pre + ".upscale_conv.bias"),
                            compute_kernel_config=self.ckc)
            ttnn.deallocate(xt)
            u5 = self.to_rm(u, 1, h, w, 4 * z * c); ttnn.deallocate(u)
            a = ttnn.reshape(u5, (h, w, 2, 2 * z * c))           # channels (x, y, z, c)
            a2 = ttnn.permute(a, (0, 2, 1, 3))                   # [h, x, w, (y z c)]
            ttnn.deallocate(u5)
            a2 = ttnn.reshape(a2, (1, h * 2 * w * 2, z, c))
            if z == 2:
                a3 = ttnn.permute(a2, (0, 2, 1, 3)); ttnn.deallocate(a2); a2 = a3   # [1, z, (h x w y), c]
            frames.append(ttnn.reshape(a2, (1, z, h * 2, w * 2, c)))
        if temporal and self.slice_idx == 0:  # upstream remove_head only outside MemoryState.ACTIVE
            f0 = ttnn.slice(frames[0], (0, 0, 0, 0, 0), (1, 1, 2 * h, 2 * w, c))
            ttnn.deallocate(frames[0]); frames[0] = f0
        y5 = frames[0] if len(frames) == 1 else ttnn.concat(frames, dim=1)
        if len(frames) > 1:
            for fr in frames:
                ttnn.deallocate(fr)
        return self.conv3d(y5, pre + ".conv")

    # ---------------- encoder / decoder
    def decode(self, z5):
        """z5: row-major [1, T, h, w, 16] (unscaled latent) -> [1, T', H, W, 3]"""
        p = "decoder"
        x = self.conv3d(z5, f"{p}.conv_in")
        x = self.resnet(x, f"{p}.mid_block.resnets.0")
        x = self.attention(x, f"{p}.mid_block.attentions.0")
        x = self.resnet(x, f"{p}.mid_block.resnets.1")
        tr = bool(os.environ.get("VSR_TRACE"))
        self.trace = {"mid": x} if tr else {}
        fw = int(os.environ.get("VSR_DEC_FRAMEWISE_FROM", "2"))  # up blocks >= this run one frame at a time
        for i in range(fw):
            x = self._up_block(x, i, tr)
        n, t = self.shape5(x)[:2]
        if os.environ.get("VSR_MEMDBG"):
            print("[mem] slice", self.slice_idx, "after up", fw - 1, "dram", self.mem_gb(), "cache", self.cache_gb(), flush=True)
        if t == 1 or fw >= 4:
            return self._dec_tail(x, fw, tr)
        outs = []
        for f in range(t):  # causal state per conv carries the time context frame to frame
            xf = ttnn.slice(x, (0, f, 0, 0, 0), (1, f + 1) + tuple(self.shape5(x)[2:]))
            outs.append(self._dec_tail(xf, fw, tr))
            if os.environ.get("VSR_MEMDBG"):
                print("[mem] slice", self.slice_idx, "frame", f, "dram", self.mem_gb(), "cache", self.cache_gb(), flush=True)
        if not tr:
            ttnn.deallocate(x)
        y = ttnn.concat(outs, dim=1)
        for o in outs:
            ttnn.deallocate(o)
        if tr:
            for k_, v_ in list(self.trace.items()):
                if isinstance(v_, list):
                    self.trace[k_] = ttnn.concat(v_, dim=1)
        return y

    def _up_block(self, x, i, tr):
        p = "decoder"
        for j in range(3):
            x = self.resnet(x, f"{p}.up_blocks.{i}.resnets.{j}")
        if i < 3:
            x = self.upsample(x, f"{p}.up_blocks.{i}.upsamplers.0", temporal=(i < 2))
        if tr:
            if i >= int(os.environ.get("VSR_DEC_FRAMEWISE_FROM", "2")):
                self.trace.setdefault(f"up{i}", []).append(x)
            else:
                self.trace[f"up{i}"] = x
        return x

    def _dec_tail(self, x, fw, tr):
        p = "decoder"
        for i in range(fw, 4):
            x = self._up_block(x, i, tr)
        n, t, h, w, c = self.shape5(x)
        xt = self.to_tile(x)
        y = self.group_norm(xt, f"{p}.conv_norm_out", h * w, True); ttnn.deallocate(xt)
        y5 = self.to_rm(y, t, h, w, c)
        return self.conv3d(y5, f"{p}.conv_out")

    def encode(self, x5):
        """x5: row-major [1, T, H, W, 3] in -1..1 -> moments [1, T', h, w, 32] (mean 16 | logvar 16)"""
        p = "encoder"
        x = self.conv3d(x5, f"{p}.conv_in")
        tr = bool(os.environ.get("VSR_TRACE"))
        self.trace = {}
        for i in range(4):
            for j in range(2):
                x = self.resnet(x, f"{p}.down_blocks.{i}.resnets.{j}")
            if i < 3:
                temporal = i >= 1
                x = self.conv3d(x, f"{p}.down_blocks.{i}.downsamplers.0.conv",
                                stride=(2 if temporal else 1, 2, 2), tpad=2 if temporal else 0,
                                spatial_pad=(0, 0), manual_pad_rb=True)
            if tr:
                self.trace[f"down{i}"] = x
            if os.environ.get("VSR_DEBUG"):
                print("[vae] down", i, self.shape5(x), flush=True)
        x = self.resnet(x, f"{p}.mid_block.resnets.0")
        x = self.attention(x, f"{p}.mid_block.attentions.0")
        x = self.resnet(x, f"{p}.mid_block.resnets.1")
        if tr:
            self.trace["mid"] = x
        n, t, h, w, c = self.shape5(x)
        xt = self.to_tile(x)
        y = self.group_norm(xt, f"{p}.conv_norm_out", h * w, True); ttnn.deallocate(xt)
        y5 = self.to_rm(y, t, h, w, c)
        return self.conv3d(y5, f"{p}.conv_out")


HEARTBEAT = None   # optional callable, called once per time slice (batch watchdog)


def run_sliced(vae, fn, x_thwc, first, step):
    """upstream causal slicing: first slice `first` frames, then `step` each, conv memory carried; host in/out.
    x_thwc: torch [T, H, W, C]; returns torch [T', H', W', C']"""
    vae.state = {}
    outs, i, k = [], 0, 0
    T = x_thwc.shape[0]
    while i < T:
        n = first if k == 0 else step
        xs = x_thwc[i:i + n]
        vae.slice_idx = k
        if HEARTBEAT is not None:
            HEARTBEAT()
        mm = ttnn.ShardTensorToMesh(vae.mesh, dim=2) if vae.k > 1 else vae.rep
        x5 = ttnn.from_torch(xs.unsqueeze(0).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                             device=vae.mesh, mesh_mapper=mm)
        y = fn(x5)
        if vae.k > 1:
            outs.append(ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(vae.mesh, dim=2))[0].float())
        else:
            outs.append(ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(vae.mesh, dim=0) if vae.rep else None)[0].float())
        ttnn.deallocate(y); ttnn.deallocate(x5)
        i += n; k += 1
    for v in vae.state.values():
        if not isinstance(v, list):
            ttnn.deallocate(v)
    vae.state = {}; vae.slice_idx = 0
    return torch.cat(outs, 0)


def prepare_sd(sd):
    """add 2D views of the 1x1x1 upscale convs (linear weights)"""
    out = dict(sd)
    for k in list(sd):
        if k.endswith("upscale_conv.weight"):
            out[k.replace(".weight", ".weight_2d")] = sd[k].reshape(sd[k].shape[0], sd[k].shape[1])
    return out
