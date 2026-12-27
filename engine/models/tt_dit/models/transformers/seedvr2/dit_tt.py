# SeedVR2-7B DiT on Tenstorrent (ttnn). Port by Exit the Moat (worker vsr), Nov 2026. Model: ByteDance-Seed/SeedVR2-7B
# (Apache-2.0). One mesh (1 x k devices); weights replicated; tokens split by windows (window-aligned sequence
# parallel) - the 1-device case is the k = 1 special case.
#
# Per block (all per-token ops on the plain-window-major storage rows):
#   x_attn = AdaIn(RMS(x)); plain block: qkv per window group = contiguous slice; shifted block: rows gathered into
#   shifted-window order first (ttnn.embedding), attention out projected and gathered back.
#   attention = joint SDPA per window-shape group: q/k/v [n_win, 24, L, 128] + text [n_win, 24, 58, 128] (rear);
#   text out = sum over windows / count. Then gate, residual, MLP (GELU tanh), gate, residual.
import math
import os
import time

import torch
import ttnn

from .layout import PERM, Layout, gather_index, make_layout, rope_cos_sin, rot_half_matrix, rup

D, NH, HD, TXT_IN = 3072, 24, 128, 5120
EPS = 1e-5


import time as _time
from collections import defaultdict as _dd

PROF = _dd(float)
PROF_N = _dd(int)


def _prof(cat):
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


def _env(k, d):
    return os.environ.get(k, d)


class SeedVR2TT:
    def __init__(self, mesh, sd, wdtype=ttnn.bfloat8_b, txt_wdtype=ttnn.bfloat16, blocks=range(36)):
        self.mesh = mesh
        self.sd = sd
        self.blocks = list(blocks)
        self.wdtype = wdtype
        self.txt_wdtype = txt_wdtype
        rep = ttnn.ReplicateTensorToMesh(mesh) if mesh.get_num_devices() > 1 else None
        self.rep = rep
        hifi = _env("VSR_FIDELITY", "hifi2").lower()
        fid = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}[hifi]
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
        self.sdpa_ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False,
            packer_l1_acc=False)
        qc = int(_env("VSR_QCHUNK", "256")); kc = int(_env("VSR_KCHUNK", "256"))
        grid = mesh.compute_with_storage_grid_size()
        self.sdpa_pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=qc, k_chunk_size=kc,
                                              exp_approx_mode=False)
        self.R = self._t(rot_half_matrix(), ttnn.bfloat16)
        self.W = {}
        t0 = time.time()
        for b in self.blocks:
            self.W[b] = self._load_block(b)
        self.load_s = time.time() - t0

    # ---------------- helpers
    def _t(self, x, dtype, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=self.mesh, mesh_mapper=self.rep,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def _p(self, b, k):
        return self.sd[f"blocks.{b}.{k}"].float()

    def _vec(self, v):
        return self._t(v.reshape(1, 1, 1, -1), ttnn.bfloat16)

    def _load_block(self, b):
        W = {}
        for br, wd in (("vid", self.wdtype), ("txt", self.txt_wdtype)):
            qkv = self._p(b, f"attn.proj_qkv.{br}.weight").view(3, NH, HD, D)
            qkv = torch.stack([qkv[0][:, PERM], qkv[1][:, PERM], qkv[2]]).reshape(3 * NH * HD, D)
            W[f"{br}.qkv"] = self._t(qkv.T, wd)
            W[f"{br}.out"] = self._t(self._p(b, f"attn.proj_out.{br}.weight").T, wd)
            W[f"{br}.out_b"] = self._vec(self._p(b, f"attn.proj_out.{br}.bias"))
            W[f"{br}.nq"] = self._t(self._p(b, f"attn.norm_q.{br}.weight")[PERM].reshape(1, 1, HD // 32, 32), ttnn.bfloat16,
                                    ttnn.ROW_MAJOR_LAYOUT)
            W[f"{br}.nk"] = self._t(self._p(b, f"attn.norm_k.{br}.weight")[PERM].reshape(1, 1, HD // 32, 32), ttnn.bfloat16,
                                    ttnn.ROW_MAJOR_LAYOUT)
            W[f"{br}.m1"] = self._t(self._p(b, f"mlp.{br}.proj_in.weight").T, wd)
            W[f"{br}.m1_b"] = self._vec(self._p(b, f"mlp.{br}.proj_in.bias"))
            W[f"{br}.m2"] = self._t(self._p(b, f"mlp.{br}.proj_out.weight").T, wd)
            W[f"{br}.m2_b"] = self._vec(self._p(b, f"mlp.{br}.proj_out.bias"))
        W["freqs"] = self._p(b, "attn.rope.rope.freqs")
        return W

    def set_emb(self, emb):
        """emb: (18432,) fp32 time embedding (shared by all blocks) -> per block AdaSingle vectors"""
        e = emb.float().view(D, 2, 3)
        self.ada = {}
        for b in self.blocks:
            A = {}
            for br in ("vid", "txt"):
                for li, layer in enumerate(("attn", "mlp")):
                    sh, sc, g = e[:, li, 0], e[:, li, 1], e[:, li, 2]
                    scv = sc + self._p(b, f"ada.{br}.{layer}_scale"); shv = sh + self._p(b, f"ada.{br}.{layer}_shift")
                    A[f"{br}.{layer}.scale"] = self._vec(scv)
                    A[f"{br}.{layer}.shift"] = self._vec(shv)
                    A[f"{br}.{layer}.scale_rm"] = self._t(scv.reshape(1, 1, D // 32, 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                    A[f"{br}.{layer}.shift_rm"] = self._t(shv.reshape(1, 1, D // 32, 32), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
                    A[f"{br}.{layer}.gate"] = self._vec(g + self._p(b, f"ada.{br}.{layer}_gate"))
            self.ada[b] = A

    def set_shape(self, T, H, W):
        """token grid (after the 1x2x2 patch). Builds plain / shifted layouts, gather indices, rope tables."""
        self.grid = (T, H, W)
        self.L_plain = make_layout(T, H, W, False)
        self.L_shift = make_layout(T, H, W, True)
        self.idx_to_shift = gather_index(self.L_shift, self.L_plain)
        self.idx_to_plain = gather_index(self.L_plain, self.L_shift)
        u = lambda i: ttnn.from_torch(i.to(torch.int32).reshape(1, -1), dtype=ttnn.uint32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, mesh_mapper=self.rep)
        self.ti_shift, self.ti_plain = u(self.idx_to_shift), u(self.idx_to_plain)
        self.rope = {}
        freqs = self.W[self.blocks[0]]["freqs"]
        for lay in (self.L_plain, self.L_shift):
            for g in lay.groups:
                if g.shape not in self.rope:
                    c, s = rope_cos_sin(freqs, g.shape, g.Lp)
                    self.rope[g.shape] = (self._t(c.reshape(1, 1, g.Lp, HD), ttnn.bfloat16),
                                          self._t(s.reshape(1, 1, g.Lp, HD), ttnn.bfloat16))

    def _shard_rows(self, per_card, dtype, layout):
        """per-card torch tensors [1, ...] (same shape) -> one mesh tensor, card c gets per_card[c] (dim 0 shard)"""
        return ttnn.from_torch(torch.cat(per_card, 0).contiguous(), dtype=dtype, layout=layout, device=self.mesh,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))

    def set_shape_sp(self, T, H, W, ccl):
        """2 cards: window-aligned sequence split (sp_plan.py). ccl: tt_dit CCLManager on the (1, 2) mesh."""
        from .sp_plan import make_sp_plan
        self.grid = (T, H, W)
        P = make_sp_plan(T, H, W)
        self.sp, self.ccl = P, ccl
        self.L_plain, self.L_shift = P.plain[0], P.shift[0]      # group structure, identical on both cards
        idx = lambda lst: self._shard_rows([i.to(torch.int32).reshape(1, -1) for i in lst], ttnn.uint32,
                                           ttnn.ROW_MAJOR_LAYOUT)
        self.ti_send, self.ti_shift = idx(P.send_idx), idx(P.shift_idx)
        self.ti_ret, self.ti_plain = idx(P.ret_idx), idx(P.plain_idx)
        self.tw = {}
        for name, lay, wl in (("plain", self.L_plain, P.wplain), ("shift", self.L_shift, P.wshift)):
            for gi, g in enumerate(lay.groups):
                if any(float(wl[c][gi].min()) < 1 for c in range(2)):   # dummy windows: zero their text output
                    per = [wl[c][gi].reshape(g.n, 1, 1, 1).expand(g.n, NH, 58, HD).contiguous() for c in range(2)]
                    self.tw[(name, gi)] = self._shard_rows(per, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.rope = {}
        freqs = self.W[self.blocks[0]]["freqs"]
        for lay in (self.L_plain, self.L_shift):
            for g in lay.groups:
                if g.shape not in self.rope:
                    c_, s_ = rope_cos_sin(freqs, g.shape, g.Lp)
                    self.rope[g.shape] = (self._t(c_.reshape(1, 1, g.Lp, HD), ttnn.bfloat16),
                                          self._t(s_.reshape(1, 1, g.Lp, HD), ttnn.bfloat16))

    def _ag(self, x, dim):
        return self.ccl.all_gather(x, dim=dim, mesh_axis=1, use_hyperparams=False)

    # ---------------- ops
    @_prof("linear")
    def _lin(self, x, w, b=None, act=None):
        if _env("VSR_MM", "minimal") == "minimal":
            M, K, N = x.padded_shape[-2], x.padded_shape[-1], w.padded_shape[-1]
            bm, bk, bn = (int(v) for v in _env("VSR_MM_BLOCK", "8,8,8").split(","))
            sh, sw = (int(v) for v in _env("VSR_MM_SUB", "2,2").split(","))
            Mt, Nt = -(-M // 32), -(-N // 32)
            cfg = ttnn.MinimalMatmulConfig(M_block_size=bm if Mt >= bm else sh, K_block_size=bk,
                                           N_block_size=bn if Nt >= bn else sw, subblock_h=sh, subblock_w=sw,
                                           compute_with_storage_grid_size=self.mesh.compute_with_storage_grid_size())
            if b is not None and len(b.shape) == 4:
                b = ttnn.reshape(b, (1, b.shape[-1]))
            return ttnn.experimental.minimal_matmul(input_tensor=x, weight_tensor=w, bias_tensor=b, config=cfg,
                                                    compute_kernel_config=self.ckc, dtype=ttnn.bfloat16,
                                                    fused_activation=act)
        y = ttnn.linear(x, w, bias=b, compute_kernel_config=self.ckc, dtype=ttnn.bfloat16,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG, activation=act)
        return y

    @_prof("adain")
    def _adain(self, x, A, key):
        if _env("VSR_ADA_FUSED", "1") == "1":  # RMS(x) * scale + shift as the norm's gamma / beta
            return ttnn.rms_norm(x, epsilon=EPS, weight=A[key + ".scale_rm"], bias=A[key + ".shift_rm"],
                                 compute_kernel_config=self.ckc)
        y = ttnn.rms_norm(x, epsilon=EPS, compute_kernel_config=self.ckc)
        y2 = ttnn.multiply(y, A[key + ".scale"]); ttnn.deallocate(y)
        y3 = ttnn.add(y2, A[key + ".shift"]); ttnn.deallocate(y2)
        return y3

    def _qkv_heads(self, x2d, wqkv, n, Lp, Wb, br):
        """x2d [1,1,n*Lp,D] -> q,k,v [n,24,Lp,128] with q/k RMS-normed"""
        qkv = self._lin(x2d, wqkv)
        qkv = ttnn.reshape(qkv, (n, Lp, 3 * NH * HD))
        q, k, v = ttnn.transformer.split_query_key_value_and_split_heads(
            qkv, num_heads=NH, transpose_key=False, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(qkv)
        q2 = ttnn.rms_norm(q, epsilon=EPS, weight=Wb[f"{br}.nq"], compute_kernel_config=self.ckc); ttnn.deallocate(q)
        k2 = ttnn.rms_norm(k, epsilon=EPS, weight=Wb[f"{br}.nk"], compute_kernel_config=self.ckc); ttnn.deallocate(k)
        return q2, k2, v

    @_prof("rope")
    def _rope(self, x, cos, sin):
        if _env("VSR_ROPE", "fused") == "fused":  # half-rotation form (head-dim permutation folded into q/k weights)
            return ttnn.experimental.rotary_embedding(x, cos, sin)
        xr = ttnn.matmul(x, self.R, compute_kernel_config=self.ckc)
        a = ttnn.multiply(x, cos); bb = ttnn.multiply(xr, sin); ttnn.deallocate(xr)
        y = ttnn.add(a, bb); ttnn.deallocate(a); ttnn.deallocate(bb)
        return y

    @_prof("sdpa")
    def _sdpa(self, q2, k2, v, rq, rk, rv):
        return ttnn.transformer.joint_scaled_dot_product_attention(
            q2, k2, v, rq, rk, rv, joint_strategy="rear", program_config=self.sdpa_pc,
            compute_kernel_config=self.sdpa_ckc)

    @staticmethod
    def _logical(x, L):
        s = list(x.shape)
        if s[2] == L:
            return x
        y = ttnn.slice(x, (0, 0, 0, 0), (s[0], s[1], L, s[3]))
        ttnn.deallocate(x)
        return y

    def _attention(self, b, xa, ta, lay: Layout, kind="plain"):
        """xa: [1,1,lay.rows,D] in lay order; ta: [1,1,58,D]. returns (vid out [1,1,rows,D] pre-proj, txt pooled)"""
        Wb = self.W[b]
        tq, tk, tv = self._qkv_heads(ta, Wb["txt.qkv"], 1, ta.shape[2], Wb, "txt")
        outs, tsum = [], None
        for g in lay.groups:
            xs = ttnn.slice(xa, (0, 0, g.row0, 0), (1, 1, g.row0 + g.n * g.Lp, D))
            q, k, v = self._qkv_heads(xs, Wb["vid.qkv"], g.n, g.Lp, Wb, "vid")
            ttnn.deallocate(xs)
            cos, sin = self.rope[g.shape]
            q2 = self._rope(q, cos, sin); ttnn.deallocate(q)
            k2 = self._rope(k, cos, sin); ttnn.deallocate(k)
            q2, k2, v = self._logical(q2, g.L), self._logical(k2, g.L), self._logical(v, g.L)
            rq = ttnn.repeat(tq, (g.n, 1, 1, 1)); rk = ttnn.repeat(tk, (g.n, 1, 1, 1)); rv = ttnn.repeat(tv, (g.n, 1, 1, 1))
            o, ot = self._sdpa(q2, k2, v, rq, rk, rv)
            for t_ in (q2, k2, v) + ((rq, rk, rv) if g.n > 1 else ()):   # repeat(n=1) returns the text tensor itself
                ttnn.deallocate(t_)
            if o.shape[2] != g.Lp:
                o2 = ttnn.pad(o, [(0, 0), (0, 0), (0, g.Lp - g.L), (0, 0)], 0.0); ttnn.deallocate(o); o = o2
            oc = ttnn.transformer.concatenate_heads(o, memory_config=ttnn.DRAM_MEMORY_CONFIG); ttnn.deallocate(o)
            outs.append(ttnn.reshape(oc, (1, 1, g.n * g.Lp, D)))
            gi = lay.groups.index(g)
            if getattr(self, "sp", None) is not None and (kind, gi) in self.tw:
                ow = ttnn.multiply(ot, self.tw[(kind, gi)]); ttnn.deallocate(ot); ot = ow
            ts = ttnn.sum(ot, dim=0, keepdim=True); ttnn.deallocate(ot)
            tsum = ts if tsum is None else ttnn.add(tsum, ts)
        for t_ in (tq, tk, tv):
            ttnn.deallocate(t_)
        vo = outs[0] if len(outs) == 1 else ttnn.concat(outs, dim=2)
        if getattr(self, "sp", None) is not None:   # text pooling over the windows of both cards
            g2 = self._ag(tsum, 0); ttnn.deallocate(tsum)
            tsum = ttnn.sum(g2, dim=0, keepdim=True); ttnn.deallocate(g2)
            nw = self.sp.n_windows if kind == "plain" else self.sp.n_windows_shift
        else:
            nw = lay.n_windows
        tpool = ttnn.multiply(tsum, 1.0 / nw)
        tpool = ttnn.transformer.concatenate_heads(tpool, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return vo, tpool

    @_prof("gather")
    def _gather(self, x, idx):
        """rows of x [1,1,R,D] (tile) picked by idx (uint32 [1,R']) -> [1,1,R',D] tile"""
        xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        xr = ttnn.reshape(xr, (1, 1, x.shape[2], D))
        y = ttnn.embedding(idx, xr, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        ttnn.deallocate(xr)
        return ttnn.reshape(y, (1, 1, y.shape[-2], D))

    def block(self, b, x, t):
        """x: [1,1,rows_plain,D] bf16 tile in plain-window storage order; t: [1,1,58,D]"""
        Wb, A = self.W[b], self.ada[b]
        shifted = (b % 2) == 1
        xa = self._adain(x, A, "vid.attn"); ta = self._adain(t, A, "txt.attn")
        if shifted and getattr(self, "sp", None) is not None:
            send = self._gather(xa, self.ti_send)                    # my tokens needed by the other card
            ag = self._ag(send, 2); ttnn.deallocate(send)
            table = ttnn.concat([xa, ag], dim=2); ttnn.deallocate(xa); ttnn.deallocate(ag)
            xs = self._gather(table, self.ti_shift); ttnn.deallocate(table)
            vo, tp = self._attention(b, xs, ta, self.L_shift, "shift"); ttnn.deallocate(xs)
            vp = self._lin(vo, Wb["vid.out"], Wb["vid.out_b"]); ttnn.deallocate(vo)
            ret = self._gather(vp, self.ti_ret)                      # outputs for tokens owned by the other card
            agr = self._ag(ret, 2); ttnn.deallocate(ret)
            table2 = ttnn.concat([vp, agr], dim=2); ttnn.deallocate(vp); ttnn.deallocate(agr)
            vp = self._gather(table2, self.ti_plain); ttnn.deallocate(table2)
        elif shifted:
            xs = self._gather(xa, self.ti_shift); ttnn.deallocate(xa)
            vo, tp = self._attention(b, xs, ta, self.L_shift, "shift"); ttnn.deallocate(xs)
            vp = self._lin(vo, Wb["vid.out"], Wb["vid.out_b"]); ttnn.deallocate(vo)
            vp2 = self._gather(vp, self.ti_plain); ttnn.deallocate(vp)
            vp = vp2
        else:
            vo, tp = self._attention(b, xa, ta, self.L_plain); ttnn.deallocate(xa)
            vp = self._lin(vo, Wb["vid.out"], Wb["vid.out_b"]); ttnn.deallocate(vo)
        ttnn.deallocate(ta)
        tpo = self._lin(tp, Wb["txt.out"], Wb["txt.out_b"]); ttnn.deallocate(tp)
        g = ttnn.multiply(vp, A["vid.attn.gate"]); ttnn.deallocate(vp)
        x1 = ttnn.add(x, g); ttnn.deallocate(g)
        gt = ttnn.multiply(tpo, A["txt.attn.gate"]); ttnn.deallocate(tpo)
        t1 = ttnn.add(t, gt); ttnn.deallocate(gt)
        x2 = self._mlp(x1, Wb, A, "vid"); t2 = self._mlp(t1, Wb, A, "txt")
        return x2, t2

    def _mlp(self, x, Wb, A, br):
        chunk = int(_env("VSR_MLP_CHUNK", "0"))
        h = self._adain(x, A, f"{br}.mlp")
        rows = h.shape[2]
        if chunk and rows > chunk:
            parts = []
            for r0 in range(0, rows, chunk):
                hs = ttnn.slice(h, (0, 0, r0, 0), (1, 1, min(rows, r0 + chunk), D))
                parts.append(self._mlp_core(hs, Wb, br)); ttnn.deallocate(hs)
            m = ttnn.concat(parts, dim=2)
        else:
            m = self._mlp_core(h, Wb, br)
        ttnn.deallocate(h)
        g = ttnn.multiply(m, A[f"{br}.mlp.gate"]); ttnn.deallocate(m)
        y = ttnn.add(x, g); ttnn.deallocate(g)
        return y

    def _mlp_core(self, h, Wb, br):
        if _env("VSR_MM", "minimal") == "minimal" and _env("VSR_GELU_FUSED", "1") == "1":
            a = self._lin(h, Wb[f"{br}.m1"], Wb[f"{br}.m1_b"], act=ttnn.UnaryOpType.GELU_TANH)
        else:
            u = self._lin(h, Wb[f"{br}.m1"], Wb[f"{br}.m1_b"])
            a = ttnn.gelu(u, fast_and_approximate_mode=False); ttnn.deallocate(u)
        o = self._lin(a, Wb[f"{br}.m2"], Wb[f"{br}.m2_b"]); ttnn.deallocate(a)
        return o

    def release(self):
        for W in self.W.values():
            for k, v in W.items():
                if k != "freqs":
                    ttnn.deallocate(v)
        for A in getattr(self, "ada", {}).values():
            for v in A.values():
                ttnn.deallocate(v)
        for c, s in self.rope.values():
            ttnn.deallocate(c); ttnn.deallocate(s)
        self.W, self.ada, self.rope = {}, {}, {}

    # ---------------- host <-> card in storage order
    def to_storage(self, x_nat):
        """x_nat: (N_tokens, D) natural order -> [1,1,rows,D] plain storage (pad rows zero); 2 cards: per-card rows"""
        if getattr(self, "sp", None) is not None:
            per = []
            for c in range(2):
                tok = self.sp.plain[c].tok
                o = torch.zeros(self.sp.rows_plain, x_nat.shape[1])
                m = tok >= 0
                o[m] = x_nat[tok[m]].float()
                per.append(o.reshape(1, 1, -1, x_nat.shape[1]))
            return self._shard_rows(per, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        tok = self.L_plain.tok
        out = torch.zeros(self.L_plain.rows, x_nat.shape[1])
        m = tok >= 0
        out[m] = x_nat[tok[m]].float()
        return self._t(out.reshape(1, 1, -1, x_nat.shape[1]), ttnn.bfloat16)

    def from_storage(self, x_tt, n_tokens):
        if getattr(self, "sp", None) is not None:
            x = ttnn.to_torch(x_tt, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0)).float()  # [2,1,rows,D]
            out = torch.zeros(n_tokens, x.shape[-1])
            for c in range(2):
                tok = self.sp.plain[c].tok
                m = tok >= 0
                out[tok[m]] = x[c, 0][m]
            return out
        x = ttnn.to_torch(x_tt, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0) if self.rep else None)
        x = x[0, 0].float() if x.dim() == 4 else x.float()
        tok = self.L_plain.tok
        out = torch.zeros(n_tokens, x.shape[-1])
        m = tok >= 0
        out[tok[m]] = x[: tok.numel()][m]
        return out
