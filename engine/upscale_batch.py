# SeedVR2-7B batch upscaling on Tenstorrent p150a: many clips, weights loaded once per phase.
#   python upscale_batch.py --list clips.json [--cards 1|2] [--res_h 1097 --res_w 1920]
# clips.json: [{"npy": "...video.npy", "start": 0, "frames": 124, "out": "/tmp/vsr/runs/xyz"}, ...]
# Phase 1 encodes every clip (VAE only), phase 2 loads the DiT once and runs every clip, phase 3 decodes every clip.
# Same math as upscale.py (seed per clip = --seed). Writes per clip: frames.npy (uint8, T x H x W x 3, cropped to
# the /16 grid), x0.pt, timing.json; mp4s are made on the host (make_mp4.py) because the image has no encoder.
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import ttnn
from models.tt_dit.models.transformers.seedvr2.dit_tt import SeedVR2TT, D
from models.tt_dit.models.transformers.seedvr2.vae_tt import VAETT, prepare_sd, run_sliced

ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--res_h", type=int, default=1097)
ap.add_argument("--res_w", type=int, default=1920)
ap.add_argument("--seed", type=int, default=666)
ap.add_argument("--emb", default="/mnt/nvme/vsr/ref/c21_544/emb.pt")
ap.add_argument("--cards", type=int, default=1)
a = ap.parse_args()
clips = json.load(open(a.list))
if os.environ.get("VSR_BATCH_SLICE"):          # "i:j": run only clips[i:j] (a driver splits long lists)
    i_, j_ = (int(v) for v in os.environ["VSR_BATCH_SLICE"].split(":"))
    clips = clips[i_:j_]

# watchdog: a 2-card run hung once inside a VAE encode (no progress, host spinning). Exit hard after VSR_WATCHDOG_S
# seconds without a heartbeat so the driver / operator sees it at once (the cards then need a coordinated reset).
import threading
HB = [time.time()]
def _beat():
    HB[0] = time.time()
def _watch():
    lim = float(os.environ.get("VSR_WATCHDOG_S", "300"))
    while True:
        time.sleep(15)
        if time.time() - HB[0] > lim:
            print(f"[batch] WATCHDOG: no progress for {lim:.0f} s, exiting", flush=True)
            os._exit(3)
threading.Thread(target=_watch, daemon=True).start()
import models.tt_dit.models.transformers.seedvr2.vae_tt as _vt
_vt.HEARTBEAT = _beat
T0 = time.time()
LOG = {"clips": len(clips), "cards": a.cards}


def prep(c):
    vid = np.load(c["npy"], mmap_mode="r")[c.get("start", 0):c.get("start", 0) + c.get("frames", 10 ** 9)]
    if c.get("crop"):
        y, x, h, w = map(int, c["crop"].split(","))
        vid = vid[:, y:y + h, x:x + w]
    v = torch.from_numpy(np.ascontiguousarray(vid)).permute(0, 3, 1, 2).float() / 255.0
    H0, W0 = v.shape[-2:]
    s = math.sqrt((a.res_h * a.res_w) / (H0 * W0))
    Hn, Wn = round(H0 * s), round(W0 * s)
    v = F.interpolate(v, size=(Hn, Wn), mode="bicubic", align_corners=False).clamp(0, 1)
    Hc, Wc = Hn - Hn % 16, Wn - Wn % 16
    oy, ox = int(round((Hn - Hc) / 2.0)), int(round((Wn - Wc) / 2.0))
    v = v[:, :, oy:oy + Hc, ox:ox + Wc] * 2 - 1
    n_in = v.shape[0]
    if (n_in - 1) % 4:
        v = torch.cat([v, v[-1:].repeat(4 - (n_in - 1) % 4, 1, 1, 1)])
    return v, n_in


if a.cards == 1:
    mesh, ccl, REPL = ttnn.open_mesh_device(ttnn.MeshShape(1, 1)), None, None
else:
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D, ttnn.FabricReliabilityMode.STRICT_INIT, None,
                           ttnn.FabricTensixConfig.DISABLED, ttnn.FabricUDMMode.DISABLED, ttnn.FabricManagerMode.DEFAULT)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, a.cards), trace_region_size=0, l1_small_size=32768)
    from models.tt_dit.parallel.manager import CCLManager
    ccl = CCLManager(mesh, num_links=int(os.environ.get("VSR_LINKS", "2")), topology=ttnn.Topology.Linear)
    REPL = ttnn.ReplicateTensorToMesh(mesh)
try:
    vae = VAETT(mesh, prepare_sd(torch.load("/mnt/nvme/vsr/vae_sd_converted.pt", map_location="cpu", mmap=True)),
                ccl=ccl)
    work = []
    # ---- phase 1: encode
    for c in clips:
        os.makedirs(c["out"], exist_ok=True)
        c["raw"] = c.get("raw") or "/shm/vsr/" + os.path.basename(c["out"].rstrip("/"))
        os.makedirs(c["raw"], exist_ok=True)
        v, n_in = prep(c)
        t0 = time.time()
        mom = run_sliced(vae, vae.encode, v.permute(0, 2, 3, 1), 5, 4)
        te = time.time() - t0
        gen = torch.Generator().manual_seed(a.seed)
        mean, logvar = mom[..., :16], mom[..., 16:].clamp(-30.0, 20.0)
        lat = (mean + torch.exp(0.5 * logvar) * torch.randn(mean.shape, generator=gen)) * 0.9152
        noise = torch.randn(lat.shape, generator=gen)
        work.append({"c": c, "n_in": n_in, "lat": lat, "noise": noise, "tm": {"vae_encode_s": round(te, 2)}})
        print(f"[batch] encoded {c['out']} {tuple(v.shape)} in {te:.1f} s", flush=True)
    # ---- phase 2: DiT (loaded once)
    t0 = time.time()
    sd = torch.load("/models/seedvr2/seedvr2_ema_7b.pth", mmap=True, map_location="cpu")
    dit = SeedVR2TT(mesh, sd, wdtype=ttnn.bfloat8_b, txt_wdtype=ttnn.bfloat8_b)
    dit.set_emb(torch.load(a.emb)[0])
    LOG["dit_load_s"] = round(time.time() - t0, 1)
    pos = torch.load("/models/seedvr2/pos_emb.pt").float()
    ttok = pos @ sd["txt_in.weight"].float().T + sd["txt_in.bias"].float()
    shape_now = None
    for w in work:
        lat, noise = w["lat"], w["noise"]
        Tl, h2, w2, _ = lat.shape
        T, H, W = Tl, h2 // 2, w2 // 2
        if shape_now != (T, H, W):
            if a.cards > 1:
                dit.set_shape_sp(T, H, W, ccl)
            else:
                dit.set_shape(T, H, W)
            shape_now = (T, H, W)
        cond = torch.cat([lat, torch.ones(Tl, h2, w2, 1)], -1)
        xin = torch.cat([noise, cond], -1).view(T, H, 2, W, 2, 33).permute(0, 1, 3, 2, 4, 5).reshape(-1, 132)
        vtok = xin @ sd["vid_in.proj.weight"].float().T + sd["vid_in.proj.bias"].float()
        xt = dit.to_storage(vtok)
        tt = ttnn.from_torch(ttok.reshape(1, 1, -1, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             mesh_mapper=REPL)
        ttnn.synchronize_device(mesh); t0 = time.time()
        for b in range(36):
            _beat()
            x2, t2 = dit.block(b, xt, tt)
            ttnn.deallocate(xt); ttnn.deallocate(tt)
            xt, tt = x2, t2
        ttnn.synchronize_device(mesh)
        w["tm"]["dit_s"] = round(time.time() - t0, 2)
        vo = dit.from_storage(xt, T * H * W)
        ttnn.deallocate(xt); ttnn.deallocate(tt)
        out = vo @ sd["vid_out.proj.weight"].float().T + sd["vid_out.proj.bias"].float()
        vel = out.view(T, H, W, 1, 2, 2, 16).permute(0, 3, 1, 4, 2, 5, 6).reshape(T, h2, w2, 16)
        w["x0"] = noise - vel
        torch.save(w["x0"], f"{w['c']['raw']}/x0.pt")
        del w["lat"], w["noise"]
        print(f"[batch] DiT {w['c']['out']} {w['tm']['dit_s']} s", flush=True)
    dit.release(); del dit
    # ---- phase 3: decode
    for w in work:
        t0 = time.time()
        y = run_sliced(vae, vae.decode, w["x0"] / 0.9152, 1, 1)[: w["n_in"]]
        w["tm"]["vae_decode_s"] = round(time.time() - t0, 2)
        frames = y.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).numpy()
        np.save(f"{w['c']['raw']}/frames.npy", frames)
        w["tm"]["out_shape"] = list(frames.shape)
        json.dump(w["tm"] | {"cards": a.cards, "dit_load_s_batch": LOG["dit_load_s"]},
                  open(f"{w['c']['out']}/timing.json", "w"), indent=1)
        del w["x0"]
        print(f"[batch] decoded {w['c']['out']} {w['tm']['vae_decode_s']} s", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
    if a.cards > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
LOG["total_s"] = round(time.time() - T0, 1)
print("[batch] BATCH_DONE", json.dumps(LOG), flush=True)
