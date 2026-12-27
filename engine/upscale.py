# SeedVR2-7B video upscaling on Tenstorrent p150a (end to end on the card(s); host does resize, patchify, RNG,
# the one Euler step and file I/O). Port by Exit the Moat (worker vsr), Nov 2026.
#   python upscale.py --npy clip.npy --out DIR [--start 0 --frames 21] [--crop y,x,h,w] --res_h 1097 --res_w 1920
# Mirrors projects/inference_seedvr2_7b.py: area resize (bicubic) to the target, crop to /16, VAE encode, posterior
# sample, cond = [latent, 1], noise, one DiT pass at t = 1000 (cfg 1), x0 = noise - v, VAE decode. Seed 666.
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import ttnn
from models.tt_dit.models.transformers.seedvr2.dit_tt import SeedVR2TT, D
from models.tt_dit.models.transformers.seedvr2.vae_tt import VAETT, prepare_sd, run_sliced

ap = argparse.ArgumentParser()
ap.add_argument("--npy", default="/mnt/nvme/h3/out/c768_s0_p2_video.npy")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--frames", type=int, default=21)
ap.add_argument("--crop", default="")
ap.add_argument("--res_h", type=int, default=1097)
ap.add_argument("--res_w", type=int, default=1920)
ap.add_argument("--seed", type=int, default=666)
ap.add_argument("--emb", default="/mnt/nvme/vsr/ref/c21_544/emb.pt")  # t = 1000 always maps to 1000: constant
ap.add_argument("--txt_bf8", action="store_true")
ap.add_argument("--ref_dir", default="")  # use the CPU reference's latent + noise (exact comparison of DiT + decode)
ap.add_argument("--resume_x0", default="")  # skip encode + DiT: decode a saved x0.pt
ap.add_argument("--cards", type=int, default=1)   # 2: DiT window split + VAE height split over a (1, 2) mesh
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
RAW = os.environ.get("VSR_RAW_DIR", "/shm/vsr/" + os.path.basename(a.out.rstrip("/")))   # host /dev/shm/vsr (RAM)
os.makedirs(RAW, exist_ok=True)
T0 = time.time()


def _pcc(x, y):
    x = x.flatten().double() - x.double().mean(); y = y.flatten().double() - y.double().mean()
    return float((x @ y) / (x.norm() * y.norm()))

TM = {}
def tick(k, t0):
    TM[k] = round(time.time() - t0, 2); print(f"[up] {k} {TM[k]} s", flush=True)

# ---- host: input frames -> transformed clip (c t h w, -1..1)
vid = np.load(a.npy, mmap_mode="r")[a.start:a.start + a.frames]
if a.crop:
    y, x, h, w = map(int, a.crop.split(","))
    vid = vid[:, y:y + h, x:x + w]
v = torch.from_numpy(np.ascontiguousarray(vid)).permute(0, 3, 1, 2).float() / 255.0
H0, W0 = v.shape[-2:]
s = math.sqrt((a.res_h * a.res_w) / (H0 * W0))           # AreaResize(max_area = res_h * res_w), upsample allowed
Hn, Wn = round(H0 * s), round(W0 * s)
v = F.interpolate(v, size=(Hn, Wn), mode="bicubic", align_corners=False).clamp(0, 1)
Hc, Wc = Hn - Hn % 16, Wn - Wn % 16
oy, ox = int(round((Hn - Hc) / 2.0)), int(round((Wn - Wc) / 2.0))
v = v[:, :, oy:oy + Hc, ox:ox + Wc] * 2 - 1                # t c h w
n_in = v.shape[0]
if (n_in - 1) % 4:
    v = torch.cat([v, v[-1:].repeat(4 - (n_in - 1) % 4, 1, 1, 1)])
TM["in_shape"] = [n_in, Hc, Wc]
print("[up] clip", v.shape, flush=True)
gen = torch.Generator().manual_seed(a.seed)

if a.cards == 1:
    mesh, ccl, REPL = ttnn.open_mesh_device(ttnn.MeshShape(1, 1)), None, None
else:
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D, ttnn.FabricReliabilityMode.STRICT_INIT, None,
                           ttnn.FabricTensixConfig.DISABLED, ttnn.FabricUDMMode.DISABLED, ttnn.FabricManagerMode.DEFAULT)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, a.cards), trace_region_size=0, l1_small_size=32768)
    from models.tt_dit.parallel.manager import CCLManager
    ccl = CCLManager(mesh, num_links=int(os.environ.get("VSR_LINKS", "2")), topology=ttnn.Topology.Linear)
    REPL = ttnn.ReplicateTensorToMesh(mesh)
TM["cards"] = a.cards
try:
    # ---- VAE encode
    vae = VAETT(mesh, prepare_sd(torch.load("/mnt/nvme/vsr/vae_sd_converted.pt", map_location="cpu", mmap=True)),
                ccl=ccl)
    if a.resume_x0:
        x0 = torch.load(a.resume_x0)
        raise StopIteration
    t0 = time.time()
    mom = run_sliced(vae, vae.encode, v.permute(0, 2, 3, 1), 5, 4)   # T h w 32 (upstream slices: 1+4, then 4)
    tick("vae_encode_s", t0)
    torch.save(mom.to(torch.bfloat16), f"{RAW}/moments.pt")
    mean, logvar = mom[..., :16], mom[..., 16:].clamp(-30.0, 20.0)
    lat = (mean + torch.exp(0.5 * logvar) * torch.randn(mean.shape, generator=gen)) * 0.9152
    Tl, h2, w2, _ = lat.shape
    noise = torch.randn(lat.shape, generator=gen)
    if a.ref_dir:
        rl = torch.load(f"{a.ref_dir}/cond_latent.pt"); rn = torch.load(f"{a.ref_dir}/noise.pt")
        TM["pcc_clip_vs_ref"] = _pcc(v.permute(1, 0, 2, 3), torch.load(f"{a.ref_dir}/in_pixels.pt"))
        TM["pcc_latent_sample_vs_ref"] = _pcc(lat, rl)
        lat, noise = rl, rn
    cond = torch.cat([lat, torch.ones(Tl, h2, w2, 1)], -1)

    # ---- DiT (one step)
    t0 = time.time()
    sd = torch.load("/models/seedvr2/seedvr2_ema_7b.pth", mmap=True, map_location="cpu")
    dit = SeedVR2TT(mesh, sd, wdtype=ttnn.bfloat8_b, txt_wdtype=ttnn.bfloat8_b if a.txt_bf8 else ttnn.bfloat16)
    dit.set_emb(torch.load(a.emb)[0])
    T, H, W = Tl, h2 // 2, w2 // 2
    if a.cards > 1:
        dit.set_shape_sp(T, H, W, ccl)
    else:
        dit.set_shape(T, H, W)
    tick("dit_load_s", t0)
    xin = torch.cat([noise, cond], -1).view(T, H, 2, W, 2, 33).permute(0, 1, 3, 2, 4, 5).reshape(-1, 132)
    vtok = xin @ sd["vid_in.proj.weight"].float().T + sd["vid_in.proj.bias"].float()
    pos = torch.load("/models/seedvr2/pos_emb.pt").float()
    ttok = pos @ sd["txt_in.weight"].float().T + sd["txt_in.bias"].float()
    xt = dit.to_storage(vtok)
    tt = ttnn.from_torch(ttok.reshape(1, 1, -1, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                         mesh_mapper=REPL)
    ttnn.synchronize_device(mesh); t0 = time.time()
    for b in range(36):
        x2, t2 = dit.block(b, xt, tt)
        ttnn.deallocate(xt); ttnn.deallocate(tt)
        xt, tt = x2, t2
    ttnn.synchronize_device(mesh)
    tick("dit_s", t0)
    vo = dit.from_storage(xt, T * H * W)
    out = vo @ sd["vid_out.proj.weight"].float().T + sd["vid_out.proj.bias"].float()
    vel = out.view(T, H, W, 1, 2, 2, 16).permute(0, 3, 1, 4, 2, 5, 6).reshape(T, h2, w2, 16)
    x0 = noise - vel
    torch.save(x0, f"{RAW}/x0.pt")
    ttnn.deallocate(xt); ttnn.deallocate(tt); dit.release(); del dit
    raise StopIteration
except StopIteration:
    pass
try:
    # ---- VAE decode
    t0 = time.time()
    y = run_sliced(vae, vae.decode, x0 / 0.9152, int(os.environ.get('VSR_DEC_FIRST', '1')), 1)[:n_in]  # 1 latent per slice (causal state carried: same math as upstream's 1+1, less memory)
    tick("vae_decode_s", t0)
finally:
    ttnn.close_mesh_device(mesh)
    if a.cards > 1:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
frames = y.clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).numpy()
np.save(f"{RAW}/frames.npy", frames)
base = v[:n_in].permute(0, 2, 3, 1).clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8).numpy()
np.save(f"{RAW}/bicubic.npy", base)
torch.save(x0, f"{RAW}/x0.pt")
if a.ref_dir:
    TM["pcc_x0_vs_ref"] = _pcc(x0, torch.load(f"{a.ref_dir}/out_latent.pt"))
    rf = np.load(f"{a.ref_dir}/out_frames.npy")
    k = min(len(rf), len(frames))
    TM["pcc_frames_vs_ref"] = _pcc(torch.from_numpy(frames[:k]).float(), torch.from_numpy(rf[:k]).float())
    TM["psnr_frames_vs_ref"] = float(10 * np.log10(255.0 ** 2 / np.mean((frames[:k].astype(np.float64) - rf[:k]) ** 2)))
TM["total_s"] = round(time.time() - T0, 1)
TM["out_shape"] = list(frames.shape)
json.dump(TM, open(f"{a.out}/timing.json", "w"), indent=1)
print("[up] UPSCALE_DONE", json.dumps(TM), flush=True)
