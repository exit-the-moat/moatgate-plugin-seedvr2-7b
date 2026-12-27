# frames.npy (T, 1088, 1920, 3) -> 1080p mp4 (crop 4 rows top/bottom), bicubic baseline, split-screen, stills
import os, sys, numpy as np, av
from PIL import Image
d = sys.argv[1]; fps = float(sys.argv[2]) if len(sys.argv) > 2 else 24.0
raw = sys.argv[3] if len(sys.argv) > 3 else d          # raw arrays (host /dev/shm/vsr/<run>), mp4s go to d
f = np.load(f"{raw}/frames.npy")
b = np.load(f"{raw}/bicubic.npy") if os.path.exists(f"{raw}/bicubic.npy") else None
o = (f.shape[1] - 1080) // 2
f = f[:, o:o + 1080]
b = b[:, o:o + 1080] if b is not None else None
def write(name, arr):
    c = av.open(f"{d}/{name}.mp4", "w"); s = c.add_stream("libx264", rate=int(round(fps)))
    s.width, s.height, s.pix_fmt = arr.shape[2], arr.shape[1], "yuv420p"; s.options = {"crf": "17", "preset": "slow"}
    for fr in arr:
        for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")): c.mux(p)
    for p in s.encode(): c.mux(p)
    c.close()
write("seedvr2_1080p", f)
for k in (0, len(f) // 2, len(f) - 1):
    Image.fromarray(f[k]).save(f"{d}/seedvr2_f{k:03d}.png")
if b is not None:
    write("bicubic_1080p", b)
    split = b.copy(); split[:, :, 960:] = f[:, :, 960:]; split[:, :, 958:962] = 255
    write("split_bicubic_left_seedvr2_right", split)
    for k in (0, len(f) // 2, len(f) - 1):
        Image.fromarray(b[k]).save(f"{d}/bicubic_f{k:03d}.png"); Image.fromarray(split[k]).save(f"{d}/split_f{k:03d}.png")
print("ok", f.shape)
