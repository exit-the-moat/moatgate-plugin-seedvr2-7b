"""Fake runner for MOATGATE_FAKE=1: serves POST /v1/videos (upscale) for SeedVR2-7B without cards."""

import os

from moatgate_runner import Runner
from moatgate_runner.fakes import build_video, fake_load


def main() -> None:
    r = Runner("seedvr2-7b", close_marker="seedvr2: mesh closed (fake)")
    build_video(r, ["1920x1088", "1280x720"])
    topo = os.environ.get("MOATGATE_TOPOLOGY", "2card")
    r.on_close(lambda: r.log(f"closing seedvr2-7b ({topo})"))
    r.run(lambda rr: fake_load(rr, open_s=0.6, load_s=1.8, warm_s=1.0, cache_s=2.0))


if __name__ == "__main__":
    main()
