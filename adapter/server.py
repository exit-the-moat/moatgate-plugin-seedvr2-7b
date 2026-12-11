"""Real runner: wraps SeedVR2-7B (upscale.py / batch_driver.sh) behind Moatgate POST /v1/videos.

TODO(phase 1a/2, needs cards):
- Load SeedVR2-7B (non-sharp, Apache-2.0) + ema_vae.pth + pos_emb.pt on 1 or 2 p150a;
- Serve POST /v1/videos (task=upscale, input_video -> 1080p MP4), recycling worker every <=4 clips;
- Close mesh cleanly on SIGTERM and print the close marker.
"""

import sys


def main() -> None:
    sys.stderr.write("seedvr2-7b: real card adapter is not implemented yet. "
                     "Run Moatgate with MOATGATE_FAKE=1 to use the fake runner.\n")
    sys.exit(2)


if __name__ == "__main__":
    main()
