# moatgate-plugin-seedvr2-7b

A [Moatgate](https://github.com/exit-the-moat/moatgate) plugin for **SeedVR2-7B** (one-step diffusion video super-resolution, 768p -> 1080p) on 1 or 2 Tenstorrent p150a cards.

- 2 cards (1 cable): 204 s warm per 5.2 s (124-frame) clip, 46.2 dB vs CPU reference.
- 1 card: 386.5 s warm per 5.2 s clip.

Test in fake mode: `pytest -q tests/fake`.
