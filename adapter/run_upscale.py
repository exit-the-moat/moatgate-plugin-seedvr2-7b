"""Container-aware CLI video super-resolution bridge for SeedVR2-7B (SEEDVR2_ROOT)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


_SECRET_SUBSTRINGS = (
    "PASSWORD", "PASSWD", "SECRET", "TOKEN", "API_KEY", "APIKEY",
    "PRIVATE_KEY", "ACCESS_KEY", "CREDENTIAL", "AUTH", "COOKIE",
    "OIDC", "JWT", "SIGNING_KEY",
)
_SAFE_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "TERM", "TZ", "SHELL",
    "TMPDIR", "TEMP", "TMP", "PYTHONPATH", "PYTHONUNBUFFERED",
    "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV",
    "LD_LIBRARY_PATH", "ARCH_NAME",
    "OMP_NUM_THREADS", "OMP_WAIT_POLICY", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
    "TORCH_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
    "SYSTEMROOT", "COMSPEC", "WINDIR",
})
_SAFE_ENV_PREFIXES = ("LC_", "XDG_", "TT_", "TTNN_", "MOATGATE_", "SEEDVR2_")


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(s in ku for s in _SECRET_SUBSTRINGS):
            continue
        if k in _SAFE_ENV_EXACT or ku.startswith(_SAFE_ENV_PREFIXES):
            env[k] = v
    if extra:
        env.update(extra)
    return env


def _resolve_model_dir() -> Path | None:
    for p in os.environ.get("MOATGATE_MODEL_PATHS", "").split(os.pathsep):
        if p and Path(p).is_dir():
            return Path(p)
    cands = [
        Path(os.environ.get("MOATGATE_MODELS_DIR", "/data/models/hf")) / "ByteDance-Seed/SeedVR2-7B@main",
    ]
    for env_key in ("MOATGATE_WEIGHTS_DIR", "SEEDVR2_MODEL_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val:
            cands.append(Path(val))
    for cand in cands:
        if cand.is_dir():
            return cand
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", default=os.environ.get("MOATGATE_REQUEST_JSON", ""))
    ap.add_argument("--output", default=os.environ.get("MOATGATE_OUTPUT_PATH", ""))
    args = ap.parse_args()
    if not args.request or not args.output:
        sys.stderr.write("Usage: run_upscale.py --request <req.json> --output <out.mp4>\n")
        return 2

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    cards = os.environ.get("MOATGATE_CARDS") or os.environ.get("TT_VISIBLE_DEVICES") or "0"
    print(f"MOATGATE_PROGRESS 1/4 Preparing SeedVR2-7B upscale on cards {cards}", flush=True)

    model_dir = _resolve_model_dir()
    if model_dir is None:
        sys.stderr.write("SeedVR2-7B weights not found in MOATGATE_MODEL_PATHS; download weights first\n")
        return 3

    vsr_root = Path(os.environ.get("SEEDVR2_ROOT", str(Path(__file__).resolve().parent.parent / "engine")))
    upscale_py = None
    for cand in (vsr_root / "upscale.py", vsr_root / "run_upscale.py"):
        if cand.is_file():
            upscale_py = cand
            break
    if upscale_py is None:
        sys.stderr.write(f"SeedVR2-7B harness script not found under {vsr_root} (set SEEDVR2_ROOT or MOATGATE_SEEDVR2_CMD)\n")
        return 3

    tt_home = os.environ.get("TT_METAL_HOME", "/home/container_app_user/tt-metal")
    py_bin = (
        "/home/container_app_user/tt-metal/python_env/bin/python3"
        if Path("/home/container_app_user/tt-metal/python_env/bin/python3").is_file()
        else sys.executable
    )
    env = _clean_env({
        "TT_METAL_HOME": tt_home,
        "ARCH_NAME": "blackhole",
        "TT_VISIBLE_DEVICES": cards,
        "SEEDVR2_MODEL_DIR": str(model_dir),
        "TT_METAL_CACHE": os.environ.get("MOATGATE_CACHE_DIR", str(vsr_root / "jit")),
        "PYTHONPATH": os.pathsep.join([tt_home, f"{tt_home}/ttnn", str(vsr_root)]),
    })

    with tempfile.TemporaryDirectory(prefix="mg_vsr_") as td:
        td_p = Path(td)
        raw_b64 = req.get("video") or req.get("input_video") or ""
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            sys.stderr.write("SeedVR2-7B upscale requires a base64 'video' or 'input_video' payload\n")
            return 2
        try:
            video_bytes = base64.b64decode("".join(raw_b64.split()), validate=True)
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"SeedVR2-7B invalid base64 video payload: {exc}\n")
            return 2
        ip = td_p / "input.mp4"
        ip.write_bytes(video_bytes)
        in_path = str(ip)
        print("MOATGATE_PROGRESS 2/4 Running SeedVR2-7B super-resolution on card(s)", flush=True)
        cmd = [py_bin, "-u", str(upscale_py), "--input", in_path, "--output", args.output]
        rc = subprocess.call(cmd, cwd=str(upscale_py.parent), env=env)
        if rc != 0:
            return rc

    if not Path(args.output).is_file():
        sys.stderr.write(f"SeedVR2-7B did not write output MP4 to {args.output}\n")
        return 4
    Path(f"{args.output}.meta.json").write_text(json.dumps({"task": "upscale", "fps": 24}), encoding="utf-8")
    print("MOATGATE_PROGRESS 4/4 SeedVR2-7B upscale ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
