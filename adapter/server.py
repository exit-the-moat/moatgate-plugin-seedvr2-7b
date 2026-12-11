"""Real card runner: bridges Moatgate video upscale route to SeedVR2-7B harness."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    if os.environ.get("MOATGATE_FAKE", "").lower() in ("1", "true", "yes"):
        from adapter import fake_runner

        fake_runner.main()
        return

    from fastapi import Request
    from fastapi.responses import JSONResponse
    from moatgate_runner import Runner
    from moatgate_runner.bridge import CliJobAdapter

    r = Runner("seedvr2-7b", close_marker=os.environ.get("MOATGATE_CLOSE_MARKER_TEXT", "MOATGATE_CLOSED"))
    bridge = CliJobAdapter(
        r,
        modality="video",
        cmd_env_var="MOATGATE_SEEDVR2_CMD",
        script_candidates=[
            PLUGIN_DIR / "harness" / "upscale.py",
            PLUGIN_DIR / "adapter" / "run_upscale.py",
            Path("/opt/seedvr2/upscale.py"),
        ],
        default_out_ext="mp4",
        default_mime="video/mp4",
    )

    @r.app.post("/v1/videos")
    async def videos(request: Request):
        if not r.ready.is_set():
            return JSONResponse({"error": {"message": "not ready", "type": "server_error"}}, status_code=503)
        body = await request.json()
        job_id = str(body.get("_job_id") or request.headers.get("x-moatgate-job-id") or "")
        try:
            return await bridge.execute_job({**body, "task": body.get("task") or "upscale"}, job_id=job_id or None)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, status_code=500)

    try:
        r.run(bridge.load)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"seedvr2-7b bridge error: {exc}\n")
        sys.exit(2)


if __name__ == "__main__":
    main()
