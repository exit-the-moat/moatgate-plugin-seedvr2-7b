import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest
    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "seedvr2-7b" and m.modality == "video"


def test_video_upscale(runner):
    base, _ = runner
    r = httpx.post(base + "/v1/videos", json={"model": "seedvr2-7b", "task": "upscale", "size": "1920x1088"}, timeout=15)
    assert r.status_code == 200
    d = r.json()
    assert d["b64_data"] and d["ai_generated"] is True and d["ext"] == "mp4"
