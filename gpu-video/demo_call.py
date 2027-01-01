#!/usr/bin/env python3
"""Submit one clip job and print the editing process as it runs."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8090"
DEMO_DIR = ROOT / "results" / "demo"
SRC = DEMO_DIR / "source_with_timecode.mp4"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def call(method: str, path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode())


def probe(path: Path) -> str:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path),
        ],
        text=True,
    ).strip().splitlines()
    width, height = out[0].split(",")
    duration = float(out[1])
    return f"{width}x{height}, {duration:.2f}s"


def ensure_source() -> None:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    if SRC.exists():
        return
    subprocess.check_call(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=12",
            "-vf",
            f"drawtext=fontfile={FONT}:text='SRC %{{pts\\:hms}}':x=40:y=40:fontsize=48:fontcolor=white:box=1:boxcolor=black@0.6",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(SRC),
        ]
    )


def main() -> None:
    started = time.time()

    def log(message: str) -> None:
        print(f"[{time.time() - started:5.2f}s] {message}", flush=True)

    ensure_source()
    health = call("GET", "/health")
    log(f"调用 /health: ok={health['ok']} 空闲显存 {health['free_vram_mib']} MiB")
    log(f"源视频 {SRC.name}: {probe(SRC)}")

    start, duration = 2.0, 6.0
    log(f"提交剪辑任务: 从 {start:.1f}s 开始, 保留 {duration:.1f}s, 输出 640x360")
    job = call(
        "POST",
        "/jobs",
        {
            "input": str(SRC),
            "start": start,
            "duration": duration,
            "width": 640,
            "height": 360,
            "need_mib": 128,
        },
    )
    job_id = job["id"]
    log(f"服务已接单: {job_id} 状态 {job['status']}")

    seen = 0
    final = job
    while True:
        final = call("GET", f"/jobs/{job_id}")
        events = final.get("events", [])
        for event in events[seen:]:
            stage = event.get("stage", final.get("stage"))
            detail = event.get("detail", "")
            progress = event.get("progress")
            extra = f" 进度 {progress}%" if progress is not None else ""
            log(f"阶段 {stage}: {detail}{extra}".rstrip())
        seen = len(events)
        if final["status"] in {"done", "failed"}:
            break
        time.sleep(0.15)

    if final["status"] != "done":
        raise SystemExit(f"任务失败: {final.get('error')}")

    output = Path(final["output"])
    log(f"成片 {output}: {probe(output)}")
    log(f"源片时间码从 00:00:02 剪到 00:00:08, 画面应显示这段时间")
    print(json.dumps({"job": job_id, "source": str(SRC), "output": str(output), "result": final.get("result")}, indent=2))


if __name__ == "__main__":
    main()
