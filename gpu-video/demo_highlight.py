#!/usr/bin/env python3
"""Build a clip with one loud, fast-changing span, then let the server pick it."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8090"
DEMO_DIR = ROOT / "results" / "demo"
SRC = DEMO_DIR / "source_with_highlight.mp4"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CLIP_S = 4.0


def call(method: str, path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as resp:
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
    subprocess.check_call(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=30:d=4",
            "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=4",
            "-f", "lavfi", "-i", "color=c=black:s=1280x720:r=30:d=4",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=4",
            "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=44100:duration=4",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=4",
            "-filter_complex",
            (
                "[0:v][1:v][2:v]concat=n=3:v=1:a=0[vcat];"
                "[3:a][4:a][5:a]concat=n=3:v=0:a=1[acat];"
                f"[vcat]drawtext=fontfile={FONT}:text='SRC %{{pts\\:hms}}':"
                "x=40:y=40:fontsize=48:fontcolor=white:box=1:boxcolor=black@0.6[vout]"
            ),
            "-map", "[vout]", "-map", "[acat]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            "-shortest", str(SRC),
        ]
    )


def grab_frame(src: Path, dest: Path, *seek: str) -> None:
    subprocess.check_call(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            *seek, "-i", str(src), "-frames:v", "1", str(dest),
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
    log("源片结构: 0-4s 黑场静音, 4-8s 彩条加 880Hz, 8-12s 黑场静音")
    log(f"提交自动选段任务: 保留连续 {CLIP_S:.1f}s, 输出 640x360")

    job = call(
        "POST",
        "/jobs",
        {
            "input": str(SRC),
            "auto_highlight": True,
            "highlight_duration": CLIP_S,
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

    highlight = final["highlight"]
    log("每秒分数:")
    for row in highlight["seconds"]:
        mark = " <--" if highlight["start"] <= row["t"] < highlight["start"] + highlight["length"] else ""
        log(
            f"  {row['t']:2d}s  loud={row['loudness']:.4f}  motion={row['motion']:.2f}  "
            f"score={row['score']:.3f}{mark}"
        )
    log(
        f"选中 {highlight['start']:.1f}s 起 {highlight['length']:.1f}s, "
        f"窗口分 {highlight['window_score']}"
    )

    output = Path(final["output"])
    start_png = DEMO_DIR / "highlight_start.png"
    end_png = DEMO_DIR / "highlight_end.png"
    grab_frame(output, start_png, "-ss", "0")
    grab_frame(output, end_png, "-sseof", "-0.15")
    log(f"成片 {output}: {probe(output)}")
    log(f"成片首帧 {start_png}")
    log(f"成片末帧 {end_png}")
    print(
        json.dumps(
            {
                "job": job_id,
                "source": str(SRC),
                "output": str(output),
                "start": highlight["start"],
                "length": highlight["length"],
                "window_score": highlight["window_score"],
                "result": final.get("result"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
