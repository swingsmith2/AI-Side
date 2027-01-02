#!/usr/bin/env python3
"""Dynamic-batch inference server and async video job queue."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from highlight import score_highlight
from trt_bench import Runner

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "models" / "tiny_frame_fp16.engine"
RESULT_DIR = ROOT / "results" / "jobs"
HOST, PORT = "127.0.0.1", 8090
MAX_BATCH = 8
BATCH_WAIT_S = 0.008
VRAM_RESERVE_MIB = 512

runner = Runner(ENGINE.read_bytes())
infer_lock = threading.Lock()
pending: queue.Queue = queue.Queue()
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()


def free_vram_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0])


def batch_worker() -> None:
    while True:
        first = pending.get()
        batch = [first]
        deadline = time.time() + BATCH_WAIT_S
        while len(batch) < MAX_BATCH:
            timeout = deadline - time.time()
            if timeout <= 0:
                break
            try:
                batch.append(pending.get(timeout=timeout))
            except queue.Empty:
                break
        frames = np.stack([item["frame"] for item in batch], axis=0)
        with infer_lock:
            logits = runner.infer(frames)
        for item, row in zip(batch, logits):
            item["result"] = row.tolist()
            item["batch"] = len(batch)
            item["done"].set()


def set_job(job_id: str, **fields) -> None:
    with jobs_lock:
        job = jobs[job_id]
        job.update(fields)
        event = {"t": round(time.time() - job["created_at"], 3), **fields}
        job.setdefault("events", []).append(event)


def probe_video(path: Path) -> dict:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height",
            "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        text=True,
    )
    info = json.loads(out)
    stream = info["streams"][0]
    return {
        "codec": stream.get("codec_name"),
        "width": stream.get("width"),
        "height": stream.get("height"),
        "duration": float(info["format"]["duration"]),
    }


def run_video_job(job_id: str) -> None:
    with jobs_lock:
        job = jobs[job_id]
        job["status"] = "running"
        job["attempts"] += 1
        src = Path(job["input"])
        start = float(job.get("start", 0))
        duration = job.get("duration")
        width = int(job.get("width", 640))
        height = int(job.get("height", 360))
        auto_highlight = bool(job.get("auto_highlight"))
        highlight_duration = float(job.get("highlight_duration") or duration or 4)
    out = RESULT_DIR / f"{job_id}.mp4"
    try:
        if not src.exists():
            raise FileNotFoundError(str(src))
        set_job(job_id, stage="probe", detail="读取源视频信息")
        source = probe_video(src)
        if auto_highlight:
            set_job(job_id, stage="score", detail="按音量和画面变化给每秒打分")
            highlight = score_highlight(src, highlight_duration)
            start = float(highlight["start"])
            duration = float(highlight["length"])
            set_job(
                job_id,
                start=start,
                duration=duration,
                highlight=highlight,
                stage="select",
                detail=(
                    f"选出分数最高的连续 {duration:.1f}s: "
                    f"{start:.1f}s 到 {start + duration:.1f}s, "
                    f"窗口分 {highlight['window_score']}"
                ),
            )
        set_job(job_id, stage="clip", detail=f"从 {start:.1f}s 剪辑", source=source)

        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-progress", "pipe:1", "-nostats",
        ]
        if start > 0:
            cmd += ["-ss", f"{start:.3f}"]
        cmd += [
            "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
            "-c:v", "h264_cuvid", "-i", str(src),
        ]
        if duration is not None:
            cmd += ["-t", f"{float(duration):.3f}"]
        cmd += [
            "-vf", f"scale_cuda={width}:{height}",
            "-c:v", "h264_nvenc", "-preset", "p4", str(out),
        ]
        set_job(job_id, stage="gpu_pipeline", detail="NVDEC 解码 -> scale_cuda 缩放 -> NVENC 编码")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert proc.stdout is not None
        target = float(duration) if duration is not None else max(source["duration"] - start, 0.001)
        for line in proc.stdout:
            line = line.strip()
            if line.startswith("out_time_ms="):
                raw = line.split("=", 1)[1]
                if raw.isdigit():
                    done_s = int(raw) / 1_000_000
                    pct = max(0, min(99, int(done_s / target * 100)))
                    set_job(job_id, stage="encoding", progress=pct, encoded_s=round(done_s, 3))
        stderr = proc.stderr.read() if proc.stderr else ""
        code = proc.wait()
        if code != 0:
            raise RuntimeError(stderr.strip() or f"ffmpeg exit {code}")
        result = probe_video(out)
        set_job(
            job_id,
            status="done",
            stage="done",
            progress=100,
            output=str(out),
            result=result,
            detail="剪辑完成",
        )
    except Exception as exc:  # noqa: BLE001
        with jobs_lock:
            job = jobs[job_id]
            if job["attempts"] < job["max_attempts"]:
                job["status"] = "queued"
                job["stage"] = "retry"
                job["error"] = str(exc)
                job_queue.put(job_id)
            else:
                job["status"] = "failed"
                job["stage"] = "failed"
                job["error"] = str(exc)


def job_worker() -> None:
    while True:
        job_id = job_queue.get()
        run_video_job(job_id)


job_queue: queue.Queue = queue.Queue()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"ok": True, "free_vram_mib": free_vram_mib()})
            return
        if self.path.startswith("/jobs/"):
            job_id = self.path.split("/")[-1]
            with jobs_lock:
                job = jobs.get(job_id)
            if job is None:
                self._send(404, {"error": "missing job"})
                return
            self._send(200, job)
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode() or "{}")
        if self.path == "/infer":
            frame = np.asarray(data["frame"], dtype=np.float32)
            if frame.shape != (3, 64, 64):
                self._send(400, {"error": "frame must be 3x64x64"})
                return
            item = {"frame": frame, "done": threading.Event()}
            pending.put(item)
            if not item["done"].wait(10):
                self._send(504, {"error": "infer timeout"})
                return
            self._send(200, {"logits": item["result"], "batch": item["batch"]})
            return
        if self.path == "/jobs":
            need = int(data.get("need_mib", 256))
            free = free_vram_mib()
            if free - need < VRAM_RESERVE_MIB:
                self._send(503, {"error": "oom", "free_vram_mib": free, "need_mib": need})
                return
            job_id = uuid.uuid4().hex[:12]
            job = {
                "id": job_id,
                "input": data["input"],
                "status": "queued",
                "stage": "queued",
                "progress": 0,
                "attempts": 0,
                "max_attempts": int(data.get("max_attempts", 2)),
                "need_mib": need,
                "start": float(data.get("start", 0)),
                "duration": data.get("duration"),
                "auto_highlight": bool(data.get("auto_highlight", False)),
                "highlight_duration": data.get("highlight_duration", data.get("duration")),
                "width": int(data.get("width", 640)),
                "height": int(data.get("height", 360)),
                "created_at": time.time(),
                "events": [],
            }
            with jobs_lock:
                jobs[job_id] = job
            job_queue.put(job_id)
            self._send(202, job)
            return
        self._send(404, {"error": "not found"})


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=batch_worker, daemon=True).start()
    threading.Thread(target=job_worker, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"listening on http://{HOST}:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
