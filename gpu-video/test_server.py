#!/usr/bin/env python3
"""Exercise dynamic batching, job completion, retry, and OOM rejection."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8090"
VIDEO = ROOT / "results" / "video" / "src_720p.mp4"


def call(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode())


def main() -> None:
    health_code, health = call("GET", "/health")
    assert health_code == 200 and health["ok"]

    frames = [np.random.rand(3, 64, 64).astype(np.float32) for _ in range(8)]
    results: list[dict] = []

    def one(frame: np.ndarray) -> None:
        code, body = call("POST", "/infer", {"frame": frame.tolist()})
        results.append({"code": code, **body})

    start = time.perf_counter()
    threads = [threading.Thread(target=one, args=(frame,)) for frame in frames]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - start
    batches = [item["batch"] for item in results]

    code, rejected = call(
        "POST",
        "/jobs",
        {"input": str(VIDEO), "need_mib": 6000},
    )

    code_missing, missing = call(
        "POST",
        "/jobs",
        {"input": str(ROOT / "results" / "missing.mp4"), "need_mib": 64, "max_attempts": 2},
    )
    missing_id = missing["id"]
    final_missing = missing
    for _ in range(40):
        time.sleep(0.1)
        _, final_missing = call("GET", f"/jobs/{missing_id}")
        if final_missing["status"] == "failed":
            break

    code_ok, accepted = call("POST", "/jobs", {"input": str(VIDEO), "need_mib": 128})
    job_id = accepted["id"]
    final_ok = accepted
    for _ in range(80):
        time.sleep(0.1)
        _, final_ok = call("GET", f"/jobs/{job_id}")
        if final_ok["status"] in {"done", "failed"}:
            break

    report = {
        "health": health,
        "infer_ok": all(item["code"] == 200 for item in results),
        "infer_batches": batches,
        "infer_max_batch": max(batches),
        "infer_8_requests_s": elapsed,
        "oom_status": code,
        "oom_body": rejected,
        "retry_status": final_missing["status"],
        "retry_attempts": final_missing["attempts"],
        "job_status": final_ok["status"],
        "job_output": final_ok.get("output"),
        "submit_codes": [code_missing, code_ok],
    }
    out = ROOT / "results" / "server_test.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
