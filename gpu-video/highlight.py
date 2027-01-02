#!/usr/bin/env python3
"""Score 1-second windows by loudness and frame change, then pick the best span."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np

AUDIO_RATE = 16000
FRAME_FPS = 8
FRAME_W = 160
FRAME_H = 90


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path),
        ],
        text=True,
    )
    return float(out.strip())


def has_audio(path: Path) -> bool:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "a:0",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0", str(path),
        ],
        text=True,
    )
    return bool(out.strip())


def second_count(duration: float) -> int:
    return max(1, int(math.ceil(duration - 1e-6)))


def loudness_per_second(path: Path, n_seconds: int) -> list[float]:
    if not has_audio(path):
        return [0.0] * n_seconds
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(path), "-vn", "-ac", "1", "-ar", str(AUDIO_RATE),
            "-f", "s16le", "-",
        ],
        check=True,
        capture_output=True,
    )
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    scores = []
    for index in range(n_seconds):
        chunk = samples[index * AUDIO_RATE : (index + 1) * AUDIO_RATE]
        if chunk.size == 0:
            scores.append(0.0)
        else:
            scores.append(float(np.sqrt(np.mean(chunk * chunk))))
    return scores


def motion_per_second(path: Path, n_seconds: int) -> list[float]:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(path), "-an",
            "-vf", f"fps={FRAME_FPS},scale={FRAME_W}:{FRAME_H},format=gray",
            "-f", "rawvideo", "-",
        ],
        check=True,
        capture_output=True,
    )
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    frame_size = FRAME_W * FRAME_H
    if raw.size < frame_size:
        return [0.0] * n_seconds
    frames = raw[: raw.size - (raw.size % frame_size)].reshape(-1, FRAME_H, FRAME_W).astype(np.float32)
    buckets = [[] for _ in range(n_seconds)]
    for index in range(1, len(frames)):
        diff = float(np.mean(np.abs(frames[index] - frames[index - 1])))
        second = min(n_seconds - 1, int(index / FRAME_FPS))
        buckets[second].append(diff)
    return [float(np.mean(values)) if values else 0.0 for values in buckets]


def normalize(values: list[float]) -> list[float]:
    peak = max(values) if values else 0.0
    if peak <= 1e-12:
        return [0.0] * len(values)
    return [value / peak for value in values]


def pick_window(scores: list[float], duration: float, clip_s: float) -> tuple[int, int, float]:
    n_seconds = len(scores)
    window = max(1, min(n_seconds, int(math.ceil(clip_s - 1e-6))))
    best_start = 0
    best_sum = -1.0
    for start in range(0, n_seconds - window + 1):
        total = float(sum(scores[start : start + window]))
        if total > best_sum:
            best_sum = total
            best_start = start
    start_s = float(best_start)
    length = min(float(clip_s), max(duration - start_s, 0.001))
    return best_start, window, length


def score_highlight(path: Path, clip_s: float = 4.0) -> dict:
    duration = probe_duration(path)
    n_seconds = second_count(duration)
    loudness = loudness_per_second(path, n_seconds)
    motion = motion_per_second(path, n_seconds)
    loud_n = normalize(loudness)
    motion_n = normalize(motion)
    audio_present = has_audio(path)
    if audio_present:
        combined = [0.5 * loud + 0.5 * move for loud, move in zip(loud_n, motion_n)]
        weights = {"loudness": 0.5, "motion": 0.5}
    else:
        combined = motion_n
        weights = {"loudness": 0.0, "motion": 1.0}
    start_index, window, length = pick_window(combined, duration, clip_s)
    seconds = []
    for index in range(n_seconds):
        seconds.append(
            {
                "t": index,
                "loudness": round(loudness[index], 6),
                "motion": round(motion[index], 4),
                "loudness_n": round(loud_n[index], 4),
                "motion_n": round(motion_n[index], 4),
                "score": round(combined[index], 4),
            }
        )
    return {
        "method": "loudness+motion" if audio_present else "motion",
        "weights": weights,
        "duration": duration,
        "clip_s": clip_s,
        "start": float(start_index),
        "window_s": window,
        "length": length,
        "window_score": round(float(sum(combined[start_index : start_index + window])), 4),
        "seconds": seconds,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--clip", type=float, default=4.0)
    args = parser.parse_args()
    print(json.dumps(score_highlight(Path(args.input), args.clip), indent=2))


if __name__ == "__main__":
    main()
