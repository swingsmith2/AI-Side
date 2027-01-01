#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/gpu-video/results"
WORK="$OUT/video"
mkdir -p "$WORK"

SRC="$WORK/src_720p.mp4"
LONG="$WORK/src_720p_20s.mp4"
ffmpeg -hide_banner -loglevel error -y \
  -f lavfi -i testsrc=size=1280x720:rate=30:duration=4 \
  -c:v libx264 -pix_fmt yuv420p -preset veryfast "$SRC"
ffmpeg -hide_banner -loglevel error -y \
  -f lavfi -i testsrc=size=1280x720:rate=30:duration=20 \
  -c:v libx264 -pix_fmt yuv420p -preset veryfast "$LONG"

time_cmd() {
  local name="$1"
  shift
  local start end
  start=$(date +%s%N)
  "$@" >/dev/null
  end=$(date +%s%N)
  local ms=$(( (end - start) / 1000000 ))
  printf "%s %s ms\n" "$name" "$ms" | tee -a "$OUT/video_bench.txt"
}

: > "$OUT/video_bench.txt"

echo "===== CPU decode + scale + encode ====="
time_cmd cpu_transcode ffmpeg -hide_banner -loglevel error -y \
  -i "$SRC" -vf scale=640:360 -c:v libx264 -preset veryfast "$WORK/cpu.mp4"

echo "===== GPU decode + scale_cuda + NVENC ====="
time_cmd gpu_transcode ffmpeg -hide_banner -loglevel error -y \
  -hwaccel cuda -hwaccel_output_format cuda -c:v h264_cuvid -i "$SRC" \
  -vf scale_cuda=640:360 -c:v h264_nvenc -preset p4 "$WORK/gpu.mp4"

echo "===== GPU decode, download to host, upload, NVENC ====="
time_cmd gpu_host_roundtrip ffmpeg -hide_banner -loglevel error -y \
  -hwaccel cuda -hwaccel_output_format cuda -c:v h264_cuvid -i "$SRC" \
  -vf hwdownload,format=nv12,scale=640:360,hwupload_cuda -c:v h264_nvenc -preset p4 \
  "$WORK/roundtrip.mp4"

echo "===== 20s CPU transcode ====="
time_cmd cpu_transcode_20s ffmpeg -hide_banner -loglevel error -y \
  -i "$LONG" -vf scale=640:360 -c:v libx264 -preset veryfast "$WORK/cpu_20s.mp4"

echo "===== 20s GPU transcode ====="
time_cmd gpu_transcode_20s ffmpeg -hide_banner -loglevel error -y \
  -hwaccel cuda -hwaccel_output_format cuda -c:v h264_cuvid -i "$LONG" \
  -vf scale_cuda=640:360 -c:v h264_nvenc -preset p4 "$WORK/gpu_20s.mp4"

echo "===== 20s GPU host roundtrip ====="
time_cmd gpu_host_roundtrip_20s ffmpeg -hide_banner -loglevel error -y \
  -hwaccel cuda -hwaccel_output_format cuda -c:v h264_cuvid -i "$LONG" \
  -vf hwdownload,format=nv12,scale=640:360,hwupload_cuda -c:v h264_nvenc -preset p4 \
  "$WORK/roundtrip_20s.mp4"

echo "===== extract frames for inference ====="
rm -rf "$WORK/frames"
mkdir -p "$WORK/frames"
ffmpeg -hide_banner -loglevel error -y \
  -hwaccel cuda -hwaccel_output_format cuda -c:v h264_cuvid -i "$SRC" \
  -vf scale_cuda=64:64,hwdownload,format=nv12 \
  -frames:v 16 "$WORK/frames/frame_%02d.png"

ls "$WORK"/*.mp4 "$WORK/frames" | tee "$OUT/video_outputs.txt"
