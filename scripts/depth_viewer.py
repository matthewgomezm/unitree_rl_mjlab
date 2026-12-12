"""Live viewer for depth images streamed by go2_ctrl (--stream host:port).

Shows the camera frame (left) and what the policy sees (right): the 64x36 crop after
the same clamp/normalize as the `depth` obs term, so near = bright, far / no reading = dark.

  uv run --with numpy --with opencv-python scripts/depth_viewer.py --port 5800
  uv run --with numpy --with opencv-python scripts/depth_viewer.py --save-dir /tmp/depth  # headless: keep latest.png updated
"""

import argparse
import socket
import struct
import time
from pathlib import Path

import cv2
import numpy as np

# Mirrors deploy/include/depth_packet.h
HEADER = struct.Struct("<IIHHfBBH")
MAGIC = 0x48545044
KIND_RAW, KIND_POLICY = 0, 1
FMT_F32_M, FMT_U16_MM = 0, 1


def decode(pkt: bytes):
  magic, seq, w, h, fovy, kind, fmt, _ = HEADER.unpack_from(pkt)
  if magic != MAGIC:
    return None
  dtype = np.float32 if fmt == FMT_F32_M else np.uint16
  img = np.frombuffer(pkt, dtype=dtype, offset=HEADER.size, count=w * h).reshape(h, w)
  depth_m = img.astype(np.float32) if fmt == FMT_F32_M else img.astype(np.float32) / 1000.0
  return kind, seq, fovy, depth_m


def colorize_raw(depth_m: np.ndarray, max_range: float) -> np.ndarray:
  valid = depth_m > 0
  norm = np.clip(depth_m / max_range, 0, 1)
  img = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
  img[~valid] = 0
  return img


def policy_view(depth_m: np.ndarray, min_depth: float, cutoff: float) -> np.ndarray:
  # same as the deploy `depth` obs term / camera_depth_no_hit_far in training
  d = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, cutoff)
  obs = np.clip(d, min_depth, cutoff) / cutoff
  return cv2.cvtColor((255 * (1 - obs)).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def main():
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--port", type=int, default=5800)
  p.add_argument("--max-range", type=float, default=4.0, help="raw colormap range [m]")
  p.add_argument("--min-depth", type=float, default=0.2, help="policy obs min_depth [m]")
  p.add_argument("--cutoff", type=float, default=2.0, help="policy obs cutoff_distance [m]")
  p.add_argument("--height", type=int, default=360, help="display height of each panel [px]")
  p.add_argument("--save-dir", type=Path, help="keep latest.png (+ policy .npy) here instead of opening a window")
  args = p.parse_args()

  sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  sock.bind(("0.0.0.0", args.port))
  sock.settimeout(0.5)
  print(f"listening on UDP {args.port} (start go2_ctrl with --stream <this-host>:{args.port})")
  if args.save_dir:
    args.save_dir.mkdir(parents=True, exist_ok=True)

  latest = {}
  stamps = []
  while True:
    try:
      pkt = sock.recv(65535)
    except socket.timeout:
      pkt = None
    if pkt and (msg := decode(pkt)):
      kind, seq, fovy, depth_m = msg
      latest[kind] = (seq, fovy, depth_m)
      if kind == KIND_POLICY:
        stamps = [t for t in stamps if time.time() - t < 2.0] + [time.time()]
    if KIND_POLICY not in latest:
      continue

    panels = []
    for kind, render in (
      (KIND_RAW, lambda d: colorize_raw(d, args.max_range)),
      (KIND_POLICY, lambda d: policy_view(d, args.min_depth, args.cutoff)),
    ):
      if kind not in latest:
        continue
      seq, fovy, d = latest[kind]
      img = render(d)
      scale = args.height / img.shape[0]
      img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
      h, w = d.shape
      valid = d[d > 0]
      label = "raw" if kind == KIND_RAW else "policy"
      text = f"{label} {w}x{h} fovy {fovy:.0f}"
      if valid.size:
        text += f"  {valid.min():.2f}-{valid.max():.2f} m"
      cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
      panels.append(img)
    frame = np.hstack(panels)
    hz = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
    cv2.putText(frame, f"{hz:.1f} Hz", (8, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    if args.save_dir:
      cv2.imwrite(str(args.save_dir / "latest.png"), frame)
      np.save(args.save_dir / "latest_policy_m.npy", latest[KIND_POLICY][2])
    else:
      cv2.imshow("go2 depth", frame)
      if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break


if __name__ == "__main__":
  main()
