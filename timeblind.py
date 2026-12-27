#!/usr/bin/env python3
"""Recover motion-only content from video with temporal frame transforms.

Some videos hide figures (words, shapes, numbers) that exist only through
motion: every individual frame looks like noise, but regions of the figure
behave differently over time than the background. Video-language models
sample sparse still frames and score 0% on these clips (Upadhyay et al.,
"Time Blindness", CVPR 2026), because the information lives in the temporal
derivative they throw away.

This tool applies classical signal processing instead:

  1. Extract every frame with ffmpeg.
  2. Accumulate absolute differences between frames (motion energy).
  3. Average the frames over time (regions with different temporal
     behaviour survive, noise cancels).
  4. Compute per-pixel temporal standard deviation.
  5. Build an enhanced map that boosts strong change and darkens pixels
     that stay static for long periods, so change over time stands out
     against anything that merely sits there.
  6. Repeat the difference accumulation in short windows, so multi-clip
     videos do not smear their figures together.

All statistics are computed in one streaming pass, so memory use stays
flat no matter how long the video is.

Read the output images with any image viewer, or feed them to a vision
model. The figure that was invisible in every frame becomes legible.

Requires: ffmpeg and ffprobe on PATH, numpy, Pillow.
Optional: yt-dlp, used automatically when the input is a URL.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
from collections import deque

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def fetch(source, out_dir):
    """Return a local video path, downloading with yt-dlp if source is a URL."""
    if source.startswith("http://") or source.startswith("https://"):
        if shutil.which("yt-dlp") is None:
            sys.exit("Input is a URL but yt-dlp is not installed. "
                     "Install it with: pip install yt-dlp")
        target = os.path.join(out_dir, "input.%(ext)s")
        run(["yt-dlp", "-f", "mp4/best", "-o", target, source])
        hits = sorted(glob.glob(os.path.join(out_dir, "input.*")))
        if not hits:
            sys.exit("yt-dlp finished but no file was downloaded.")
        return hits[0]
    if not os.path.isfile(source):
        sys.exit(f"No such file: {source}")
    return source


def probe(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate,duration:format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", video],
        check=True, capture_output=True, text=True).stdout.split()
    num, den = out[0].split("/")
    fps = float(num) / float(den)
    duration = next((float(x) for x in out[1:] if x != "N/A"), 0.0)
    return fps, duration


def extract(video, frames_dir, width, start=None, seconds=None):
    vf = f"scale={width}:-2" if width else "scale=iw:ih"
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", video]
    if seconds is not None:
        cmd += ["-t", str(seconds)]
    cmd += ["-vf", vf, os.path.join(frames_dir, "f%05d.png")]
    run(cmd)
    return sorted(glob.glob(os.path.join(frames_dir, "f*.png")))


def normalize(arr, pct=99.5):
    """Scale to 0..1 using a high percentile so a few hot pixels (for
    example burned-in captions) do not crush the rest of the range."""
    hi = np.percentile(arr, pct)
    if hi <= 0:
        hi = arr.max() if arr.max() > 0 else 1.0
    return np.clip(arr / hi, 0.0, 1.0)


def save(arr, path):
    a = normalize(arr) * 255
    Image.fromarray(a.astype(np.uint8)).save(path)
    print("wrote", path)


SOBEL = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)


def gradients(img):
    """Sobel gradients of a float32 grayscale array."""
    from numpy.lib.stride_tricks import sliding_window_view
    p = np.pad(img, 1, mode="edge")
    w = sliding_window_view(p, (3, 3))
    return (w * SOBEL).sum(axis=(-1, -2)), (w * SOBEL.T).sum(axis=(-1, -2))


def blur(arr, radius):
    return np.asarray(
        Image.fromarray(arr.astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius)),
        dtype=np.float32)


def find_figure_box(mean):
    """Locate the hidden figure from texture orientation.

    In these clips the figure's fill texture runs in a different direction
    than the background's. A structure tensor over the temporal mean gives
    an orientation index per pixel; the figure forms the largest coherent
    blob of one orientation. Returns a padded bounding box, or None.
    The search skips the lower part of the frame, where burned-in captions
    live and would otherwise win.
    """
    im = Image.fromarray(normalize(mean) * 255).convert("L")
    if im.width > 720:
        im = im.resize((720, int(720 * im.height / im.width)))
    arr = np.asarray(im, dtype=np.float32)
    gx, gy = gradients(arr)
    scale = max(im.width / 720.0, 0.25)
    jxx = blur(gx * gx / 64.0, 16 * scale)
    jyy = blur(gy * gy / 64.0, 16 * scale)
    ori = (jyy - jxx) / (jxx + jyy + 1e-6)

    ds = 4
    small = ori[::ds, ::ds]
    mask_im = Image.fromarray(((small > 0.10) * 255).astype(np.uint8))
    mask = np.asarray(mask_im.filter(ImageFilter.MaxFilter(15))) > 0
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    best = None
    current = 0
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or labels[y, x]:
                continue
            current += 1
            queue = deque([(y, x)])
            labels[y, x] = current
            xs, ys = [], []
            while queue:
                cy, cx = queue.popleft()
                xs.append(cx)
                ys.append(cy)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = current
                        queue.append((ny, nx))
            if len(xs) >= 200 and np.mean(ys) / h <= 0.55:
                if best is None or len(xs) > best[0]:
                    best = (len(xs), min(xs) * ds, min(ys) * ds, max(xs) * ds, max(ys) * ds)
    if best is None:
        return None
    _, x0, y0, x1, y1 = best
    pad_x, pad_y = int(0.05 * im.width), int(0.05 * im.height)
    box_small = (max(0, x0 - pad_x), max(0, y0 - pad_y),
                 min(im.width, x1 + pad_x), min(im.height, y1 + pad_y))
    fx = mean.shape[1] / im.width
    fy = mean.shape[0] / im.height
    return tuple(int(v * s) for v, s in zip(box_small, (fx, fy, fx, fy)))


def boxed_edges(mean, enhanced, prefix, out_dir):
    """Draw the box around the figure and edge-detect inside it only.

    Edge detection over the whole frame drowns in the background texture.
    Inside the box, keeping only edges that run along the figure's fill
    direction (horizontal stripes here) leaves the figure itself.
    """
    box = find_figure_box(mean)
    if box is None:
        print(f"no figure box found for {prefix}, skipping boxed edges")
        return
    bx0, by0, bx1, by1 = box
    enh = (normalize(enhanced) * 255).astype(np.uint8)
    crop = blur(enh[by0:by1, bx0:bx1].astype(np.float32), 2)
    gx, gy = gradients(crop)
    agx, agy = np.abs(gx), np.abs(gy)
    edges = (agy > np.percentile(agy, 80)) & (agy > 1.8 * agx)
    base = (normalize(mean) * 255 * 0.6).astype(np.uint8)
    rgb = np.stack([base] * 3, axis=-1)
    region = rgb[by0:by1, bx0:bx1]
    region[edges] = [255, 50, 30]
    rgb[by0:by1, bx0:bx1] = region
    out = Image.fromarray(rgb)
    draw = ImageDraw.Draw(out)
    for i in range(4):
        draw.rectangle([bx0 + i, by0 + i, bx1 - i, by1 - i], outline=(255, 50, 30))
    path = os.path.join(out_dir, f"{prefix}_boxed.png")
    out.save(path)
    print("wrote", path)
    crop_path = os.path.join(out_dir, f"{prefix}_boxed_crop.png")
    out.crop((bx0, by0, bx1, by1)).save(crop_path)
    print("wrote", crop_path)


def enhance(diff, std, gamma):
    """Boost strong change, darken long-static pixels.

    diff is mean absolute frame-to-frame change, std is temporal standard
    deviation. A pixel that sits still for long periods has low values in
    both, and the product pushes it toward black, while a pixel that keeps
    changing survives the power curve and stays bright.
    """
    d = normalize(diff) ** gamma
    s = normalize(std)
    return d * (0.05 + 0.95 * s)


class Stats:
    """Streaming temporal statistics over a frame sequence."""

    def __init__(self, shape):
        self.diff = np.zeros(shape, dtype=np.float64)
        self.total = np.zeros(shape, dtype=np.float64)
        self.total_sq = np.zeros(shape, dtype=np.float64)
        self.prev = None
        self.n = 0

    def add(self, frame):
        f = frame.astype(np.float64)
        if self.prev is not None:
            self.diff += np.abs(f - self.prev)
        self.prev = f
        self.total += f
        self.total_sq += f * f
        self.n += 1

    def results(self):
        mean = self.total / self.n
        var = np.maximum(self.total_sq / self.n - mean ** 2, 0)
        diff = self.diff / max(self.n - 1, 1)
        return diff, mean, np.sqrt(var)


def analyze(files, prefix, out_dir, gamma, window_frames=None, fps=30.0):
    """One streaming pass writing whole-sequence and windowed outputs."""
    stats = None
    win = None
    win_index = 0
    for i, path in enumerate(files):
        frame = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        if stats is None:
            stats = Stats(frame.shape)
            win = Stats(frame.shape)
        stats.add(frame)
        if window_frames:
            if i and i % window_frames == 0:
                d, _, _ = win.results()
                save(d, os.path.join(
                    out_dir, f"window_{win_index:02d}_{int(i / fps):03d}s_diff.png"))
                win = Stats(frame.shape)
                win_index += 1
            win.add(frame)
    if window_frames and win.n >= 10:
        d, _, _ = win.results()
        save(d, os.path.join(
            out_dir, f"window_{win_index:02d}_{int((len(files) - win.n) / fps):03d}s_diff.png"))
    diff, mean, std = stats.results()
    save(diff, os.path.join(out_dir, f"{prefix}_diff.png"))
    save(mean, os.path.join(out_dir, f"{prefix}_mean.png"))
    save(std, os.path.join(out_dir, f"{prefix}_std.png"))
    enh = enhance(diff, std, gamma)
    save(enh, os.path.join(out_dir, f"{prefix}_enhanced.png"))
    boxed_edges(mean, enh, prefix, out_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", help="Video file path or URL")
    ap.add_argument("--out", default="timeblind-out", help="Output directory")
    ap.add_argument("--width", type=int, default=360,
                    help="Frame width for the scan pass (default 360)")
    ap.add_argument("--window", type=float, default=5.0,
                    help="Window length in seconds for windowed diffs (default 5)")
    ap.add_argument("--gamma", type=float, default=2.0,
                    help="Power curve for the enhanced map (default 2.0)")
    ap.add_argument("--segment", default=None,
                    help="Deep dive one segment at full resolution, as START:END seconds")
    args = ap.parse_args()

    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found on PATH.")

    os.makedirs(args.out, exist_ok=True)
    video = fetch(args.input, args.out)
    fps, duration = probe(video)
    print(f"video: {video}  fps={fps:.2f}  duration={duration:.1f}s")

    frames_dir = os.path.join(args.out, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    files = extract(video, frames_dir, args.width)
    print(f"extracted {len(files)} frames at width {args.width}")
    analyze(files, "whole", args.out, args.gamma,
            window_frames=max(int(args.window * fps), 2), fps=fps)

    if args.segment:
        start_s, end_s = (float(x) for x in args.segment.split(":"))
        seg_dir = os.path.join(args.out, "segment_frames")
        os.makedirs(seg_dir, exist_ok=True)
        seg_files = extract(video, seg_dir, None, start=start_s, seconds=end_s - start_s)
        print(f"segment {start_s}-{end_s}s: {len(seg_files)} full resolution frames")
        analyze(seg_files, "segment", args.out, args.gamma)

    print("done. Read the *_enhanced.png and *_mean.png images first; "
          "the hidden figure is usually clearest in its own segment.")


if __name__ == "__main__":
    main()
