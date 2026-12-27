#!/usr/bin/env python3
"""FSRCNN video super-resolution and polishing CLI.

Subcommands:
  probe   Inspect video metadata and recommend an FSRCNN scale factor.
  upscale Upscale video via FSRCNN oversampling + Lanczos downscale (or Lanczos).
  verify  Verify output resolution, frame count, duration, and non-black first/last frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_MODEL_DIR = Path.home() / ".cache" / "video-fsrcnn-upscale" / "models"
MODEL_BASE_URL = "https://raw.githubusercontent.com/Saafke/FSRCNN_Tensorflow/master/models"
BLACK_FRAME_MEAN_THRESHOLD = 8.0
ASPECT_RATIO_MAX_DIFF = 0.02

MODEL_SPECS: dict[str, tuple[str, int]] = {
    "x2": ("FSRCNN_x2.pb", 2),
    "x3": ("FSRCNN_x3.pb", 3),
    "x4": ("FSRCNN_x4.pb", 4),
    "small-x2": ("FSRCNN-small_x2.pb", 2),
    "small-x3": ("FSRCNN-small_x3.pb", 3),
    "small-x4": ("FSRCNN-small_x4.pb", 4),
}

MODEL_SHA256: dict[str, str] = {
    "FSRCNN_x2.pb": "366b33f0084c7b3f2bf6724f0a2c77bca94fcec9d7b6d72389d330073b380d5c",
    "FSRCNN_x3.pb": "efd38655a815908c6c8954db6052f128e76a35f1de657894c477d0dc0b64481",
    "FSRCNN_x4.pb": "5c68d18db561aed8ead4ffedf1b897ea615baaf60ebf6c35f8e641f8fa4a21bf",
    "FSRCNN-small_x2.pb": "429e4793d049c1ae16ddbbc322fd11c3c08831c0c20137390b4d098976a2b0d9",
    "FSRCNN-small_x3.pb": "58e72d0c4231b8e754180e754ae6230ee3c5af7dc12b558467f593f7",
    "FSRCNN-small_x4.pb": "92a9f57c28494813b4dc073b51a300cb909401454d77541bcdc96b4d55901d02",
}


class CLIError(Exception):
    """Controlled error with user-facing message."""


def parse_target(target_str: str) -> tuple[int, int]:
    """Parse a WxH target resolution string into (width, height)."""
    match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", target_str)
    if not match:
        raise ValueError(f"Invalid target format '{target_str}'; expected WxH (e.g. 1080x1920).")
    width, height = int(match.group(1)), int(match.group(2))
    if width <= 0 or height <= 0:
        raise ValueError(f"Target dimensions must be positive integers, got {width}x{height}.")
    return width, height


def make_even(value: int) -> int:
    """Round a positive integer up to the nearest even integer (minimum 2)."""
    if value <= 2:
        return 2
    return value if value % 2 == 0 else value + 1


def check_aspect_ratio(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    max_diff: float = ASPECT_RATIO_MAX_DIFF,
) -> tuple[bool, float]:
    """Return (is_within_tolerance, relative_diff) between source and target aspect ratios."""
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ValueError("Dimensions must be positive.")
    src_ratio = src_w / src_h
    dst_ratio = dst_w / dst_h
    rel_diff = abs(dst_ratio - src_ratio) / src_ratio
    return rel_diff <= max_diff, rel_diff


def select_model(
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    model_arg: str = "auto",
) -> dict[str, Any]:
    """Select the FSRCNN model and scale factor for the given source and target sizes."""
    required_scale = max(dst_w / src_w, dst_h / src_h)

    if model_arg == "auto":
        if required_scale <= 1.0:
            return {
                "needs_sr": False,
                "model_key": None,
                "filename": None,
                "scale": 1,
                "required_scale": required_scale,
                "oversample_note": "Target does not exceed input; Lanczos direct resize only.",
            }
        if required_scale <= 2.0:
            key = "x2"
        elif required_scale <= 3.0:
            key = "x3"
        else:
            key = "x4"
        filename, scale = MODEL_SPECS[key]
        note = (
            f"Required scale {required_scale:.3f}x exceeds 4x; using {filename} (4x) + Lanczos."
            if required_scale > 4.0
            else f"Using {filename} ({scale}x) -> Lanczos downscale to {dst_w}x{dst_h}."
        )
        return {
            "needs_sr": True,
            "model_key": key,
            "filename": filename,
            "scale": scale,
            "required_scale": required_scale,
            "oversample_note": note,
        }

    if model_arg not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{model_arg}'. Choose from: auto, {', '.join(MODEL_SPECS)}")

    filename, scale = MODEL_SPECS[model_arg]
    return {
        "needs_sr": True,
        "model_key": model_arg,
        "filename": filename,
        "scale": scale,
        "required_scale": required_scale,
        "oversample_note": f"Using explicit model {filename} ({scale}x) -> Lanczos resize to {dst_w}x{dst_h}.",
    }


def require_binary(name: str) -> str:
    """Verify an external CLI binary exists on PATH."""
    path = shutil.which(name)
    if not path:
        raise CLIError(
            f"Missing required tool '{name}'. Install ffmpeg (which provides ffmpeg and ffprobe), "
            f"e.g.: sudo apt-get install -y ffmpeg  (or brew install ffmpeg)"
        )
    return path


def require_cv2_dnn_superres() -> tuple[Any, Any]:
    """Import cv2 (with dnn_superres) and numpy, or raise a clear installation error."""
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:
        raise CLIError(
            "Missing Python dependency 'numpy'. Install with: pip install numpy"
        ) from exc

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise CLIError(
            "Missing Python dependency 'cv2'. Install OpenCV contrib with:\n"
            "  pip install opencv-contrib-python\n"
            "(Note: standard 'opencv-python' does NOT include cv2.dnn_superres.)"
        ) from exc

    if not hasattr(cv2, "dnn_superres"):
        raise CLIError(
            "Installed 'cv2' does not provide 'cv2.dnn_superres'.\n"
            "Standard 'opencv-python' lacks the contrib super-resolution module.\n"
            "Reinstall with:\n"
            "  pip uninstall -y opencv-python opencv-python-headless\n"
            "  pip install opencv-contrib-python"
        )
    return cv2, np


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(filename: str, model_dir: Path, no_download: bool) -> Path:
    """Locate a model file in model_dir, downloading and verifying SHA-256 if needed."""
    expected_sha = MODEL_SHA256[filename]
    model_path = model_dir / filename

    if model_path.exists():
        actual_sha = sha256_file(model_path)
        if actual_sha == expected_sha:
            return model_path
        if no_download:
            raise CLIError(
                f"Model checksum mismatch for {model_path}: expected {expected_sha}, got {actual_sha}."
            )
        print(f"[warn] Checksum mismatch for {model_path}; re-downloading...", file=sys.stderr)
        model_path.unlink(missing_ok=True)

    if no_download:
        raise CLIError(
            f"Model '{filename}' not found in {model_dir} and --no-download was specified."
        )

    model_dir.mkdir(parents=True, exist_ok=True)
    url = f"{MODEL_BASE_URL}/{filename}"
    tmp_path = model_dir / f".{filename}.tmp.{os.getpid()}"
    print(f"Downloading model {filename} from {url} ...")
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
            shutil.copyfileobj(resp, out)
    except (urllib.error.URLError, OSError) as exc:
        tmp_path.unlink(missing_ok=True)
        raise CLIError(f"Failed to download model '{filename}' from {url}: {exc}") from exc

    actual_sha = sha256_file(tmp_path)
    if actual_sha != expected_sha:
        tmp_path.unlink(missing_ok=True)
        raise CLIError(
            f"SHA-256 verification failed for downloaded '{filename}': "
            f"expected {expected_sha}, got {actual_sha}. Corrupt file removed."
        )

    tmp_path.replace(model_path)
    print(f"Verified model SHA-256: {model_path}")
    return model_path


def parse_fps(rate_str: str) -> float:
    """Parse ffprobe rational frame rate string (e.g. '30000/1001' or '25/1')."""
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        den_val = float(den)
        return float(num) / den_val if den_val != 0 else 0.0
    return float(rate_str)


def probe_video(input_path: Path) -> dict[str, Any]:
    """Run ffprobe on a video file and return structured metadata."""
    require_binary("ffprobe")
    if not input_path.exists():
        raise CLIError(f"Input file not found: {input_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(input_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise CLIError(f"ffprobe failed on {input_path}: {res.stderr.strip()}")

    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not video_stream:
        raise CLIError(f"No video stream found in {input_path}")

    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    fps_str = video_stream.get("r_frame_rate") or video_stream.get("avg_frame_rate") or "0/1"
    fps = parse_fps(fps_str)
    if fps <= 0:
        fps = parse_fps(video_stream.get("avg_frame_rate", "0/1"))

    duration = float(video_stream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = video_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    elif duration > 0 and fps > 0:
        nb_frames = int(round(duration * fps))
    else:
        nb_frames = 0

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "fps_str": fps_str,
        "duration": duration,
        "nb_frames": nb_frames,
        "video_codec": video_stream.get("codec_name", "unknown"),
        "pix_fmt": video_stream.get("pix_fmt", "unknown"),
        "has_audio": audio_stream is not None,
        "audio_codec": audio_stream.get("codec_name") if audio_stream else None,
        "audio_duration": float(audio_stream.get("duration") or duration or 0.0) if audio_stream else 0.0,
    }


def run_ffmpeg(cmd: list[str], step_name: str) -> None:
    """Execute an ffmpeg command and raise CLIError with context on failure."""
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tail = "\n".join(res.stderr.strip().splitlines()[-12:])
        raise CLIError(f"ffmpeg failed during '{step_name}':\n{tail}")


def build_audio_args(
    meta: dict[str, Any],
    fade_in: float,
    fade_out: float,
) -> list[str]:
    """Build ffmpeg audio mapping/encoding arguments (copy unless fades are requested)."""
    if not meta["has_audio"]:
        return ["-an"]

    args = ["-map", "0:v:0", "-map", "1:a:0"]
    if fade_in <= 0 and fade_out <= 0:
        return args + ["-c:a", "copy"]

    filters: list[str] = []
    if fade_in > 0:
        filters.append(f"afade=t=in:st=0:d={fade_in:.3f}")
    if fade_out > 0:
        audio_dur = meta["audio_duration"] or meta["duration"]
        start_t = max(0.0, audio_dur - fade_out)
        filters.append(f"afade=t=out:st={start_t:.3f}:d={fade_out:.3f}")

    return args + ["-af", ",".join(filters), "-c:a", "aac", "-b:a", "192k"]


def run_lanczos_encode(
    input_path: Path,
    output_path: Path,
    dst_w: int,
    dst_h: int,
    meta: dict[str, Any],
    fade_in: float,
    fade_out: float,
) -> None:
    """Direct ffmpeg Lanczos resize + encode (no video fade)."""
    cmd = ["ffmpeg", "-y", "-i", str(input_path)]
    if meta["has_audio"] and (fade_in > 0 or fade_out > 0):
        # Single input still works with -map 0:v:0 -map 0:a:0, keep uniform helper
        pass
    vf = f"scale={dst_w}:{dst_h}:flags=lanczos"
    cmd.extend(["-vf", vf, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-movflags", "+faststart"])
    if not meta["has_audio"]:
        cmd.append("-an")
    elif fade_in <= 0 and fade_out <= 0:
        cmd.extend(["-c:a", "copy"])
    else:
        filters: list[str] = []
        if fade_in > 0:
            filters.append(f"afade=t=in:st=0:d={fade_in:.3f}")
        if fade_out > 0:
            audio_dur = meta["audio_duration"] or meta["duration"]
            start_t = max(0.0, audio_dur - fade_out)
            filters.append(f"afade=t=out:st={start_t:.3f}:d={fade_out:.3f}")
        cmd.extend(["-af", ",".join(filters), "-c:a", "aac", "-b:a", "192k"])
    cmd.append(str(output_path))
    run_ffmpeg(cmd, "lanczos scale & encode")


def run_fsrcnn_pipeline(
    input_path: Path,
    output_path: Path,
    dst_w: int,
    dst_h: int,
    meta: dict[str, Any],
    selection: dict[str, Any],
    model_dir: Path,
    no_download: bool,
    work_dir: Path,
    keep_frames: bool,
    fade_in: float,
    fade_out: float,
) -> None:
    """Extract PNG frames, upscale via FSRCNN + Lanczos downscale, and mux output."""
    cv2, _ = require_cv2_dnn_superres()
    model_path = ensure_model(selection["filename"], model_dir, no_download=no_download)

    raw_dir = work_dir / "raw"
    up_dir = work_dir / "upscaled"
    raw_dir.mkdir(parents=True, exist_ok=True)
    up_dir.mkdir(parents=True, exist_ok=True)

    try:
        print(f"[1/3] Extracting frames to {raw_dir} ...")
        frame_pattern = str(raw_dir / "frame_%06d.png")
        # FFmpeg 5.1+ introduced -fps_mode passthrough and later removed -vsync (e.g. FFmpeg 9.1).
        # Older FFmpeg (< 5.1) only supports -vsync 0. Try the modern option first and fall back
        # to -vsync 0 if the installed ffmpeg does not recognize -fps_mode.
        extract_base = ["ffmpeg", "-y", "-i", str(input_path)]
        try:
            run_ffmpeg(
                [*extract_base, "-fps_mode", "passthrough", frame_pattern],
                "extract frames",
            )
        except CLIError as exc:
            err_text = str(exc).lower()
            if "fps_mode" in err_text and ("unrecognized option" in err_text or "option not found" in err_text):
                run_ffmpeg(
                    [*extract_base, "-vsync", "0", frame_pattern],
                    "extract frames",
                )
            else:
                raise

        frames = sorted(raw_dir.glob("frame_*.png"))
        total_frames = len(frames)
        if total_frames == 0:
            raise CLIError("No frames were extracted from input video.")

        print(f"[2/3] Upscaling {total_frames} frames with {selection['filename']} -> {dst_w}x{dst_h} ...")
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(model_path))
        sr.setModel("fsrcnn", selection["scale"])

        start_time = time.monotonic()
        for idx, frame_path in enumerate(frames, start=1):
            img = cv2.imread(str(frame_path))
            if img is None:
                raise CLIError(f"Failed to read extracted frame: {frame_path}")
            upscaled = sr.upsample(img)
            if upscaled.shape[1] != dst_w or upscaled.shape[0] != dst_h:
                upscaled = cv2.resize(upscaled, (dst_w, dst_h), interpolation=cv2.INTER_LANCZOS4)
            out_frame = up_dir / frame_path.name
            if not cv2.imwrite(str(out_frame), upscaled):
                raise CLIError(f"Failed to write upscaled frame: {out_frame}")

            if idx % 30 == 0 or idx == total_frames:
                elapsed = time.monotonic() - start_time
                print(f"  Progress: {idx}/{total_frames} frames ({elapsed:.2f}s elapsed)")

        total_elapsed = time.monotonic() - start_time
        avg_spf = total_elapsed / total_frames
        print(f"  Completed {total_frames} frames in {total_elapsed:.2f}s (avg {avg_spf:.3f}s/frame)")

        print(f"[3/3] Encoding {output_path} (h264/yuv420p/faststart, no video fade) ...")
        fps_arg = meta["fps_str"] if meta["fps_str"] and meta["fps_str"] != "0/0" else f"{meta['fps']:.6f}"
        encode_cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            fps_arg,
            "-i",
            str(up_dir / "frame_%06d.png"),
        ]
        if meta["has_audio"]:
            encode_cmd.extend(["-i", str(input_path)])
        encode_cmd.extend(
            [
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-preset",
                "medium",
                "-movflags",
                "+faststart",
            ]
        )
        encode_cmd.extend(build_audio_args(meta, fade_in, fade_out))
        encode_cmd.append(str(output_path))
        run_ffmpeg(encode_cmd, "encode output video")
    finally:
        if not keep_frames and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


def measure_frame_mean_luma(video_path: Path, frame_index: int) -> float:
    """Extract a single frame by index via ffmpeg as raw gray8 and return mean brightness (0-255)."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select=eq(n\\,{frame_index}),format=gray",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        raise CLIError(
            f"Failed to read frame {frame_index} from {video_path}: {res.stderr.decode(errors='replace').strip()}"
        )
    data = res.stdout
    return sum(data) / len(data)


def cmd_probe(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    meta = probe_video(input_path)
    print(f"File:       {input_path}")
    print(f"Resolution: {meta['width']}x{meta['height']}")
    print(f"FPS:        {meta['fps']:.3f} ({meta['fps_str']})")
    print(f"Duration:   {meta['duration']:.3f}s")
    print(f"Frames:     {meta['nb_frames']}")
    print(f"Video:      {meta['video_codec']} ({meta['pix_fmt']})")
    print(f"Audio:      {'yes (' + str(meta['audio_codec']) + ')' if meta['has_audio'] else 'no'}")

    if args.target:
        dst_w, dst_h = parse_target(args.target)
        ok_ar, rel_diff = check_aspect_ratio(meta["width"], meta["height"], dst_w, dst_h)
        sel = select_model(meta["width"], meta["height"], dst_w, dst_h, "auto")
        print(f"Target:     {dst_w}x{dst_h}")
        print(f"Req scale:  {sel['required_scale']:.3f}x")
        print(f"Aspect diff:{rel_diff * 100:.2f}% ({'OK' if ok_ar else 'EXCEEDS 2%'})")
        if not sel["needs_sr"]:
            print("Recommend:  Super-resolution NOT needed (input already meets or exceeds target).")
        else:
            print(f"Recommend:  auto -> {sel['model_key']} ({sel['filename']})")
    return 0


def cmd_upscale(args: argparse.Namespace) -> int:
    require_binary("ffmpeg")
    require_binary("ffprobe")

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise CLIError(f"Input file not found: {input_path}")
    if input_path.resolve() == output_path.resolve():
        raise CLIError("Refusing to overwrite input: output path must differ from input path.")
    if output_path.exists() and not args.force:
        raise CLIError(f"Output file already exists: {output_path}. Pass --force to overwrite.")

    meta = probe_video(input_path)
    src_w, src_h = meta["width"], meta["height"]

    if args.target:
        dst_w, dst_h = parse_target(args.target)
        if dst_w % 2 != 0 or dst_h % 2 != 0:
            raise CLIError(f"Target resolution {dst_w}x{dst_h} must have even dimensions for yuv420p.")
    else:
        dst_w, dst_h = make_even(src_w * 2), make_even(src_h * 2)

    ok_ar, rel_diff = check_aspect_ratio(src_w, src_h, dst_w, dst_h)
    if not ok_ar and not args.allow_stretch:
        raise CLIError(
            f"Aspect ratio mismatch ({rel_diff * 100:.2f}% > 2%): "
            f"{src_w}x{src_h} -> {dst_w}x{dst_h}. Pass --allow-stretch to force."
        )

    selection = select_model(src_w, src_h, dst_w, dst_h, args.model)
    effective_method = args.method
    if args.method == "fsrcnn" and not selection["needs_sr"]:
        print(f"[info] {selection['oversample_note']}")
        effective_method = "lanczos"

    model_dir = Path(args.model_dir) if args.model_dir else DEFAULT_MODEL_DIR
    work_dir = (
        Path(args.work_dir)
        if args.work_dir
        else output_path.parent / f".fsrcnn_work_{output_path.stem}_{os.getpid()}"
    )

    if args.dry_run:
        print("=== DRY RUN ===")
        print(f"Input:       {input_path} ({src_w}x{src_h}, {meta['fps']:.3f} fps, ~{meta['nb_frames']} frames)")
        print(f"Target:      {output_path} ({dst_w}x{dst_h})")
        print(f"Method:      {effective_method}")
        print(f"Model:       {selection['filename'] or 'none (Lanczos only)'}")
        print(f"Plan:        {selection['oversample_note']}")
        print(f"Work dir:    {work_dir} (keep_frames={args.keep_frames})")
        print(f"Audio fades: in={args.audio_fade_in}s, out={args.audio_fade_out}s (video fade: NEVER)")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if effective_method == "lanczos":
        print(f"Running Lanczos scale: {src_w}x{src_h} -> {dst_w}x{dst_h}")
        run_lanczos_encode(
            input_path, output_path, dst_w, dst_h, meta, args.audio_fade_in, args.audio_fade_out
        )
        return 0

    print(selection["oversample_note"])
    try:
        run_fsrcnn_pipeline(
            input_path=input_path,
            output_path=output_path,
            dst_w=dst_w,
            dst_h=dst_h,
            meta=meta,
            selection=selection,
            model_dir=model_dir,
            no_download=args.no_download,
            work_dir=work_dir,
            keep_frames=args.keep_frames,
            fade_in=args.audio_fade_in,
            fade_out=args.audio_fade_out,
        )
    except CLIError as exc:
        if args.fallback_lanczos:
            print(f"[warn] FSRCNN failed ({exc}); falling back to Lanczos.", file=sys.stderr)
            run_lanczos_encode(
                input_path, output_path, dst_w, dst_h, meta, args.audio_fade_in, args.audio_fade_out
            )
            return 0
        raise
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    require_binary("ffmpeg")
    require_binary("ffprobe")
    output_path = Path(args.output)
    meta = probe_video(output_path)

    failures: list[str] = []
    if args.target:
        dst_w, dst_h = parse_target(args.target)
        if meta["width"] != dst_w or meta["height"] != dst_h:
            failures.append(f"Resolution mismatch: expected {dst_w}x{dst_h}, got {meta['width']}x{meta['height']}")

    if meta["duration"] <= 0:
        failures.append(f"Invalid duration: {meta['duration']}")
    if meta["nb_frames"] <= 0:
        failures.append(f"Invalid frame count: {meta['nb_frames']}")

    first_mean = None
    last_mean = None
    if meta["nb_frames"] > 0:
        first_mean = measure_frame_mean_luma(output_path, 0)
        if first_mean <= BLACK_FRAME_MEAN_THRESHOLD:
            failures.append(
                f"First frame (n=0) is black/too dark: mean={first_mean:.2f} <= {BLACK_FRAME_MEAN_THRESHOLD}"
            )
        last_idx = max(0, meta["nb_frames"] - 1)
        last_mean = measure_frame_mean_luma(output_path, last_idx)
        if last_mean <= BLACK_FRAME_MEAN_THRESHOLD:
            failures.append(
                f"Last frame (n={last_idx}) is black/too dark: mean={last_mean:.2f} <= {BLACK_FRAME_MEAN_THRESHOLD}"
            )

    print(f"Verified:   {output_path}")
    print(f"Resolution: {meta['width']}x{meta['height']}")
    print(f"Frames:     {meta['nb_frames']} ({meta['duration']:.3f}s @ {meta['fps']:.3f} fps)")
    if first_mean is not None and last_mean is not None:
        print(
            f"Luma mean:  first={first_mean:.2f}/255, last={last_mean:.2f}/255 "
            f"(threshold > {BLACK_FRAME_MEAN_THRESHOLD})"
        )

    if failures:
        for item in failures:
            print(f"[FAIL] {item}", file=sys.stderr)
        return 1

    print("[PASS] All verification checks passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fsrcnn_upscale",
        description="CPU-friendly FSRCNN video super-resolution and polishing CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Inspect video metadata and recommend FSRCNN model.")
    p_probe.add_argument("input", help="Input video path.")
    p_probe.add_argument("--target", help="Optional target WxH resolution (e.g. 1080x1920).")
    p_probe.set_defaults(func=cmd_probe)

    p_up = sub.add_parser("upscale", help="Upscale and polish a video.")
    p_up.add_argument("input", help="Input video path.")
    p_up.add_argument("output", help="Output video path.")
    p_up.add_argument("--target", help="Target WxH resolution (default: 2x input, rounded to even).")
    p_up.add_argument(
        "--model",
        default="auto",
        choices=["auto", *MODEL_SPECS.keys()],
        help="FSRCNN model variant (default: auto).",
    )
    p_up.add_argument(
        "--method",
        default="fsrcnn",
        choices=["fsrcnn", "lanczos"],
        help="Upscaling method (default: fsrcnn).",
    )
    p_up.add_argument(
        "--fallback-lanczos",
        action="store_true",
        help="Fall back to Lanczos with a warning if FSRCNN fails.",
    )
    p_up.add_argument("--model-dir", help=f"Model cache directory (default: {DEFAULT_MODEL_DIR}).")
    p_up.add_argument("--no-download", action="store_true", help="Do not download missing models.")
    p_up.add_argument("--work-dir", help="Intermediate frame directory (default: next to output).")
    p_up.add_argument("--keep-frames", action="store_true", help="Keep intermediate PNG frames.")
    p_up.add_argument("--audio-fade-in", type=float, default=0.0, help="Audio fade-in seconds (default: 0).")
    p_up.add_argument("--audio-fade-out", type=float, default=0.0, help="Audio fade-out seconds (default: 0).")
    p_up.add_argument("--allow-stretch", action="store_true", help="Allow aspect ratio diff > 2%%.")
    p_up.add_argument("--force", action="store_true", help="Overwrite existing output file.")
    p_up.add_argument("--dry-run", action="store_true", help="Print execution plan without running.")
    p_up.set_defaults(func=cmd_upscale)

    p_ver = sub.add_parser("verify", help="Verify output video specs and non-black first/last frames.")
    p_ver.add_argument("output", help="Output video path to verify.")
    p_ver.add_argument("--target", help="Expected WxH resolution (e.g. 1080x1920).")
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (CLIError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
