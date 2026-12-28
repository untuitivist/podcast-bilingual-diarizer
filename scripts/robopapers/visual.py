"""Visual evidence extraction and right-strip webcam active-speaker correlation."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any
import cv2
import numpy as np


def extract_contact_and_speaker_sheets(
    video_path: Path,
    duration_sec: float,
    subtitles_dir: Path,
) -> dict[str, str]:
    """Generate contact-sheet.jpg (5x4 overview) and visual-speakers.jpg (intro + high-res right webcam strip)."""
    subtitles_dir.mkdir(parents=True, exist_ok=True)
    contact_path = subtitles_dir / "contact-sheet.jpg"
    speakers_sheet_path = subtitles_dir / "visual-speakers.jpg"

    interval = max(10, int(duration_sec / 20))
    vf = f"fps=1/{interval},scale=480:-1,tile=5x4"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video_path),
            "-vf", vf, "-frames:v", "1", "-q:v", "3",
            str(contact_path),
        ],
        check=True,
    )

    # Sample 6 clear timestamps for full-res intro/title slide + zoomed webcam columns.
    probe_times = [
        min(duration_sec * 0.01, 8.0),
        min(duration_sec * 0.03, 35.0),
        duration_sec * 0.12,
        duration_sec * 0.35,
        duration_sec * 0.60,
        duration_sec * 0.85,
    ]
    cap = cv2.VideoCapture(str(video_path))
    full_frames: list[np.ndarray] = []
    right_strips: list[np.ndarray] = []
    try:
        for t in probe_times:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            if len(full_frames) < 2:
                scaled = cv2.resize(frame, (960, int(round(960 * h / w))))
                cv2.putText(
                    scaled, f"t={t:.1f}s", (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA,
                )
                full_frames.append(scaled)
            # Rightmost 20% column where Riverside/StreamYard stacks participant webcams.
            x0 = int(w * 0.80)
            strip = frame[:, x0:].copy()
            strip_resized = cv2.resize(strip, (260, 1080))
            cv2.putText(
                strip_resized, f"{int(t)}s", (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA,
            )
            right_strips.append(strip_resized)
    finally:
        cap.release()

    if right_strips:
        strips_concat = np.hstack(right_strips)
        if full_frames:
            left_stack = np.vstack(full_frames)
            left_resized = cv2.resize(
                left_stack,
                (int(round(left_stack.shape[1] * 1080 / left_stack.shape[0])), 1080),
            )
            canvas = np.hstack([left_resized, strips_concat])
        else:
            canvas = strips_concat
        cv2.imwrite(str(speakers_sheet_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])

    return {
        "contact_sheet": str(contact_path),
        "visual_speakers": str(speakers_sheet_path) if speakers_sheet_path.exists() else "",
    }


def correlate_clusters_with_webcam_tiles(
    video_path: Path,
    num_tiles: int,
    words: list[dict[str, Any]],
    num_clusters: int,
    sample_fps: float = 3.0,
    max_seconds: float = 1200.0,
) -> dict[str, Any]:
    """Correlate right-column webcam tile motion energy with audio speaker clusters.

    Samples the first `max_seconds` (20 min) of the right 16% webcam strip at `sample_fps`
    in low-res grayscale via FFmpeg pipe (~2s runtime) and computes per-tile motion z-scores
    during each audio cluster's speech intervals.
    """
    if num_tiles < 2:
        return {}
    strip_w, strip_h = 96, 96 * num_tiles
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-t", str(int(max_seconds)),
        "-i", str(video_path),
        "-vf", f"fps={sample_fps},crop=iw*0.16:ih:iw*0.84:0,scale={strip_w}:{strip_h},format=gray",
        "-f", "rawvideo", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    frame_bytes = strip_w * strip_h
    if proc.returncode != 0 or len(proc.stdout) < frame_bytes * 10:
        return {}

    n_frames = len(proc.stdout) // frame_bytes
    frames = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape(
        (n_frames, strip_h, strip_w)
    )
    diffs = np.abs(frames[1:].astype(np.float32) - frames[:-1].astype(np.float32))
    tile_h = strip_h // num_tiles

    # Focus on center-lower face region of each webcam box (mouth/jaw motion, ignoring borders).
    tile_motion = np.zeros((n_frames - 1, num_tiles), dtype=np.float32)
    for t_idx in range(num_tiles):
        y0 = t_idx * tile_h + int(tile_h * 0.25)
        y1 = (t_idx + 1) * tile_h - int(tile_h * 0.12)
        x0 = int(strip_w * 0.22)
        x1 = strip_w - int(strip_w * 0.22)
        tile_motion[:, t_idx] = diffs[:, y0:y1, x0:x1].mean(axis=(1, 2))

    # Robust z-score per tile so camera distance/resolution differences normalize out.
    med = np.median(tile_motion, axis=0, keepdims=True)
    mad = np.median(np.abs(tile_motion - med), axis=0, keepdims=True) + 1e-4
    z_motion = np.clip((tile_motion - med) / (1.4826 * mad), -2.0, 6.0)

    cluster_frames = np.full(n_frames - 1, -1, dtype=np.int32)
    for w in words:
        if w["end"] > max_seconds:
            break
        f0 = max(0, int(w["start"] * sample_fps))
        f1 = min(n_frames - 1, int(np.ceil(w["end"] * sample_fps)))
        if f1 > f0:
            cluster_frames[f0:f1] = int(w["cluster"])

    matrix: dict[str, list[float]] = {}
    best_tile: dict[str, int] = {}
    for c in range(num_clusters):
        mask = cluster_frames == c
        if mask.sum() < 10:
            matrix[f"cluster_{c}"] = [0.0] * num_tiles
            continue
        scores = z_motion[mask].mean(axis=0)
        matrix[f"cluster_{c}"] = [round(float(x), 3) for x in scores]
        best_tile[f"cluster_{c}"] = int(np.argmax(scores))

    return {
        "num_tiles": num_tiles,
        "cluster_to_tile_zscores": matrix,
        "best_tile_top_to_bottom_0_indexed": best_tile,
    }
