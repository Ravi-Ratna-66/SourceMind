"""Audio acquisition helpers: yt-dlp downloads (YouTube/Drive) + ffmpeg extraction."""
from __future__ import annotations

import json
import math
import os
import subprocess
import uuid
from pathlib import Path

import yt_dlp

from config import settings


def _max_duration_s() -> int:
    return settings.MAX_VIDEO_DURATION_MIN * 60


def _too_long(duration_s: float) -> ValueError:
    def minutes(n: int) -> str:
        return f"{n} minute" + ("" if n == 1 else "s")

    return ValueError(
        f"Video is {minutes(math.ceil(duration_s / 60))} long; the limit is "
        f"{minutes(settings.MAX_VIDEO_DURATION_MIN)}."
    )


def check_video_info(info: dict) -> None:
    """Reject a URL from its metadata alone, BEFORE anything is downloaded.

    Without this, a 10-hour video or a livestream was downloaded and converted
    in full (filling the disk) before the duration limit was ever checked, and
    a playlist URL would download every video in it.
    """
    if info.get("_type") in ("playlist", "multi_video") or info.get("entries") is not None:
        raise ValueError("Playlists aren't supported -- paste the URL of a single video.")
    if info.get("is_live") or info.get("live_status") in ("is_live", "is_upcoming", "post_live"):
        raise ValueError("Live streams can't be ingested -- try again once it's a regular video.")
    duration = float(info.get("duration") or 0)
    if duration > _max_duration_s():
        raise _too_long(duration)
    # Unknown duration (some Drive videos): allowed; max_filesize bounds the
    # download and _transcribe_and_index re-checks the real duration.


def _remove_partial_downloads(out_dir: str, job_id: str) -> None:
    for f in os.listdir(out_dir):
        if f.startswith(job_id):
            try:
                os.remove(os.path.join(out_dir, f))
            except OSError:
                pass


def download_audio_from_url(url: str, out_dir: str | None = None) -> tuple[str, dict]:
    """
    Download best audio from a supported URL (YouTube or a public Google Drive
    video) as a 16 kHz WAV file via yt-dlp + ffmpeg.
    Returns (wav_path, metadata_dict) with title, duration (seconds), uploader.
    """
    out_dir = out_dir or settings.UPLOAD_DIR
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    job_id = uuid.uuid4().hex
    out_template = os.path.join(out_dir, f"{job_id}.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_template,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,  # the progress bar otherwise floods the server log
        "extractor_retries": 3,
        "noplaylist": True,  # a watch?v=...&list=... URL means just that video
        "max_filesize": settings.MAX_VIDEO_SIZE_MB * 1024 * 1024,  # abort, don't fill the disk
        "socket_timeout": 30,  # a stalled connection fails instead of hanging the worker
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "postprocessor_args": ["-ar", "16000"],
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Metadata first, check it, then download from the same result (no
            # second round-trip to the site).
            info = ydl.extract_info(url, download=False)
            check_video_info(info)
            info = ydl.process_ie_result(info, download=True)

        wav_path = os.path.join(out_dir, f"{job_id}.wav")
        if not os.path.exists(wav_path):
            matches = [f for f in os.listdir(out_dir)
                       if f.startswith(job_id) and not f.endswith((".part", ".ytdl"))]
            if not matches:
                # yt-dlp skips (rather than raises) when max_filesize is exceeded.
                raise ValueError(
                    f"Download produced no audio -- the video may exceed the "
                    f"{settings.MAX_VIDEO_SIZE_MB} MB limit."
                )
            wav_path = os.path.join(out_dir, matches[0])
    except Exception:
        _remove_partial_downloads(out_dir, job_id)
        raise

    meta = {
        "title": info.get("title", "Untitled video"),
        "duration": int(info.get("duration", 0) or 0),
        "uploader": info.get("uploader", ""),
    }
    return wav_path, meta


# Backwards-compatible alias.
download_youtube_audio = download_audio_from_url


def _ffprobe_duration(path: str) -> float:
    """Return media duration in seconds via ffprobe (0.0 if it can't be read)."""
    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_format", path,
            ],
            capture_output=True, text=True, timeout=120,
        )
        data = json.loads(out.stdout or "{}")
        return float(data.get("format", {}).get("duration", 0.0) or 0.0)
    except Exception:
        return 0.0


def extract_audio_from_file(video_path: str, out_dir: str | None = None) -> tuple[str, dict]:
    """
    Extract a 16 kHz mono WAV from an uploaded video file using ffmpeg.
    Returns (wav_path, metadata_dict) with title (from filename) and duration.
    """
    out_dir = out_dir or settings.UPLOAD_DIR
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    job_id = uuid.uuid4().hex
    wav_path = os.path.join(out_dir, f"{job_id}.wav")
    duration = _ffprobe_duration(video_path)
    if duration > _max_duration_s():  # before spending minutes in ffmpeg
        raise _too_long(duration)

    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn",              # drop video
            "-ac", "1",         # mono
            "-ar", "16000",     # 16 kHz (what Whisper wants)
            "-f", "wav",
            wav_path,
        ],
        capture_output=True, text=True, timeout=3600,
    )
    if proc.returncode != 0 or not os.path.exists(wav_path):
        tail = (proc.stderr or "")[-500:]
        raise RuntimeError(f"ffmpeg audio extraction failed: {tail}")

    meta = {
        "title": Path(video_path).stem,
        "duration": int(duration),
        "uploader": "",
    }
    return wav_path, meta
