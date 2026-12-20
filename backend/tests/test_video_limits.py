"""Video limits are enforced from metadata BEFORE anything is downloaded or
converted (utils/audio.py). yt-dlp, ffprobe and ffmpeg are faked -- no network."""
from __future__ import annotations

import pytest

from config import settings
from utils import audio


class FakeYDL:
    """Stands in for yt_dlp.YoutubeDL; records whether a download happened."""
    info: dict = {}
    opts: dict = {}
    downloaded = False
    write_file = True

    def __init__(self, opts):
        FakeYDL.opts = opts

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        assert download is False, "metadata must be fetched without downloading"
        return dict(FakeYDL.info)

    def process_ie_result(self, info, download=True):
        FakeYDL.downloaded = True
        if FakeYDL.write_file:
            path = FakeYDL.opts["outtmpl"].replace("%(ext)s", "wav")
            open(path, "wb").write(b"RIFF")
        return info


@pytest.fixture
def ydl(monkeypatch, tmp_path):
    FakeYDL.info, FakeYDL.downloaded, FakeYDL.write_file = {}, False, True
    monkeypatch.setattr(audio.yt_dlp, "YoutubeDL", FakeYDL)
    monkeypatch.setattr(settings, "MAX_VIDEO_DURATION_MIN", 120)
    monkeypatch.setattr(settings, "MAX_VIDEO_SIZE_MB", 500)
    FakeYDL.dir = tmp_path
    return FakeYDL


def _download(tmp_path):
    return audio.download_audio_from_url("https://youtu.be/x", out_dir=str(tmp_path))


def test_too_long_video_is_rejected_without_downloading(ydl, tmp_path):
    ydl.info = {"title": "10h stream", "duration": 10 * 3600}
    with pytest.raises(ValueError, match="600 minutes long; the limit is 120 minutes"):
        _download(tmp_path)
    assert ydl.downloaded is False


def test_limit_message_rounds_up_so_it_never_reads_as_within_the_limit(ydl, tmp_path):
    ydl.info = {"duration": 120 * 60 + 30}
    with pytest.raises(ValueError, match="121 minutes long; the limit is 120 minutes"):
        _download(tmp_path)


@pytest.mark.parametrize("info", [
    {"is_live": True, "duration": None},
    {"live_status": "is_upcoming"},
])
def test_live_streams_are_rejected_without_downloading(ydl, tmp_path, info):
    ydl.info = info
    with pytest.raises(ValueError, match="Live streams"):
        _download(tmp_path)
    assert ydl.downloaded is False


def test_playlists_are_rejected_without_downloading(ydl, tmp_path):
    ydl.info = {"_type": "playlist", "entries": [{"id": "a"}, {"id": "b"}]}
    with pytest.raises(ValueError, match="Playlists"):
        _download(tmp_path)
    assert ydl.downloaded is False


def test_a_normal_video_downloads_with_size_cap_and_no_playlist(ydl, tmp_path):
    ydl.info = {"title": "talk", "duration": 600, "uploader": "u"}
    wav, meta = _download(tmp_path)
    assert ydl.downloaded and wav.endswith(".wav")
    assert meta == {"title": "talk", "duration": 600, "uploader": "u"}
    assert ydl.opts["noplaylist"] is True
    assert ydl.opts["max_filesize"] == 500 * 1024 * 1024
    assert ydl.opts["socket_timeout"] > 0


def test_size_cap_skip_gives_a_clear_error_and_leaves_no_partial_files(ydl, tmp_path):
    ydl.info = {"title": "huge", "duration": 3000}
    ydl.write_file = False  # yt-dlp skips silently when max_filesize is exceeded
    (tmp_path / "unrelated.wav").write_bytes(b"keep me")
    with pytest.raises(ValueError, match="500 MB limit"):
        _download(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["unrelated.wav"]


def test_uploaded_file_too_long_is_rejected_before_ffmpeg(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "MAX_VIDEO_DURATION_MIN", 120)
    monkeypatch.setattr(audio, "_ffprobe_duration", lambda path: 3 * 3600.0)
    ran = []
    monkeypatch.setattr(audio.subprocess, "run", lambda *a, **kw: ran.append(a))
    with pytest.raises(ValueError, match="180 minutes long"):
        audio.extract_audio_from_file(str(tmp_path / "movie.mp4"), out_dir=str(tmp_path))
    assert ran == []  # ffmpeg never started


def test_limit_message_uses_singular_for_one_minute(ydl, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MAX_VIDEO_DURATION_MIN", 0)
    ydl.info = {"duration": 19}
    with pytest.raises(ValueError, match="Video is 1 minute long; the limit is 0 minutes"):
        _download(tmp_path)
