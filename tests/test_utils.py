import pytest

from src.utils import (
    MAX_UPLOAD_MB,
    VideoError,
    read_video_info,
    scaled_size,
    validate_confidence,
    validate_video_upload,
)


@pytest.mark.parametrize("value", [0.01, 0.35, 0.99])
def test_valid_confidence_is_accepted(value):
    assert validate_confidence(value) == value


@pytest.mark.parametrize("value", [0, 1, -0.5, 1.5, float("nan"), "0.5", None, True])
def test_invalid_confidence_is_rejected(value):
    with pytest.raises(ValueError):
        validate_confidence(value)


@pytest.mark.parametrize("name", ["clip.mp4", "clip.AVI", "a.mov", "b.mkv"])
def test_supported_extensions_pass_validation(name):
    validate_video_upload(name, 1000)


@pytest.mark.parametrize("name", ["notes.txt", "clip.wmv", "noextension"])
def test_unsupported_extensions_are_rejected(name):
    with pytest.raises(VideoError):
        validate_video_upload(name, 1000)


def test_empty_and_oversized_uploads_are_rejected():
    with pytest.raises(VideoError):
        validate_video_upload("clip.mp4", 0)
    with pytest.raises(VideoError):
        validate_video_upload("clip.mp4", (MAX_UPLOAD_MB + 1) * 1024 * 1024)


def test_scaled_size_keeps_aspect_ratio_and_even_sides():
    assert scaled_size(1920, 1080, 960) == (960, 540)
    width, height = scaled_size(1001, 563, 0)
    assert width % 2 == 0 and height % 2 == 0
    width, height = scaled_size(1280, 720, 641)
    assert width % 2 == 0 and height % 2 == 0
    assert width / height == pytest.approx(16 / 9, rel=0.02)


def test_scaled_size_never_upscales():
    assert scaled_size(640, 480, 960) == (640, 480)


def test_missing_video_file_raises_video_error(tmp_path):
    with pytest.raises(VideoError):
        read_video_info(tmp_path / "does_not_exist.mp4")


def test_corrupt_video_file_raises_video_error(tmp_path):
    bad_file = tmp_path / "broken.mp4"
    bad_file.write_bytes(b"this is not a video")
    with pytest.raises(VideoError):
        read_video_info(bad_file)
