"""The commands without the window: what a fresh clone answers to ``python NHC.py ...``."""
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from conftest import SAMPLES

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd=None):
    return subprocess.run([sys.executable, str(ROOT / "NHC.py"), *map(str, args)], cwd=cwd or ROOT,
                          capture_output=True, text=True, timeout=600)


def test_the_version_is_consistent_everywhere():
    import hdr_blaster

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["version"] == hdr_blaster.__version__
    done = run("--version")
    assert done.returncode == 0 and done.stdout.strip().endswith(hdr_blaster.__version__), done.stdout + done.stderr
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"badge/version-{hdr_blaster.__version__}-" in readme
    assert f"HDR_Blaster_v{hdr_blaster.__version__}-portable.zip" in readme
    assert f"HDR_Blaster_v{hdr_blaster.__version__}-cpu-portable.zip" in readme
    # The README tells what the program is. What each version brought is told in the release
    # notes, which it points to (the author, 2026-11-28: no more piling up of updates here).
    assert "What's new in" not in readme and "NVIDIA-HDR-Converter-GUI/releases" in readme
    assert f'version = "{hdr_blaster.__version__}"' in (ROOT / "uv.lock").read_text(encoding="utf-8")


@pytest.mark.skipif(not SAMPLES, reason="no .jxr capture in samples/")
def test_the_image_command_writes_next_to_the_source_and_never_over_a_file(tmp_path):
    """It used to write <name>.jpg, over whatever was there. Like the window, it writes
    <name>_SDR.jpg, numbered when that exists, with the default rendering (Faithful)."""
    capture = tmp_path / "shot.jxr"
    shutil.copy(SAMPLES[0], capture)
    mine = tmp_path / "shot.jpg"
    mine.write_bytes(b"a picture of mine")
    first = run("--convert", capture, cwd=tmp_path)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "method=faithful" in first.stdout
    assert mine.read_bytes() == b"a picture of mine", "an existing file is never touched"
    assert (tmp_path / "shot_SDR.jpg").stat().st_size > 100_000
    second = run("--convert", capture, "--method", "auto", cwd=tmp_path)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "method=auto-detect" in second.stdout
    assert sorted(p.name for p in tmp_path.glob("*.jpg")) == ["shot.jpg", "shot_SDR-2.jpg", "shot_SDR.jpg"]


def test_the_video_command_renders_faithful_unless_told_otherwise(tmp_path):
    import video_clips as clips

    clip = tmp_path / "clip.mp4"
    clips.make_clip(clip, frames=8, audio_streams=0)
    done = run("--convert-video", clip, cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "method=faithful" in done.stdout and (tmp_path / "clip_SDR.mp4").exists()
    done = run("--convert-video", clip, "--method", "auto", cwd=tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "method=faithful" not in done.stdout and (tmp_path / "clip_SDR-2.mp4").exists()


def test_the_video_command_writes_hevc_when_told_to_and_says_so_when_it_cannot(tmp_path, monkeypatch, capsys):
    import video_clips as clips
    from hdr_blaster.cli import _cli_convert_video
    from hdr_blaster.video import writer

    clip = tmp_path / "clip.mp4"
    clips.make_clip(clip, frames=8, audio_streams=0)
    if writer.nvenc_available("hevc_nvenc"):
        assert _cli_convert_video(["--convert-video", str(clip), "--codec", "hevc10"]) == 0
        assert "encoder=hevc_nvenc" in capsys.readouterr().out
        assert clips.describe(tmp_path / "clip_SDR.mp4")["pix_fmt"] == "yuv420p10le"
        (tmp_path / "clip_SDR.mp4").unlink()
    monkeypatch.setattr(writer, "nvenc_available", lambda encoder="h264_nvenc": False)
    assert _cli_convert_video(["--convert-video", str(clip), "--codec", "hevc10"]) == 2
    said = capsys.readouterr().out
    assert "HEVC 10-bit needs an NVIDIA graphics card" in said and "H.264" in said
    assert [p.name for p in tmp_path.iterdir()] == ["clip.mp4"], "nothing is written in its place"


@pytest.mark.parametrize("command", ["--convert", "--convert-video"])
def test_target_and_custom_white_are_exclusive_and_validated(command):
    from hdr_blaster.cli import _cli_convert, _cli_convert_video

    cli = _cli_convert if command == "--convert" else _cli_convert_video
    for args in (["--target", "share", "--white", "300"], ["--target", "other"],
                 ["--white", "nan"], ["--white", "0"], ["--white", "-1"], ["--white", "inf"]):
        with pytest.raises(SystemExit) as error:
            cli([command, "input", *args])
        assert error.value.code == 2


@pytest.mark.skipif(not SAMPLES, reason="no .jxr capture in samples/")
def test_share_and_explicit_reference_produce_identical_jpegs(tmp_path):
    for name, flag, value in (("fixed", "--white", "203"), ("shared", "--target", "share")):
        result = run("--convert", SAMPLES[0], flag, value, "--out", tmp_path / name, cwd=tmp_path)
        assert result.returncode == 0 and "white=203 nits" in result.stdout, result.stderr
    assert (tmp_path / "fixed.jpg").read_bytes() == (tmp_path / "shared.jpg").read_bytes()
