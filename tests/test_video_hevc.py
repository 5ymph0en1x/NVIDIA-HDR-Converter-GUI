"""Whole conversions to HEVC in ten bits.

What must hold: everything that is true of an H.264 conversion (the fast way writes the
file of the plain one, in one pass or two, with one encoder or two, and never a file
heavier than the source), and what the ten bits are for: finer gradients. And H.264 is
what is written unless HEVC is asked for.
"""
import av
import numpy as np
import pytest
import torch

import video_clips as clips
from hdr_blaster.engine.pipeline import RenderSettings
from hdr_blaster.video import job, writer
from hdr_blaster.video.job import VideoSettings, analysis_key, convert_video, make_engine
from hdr_blaster.video.reader import UnsupportedVideo
from hdr_blaster.video.writer import VideoWriter

needs_hevc = pytest.mark.skipif(not (torch.cuda.is_available() and writer.nvenc_available("hevc_nvenc")),
                                reason="HEVC 10-bit is written by an NVIDIA card only")
WHITE = 300.0


@pytest.fixture(scope="module")
def card():
    return torch.device("cuda")


@pytest.fixture(scope="module")
def video_engine(card):
    return make_engine(card)


@pytest.fixture(scope="module")
def wide_clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("hevc") / "wide.mp4"
    clips.make_clip(path, frames=60, size=(480, 272), audio_streams=1)
    return path


def ten(**extra):
    return VideoSettings(render=RenderSettings(method="faithful", white_nits=WHITE), video_format="hevc10", **extra)


def test_h264_is_written_unless_asked_otherwise():
    assert VideoSettings().video_format == "h264"
    assert analysis_key(ten()) == analysis_key(VideoSettings(render=ten().render)), "one analysis serves both formats"


@needs_hevc
@pytest.mark.parametrize("extra", [{}, dict(frame_rate=13.0), dict(frame_rate=13.0, motion_blur=True), dict(out_height=136),
                                   dict(quality="compact")],
                         ids=["every frame", "fewer frames", "motion blur", "smaller", "compact"])
def test_the_fast_way_writes_the_file_of_the_plain_one(extra, wide_clip, card, video_engine, tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "SEGMENT_FRAMES", 11)                  # both encoders take part
    depths, real = set(), VideoWriter.frame
    monkeypatch.setattr(VideoWriter, "frame", lambda self, pts, y, u, v: depths.add(y.dtype) or real(self, pts, y, u, v))
    files = {}
    for name, how in (("plain", dict(reference=True)), ("one pass", {}), ("two passes", dict(one_pass=False))):
        path = tmp_path / f"{name}.mp4"
        report = convert_video(wide_clip, path, ten(**extra), card, engine=video_engine, **how)
        assert report.encoder == "hevc_nvenc" and report.dst_bytes < report.src_bytes
        files[name] = path.read_bytes()
    assert files["one pass"] == files["plain"] == files["two passes"]
    assert depths == {torch.int16}
    told, source = clips.describe(tmp_path / "plain.mp4"), clips.describe(wide_clip)
    assert (told["codec"], told["pix_fmt"]) == ("hevc", "yuv420p10le") and told["audio_bytes"] == source["audio_bytes"]
    assert len(told["pts_s"]) == report.frames


@needs_hevc
def test_a_result_too_heavy_is_made_again_lighter(wide_clip, card, video_engine, tmp_path, monkeypatch):
    """The ceiling lifted for the first attempt, as if the encoder had ignored it."""
    asked, real = [], VideoWriter.__init__

    def heavy(self, *args, **kwargs):
        if "max_bit_rate" in kwargs:
            asked.append((kwargs["video_format"], kwargs["average"]))
            if not kwargs["average"]:
                kwargs["max_bit_rate"] = 400_000_000
        real(self, *args, **kwargs)

    monkeypatch.setattr(VideoWriter, "__init__", heavy)
    monkeypatch.setitem(writer._HEVC_LEVELS, "high", 1)
    report = convert_video(wide_clip, tmp_path / "out.mp4", ten(), card, engine=video_engine)
    assert len(asked) >= 2 and asked[0] == ("hevc10", False) and all(a == ("hevc10", True) for a in asked[1:])
    assert report.dst_bytes < report.src_bytes
    assert clips.describe(tmp_path / "out.mp4")["pix_fmt"] == "yuv420p10le"


@needs_hevc
def test_a_dark_gradient_is_closer_to_the_one_rendered_than_in_h264(card, video_engine, tmp_path, monkeypatch):
    """What the ten bits are for. A night sky: a few eight-bit levels from top to bottom."""
    def night(width, height, t):
        ramp = np.linspace(0.4, 4.0, height)[:, None, None] * np.array([0.8, 0.9, 1.2])
        return np.broadcast_to(ramp, (height, width, 3))

    source = tmp_path / "night.mp4"
    clips.make_clip(source, frames=30, size=(480, 272), scene=night, texture=0, audio_streams=0)
    rendered, real = [], job.srgb_to_yuv420

    def unrounded(srgb, depth=8):
        rgb = srgb[0].double()
        rendered.append((16.0 + 219.0 * (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])).cpu().numpy())
        return real(srgb, depth)

    monkeypatch.setattr(job, "srgb_to_yuv420", unrounded)
    error = {}
    for video_format, finer in (("h264", 1.0), ("hevc10", 4.0)):
        rendered.clear()
        chosen = VideoSettings(render=RenderSettings(method="faithful", white_nits=WHITE), video_format=video_format)
        path = tmp_path / f"{video_format}.mp4"
        convert_video(source, path, chosen, card, engine=video_engine, reference=True)
        with av.open(str(path)) as container:
            shown = [f.to_ndarray()[:272].astype(np.float64) / finer for f in container.decode(video=0)]
        assert len(shown) == len(rendered) == 30
        error[video_format] = np.mean([np.abs(a - b).mean() for a, b in zip(shown, rendered)])
    assert error["hevc10"] < 0.6 * error["h264"], error


def test_without_a_card_that_writes_it_the_conversion_stops_before_any_work(wide_clip, tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "nvenc_available", lambda encoder="h264_nvenc": False)
    monkeypatch.setattr(job, "read_frames", lambda *a, **k: pytest.fail("the source was read"))
    with pytest.raises(UnsupportedVideo, match="HEVC 10-bit"):
        convert_video(wide_clip, tmp_path / "out.mp4", ten(), torch.device("cpu"), engine=object())
    assert list(tmp_path.iterdir()) == []
