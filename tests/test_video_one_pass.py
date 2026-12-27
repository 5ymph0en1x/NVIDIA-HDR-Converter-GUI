"""A recording converted while it is read once: measured, smoothed and rendered on the way.

What must hold: the file is the one two passes write, byte for byte, and so is the analysis
that comes with it; the file is read once; the frames that wait on the card are few; and
whatever cannot be done in one pass is done in two, without a word to the user.
"""
import gc
import logging
import random
import threading
import weakref

import pytest
import torch

import video_clips as clips
from hdr_blaster.engine.pipeline import RenderSettings
from hdr_blaster.video import job, reader
from hdr_blaster.video.job import (Cancelled, KeepingOnTheWay, VideoSettings, convert_video, frames_to_keep,
                                   make_engine)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="one pass is for the graphics card")


@pytest.fixture(scope="module")
def card():
    return torch.device("cuda")


@pytest.fixture(scope="module")
def video_engine(card):
    return make_engine(card)


def three_shots(width, height, t):
    """A picture that jumps to another one twice."""
    picture = clips.scene_nits(width, height, t)
    return picture[:, ::-1] * 0.2 if 0.4 <= t < 0.75 else picture


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    """Seven seconds in three shots, longer than what one frame waits for. Heavy, so that its
    conversion is lighter at the first attempt: the readings counted are those of one."""
    path = tmp_path_factory.mktemp("one") / "game.mp4"
    clips.make_clip(path, frames=300, size=(320, 192), scene=three_shots, texture=2.0,
                    levels=[1.0 + 0.5 * ((i // 17) % 3) for i in range(300)])
    return path


@pytest.fixture
def readings(monkeypatch):
    """How many times the file is read, and how many decoded frames are alive at once."""
    seen = {"readings": 0, "alive": 0, "most": 0}
    real = job.read_frames

    def gone(_):
        seen["alive"] -= 1

    def observed(*args, **kwargs):
        seen["readings"] += 1
        for frame in real(*args, **kwargs):
            if frame.y is not None:
                weakref.finalize(frame.y, gone, None)
                seen["alive"] += 1
                seen["most"] = max(seen["most"], seen["alive"])
            yield frame

    monkeypatch.setattr(job, "read_frames", observed)
    return seen


def chosen(method="faithful", edge=0.0, colour=0.0, **extra):
    return VideoSettings(render=RenderSettings(method=method, edge_strength=edge, color_strength=colour,
                                               white_nits=300.0), **extra)


def assert_same_analysis(one, two):
    assert (one.method, one.cuts, one.times, one.pts, one.key) == (two.method, two.cuts, two.times, two.pts, two.key)
    assert len(one.params) == len(two.params)
    for a, b in zip(one.params, two.params):
        assert a.frozen and list(a.stats) == list(b.stats)
        for key, value in b.stats.items():
            assert a.stats[key].device.type == "cpu" and a.stats[key].dtype == value.dtype
            assert torch.equal(a.stats[key], value), key


# ---------------------------------------------------------------- the same file

@pytest.mark.parametrize("settings", [
    chosen(), chosen("golden", edge=25.0, colour=40.0), chosen("neural"), chosen(frame_rate=20.0),
    chosen(frame_rate=20.0, motion_blur=True), chosen(out_height=96, pre_gamma=1.2, exposure=1.3),
    chosen(quality="compact"), chosen(frame_rate=120.0, motion_blur=True)],
    ids=["faithful", "sharp and coloured", "neural", "fewer frames", "motion blur", "smaller, adjusted", "compact",
         "blur at the source's rate"])
def test_one_pass_writes_the_file_two_passes_write(settings, recording, card, video_engine, tmp_path, readings):
    two = convert_video(recording, tmp_path / "two.mp4", settings, card, engine=video_engine, one_pass=False)
    in_two = readings["readings"]
    stages = []
    one = convert_video(recording, tmp_path / "one.mp4", settings, card, engine=video_engine,
                        progress=lambda stage, done, total: stages.append((stage, done, total)))
    assert readings["readings"] - in_two == in_two - 1, "the file is read once less"
    assert (tmp_path / "one.mp4").read_bytes() == (tmp_path / "two.mp4").read_bytes()
    assert (one.frames, one.method, one.cuts, one.dst_bytes) == (two.frames, two.method, two.cuts, two.dst_bytes)
    assert len(one.cuts) == 3, "the recording has three shots"
    assert_same_analysis(one.analysis, two.analysis)
    assert {stage for stage, _, _ in stages} == {"render"} and stages[-1] == ("render", 300, 300)


def test_the_reference_way_writes_the_same_pictures(recording, card, video_engine, tmp_path):
    settings = chosen()
    convert_video(recording, tmp_path / "plain.mp4", settings, card, engine=video_engine, reference=True)
    convert_video(recording, tmp_path / "one.mp4", settings, card, engine=video_engine)
    assert (tmp_path / "one.mp4").read_bytes() == (tmp_path / "plain.mp4").read_bytes()


def test_an_operator_chosen_by_the_program_is_chosen_first(recording, card, video_engine, tmp_path, readings):
    stages = []
    one = convert_video(recording, tmp_path / "one.mp4", chosen(None), card, engine=video_engine,
                        progress=lambda stage, done, total: stages.append(stage))
    assert list(dict.fromkeys(stages)) == ["method", "render"] and readings["readings"] == 2
    two = convert_video(recording, tmp_path / "two.mp4", chosen(None), card, engine=video_engine, one_pass=False)
    assert one.method == two.method
    assert (tmp_path / "one.mp4").read_bytes() == (tmp_path / "two.mp4").read_bytes()


# ------------------------------------------------------ few frames wait on the card

def test_only_the_frames_still_undecided_wait_on_the_card(recording, card, video_engine, tmp_path, readings):
    """About a second and a half of them, 65 at this rate, and those on their way."""
    convert_video(recording, tmp_path / "every.mp4", chosen(), card, engine=video_engine)
    every = readings["most"]
    assert 60 < every < 65 + 60
    readings["most"] = 0
    gc.collect()
    convert_video(recording, tmp_path / "fewer.mp4", chosen(frame_rate=10.0), card, engine=video_engine)
    assert readings["most"] < 0.7 * every, "a frame that will not be written does not wait"


def test_the_memory_of_the_frames_that_waited_is_given_back(recording, card, video_engine, tmp_path):
    """A game may be the next thing the card is asked for: what the frames took (gigabytes, at
    1440p) does not stay with a program that has finished."""
    convert_video(recording, tmp_path / "first.mp4", chosen(), card, engine=video_engine)     # what is made once
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved(card)
    convert_video(recording, tmp_path / "second.mp4", chosen(), card, engine=video_engine)
    assert torch.cuda.memory_reserved(card) - before <= 2 ** 22


# --------------------------------------------------------- what takes two passes

def two_passes_were_needed(recording, settings, card, video_engine, tmp_path, stages):
    report = convert_video(recording, tmp_path / "out.mp4", settings, card, engine=video_engine,
                           progress=lambda stage, done, total: stages.append(stage))
    assert "analyse" in stages and stages[-1] == "render"
    assert not list(tmp_path.glob("*.partial"))
    convert_video(recording, tmp_path / "two.mp4", settings, card, engine=video_engine, one_pass=False)
    assert (tmp_path / "out.mp4").read_bytes() == (tmp_path / "two.mp4").read_bytes()
    return report


def test_a_rendering_that_votes_over_a_shot_is_analysed_first(recording, card, video_engine, tmp_path, caplog):
    stages = []
    with caplog.at_level(logging.INFO):
        two_passes_were_needed(recording, chosen("adaptive"), card, video_engine, tmp_path, stages)
    assert stages[0] == "analyse", "known before any work was lost"


def test_a_card_short_of_memory_takes_two_passes(recording, card, video_engine, tmp_path, monkeypatch, caplog):
    """Asked before starting: on Windows a card that is full does not refuse, it borrows main
    memory, and everything on it crawls."""
    free, total = torch.cuda.mem_get_info(card)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (30_000_000, total))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: torch.cuda.memory_allocated())
    stages = []
    with caplog.at_level(logging.INFO):
        two_passes_were_needed(recording, chosen(), card, video_engine, tmp_path, stages)
    assert "two passes" in caplog.text and stages[0] == "analyse"


@pytest.mark.parametrize("failure", ["out of memory", "more frames than foreseen"])
def test_memory_that_runs_out_on_the_way_is_not_the_end(failure, recording, card, video_engine, tmp_path, monkeypatch,
                                                        caplog):
    if failure == "out of memory":
        real, calls = job.render, []

        def render(*args, **kwargs):
            calls.append(1)
            if len(calls) == 40:
                raise torch.OutOfMemoryError("CUDA out of memory (simulated)")
            return real(*args, **kwargs)

        monkeypatch.setattr(job, "render", render)
    else:
        monkeypatch.setattr(job, "_frames_there_is_room_for", lambda info, device: 50)
        monkeypatch.setattr(job, "_frames_that_wait", lambda info, settings: 40)
    stages = []
    with caplog.at_level(logging.INFO):
        two_passes_were_needed(recording, chosen(), card, video_engine, tmp_path, stages)
    assert "two passes" in caplog.text


def test_if_the_card_stops_decoding_the_single_pass_starts_again(recording, card, video_engine, tmp_path,
                                                                 monkeypatch, caplog):
    if not reader.hardware_decoding(recording):
        pytest.skip("no graphics card that decodes this clip")
    convert_video(recording, tmp_path / "two.mp4", chosen(), card, engine=video_engine, one_pass=False)
    real = reader._open_hardware

    class GivesUp:
        def __init__(self, decoder):
            self.decoder, self.left = decoder, 150

        def decode(self, packet):
            self.left -= 1
            if self.left < 0:
                raise reader.av.FFmpegError(5, "the device was lost")
            return self.decoder.decode(packet)

    monkeypatch.setattr(reader, "_hardware_checked", dict(reader._hardware_checked))
    monkeypatch.setattr(reader, "_open_hardware", lambda *a, **k: GivesUp(real(*a, **k)))
    stages = []
    with caplog.at_level(logging.WARNING):
        convert_video(recording, tmp_path / "one.mp4", chosen(), card, engine=video_engine,
                      progress=lambda stage, done, total: stages.append((stage, done)))
    assert "starting this pass again" in caplog.text and stages.count(("render", 1)) == 2
    assert {s for s, _ in stages} == {"render"}
    assert (tmp_path / "one.mp4").read_bytes() == (tmp_path / "two.mp4").read_bytes()


# ----------------------------------------------------------- stopping, failing

@pytest.mark.parametrize("moment", ["before the first picture", "in the middle"])
def test_stopping_leaves_nothing(moment, recording, card, video_engine, tmp_path):
    asked, done_so_far = [], []

    def cancelled():
        asked.append(1)
        return len(asked) > 20 if moment == "before the first picture" else max(done_so_far, default=0) >= 90

    with pytest.raises(Cancelled):
        convert_video(recording, tmp_path / "out.mp4", chosen(), card, engine=video_engine, cancelled=cancelled,
                      progress=lambda stage, done, total: done_so_far.append(done))
    assert max(done_so_far, default=0) == (0 if moment == "before the first picture" else 90)
    assert list(tmp_path.iterdir()) == []
    assert not [t for t in threading.enumerate() if t.name.startswith("hdr-blaster")]


def test_the_window_can_breathe_before_the_first_picture(recording, card, video_engine, tmp_path):
    """Nothing is rendered until a second and a half has been read: progress is called all
    the same, for previews are served there."""
    done_so_far = []
    convert_video(recording, tmp_path / "out.mp4", chosen(), card, engine=video_engine,
                  progress=lambda stage, done, total: done_so_far.append(done))
    assert done_so_far.count(0) >= 10 and done_so_far == sorted(done_so_far)


# ------------------------------------------------------------- which frames are kept

def test_frames_are_kept_on_the_way_as_when_all_are_known():
    draw = random.Random(8)
    for _ in range(300):
        rate, source = draw.choice([None, 13.0, 24.0, 30.0, 60.0, 119.5, 240.0]), draw.choice([None, 60.0, 120.0])
        t, times = draw.random(), []
        for _ in range(draw.randint(0, 200)):
            times.append(t)
            t += draw.choice([1 / 120, 1 / 120, 1 / 60, 0.0, 1 / 47, draw.random() / 20])
        coming = KeepingOnTheWay(rate, source)
        for i, time_s in enumerate(times):
            coming.add(time_s)
            assert len(coming.keep) <= i + 1
        coming.close()
        assert coming.keep == frames_to_keep(times, rate, source)
