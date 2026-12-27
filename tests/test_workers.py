"""The background thread's long tasks, driven without the window: what a conversion makes of
an analysis that is finished, under way, or was never begun."""
import hashlib

import pytest

import ui_layout_check  # noqa: F401                  (sets the offscreen platform before Qt loads)
import video_clips as clips
from hdr_blaster.session import Options
from hdr_blaster.video import job


@pytest.fixture(scope="module")
def qapp():
    from hdr_blaster.ui.app import create_application

    return create_application([])


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    path = tmp_path_factory.mktemp("workers") / "game.mp4"
    clips.make_clip(path, frames=80, size=(320, 192), texture=2.0)      # heavy: encoded once
    return path


@pytest.fixture
def video(recording, tmp_path):
    copy = tmp_path / "game.mp4"
    copy.write_bytes(recording.read_bytes())
    return copy


@pytest.fixture
def readings(monkeypatch):
    seen, real = [], job.read_frames

    def observed(*args, **kwargs):
        seen.append(0)
        for frame in real(*args, **kwargs):
            seen[-1] += 1
            yield frame

    monkeypatch.setattr(job, "read_frames", observed)
    return seen


class Told:
    """What the backend tells the window, in order."""

    def __init__(self, backend):
        self.events = []
        backend.item_started.connect(lambda index: self.events.append(("started", index)))
        backend.item_progress.connect(lambda index, stage, done, total: self.events.append((stage, index)))
        backend.item_finished.connect(lambda index, state, message, files: self.events.append((state, index)))
        backend.queue_finished.connect(lambda: self.events.append(("over", None)))
        backend.analysis_ready.connect(lambda token: self.events.append(("analysed", token)))

    @property
    def story(self):
        """Without the repetitions."""
        return [e for i, e in enumerate(self.events) if i == 0 or e != self.events[i - 1]]


OPTIONS = dict(Options(target="share").to_dict(), white_nits=203.0)


def analysing(video, at, then, options=OPTIONS):
    """A backend analysing the video in the background; ``then(backend)`` once ``at`` frames are measured."""
    from hdr_blaster.ui.workers import Backend

    backend, asked = Backend(), []
    told = Told(backend)

    def progress(token, done, total):
        if done >= at and not asked:
            asked.append(1)
            then(backend)

    backend.analysis_progress.connect(progress)
    backend.analysis_token = 1
    backend.analyse(1, str(video), options, "")
    assert asked
    return backend, told


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def expected(recording, tmp_path_factory, device):
    """The file a conversion of its own writes."""
    chosen = Options.from_dict(OPTIONS)
    out = tmp_path_factory.mktemp("expected") / "out.mp4"
    job.convert_video(recording, out, chosen.video_settings("", 203.0), device)
    return digest(out)


def test_an_analysis_under_way_is_finished_and_used_by_the_conversion(qapp, video, readings, expected):
    readings.clear()
    backend, told = analysing(video, 40, lambda b: b.convert([(3, str(video), "video")], OPTIONS, ""))
    assert readings == [80, 80], "read once to analyse, once to render: nothing twice"
    assert [e for e in told.story if e[0] != "analysed"] == [
        ("started", 3), ("analyse", 3), ("render", 3), ("done", 3), ("over", None)], "one conversion, for the window"
    assert digest(video.with_name("game_SDR.mp4")) == expected


def test_an_analysis_just_begun_makes_way_for_a_single_pass(qapp, video, readings, expected, device):
    if device.type != "cuda":
        pytest.skip("without a card a conversion takes two passes: nothing begun is dropped")
    readings.clear()
    backend, told = analysing(video, 8, lambda b: b.convert([(0, str(video), "video")], OPTIONS, ""))
    assert len(readings) == 2 and readings[0] < 40 and readings[1] == 80
    assert told.story == [("started", 0), ("render", 0), ("done", 0), ("over", None)]
    assert digest(video.with_name("game_SDR.mp4")) == expected


def test_an_analysis_made_for_another_picture_or_another_file_is_dropped(qapp, video, readings, tmp_path):
    other = tmp_path / "other.mp4"
    other.write_bytes(video.read_bytes())
    for jobs, options in (([(0, str(video), "video")], dict(OPTIONS, look="Punchy")),
                          ([(1, str(other), "video"), (0, str(video), "video")], OPTIONS)):
        readings.clear()
        backend, told = analysing(video, 40, lambda b: b.convert(jobs, options, ""))
        assert readings[0] < 80, "not finished for nothing"
        assert [e for e in told.story if e[0] == "done"] == [("done", index) for index, _, _ in jobs]


def test_stopping_while_the_analysis_is_finished_leaves_nothing(qapp, video):
    def convert_then_stop(backend):
        def stop(index, stage, done, total):
            backend.stop_convert = True

        backend.item_progress.connect(stop)
        backend.convert([(2, str(video), "video")], OPTIONS, "")

    backend, told = analysing(video, 40, convert_then_stop)
    assert told.story == [("started", 2), ("analyse", 2), ("cancelled", 2), ("over", None)]
    assert [p.name for p in video.parent.iterdir()] == ["game.mp4"]


def test_a_queue_that_is_stopped_gives_the_card_its_memory_back(qapp, video, device):
    if device.type != "cuda":
        pytest.skip("no card")
    import torch
    from hdr_blaster.ui.workers import Backend

    backend = Backend()
    backend.convert([(0, str(video), "video")], OPTIONS, "")          # what is made once
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()

    def stop(index, stage, done, total):
        backend.stop_convert = done > 10

    backend.item_progress.connect(stop)
    backend.convert([(0, str(video), "video")], dict(OPTIONS, look="Punchy"), "")
    assert backend.stop_convert and torch.cuda.memory_reserved() - before <= 2 ** 22


def test_a_conversion_leaves_its_analysis_for_the_preview(qapp, video, readings):
    """The preview of a converted video is exact at once: nothing is read again for it."""
    from hdr_blaster.ui.workers import Backend

    backend = Backend()
    told = Told(backend)
    backend.convert([(0, str(video), "video")], OPTIONS, "")
    read = len(readings)
    backend.analysis_token = 7
    backend.analyse(7, str(video), OPTIONS, "")
    assert told.events[-1] == ("analysed", 7) and len(readings) == read


def test_the_encoded_preview_is_made_in_one_reading(qapp, video, readings, device):
    from hdr_blaster.ui.workers import Backend

    backend, told = Backend(), []
    backend.encoded_ready.connect(lambda token, error: told.append((token, error)))
    backend.encode_token = 4
    backend.encode_preview(4, str(video), OPTIONS, "")
    assert told == [(4, "")] and len(readings) == (1 if device.type == "cuda" else 2)
    backend.convert([(0, str(video), "video")], OPTIONS, "")
    assert len(readings) == (1 if device.type == "cuda" else 2), "the file already made is the one published"
    assert backend.analysis is not None
    backend.release_encoded_preview()
