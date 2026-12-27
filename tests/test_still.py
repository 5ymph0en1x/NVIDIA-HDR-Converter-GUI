"""A capture read, written and read back: the fast ways give the samples of the plain ones.

The plain ways are spelled out here with numpy, one value at a time in the processor's own
arithmetic. What the application does instead (the scaling on the graphics card, the dither
drawn once for a size, several captures of the queue decoded at once) may only be faster.
"""
import shutil
import threading
import time
from io import BytesIO

import imagecodecs
import numpy as np
import pytest
import torch
from PIL import Image

import ui_layout_check  # noqa: F401                  (sets the offscreen platform before Qt loads)
import video_clips as clips
from conftest import SAMPLES, assert_identical
from hdr_blaster.io import still
from hdr_blaster.io.jxr import OptimizedJXRLoader, read_capture
from hdr_blaster.session import Engines, Item, Options, convert_item

DEVICES = [pytest.param("cpu", id="processor"),
           pytest.param("cuda", id="card", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no card"))]
needs_captures = pytest.mark.skipif(len(SAMPLES) < 3, reason="fewer than three .jxr captures in samples/")


# ------------------------------------------------------------------- reading

@pytest.mark.parametrize("on", DEVICES)
@pytest.mark.parametrize("samples", [np.float16, np.float32, np.uint8, np.uint16], ids=lambda t: t.__name__)
@pytest.mark.parametrize("shape", [(37, 53, 4), (37, 53, 3), (37, 53)], ids=str)
def test_samples_are_scaled_to_the_same_bits_whatever_scales_them(on, samples, shape, monkeypatch, tmp_path):
    """Any layout a JXR can hold, with the values a careless recorder leaves in it."""
    draw = np.random.default_rng(5)
    if np.issubdtype(samples, np.floating):
        stored = (draw.standard_normal(shape) * 30.0).astype(samples)
        stored.flat[:5] = [np.nan, np.inf, -np.inf, -0.0, np.finfo(samples).tiny]
    else:
        stored = draw.integers(0, np.iinfo(samples).max, shape, samples, endpoint=True)
    monkeypatch.setattr(imagecodecs, "jpegxr_decode", lambda data: stored.copy())
    path = tmp_path / "any.jxr"
    path.write_bytes(b"no metadata in here")

    actual, error, _ = OptimizedJXRLoader(torch.device(on)).load_jxr(str(path))

    plain = stored.astype(np.float32) * (1000.0 / 10000.0)
    plain = np.stack([plain] * 3, axis=-1) if plain.ndim == 2 else plain[:, :, :3]
    plain = np.nan_to_num(plain, nan=0.0, posinf=1.0, neginf=0.0)
    assert error is None and actual.device.type == on
    assert_identical(actual.cpu(), torch.from_numpy(plain).permute(2, 0, 1)[None].contiguous(), "scaled samples")


def test_a_capture_that_cannot_be_decoded_says_so(tmp_path):
    if not SAMPLES:
        pytest.skip("no .jxr capture in samples/")
    broken = tmp_path / "broken.jxr"
    broken.write_bytes(SAMPLES[0].read_bytes()[:4000])
    with pytest.raises(ValueError, match="Could not read this capture"):
        read_capture(broken, torch.device("cpu"))


# ------------------------------------------------------------------- dither

def plain_quantize(picture, depth):
    """Rounded with a triangular dither drawn for this picture alone, on the processor."""
    top = (1 << depth) - 1
    image = picture.detach().to(device="cpu", dtype=torch.float32)
    draw = torch.Generator().manual_seed(42)
    noise = torch.rand(image.shape, generator=draw) - torch.rand(image.shape, generator=draw)
    rgb = (image + noise * (1.0 / top)).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return np.rint(rgb * top).astype(np.uint8 if depth == 8 else np.uint16)


@pytest.mark.parametrize("on", DEVICES)
@pytest.mark.parametrize("depth", [8, 16])
def test_a_picture_is_dithered_to_the_same_samples_every_time(on, depth):
    draw = torch.Generator().manual_seed(11)
    for shape in [(1, 3, 90, 160), (1, 3, 160, 90), (1, 3, 401, 603), (1, 3, 90, 160)]:
        picture = torch.rand(shape, generator=draw) * 1.1 - 0.05          # some of it beyond black and white
        picture[..., :8] = torch.linspace(0, 1, 8)                         # and some of it flat
        for precision in (torch.float32, torch.float16):
            given = picture.to(on, precision)
            np.testing.assert_array_equal(still.quantize(given, depth), plain_quantize(given, depth))


@pytest.mark.parametrize("on", DEVICES)
def test_the_dither_is_not_drawn_again_for_each_picture(on):
    """Drawing it took most of the time a picture spent after its render."""
    picture = torch.rand((1, 3, 1440, 2560)).to(on)
    still.quantize(picture, 8)

    def best(work):
        times = []
        for _ in range(4):
            start = time.perf_counter()
            work(picture, 8)
            times.append(time.perf_counter() - start)
        return min(times)

    assert best(still.quantize) < best(plain_quantize) * 0.6


# ------------------------------------------------------------- the file read back

@pytest.mark.parametrize("on", DEVICES)
def test_the_file_is_read_back_to_the_same_numbers_on_every_device(on):
    """Each of the 256 levels of a JPEG and the 65536 of a TIFF."""
    ramp = torch.linspace(0, 1, 256).view(1, 1, 16, 16).expand(1, 3, -1, -1)
    jpeg = still.SdrStill.prepare(ramp, "JPEG")
    with Image.open(BytesIO(jpeg.jpeg)) as image:
        levels = np.array(image.convert("RGB"))
    codes = np.arange(65536 * 3, dtype=np.uint32).reshape(256, 256, 3).astype(np.uint16)
    for picture, stored, top in ((jpeg, levels, 255), (still.SdrStill(None, codes), codes, 65535)):
        plain = torch.from_numpy(stored.astype(np.float32) / top).permute(2, 0, 1)[None].contiguous()
        actual = picture.pixels(torch.device(on))
        assert actual.device.type == on
        assert_identical(actual.cpu(), plain, "samples read back")


# ------------------------------------------------------------- a queue of captures

@pytest.fixture(scope="module")
def qapp():
    from hdr_blaster.ui.app import create_application

    return create_application([])


@pytest.fixture
def decoder(monkeypatch):
    """The real decoder, observed: how many captures it decodes at once, and in all."""
    seen = {"now": 0, "at once": 0, "in all": 0}
    lock, decode = threading.Lock(), imagecodecs.jpegxr_decode

    def observed(data):
        with lock:
            seen["now"] += 1
            seen["in all"] += 1
            seen["at once"] = max(seen["at once"], seen["now"])
        try:
            return decode(data)
        finally:
            with lock:
                seen["now"] -= 1

    monkeypatch.setattr(imagecodecs, "jpegxr_decode", observed)
    return seen


def run_queue(jobs, options, on_finished=None):
    """The queue as the window has it converted. {index: (state, message, files)}"""
    from hdr_blaster.ui.workers import Backend

    backend, results, ended = Backend(), {}, []

    def finished(index, state, message, files):
        results[index] = (state, message, files)
        if on_finished:
            on_finished(backend, index)

    backend.item_finished.connect(finished)
    backend.queue_finished.connect(lambda: ended.append(True))
    backend.convert(jobs, options.to_dict() | {"white_nits": 203.0}, "")
    assert ended == [True]
    return results


@needs_captures
def test_a_queue_decodes_its_captures_side_by_side_and_writes_the_same_files(qapp, tmp_path, decoder):
    options = Options(image_format="Both", target="share")
    engine, device = Engines().get(options)
    folder, alone = tmp_path / "queue", tmp_path / "alone"
    folder.mkdir()
    alone.mkdir()
    jobs = []
    for i, sample in enumerate(SAMPLES[:6]):
        for place in (folder, alone):
            shutil.copy(sample, place / f"{i}.jxr")
        jobs.append((i, str(folder / f"{i}.jxr"), "image"))
        convert_item(Item(path=str(alone / f"{i}.jxr"), kind="image"), options, engine, device)
    assert decoder["at once"] == 1

    results = run_queue(jobs, options)

    assert decoder["at once"] > 1
    assert decoder["in all"] == 2 * len(jobs), "no capture is decoded twice"
    assert [results[i][0] for i, _, _ in jobs] == ["done"] * len(jobs)
    names = sorted(p.name for p in alone.iterdir())
    assert sorted(p.name for p in folder.iterdir()) == names and len(names) == 4 * len(jobs)
    for name in names:
        assert (folder / name).read_bytes() == (alone / name).read_bytes(), name


@needs_captures
def test_a_broken_capture_in_a_queue_fails_alone(qapp, tmp_path):
    jobs = []
    for i in range(4):
        path = tmp_path / f"{i}.jxr"
        path.write_bytes(SAMPLES[i % 3].read_bytes()[: 4000 if i == 2 else None])
        jobs.append((i, str(path), "image"))
    results = run_queue(jobs, Options(target="share"))
    assert [results[i][0] for i in range(4)] == ["done", "done", "failed", "done"]
    assert "Could not read this capture" in results[2][1]


@needs_captures
def test_captures_are_not_decoded_ahead_of_a_video_nor_after_a_stop(qapp, tmp_path, decoder):
    """A recording takes minutes: the captures behind it would wait in memory all that time,
    and might not be the files on the disk any more."""
    clips.make_clip(tmp_path / "clip.mp4", frames=8, audio_streams=0)
    names = ["a.jxr", "clip.mp4", "b.jxr", "c.jxr", "d.jxr"]
    for name, sample in zip(("a.jxr", "b.jxr", "c.jxr", "d.jxr"), SAMPLES[:3] + SAMPLES[:1]):
        shutil.copy(sample, tmp_path / name)
    decoded = {}

    def note(backend, index):
        decoded[index] = decoder["in all"]
        backend.stop_convert = index == 1

    results = run_queue([(i, str(tmp_path / n), "video" if n.endswith("mp4") else "image")
                         for i, n in enumerate(names)], Options(target="share"), note)
    assert [results[i][0] for i in sorted(results)] == ["done", "done"], "stopped after the video"
    assert decoded == {0: 1, 1: 1} and decoder["in all"] == 1
