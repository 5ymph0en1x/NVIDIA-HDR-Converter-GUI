"""Reading HDR10 clips and writing SDR ones."""
import os

import av
import pytest
import torch

import video_clips as clips
from hdr_blaster.video import writer
from hdr_blaster.video.reader import UnsupportedVideo, check_supported, probe, read_frames
from hdr_blaster.video.writer import QUALITY, VideoWriter, pick_encoder


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("clips") / "hdr.mp4"
    pts = clips.make_clip(path, frames=20)
    return path, pts


def grey_planes(height, width, device):
    return (torch.full((height, width), 128, dtype=torch.uint8, device=device),
            torch.full((height // 2, width // 2), 128, dtype=torch.uint8, device=device),
            torch.full((height // 2, width // 2), 128, dtype=torch.uint8, device=device))


# --------------------------------------------------------------------- reading

def test_probe_describes_the_clip(clip):
    path, pts = clip
    info = probe(path)
    assert (info.width, info.height, info.frames) == (256, 144, 20)
    assert info.codec == "hevc" and info.pix_fmt == "yuv420p10le"
    assert info.fmt.bit_depth == 10 and info.fmt.full_range is False
    assert (info.transfer, info.primaries, info.matrix) == (16, 9, 9)
    assert info.audio_streams == 1
    assert info.size_bytes == os.path.getsize(path)
    assert info.bit_rate > 0
    assert info.duration_s == pytest.approx((pts[-1] + 2700) / 90000, abs=0.05)
    check_supported(info)


def test_full_range_is_detected(tmp_path):
    path = tmp_path / "full.mp4"
    clips.make_clip(path, frames=3, full_range=True, audio_streams=0)
    assert probe(path).fmt.full_range is True


def test_an_sdr_video_is_refused_with_a_message_for_the_user(tmp_path):
    path = tmp_path / "sdr.mp4"
    clips.make_clip(path, frames=3, hdr=False)
    with pytest.raises(UnsupportedVideo, match="not an HDR10 video") as error:
        check_supported(probe(path))
    assert "sdr.mp4" in str(error.value) and "BT.709" in str(error.value)


def test_a_file_that_is_not_a_video_is_refused(tmp_path):
    path = tmp_path / "notes.mp4"
    path.write_text("not a video")
    with pytest.raises(UnsupportedVideo, match="notes.mp4"):
        probe(path)


def test_frames_come_in_order_with_their_timestamps(clip, device):
    path, pts = clip
    frames = list(read_frames(path, device))
    assert [f.index for f in frames] == list(range(20))
    assert [f.pts for f in frames] == pts
    assert frames[3].time_s == pytest.approx(pts[3] / 90000)
    first = frames[0]
    assert first.y.shape == (144, 256) and first.u.shape == (72, 128) and first.v.shape == (72, 128)
    assert first.y.device.type == device.type
    assert 64 <= int(first.y.min()) and int(first.y.max()) <= 940          # limited range, 10 bit


def test_decoded_light_matches_what_was_encoded(clip, device):
    """Through a real HEVC encode: the scene comes back at the nits it was written with."""
    from hdr_blaster.video.colour import ENGINE_UNIT_NITS, yuv_to_engine

    path, _ = clip
    frame = next(iter(read_frames(path, device)))
    engine = yuv_to_engine(frame.y, frame.u, frame.v, probe(path).fmt)[0] * ENGINE_UNIT_NITS
    expected = torch.from_numpy(clips.scene_nits(256, 144, 0.0)).permute(2, 0, 1).float().to(device)
    relative = ((engine - expected).abs() / (expected + 5.0)).mean()
    assert float(relative) < 0.06


def test_audio_packets_are_handed_over(clip, device):
    path, _ = clip
    packets = []
    frames = sum(1 for _ in read_frames(path, device, on_packet=packets.append))
    assert frames == 20
    assert len(packets) == clips.describe(path)["audio_packets"][0] > 0


# --------------------------------------------------------------------- writing

def convert_as_grey(src, dst, device, **kwargs):
    writer = VideoWriter(dst, probe(src), **kwargs)
    for frame in read_frames(src, device, on_packet=writer.copy_packet):
        writer.write(frame.pts, *grey_planes(writer.height, writer.width, device))
    return writer


def test_written_file_is_sdr_h264_with_the_source_timestamps_and_audio(clip, device, tmp_path):
    src, _ = clip
    dst = tmp_path / "out.mp4"
    writer = convert_as_grey(src, dst, device)
    assert writer.close() == str(dst)
    assert not os.path.exists(str(dst) + ".partial")
    out, source = clips.describe(dst), clips.describe(src)
    assert (out["codec"], out["pix_fmt"]) == ("h264", "yuv420p")
    assert (out["width"], out["height"]) == (256, 144)
    assert (out["range"], out["matrix"], out["trc"], out["primaries"]) == (1, 1, 13, 1)
    assert out["pts_s"] == pytest.approx(source["pts_s"], abs=1e-4)
    assert out["audio_packets"] == source["audio_packets"]
    assert out["audio_bytes"] == source["audio_bytes"]


@pytest.mark.parametrize("streams", [0, 2])
def test_no_audio_and_several_audio_streams(device, tmp_path, streams):
    src = tmp_path / "in.mp4"
    clips.make_clip(src, frames=6, audio_streams=streams)
    dst = tmp_path / "out.mp4"
    convert_as_grey(src, dst, device).close()
    out, source = clips.describe(dst), clips.describe(src)
    assert out["audio_streams"] == streams
    assert out["audio_bytes"] == source["audio_bytes"]
    assert len(out["pts_s"]) == 6


def test_abort_leaves_no_file(clip, device, tmp_path):
    src, _ = clip
    dst = tmp_path / "out.mp4"
    writer = VideoWriter(dst, probe(src))
    for i in range(60):                      # enough for the encoder to start writing
        writer.write(i * 1500, *grey_planes(144, 256, device))
        if os.path.exists(str(dst) + ".partial"):
            break
    assert os.path.exists(str(dst) + ".partial"), "the encoder never wrote anything"
    writer.abort()
    assert list(tmp_path.iterdir()) == []


def test_the_software_encoder_works_too(clip, device, tmp_path):
    src, _ = clip
    dst = tmp_path / "soft.mp4"
    writer = convert_as_grey(src, dst, device, encoder="libx264")
    writer.close()
    assert writer.encoder_name == "libx264"
    out = clips.describe(dst)
    assert out["codec"] == "h264" and len(out["pts_s"]) == 20


def test_output_size_can_differ_from_the_source(clip, device, tmp_path):
    src, _ = clip
    dst = tmp_path / "small.mp4"
    convert_as_grey(src, dst, device, size=(192, 108)).close()
    out = clips.describe(dst)
    assert (out["width"], out["height"]) == (192, 108)


def test_bad_arguments_are_refused_before_any_file_is_created(clip, tmp_path):
    src, _ = clip
    with pytest.raises(ValueError, match="even"):
        VideoWriter(tmp_path / "a.mp4", probe(src), size=(193, 108))
    with pytest.raises(ValueError, match="ultra"):
        VideoWriter(tmp_path / "b.mp4", probe(src), quality="ultra")
    assert list(tmp_path.iterdir()) == []


def test_quality_levels_and_encoder_choice():
    assert set(QUALITY) == {"high", "balanced", "compact"}
    assert QUALITY["high"]["cap"] < 1.0, "the result must stay lighter than the source"
    assert QUALITY["high"]["cap"] > QUALITY["balanced"]["cap"] > QUALITY["compact"]["cap"]
    assert pick_encoder() in ("h264_nvenc", "libx264")


def test_the_options_of_h264_are_the_ones_it_always_had():
    """What decides every H.264 file, written out: a change here changes files already made."""
    peaks = {"maxrate": "9000000", "bufsize": "18000000"}
    assert writer.encoder_options("h264_nvenc", "high", 9_000_000) == {
        "preset": "p6", "tune": "hq", "rc": "vbr", "cq": "18", "profile": "high", "spatial-aq": "1",
        "temporal-aq": "1", "forced-idr": "1", **peaks}
    assert writer.encoder_options("libx264", "compact", 9_000_000) == {
        "preset": "medium", "crf": "27", "profile": "high", **peaks}
    mean = {"maxrate": "13500000", "bufsize": "9000000"}
    assert writer.encoder_options("h264_nvenc", "high", 9_000_000, average=True) == {
        "preset": "p6", "tune": "hq", "rc": "vbr", "profile": "high", "spatial-aq": "1", "temporal-aq": "1",
        "forced-idr": "1", **mean}
    assert writer.encoder_options("libx264", "high", 9_000_000, average=True) == {
        "preset": "medium", "profile": "high", **mean}


# ------------------------------------------------------------------ HEVC, ten bits

needs_hevc = pytest.mark.skipif(not writer.nvenc_available("hevc_nvenc"),
                                reason="HEVC 10-bit is written by an NVIDIA card only")


def ten_bit_planes(height, width, device, luma=None, chroma=(530, 480)):
    """Codes that eight bits cannot hold: not multiples of four."""
    y = (torch.arange(width, device=device) * 3 % 877 + 64).expand(height, width) if luma is None \
        else torch.full((height, width), luma, device=device)
    u, v = (torch.full((height // 2, width // 2), c, device=device, dtype=torch.int16) for c in chroma)
    return y.to(torch.int16).contiguous(), u, v


def write_hevc(src, dst, device, count=20, luma=None, **kwargs):
    out = VideoWriter(dst, probe(src), video_format="hevc10", **kwargs)
    for frame in read_frames(src, device, on_packet=out.copy_packet):
        out.write(frame.pts, *ten_bit_planes(out.height, out.width, device, luma))
    out.close()
    return out


@needs_hevc
def test_hevc_is_written_in_ten_bits_with_the_colours_times_and_sound_of_h264(clip, device, tmp_path):
    src, _ = clip
    dst = tmp_path / "ten.mp4"
    out = write_hevc(src, dst, device)
    assert (out.encoder_name, out.depth) == ("hevc_nvenc", 10)
    told, source = clips.describe(dst), clips.describe(src)
    assert (told["codec"], told["pix_fmt"], told["width"], told["height"]) == ("hevc", "yuv420p10le", 256, 144)
    assert (told["range"], told["matrix"], told["trc"], told["primaries"]) == (1, 1, 13, 1)
    assert told["pts_s"] == pytest.approx(source["pts_s"], abs=1e-4)
    assert (told["audio_packets"], told["audio_bytes"]) == (source["audio_packets"], source["audio_bytes"])
    with av.open(str(dst)) as container:
        stream = container.streams.video[0]
        assert stream.codec_context.profile == "Main 10"
        assert stream.codec_context.codec_tag == "hvc1", "the name Apple's players ask for"


@needs_hevc
@pytest.mark.parametrize("luma", [66, 401, 939])
def test_the_ten_bits_reach_the_file(clip, device, tmp_path, luma):
    """A flat picture, whose codes fall between two eight-bit ones, comes back as it was."""
    src, _ = clip
    dst = tmp_path / "flat.mp4"
    write_hevc(src, dst, device, luma=luma)
    with av.open(str(dst)) as container:
        for frame in container.decode(video=0):
            planes = [torch.frombuffer(bytearray(p), dtype=torch.int16).view(p.height, -1)[:, :p.width] for p in frame.planes]
            for plane, code in zip(planes, (luma, 530, 480)):
                assert int((plane - code).abs().max()) <= 1


@needs_hevc
def test_every_option_given_to_the_hevc_encoder_is_one_it_knows(clip, device, tmp_path, monkeypatch):
    """An option under a name the encoder does not know is dropped without a word: written
    with underscores, the two "aq" ones are. What an option does shows when it is taken out."""
    src, _ = clip
    real = writer.encoder_options
    noise = torch.randint(64, 941, (144, 256), device=device, dtype=torch.int16,
                          generator=torch.Generator(device=device).manual_seed(2))
    noise[:, :128] = 500                                        # flat beside busy: what these options are about

    def file_without(name):
        monkeypatch.setattr(writer, "encoder_options", lambda *a, **k: {o: v for o, v in real(*a, **k).items() if o != name})
        out = VideoWriter(tmp_path / f"{name}.mp4", probe(src), video_format="hevc10", max_bit_rate=50_000_000)
        for i in range(20):
            _, u, v = ten_bit_planes(144, 256, device)
            out.write(i * 1500, torch.roll(noise, i, 0), u, v)
        out.close()
        return (tmp_path / f"{name}.mp4").read_bytes()

    complete = file_without("nothing")
    assert complete == file_without("nothing at all"), "the same pictures give the same file"
    for name in ("preset", "cq", "spatial-aq"):
        assert file_without(name) != complete, f"{name} does nothing"
    # "temporal-aq" shows on real recordings (measured), not on so small a clip: its name alone is held to.
    assert "temporal-aq" in real("hevc_nvenc", "high", 1) and not any("_" in o for o in real("hevc_nvenc", "high", 1))


@needs_hevc
def test_hevc_quality_levels_and_ceilings(clip, tmp_path):
    levels = [writer.encoder_options("hevc_nvenc", quality, 9_000_000)["cq"] for quality in ("high", "balanced", "compact")]
    assert levels == ["19", "23", "27"]
    assert "cq" not in writer.encoder_options("hevc_nvenc", "high", 9_000_000, average=True)
    src, _ = clip
    for quality in QUALITY:
        ceilings = []
        for video_format in writer.VIDEO_FORMATS:
            out = VideoWriter(tmp_path / "x.mp4", probe(src), quality=quality, video_format=video_format)
            ceilings.append(out.max_bit_rate)
            out.abort()
        assert ceilings[0] == ceilings[1], "never heavier than the source, by the same rule"


def test_without_a_card_that_writes_it_hevc_is_refused_and_nothing_else_is_written(clip, tmp_path, monkeypatch):
    src, _ = clip
    monkeypatch.setattr(writer, "nvenc_available", lambda encoder="h264_nvenc": encoder == "h264_nvenc")
    with pytest.raises(UnsupportedVideo, match="HEVC 10-bit.*H.264"):
        VideoWriter(tmp_path / "ten.mp4", probe(src), video_format="hevc10")
    assert writer.pick_encoder() == "h264_nvenc", "H.264 has nothing to do with it"
    monkeypatch.setattr(writer, "nvenc_available", lambda encoder="h264_nvenc": False)
    assert writer.pick_encoder() == "libx264"
    with pytest.raises(ValueError, match="mpeg2"):
        VideoWriter(tmp_path / "old.mp4", probe(src), video_format="mpeg2")
    assert list(tmp_path.iterdir()) == []


def test_the_cpu_edition_never_asks_the_card(monkeypatch):
    writer.nvenc_available.cache_clear()
    monkeypatch.setattr("sys.frozen", True, raising=False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(av.CodecContext, "create", lambda *a, **k: pytest.fail("the card was asked"), raising=False)
    try:
        assert not writer.nvenc_available() and not writer.nvenc_available("hevc_nvenc")
    finally:
        writer.nvenc_available.cache_clear()


def test_a_failed_final_rename_leaves_no_partial_file(clip, device, tmp_path, monkeypatch):
    src, _ = clip
    dst = tmp_path / "out.mp4"
    writer = convert_as_grey(src, dst, device)
    real_replace = os.replace

    def locked(a, b):
        raise PermissionError("destination is locked")

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PermissionError):
        writer.close()
    monkeypatch.setattr(os, "replace", real_replace)
    writer.abort()
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------ the graphics card as decoder

def test_the_graphics_card_decodes_the_same_code_values_as_the_processor(clip, device):
    """Decoding HEVC and AV1 is exact by specification: NVDEC must give what FFmpeg gives."""
    from hdr_blaster.video import reader

    path, _ = clip
    if device.type != "cuda" or not reader.hardware_decoding(path):
        pytest.skip("no graphics card that decodes this clip")
    packets = []
    plain = list(read_frames(path, device, hardware=False))
    fast = list(read_frames(path, device, on_packet=packets.append, hardware=True))
    assert len(fast) == len(plain) > 0 and packets, "audio packets are handed over the same way"
    for a, b in zip(fast, plain):
        assert (a.index, a.pts, a.time_s) == (b.index, b.pts, b.time_s)
        for one, other in ((a.y, b.y), (a.u, b.u), (a.v, b.v)):
            assert one.dtype == other.dtype and one.shape == other.shape and torch.equal(one, other)


def test_without_a_card_that_decodes_the_processor_does(clip, device, monkeypatch):
    from hdr_blaster.video import reader

    def refuse(stream, on_card=False):
        raise OSError("no NVDEC here")

    path, _ = clip
    monkeypatch.setattr(reader, "_open_hardware", refuse)
    monkeypatch.setattr(reader, "_hardware_checked", {})
    assert reader.hardware_decoding(path) is False
    assert len(list(read_frames(path, device))) == len(list(read_frames(path, device, hardware=False)))


def test_frames_read_into_main_memory_do_not_share_their_buffer(clip):
    """The reader reuses one buffer: a frame kept (the stages keep a few) must not change
    when the next one is read."""
    path, _ = clip
    frames = read_frames(path, torch.device("cpu"))
    first = next(frames)
    kept = first.y.clone()
    next(frames), next(frames)
    assert torch.equal(first.y, kept)


def test_a_card_that_decodes_differently_is_not_used(clip, device, monkeypatch, caplog):
    """The card is trusted only after its first frame came out as the processor decodes it."""
    import logging

    from hdr_blaster.video import reader

    path, _ = clip
    if device.type != "cuda" or not reader.hardware_decoding(path):
        pytest.skip("no graphics card that decodes this clip")
    real = reader._first_frame

    def one_code_off(path, hardware, on_card=False):
        frame = real(path, hardware, on_card)
        if hardware:
            y = frame[1].clone()
            y[5, 7] += 1
            frame = (frame[0], y) + frame[2:]
        return frame

    monkeypatch.setattr(reader, "_hardware_checked", {})
    monkeypatch.setattr(reader, "_first_frame", one_code_off)
    with caplog.at_level(logging.WARNING):
        assert reader.hardware_decoding(path) is False
    assert "as the processor does" in caplog.text
    assert len(list(read_frames(path, device))) == 20, "and the file is read all the same"


# ------------------------------------------- frames that never leave the graphics card

@pytest.fixture
def no_detour(monkeypatch):
    """Frames on their way to main memory are copied to a page-locked buffer: refuse it."""
    def refused(self, *args, **kwargs):
        raise AssertionError("a frame was brought back to main memory")

    monkeypatch.setattr(torch.Tensor, "pin_memory", refused)


@pytest.mark.parametrize("size", [(256, 144), (642, 362), (1280, 720), (1918, 1082)], ids=str)
def test_frames_decoded_by_the_card_stay_on_it_with_the_processors_code_values(size, device, tmp_path, no_detour):
    """Every frame of clips longer than the decoder has surfaces: one that was reused before
    its frame was read would show. Odd sizes: the card pads its rows."""
    from hdr_blaster.video import reader

    path = tmp_path / "clip.mp4"
    clips.make_clip(path, frames=45, size=size)
    if device.type != "cuda" or not reader.hardware_decoding(path):
        pytest.skip("no graphics card that decodes this clip")
    assert reader.frames_stay_on_card(path)
    fast = list(read_frames(path, device))
    plain = [(f.index, f.pts, f.time_s, f.y, f.u, f.v) for f in read_frames(path, torch.device("cpu"), hardware=False)]
    assert len(fast) == len(plain) == 45
    for a, (index, pts, time_s, y, u, v) in zip(fast, plain):
        assert (a.index, a.pts, a.time_s) == (index, pts, time_s)
        for one, other in ((a.y, y), (a.u, u), (a.v, v)):
            assert one.device.type == "cuda" and one.dtype == other.dtype and torch.equal(one.cpu(), other)


@pytest.mark.parametrize("fault", ["one code off", "refused"])
def test_a_card_whose_frames_cannot_be_read_in_place_still_decodes(fault, clip, device, monkeypatch, caplog):
    """The frames then go through main memory, as they did before."""
    import logging

    from hdr_blaster.video import reader

    path, _ = clip
    if device.type != "cuda" or not reader.hardware_decoding(path):
        pytest.skip("no graphics card that decodes this clip")
    real_open, real_first = reader._open_hardware, reader._first_frame

    def opened(stream, on_card=False):
        if on_card and fault == "refused":
            raise NotImplementedError("no frames on the card here")
        return real_open(stream, on_card)

    def first(path, hardware, on_card=False):
        frame = real_first(path, hardware, on_card)
        if on_card:
            frame[1][3, 4] += 1
        return frame

    monkeypatch.setattr(reader, "_hardware_checked", {})
    monkeypatch.setattr(reader, "_open_hardware", opened)
    monkeypatch.setattr(reader, "_first_frame", first)
    with caplog.at_level(logging.INFO):
        assert reader.hardware_decoding(path) is True
        assert reader.frames_stay_on_card(path) is False
        fast = list(read_frames(path, device))
    assert "the graphics card (NVDEC)" in caplog.text
    plain = list(read_frames(path, device, hardware=False))
    assert len(fast) == len(plain) == 20
    assert all(torch.equal(a.y, b.y) and torch.equal(a.u, b.u) and torch.equal(a.v, b.v) for a, b in zip(fast, plain))


def test_frames_that_are_not_wanted_are_counted_but_not_carried(clip, device):
    path, _ = clip
    everything = list(read_frames(path, device))
    some = list(read_frames(path, device, wanted=lambda index: index % 3 == 0))
    assert [(f.index, f.pts) for f in some] == [(f.index, f.pts) for f in everything]
    for light, whole in zip(some, everything):
        if light.index % 3 == 0:
            assert torch.equal(light.y, whole.y) and torch.equal(light.u, whole.u) and torch.equal(light.v, whole.v)
        else:
            assert light.y is None and light.u is None and light.v is None


# ------------------------------------------------------- the inspected MP4 frame

def test_an_inspected_frame_is_decoded_to_the_rgb_its_samples_stand_for():
    """'Preview encoded MP4' shows what the file holds. The library's default conversion
    to RGB truncates: every pixel came out a level darker than its samples say (greys
    included), which is an error of the preview, not of the file."""
    import av
    import numpy as np

    from hdr_blaster.video.encoded_preview import rgb_of

    def frame_of(y, cb, cr):
        height, width = y.shape
        chroma = np.concatenate((np.full((height // 2, width // 2), cb, np.uint8).reshape(-1),
                                 np.full((height // 2, width // 2), cr, np.uint8).reshape(-1)))
        frame = av.VideoFrame.from_ndarray(np.vstack((y, chroma.reshape(height // 2, width))), format="yuv420p")
        frame.colorspace, frame.color_range = 1, 1            # BT.709, limited range: what the writer signals
        return frame

    def exact(y, cb, cr):                                     # ITU-R BT.709, limited range, in binary64
        yy, pb, pr = (y.astype(np.float64) - 16) / 219, (cb - 128) / 224, (cr - 128) / 224
        red, blue = yy + 1.5748 * pr, yy + 1.8556 * pb
        green = (yy - 0.2126 * red - 0.0722 * blue) / 0.7152
        return np.clip(np.stack((red, green, blue), -1), 0, 1) * 255

    ramp = np.repeat(np.arange(16, 236, dtype=np.uint8)[None, :], 64, 0)        # every grey of the range
    shown = rgb_of(frame_of(ramp, 128, 128)).astype(np.float64)
    off = shown - exact(ramp, 128, 128)
    assert shown.shape == (64, 220, 3) and np.abs(off).max() <= 0.5 + 1e-9, "each grey, rounded to the nearest level"
    assert abs(off.mean()) < 0.05, f"no bias: {off.mean():+.2f} level"
    for cb, cr in ((90, 200), (200, 90), (60, 60), (128, 240)):                 # flat colours: the matrix
        flat = np.full((64, 220), 120, np.uint8)
        off = rgb_of(frame_of(flat, cb, cr)).astype(np.float64) - exact(flat, cb, cr)
        assert np.abs(off).max() <= 1.0, f"Cb {cb}, Cr {cr}: {np.abs(off).max():.1f} levels off"
