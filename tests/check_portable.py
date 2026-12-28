"""Verify a freshly built Windows portable in a temporary directory, with no toolkit on PATH."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

from PIL import Image
import psutil
import tifffile

import video_clips


def check(exe, folder, sample, cpu):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CUDA_PATH", "PYTHON"))}
    system = Path(os.environ["SystemRoot"])
    env["PATH"] = os.pathsep.join(map(str, (system / "System32", system)))
    if cpu:
        process = psutil.Process()
        cores = process.cpu_affinity()[:4]
        process.cpu_affinity(cores)
        env.update(OMP_NUM_THREADS=str(len(cores)), MKL_NUM_THREADS=str(len(cores)), CUDA_VISIBLE_DEVICES="")

    def run(*args, refused=False):
        result = subprocess.run([exe, *args], cwd=folder, env=env, timeout=300)
        log = exe.with_name("nhc_console.log").read_text(encoding="utf-8")
        if result.returncode != (2 if refused else 0) or not refused and "white=203 nits" not in log:
            raise RuntimeError(log)
        print(log.strip().splitlines()[-1], flush=True)
        return log

    log = run("--convert", sample, "--target", "share", "--format", "Both", "--out", "photo")
    assert ("device=cpu" if cpu else "device=cuda") in log
    with Image.open(folder / "photo.jpg") as jpeg:
        jpeg.load()
        assert jpeg.info["icc_profile"][36:40] == b"acsp"
        image = tifffile.imread(folder / "photo_tonemapped.tiff")
        assert image.dtype.name == "uint16" and image.shape == (jpeg.height, jpeg.width, 3)
    run("--convert", sample, "--white", "203", "--out", "explicit")
    assert (folder / "photo.jpg").read_bytes() == (folder / "explicit.jpg").read_bytes()

    clip = folder / "clip.mp4"
    video_clips.make_clip(clip, frames=24, size=(640, 360))
    log = run("--convert-video", clip, "--target", "share")
    if cpu:
        assert "encoder=libx264" in log
    before = video_clips.describe(clip)
    after = video_clips.describe(folder / "clip_SDR.mp4")
    assert after["codec"] == "h264" and after["trc"] == 13
    assert after["pts_s"] == before["pts_s"] and after["audio_bytes"] == before["audio_bytes"]

    # HEVC 10-bit: written by the card, refused in so many words where there is none.
    log = run("--convert-video", clip, "--target", "share", "--codec", "hevc10", "--out", "ten.mp4", refused=cpu)
    if cpu:
        assert "HEVC 10-bit needs an NVIDIA graphics card" in log and not (folder / "ten.mp4").exists()
        return
    ten = video_clips.describe(folder / "ten.mp4")
    assert (ten["codec"], ten["pix_fmt"], ten["trc"]) == ("hevc", "yuv420p10le", 13)
    assert ten["pts_s"] == before["pts_s"] and ten["audio_bytes"] == before["audio_bytes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    cpu = "-cpu-" in args.archive.name
    with tempfile.TemporaryDirectory(dir=args.archive.resolve().parent) as tmp:
        folder = Path(tmp)
        with ZipFile(args.archive) as source:
            source.extractall(folder)
        exe = folder / ("HDR_Blaster_CPU" if cpu else "HDR_Blaster") / "HDR_Blaster.exe"
        check(exe, folder, args.capture.resolve(), cpu)
        print(f"{args.archive.name} passed")


if __name__ == "__main__":
    main()
