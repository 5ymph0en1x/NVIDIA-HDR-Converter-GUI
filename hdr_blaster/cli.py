"""The commands without the window: one capture or one recording converted, and the self-test of the built executable."""
import argparse
import math
import os

import torch

from . import configure_runtime
from .engine.constants import DEFAULT_RENDER_METHOD, SUPPORTED_TONE_MAPS
from .engine.device import DeviceManager
from .engine.pipeline import RenderSettings, export_image, render
from .engine.processor import HDRColorProcessor
from .engine.tonemap import AdvancedToneMapper
from .io.jxr import OptimizedJXRLoader
from .session import EXPORT_TARGETS, Options, output_base


def _nits(value: str) -> float:
    white = float(value)
    if not math.isfinite(white) or white <= 0:
        raise argparse.ArgumentTypeError("white must be a positive, finite luminance in nits")
    return white


def _add_target(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--target", choices=EXPORT_TARGETS, default="screen",
                       help="screen follows Windows SDR white (default), share fixes it at 203 nits")
    group.add_argument("--white", type=_nits, metavar="NITS", help="use a custom SDR white in nits")


def _export_white(args):
    return args.white if args.white is not None else Options(target=args.target).export_white()


@torch.inference_mode()
def _cli_convert(argv) -> int:
    """Headless one-shot conversion (bypasses the GUI).

        NHC.py --convert INPUT.jxr [--out BASE] [--method punchy]

    Without --out the result is written next to the source as INPUT_SDR.jpg, numbered
    when that exists: nothing is ever overwritten. Without --method the rendering is the
    application's default, Faithful; ``--method auto`` lets the engine pick an operator.
    Used as the bundled-exe self-test and as a minimal CLI. Returns an exit code.
    """
    parser = argparse.ArgumentParser(prog="NHC.py", add_help=True)
    parser.add_argument("--selftest", "--convert", dest="input", metavar="INPUT.jxr", required=True)
    parser.add_argument("--out", dest="out", default=None, help="output base path (no extension)")
    parser.add_argument("--method", dest="method", default=DEFAULT_RENDER_METHOD,
                        choices=sorted(SUPPORTED_TONE_MAPS | {"auto"}),
                        help="look or operator (default: faithful; 'auto' lets the engine pick an operator)")
    _add_target(parser)
    parser.add_argument("--color", type=float, default=0.0, help="AI Color (3D LUT) strength 0-100")
    parser.add_argument("--edge", type=float, default=25.0, help="Sharpness 0-100")
    parser.add_argument("--format", dest="fmt", default="JPEG", choices=["JPEG", "TIFF", "Both"])
    args = parser.parse_args(argv)
    configure_runtime()  # no-op when the launcher already did it

    dev = DeviceManager().get_device()
    loader = OptimizedJXRLoader(dev)
    lin, err, _ = loader.load_jxr(args.input)
    if lin is None:
        print(f"[selftest] FAILED to load {args.input}: {err}")
        return 2
    tm = AdvancedToneMapper(dev, loader.metadata)
    proc = HDRColorProcessor(dev, loader, use_fp16=False)
    chosen = None if args.method == "auto" else args.method      # None: the Auto-select oracle
    settings = RenderSettings(method=chosen,
                              color_strength=args.color, edge_strength=args.edge,
                              white_nits=_export_white(args))
    enhanced, used = render(tm, loader, proc, lin, settings)
    method = used.method if chosen else f"auto-detect ({used.method})"
    if args.out:
        out_base = args.out
    else:
        out_base = output_base(args.input, "image", Options())    # INPUT_SDR, never over a file
    written = export_image(proc, lin, enhanced, out_base, args.fmt, include_raw=False)
    print(f"[selftest] OK  device={dev.type}  method={method}  white={settings.white_nits:g} nits  -> {', '.join(written)}")
    return 0


def _cli_convert_video(argv) -> int:
    """Headless video conversion.

        NHC.py --convert-video INPUT.mp4 [--out OUTPUT.mp4] [--method punchy]
               [--codec h264|hevc10] [--quality high|balanced|compact] [--height 1080] [--fps 60] [--blur]
               [--color 0] [--edge 0]

    Without --out the result is written next to the source as INPUT_SDR.mp4 (never
    overwriting). Returns an exit code: 0 done, 2 unsupported input, 1 other failure.
    """
    parser = argparse.ArgumentParser(prog="NHC.py", add_help=True)
    parser.add_argument("--convert-video", dest="input", metavar="INPUT", required=True)
    parser.add_argument("--out", dest="out", default=None, help="output file (default: INPUT_SDR.mp4)")
    parser.add_argument("--method", dest="method", default=DEFAULT_RENDER_METHOD,
                        choices=sorted(SUPPORTED_TONE_MAPS | {"auto"}),
                        help="look or operator (default: faithful; 'auto' picks one operator for the whole video)")
    _add_target(parser)
    parser.add_argument("--codec", default="h264", choices=["h264", "hevc10"],
                        help="h264 plays everywhere (default); hevc10 is HEVC in ten bits, for finer gradients, and needs an "
                             "NVIDIA card to write it and a player that reads it")
    parser.add_argument("--quality", default="high", choices=["high", "balanced", "compact"])
    parser.add_argument("--height", type=int, default=None, help="scale down to this height, e.g. 1080")
    parser.add_argument("--fps", type=float, default=None,
                        help="write at most this many frames per second, e.g. 60 (frames are dropped, never invented)")
    parser.add_argument("--blur", action="store_true",
                        help="with --fps: motion blur, each frame holding the light of the frames it replaces")
    parser.add_argument("--color", type=float, default=0.0, help="AI Color (3D LUT) strength 0-100")
    parser.add_argument("--edge", type=float, default=0.0,
                        help="Sharpness 0-100 (default 0: with it or --color the analysis is about twice as long)")
    args = parser.parse_args(argv)
    configure_runtime()

    from .video.job import VideoSettings, convert_video, default_output_path
    from .video.reader import UnsupportedVideo

    dev = DeviceManager().get_device()
    out = args.out or default_output_path(args.input)
    settings = VideoSettings(
        render=RenderSettings(method=None if args.method == "auto" else args.method,
                              color_strength=args.color, edge_strength=args.edge,
                              white_nits=_export_white(args)),
        quality=args.quality, out_height=args.height, frame_rate=args.fps, motion_blur=args.blur,
        video_format=args.codec)
    last = {"stage": None, "tenth": -1}

    def progress(stage, done, total):
        tenth = done * 10 // total if total else done // 300
        if stage != last["stage"] or tenth != last["tenth"]:
            last.update(stage=stage, tenth=tenth)
            print(f"[video] {stage}: {done}/{total or '?'}", flush=True)

    try:
        report = convert_video(args.input, out, settings, dev, progress=progress)
    except UnsupportedVideo as exc:
        print(f"[video] {exc}")
        return 2
    except Exception as exc:
        print(f"[video] FAILED: {exc}")
        return 1
    megabytes = lambda n: f"{n / 1e6:.1f} MB"
    print(f"[video] OK  {report.frames} frames in {report.seconds:.1f} s ({report.fps:.1f} fps)  "
          f"method={report.method}  white={settings.render.white_nits:g} nits  encoder={report.encoder}  shots={len(report.cuts)}  "
          f"{megabytes(report.src_bytes)} -> {megabytes(report.dst_bytes)}  -> {report.dst}")
    return 0
