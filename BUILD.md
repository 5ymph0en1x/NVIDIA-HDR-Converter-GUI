# Building the Windows portables

HDR Blaster ships as a **self-contained folder**: `HDR_Blaster.exe` (the Qt window, photos and
videos) and, next to it, `_internal`, the libraries it loads. Both editions bundle Python,
PyTorch, Qt, the colour models and FFmpeg. The CUDA edition uses the NVIDIA driver.
The CPU edition uses software decoding and libx264, and does not write HEVC. Keep the
executable and its folder together.

### Measured downloads for 3.4.0

| Archive | ZIP | Extracted files |
|---|---:|---:|
| `HDR_Blaster_v3.4.0-cpu-portable.zip` | 224.2 MB | 590.7 MB |
| `HDR_Blaster_v3.4.0-portable.zip` | 1,759.1 MB | 2,634.1 MB |

These are decimal MB from the Windows builds of 2026-12-27. The CPU download is 87.3% smaller
than the CUDA download.

## Build and verify a release

Use the project's CUDA environment for the accelerated ZIP. Create a separate environment for
the CPU edition so that the installed Torch binaries always match the archive. From the project
root on Windows with Python 3.14 and uv installed, run the commands for the desired edition.

```powershell
# CUDA
uv sync --frozen
.venv\Scripts\python.exe tools\build_portable.py cuda

# CPU
uv venv --python 3.14 build\cpu-env
uv pip install --python build\cpu-env\Scripts\python.exe --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
uv pip install --python build\cpu-env\Scripts\python.exe -r requirements.txt pyinstaller pytest psutil
uv pip check --python build\cpu-env\Scripts\python.exe
build\cpu-env\Scripts\python.exe tools\build_portable.py cpu
```

Each invocation builds with only the Windows directories on PATH: PyInstaller takes the
Visual C++ runtime (`msvcp140.dll`, `vcruntime140.dll`) from the first folder there that has
one, and a Java installed on the machine once gave 14.40 to a PyTorch linked with 14.42 and a
Qt that ships 14.44. It builds in a fresh staging directory, checks the Torch DLLs, then verifies
the archive's CRCs before replacing the ZIP in `dist`. The CPU folder has its own name,
`HDR_Blaster_CPU`, so both editions can be unpacked in one place.
The only native imagecodecs extensions needed are the JPEG XR decoder, the TIFF LZW codec
and their shared support. Test both formats whenever changing the PyInstaller spec.

```powershell
.venv\Scripts\python.exe tests\check_portable.py dist\HDR_Blaster_v3.4.0-portable.zip samples\shot.jxr
build\cpu-env\Scripts\python.exe tests\check_portable.py dist\HDR_Blaster_v3.4.0-cpu-portable.zip samples\shot.jxr
```

Use a real capture in place of `shot.jxr`. The check extracts a local build in a temporary
directory, restricts PATH to Windows, compares the Sharing JPEG byte for byte with an explicit
203-nit export, reads the 16-bit TIFF and checks a generated HDR10 clip for H.264, timestamps
and audio payload size, then the same clip in HEVC 10-bit. For the CPU package it limits the
process to four logical processors, hides CUDA devices, requires software encoding and expects
HEVC to be refused with its message.

The CPU path queues at most two frames per input and output stage. Faithful uses the whole
frame for peak measurement and the logarithmic curve, then processes 128 rows of colour at
a time. On a synthetic 3840 × 2160 float RGB image with four logical processors, the measured
peak working set for the highlight operation including the Python runtime went from 1,106 MB
to 648 MB. This is a measurement of that operation in isolation.

To repeat the measurement, run `build\cpu-env\Scripts\python.exe tools\measure_cpu.py`.
It starts each path in a fresh process, measures its peak working set and compares the SHA-256
hashes of the float32 output pixels before quantisation. Peak memory depends on the system.

## Build an unpacked development folder

```powershell
# one-off: the build tools (the venv is uv-managed and has no pip)
uv pip install --python .venv\Scripts\python.exe pyinstaller psutil

# build
.venv\Scripts\python.exe -m PyInstaller NHC.spec --noconfirm
# -> dist\HDR_Blaster\HDR_Blaster.exe, and dist\HDR_Blaster\_internal

# the file to publish
.venv\Scripts\python.exe -c "import shutil; shutil.make_archive('dist/HDR_Blaster', 'zip', 'dist', 'HDR_Blaster')"
# -> dist\HDR_Blaster.zip
```

Run PyInstaller through this environment's Python (`python -m PyInstaller`), not through
`.venv\Scripts\pyinstaller.exe`: that launcher remembers the folder the environment was
created in. If the project was copied from elsewhere, it silently builds with the OTHER
environment, and the result lacks whatever was installed since (found the hard way: an
executable without PyAV, whose video conversion failed at start).

Self-test the result (headless, no window):

```powershell
dist\HDR_Blaster\HDR_Blaster.exe --convert "path\to\shot.jxr"             # writes shot_SDR.jpg, exits 0 on success
dist\HDR_Blaster\HDR_Blaster.exe --convert-video "path\to\recording.mp4"   # writes recording_SDR.mp4
```

Verified on 2026-11-27 (Python 3.14.2, torch 2.11.0+cu130, PyAV 19.0.2, PySide6 6.12.0, RTX 4090):
the folder is 2.68 GB (1.78 GB zipped); started without Python it converts a capture and a
796-frame 1440p recording with NVDEC and NVENC, and writes the same files, byte for byte, as
the source run by Python; its window is on screen in about a second and, started with a
capture, has its models loaded 3.2 s after the start and shows the picture. PyAV carries its
own FFmpeg libraries; PySide6 is collected by its PyInstaller hook. The window writes its log to
`%LOCALAPPDATA%\HDR Blaster\hdr_blaster.log`.

## Start-up time: a folder, and a window that does not wait

The program used to take 30 s to show its window. Measured on the machine above, two causes:

| | one file, before | folder, now |
|---|---|---|
| unpacking 2.6 GB of libraries to `%TEMP%` | 22 s, at **every** launch | none |
| imports before the window | 8 s, PyTorch included (2.4 s of it from the source) | 0.8 s; PyTorch loads behind the window |
| **window on screen** | **30 s** | **0.8 to 0.9 s** (0.9 to 1.2 s with the processor half busy) |
| engine ready (a file can be shown) | 30 s | about 3 s |
| after closing | 25 s deleting the 2.6 GB | nothing |

- **A folder instead of one file.** A one-file executable is an archive that unpacks itself
  to the temporary folder each time it starts, and deletes it when it closes: 2.6 GB written
  and erased per launch. When the program does not close cleanly (killed, crash, power cut)
  the 2.6 GB stay there: fifteen such folders, 40 GB, were found on the development machine.
  The one-file build is still available, for whoever prefers a single file to a quick start:

  ```powershell
  $env:HDR_BLASTER_ONEFILE = "1"; .venv\Scripts\python.exe -m PyInstaller NHC.spec --noconfirm
  # -> dist\HDR_Blaster.exe (1.77 GB)
  ```

- **The window does not wait for PyTorch.** Nothing the window imports to build itself needs
  PyTorch any more; a thread imports the engine meanwhile, and the window's background thread
  waits for it before it computes anything (`hdr_blaster/ui/workers.py`). The results are the
  same files, byte for byte, as before.

  That thread must be one started by Python, not a slot of the window's `QThread`: PyTorch's
  bindings remember the Python thread state of the thread that imports them, and a slot runs
  under a state made for that one call. Imported there, PyTorch dies on the first model it
  loads (`Fatal Python error: _PyThreadState_Attach: non-NULL old thread state`).
  `tests/test_startup.py` starts the program in a fresh process, with and without a file, and
  checks who imported what.

The very first start after unzipping is slower (2.7 s measured): Windows reads and checks
the libraries once.

## Intelligent CUDA bundling (the interesting part)

A naïve PyInstaller build of a PyTorch app drags in **~2.56 GB** of CUDA DLLs from
`torch\lib`. We cut **~336 MB** of that — verified, not guessed.

Two different mechanisms decide what can go:

- **Static PE imports must ship.** `torch_cuda.dll` *links against* `cufft64_12`,
  `cusolver64_12` and `cusparse64_12` (check its import table), so Windows must
  resolve them the moment `import torch` loads `torch\lib\*.dll` — even though the
  app never calls a single FFT/sparse/solver kernel. Dropping them raises
  `WinError 126 — Error loading "…\torch\lib\shm.dll" or one of its dependencies`
  on any machine without the CUDA Toolkit (`shm.dll` is simply the first DLL in
  torch's alphabetical load loop that pulls `torch_cuda.dll` in).
- **Lazily-loaded DLLs may go.** DLLs that appear in *no* import table are only
  loaded on first use; those this pipeline never triggers can be dropped.

The drop set was validated empirically by a probe (it moves candidate DLLs out of
`torch\lib` and re-runs the entire pipeline in a fresh process) — and, crucially, it
runs that test with the CUDA Toolkit **scrubbed from PATH**. A dev machine
silently resolves missing DLLs out of `C:\Program Files\NVIDIA GPU Computing
Toolkit\...\bin`, which is exactly how the original ~871 MB trim passed every local
test yet crashed with the `shm.dll` error on end-user machines. (The driver's
`nvcuda.dll` lives in System32, so the GPU still works in the scrubbed test.)
The verified drop set, applied in `NHC.spec`:

| Dropped (in no import table, never triggered) | Size |
|---|---|
| `cufftw64_12` (FFTW-compat shim) | 0.2 MB |
| `cusolverMg64_12` (multi-GPU solvers) | 91 MB |
| `curand64_10` (RNG) | 56 MB |
| `cudnn_adv64_9` (cuDNN RNN/attention) | 102 MB |
| `nvrtc64_130_0.alt` (alternate NVRTC) | 87 MB |
| **Total** | **~336 MB** |

**Kept**: everything on a static-import path — `cublas`, `cublasLt`, the core cuDNN
sub-libraries (`ops`, `cnn`, `engines_precompiled`, `engines_runtime_compiled`,
`heuristic`, `graph`, dispatcher), `cudart`, `nvrtc` (+builtins), `nvJitLink`,
`cupti`+`nvperf_host` (static imports of `torch_cpu`), **`cufft64_12` /
`cusolver64_12` / `cusparse64_12` (static imports of `torch_cuda`)**, plus
`torch_cuda` / `torch_cpu` / `c10`.

> Validate the drop set again after any PyTorch/CUDA upgrade — the safe set can change.
> To validate a built exe the way an end user will run it: strip CUDA/NVIDIA
> entries from `PATH`, unset `CUDA_PATH*`, then run `--selftest`.

## The fused stages need the card's compiler

A video frame is computed by a few operations compiled for the card at the first frame
(`hdr_blaster/video/fused.py`, through PyTorch's `jiterator`). That needs NVRTC, which is
among the libraries kept in the bundle (`nvrtc64_130_0.dll` and its builtins; only the
`.alt` copy is dropped). Compiled operations are kept by PyTorch in `%TEMP%\torch\kernels`
(a few hundred kB). Without NVRTC, or if a stage does not give the bits of the plain one,
the plain stages are used and the log says so: slower, the same pictures.

## Two encoders, and pictures left on the card

With NVENC a video is encoded in segments of 250 pictures by two encoders taking turns
(`hdr_blaster/video/writer.py`): on a card with two encoder chips both work, and the file is
the same whether they do or not. When one frame in three is written, or fewer (a lower frame
rate), the pictures are handed to the encoder on the card, through PyTorch's own context
of the card (`VideoFrame.from_dlpack`); the encoder gives the same packets as through main
memory, which is checked on each machine, for each size, before it is relied on. Only
sizes whose width is a multiple of 32 and height a multiple of 8 go that way: the encoder
misreads unaligned card memory and can leave the card in error for the whole program.

## HEVC 10-bit

`--codec hevc10`, or **Video format** in the window, writes HEVC Main 10 with `hevc_nvenc`
(`hdr_blaster/video/writer.py`, `_ENCODERS`): the same segments, ceilings and colours as H.264,
planes of ten bits, and the stream named `hvc1`, which Apple's players ask for. Three things to know:

- There is no software way. The libx265 that comes with PyAV 19.0.2 is built without its assembly
  code (`[noasm]`) and makes 3 to 5 pictures a second in 1440p. Look again when PyAV changes.
- `hevc_nvenc` drops an option whose name it does not know, without a word: `spatial_aq` is one,
  `spatial-aq` is the right one. `tests/test_video_io.py` holds the names.
- Whether the card writes it is found out by opening the encoder, which stops the whole program
  for some 0.2 s: the window asks with the first video or the settings panel, never at launch.

## One reading of the file, or two

On a card a video is decoded once: its frames stay in the card's memory while the ones that
follow are measured (`hdr_blaster/video/job.py`, `_in_one_pass`), a second and a half of
them. At 1440p and 120 frames a second that takes 2 GB more than two passes. It goes back to
two passes, which write the same file, when the card has not that much free, when it runs
out on the way, and for Adaptive; the log says "in two passes" and why. Decoded frames reach
PyTorch without leaving the card when the first one has the values the processor gives,
which is checked for each file.

## Bundled assets

`NHC.spec` bundles, and the app reads them from `sys._MEIPASS` (the `_internal` folder) when frozen:
`models\3dlut\sRGB\*` (3D LUT weights), `training\model.py` + `training\checkpoints\
latest.pth` (neural tone mapper), and the icon (`hdr_blaster\ui\icon.ico`, made from `app.ico`
by `tools\make_icon.py`). The heavy `training\datasets\` and
`training\venv\` are **not** bundled.

`rt_hook_nhc.py` runs before the app: it keeps `stdout`/`stderr` valid under
`--noconsole` (redirecting to `nhc_console.log` next to the exe) and makes the bundled
`torch\lib` discoverable.

## Earlier CUDA size measurements (November 2026)

| | |
|---|---|
| `torch\lib` CUDA DLLs, naïve | ~2.56 GB |
| dropped (verified unused) | ~336 MB |
| **`dist\HDR_Blaster`** (folder, GPU) | **2.68 GB** |
| **`dist\HDR_Blaster.zip`** | **1.78 GB** |
| `HDR_Blaster.exe` as one file (`HDR_BLASTER_ONEFILE=1`) | ~1.77 GB |
| the one-file build *without* the trim (est.) | ~2.06 GB → **‑22 %** |

The trim was verified on Python 3.14.2 / torch 2.11.0+cu130 / RTX 4090, **with the CUDA
Toolkit scrubbed from the environment** (clean end-user machine simulation), on the one-file
build of 2026-11-25: it self-tests green (`--selftest` converts a JXR on CUDA) and the windowed
GUI initializes on CUDA and reaches its main event loop. For 3.4.0, `tests/check_portable.py`
also exercised the extracted folder builds with only Windows directories on PATH.
