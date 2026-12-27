"""Build a Windows ZIP with the selected PyTorch distribution in an isolated staging folder."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("edition", choices=("cpu", "cuda"))
    args = parser.parse_args()
    import torch

    cpu = args.edition == "cpu"
    if cpu != (torch.version.cuda is None):
        parser.error(f"This interpreter has torch {torch.__version__}. Use the {args.edition} environment in BUILD.md.")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    suffix = "-cpu" if cpu else ""
    name = f"HDR_Blaster_v{project['version']}{suffix}-portable.zip"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build, prefix=args.edition + "-") as folder:
        stage = Path(folder)
        env = dict(os.environ, HDR_BLASTER_ONEFILE="0", PYINSTALLER_CONFIG_DIR=str(stage / "config"))
        # PyInstaller looks for the Visual C++ runtime along PATH: another program's folder there
        # (a Java's, once) gives its own, older than the one PyTorch and Qt were built for.
        system = Path(os.environ["SystemRoot"])
        env["PATH"] = os.pathsep.join(map(str, (system / "System32", system)))
        subprocess.run([sys.executable, "-m", "PyInstaller", "NHC.spec", "--log-level", "WARN",
                        "--distpath", str(stage), "--workpath", str(stage / "work")],
                       check=True, cwd=ROOT, env=env)
        bundle = stage / "HDR_Blaster"
        libraries = {path.name.lower() for path in bundle.rglob("*.dll")}
        if "torch_cpu.dll" not in libraries or ("torch_cuda.dll" in libraries) == cpu:
            raise RuntimeError("Bundled Torch libraries do not match the requested edition")
        if cpu and any(lib.startswith(("cudnn", "cublas", "cudart", "nvrtc")) for lib in libraries):
            raise RuntimeError("Unexpected CUDA dependencies in the CPU package")
        archive = stage / name
        prefix = "HDR_Blaster_CPU" if cpu else "HDR_Blaster"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
            for path in sorted(bundle.rglob("*")):
                if path.is_file():
                    output.write(path, Path(prefix) / path.relative_to(bundle))
        with ZipFile(archive) as check:
            if f"{prefix}/HDR_Blaster.exe" not in check.namelist() or check.testzip() is not None:
                raise RuntimeError("Incomplete portable ZIP")
        archive.replace(dist / name)
        print(f"{dist / name}  {(dist / name).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
