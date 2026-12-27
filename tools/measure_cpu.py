"""Compare the two Faithful CPU paths on a 4K frame in isolated Windows processes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def measure(strips):
    import psutil

    process = psutil.Process()
    cores = process.cpu_affinity()[:4]
    process.cpu_affinity(cores)
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from hdr_blaster.engine.renderings import faithful_highlights

    torch.set_num_threads(len(cores))
    torch.manual_seed(7)
    frame = torch.rand(1, 3, 2160, 3840) * 3
    peak = torch.tensor(3.0)
    # Training keeps the whole plane. Inference uses strips on this same input.
    with torch.inference_mode(strips):
        result = faithful_highlights(frame, peak)
    peak_bytes = process.memory_info().peak_wset
    return {"cores": len(cores), "peak": peak_bytes,
            "sha256": hashlib.sha256(result.numpy()).hexdigest()}


def main():
    if sys.platform != "win32":
        sys.exit("This measurement uses the Windows process peak working set.")
    if sys.argv[1:] in (["full"], ["strips"]):
        print(json.dumps(measure(sys.argv[1] == "strips")))
        return
    runs = []
    for mode in ("full", "strips"):
        output = subprocess.check_output([sys.executable, "-B", __file__, mode], text=True)
        run = json.loads(output)
        print(f"{mode:6s}  {run['cores']} logical processors  peak {run['peak'] / 1e6:,.1f} MB")
        runs.append(run)
    if runs[0]["sha256"] != runs[1]["sha256"]:
        sys.exit("The output pixels differ.")
    print("Identical float32 pixels, SHA-256", runs[0]["sha256"])


if __name__ == "__main__":
    main()
