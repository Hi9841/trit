"""Regenerate Trit's bundled kernels: PTX with Clang 22.1.8, and machine code from it with ptxas 12.9.86.

ptxas is in NVIDIA's wheel nvidia-cuda-nvcc-cu12 12.9.86 (nvidia/cuda_nvcc/bin); --ptxas gives its path.
Without --ptxas only the PTX is written, and Trit uses the PTX until the machine code comes from it again.
Use --check to verify the bundles.
"""
import argparse
import subprocess
import tempfile
import zlib
from pathlib import Path

cuda = Path(__file__).resolve().parents[1] / "src/gpu/cuda"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true")
parser.add_argument("--ptxas")
args = parser.parse_args()
ptx = subprocess.check_output([
    "clang", "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_80",
    "-nocudainc", "-nocudalib", "-Xclang", "-target-feature", "-Xclang", "+ptx78",
    "-O3", "-S", "-o", "-", "-"
], input=(cuda / "kernels.cu").read_bytes()).replace(b"\r\n", b"\n")
bundle = cuda / "kernels.ptx.z"
source = zlib.adler32(ptx).to_bytes(4, "big")
code = [(arch, cuda / f"kernels.{arch}.z") for arch in ("sm_80", "sm_120")]
if args.check:
    if zlib.decompress(bundle.read_bytes()) != ptx:
        raise SystemExit("Stale PTX. Run python tools/cuda_ptx.py with Clang 22.1.8")
    for _, path in code:
        if path.read_bytes()[:4] != source:
            raise SystemExit(f"Stale {path.name}. Run python tools/cuda_ptx.py --ptxas <path>")
else:
    bundle.write_bytes(zlib.compress(ptx, 9))
    for arch, path in code if args.ptxas else []:
        with tempfile.TemporaryDirectory() as tmp:
            text, out = Path(tmp, "kernels.ptx"), Path(tmp, "kernels.cubin")
            text.write_bytes(ptx)
            subprocess.check_call([args.ptxas, "--gpu-name", arch, str(text), "-o", str(out)])
            path.write_bytes(source + zlib.compress(out.read_bytes(), 9))
