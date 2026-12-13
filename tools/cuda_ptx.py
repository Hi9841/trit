"""Regenerate Trit's bundled PTX with Clang 22.1.8. Use --check to verify it."""
import argparse
import subprocess
import zlib
from pathlib import Path

cuda = Path(__file__).resolve().parents[1] / "src/gpu/cuda"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
ptx = subprocess.check_output([
    "clang", "-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_80",
    "-nocudainc", "-nocudalib", "-Xclang", "-target-feature", "-Xclang", "+ptx78",
    "-O3", "-S", "-o", "-", "-"
], input=(cuda / "kernels.cu").read_bytes()).replace(b"\r\n", b"\n")
bundle = cuda / "kernels.ptx.z"
if args.check:
    if zlib.decompress(bundle.read_bytes()) != ptx:
        raise SystemExit("Stale PTX. Run python tools/cuda_ptx.py with Clang 22.1.8")
else:
    bundle.write_bytes(zlib.compress(ptx, 9))
