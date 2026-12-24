"""Regenerate Trit's bundled signed SM 6.4 DXIL (`src/gpu/dxil.pack.z`).

Requires Windows Kits `dxc.exe` and `dxil.dll` side by side (no Microsoft DLL
is shipped with Trit; only Trit's own WGSL shaders compiled to signed DXIL).
Run with `--check` to verify the bundle matches the current shaders and crate
versions without invoking DXC.
"""

import argparse
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "src/gpu/dxil.pack.z"
MAGIC = b"TRITDX01"


def lock_version(crate: str) -> str:
    text = (ROOT / "Cargo.lock").read_text(encoding="utf-8")
    m = re.search(rf'name = "{re.escape(crate)}"\r?\nversion = "([^"]+)"', text)
    if not m:
        raise SystemExit(f"missing {crate} version in Cargo.lock")
    return m.group(1)


def slice_between(rel_path: str, start: str, end: str) -> bytes:
    """Slice of a Rust source file normalized to LF."""
    text = (ROOT / rel_path).read_text(encoding="utf-8").replace("\r\n", "\n")
    s = text.index(start)
    e = text.index(end, s)
    return text[s:e].encode("utf-8")


def manifest_hash() -> bytes:
    """SHA-256 over all WGSL shaders, every Rust shader builder, and wgpu/naga versions."""
    h = hashlib.sha256()
    h.update(b"trit-dxil-manifest-v2\0")
    h.update(lock_version("wgpu").encode("utf-8") + b"\0")
    h.update(lock_version("naga").encode("utf-8") + b"\0")
    h.update(b"sm64\0")
    for path in sorted((ROOT / "src/gpu").rglob("*.wgsl")):
        rel = path.relative_to(ROOT).as_posix().encode("utf-8")
        data = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(rel + b"\0" + str(len(data)).encode("utf-8") + b"\0" + data + b"\0")
    for rel_path, start, end in (
        ("src/gpu/mod.rs", "enum GemmFmt {", "fn gelu_pipeline("),
        ("src/gpu/mod.rs", "fn written_out(", "pub(super) fn shader_source("),
        ("src/gpu/mod.rs", "pub(super) fn shader_source(", "fn bind_group("),
        ("src/gpu/cohere_v2.rs", "fn shader_specs(", "fn build("),
        ("src/gpu/int8_dot.rs", "pub(super) struct Tile {", "pub(super) fn accelerated("),
    ):
        try:
            chunk = slice_between(rel_path, start, end)
        except ValueError as err:
            raise SystemExit(f"dxil_pack manifest slice missing in {rel_path}: {err}")
        h.update(rel_path.encode("utf-8") + b"\0" + str(len(chunk)).encode("utf-8") + b"\0" + chunk + b"\0")
    return h.digest()


def find_dxc() -> Path:
    env_dxc = os.environ.get("DXC")
    if env_dxc and Path(env_dxc).is_file():
        return Path(env_dxc)
    kits = Path(r"C:\Program Files (x86)\Windows Kits\10\bin")
    if kits.is_dir():
        found = sorted(kits.glob("10.*/x64/dxc.exe"), reverse=True)
        for cand in found:
            if (cand.parent / "dxil.dll").is_file():
                return cand
    raise SystemExit("dxc.exe with companion dxil.dll not found; install Windows 10/11 SDK or set DXC")


def check_bundle() -> None:
    if not BUNDLE.is_file():
        raise SystemExit(f"missing {BUNDLE}; run python tools/dxil_pack.py")
    raw = zlib.decompress(BUNDLE.read_bytes())
    if len(raw) < 44 or raw[:8] != MAGIC:
        raise SystemExit("invalid TRITDX01 header in src/gpu/dxil.pack.z")
    want = manifest_hash()
    got = raw[8:40]
    if got != want:
        raise SystemExit(
            "stale src/gpu/dxil.pack.z: WGSL shaders, templates, or wgpu/naga changed. "
            "Run `python tools/dxil_pack.py` on Windows with the Windows SDK."
        )
    count = struct.unpack_from("<I", raw, 40)[0]
    pos = 44
    for i in range(count):
        if pos + 48 > len(raw):
            raise SystemExit(f"truncated entry header at index {i}")
        size = struct.unpack_from("<I", raw, pos + 44)[0]
        pos += 48
        if pos + size > len(raw):
            raise SystemExit(f"truncated DXIL blob at index {i}")
        blob = raw[pos:pos + size]
        pos += size
        if len(blob) < 20 or blob[:4] != b"DXBC" or blob[4:20] == b"\0" * 16:
            raise SystemExit(f"unsigned or invalid DXIL container at index {i}")
    if pos != len(raw):
        raise SystemExit("trailing bytes in src/gpu/dxil.pack.z")


def build_bundle(use_prebuilt: bool = False) -> None:
    dxc = find_dxc()
    dxil_dll = dxc.parent / "dxil.dll"
    if not dxil_dll.is_file():
        raise SystemExit(f"missing {dxil_dll} next to {dxc}; refusing to emit unsigned DXIL")
    ver = subprocess.check_output([str(dxc), "--version"], text=True).strip()
    print(f"Using {dxc} ({ver})")
    with tempfile.TemporaryDirectory(prefix="trit-dxil-") as tmp:
        tmp_path = Path(tmp)
        hlsl_dir = tmp_path / "hlsl"
        hlsl_dir.mkdir()
        exe = ROOT / "target/release/examples/dxil_pack.exe"
        cmd = (
            [str(exe), str(hlsl_dir)]
            if use_prebuilt and exe.is_file()
            else ["cargo", "run", "--release", "--features", "dxil-gen", "--example", "dxil_pack", "--", str(hlsl_dir)]
        )
        subprocess.run(cmd, cwd=ROOT, check=True)
        manifest = (hlsl_dir / "manifest.tsv").read_text(encoding="utf-8").splitlines()
        out = bytearray()
        out.extend(MAGIC)
        out.extend(manifest_hash())
        out.extend(struct.pack("<I", len(manifest)))
        total_raw = 0
        for idx, line in enumerate(manifest):
            key_hex, hlsl_entry, is_f16, wx, wy, wz, hlsl_name = line.split("\t")
            src = hlsl_dir / hlsl_name
            dst = tmp_path / f"{idx}.dxil"
            args = [
                str(dxc), "-E", hlsl_entry, "-T", "cs_6_4", "-HV", "2018",
                "-no-warnings", "-Ges",
            ]
            if is_f16 == "1":
                args.append("-enable-16bit-types")
            args.extend(["-Fo", str(dst), str(src)])
            proc = subprocess.run(args, capture_output=True, text=True)
            if proc.returncode != 0:
                raise SystemExit(f"DXC failed on {hlsl_name} ({hlsl_entry}):\n{proc.stderr}\n{proc.stdout}")
            if "not be signed" in proc.stderr.lower() or "not be signed" in proc.stdout.lower():
                raise SystemExit(f"DXC emitted unsigned DXIL for {hlsl_name}: {proc.stderr}")
            blob = dst.read_bytes()
            if len(blob) < 20 or blob[:4] != b"DXBC" or blob[4:20] == b"\0" * 16:
                raise SystemExit(f"DXC produced invalid/unsigned DXIL for {hlsl_name}")
            total_raw += len(blob)
            out.extend(bytes.fromhex(key_hex))
            out.extend(struct.pack("<IIII", int(wx), int(wy), int(wz), len(blob)))
            out.extend(blob)
        compressed = zlib.compress(bytes(out), 9)
        BUNDLE.write_bytes(compressed)
        print(f"Wrote {BUNDLE}: {len(manifest)} signed SM 6.4 shaders, {total_raw:,} B raw -> {len(compressed):,} B zlib")


def pack_keys() -> dict[str, str]:
    raw = zlib.decompress(BUNDLE.read_bytes())
    if len(raw) < 44 or raw[:8] != MAGIC:
        raise SystemExit("invalid TRITDX01 header in src/gpu/dxil.pack.z")
    count = struct.unpack_from("<I", raw, 40)[0]
    pos = 44
    keys = {}
    for i in range(count):
        if pos + 48 > len(raw):
            raise SystemExit(f"truncated entry header at index {i}")
        key_hex = raw[pos:pos + 32].hex()
        size = struct.unpack_from("<I", raw, pos + 44)[0]
        pos += 48
        if pos + size > len(raw):
            raise SystemExit(f"truncated DXIL blob at index {i}")
        blob = raw[pos:pos + size]
        pos += size
        if len(blob) < 20 or blob[:4] != b"DXBC" or blob[4:20] == b"\0" * 16:
            raise SystemExit(f"unsigned or invalid DXIL container at index {i}")
        keys[key_hex] = f"entry#{i}"
    if pos != len(raw):
        raise SystemExit("trailing bytes in src/gpu/dxil.pack.z")
    return keys


def check_keys(use_prebuilt: bool = False) -> None:
    """Bidirectional CI check (no GPU needed): catalog keys == pack keys."""
    if not BUNDLE.is_file():
        raise SystemExit(f"missing {BUNDLE}; run python tools/dxil_pack.py")
    have = set(pack_keys())
    exe = ROOT / "target/release/examples/dxil_pack.exe"
    cmd = (
        [str(exe), "--keys"]
        if use_prebuilt and exe.is_file()
        else ["cargo", "run", "--release", "--features", "dxil-gen", "--example", "dxil_pack", "--", "--keys"]
    )
    out = subprocess.check_output(cmd, cwd=ROOT, text=True)
    want = {}
    for line in out.splitlines():
        key_hex, entry = line.split("\t", 1)
        want[key_hex] = entry
    missing = sorted(f"{want[k]} ({k[:12]})" for k in set(want) - have)
    unused = sorted(k[:12] for k in have - set(want))
    if missing or unused:
        raise SystemExit(f"DXIL pack key mismatch: missing={missing} unused={unused}")
    print(f"OK: {len(want)} catalog keys match src/gpu/dxil.pack.z in both directions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-keys", action="store_true")
    parser.add_argument("--prebuilt", action="store_true")
    args = parser.parse_args()
    if args.check:
        check_bundle()
    elif args.check_keys:
        check_keys(use_prebuilt=args.prebuilt)
    else:
        build_bundle(use_prebuilt=args.prebuilt)


if __name__ == "__main__":
    main()
