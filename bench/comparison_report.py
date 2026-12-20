"""Validate three complete rounds per device and export their measurements."""
import argparse
import hashlib
import json
import subprocess
from math import ceil, isfinite
from pathlib import Path
from statistics import median

RELEASES = {
    "Trit": ("Hi9841/trit", "0.27.4"),
    "whisper.cpp": ("ggml-org/whisper.cpp", "1.9.6"),
    "faster-whisper": ("SYSTRAN/faster-whisper", "1.2.1"),
    "sherpa-onnx": ("k2-fsa/sherpa-onnx", "2.0.4"),
    "ONNX Runtime": ("microsoft/onnxruntime", "1.32.0"),
    "parakeet.cpp": ("mudler/parakeet.cpp", "0.6.1"),
    "audio.cpp": ("0xShug0/audio.cpp", "0.9.8-mr3-acemusic"),
    "transcribe.cpp": ("handy-computer/transcribe.cpp", "0.6.0"),
}
COUNTS = {"clean": 200, "other": 200, "tech": 40, "tts16": 16}


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def summarize(row, clips):
    times = sorted(c["ms"] for c in clips)
    if not times or any(t <= 0 or not isfinite(t) for t in times):
        raise ValueError("Invalid latency")
    if sum(c["errors"] for c in clips) != row["errors"] or len(clips) != row["clips"]:
        raise ValueError("Transcript totals differ from the run summary")
    return dict(p50=round(median(times), 2), p95=times[ceil(.95 * len(times)) - 1],
                errors=row["errors"], wer=round(100 * row["errors"] / row["words"], 3),
                busy_s=row["busy_s"], speed=round(row["audio_s"] / row["busy_s"], 2),
                empty=sum(not c["hyp"].strip() for c in clips))


def report(folders, engines, device, references):
    if isinstance(folders, Path):
        folders = [folders]
    base_packages = None
    for folder in folders:
        packages = json.loads((folder / "versions.json").read_text())
        for name, expected in {"sherpa-onnx": "2.0.4", "onnxruntime": "1.32.0",
                               "faster-whisper": "1.2.1", "onnx-asr": "0.13.0",
                               "ctranslate2": "4.9.4", "whisper-normalizer": "0.1.12"}.items():
            if packages[name] != expected:
                raise ValueError(f"Check the version of {name}")
        if base_packages is None:
            base_packages = packages
        elif base_packages != packages:
            raise ValueError("Merged benchmark folders used different package versions")
    packages = base_packages
    records, first, corpus = {}, {}, {}
    for n in range(1, 4):
        rows = []
        row_roots = []
        for folder in folders:
            root = folder / str(n)
            for r in lines(root / "results.jsonl"):
                rows.append(r)
                row_roots.append(root)
        if sorted(r["engine"] for r in rows) != sorted(engines):
            raise ValueError(f"Incomplete or duplicate results in round {n}")
        for r, root in zip(rows, row_roots):
            key, name = r["engine"], r["runtime"].removesuffix(" (CTranslate2)")
            if r["device"] != device:
                raise ValueError(f"Expected {device}")
            clips = lines(root / f"{key}.transcripts.jsonl")
            refs = {(c["set"], c["clip"]): c["ref"] for c in clips}
            if not references:
                references.update(refs)
            if refs != references or len(refs) != len(clips):
                raise ValueError(f"Reference mismatch or duplicate clip in {key}")
            sets = {s["set"]: s for s in r["sets"]}
            if {k: s["clips"] for k, s in sets.items()} != COUNTS or len(r["sets"]) != len(COUNTS):
                raise ValueError("Unexpected clip sets")
            totals = {k: round(sum(s[k] for s in sets.values()), 3)
                      for k in ("clips", "errors", "words", "audio_s", "busy_s")}
            sets["all"] = totals
            counts = {k: {f: s[f] for f in ("clips", "words", "audio_s")} for k, s in sets.items()}
            corpus = corpus or counts
            if corpus != counts:
                raise ValueError("Corpus totals changed")
            repo, version = RELEASES[name]
            info = dict(runtime=name, version=version, device=device, url=f"https://github.com/{repo}/releases/tag/v{version}",
                        model=r["model_name"], precision=r["precision"])
            record = records.setdefault(key, dict(**info, rounds=[]))
            if any(record[k] != v for k, v in info.items()):
                raise ValueError(f"Configuration changed for {key}")
            text = {(c["set"], c["clip"]): c["hyp"] for c in clips}
            original = first.setdefault(key, text)
            measures = {}
            for k, s in sets.items():
                subset = [c for c in clips if k == "all" or c["set"] == k]
                measures[k] = summarize(s, subset)
                measures[k]["changed"] = sum(c["hyp"] != original[c["set"], c["clip"]] for c in subset)
            record["rounds"].append(dict(date=r["date"], peak=r["peak_mb"], load_s=r["load_s"],
                                         sets=measures))
    return dict(packages=packages, corpus=corpus, runs=list(records.values()))


def verify_native(files):
    # These release binaries have no public API for their package version.
    for build, digest in [
        ("alib", "85ebcf4203ff65477ba6c9377f35512050720354f46d7d77488010a9c7ba9571"),
        ("acuda", "f9af4402323ca374390a254324c8d4b2f51279fff8d4e21fc9ae69fa62984654"),
    ]:
        with (files / build / "libs/audiocpp.dll").open("rb") as dll:
            if hashlib.file_digest(dll, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected audio.cpp DLL in " + build)
    for sub, digest in [
        ("cpu/transcribe-native-windows-x86_64-cpu-vulkan", "5b6e946a852b995b1e2454c105bc418a5af30628e203d83e57ab4e6a55b852e7"),
        ("cuda/transcribe-native-windows-x86_64-cuda", "d9234957f00818c099453f0eb900de385fd12a236349ec602755703cbc82c50a"),
    ]:
        with (files / "cohere/tcpp" / sub / "transcribe.dll").open("rb") as dll:
            if hashlib.file_digest(dll, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected transcribe.cpp DLL in " + sub)
    for folder, runtime in [("parakeet", "parakeet.cpp"), ("whisper", "whisper.cpp")]:
        tag = subprocess.check_output(["git", "describe", "--tags", "--exact-match"],
                                      cwd=files / folder, text=True).strip()
        if tag != "v" + RELEASES[runtime][1]:
            raise ValueError(f"Unexpected {runtime} tag {tag}")
    import sys
    sys.path.insert(0, str(files.parents[1] / "bindings/python"))
    import trit
    if trit.version() != RELEASES["Trit"][1]:
        raise ValueError("Unexpected Trit library version")


if __name__ == "__main__":
    from comparison import CUDA, ENGINES, FILES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=str, help="One or more comma-separated CPU round folders")
    parser.add_argument("cuda", type=str, help="One or more comma-separated CUDA round folders")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cpu_folders = [Path(p) for p in args.cpu.split(",")]
    cuda_folders = [Path(p) for p in args.cuda.split(",")]
    verify_native(FILES)
    refs = {}
    data = report(cpu_folders, ENGINES, "cpu", refs)
    gpu = report(cuda_folders, CUDA, "cuda", refs)
    if gpu["corpus"] != data["corpus"] or gpu["packages"] != data["packages"]:
        raise ValueError("CPU and CUDA used different inputs or packages")
    data["runs"].extend(gpu["runs"])
    data["host"] = dict(os="Windows 11", cpu="Ryzen 9 7950X3D", cuda="GeForce RTX 4090")
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
