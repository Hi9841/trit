"""Validate three complete rounds per device and export their measurements."""
import argparse
import hashlib
import json
import subprocess
from math import ceil, isfinite
from pathlib import Path
from statistics import median

RELEASES = {
    # A release, or "main " and a commit for a build that is not released.
    "Trit": ("Hi9841/trit", "main d27f56a"),
    "whisper.cpp": ("ggml-org/whisper.cpp", "1.9.6"),
    "faster-whisper": ("SYSTRAN/faster-whisper", "1.2.1"),
    "sherpa-onnx": ("k2-fsa/sherpa-onnx", "2.0.4"),
    "ONNX Runtime": ("microsoft/onnxruntime", "1.32.0"),
    "parakeet.cpp": ("mudler/parakeet.cpp", "0.6.1"),
    "audio.cpp": ("0xShug0/audio.cpp", "0.9.9"),
    "transcribe.cpp": ("handy-computer/transcribe.cpp", "0.6.0"),
}
COUNTS = {"clean": 200, "other": 200, "tech": 40, "tts16": 16}


def source(repo, version):
    """The page of a release, or of the commit of a build from main."""
    kind, commit = ("commit", version.removeprefix("main ")) if version.startswith("main ") else ("releases/tag", f"v{version}")
    return f"https://github.com/{repo}/{kind}/{commit}"


def counts(every):
    """Clips per set when a run takes each `every`-th clip."""
    return {k: ceil(n / every) for k, n in COUNTS.items()}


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


def report(folders, engines, device, references, every=lambda name: 1, trit=RELEASES["Trit"][1]):
    """The three rounds of `engines`. A later folder replaces the runs of an engine in an earlier one.

    `every(name)` is 5 for an engine that ran on each fifth clip, and `trit` the version of Trit.
    """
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
    records, first, corpora = {}, {}, {}
    for n in range(1, 4):
        rows = []
        row_roots = []
        for folder in folders:
            root = folder / str(n)
            new = [r for r in lines(root / "results.jsonl") if r["engine"] in engines]
            replaced = {r["engine"] for r in new}
            kept = [(r, old) for r, old in zip(rows, row_roots) if r["engine"] not in replaced]
            rows = [r for r, _ in kept] + new
            row_roots = [old for _, old in kept] + [root] * len(new)
        if sorted(r["engine"] for r in rows) != sorted(engines):
            raise ValueError(f"Incomplete or duplicate results in round {n}")
        for r, root in zip(rows, row_roots):
            key, name = r["engine"], r["runtime"].removesuffix(" (CTranslate2)")
            if r["device"] != device:
                raise ValueError(f"Expected {device}")
            clips = lines(root / f"{key}.transcripts.jsonl")
            refs = {(c["set"], c["clip"]): c["ref"] for c in clips}
            step = every(key)
            if step == 1 and not references:
                references.update(refs)
            known = refs == references if step == 1 else all(references.get(k) == v for k, v in refs.items())
            if not known or len(refs) != len(clips):
                raise ValueError(f"Reference mismatch or duplicate clip in {key}")
            sets = {s["set"]: s for s in r["sets"]}
            if {k: s["clips"] for k, s in sets.items()} != counts(step) or len(r["sets"]) != len(COUNTS):
                raise ValueError("Unexpected clip sets")
            totals = {k: round(sum(s[k] for s in sets.values()), 3)
                      for k in ("clips", "errors", "words", "audio_s", "busy_s")}
            sets["all"] = totals
            corpus = {k: {f: s[f] for f in ("clips", "words", "audio_s")} for k, s in sets.items()}
            if corpora.setdefault(step, corpus) != corpus:
                raise ValueError("Corpus totals changed")
            repo, version = RELEASES[name]
            version = trit if name == "Trit" else version
            info = dict(runtime=name, version=version, device=device, url=source(repo, version),
                        model=r["model_name"], precision=r["precision"], every=step)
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
    return dict(packages=packages, corpus=corpora.get(1), sampled=corpora, runs=list(records.values()))


def verify_native(files):
    # These release binaries have no public API for their package version.
    for build, digest in [
        ("alib", "1a6b4c620c5b635c9352015d24ef9bbbea62f6fdb039fdbaaf1fc4bf5093861a"),
        ("acuda", "46fd83fc0ec5686ec0c1719f10a2f7f1020c3e79aaad067fb89311d23f19760d"),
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
    # A build from main has the version of the release before it.
    if not RELEASES["Trit"][1].startswith("main ") and trit.version() != RELEASES["Trit"][1]:
        raise ValueError("Unexpected Trit library version")


def merge(cpu, gpu):
    """One dataset from the CPU and CUDA reports."""
    if gpu["corpus"] != cpu["corpus"] or gpu["packages"] != cpu["packages"]:
        raise ValueError("CPU and CUDA used different inputs or packages")
    sampled = {str(step): corpus for step, corpus in {**cpu["sampled"], **gpu["sampled"]}.items() if step > 1}
    return dict(packages=cpu["packages"], corpus=cpu["corpus"], sampled=sampled, runs=cpu["runs"] + gpu["runs"],
                host=dict(os="Windows 11", cpu="Ryzen 9 7950X3D", cuda="GeForce RTX 4090"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    from comparison import CUDA, ENGINES, EVERY, FILES, PRIORITY, SAMPLED

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", help="Comma-separated CPU round folders; a later one replaces the runs of an earlier one")
    parser.add_argument("cuda", help="The same for CUDA")
    parser.add_argument("output", type=Path)
    parser.add_argument("--versions", action="store_true",
                        help="Compare Trit versions: `cpu` and `cuda` are lists of VERSION=FOLDER")
    args = parser.parse_args()
    on_cpu = lambda name: EVERY if name in SAMPLED else 1
    refs = {}
    if args.versions:
        runs = []
        for cpu, cuda in zip(args.cpu.split(","), args.cuda.split(","), strict=True):
            (version, cpu), (same, cuda) = cpu.split("="), cuda.split("=")
            if version != same:
                raise ValueError("Give the versions in the same order for CPU and CUDA")
            data = merge(report([Path(cpu)], PRIORITY, "cpu", refs, on_cpu, version),
                         report([Path(cuda)], PRIORITY, "cuda", refs, trit=version))
            runs += data["runs"]
        write(args.output, {**data, "runs": runs})
    else:
        verify_native(FILES)
        folders = lambda text: [Path(p) for p in text.split(",")]
        write(args.output, merge(report(folders(args.cpu), ENGINES, "cpu", refs, on_cpu),
                                 report(folders(args.cuda), CUDA, "cuda", refs)))
