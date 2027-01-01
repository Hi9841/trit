"""Run TLC on the models of Trit's threads and locks.

usage: TLA2TOOLS=<path of tla2tools.jar> python verification/tla/check.py [model]

Each <Model>.cfg, and each <Model>_<part>.cfg, must have no error. Each
<Model>_bug_<mistake>.cfg has a mistake in it, and TLC must find the violation
that BUGS names. One line for each; exit 1 when one is not as expected.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

VERSION = "1.8.0"
SHA256 = "31fe0a81bb10c68f42b1a3fbfb9b3134122e866bfe6191869291b4d41a55191c"
URL = f"https://github.com/tlaplus/tlaplus/releases/download/v{VERSION}/tla2tools.jar"

# The property that each mistake breaks.
BUGS = {
    "Turn_bug_helper": "EndsOnItsOwn",
    "Turn_bug_panic": "AllEnd",
    "TeamJobs_bug_wake": "JobsEnd",
    "TeamBarrier_bug_wake": "AllLeave",
    "TeamBarrier_bug_plan": "SharesStay",
    "GpuLocks_bug_v0290": "NoCallWaitsForever",
    "GpuLocks_bug_reentrant": "NoCallWaitsForever",
    "GpuLocks_bug_frontend": "NoCallWaitsForever",
    "GpuWindow_bug_greedy": "OwnAudio",
    "GpuWindow_bug_lock": "OwnAudio",
    # Sharing a place can break either invariant first. Check each counterexample separately.
    "GpuWindow_bug_place": "OnlyErrorsLeave",
    "GpuWindow_bug_place_audio": "OwnAudio",
    "KernelSum_bug_place": "OwnSum",
    "KernelSteps_bug_gates": "OwnLayer",
    "KernelSteps_bug_left": "NobodyIsAhead",
    "WeightCache_bug_name": "MappedIsWhole",
    "WeightCache_bug_change": "TagIsTrue",
    "WeightCache_bug_seal": "SealIsTrue",
}


def tools():
    jar = os.environ.get("TLA2TOOLS")
    if not jar or not Path(jar).is_file():
        raise SystemExit(f"Set TLA2TOOLS to the path of tla2tools.jar {VERSION}. Get it from {URL} (sha256 {SHA256}).")
    found = hashlib.sha256(Path(jar).read_bytes()).hexdigest()
    if found != SHA256:
        raise SystemExit(f"{jar} is not tla2tools.jar {VERSION}: its sha256 is {found}, not {SHA256}")
    return str(Path(jar).resolve())


def run(jar, here, tmp, name):
    """What TLC says about one configuration: the violated property, "" for none, or its last error."""
    start = time.monotonic()
    result = subprocess.run(
        ["java", "-XX:+UseParallelGC", "-Xmx2g", "-cp", jar, "tlc2.TLC", "-workers", "2", "-noGenerateSpecTE",
         "-metadir", str(Path(tmp, name)), "-config", f"{name}.cfg", f"{name.split('_')[0]}.tla"],
        cwd=here, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = result.stdout
    violated = re.search(r"(?:Invariant|Temporal property|property) (\w+) (?:is|was) violated", out)
    if violated:
        verdict = violated[1]
    elif result.returncode == 0 and "Model checking completed. No error has been found." in out:
        verdict = ""
    else:
        errors = [line for line in (out + result.stderr).splitlines() if line.startswith(("Error", "***"))]
        verdict = "TLC failed: " + " ".join(errors[:3] or [f"exit {result.returncode}"])
    states = re.findall(r"([\d,]+) distinct states found", out)
    return verdict, states[-1] if states else "0", time.monotonic() - start


def main():
    here = Path(__file__).resolve().parent
    names = sorted(path.stem for path in here.glob("*.cfg"))
    bugs = {name for name in names if "_bug_" in name}
    if bugs != set(BUGS):
        raise SystemExit(f"BUGS and the files differ: {', '.join(sorted(bugs ^ set(BUGS)))}")
    names = [name for name in names if len(sys.argv) < 2 or name.split("_")[0] == sys.argv[1]]
    if not names:
        raise SystemExit(f"no model {sys.argv[1]}")
    jar, failed = tools(), 0
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as jobs:
        results = jobs.map(lambda name: run(jar, here, tmp, name), names)
        for name, (verdict, states, seconds) in zip(names, results):
            wanted = BUGS.get(name, "")
            failed += verdict != wanted
            said = f"found the violation of {verdict}" if verdict in BUGS.values() else verdict or "no error"
            if verdict != wanted:
                said += f", expected {f'a violation of {wanted}' if wanted else 'no error'}"
            print(f"{'ok  ' if verdict == wanted else 'FAIL'} {name}: {said} ({states} states, {seconds:.0f} s)", flush=True)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
