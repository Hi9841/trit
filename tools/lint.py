"""Repository rules that rustfmt and Clippy cannot check. CI runs this file.

usage: python tools/lint.py

- benchmark: both agent guides point to the rules and the model table matches timed Trit runs.
- word-list: speech to text ships no list of words (AGENTS.md).
- c-abi:     include/trit.h, the bindings, and the reference name the exports of ffi/src/lib.rs.
- doc-name:  a file or a code name in the guides exists in the repository.
- env-var:   the reference lists each environment variable that the library reads.
- spread:    the reference lists the families that use every core (FAMILIES).
- windows:   a family runs the windows of a recording through `turn::parts`, so other calls get the CPU.
- pause:     each token loop of the shared language model has a `turn::pass_text`, for the same reason.
- parameter: a Python `for` does not overwrite a parameter of its function.
- shader:    every WGSL shader is compiled by `pipeline` in src/gpu/mod.rs, with the checks off that made loads slow.
- product:   only src/gpu/product.rs picks the shader and the tile of a matrix product of a resident engine.
- scopes:    nothing waits for the CPU's team or compiles a shader between `push_scopes` and `pop_scopes`.
- cpu-load:  a model whose engine is on the GPU keeps its CPU weights in an `OnCpu`.
- proof:     the Lean proofs have the sizes of the shaders and of the code, and the formulas of Whisper's cache, and the
             TLA+ models of the threads the order of its steps. CI checks the proofs and the models.

It reads the files that git does not ignore, builds nothing, and exits 1 on a problem.
"""

import ast
import json
import re
import subprocess
import sys
from fnmatch import fnmatch
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "verification"))
from flash_geometry import geometry_checks  # noqa: E402
from int8_geometry import int8_checks  # noqa: E402
import extracted  # noqa: E402

GUIDES = ["AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md", "benchmarking.md", "README.md", "docs/reference.md", "site/README.md"]
REFERENCE = "docs/reference.md"
SOURCE = (".rs", ".py", ".h", ".cs", ".mjs", ".ts", ".toml", ".yml", ".wgsl", ".metal", ".cu", ".ps1", ".css", ".astro")
FILE = re.compile(r"[\w./*-]+(\.(rs|py|h|cs|mjs|ts|toml|yml|wgsl|metal|cu|ps1|css|md|json|jsonl|lean)|/|\w\*)")
NAME = re.compile(r"(?:\w+::)*(\w+)(?:\(.*)?")

# Names in the guides that belong to something outside this repository.
OUTSIDE = {
    # Files of a model folder, the script that Transformers ships, and an output file.
    "config.json", "generation_config.json", "tokenizer.json", "convert_nemo_to_hf.py", "result.json",
    # TDT's repository, the Hugging Face cache, and Windows PowerShell.
    "desktop/bench/engine-budget.json", "desktop/bench/dictionary_audit.py", "desktop/Cargo.toml", "WriteAllText",
    # Apple's frameworks and virtual GPU, and a key of the MMS configs.
    "CoreFoundation", "libSystem", "air64_v27", "is_uroman",
}


def tracked():
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, check=True, capture_output=True)
    return [name for name in out.stdout.decode("utf-8").split("\0") if name and (ROOT / name).is_file()]


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def word_lists(files):
    for name in files:
        if name.startswith("src/tts/") or not name.startswith(("src/", "ffi/")):
            continue
        if name.startswith("src/") and name.endswith((".txt", ".json", ".csv", ".tsv")):
            yield f"{name}: a text file in the speech-to-text engine, which decodes with the model alone"
        # src/gpu holds shader code, not words.
        if name.endswith(".rs") and not name.startswith("src/gpu/") and "include_str!" in read(name):
            yield f"{name}: `include_str!` outside src/tts and src/gpu; speech to text decodes with the model alone"


def c_abi(_files):
    exports = set(re.findall(r"no_mangle[^\n]*\n[^\n]*?fn (trit_\w+)", read("ffi/src/lib.rs")))
    header = set(re.findall(r"\b(trit_\w+)\(", read("include/trit.h")))
    for name in sorted(exports ^ header):
        yield f"include/trit.h: `{name}` is only in {'ffi/src/lib.rs' if name in exports else 'the header'}"
    for binding in ("bindings/python/trit.py", "bindings/csharp/Trit.cs", "bindings/node/trit.mjs"):
        for name in sorted(set(re.findall(r"\btrit_[a-z0-9_]+", read(binding))) - exports - {"trit_ffi"}):
            yield f"{binding}: `{name}` is not an export of ffi/src/lib.rs"
    for name in sorted(exports - set(re.findall(r"trit_\w+", read(REFERENCE)))):
        yield f"{REFERENCE}: the C ABI table has no `{name}`"


def doc_names(files):
    words = set()
    for name in files:
        if name.endswith(SOURCE) and name != "tools/lint.py":
            words.update(re.findall(r"\w+", read(name)))
    paths = ["/" + name for name in files]
    folders = {"/" + "/".join(name.split("/")[:i]) + "/" for name in files for i in range(1, name.count("/") + 1)}
    for guide in GUIDES:
        fenced = False
        for number, line in enumerate(read(guide).splitlines(), 1):
            fenced ^= line.lstrip().startswith("```")
            if fenced:
                if guide in ("benchmarking.md", "CONTRIBUTING.md"):
                    for path in re.findall(r"(?:bench|oploop|tools)/[\w./-]+\.(?:py|ps1)\b", line):
                        if path not in files:
                            yield f"{guide}:{number}: no file `{path}`"
                continue
            for span in re.findall(r"`([^`]+)`", line):
                for token in re.split(r"[\s,'\"|]+", span):
                    if token in OUTSIDE or token.startswith(("/", "dist/", "target/", "./target/", "models/", "http")):
                        continue
                    if FILE.fullmatch(token):
                        pattern = "*/" + token.removeprefix("./").removeprefix("../")
                        if not any(fnmatch(path, pattern) for path in (folders if token.endswith("/") else paths)):
                            yield f"{guide}:{number}: no file `{token}`"
                    elif token == span or "::" in token:
                        name = NAME.fullmatch(token)
                        if name and re.search(r"_|[a-z][A-Z]", name[1]) and name[1] not in words | OUTSIDE:
                            yield f"{guide}:{number}: no `{name[1]}` in the code"


def env_vars(files):
    used = set()
    for name in files:
        if name.startswith(("src/", "ffi/src/", "bindings/")) and name.endswith(SOURCE):
            used.update(re.findall(r'"((?:TRIT|WGPU)_[A-Z0-9_]+)"', read(name)))
    # Only the tests of the engine read these.
    used = {name for name in used if not name.startswith(("TRIT_TEST_", "TRIT_VERIFY_"))}
    rows = re.findall(r"^\| (`(?:TRIT|WGPU)_[^|]+)\|", read(REFERENCE), re.M)
    listed = set(re.findall(r"\w+", " ".join(rows)))
    for name in sorted(used - listed):
        yield f"{REFERENCE}: the environment variable table has no `{name}`"
    for name in sorted(listed - used):
        yield f"{REFERENCE}: no code reads `{name}`"


def spread(_files):
    rows = re.findall(r'row::<[^>]+>\("\w+", "([^"]+)"\)(.*?)(?=\brow::<|\n\];)', read("src/models/mod.rs"), re.S)
    wide = {name for name, calls in rows if ".all_cores()" in calls}
    listed = re.search(r"^\| All physical cores \| ([^|]+) \|", read(REFERENCE), re.M)
    listed = set(listed[1].split(", ")) if listed else set()
    if not wide:
        yield "src/models/mod.rs: found no `.all_cores()` row in FAMILIES; correct the pattern in tools/lint.py"
    elif wide != listed:
        yield f"{REFERENCE}: the row `All physical cores` must be: {', '.join(sorted(wide))}"


def windows(files):
    shared = re.compile(r"\b(speech_windows(_of)?|windowed|segments_of|turn::parts)\(")
    families = [name for name in files if name.startswith("src/models/families/") and "fn segments(" in read(name)]
    if not families:
        yield "src/models/families: found no `fn segments(`; correct the pattern in tools/lint.py"
    for name in families:
        if not shared.search(read(name)):
            yield (f"{name}: `segments` has its own loop over windows. Use `speech_windows`, `windowed`, or `turn::parts`: "
                   "a loop without a pause made short calls wait 6 s for a long recording of Cohere")


def token_loops(_files):
    name = "src/models/parts/causal_lm.rs"
    # A loop ends at the first line with its own indent.
    loops = re.finditer(r"^( +)(?:for|while|loop)\b[^\n]*\{\n(.*?)^\1\}", read(name).split("#[cfg(test)]\nmod tests")[0], re.M | re.S)
    decoders = [loop for loop in loops if re.search(r"\bout\.(push|extend\w*)\(", loop[2]) and re.search(r"\b(forward\w*|step\w*)\(", loop[2])]
    if len(decoders) < 3:
        yield f"{name}: found fewer than 3 token loops; correct the pattern in tools/lint.py"
    for loop in decoders:
        if "turn::pass_text()" not in loop[2]:
            line = read(name)[:loop.start()].count("\n") + 1
            yield (f"{name}:{line}: call `turn::pass_text()` in this token loop: "
                   "without it, one call of Voxtral Realtime kept every other call from the CPU for a window of 60 s")


def parameters(files):
    scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)

    def loops(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, scopes):
                continue
            if isinstance(child, (ast.For, ast.AsyncFor)):
                yield child
            yield from loops(child)

    for name in files:
        if not name.endswith(".py"):
            continue
        for function in ast.walk(ast.parse(read(name))):
            if not isinstance(function, scopes[:2]):
                continue
            args = function.args
            given = {arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs}
            for loop in loops(function):
                for target in ast.walk(loop.target):
                    if isinstance(target, ast.Name) and target.id in given:
                        yield (f"{name}:{loop.lineno}: this loop overwrites the parameter `{target.id}` of `{function.name}`; rename it. "
                               "A function inside `measure` then wrote its results to a model name, and the benchmark stopped")


def shaders(files):
    calls = re.compile(r"\bcreate_(?:shader_module\w*|compute_pipeline)\(")
    found = [(name, len(calls.findall(read(name)))) for name in files if name.startswith("src/") and name.endswith(".rs")]
    if dict(found).get("src/gpu/mod.rs") != 4:
        yield "src/gpu/mod.rs: `pipeline` and `pipeline_many` must hold the only calls that compile a shader; correct this rule when it changed"
    for name, count in found:
        if count and name != "src/gpu/mod.rs":
            yield (f"{name}: compile this shader with `gpu::pipeline`. With the defaults of wgpu, a load on DirectX 12 took 219 s, "
                   "and Whisper on Vulkan 20 % more time")
    # Checks `("rw", include_str!("...wgsl"), "entry")` and `cohere_v2.rs` `wgsl!("name")` tuples.
    # Does not resolve local variable aliases (such as `first`/`later` for `sub_conv`).
    spec = re.compile(
        r'\(\s*"([rw]+)"\s*,\s*(?:\(\s*[\w.()]+\s*\+\s*)?(?:include_str!\("([^"]+\.wgsl)"\)|wgsl!\("([^"]+)"\))\)?(?:\.replace\([^)]*\)|\.to_string\(\))*\s*,\s*"([^"]+)"'
    )
    bind = re.compile(r"@binding\((\d+)\)\s*var<(storage(?:,\s*\w+)?|uniform)>")
    for name in files:
        if not (name.startswith("src/gpu/") and name.endswith(".rs")):
            continue
        text = read(name)
        for match in spec.finditer(text):
            access, rel, cohere_name, entry = match.groups()
            wgsl = ROOT / "src/gpu" / (rel if rel else f"shaders/cohere_v2/{cohere_name}.wgsl")
            if not wgsl.is_file():
                continue
            bindings = sorted((int(b[1]), b[2]) for b in bind.finditer(wgsl.read_text(encoding="utf-8")))
            want = "".join("w" if "read_write" in s else "r" for _, s in bindings if s != "uniform")
            if want != access:
                line = text[:match.start()].count("\n") + 1
                shown = rel or f"shaders/cohere_v2/{cohere_name}.wgsl"
                yield (f"{name}:{line}: `{entry}` declares access `{access}`, but `{shown}` has `{want}`. "
                       "A 1-character typo (`rrrwr` vs `rrrw`) pushed Whisper's decoder to the CPU on both DX12 and Vulkan")


def products(files):
    calls = re.compile(r"\b(?:gemm_\w+_entry|gpu\.tiled|ternary_(?:tiled_)?pipeline)\(")
    if not calls.search(read("src/gpu/product.rs")):
        yield "src/gpu/product.rs: found no product shader; correct the pattern in tools/lint.py"
    for name in files:
        if name.startswith("src/gpu/") and name.endswith(".rs") and name not in ("src/gpu/mod.rs", "src/gpu/product.rs"):
            code = read(name).split("\nmod tests {")[0]
            for call in calls.finditer(code):
                line = code[:call.start()].count("\n") + 1
                yield (f"{name}:{line}: build this product with `product::Product` or `product::Tiles`. "
                       "Six places picked the shader. Two did not agree, and the first call of Moonshine on Vulkan never ended")


def scopes(files):
    waits = re.compile(r"\b(?:while_running\(|team::\w+\(|Tiles::of\(|\w+_ops\(\)|pipeline\()")
    spans = 0
    for name in files:
        if name.startswith("src/gpu/") and name.endswith(".rs"):
            code = read(name).split("\nmod tests {")[0]
            for span in re.finditer(r"= (?:super::)*push_scopes\(.*?pop_scopes\(", code, re.S):
                spans += 1
                for call in waits.finditer(span[0]):
                    line = code[:span.start() + call.start()].count("\n") + 1
                    yield (f"{name}:{line}: move `{call[0]}..` out of the error scopes. They hold a lock that uploads and shaders need. "
                           "A Parakeet call that made its next features there, and a load on another thread, waited for each other for ever")
    if spans < 10:
        yield "src/gpu: found fewer than 10 error scopes; correct the pattern in tools/lint.py"


def cpu_loads(files):
    for name in files:
        if name.startswith("src/models/") and name.endswith(".rs"):
            for found in re.finditer(r"\bOnceLock<\s*Result<", read(name)):
                line = read(name)[:found.start()].count("\n") + 1
                yield (f"{name}:{line}: keep weights that a later call loads in `on_cpu::OnCpu`. "
                       "A load that failed once stayed failed, and each call gave made-up or empty text without an error")


def proved_sizes(proof):
    """The numbers of a Lean file: `def ROWS : Nat := 4 * SIDE`, and the fields of `def LARGE : Tile := { .. }`."""
    sizes = {}

    def number(part):
        return int(part) if part.isdigit() else sizes[part]

    for name, value, over in re.findall(r"^def (\w+) : Nat := (\w+(?: \* \w+)*)(?: / (\w+))?$", proof, re.M):
        sizes[name] = prod(map(number, value.split(" * "))) // number(over or "1")
    for name, fields in re.findall(r"^def (\w+) : \w+ := \{(.*)\}$", proof, re.M):
        sizes |= {f"{name}.{field}": int(value) for field, value in re.findall(r"(\w+) := (\d+)", fields)}
    return sizes


# The steps that each TLA+ model has in the order of the code: a function, and
# texts that follow each other in it.
MODELED = {
    "Turn": [("src/cpu/turn.rs", "pub fn parts<", ["pass(done)", "NoneLeft(&next, count)", "split()", "drop(none_left)",
                                                   "leave()", "helper.join()"])],
    "TeamJobs": [("src/cpu/team.rs", f"fn {name}(", ["s.done.store(0", "s.claim", "s.generation.store(", "s.parked.load(",
                                                      "s.lock.lock()", "s.wake.notify_all()", "run_tasks(s)", "s.done.load("])
                 for name in ("for_each", "persistent_run")]
                + [("src/cpu/team.rs", "fn work(", ["let mut has_job", "s.lock.lock()", "s.parked.fetch_add(1", "s.generation.load(",
                                                    "s.wake.wait(", "s.parked.fetch_sub(1"])],
    "TeamBarrier": [("src/cpu/team.rs", "pub(crate) fn barrier(", ["st.arrived.fetch_add(1", "st.arrived.store(0", "st.sense.swap(",
                                                                   "st.lock.lock()", "st.wake.notify_all()", "st.park("]),
                    ("src/cpu/team.rs", "fn park(", ["self.lock.lock()", "self.sense.compare_exchange(", "self.sense.load(",
                                                     "self.wake.wait("]),
                    ("src/cpu/team.rs", "fn abort(&self) {\n        let", ["self.lock.lock()", "self.aborted.store(true",
                                                                         "self.wake.notify_all()"])],
    "GpuLocks": [("src/gpu/encoder.rs", "fn decode_features<", ["push_scopes(", "pop_scopes(", "while_running()", "push_scopes("]),
                 ("src/gpu/mod.rs", "fn forward(\n            &self,\n            layer: &Layer", ["ensure_layer_pipes(", "self.gate.lock()", "push_scopes(", "pop_scopes("])],
    "GpuWindow": [("src/gpu/cuda/moonshine.rs", "fn encode_window_locked(", ["st.active_gen = ", "alloc_dev("]),
                  ("src/gpu/whisper_decoder.rs", "fn begin_window(", ["work.gen += 1", "encode_resident("]),
                  ("src/models/families/whisper/mod.rs", "fn decode_windows(", ["self.model.turn(", "turn.pass()", "begin_slot("])],
    "KernelSum": [("src/gpu/cuda/kernels.cu", "float block_sum_512(", ["sm16[wid] = val", "syncthreads()", "sm16[lane]", "syncthreads()",
                                                                       "return val;"])],
    "KernelSteps": [("src/gpu/cuda/kernels.cu", "void tdt_run_dec_step(", ["args->gates + l * 4 * dh", "tdt_gemv_f16_hw16_smem(",
                                                                            "tdt_grid_sync(", "ld_global_f32(gates"])],
    "WeightCache": [("src/cpu/store.rs", "fn create(", ["create_new(true)"]),
                    ("src/cpu/store.rs", "pub(crate) fn load<", ["dir_fingerprint(dir)", "Writer::create(", ".finish()",
                                                                 "dir_fingerprint(dir)", "rename(", "reader("])],
}


def modeled():
    for model, functions in MODELED.items():
        for name, start, steps in functions:
            code = read(name)
            at = code.find(start)
            line = code.rfind("\n", 0, at) + 1
            indent = code[line:].partition(code[line:].lstrip()[0])[0]
            end = code.find(f"\n{indent}}}", at)
            last = at
            for step in steps:
                at = code.find(step, at, end) + 1 if at >= 0 else 0
                if at == 0:
                    yield (f"{name}: `{start.split(chr(10))[0]}` has no `{step}` after the step before it, and "
                           f"verification/tla/{model}.tla has. Correct the model with the code, then run `python verification/tla/check.py`. "
                           f"Look at line {code.count(chr(10), 0, max(last, 0)) + 1}")
                    break
                last = at


def proofs(_files):
    yield from modeled()

    def constants(path):
        return "\n".join(f"example : {name} = {size} " for name, size in
                         re.findall(r"^const (MARGIN|END|SEAM|ROWS|BEFORE): u(?:size|32) = (\d+);", read(path), re.M))

    models = {
        "FlashAttn": lambda: geometry_checks(read("src/gpu/audio_encoder.rs"), read("src/gpu/shaders/encoder/flash_attn.wgsl")),
        "Int8Gpu": lambda: int8_checks(read("src/gpu/int8_dot.rs"), read("src/gpu/shaders/gemm_int8.wgsl"),
                                       read("src/gpu/shaders/quantize_int8.wgsl")),
        "Silence": lambda: constants("src/models/parts/silence.rs"),
        "Passes": lambda: constants("src/gpu/transducer.rs"),
        "Places": extracted.places,
        "Beam": lambda: extracted.cuda() or "example : (0 : Nat) = 0 ",
    }
    for model, checks in models.items():
        proof = f"verification/{model}.lean"
        fix = (f"correct {proof} and its checks with the code, then run `python verification/check.py`. "
               "A rewrite of the attention shader left its proof about the code before it, and only CI found it")
        try:
            found = re.findall(r"^example : (?:([\w.]+)|\((\d+) : Nat\)) = (\d+) ", checks(), re.M)
        except ValueError as error:
            yield f"{proof}: {error}; {fix}"
            continue
        if not found:
            yield f"{proof}: found no sizes in the code; {fix}"
        sizes = proved_sizes(read(proof))
        for name, size, actual in found:
            proved = sizes.get(name) if name else int(size)
            if proved != int(actual):
                yield f"{proof}: {name or 'the workgroup memory'} is {proved}, and {actual} in the code; {fix}"


def dxil_bundle(_files):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import dxil_pack
    try:
        dxil_pack.check_bundle()
    except SystemExit as error:
        yield str(error)
    want_wgpu = dxil_pack.lock_version("wgpu")
    m = re.search(r'const WGPU_VERSION: &str = "([^"]+)";', read("src/gpu/cache.rs"))
    if not m or m.group(1) != want_wgpu:
        yield f"src/gpu/cache.rs: WGPU_VERSION must match Cargo.lock ({want_wgpu})"


def benchmark_builds(files):
    """A default Forge build can hide VNNI and distort CPU benchmarks."""
    for path in files:
        if path.startswith(("bench/", "oploop/", "tools/")) and path.endswith((".py", ".ps1", ".sh", ".md")):
            for number, line in enumerate(read(path).splitlines(), 1):
                if re.match(r"\s*forge build\b", line) and "--llvm" not in line.split():
                    yield f"{path}:{number}: use forge build --llvm for CPU benchmarks"


def benchmark(files):
    for guide in ("AGENTS.md", "CLAUDE.md"):
        for target in ("benchmarking.md", "CONTRIBUTING.md#repository-rules"):
            if guide not in files or f"]({target})" not in read(guide):
                yield f"{guide}: restore the required link to {target}"
    if "benchmarking.md" not in files:
        yield "restore benchmarking.md and its model table"
        return
    report = json.loads(read("bench/arena-report.json"))
    measured = {t["model"] for t in report["tables"] if t["engines"].get("trit", {}).get("wall_s", 0) > 0}
    expected = sorted((key, report["names"][key]) for key in measured)
    table = read("benchmarking.md").partition("| Arena ID | Model |")[2].partition("\n\n")[0]
    listed = table.strip().splitlines()[1:]
    if not measured or sorted(listed) != sorted(f"| `{key}` | {name} |" for key, name in expected):
        yield f"benchmarking.md: list exactly the timed Trit models from bench/arena-report.json: {expected}"


def main():
    files = tracked()
    rules = {"benchmark": benchmark, "benchmark-build": benchmark_builds, "word-list": word_lists, "c-abi": c_abi, "doc-name": doc_names, "env-var": env_vars, "spread": spread, "windows": windows,
             "pause": token_loops, "parameter": parameters, "shader": shaders,
             "product": products, "scopes": scopes, "cpu-load": cpu_loads, "proof": proofs, "dxil": dxil_bundle}
    problems = [f"{rule}: {problem}" for rule, check in rules.items() for problem in check(files)]
    print("\n".join(problems) or f"lint: {len(rules)} rules, no problems")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
