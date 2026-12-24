"""Repository rules that rustfmt and Clippy cannot check. CI runs this file.

usage: python tools/lint.py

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
- proof:     the Lean proofs of the shaders and of the thinned silence have the sizes of the code. CI checks the proofs.

It reads the files that git does not ignore, builds nothing, and exits 1 on a problem.
"""

import ast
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

GUIDES = ["AGENTS.md", "README.md", "docs/reference.md", "site/README.md"]
REFERENCE = "docs/reference.md"
SOURCE = (".rs", ".py", ".h", ".cs", ".mjs", ".ts", ".toml", ".yml", ".wgsl", ".metal", ".cu", ".ps1", ".css", ".astro")
FILE = re.compile(r"[\w./*-]+(\.(rs|py|h|cs|mjs|ts|toml|yml|wgsl|metal|cu|ps1|css|md|json|jsonl|lean)|/|\w\*)")
NAME = re.compile(r"(?:\w+::)*(\w+)(?:\(.*)?")

# Names in the guides that belong to something outside this repository.
OUTSIDE = {
    # Files of a model folder, the script that Transformers ships, and an output file.
    "config.json", "generation_config.json", "tokenizer.json", "convert_nemo_to_hf.py", "result.json",
    # TDT's repository, the Hugging Face cache, and Windows PowerShell.
    "desktop/bench/engine-budget.json", "desktop/Cargo.toml", "WriteAllText",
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
    if dict(found).get("src/gpu/mod.rs") != 2:
        yield "src/gpu/mod.rs: `pipeline` must hold the only two calls that compile a shader; correct this rule when it changed"
    for name, count in found:
        if count and name != "src/gpu/mod.rs":
            yield (f"{name}: compile this shader with `gpu::pipeline`. With the defaults of wgpu, a load on DirectX 12 took 219 s, "
                   "and Whisper on Vulkan 20 % more time")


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


def proofs(_files):
    def silence():
        sizes = re.findall(r"^const (\w+): usize = (\d+);", read("src/models/parts/silence.rs"), re.M)
        return "\n".join(f"example : {name} = {size} " for name, size in sizes)

    models = {
        "FlashAttn": lambda: geometry_checks(read("src/gpu/audio_encoder.rs"), read("src/gpu/shaders/encoder/flash_attn.wgsl")),
        "Int8Gpu": lambda: int8_checks(read("src/gpu/int8_dot.rs"), read("src/gpu/shaders/gemm_int8.wgsl"),
                                       read("src/gpu/shaders/quantize_int8.wgsl")),
        "Silence": silence,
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


def main():
    files = tracked()
    rules = {"word-list": word_lists, "c-abi": c_abi, "doc-name": doc_names, "env-var": env_vars, "spread": spread, "windows": windows,
             "pause": token_loops, "parameter": parameters, "shader": shaders,
             "product": products, "scopes": scopes, "cpu-load": cpu_loads, "proof": proofs}
    problems = [f"{rule}: {problem}" for rule, check in rules.items() for problem in check(files)]
    print("\n".join(problems) or f"lint: {len(rules)} rules, no problems")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
