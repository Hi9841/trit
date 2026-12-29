"""Check the Lean model and compare its outputs with production Rust kernels."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import extracted
import shaders
from flash_geometry import geometry_checks
from int8_geometry import int8_checks

# The models. One that another one imports comes before it.
MODELS = (("Ternary", "FlashAttn", "Int8", "GgmlQuants", "Silence", "Pace", "Beam", "Transducer", "Drafts", "Places", "Passes"),
          ("Int8Gpu",))

# Each generator of vectors, and the variable that gives its file to the Rust test, if there is one.
VECTORS = {
    "Vectors": "TRIT_VERIFY_EXPECTED",
    "Int8Vectors": "TRIT_VERIFY_INT8_EXPECTED",
    "GgmlVectors": "TRIT_VERIFY_GGML_EXPECTED",
    "SilenceVectors": "TRIT_VERIFY_SILENCE_EXPECTED",
    "PaceVectors": "TRIT_VERIFY_PACE_EXPECTED",
    "BeamVectors": "TRIT_VERIFY_BEAM_EXPECTED",
    "TransducerVectors": "TRIT_VERIFY_TRANSDUCER_EXPECTED",
    "DraftsVectors": "TRIT_VERIFY_DRAFTS_EXPECTED",
    "PassesVectors": None,
}

TESTS = (
    "cpu::kernels::tests::verification_group_dot_matches_integer_oracle",
    "cpu::kernels::tests::verification_model_shape",
    "cpu::kernels::tests::verification_pack_span_matches_base_four",
    "cpu::kernels::tests::verification_quantize_ties",
    "cpu::int8::tests::verification_int8_dot_matches_integer_oracle",
    "cpu::ggml_quants::tests::verification_ggml_expand_matches_lean_oracle",
    "cpu::team::tests::verification_parts_match_the_model",
    "models::parts::silence::tests::verification_thinned_silence_matches_the_model",
    "models::parts::beam::tests::verification_search_matches_the_model",
    "models::parts::transducer::tests::verification_greedy_matches_the_model",
    "models::parts::causal_lm::tests::verification_drafts_match_the_model",
)

# The other modules have this audit in the generator of their vectors.
AUDITED = ("FlashAttn", "Silence", "Pace", "Int8Gpu", "Beam", "Transducer", "Drafts", "Places", "Passes")
AUDIT = """
open Lean in
run_cmd do
  let env ← getEnv
  let mut models := #[]
  for module in [{modules}] do
    let some model := env.getModuleIdx? module | throwError "{{module}} is not imported"
    models := models.push model
  let mut proved := #[]
  for (name, info) in env.constants.toList do
    let some model := env.getModuleIdxFor? name | continue
    unless models.contains model do continue
    if let .axiomInfo _ := info then throwError "local axiom {{name}} is not allowed"
    if info.isTheorem then
      unless proved.contains model do proved := proved.push model
      for axiomName in ← collectAxioms name do
        unless #[``propext, ``Quot.sound, ``Classical.choice].contains axiomName do
          throwError "{{name}} depends on unexpected axiom {{axiomName}}"
  if proved.size != models.size then throwError "a module contains no theorems"
"""


def audit():
    imports = "".join(f"import {name}\n" for name in (*AUDITED, "Lean.Elab.Command", "Lean.Util.CollectAxioms"))
    return imports + AUDIT.format(modules=", ".join(f"`{name}" for name in AUDITED))


def main():
    here = Path(__file__).resolve().parent
    lean = os.environ.get("LEAN", "lean")
    pin = (here / "lean-toolchain").read_text(encoding="utf-8").strip().split(":v")[1]
    version = subprocess.check_output([lean, "--version"], cwd=here, text=True, encoding="utf-8").strip()
    if not version.startswith(f"Lean (version {pin},"):
        raise SystemExit(f"Expected Lean {pin}; got {version}")
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as jobs:
        tmp = Path(tmp)
        env = dict(os.environ, LEAN_PATH=str(tmp))
        for name, variable in VECTORS.items():
            if variable:
                env[variable] = str(tmp / f"{name}.txt")

        def run(*args, **options):
            subprocess.run([lean, "-DwarningAsError=true", *args], env=env, cwd=here, check=True, **options)

        def model(name):
            run("-o", tmp / f"{name}.olean", f"{name}.lean")

        def generated(name, text):
            path = tmp / f"{name}.lean"
            path.write_text(text, encoding="utf-8")
            run(path)

        def vectors(name):
            with open(tmp / f"{name}.txt", "wb") as output:
                run("--run", f"{name}.lean", stdout=output)

        def code(path):
            return (here.parent / "src/gpu" / path).read_text(encoding="utf-8")

        for stage in MODELS:
            list(jobs.map(model, stage))
        checks = [
            jobs.submit(generated, "Geometry",
                        geometry_checks(code("audio_encoder.rs"), code("shaders/encoder/flash_attn.wgsl"))),
            jobs.submit(generated, "Int8Geometry",
                        int8_checks(code("int8_dot.rs"), code("shaders/gemm_int8.wgsl"),
                                    code("shaders/quantize_int8.wgsl"), code("shaders/gemm_int8_arc.wgsl"))),
            jobs.submit(generated, "PlacesGeometry", extracted.places()),
            jobs.submit(generated, "Audit", audit()),
            *(jobs.submit(vectors, name) for name in VECTORS),
        ]
        for check in checks:
            check.result()

        # The code of the GPU, without a GPU: next to the Rust tests.
        extracted.cuda()
        extracted.passes((tmp / "PassesVectors.txt").read_text(encoding="utf-8"), tmp)
        parts = [jobs.submit(subprocess.run, [sys.executable, "shaders.py", str(tmp), part], cwd=here, check=True)
                 for part in shaders.PARTS]
        result = subprocess.run(["cargo", "test", "--locked", "--release", "-p", "trit", "--lib",
                                 "--no-default-features", "verification_"], cwd=here.parent, env=env,
                                stdout=subprocess.PIPE, text=True, encoding="utf-8")
        print(result.stdout, end="")
        result.check_returncode()
        passed = result.stdout.splitlines()
        for test in TESTS:
            if f"test {test} ... ok" not in passed:
                raise SystemExit(f"Missing differential test: {test}")
        for part in parts:
            part.result()


if __name__ == "__main__":
    main()
