"""Check the Lean model and compare its outputs with production Rust kernels."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from flash_geometry import geometry_checks


def main():
    here = Path(__file__).resolve().parent
    lean = os.environ.get("LEAN", "lean")
    pin = (here / "lean-toolchain").read_text(encoding="utf-8").strip().split(":v")[1]
    version = subprocess.check_output([lean, "--version"], cwd=here, text=True, encoding="utf-8").strip()
    if not version.startswith(f"Lean (version {pin},"):
        raise SystemExit(f"Expected Lean {pin}; got {version}")
    with TemporaryDirectory() as tmp:
        vectors = Path(tmp) / "vectors.txt"
        int8_vectors = Path(tmp) / "int8_vectors.txt"
        ggml_vectors = Path(tmp) / "ggml_vectors.txt"
        env = dict(
            os.environ,
            LEAN_PATH=tmp,
            TRIT_VERIFY_EXPECTED=str(vectors),
            TRIT_VERIFY_INT8_EXPECTED=str(int8_vectors),
            TRIT_VERIFY_GGML_EXPECTED=str(ggml_vectors),
        )
        args = [lean, "-DwarningAsError=true"]
        subprocess.run([*args, "-o", Path(tmp) / "Ternary.olean", "Ternary.lean"],
                       env=env, cwd=here, check=True)
        subprocess.run([*args, "-o", Path(tmp) / "FlashAttn.olean", "FlashAttn.lean"],
                       env=env, cwd=here, check=True)
        gpu = here.parent / "src/gpu"
        geometry = Path(tmp) / "Geometry.lean"
        geometry.write_text(geometry_checks((gpu / "audio_encoder.rs").read_text(encoding="utf-8"),
                                            (gpu / "shaders/encoder/flash_attn.wgsl").read_text(encoding="utf-8")),
                            encoding="utf-8")
        subprocess.run([*args, str(geometry)], env=env, cwd=here, check=True)
        subprocess.run([*args, "-o", Path(tmp) / "Int8.olean", "Int8.lean"],
                       env=env, cwd=here, check=True)
        subprocess.run([*args, "-o", Path(tmp) / "GgmlQuants.olean", "GgmlQuants.lean"],
                       env=env, cwd=here, check=True)
        audit = Path(tmp) / "AuditFlashAttn.lean"
        audit.write_text(
            "import FlashAttn\n"
            "import Lean.Elab.Command\n"
            "import Lean.Util.CollectAxioms\n\n"
            "open Lean in\n"
            "run_cmd do\n"
            "  let env ← getEnv\n"
            "  let some model := env.getModuleIdx? `FlashAttn | throwError \"model not imported\"\n"
            "  let mut theorems := 0\n"
            "  for (name, info) in env.constants.toList do\n"
            "    if env.getModuleIdxFor? name == some model then\n"
            "      if let .axiomInfo _ := info then throwError \"local axiom {name} is not allowed\"\n"
            "      if info.isTheorem then\n"
            "        theorems := theorems + 1\n"
            "        for axiomName in ← collectAxioms name do\n"
            "          unless #[``propext, ``Quot.sound, ``Classical.choice].contains axiomName do\n"
            "            throwError \"{name} depends on unexpected axiom {axiomName}\"\n"
            "  if theorems == 0 then throwError \"FlashAttn contains no theorems\"\n",
            encoding="utf-8",
        )
        subprocess.run([*args, str(audit)], env=env, cwd=here, check=True)
        with vectors.open("wb") as output:
            subprocess.run([*args, "--run", "Vectors.lean"], env=env, cwd=here,
                           stdout=output, check=True)
        with int8_vectors.open("wb") as output:
            subprocess.run([*args, "--run", "Int8Vectors.lean"], env=env, cwd=here,
                           stdout=output, check=True)
        with ggml_vectors.open("wb") as output:
            subprocess.run([*args, "--run", "GgmlVectors.lean"], env=env, cwd=here,
                           stdout=output, check=True)
        result = subprocess.run(["cargo", "test", "--locked", "--release", "-p", "trit", "--lib",
                                 "--no-default-features", "verification_"], cwd=here.parent, env=env,
                                stdout=subprocess.PIPE, text=True, encoding="utf-8")
        print(result.stdout, end="")
        result.check_returncode()
        for case in ("group_dot_matches_integer_oracle", "model_shape", "pack_span_matches_base_four",
                     "quantize_ties"):
            if f"test cpu::kernels::tests::verification_{case} ... ok" not in result.stdout.splitlines():
                raise SystemExit(f"Missing differential test: {case}")
        if "test cpu::int8::tests::verification_int8_dot_matches_integer_oracle ... ok" not in result.stdout.splitlines():
            raise SystemExit("Missing differential test: verification_int8_dot_matches_integer_oracle")
        if "test cpu::ggml_quants::tests::verification_ggml_expand_matches_lean_oracle ... ok" not in result.stdout.splitlines():
            raise SystemExit("Missing differential test: verification_ggml_expand_matches_lean_oracle")


if __name__ == "__main__":
    main()
