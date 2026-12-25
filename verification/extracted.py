"""Checks on code of `src/gpu` that the CPU-only tests cannot call: functions that stand alone are compiled from the
source as it is, and formulas in the middle of a longer function are compared with those of the Lean models."""

from pathlib import Path
import re
import subprocess

from flash_geometry import literal, source

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


def item(text, start):
    """An item of a Rust file at the first column, from `start` to its closing brace or its `;`."""
    found = re.findall(rf"^(?:pub(?:\(crate\))? )?{re.escape(start)}(?:[^\n]*;\n|.*?\n}}\n)", text, re.S | re.M)
    if len(found) != 1:
        raise ValueError(f"expected exactly one `{start}`")
    return found[0]


def passes(text, folder):
    """`passes` of `src/gpu/transducer.rs` and `out_len`, against `PassesVectors.lean`."""
    gpu, encoder = read("src/gpu/transducer.rs"), read("src/models/parts/fastconformer.rs")
    items = [item(gpu, start) for start in ("const ROWS: u32", "const BEFORE: u32", "struct Pass {", "fn passes(")]
    program = "\n".join([*items, item(encoder, "fn out_len("), """
fn main() {
    for line in std::io::stdin().lines() {
        let line = line.unwrap();
        let mut given = line.split(' ').map(|n| n.parse::<usize>().unwrap());
        let (frames, pad) = (given.next().unwrap(), given.next().unwrap());
        let rows = (0..3).fold(frames, |n, _| out_len(n, pad));
        print!("{frames} {pad} {rows}");
        for p in passes(frames as u32, rows as u32) {
            print!(" | {} {} {} {} {}", p.frame, p.frames, p.row, p.rows, p.before);
        }
        println!();
    }
}
"""])
    main = Path(folder) / "passes.rs"
    main.write_text(program, encoding="utf-8")
    built = main.with_suffix(".exe")
    subprocess.run(["rustc", "--edition", "2021", str(main), "-o", str(built)], check=True)
    asked = "".join(" ".join(line.split()[:2]) + "\n" for line in text.splitlines())
    got = subprocess.run([str(built)], input=asked, stdout=subprocess.PIPE, text=True, check=True).stdout.splitlines()
    want = text.splitlines()
    for a, b in zip(got, want, strict=True):
        if a != b:
            raise SystemExit(f"`passes` gives {a}\nand the model {b}")
    return len(want)


def rust(path):
    """A Rust file without comments and tests, with one space between words."""
    return re.sub(r"\s+", " ", source(read(path)).split("mod tests {")[0])


def places():
    """The formulas of `Places.lean`, in the code and in the shaders of Whisper's cache."""
    decoder = rust("src/gpu/whisper_decoder.rs")
    checks = ["import Places", "open Trit.Places"]

    def equal(model, actual):
        checks.append(f"example : {model} = {actual} := by decide")

    rows = literal(decoder, r"\bconst ROWS: usize = (\d+);")
    equal("ROWS", rows)
    equal("ROW_META_WORDS", literal(decoder, r"\bconst ROW_META_WORDS: usize = (\d+);"))
    # A step: `before` is the start of the parent's list, and `own` is in block `seen`.
    literal(decoder, r"let source = source\.get\(\.\.(seen)\)")
    literal(decoder, r"rows\[i\]\.extend_from_slice\(source\); rows\[i\]\.push\(\((seen \* ROWS \+ i)\) as u32\);")
    # A prompt: in parts of ROWS, each row with the rows before it.
    literal(decoder, r"h\.truncate\((req\.seen)\);")
    literal(decoder, r"\.min\((ROWS)\);")
    literal(decoder, r"histories\[ri\]\.push\((\(\(base_len \+ r\) \* ROWS \+ r\)) as u32\);")
    literal(decoder, r"&histories\[ri\]\[(\.\.hlen)\]")
    literal(decoder, r"for slot in &mut work\.slot_rows\[req\.batch_slot\] \{ (slot\.clone_from\(&histories\[ri\]\)); \}")
    literal(decoder, r"let hist_base = (meta_views\.len\(\) \* ROW_META_WORDS);")
    # All rows write before the first one reads.
    literal(decoder, r"(run1\(&mut pass, &mut marks, &lp\.store\); run1\(&mut pass, &mut marks, &lp\.own\);)")
    store, own = (rust(f"src/gpu/shaders/decoder/{name}.wgsl") for name in ("store_kv", "self_attention"))
    equal("ROWS", literal(store, r"\bconst ROWS: u32 = (\d+)u;"))
    equal("ROWS", literal(own, r"\bconst ROWS: u32 = (\d+)u;"))
    literal(store, r"let dst = (\(\(batch_slot \* p\.room \+ pos\) \* ROWS \+ beam_slot\) \* quads \+ i);")
    literal(own, r"let win_base = (batch_slot \* p\.room \* ROWS);")
    literal(own, r"let k = (\(win_base \+ state\[hist \+ j\]\) \* quads) \+ h \* 8u;")
    literal(own, r"cache\[(\(win_base \+ state\[hist \+ j\]\) \* quads) \+ eights \+ h \* 8u \+ eight\]")
    return "\n".join(checks) + "\n"


def cuda():
    """The order of equal tokens in the kernels of CUDA is `behind` of `Beam.lean`, in every place that compares."""
    kernels = rust("src/gpu/cuda/kernels.cu")
    literal(kernels, r"bool wd_topk_better\(float va, u32 ia, float vb, u32 ib\) \{ return (\(va > vb\) \|\| \(va == vb && ia < ib\)); \}")
    if len(re.findall(r"\bwd_topk_better\(", kernels)) < 8:
        raise ValueError("wd_beam_reduce no longer compares with wd_topk_better")
