# Contributing to Trit

You can help with a reproducible bug report, a documentation correction,
a test, or a patch. Anyone can open an issue, submit a pull request from
a fork, or review a change. Only [@Hi9841](https://github.com/Hi9841)
merges pull requests and updates upstream branches.

## Pick a change

- Browse [open issues](https://github.com/Hi9841/trit/issues) or
  [report a bug or suggest a feature](https://github.com/Hi9841/trit/issues/new/choose).
- For a small fix, feel free to send a pull request directly. For a new model,
  API change, or major rewrite, discussing the design first can save work.
- Follow the [code of conduct](CODE_OF_CONDUCT.md). Report potential
  vulnerabilities through the [private security channel](SECURITY.md).

## Make a first pull request

1. [Fork Trit](https://github.com/Hi9841/trit/fork). Clone your fork,
   replacing YOUR-USERNAME with your GitHub username.

   ```sh
   git clone https://github.com/YOUR-USERNAME/trit.git
   cd trit
   git remote add upstream https://github.com/Hi9841/trit.git
   git switch -c fix-my-issue
   ```

2. Make one focused change. For a bug, include a test that fails before the fix
   when practical. Check the relevant paths below.
3. [Simplify the PR](#simplify-before-opening-or-updating-a-pr), review `git diff`, stage the intended files with `git add`, commit, and run
   `git push -u origin fix-my-issue`. Open a pull request against
   `Hi9841/trit:main`. Include what changed, how you tested it, and any
   hardware or cases you could not check.
4. Push follow-up commits to the same branch. A first-time contributor's
   workflow may wait for maintainer approval. You do not need write access
   to Trit or a separate pull request for revisions.

## Check your change

For docs, preview the Markdown, check links and verify any commands you changed.
For Rust, use stable Rust with Cargo, rustfmt and Clippy, plus Python 3 for
the repository checks. On Windows use the MSVC toolchain and C++ build tools.

| Area | Where to start |
|---|---|
| CLI and public API | [CLI commands](src/cli/), [Rust API](src/lib.rs), [reference](docs/reference.md) |
| Audio and inference | [Audio](src/audio/), [models](src/models/), [CPU](src/cpu/), [GPU](src/gpu/) |
| Bindings | [C ABI](ffi/), [header](include/trit.h), [language bindings](bindings/) |
| Benchmarks and proofs | [Methodology](benchmarking.md), [verification](verification/README.md) |

Start with the following checks. They need neither a GPU nor model weights.

```sh
cargo fmt --all -- --check
python tools/lint.py
cargo test --locked --release -p trit --no-default-features --lib
```

Use `python3` if that is the name of your Python interpreter. For changes to
the default build, GPU code, or bindings, also run the applicable checks.

```sh
cargo clippy --locked --release --workspace --all-targets -- -D warnings
cargo test --locked --release --workspace
```

[The developer guide](AGENTS.md#change-trit) covers backend tests, generated
files, accuracy checks, and adding a model. If you lack a device, say which
one in your pull request so a reviewer can help.

## Repository rules

- Keep each PR focused on one outcome. Follow the [developer guide](AGENTS.md#change-trit)
  for the affected packages, public contracts, generated files and required checks.
- Use [benchmarking.md](benchmarking.md) for every benchmark and performance
  claim. Change the methodology and its checks together before using a new
  procedure. Historical reports and local experiments cannot override it.
- Keep speech recognition free of built-in word lists. Keep model files,
  generated caches, personal audio, credentials and private transcripts out
  of commits and public reports. Use a synthetic or redistributable sample.

Trit uses the [MIT license](LICENSE). Contribute only material you have
permission to share and document new third-party licenses in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Simplify before opening or updating a PR

1. Review the complete diff against the target branch, including new files.
   Remove unrelated edits, dead code, duplicate logic and speculative abstractions.
   Prefer an existing implementation when it meets the same requirements.
2. Check each simplification against the original requirements and failure cases.
   Preserve validation, errors, fallback behavior, supported platforms, accuracy,
   tests, proofs and documentation. Never weaken a check, change a baseline,
   skip a hard case or hide a regression to shrink the diff or get a pass.
   Keep necessary complexity and explain why it remains.
3. Rerun affected checks on the final revision. Report what you simplified,
   exact commands and results, missing prerequisites and remaining risks.
   If nothing can safely be removed, say why. Never present skipped work as passing.
