# Trit site

The Trit website, built with Astro. Run the commands in `site/`.

| Task | Command |
|---|---|
| Install | `bun install` |
| Develop | `bun run dev` |
| Build to `dist/` | `bun run build` |
| Lint (Oxlint and anti-slop) | `bun run lint` |
| Typecheck | `bun run check` |

## Rules the code does not show

- Start Astro only through `scripts/astro.mjs`; the package scripts do this.
  On Windows, a folder entered in a different letter case than on disk (for
  example `desktop\work` for `Desktop\Work`) makes the build drop the page's
  CSS at random. The launcher runs Astro from the on-disk path.
- The scripts run Astro on Node, not on Bun. Bun is the package manager only.
- `astro check` needs TypeScript 6. Do not move `typescript` to 7 until
  `@astrojs/check` supports it.
- The drawings are SVG strings built in `src/lib/sketch.ts` and styled in
  `src/styles/global.css`, because `set:html` content gets no scoped styles.
- Each drawing acts once it is in view: `data-act` on its figure picks the
  action, `src/lib/motion.ts` sets the classes, and the motion is CSS in
  `global.css` ("Drawing actions"). Start states sit behind `.js`, so without
  JavaScript, and with reduced motion, every drawing shows its last frame.
- No line of text is longer than 80 characters: text blocks use
  `max-width: var(--measure)` (52ch: at most about 78 Geist characters).
- The pages read the repository at build time (`src/lib/data.ts`,
  `src/lib/repo.ts`), so a rebuild picks up every change there:
  - `/models`: `src/catalog.rs`, and the search order from `docs/reference.md`.
  - `/` and `/benchmarks` use the [English TDT runs](../bench/arena-english.json).
    These are single passes from the [TDT v0.9.43 desktop audit](https://github.com/Hi9841/tdt/blob/v0.9.43/desktop/bench/dictionary_audit.py)
    with Trit v0.30.6 on Windows on 2026-12-29. The JSON uses the original TDT model IDs and
    lowercase backend names. Update both runs, versions and machine specs in that JSON together. The site serves it at `/speech.json`.
    Use `forge build --llvm --release` for benchmark binaries. Check the CPU
    features in `trit doctor` before timing. On the same Ryzen, the default
    Forge backend reported AVX2 and the LLVM build detected AVX-512 VNNI.
    Keep the whole-clip CPU and CUDA audit rows together. The fields ending in "off"
    measure raw output and the "on" fields include dictionary refresh and formatting.
    The site checks clip counts, WER, timing and coverage on build.
  - `/workloads`, `/compare` and `/benchmarks.json` use the Trit v0.30.0
    locked benchmark report ([`bench/arena-report.json`](../bench/arena-report.json),
    107 tables across 13 engines and 6 models) and
    [`docs/engine-comparison.md`](../docs/engine-comparison.md).
    See [the methodology](../benchmarking.md) to repeat the runs.
  - `/docs`: `docs/reference.md`, a page for each `## ` section (`src/lib/docs.ts`).
    `/docs/` has the introduction and Start here; Contents and Performance
    are left out. A link to a heading of the reference goes to that heading's page,
    and an old `/docs/#heading` link moves to it.
- Colours are tokens in `src/styles/global.css`: a light and a dark palette.
  The header button stores the choice in `localStorage`; without a choice the
  page follows the system.
