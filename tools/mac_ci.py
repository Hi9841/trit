"""Decide whether a PR changes inputs to the Apple Silicon CI job."""

import subprocess


def needs_mac(paths):
    """Unknown paths and mixed changes always get the native suite.

    >>> gpu = ["src/gpu/int8_dot.rs", "src/gpu/shaders/gemm_int8.wgsl", "src/gpu/dxil.pack.z"]
    >>> needs_mac(gpu + ["verification/Int8Gpu.lean"])
    False
    >>> all(needs_mac(gpu + [p]) for p in ("src/gpu/mod.rs", "src/gpu/metal/common.rs",
    ...     "src/gpu/metal_guards.rs", "src/cpu/team.rs", "Cargo.lock", ".github/workflows/ci.yml"))
    True
    >>> needs_mac([])
    True
    """
    # These modules are excluded by cfg(not(target_vendor = "apple")) in gpu/mod.rs.
    non_apple = {
        "src/gpu/dxil.pack.z", "src/gpu/dxil.rs", "src/gpu/int8_dot.rs",
        "src/gpu/ops.rs", "src/gpu/product.rs",
    }
    return not paths or any(
        path not in non_apple and not path.startswith(
            ("src/gpu/cuda/", "src/gpu/shaders/", "verification/", "site/", "docs/")
        )
        for path in paths
    )


if __name__ == "__main__":
    # First parent of GitHub's test merge is the base. Inspect both sides of renames.
    names = subprocess.check_output(
        ["git", "diff", "--no-renames", "--name-only", "-z", "HEAD^1", "HEAD"]
    )
    paths = names.decode("utf-8", "surrogateescape").split("\0")[:-1]
    print("macos=" + str(needs_mac(paths)).lower())
