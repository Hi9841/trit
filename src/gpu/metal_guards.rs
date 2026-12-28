//! Cross-platform static checks on Metal Shading Language (`.metal`) sources
//! and their Rust lookup sites.
//!
//! These run under `cargo test` on Windows, Linux, and macOS so MSL bugs
//! (such as mixed scalar/vector compute grid attributes or wrong library
//! lookups) are caught even without an Apple GPU.

use std::collections::BTreeSet;

const SHADERS: &[(&str, &str)] = &[
    ("common.metal", include_str!("metal/shaders/common.metal")),
    (
        "cohere_v2.metal",
        include_str!("metal/shaders/cohere_v2.metal"),
    ),
    (
        "encoders.metal",
        include_str!("metal/shaders/encoders.metal"),
    ),
    ("gemm_m4.metal", include_str!("metal/shaders/gemm_m4.metal")),
    ("prelude.metal", include_str!("metal/shaders/prelude.metal")),
    (
        "subsampling.metal",
        include_str!("metal/shaders/subsampling.metal"),
    ),
];

const METAL_RUST_SOURCES: &[(&str, &str)] = &[
    ("metal/mod.rs", include_str!("metal/mod.rs")),
    ("metal/subsampling.rs", include_str!("metal/subsampling.rs")),
    ("metal/cohere_v2.rs", include_str!("metal/cohere_v2.rs")),
    (
        "metal/fastconformer.rs",
        include_str!("metal/fastconformer.rs"),
    ),
    (
        "metal/audio_encoder.rs",
        include_str!("metal/audio_encoder.rs"),
    ),
    ("metal/moonshine.rs", include_str!("metal/moonshine.rs")),
    ("metal/tests.rs", include_str!("metal/tests.rs")),
];

/// Compute function input attributes in MSL that must share identical scalar
/// or vector dimensionality (`uint` vs `uint2` vs `uint3`) within one kernel.
const GRID_DIM_ATTRS: &[&str] = &[
    "thread_position_in_grid",
    "threadgroup_position_in_grid",
    "thread_position_in_threadgroup",
    "threads_per_threadgroup",
    "threadgroups_per_grid",
    "threads_per_grid",
    "dispatch_threads_per_threadgroup",
];

fn strip_c_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn grid_type_dim(ty: &str) -> Option<u8> {
    match ty {
        "uint" | "int" | "ushort" | "short" => Some(1),
        "uint2" | "int2" | "ushort2" | "short2" => Some(2),
        "uint3" | "int3" | "ushort3" | "short3" => Some(3),
        _ => None,
    }
}

/// Returns every violation `(kernel_name, details)` where a single MSL kernel
/// mixes scalar and vector dimensions across `GRID_DIM_ATTRS`.
fn find_grid_attr_mismatches(src: &str) -> Vec<(String, String)> {
    let clean = strip_c_comments(src);
    let bytes = clean.as_bytes();
    let mut violations = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        let Some(rel) = clean[i..].find("kernel") else {
            break;
        };
        let pos = i + rel;
        let before_ok = pos == 0 || !is_ident_char(bytes[pos - 1]);
        let after = pos + "kernel".len();
        let after_ok = after < bytes.len() && !is_ident_char(bytes[after]);
        i = after;
        if !(before_ok && after_ok) {
            continue;
        }

        // Skip whitespace and require `void`.
        let mut p = after;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if !clean[p..].starts_with("void") || (p + 4 < bytes.len() && is_ident_char(bytes[p + 4])) {
            continue;
        }
        p += 4;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }

        // Read kernel identifier.
        let name_start = p;
        while p < bytes.len() && is_ident_char(bytes[p]) {
            p += 1;
        }
        if p == name_start {
            continue;
        }
        let name = &clean[name_start..p];
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }

        // Skip explicit template instantiations (`kernel void foo<...>(...);`).
        if p >= bytes.len() || bytes[p] != b'(' {
            continue;
        }
        let params_start = p + 1;
        let mut depth = 1usize;
        p += 1;
        while p < bytes.len() && depth > 0 {
            match bytes[p] {
                b'(' => depth += 1,
                b')' => depth -= 1,
                _ => {}
            }
            p += 1;
        }
        if depth != 0 {
            continue;
        }
        let params = &clean[params_start..p - 1];

        // Only check definitions (`{`), not forward declarations (`;`).
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p >= bytes.len() || bytes[p] != b'{' {
            continue;
        }

        let mut dims: Vec<(u8, String)> = Vec::new();
        for param in params.split(',') {
            let Some(attr_open) = param.find("[[") else {
                continue;
            };
            let Some(attr_close_rel) = param[attr_open + 2..].find("]]") else {
                continue;
            };
            let attr = param[attr_open + 2..attr_open + 2 + attr_close_rel].trim();
            if !GRID_DIM_ATTRS.contains(&attr) {
                continue;
            }
            let decl = param[..attr_open].trim();
            let tokens: Vec<&str> = decl.split_whitespace().collect();
            if let Some(dim) = tokens.iter().rev().skip(1).find_map(|t| grid_type_dim(t)) {
                dims.push((dim, format!("{decl} [[{attr}]]")));
            }
        }

        if let Some(&(first_dim, _)) = dims.first() {
            if dims.iter().any(|(d, _)| *d != first_dim) {
                let summary = dims
                    .iter()
                    .map(|(_, s)| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                violations.push((name.to_string(), summary));
            }
        }
    }

    violations
}

fn extract_quoted_after(s: &str, needle: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(idx) = rest.find(needle) {
        let after = &rest[idx + needle.len()..];
        if let Some(end) = after.find('"') {
            out.push(after[..end].to_string());
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    out
}

fn extract_macro_last_quoted(src: &str, macro_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let needle = format!("{macro_name}(");
    let mut rest = src;
    while let Some(idx) = rest.find(&needle) {
        // Ignore `#define MACRO(...)` definitions.
        let line_start = rest[..idx].rfind('\n').map_or(0, |n| n + 1);
        let prefix = rest[line_start..idx].trim_start();
        let after = &rest[idx + needle.len()..];
        let Some(close) = after.find(')') else {
            break;
        };
        if !prefix.starts_with("#define") {
            let args = &after[..close];
            if let Some(q1) = args.find('"') {
                if let Some(q2_rel) = args[q1 + 1..].find('"') {
                    out.push(args[q1 + 1..q1 + 1 + q2_rel].to_string());
                }
            }
        }
        rest = &after[close + 1..];
    }
    out
}

fn extract_exported_kernels(src: &str) -> BTreeSet<String> {
    let clean = strip_c_comments(src);
    let bytes = clean.as_bytes();
    let mut names = BTreeSet::new();

    // Direct `kernel void name(`.
    let mut i = 0;
    while i < bytes.len() {
        let Some(rel) = clean[i..].find("kernel") else {
            break;
        };
        let pos = i + rel;
        let before_ok = pos == 0 || !is_ident_char(bytes[pos - 1]);
        let after = pos + "kernel".len();
        let after_ok = after < bytes.len() && !is_ident_char(bytes[after]);
        i = after;
        if !(before_ok && after_ok) {
            continue;
        }
        let mut p = after;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if !clean[p..].starts_with("void") || (p + 4 < bytes.len() && is_ident_char(bytes[p + 4])) {
            continue;
        }
        p += 4;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        let start = p;
        while p < bytes.len() && is_ident_char(bytes[p]) {
            p += 1;
        }
        if p > start && p < bytes.len() && bytes[p] == b'(' {
            names.insert(clean[start..p].to_string());
        }
    }

    // Explicit `[[host_name("...")]]`.
    for name in extract_quoted_after(&clean, "host_name(\"") {
        names.insert(name);
    }

    // Macro-generated host names.
    for macro_name in ["INST_M4", "INST_M4_Q8", "INST_SPLITK_F16", "INST_SPLITK_Q8"] {
        for name in extract_macro_last_quoted(&clean, macro_name) {
            names.insert(name);
        }
    }
    for base in extract_macro_last_quoted(&clean, "INST_GEMV_Q4") {
        for sfx in ["_r1", "_r2", "_l16_r1", "_l8_r1", "_r1_rows"] {
            names.insert(format!("{base}{sfx}"));
        }
    }
    for base in extract_macro_last_quoted(&clean, "INST_GEMV_Q8") {
        for sfx in ["_r2", "_r4", "_r1_rows"] {
            names.insert(format!("{base}{sfx}"));
        }
    }
    for sfx in extract_macro_last_quoted(&clean, "INST_DEC_ATTN") {
        for pfx in [
            "dec_prep",
            "dec_self_attn",
            "dec_self_attn_one",
            "dec_cross_attn",
        ] {
            names.insert(format!("{pfx}{sfx}"));
        }
    }

    names
}

/// Extracts literal first string arguments passed to `.method("...")` calls.
fn extract_method_literal_calls(src: &str, method: &str) -> Vec<String> {
    let clean = strip_c_comments(src);
    let needle = format!(".{method}(");
    let mut out = Vec::new();
    let mut rest = clean.as_str();
    while let Some(idx) = rest.find(&needle) {
        let after = &rest[idx + needle.len()..];
        let trimmed = after.trim_start();
        if let Some(quoted) = trimmed.strip_prefix('"') {
            if let Some(end) = quoted.find('"') {
                out.push(quoted[..end].to_string());
            }
        }
        rest = after;
    }
    out
}

#[test]
fn msl_grid_attributes_consistent_across_all_shaders() {
    for &(file, src) in SHADERS {
        let bad = find_grid_attr_mismatches(src);
        assert!(
            bad.is_empty(),
            "{file} mixes scalar and vector grid attributes (rejected by Apple MSL compiler): {bad:?}"
        );
    }
}

#[test]
fn grid_attribute_checker_catches_issue_30_mismatch() {
    let broken = r#"
        kernel void sub_conv0(device const half *x [[buffer(0)]],
                              uint3 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint tpg [[threads_per_threadgroup]]) {
            (void)x; (void)tg; (void)tid; (void)tpg;
        }
    "#;
    let bad = find_grid_attr_mismatches(broken);
    assert_eq!(bad.len(), 1);
    assert_eq!(bad[0].0, "sub_conv0");
}

#[test]
fn common_metal_stays_isolated_from_cohere_v2() {
    let common = SHADERS[0].1;
    let cohere = SHADERS[1].1;
    let common_kernels = extract_exported_kernels(common);
    let cohere_kernels = extract_exported_kernels(cohere);

    for forbidden in [
        "sub_conv0",
        "sub_dw",
        "mel_frames",
        "mel_stats",
        "rmsnorm_rows",
        "qk_norm_rope64",
        "attn_enc96",
        "dwconv_silu",
        "cross_kv_norm_transpose96",
        "dec_embed",
        "dec_next",
        "gemv_q4_0_r1",
        "gemv_q8_0_r2",
    ] {
        assert!(
            !common_kernels.contains(forbidden),
            "common.metal must stay model-agnostic; found Cohere V2 kernel `{forbidden}`"
        );
        assert!(
            cohere_kernels.contains(forbidden),
            "cohere_v2.metal is missing expected kernel `{forbidden}`"
        );
    }
}

#[test]
fn rust_metal_kernel_lookups_exist_in_target_library() {
    let common = extract_exported_kernels(SHADERS[0].1);
    let cohere = extract_exported_kernels(SHADERS[1].1);
    let encoders = extract_exported_kernels(SHADERS[2].1);
    let m4 = extract_exported_kernels(SHADERS[3].1);
    let subsampling = extract_exported_kernels(SHADERS[5].1);
    for name in ["sub_stride2", "sub_pointwise"] {
        assert!(
            subsampling.contains(name),
            "missing subsampling kernel {name}"
        );
    }

    let checks: &[(&str, &str, &BTreeSet<String>)] = &[
        ("pipeline", "common.metal", &common),
        ("pipeline_cohere", "cohere_v2.metal", &cohere),
        ("encoder_pipeline", "encoders.metal", &encoders),
        ("pipeline_m4", "gemm_m4.metal", &m4),
    ];

    for &(rs_file, rs_src) in METAL_RUST_SOURCES {
        for &(method, lib_name, exported) in checks {
            for kernel in extract_method_literal_calls(rs_src, method) {
                assert!(
                    exported.contains(&kernel),
                    "{rs_file} calls .{method}(\"{kernel}\") which does not exist in {lib_name}"
                );
            }
        }
    }
}
