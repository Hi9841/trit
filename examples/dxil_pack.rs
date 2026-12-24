//! Export HLSL and manifest for `tools/dxil_pack.py` (`--features dxil-gen`).

fn main() {
    #[cfg(feature = "dxil-gen")]
    {
        let out = std::env::args()
            .nth(1)
            .expect("usage: dxil_pack <out_dir>");
        trit::dxil_gen(std::path::Path::new(&out)).expect("dxil_gen failed");
    }
    #[cfg(not(feature = "dxil-gen"))]
    panic!("build with --features dxil-gen");
}
