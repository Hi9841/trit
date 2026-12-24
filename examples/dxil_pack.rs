//! Export HLSL and manifest for `tools/dxil_pack.py` (`--features dxil-gen`).

fn main() {
    #[cfg(feature = "dxil-gen")]
    {
        let arg = std::env::args()
            .nth(1)
            .expect("usage: dxil_pack <out_dir|--keys>");
        if arg == "--keys" {
            for (key, entry) in trit::dxil_keys() {
                println!("{key}\t{entry}");
            }
        } else {
            trit::dxil_gen(std::path::Path::new(&arg)).expect("dxil_gen failed");
        }
    }
    #[cfg(not(feature = "dxil-gen"))]
    panic!("build with --features dxil-gen");
}
