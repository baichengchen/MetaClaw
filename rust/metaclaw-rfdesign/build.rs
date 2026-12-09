fn main() {
    println!("cargo:rerun-if-changed=native/superlu");
    #[cfg(feature = "flexible-superlu")]
    build_superlu();
}

#[cfg(feature = "flexible-superlu")]
fn build_superlu() {
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("wasm32") {
        panic!("flexible-superlu is a native-only feature");
    }
    let root = std::path::Path::new("native/superlu");
    let src = root.join("vendor/SRC");
    let mut build = cc::Build::new();
    build
        .include(&src)
        .include(root.join("vendor/cblas"))
        .warnings(false)
        .opt_level(2)
        .std("c11");
    build.define("NO_TIMER", "1");
    // SuperLU's own C fallback BLAS avoids a runtime DLL/Python dependency.
    // No fast-math flags; the original ordering/drop/pivot policies are kept.
    let common = [
        "colamd",
        "dcomplex",
        "dmach",
        "get_perm_c",
        "heap_relax_snode",
        "ilu_heap_relax_snode",
        "ilu_relax_snode",
        "input_error",
        "memory",
        "mmd",
        "qselect",
        "relax_snode",
        "sp_coletree",
        "sp_ienv",
        "sp_preorder",
        "superlu_timer",
        "util",
        "mark_relax",
        "izmax1",
        "dzsum1",
    ];
    for file in std::fs::read_dir(&src).expect("vendored SuperLU sources") {
        let path = file.expect("source directory entry").path();
        if path.extension().is_some_and(|v| v == "c") {
            let stem = path.file_stem().unwrap().to_str().unwrap();
            if stem.starts_with('z') || stem.starts_with("ilu_z") || common.contains(&stem) {
                build.file(path);
            }
        }
    }
    for file in std::fs::read_dir(root.join("vendor/cblas")).expect("vendored reference BLAS") {
        let path = file.expect("BLAS source entry").path();
        if path.extension().is_some_and(|v| v == "c") {
            let stem = path.file_stem().unwrap().to_str().unwrap();
            if stem.starts_with('z')
                || stem.starts_with('d')
                || stem == "izamax"
                || stem == "idamax"
            {
                build.file(path);
            }
        }
    }
    build.file(root.join("bridge.c"));
    build.compile("metaclaw_superlu_601");
}
