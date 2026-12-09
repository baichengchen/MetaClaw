//! Native fail-closed validation of finite and nonfinite dynamic-state arrays.
use metaclaw_cuda::{artifact::write_json, driver::KernelArena};
use serde_json::json;
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("finite_check PTX NEW_RECEIPT.json".into());
    }
    let mut a = KernelArena::create(0)?;
    let module = a.load_ptx(&std::fs::read_to_string(&args[1])?)?;
    let flag = a.upload(&[0; 4])?;
    let mut rows = Vec::new();
    for width in [4u64, 8] {
        for (name, value, expected) in [
            ("finite", 1.25, 0),
            ("positive_infinity", f64::INFINITY, 1),
            ("nan", f64::NAN, 1),
            ("negative_infinity", f64::NEG_INFINITY, 1),
        ] {
            let values = if width == 4 {
                (value as f32).to_ne_bytes().to_vec()
            } else {
                value.to_ne_bytes().to_vec()
            };
            let data = a.upload(&values)?;
            let words = [a.pointer(data)?, 1, width, a.pointer(flag)?];
            let descriptor = a.upload(
                &words
                    .iter()
                    .flat_map(|w| w.to_ne_bytes())
                    .collect::<Vec<_>>(),
            )?;
            a.zero(flag)?;
            // SAFETY: Exact one-element buffer of selected float width, owned aligned flag.
            unsafe {
                a.launch_descriptor(module, "harp_rust_finite", descriptor, 1)?;
            }
            let observed = a.read(flag)?;
            assert_eq!(observed, [expected, 0, 0, 0]);
            rows.push(
                json!({"width":width,"case":name,"expected":expected,"observed":observed[0]}),
            );
        }
    }
    a.close()?;
    write_json(
        std::path::Path::new(&args[2]),
        &json!({"passed":true,"rows":rows,"explicit_fence_and_close":true}),
    )?;
    Ok(())
}
