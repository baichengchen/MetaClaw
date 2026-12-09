//! U7 wave-port arithmetic fixture. Run only under the shared GPU lease.
use metaclaw_harp::wave_port::{cpu::arithmetic_fixture, full_wave::ModeFamily};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ptx = std::fs::read_to_string(
        std::env::args()
            .nth(1)
            .ok_or("Expected the built PTX path.")?,
    )?;
    let (mesh, profiles, source, record) = arithmetic_fixture(ModeFamily::Te, 1)?;
    let (field, trace, identical) =
        metaclaw_cuda::wave_port::arithmetic(&mesh, &source, &record, &profiles, &ptx)?;
    println!(
        "FP64 relative field error {field:.17e}; record error {trace:.17e}; repeated trajectory bitwise {identical}"
    );
    if field > 1e-11 || trace > 1e-11 || !identical {
        return Err("FP64 arithmetic gate failed.".into());
    }
    let fp32 = metaclaw_cuda::wave_port::arithmetic_fp32(&ptx, &source)?;
    println!("FP32 array relative record error {fp32:.17e}");
    if fp32 > 2e-6 {
        return Err("FP32 arithmetic gate failed.".into());
    }
    Ok(())
}
