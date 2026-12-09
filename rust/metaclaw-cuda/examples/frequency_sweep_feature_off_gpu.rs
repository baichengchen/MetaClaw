//! Emit raw native fields from an existing fixture for base/work byte parity.
//! Build the same example against both source snapshots. The two runs must
//! use the same input fixture and their corresponding device builds.
#[path = "../../metaclaw-harp/tests/support/float64_fixture.rs"]
mod support;

use metaclaw_cuda::float64::{CudaNative, Mode};
use std::{
    error::Error,
    fs,
    io::{BufWriter, Write},
    path::Path,
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: frequency_sweep_feature_off_gpu FIXTURE PTX NEW_OUTPUT".into());
    }
    let fixture = support::Fixture::parse(&fs::read_to_string(&args[1])?);
    let ptx = fs::read_to_string(&args[2])?;
    let config = fixture.config(false);
    let mut native = CudaNative::new(Mode::Direct(&config), &ptx, 0, 64 << 20)?;
    let result = (|| -> Result<(), Box<dyn Error>> {
        let file = fs::File::create_new(Path::new(&args[3]))?;
        let mut out = BufWriter::new(file);
        for _ in &fixture.direct_pulse {
            native.advance(1, || false)?;
            let state = native.diagnostic_state()?;
            for a in [&state.e[..], &state.h, &state.he, &state.hh, &state.port] {
                for value in a {
                    out.write_all(&value.to_le_bytes())?;
                }
            }
            for z in state.port_dft.iter().chain(&state.observer_dft) {
                out.write_all(&z.re.to_le_bytes())?;
                out.write_all(&z.im.to_le_bytes())?;
            }
            for samples in state.observer_samples {
                out.write_all(&samples.to_le_bytes())?;
            }
            for value in state.history.iter().flatten() {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        out.flush()?;
        Ok(())
    })();
    let cleanup = native.close();
    result?;
    cleanup?;
    Ok(())
}
