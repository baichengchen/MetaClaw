//! Bounded source/deck preparation and readback checks. Never launches Xyce.
mod coax_positive_rlc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    coax_positive_rlc::run()
}
