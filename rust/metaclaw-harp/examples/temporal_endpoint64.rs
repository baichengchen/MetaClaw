//! Same bounded fixtures as the integration tests, with retained release timing output.
include!("../tests/temporal_endpoint64.rs");
fn main() {
    partial_nonuniform_pla_cpml_endpoint_matches_monolithic();
    dipole24_endpoint_matches_native_source_and_preserves_input_clock();
}
