//! Owned HFSS saved-network readback; the pure parser is shared without solver dependencies.
use metaclaw_contracts::ApiError;
pub use metaclaw_contracts::touchstone::{
    MAX_BYTES, MAX_PORTS, Network, parse, parse_with_ports, parse_with_si_frequencies,
};
use serde::{Deserialize, Serialize};
use std::{io::Read, path::PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReadRequest {
    pub exports_root: PathBuf,
    pub relative_file: String,
    pub expected_port_count: usize,
    pub expected_port_names: Option<Vec<String>>,
    pub expected_frequencies_hz: Vec<f64>,
    pub require_native_medium_rows: bool,
    pub declared_original_solve_id: String,
    pub declared_solution: String,
}
impl ReadRequest {
    pub fn read(&self) -> Result<(Network, String), ApiError> {
        if !self.exports_root.is_absolute()
            || !(1..=MAX_PORTS).contains(&self.expected_port_count)
            || (self.expected_port_count > 2 && self.expected_port_names.is_none())
            || self.relative_file.len() > 128
            || self.relative_file.contains(['/', '\\', ':'])
            || !self
                .relative_file
                .ends_with(&format!(".s{}p", self.expected_port_count))
            || !crate::protocol::is_identifier(&self.declared_original_solve_id)
            || self.declared_solution.is_empty()
            || self.declared_solution.len() > 256
            || self.expected_frequencies_hz.is_empty()
            || self.expected_frequencies_hz.len() > 100000
            || self
                .expected_frequencies_hz
                .iter()
                .any(|f| !f.is_finite() || *f <= 0.)
            || self
                .expected_frequencies_hz
                .windows(2)
                .any(|w| w[0] >= w[1])
        {
            return Err(ApiError::invalid("Invalid explicit saved-network binding"));
        }
        let path = self.exports_root.join(&self.relative_file);
        super::reject_links(&path).map_err(ApiError::invalid)?;
        let root = self.exports_root.canonicalize()?;
        let actual = path.canonicalize()?;
        if actual.parent() != Some(root.as_path()) || !actual.is_file() {
            return Err(ApiError::invalid("Network path escapes declared exports"));
        }
        let mut bytes = vec![];
        std::fs::File::open(&actual)?
            .take(MAX_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes.len() > MAX_BYTES {
            return Err(ApiError::invalid("Touchstone exceeds 8 MiB"));
        }
        let text = String::from_utf8(bytes).map_err(|e| ApiError::invalid(e.to_string()))?;
        let mut network =
            parse_with_ports(&text, self.expected_port_count).map_err(ApiError::invalid)?;
        if network.port_count != self.expected_port_count
            || self
                .expected_port_names
                .as_ref()
                .is_some_and(|p| !network.port_names_declared || p != &network.port_names)
            || network.frequencies_ghz.len() != self.expected_frequencies_hz.len()
            || network
                .frequencies_ghz
                .iter()
                .zip(&self.expected_frequencies_hz)
                .any(|(f, w)| (*f * 1e9 - *w).abs() > 1e-9 * w)
            || (self.require_native_medium_rows
                && (network.gamma_pairs_per_m.len() != network.frequencies_ghz.len()
                    || network.port_impedance_pairs_ohm.len() != network.frequencies_ghz.len()))
        {
            return Err(ApiError::invalid(
                "Saved network differs from explicit frequency/port/medium contract",
            ));
        }
        network.path = Some(actual.to_string_lossy().into_owned());
        Ok((network, text))
    }
}
