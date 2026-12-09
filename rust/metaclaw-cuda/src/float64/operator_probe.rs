//! One-step diagnostic action on prescribed vectors; no production warm start.
use super::{ApiError, CudaNative, Mode, invalid};
use metaclaw_harp::float64::executor::{Config, State};

impl CudaNative {
    /// Apply the existing Direct GPU step once to deterministic E/H/CPML
    /// vectors. The owner is always closed here. This diagnostic is separate
    /// from candidate execution, which still starts with zero transient state.
    #[allow(clippy::too_many_arguments)]
    pub fn direct_operator_probe(
        config: Config<'_>,
        ptx: &str,
        device: i32,
        cap: usize,
        e: &[f64],
        h: &[f64],
        he: &[f64],
        hh: &[f64],
    ) -> Result<State, ApiError> {
        config
            .validate()
            .map_err(|e| invalid(format!("Direct probe configuration: {e:?}")))?;
        let ne = config.layout.count(true);
        let nh = config.layout.count(false);
        if e.len() != ne
            || h.len() != nh
            || he.len() != 2 * ne
            || hh.len() != 2 * nh
            || [e, h, he, hh]
                .iter()
                .any(|a| a.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid(
                "Direct probe requires finite full-grid E/H/CPML vectors",
            ));
        }
        let mut owner = Self::new(Mode::Direct(&config), ptx, device, cap)?;
        let result = (|| {
            for (i, values) in [e, h, he, hh].iter().enumerate() {
                owner.buffers.write_probe_field(&owner.arena, i, values)?;
            }
            owner.advance(1, || false)?;
            owner.diagnostic_state()
        })();
        owner.close()?;
        result
    }
}
