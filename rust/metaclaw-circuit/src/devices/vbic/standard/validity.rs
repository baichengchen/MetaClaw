use super::*;

/// Explicit prospective screening limits, never an assertion of fitted accuracy.
/// Signed terminal current includes displacement current; no positive-Ic rule.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ProspectiveNumericalRegion {
    pub name: String,
    pub provenance: String,
    pub external_vbe_v: [f64; 2],
    pub external_vce_v: [f64; 2],
    pub junction_temperature_k: [f64; 2],
    pub signed_total_collector_current_a: [f64; 2],
    pub maximum_frequency_hz: f64,
}
impl ProspectiveNumericalRegion {
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty()
            || self.provenance.trim().is_empty()
            || self.name.len() > 4096
            || self.provenance.len() > 16384
        {
            return Err(Error::InvalidInput(
                "named numerical-region provenance required".into(),
            ));
        }
        for bounds in [
            self.external_vbe_v,
            self.external_vce_v,
            self.junction_temperature_k,
            self.signed_total_collector_current_a,
        ] {
            finite(&bounds)?;
            if bounds[0] >= bounds[1] {
                return Err(Error::InvalidInput("strict finite region interval".into()));
            }
        }
        if self.junction_temperature_k[0] < 173.15
            || self.junction_temperature_k[1] > 773.15
            || !self.maximum_frequency_hz.is_finite()
            || self.maximum_frequency_hz <= 0.
        {
            return Err(Error::InvalidInput(
                "prospective region outside mathematical/frequency admission".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StandardStressReport {
    pub compatibility_profile: Option<Bfq790CompatibilityProfile>,
    pub thermal_profile: ThermalProfile,
    pub voltage_and_current_scope: String,
    pub within_numerical_region: bool,
    pub numerical_region: Option<ProspectiveNumericalRegion>,
    pub evidence_tier: String,
    pub manufacturer_fit_box: Option<serde_json::Value>,
    pub vendor_ratings: serde_json::Value,
    pub external_vbe_v: f64,
    pub external_vce_v: f64,
    pub junction_temperature_k: f64,
    pub conduction_collector_current_a: f64,
    pub signed_total_collector_current_a: f64,
    pub supplied_total_collector_current: bool,
    pub violations: Vec<String>,
    pub native_qualified: bool,
    pub silicon_qualified: bool,
}
impl StandardVbicParameters {
    pub fn stress(
        &self,
        state: &[f64],
        ambient: f64,
        total: Option<f64>,
    ) -> Result<StandardStressReport> {
        let value = self.evaluate(state, ambient)?;
        let total_current = total.unwrap_or(value.current[0]);
        finite(&[total_current])?;
        let vbe = state[1] - state[2];
        let vce = state[0] - state[2];
        let mut violations = Vec::new();
        if let Some(region) = &self.numerical_region {
            region.validate()?;
            for (name, value, bounds) in [
                ("external VBE", vbe, region.external_vbe_v),
                ("external VCE", vce, region.external_vce_v),
                (
                    "junction temperature",
                    value.temperature_k,
                    region.junction_temperature_k,
                ),
                (
                    "signed total collector current",
                    total_current,
                    region.signed_total_collector_current_a,
                ),
            ] {
                if !(bounds[0]..=bounds[1]).contains(&value) {
                    violations.push(format!("{name} outside prospective numerical region"));
                }
            }
        } else {
            violations.push("no named prospective numerical region supplied".into());
        }
        Ok(StandardStressReport {
            compatibility_profile:self.compatibility_profile(),
            thermal_profile:self.thermal_profile,
            voltage_and_current_scope:"four-terminal intrinsic-core boundary; external package SOT89 currents include additional package storage and require the explicit lead-inductor binding".into(),
            within_numerical_region: violations.is_empty(),
            numerical_region: self.numerical_region.clone(),
            evidence_tier: "prospective Rust numerical screening only".into(),
            manufacturer_fit_box: None,
            vendor_ratings: if self.compatibility_profile().is_some() {
                serde_json::json!({"source":"Infineon BFQ790 datasheet rev2.0 2017-02-16, printed p3 Table2", "collector_emitter_voltage_V_at_case25C":6.1,"collector_emitter_voltage_V_at_case40C":5.1,"collector_base_voltage_V":18.,"minimum_instantaneous_total_reverse_VBE_V":-2.,"maximum_instantaneous_total_collector_current_A":0.6,"maximum_DC_collector_current_A":0.3,"maximum_DC_base_current_A":0.01,"maximum_junction_temperature_K":423.15,"case_temperature_K":[233.15,378.15],"dissipation_W_at_solder_temperature_C_at_most112_5":1.5,"RF_input_dBm_requires_matched_ports":18.,"conditions":"No temperature extrapolation; temperature/dissipation/current conditions apply jointly; see original ratings and derating curve","used_as_rectangular_fit_box":false})
            } else {
                serde_json::Value::Null
            },
            external_vbe_v: vbe,
            external_vce_v: vce,
            junction_temperature_k: value.temperature_k,
            conduction_collector_current_a: value.current[0],
            signed_total_collector_current_a: total_current,
            supplied_total_collector_current: total.is_some(),
            violations,
            native_qualified: false,
            silicon_qualified: false,
        })
    }
}
