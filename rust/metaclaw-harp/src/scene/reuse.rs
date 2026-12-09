//! Exact host preparation reuse. No propagated state or result is cached.
use super::{PreparedScene, Result, SceneDeviceForward, ScenePlan};
use serde_json::Value;

/// Compare numeric payloads by their IEEE representation, including signed zero.
/// Integer identifiers remain exact integers; no digest or probabilistic key is used.
pub fn exact_json(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) if a.is_f64() || b.is_f64() => {
            a.is_f64() == b.is_f64() && a.as_f64().map(f64::to_bits) == b.as_f64().map(f64::to_bits)
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| exact_json(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| exact_json(a, b)))
        }
        _ => a == b,
    }
}

fn except(a: &Value, b: &Value, omitted: &[&str]) -> bool {
    let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
        return false;
    };
    a.keys()
        .chain(b.keys())
        .filter(|k| !omitted.contains(&k.as_str()))
        .all(|k| match (a.get(k), b.get(k)) {
            (Some(a), Some(b)) => exact_json(a, b),
            _ => false,
        })
}

pub(super) fn same_geometry(
    previous: &ScenePlan,
    scene: &Value,
    candidate: &Value,
    unaligned: bool,
) -> bool {
    previous.allow_unaligned == unaligned
        && exact_json(&previous.candidate, candidate)
        && except(&previous.scene, scene, &["frequencies_hz", "excitations"])
}

impl ScenePlan {
    /// Fully validate a new request while reusing already lowered geometric incidence.
    pub fn from_request_reusing(
        scene: &Value,
        candidate: Option<&Value>,
        settings: &Value,
        previous: Option<&Self>,
    ) -> Result<Self> {
        super::parse::plan_reusing(scene, candidate, settings, false, None, previous)
    }

    /// Deliberately narrow: sampled loss, fitted dispersion and changed spatial
    /// output supports require ordinary fresh preparation.
    pub fn can_retarget_preparation(&self, previous: &Self) -> bool {
        if self.plane_wave().is_some() || previous.plane_wave().is_some()
            || self.requires_multiport() || previous.requires_multiport()
            || self.settings.get("multi_device").is_some()
            || previous.settings.get("multi_device").is_some()
            || self.spectral.is_some() || previous.spectral.is_some()
            || !self.lumped_elements.is_empty() || !previous.lumped_elements.is_empty()
        {
            return false;
        }
        let source_keys = [
            "source_amplitude",
            "source_phase_rad",
            "source_frequency_hz",
            "source_width_hz",
        ];
        let source_only = self.dt.to_bits() == previous.dt.to_bits()
            && self.steps == previous.steps
            && exact_json(&self.candidate, &previous.candidate)
            && except(&previous.scene, &self.scene, &["excitations"])
            && except(&previous.settings, &self.settings, &source_keys);
        source_only
            || (!self.sampled_loss
                && !previous.sampled_loss
                && self.dispersive_materials.iter().all(Option::is_none)
                && previous.dispersive_materials.iter().all(Option::is_none)
                && match (previous.field_request(), self.field_request()) {
                    (None, None) => true,
                    (Some(a), Some(b)) => except(a, b, &["frequencies_hz"]),
                    _ => false,
                }
                && !self.power
                && !previous.power
                && self.copper_options.is_none()
                && previous.copper_options.is_none()
                && self.dt.to_bits() == previous.dt.to_bits()
                && self.steps == previous.steps
                && same_geometry(previous, &self.scene, &self.candidate, self.allow_unaligned)
                && except(
                    &previous.settings,
                    &self.settings,
                    &[
                        "source_amplitude",
                        "source_phase_rad",
                        "source_frequency_hz",
                        "source_width_hz",
                        "field_observer",
                    ],
                ))
    }

    /// The caller must establish `can_retarget_preparation`; no large arrays are
    /// copied. Their allocation and exact values are preserved.
    pub fn retarget_prepared(&self, previous: &Self, prepared: &mut PreparedScene) -> Result<()> {
        if !self.can_retarget_preparation(previous) {
            return Err("changed scene requires fresh preparation".into());
        }
        prepared.source = self.source;
        prepared.pulse = self.pulse_samples()?;
        prepared.frequencies = self.retarget_frequencies(prepared.forward_index);
        prepared.observer_frequencies = self.retarget_observer_frequencies(&prepared.frequencies);
        if let Some(observer) = &prepared.observer {
            let _ = self.field_support.set(observer.clone());
        }
        Ok(())
    }

    pub fn retarget_device_prepared(
        &self,
        previous: &Self,
        prepared: &mut SceneDeviceForward,
    ) -> Result<()> {
        if !self.can_retarget_preparation(previous) {
            return Err("changed scene requires fresh preparation".into());
        }
        prepared.source = self.source;
        prepared.pulse = self.pulse_samples()?;
        prepared.frequencies = self.retarget_frequencies(prepared.forward_index);
        prepared.observer_frequencies = self.retarget_observer_frequencies(&prepared.frequencies);
        if let Some(observer) = &prepared.observer {
            let _ = self.field_support.set(observer.clone());
        }
        Ok(())
    }

    fn retarget_frequencies(&self, index: usize) -> Vec<f64> {
        if self.sampled_loss {
            vec![self.frequencies[index]]
        } else {
            self.frequencies.clone()
        }
    }

    fn retarget_observer_frequencies(&self, frequencies: &[f64]) -> Vec<f64> {
        self.field.as_ref().map_or_else(Vec::new, |field| {
            if self.sampled_loss {
                frequencies
                    .iter()
                    .copied()
                    .filter(|f| field.frequencies.contains(f))
                    .collect()
            } else {
                field.frequencies.clone()
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn direct_comparison_preserves_signed_zero_and_large_integer_identity() {
        assert!(!exact_json(&json!(-0.0), &json!(0.0)));
        assert!(!exact_json(
            &json!(9007199254740992u64),
            &json!(9007199254740993u64)
        ));
        assert!(!exact_json(
            &json!(9007199254740993u64),
            &json!(9007199254740992.0f64)
        ));
        assert!(exact_json(&json!({"a":[1,2.0]}), &json!({"a":[1,2.0]})));
    }
}
