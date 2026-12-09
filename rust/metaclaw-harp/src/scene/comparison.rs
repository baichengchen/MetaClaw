//! Comparison of the actual complete application extraction, including sparse
//! field frequencies normalized against the complete source roster by write().
use crate::observe::Complex64 as C;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub use crate::local_coupling::qualification::Difference;
use crate::local_coupling::qualification::{Spectra, compare};
use serde_json::Value;

pub struct Comparison {
    rf: Spectra,
    fields: Option<Spectra>,
    observer: Value,
}
fn numbers(value: &Value) -> Result<Vec<f64>> {
    value
        .as_array()
        .ok_or("numeric array required")?
        .iter()
        .map(|x| {
            x.as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| "finite number required".into())
        })
        .collect()
}
fn complex(value: &Value) -> Result<C> {
    let v = numbers(value)?;
    if v.len() != 2 {
        return Err("complex pair required".into());
    }
    Ok(C { re: v[0], im: v[1] })
}
impl Comparison {
    /// Only a read-only numerical view. External data cannot produce an in-
    /// process worker admission token; the worker constructs those after close.
    pub fn from_completed(result: &Value) -> Result<Self> {
        if result["schema"] != "metaclaw.rust-scene-native-result/1"
            || result["status"] != "completed"
        {
            return Err("completed general result required".into());
        }
        let frequencies = numbers(&result["frequencies_hz"])?;
        let s11 = result["s11"]
            .as_array()
            .ok_or("S11 required")?
            .iter()
            .map(complex)
            .collect::<Result<Vec<_>>>()?;
        let rows = result["native_forwards"]
            .as_array()
            .filter(|r| !r.is_empty())
            .ok_or("native forwards required")?;
        let steps = usize::try_from(
            rows[0]["completed_steps"]
                .as_u64()
                .ok_or("native clock required")?,
        )?;
        if steps == 0
            || frequencies.is_empty()
            || frequencies.iter().any(|f| *f <= 0.)
            || frequencies.windows(2).any(|f| f[0] >= f[1])
            || s11.len() != frequencies.len()
            || rows.iter().any(|r| {
                r["completed_steps"].as_u64() != Some(steps as u64)
                    || r["fresh_solve_counter"] != 1
                    || r["gpu_fence_verified"] != true
            })
        {
            return Err("incomplete fresh native clocks".into());
        }
        let rf = Spectra {
            s11,
            fields: vec![],
            magnetic: vec![],
            frequencies,
            completed_steps: steps,
        };
        let fields = if result["field_observations"].is_null() {
            None
        } else {
            let field = &result["field_observations"];
            let observer = &field["observer"];
            let frequencies = numbers(&observer["frequencies_hz"])?;
            let components = observer["components"]
                .as_array()
                .ok_or("components required")?;
            let values = field["values"].as_array().ok_or("field values required")?;
            if field["source_valid"]
                .as_array()
                .is_none_or(|v| v.len() != frequencies.len() || v.iter().any(|v| v != true))
                || field["sample_count"].as_u64() != Some(steps as u64)
                || values.len()
                    != observer["points"]
                        .as_array()
                        .ok_or("points required")?
                        .len()
            {
                return Err("invalid field coverage".into());
            }
            let mut raw = vec![];
            let mut magnetic = vec![];
            for point in values {
                let point = point
                    .as_array()
                    .filter(|v| v.len() == components.len())
                    .ok_or("component count")?;
                for (component, entry) in components.iter().zip(point) {
                    let name = component.as_str().ok_or("component name")?;
                    if !["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"].contains(&name) {
                        return Err("component name".into());
                    }
                    magnetic.push(name.starts_with('H'));
                    let entries = entry
                        .as_array()
                        .filter(|v| v.len() == frequencies.len())
                        .ok_or("field frequency count")?;
                    for entry in entries {
                        raw.push(complex(entry)?);
                    }
                }
            }
            let s11 = frequencies
                .iter()
                .map(|f| {
                    rf.frequencies
                        .iter()
                        .position(|x| x == f)
                        .map(|i| rf.s11[i])
                        .ok_or_else(|| "foreign field frequency".into())
                })
                .collect::<Result<Vec<_>>>()?;
            Some(Spectra {
                s11,
                fields: raw,
                magnetic,
                frequencies,
                completed_steps: steps,
            })
        };
        Ok(Self {
            rf,
            fields,
            observer: result["field_observations"]["observer"].clone(),
        })
    }
    pub fn versus(&self, reference: &Self) -> Result<Difference> {
        if self.observer != reference.observer {
            return Err("different physical observer contract".into());
        }
        let mut difference =
            compare(&reference.rf, &self.rf).map_err(|e| format!("RF mode comparison: {e:?}"))?;
        difference.field_group_relative_max = match (&reference.fields, &self.fields) {
            (None, None) => 0.,
            (Some(a), Some(b)) => {
                compare(a, b)
                    .map_err(|e| format!("field mode comparison: {e:?}"))?
                    .field_group_relative_max
            }
            _ => return Err("mismatched requested field roster".into()),
        };
        Ok(difference)
    }
}

/// Original complete-trajectory gate, bound to the validated node policy.
/// Passing this comparison does not establish native ownership or accuracy.
pub fn admitted_outputs(d: &Difference, h: &Difference, policy: &super::modes::Policy) -> bool {
    let limit = policy.trajectory_limit();
    [d.complex_s11_max, h.complex_s11_max]
        .into_iter()
        .all(|x| x.is_finite() && x >= 0. && x <= limit)
        && [d.field_group_relative_max, h.field_group_relative_max]
            .into_iter()
            .all(|x| x.is_finite() && (0. ..=0.05).contains(&x))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn result() -> Value {
        json!({"schema":"metaclaw.rust-scene-native-result/1","status":"completed","frequencies_hz":[1.,2.,3.],
            "s11":[[0.1,0.2],[0.2,0.3],[0.3,0.4]],"native_forwards":[{"completed_steps":20,"fresh_solve_counter":1,"gpu_fence_verified":true}],
            "field_observations":{"sample_count":20,"source_valid":[true],"observer":{"frequencies_hz":[2.],"components":["Ex","Hx"],"points":[{"id":"p","position_m":[1.,2.,3.]}]},
                "values":[[[[2.,0.]],[[0.01,0.]]]]}})
    }
    #[test]
    fn sparse_fields_use_separate_e_h_norms_and_exact_observer_identity() {
        let base = result();
        let reference = Comparison::from_completed(&base).unwrap();
        let mut other = base.clone();
        other["field_observations"]["values"][0][1][0][0] = json!(0.0104);
        let delta = Comparison::from_completed(&other)
            .unwrap()
            .versus(&reference)
            .unwrap();
        assert!((delta.field_group_relative_max - 0.04).abs() < 1e-14);
        assert_eq!(delta.complex_s11_max, 0.);
        other["field_observations"]["observer"]["points"][0]["position_m"][0] = json!(1.01);
        assert!(
            Comparison::from_completed(&other)
                .unwrap()
                .versus(&reference)
                .is_err()
        );
        other = base.clone();
        other["field_observations"]["source_valid"][0] = json!(false);
        assert!(Comparison::from_completed(&other).is_err());
        other = base;
        other["native_forwards"][0]["fresh_solve_counter"] = json!(2);
        assert!(Comparison::from_completed(&other).is_err());
    }
    #[test]
    fn original_gate_requires_both_references_and_outputs_with_fixed_policy() {
        let port = super::super::modes::Policy::parse(&json!({"harp_mode":"hybrid"})).unwrap();
        let nodes = super::super::modes::Policy::parse(&json!({"harp_mode":"hybrid","native_response":{"schema":"metaclaw.harp-native-response/1","interior_nodes":[[3,3,3]],"trajectory_complex_s_limit":0.03}})).unwrap();
        let ok = Difference {
            complex_s11_max: 0.009,
            field_group_relative_max: 0.049,
        };
        assert!(admitted_outputs(&ok, &ok, &port));
        let s = Difference {
            complex_s11_max: 0.011,
            field_group_relative_max: 0.,
        };
        assert!(!admitted_outputs(&ok, &s, &port));
        assert!(admitted_outputs(&ok, &s, &nodes));
        for value in [0.051, f64::NAN, f64::INFINITY, -0.01] {
            let bad = Difference {
                complex_s11_max: 0.,
                field_group_relative_max: value,
            };
            assert!(!admitted_outputs(&bad, &ok, &nodes));
            assert!(!admitted_outputs(&ok, &bad, &nodes));
        }
    }
}
