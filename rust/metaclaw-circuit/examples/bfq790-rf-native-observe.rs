//! Fixed original-card BFQ790 native trace observation. No solver or vendor launch.
use metaclaw_circuit::{DaeModel, Error, Result, devices::vbic::standard::*, job};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
#[path = "bfq790_rf_native_observe/binary.rs"]
mod binary;
#[path = "bfq790_rf_native_observe/compare.rs"]
mod compare;
#[path = "bfq790_rf_native_observe/continuous.rs"]
mod continuous;
#[path = "bfq790_rf_native_observe/observe.rs"]
mod observe;
#[path = "bfq790_rf/role_json.rs"]
mod role_json;
#[path = "bfq790_rf_native_observe/signal.rs"]
mod signal;
#[path = "bfq790_rf_native_observe/startup.rs"]
mod startup;
fn invalid(s: &str) -> Error {
    Error::InvalidInput(s.into())
}
fn io(e: std::io::Error) -> Error {
    invalid(&format!("owned trace I/O: {e}"))
}
fn need(ok: bool, msg: &str) -> Result<()> {
    if ok { Ok(()) } else { Err(invalid(msg)) }
}
const F: f64 = 2e6;
const PERIOD: f64 = 5e-7;
const PEAK: f64 = 0.001;
fn source_readback(value: f64, time: f64, ambient_c: f64) -> Result<f64> {
    need(
        value.is_finite() && time.is_finite() && ambient_c == 25.,
        "source finite/context units",
    )?;
    let error = (value - PEAK * (std::f64::consts::TAU * F * time).cos()).abs();
    need(error <= 1e-12 + 1e-9 * PEAK, "actual source/known phase")?;
    Ok(error)
}
#[cfg(test)]
mod source_tests {
    use super::*;
    #[test]
    fn exact_phase_and_native_ambient_refusals() {
        for t in [0., PERIOD / 4., PERIOD / 2., 1e-5] {
            source_readback(PEAK * (std::f64::consts::TAU * F * t).cos(), t, 25.).unwrap();
        }
        assert!(source_readback(-PEAK, 0., 25.).is_err());
        assert!(source_readback(PEAK, 0., 298.15).is_err());
        assert!(source_readback(f64::NAN, 0., 25.).is_err());
    }
    #[test]
    fn no_unlisted_native_profile() {
        let x = json!({"schema":"metaclaw.bfq790-native-rf-observation/1","case_id":"format_cost_pilot","rf_spec":"X","public_request":"X","binding":"X","native_raw":"X","model_file":"X","native_model108":"X","maximum_raw_bytes":2147483648u64,"maximum_tail_bytes":100});
        let mut c: Contract = serde_json::from_value(x).unwrap();
        c.controls().unwrap();
        c.case_id = "automatic_retry".into();
        assert!(c.controls().is_err());
        c.case_id = "reference_fine".into();
        c.maximum_raw_bytes += 1;
        assert!(c.controls().is_err());
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Contract {
    schema: String,
    case_id: String,
    rf_spec: PathBuf,
    public_request: PathBuf,
    binding: PathBuf,
    native_raw: PathBuf,
    model_file: PathBuf,
    native_model108: PathBuf,
    maximum_raw_bytes: u64,
    maximum_tail_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    guard_tail_profile: Option<GuardTailProfile>,
}
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
enum GuardTailProfile {
    #[serde(rename = "tight_guard_tail_01")]
    TightGuardTail01,
    #[serde(rename = "balanced_guard_tail_01")]
    BalancedGuardTail01,
}
impl Contract {
    fn controls(&self) -> Result<(f64, f64, bool)> {
        if self.schema == "metaclaw.bfq790-native-rf-observation/4" {
            need(
                self.case_id == "balanced_guard_tail_01"
                    && self.guard_tail_profile == Some(GuardTailProfile::BalancedGuardTail01),
                "closed balanced guarded profile4",
            )?;
            self.storage_controls()?;
            return Ok((128.25 * PERIOD, PERIOD / 4096., true));
        }
        if self.schema == "metaclaw.bfq790-native-rf-observation/2" {
            need(
                self.case_id == "tight_guard_tail_01"
                    && self.guard_tail_profile == Some(GuardTailProfile::TightGuardTail01),
                "closed native guarded profile",
            )?;
            self.storage_controls()?;
            return Ok((128.25 * PERIOD, PERIOD / 4096., true));
        }
        need(
            self.guard_tail_profile.is_none(),
            "legacy native profile has no guard-tail override",
        )?;
        let (cycles, steps, pilot) = match self.case_id.as_str() {
            "format_cost_pilot" => (128., 512., true),
            "reference_coarse" => (1024., 512., false),
            "reference_middle" => (1024., 1024., false),
            "reference_fine" => (1024., 2048., false),
            _ => return Err(invalid("closed native case roster")),
        };
        need(
            self.schema == "metaclaw.bfq790-native-rf-observation/1"
                && self.maximum_raw_bytes > 0
                && self.maximum_raw_bytes <= 2 << 30
                && self.maximum_tail_bytes > 0
                && self.maximum_tail_bytes <= 384 << 20,
            "typed source/storage controls",
        )?;
        Ok((cycles * PERIOD, PERIOD / steps, pilot))
    }
    fn storage_controls(&self) -> Result<()> {
        need(
            self.maximum_raw_bytes > 0
                && self.maximum_raw_bytes <= 2 << 30
                && self.maximum_tail_bytes > 0
                && self.maximum_tail_bytes <= 384 << 20,
            "typed guarded storage controls",
        )
    }
    fn guarded(&self) -> bool {
        self.guard_tail_profile.is_some()
    }
    fn balanced(&self) -> bool {
        self.guard_tail_profile == Some(GuardTailProfile::BalancedGuardTail01)
    }
    fn accuracy(&self) -> (f64, f64, f64) {
        if self.balanced() {
            (1e-12, 1e-12, 1e-10)
        } else {
            (1e-13, 1e-17, 1e-15)
        }
    }
    fn observation_stop(&self) -> Result<f64> {
        let (stop, _, _) = self.controls()?;
        Ok(if self.guarded() { 128. * PERIOD } else { stop })
    }
    fn validate_trace_extent(&self, end: f64, maximum_step: f64) -> Result<()> {
        let (stop, hmax, _) = self.controls()?;
        need(
            end.is_finite()
                && maximum_step.is_finite()
                && (end - stop).abs() <= 1e-15 + 2e-12 * end.abs().max(stop.abs())
                && maximum_step <= hmax * (1. + 1e-8) + 1e-18,
            "normal exactTSTOP/maxstep",
        )
    }
    fn guard_record(&self) -> Result<Value> {
        let (stop, step, _) = self.controls()?;
        let (reltol, abstol, vntol) = self.accuracy();
        need(
            self.guarded(),
            "guard record only for explicit guarded profile",
        )?;
        Ok(
            json!({"profile":self.guard_tail_profile,"native_TSTOP_cycles":128.25,"native_TSTOP_s":stop,
            "fixed_observation_window_cycles":[126,128],"fixed_observation_window_s":[126.*PERIOD,128.*PERIOD],
            "MAXSTEP_s":step,"reltol":reltol,"abstol_A":abstol,"vntol_V":vntol,
            "chgtol_C":1e-14,"trtol":7,"method":"gear","maxord":2,"itl1":500,"itl4":500,"bypass":0,"gmin":0,
            "window_selected_from_outputs":false,"same_profile_h_convergence_established":false}),
        )
    }
    fn validate_guarded_deck(&self, deck: &str) -> Result<Value> {
        self.guard_record()?;
        let (reltol, abstol, vntol) = self.accuracy();
        let lines = deck
            .lines()
            .filter(|s| s.starts_with(".options "))
            .collect::<Vec<_>>();
        need(lines.len() == 1, "one guarded options declaration")?;
        let mut values = std::collections::BTreeMap::new();
        for word in lines[0].split_whitespace().skip(1) {
            let (key, value) = word
                .split_once('=')
                .ok_or_else(|| invalid("guarded options syntax"))?;
            need(
                values.insert(key, value).is_none(),
                "duplicate guarded option",
            )?;
        }
        need(
            values.len() == 12 && values.get("method") == Some(&"gear"),
            "exact guarded option roster/method",
        )?;
        for (key, expected) in [
            ("tnom", 25.),
            ("reltol", reltol),
            ("abstol", abstol),
            ("vntol", vntol),
            ("chgtol", 1e-14),
            ("trtol", 7.),
            ("gmin", 0.),
            ("bypass", 0.),
            ("itl1", 500.),
            ("itl4", 500.),
            ("maxord", 2.),
        ] {
            let raw = values
                .get(key)
                .ok_or_else(|| invalid("missing guarded option"))?;
            let actual =
                metaclaw_contracts::native_quantity::scalar(raw).map_err(|e| invalid(&e))?;
            need(
                actual.is_finite() && actual == expected,
                "guarded option changed/nonfinite/underflow",
            )?;
        }
        let times = deck
            .lines()
            .filter(|s| s.starts_with("tran "))
            .collect::<Vec<_>>();
        need(times.len() == 1, "one guarded native time declaration")?;
        let words = times[0].split_whitespace().collect::<Vec<_>>();
        need(
            words.len() == 5 && words[3] == "0",
            "guarded no-UIC time syntax",
        )?;
        for (index, expected) in [
            (1, PERIOD / 512.),
            (2, 128.25 * PERIOD),
            (4, PERIOD / 4096.),
        ] {
            let actual = metaclaw_contracts::native_quantity::scalar(words[index])
                .map_err(|e| invalid(&e))?;
            need(
                actual.is_finite() && actual == expected,
                "guarded native time changed/nonfinite/underflow",
            )?;
        }
        Ok(
            json!({"policy":self.guard_record()?,"options_source":lines[0],"time_source":times[0],"all_frozen_controls_verified":true}),
        )
    }
}
#[cfg(test)]
mod guard_tail_tests {
    use super::*;
    fn contract() -> Contract {
        serde_json::from_value(json!({"schema":"metaclaw.bfq790-native-rf-observation/2","case_id":"tight_guard_tail_01",
        "rf_spec":"C:/unit/spec","public_request":"C:/unit/request","binding":"C:/unit/binding","native_raw":"C:/unit/raw",
        "model_file":"C:/unit/model","native_model108":"C:/unit/108","maximum_raw_bytes":2147483648_u64,
        "maximum_tail_bytes":1048576,"guard_tail_profile":"tight_guard_tail_01"})).unwrap()
    }
    fn deck() -> String {
        format!(
            ".options tnom=25 reltol=1e-13 abstol=1e-17 vntol=1e-15 chgtol=1e-14 trtol=7 gmin=0 bypass=0 itl1=500 itl4=500 method=gear maxord=2\ntran {:.17e} {:.17e} 0 {:.17e}\n",
            PERIOD / 512.,
            128.25 * PERIOD,
            PERIOD / 4096.
        )
    }
    #[test]
    fn guarded_trace_stop_and_fixed_window_are_distinct_and_source_bound() {
        let c = contract();
        let (end, h, pilot) = c.controls().unwrap();
        assert_eq!(end, 128.25 * PERIOD);
        assert_eq!(h, PERIOD / 4096.);
        assert!(pilot);
        assert_eq!(c.observation_stop().unwrap(), 128. * PERIOD);
        c.validate_trace_extent(end, h).unwrap();
        assert!(
            c.validate_trace_extent(c.observation_stop().unwrap(), h)
                .is_err()
        );
        assert!(c.validate_trace_extent(end, h * 1.01).is_err());
        assert!(c.validate_trace_extent(f64::NAN, h).is_err());
        let proof = c.validate_guarded_deck(&deck()).unwrap();
        assert_eq!(
            proof["policy"]["fixed_observation_window_cycles"],
            json!([126, 128])
        );
        assert_eq!(proof["policy"]["native_TSTOP_cycles"], 128.25);
        assert_eq!(proof["policy"]["window_selected_from_outputs"], false);
        for (from, to) in [
            ("reltol=1e-13", "reltol=1e-10"),
            ("abstol=1e-17", "abstol=1e-14"),
            ("vntol=1e-15", "vntol=1e-12"),
            ("chgtol=1e-14", "chgtol=1e-13"),
            ("trtol=7", "trtol=1"),
            ("method=gear", "method=trap"),
            ("bypass=0", "bypass=1"),
            ("itl4=500", "itl4=1000"),
            ("reltol=1e-13", "reltol=NaN"),
            ("reltol=1e-13", "reltol=1e-999"),
            ("gmin=0", "gmin=1e-999"),
        ] {
            assert!(c.validate_guarded_deck(&deck().replace(from, to)).is_err());
        }
        for bad in [
            deck() + ".options reltol=1e-13\n",
            deck().replace("trtol=7 ", ""),
            deck().replace("tnom=25", "tnom=25 hidden_window=127"),
            deck().replace("gmin=0", "gmin=0 gmin=0"),
        ] {
            assert!(c.validate_guarded_deck(&bad).is_err());
        }
        let time = deck().lines().last().unwrap().to_string();
        let changed = format!(
            "tran {:.17e} {:.17e} 0 {:.17e}",
            PERIOD / 512.,
            128. * PERIOD,
            PERIOD / 4096.
        );
        assert!(
            c.validate_guarded_deck(&deck().replace(&time, &changed))
                .is_err()
        );
    }
    #[test]
    fn old_native_profiles_keep_their_wire_and_do_not_gain_guard_overrides() {
        for (name, cycles, steps) in [
            ("format_cost_pilot", 128., 512.),
            ("reference_coarse", 1024., 512.),
            ("reference_middle", 1024., 1024.),
            ("reference_fine", 1024., 2048.),
        ] {
            let mut c = contract();
            c.schema = "metaclaw.bfq790-native-rf-observation/1".into();
            c.case_id = name.into();
            c.guard_tail_profile = None;
            assert_eq!(c.controls().unwrap().0, cycles * PERIOD);
            assert_eq!(c.controls().unwrap().1, PERIOD / steps);
            assert_eq!(c.observation_stop().unwrap(), cycles * PERIOD);
            assert!(
                serde_json::to_value(&c)
                    .unwrap()
                    .get("guard_tail_profile")
                    .is_none()
            );
            c.guard_tail_profile = Some(GuardTailProfile::TightGuardTail01);
            assert!(c.controls().is_err());
        }
        let mut c = contract();
        c.guard_tail_profile = None;
        assert!(c.controls().is_err());
        let mut c = contract();
        c.schema = "metaclaw.bfq790-native-rf-observation/1".into();
        assert!(c.controls().is_err());
        let mut c = contract();
        c.case_id = "format_cost_pilot".into();
        assert!(c.controls().is_err());
    }
    fn balanced() -> Contract {
        let mut c = contract();
        c.schema = "metaclaw.bfq790-native-rf-observation/4".into();
        c.case_id = "balanced_guard_tail_01".into();
        c.guard_tail_profile = Some(GuardTailProfile::BalancedGuardTail01);
        c
    }
    #[test]
    fn balanced_profile4_changes_only_declared_accuracy_and_keeps_failed3_exact() {
        let old = contract();
        let new = balanced();
        assert_eq!(old.controls().unwrap(), new.controls().unwrap());
        assert_eq!(
            old.observation_stop().unwrap(),
            new.observation_stop().unwrap()
        );
        let mut a = old.guard_record().unwrap();
        let mut b = new.guard_record().unwrap();
        assert_eq!(a["profile"], "tight_guard_tail_01");
        assert_eq!(
            (
                a["reltol"].clone(),
                a["abstol_A"].clone(),
                a["vntol_V"].clone()
            ),
            (json!(1e-13), json!(1e-17), json!(1e-15))
        );
        assert_eq!(b["profile"], "balanced_guard_tail_01");
        assert_eq!(
            (
                b["reltol"].clone(),
                b["abstol_A"].clone(),
                b["vntol_V"].clone()
            ),
            (json!(1e-12), json!(1e-12), json!(1e-10))
        );
        for key in ["profile", "reltol", "abstol_A", "vntol_V"] {
            a.as_object_mut().unwrap().remove(key);
            b.as_object_mut().unwrap().remove(key);
        }
        assert_eq!(a, b);
        assert_eq!(old.accuracy(), (1e-13, 1e-17, 1e-15));
    }
    #[test]
    fn balanced4_deck_accepts_equivalent_literals_and_refuses_changed_or_old_controls() {
        let c = balanced();
        let new = deck().replace(
            "reltol=1e-13 abstol=1e-17 vntol=1e-15",
            "reltol=1e-12 abstol=1e-12 vntol=1e-10",
        );
        c.validate_guarded_deck(&new).unwrap();
        c.validate_guarded_deck(&new.replace("reltol=1e-12", "reltol=0.000000000001"))
            .unwrap();
        assert!(c.validate_guarded_deck(&deck()).is_err());
        assert!(contract().validate_guarded_deck(&new).is_err());
        for (from, to) in [
            ("reltol=1e-12", "reltol=1e-13"),
            ("abstol=1e-12", "abstol=1e-17"),
            ("vntol=1e-10", "vntol=1e-15"),
            ("reltol=1e-12", "reltol=NaN"),
            ("reltol=1e-12", "reltol=1e-999"),
            ("gmin=0", "gmin=1e-999"),
            ("bypass=0", "bypass=1"),
        ] {
            assert!(c.validate_guarded_deck(&new.replace(from, to)).is_err());
        }
    }
    #[test]
    fn balanced_native4_cross_version_profile_mixing_refuses() {
        let c = balanced();
        for schema in [
            "metaclaw.bfq790-native-rf-observation/1",
            "metaclaw.bfq790-native-rf-observation/2",
            "metaclaw.bfq790-native-rf-observation/3",
        ] {
            let mut bad = c.clone();
            bad.schema = schema.into();
            assert!(bad.controls().is_err());
        }
        let mut bad = c.clone();
        bad.case_id = "tight_guard_tail_01".into();
        assert!(bad.controls().is_err());
        let mut bad = c;
        bad.guard_tail_profile = Some(GuardTailProfile::TightGuardTail01);
        assert!(bad.controls().is_err());
    }
}
struct Bound {
    voltage: Bfq790VoltageForm,
    spec: Value,
    request: Value,
    binding: Value,
}
fn read(path: &Path) -> Result<Value> {
    need(
        path.is_absolute()
            && !fs::symlink_metadata(path)
                .map_err(io)?
                .file_type()
                .is_symlink(),
        "absolute regular input, no symlink",
    )?;
    role_json::read(path, role_json::Role::Input)
}
fn bind(c: &Contract) -> Result<Bound> {
    c.controls()?;
    let spec = read(&c.rf_spec)?;
    let request = read(&c.public_request)?;
    let binding = read(&c.binding)?;
    need(
        spec["schema"] == "metaclaw.bfq790-rf-spec/1"
            && spec["stage"] == "public_smoke"
            && spec["drive_peaks_v"] == json!([PEAK]),
        "exact single low-drive RF source",
    )?;
    let recipe: Bfq790AmplifierRecipe =
        serde_json::from_value(spec["recipe"].clone()).map_err(|e| invalid(&e.to_string()))?;
    need(
        recipe.vbb_v == 0.77 && recipe.vcc_v == 2. && recipe.ambient_temperature_k == 298.15,
        "exact RF bias/ambient",
    )?;
    let base = recipe.build()?;
    let voltage = base.voltage_form()?;
    need(
        serde_json::to_value(&base).map_err(|_| Error::NonFinite)? == binding["base_Norton"]
            && serde_json::to_value(&voltage).map_err(|_| Error::NonFinite)?
                == binding["voltage_form"]
            && binding["actual_base_dimension"] == 33
            && binding["actual_voltage_dimension"] == 35
            && binding["source_load_each_once"] == true,
        "canonical complete33/35 source binding",
    )?;
    need(
        spec["qualified_dc_voltage_binding"] == binding["voltage_form"],
        "exact original qualified DC recipe, never a native IC",
    )?;
    let q: job::Request =
        serde_json::from_value(request.clone()).map_err(|e| invalid(&e.to_string()))?;
    need(
        serde_json::to_value(&q.network).map_err(|_| Error::NonFinite)?
            == serde_json::to_value(&base.network).map_err(|_| Error::NonFinite)?
            && q.state_scales == base.state_scales
            && q.equation_scales == base.equation_scales
            && q.em.is_none(),
        "full physical public request",
    )?;
    let job::Analysis::PowerCharacterization { request: p } = &q.analysis else {
        return Err(invalid("public RF request role"));
    };
    need(
        p.lattice.fundamentals_hz == vec![F]
            && p.lattice.orders == vec![79]
            && p.lattice.oversample == 4
            && p.tones.len() == 1
            && p.tones[0].mode == vec![1]
            && p.tones[0].phase_rad == 0.
            && p.input_per_tone_dbm == vec![-56.020599913279625]
            && p.controls.require_model_limits
            && p.controls
                .saturation
                .as_ref()
                .is_none_or(|s| !s.require_plateau),
        "frozen frequency/phase/drive/admission",
    )?;
    need(
        p.controls.orbit.period_s == PERIOD
            && p.controls.orbit.base_steps == 512
            && p.controls.orbit.closure_tolerance == 1e-7
            && p.controls.orbit.full_state_refinement_tolerance == 0.001
            && p.controls.orbit.output_waveform_tolerance == 0.001,
        "original periodic gates",
    )?;
    let initial = spec["qualified_dc_voltage_state"]
        .as_array()
        .ok_or_else(|| invalid("qualified DC state"))?;
    let (_, embedding) = base.network.with_added_nodes(1)?;
    need(
        initial.len() == 35 && initial[14] == 0. && initial[34] == 0.,
        "complete original DC state",
    )?;
    let expected = (0..33)
        .map(|i| {
            initial[embedding.map_state(i).unwrap()]
                .as_f64()
                .ok_or(Error::NonFinite)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut expected_request = base.power_job(
        p.lattice.clone(),
        p.tones.clone(),
        p.input_per_tone_dbm.clone(),
        p.controls.clone(),
    )?;
    if let job::Analysis::PowerCharacterization { request: r } = &mut expected_request.analysis {
        r.initial_state = expected;
    }
    need(
        serde_json::to_value(expected_request).map_err(|_| Error::NonFinite)? == request,
        "all sources/supplies/terminations/full request binding",
    )?;
    let core = &voltage.network.elements[voltage.package.device_element];
    let metaclaw_circuit::network::Element::StandardVbic { parameters, .. } = core else {
        return Err(invalid("core identity"));
    };
    need(
        format!("{:?}", parameters.thermal_profile) == "SelfHeatingCard2015"
            && parameters.compatibility_audit()?.profile
                == Some(Bfq790CompatibilityProfile::Ngspice44EffectiveV1),
        "effective SH only",
    )?;
    // Supplied-state observation does not grant unrestricted transient admission.
    voltage.network.admit_frequencies(&[F, 4.096e9])?;
    Ok(Bound {
        voltage,
        spec,
        request,
        binding,
    })
}
fn model(c: &Contract, b: &Bound) -> Result<Value> {
    let expected = read(&c.native_model108)?;
    let rows = expected
        .as_array()
        .ok_or_else(|| invalid("model108 table"))?;
    need(rows.len() == 108, "108 complete parameters")?;
    let metaclaw_circuit::network::Element::StandardVbic { parameters, .. } =
        &b.voltage.network.elements[b.voltage.package.device_element]
    else {
        return Err(invalid("core"));
    };
    let audit = parameters.parameter_audit()?;
    let text = fs::read_to_string(&c.model_file).map_err(io)?;
    need(text.len() < 65536, "model census extent")?;
    let mut proof = Vec::new();
    for row in rows {
        let key = row["native_keyword"]
            .as_str()
            .ok_or_else(|| invalid("native parameter identity"))?
            .to_ascii_lowercase();
        let canonical = row["committee_name"]
            .as_str()
            .ok_or_else(|| invalid("committee parameter identity"))?;
        let value = row["effective_value"].as_f64().ok_or(Error::NonFinite)?;
        let p = audit
            .iter()
            .find(|p| p.name == canonical)
            .ok_or_else(|| invalid("canonical audit name"))?;
        need(
            p.resolved == value,
            "canonical versus official44 parameter law",
        )?;
        let found = text
            .lines()
            .filter_map(|l| {
                let a = l.split_whitespace().collect::<Vec<_>>();
                (a.len() == 2 && a[0] == key).then_some(a)
            })
            .collect::<Vec<_>>();
        need(found.len() == 1, "unique actual model parameter")?;
        let actual: f64 = found[0][1].parse().map_err(|_| invalid("native scalar"))?;
        need(
            actual.is_finite() && actual == value,
            "actual native model value",
        )?;
        proof.push(json!({"name":canonical,"native":key,"value":actual}));
    }
    need(
        text.lines()
            .any(|l| l.split_whitespace().collect::<Vec<_>>() == vec!["selft", "1"]),
        "native self-heating switch",
    )?;
    Ok(json!(proof))
}
fn main() -> Result<()> {
    let mut a = std::env::args().skip(1).collect::<Vec<_>>();
    let format_only = a.first().is_some_and(|s| s == "--format-cost");
    if format_only {
        a.remove(0);
    }
    if a == ["--describe"] {
        println!(
            "{}",
            json!({"schema":"metaclaw.bfq790-native-rf-observer-abi/1","states":35,"native_vectors":52,"frequency_hz":F,"source_peak_v":PEAK,"native_launch":false,"rootfind":false,"native_Qhistory":false,"input_bytes":role_json::Role::Input.limit(),"result_bytes":role_json::Role::Result.limit()})
        );
        return Ok(());
    }
    if a.len() == 3 && a[0] == "--continuous-reference" {
        let c: continuous::Request =
            serde_json::from_value(read(Path::new(&a[1]))?).map_err(|e| invalid(&e.to_string()))?;
        let path = Path::new(&a[2]);
        let mut out = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(io)?;
        let boundary_v2 = c.schema == "metaclaw.bfq790-native-C1-finite-reference/2";
        let boundary_v3 = c.schema == "metaclaw.bfq790-native-C1-finite-reference/3";
        let boundary_v4 = c.schema == "metaclaw.bfq790-native-C1-finite-reference/4";
        let result = continuous::run(&c, path);
        let mut value = match &result {
            Ok(v) => v.clone(),
            Err(e) => json!({"schema":"metaclaw.bfq790-native-C1-finite-result/1",
                "observation_complete":false,"error":e.to_string(),"request":c,
                "journal":path.with_extension("C1-journal.jsonl"),"native_qualified":false,
                "physical_qualified":false,"scientific_qualified":false,"native_Qhistory_exported":false,
                "original6_decision_unchanged":true,"ordinary_solver_success":false}),
        };
        if boundary_v2 {
            value["schema"] = json!("metaclaw.bfq790-native-C1-finite-result/2");
            value["boundary_version"] = json!(2);
        }
        if boundary_v3 {
            value["schema"] = json!("metaclaw.bfq790-native-C1-finite-result/3");
            value["boundary_version"] = json!(3);
        }
        if boundary_v4 {
            value["schema"] = json!("metaclaw.bfq790-native-C1-finite-result/4");
            value["boundary_version"] = json!(4);
        }
        let bytes = serde_json::to_vec(&value).map_err(|e| invalid(&e.to_string()))?;
        need(
            bytes.len() as u64 <= role_json::Role::Result.limit(),
            "bounded C1 result role",
        )?;
        out.write_all(&bytes).map_err(io)?;
        out.flush().map_err(io)?;
        return result.map(|_| ());
    }
    if a.len() == 3 && a[0] == "--startup-be" {
        let c: startup::Startup =
            serde_json::from_value(read(Path::new(&a[1]))?).map_err(|e| invalid(&e.to_string()))?;
        let mut out = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(Path::new(&a[2]))
            .map_err(io)?;
        let result = startup::run(&c);
        let value = match &result {
            Ok(v) => v.clone(),
            Err(e) => {
                json!({"schema":"metaclaw.bfq790-native-startup-be-result/1","diagnostic_complete":false,"error":e.to_string(),"native_transient_admitted":false,"scientific_qualified":false,"physical_qualified":false})
            }
        };
        serde_json::to_writer(&mut out, &value).map_err(|e| invalid(&e.to_string()))?;
        out.flush().map_err(io)?;
        return result.map(|_| ());
    }
    if a.len() == 3 && a[0] == "--compare" {
        let c: compare::Comparison =
            serde_json::from_value(read(Path::new(&a[1]))?).map_err(|e| invalid(&e.to_string()))?;
        let path = Path::new(&a[2]);
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(io)?;
        let result = compare::run(&c, path);
        let value = match &result {
            Ok(v) => v.clone(),
            Err(e) => {
                json!({"schema":"metaclaw.bfq790-native-rf-comparison-result/1","complete":false,"error":e.to_string(),"physical_qualified":false,"native_PSS_HB_NOISE":false})
            }
        };
        serde_json::to_writer(&mut f, &value).map_err(|e| invalid(&e.to_string()))?;
        f.flush().map_err(io)?;
        result?;
        need(
            value["all_frozen_numeric_comparison_gates_passed"] == true,
            "allfrozen native/Rust comparison gates",
        )?;
        return Ok(());
    }
    if a.len() == 2 && a[0] == "--verify-source" {
        let c: Contract =
            serde_json::from_value(read(Path::new(&a[1]))?).map_err(|e| invalid(&e.to_string()))?;
        let b = bind(&c)?;
        println!(
            "{}",
            json!({"schema":"metaclaw.bfq790-native-rf-source-proof/1","canonical_binding_passed":true,"states":b.voltage.network.dimension(),"native_launch":false,"source":b.spec,"request":b.request,"binding":b.binding})
        );
        return Ok(());
    }
    need(a.len() == 2, "usage: CONTRACT.json CREATE_NEW_RESULT.json")?;
    let c: Contract =
        serde_json::from_value(read(Path::new(&a[0]))?).map_err(|e| invalid(&e.to_string()))?;
    let b = bind(&c)?;
    let model = model(&c, &b)?;
    let output = Path::new(&a[1]);
    let mut target = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(io)?;
    let journal = output.with_extension("journal.jsonl");
    let result = if format_only {
        observe::format_cost(&c, &b)
    } else {
        observe::run(&c, &b, &journal)
    };
    let mut value = match &result {
        Ok(v) => {
            json!({"schema":if format_only{"metaclaw.bfq790-native-rf-observation-result/1"}else{"metaclaw.bfq790-native-rf-observation-result/2"},"observation_complete":true,"native_qualified":false,"physical_qualified":false,"silicon_qualified":false,"native_Qhistory_exported":false,"contract":c,"source_binding":{"spec":b.spec,"request":b.request,"binding":b.binding},"model108":model,"observation":v})
        }
        Err(e) => {
            json!({"schema":"metaclaw.bfq790-native-rf-observation-result/1","observation_complete":false,"error":e.to_string(),"native_qualified":false,"physical_qualified":false,"journal":journal})
        }
    };
    if c.guarded() {
        value["schema"] = json!(if c.balanced() {
            "metaclaw.bfq790-native-rf-observation-result/4"
        } else {
            "metaclaw.bfq790-native-rf-observation-result/3"
        });
        value["guard_tail_policy"] = c.guard_record()?;
    }
    serde_json::to_writer(&mut target, &value).map_err(|e| invalid(&e.to_string()))?;
    target.flush().map_err(io)?;
    result.map(|_| ())
}
