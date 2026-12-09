//! Opt-in rebased reference route of the prepared edit bank (`copper_edit_reference`).
//!
//! With the copper-free background Db = -i w0 / f (full removal of the
//! baseline editable-union copper of the compact exact-weight map), the
//! retained union data give T = I + Db G, jb = T^-1 Db z0, Gb = G T^-1 and
//! zb = z0 - G jb. Because (I + G D) = (I + G Db)(I + Gb Dc) with Dc = D - Db,
//! a candidate solves the direct rebased response Z z = zb, Z = I + Gb Dc, and
//! reconstructs j = D z (exactly zero where D is zero). Gates use the bank's
//! unchanged thresholds: condition of Z, a heuristic diagonal-cancellation
//! refusal ("precision floor", not an error bound), both residual tests of
//! Z z = zb and of the original (I + D G) j = D z0, with a bounded original-
//! residual correction through (I + G D)^-1 = Z^-1 (I - Gb Db). Explicit opt-in
//! per evaluate call, diagonal deltas only, never persisted.
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Map, Value, json};

use super::bank::{BankConfig, BankParts, COMPACT_KIND, EditBank, REFERENCE_ROUTE, jf, sci};
use super::dense::{DMat, DenseLu, Trans, column_shifted, dense_condition, residual_pair, shifted};
use super::sparse::norm2;
use super::{C64, EditError};

pub const SCHEMA: &str = "metaclaw.harp-copper-edit-reference/4";
pub const MAINTENANCE_POLICY: &str = "compact_reconstruction_v1";
pub const CORRECTION_POLICY: &str = "bounded_original_residual_correction_v1";
pub const ROUTE: &str = REFERENCE_ROUTE;
pub const SOLVED_SYSTEM: &str = "rebased_direct_z";
pub const SOLVE_STATUSES: [&str; 5] = [
    "passed",
    "refused",
    "ill_conditioned",
    "residual_failed",
    "nonfinite",
];
const MAX_CORRECTION_STEPS: usize = 8;
const CORRECTION_VECTORS: usize = 8;
const TINY: f64 = f64::MIN_POSITIVE;
const EPS: f64 = f64::EPSILON;
const FLOOR_RULE: &str = "eps * |Db_u G_uu| / |1 + Db_u G_uu| / |1 + Gb_uu (D - Db)_u| <= residual_threshold at every union state: heuristic diagonal cancellation risk indicator used as an additional refusal policy. It is not a rigorous lower/upper error bound or a necessary mathematical condition; actual rounding and off-diagonal coupling are not resolved by this estimate. Residual and fresh-solve checks remain required.";
const TIMING_SCOPE: &str = "wall time of the union-sized dense Rust work measured here; no native kernel, full factor or patch-scale timing is claimed";

/// Explicit additional RAM budget for the union-sized reference arrays and their transients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceAdmission {
    pub ram_bytes: u64,
}

impl ReferenceAdmission {
    pub fn new(ram_bytes: u64) -> Result<Self, EditError> {
        if ram_bytes == 0 {
            return Err(EditError::bank(
                "ReferenceAdmission.ram_bytes: positive integer required",
            ));
        }
        Ok(Self { ram_bytes })
    }
}

/// Recorded route policy; the gates are the bank's, unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceConfig {
    pub map_name: Option<String>,
    pub measure_original_condition: bool,
    pub original_residual_correction_steps: usize,
}

impl Default for ReferenceConfig {
    fn default() -> Self {
        Self {
            map_name: None,
            measure_original_condition: false,
            original_residual_correction_steps: 2,
        }
    }
}

impl ReferenceConfig {
    pub fn validate(&self) -> Result<(), EditError> {
        if self.map_name.as_deref() == Some("") {
            return Err(EditError::bank(
                "ReferenceConfig.map_name: nonempty string or None required",
            ));
        }
        if self.original_residual_correction_steps > MAX_CORRECTION_STEPS {
            return Err(EditError::bank(format!(
                "ReferenceConfig.original_residual_correction_steps: integer from 0 through {MAX_CORRECTION_STEPS} required"
            )));
        }
        Ok(())
    }
    pub fn corrects_original_residual(&self) -> bool {
        self.original_residual_correction_steps > 0
    }
    pub fn to_json(&self) -> Value {
        json!({"map_name": self.map_name, "measure_original_condition": self.measure_original_condition,
               "original_residual_correction_steps": self.original_residual_correction_steps})
    }
}

/// One direct rebased solve: z, j = D z, je = (D - Db) z, or an explicit failure.
#[derive(Clone, Debug)]
pub struct ReferenceSolve {
    pub status: String,
    pub reason: Option<String>,
    pub j: Option<Vec<C64>>,
    pub z: Option<Vec<C64>>,
    pub je: Option<Vec<C64>>,
    pub diagnostics: Value,
}

impl ReferenceSolve {
    pub fn passed(&self) -> bool {
        self.status == "passed"
    }
}

fn fresh_counters() -> BTreeMap<String, u64> {
    [
        "preparation_count",
        "solve_count",
        "solve_passed",
        "solve_refused",
        "solve_ill_conditioned",
        "solve_residual_failed",
        "solve_nonfinite",
        "original_condition_measurements",
        "solve_corrected",
        "correction_steps_executed",
        "correction_steps_adopted",
        "correction_refused",
    ]
    .iter()
    .map(|k| (k.to_string(), 0))
    .collect()
}

/// Conservative complex128 byte estimate of the route before any allocation.
pub fn estimate_reference_bytes(
    m: usize,
    measure_original_condition: bool,
    original_residual_correction: bool,
) -> Result<Value, EditError> {
    if m == 0 {
        return Err(EditError::bank(
            "estimate_reference_bytes: positive union size required",
        ));
    }
    let item = 16;
    let square = m * m * item;
    let vector = m * item;
    let retained = square + 3 * vector;
    let binding = 16 * m;
    let preparation = 4 * square + 2 * vector;
    let evaluation = 3 * square
        + 8 * vector
        + if measure_original_condition {
            square
        } else {
            0
        }
        + if original_residual_correction {
            CORRECTION_VECTORS * vector
        } else {
            0
        };
    Ok(
        json!({"m": m, "retained_bytes": retained, "binding_bytes": binding,
        "preparation_transient_bytes": preparation, "evaluation_transient_bytes": evaluation,
        "peak_bytes": retained + binding + preparation.max(evaluation),
        "original_residual_correction": original_residual_correction,
        "method": "conservative dense complex128 counts of union-sized arrays only; no full-domain array is estimated because none is formed"}),
    )
}

/// |Db_u G_uu| / |1 + Db_u G_uu|: heuristic diagonal cancellation indicator of T = I + Db G.
pub fn diagonal_cancellation(g: &DMat, db: &[C64]) -> Vec<f64> {
    (0..g.rows)
        .map(|i| {
            let d = db[i] * g.at(i, i);
            d.norm() / (C64::new(1., 0.) + d).norm().max(TINY)
        })
        .collect()
}

/// Db = -i w0 / f from the compact map metadata: (map name, Db, record).
pub fn background_removal(
    bank: &EditBank,
    map_name: Option<&str>,
) -> Result<(String, Vec<C64>, Value), EditError> {
    let compact: Vec<&str> = bank
        .quadratic
        .iter()
        .filter(|e| e.local_kind == COMPACT_KIND)
        .map(|e| e.name.as_str())
        .collect();
    let name = match map_name {
        Some(n) => n.to_string(),
        None => {
            if compact.len() != 1 {
                let mut sorted = compact.clone();
                sorted.sort();
                return Err(EditError::reference_preparation(format!(
                    "exactly one compact total-weight map is needed to define the copper-free background; found {sorted:?} (name one explicitly when several exist)"
                )));
            }
            compact[0].to_string()
        }
    };
    let entry = bank.quadratic_entry(&name).ok_or_else(|| {
        EditError::reference_preparation(format!("quadratic map {name:?} is not part of this bank"))
    })?;
    if entry.local_kind != COMPACT_KIND {
        return Err(EditError::reference_preparation(format!(
            "quadratic map {name:?} carries policy {:?}; only the compact total-weight policy exposes exact baseline union weights and a positive delta-to-weight factor",
            entry.local_kind
        )));
    }
    let w0 = &entry.union_baseline_weight;
    let factor = entry.variable_local_factor;
    if w0.len() != bank.m || !w0.iter().all(|w| w.is_finite() && *w >= 0.) {
        return Err(EditError::reference_preparation(format!(
            "quadratic map {name:?}: finite nonnegative baseline union weights of the union size are required"
        )));
    }
    if !(factor.is_finite() && factor > 0.) {
        return Err(EditError::reference_preparation(format!(
            "quadratic map {name:?}: finite positive delta-to-weight factor required"
        )));
    }
    if entry.union_coordinates != bank.union {
        return Err(EditError::reference_preparation(format!(
            "quadratic map {name:?}: compact union coordinates differ from the bank union"
        )));
    }
    let removed = w0.iter().filter(|w| **w > 0.).count();
    if removed == 0 {
        return Err(EditError::reference_preparation(format!(
            "quadratic map {name:?}: no baseline copper on the union; the background would equal the baseline and the route would change nothing"
        )));
    }
    let db: Vec<C64> = w0.iter().map(|w| C64::new(0., -(w / factor))).collect();
    let record = json!({"map_name": name, "weight_source": entry.weight_source, "removed_states": removed,
        "zero_weight_states": bank.m - removed, "removed_weight_sum": w0.iter().sum::<f64>(),
        "removed_weight_max": w0.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        "delta_to_weight_factor": factor, "background_delta_max_abs": db.iter().map(|v| v.norm()).fold(0f64, f64::max),
        "rule": "Db = -i * w0 / factor on every union state: full removal of the baseline editable-union copper; a numerical background only, no requested conductor, material or source is changed"});
    Ok((name, db, record))
}

/// Union-sized rebased data bound to one bank (identity, baseline, union, weights, factor, G/z0 arrays, config).
#[derive(Clone, Debug)]
pub struct ReferenceView {
    pub m: usize,
    pub map_name: String,
    pub token: String,
    pub baseline_design_id: String,
    pub union: Option<Vec<usize>>,
    pub baseline_weight: Option<Vec<f64>>,
    pub baseline_weight_sum: f64,
    pub variable_local_factor: f64,
    pub config_record: BankConfig,
    pub thresholds: [f64; 3],
    g: Option<Arc<DMat>>,
    z0: Option<Arc<Vec<C64>>>,
    pub db: Option<Vec<C64>>,
    pub jb: Option<Vec<C64>>,
    pub zb: Option<Vec<C64>>,
    pub gb: Option<DMat>,
    pub background: Value,
    pub estimate: Value,
    pub admission: ReferenceAdmission,
    pub config: ReferenceConfig,
    pub timings: Map<String, Value>,
    pub counters: BTreeMap<String, u64>,
    pub array_bytes: BTreeMap<String, usize>,
    pub retained_bytes: usize,
    pub retained_bytes_now: usize,
    pub state: String,
    pub reason: Option<String>,
    released: bool,
}

impl ReferenceView {
    #[allow(
        clippy::too_many_arguments,
        reason = "explicit prepared arrays and binding records"
    )]
    pub fn new(
        bank: &EditBank,
        map_name: &str,
        db: Vec<C64>,
        jb: Vec<C64>,
        zb: Vec<C64>,
        gb: DMat,
        background: Value,
        estimate: Value,
        admission: ReferenceAdmission,
        config: ReferenceConfig,
        timings: Option<Map<String, Value>>,
        counters: Option<BTreeMap<String, u64>>,
    ) -> Result<Self, EditError> {
        let entry = bank
            .quadratic_entry(map_name)
            .filter(|e| e.local_kind == COMPACT_KIND)
            .ok_or_else(|| {
                EditError::bank(format!(
                    "ReferenceView: quadratic map {map_name:?} is not a compact map of this bank"
                ))
            })?;
        let m = bank.m;
        for (name, v) in [("Db", &db), ("jb", &jb), ("zb", &zb)] {
            if v.len() != m {
                return Err(EditError::bank(format!(
                    "ReferenceView: {name} must be a vector of the union size {m}"
                )));
            }
            if !v.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
                return Err(EditError::bank(format!(
                    "ReferenceView: {name} has non-finite values"
                )));
            }
        }
        if gb.rows != m || gb.cols != m {
            return Err(EditError::bank(format!(
                "ReferenceView: Gb must be {m} x {m}"
            )));
        }
        if !gb.all_finite() {
            return Err(EditError::bank("ReferenceView: Gb has non-finite entries"));
        }
        let weights = entry.union_baseline_weight.clone();
        let mut timings = timings.unwrap_or_default();
        for key in ["solve_s", "original_condition_s", "correction_s"] {
            timings.entry(key.to_string()).or_insert(json!(0.));
        }
        let mut counter_map = counters.unwrap_or_default();
        for (k, v) in fresh_counters() {
            counter_map.entry(k).or_insert(v);
        }
        let array_bytes: BTreeMap<String, usize> = [
            ("Gb".to_string(), m * m * 16),
            ("Db".to_string(), m * 16),
            ("jb".to_string(), m * 16),
            ("zb".to_string(), m * 16),
            ("union".to_string(), m * 8),
            ("baseline_weight".to_string(), m * 8),
        ]
        .into_iter()
        .collect();
        let retained = array_bytes.values().sum();
        Ok(Self {
            m,
            map_name: map_name.into(),
            token: bank.token.clone(),
            baseline_design_id: bank.baseline_design_id.clone(),
            union: Some(bank.union.clone()),
            baseline_weight_sum: weights.iter().sum(),
            baseline_weight: Some(weights),
            variable_local_factor: entry.variable_local_factor,
            config_record: bank.config.clone(),
            thresholds: [
                bank.config.condition_threshold,
                bank.config.residual_threshold,
                bank.config.scaled_residual_threshold,
            ],
            g: Some(bank.g.clone()),
            z0: Some(bank.z0.clone()),
            db: Some(db),
            jb: Some(jb),
            zb: Some(zb),
            gb: Some(gb),
            background,
            estimate,
            admission,
            config,
            timings,
            counters: counter_map,
            array_bytes,
            retained_bytes: retained,
            retained_bytes_now: retained,
            state: "active".into(),
            reason: None,
            released: false,
        })
    }

    pub fn active(&self) -> bool {
        self.state == "active"
    }

    /// None when this view may serve `bank`; otherwise the explicit reason.
    pub fn binding_problem(&self, bank: &EditBank) -> Option<String> {
        if self.state != "active" {
            return Some(format!(
                "reference view is {}: {}",
                self.state,
                self.reason.clone().unwrap_or_default()
            ));
        }
        if bank.token != self.token {
            return Some("view is bound to a different bank identity".into());
        }
        if bank.baseline_design_id != self.baseline_design_id {
            return Some(format!(
                "view is bound to baseline {:?}; the bank baseline is {:?}",
                self.baseline_design_id, bank.baseline_design_id
            ));
        }
        if bank.m != self.m || self.union.as_ref() != Some(&bank.union) {
            return Some("bank union differs from the view binding".into());
        }
        let same_g = self.g.as_ref().is_some_and(|g| Arc::ptr_eq(g, &bank.g));
        let same_z = self.z0.as_ref().is_some_and(|z| Arc::ptr_eq(z, &bank.z0));
        if !same_g || !same_z {
            return Some(
                "bank baseline arrays G/z0 are not the arrays the view was prepared from".into(),
            );
        }
        let Some(entry) = bank
            .quadratic_entry(&self.map_name)
            .filter(|e| e.local_kind == COMPACT_KIND)
        else {
            return Some(format!(
                "quadratic map {:?} is missing or no longer compact",
                self.map_name
            ));
        };
        if entry.variable_local_factor != self.variable_local_factor
            || Some(&entry.union_baseline_weight) != self.baseline_weight.as_ref()
        {
            return Some(format!(
                "baseline union weights or delta-to-weight factor of {:?} differ from the view binding",
                self.map_name
            ));
        }
        if bank.config != self.config_record {
            return Some("bank configuration differs from the view binding".into());
        }
        None
    }

    pub fn invalidate(&mut self, reason: &str) -> Result<Value, EditError> {
        if self.state == "closed" {
            return Err(EditError::bank("reference view is closed"));
        }
        self.state = "invalid".into();
        self.reason = Some(if reason.is_empty() {
            "invalidated".into()
        } else {
            reason.into()
        });
        Ok(json!({"state": self.state, "reason": self.reason}))
    }

    /// Release every owned array; later use is refused.
    pub fn close(&mut self) -> Value {
        let released: BTreeMap<String, usize> = if self.released {
            BTreeMap::new()
        } else {
            self.array_bytes.clone()
        };
        self.released = true;
        self.gb = None;
        self.db = None;
        self.jb = None;
        self.zb = None;
        self.union = None;
        self.baseline_weight = None;
        self.g = None;
        self.z0 = None;
        self.retained_bytes_now = 0;
        self.state = "closed".into();
        self.reason = Some("closed explicitly".into());
        json!({"released_bytes": released.values().sum::<usize>(), "released_arrays": released, "remaining_bytes": 0,
               "detached_from_bank": false})
    }

    fn add_time(&mut self, key: &str, seconds: f64) {
        let old = self.timings.get(key).and_then(Value::as_f64).unwrap_or(0.);
        self.timings.insert(key.into(), json!(old + seconds));
    }

    fn count(&mut self, key: &str, by: u64) {
        *self.counters.entry(key.into()).or_insert(0) += by;
    }

    /// Direct rebased solve Z z = zb for one diagonal delta; never errors on numerical failure.
    pub fn solve(&mut self, values: &[C64]) -> Result<ReferenceSolve, EditError> {
        if self.state != "active" {
            return Err(EditError::bank(format!(
                "reference view is {}: {}",
                self.state,
                self.reason.clone().unwrap_or_default()
            )));
        }
        let started = Instant::now();
        let m = self.m;
        if values.len() != m {
            return Err(EditError::bank(format!(
                "reference solve needs a diagonal delta vector of the union size {m}; general matrices are not supported by this route"
            )));
        }
        let [condition_threshold, residual_threshold, scaled_threshold] = self.thresholds;
        self.count("solve_count", 1);
        let mut diagnostics = json!({
            "route": ROUTE, "reduced_dimension": m, "zero_delta": values.iter().all(|v| *v == C64::new(0., 0.)),
            "solved_system": "direct rebased union response: Z z = zb with Z = I + Gb (D - Db) on the copper-free union background; z is the primary unknown and nothing is reconstructed by subtraction",
            "condition_system": SOLVED_SYSTEM,
            "factorization_identity": "(I + G D) = (I + G Db) (I + Gb (D - Db)); (I + G Db) zb = z0 holds by construction of zb",
            "reconstruction": "j = D z: the original constitutive current, exactly zero where D is zero; je = (D - Db) z is the background current, kept as a diagnostic only",
            "residual_scope": "reduced-system consistency with the retained baseline data; not continuum accuracy",
            "original_condition_measured": false, "original_condition_1norm_estimate": null,
            "original_condition_exceeds_threshold": null,
            "thresholds": {"condition_threshold": condition_threshold, "residual_threshold": residual_threshold,
                           "scaled_residual_threshold": scaled_threshold},
        });
        let finish = |view: &mut Self,
                      mut diagnostics: Value,
                      status: &str,
                      reason: Option<String>,
                      j: Option<Vec<C64>>,
                      z: Option<Vec<C64>>,
                      je: Option<Vec<C64>>| {
            view.count(&format!("solve_{status}"), 1);
            view.add_time("solve_s", started.elapsed().as_secs_f64());
            diagnostics["route_status"] = json!(status);
            ReferenceSolve {
                status: status.into(),
                reason,
                j,
                z,
                je,
                diagnostics,
            }
        };
        if !values.iter().all(|v| v.re.is_finite() && v.im.is_finite()) {
            return Ok(finish(
                self,
                diagnostics,
                "nonfinite",
                Some(format!("{ROUTE}: delta values are not finite")),
                None,
                None,
                None,
            ));
        }
        let g = self.g.clone().expect("active view");
        let z0 = self.z0.clone().expect("active view");
        let db = self.db.clone().expect("active view");
        let gb = self.gb.clone().expect("active view");
        let zb = self.zb.clone().expect("active view");
        let dc: Vec<C64> = values.iter().zip(&db).map(|(d, b)| d - b).collect();
        let zmat = column_shifted(&gb, &dc);
        if !zmat.all_finite() {
            return Ok(finish(
                self,
                diagnostics,
                "nonfinite",
                Some(format!(
                    "{ROUTE}: direct rebased matrix Z = I + Gb (D - Db) is not finite"
                )),
                None,
                None,
                None,
            ));
        }
        let (condition, lu) = dense_condition(&zmat);
        diagnostics["condition_1norm_estimate"] = jf(condition);
        diagnostics["rebased_condition_1norm_estimate"] = jf(condition);
        if condition > condition_threshold || condition.is_nan() {
            let reason = format!(
                "{ROUTE}: factored system Z = I + Gb (D - Db) has 1-norm condition estimate {} exceeding the frozen threshold {}",
                sci(condition),
                sci(condition_threshold)
            );
            return Ok(finish(
                self,
                diagnostics,
                "ill_conditioned",
                Some(reason),
                None,
                None,
                None,
            ));
        }
        let lu = lu.expect("finite condition has a factor");
        let rho = diagonal_cancellation(&g, &db);
        let floor: Vec<f64> = (0..m)
            .map(|i| EPS * rho[i] / zmat.at(i, i).norm().max(TINY))
            .collect();
        let mut worst = 0;
        for i in 1..m {
            if floor[i] > floor[worst] {
                worst = i;
            }
        }
        let floor_max = floor[worst];
        let exceeding = floor.iter().filter(|f| **f > residual_threshold).count();
        diagnostics["precision_floor_max"] = json!(floor_max);
        diagnostics["precision_floor_state"] = json!(worst);
        diagnostics["precision_floor_exceeding_states"] = json!(exceeding);
        diagnostics["precision_floor_level"] = json!(residual_threshold);
        diagnostics["diagonal_cancellation_max"] =
            json!(rho.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
        diagnostics["precision_floor_rule"] = json!(FLOOR_RULE);
        diagnostics["precision_floor_is_rigorous_bound"] = json!(false);
        if exceeding > 0 {
            let reason = format!(
                "{ROUTE}: heuristic precision floor indicator {} at union state {worst} exceeds the refusal level {} ({exceeding} state(s)); the rounding of the retained response, amplified {}-fold by the background subtraction and undamped by the candidate copper there (|Z_uu| = {}), lies outside this route's admitted risk policy; the fresh full solve must own it",
                sci(floor_max),
                format_e1(residual_threshold),
                sci(rho[worst]),
                sci(zmat.at(worst, worst).norm())
            );
            return Ok(finish(
                self,
                diagnostics,
                "refused",
                Some(reason),
                None,
                None,
                None,
            ));
        }
        let z = lu.solve(&zb, Trans::N);
        let j: Vec<C64> = values.iter().zip(&z).map(|(d, v)| d * v).collect();
        let finite = |v: &[C64]| v.iter().all(|x| x.re.is_finite() && x.im.is_finite());
        if !(finite(&z) && finite(&j)) {
            return Ok(finish(
                self,
                diagnostics,
                "nonfinite",
                Some(format!(
                    "{ROUTE}: direct rebased solution or reconstruction is not finite"
                )),
                None,
                None,
                None,
            ));
        }
        let (relative_z, scaled_z) = residual_pair(&zmat, &z, &zb);
        let mo = shifted(values, &g);
        let rhs_o: Vec<C64> = values.iter().zip(z0.iter()).map(|(d, v)| d * v).collect();
        let (relative_o, scaled_o) = residual_pair(&mo, &j, &rhs_o);
        let uncorrected = [relative_z, scaled_z, relative_o, scaled_o];
        let (z, j, residuals, correction) = self.correct_original_residual(
            values,
            z,
            j,
            &zmat,
            &lu,
            &mo,
            &rhs_o,
            uncorrected,
            &db,
            &gb,
            &zb,
        );
        let [relative_z, scaled_z, relative_o, scaled_o] = residuals;
        if self.config.measure_original_condition {
            let measured = Instant::now();
            let original = dense_condition(&mo).0;
            self.add_time("original_condition_s", measured.elapsed().as_secs_f64());
            self.count("original_condition_measurements", 1);
            diagnostics["original_condition_measured"] = json!(true);
            diagnostics["original_condition_1norm_estimate"] = jf(original);
            diagnostics["original_condition_exceeds_threshold"] =
                json!(original > condition_threshold || original.is_nan());
        }
        let je: Vec<C64> = dc.iter().zip(&z).map(|(a, b)| a * b).collect();
        let mc = shifted(&dc, &gb);
        let rhs_c: Vec<C64> = dc.iter().zip(&zb).map(|(a, b)| a * b).collect();
        let (relative_c, scaled_c) = residual_pair(&mc, &je, &rhs_c);
        let gj = g.matvec(&j);
        let forward: Vec<C64> = z
            .iter()
            .zip(z0.iter())
            .zip(&gj)
            .map(|((zz, a), b)| zz - (a - b))
            .collect();
        let gap = norm2(&forward);
        let z_norm = norm2(&z);
        let updates = json!({
            "relative_residual": relative_z, "scaled_relative_residual": scaled_z,
            "rebased_relative_residual": relative_z, "rebased_scaled_relative_residual": scaled_z,
            "original_relative_residual": relative_o, "original_scaled_relative_residual": scaled_o,
            "rebased_relative_residual_uncorrected": uncorrected[0], "rebased_scaled_relative_residual_uncorrected": uncorrected[1],
            "original_relative_residual_uncorrected": uncorrected[2], "original_scaled_relative_residual_uncorrected": uncorrected[3],
            "original_residual_correction": correction,
            "current_equation_relative_residual": relative_c, "current_equation_scaled_relative_residual": scaled_c,
            "current_equation_scope": "diagnostic only: residual of (I + (D - Db) Gb) je = (D - Db) zb at je = (D - Db) z; this system is neither factored nor gated and carries no condition estimate",
            "union_response_norm": z_norm, "constitutive_current_norm": norm2(&j), "background_current_norm": norm2(&je),
            "union_response_forward_gap_abs": gap,
            "union_response_forward_gap_relative": if z_norm > 0. { Some(gap / z_norm) } else { None },
            "union_response_forward_gap_scope": "informational: ||z - (z0 - G j)|| compares the direct response with the forward original relation, which itself cancels by the conductivity contrast; relative value is N/A when z vanishes",
        });
        if let (Some(d), Value::Object(u)) = (diagnostics.as_object_mut(), updates) {
            d.extend(u);
        }
        if !(finite(&z) && finite(&j) && finite(&je)) {
            return Ok(finish(
                self,
                diagnostics,
                "nonfinite",
                Some(format!(
                    "{ROUTE}: direct rebased solution or reconstruction is not finite"
                )),
                None,
                None,
                None,
            ));
        }
        let mut failures = Vec::new();
        if relative_z > residual_threshold || relative_z.is_nan() {
            failures.push(format!(
                "factored-system relative residual {}",
                sci(relative_z)
            ));
        }
        if scaled_z > scaled_threshold || scaled_z.is_nan() {
            failures.push(format!("factored-system scaled residual {}", sci(scaled_z)));
        }
        if relative_o > residual_threshold || relative_o.is_nan() {
            failures.push(format!(
                "original-system relative residual {}",
                sci(relative_o)
            ));
        }
        if scaled_o > scaled_threshold || scaled_o.is_nan() {
            failures.push(format!("original-system scaled residual {}", sci(scaled_o)));
        }
        if !failures.is_empty() {
            let mut reason = format!(
                "{ROUTE}: {} above the frozen thresholds (relative {}, scaled {})",
                failures.join("; "),
                format_e1(residual_threshold),
                format_e1(scaled_threshold)
            );
            if diagnostics["original_residual_correction"]["triggered"] == json!(true) {
                let refused = diagnostics["original_residual_correction"]["refused_reason"]
                    .as_str()
                    .unwrap_or("correction did not reach the frozen thresholds")
                    .to_string();
                reason.push_str(&format!("; {CORRECTION_POLICY}: {refused}"));
            }
            return Ok(finish(
                self,
                diagnostics,
                "residual_failed",
                Some(reason),
                Some(j),
                Some(z),
                Some(je),
            ));
        }
        Ok(finish(
            self,
            diagnostics,
            "passed",
            None,
            Some(j),
            Some(z),
            Some(je),
        ))
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "explicit route state of one correction"
    )]
    fn correct_original_residual(
        &mut self,
        d: &[C64],
        z: Vec<C64>,
        j: Vec<C64>,
        zmat: &DMat,
        lu: &DenseLu,
        mo: &DMat,
        rhs_o: &[C64],
        uncorrected: [f64; 4],
        db: &[C64],
        gb: &DMat,
        zb: &[C64],
    ) -> (Vec<C64>, Vec<C64>, [f64; 4], Value) {
        let [_, residual_threshold, scaled_threshold] = self.thresholds;
        let steps = self.config.original_residual_correction_steps;
        let mut residuals = uncorrected;
        let edited: Vec<bool> = d.iter().map(|v| *v != C64::new(0., 0.)).collect();
        let mut record = json!({
            "policy": CORRECTION_POLICY, "enabled": steps > 0, "requested_steps": steps, "triggered": false,
            "applied_steps": 0, "executed_steps": 0, "accepted": false, "refused_reason": null,
            "correction_relative_norm": 0., "correction_bound": residual_threshold,
            "componentwise_max_relative_change": 0., "componentwise_state": null,
            "edited_states": edited.iter().filter(|e| **e).count(), "history": [], "wall_s": 0.,
            "inverse_action": "(I + G D)^-1 = Z^-1 (I - Gb Db) with Z = I + Gb (D - Db): the factored rebased system and the retained Gb, Db; no factor of the original system is formed",
            "residual_source": "the gate's own residual (I + D G) j - D z0 with the matrix as the gate forms it, divided by d on the edited states only (every term of an edited row carries the factor d_i; unedited rows are exactly zero)",
            "scope": "consistency of the delivered j = D z with the retained rounded reduced system at the frozen thresholds; the stored-data precision floor is unchanged and reported separately; not continuum accuracy",
        });
        let ratio = |relative: f64, scaled: f64| {
            (relative / residual_threshold).max(scaled / scaled_threshold)
        };
        let mut current_ratio = ratio(residuals[2], residuals[3]);
        if steps == 0 || current_ratio <= 1. {
            return (z, j, residuals, record);
        }
        let started = Instant::now();
        record["triggered"] = json!(true);
        let reference = z.clone();
        let reference_norm = norm2(&reference);
        let (mut current_z, mut current_j) = (z, j);
        let mut history = Vec::new();
        let mut applied = 0;
        let mut executed = 0;
        let mut refused: Option<String> = None;
        let mut accepted = false;
        for step in 1..=steps {
            executed = step;
            let mut entry = json!({"step": step, "adopted": false, "reason": null});
            let mj = mo.matvec(&current_j);
            let residual: Vec<C64> = mj.iter().zip(rhs_o).map(|(a, b)| a - b).collect();
            if residual
                .iter()
                .zip(&edited)
                .any(|(r, e)| !*e && *r != C64::new(0., 0.))
            {
                let reason = "residual is not zero on unedited states; the current-form residual lost its range structure";
                entry["reason"] = json!(reason);
                history.push(entry);
                refused = Some(format!("step {step}: {reason}"));
                break;
            }
            let quotient: Vec<C64> = (0..self.m)
                .map(|i| {
                    if edited[i] {
                        super::sparse::cdiv(residual[i], d[i])
                    } else {
                        C64::new(0., 0.)
                    }
                })
                .collect();
            let dbq: Vec<C64> = db.iter().zip(&quotient).map(|(a, b)| a * b).collect();
            let gbq = gb.matvec(&dbq);
            let right: Vec<C64> = quotient.iter().zip(&gbq).map(|(a, b)| a - b).collect();
            let dz: Vec<C64> = lu.solve(&right, Trans::N).iter().map(|v| -v).collect();
            let z_new: Vec<C64> = current_z.iter().zip(&dz).map(|(a, b)| a + b).collect();
            let j_new: Vec<C64> = d.iter().zip(&z_new).map(|(a, b)| a * b).collect();
            if !z_new
                .iter()
                .chain(&j_new)
                .all(|v| v.re.is_finite() && v.im.is_finite())
            {
                entry["reason"] = json!("correction is not finite");
                history.push(entry);
                refused = Some(format!("step {step}: correction is not finite"));
                break;
            }
            let step_norm = norm2(&dz) / reference_norm.max(TINY);
            let change: Vec<C64> = z_new.iter().zip(&reference).map(|(a, b)| a - b).collect();
            let cumulative = norm2(&change) / reference_norm.max(TINY);
            let (relative_o, scaled_o) = residual_pair(mo, &j_new, rhs_o);
            let (relative_z, scaled_z) = residual_pair(zmat, &z_new, zb);
            entry["step_relative_norm"] = json!(step_norm);
            entry["cumulative_relative_norm"] = json!(cumulative);
            entry["original_relative_residual"] = json!(relative_o);
            entry["original_scaled_relative_residual"] = json!(scaled_o);
            entry["rebased_relative_residual"] = json!(relative_z);
            entry["rebased_scaled_relative_residual"] = json!(scaled_z);
            let new_ratio = ratio(relative_o, scaled_o);
            let reason = if cumulative > residual_threshold {
                Some(format!(
                    "cumulative correction {} of the direct response exceeds the frozen residual threshold {}: the rebased and original systems disagree beyond the accuracy policy and nothing is adopted",
                    sci(cumulative),
                    format_e1(residual_threshold)
                ))
            } else if !(relative_z <= residual_threshold && scaled_z <= scaled_threshold) {
                Some(format!(
                    "corrected response fails the rebased residual tests (relative {}, scaled {}); nothing is adopted",
                    sci(relative_z),
                    sci(scaled_z)
                ))
            } else if !(new_ratio < current_ratio) {
                Some(format!(
                    "step does not reduce the original-system residual (threshold ratio {} against {}); the inverse action is inconsistent with the retained system and nothing is adopted",
                    sci(new_ratio),
                    sci(current_ratio)
                ))
            } else {
                None
            };
            if let Some(reason) = reason {
                entry["reason"] = json!(reason);
                history.push(entry);
                refused = Some(format!("step {step}: {reason}"));
                break;
            }
            entry["adopted"] = json!(true);
            history.push(entry);
            current_z = z_new;
            current_j = j_new;
            current_ratio = new_ratio;
            applied = step;
            residuals = [relative_z, scaled_z, relative_o, scaled_o];
            if new_ratio <= 1. {
                accepted = true;
                break;
            }
        }
        if !accepted && refused.is_none() {
            refused = Some(format!(
                "original-system residual still above the frozen thresholds after {applied} adopted step(s) of {steps}"
            ));
        }
        record["executed_steps"] = json!(executed);
        record["applied_steps"] = json!(applied);
        record["accepted"] = json!(accepted);
        record["refused_reason"] = json!(refused);
        record["history"] = json!(history);
        if applied > 0 {
            let change: Vec<C64> = current_z
                .iter()
                .zip(&reference)
                .map(|(a, b)| a - b)
                .collect();
            record["correction_relative_norm"] = json!(norm2(&change) / reference_norm.max(TINY));
            let mut best: Option<(f64, usize)> = None;
            for i in 0..self.m {
                if reference[i].norm() > 0. {
                    let r = change[i].norm() / reference[i].norm();
                    if best.is_none_or(|(b, _)| r > b) {
                        best = Some((r, i));
                    }
                }
            }
            if let Some((r, i)) = best {
                record["componentwise_max_relative_change"] = json!(r);
                record["componentwise_state"] = json!(i);
            }
        }
        let wall = started.elapsed().as_secs_f64();
        record["wall_s"] = json!(wall);
        self.add_time("correction_s", wall);
        self.count("correction_steps_executed", executed as u64);
        self.count("correction_steps_adopted", applied as u64);
        if accepted {
            self.count("solve_corrected", 1);
        } else {
            self.count("correction_refused", 1);
        }
        (current_z, current_j, residuals, record)
    }

    pub fn persistence_record(&self) -> Value {
        json!({"attached": true, "persisted": false, "route": ROUTE, "state": self.state, "map_name": self.map_name,
               "contract": "the optional reference view is never saved: load restores the unchanged baseline bank with no view; call prepare_reference() explicitly after load"})
    }

    pub fn report(&self) -> Value {
        json!({
            "schema": SCHEMA, "route": ROUTE, "solved_system": SOLVED_SYSTEM, "correction_policy": CORRECTION_POLICY,
            "state": self.state, "reason": self.reason, "map_name": self.map_name,
            "binding": {"token": self.token, "baseline_design_id": self.baseline_design_id, "union_size": self.m,
                        "variable_local_factor": self.variable_local_factor, "baseline_weight_sum": self.baseline_weight_sum,
                        "rule": "identity token, baseline design, union roster, baseline union weights, delta-to-weight factor, the bank G/z0 arrays themselves and the bank configuration are checked on every use"},
            "background": self.background, "estimate": self.estimate, "admission": {"ram_bytes": self.admission.ram_bytes},
            "array_bytes": self.array_bytes, "retained_bytes_at_preparation": self.retained_bytes,
            "retained_bytes_measured": self.retained_bytes_now, "config": self.config.to_json(),
            "thresholds": {"condition_threshold": self.thresholds[0], "residual_threshold": self.thresholds[1],
                           "scaled_residual_threshold": self.thresholds[2]},
            "timings_s": self.timings, "timing_scope": TIMING_SCOPE, "counters": self.counters,
            "contract": {"activation": "explicit route argument per evaluate() call; never implied by a condition flag",
                         "solve": "the factored system is Z = I + Gb (D - Db) with z as the primary unknown; j = D z; the current equation is a diagnostic only",
                         "persistence": "never saved; prepare again explicitly after load",
                         "scope": "diagonal deltas; union-sized dense work only; no full factor, bank column or field map is formed"},
        })
    }
}

/// Python "%.1e".
fn format_e1(value: f64) -> String {
    let text = format!("{value:.1e}");
    match text.split_once('e') {
        Some((mantissa, exponent)) => {
            let e: i32 = exponent.parse().unwrap_or(0);
            format!("{mantissa}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
        }
        None => text,
    }
}

/// Prepare and attach the copper-free-background view on a bank at its baseline design.
pub fn prepare_reference(
    bank: &mut EditBank,
    admission: ReferenceAdmission,
    config: Option<ReferenceConfig>,
) -> Result<(), EditError> {
    let config = config.unwrap_or_default();
    config.validate()?;
    if bank.state != "valid" {
        return Err(EditError::reference_preparation(format!(
            "bank is {}: {}",
            bank.state,
            bank.invalid_reason.clone().unwrap_or_default()
        )));
    }
    if bank.accepted.is_some() {
        return Err(EditError::reference_preparation(format!(
            "the reference background is prepared at the baseline design {:?} only; the bank has accepted {:?} (generation {})",
            bank.baseline_design_id,
            bank.accepted_design_id(),
            bank.generation
        )));
    }
    if bank.reference.is_some() {
        return Err(EditError::reference_preparation(
            "a reference view is already attached; detach_reference() or close() it first",
        ));
    }
    let (map_name, db, mut background) = background_removal(bank, config.map_name.as_deref())?;
    let estimate = estimate_reference_bytes(
        bank.m,
        config.measure_original_condition,
        config.corrects_original_residual(),
    )?;
    background["original_residual_correction"] = json!({"policy": CORRECTION_POLICY,
        "steps": config.original_residual_correction_steps, "enabled": config.corrects_original_residual()});
    let peak = estimate["peak_bytes"].as_u64().unwrap_or(u64::MAX);
    if peak > admission.ram_bytes {
        return Err(EditError::reference_admission(format!(
            "conservative reference estimate {peak} bytes exceeds the explicit additional budget {} bytes; nothing was allocated",
            admission.ram_bytes
        )));
    }
    let condition_threshold = bank.config.condition_threshold;
    let residual_threshold = bank.config.residual_threshold;
    let scaled_threshold = bank.config.scaled_residual_threshold;
    let g = bank.g.clone();
    let z0 = bank.z0.clone();
    let mut timings = Map::new();
    let total = Instant::now();
    let started = Instant::now();
    let t = shifted(&db, &g);
    let (condition, lu) = dense_condition(&t);
    timings.insert(
        "background_condition_s".into(),
        json!(started.elapsed().as_secs_f64()),
    );
    background["condition_1norm_estimate"] = jf(condition);
    if condition > condition_threshold || condition.is_nan() {
        return Err(EditError::reference_preparation(format!(
            "copper-free background system I + Db G: 1-norm condition estimate {} exceeds the unchanged threshold {}; the route is not admissible on this bank and nothing was attached",
            sci(condition),
            sci(condition_threshold)
        )));
    }
    let lu = lu.expect("finite condition has a factor");
    let started = Instant::now();
    let rhs_b: Vec<C64> = db.iter().zip(z0.iter()).map(|(a, b)| a * b).collect();
    let jb = lu.solve(&rhs_b, Trans::N);
    let (relative_b, scaled_b) = residual_pair(&t, &jb, &rhs_b);
    timings.insert(
        "background_solve_s".into(),
        json!(started.elapsed().as_secs_f64()),
    );
    background["relative_residual"] = json!(relative_b);
    background["scaled_relative_residual"] = json!(scaled_b);
    if !(jb.iter().all(|v| v.re.is_finite() && v.im.is_finite())
        && relative_b <= residual_threshold
        && scaled_b <= scaled_threshold)
    {
        return Err(EditError::reference_preparation(format!(
            "background current residual {} (scaled {}) is above the unchanged thresholds; nothing was attached",
            sci(relative_b),
            sci(scaled_b)
        )));
    }
    let started = Instant::now();
    let transposed = lu.solve_matrix(&g.transpose(), Trans::T);
    let gb = transposed.transpose();
    let product = gb.matmul(&t).sub(&g);
    let rebase_identity =
        product.frobenius() / (gb.frobenius() * t.frobenius() + g.frobenius()).max(TINY);
    let gjb = g.matvec(&jb);
    let zb: Vec<C64> = z0.iter().zip(&gjb).map(|(a, b)| a - b).collect();
    timings.insert(
        "rebase_response_s".into(),
        json!(started.elapsed().as_secs_f64()),
    );
    background["rebase_identity_relative_residual"] = json!(rebase_identity);
    if !(gb.all_finite()
        && zb.iter().all(|v| v.re.is_finite() && v.im.is_finite())
        && rebase_identity <= residual_threshold)
    {
        return Err(EditError::reference_preparation(format!(
            "rebased response identity Gb T = G holds only to {}, above the unchanged residual threshold; nothing was attached",
            sci(rebase_identity)
        )));
    }
    let rho = diagonal_cancellation(&g, &db);
    let undamped: Vec<f64> = rho.iter().map(|r| EPS * r).collect();
    background["diagonal_cancellation_max"] =
        json!(rho.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    background["stored_data_floor_undamped_max"] =
        json!(undamped.iter().cloned().fold(f64::NEG_INFINITY, f64::max));
    background["precision_floor_level"] = json!(residual_threshold);
    background["precision_limited_states"] =
        json!(undamped.iter().filter(|v| **v > residual_threshold).count());
    background["precision_floor_rule"] = json!(FLOOR_RULE);
    background["precision_floor_is_rigorous_bound"] = json!(false);
    background["precision_floor_scope"] = json!(
        "states whose full removal this route will refuse from stored data; additions and re-added copper are damped by the candidate contrast and may still be admitted"
    );
    timings.insert(
        "preparation_total_s".into(),
        json!(total.elapsed().as_secs_f64()),
    );
    let mut counters = fresh_counters();
    counters.insert("preparation_count".into(), 1);
    background["verified_by"] = json!("prepare_reference");
    background["verification"] = json!(
        "T jb = Db z0 (both residual tests) and Gb T = G (relative) at the unchanged thresholds"
    );
    background["bank_generation_at_preparation"] = json!(bank.generation);
    background["bank_cold_at_preparation"] = json!(bank.cold);
    background["bank_maintenance_due_at_preparation"] = json!(bank.maintenance_due);
    background["bank_condition_flag_at_preparation"] = json!(bank.condition_flag);
    let view = ReferenceView::new(
        bank,
        &map_name,
        db,
        jb,
        zb,
        gb,
        background,
        estimate,
        admission,
        config,
        Some(timings),
        Some(counters),
    )?;
    bank.attach_reference(view)
}

/// Close the attached view (if any) and detach it from the bank.
pub fn close_attached(bank: &mut EditBank) -> Option<Value> {
    let mut view = bank.reference.take()?;
    let mut record = view.close();
    record["detached_from_bank"] = json!(true);
    Some(record)
}

fn relative_difference(fresh: &[C64], retained: &[C64]) -> f64 {
    if fresh.len() != retained.len()
        || !fresh
            .iter()
            .chain(retained)
            .all(|v| v.re.is_finite() && v.im.is_finite())
    {
        return f64::INFINITY;
    }
    let diff: Vec<C64> = fresh.iter().zip(retained).map(|(a, b)| a - b).collect();
    norm2(&diff) / norm2(retained).max(TINY)
}

/// Fresh compact reconstruction of the accepted reference-route design (separate from native validation).
pub fn reconstruct_accepted(
    bank: &mut EditBank,
    admission: &ReferenceAdmission,
) -> Result<Value, EditError> {
    if bank.state != "valid" {
        return Err(EditError::bank(
            "compact reconstruction requires a valid EditBank",
        ));
    }
    let Some(old) = bank
        .reference
        .as_ref()
        .filter(|v| v.binding_problem(bank).is_none())
    else {
        return Err(EditError::bank(
            "compact reconstruction requires the active bound reference route",
        ));
    };
    let old_config = old.config.clone();
    let old_bytes = old.retained_bytes_now as u64;
    let old_report = old.report();
    let old_arrays = (
        old.gb.clone(),
        old.db.clone(),
        old.jb.clone(),
        old.zb.clone(),
    );
    let Some(accepted) = bank.accepted.clone().filter(|a| {
        a.status == "evaluated" && a.j.is_some() && a.z.is_some() && a.solve_route() == Some(ROUTE)
    }) else {
        return Err(EditError::bank(
            "compact reconstruction requires an accepted reduced reference result; native fallback is not a retained-state oracle",
        ));
    };
    let estimate = estimate_reference_bytes(
        bank.m,
        old_config.measure_original_condition,
        old_config.corrects_original_residual(),
    )?;
    let output_workspace: u64 = 3 * accepted
        .outputs
        .0
        .iter()
        .map(|(_, v)| 16 * v.len() as u64)
        .sum::<u64>();
    let peak = old_bytes + estimate["peak_bytes"].as_u64().unwrap_or(u64::MAX) + output_workspace;
    if peak > admission.ram_bytes {
        return Err(EditError::reference_admission(format!(
            "compact reconstruction including old view needs {peak} bytes; explicit budget is {}",
            admission.ram_bytes
        )));
    }
    let started = Instant::now();
    let mut record = json!({
        "policy": MAINTENANCE_POLICY, "design_id": accepted.design_id, "generation": bank.generation, "passed": false,
        "scope": "same retained discrete data only; no native or physical validation",
        "fresh_native_solve_performed": false, "full_factorization_count": 0,
        "comparison_tolerance": bank.config.reverification_tolerance,
        "memory": {"old_view_bytes": old_bytes, "output_workspace_bytes": output_workspace,
                   "concurrent_peak_estimate_bytes": peak, "budget_bytes": admission.ram_bytes},
        "previous_reference": old_report, "commits_before": bank.commits_since_reverification,
        "relative_output_differences": {}, "relative_state_differences": {}, "relative_reference_differences": {},
    });
    let mut shadow = EditBank::from_parts(BankParts {
        identity: bank.identity.clone(),
        union: bank.union.clone(),
        g: bank.g.clone(),
        z0: bank.z0.clone(),
        linear: bank.linear.clone(),
        quadratic: bank.quadratic.clone(),
        config: bank.config.clone(),
        baseline_design_id: bank.baseline_design_id.clone(),
    })?;
    shadow.output_validator = bank.output_validator.take();
    let outcome = (|| -> Result<ReferenceView, EditError> {
        let budget = admission
            .ram_bytes
            .saturating_sub(old_bytes)
            .saturating_sub(output_workspace);
        prepare_reference(
            &mut shadow,
            ReferenceAdmission::new(budget.max(1))?,
            Some(old_config.clone()),
        )?;
        let candidate = shadow.evaluate(&accepted.design_id, &accepted.delta, Some(ROUTE))?;
        record["fresh_candidate_status"] = json!(candidate.status);
        record["fresh_diagnostics"] = candidate.diagnostics.clone();
        record["fresh_reference"] = shadow
            .reference
            .as_ref()
            .map(ReferenceView::report)
            .unwrap_or(Value::Null);
        record["fresh_counters"] = shadow.counters.to_json();
        if candidate.status != "evaluated" || candidate.j.is_none() || candidate.z.is_none() {
            return Err(EditError::bank(format!(
                "fresh retained solve refused: {}",
                candidate.reason.clone().unwrap_or(candidate.status.clone())
            )));
        }
        if candidate
            .outputs
            .names()
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            != accepted
                .outputs
                .names()
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
        {
            return Err(EditError::bank(
                "fresh retained output roster differs from accepted outputs",
            ));
        }
        let mut worst: f64 = 0.;
        let mut states = Map::new();
        for (name, fresh, retained) in [
            ("j", candidate.j.as_ref(), accepted.j.as_ref()),
            ("z", candidate.z.as_ref(), accepted.z.as_ref()),
        ] {
            let d = relative_difference(
                fresh.map(Vec::as_slice).unwrap_or(&[]),
                retained.map(Vec::as_slice).unwrap_or(&[]),
            );
            worst = worst.max(d);
            states.insert(name.into(), jf(d));
        }
        let mut outputs = Map::new();
        for (name, value) in &candidate.outputs.0 {
            let retained = accepted
                .outputs
                .get(name)
                .map(|v| v.as_vec())
                .unwrap_or_default();
            let d = relative_difference(&value.as_vec(), &retained);
            worst = worst.max(d);
            outputs.insert(name.clone(), jf(d));
        }
        let view = shadow
            .reference
            .as_ref()
            .ok_or_else(|| EditError::bank("fresh reference was not attached"))?;
        let mut references = Map::new();
        let pairs: [(&str, Option<Vec<C64>>, Option<Vec<C64>>); 4] = [
            (
                "Gb",
                view.gb.as_ref().map(|m| m.data.clone()),
                old_arrays.0.as_ref().map(|m| m.data.clone()),
            ),
            ("Db", view.db.clone(), old_arrays.1.clone()),
            ("jb", view.jb.clone(), old_arrays.2.clone()),
            ("zb", view.zb.clone(), old_arrays.3.clone()),
        ];
        for (name, fresh, retained) in pairs {
            let d = relative_difference(
                fresh.as_deref().unwrap_or(&[]),
                retained.as_deref().unwrap_or(&[]),
            );
            worst = worst.max(d);
            references.insert(name.into(), jf(d));
        }
        record["relative_state_differences"] = Value::Object(states);
        record["relative_output_differences"] = Value::Object(outputs);
        record["relative_reference_differences"] = Value::Object(references);
        record["max_relative_difference"] = jf(worst);
        if !worst.is_finite() || worst > bank.config.reverification_tolerance {
            return Err(EditError::bank(format!(
                "fresh compact reconstruction difference {} exceeds fixed tolerance",
                sci(worst)
            )));
        }
        let view = shadow
            .detach_reference()
            .ok_or_else(|| EditError::bank("fresh reference was not attached"))?;
        if let Some(problem) = view.binding_problem(bank) {
            return Err(EditError::bank(format!(
                "fresh reference does not bind the original bank: {problem}"
            )));
        }
        Ok(view)
    })();
    bank.output_validator = shadow.output_validator.take();
    match outcome {
        Ok(view) => {
            let mut superseded = bank.reference.take().expect("checked above");
            record["superseded_reference_release"] = superseded.close();
            bank.reference = Some(view);
            bank.commits_since_reverification = 0;
            bank.maintenance_due = false;
            bank.condition_flag = false;
            record["passed"] = json!(true);
            record["commits_cleared"] = record["commits_before"].clone();
        }
        Err(error) => {
            record["reason"] = json!(error.message);
            record["commits_cleared"] = json!(0);
            bank.state = "invalid".into();
            bank.invalid_reason = Some(format!("compact reconstruction failed: {}", error.message));
            if let Some(mut temporary) = shadow.detach_reference() {
                record["temporary_reference_release"] = temporary.close();
            }
        }
    }
    shadow.close();
    let wall = started.elapsed().as_secs_f64();
    record["wall_s"] = json!(wall);
    let count = bank
        .counters
        .extra
        .get("retained_reconstruction_count")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    bank.counters
        .extra
        .insert("retained_reconstruction_count".into(), json!(count + 1));
    bank.charge("retained_reconstruction_s", wall);
    bank.policy.insert(
        "last_explicit_maintenance_policy".into(),
        json!(MAINTENANCE_POLICY),
    );
    let mut log = json!({"event": "retained_reconstruction"});
    if let (Some(l), Some(r)) = (log.as_object_mut(), record.as_object()) {
        l.extend(r.clone());
    }
    bank.maintenance_log.push(log);
    Ok(record)
}
