//! Raw equation/field journal, including numerical refusals. No saved-answer use.
use super::operator::{Solution, System};
use super::{C, Result, require};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
pub fn admit_artifact_bytes(bytes: usize) -> Result<usize> {
    require(
        (8192..=128 << 20).contains(&bytes),
        "explicit raw artifact budget must be8192..134217728bytes",
    )?;
    Ok(bytes)
}
/// Closed, explicit middle/DD3 opt-in; never used by the legacy admission API.
#[derive(Clone, Copy)]
pub struct MiddleHiLoResources {
    case: &'static str,
    wall_seconds: f64,
    artifact_bytes: usize,
}
impl MiddleHiLoResources {
    pub const PROFILE: &'static str = "pcb-middle-hi-lo-diagnostic/1";
    pub fn admit(
        case: &str,
        precision_profile: &str,
        wall_seconds: f64,
        artifact_bytes: usize,
    ) -> Result<Self> {
        let (case, ceiling) = match case {
            "control1" => ("control1", 30.),
            "dc1" => ("dc1", 300.),
            _ => return Err("middle hi-lo resources require exactcontrol1/dc1".into()),
        };
        require(
            precision_profile == "pcb-dc-double-double-defect-refinement/3"
                && precision_profile == super::dc_precision::PROFILE,
            "middle hi-lo resources require explicitDD3",
        )?;
        require(
            wall_seconds.is_finite() && wall_seconds > 0. && wall_seconds <= ceiling,
            "middle hi-lo wall may only lower30/300seconds",
        )?;
        require(
            (8192..=256 << 20).contains(&artifact_bytes),
            "middle hi-lo artifact bytes must be8192..268435456",
        )?;
        Ok(Self {
            case,
            wall_seconds,
            artifact_bytes,
        })
    }
    pub fn case(self) -> &'static str {
        self.case
    }
    pub fn wall_seconds(self) -> f64 {
        self.wall_seconds
    }
    pub fn artifact_bytes(self) -> usize {
        self.artifact_bytes
    }
}
pub struct Journal {
    root: PathBuf,
    bytes: usize,
    limit_bytes: usize,
    pub index: usize,
    pub last_iteration: usize,
    pub last_field: Vec<C>,
    pub voltage: Vec<C>,
    record_index: usize,
    pub attempted_iteration: usize,
}
impl Journal {
    pub fn reserve_precision(&self, a: &System) -> Result<usize> {
        let n = a.diagonal.len();
        let delta = n
            .checked_mul(super::dc_precision::EXTRA_ARTIFACT_BYTES_PER_NODE)
            .and_then(|v| v.checked_add(8 << 20))
            .ok_or("precision artifact overflow")?;
        let coarse = a.coarse.as_ref().map_or(0, |c| c.basis.len() * n * 16);
        let hierarchy = a.multigrid.as_ref().map_or(0, |m| m.artifact_bound());
        let one = n
            .checked_mul(64)
            .and_then(|v| {
                (a.edges.len() + a.boundary.len())
                    .checked_mul(80)
                    .and_then(|e| v.checked_add(e))
            })
            .and_then(|v| v.checked_add(coarse))
            .and_then(|v| v.checked_add(hierarchy))
            .ok_or("precision closure overflow")?;
        let complete = one
            .checked_mul(3)
            .and_then(|v| v.checked_add(delta))
            .ok_or("precision closure overflow")?;
        require(
            self.bytes
                .checked_add(complete)
                .is_some_and(|v| v <= self.limit_bytes - 8192),
            "complete hi-lo closure exceeds existing artifact cap before iteration",
        )?;
        Ok(complete)
    }
    pub fn new(root: &Path, source: &Value, limit_bytes: usize) -> Result<Self> {
        let limit_bytes = admit_artifact_bytes(limit_bytes)?;
        Self::with_admitted_limit(root, source, limit_bytes)
    }
    pub fn new_precision_middle(
        root: &Path,
        source: &Value,
        resources: MiddleHiLoResources,
    ) -> Result<Self> {
        Self::with_admitted_limit(root, source, resources.artifact_bytes())
    }
    fn with_admitted_limit(root: &Path, source: &Value, limit_bytes: usize) -> Result<Self> {
        fs::create_dir(root).map_err(|e| e.to_string())?;
        let mut result = Self {
            root: root.into(),
            bytes: 0,
            limit_bytes,
            index: 0,
            last_iteration: 0,
            last_field: Vec::new(),
            voltage: Vec::new(),
            record_index: 0,
            attempted_iteration: 0,
        };
        result.record("source", source)?;
        Ok(result)
    }
    pub(super) fn write(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        let total = self
            .bytes
            .checked_add(bytes.len())
            .ok_or("diagnostics byte overflow")?;
        if total > self.limit_bytes - 4096 {
            return Err("raw diagnostics explicit case cap exceeded; no field omission".into());
        }
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.root.join(name))
            .map_err(|e| e.to_string())?;
        file.write_all(bytes).map_err(|e| e.to_string())?;
        self.bytes = total;
        Ok(())
    }
    pub fn record(&mut self, name: &str, value: &Value) -> Result<()> {
        let filename = format!("record-{:04}-{name}.json", self.record_index);
        self.record_index += 1;
        self.write(
            &filename,
            serde_json::to_string_pretty(value)
                .map_err(|e| e.to_string())?
                .as_bytes(),
        )
    }
    fn vector(&mut self, name: &str, v: &[C]) -> Result<()> {
        let mut raw = Vec::with_capacity(v.len() * 16);
        for z in v {
            raw.extend(z.re.to_le_bytes());
            raw.extend(z.im.to_le_bytes());
        }
        self.write(name, &raw)
    }
    pub fn begin(&mut self, a: &System, b: &[C]) -> Result<usize> {
        // Reserve the complete raw result BEFORE numerical iteration. Never
        // silently discard a field/flux mode to fit the artifact ceiling.
        let estimate = a
            .diagonal
            .len()
            .checked_mul(64)
            .and_then(|v| {
                (a.edges.len() + a.boundary.len())
                    .checked_mul(80)
                    .and_then(|e| v.checked_add(e))
            })
            .ok_or("raw diagnostic size overflow")?;
        if self
            .bytes
            .checked_add(estimate)
            .is_none_or(|v| v > self.limit_bytes - 8192)
        {
            return Err("complete raw solve would exceed diagnostics cap before iteration".into());
        }
        let id = self.index;
        let coarse_bytes = a
            .coarse
            .as_ref()
            .map_or(0, |c| c.basis.len() * a.diagonal.len() * 16);
        let hierarchy_bytes = a.multigrid.as_ref().map_or(0, |m| m.artifact_bound());
        if self
            .bytes
            .checked_add(estimate)
            .and_then(|v| v.checked_add(coarse_bytes))
            .and_then(|v| v.checked_add(hierarchy_bytes))
            .is_none_or(|v| v > self.limit_bytes - 8192)
        {
            return Err("raw conditioning basis exceeds artifact cap before iteration".into());
        }
        self.index += 1;
        self.last_iteration = 0;
        self.attempted_iteration = 0;
        self.last_field = vec![C::default(); b.len()];
        self.record("solve-start",&json!({"solve":id,"unknowns":b.len(),"edges":a.edges.len(),"boundary_edges":a.boundary.len(),"arithmetic_profile":"same-edge-difference-explicit-mass/1","PCG_reliable_restart_interval":32,"encoding":"little-endian f64 complex pairs; graph index u64","boundary_voltage":self.voltage.iter().map(|v|[v.re,v.im]).collect::<Vec<_>>()}))?;
        self.vector(&format!("solve{id}-diagonal.c64"), &a.diagonal)?;
        self.vector(&format!("solve{id}-mass.c64"), &a.mass)?;
        if let Some(mg) = &a.multigrid {
            mg.retain(self, id)?;
        }
        if let Some(coarse) = &a.coarse {
            self.record("dc-coarse-Galerkin",&json!({"solve":id,"basis_count":coarse.basis.len(),"galerkin":(0..coarse.basis.len()).map(|i|(0..coarse.basis.len()).map(|j|coarse.galerkin[(i,j)]).collect::<Vec<_>>()).collect::<Vec<_>>()}))?;
            for (index, z) in coarse.basis.iter().enumerate() {
                self.vector(
                    &format!("solve{id}-coarse-Z{index}.c64"),
                    &z.iter().map(|v| C::new(*v, 0.)).collect::<Vec<_>>(),
                )?;
            }
        }
        self.vector(&format!("solve{id}-rhs.c64"), b)?;
        let mut graph = Vec::new();
        for e in &a.edges {
            graph.extend((e.a as u64).to_le_bytes());
            graph.extend((e.b as u64).to_le_bytes());
            graph.extend(e.g.re.to_le_bytes());
            graph.extend(e.g.im.to_le_bytes());
        }
        self.write(&format!("solve{id}-edges.bin"), &graph)?;
        let mut boundary = Vec::new();
        for e in &a.boundary {
            boundary.extend((e.cell as u64).to_le_bytes());
            boundary.extend((e.terminal as u64).to_le_bytes());
            boundary.extend(e.g.re.to_le_bytes());
            boundary.extend(e.g.im.to_le_bytes());
        }
        self.write(&format!("solve{id}-boundary.bin"), &boundary)?;
        Ok(id)
    }
    pub fn finish(
        &mut self,
        id: usize,
        a: &System,
        b: &[C],
        result: &Result<Solution>,
    ) -> Result<()> {
        let (field, iteration, status) = match result {
            Ok(s) => (
                s.x.clone(),
                s.iterations,
                "linear_solve_completed".to_string(),
            ),
            Err(e) => (
                self.last_field.clone(),
                self.last_iteration,
                format!("refused: {e}"),
            ),
        };
        self.vector(&format!("solve{id}-field.c64"), &field)?;
        let mut flux = Vec::new();
        let mut energy = Vec::new();
        for e in &a.edges {
            let d = field[e.a] - field[e.b];
            flux.push(e.g * d);
            energy.push(e.g * d.norm_sqr());
        }
        for e in &a.boundary {
            let d = field[e.cell] - self.voltage.get(e.terminal).copied().unwrap_or_default();
            flux.push(e.g * d);
            energy.push(e.g * d.norm_sqr());
        }
        self.vector(&format!("solve{id}-edge-then-boundary-flux.c64"), &flux)?;
        self.vector(&format!("solve{id}-edge-then-boundary-energy.c64"), &energy)?;
        let fresh = a.residual(&field, b);
        self.record("solve-end",&json!({"solve":id,"status":status,"last_committed_iteration":iteration,"attempted_iteration":self.attempted_iteration,"fresh_residual":fresh.json(),"physical_qualified":false}))
    }
    pub fn field(&mut self, name: &str, value: &[C]) -> Result<()> {
        let id = self.record_index;
        self.record_index += 1;
        self.vector(&format!("record{id}-{name}.c64"), value)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn typed_middle_journal_does_not_raise_legacy_artifact_admission() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        let root = base.join(format!("pcb-middle-hilo-journal-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        assert!(Journal::new(&root.join("legacy-high"), &json!({}), 256 << 20).is_err());
        assert!(!root.join("legacy-high").exists());
        assert!(admit_artifact_bytes((128 << 20) + 1).is_err());
        let token = MiddleHiLoResources::admit(
            "control1",
            super::super::dc_precision::PROFILE,
            30.,
            256 << 20,
        )
        .unwrap();
        let high = Journal::new_precision_middle(
            &root.join("explicit"),
            &json!({"synthetic":true}),
            token,
        )
        .unwrap();
        assert_eq!(high.limit_bytes, 256 << 20);
        let lower =
            MiddleHiLoResources::admit("dc1", super::super::dc_precision::PROFILE, 17., 8192)
                .unwrap();
        let mut lowered =
            Journal::new_precision_middle(&root.join("lower"), &json!({}), lower).unwrap();
        assert_eq!(lowered.limit_bytes, 8192);
        assert!(lowered.write("must-not-fit", &[0u8; 4096]).is_err());
        assert!(!root.join("lower/must-not-fit").exists());
        let resolved = root.canonicalize().unwrap();
        assert_eq!(resolved.parent(), Some(base.as_path()));
        fs::remove_dir_all(resolved).unwrap();
    }
    #[test]
    fn explicit_artifact_cap_is_finite_integer_bounded_and_default_unchanged() {
        assert_eq!(admit_artifact_bytes(64 << 20).unwrap(), 64 << 20);
        assert_eq!(admit_artifact_bytes(128 << 20).unwrap(), 128 << 20);
        for bad in [0, 8191, (128 << 20) + 1, usize::MAX] {
            assert!(admit_artifact_bytes(bad).is_err());
        }
    }
    use crate::reference::operator::Limits;
    use std::time::{Duration, Instant};
    #[test]
    fn iteration_and_wall_refusals_retain_exact_last_field_rhs_flux_and_position() {
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .canonicalize()
            .unwrap();
        for wall in [false, true] {
            let root = base.join(format!("pcb-raw-unit-{}-{wall}", std::process::id()));
            let mut limits = Limits::new(1.)
                .unwrap()
                .diagnostics(&root, &json!({"synthetic_operator_unit":true}), 64 << 20)
                .unwrap();
            if wall {
                limits.start = Instant::now() - Duration::from_secs(2);
            } else {
                limits.iterations = 0;
            }
            let mut a = System::new(2);
            a.edge(0, 1, C::new(1., 0.)).unwrap();
            a.boundary(0, 0, C::new(2., 0.)).unwrap();
            a.boundary(1, 1, C::new(2., 0.)).unwrap();
            let v = [C::new(1., 0.), C::default()];
            limits.voltage(&v);
            assert!(a.solve(&a.rhs(&v), &limits).is_err());
            assert_eq!(
                fs::read(root.join("solve0-field.c64")).unwrap(),
                vec![0u8; 32]
            );
            assert_eq!(fs::read(root.join("solve0-rhs.c64")).unwrap().len(), 32);
            assert_eq!(
                fs::read(root.join("solve0-edge-then-boundary-flux.c64"))
                    .unwrap()
                    .len(),
                48
            );
            let end: Value =
                serde_json::from_slice(&fs::read(root.join("record-0002-solve-end.json")).unwrap())
                    .unwrap();
            assert_eq!(end["last_committed_iteration"], 0);
            assert!(end["status"].as_str().unwrap().starts_with("refused:"));
            assert!(root.canonicalize().unwrap().starts_with(&base));
            fs::remove_dir_all(&root).unwrap();
        }
    }
}
