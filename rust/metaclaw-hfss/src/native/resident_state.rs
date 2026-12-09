//! Original same-design resident reset predicates, implemented through native
//! v242 calls. A reset is preparation, never a solve or retained-LU proof.
use super::{
    scripting::{Client, Positional},
    wire as w,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeMap, time::Instant};

type Result<T> = std::result::Result<T, String>;
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Policy {
    Rebuild,
    RetainMeshClearFields,
}

/// Keep scalar type: 0.0, "0", and null are not native boolean evidence.
pub fn native_flag(value: &Value) -> Result<bool> {
    match value {
        Value::Bool(v) => Ok(*v),
        Value::Number(v) if v.as_i64() == Some(0) => Ok(false),
        Value::Number(v) if v.as_i64() == Some(1) => Ok(true),
        _ => Err("An explicit native boolean or integer 0/1 is required".into()),
    }
}
fn solutions(setup: &str) -> Result<[String; 2]> {
    if !super::name(setup) {
        return Err("A bound native setup is required".into());
    }
    Ok([
        format!("{setup} : LastAdaptive"),
        format!("{setup} : DesignSweep"),
    ])
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub variation: String,
    pub mesh: bool,
    pub fields: BTreeMap<String, bool>,
    pub matrix_data: BTreeMap<String, bool>,
}
impl State {
    fn validate(&self, setup: &str) -> Result<()> {
        let names = solutions(setup)?;
        if self.variation.len() > 65536
            || self.variation.contains('\0')
            || self.fields.len() != 2
            || self.matrix_data.len() != 2
            || names
                .iter()
                .any(|v| !self.fields.contains_key(v) || !self.matrix_data.contains_key(v))
        {
            return Err("Resident state does not cover the exact setup solutions".into());
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Snapshot {
    Variations { rows: BTreeMap<String, Vec<String>> },
    State { value: State },
}
fn validate_snapshot(snapshot: &Snapshot, setup: &str, policy: Policy, before: bool) -> Result<()> {
    match (policy, snapshot) {
        (Policy::Rebuild, Snapshot::Variations { rows }) => {
            if rows.len() != 2
                || solutions(setup)?.iter().any(|v| !rows.contains_key(v))
                || rows.values().any(|r| {
                    r.len() > 65536 || r.iter().any(|v| v.len() > 65536 || v.contains('\0'))
                })
            {
                return Err("Resident variation roster differs or exceeds bound".into());
            }
            if rows
                .values()
                .any(|v| if before { v.is_empty() } else { !v.is_empty() })
            {
                return Err(if before {
                    "No completed native solution exists before reset"
                } else {
                    "Native solutions remain after full reset"
                }
                .into());
            }
        }
        (Policy::RetainMeshClearFields, Snapshot::State { value }) => {
            value.validate(setup)?;
            if !value.mesh || value.fields.values().any(|v| if before { !v } else { *v }) {
                return Err(if before {
                    "Prepared native mesh and fields are required"
                } else {
                    "Fields were not cleared or prepared mesh was lost"
                }
                .into());
            }
        }
        _ => return Err("Reset policy and native observation type differ".into()),
    }
    Ok(())
}
/// Replayable predicate shared by actual calls and original-algorithm fixtures.
/// Matrix-data presence is retained as evidence but never promoted to LU reuse.
pub fn assess_reset(
    setup: &str,
    policy: Policy,
    before: &Snapshot,
    returned: &Value,
    after: &Snapshot,
) -> Result<Value> {
    validate_snapshot(before, setup, policy, true)?;
    if !(returned.is_null() || returned == &json!(true)) {
        return Err("Unexpected native delete acknowledgement".into());
    }
    validate_snapshot(after, setup, policy, false)?;
    if let (Snapshot::State { value: a }, Snapshot::State { value: b }) = (before, after) {
        if a.variation != b.variation {
            return Err("Nominal variation changed during resident reset".into());
        }
    }
    Ok(match policy {
        Policy::Rebuild => {
            json!({"method":"odesign.DeleteFullVariation([All], False)","before_variations":match before{Snapshot::Variations{rows}=>json!(rows),_=>unreachable!()},"after_variations":match after{Snapshot::Variations{rows}=>json!(rows),_=>unreachable!()},"native_return":returned,"verified":true,"reuse":{"mesh":false,"factorization":false,"basis":false,"saved_answer":false}})
        }
        Policy::RetainMeshClearFields => {
            json!({"method":"odesign.DeleteFieldVariation([All], False, False, False)","before_state":match before{Snapshot::State{value}=>json!(value),_=>unreachable!()},"after_state":match after{Snapshot::State{value}=>json!(value),_=>unreachable!()},"native_return":returned,"verified":true,"reuse":{"mesh":true,"factorization":null,"basis":false,"saved_answer":false},"reuse_allowed":{"mesh":true,"factorization":true,"basis":false,"saved_answer":false},"factorization_observation":"HasMatrixData records native matrix data, not LU-factor retention","fresh_solve_evidence_pending":true})
        }
    })
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub schema: String,
    pub setup: String,
    pub policy: Policy,
    pub before: Snapshot,
    pub native_return: Option<Value>,
    pub after: Option<Snapshot>,
    pub dispatch_count: u32,
    pub error: Option<String>,
    pub verified: bool,
    pub reset: Option<Value>,
    pub reset_seconds: f64,
    pub fresh_solve_count: u32,
}
trait Backend {
    async fn read(&mut self, setup: &str, policy: Policy) -> Result<Snapshot>;
    async fn delete(&mut self, policy: Policy) -> Result<Value>;
}
async fn reset<B: Backend>(backend: &mut B, setup: &str, policy: Policy) -> Result<Outcome> {
    let began = Instant::now();
    let before = backend.read(setup, policy).await?;
    validate_snapshot(&before, setup, policy, true)?;
    let mut out = Outcome {
        schema: "metaclaw.hfss.native-resident-reset/1".into(),
        setup: setup.into(),
        policy,
        before,
        native_return: None,
        after: None,
        dispatch_count: 1,
        error: None,
        verified: false,
        reset: None,
        reset_seconds: 0.,
        fresh_solve_count: 0,
    };
    // A lost acknowledgement may follow an actual destructive mutation. Read
    // the state once, retain both observations, and never retry the mutation.
    match backend.delete(policy).await {
        Ok(v) => out.native_return = Some(v),
        Err(e) => out.error = Some(e),
    }
    match backend.read(setup, policy).await {
        Ok(v) => out.after = Some(v),
        Err(e) => {
            out.error = Some(format!(
                "{}; post-reset readback: {e}",
                out.error.as_deref().unwrap_or("no dispatch error")
            ))
        }
    }
    if out.error.is_none() {
        match assess_reset(
            setup,
            policy,
            &out.before,
            out.native_return
                .as_ref()
                .expect("successful dispatch has return"),
            out.after.as_ref().expect("successful readback has state"),
        ) {
            Ok(v) => {
                out.verified = true;
                out.reset = Some(v);
            }
            Err(e) => out.error = Some(e),
        }
    }
    out.reset_seconds = began.elapsed().as_secs_f64();
    Ok(out)
}
struct Native<'a> {
    client: &'a mut Client,
    design: &'a w::Service,
    solutions: w::Service,
}
impl Backend for Native<'_> {
    async fn read(&mut self, setup: &str, policy: Policy) -> Result<Snapshot> {
        let names = solutions(setup)?;
        if policy == Policy::Rebuild {
            let mut rows = BTreeMap::new();
            for name in names {
                let got: w::Returned = self
                    .client
                    .call(
                        &self.solutions,
                        w::Method::ListVariations,
                        Positional(vec![json!(name)]),
                    )
                    .await?;
                let values: Vec<String> =
                    serde_json::from_value(got.array()?).map_err(|e| e.to_string())?;
                rows.insert(name, values);
            }
            return Ok(Snapshot::Variations { rows });
        }
        let variation: w::Text = self
            .client
            .call(self.design, w::Method::GetNominalVariation, w::Empty {})
            .await?;
        let got: w::Returned = self
            .client
            .call(
                &self.solutions,
                w::Method::HasMesh,
                Positional(vec![json!(setup), json!(variation.value)]),
            )
            .await?;
        let mesh = native_flag(&got.array()?)?;
        let mut fields = BTreeMap::new();
        let mut matrix_data = BTreeMap::new();
        for name in names {
            for (method, target) in [
                (w::Method::HasFields, &mut fields),
                (w::Method::HasMatrixData, &mut matrix_data),
            ] {
                let got: w::Returned = self
                    .client
                    .call(
                        &self.solutions,
                        method,
                        Positional(vec![json!(name), json!(variation.value)]),
                    )
                    .await?;
                target.insert(name.clone(), native_flag(&got.array()?)?);
            }
        }
        Ok(Snapshot::State {
            value: State {
                variation: variation.value,
                mesh,
                fields,
                matrix_data,
            },
        })
    }
    async fn delete(&mut self, policy: Policy) -> Result<Value> {
        let (method, args) = match policy {
            Policy::Rebuild => (
                w::Method::DeleteFullVariation,
                vec![json!(["All"]), json!(false)],
            ),
            Policy::RetainMeshClearFields => (
                w::Method::DeleteFieldVariation,
                vec![json!(["All"]), json!(false), json!(false), json!(false)],
            ),
        };
        let got: w::Returned = self
            .client
            .call(self.design, method, Positional(args))
            .await?;
        got.array()
    }
}
/// Requires the already-owned endpoint and caller-bound design. It never opens
/// another project, changes physical settings, starts Analyze or exports fields.
pub async fn reset_owned(
    client: &mut Client,
    design: &w::Service,
    owned_pid: u32,
    setup: &str,
    policy: Policy,
) -> Result<Outcome> {
    solutions(setup)?;
    let pid: w::Integer = client
        .call(&w::desktop(), w::Method::GetProcessId, w::Empty {})
        .await?;
    if owned_pid == 0
        || pid.value != i32::try_from(owned_pid).map_err(|_| "PID out of native range")?
    {
        return Err("Resident endpoint differs from owned desktop".into());
    }
    let busy: w::Boolean = client
        .call(
            &w::desktop(),
            w::Method::AreThereSimulationsRunning,
            w::Empty {},
        )
        .await?;
    if busy.value {
        return Err("Resident reset requires an idle owned desktop".into());
    }
    super::read_constructed_modal(client, design).await?;
    let got: w::Returned = client
        .call(
            design,
            w::Method::GetModule,
            w::Text {
                value: "Solutions".into(),
            },
        )
        .await?;
    let mut native = Native {
        client,
        design,
        solutions: got.service("aedt.module.Native")?,
    };
    reset(&mut native, setup, policy).await
}

#[cfg(test)]
mod tests {
    use super::*;
    fn state(fields: bool, mesh: bool) -> Snapshot {
        Snapshot::State {
            value: State {
                variation: String::new(),
                mesh,
                fields: solutions("Setup1").unwrap().map(|v| (v, fields)).into(),
                matrix_data: solutions("Setup1").unwrap().map(|v| (v, true)).into(),
            },
        }
    }
    fn variations(full: bool) -> Snapshot {
        Snapshot::Variations {
            rows: solutions("Setup1")
                .unwrap()
                .map(|v| (v, if full { vec![String::new()] } else { vec![] }))
                .into(),
        }
    }
    struct Fixture {
        states: Vec<Snapshot>,
        calls: Vec<&'static str>,
        fail: bool,
    }
    impl Backend for Fixture {
        async fn read(&mut self, _: &str, _: Policy) -> Result<Snapshot> {
            self.calls.push("read");
            Ok(self.states.remove(0))
        }
        async fn delete(&mut self, _: Policy) -> Result<Value> {
            self.calls.push("delete");
            if self.fail {
                Err("lost acknowledgement".into())
            } else {
                Ok(Value::Null)
            }
        }
    }
    #[test]
    fn flags_require_original_scalar_types() {
        for v in [json!(false), json!(0)] {
            assert!(!native_flag(&v).unwrap());
        }
        for v in [json!(true), json!(1)] {
            assert!(native_flag(&v).unwrap());
        }
        for v in [json!(0.0), json!(1.0), json!("0"), json!(-1), Value::Null] {
            assert!(native_flag(&v).is_err());
        }
    }
    #[test]
    fn exact_original_resident_reuse_flags() {
        let v = assess_reset(
            "Setup1",
            Policy::RetainMeshClearFields,
            &state(true, true),
            &Value::Null,
            &state(false, true),
        )
        .unwrap();
        assert!(v["reuse"]["factorization"].is_null());
        assert_eq!(v["reuse"]["saved_answer"], false);
        assert_eq!(v["fresh_solve_evidence_pending"], true);
        let v = assess_reset(
            "Setup1",
            Policy::Rebuild,
            &variations(true),
            &json!(true),
            &variations(false),
        )
        .unwrap();
        assert_eq!(v["reuse"]["mesh"], false);
    }
    #[test]
    fn stale_fields_mesh_loss_unknown_ack_and_wrong_rosters_refuse() {
        for after in [state(true, true), state(false, false)] {
            assert!(
                assess_reset(
                    "Setup1",
                    Policy::RetainMeshClearFields,
                    &state(true, true),
                    &Value::Null,
                    &after
                )
                .is_err()
            );
        }
        for ack in [json!(1), json!(false), json!("true")] {
            assert!(
                assess_reset(
                    "Setup1",
                    Policy::Rebuild,
                    &variations(true),
                    &ack,
                    &variations(false)
                )
                .is_err()
            );
        }
        assert!(
            assess_reset(
                "Other",
                Policy::Rebuild,
                &variations(true),
                &Value::Null,
                &variations(false)
            )
            .is_err()
        );
        let mut after = state(false, true);
        if let Snapshot::State { value } = &mut after {
            value.variation = "a=2".into();
        }
        assert!(
            assess_reset(
                "Setup1",
                Policy::RetainMeshClearFields,
                &state(true, true),
                &Value::Null,
                &after
            )
            .is_err()
        );
    }
    #[test]
    fn lost_ack_is_not_retried_or_promoted_even_if_fields_gone() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let mut f = Fixture {
                    states: vec![state(true, true), state(false, true)],
                    calls: vec![],
                    fail: true,
                };
                let result = reset(&mut f, "Setup1", Policy::RetainMeshClearFields)
                    .await
                    .unwrap();
                assert!(!result.verified);
                assert!(result.after.is_some());
                assert_eq!(result.fresh_solve_count, 0);
                assert_eq!(f.calls, ["read", "delete", "read"]);
            });
    }
    #[test]
    fn invalid_before_cannot_mutate_and_valid_reset_never_solves() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let mut f = Fixture {
                    states: vec![variations(false)],
                    calls: vec![],
                    fail: false,
                };
                assert!(reset(&mut f, "Setup1", Policy::Rebuild).await.is_err());
                assert_eq!(f.calls, ["read"]);
                let mut f = Fixture {
                    states: vec![variations(true), variations(false)],
                    calls: vec![],
                    fail: false,
                };
                let result = reset(&mut f, "Setup1", Policy::Rebuild).await.unwrap();
                assert!(result.verified);
                assert_eq!(result.fresh_solve_count, 0);
                assert_eq!(result.dispatch_count, 1);
            });
    }
}
