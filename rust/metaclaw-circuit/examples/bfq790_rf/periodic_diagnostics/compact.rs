//! Lossless diagnostic-only context interning. Ordinary profile JSON is unchanged.
use super::*;
use serde::ser::SerializeMap;
use std::{borrow::Cow, collections::BTreeMap};

#[derive(Default)]
struct Registry<'a> {
    values: Vec<&'a Value>,
    keys: Vec<Cow<'a, str>>,
}
impl<'a> Registry<'a> {
    fn insert(&mut self, key: Cow<'a, str>, value: &'a Value) -> Result<usize> {
        // JSON equality alone would merge signed zero. Exact canonical encoding
        // preserves every original context value and its old map identity.
        if let Some(index) = self
            .keys
            .iter()
            .position(|old| old.as_ref() == key.as_ref())
        {
            return Ok(index);
        }
        self.values.try_reserve(1).map_err(|_| Error::Budget)?;
        self.keys.try_reserve(1).map_err(|_| Error::Budget)?;
        let index = self.values.len();
        self.values.push(value);
        self.keys.push(key);
        Ok(index)
    }
    fn value(&mut self, value: &'a Value) -> Result<usize> {
        let key = serde_json::to_string(value).map_err(|e| invalid(&e.to_string()))?;
        self.insert(Cow::Owned(key), value)
    }
    fn existing(&mut self, key: &'a str, value: &'a Value) -> Result<usize> {
        if serde_json::to_string(value).map_err(|e| invalid(&e.to_string()))? != key {
            return Err(invalid(
                "profile context key differs from its exact JSON value",
            ));
        }
        self.insert(Cow::Borrowed(key), value)
    }
}

#[derive(Serialize)]
struct HookGroup<'a> {
    context_id: Option<usize>,
    // None means the existing empty/unobserved admission key, never an invented
    // admission context. Hook names and all original counters/times are retained.
    hooks: &'a BTreeMap<String, profile::Hook>,
}
#[derive(Serialize)]
struct Operation<'a> {
    admission_context_ids: Vec<usize>,
    hooks_by_context_id: Vec<HookGroup<'a>>,
    exact_state_repeated_qf_j_queries: u64,
    exact_state_mixed_hook_repeats: u64,
}
struct Body<'a>(&'a serde_json::Map<String, Value>);
impl Serialize for Body<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(
            self.0.len() - usize::from(self.0.contains_key("context")),
        ))?;
        for (key, value) in self.0 {
            if key != "context" {
                map.serialize_entry(key, value)?;
            }
        }
        map.end()
    }
}
#[derive(Serialize)]
struct Fresh<'a> {
    context_id: Option<usize>,
    // Absence is represented separately from a context whose actual value is null.
    data: Body<'a>,
}

#[derive(Serialize)]
pub(super) struct Witness<'a> {
    schema: &'static str,
    encoding: &'static str,
    source_binding: Option<&'a Value>,
    context_registry: Vec<&'a Value>,
    operation_profile: Option<Operation<'a>>,
    last_admission_context_id: Option<usize>,
    #[serde(rename = "fresh_initialization_C_G")]
    fresh: Vec<Fresh<'a>>,
    primary_math_error: Option<&'a ErrorEvidence>,
    missing_profile_is_unobserved: bool,
    qualification_claim: bool,
}
impl<'a> Witness<'a> {
    pub(super) fn new(source: &'a ProfileWitness<'a>) -> Result<Self> {
        if source.schema != PROFILE_SCHEMA {
            return Err(invalid(
                "explicit compact diagnostic profile schema required",
            ));
        }
        let mut registry = Registry::default();
        let operation_profile = if let Some(profile) = source.operation_profile {
            let mut indices = BTreeMap::new();
            let mut admission_context_ids = Vec::new();
            for (key, value) in profile.diagnostic_contexts() {
                let id = registry.existing(key, value)?;
                indices.insert(key, id);
                admission_context_ids.push(id);
            }
            let mut hooks_by_context_id = Vec::new();
            for (key, hooks) in profile.diagnostic_hooks() {
                let context_id = match indices.get(key) {
                    Some(id) => Some(*id),
                    None if key.is_empty() => None,
                    None => {
                        return Err(invalid(
                            "profile hooks reference an absent admission context",
                        ));
                    }
                };
                hooks_by_context_id.push(HookGroup { context_id, hooks });
            }
            let (exact_state_repeated_qf_j_queries, exact_state_mixed_hook_repeats) =
                profile.diagnostic_repeats();
            Some(Operation {
                admission_context_ids,
                hooks_by_context_id,
                exact_state_repeated_qf_j_queries,
                exact_state_mixed_hook_repeats,
            })
        } else {
            None
        };
        let mut fresh = Vec::new();
        fresh
            .try_reserve_exact(source.fresh_initialization_c_g.len())
            .map_err(|_| Error::Budget)?;
        for value in source.fresh_initialization_c_g {
            let data = value
                .as_object()
                .ok_or_else(|| invalid("actual fresh C/G record must be an object"))?;
            let context_id = data
                .get("context")
                .map(|value| registry.value(value))
                .transpose()?;
            fresh.push(Fresh {
                context_id,
                data: Body(data),
            });
        }
        let last_admission_context_id = source
            .last_admission_context
            .map(|value| registry.value(value))
            .transpose()?;
        Ok(Self {
            schema: PROFILE_SCHEMA,
            encoding: "exact-context-registry/1",
            source_binding: source.source_binding,
            context_registry: registry.values,
            operation_profile,
            last_admission_context_id,
            fresh,
            primary_math_error: source.primary_math_error,
            missing_profile_is_unobserved: source.missing_profile_is_unobserved,
            qualification_claim: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    // Reconstruct the complete pre-compaction value, including all original
    // context-string map keys. Tests compare canonical bytes, not f64 equality.
    fn expand(value: &Value) -> Value {
        assert_eq!(value["encoding"], "exact-context-registry/1");
        let registry = value["context_registry"].as_array().unwrap();
        let context = |id: &Value| registry[id.as_u64().unwrap() as usize].clone();
        let operation = if value["operation_profile"].is_null() {
            Value::Null
        } else {
            let source = &value["operation_profile"];
            let mut contexts = serde_json::Map::new();
            for id in source["admission_context_ids"].as_array().unwrap() {
                let actual = context(id);
                contexts.insert(actual.to_string(), actual);
            }
            let mut hooks = serde_json::Map::new();
            for row in source["hooks_by_context_id"].as_array().unwrap() {
                let key = if row["context_id"].is_null() {
                    String::new()
                } else {
                    context(&row["context_id"]).to_string()
                };
                assert!(hooks.insert(key, row["hooks"].clone()).is_none());
            }
            json!({"admission_contexts":contexts,"hooks_by_last_admission":hooks,
                "exact_state_repeated_qf_j_queries":source["exact_state_repeated_qf_j_queries"],
                "exact_state_mixed_hook_repeats":source["exact_state_mixed_hook_repeats"]})
        };
        let mut fresh = Vec::new();
        for row in value["fresh_initialization_C_G"].as_array().unwrap() {
            let mut body = row["data"].as_object().unwrap().clone();
            if !row["context_id"].is_null() {
                assert!(
                    body.insert("context".into(), context(&row["context_id"]))
                        .is_none()
                );
            }
            fresh.push(Value::Object(body));
        }
        let last = if value["last_admission_context_id"].is_null() {
            Value::Null
        } else {
            context(&value["last_admission_context_id"])
        };
        json!({"schema":value["schema"],"source_binding":value["source_binding"],
            "operation_profile":operation,"last_admission_context":last,
            "fresh_initialization_C_G":fresh,"primary_math_error":value["primary_math_error"],
            "missing_profile_is_unobserved":value["missing_profile_is_unobserved"]})
    }
    fn same_bytes(witness: &ProfileWitness<'_>, compact: &Value) {
        let expected = serde_json::to_value(witness).unwrap();
        assert_eq!(
            serde_json::to_vec(&expand(compact)).unwrap(),
            serde_json::to_vec(&expected).unwrap()
        );
    }

    #[test]
    fn exact_context_registry_roundtrip_preserves_signed_zero_all_hooks_and_fresh_data() {
        let mut profile = profile::OperationProfile::default();
        // The existing unobserved admission key must not become a fake context.
        profile.record("charge", Some(&[1.]), Instant::now(), false);
        let negative = json!({"step":-0.0,"label":"quoted\"value\nnext"});
        let positive = json!({"step":0.0,"label":"quoted\"value\nnext"});
        for context in [&negative, &positive] {
            profile.context(context.clone());
            profile.record("charge", Some(&[2.]), Instant::now(), false);
            profile.record("analytic_jacobian", Some(&[2.]), Instant::now(), true);
        }
        let fresh = vec![
            json!({"context":negative,"C":[[1.,2.]],"G":[[3.,4.]],"extra":"retained"}),
            json!({"context":positive,"physical_state":[1.,-0.0],"actual_analytic_entries":null}),
            json!({"context":null,"original_context_was_null":true}),
            json!({"context_absent":true}),
        ];
        let witness = ProfileWitness {
            schema: PROFILE_SCHEMA,
            source_binding: None,
            operation_profile: Some(&profile),
            last_admission_context: profile.last_admission_context(),
            fresh_initialization_c_g: &fresh,
            primary_math_error: None,
            missing_profile_is_unobserved: false,
        };
        let compact = serde_json::to_value(Witness::new(&witness).unwrap()).unwrap();
        assert_eq!(compact["context_registry"].as_array().unwrap().len(), 3);
        assert_eq!(compact["qualification_claim"], false);
        same_bytes(&witness, &compact);
        assert_eq!(
            compact["fresh_initialization_C_G"][3]["context_id"],
            Value::Null
        );
    }

    #[test]
    fn actual_fixed_extent_keeps_large_repeated_context_once_without_recomputation() {
        let context = json!({"model_context_fixture":"x".repeat(1024*1024),"steps":512});
        let mut profile = profile::OperationProfile::default();
        profile.context(context.clone());
        profile.record("charge", Some(&[1.]), Instant::now(), false);
        let fresh = vec![
            json!({"context":context,"C":[[1.]],"G":[[2.]]}),
            json!({"context":context,"C":[[3.]],"G":[[4.]]}),
        ];
        let witness = ProfileWitness {
            schema: PROFILE_SCHEMA,
            source_binding: None,
            operation_profile: Some(&profile),
            last_admission_context: profile.last_admission_context(),
            fresh_initialization_c_g: &fresh,
            primary_math_error: None,
            missing_profile_is_unobserved: false,
        };
        assert!(serde_json::to_vec(&witness).unwrap().len() > PROFILE_BYTES);
        let compact = serde_json::to_value(Witness::new(&witness).unwrap()).unwrap();
        assert_eq!(compact["context_registry"].as_array().unwrap().len(), 1);
        assert!(serde_json::to_vec(&compact).unwrap().len() < 2 * 1024 * 1024);
        same_bytes(&witness, &compact);
        let path = super::super::tests::directory();
        let files = Files::new(&path).unwrap();
        let session = DiagnosticSession::new(1, Default::default()).unwrap();
        let status = files.capture(&session, &witness);
        assert!(status.evidence_complete && status.trace_finalized && status.profile_finalized);
        let saved: Value = serde_json::from_slice(
            &fs::read(path.join("FAILURE_OR_SUCCESS_PROFILE.json")).unwrap(),
        )
        .unwrap();
        same_bytes(&witness, &saved);
        assert_eq!(
            files.profile.metadata().unwrap().len(),
            PROFILE_BYTES as u64
        );
        super::super::tests::clean(files, &path);
    }

    #[test]
    fn malformed_fresh_data_and_wrong_schema_refuse_instead_of_dropping_values() {
        let fresh = vec![json!([1., 2.])];
        let mut witness = ProfileWitness {
            schema: PROFILE_SCHEMA,
            source_binding: None,
            operation_profile: None,
            last_admission_context: None,
            fresh_initialization_c_g: &fresh,
            primary_math_error: None,
            missing_profile_is_unobserved: true,
        };
        assert!(Witness::new(&witness).is_err());
        witness.fresh_initialization_c_g = &[];
        witness.schema = "metaclaw.periodic-existing-work-profile/1";
        assert!(Witness::new(&witness).is_err());
        let profile = profile::OperationProfile::default();
        assert_eq!(
            serde_json::to_value(&profile).unwrap(),
            json!({
            "hooks_by_last_admission":{},"admission_contexts":{},
            "exact_state_repeated_qf_j_queries":0,"exact_state_mixed_hook_repeats":0})
        );
    }
}
