//! Original plan-to-plan reuse advisory. It grants no native recovery, mesh,
//! LU, source-bank or answer-cache authority.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
pub const SECTIONS: [&str; 6] = [
    "physical",
    "source",
    "output_scope",
    "numerics",
    "request",
    "environment",
];
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub old_plan: Value,
    pub new_plan: Value,
}
impl Request {
    pub fn classify(&self) -> Result<Value, String> {
        for value in [&self.old_plan, &self.new_plan] {
            let identity = value["identity"]
                .as_object()
                .ok_or("Reuse requires original plan identity")?;
            if value["schema"] != "metaclaw.hfss.plan/1"
                || identity.len() != SECTIONS.len()
                || SECTIONS.iter().any(|k| !identity.contains_key(*k))
            {
                return Err("Reuse compares exactly the original plan identity sections".into());
            }
        }
        let mut changed = vec![];
        if self.old_plan["family"] != self.new_plan["family"] {
            changed.push("family");
        }
        for name in SECTIONS {
            if self.old_plan["identity"][name] != self.new_plan["identity"][name] {
                changed.push(name);
            }
        }
        let blocking = changed.iter().any(|v| {
            matches!(
                *v,
                "family" | "physical" | "source" | "numerics" | "environment"
            )
        });
        let (class, allowed) = if changed.is_empty() {
            ("identical_request_new_run", vec!["validated_plan"])
        } else if !blocking
            && matches!(
                self.new_plan["family"].as_str(),
                Some("antenna_scene" | "rfic60")
            )
        {
            (
                "extraction_only_from_retained_solution",
                vec!["retained_solved_project", "retained_field_solution"],
            )
        } else {
            ("none", vec![])
        };
        Ok(
            json!({"schema":"metaclaw.hfss.reuse-classification/1","reuse_class":class,"allowed_retained_assets":allowed,"invalidations":changed,"fresh_solve_required":class!="extraction_only_from_retained_solution","answer_cache_permitted":false,"authority":"advisory; native recovery proofs re-verify source and numerics before any extraction"}),
        )
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn plan() -> Value {
        json!({"schema":"metaclaw.hfss.plan/1","family":"antenna_scene","identity":SECTIONS.into_iter().map(|k|(k.to_string(),json!(k))).collect::<serde_json::Map<_,_>>()})
    }
    #[test]
    fn equal_requires_new_run_and_every_physical_change_invalidates() {
        let old = plan();
        let x = Request {
            old_plan: old.clone(),
            new_plan: old.clone(),
        }
        .classify()
        .unwrap();
        assert_eq!(x["reuse_class"], "identical_request_new_run");
        assert_eq!(x["answer_cache_permitted"], false);
        for key in ["physical", "source", "numerics", "environment"] {
            let mut new = old.clone();
            new["identity"][key] = json!("changed");
            let x = Request {
                old_plan: old.clone(),
                new_plan: new,
            }
            .classify()
            .unwrap();
            assert_eq!(x["reuse_class"], "none");
            assert_eq!(x["invalidations"], json!([key]));
        }
    }
    #[test]
    fn only_original_extraction_families_and_complete_identity_are_admitted() {
        for family in ["antenna_scene", "rfic60", "planar_filter"] {
            let mut old = plan();
            old["family"] = json!(family);
            let mut new = old.clone();
            new["identity"]["output_scope"] = json!("changed");
            let x = Request {
                old_plan: old,
                new_plan: new,
            }
            .classify()
            .unwrap();
            assert_eq!(x["fresh_solve_required"], family == "planar_filter");
        }
        let old = plan();
        let mut new = old.clone();
        new["identity"]["unknown"] = json!("x");
        assert!(
            Request {
                old_plan: old,
                new_plan: new
            }
            .classify()
            .is_err()
        );
    }
}
