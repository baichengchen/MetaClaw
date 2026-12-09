//! Editor/state integration only; the retained original-method arithmetic suite
//! is separate and is not repeated by these tests.
use metaclaw_studio::learning::{
    self,
    workspace::{self, State},
};
use serde_json::{Value, json};

#[test]
fn methods_retain_independent_raw_inputs_components_and_sweeps() {
    let mut s = State::default();
    let first = s.selected.clone();
    s.edit_input("f1Hz", "1.25").unwrap();
    s.edit_sweep("low", "0.025").unwrap();
    s.select("matching.pi-t-reactive").unwrap();
    s.edit_input("sourceR", "75.").unwrap();
    s.select(&first).unwrap();
    assert_eq!(s.current().draft.input_text["f1Hz"], "1.25");
    assert_eq!(s.current().draft.sweep_low_ghz, "0.025");
    let raw = s.saved().unwrap();
    let mut restored = State::default();
    restored.restore(Some(&raw)).unwrap();
    assert_eq!(restored.saved().unwrap(), raw);
    assert!(restored.current().calculation.is_none());
    restored.select("matching.pi-t-reactive").unwrap();
    assert_eq!(restored.current().draft.input_text["sourceR"], "75.");
    assert!(restored.current().calculation.is_none());
}
#[test]
fn actual_component_invocation_and_configured_sweep_are_bound_to_current_inputs() {
    let mut s = State::default();
    s.calculate().unwrap();
    let part = s.current().parts[0].clone();
    let id = part["id"].as_str().unwrap();
    let changed = part["value"].as_f64().unwrap() * 1.25;
    s.edit_component(id, &changed.to_string()).unwrap();
    assert!(s.current().calculation.is_none());
    assert!(s.export("result").is_err());
    assert!(s.physical_seed().is_err());
    s.calculate().unwrap();
    let c = s.current().calculation.as_ref().unwrap();
    assert_eq!(c["component_values"][id], json!(changed));
    assert_eq!(
        c["circuit"]["parts"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["id"] == id)
            .unwrap()["value"],
        json!(changed)
    );
    assert_eq!(learning::invoke(&s.invocation().unwrap()).unwrap(), *c);
    s.edit_sweep("low", "0.2").unwrap();
    s.edit_sweep("high", "3").unwrap();
    s.edit_sweep("count", "11").unwrap();
    s.calculate_sweep().unwrap();
    assert_eq!(
        s.current()
            .sweep_rows
            .as_ref()
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        11
    );
    let csv = s.csv().unwrap();
    assert_eq!(csv.lines().count(), 12);
    assert!(csv.lines().nth(1).unwrap().starts_with("200000000,"));
    assert!(
        csv.lines()
            .nth(1)
            .unwrap()
            .split(',')
            .take(5)
            .all(|s| !s.is_empty())
    );
    let physical = s.physical_seed().unwrap();
    assert_eq!(physical["physical_qualified"], false);
    assert!(physical["process_binding"].is_null());
    s.edit_sweep("count", "4002").unwrap();
    assert!(s.current().sweep_rows.is_none());
    assert!(s.calculate_sweep().is_err());
    assert!(s.csv().is_err());
}
#[test]
fn invalid_input_never_leaves_stale_result_or_drops_its_draft() {
    let mut s = State::default();
    s.calculate().unwrap();
    s.edit_input("order", "not-an-order").unwrap();
    assert!(s.current().calculation.is_none());
    assert!(s.calculate().is_err());
    assert!(s.current().calculation.is_none());
    let raw = s.saved().unwrap();
    let mut restored = State::default();
    restored.restore(Some(&raw)).unwrap();
    assert_eq!(restored.current().draft.input_text["order"], "not-an-order");
    assert!(restored.calculate().is_err());
}
#[test]
fn late_storage_read_preserves_edited_method_and_import_is_transactional() {
    let mut old = State::default();
    old.edit_input("order", "3").unwrap();
    old.select("matching.pi-t-reactive").unwrap();
    old.edit_input("sourceR", "90").unwrap();
    let raw = old.saved().unwrap();
    let mut current = State::default();
    current.edit_input("order", "7").unwrap();
    current.restore(Some(&raw)).unwrap();
    assert_eq!(current.selected, "matching.pi-t-reactive");
    current.select("filter.ladder").unwrap();
    assert_eq!(current.current().draft.input_text["order"], "7");
    let before = current.saved().unwrap();
    let mut wrong: Value = serde_json::from_str(&raw).unwrap();
    wrong["methods"]["filter.ladder"]["version"] = json!("invented");
    assert!(current.restore(Some(&wrong.to_string())).is_err());
    assert_eq!(current.saved().unwrap(), before);
    wrong = serde_json::from_str(&raw).unwrap();
    wrong["methods"]["filter.ladder"]["input_text"]["order"] = json!("9");
    assert!(current.restore(Some(&wrong.to_string())).is_err());
}
#[test]
fn rendering_exposes_explicit_edits_exports_and_no_fabricated_sweep() {
    let mut s = State::default();
    let h = workspace::render(&s, "<script>x</script>");
    assert!(h.contains("learning-import"));
    assert!(!h.contains("<script>x"));
    s.calculate().unwrap();
    let h = workspace::render(&s, "");
    assert!(h.contains("data-learning-component-value"));
    assert!(h.contains("learning-sweep"));
    assert!(h.contains("data-learning-sweep-pending"));
    assert!(!h.contains("data-learning-sweep-result"));
    assert!(h.contains("learning-export-physical"));
    assert!(h.contains("not physically qualified"));
}
