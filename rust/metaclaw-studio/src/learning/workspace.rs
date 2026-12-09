//! Independent analytical drafts. Persistence stores inputs, not trusted results;
//! opening saved work never invokes a calculation or a native/model service.
use super::{defaults, invoke, parameter, physical_seed, registry, sweep};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub const STORAGE_KEY: &str = "learning-method-workspaces-v1";
pub fn render(state: &State, document: &str) -> String {
    super::view::render_workspace(state, document)
}
const LIMIT: usize = 256 * 1024;
type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Draft {
    pub version: String,
    pub inputs: Value,
    pub input_text: BTreeMap<String, String>,
    pub components: BTreeMap<String, String>,
    /// Display GHz; an empty interval is initialized from a newly calculated
    /// circuit's actual reference frequency, only on the explicit Calculate.
    pub sweep_low_ghz: String,
    pub sweep_high_ghz: String,
    pub sweep_count: String,
}
impl Draft {
    fn new(id: &str) -> Result<Self> {
        let m = registry::find(id).ok_or("Unknown method")?;
        Ok(Self {
            version: m.version.into(),
            inputs: defaults(id).unwrap(),
            input_text: BTreeMap::new(),
            components: BTreeMap::new(),
            sweep_low_ghz: String::new(),
            sweep_high_ghz: String::new(),
            sweep_count: "321".into(),
        })
    }
    fn validate(&self, id: &str) -> Result<()> {
        let m = registry::find(id).ok_or("Unknown saved method")?;
        let inputs = self
            .inputs
            .as_object()
            .ok_or("Saved inputs must be an object")?;
        if self.version != m.version
            || inputs.len() != m.inputs.len()
            || inputs.keys().any(|k| m.field(k).is_none())
            || self.input_text.keys().any(|k| m.field(k).is_none())
            || self.components.len() > 128
        {
            return Err("Saved method version or field roster differs".into());
        }
        for text in self
            .input_text
            .values()
            .chain(self.components.values())
            .chain([&self.sweep_low_ghz, &self.sweep_high_ghz, &self.sweep_count])
        {
            if text.len() > 256 {
                return Err("Saved editor text is oversized".into());
            }
        }
        for (key, text) in &self.input_text {
            if !crate::model::same_data(&parameter(id, key, text)?, &self.inputs[key]) {
                return Err("Saved input text and SI value disagree".into());
            }
        }
        if inputs
            .values()
            .any(|v| !(v.is_number() || v.is_null() || v.as_str().is_some_and(|s| s.len() <= 256)))
            || self.components.keys().any(|k| {
                k.is_empty()
                    || k.len() > 64
                    || !k
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            })
        {
            return Err("Saved editor value or component name is unsupported".into());
        }
        Ok(())
    }
    fn invocation(&self, id: &str) -> Result<Value> {
        self.validate(id)?;
        let mut components = serde_json::Map::new();
        for (key, text) in &self.components {
            let x = text
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite() && *v > 0.)
                .ok_or_else(|| format!("{key} must be a positive finite SI value"))?;
            components.insert(key.clone(), json!(x));
        }
        Ok(
            json!({"method_id":id,"method_version":self.version,"inputs":self.inputs,"component_values":components}),
        )
    }
}
#[derive(Debug, Clone)]
pub struct Slot {
    pub draft: Draft,
    pub calculation: Option<Value>,
    pub sweep_rows: Option<Value>,
    /// Last explicit calculation's editor roster, not a current result.
    pub parts: Vec<Value>,
    pub error: Option<String>,
}
impl Slot {
    fn new(id: &str) -> Self {
        Self {
            draft: Draft::new(id).expect("registered method"),
            calculation: None,
            sweep_rows: None,
            parts: Vec::new(),
            error: None,
        }
    }
    fn invalidate(&mut self) {
        self.calculation = None;
        self.sweep_rows = None;
        self.error = None;
    }
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    schema: String,
    selected: String,
    methods: BTreeMap<String, Draft>,
}
#[derive(Debug, Clone)]
pub struct State {
    pub selected: String,
    pub slots: BTreeMap<String, Slot>,
    pub restored: bool,
    pub storage_error: Option<String>,
    pub notice: Option<String>,
    touched: BTreeSet<String>,
    selected_edited: bool,
}
impl Default for State {
    fn default() -> Self {
        let id = registry::registry()[0].id;
        Self {
            selected: id.into(),
            slots: BTreeMap::from([(id.into(), Slot::new(id))]),
            restored: false,
            storage_error: None,
            notice: None,
            touched: BTreeSet::new(),
            selected_edited: false,
        }
    }
}
impl State {
    pub fn current(&self) -> &Slot {
        &self.slots[&self.selected]
    }
    fn current_mut(&mut self) -> &mut Slot {
        self.slots.get_mut(&self.selected).expect("selected slot")
    }
    pub fn select(&mut self, id: &str) -> Result<()> {
        registry::find(id).ok_or("Unknown method")?;
        self.slots.entry(id.into()).or_insert_with(|| Slot::new(id));
        self.selected = id.into();
        self.selected_edited = true;
        self.notice = None;
        Ok(())
    }
    pub fn edit_input(&mut self, key: &str, text: &str) -> Result<()> {
        if text.len() > 256 {
            return Err("Input text is oversized".into());
        }
        let value = parameter(&self.selected, key, text)?;
        self.touched.insert(self.selected.clone());
        let slot = self.current_mut();
        slot.draft.inputs[key] = value;
        slot.draft.input_text.insert(key.into(), text.into());
        slot.invalidate();
        Ok(())
    }
    pub fn edit_component(&mut self, id: &str, text: &str) -> Result<()> {
        if text.len() > 256
            || id.len() > 64
            || !self.current().parts.iter().any(|p| p["id"] == id)
                && !self.current().draft.components.contains_key(id)
        {
            return Err("Unknown component editor".into());
        }
        self.touched.insert(self.selected.clone());
        let s = self.current_mut();
        s.draft.components.insert(id.into(), text.into());
        s.invalidate();
        Ok(())
    }
    pub fn edit_sweep(&mut self, key: &str, text: &str) -> Result<()> {
        if text.len() > 256 {
            return Err("Sweep text is oversized".into());
        }
        if !["low", "high", "count"].contains(&key) {
            return Err("Unknown sweep field".into());
        }
        self.touched.insert(self.selected.clone());
        let s = self.current_mut();
        match key {
            "low" => s.draft.sweep_low_ghz = text.into(),
            "high" => s.draft.sweep_high_ghz = text.into(),
            _ => s.draft.sweep_count = text.into(),
        };
        s.sweep_rows = None;
        s.error = None;
        Ok(())
    }
    pub fn clear_components(&mut self) {
        self.touched.insert(self.selected.clone());
        let s = self.current_mut();
        s.draft.components.clear();
        s.invalidate();
    }
    pub fn invocation(&self) -> Result<Value> {
        self.current().draft.invocation(&self.selected)
    }
    pub fn calculate(&mut self) -> Result<()> {
        let result = self.invocation().and_then(|r| invoke(&r));
        self.touched.insert(self.selected.clone());
        let s = self.current_mut();
        s.invalidate();
        match result {
            Ok(v) => {
                s.parts = v["circuit"]["parts"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default();
                if let Some(f) = v["circuit"]["fRefHz"].as_f64()
                    && s.draft.sweep_low_ghz.is_empty()
                    && s.draft.sweep_high_ghz.is_empty()
                {
                    s.draft.sweep_low_ghz = super::view::js_number(f / 1e10);
                    s.draft.sweep_high_ghz = super::view::js_number(f / 1e8);
                }
                s.calculation = Some(v);
                Ok(())
            }
            Err(e) => {
                s.error = Some(e.clone());
                Err(e)
            }
        }
    }
    pub fn calculate_sweep(&mut self) -> Result<()> {
        let s = self.current_mut();
        s.sweep_rows = None;
        let result = (|| {
            let v = s
                .calculation
                .as_ref()
                .ok_or("Calculate the current circuit first")?;
            let n = |t: &str| {
                t.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or("Sweep requires finite numbers")
            };
            sweep(
                v,
                n(&s.draft.sweep_low_ghz)? * 1e9,
                n(&s.draft.sweep_high_ghz)? * 1e9,
                n(&s.draft.sweep_count)?,
            )
        })();
        match result {
            Ok(v) => {
                s.sweep_rows = Some(v);
                s.error = None;
                Ok(())
            }
            Err(e) => {
                s.error = Some(e.clone());
                Err(e)
            }
        }
    }
    pub fn physical_seed(&self) -> Result<Value> {
        physical_seed(
            self.current()
                .calculation
                .as_ref()
                .ok_or("Calculate current inputs first")?,
        )
    }
    pub fn saved(&self) -> Result<String> {
        let saved = Saved {
            schema: "metahz.learning-method-workspaces/1".into(),
            selected: self.selected.clone(),
            methods: self
                .slots
                .iter()
                .map(|(k, s)| (k.clone(), s.draft.clone()))
                .collect(),
        };
        for (id, draft) in &saved.methods {
            draft.validate(id)?;
        }
        let text = serde_json::to_string(&saved).map_err(|e| e.to_string())?;
        if text.len() > LIMIT {
            return Err("Learning workspace is oversized".into());
        }
        Ok(text)
    }
    pub fn restore(&mut self, raw: Option<&str>) -> Result<()> {
        self.restored = true;
        let Some(raw) = raw else {
            return Ok(());
        };
        if raw.len() > LIMIT {
            return Err("Saved Learning workspace is oversized".into());
        }
        let saved: Saved = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        if saved.schema != "metahz.learning-method-workspaces/1"
            || !saved.methods.contains_key(&saved.selected)
            || saved.methods.len() > registry::registry().len()
        {
            return Err("Saved Learning workspace roster is invalid".into());
        }
        for (id, draft) in &saved.methods {
            draft.validate(id)?;
        }
        // Edits made during the pending IndexedDB read win only in their own
        // method. The following CAS still compares with the exact bytes read.
        for (id, draft) in saved.methods {
            if !self.touched.contains(&id) {
                let mut slot = Slot::new(&id);
                slot.draft = draft;
                self.slots.insert(id, slot);
            }
        }
        if !self.selected_edited {
            self.selected = saved.selected;
        }
        Ok(())
    }
    pub fn export(&self, kind: &str) -> Result<String> {
        let v = match kind {
            "inputs" => self.invocation()?,
            "result" => self
                .current()
                .calculation
                .clone()
                .ok_or("Calculate current inputs first")?,
            "physical" => self.physical_seed()?,
            "workspace" => return self.saved(),
            _ => return Err("Unknown export".into()),
        };
        metaclaw_contracts::yaml_output::encode(&v, LIMIT).map_err(|e| e.to_string())
    }
    pub fn csv(&self) -> Result<String> {
        let rows = self
            .current()
            .sweep_rows
            .as_ref()
            .and_then(Value::as_array)
            .ok_or("Calculate the current sweep first")?;
        let mut out = String::from(
            "frequency_hz,s11_real,s11_imag,s21_real,s21_imag,reflection_db,transmission_db,phase_rad,loss_fraction\n",
        );
        for r in rows {
            let n = |v: &Value| v.as_f64().map(super::view::js_number).unwrap_or_default();
            out.push_str(
                &[
                    n(&r["fHz"]),
                    n(&r["s11"]["re"]),
                    n(&r["s11"]["im"]),
                    n(&r["s21"]["re"]),
                    n(&r["s21"]["im"]),
                    n(&r["reflectionDb"]),
                    n(&r["transmissionDb"]),
                    n(&r["phaseRad"]),
                    n(&r["lossFraction"]),
                ]
                .join(","),
            );
            out.push('\n');
        }
        Ok(out)
    }
}
