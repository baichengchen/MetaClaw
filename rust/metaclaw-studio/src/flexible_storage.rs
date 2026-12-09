// Read-only compatibility with the original Flexible IndexedDB. No old records
// are mutated or deleted; import commits separately through the shared CAS store.
use crate::browser_storage::{RequestWait, TransactionWait, error};
use crate::flexible::{self, Model};
use crate::model::Result;
use serde_json::{Value, json};
use wasm_bindgen::{JsCast, JsValue, closure::Closure};
use web_sys::{Event, IdbDatabase, IdbTransactionMode};
#[wasm_bindgen::prelude::wasm_bindgen]
extern "C" {
    #[wasm_bindgen::prelude::wasm_bindgen(js_namespace=JSON,js_name=stringify,catch)]
    fn json_string(value: &JsValue) -> std::result::Result<JsValue, JsValue>;
}
struct Db(IdbDatabase);
impl Drop for Db {
    fn drop(&mut self) {
        self.0.close();
    }
}
fn decode(v: JsValue) -> Result<Option<Value>> {
    if v.is_undefined() {
        return Ok(None);
    }
    let text = json_string(&v)
        .map_err(error)?
        .as_string()
        .ok_or("Original saved value cannot be serialized")?;
    if text.len() > flexible::MAX_DOCUMENT {
        return Err("Original saved record exceeds 128 MiB; original retained".into());
    }
    serde_json::from_str(&text)
        .map(Some)
        .map_err(|e| e.to_string())
}
pub async fn read(model: Model) -> Result<Option<Value>> {
    let factory = web_sys::window()
        .ok_or("Browser window missing")?
        .indexed_db()
        .map_err(error)?
        .ok_or("IndexedDB unavailable")?;
    let request = factory
        .open_with_u32("metahz.flexible-antenna.v1", 1)
        .map_err(error)?;
    let missing = std::rc::Rc::new(std::cell::Cell::new(false));
    let flag = missing.clone();
    let upgraded = request.clone();
    let upgrade = Closure::<dyn FnMut(Event)>::new(move |_| {
        flag.set(true);
        if let Some(t) = upgraded.transaction() {
            let _ = t.abort();
        }
    });
    request.set_onupgradeneeded(Some(upgrade.as_ref().unchecked_ref()));
    let mut wait = RequestWait::new(request.unchecked_ref());
    let opened = (&mut wait.wait).await;
    request.set_onupgradeneeded(None);
    if missing.get() {
        return Ok(None);
    }
    let db = Db(opened?.dyn_into::<IdbDatabase>().map_err(error)?);
    let txn =
        db.0.transaction_with_str_and_mode("models", IdbTransactionMode::Readonly)
            .map_err(error)?;
    let mut complete = TransactionWait::new(&txn);
    let mut owner = RequestWait::new(
        &txn.object_store("models")
            .map_err(error)?
            .get(&JsValue::from_str(model.key()))
            .map_err(error)?,
    );
    let saved = decode((&mut owner.wait).await?)?;
    (&mut complete.wait).await?;
    let Some(saved) = saved else {
        return Ok(None);
    };
    flexible::workspace::job(&saved["job"], model)?;
    let j = &saved["job"];
    let states = j["completed_states"]
        .as_array()
        .ok_or("Original completed states missing")?;
    if states.is_empty() {
        return Err("Original saved job has no completed states. Original owner record is retained; no resubmission was started.".into());
    }
    // Queue every read before awaiting, so all bytes and the repeated owner
    // observation belong to one IndexedDB snapshot.
    let names: JsValue = vec![JsValue::from_str("models"), JsValue::from_str("frames")].into();
    let txn =
        db.0.transaction_with_str_sequence_and_mode(&names, IdbTransactionMode::Readonly)
            .map_err(error)?;
    let mut complete = TransactionWait::new(&txn);
    let mut owner = RequestWait::new(
        &txn.object_store("models")
            .map_err(error)?
            .get(&JsValue::from_str(model.key()))
            .map_err(error)?,
    );
    let store = txn.object_store("frames").map_err(error)?;
    let mut reads = Vec::new();
    for state in states {
        let state = state.as_u64().ok_or("Original state missing")?;
        let key = format!(
            "{}:{}:{state}",
            model.key(),
            j["run_id"].as_str().ok_or("Original run missing")?
        );
        reads.push((
            key.clone(),
            RequestWait::new(&store.get(&JsValue::from_str(&key)).map_err(error)?),
        ));
    }
    let current = decode((&mut owner.wait).await?)?
        .ok_or("Original model removed while reading; no import")?;
    let mut frames = Vec::new();
    let mut problem = None;
    for (key, mut read) in reads {
        match (&mut read.wait).await.and_then(decode) {
            Ok(Some(v)) if v["key"] == key && v["model"] == model.key() => {
                frames.push(v["frame"].clone())
            }
            Ok(_) => {
                problem = Some("Original saved frame missing or has another owner".to_string())
            }
            Err(e) => problem = Some(e),
        }
    }
    (&mut complete.wait).await?;
    if let Some(e) = problem {
        return Err(e);
    }
    if !crate::model::same_data(&current, &saved) {
        return Err(
            "Original Flexible workspace changed while reading; no import committed".into(),
        );
    }
    let mut document = json!({"schema":"metaclaw.flexible-project-file/1","project":j["project"],"job":j,"playback":flexible::playback(),"frames":frames});
    if let Some(display) = saved.get("display") {
        document["display"] = display.clone();
    }
    Ok(Some(document))
}
