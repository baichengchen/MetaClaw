//! JSON-lines driver for the original beam migration oracle (no runtime worker).
use serde_json::{Value, json};
use std::io::{self, BufRead};
fn main() {
    for line in io::stdin().lock().lines() {
        let result: Result<Value, String> = (|| {
            let v: Value = serde_json::from_str(&line.map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let r = if v["mode"] == "find_word" {
                metaclaw_rfdesign::beam::search_binary_word_analytical(&v["project"], &v["request"])
            } else {
                metaclaw_rfdesign::beam::evaluate_beam_analytical(&v["project"], &v["request"])
            };
            Ok(match r {
                Ok(v) => json!({"result":v}),
                Err(e) => json!({"error":{"code":e.code,"field_path":e.field_path}}),
            })
        })();
        println!("{}", result.unwrap_or_else(|e| json!({"driver_error":e})));
    }
}
