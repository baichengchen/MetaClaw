//! Nonoverlapping monotonic request phases. Nested fence time is reported by
//! the CUDA owner and is never added twice to this wall-clock ledger.
use serde_json::{Value, json};
use std::time::Instant;

pub struct Phases {
    start: Instant,
    cursor: Instant,
    rows: Vec<Value>,
}
impl Phases {
    pub fn new(start: Instant) -> Self {
        Self { start, cursor: start, rows: Vec::new() }
    }
    pub fn mark(&mut self, name: impl AsRef<str>) {
        let end = Instant::now();
        self.rows.push(json!({"phase":name.as_ref(),
            "start_s":self.cursor.duration_since(self.start).as_secs_f64(),
            "seconds":end.duration_since(self.cursor).as_secs_f64()}));
        self.cursor = end;
    }
    pub fn snapshot(&self) -> Value {
        let wall = self.cursor.duration_since(self.start).as_secs_f64();
        let sum: f64 = self.rows.iter().map(|r| r["seconds"].as_f64().unwrap()).sum();
        json!({"clock":"std::time::Instant", "phases":self.rows,
            "interval_s":wall,"phase_sum_s":sum,"unaccounted_s":wall-sum})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adjacent_phases_partition_the_interval() {
        let mut phases = Phases::new(Instant::now());
        phases.mark("setup");
        phases.mark("propagation");
        phases.mark("close");
        let value = phases.snapshot();
        assert!(value["unaccounted_s"].as_f64().unwrap().abs() < 1e-12);
        assert_eq!(value["phases"].as_array().unwrap().len(), 3);
    }
}
