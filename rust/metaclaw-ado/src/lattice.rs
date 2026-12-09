//! Original named integer-lattice compass search. Pure decisions and exact replay;
//! the caller owns cache admission, durable event writes and charged dispatch.
use crate::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Number, Value, json};
use std::{cmp::Ordering, collections::BTreeMap};
pub type Point = BTreeMap<String, i64>;
pub type Rank = Option<Vec<Number>>;
pub type Cache = BTreeMap<String, Outcome>;
const MAX_STEP: u32 = 1 << 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Dimension {
    pub name: String,
    pub minimum: i64,
    pub maximum: i64,
    pub step: i64,
}
#[derive(Clone, Debug)]
pub struct Space(Vec<Dimension>);
impl Space {
    pub fn new(dimensions: Vec<Dimension>) -> Result<Self> {
        if !(1..=16).contains(&dimensions.len()) {
            return Err("One to 16 lattice dimensions required".into());
        }
        let mut names = std::collections::BTreeSet::new();
        for d in &dimensions {
            if d.name.is_empty()
                || d.name.len() > 32
                || !d.name.as_bytes()[0].is_ascii_lowercase()
                || !d
                    .name
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                || !names.insert(&d.name)
            {
                return Err("Lattice names must be unique lowercase identifiers".into());
            }
            let span = i128::from(d.maximum) - i128::from(d.minimum);
            if d.step <= 0
                || span <= 0
                || span % i128::from(d.step) != 0
                || span / i128::from(d.step) >= i128::from(i64::MAX)
            {
                return Err(
                    "Lattice bounds must span a checked whole number of positive steps".into(),
                );
            }
        }
        Ok(Self(dimensions))
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|d| d.name.as_str())
    }
    fn dimension(&self, name: &str) -> Result<&Dimension> {
        self.0
            .iter()
            .find(|d| d.name == name)
            .ok_or_else(|| "Unknown lattice dimension".into())
    }
    pub fn size(&self, name: &str) -> Result<i64> {
        let d = self.dimension(name)?;
        Ok(((i128::from(d.maximum) - i128::from(d.minimum)) / i128::from(d.step) + 1) as i64)
    }
    pub fn contains(&self, p: &Point) -> bool {
        p.len() == self.0.len()
            && self.names().all(|n| {
                p.get(n)
                    .is_some_and(|v| *v >= 0 && *v < self.size(n).expect("checked dimension"))
            })
    }
    pub fn validate(&self, p: &Point) -> Result<()> {
        if self.contains(p) {
            Ok(())
        } else {
            Err("Point requires exactly the admitted in-bounds lattice indices".into())
        }
    }
    pub fn units(&self, p: &Point) -> Result<Point> {
        self.validate(p)?;
        self.0
            .iter()
            .map(|d| {
                Ok((
                    d.name.clone(),
                    i64::try_from(
                        i128::from(d.minimum) + i128::from(p[&d.name]) * i128::from(d.step),
                    )
                    .map_err(|_| "Lattice unit overflow")?,
                ))
            })
            .collect()
    }
    pub fn indices_from_units(&self, units: &Point) -> Result<Point> {
        if units.len() != self.0.len() {
            return Err("Units require exactly the lattice dimensions".into());
        }
        self.0
            .iter()
            .map(|d| {
                let v = *units.get(&d.name).ok_or("Missing lattice unit")?;
                let delta = i128::from(v) - i128::from(d.minimum);
                if v < d.minimum || v > d.maximum || delta % i128::from(d.step) != 0 {
                    return Err("Unit is not an admitted lattice value".into());
                }
                Ok((d.name.clone(), (delta / i128::from(d.step)) as i64))
            })
            .collect()
    }
    pub fn key(&self, p: &Point) -> Result<String> {
        let units = self.units(p)?;
        Ok(self
            .names()
            .map(|n| format!("{n}={}", units[n]))
            .collect::<Vec<_>>()
            .join(";"))
    }
}

fn rank_valid(r: &Rank) -> Result<()> {
    if r.as_ref().is_some_and(|r| {
        r.is_empty() || r.iter().any(|n| n.as_f64().is_none_or(|n| !n.is_finite()))
    }) {
        Err("Rank requires a nonempty finite numeric sequence or null".into())
    } else {
        Ok(())
    }
}
fn integer(n: &Number) -> Option<i128> {
    if n.is_f64() {
        None
    } else {
        n.as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from))
    }
}
// Preserve Python's integer/float comparison without rounding a large JSON
// integer through f64. Integer ranks beyond 2^53 remain strictly ordered.
fn int_float(i: i128, f: f64) -> Ordering {
    if f >= 18_446_744_073_709_551_616. {
        return Ordering::Less;
    }
    if f < -9_223_372_036_854_775_808. {
        return Ordering::Greater;
    }
    let truncated = f as i128;
    match i.cmp(&truncated) {
        Ordering::Equal => 0f64.partial_cmp(&f.fract()).expect("finite rank"),
        other => other,
    }
}
fn number_order(a: &Number, b: &Number) -> Ordering {
    match (integer(a), integer(b)) {
        (Some(a), Some(b)) => a.cmp(&b),
        (Some(a), None) => int_float(a, b.as_f64().unwrap()),
        (None, Some(b)) => int_float(b, a.as_f64().unwrap()).reverse(),
        (None, None) => a
            .as_f64()
            .unwrap()
            .partial_cmp(&b.as_f64().unwrap())
            .expect("finite ranks"),
    }
}
pub fn improves(candidate: &Rank, incumbent: &Rank) -> Result<bool> {
    rank_valid(candidate)?;
    rank_valid(incumbent)?;
    let Some(candidate) = candidate else {
        return Ok(false);
    };
    let Some(incumbent) = incumbent else {
        return Ok(true);
    };
    if candidate.len() != incumbent.len() {
        return Err("Rank tuples must have equal length".into());
    }
    Ok(candidate
        .iter()
        .zip(incumbent)
        .map(|(a, b)| number_order(a, b))
        .find(|o| *o != Ordering::Equal)
        == Some(Ordering::Less))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cursor {
    pub pos: usize,
    pub dir: i8,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct State {
    pub controls: Vec<String>,
    pub incumbent: Point,
    pub incumbent_key: String,
    pub incumbent_rank: Rank,
    pub incumbent_ref: Option<String>,
    pub step: u32,
    pub cursor: Cursor,
    pub rejected: Vec<(String, i8)>,
    pub converged: bool,
    pub restarts: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outcome {
    pub rank: Rank,
    #[serde(rename = "ref")]
    pub reference: Option<String>,
}
fn cursor(index: usize) -> Cursor {
    Cursor {
        pos: index / 2,
        dir: if index.is_multiple_of(2) { 1 } else { -1 },
    }
}
impl State {
    fn moves(&self) -> Vec<(String, i8)> {
        self.controls
            .iter()
            .flat_map(|n| [(n.clone(), 1), (n.clone(), -1)])
            .collect()
    }
    fn cursor_index(&self) -> usize {
        2 * self.cursor.pos + usize::from(self.cursor.dir != 1)
    }
    pub fn validate(&self, space: &Space) -> Result<()> {
        let ordered = space
            .names()
            .filter(|n| self.controls.iter().any(|c| c == n))
            .collect::<Vec<_>>();
        if self.controls.is_empty() || self.controls.len() > 16 || ordered != self.controls {
            return Err("Controls must be unique lattice names in declared order".into());
        }
        space.validate(&self.incumbent)?;
        if self.incumbent_key != space.key(&self.incumbent)? {
            return Err("Incumbent key differs from its exact point".into());
        }
        rank_valid(&self.incumbent_rank)?;
        if self.step > MAX_STEP || self.restarts > MAX_STEP || self.converged && self.step != 0 {
            return Err("Invalid bounded search step or convergence".into());
        }
        if ![-1, 1].contains(&self.cursor.dir)
            || self.cursor.pos > self.controls.len()
            || self.cursor.pos == self.controls.len() && self.cursor.dir != 1
        {
            return Err("Cursor lies beyond move list".into());
        }
        let mut expected = self.moves()[..self.cursor_index()].to_vec();
        expected.sort();
        if self.rejected != expected {
            return Err("Rejected moves must equal the tried prefix".into());
        }
        Ok(())
    }
    pub fn initial(
        space: &Space,
        controls: Vec<String>,
        incumbent: Point,
        incumbent_rank: Rank,
        step: u32,
        incumbent_ref: Option<String>,
    ) -> Result<Self> {
        let ordered = space
            .names()
            .filter(|n| controls.iter().any(|c| c == n))
            .map(String::from)
            .collect::<Vec<_>>();
        if ordered.len() != controls.len() || step == 0 {
            return Err("Invalid initial controls or step".into());
        }
        let state = Self {
            controls: ordered,
            incumbent_key: space.key(&incumbent)?,
            incumbent,
            incumbent_rank,
            incumbent_ref,
            step,
            cursor: cursor(0),
            rejected: vec![],
            converged: false,
            restarts: 0,
        };
        state.validate(space)?;
        Ok(state)
    }
    fn candidate_point(&self) -> Result<Option<Point>> {
        let Some((name, direction)) = self.moves().get(self.cursor_index()).cloned() else {
            return Ok(None);
        };
        if self.converged || self.step == 0 {
            return Ok(None);
        }
        let mut point = self.incumbent.clone();
        point.insert(
            name.clone(),
            point[&name]
                .checked_add(i64::from(direction) * i64::from(self.step))
                .ok_or("Lattice index overflow")?,
        );
        Ok(Some(point))
    }
    pub fn next_action(&self, space: &Space, cache: &Cache) -> Result<Option<Value>> {
        self.validate(space)?;
        if self.converged {
            return Ok(None);
        }
        if self.step == 0 {
            return Ok(Some(json!({"kind":"converged"})));
        }
        let Some(point) = self.candidate_point()? else {
            return Ok(Some(json!({"kind":"halve"})));
        };
        if !space.contains(&point) {
            return Ok(Some(json!({"kind":"skip_bound","point":point})));
        }
        let key = space.key(&point)?;
        if let Some(outcome) = cache.get(&key) {
            rank_valid(&outcome.rank)?;
            return Ok(Some(
                json!({"kind":"cache_hit","point":point,"outcome":outcome}),
            ));
        }
        Ok(Some(json!({"kind":"launch","point":point,"key":key})))
    }
    pub fn step(&self, space: &Space, event: &Value) -> Result<Self> {
        self.validate(space)?;
        let mut current = self.clone();
        let kind = event["kind"].as_str().ok_or("Missing transition kind")?;
        match kind {
            "restart" => {
                if !current.converged {
                    return Err("Only converged search can restart".into());
                }
                current.step = event["step"]
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|n| *n > 0 && *n <= MAX_STEP)
                    .ok_or("Invalid restart step")?;
                current.restarts = current.restarts.checked_add(1).ok_or("Restart overflow")?;
                current.converged = false;
                current.cursor = cursor(0);
                current.rejected.clear();
            }
            "converged" => {
                if current.converged || current.step != 0 {
                    return Err("Convergence requires unconverged zero-step search".into());
                }
                current.converged = true;
            }
            "halve" | "skip_bound" | "observe" | "cache_hit" => {
                if current.converged || current.step == 0 {
                    return Err("Converged search has no further moves".into());
                }
                let index = current.cursor_index();
                let moves = current.moves();
                if kind == "halve" {
                    if index < moves.len() {
                        return Err("Halving requires every move to be rejected".into());
                    }
                    current.step /= 2;
                    current.cursor = cursor(0);
                    current.rejected.clear();
                } else {
                    let expected = current.candidate_point()?.ok_or("No next move")?;
                    let point: Point = serde_json::from_value(event["point"].clone())
                        .map_err(|_| "Invalid event point")?;
                    if point != expected {
                        return Err("Event point differs from deterministic move".into());
                    }
                    let outcome = if kind == "skip_bound" {
                        if space.contains(&expected) {
                            return Err("In-bounds move cannot be skipped".into());
                        }
                        None
                    } else {
                        if !space.contains(&expected) {
                            return Err("Out-of-bounds move cannot be evaluated".into());
                        }
                        Some(
                            serde_json::from_value::<Outcome>(event["outcome"].clone())
                                .map_err(|_| "Observed outcome requires exactly rank and ref")?,
                        )
                    };
                    let improved = outcome
                        .as_ref()
                        .map(|o| improves(&o.rank, &current.incumbent_rank))
                        .transpose()?
                        .unwrap_or(false);
                    if improved {
                        let outcome = outcome.expect("improving observation");
                        current.incumbent_key = space.key(&expected)?;
                        current.incumbent = expected;
                        current.incumbent_rank = outcome.rank;
                        current.incumbent_ref = outcome.reference;
                        current.cursor = cursor(0);
                        current.rejected.clear();
                    } else {
                        current.cursor = cursor(index + 1);
                        current.rejected.push(moves[index].clone());
                        current.rejected.sort();
                    }
                }
            }
            _ => return Err("Unsupported search transition".into()),
        }
        current.validate(space)?;
        Ok(current)
    }
}
#[derive(Debug, Serialize)]
pub struct Advance {
    pub state: State,
    pub events: Vec<Value>,
    pub action: Option<Value>,
    pub restart_used: bool,
}
pub fn advance(
    space: &Space,
    state: &State,
    cache: &Cache,
    restart_step: Option<u32>,
    mut restart_used: bool,
    limit: usize,
) -> Result<Advance> {
    state.validate(space)?;
    let mut current = state.clone();
    let mut events = vec![];
    if limit > 100_000 {
        return Err("Search event limit exceeds 100000".into());
    }
    for _ in 0..limit {
        let action = match current.next_action(space, cache)? {
            Some(a) => a,
            None => {
                if let Some(step) = restart_step.filter(|_| !restart_used) {
                    restart_used = true;
                    json!({"kind":"restart","step":step})
                } else {
                    return Ok(Advance {
                        state: current,
                        events,
                        action: None,
                        restart_used,
                    });
                }
            }
        };
        if action["kind"] == "launch" {
            return Ok(Advance {
                state: current,
                events,
                action: Some(action),
                restart_used,
            });
        }
        current = current.step(space, &action)?;
        events.push(action);
    }
    Err("Search event limit exceeded without launch or termination".into())
}
pub fn dry_run(
    space: &Space,
    state: &State,
    cache: &Cache,
    restart_step: Option<u32>,
) -> Result<Option<String>> {
    Ok(advance(space, state, cache, restart_step, false, 100_000)?
        .action
        .map(|a| a["key"].as_str().expect("launch key").into()))
}
pub fn replay(space: &Space, events: &[Value]) -> Result<State> {
    let mut state: Option<State> = None;
    if events.is_empty() {
        return Err("Search history requires a start event".into());
    }
    for (i, event) in events.iter().enumerate() {
        if (event["kind"] == "start") != (i == 0) {
            return Err("Exactly one leading start event required".into());
        }
        let next = if i == 0 {
            let s: State = serde_json::from_value(event["start_state"].clone())
                .map_err(|_| "Invalid initial replay state")?;
            s.validate(space)?;
            s
        } else {
            state.as_ref().expect("start checked").step(space, event)?
        };
        // JSON spellings 1 and 1.0 compare numerically in Python. Re-admit the
        // complete typed state, but retain exact finite rank ordering.
        let stored: State = serde_json::from_value(event["state_after"].clone())
            .map_err(|_| "Missing replay state")?;
        stored.validate(space)?;
        let a = serde_json::to_value(&next).map_err(|_| "State encoding")?;
        let b = serde_json::to_value(&stored).map_err(|_| "State encoding")?;
        if !equal_state(&a, &b) {
            return Err(format!(
                "Search event {} does not reproduce recorded state",
                i + 1
            ));
        }
        state = Some(next);
    }
    Ok(state.expect("nonempty history"))
}
fn equal_state(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => number_order(a, b) == Ordering::Equal,
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| equal_state(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(k, a)| b.get(k).is_some_and(|b| equal_state(a, b)))
        }
        _ => a == b,
    }
}
