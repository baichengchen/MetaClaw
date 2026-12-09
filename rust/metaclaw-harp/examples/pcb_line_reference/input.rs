use super::{Result, require};
use serde_json::Value;

#[derive(Clone, Copy, Debug)]
pub struct Fixture {
    pub length: f64,
    pub width: f64,
    pub trace: f64,
    pub height: f64,
    pub thickness: f64,
    pub copper_sigma: f64,
    pub dielectric_sigma: f64,
    pub epsilon_r: f64,
}
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x
            .as_f64()
            .zip(y.as_f64())
            .is_some_and(|(x, y)| x.is_finite() && y.is_finite() && x == y),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}
impl Fixture {
    pub fn from_source(value: &Value) -> Result<Self> {
        let expected: Value =
            serde_json::from_str(include_str!("fixture.json")).map_err(|e| e.to_string())?;
        require(
            same(value, &expected),
            "source differs from immutable complete PCB fixture",
        )?;
        let d = &value["metadata"]["pcb_line"];
        let number = |key: &str| {
            d[key]
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0.)
                .ok_or_else(|| format!("finite positive {key} required"))
        };
        Ok(Self {
            length: number("length_mm")? * 1e-3,
            width: number("board_width_mm")? * 1e-3,
            trace: number("trace_width_mm")? * 1e-3,
            height: number("substrate_height_mm")? * 1e-3,
            thickness: number("copper_thickness_mm")? * 1e-3,
            copper_sigma: number("copper_sigma_s_m")?,
            dielectric_sigma: number("dielectric_sigma_s_m")?,
            epsilon_r: number("epsilon_r")?,
        })
    }
}
#[derive(Clone, Copy)]
pub struct Budget {
    pub cells: usize,
    pub bytes: usize,
}
impl Budget {
    pub fn check(self, cells: usize, complex: bool) -> Result<usize> {
        require(
            cells > 0 && cells <= self.cells,
            "typed cell budget exceeded",
        )?;
        // 30 complex + 12 real vectors; six graph half-edges, coordinates,
        // material/index storage and two simultaneous fields. No dense grid matrix.
        let per_cell = if complex {
            30 * 16 + 12 * 8 + 6 * 32 + 128
        } else {
            24 * 8 + 6 * 32 + 128
        };
        let bytes = cells
            .checked_mul(per_cell)
            .and_then(|v| v.checked_add(16 << 20))
            .ok_or("memory arithmetic overflow")?;
        require(bytes <= self.bytes, "typed memory preflight refused")?;
        Ok(bytes)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_and_budget_refuse_mutations() {
        let mut v: Value = serde_json::from_str(include_str!("fixture.json")).unwrap();
        let f = Fixture::from_source(&v).unwrap();
        assert_eq!(f.dielectric_sigma, 0.02);
        v["metadata"]["pcb_line"]["dielectric_sigma_s_m"] = Value::Bool(false);
        assert!(Fixture::from_source(&v).is_err());
        assert!(
            Budget {
                cells: 1_000_000,
                bytes: 1536 << 20
            }
            .check(usize::MAX, true)
            .is_err()
        );
        assert!(
            Budget {
                cells: 100,
                bytes: 1
            }
            .check(10, false)
            .is_err()
        );
        assert!(serde_json::from_str::<Value>("{\"x\":NaN}").is_err());
    }
}
