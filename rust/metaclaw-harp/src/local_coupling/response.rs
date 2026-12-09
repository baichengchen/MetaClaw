//! Causal midpoint response: bounded recurrence, checkpoint/resume and the
//! short O(T^2) convolution reference (`response.py`).
//!
//! `x[n+1] = A x[n] + B_d u[n]`, `y[n] = C x[n] + D u[n]`, with
//! `A = F^-1 N`, `B_d = F^-1 dt B` (dt is already inside B_d), the midpoint
//! output map `C = B^T (I + A) / 2` and `D = D_p + B^T B_d / 2`.
use super::dense::{C64, CDense, Dense, LocalError, LocalResult};
use super::descriptor::PreparedLocalStep;
use serde_json::{Value, json};

pub const MAX_DENSE_RESPONSE_STATES: usize = 512;
pub const CHECKPOINT_SCHEMA: &str = "metahz.harp-local-state/v1";

#[derive(Clone, Debug, PartialEq)]
pub struct DiscreteResponse {
    a: Dense,
    b_d: Dense,
    c: Dense,
    d: Dense,
    dt: f64,
    region_id: String,
    revision: String,
}

impl DiscreteResponse {
    pub fn new(
        a: Dense,
        b_d: Dense,
        c: Dense,
        d: Dense,
        dt: f64,
        region_id: &str,
        revision: &str,
    ) -> LocalResult<Self> {
        if !dt.is_finite() || dt <= 0. || region_id.is_empty() || revision.is_empty() {
            return Err(LocalError::Value(
                "positive response timestep and explicit identity required",
            ));
        }
        if [&a, &b_d, &c, &d].iter().any(|m| !m.is_finite()) {
            return Err(LocalError::Value(
                "causal response requires finite real matrices",
            ));
        }
        let n = a.rows();
        let p = b_d.cols();
        if n == 0
            || n > MAX_DENSE_RESPONSE_STATES
            || a.cols() != n
            || b_d.rows() != n
            || p < 1
            || c.shape() != (p, n)
            || d.shape() != (p, p)
        {
            return Err(LocalError::Value(
                "incompatible bounded response dimensions",
            ));
        }
        Ok(Self {
            a,
            b_d,
            c,
            d,
            dt,
            region_id: region_id.into(),
            revision: revision.into(),
        })
    }
    pub fn from_step(prepared: &PreparedLocalStep) -> LocalResult<Self> {
        Self::from_step_bounded(prepared, MAX_DENSE_RESPONSE_STATES)
    }
    pub fn from_step_bounded(prepared: &PreparedLocalStep, max_states: usize) -> LocalResult<Self> {
        let d = prepared.descriptor();
        let n = d.state_count();
        if n > max_states.min(MAX_DENSE_RESPONSE_STATES) {
            return Err(LocalError::Value(
                "dense response is limited to bounded reduced/reference blocks",
            ));
        }
        let a = prepared.solve(prepared.n_matrix())?;
        let b = prepared.solve(&d.b().scale(prepared.dt()))?;
        let half_bt = d.b().transpose().scale(0.5);
        let c = half_bt.matmul(&Dense::identity(n).add(&a));
        let feedthrough = d.d_p().add(&half_bt.matmul(&b));
        Self::new(
            a,
            b,
            c,
            feedthrough,
            prepared.dt(),
            d.region_id(),
            d.revision(),
        )
    }
    pub fn a(&self) -> &Dense {
        &self.a
    }
    pub fn b_d(&self) -> &Dense {
        &self.b_d
    }
    pub fn c(&self) -> &Dense {
        &self.c
    }
    pub fn d(&self) -> &Dense {
        &self.d
    }
    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn region_id(&self) -> &str {
        &self.region_id
    }
    pub fn revision(&self) -> &str {
        &self.revision
    }
    pub fn state_count(&self) -> usize {
        self.a.rows()
    }
    pub fn input_count(&self) -> usize {
        self.b_d.cols()
    }
    pub fn storage_bytes(&self) -> usize {
        8 * (self.a.data().len()
            + self.b_d.data().len()
            + self.c.data().len()
            + self.d.data().len())
    }
    /// `C (e^{i w dt} I - A)^-1 B_d + D` strictly inside the sampled Nyquist band.
    pub fn frequency_response(&self, angular_frequencies: &[f64]) -> LocalResult<Vec<CDense>> {
        if angular_frequencies
            .iter()
            .any(|w| !w.is_finite() || (w * self.dt).abs() >= core::f64::consts::PI)
        {
            return Err(LocalError::Value(
                "response frequencies must lie strictly within the sampled Nyquist band",
            ));
        }
        let n = self.state_count();
        let b = CDense::from_real(&self.b_d);
        let c = CDense::from_real(&self.c);
        angular_frequencies
            .iter()
            .map(|&w| {
                let z = C64::new(0., w * self.dt).exp();
                let mut m = CDense::from_real(&self.a);
                for value in &mut m.data {
                    *value = -*value;
                }
                for i in 0..n {
                    m.data[i * n + i] += z;
                }
                let mut out = c.matmul(&m.solve(&b)?);
                for (o, d) in out.data.iter_mut().zip(self.d.data()) {
                    *o += d;
                }
                Ok(out)
            })
            .collect()
    }
}

/// Bounded recurrence with a versioned, operator-bound checkpoint.
#[derive(Clone, Debug)]
pub struct ResponseRecurrence<'a> {
    response: &'a DiscreteResponse,
    state: Vec<f64>,
    next_sample: u64,
}

impl<'a> ResponseRecurrence<'a> {
    pub fn new(response: &'a DiscreteResponse, initial_state: Option<&[f64]>) -> LocalResult<Self> {
        let n = response.state_count();
        let state = initial_state.map_or_else(|| vec![0.; n], <[f64]>::to_vec);
        if state.len() != n || state.iter().any(|x| !x.is_finite()) {
            return Err(LocalError::Value("invalid response initial state"));
        }
        Ok(Self {
            response,
            state,
            next_sample: 0,
        })
    }
    pub fn state(&self) -> &[f64] {
        &self.state
    }
    pub fn next_sample(&self) -> u64 {
        self.next_sample
    }
    pub fn step(&mut self, input_mid: &[f64]) -> LocalResult<Vec<f64>> {
        let r = self.response;
        if input_mid.len() != r.input_count() || input_mid.iter().any(|x| !x.is_finite()) {
            return Err(LocalError::Value("invalid midpoint input"));
        }
        let cx = r.c.matvec(&self.state);
        let du = r.d.matvec(input_mid);
        let output: Vec<f64> = cx.iter().zip(&du).map(|(a, b)| a + b).collect();
        let ax = r.a.matvec(&self.state);
        let bu = r.b_d.matvec(input_mid);
        let next: Vec<f64> = ax.iter().zip(&bu).map(|(a, b)| a + b).collect();
        if next.iter().any(|x| !x.is_finite()) {
            return Err(LocalError::Arithmetic("response became nonfinite"));
        }
        self.state = next;
        self.next_sample += 1;
        Ok(output)
    }
    pub fn checkpoint(&self) -> Value {
        let r = self.response;
        json!({"schema": CHECKPOINT_SCHEMA, "region_id": r.region_id, "revision": r.revision,
               "dt": r.dt, "state_count": self.state.len(), "input_count": r.input_count(),
               "next_sample": self.next_sample, "state": self.state})
    }
    /// Refuses any schema/operator/clock mismatch or invalid source position.
    pub fn resume(response: &'a DiscreteResponse, checkpoint: &Value) -> LocalResult<Self> {
        let number = |key: &str, expected: f64| {
            checkpoint.get(key).and_then(Value::as_f64) == Some(expected)
        };
        let text = |key: &str, expected: &str| {
            checkpoint.get(key).and_then(Value::as_str) == Some(expected)
        };
        if !text("schema", CHECKPOINT_SCHEMA)
            || !text("region_id", &response.region_id)
            || !text("revision", &response.revision)
            || !number("dt", response.dt)
            || !number("state_count", response.state_count() as f64)
            || !number("input_count", response.input_count() as f64)
        {
            return Err(LocalError::Value(
                "checkpoint/operator/time convention mismatch",
            ));
        }
        let position = checkpoint
            .get("next_sample")
            .and_then(Value::as_u64)
            .ok_or(LocalError::Value("invalid checkpoint source position"))?;
        let state: Vec<f64> = checkpoint
            .get("state")
            .and_then(Value::as_array)
            .ok_or(LocalError::Value("invalid response initial state"))?
            .iter()
            .map(|v| {
                v.as_f64()
                    .ok_or(LocalError::Value("invalid response initial state"))
            })
            .collect::<LocalResult<_>>()?;
        let mut restored = Self::new(response, Some(&state))?;
        restored.next_sample = position;
        Ok(restored)
    }
}

/// Independent O(T^2) reference. B_d already contains dt: never multiply twice.
/// `inputs` is row-major `(samples, inputs)`; returns `(samples, outputs)`.
pub fn short_convolution(
    response: &DiscreteResponse,
    inputs: &Dense,
    initial_state: Option<&[f64]>,
    max_samples: usize,
) -> LocalResult<Dense> {
    if inputs.cols() != response.input_count() || !inputs.is_finite() {
        return Err(LocalError::Value("invalid reference inputs"));
    }
    let samples = inputs.rows();
    if samples > max_samples.min(512) {
        return Err(LocalError::Value(
            "convolution is a short-horizon reference, not a production history bank",
        ));
    }
    let n = response.state_count();
    let mut autonomous = initial_state.map_or_else(|| vec![0.; n], <[f64]>::to_vec);
    if autonomous.len() != n || autonomous.iter().any(|x| !x.is_finite()) {
        return Err(LocalError::Value("invalid reference initial state"));
    }
    let mut kernels = vec![response.d.clone()];
    let mut propagated = response.b_d.clone();
    for _ in 1..samples {
        kernels.push(response.c.matmul(&propagated));
        propagated = response.a.matmul(&propagated);
    }
    let q = response.c.rows();
    let mut result = Dense::zeros(samples, q);
    for step in 0..samples {
        let mut row = response.c.matvec(&autonomous);
        for (lag, kernel) in kernels.iter().enumerate().take(step + 1) {
            let term = kernel.matvec(inputs.row(step - lag));
            for (r, t) in row.iter_mut().zip(term) {
                *r += t;
            }
        }
        for (k, v) in row.into_iter().enumerate() {
            result.set(step, k, v);
        }
        autonomous = response.a.matvec(&autonomous);
    }
    Ok(result)
}
