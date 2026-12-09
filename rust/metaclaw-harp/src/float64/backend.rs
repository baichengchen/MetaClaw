//! Native execution boundary shared by the original family caller. CUDA lives
//! in its own crate; qualification/selection is shared and never inferred from
//! a backend name. A failed explicit close remains a failed caller operation.
use super::{executor::Config, hybrid::Plan, session::Session};
use crate::local_coupling::float64::Maps;
use serde_json::{Value, json};

pub enum Input<'a> {
    Direct(Box<Config<'a>>),
    Local {
        plan: &'a Plan<'a>,
        maps: Option<&'a Maps<'a>>,
    },
}
pub trait NativeSession {
    fn evaluate(&mut self, cancel: &mut dyn FnMut() -> bool) -> Result<Value, String>;
    fn close(&mut self) -> Result<Value, String>;
}
pub trait Factory {
    fn device(&self) -> &'static str;
    fn create<'a>(&self, input: Input<'a>, maximum_bytes: usize) -> Result<Owner<'a>, String>;
}
/// The wrapper retains exact close failure, and drops dynamic storage only
/// after the backend has completed its explicit close attempt.
pub struct Owner<'a> {
    inner: Option<Box<dyn NativeSession + 'a>>,
    close: Option<Result<Value, String>>,
}
impl<'a> Owner<'a> {
    pub fn new(inner: Box<dyn NativeSession + 'a>) -> Self {
        Self {
            inner: Some(inner),
            close: None,
        }
    }
    pub fn direct(config: Config<'a>, maximum_bytes: usize) -> Result<Self, String> {
        CPU.create(Input::Direct(Box::new(config)), maximum_bytes)
    }
    pub fn evaluate(&mut self, mut cancel: impl FnMut() -> bool) -> Result<Value, String> {
        self.inner
            .as_mut()
            .ok_or("native owner closed")?
            .evaluate(&mut cancel)
    }
    pub fn close(&mut self) -> Result<Value, String> {
        if let Some(r) = &self.close {
            return r.clone();
        }
        let result = self
            .inner
            .as_mut()
            .ok_or("native owner unavailable")?
            .close();
        self.inner = None;
        self.close = Some(result.clone());
        result
    }
}
impl Drop for Owner<'_> {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
pub struct Cpu;
pub static CPU: Cpu = Cpu;
impl Factory for Cpu {
    fn device(&self) -> &'static str {
        "cpu"
    }
    fn create<'a>(&self, input: Input<'a>, maximum_bytes: usize) -> Result<Owner<'a>, String> {
        let session = match input {
            Input::Direct(c) => Session::direct(*c, maximum_bytes)?,
            Input::Local { plan, maps } => Session::local(plan, maps, maximum_bytes)?,
        };
        Ok(Owner::new(Box::new(session)))
    }
}
impl NativeSession for Session<'_> {
    fn evaluate(&mut self, cancel: &mut dyn FnMut() -> bool) -> Result<Value, String> {
        Session::evaluate(self, cancel)
    }
    fn close(&mut self) -> Result<Value, String> {
        Session::close(self);
        Ok(json!({"device":"cpu","explicit_close":true,"gpu_context_created":false}))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    struct Failed;
    impl NativeSession for Failed {
        fn evaluate(&mut self, _: &mut dyn FnMut() -> bool) -> Result<Value, String> {
            Ok(json!({}))
        }
        fn close(&mut self) -> Result<Value, String> {
            Err("completion unknown".into())
        }
    }
    #[test]
    fn failed_close_is_sticky_and_owner_cannot_execute_again() {
        let mut o = Owner::new(Box::new(Failed));
        assert!(o.evaluate(|| false).is_ok());
        assert_eq!(o.close().unwrap_err(), "completion unknown");
        assert_eq!(o.close().unwrap_err(), "completion unknown");
        assert!(o.evaluate(|| false).is_err());
    }
}
