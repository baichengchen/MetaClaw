//! Explicit typed client backends. Unsupported cross-backend operations cannot
//! silently fall back; each backend exposes its own admitted request contract.
use crate::{client, native::session};
use metaclaw_contracts::ApiError;
use std::ops::{Deref, DerefMut};

#[derive(Debug)]
pub struct HfssClient<B = client::HfssClient> {
    backend: B,
}
impl HfssClient<client::HfssClient> {
    pub fn open(config: client::WorkerConfig) -> Result<Self, ApiError> {
        Ok(Self {
            backend: client::HfssClient::open(config)?,
        })
    }
    pub fn resume(config: client::WorkerConfig, acknowledged: &[String]) -> Result<Self, ApiError> {
        Ok(Self {
            backend: client::HfssClient::resume(config, acknowledged)?,
        })
    }
}
impl HfssClient<session::NativeSession> {
    pub fn open_native(config: session::Config) -> Result<Self, ApiError> {
        Ok(Self {
            backend: session::NativeSession::open(config)?,
        })
    }
    pub fn resume_native(config: session::Config) -> Result<Self, ApiError> {
        Ok(Self {
            backend: session::NativeSession::resume(config)?,
        })
    }
}
impl<B> Deref for HfssClient<B> {
    type Target = B;
    fn deref(&self) -> &B {
        &self.backend
    }
}
impl<B> DerefMut for HfssClient<B> {
    fn deref_mut(&mut self) -> &mut B {
        &mut self.backend
    }
}
