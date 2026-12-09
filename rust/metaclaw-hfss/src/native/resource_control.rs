//! Original manual HPC configuration transaction. Explicit armed ownership is
//! required; import/select and the body are each dispatched once. Restoration
//! always runs after a possibly mutating dispatch, including cancellation,
//! transport errors and a panicking body. No Analyze authorization is created.
use super::{resource_journal::ResourceAdmission, resources, scripting::Client, wire as w};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{future::Future, io::Read, path::Path, pin::Pin, task::Poll};

pub const ACTIVE_KEY: &str = "Desktop/ActiveDSOConfigurations/HFSS";
type Result<T> = std::result::Result<T, String>;
pub type BodyFuture<'a> = Pin<Box<dyn Future<Output = Result<Value>> + 'a>>;

#[derive(Debug, Serialize, Deserialize)]
pub struct Outcome {
    pub schema: String,
    pub previous_config: String,
    pub selected_config: String,
    pub stages: Vec<String>,
    pub body: Option<Value>,
    pub operation_error: Option<String>,
    pub restore_error: Option<String>,
    pub restore_verified: bool,
}
impl Outcome {
    pub fn accepted(&self) -> bool {
        self.operation_error.is_none()
            && self.restore_error.is_none()
            && self.restore_verified
            && self.body.is_some()
    }
}
trait Registry {
    async fn active(&mut self) -> Result<String>;
    async fn import(&mut self, acf: &Path) -> Result<()>;
    async fn select(&mut self, selected: &str) -> Result<()>;
    async fn restore(&mut self, previous: &str) -> Result<()>;
}
impl Registry for Client {
    async fn active(&mut self) -> Result<String> {
        self.call::<_, w::Text>(
            &w::desktop(),
            w::Method::GetRegistryString,
            w::RegistryGet {
                keyname: ACTIVE_KEY.into(),
                defaultvalue: String::new(),
            },
        )
        .await
        .map(|v| v.value)
    }
    async fn import(&mut self, acf: &Path) -> Result<()> {
        self.call::<_, w::Empty>(
            &w::desktop(),
            w::Method::SetRegistryFromFile,
            w::Text {
                value: acf.to_str().ok_or("UTF-8 ACF path required")?.into(),
            },
        )
        .await
        .map(|_| ())
    }
    async fn select(&mut self, selected: &str) -> Result<()> {
        self.call::<_, w::Empty>(
            &w::desktop(),
            w::Method::SetRegistryString,
            w::RegistrySet {
                keyname: ACTIVE_KEY.into(),
                val: selected.into(),
            },
        )
        .await
        .map(|_| ())
    }
    async fn restore(&mut self, previous: &str) -> Result<()> {
        self.restore_resource_registry(previous).await.map(|_| ())
    }
}
async fn no_unwind<T>(future: impl Future<Output = Result<T>>) -> Result<T> {
    let mut future = Box::pin(future);
    std::future::poll_fn(move |cx| {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| future.as_mut().poll(cx))) {
            Ok(v) => v,
            Err(_) => Poll::Ready(Err(
                "Resource transaction body panicked; explicit restoration required".into(),
            )),
        }
    })
    .await
}
async fn transaction<R, F>(
    r: &mut R,
    previous: &str,
    selected: &str,
    acf: &Path,
    body: F,
) -> Outcome
where
    R: Registry,
    F: for<'a> FnOnce(&'a mut R) -> BodyFuture<'a>,
{
    let mut out = Outcome {
        schema: "metaclaw.hfss.manual-resource-control/1".into(),
        previous_config: previous.into(),
        selected_config: selected.into(),
        stages: vec![],
        body: None,
        operation_error: None,
        restore_error: None,
        restore_verified: false,
    };
    let before = no_unwind(r.active()).await;
    out.stages.push("prior_readback".into());
    match before {
        Ok(value) if value == previous => {}
        other => {
            out.operation_error = Some(format!("Bound prior resource config differs: {other:?}"));
            return out;
        }
    }
    // From the first import dispatch onward, an error may mean mutation
    // completed but its acknowledgement was lost. Always attempt restoration.
    let result = no_unwind(async {
        out.stages.push("import_once".into());
        r.import(acf).await?;
        out.stages.push("select_once".into());
        r.select(selected).await?;
        out.stages.push("selected_readback".into());
        if r.active().await? != selected {
            return Err("Selected resource config readback differs".into());
        }
        out.stages.push("body_once".into());
        body(r).await
    })
    .await;
    match result {
        Ok(v) => out.body = Some(v),
        Err(e) => out.operation_error = Some(e),
    }
    out.stages.push("restore_once_and_readback".into());
    match no_unwind(r.restore(previous)).await {
        Ok(()) => out.restore_verified = true,
        Err(e) => out.restore_error = Some(e),
    }
    out
}
/// Run under a consumed, durable pre-resume admission. The callback must retain
/// its own SolveFresh authorization and required output contract. No production
/// path can fabricate admission from a request boolean or a saved JSON receipt.
pub async fn run<F>(
    client: &mut Client,
    admission: ResourceAdmission<'_>,
    body: F,
) -> Result<Outcome>
where
    F: for<'a> FnOnce(&'a mut Client) -> BodyFuture<'a>,
{
    super::reject_links(&admission.acf_file)?;
    let mut acf = Vec::new();
    std::fs::File::open(&admission.acf_file)
        .map_err(|e| e.to_string())?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut acf)
        .map_err(|e| e.to_string())?;
    if acf != admission.acf_bytes {
        return Err("ACF changed after durable arm".into());
    }
    resources::assess_manual_acf(&acf, &admission.selected)?;
    let outcome = transaction(
        client,
        &admission.previous,
        &admission.selected,
        &admission.acf_file,
        body,
    )
    .await;
    metaclaw_runtime::atomic_json_new(
        &admission.transaction_root.join("RESOURCE_CONTROL.json"),
        &serde_json::to_value(&outcome).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Resource outcome {outcome:?}; durable receipt failed: {e}"))?;
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    struct Fixture {
        active: String,
        fail: Option<&'static str>,
        calls: Vec<String>,
    }
    impl Fixture {
        fn new(fail: Option<&'static str>) -> Self {
            Self {
                active: "Original".into(),
                fail,
                calls: vec![],
            }
        }
    }
    impl Registry for Fixture {
        async fn active(&mut self) -> Result<String> {
            self.calls.push("get".into());
            if self.fail == Some("read") {
                Err("read refused".into())
            } else if self.fail == Some("selected") && self.active == "p0sweep_fixture" {
                Ok("Wrong".into())
            } else {
                Ok(self.active.clone())
            }
        }
        async fn import(&mut self, _: &Path) -> Result<()> {
            self.calls.push("import".into());
            if self.fail == Some("import") {
                self.active = "p0sweep_fixture".into();
                Err("lost import acknowledgement".into())
            } else {
                Ok(())
            }
        }
        async fn select(&mut self, s: &str) -> Result<()> {
            self.calls.push("set".into());
            self.active = s.into();
            if self.fail == Some("set") {
                Err("lost selection acknowledgement".into())
            } else {
                Ok(())
            }
        }
        async fn restore(&mut self, s: &str) -> Result<()> {
            self.calls.push("restore".into());
            if self.fail == Some("restore") {
                Err("restore transport failure".into())
            } else {
                self.active = s.into();
                Ok(())
            }
        }
    }
    async fn execute(f: &mut Fixture) -> Outcome {
        transaction(
            f,
            "Original",
            "p0sweep_fixture",
            Path::new("fixture.acf"),
            |r| {
                Box::pin(async move {
                    r.calls.push("body".into());
                    Ok(json!({"output":"fresh fixture"}))
                })
            },
        )
        .await
    }
    #[test]
    fn normal_control_orders_once_and_restores() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let mut f = Fixture::new(None);
                let out = execute(&mut f).await;
                assert!(out.accepted());
                assert_eq!(f.calls, ["get", "import", "set", "get", "body", "restore"]);
                assert_eq!(f.active, "Original");
            });
    }
    #[test]
    fn uncertain_import_set_and_readback_do_not_run_body_but_restore() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                for fail in ["import", "set", "selected"] {
                    let mut f = Fixture::new(Some(fail));
                    let out = execute(&mut f).await;
                    assert!(!out.accepted());
                    assert!(out.restore_verified);
                    assert_eq!(f.active, "Original");
                    assert!(!f.calls.iter().any(|s| s == "body"));
                    assert_eq!(
                        f.calls.iter().filter(|s| s.as_str() == "restore").count(),
                        1
                    );
                }
            });
    }
    #[test]
    fn prior_mismatch_or_read_error_never_mutates() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                for fail in [None, Some("read")] {
                    let mut f = Fixture::new(fail);
                    f.active = "Foreign".into();
                    let out = execute(&mut f).await;
                    assert!(!out.accepted());
                    assert_eq!(f.calls, ["get"]);
                    assert_eq!(f.active, "Foreign");
                }
            });
    }
    #[test]
    fn body_error_cancellation_and_panic_all_restore() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                for mode in ["error", "cancel", "panic"] {
                    let mut f = Fixture::new(None);
                    let out = transaction(
                        &mut f,
                        "Original",
                        "p0sweep_fixture",
                        Path::new("fixture.acf"),
                        |_| {
                            Box::pin(async move {
                                if mode == "panic" {
                                    panic!("owned fixture body fault");
                                }
                                Err(mode.into())
                            })
                        },
                    )
                    .await;
                    assert!(out.operation_error.is_some());
                    assert!(out.restore_verified);
                    assert_eq!(f.active, "Original");
                }
            });
    }
    #[test]
    fn successful_body_never_hides_restore_failure() {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                let mut f = Fixture::new(Some("restore"));
                let out = execute(&mut f).await;
                assert!(!out.accepted());
                assert!(out.body.is_some());
                assert!(out.restore_error.is_some());
                assert!(!out.restore_verified);
            });
    }
    #[test]
    fn registry_wire_arguments_match_installed_api() {
        use crate::native::scripting::Args;
        assert_eq!(
            w::RegistryGet {
                keyname: ACTIVE_KEY.into(),
                defaultvalue: "".into()
            }
            .args()
            .unwrap(),
            vec![json!(ACTIVE_KEY), json!("")]
        );
        assert_eq!(
            w::RegistrySet {
                keyname: ACTIVE_KEY.into(),
                val: "Original".into()
            }
            .args()
            .unwrap(),
            vec![json!(ACTIVE_KEY), json!("Original")]
        );
    }
}
