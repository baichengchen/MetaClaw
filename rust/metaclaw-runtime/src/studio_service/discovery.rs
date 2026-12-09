//! HTTP composition for the leased discovery controller and sole native owner.
use super::{API, Result, State, ado_bridge, write};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

pub(super) fn open(
    config: Option<crate::ado_service::Config>,
) -> Result<(
    Option<crate::ado_service::Service>,
    Option<ado_bridge::Endpoint>,
)> {
    match config {
        Some(config) => {
            let (bridge, endpoint) = ado_bridge::channel(&config.bridge_root())?;
            let service = crate::ado_service::Service::open(config, Box::new(bridge))?;
            Ok((Some(service), Some(endpoint)))
        }
        None => Ok((None, None)),
    }
}
impl State {
    pub(super) fn discovery_busy(&self) -> bool {
        self.discovery
            .as_ref()
            .is_some_and(|v| v.active_run().is_some())
    }
    pub(super) fn poll_discovery(&mut self) -> Result<()> {
        if let Some(mut endpoint) = self.discovery_endpoint.take() {
            endpoint.drain(self);
            self.discovery_endpoint = Some(endpoint);
        }
        if let Some(service) = self.discovery.as_mut() {
            service.poll()?;
        }
        Ok(())
    }
    pub(super) fn discovery_api(
        &mut self,
        path: &str,
        post: bool,
        request: Value,
    ) -> Result<Value> {
        let path = path
            .strip_prefix(API)
            .ok_or("discovery API prefix absent")?;
        let starts_discovery = path == "/discoveries" || path == "/discoveries/topology" || path == "/discoveries/coupled-topology"
            || (path.starts_with("/discoveries/") && (path.ends_with("/resume") || path.ends_with("/activate-dual-band-exploration")));
        if starts_discovery && post && self.external_compute_busy("antenna") {
            return Err("another compute owner is active or unfenced".into());
        }
        if path == "/discovery/capabilities" && !post {
            return Ok(self.discovery.as_ref().map_or_else(
                ||json!({"schema":"metaclaw.rust-ado-capabilities/1","available":false,"reason":"No configured Rust discovery provider","search_modes":["ado"],"new_evaluations_started":0}),
                crate::ado_service::Service::capabilities));
        }
        let service = self
            .discovery
            .as_mut()
            .ok_or("Rust discovery service is not configured")?;
        if path == "/discoveries" || path == "/discoveries/topology" || path == "/discoveries/coupled-topology" {
            if !post {
                if path!="/discoveries" {return Err("Topology creation requires an explicit POST".into());}
                return Ok(service.history()?);
            }
            let object = request
                .as_object()
                .ok_or("discovery request must be an object")?;
            if object.len() != 2
                || !object.contains_key("command")
                || !object.contains_key("client_request_id")
            {
                return Err("discovery requires exactly client_request_id and command".into());
            }
            let rid = request["client_request_id"]
                .as_str()
                .ok_or("client request identity missing")?;
            if (self.active.is_some() || self.unknown) && service.active_run() != Some(rid) {
                return Err("numerical owner busy or uncertain; discovery not started".into());
            }
            let command = serde_json::from_value::<metaclaw_ado::command::Command>(
                request["command"].clone(),
            )?;
            return Ok(if path=="/discoveries/coupled-topology" {service.start_coupled_topology(rid,command)?}else if path=="/discoveries/topology" {service.start_dual_wifi_topology(rid,command)?}else{service.start_with_id(rid, command)?});
        }
        let tail = path
            .strip_prefix("/discoveries/")
            .ok_or("unsupported discovery route")?;
        if let Some((rid, action)) = tail.split_once('/') {
            if action == "input" && !post {
                return Ok(service.input(rid)?);
            }
            if !post || request.as_object().is_none_or(|v| !v.is_empty()) {
                return Err("discovery action requires an empty POST object".into());
            }
            return Ok(match action {
                "stop" => service.request_stop(rid)?,
                "settle-native-failure" => {
                    if self.active.is_some(){return Err("Active native work cannot be settled".into());}
                    service.settle_native_failure(rid)?
                }
                "retire-native-failure" => {
                    if self.active.is_some(){return Err("Active native work cannot be retired".into());}
                    let receipt=service.settled_native_failure(rid)?;
                    let retired=self.worker.retire_failed(&receipt,&self.root)?;
                    self.unknown=false;
                    retired
                }
                "pause" => service.request_pause(rid)?,
                "recover" => {
                    if self.active.is_some() || self.unknown {
                        return Err(
                            "numerical owner must be reconciled before discovery recovery".into(),
                        );
                    }
                    service.recover(rid)?
                }
                "activate-dual-band-exploration" => {
                    if self.active.is_some() || self.unknown {return Err("Numerical owner must be idle and settled before policy activation".into());}
                    service.activate_dual_band_exploration(rid)?
                }
                "resume" => {
                    if self.active.is_some() || self.unknown {
                        return Err(
                            "Numerical owner must be idle and settled before discovery resume"
                                .into(),
                        );
                    }
                    service.resume(rid)?
                }
                "reconcile-provider-cancellation" => {
                    if self.active.is_some() || self.unknown {return Err("Numerical owner must be idle and settled before cancellation reconciliation".into());}
                    service.reconcile_provider_cancellation(rid)?
                }
                "reconcile-provider-rejection" => {
                    if self.active.is_some() || self.unknown {
                        return Err("Numerical owner must be idle and settled before provider reconciliation".into());
                    }
                    service.reconcile_provider_rejection(rid)?
                }
                _ => return Err("unsupported discovery action".into()),
            });
        }
        if post {
            return Err("unsupported discovery method".into());
        }
        Ok(service.status(tail)?)
    }
    pub(super) fn begin_discovery_close(&mut self) -> Result<Option<Value>> {
        let Some(service) = self.discovery.as_mut() else {
            return Ok(None);
        };
        service.begin_close();
        service.poll()?;
        let receipt = service.close_receipt();
        if !service.is_closed() {
            return Ok(Some(
                json!({"event":"shutdown_pending","owned_resources_released":false,"discovery":receipt}),
            ));
        }
        write(&self.root.join("DISCOVERY_CLOSE.json"), &receipt)?;
        if receipt["cleanup_verified"] != true {
            return Err("discovery cleanup unverified; shutdown withheld".into());
        }
        Ok(None)
    }
    pub(super) fn close_discovery_after_failure(&mut self) -> Option<Value> {
        self.discovery.as_ref()?;
        self.discovery.as_mut().unwrap().begin_close();
        let deadline = Instant::now() + Duration::from_secs(120);
        let mut errors = vec![];
        loop {
            if let Err(e) = self.poll_discovery() {
                errors.push(e.to_string());
            }
            let service = self.discovery.as_ref().unwrap();
            if service.is_closed() || Instant::now() >= deadline {
                let receipt = service.close_receipt();
                return Some(
                    json!({"cleanup_verified":receipt["cleanup_verified"]==true,"receipt":receipt,"errors":errors,"deadline_exceeded":!service.is_closed()}),
                );
            }
            if errors.len() > 8 {
                return Some(
                    json!({"cleanup_verified":false,"errors":errors,"reason":"repeated owned controller cleanup error"}),
                );
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}
