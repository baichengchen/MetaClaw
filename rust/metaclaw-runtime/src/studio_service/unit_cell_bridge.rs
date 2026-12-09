//! Original unit-cell routes delegated to the common owned HFSS service.
use super::{Result, State};
use serde_json::{Value,json};
pub(super) fn owns(path:&str)->bool {
    matches!(path,"/api/designs/unit-cell"|"/api/simulations/run"|"/api/unit-cell/capabilities"|"/api/state")
        || path.starts_with("/api/designs/requests/") || path.starts_with("/api/designs/native-s11/")
        || path.starts_with("/api/job/") || path.starts_with("/api/unit-cell/retained-runs")
}
impl State {
    pub(super) fn unit_cell_api(&mut self,path:&str,post:bool,body:Value)->Result<Value> {
        if path=="/api/state" && !post {
            return Ok(json!({"active_engine":if self.hfss.is_some(){"hfss"}else{"none"},"geometry_model":null,"native_analysis_started":false,"scope":"Configured Unit Cell service; not solver readiness or scientific qualification"}));
        }
        if !post && path.starts_with("/api/unit-cell/retained-runs") {
            let(route,input)=super::learning_bridge::input(path,false,body)?;
            let service=self.hfss.as_mut().ok_or("HFSS coordinator is not configured")?;
            let options=input.as_object().ok_or("Invalid retained-run options")?;
            if options.keys().any(|k|k!="r2_floor_db") {return Err("Unknown retained-run option".into());}
            if route=="/api/unit-cell/retained-runs" {if !options.is_empty(){return Err("Run listing accepts no threshold override".into());} return Ok(service.unit_cell_retained_runs()?);}
            let id=route.strip_prefix("/api/unit-cell/retained-runs/").ok_or("Invalid retained-run route")?;
            let floor=input.get("r2_floor_db").map(|v|v.as_str().ok_or("Threshold must be numeric")?.parse::<f64>().map_err(|_|"Threshold must be numeric")).transpose()?;
            return Ok(service.unit_cell_retained_run(id,floor)?);
        }
        if path=="/api/unit-cell/capabilities" && !post {
            return Ok(self.hfss.as_ref().map_or_else(
                ||json!({"available":false,"ready":false,"reason":"HFSS coordinator is not installed","native_dispatches":0}),
                crate::hfss_service::Service::unit_cell_capabilities));
        }
        if post && path=="/api/simulations/run" && self.external_compute_busy("hfss") {
            return Err("Another compute owner is active or has not confirmed completion".into());
        }
        let service=self.hfss.as_mut().ok_or("HFSS coordinator is not configured")?;
        if post && path=="/api/designs/unit-cell" {return Ok(service.build_unit_cell(body)?);}
        if post && path=="/api/simulations/run" {return Ok(service.run_unit_cell(body)?);}
        if !post && let Some(id)=path.strip_prefix("/api/designs/requests/") {return Ok(service.unit_cell_request(id)?);}
        if !post && let Some(id)=path.strip_prefix("/api/designs/native-s11/") {return Ok(service.unit_cell_trace(id)?);}
        if let Some(tail)=path.strip_prefix("/api/job/") {
            if let Some(id)=tail.strip_suffix("/cancel") {if post{return Ok(service.cancel(id)?);}}
            else if !post{return Ok(service.unit_cell_job(tail)?);}
        }
        Err("Unit-cell route or method is unavailable".into())
    }
}
