//! Authenticated dashboard composition. Every action returns to its original
//! job owner; a dashboard URL never grants another browser namespace access.
use super::{State,Result};
use crate::suite_service::{self,OwnerState};
use serde_json::{Value,json};

/// One `metaclaw.readiness/1` record per reported owner, keyed by owner id.
/// It is additive: `owners[]` and every older status key keep their meaning.
/// Each record names the first failing check (package, service, device or
/// license) with the owner's own reported text; unchecked facts stay unchecked.
fn suite_readiness(owners:&[OwnerState],harp_package:bool,profile_error:Option<&str>,circuit_errors:&std::collections::BTreeMap<String,String>,prepared_error:Option<&str>)->Result<Value> {
    use crate::engine_health::{Check,Observation,observe};
    let mut records=serde_json::Map::new();
    for owner in owners {
        let id=owner.id.as_str();
        let (device,license)=match id {
            "antenna"|"reduced"|"discovery"|"lens"=>(Check::NotChecked,Check::NotApplicable),
            "hfss"=>(Check::NotApplicable,Check::NotChecked),
            _=>(Check::NotApplicable,Check::NotApplicable),
        };
        let no_route=id=="antenna"&&!owner.configured&&harp_package&&profile_error.is_none();
        let refusal=match id {
            "antenna"=>profile_error.or(no_route.then_some("No HARP route is saved")),
            "t1"|"amplifier"=>circuit_errors.get(id).or_else(||if owner.configured{None}else{circuit_errors.get("settings")}).map(String::as_str),
            "reduced"=>prepared_error,
            _=>None,
        };
        let next_action=match id {
            "antenna" if no_route||profile_error.is_some()=>Some("Open Solver engines, choose where HARP runs and save the route."),
            "t1"|"amplifier" if !owner.configured=>Some("Open Solver engines, enter the ngspice paths under Circuit simulators, save, then restart MetaClaw."),
            _=>None,
        };
        let record=observe(Observation{subject:&owner.label,package_present:if id=="antenna"{harp_package}else{owner.configured},
            worker_status:&owner.worker_status,device,license,refusal,next_action});
        records.insert(owner.id.clone(),serde_json::to_value(record)?);
    }
    Ok(Value::Object(records))
}

impl State {
    fn suite_owner_allowed(&self, owner:&str, origin:&str)->bool {
        match owner {
            "rfic"=>origin==self.rfic_origin,
            "t1"=>origin==self.t1_origin,
            "amplifier"=>origin==self.amplifier_origin,
            "reduced"=>origin==self.whole_device_origin,
            "flexible"=>origin==self.flexible_origin,
            "antenna"|"lens"|"hfss"|"discovery"|"filter"=>true,
            _=>false,
        }
    }
    pub(super) fn suite_api(&mut self,path:&str,post:bool,request:Value,origin:&str)->Result<Value> {
        if path=="/api/suite/status" && !post {
            let health=self.api("/api/engine-health",false,json!({}))?;
            let engine=&health["engines"]["harp_v1"];
            let mut owners=vec![OwnerState{id:"antenna".into(),label:"MetaHz HARP".into(),configured:self.worker.configured(),
                busy:self.active.is_some()||self.unknown||self.discovery_busy(),
                worker_status:engine["worker_status"].as_str().unwrap_or("unknown").into(),profile:Some(self.profile().into()),
                scope:engine["domain"].as_str().unwrap_or("Exact configured physical-profile admission required").into(),capabilities:engine.clone()}];
            let observation=|id:&str,label:&str,configured:bool,busy:bool,scope:&str,capabilities:Value|OwnerState{
                id:id.into(),label:label.into(),configured,busy,worker_status:if !configured{"not_configured"}else if busy{"busy"}else{"idle"}.into(),
                profile:None,scope:scope.into(),capabilities};
            owners.push(observation("lens","Lens Designer",self.lens.is_some(),self.lens.as_ref().is_some_and(|s|s.busy()),
                "Analytical and admitted dielectric numerical models; each result retains its fidelity and physical limitations",
                self.lens.as_ref().map(|s|s.configured_capabilities()).unwrap_or(Value::Null)));
            owners.push(observation("hfss","HFSS",self.hfss.is_some(),self.hfss.as_ref().is_some_and(|s|s.busy()),
                "Installed external Ansys operations require exact session ownership, resource admission and licensed capabilities",
                self.hfss.as_ref().map(|s|s.capabilities()).unwrap_or(Value::Null)));
            owners.push(observation("discovery","Antenna discovery",self.discovery.is_some(),self.discovery_busy(),
                "Configured model-driven search using the admitted antenna evaluator; target attainment is measured separately",
                self.discovery.as_ref().map(|s|s.capabilities()).unwrap_or(Value::Null)));
            if self.suite_owner_allowed("reduced",origin) {
                owners.push(observation("reduced","Prepared HARP models",self.whole_device.is_some(),self.whole_device.as_ref().is_some_and(|s|s.busy()),
                    "Only explicitly admitted physical families and reusable preparations",
                    self.whole_device.as_ref().map(|s|s.capabilities()).unwrap_or(Value::Null)));
            }
            if self.suite_owner_allowed("amplifier",origin) {
                owners.push(observation("amplifier","IHP amplifier",self.amplifier.is_some(),self.amplifier.as_ref().is_some_and(|s|s.busy()),
                    "Configured circuit simulator and physical model; execution and physical validation remain distinct",
                    self.amplifier.as_ref().map(|s|s.capabilities()).unwrap_or(Value::Null)));
            }
            if self.suite_owner_allowed("t1",origin) {
                owners.push(observation("t1","Circuit T1",self.t1.is_some(),self.t1.as_ref().is_some_and(|s|s.busy()),
                    "Leased circuit campaign with bounded native simulator and model requests",
                    self.t1.as_ref().map(|s|s.capabilities()).unwrap_or(Value::Null)));
            }
            if self.suite_owner_allowed("rfic",origin) {
                owners.push(observation("rfic","RFIC array",self.rfic.is_some(),self.rfic.as_ref().is_some_and(|s|s.busy()),
                    "Canonical project revisions and analytical isotropic-element array factors; physical RF qualification remains separate",
                    self.rfic.as_ref().map(|s|s.capabilities()).unwrap_or(Value::Null)));
            }
            owners.push(observation("filter","Filter Studio",self.filter.is_some(),self.filter.as_ref().is_some_and(|s|s.busy()),
                "Quasi-static circuit search; full-wave qualification remains separate",self.filter.as_ref().map(|s|s.capabilities()).unwrap_or(Value::Null)));
            if self.suite_owner_allowed("flexible",origin){owners.push(observation("flexible","Flexible Antenna",self.flexible.is_some(),self.flexible.as_ref().is_some_and(|s|s.busy()),"Original supported wire EFIE model; independent qualification is reported per state",self.flexible.as_ref().map(|s|s.catalog()).unwrap_or(Value::Null)));}
            let models=self.suite_models.as_ref().map(|s|s.payload()).transpose()?.unwrap_or(Value::Null);
            let profiles=self.suite_profiles.as_ref().map(|s|s.payload()).transpose()?.unwrap_or(Value::Null);
            // A HARP payload or remote client on disk is the package fact; a saved route is the service fact.
            let harp_package=self.worker.configured()||profiles["profiles"].as_array().is_some_and(|rows|rows.iter().any(|row|row["local_payload_present"]==true||row["remote_client_present"]==true));
            let readiness=suite_readiness(&owners,harp_package,self.suite_profile_error.as_deref(),&self.suite_circuit_errors,self.suite_prepared_family_error.as_deref())?;
            let mut status=suite_service::status(self.suite_identity.as_ref().map(|s|s.health()).or_else(||self.installed_identity.as_ref().map(|s|s.health())),owners,models)?;
            status["connections"]=self.suite_remote.as_ref().map(|s|s.payload()).transpose()?.unwrap_or(Value::Null);
            status["profiles"]=profiles;
            status["readiness"]=readiness;
            status["profile_error"]=json!(self.suite_profile_error);
            status["circuits"]=self.suite_circuits.as_ref().map(|s|s.payload()).transpose()?.unwrap_or(Value::Null);
            status["circuit_startup_errors"]=json!(self.suite_circuit_errors);
            status["prepared_families"]=self.prepared_family_settings_payload()?;
            status["profile_change_available"]=json!(self.worker.unstarted()&&self.jobs.is_empty()&&!self.external_compute_busy("settings"));
            if status["profiles"].is_object() {status["profiles"]["selection_locked"]=json!(status["profile_change_available"]!=true);}
            return Ok(status);
        }
        if path=="/api/suite/profiles" && !post {
            return self.suite_profiles.as_ref().ok_or("Installed numerical profiles unavailable")?.payload().map_err(Into::into);
        }
        if path=="/api/suite/profiles/select" && post {
            if !self.worker.unstarted() || !self.jobs.is_empty() || self.external_compute_busy("settings") {
                return Err("Finish and close this session before changing a started worker profile".into());
            }
            if request.as_object().is_none_or(|v|v.len()!=2) {return Err("Exactly revision and selection are required".into());}
            let revision=request["revision"].as_u64().ok_or("Profile revision required")?;
            let selection=serde_json::from_value(request["selection"].clone())?;
            if self.discovery.is_some() && matches!(&selection,crate::suite_service::profiles::Selection{profile:crate::suite_service::profiles::Profile::FrozenCopper,..}) {
                return Err("The configured general-scene discovery owner cannot switch to frozen copper; use a separate session".into());
            }
            let profiles=self.suite_profiles.as_ref().ok_or("Installed numerical profiles unavailable")?;
            let binding=profiles.select(revision,selection,&self.root)?;
            *self.plan_memo.get_mut().map_err(|_| "scene plan memo poisoned")?=None;
            self.antenna_profile=binding.antenna_profile;
            self.models=self.worker.configure_unstarted(binding,self.root.clone())?;
            self.suite_profile_error=None;
            return Ok(json!({"profiles":profiles.payload()?,"worker_started":false,"native_dispatches":0}));
        }
        if path=="/api/suite/jobs" && !post {
            let mut sources=vec![("antenna".into(),json!(self.jobs.values().collect::<Vec<_>>()))];
            if let Some(s)=self.lens.as_mut(){sources.push(("lens".into(),s.list()?));}
            if let Some(s)=self.hfss.as_mut(){sources.push(("hfss".into(),s.list()?));}
            if let Some(s)=self.discovery.as_ref(){sources.push(("discovery".into(),s.history()?));}
            if self.suite_owner_allowed("amplifier",origin) && let Some(s)=self.amplifier.as_ref(){sources.push(("amplifier".into(),s.history()));}
            if self.suite_owner_allowed("t1",origin) && let Some(s)=self.t1.as_ref(){sources.push(("t1".into(),s.history()));}
            if self.suite_owner_allowed("rfic",origin) && let Some(s)=self.rfic.as_ref(){sources.push(("rfic".into(),s.beam_history()?));}
            if self.suite_owner_allowed("reduced",origin) && let Some(s)=self.whole_device.as_mut(){sources.push(("reduced".into(),s.dispatch("jobs",false,json!({}))?));}
            if let Some(s)=self.filter.as_mut(){sources.push(("filter".into(),s.list_jobs(&super::filter_bridge::principal(origin)?)?));}
            if self.suite_owner_allowed("flexible",origin)&&let Some(s)=self.flexible.as_ref(){sources.push(("flexible".into(),s.list()?));}
            return suite_service::inventory(sources).map_err(Into::into);
        }
        if let Some(tail)=path.strip_prefix("/api/suite/jobs/") {
            let parts=tail.split('/').collect::<Vec<_>>();
            if !post || parts.len()!=3 || request.as_object().is_none_or(|v|!v.is_empty()) || !self.suite_owner_allowed(parts[0],origin) {
                return Err("Dashboard job action or browser owner refused".into());
            }
            let route=suite_service::action(parts[0],parts[1],parts[2])?;
            let output=if parts[0]=="amplifier" {
                let service=self.amplifier.as_mut().ok_or("Amplifier service unavailable")?;
                match service.dispatch(route.path.strip_prefix("/api/rfic/amplifier/").ok_or("Invalid owner route")?,route.post,json!({}))? {
                    crate::amplifier_service::Reply::Json(v)=>v,
                    _=>return Err("Dashboard action cannot return a binary artifact".into()),
                }
            } else if parts[0]=="t1" {
                let busy=self.external_compute_busy("t1");
                match super::t1_bridge::dispatch(self.t1.as_mut(),busy,&route.path,route.post,Some(&json!({})))? {
                    crate::t1_service::application::Reply::Json(v)=>v,
                    _=>return Err("Dashboard action cannot return a binary artifact".into()),
                }
            } else if parts[0]=="flexible" {
                let service=self.flexible.as_mut().ok_or("Flexible service unavailable")?;
                if route.post {service.cancel(parts[1])?} else {service.get(parts[1])?}
            } else if parts[0]=="filter" {
                match self.filter_api(&route.path,route.post,json!({}),origin)? {
                    super::filter_bridge::Reply::Json(v)=>v,
                    _=>return Err("Dashboard action cannot export an artifact".into()),
                }
            } else {self.api(&route.path,route.post,json!({}))?};
            return Ok(json!({"owner":parts[0],"id":parts[1],"action":parts[2],"result":output,"new_solve_requested":false}));
        }
        if path.starts_with("/api/suite/prepared-families") {
            // Setup is shared suite configuration, like circuit dependencies.
            // The HTTP owner has already authenticated this exact local/hosted
            // origin; reduced execution and saved jobs retain their own owner.
            if path=="/api/suite/prepared-families" && !post {return self.prepared_family_settings_payload();}
            if post && ["/api/suite/prepared-families/validate","/api/suite/prepared-families/save"].contains(&path) {
                if self.external_compute_busy("settings") {return Err("Finish owned compute before changing prepared-family settings".into());}
                let owner=self.suite_prepared_families.as_ref().ok_or("Prepared-family settings are unavailable; inspect startup_error")?;
                let mut payload=if path.ends_with("/save") {owner.save(&request)} else {owner.validate(&request)}?;
                payload["startup_error"]=json!(self.suite_prepared_family_error);
                payload["service_available"]=json!(self.whole_device.is_some());
                return Ok(payload);
            }
            return Err("Unsupported prepared-family settings route or method".into());
        }
        if path=="/api/suite/circuits" && !post {
            let mut payload=self.suite_circuits.as_ref().ok_or("Optional circuit setup is not installed")?.payload()?;
            payload["startup_errors"]=json!(self.suite_circuit_errors);
            return Ok(payload);
        }
        if post && ["/api/suite/circuits/validate","/api/suite/circuits/save"].contains(&path) {
            if self.external_compute_busy("settings") {return Err("Finish owned compute before changing circuit dependencies".into());}
            let owner=self.suite_circuits.as_ref().ok_or("Optional circuit setup is not installed")?;
            return if path.ends_with("/save") {owner.save(&request)} else {owner.validate(&request)}.map_err(Into::into);
        }
        if path=="/api/suite/models" && !post {
            return self.suite_models.as_ref().ok_or("Saved model settings are not configured")?.payload().map_err(Into::into);
        }
        if path=="/api/suite/connections" || path=="/api/runtime/remote-llm" {
            if !post {return self.suite_remote.as_ref().ok_or("Saved remote connection store is not configured")?.payload().map_err(Into::into);}
            if self.external_compute_busy("settings") {return Err("Finish owned compute before changing or testing a saved remote connection".into());}
            let connection=self.suite_remote.as_mut().ok_or("Saved remote connection store is not configured")?;
            let output=connection.action(request)?;
            if let Some(models)=self.suite_models.as_mut() {
                models.configure_remote(connection.selected()?)?;
                if let Some(lens)=self.lens.as_mut() {lens.configure_model(models.selection(None)?)?;}
                if let Some(discovery)=self.discovery.as_mut()&& discovery.uses_saved_model_service(){discovery.configure_model_service(models.selection(Some("antenna"))?)?;}
            }
            return Ok(output);
        }
        if path=="/api/suite/models/inventory" && post {
            if self.external_compute_busy("settings") {return Err("Finish owned compute before querying model inventory".into());}
            if request.as_object().is_none_or(|v|v.len()!=1){return Err("Only provider is accepted".into());}
            return self.suite_models.as_ref().ok_or("Saved model settings are not configured")?.inventory(request["provider"].as_str().ok_or("Provider required")?).map_err(Into::into);
        }
        if path=="/api/suite/models/select" && post {
            if request.as_object().is_none_or(|v|v.len()!=3)||self.external_compute_busy("settings"){
                return Err("Model settings require exactly revision/provider/model and idle owners".into());
            }
            let models=self.suite_models.as_ref().ok_or("Saved model settings are not configured")?;
            let output=models.select(request["revision"].as_u64().ok_or("Revision required")?,request["provider"].as_str().ok_or("Provider required")?,request["model"].as_str().ok_or("Model required")?)?;
            if let Some(s)=self.lens.as_mut(){s.configure_model(models.selection(None)?)?;}
            if let Some(discovery)=self.discovery.as_mut()&& discovery.uses_saved_model_service(){discovery.configure_model_service(models.selection(Some("antenna"))?)?;}
            return Ok(output);
        }
        if path=="/api/suite/models/tools/select" && post {
            if request.as_object().is_none_or(|v|v.len()!=4)||self.external_compute_busy("settings"){
                return Err("Tool model settings require exactly revision/tool/provider/model and idle owners".into());
            }
            let tool=request["tool"].as_str().ok_or("Tool required")?;
            let models=self.suite_models.as_ref().ok_or("Saved model settings are not configured")?;
            let output=models.select_tool(
                request["revision"].as_u64().ok_or("Revision required")?,
                tool,
                request["provider"].as_str().ok_or("Provider required")?,
                request["model"].as_str().ok_or("Model required")?,
            )?;
            // Discovery holds a configured model service; refresh it like the default-model route does.
            if tool=="antenna"
                && let Some(discovery)=self.discovery.as_mut()&& discovery.uses_saved_model_service(){discovery.configure_model_service(models.selection(Some("antenna"))?)?;}
            return Ok(output);
        }
        Err("Unsupported dashboard route".into())
    }
    fn prepared_family_settings_payload(&self)->Result<Value> {
        let mut payload=self.suite_prepared_families.as_ref().map(|s|s.payload()).transpose()?.unwrap_or_else(||json!({
            "schema":"metaclaw.suite-prepared-families/1","revision":null,"settings":{"families":{}},
            "package_present":false,"configured":false,"valid":false,"admitted":false,
            "restart_required":false,"execution_started":false,"families":[],
            "settings_error":"Prepared-family settings are not installed or failed identity/open validation"
        }));
        payload["startup_error"]=json!(self.suite_prepared_family_error);
        payload["service_available"]=json!(self.whole_device.is_some());
        Ok(payload)
    }
}

#[cfg(test)]
mod readiness_tests {
    use super::*;
    use std::collections::BTreeMap;
    fn owner(id:&str,configured:bool,worker_status:&str)->OwnerState {
        OwnerState{id:id.into(),label:format!("{id} fixture"),configured,busy:false,worker_status:worker_status.into(),profile:None,scope:"fixture".into(),capabilities:Value::Null}
    }
    #[test]
    fn suite_status_reports_five_distinct_readiness_states_per_owner() {
        // Each row is one owner's own observation; no solver, GPU or license is touched.
        let owners=[owner("lens",true,"idle"),owner("rfic",false,"not_configured"),owner("discovery",true,"exited"),
            owner("antenna",true,"startup_failed"),owner("reduced",true,"idle")];
        let none=BTreeMap::new();
        let records=suite_readiness(&owners,true,Some("CUDA device 0 is not supported by this worker"),&none,Some("HFSS license seat unavailable")).unwrap();
        assert_eq!(records.as_object().unwrap().len(),owners.len());
        let expected=[("lens","healthy",Value::Null),("rfic","missing_package",json!("package")),("discovery","disconnected_service",json!("service")),
            ("antenna","unsupported_device",json!("device")),("reduced","license_unavailable",json!("license"))];
        let mut causes=std::collections::BTreeSet::new();
        let mut actions=std::collections::BTreeSet::new();
        for (id,state,check) in expected {
            let record=&records[id];
            assert_eq!(record["schema"],"metaclaw.readiness/1","{id}");
            assert_eq!(record["state"],state,"{id}");
            assert_eq!(record["failing_check"],check,"{id}");
            let cause=record["cause"].as_str().unwrap();
            assert!(cause.starts_with(&format!("{id} fixture")),"{id}");
            causes.insert(cause.split(" Reported: ").next().unwrap().replace(&format!("{id} fixture"),""));
            actions.insert(record["next_action"].as_str().unwrap().to_string());
        }
        assert_eq!(causes.len(),5);
        assert_eq!(actions.len(),5);
        assert!(records["antenna"]["cause"].as_str().unwrap().ends_with("Reported: CUDA device 0 is not supported by this worker"));
        assert!(records["discovery"]["cause"].as_str().unwrap().ends_with("Reported: worker status exited"));
    }
    #[test]
    fn harp_package_route_and_refusal_are_separate_facts() {
        let none=BTreeMap::new();
        // Payload on disk but no saved route: the package is present and the worker cannot start.
        let unsaved=suite_readiness(&[owner("antenna",false,"not_configured")],true,None,&none,None).unwrap();
        assert_eq!(unsaved["antenna"]["state"],"disconnected_service");
        assert_eq!(unsaved["antenna"]["checks"]["package"],"pass");
        assert!(unsaved["antenna"]["cause"].as_str().unwrap().contains("No HARP route is saved"));
        assert!(unsaved["antenna"]["next_action"].as_str().unwrap().contains("choose where HARP runs"));
        // No payload and no remote client: nothing is installed to route to.
        let absent=suite_readiness(&[owner("antenna",false,"not_configured")],false,None,&none,None).unwrap();
        assert_eq!(absent["antenna"]["state"],"missing_package");
        assert_eq!(absent["antenna"]["checks"]["service"],"not_checked");
        // A saved route that has not started is healthy with its GPU still unchecked.
        let saved=suite_readiness(&[owner("antenna",true,"configured_not_started")],true,None,&none,None).unwrap();
        assert_eq!(saved["antenna"]["state"],"healthy");
        assert_eq!(saved["antenna"]["checks"]["device"],"not_checked");
        assert_eq!(saved["antenna"]["checks"]["license"],"not_applicable");
        assert!(saved["antenna"]["cause"].as_str().unwrap().contains("service, device"));
    }
    #[test]
    fn circuit_and_hfss_owners_keep_their_own_cause() {
        let errors:BTreeMap<String,String>=[("t1".to_string(),"ngspice executable does not exist".to_string())].into_iter().collect();
        let records=suite_readiness(&[owner("t1",false,"not_configured"),owner("amplifier",true,"idle"),owner("hfss",true,"idle")],false,None,&errors,None).unwrap();
        assert_eq!(records["t1"]["state"],"missing_package");
        assert!(records["t1"]["cause"].as_str().unwrap().ends_with("Reported: ngspice executable does not exist"));
        assert!(records["t1"]["next_action"].as_str().unwrap().contains("ngspice paths"));
        assert_eq!(records["amplifier"]["state"],"healthy");
        // HFSS is bound, but its license is only checked when a job is dispatched.
        assert_eq!(records["hfss"]["state"],"healthy");
        assert_eq!(records["hfss"]["checks"]["license"],"not_checked");
        assert!(records["hfss"]["cause"].as_str().unwrap().contains("Not checked until a job starts: license"));
    }
}
