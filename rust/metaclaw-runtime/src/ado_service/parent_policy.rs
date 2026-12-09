//! Opt-in measured lower-band parent preservation. Global scoring is unchanged.
use metaclaw_ado::{scoring::{Objective, Score}, selection::{self, CandidateScore}};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
type Result<T> = std::result::Result<T, String>;
pub(super) const REVISION: &str = "dual_band_exploration/1";
pub(super) const TOPOLOGY_REVISION: &str = "dual_wifi_topology/1";
pub(super) const COUPLED_REVISION: &str = "dual_wifi_coupled_topology/1";
pub(super) const PARENT_REVISION: &str = "global_plus_lowest_band/1";
pub(super) const CATALOGUE_REVISION: &str = "metaclaw.harp-metamaterial-edit-catalogue/3";
pub(super) const FAMILIES:[&str;5] = ["add_run","remove_run","add_seam","symmetrize","reroute_run"];
pub(super) const ACTIVATION: &str = "metaclaw.ado-execution-policy-activation/1";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Policy {
    pub revision: String,
    pub parent_revision: String,
    pub catalogue_revision: String,
    pub catalogue_families: Vec<String>,
    pub beam_width: usize,
    pub band_id: String,
    pub start_hz: u64,
    pub stop_hz: u64,
    pub target_ids: Vec<String>,
    #[serde(default,skip_serializing_if="Vec::is_empty")]
    pub high_target_ids: Vec<String>,
}
impl Policy {
    pub fn admit(objective: &Objective, declared: &Value, width: usize) -> Result<Self> {
        objective.validate()?;
        if !(2..=4).contains(&width) { return Err("Exploration policy requires an existing beam width of 2..4".into()); }
        let bands=declared.as_array().filter(|v|v.len()==2).ok_or("Exactly two declared bands required")?;
        let mut parsed=vec![];
        for band in bands {
            let id=band["id"].as_str().filter(|s|!s.is_empty()&&s.len()<=128).ok_or("Band ID invalid")?;
            let start=band["start_hz"].as_u64().filter(|v|*v>0).ok_or("Band start invalid")?;
            let stop=band["stop_hz"].as_u64().filter(|v|*v>=start).ok_or("Band stop invalid")?;
            parsed.push((start,stop,id));
        }
        parsed.sort_by_key(|v|v.0);
        if parsed[0].1>=parsed[1].0 || parsed[0].2==parsed[1].2 { return Err("Declared bands overlap or repeat an ID".into()); }
        let mut ids=[vec![],vec![]];
        for target in &objective.targets {
            let matches=parsed.iter().enumerate().filter(|(_,b)|(b.0..=b.1).contains(&target.frequency_hz)).collect::<Vec<_>>();
            if matches.len()!=1 { return Err("Every objective target must belong to exactly one declared band".into()); }
            ids[matches[0].0].push(target.id.clone());
        }
        if ids.iter().any(Vec::is_empty) {return Err("Both declared bands need measured objective targets".into());}
        Ok(Self{revision:REVISION.into(),parent_revision:PARENT_REVISION.into(),catalogue_revision:CATALOGUE_REVISION.into(),catalogue_families:FAMILIES.map(str::to_owned).to_vec(),beam_width:width,band_id:parsed[0].2.into(),start_hz:parsed[0].0,stop_hz:parsed[0].1,target_ids:ids[0].clone(),high_target_ids:vec![]})
    }
    pub fn admit_topology(objective:&Objective,declared:&Value,width:usize)->Result<Self> {
        if width!=4 {return Err("Topology policy requires exactly four bounded parent slots".into());}
        let mut policy=Self::admit(objective,declared,width)?;
        policy.revision=TOPOLOGY_REVISION.into();
        policy.parent_revision="global_plus_minimax_and_two_band_specialists/1".into();
        policy.catalogue_revision=super::catalogue::TOPOLOGY_VERSION.into();
        policy.catalogue_families=super::catalogue::TOPOLOGY_FAMILIES.map(str::to_owned).to_vec();
        policy.high_target_ids=objective.targets.iter().filter(|t|!policy.target_ids.contains(&t.id)).map(|t|t.id.clone()).collect();
        Ok(policy)
    }
    pub fn admit_coupled(objective:&Objective,declared:&Value,width:usize)->Result<Self> {
        let mut policy=Self::admit_topology(objective,declared,width)?;
        policy.revision=COUPLED_REVISION.into();
        policy.catalogue_revision=super::catalogue::COUPLED_VERSION.into();
        policy.catalogue_families=super::catalogue::COUPLED_FAMILIES.map(str::to_owned).to_vec();
        Ok(policy)
    }
    pub fn coupled(&self)->bool {self.revision==COUPLED_REVISION}
    pub fn topology(&self)->bool {self.revision==TOPOLOGY_REVISION || self.coupled()}
    pub fn validate(&self, objective:&Objective, declared:&Value, width:usize)->Result<()> {
        let expected=if self.coupled(){Self::admit_coupled(objective,declared,width)?}else if self.topology(){Self::admit_topology(objective,declared,width)?}else{Self::admit(objective,declared,width)?};
        if *self != expected {return Err("Retained execution policy differs from frozen objective/bands/beam".into());}
        Ok(())
    }
}
pub(super) struct Measured<'a> { pub id:&'a str, pub mask:&'a str, pub status:&'a str, pub score:Option<&'a Score> }
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct Selection {pub revision:String,pub parent_revision:String,pub catalogue_revision:String,pub catalogue_families:Vec<String>,pub beam:Vec<String>,pub global_winner:Option<String>,pub exploration_parent:Option<String>,pub exploration_band:String,pub exploration_band_miss_db:Option<f64>,
    #[serde(skip_serializing_if="Option::is_none")] pub balanced_parent:Option<String>,
    #[serde(skip_serializing_if="Option::is_none")] pub high_band_parent:Option<String>,
    #[serde(skip_serializing_if="Option::is_none")] pub sampled_worst_excess_db:Option<[f64;3]>}

/// One global representative per mask, exactly as the existing scalar beam.
/// A unique exploration parent replaces only the last slot, never beam[0].
pub(super) fn select(policy:&Policy, objective:&Objective, candidates:&[Measured<'_>], exhausted:&[String])->Result<Selection> {
    let scalar=candidates.iter().map(|c|CandidateScore{candidate_id:c.id.into(),mask_key:c.mask.into(),status:c.status.into(),objective:c.score.map(|s|s.objective)}).collect::<Vec<_>>();
    let mut beam=selection::beam(&scalar,policy.beam_width)?;
    let global_winner=beam.first().cloned();
    let mut measured=vec![];
    for (order,c) in candidates.iter().enumerate().filter(|(_,c)|c.status=="evaluated") {
        let score=c.score.ok_or("Evaluated parent score missing")?;
        if score.targets.len()!=objective.targets.len() {return Err("Measured target roster differs".into());}
        let mut total=0.;let mut lower=0.;let mut all_met=true;
        for (sample,target) in score.targets.iter().zip(&objective.targets) {
            if sample.id!=target.id || sample.frequency_hz!=target.frequency_hz || sample.threshold_db!=target.threshold_db
                || sample.sample_hz.abs_diff(target.frequency_hz)>objective.sample_tolerance_hz || !sample.s11_db.is_finite() {
                return Err("Measured parent target binding differs".into());
            }
            let miss=(sample.s11_db-target.threshold_db).max(0.);
            if miss!=sample.miss_db || sample.met!=(miss==0.) {return Err("Measured target score is inconsistent".into());}
            total+=miss;all_met&=sample.met;
            if policy.target_ids.contains(&target.id) {lower+=miss;}
        }
        if total!=score.objective || all_met!=score.all_met || !lower.is_finite() {return Err("Measured objective is inconsistent".into());}
        measured.push((order,c,lower));
    }
    measured.sort_by(|a,b|a.1.score.unwrap().objective.total_cmp(&b.1.score.unwrap().objective).then(a.0.cmp(&b.0)));
    if policy.topology() {
        let mut masks=BTreeSet::new();
        let available=measured.iter().filter(|(_,c,_)|masks.insert(c.mask))
            .filter(|(_,c,_)|!exhausted.iter().any(|id|id==c.id)).collect::<Vec<_>>();
        let worst=|c:&Measured<'_>,band:usize|->f64 {
            c.score.unwrap().targets.iter().filter(|t|band==0 || if band==1 {policy.target_ids.contains(&t.id)}else{policy.high_target_ids.contains(&t.id)})
                .map(|t|t.miss_db).fold(0.,f64::max)
        };
        let specialists=(0..3).map(|band|available.iter().copied().min_by(|a,b|
            worst(a.1,band).total_cmp(&worst(b.1,band)).then(a.1.score.unwrap().objective.total_cmp(&b.1.score.unwrap().objective)).then(a.0.cmp(&b.0))))
            .collect::<Vec<_>>();
        let mut selected=global_winner.iter().cloned().collect::<Vec<_>>();
        for row in specialists.iter().flatten() {
            if !selected.iter().any(|id|id==row.1.id){selected.push(row.1.id.into());}
        }
        for id in &beam {if selected.len()<policy.beam_width && !selected.contains(id){selected.push(id.clone());}}
        if selected.first()!=global_winner.as_ref() || selected.len()>4 {return Err("Topology parent selection changed scalar winner or bound".into());}
        return Ok(Selection{revision:policy.revision.clone(),parent_revision:policy.parent_revision.clone(),catalogue_revision:policy.catalogue_revision.clone(),catalogue_families:policy.catalogue_families.clone(),beam:selected,global_winner,
            exploration_parent:specialists[1].map(|r|r.1.id.into()),exploration_band:policy.band_id.clone(),
            exploration_band_miss_db:specialists[1].map(|r|r.2),balanced_parent:specialists[0].map(|r|r.1.id.into()),
            high_band_parent:specialists[2].map(|r|r.1.id.into()),sampled_worst_excess_db:if specialists.iter().all(Option::is_some){Some(std::array::from_fn(|band|worst(specialists[band].unwrap().1,band)))}else{None}});
    }
    let mut masks=BTreeSet::new();
    let representative=measured.into_iter().filter(|(_,c,_)|masks.insert(c.mask)).filter(|(_,c,_)|!exhausted.iter().any(|id|id==c.id))
        .min_by(|a,b|a.2.total_cmp(&b.2).then(a.1.score.unwrap().objective.total_cmp(&b.1.score.unwrap().objective)).then(a.0.cmp(&b.0)));
    let (exploration_parent,exploration_band_miss_db)=if let Some((_,c,miss))=representative {
        if !beam.iter().any(|id|id==c.id) {beam.truncate(policy.beam_width-1);beam.push(c.id.into());}
        (Some(c.id.into()),Some(miss))
    } else {(None,None)};
    if beam.first()!=global_winner.as_ref() || beam.len()>policy.beam_width {return Err("Parent policy changed global winner or beam bound".into());}
    Ok(Selection{revision:REVISION.into(),parent_revision:PARENT_REVISION.into(),catalogue_revision:CATALOGUE_REVISION.into(),catalogue_families:policy.catalogue_families.clone(),beam,global_winner,exploration_parent,exploration_band:policy.band_id.clone(),exploration_band_miss_db,balanced_parent:None,high_band_parent:None,sampled_worst_excess_db:None})
}
pub(super) fn activation(policy:&Policy, round:u32, budget_revision:u64, parent_id:&str)->Value {
    json!({"kind":"execution_policy_activation","schema":ACTIVATION,"policy":policy,"activated_at_round":round,"round":round,"parent_id":parent_id,
        "budget_revision":budget_revision,"command_and_score_unchanged":true,"source":"explicit_operator_activation"})
}
pub(super) fn retained(decisions:&[Value])->Result<Option<Value>> {
    let rows=decisions.iter().filter(|v|v["kind"]=="execution_policy_activation").collect::<Vec<_>>();
    if rows.len()>1 {return Err("Multiple parent policy activations are ambiguous".into());}
    match rows.first() {
        None=>Ok(None),
        Some(row) if row["schema"]==ACTIVATION && [REVISION,TOPOLOGY_REVISION,COUPLED_REVISION].iter().any(|r|row["policy"]["revision"]==*r) && row["command_and_score_unchanged"]==true => Ok(Some((*row).clone())),
        _=>Err("Unsupported retained parent policy".into()),
    }
}
/// The marker extends a campaign binding, never the saved model selection.
/// Legacy executors compare the full JSON and therefore reject continuation.
pub(super) fn verify_binding(saved:&Value, configured:&Value, receipt:Option<&Value>)->Result<()> {
    let mut base=saved.clone();let marker=base.as_object_mut().ok_or("Provider binding is not an object")?.remove("execution_policy");
    if &base!=configured {return Err("Frozen discovery service provider changed; continuation refused".into());}
    if marker.as_ref()!=receipt {return Err("Execution-policy binding and durable activation disagree; explicit activation recovery required".into());}
    if let Some(row)=receipt {retained(std::slice::from_ref(row))?;}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_ado::scoring::{Target,score};
    fn objective()->Objective {Objective{targets:vec![Target{id:"low".into(),frequency_hz:100,threshold_db:-10.},Target{id:"high".into(),frequency_hz:500,threshold_db:-10.}],sample_tolerance_hz:0,min_improvement_db:0.1}}
    fn bands()->Value {json!([{"id":"low","start_hz":100,"stop_hz":200},{"id":"high","start_hz":400,"stop_hz":500}])}
    #[test] fn coupled_policy_is_explicit_exact_and_preserves_four_parent_selection() {
        let o=objective();let old=Policy::admit_topology(&o,&bands(),4).unwrap();
        let p=Policy::admit_coupled(&o,&bands(),4).unwrap();p.validate(&o,&bands(),4).unwrap();
        assert!(p.coupled()&&p.topology());assert!(!old.coupled());
        assert_eq!(p.target_ids,old.target_ids);assert_eq!(p.high_target_ids,old.high_target_ids);
        assert_eq!(p.parent_revision,old.parent_revision);assert_eq!(p.beam_width,4);
        assert!(Policy::admit_coupled(&o,&bands(),3).is_err());
        let mut wrong=p.clone();wrong.catalogue_revision=old.catalogue_revision;assert!(wrong.validate(&o,&bands(),4).is_err());
        let marker=activation(&p,0,0,"c000000");assert_eq!(retained(&[marker.clone()]).unwrap(),Some(marker));
    }
    #[test] fn topology_keeps_global_and_distinct_minimax_band_specialists_without_reweighting() {
        let o=Objective{targets:vec![Target{id:"l1".into(),frequency_hz:100,threshold_db:-10.},Target{id:"l2".into(),frequency_hz:200,threshold_db:-10.},Target{id:"h1".into(),frequency_hz:400,threshold_db:-10.},Target{id:"h2".into(),frequency_hz:500,threshold_db:-10.}],sample_tolerance_hz:0,min_improvement_db:0.1};
        let p=Policy::admit_topology(&o,&bands(),4).unwrap();
        // Sum winner is A (6); B minimizes the worst sample (2), C/D each
        // minimize a band's worst sample. All numbers are software fixtures.
        let rows=[[5.,0.,0.5,0.5],[2.,2.,2.,2.],[0.5,0.5,6.,6.],[6.,6.,0.,0.]];
        let scores=rows.map(|r|score(&[100,200,400,500].into_iter().zip(r).map(|(f,excess)|(f,excess-10.)).collect::<Vec<_>>(),&o).unwrap());
        let ids=["a","b","c","d"];
        let measured=ids.iter().zip(&scores).map(|(id,s)|Measured{id,mask:id,status:"evaluated",score:Some(s)}).collect::<Vec<_>>();
        let original=serde_json::to_value(&scores).unwrap();
        let selected=select(&p,&o,&measured,&[]).unwrap();
        assert_eq!(selected.beam,vec!["a","b","c","d"]);
        assert_eq!(selected.global_winner.as_deref(),Some("a"));assert_eq!(selected.balanced_parent.as_deref(),Some("b"));
        assert_eq!(selected.exploration_parent.as_deref(),Some("c"));
        assert_eq!(selected.high_band_parent.as_deref(),Some("d"));
        assert_eq!(selected.sampled_worst_excess_db,Some([2.,0.5,0.]));
        assert_eq!(selected.exploration_band_miss_db,Some(1.)); // historical field remains a sum
        assert_eq!(serde_json::to_value(&scores).unwrap(),original);
        assert_ne!(select(&p,&o,&measured,&["c".into()]).unwrap().exploration_parent.as_deref(),Some("c"));
        assert!(Policy::admit_topology(&o,&bands(),3).is_err());
        let marker=activation(&p,0,0,"c000000");let retained_rows:Vec<Value>=serde_json::from_str(&serde_json::to_string(&vec![marker.clone()]).unwrap()).unwrap();
        assert_eq!(retained(&retained_rows).unwrap(),Some(marker));
        let mut changed=p.clone();changed.high_target_ids.clear();assert!(changed.validate(&o,&bands(),4).is_err());
    }
    #[test] fn reserves_only_one_unique_slot_and_keeps_scalar_winner() {
        let o=objective();let p=Policy::admit(&o,&bands(),4).unwrap();
        let scores=[(-1.,-10.),(-2.,-8.),(-3.,-6.),(-4.,-4.),(-8.,0.)].map(|(a,b)|score(&[(100,a),(500,b)],&o).unwrap());
        let ids=["a","b","c","d","e"];let cs=ids.iter().zip(&scores).map(|(id,s)|Measured{id,mask:id,status:"evaluated",score:Some(s)}).collect::<Vec<_>>();
        let result=select(&p,&o,&cs,&[]).unwrap();assert_eq!(result.beam,vec!["a","b","c","e"]);assert_eq!(result.exploration_parent.as_deref(),Some("e"));
        let exhausted=select(&p,&o,&cs,&["e".into()]).unwrap();assert_eq!(exhausted.beam,vec!["a","b","c","d"]);
        let p2=Policy::admit(&o,&bands(),2).unwrap();assert_eq!(select(&p2,&o,&cs,&[]).unwrap().beam,vec!["a","e"]);
        assert!(Policy::admit(&o,&bands(),1).is_err());
    }
    #[test] fn refuses_missing_overlapping_or_unbound_bands_and_scores() {
        let o=objective();assert!(Policy::admit(&o,&json!([]),4).is_err());
        assert!(Policy::admit(&o,&json!([{"id":"a","start_hz":100,"stop_hz":500},{"id":"b","start_hz":400,"stop_hz":600}]),4).is_err());
        let p=Policy::admit(&o,&bands(),4).unwrap();let mut bad=score(&[(100,-1.),(500,-10.)],&o).unwrap();bad.targets[0].miss_db=0.;
        assert!(select(&p,&o,&[Measured{id:"a",mask:"a",status:"evaluated",score:Some(&bad)}],&[]).is_err());
    }
    #[test] fn activation_is_explicit_durable_and_legacy_execution_refuses_marker() {
        let p=Policy::admit(&objective(),&bands(),4).unwrap();let row=activation(&p,42,99,"c000000");
        let configured=json!({"schema":"metaclaw.ado-model-service-binding/1","selection":{"provider":"ollama","model":"fixture"},"context_tokens":8192,"output_tokens":200});
        let mut saved=configured.clone();saved["execution_policy"]=row.clone();
        assert_ne!(saved,configured); // older executors' exact equality must refuse
        assert_eq!(saved["selection"],configured["selection"]);
        verify_binding(&saved,&configured,Some(&row)).unwrap();
        assert!(verify_binding(&saved,&configured,None).is_err()); // interrupted activation remains closed
        assert!(verify_binding(&configured,&configured,Some(&row)).is_err());
        let serialized=serde_json::to_string(&vec![row.clone()]).unwrap();
        let reopened:Vec<Value>=serde_json::from_str(&serialized).unwrap();assert_eq!(retained(&reopened).unwrap(),Some(row.clone()));
        assert!(retained(&[row.clone(),row]).is_err());
        assert_eq!(retained(&[]).unwrap(),None);verify_binding(&configured,&configured,None).unwrap();
    }
    #[test] #[ignore="Read-only frozen retained run and command are required"]
    fn retained_real_lower_band_parent_survives_without_changing_any_score() {
        let run:Value=serde_json::from_slice(&std::fs::read(std::env::var_os("PARENT_POLICY_RUN").unwrap()).unwrap()).unwrap();
        let request:Value=serde_json::from_slice(&std::fs::read(std::env::var_os("PARENT_POLICY_REQUEST").unwrap()).unwrap()).unwrap();
        let command=&request["command"];let o:Objective=serde_json::from_value(command["objective"].clone()).unwrap();
        let p=Policy::admit(&o,&command["input"]["scene"]["targets"],command["search"]["beam_width"].as_u64().unwrap() as usize).unwrap();
        let rows=run["candidates"].as_array().unwrap();
        let scores=rows.iter().map(|r|r["score"].is_object().then(||serde_json::from_value::<Score>(r["score"].clone()).unwrap())).collect::<Vec<_>>();
        let cs=rows.iter().zip(&scores).map(|(r,s)|Measured{id:r["id"].as_str().unwrap(),mask:r["mask_key"].as_str().unwrap(),status:r["status"].as_str().unwrap(),score:s.as_ref()}).collect::<Vec<_>>();
        let before=serde_json::to_value(&scores).unwrap();let result=select(&p,&o,&cs,&serde_json::from_value::<Vec<String>>(run["exhausted"].clone()).unwrap()).unwrap();
        assert_eq!(result.global_winner.as_deref(),Some("c000042"));assert_eq!(result.exploration_parent.as_deref(),Some("c000028"));
        assert_eq!(result.beam,vec!["c000042","c000045","c000050","c000028"]);assert_eq!(serde_json::to_value(&scores).unwrap(),before);
        println!("PARENT_POLICY_RETAINED={}",serde_json::to_string(&result).unwrap());
    }
}
