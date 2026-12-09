//! Bounded, exact scene evidence and geometry-balanced prompt presentation.
//! This module neither predicts RF changes nor selects the next native edit.
use metaclaw_ado::{scoring::{Objective, Score}, selection::Experiment};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct RfFeedback {
    pub native_run_id: String,
    pub reference_ohm: f64,
    pub rows: Vec<RfRow>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct RfRow {
    pub frequency_hz: u64,
    pub s11: [f64; 2],
    pub impedance_ohm: [f64; 2],
}
/// Prompt display only. Native values and scoring never use this rounding.
/// Scientific notation avoids overflow/underflow in decimal scaling arithmetic.
pub(super) fn display_number(value: f64) -> Result<f64> {
    if !value.is_finite() { return Err("Nonfinite prompt measurement".into()); }
    format!("{value:.5e}").parse().map_err(|_| "Prompt display number invalid".into())
}

/// The catalogue summary repeats family, face and regions already in the menu.
/// Preserve its actual added/removed tile counts without repeating those labels.
pub(super) fn edit_summary(experiment: &Experiment, maximum: usize) -> String {
    let full=experiment.summary.split(", regions ").next().unwrap_or(&experiment.summary);
    let text=full.split_once(": ").map_or(full,|(_,counts)|counts);
    text.chars().take(maximum).collect()
}

/// Every target, threshold and complex component is represented. Six significant
/// digits are explicit prompt presentation; exact native/journal values remain.
pub(super) fn measured_feedback(score: &Score, rf: &RfFeedback) -> Result<Value> {
    if score.targets.len() != rf.rows.len() || score.targets.is_empty() {
        return Err("Prompt RF and target rosters differ".into());
    }
    let rows = score.targets.iter().zip(&rf.rows).map(|(target, row)| {
        if target.sample_hz != row.frequency_hz {
            return Err("Prompt RF frequency differs from scored sample".into());
        }
        Ok(json!([target.id, target.frequency_hz, target.sample_hz, display_number(target.s11_db)?,
            target.threshold_db, display_number(row.s11[0])?, display_number(row.s11[1])?,
            display_number(row.impedance_ohm[0])?, display_number(row.impedance_ohm[1])?]))
    }).collect::<Result<Vec<_>>>()?;
    Ok(json!({"objective":score.objective,"all_met":score.all_met,"sample_count":score.sample_count,
        "native_run_id":rf.native_run_id,"reference_ohm":rf.reference_ohm,
        "columns":["target_id","target_hz","sample_hz","S11_dB","threshold_dB","S11_re","S11_im","Z_re_ohm","Z_im_ohm"],"rows":rows}))
}

/// Derived only from explicitly declared, nonoverlapping scene target bands.
/// This does not add objective weights or infer behavior between samples.
pub(super) fn band_feedback(score: &Score, declared: &Value) -> Option<Value> {
    let bands=declared.as_array()?;
    let mut groups=vec![];
    let mut membership=vec![0usize;score.targets.len()];
    for band in bands {
        let id=band["id"].as_str()?;
        let start=band["start_hz"].as_u64()?;let stop=band["stop_hz"].as_u64()?;
        if start>stop {return None;}
        let mut count=0usize;let mut unmet=0usize;let mut worst=0f64;
        for (i,target) in score.targets.iter().enumerate() {
            if (start..=stop).contains(&target.frequency_hz) {
                membership[i]+=1;count+=1;
                let excess=target.s11_db-target.threshold_db;
                if excess>0. {unmet+=1;worst=worst.max(excess);}
            }
        }
        groups.push(json!([id,count,unmet,display_number(worst).ok()?]));
    }
    if membership.iter().any(|count|*count!=1) {return None;}
    Some(json!({"columns":["declared_band","sampled_targets","unmet_targets","worst_excess_dB"],"rows":groups,
        "scope":"sampled targets only; original sum-excess objective unchanged"}))
}

/// Recent means candidate evaluation order, never lexical experiment-ID order.
/// Complete trials/rejections stay in the durable record; only prompt context
/// is bounded. Null delta explicitly means no measured score is available.
pub(super) fn tried_summary<'a>(parent_score: f64, trials: impl Iterator<Item = (&'a str, &'a str, Option<f64>)>) -> Value {
    let mut recent = VecDeque::new();
    let (mut attempted, mut measured) = (0usize, 0usize);
    for (id, experiment, score) in trials {
        attempted += 1;
        if score.is_some() { measured += 1; }
        if recent.len() == 4 { recent.pop_front(); }
        recent.push_back(json!([id, experiment, score.map(|value| value-parent_score)]));
    }
    json!({"attempted_count":attempted,"measured_count":measured,"omitted_count":attempted-recent.len(),
        "columns":["candidate_id","experiment_id","delta_objective"],"recent":recent,
        "meaning":"last four in evaluation order; negative delta improves; null is unmeasured; complete trials/rejections remain in journal"})
}
/// Measured outcomes at the same parent. Positive delta is worse; failed or
/// pending designs remain explicit nulls. Display rounding never drives search.
pub(super) fn recent_band_outcomes<'a>(parent:&Score,declared:&Value,trials:impl Iterator<Item=(&'a str,Option<&'a Score>)>)->Result<Value> {
    let bands=declared.as_array().filter(|v|v.len()==2).ok_or("Topology feedback needs two declared bands")?;
    let worst=|score:&Score,band:&Value|->Result<f64>{
        let start=band["start_hz"].as_u64().ok_or("Band start absent")?;
        let stop=band["stop_hz"].as_u64().ok_or("Band stop absent")?;
        let values=score.targets.iter().filter(|t|(start..=stop).contains(&t.frequency_hz)).map(|t|t.miss_db).collect::<Vec<_>>();
        if values.is_empty()||values.iter().any(|n|!n.is_finite()){return Err("Band has no valid measured samples".into());}
        Ok(values.into_iter().fold(0.,f64::max))
    };
    let baseline=[worst(parent,&bands[0])?,worst(parent,&bands[1])?];
    let mut recent=VecDeque::new();let mut count=0;
    for (id,score) in trials {
        count+=1;if recent.len()==4{recent.pop_front();}
        let values=score.map(|s|->Result<Value>{let a=worst(s,&bands[0])?;let b=worst(s,&bands[1])?;
            Ok(json!([display_number(a)?,display_number(b)?,display_number(a-baseline[0])?,display_number(b-baseline[1])?]))}).transpose()?;
        recent.push_back(json!([id,values]));
    }
    Ok(json!({"bands":[bands[0]["id"],bands[1]["id"]],"columns":["candidate","worst_excess_db_and_delta_from_parent"],
        "values_order":["band0","band1","delta0","delta1"],"rows":recent,"omitted":count-recent.len(),"null":"unmeasured"}))
}
pub(super) fn rf(result: &Value, objective: &Objective) -> Result<RfFeedback> {
    let frequencies = result["frequencies_hz"]
        .as_array()
        .ok_or("RF frequencies absent")?;
    let pair = |key: &str, i: usize| -> Result<[f64; 2]> {
        let values = result[key]
            .as_array()
            .filter(|r| r.len() == frequencies.len())
            .ok_or("RF feedback roster differs")?;
        let p: [f64; 2] =
            serde_json::from_value(values[i].clone()).map_err(|_| "RF pair invalid")?;
        if p.iter().any(|v| !v.is_finite()) {
            return Err("RF pair nonfinite".into());
        }
        Ok(p)
    };
    let mut rows = vec![];
    for target in &objective.targets {
        let (i, hz) = frequencies
            .iter()
            .enumerate()
            .filter_map(|(i, f)| {
                f.as_f64()
                    .filter(|f| f.is_finite() && *f >= 1. && f.fract() == 0.)
                    .map(|f| (i, f as u64))
            })
            .min_by_key(|(_, hz)| (hz.abs_diff(target.frequency_hz), *hz))
            .filter(|(_, hz)| hz.abs_diff(target.frequency_hz) <= objective.sample_tolerance_hz)
            .ok_or("Admitted target RF feedback missing")?;
        rows.push(RfRow {
            frequency_hz: hz,
            s11: pair("s11", i)?,
            impedance_ohm: pair("impedance_ohm", i)?,
        });
    }
    Ok(RfFeedback {
        native_run_id: result["native_run_id"]
            .as_str()
            .ok_or("RF native identity absent")?
            .into(),
        reference_ohm: result["reference_ohm"]
            .as_f64()
            .filter(|v| v.is_finite() && *v > 0.)
            .ok_or("RF reference impedance invalid")?,
        rows,
    })
}

pub(super) fn topology(ids: &[String]) -> Result<Value> {
    let faces = ["top", "front", "back", "left", "right"];
    let mut maps = BTreeMap::from(faces.map(|f| (f, [[b'.'; 10]; 10])));
    let mut seen = BTreeSet::new();
    for id in ids {
        let parts: Vec<_> = id.split(':').collect();
        if parts.len() != 3 || !seen.insert(id) {
            return Err("Invalid parent topology ID".into());
        }
        let u: usize = parts[1].parse().map_err(|_| "Invalid topology u")?;
        let v: usize = parts[2].parse().map_err(|_| "Invalid topology v")?;
        if u >= 10 || v >= 10 {
            return Err("Parent topology outside canonical grid".into());
        }
        maps.get_mut(parts[0]).ok_or("Invalid topology face")?[v][u] = b'#';
    }
    let maps = maps
        .into_iter()
        .map(|(face, rows)| {
            (
                face,
                rows.map(|r| String::from_utf8(r.to_vec()).expect("ASCII map")),
            )
        })
        .collect::<BTreeMap<_, _>>();
    Ok(
        json!({"tile_pitch_mm":0.5,"shell_size_mm":5,"pcb_size_mm":20,
        "encoding":"face:u:v; row index v=0..9, character index u=0..9; # selected, . absent",
        "fixed_signal_tiles":["front:4:1","front:5:1"],
        "fixed_geometry":"signal pads, return and finite PCB ground remain present; rows show editable tiles only",
        "selected_tiles":ids.len(),"faces":maps}),
    )
}

fn features(e: &Experiment) -> Vec<String> {
    let parts: Vec<_> = e.experiment_id.split(':').collect();
    let mut f = vec![format!("family:{}", parts[0])];
    if let Some(face) = parts.get(1) {
        f.push(format!("face:{face}"));
    }
    if let Some(axis) = parts
        .get(2)
        .and_then(|s| s.chars().next())
        .filter(|c| matches!(c, 'u' | 'v'))
    {
        f.push(format!("axis:{axis}"));
    }
    if let Some(n) = parts.last().and_then(|s| s.parse::<usize>().ok()) {
        f.push(format!(
            "length:{}",
            if n <= 2 {
                "short"
            } else if n <= 4 {
                "medium"
            } else {
                "long"
            }
        ));
    }
    f.extend(e.region_ids.iter().map(|r| format!("region:{r}")));
    f
}

/// Four deterministic structural lanes. The block offset prevents the four
/// parent slots from being permanently paired with one edit family. This is
/// exploration coverage, not an RF ranking; an empty lane falls back explicitly.
pub(super) fn topology_lane(legal:&[Experiment],round:u32)->(Vec<Experiment>,Value) {
    let index=((round/4+round%4)%4) as usize;
    let name=["removal","reroute","absolute_path","all_edits"][index];
    let selected=legal.iter().filter(|e|match index {
        0=>matches!(e.diversity_class.as_str(),"remove_run"|"remove_strip"),
        1=>e.diversity_class=="reroute_run",
        2=>matches!(e.diversity_class.as_str(),"replace_path"|"replace_dual_path"),
        _=>true,
    }).cloned().collect::<Vec<_>>();
    let fallback=selected.is_empty();
    let eligible=if fallback{legal.to_vec()}else{selected};
    let receipt=json!({"revision":"dual_wifi_topology/1","lane":name,
        "rotation":"(round / 4 + round % 4) % 4","legal_count":legal.len(),
        "eligible_count":eligible.len(),"outside_lane":legal.len()-eligible.len(),
        "empty_lane_fallback":fallback,"meaning":"structural exploration coverage, no predicted RF improvement"});
    (eligible,receipt)
}
/// Coupled policy has its own lanes; old topology lane receipts are unchanged.
pub(super) fn coupled_lane(legal:&[Experiment],round:u32)->(Vec<Experiment>,Value) {
    let index=((round/4+round%4)%4) as usize;
    let name=["removal","passive_coupling","active_path","all_edits"][index];
    let selected=legal.iter().filter(|e|match index {
        0=>matches!(e.diversity_class.as_str(),"remove_run"|"remove_strip"|"remove_passive"),
        1=>matches!(e.diversity_class.as_str(),"add_passive"|"tune_passive"),
        2=>matches!(e.diversity_class.as_str(),"reroute_run"|"replace_path"|"replace_dual_path"),
        _=>true,
    }).cloned().collect::<Vec<_>>();
    let fallback=selected.is_empty();let eligible=if fallback{legal.to_vec()}else{selected};
    let receipt=json!({"revision":super::parent_policy::COUPLED_REVISION,"lane":name,
        "rotation":"(round / 4 + round % 4) % 4","legal_count":legal.len(),"eligible_count":eligible.len(),
        "outside_lane":legal.len()-eligible.len(),"empty_lane_fallback":fallback,
        "meaning":"structural exploration coverage, no predicted RF improvement"});
    (eligible,receipt)
}
/// Greedy feature coverage, with seed/round rotation only for ties/presentation.
/// Scores are geometry diversity, never a fabricated field or RF sensitivity.
pub(super) fn shortlist(
    legal: &[Experiment],
    maximum: usize,
    seed: u64,
) -> (Vec<Experiment>, usize) {
    let count = maximum.min(legal.len());
    if count == 0 {
        return (vec![], legal.len());
    }
    let mut ordered: Vec<_> = legal.iter().collect();
    ordered.sort_by(|a, b| a.experiment_id.cmp(&b.experiment_id));
    let rotation = seed as usize % ordered.len();
    ordered.rotate_left(rotation);
    let signatures: Vec<_> = ordered.iter().map(|e| features(e)).collect();
    let mut visits: BTreeMap<&str, usize> = BTreeMap::new();
    let mut picked = BTreeSet::new();
    let mut result = vec![];
    while result.len() < count {
        let i = (0..ordered.len())
            .filter(|i| !picked.contains(i))
            .min_by_key(|&i| {
                let score: usize = signatures[i]
                    .iter()
                    .map(|f| {
                        let weight = if f.starts_with("family:") || f.starts_with("face:") {
                            4
                        } else {
                            2
                        };
                        weight * visits.get(f.as_str()).copied().unwrap_or(0)
                    })
                    .sum();
                (score, i)
            })
            .expect("unselected legal item");
        picked.insert(i);
        for f in &signatures[i] {
            *visits.entry(f).or_default() += 1;
        }
        result.push(ordered[i].clone());
    }
    // Prevent identical first-item presentation at every parent while keeping
    // the exact legal menu and deterministic seed visible in the prompt receipt.
    result.rotate_left((seed / 7) as usize % count);
    (result, legal.len() - count)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn band_feedback_keeps_exact_threshold_decisions_and_refuses_ambiguous_groups() {
        use metaclaw_ado::scoring::{Target, score};
        let objective=Objective{targets:[100u64,200,500].iter().enumerate().map(|(i,&hz)|Target{
            id:format!("t{i}"),frequency_hz:hz,threshold_db:-10.}).collect(),sample_tolerance_hz:0,min_improvement_db:0.1};
        let measured=score(&[(100,-9.9999999),(200,-11.),(500,-12.)],&objective).unwrap();
        let before=measured.clone();
        let bands=json!([{"id":"low","start_hz":100,"stop_hz":200},{"id":"high","start_hz":500,"stop_hz":500}]);
        let shown=band_feedback(&measured,&bands).unwrap();
        assert_eq!(display_number(measured.targets[0].s11_db).unwrap(),-10.);
        assert_eq!(shown["rows"][0][1],2);assert_eq!(shown["rows"][0][2],1);
        assert!(shown["rows"][0][3].as_f64().unwrap()>0.);
        assert_eq!(shown["rows"][1],json!(["high",1,0,0.]));
        assert_eq!(measured,before);assert!(!measured.all_met);
        assert!(band_feedback(&measured,&json!([bands[0].clone()])).is_none());
        assert!(band_feedback(&measured,&json!([bands[0].clone(),{"id":"overlap","start_hz":200,"stop_hz":500}])).is_none());
    }
    #[test]
    fn displayed_numbers_are_bounded_six_digit_presentations_only() {
        for value in [0.,-0.,-9.9999999,1.23456789,1e-300,1e300,f64::MIN_POSITIVE] {
            let shown=display_number(value).unwrap();
            assert!(shown.is_finite());
            assert!((shown-value).abs()<=value.abs()*0.0000051+f64::MIN_POSITIVE);
        }
        assert!(display_number(f64::NAN).is_err());assert!(display_number(f64::INFINITY).is_err());
        assert_eq!(display_number(-9.9999999).unwrap(),-10.); // display is never a passing score
    }
    #[test]
    fn exact_topology_is_bounded_and_preserves_tiles() {
        let t = topology(&["front:3:1".into(), "top:9:9".into()]).unwrap();
        assert_eq!(t["faces"]["front"][1], "...#......");
        assert_eq!(t["faces"]["top"][9], ".........#");
        assert_eq!(t["selected_tiles"], 2);
        assert!(topology(&["front:10:1".into()]).is_err());
    }
    #[test]
    fn history_summary_retains_recent_evaluation_order_and_bounds_long_campaigns() {
        let trials = (0..1024).map(|i| (format!("c{i:06}"), format!("experiment-{:04}", 1023-i), if i == 1023 { None } else { Some(i as f64) })).collect::<Vec<_>>();
        let summary = tried_summary(100., trials.iter().map(|(candidate, experiment, score)| (candidate.as_str(), experiment.as_str(), *score)));
        assert_eq!(summary["attempted_count"], 1024);
        assert_eq!(summary["measured_count"], 1023);
        assert_eq!(summary["omitted_count"], 1020);
        assert_eq!(summary["recent"].as_array().unwrap().len(), 4);
        assert_eq!(summary["recent"][0], json!(["c001020","experiment-0003",920.]));
        assert_eq!(summary["recent"][3], json!(["c001023","experiment-0000",null]));
        assert!(serde_json::to_vec(&summary).unwrap().len() < 600);
    }
    #[test]
    fn menu_covers_faces_lengths_and_orientations_with_reproducible_rotation() {
        let mut legal = vec![];
        for face in ["front", "left", "top"] {
            for axis in ["u", "v"] {
                for n in 1..=6 {
                    let id = format!("add_run:{face}:{axis}1:v2:{n}");
                    legal.push(Experiment {
                        experiment_id: id.clone(),
                        diversity_class: "add_run".into(),
                        summary: id.clone(),
                        mask_key: id,
                        region_ids: vec![format!("{face}_q00")],
                        heuristic_rank: None,
                        influence: Some("unknown".into()),
                    });
                }
            }
        }
        let (a, omitted) = shortlist(&legal, 12, 42);
        assert_eq!(a, shortlist(&legal, 12, 42).0);
        assert_eq!(omitted, 24);
        assert_ne!(a, shortlist(&legal, 12, 43).0);
        let cover = a.iter().flat_map(features).collect::<BTreeSet<_>>();
        for feature in [
            "face:front",
            "face:left",
            "face:top",
            "axis:u",
            "axis:v",
            "length:short",
            "length:medium",
            "length:long",
        ] {
            assert!(cover.contains(feature), "missing {feature}");
        }
        assert_eq!(
            a.iter()
                .map(|e| &e.experiment_id)
                .collect::<BTreeSet<_>>()
                .len(),
            12
        );
        assert!(a.iter().all(|e| legal.contains(e)));
    }
    #[test]
    fn coupled_lanes_rotate_without_crowding_out_removal_and_active_paths() {
        let legal=["add_run","remove_passive","tune_passive","add_passive","reroute_run","replace_path"].map(|family|Experiment{
            experiment_id:family.into(),diversity_class:family.into(),summary:family.into(),mask_key:family.into(),
            region_ids:vec!["front_q00".into()],heuristic_rank:None,influence:Some("unknown".into())});
        let mut seen=[BTreeSet::new(),BTreeSet::new(),BTreeSet::new(),BTreeSet::new()];
        for round in 0..16 {
            let (rows,receipt)=coupled_lane(&legal,round);assert!(!rows.is_empty());
            assert_eq!(receipt["revision"],"dual_wifi_coupled_topology/1");assert_eq!(receipt["empty_lane_fallback"],false);
            seen[(round%4) as usize].insert(receipt["lane"].as_str().unwrap().to_owned());
            if receipt["lane"]=="removal" {assert_eq!(rows[0].diversity_class,"remove_passive");assert_eq!(rows.len(),1);}
            if receipt["lane"]=="passive_coupling" {assert!(rows.iter().all(|e|e.diversity_class.ends_with("passive")));}
        }
        assert!(seen.iter().all(|s|s.len()==4));
        assert_eq!(coupled_lane(&legal[..1],0).1["empty_lane_fallback"],true);
    }
    #[test]
    fn topology_lanes_rotate_across_each_parent_and_fallback_is_explicit() {
        let legal=["add_run","remove_run","remove_strip","reroute_run","replace_path","replace_dual_path"].map(|family|Experiment{
            experiment_id:family.into(),diversity_class:family.into(),summary:family.into(),mask_key:family.into(),
            region_ids:vec!["front_q00".into()],heuristic_rank:None,influence:Some("unknown".into())});
        let mut per_parent=[BTreeSet::new(),BTreeSet::new(),BTreeSet::new(),BTreeSet::new()];
        for round in 0..16 {
            let (rows,receipt)=topology_lane(&legal,round);
            assert!(!rows.is_empty());assert!(rows.iter().all(|e|legal.contains(e)));
            assert_eq!(receipt["empty_lane_fallback"],false);
            per_parent[(round%4) as usize].insert(receipt["lane"].as_str().unwrap().to_owned());
            if receipt["lane"]!="all_edits" {assert!(!rows.iter().any(|e|e.diversity_class=="add_run"));}
        }
        assert!(per_parent.iter().all(|lanes|lanes.len()==4));
        let (rows,receipt)=topology_lane(&legal[..1],0);
        assert_eq!(rows,legal[..1]);assert_eq!(receipt["empty_lane_fallback"],true);
        assert_eq!(receipt["outside_lane"],0);
    }
    #[test]
    fn topology_recent_band_outcomes_preserve_worsening_and_unmeasured_trials() {
        use metaclaw_ado::scoring::{Target,score};
        let objective=Objective{targets:vec![Target{id:"l".into(),frequency_hz:100,threshold_db:-10.},Target{id:"h".into(),frequency_hz:500,threshold_db:-10.}],sample_tolerance_hz:0,min_improvement_db:0.1};
        let bands=json!([{"id":"low","start_hz":100,"stop_hz":100},{"id":"high","start_hz":500,"stop_hz":500}]);
        let parent=score(&[(100,-1.),(500,-6.)],&objective).unwrap();
        let edited=score(&[(100,-3.),(500,-5.)],&objective).unwrap();
        let result=recent_band_outcomes(&parent,&bands,[("measured",Some(&edited)),("failed",None)].into_iter()).unwrap();
        assert_eq!(result["rows"],json!([["measured",[7.,5.,-2.,1.]],["failed",null]]));
        assert_eq!(parent.objective,13.);assert_eq!(edited.objective,12.);
        assert!(recent_band_outcomes(&parent,&json!([]),std::iter::empty()).is_err());
    }
}
