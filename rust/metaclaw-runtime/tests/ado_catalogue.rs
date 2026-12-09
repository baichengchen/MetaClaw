use metaclaw_runtime::ado_service::catalogue::{Catalogue, Limits, experiments};
use metaclaw_studio::antenna_presets::{METAMATERIAL, seed};
use serde_json::{Value, json};
fn input() -> Value {
    seed(METAMATERIAL).unwrap().request().unwrap()
}
fn open_top_input() -> Value {
    let mut v = input();
    v["scene"]["provenance"]["support_model"] = json!("four_wall_open_top");
    v["scene"]["conductors"]
        .as_array_mut()
        .unwrap()
        .retain(|r| !r["id"].as_str().unwrap().starts_with("top:"));
    v
}
fn topology_limits()->Limits {
    Limits{max_run:10,families:metaclaw_runtime::ado_service::catalogue::TOPOLOGY_FAMILIES.map(str::to_owned).to_vec(),..Limits::default()}
}
fn coupled_limits()->Limits {
    Limits{max_run:10,families:metaclaw_runtime::ado_service::catalogue::COUPLED_FAMILIES.map(str::to_owned).to_vec(),..Limits::default()}
}
#[test]
#[ignore="Explicit offline input/output paths required; no numerical or model execution"]
fn coupled_exact_input_admission_receipt() {
    let input:Value=serde_json::from_slice(&std::fs::read(std::env::var_os("COUPLED_INPUT").unwrap()).unwrap()).unwrap();
    let ids:Vec<String>=serde_json::from_value(input["candidate"]["conductor_ids"].clone()).unwrap();
    let cat=Catalogue::from_input(&input).unwrap();let components=cat.coupled_components(&ids).unwrap();
    let catalogue=cat.build_coupled(&ids,&coupled_limits()).unwrap();
    let report=json!({"schema":"metaclaw.coupled-topology-offline-admission/1","input":input,"components":components,
        "policy_revision":"dual_wifi_coupled_topology/1","catalogue_version":catalogue["version"],
        "legal_edit_count":catalogue["items"].as_array().unwrap().len(),"limits":catalogue["limits"],
        "numerical_execution":false,"model_execution":false,"qualification":"not performed"});
    let path=std::env::var_os("COUPLED_REPORT").unwrap();
    let mut file=std::fs::OpenOptions::new().write(true).create_new(true).open(path).unwrap();
    std::io::Write::write_all(&mut file,&serde_json::to_vec_pretty(&report).unwrap()).unwrap();file.sync_all().unwrap();
}
#[test]
fn coupled_templates_admit_passive_roles_and_refuse_unplanned_contacts() {
    let cat=Catalogue::from_input(&open_top_input()).unwrap();
    let strip=vec!["back:2:5".into(),"back:3:5".into(),"back:4:5".into()];
    let parts=cat.coupled_components(&strip).unwrap();
    assert_eq!(parts["active"]["selected_tile_ids"],json!([])); // fixed pad is sufficient
    assert_eq!(parts["passive"].as_array().unwrap().len(),1);
    assert!(cat.build_topology(&strip,&topology_limits()).is_err());
    for invalid in [vec!["back:2:5".into()],vec!["front:6:2".into()],
        vec!["front:4:1".into()],vec!["top:1:1".into()]] {assert!(cat.coupled_components(&invalid).is_err());}
    let mut touching=strip.clone();touching.extend(["back:5:6".into(),"back:6:6".into(),"back:7:6".into()]);
    assert!(cat.coupled_components(&touching).unwrap_err().contains("point-only"));
    let mut too_many=strip.clone();too_many.extend(["right:2:5","right:3:5","right:4:5","left:2:5","left:3:5","left:4:5"].map(str::to_owned));
    assert!(cat.coupled_components(&too_many).unwrap_err().contains("At most two"));
    let ring=(2..5).flat_map(|u|(4..7).filter_map(move |v|(u==2||u==4||v==4||v==6).then(||format!("back:{u}:{v}")))).collect::<Vec<_>>();
    assert_eq!(cat.coupled_components(&ring).unwrap()["passive"][0]["shape"],"closed ring");
    assert!(Catalogue::from_input(&input()).unwrap().coupled_components(&[]).is_err());
}
#[test]
fn coupled_complete_menu_preserves_roles_and_has_removal_tuning_and_gapped_helices() {
    let cat=Catalogue::from_input(&open_top_input()).unwrap();
    let parent=vec!["front:6:1".into(),"back:2:5".into(),"back:3:5".into(),"back:4:5".into()];
    let old=cat.build_topology(&["front:6:1".into()],&topology_limits()).unwrap();
    let menu=cat.build_coupled(&parent,&coupled_limits()).unwrap();
    assert_eq!(menu["version"],metaclaw_runtime::ado_service::catalogue::COUPLED_VERSION);
    assert_eq!(menu["parent"]["all_selected_connected_to_feed"],false);
    let rows=menu["items"].as_array().unwrap();assert!(rows.len()<4096);
    let families=rows.iter().map(|r|r["family"].as_str().unwrap()).collect::<std::collections::BTreeSet<_>>();
    for f in ["remove_passive","tune_passive","add_passive","remove_run","replace_path"] {assert!(families.contains(f),"{f}");}
    for row in rows {
        let result:Vec<String>=serde_json::from_value(row["result_tile_ids"].clone()).unwrap();
        assert_eq!(cat.coupled_components(&result).unwrap(),row["components"]);
        let mut applied=parent.iter().cloned().collect::<std::collections::BTreeSet<_>>();
        for id in row["remove_tile_ids"].as_array().unwrap(){assert!(applied.remove(id.as_str().unwrap()));}
        for id in row["add_tile_ids"].as_array().unwrap(){assert!(applied.insert(id.as_str().unwrap().into()));}
        assert_eq!(applied.into_iter().collect::<Vec<_>>(),result);
    }
    let empty=cat.build_coupled(&[],&coupled_limits()).unwrap();
    for turns in [2,3] {
        let template=format!("helix:{turns}:gap1");
        let row=empty["items"].as_array().unwrap().iter().find(|r|r["family"]=="add_passive" && r["components"]["passive"][0]["template"]==template).unwrap();
        assert_eq!(row["components"]["active"]["selected_tile_ids"],json!([]));
        assert_eq!(row["components"]["passive"].as_array().unwrap().len(),1);
    }
    metaclaw_ado::selection::validate(&experiments(&menu).unwrap(),4096,None).unwrap();
    assert_eq!(old,cat.build_topology(&["front:6:1".into()],&topology_limits()).unwrap());
    let mut limits=coupled_limits();limits.max_items=1;
    assert!(cat.build_coupled(&parent,&limits).unwrap_err().contains("never truncated"));
}
#[test]
fn topology_refuses_corner_only_contacts_without_reinterpreting_legacy() {
    let cat=Catalogue::from_input(&open_top_input()).unwrap();
    let corner=vec!["front:6:2".into()];
    // This historically admitted Yee-node contact is preserved as evidence.
    assert!(cat.build(&corner,&Limits::default()).is_ok());
    assert!(cat.validate_finite_edge_connected(&corner).unwrap_err().contains("corner-only"));
    assert!(cat.build_topology(&corner,&topology_limits()).is_err());
    let repaired=vec!["front:6:1".into(),"front:6:2".into()];
    cat.validate_finite_edge_connected(&repaired).unwrap();
    assert!(cat.validate_finite_edge_connected(&["front:4:1".into()]).is_err());
    assert!(cat.validate_finite_edge_connected(&["top:5:5".into()]).is_err());
    assert!(cat.build(&repaired,&topology_limits()).is_err());
    assert!(Catalogue::from_input(&input()).unwrap().build_topology(&[],&topology_limits()).is_err());
}
#[test]
fn topology_complete_macro_menu_materializes_finite_edge_paths_and_removals() {
    let cat=Catalogue::from_input(&open_top_input()).unwrap();
    let parent=(1..9).flat_map(|v|(1..9).filter_map(move |u|{
        let id=format!("front:{u}:{v}");(!["front:4:1","front:5:1"].contains(&id.as_str())).then_some(id)
    })).collect::<Vec<_>>();
    let menu=cat.build_topology(&parent,&topology_limits()).unwrap();
    assert_eq!(menu["version"],metaclaw_runtime::ado_service::catalogue::TOPOLOGY_VERSION);
    let rows=menu["items"].as_array().unwrap();assert!(!rows.is_empty());assert!(rows.len()<=4096);
    let mut saw=[false;3];
    for row in rows {
        let result:Vec<String>=serde_json::from_value(row["result_tile_ids"].clone()).unwrap();
        cat.validate_finite_edge_connected(&result).unwrap();
        let mut applied=parent.iter().cloned().collect::<std::collections::BTreeSet<_>>();
        for id in row["remove_tile_ids"].as_array().unwrap(){assert!(applied.remove(id.as_str().unwrap()));}
        for id in row["add_tile_ids"].as_array().unwrap(){assert!(applied.insert(id.as_str().unwrap().into()));}
        assert_eq!(applied.into_iter().collect::<Vec<_>>(),result);
        assert!(!result.iter().any(|id|id.starts_with("top:")||["front:4:1","front:5:1"].contains(&id.as_str())));
        assert_eq!(cat.key(&result).unwrap(),row["mask_key"].as_str().unwrap());
        if row["family"]=="remove_strip" {saw[0]|=row["remove_tile_ids"].as_array().unwrap().len()>=8;}
        if row["family"]=="replace_path" {saw[1]|=result.iter().map(|id|id.split(':').next().unwrap()).collect::<std::collections::BTreeSet<_>>().len()>=3 && row["remove_tile_ids"].as_array().unwrap().len()>20;}
        if row["family"]=="replace_dual_path" {saw[2]=true;}
    }
    assert_eq!(saw,[true;3]);
    let list=experiments(&menu).unwrap();
    metaclaw_ado::selection::validate(&list,4096,None).unwrap();
    assert!(list.iter().all(|e|e.heuristic_rank.is_none()&&e.influence.as_deref()==Some("unknown")));
}
#[test]
#[ignore="Read-only retained command and finite-edge diagnostic seeds are required"]
fn retained_topology_seeds_are_admitted_without_relabeling_old_corner_contacts() {
    let command:Value=serde_json::from_slice(&std::fs::read(std::env::var_os("TOPOLOGY_COMMAND").unwrap()).unwrap()).unwrap();
    let input=command.get("command").unwrap_or(&command)["input"].clone();
    let root=std::path::PathBuf::from(std::env::var_os("TOPOLOGY_SEEDS").unwrap());
    let cat=Catalogue::from_input(&input).unwrap();
    for name in ["c999-edge-repair","three-face-folded-branch","dual-branch"] {
        let candidate:Value=serde_json::from_slice(&std::fs::read(root.join(format!("{name}.candidate.json"))).unwrap()).unwrap();
        let ids:Vec<String>=serde_json::from_value(candidate["conductor_ids"].clone()).unwrap();
        cat.validate_finite_edge_connected(&ids).unwrap();
        let menu=cat.build_topology(&ids,&topology_limits()).unwrap();
        let list=experiments(&menu).unwrap();metaclaw_ado::selection::validate(&list,4096,None).unwrap();
        println!("TOPOLOGY_SEED={name} tiles={} legal_edits={}",ids.len(),list.len());
        if name=="c999-edge-repair" {
            let old=ids.into_iter().filter(|id|!["front:4:6","back:5:8"].contains(&id.as_str())).collect::<Vec<_>>();
            assert_eq!(old.len(),228);assert!(cat.validate_finite_edge_connected(&old).is_err());
            // Old source mode still reads the same geometry and supplies its
            // unchanged legacy connectivity contract.
            assert!(cat.build(&old,&Limits::default()).is_ok());
        }
    }
}
#[test]
#[ignore="Actual retained mesh0/2/5 diagnostic inputs, original16 roster and repaired seed required"]
fn retained_topology_physical_edits_admit_on_original_and_refined_meshes() {
    let seed_root=std::path::PathBuf::from(std::env::var_os("TOPOLOGY_SEEDS").unwrap());
    let diagnostics=std::path::PathBuf::from(std::env::var_os("TOPOLOGY_DIAGNOSTICS").unwrap());
    let command:Value=serde_json::from_slice(&std::fs::read(std::env::var_os("TOPOLOGY_COMMAND").unwrap()).unwrap()).unwrap();
    let original=&command.get("command").unwrap_or(&command)["input"];
    let repaired:Value=serde_json::from_slice(&std::fs::read(seed_root.join("c999-edge-repair.candidate.json")).unwrap()).unwrap();
    let repaired_ids:Vec<String>=serde_json::from_value(repaired["conductor_ids"].clone()).unwrap();
    let search_input=|level:u64| {
        let diagnostic:Value=serde_json::from_slice(&std::fs::read(diagnostics.join(format!("c999-mesh{level}/INPUT.json"))).unwrap()).unwrap();
        let mut search=diagnostic.clone();
        // Explicit search-copy contract: restore the original16 frequencies and
        // observer roster, declare this mesh level, and select the repaired seed.
        // No diagnostic file, target band, axes, physical source or duration changes.
        search["scene"]["frequencies_hz"]=original["scene"]["frequencies_hz"].clone();
        search["settings"]["field_observer"]["frequencies_hz"]=original["settings"]["field_observer"]["frequencies_hz"].clone();
        search["scene"]["provenance"]["mesh_level"]=json!(level);
        search["candidate"]=repaired.clone();
        let mut restored=search.clone();restored["scene"]["frequencies_hz"]=diagnostic["scene"]["frequencies_hz"].clone();
        restored["settings"]["field_observer"]["frequencies_hz"]=diagnostic["settings"]["field_observer"]["frequencies_hz"].clone();
        restored["scene"]["provenance"]=diagnostic["scene"]["provenance"].clone();restored["candidate"]=diagnostic["candidate"].clone();
        assert_eq!(restored,diagnostic);assert_eq!(search["scene"]["frequencies_hz"].as_array().unwrap().len(),16);
        search
    };
    let cat=Catalogue::from_input(&search_input(0)).unwrap();
    let menu=cat.build_topology(&repaired_ids,&Limits{families:vec!["replace_path".into()],..topology_limits()}).unwrap();
    let edit=menu["items"].as_array().unwrap().iter().find(|row|row["diversity"]["faces"].as_u64().unwrap()>=3).unwrap();
    let ids:Vec<String>=serde_json::from_value(edit["result_tile_ids"].clone()).unwrap();
    for level in [0,2,5] {
        let mut input=search_input(level);
        let scene=input["scene"].clone();let settings=input["settings"].clone();
        for (kind,selected) in [("repaired",&repaired_ids),("materialized_path",&ids)] {
            input["candidate"]["conductor_ids"]=json!(selected);
            let cat=Catalogue::from_input(&input).unwrap();cat.validate_finite_edge_connected(selected).unwrap();
            // No repeated high-resolution enumeration: build's complete parent
            // lowerer/incidence check is exercised with an empty edit roster.
            let admitted=cat.build_topology(selected,&Limits{families:vec![],..topology_limits()}).unwrap();
            assert_eq!(admitted["parent"]["tile_ids"],json!(selected));
            assert_eq!(admitted["parent"]["mask_key"],cat.key(selected).unwrap());
            assert_eq!(input["scene"],scene);assert_eq!(input["settings"],settings);
            println!("TOPOLOGY_MESH={level} case={kind} tiles={} lowered_edges={} frequencies=16",selected.len(),admitted["parent"]["lowered_selected_count"]);
        }
    }
}

#[test]
fn explicit_open_top_preserves_side_feed_and_cannot_regrow_lid() {
    let v = open_top_input();
    let cat = Catalogue::from_input(&v).unwrap();
    // Reach the upper edge of a side wall: this generated top seams in the
    // closed model, so it exercises more than an empty-baseline menu.
    let parent: Vec<_> = (2..10).map(|n| format!("front:5:{n}")).collect();
    let menu = cat.build(&parent, &Limits::default()).unwrap();
    let items = menu["items"].as_array().unwrap();
    assert!(!items.is_empty());
    for item in items {
        let ids: Vec<String> = serde_json::from_value(item["result_tile_ids"].clone()).unwrap();
        assert!(ids.iter().all(|id| !id.starts_with("top:")));
        assert!(!item["face"].as_str().unwrap_or("").contains("top"));
        assert_eq!(cat.key(&ids).unwrap(), item["mask_key"].as_str().unwrap());
    }
    assert!(cat.build(&["top:5:5".into()], &Limits::default()).is_err());
}
#[test]
fn open_top_declaration_does_not_admit_partial_or_moved_canonical_faces() {
    let v = open_top_input();
    let mut undeclared = v.clone();
    undeclared["scene"]["provenance"]
        .as_object_mut()
        .unwrap()
        .remove("support_model");
    assert!(Catalogue::from_input(&undeclared).is_err());
    let original = input();
    let top = original["scene"]["conductors"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["id"] == "top:0:0")
        .unwrap();
    let mut partial = v.clone();
    partial["scene"]["conductors"]
        .as_array_mut()
        .unwrap()
        .push(top.clone());
    assert!(Catalogue::from_input(&partial).is_err());
    let mut closed_declared_open = original;
    closed_declared_open["scene"]["provenance"]["support_model"] = json!("four_wall_open_top");
    assert!(Catalogue::from_input(&closed_declared_open).is_err());
    for moved in [false, true] {
        let mut malformed = v.clone();
        let rows = malformed["scene"]["conductors"].as_array_mut().unwrap();
        if moved {
            let tile = rows.iter_mut().find(|r| r["id"] == "back:0:0").unwrap();
            tile["bounds_m"][0] = json!(-0.002);
        } else {
            rows.retain(|r| r["id"] != "back:0:0");
        }
        assert!(Catalogue::from_input(&malformed).is_err());
    }
}
#[test]
fn canonical_feed_connected_menu_is_complete_and_materializes_exactly() {
    let input = input();
    let cat = Catalogue::from_input(&input).unwrap();
    let menu = cat.build(&[], &Limits::default()).unwrap();
    assert_eq!(menu["items"].as_array().unwrap().len(), 71);
    assert!(menu["excluded"]["disconnected_from_feed"].as_u64().unwrap() > 0);
    let list = experiments(&menu).unwrap();
    metaclaw_ado::selection::validate(&list, 4096, None).unwrap();
    for item in menu["items"].as_array().unwrap() {
        let ids: Vec<String> = serde_json::from_value(item["result_tile_ids"].clone()).unwrap();
        assert_eq!(cat.key(&ids).unwrap(), item["mask_key"].as_str().unwrap());
    }
    let parent: Vec<String> =
        serde_json::from_value(menu["items"][0]["result_tile_ids"].clone()).unwrap();
    let child = cat.build(&parent, &Limits::default()).unwrap();
    assert!(
        child["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|i| i["family"] == "remove_run")
    );
    assert!(
        list.iter()
            .all(|e| e.heuristic_rank.is_none() && e.influence.as_deref() == Some("unknown"))
    );
}
#[test]
fn refuses_unconnected_foreign_geometry_and_truncation() {
    let v = input();
    let cat = Catalogue::from_input(&v).unwrap();
    assert!(cat.build(&["top:0:0".into()], &Limits::default()).is_err());
    assert!(
        cat.build(&["front:4:1".into()], &Limits::default())
            .is_err()
    );
    assert!(
        cat.build(
            &[],
            &Limits {
                max_items: 1,
                ..Limits::default()
            }
        )
        .is_err()
    );
    for field in ["role", "bounds_m"] {
        let mut changed = v.clone();
        let tile = changed["scene"]["conductors"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|r| r["id"] == "top:0:0")
            .unwrap();
        tile[field] = if field == "role" {
            json!("fixed")
        } else {
            json!([-0.0025, -0.0015, -0.0025, -0.002, 0.005, 0.005])
        };
        assert!(Catalogue::from_input(&changed).is_err());
    }
}

#[test]
fn side_wall_reroute_reconnects_an_invalid_intermediate_removal_atomically() {
    let input = open_top_input();
    let original = input.clone();
    let cat = Catalogue::from_input(&input).unwrap();
    let parent: Vec<_> = (2..8).map(|v| format!("front:5:{v}")).collect();
    let limits = Limits { families: vec!["reroute_run".into()], ..Limits::default() };
    let menu = cat.build(&parent, &limits).unwrap();
    let selected = menu["items"].as_array().unwrap().iter()
        .find(|item| item["edit_id"] == "reroute_run:front:u5:v3:p4:1").unwrap();
    assert_eq!(selected["remove_tile_ids"], json!(["front:5:3"]));
    assert_eq!(selected["add_tile_ids"].as_array().unwrap().len(), 9);
    let intermediate: Vec<_> = parent.iter().filter(|id| id.as_str() != "front:5:3").cloned().collect();
    assert!(cat.build(&intermediate, &limits).unwrap_err().contains("not connected"));
    let final_ids: Vec<String> = serde_json::from_value(selected["result_tile_ids"].clone()).unwrap();
    // Shared compiler admission is part of build, including exact port/short checks.
    cat.build(&final_ids, &limits).unwrap();
    assert_eq!(input, original);
    assert!(final_ids.iter().all(|id| !id.starts_with("top:")));
    assert!(!final_ids.iter().any(|id| ["front:4:1", "front:5:1", "return-strip", "bottom-ground"].contains(&id.as_str())));
}

#[test]
fn reroute_menu_is_deterministic_bounded_and_refuses_floating_parents_and_truncation() {
    let cat = Catalogue::from_input(&open_top_input()).unwrap();
    let parent: Vec<_> = (2..8).map(|v| format!("front:5:{v}")).collect();
    let legacy = cat.build(&parent, &Limits::default()).unwrap();
    assert_eq!(Limits::default().families.len(), 4);
    assert!(legacy["items"].as_array().unwrap().iter().all(|item| item["family"] != "reroute_run"));
    let limits = Limits { families: vec!["reroute_run".into()], ..Limits::default() };
    let a = cat.build(&parent, &limits).unwrap();
    assert_eq!(a, cat.build(&parent, &limits).unwrap());
    let items = a["items"].as_array().unwrap();
    assert!(items.len() > 1 && items.len() < 4096);
    for item in items {
        let added: Vec<String> = serde_json::from_value(item["add_tile_ids"].clone()).unwrap();
        let removed: Vec<String> = serde_json::from_value(item["remove_tile_ids"].clone()).unwrap();
        assert!((1..=6).contains(&removed.len()));
        assert!((removed.len()+2..=removed.len()+8).contains(&added.len()));
        assert!(removed.iter().all(|id| parent.contains(id)));
        assert!(added.iter().all(|id| !parent.contains(id) && !id.starts_with("top:")));
    }
    metaclaw_ado::selection::validate(&experiments(&a).unwrap(), 4096, None).unwrap();
    let mut floating = parent.clone(); floating.push("back:5:5".into());
    assert!(cat.build(&floating, &limits).is_err());
    assert!(cat.build(&parent, &Limits { max_items: 1, ..limits }).unwrap_err().contains("never truncated"));
}
