//! Explicit passive templates; legacy catalogue construction is untouched.
use super::*;

pub const COUPLED_VERSION: &str = "metaclaw.harp-metamaterial-edit-catalogue/5";
pub const COUPLED_FAMILIES: [&str; 11] = [
    "add_run",
    "remove_run",
    "add_seam",
    "symmetrize",
    "reroute_run",
    "remove_strip",
    "replace_path",
    "replace_dual_path",
    "add_passive",
    "remove_passive",
    "tune_passive",
];
#[derive(Clone)]
struct Template {
    id: String,
    kind: &'static str,
    ids: BTreeSet<String>,
}
struct Parts {
    active: BTreeSet<String>,
    passive: Vec<Template>,
}
impl Parts {
    fn report(&self) -> Value {
        json!({"active":{"role":"signal-connected conductor including fixed signal pads",
            "fixed_tile_ids":["front:4:1","front:5:1"],"selected_tile_ids":self.active},
            "passive":self.passive.iter().map(|p|json!({"role":"unfed passive conductor",
                "template":p.id,"shape":p.kind,"tile_ids":p.ids})).collect::<Vec<_>>(),
            "contact_rule":"finite sheet edges within components; positive separation between components",
            "meaning":"geometric roles only; coupling, resonance and RF improvement require measured fields"})
    }
}
impl Catalogue {
    fn passive_templates(&self) -> Vec<Template> {
        let mut out = vec![];
        // Interior placement leaves at least one empty tile to each wall seam.
        for face in FACES.into_iter().skip(1) {
            for axis in ['u', 'v'] {
                for length in 3..=6 {
                    for u in 1..=8 {
                        for v in 3..=8 {
                            if (axis == 'u' && u + length > 9) || (axis == 'v' && v + length > 9) {
                                continue;
                            }
                            let ids = (0..length)
                                .map(|i| {
                                    format!(
                                        "{face}:{}:{}",
                                        u + if axis == 'u' { i } else { 0 },
                                        v + if axis == 'v' { i } else { 0 }
                                    )
                                })
                                .collect();
                            out.push(Template {
                                id: format!("strip:{face}:{axis}:u{u}:v{v}:n{length}"),
                                kind: "strip",
                                ids,
                            });
                        }
                    }
                }
            }
            for w in 3..=6 {
                for h in 3..=5 {
                    for u in 1..=9 - w {
                        for v in 3..=9 - h {
                            let ids = (u..u + w)
                                .flat_map(|x| {
                                    (v..v + h)
                                        .filter(move |&y| {
                                            x == u || x == u + w - 1 || y == v || y == v + h - 1
                                        })
                                        .map(move |y| format!("{face}:{x}:{y}"))
                                })
                                .collect();
                            out.push(Template {
                                id: format!("ring:{face}:u{u}:v{v}:w{w}:h{h}"),
                                kind: "closed ring",
                                ids,
                            });
                        }
                    }
                }
            }
        }
        // Exact ascending paths use separated turns. Removing the stem and
        // first 1..3 perimeter cells leaves a physical gap to the fixed pad.
        for (turns, ascents) in [
            (2, [12, 25, 38, 52, 65, 78]),
            (3, [18, 38, 56, 76, 94, 114]),
        ] {
            for gap in 1..=3 {
                let mut ids = BTreeSet::new();
                let mut v = 2;
                for step in 0..=turns * 40 {
                    if step >= gap {
                        ids.insert(Self::perimeter_tile(6 + step as isize, v));
                    }
                    if ascents.contains(&step) {
                        v += 1;
                        ids.insert(Self::perimeter_tile(6 + step as isize, v));
                    }
                }
                out.push(Template {
                    id: format!("helix:{turns}:gap{gap}"),
                    kind: "ascending gapped helix",
                    ids,
                });
            }
        }
        out.retain(|t| {
            t.ids
                .iter()
                .all(|id| self.support.elements().contains_key(id))
        });
        out.sort_by(|a, b| a.id.cmp(&b.id));
        out
    }
    fn coupled_parts(&self, ids: &[String], templates: &[Template]) -> Result<Parts> {
        if !self.open_top {
            return Err("Coupled topology requires the explicit four-wall open-top scene".into());
        }
        let mut selected: BTreeSet<_> = ids.iter().cloned().collect();
        if selected.len() != ids.len()
            || selected
                .iter()
                .any(|id| !self.support.elements().contains_key(id))
        {
            return Err("Duplicate, unknown or fixed selected tile".into());
        }
        selected.extend(["front:4:1".into(), "front:5:1".into()]);
        let adjacency: BTreeMap<String, BTreeSet<String>> = selected
            .iter()
            .map(|id| {
                (
                    id.clone(),
                    self.sheet_adjacency
                        .get(id)
                        .map(|n| n.intersection(&selected).cloned().collect())
                        .unwrap_or_default(),
                )
            })
            .collect();
        // A normal right-angle bend has a common finite-edge neighbor. A
        // point-only contact without that local bend is not an admissible gap.
        for (a, ta) in selected.iter().map(|id| (id, &self.tiles[id])) {
            for (b, tb) in selected
                .range::<String, _>((std::ops::Bound::Excluded(a), std::ops::Bound::Unbounded))
                .map(|id| (id, &self.tiles[id]))
            {
                let spans: [i32; 3] = std::array::from_fn(|k| {
                    ta.bounds[2 * k + 1].min(tb.bounds[2 * k + 1])
                        - ta.bounds[2 * k].max(tb.bounds[2 * k])
                });
                if spans == [0; 3] && adjacency[a].is_disjoint(&adjacency[b]) {
                    return Err("Remote point-only sheet contact refused".into());
                }
            }
        }
        let active_all = reachable(&adjacency, ["front:4:1".to_owned()]);
        let active = active_all
            .iter()
            .filter(|id| self.support.elements().contains_key(*id))
            .cloned()
            .collect();
        let mut unseen: BTreeSet<_> = selected.difference(&active_all).cloned().collect();
        let mut passive = vec![];
        while let Some(root) = unseen.first().cloned() {
            let component = reachable(&adjacency, [root]);
            let template = templates.iter().find(|t| t.ids == component).ok_or(
                "Unfed component is not an explicit passive strip, ring or gapped-helix template",
            )?;
            for id in &component {
                unseen.remove(id);
            }
            passive.push(template.clone());
            if passive.len() > 2 {
                return Err("At most two intentional passive components are admitted".into());
            }
        }
        // The general physical gate enforces protected source and terminal
        // separation. Fixed non-signal PEC contact was checked by from_plan.
        self.support.candidate_mask(ids)?;
        Ok(Parts { active, passive })
    }
    pub fn coupled_components(&self, ids: &[String]) -> Result<Value> {
        self.coupled_parts(ids, &self.passive_templates())
            .map(|p| p.report())
    }
    /// Opt-in only. Existing topology /4 is reused solely for active edits;
    /// passive conductors are preserved unless a whole-template edit says so.
    pub fn build_coupled(&self, parent: &[String], limits: &Limits) -> Result<Value> {
        if !(1..=65536).contains(&limits.max_items)
            || limits
                .families
                .iter()
                .any(|f| !COUPLED_FAMILIES.contains(&f.as_str()))
            || limits.families.iter().collect::<BTreeSet<_>>().len() != limits.families.len()
        {
            return Err("Invalid coupled catalogue limits or family".into());
        }
        let templates = self.passive_templates();
        let parts = self.coupled_parts(parent, &templates)?;
        let active = parts.active.iter().cloned().collect::<Vec<_>>();
        let passive: BTreeSet<_> = parts
            .passive
            .iter()
            .flat_map(|p| p.ids.iter().cloned())
            .collect();
        let active_limits = Limits {
            max_items: 65536,
            families: limits
                .families
                .iter()
                .filter(|f| TOPOLOGY_FAMILIES.contains(&f.as_str()))
                .cloned()
                .collect(),
            ..limits.clone()
        };
        let base = self.build_topology(&active, &active_limits)?;
        let chosen: BTreeSet<_> = parent.iter().cloned().collect();
        let pm = self.mask(parent)?;
        let mut proposals = vec![];
        for row in base["items"].as_array().ok_or("Missing active catalogue")? {
            let mut result: BTreeSet<String> =
                serde_json::from_value(row["result_tile_ids"].clone())
                    .map_err(|_| "Invalid active edit")?;
            result.extend(passive.iter().cloned());
            proposals.push((
                row["edit_id"].as_str().unwrap().to_owned(),
                row["family"].as_str().unwrap().to_owned(),
                row["face"].as_str().unwrap().to_owned(),
                result,
            ));
        }
        let has = |f: &str| limits.families.iter().any(|v| v == f);
        if has("add_passive") && parts.passive.len() < 2 {
            for (index, t) in templates.iter().enumerate() {
                if t.ids.is_disjoint(&chosen) {
                    let mut result = chosen.clone();
                    result.extend(t.ids.iter().cloned());
                    proposals.push((
                        format!("add_passive:t{index:04}"),
                        "add_passive".into(),
                        t.id.clone(),
                        result,
                    ));
                }
            }
        }
        for old in &parts.passive {
            let old_index = templates.iter().position(|t| t.id == old.id).unwrap();
            let without: BTreeSet<_> = chosen.difference(&old.ids).cloned().collect();
            if has("remove_passive") {
                proposals.push((
                    format!("remove_passive:t{old_index:04}"),
                    "remove_passive".into(),
                    old.id.clone(),
                    without.clone(),
                ));
            }
            if has("tune_passive") {
                for (index, new) in templates.iter().enumerate() {
                    // Overlapping templates of the same shape change length,
                    // gap or position locally; this is not an arbitrary island.
                    if new.id == old.id
                        || new.kind != old.kind
                        || new.ids.is_disjoint(&old.ids)
                        || !new.ids.is_disjoint(&without)
                    {
                        continue;
                    }
                    let mut result = without.clone();
                    result.extend(new.ids.iter().cloned());
                    proposals.push((
                        format!("tune_passive:t{old_index:04}:t{index:04}"),
                        "tune_passive".into(),
                        format!("{} to {}", old.id, new.id),
                        result,
                    ));
                }
            }
        }
        proposals.sort_by(|a, b| a.0.cmp(&b.0));
        let count = proposals.len();
        let mut items = vec![];
        let mut masks = BTreeSet::new();
        let mut excluded = BTreeMap::<&str, usize>::new();
        for (id, family, face, selected) in proposals {
            let result = selected.iter().cloned().collect::<Vec<_>>();
            let mask = self.mask(&result)?;
            let components = match self.coupled_parts(&result, &templates) {
                Ok(p) => p,
                Err(_) => {
                    *excluded
                        .entry("invalid_components_or_physical_gate")
                        .or_default() += 1;
                    continue;
                }
            };
            // Explicit additions/tunes must remain passive, rather than
            // quietly merging into the driven component or another template.
            let expected = parts.passive.len() as isize
                + if family == "add_passive" {
                    1
                } else if family == "remove_passive" {
                    -1
                } else {
                    0
                };
            let preserved = family.ends_with("passive")
                || components
                    .passive
                    .iter()
                    .map(|p| &p.id)
                    .collect::<BTreeSet<_>>()
                    == parts.passive.iter().map(|p| &p.id).collect::<BTreeSet<_>>();
            if !preserved
                || components.passive.len() as isize != expected
                || mask == pm
                || !masks.insert(mask.clone())
            {
                *excluded
                    .entry("component_merge_noop_or_duplicate")
                    .or_default() += 1;
                continue;
            }
            let added = selected.difference(&chosen).cloned().collect::<Vec<_>>();
            let removed = chosen.difference(&selected).cloned().collect::<Vec<_>>();
            items.push(json!({"edit_id":id,"family":family,"face":face,"add_tile_ids":added,"remove_tile_ids":removed,
                "result_tile_ids":result,"region_ids":self.regions(added.iter().chain(&removed).cloned()),"mask_key":self.key(&result)?,
                "lowered":{"selected_count":mask.len(),"added_edges":mask.difference(&pm).count(),"removed_edges":pm.difference(&mask).count()},
                "components":components.report(),"diversity":self.diversity(&result,&mask)}));
        }
        if items.len() > limits.max_items {
            return Err(format!(
                "{} legal edits exceed max_items={}; the complete catalogue is never truncated",
                items.len(),
                limits.max_items
            ));
        }
        Ok(
            json!({"version":COUPLED_VERSION,"parent":{"tile_ids":chosen,"lowered_selected_count":pm.len(),
            "all_selected_connected_to_feed":parts.passive.is_empty(),"mask_key":self.key(parent)?,"components":parts.report(),"diversity":self.diversity(parent,&pm)},
            "region_protocol":REGION_PROTOCOL,"items":items,"excluded":excluded,"active_excluded":base["excluded"],"limits":limits,
            "proposals_enumerated":count,"passive_template_count":templates.len()}),
        )
    }
}
