//! Read-only catalogue geometry derived from the existing scene lowerer.
use super::{Result, ScenePlan, geometry, parse};
use std::collections::{BTreeMap, BTreeSet};

pub type YeeEdge = [usize; 4];
pub type YeeNode = [usize; 3];

/// Immutable exact incidence, independent of material-frequency preparation.
/// This provides candidate admission; enumeration, feed-connected discovery,
/// legal edit families and their mask-key policy belong to the catalogue owner.
pub struct CatalogueSupport {
    design: Vec<YeeEdge>,
    elements: BTreeMap<String, Vec<usize>>,
    conductors: BTreeMap<String, Vec<YeeEdge>>,
    fixed: Vec<YeeEdge>,
    finite: Vec<YeeEdge>,
    terminals: [BTreeMap<String, Vec<YeeEdge>>; 2],
    nodes: [BTreeSet<YeeNode>; 2],
    source: Vec<usize>,
    protected: Vec<String>,
    crosses_gap: BTreeSet<String>,
    galvanic_walls: [Option<usize>; 6],
}
impl CatalogueSupport {
    pub(super) fn new(plan: &ScenePlan) -> Result<Self> {
        let mut fixed = BTreeSet::new();
        let mut conductors = BTreeMap::new();
        let mut total = 0usize;
        for m in &plan.metals {
            let e = geometry::wall_edges(&plan.axes, m.bounds, super::symmetry::pmc_faces(&plan.scene))?;
            total = total
                .checked_add(e.len())
                .ok_or("catalogue incidence overflow")?;
            if total > 4_000_000 {
                return Err("catalogue raw incidence exceeds four million entries".into());
            }
            if m.fixed {
                fixed.extend(&e);
            }
            conductors.insert(m.id.clone(), e);
        }
        let mut design: BTreeSet<_> = plan.geometry.source.iter().copied().collect();
        for m in plan.metals.iter().filter(|m| !m.fixed) {
            design.extend(conductors[&m.id].difference(&fixed));
        }
        if design.len() > 1_000_000 || design.len() != plan.geometry.design_edges {
            return Err("catalogue design incidence count differs or exceeds one million".into());
        }
        let design: Vec<_> = design.into_iter().collect();
        let lookup: BTreeMap<_, _> = design
            .iter()
            .copied()
            .enumerate()
            .map(|(i, e)| (e, i))
            .collect();
        let elements = plan
            .metals
            .iter()
            .filter(|m| !m.fixed)
            .map(|m| {
                (
                    m.id.clone(),
                    conductors[&m.id]
                        .difference(&fixed)
                        .map(|e| lookup[e])
                        .collect(),
                )
            })
            .collect();
        let terminals = plan.geometry.terminals.each_ref().map(|t| {
            t.iter()
                .map(|(id, e)| (id.clone(), e.iter().copied().collect::<Vec<_>>()))
                .collect::<BTreeMap<_, _>>()
        });
        let nodes = plan.geometry.terminal_nodes.clone();
        Ok(Self {
            source: plan.geometry.source.iter().map(|e| lookup[e]).collect(),
            design,
            elements,
            conductors: conductors
                .into_iter()
                .map(|(id, e)| (id, e.into_iter().collect()))
                .collect(),
            fixed: fixed.into_iter().collect(),
            finite: plan.geometry.finite_edges.iter().copied().collect(),
            terminals,
            nodes,
            protected: plan.geometry.protected.clone(),
            crosses_gap: plan
                .metals
                .iter()
                .filter(|m| !m.fixed && parse::crosses(plan.geometry.line, m.bounds))
                .map(|m| m.id.clone())
                .collect(),
            galvanic_walls: plan.geometry.galvanic_walls,
        })
    }
    /// Lexicographic [axis,x,y,z] order, including the unselected source edges.
    pub fn design_edges(&self) -> &[YeeEdge] {
        &self.design
    }
    pub fn elements(&self) -> &BTreeMap<String, Vec<usize>> {
        &self.elements
    }
    pub fn conductor_edges(&self) -> &BTreeMap<String, Vec<YeeEdge>> {
        &self.conductors
    }
    pub fn fixed_pec_edges(&self) -> &[YeeEdge] {
        &self.fixed
    }
    /// Positive/signal then negative terminal; conductor IDs remain explicit.
    pub fn terminal_edges(&self) -> &[BTreeMap<String, Vec<YeeEdge>>; 2] {
        &self.terminals
    }
    pub fn terminal_nodes(&self) -> &[BTreeSet<YeeNode>; 2] {
        &self.nodes
    }
    pub fn source_edges(&self) -> &[usize] {
        &self.source
    }
    pub fn protected_conductor_ids(&self) -> &[String] {
        &self.protected
    }

    /// Exact PEC mask over design_edges. Fixed PEC is always separate. Rejects
    /// undeclared/fixed/duplicate IDs, source-gap crossings, protected apertures
    /// and a galvanic terminal short before returning any mask. It deliberately
    /// does not impose the catalogue's additional connected-to-signal policy.
    pub fn candidate_mask(&self, conductor_ids: &[String]) -> Result<Vec<bool>> {
        if conductor_ids.len() > 4096 {
            return Err("candidate exceeds conductor bound".into());
        }
        let chosen: BTreeSet<_> = conductor_ids.iter().collect();
        if chosen.len() != conductor_ids.len()
            || chosen.iter().any(|id| !self.elements.contains_key(*id))
        {
            return Err("candidate must contain unique declared design IDs".into());
        }
        if chosen
            .iter()
            .any(|id| self.crosses_gap.contains(*id) || self.protected.contains(id))
        {
            return Err("candidate overlaps source gap or protected aperture".into());
        }
        let mut mask = vec![false; self.design.len()];
        let mut edges: BTreeSet<_> = self.fixed.iter().chain(&self.finite).copied().collect();
        for id in chosen {
            for &index in &self.elements[id] {
                mask[index] = true;
                edges.insert(self.design[index]);
            }
        }
        if self.galvanic_walls.iter().all(Option::is_none) {
            geometry::check_connections(&edges, &self.nodes)?;
        } else {
            geometry::check_connections_with_walls(&edges, &self.nodes, &self.galvanic_walls)?;
        }
        Ok(mask)
    }
}
