//! Oriented reference-element H(curl) values and symmetric moments.

use std::collections::{BTreeMap, BTreeSet};

use super::hcurl_tet::{hcurl_tet_eval, hcurl_tet_ndof};
use super::quadrature::tet_rule;
use super::{HCurlFamily, Rule3, TetAffine, TetOrders};
use crate::{FemError, Result, par};

const FACTORIALS: [u8; 4] = [6, 2, 1, 1];
const NCLASSES: u8 = 24;
const MOMENT_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

/// Return the lexicographic rank of the permutation that sorts `gids`.
/// Duplicate global vertex IDs are invalid.
pub fn permutation_class(gids: &[u32; 4]) -> Result<u8> {
    let mut order = [0, 1, 2, 3];
    order.sort_unstable_by_key(|&i| gids[i]);
    if order.windows(2).any(|pair| gids[pair[0]] == gids[pair[1]]) {
        return Err(FemError::Invalid(
            "tetrahedron global vertex IDs must be distinct".into(),
        ));
    }
    Ok(order
        .iter()
        .enumerate()
        .map(|(i, &v)| FACTORIALS[i] * order[i + 1..].iter().filter(|&&w| w < v).count() as u8)
        .sum())
}

/// Return a permutation of `[0, 1, 2, 3]` realizing class `c`.
/// Classes outside `0..24` yield the identity permutation.
pub fn class_gids(c: u8) -> [u32; 4] {
    let mut rank = if c < NCLASSES { c } else { 0 };
    let mut remaining = [0, 1, 2, 3];
    let mut gids = [0; 4];
    for (i, factor) in FACTORIALS.into_iter().enumerate() {
        let index = (rank / factor) as usize;
        gids[remaining[index]] = i as u32;
        remaining.copy_within(index + 1..4 - i, index);
        rank %= factor;
    }
    gids
}

fn check_class(class: u8) -> Result<()> {
    if class >= NCLASSES {
        return Err(FemError::Invalid(format!(
            "invalid permutation class {class}"
        )));
    }
    Ok(())
}

/// Reference H(curl) basis evaluations and moments for one orientation and volume rule.
pub struct HCurlTable {
    /// Basis family.
    pub family: HCurlFamily,
    /// Local edge, face and cell orders.
    pub orders: TetOrders,
    /// Lexicographic rank of the vertex argsort.
    pub class: u8,
    /// Number of local basis functions.
    pub ndof: usize,
    /// Reference tetrahedron quadrature rule.
    pub rule: Rule3,
    /// Basis values indexed by `q * ndof + i`.
    pub values: Vec<[f64; 3]>,
    /// Basis curls indexed by `q * ndof + i`.
    pub curls: Vec<[f64; 3]>,
    /// Integrated symmetric curl products indexed by `(i * ndof + j) * 6 + s`.
    /// The component pairs are 00, 11, 22, 01, 02, 12, with off-diagonals averaged.
    pub curl_moments: Vec<f64>,
    /// Integrated symmetric value products in the same layout as `curl_moments`.
    pub value_moments: Vec<f64>,
}

impl HCurlTable {
    /// Evaluate the oriented basis and integrate its symmetric products on the reference tet.
    pub fn new(
        family: HCurlFamily,
        orders: &TetOrders,
        class: u8,
        rule_degree: u32,
    ) -> Result<Self> {
        check_class(class)?;
        let ndof = hcurl_tet_ndof(family, orders)?;
        let rule = tet_rule(rule_degree)?;
        let reference =
            TetAffine::new([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])?;
        let gids = class_gids(class);
        let mut values = vec![[0.0; 3]; rule.points.len() * ndof];
        let mut curls = vec![[0.0; 3]; values.len()];
        for ((&lambda, v), c) in rule
            .points
            .iter()
            .zip(values.chunks_exact_mut(ndof))
            .zip(curls.chunks_exact_mut(ndof))
        {
            hcurl_tet_eval(family, orders, &gids, &reference, lambda, v, c)?;
        }
        let curl_moments = moments(ndof, &rule.weights, &curls);
        let value_moments = moments(ndof, &rule.weights, &values);
        Ok(Self {
            family,
            orders: *orders,
            class,
            ndof,
            rule,
            values,
            curls,
            curl_moments,
            value_moments,
        })
    }
}

fn moments(ndof: usize, weights: &[f64], samples: &[[f64; 3]]) -> Vec<f64> {
    let mut moments = vec![0.0; ndof * ndof * 6];
    for (&weight, at_point) in weights.iter().zip(samples.chunks_exact(ndof)) {
        for (i, u) in at_point.iter().enumerate() {
            for (j, v) in at_point.iter().enumerate().skip(i) {
                let start = (i * ndof + j) * 6;
                for (s, (a, b)) in MOMENT_PAIRS.into_iter().enumerate() {
                    let product = if a == b {
                        u[a] * v[a]
                    } else {
                        (u[a] * v[b] + u[b] * v[a]) * 0.5
                    };
                    moments[start + s] += weight * product;
                }
            }
        }
    }
    for i in 0..ndof {
        for j in 0..i {
            let upper = (j * ndof + i) * 6;
            let lower = (i * ndof + j) * 6;
            moments.copy_within(upper..upper + 6, lower);
        }
    }
    moments
}

type TableKey = ([u8; 6], [u8; 4], u8, u8);

fn table_key(orders: &TetOrders, class: u8) -> TableKey {
    (orders.edge, orders.face, orders.cell, class)
}

/// Deterministic cache for a fixed family and quadrature degree. Prepare it
/// before assembly, then share immutable table references across workers.
pub struct TableCache {
    family: HCurlFamily,
    rule_degree: u32,
    tables: BTreeMap<TableKey, HCurlTable>,
}

impl TableCache {
    /// Create an empty cache. For affine curl-curl and mass assembly use
    /// twice the largest entity order, with a minimum degree of two.
    pub fn new(family: HCurlFamily, rule_degree: u32) -> Self {
        Self {
            family,
            rule_degree,
            tables: BTreeMap::new(),
        }
    }

    /// Build missing tables in parallel for all element order and orientation pairs.
    pub fn prepare(&mut self, tets: &[[u32; 4]], orders: &[TetOrders]) -> Result<()> {
        if tets.len() != orders.len() {
            return Err(FemError::Invalid(
                "table cache tet and order lengths differ".into(),
            ));
        }
        let mut missing = BTreeSet::new();
        for (gids, order) in tets.iter().zip(orders) {
            let key = table_key(order, permutation_class(gids)?);
            if !self.tables.contains_key(&key) {
                missing.insert(key);
            }
        }
        let keys: Vec<_> = missing.into_iter().collect();
        let new_tables = par::map_chunks(keys.len(), 1, |range| {
            let key @ (edge, face, cell, class) = keys[range.start];
            let table = HCurlTable::new(
                self.family,
                &TetOrders { edge, face, cell },
                class,
                self.rule_degree,
            )?;
            Ok((key, table))
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        self.tables.extend(new_tables);
        Ok(())
    }

    /// Borrow a prepared table for the supplied orders and permutation class.
    pub fn get(&self, orders: &TetOrders, class: u8) -> Result<&HCurlTable> {
        check_class(class)?;
        self.tables.get(&table_key(orders, class)).ok_or_else(|| {
            FemError::Invalid(format!(
                "no prepared H(curl) table for {orders:?}, class {class}"
            ))
        })
    }
}
