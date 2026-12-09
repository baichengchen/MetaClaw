//! Fill-reducing orders of an undirected, diagonal-free sparse pattern.
//!
//! The AMD implementation uses the quotient-graph bounds of Amestoy, Davis
//! and Duff, SIAM J. Matrix Anal. Appl. 17(4), 1996, 886–905,
//! <https://doi.org/10.1137/S0895479894278952>. Elements represent eliminated
//! cliques without inserting their edges. Weighted set differences give cheap
//! upper bounds; element absorption, aggressive absorption, mass elimination
//! and indistinguishable supervariables limit the work as fronts grow.
//! This implementation owns each adjacency list separately: it needs neither
//! pointer arithmetic nor a manually compacted integer workspace.

const NONE: usize = usize::MAX;

/// Intrusive degree buckets. Updating a touched variable takes constant time
/// and stale heap entries cannot accumulate on large three-dimensional grids.
struct Buckets {
    head: Vec<usize>,
    next: Vec<usize>,
    previous: Vec<usize>,
    minimum: usize,
}

impl Buckets {
    fn new(n: usize) -> Self {
        Self {
            head: vec![NONE; n.max(1)],
            next: vec![NONE; n],
            previous: vec![NONE; n],
            minimum: 0,
        }
    }

    fn insert(&mut self, i: usize, degree: usize) {
        let old = self.head[degree];
        self.next[i] = old;
        self.previous[i] = NONE;
        if old != NONE {
            self.previous[old] = i;
        }
        self.head[degree] = i;
        self.minimum = self.minimum.min(degree);
    }

    fn remove(&mut self, i: usize, degree: usize) {
        let (previous, next) = (self.previous[i], self.next[i]);
        if previous == NONE {
            self.head[degree] = next;
        } else {
            self.next[previous] = next;
        }
        if next != NONE {
            self.previous[next] = previous;
        }
        self.next[i] = NONE;
        self.previous[i] = NONE;
    }

    fn pop(&mut self, degrees: &[usize]) -> Option<usize> {
        while self.minimum < self.head.len() && self.head[self.minimum] == NONE {
            self.minimum += 1;
        }
        if self.minimum == self.head.len() {
            return None;
        }
        let i = self.head[self.minimum];
        self.remove(i, degrees[i]);
        Some(i)
    }
}

/// Approximate minimum degree of a symmetric, unique, diagonal-free pattern.
/// Output maps permuted columns to original columns. All choices are stable
/// for a fixed input; no randomized maps or scheduler-dependent decisions occur.
pub(super) fn approximate_minimum_degree(adjacency: &[Vec<usize>]) -> Vec<usize> {
    let n = adjacency.len();
    if n == 0 {
        return Vec::new();
    }
    let mut variables = adjacency.to_vec();
    let mut incident = vec![Vec::<usize>::new(); n];
    let mut elements = vec![Vec::<usize>::new(); n];
    let mut alive_element = vec![false; n];
    let mut active = vec![true; n];
    let mut weight = vec![1usize; n];
    let mut degree: Vec<usize> = variables.iter().map(Vec::len).collect();
    let mut buckets = Buckets::new(n);
    for i in 0..n {
        buckets.insert(i, degree[i]);
    }
    let mut parent = vec![NONE; n];
    let mut in_front = vec![0usize; n];
    let mut difference_stamp = vec![0usize; n];
    let mut difference = vec![0usize; n];
    let mut equality_mark = vec![0usize; n];
    let mut variable_equality_mark = vec![0usize; n];
    let mut equality_stamp = 0usize;
    let mut signature_head = vec![NONE; n];
    let mut signature_next = vec![NONE; n];
    let mut signatures = vec![0usize; n];
    let mut eliminated = 0usize;
    let mut step = 0usize;

    while let Some(pivot) = buckets.pop(&degree) {
        step += 1;
        active[pivot] = false;
        eliminated += weight[pivot];
        in_front[pivot] = step;
        let mut front = Vec::with_capacity(degree[pivot]);
        for v in std::mem::take(&mut variables[pivot]) {
            if active[v] && in_front[v] != step {
                in_front[v] = step;
                front.push(v);
            }
        }
        // All old elements incident on the pivot are swallowed by its new
        // element. Members are unioned only here, never once per neighbor.
        for e in std::mem::take(&mut incident[pivot]) {
            if !alive_element[e] {
                continue;
            }
            for v in std::mem::take(&mut elements[e]) {
                if active[v] && in_front[v] != step {
                    in_front[v] = step;
                    front.push(v);
                }
            }
            alive_element[e] = false;
            parent[e] = pivot;
        }
        let mut front_weight = 0;
        for &i in &front {
            front_weight += weight[i];
            buckets.remove(i, degree[i]);
        }

        // |Le \ Lpivot| is a weighted set difference. Computing it once per
        // incident element replaces the costly repeated union of all Le.
        for &i in &front {
            for &e in &incident[i] {
                if !alive_element[e] {
                    continue;
                }
                if difference_stamp[e] != step {
                    difference_stamp[e] = step;
                    difference[e] = degree[e];
                }
                difference[e] -= weight[i];
            }
        }

        for &i in &front {
            let mut outside = 0usize;
            let mut signature = 0usize;
            incident[i].retain(|&e| {
                if !alive_element[e] {
                    return false;
                }
                if difference[e] == 0 {
                    // Aggressive absorption: the whole element is already
                    // contained in the new pivot element, even if it did not
                    // contain the pivot itself.
                    alive_element[e] = false;
                    parent[e] = pivot;
                    elements[e] = Vec::new();
                    return false;
                }
                outside += difference[e];
                signature = signature.wrapping_add(e);
                true
            });
            variables[i].retain(|&v| {
                if !active[v] || in_front[v] == step {
                    return false;
                }
                outside += weight[v];
                signature = signature.wrapping_add(v);
                true
            });
            if outside == 0 {
                // A node having no external adjacency can be eliminated
                // immediately with this pivot without changing the fill.
                active[i] = false;
                parent[i] = pivot;
                front_weight -= weight[i];
                weight[pivot] += weight[i];
                eliminated += weight[i];
                weight[i] = 0;
                incident[i].clear();
                variables[i].clear();
                continue;
            }
            degree[i] = degree[i].min(outside);
            incident[i].push(pivot);
            let signature = signature % n;
            signatures[i] = signature;
            signature_next[i] = signature_head[signature];
            signature_head[signature] = i;
        }

        // Equal signatures only propose candidates. Actual set equality of
        // element and variable lists is checked before any absorption. The new
        // element is common to every live node in this front.
        for &v in &front {
            if !active[v] {
                continue;
            }
            let signature = signatures[v];
            let mut i = signature_head[signature];
            signature_head[signature] = NONE;
            while i != NONE {
                equality_stamp += 1;
                for &e in &incident[i] {
                    equality_mark[e] = equality_stamp;
                }
                for &v in &variables[i] {
                    variable_equality_mark[v] = equality_stamp;
                }
                let element_stamp = equality_stamp;
                // Element and variable labels have distinct marker arrays;
                // equality stays linear even for large identical lists.
                let mut previous = i;
                let mut j = signature_next[i];
                while j != NONE {
                    let next = signature_next[j];
                    let same_elements = incident[i].len() == incident[j].len()
                        && incident[j]
                            .iter()
                            .all(|&e| equality_mark[e] == element_stamp);
                    let same_variables = variables[i].len() == variables[j].len()
                        && variables[j]
                            .iter()
                            .all(|&v| variable_equality_mark[v] == equality_stamp);
                    if same_elements && same_variables {
                        parent[j] = i;
                        weight[i] += weight[j];
                        weight[j] = 0;
                        active[j] = false;
                        incident[j].clear();
                        variables[j].clear();
                        signature_next[previous] = next;
                    } else {
                        previous = j;
                    }
                    j = next;
                }
                i = signature_next[i];
            }
        }

        degree[pivot] = front_weight;
        let mut live_front = Vec::with_capacity(front.len());
        for i in front {
            if !active[i] {
                continue;
            }
            // Quotient-graph upper bound, also bounded by the number of
            // remaining scalar variables outside this supervariable.
            degree[i] = (degree[i] + front_weight - weight[i]).min(n - eliminated - weight[i]);
            buckets.insert(i, degree[i]);
            live_front.push(i);
        }
        alive_element[pivot] = !live_front.is_empty();
        elements[pivot] = live_front;
    }
    debug_assert_eq!(eliminated, n);

    // Postorder the assembly forest, including absorbed supervariables.
    // Iterative traversal also supports path graphs with millions of nodes.
    let mut first_child = vec![NONE; n];
    let mut sibling = vec![NONE; n];
    for i in (0..n).rev() {
        if parent[i] != NONE && weight[i] == 0 {
            sibling[i] = first_child[parent[i]];
            first_child[parent[i]] = i;
        }
    }
    // Element children precede absorbed variable children, keeping every
    // supervariable contiguous after the elements on which it depends.
    for i in (0..n).rev() {
        if parent[i] != NONE && weight[i] > 0 {
            sibling[i] = first_child[parent[i]];
            first_child[parent[i]] = i;
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut stack = Vec::new();
    for root in 0..n {
        if parent[root] != NONE {
            continue;
        }
        stack.push((root, first_child[root]));
        while let Some(&mut (node, ref mut child)) = stack.last_mut() {
            if *child == NONE {
                order.push(node);
                stack.pop();
            } else {
                let next = *child;
                *child = sibling[next];
                stack.push((next, first_child[next]));
            }
        }
    }
    debug_assert_eq!(order.len(), n);
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(n: usize, edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
        let mut graph = vec![Vec::new(); n];
        for &(i, j) in edges {
            if i != j {
                graph[i].push(j);
                graph[j].push(i);
            }
        }
        for row in &mut graph {
            row.sort_unstable();
            row.dedup();
        }
        graph
    }

    fn permutation(order: &[usize]) {
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..order.len()).collect::<Vec<_>>());
    }

    fn fill(graph: &[Vec<usize>], order: &[usize]) -> usize {
        let mut rows: Vec<std::collections::BTreeSet<usize>> =
            graph.iter().map(|r| r.iter().copied().collect()).collect();
        let mut count = 0;
        for &i in order {
            let neighbors: Vec<usize> = rows[i].iter().copied().collect();
            count += neighbors.len() + 1;
            for &v in &neighbors {
                rows[v].remove(&i);
                for &w in &neighbors {
                    if v != w {
                        rows[v].insert(w);
                    }
                }
            }
            rows[i].clear();
        }
        count
    }

    #[test]
    fn amd_empty_disconnected_clique_and_supervariables() {
        assert!(approximate_minimum_degree(&[]).is_empty());
        for n in [1, 2, 7, 64] {
            let edges: Vec<_> = (0..n)
                .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
                .collect();
            let clique = graph(n + 3, &edges);
            let order = approximate_minimum_degree(&clique);
            permutation(&order);
            assert_eq!(fill(&clique, &order), n * (n + 1) / 2 + 3);
            assert_eq!(order, approximate_minimum_degree(&clique));
        }
    }

    #[test]
    fn amd_star_avoids_the_dense_natural_front() {
        let edges: Vec<_> = (1..128).map(|i| (0, i)).collect();
        let star = graph(128, &edges);
        let order = approximate_minimum_degree(&star);
        permutation(&order);
        assert_eq!(fill(&star, &order), 255);
        assert!(fill(&star, &(0..128).collect::<Vec<_>>()) > 30 * fill(&star, &order));
    }

    #[test]
    fn amd_indistinguishable_external_neighbors_keep_fill_bounded() {
        // Eliminating any degree-two leaf makes the two hubs supervariables:
        // both retain the same 63 external variables and the same new element.
        let edges: Vec<_> = (2..66).flat_map(|i| [(0, i), (1, i)]).collect();
        let twins = graph(66, &edges);
        let order = approximate_minimum_degree(&twins);
        permutation(&order);
        // The final degree tie can eliminate the two-node supervariable
        // before the last two leaves, adding one final leaf-to-leaf edge.
        assert!(fill(&twins, &order) <= 66 + 128 + 2);
    }

    #[test]
    fn amd_random_patterns_are_deterministic_permutations() {
        let mut state = 7u64;
        for n in 2..80 {
            let mut edges = Vec::new();
            for i in 0..n {
                for j in i + 1..n {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    if state >> 59 == 0 {
                        edges.push((i, j));
                    }
                }
            }
            let pattern = graph(n, &edges);
            let order = approximate_minimum_degree(&pattern);
            permutation(&order);
            assert_eq!(order, approximate_minimum_degree(&pattern));
        }
    }
}
