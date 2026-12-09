//! Deterministic graph nested dissection with an AMD finish.
//!
//! Breadth-first-search levels and pairwise differences of peripheral distance
//! maps compete on separator size and balance. A minimum vertex cover of the
//! edges crossing each proposed cut makes the separation exact. Distance
//! differences can recover an axial cut where a corner's level is diagonal.
//! Disconnected pieces are independent.
//! This is the level-separator approach of George and Liu, not a geometric
//! assumption about Yee numbering and not a claim of METIS-equivalent quality.
//!
//! Small interiors and the final separator use AMD. Local vertex numbers keep
//! each recursive workspace proportional to its subgraph, rather than clearing
//! an original-matrix-sized marking array for every leaf.

use super::ordering::approximate_minimum_degree;

const LEAF_SIZE: usize = 384;

/// An elimination permutation (new column -> original column).
pub(super) fn nested_dissection(adjacency: &[Vec<usize>]) -> Vec<usize> {
    let mut result = Vec::with_capacity(adjacency.len());
    recurse(
        adjacency,
        &(0..adjacency.len()).collect::<Vec<_>>(),
        &mut result,
    );
    result
}

fn recurse(graph: &[Vec<usize>], labels: &[usize], result: &mut Vec<usize>) {
    if graph.len() <= LEAF_SIZE {
        finish(graph, labels, result);
        return;
    }

    // A single initial traversal discovers disconnected components without
    // repeatedly searching all unvisited vertices for a minimum-degree root.
    let components = components(graph);
    if components.len() > 1 {
        for vertices in components {
            descend(graph, labels, &vertices, result);
        }
        return;
    }

    let Some(partition) = separator(graph) else {
        // Dense graphs, or graphs without a useful balanced level separator,
        // belong to AMD. In particular this guarantees recursive progress.
        finish(graph, labels, result);
        return;
    };
    descend(graph, labels, &partition.left, result);
    descend(graph, labels, &partition.right, result);
    let (separator_graph, separator_labels) = induced(graph, labels, &partition.separator);
    finish(&separator_graph, &separator_labels, result);
}

fn finish(graph: &[Vec<usize>], labels: &[usize], result: &mut Vec<usize>) {
    result.extend(
        approximate_minimum_degree(graph)
            .into_iter()
            .map(|i| labels[i]),
    );
}

fn descend(graph: &[Vec<usize>], labels: &[usize], vertices: &[usize], result: &mut Vec<usize>) {
    if vertices.is_empty() {
        return;
    }
    if vertices.len() == 1 {
        result.push(labels[vertices[0]]);
        return;
    }
    let (subgraph, sublabels) = induced(graph, labels, vertices);
    recurse(&subgraph, &sublabels, result);
}

fn induced(
    graph: &[Vec<usize>],
    labels: &[usize],
    vertices: &[usize],
) -> (Vec<Vec<usize>>, Vec<usize>) {
    // Disconnected graphs can contain millions of tiny components. Clearing
    // a parent-sized map once per component would turn that case quadratic.
    if vertices.len() <= LEAF_SIZE {
        let mut sorted = vertices.to_vec();
        sorted.sort_unstable();
        let adjacency = sorted
            .iter()
            .map(|&v| {
                graph[v]
                    .iter()
                    .filter_map(|w| sorted.binary_search(w).ok())
                    .collect()
            })
            .collect();
        return (adjacency, sorted.iter().map(|&v| labels[v]).collect());
    }
    let mut local = vec![usize::MAX; graph.len()];
    for (i, &v) in vertices.iter().enumerate() {
        local[v] = i;
    }
    let adjacency = vertices
        .iter()
        .map(|&v| {
            graph[v]
                .iter()
                .filter_map(|&w| (local[w] != usize::MAX).then_some(local[w]))
                .collect()
        })
        .collect();
    (adjacency, vertices.iter().map(|&v| labels[v]).collect())
}

fn components(graph: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; graph.len()];
    let mut result = Vec::new();
    for root in 0..graph.len() {
        if seen[root] {
            continue;
        }
        seen[root] = true;
        let mut queue = vec![root];
        let mut head = 0;
        while head < queue.len() {
            let v = queue[head];
            head += 1;
            for &w in &graph[v] {
                if !seen[w] {
                    seen[w] = true;
                    queue.push(w);
                }
            }
        }
        result.push(queue);
    }
    result
}

struct Partition {
    left: Vec<usize>,
    right: Vec<usize>,
    separator: Vec<usize>,
}

/// Return BFS distances and a minimum-degree vertex in the last level.
fn levels(graph: &[Vec<usize>], root: usize) -> (Vec<usize>, Vec<usize>, usize) {
    let mut distance = vec![usize::MAX; graph.len()];
    distance[root] = 0;
    let mut widths = vec![1usize];
    let mut queue = Vec::with_capacity(graph.len());
    queue.push(root);
    let mut head = 0;
    let mut peripheral = root;
    while head < queue.len() {
        let v = queue[head];
        head += 1;
        if distance[v] > distance[peripheral]
            || (distance[v] == distance[peripheral]
                && (graph[v].len(), v) < (graph[peripheral].len(), peripheral))
        {
            peripheral = v;
        }
        for &w in &graph[v] {
            if distance[w] == usize::MAX {
                distance[w] = distance[v] + 1;
                if widths.len() <= distance[w] {
                    widths.push(0);
                }
                widths[distance[w]] += 1;
                queue.push(w);
            }
        }
    }
    (distance, widths, peripheral)
}

fn separator(graph: &[Vec<usize>]) -> Option<Partition> {
    let n = graph.len();
    let start = (0..n).min_by_key(|&v| (graph[v].len(), v))?;
    let (_, _, first) = levels(graph, start);
    let (initial, _, second) = levels(graph, first);

    // The two diameter-end searches are complemented by two distant vertices
    // in the middle level. They avoid depending on an arbitrary initial label
    // when a mesh has several equally distant peripheral corners.
    let middle = initial[second] / 2;
    let middle_root = (0..n)
        .filter(|&v| initial[v] == middle)
        .min_by_key(|&v| (graph[v].len(), v))
        .unwrap_or(first);
    let (_, _, third) = levels(graph, middle_root);
    let (_, _, fourth) = levels(graph, third);
    let mut roots = vec![first, second, third, fourth];
    roots.sort_unstable();
    roots.dedup();

    let mut best: Option<(f64, usize, Vec<usize>)> = None;
    let mut distance_maps = Vec::with_capacity(roots.len());
    for root in roots {
        let (distance, widths, _) = levels(graph, root);
        distance_maps.push(distance.clone());
        let mut before = 0;
        let mut candidate: Option<(f64, usize)> = None;
        for (level, &width) in widths.iter().enumerate() {
            let after = n - before - width;
            // Strict 1/4-3/4 balance bounds the recursion depth even on graphs
            // where the smallest level is close to an endpoint.
            if before >= n / 4 && after >= n / 4 && width < n / 4 {
                let balance = (before as f64 * after as f64).sqrt() / n as f64;
                let score = width as f64 / balance;
                if candidate.is_none_or(|(s, _)| score < s) {
                    candidate = Some((score, level));
                }
            }
            before += width;
        }
        if let Some((score, level)) = candidate
            && best.as_ref().is_none_or(|(s, _, _)| score < *s)
        {
            best = Some((score, level, distance));
        }
    }
    let (_, cut, distance) = best?;
    let mut partition = Partition {
        left: Vec::new(),
        right: Vec::new(),
        separator: Vec::new(),
    };
    for (v, &d) in distance.iter().enumerate() {
        match d.cmp(&cut) {
            std::cmp::Ordering::Less => partition.left.push(v),
            std::cmp::Ordering::Equal => partition.separator.push(v),
            std::cmp::Ordering::Greater => partition.right.push(v),
        }
    }
    // Replace the full level by a minimum vertex cover of the bipartite
    // graph between this level and its successor. The cover cannot be larger
    // than the full level; mixed-level separators help irregular stencils.
    refine_separator(graph, &distance, cut, &mut partition);
    let mut score = partition_score(&partition, n);
    for i in 0..distance_maps.len() {
        for j in i + 1..distance_maps.len() {
            if let Some(candidate) =
                difference_separator(graph, &distance_maps[i], &distance_maps[j])
            {
                let candidate_score = partition_score(&candidate, n);
                if candidate_score < score {
                    score = candidate_score;
                    partition = candidate;
                }
            }
        }
    }
    Some(partition)
}

fn partition_score(partition: &Partition, n: usize) -> f64 {
    partition.separator.len() as f64 * n as f64
        / (partition.left.len() as f64 * partition.right.len() as f64).sqrt()
}

/// Distance differences have edge variation at most two, so all balanced
/// thresholds can be scored in O(vertices + edges + graph diameter) work.
fn difference_separator(graph: &[Vec<usize>], a: &[usize], b: &[usize]) -> Option<Partition> {
    let n = graph.len();
    let minimum = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| a as isize - b as isize)
        .min()?;
    let potential: Vec<usize> = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| (a as isize - b as isize - minimum) as usize)
        .collect();
    let range = potential.iter().copied().max()? + 1;
    let mut widths = vec![0usize; range];
    let mut left_boundary = vec![0usize; range];
    let mut right_boundary = vec![0usize; range];
    for v in 0..n {
        let value = potential[v];
        widths[value] += 1;
        let mut lo = value;
        let mut hi = value;
        for &w in &graph[v] {
            lo = lo.min(potential[w]);
            hi = hi.max(potential[w]);
        }
        for count in &mut left_boundary[value..hi] {
            *count += 1;
        }
        for count in &mut right_boundary[lo..value] {
            *count += 1;
        }
    }
    let mut best = None;
    let mut left = 0;
    for cut in 0..range.saturating_sub(1) {
        left += widths[cut];
        let right = n - left;
        // Leave enough balance slack for either side of the vertex cover.
        if left < n / 4 + left_boundary[cut] || right < n / 4 + right_boundary[cut] {
            continue;
        }
        let boundary = left_boundary[cut].min(right_boundary[cut]);
        if boundary >= n / 4 {
            continue;
        }
        let score = boundary as f64 * n as f64 / (left as f64 * right as f64).sqrt();
        if best.is_none_or(|(old, _)| score < old) {
            best = Some((score, cut));
        }
    }
    let (_, cut) = best?;
    covered_partition(graph, &potential, cut)
}

/// A minimum cover of crossing edges deletes every edge between the sides,
/// regardless of how many potential levels one graph edge crosses.
fn covered_partition(graph: &[Vec<usize>], potential: &[usize], cut: usize) -> Option<Partition> {
    let n = graph.len();
    let mut left_front = Vec::new();
    let mut right_front = Vec::new();
    for v in 0..n {
        let left = potential[v] <= cut;
        if graph[v].iter().any(|&w| (potential[w] <= cut) != left) {
            if left {
                left_front.push(v);
            } else {
                right_front.push(v);
            }
        }
    }
    let mut right_local = vec![usize::MAX; n];
    for (i, &v) in right_front.iter().enumerate() {
        right_local[v] = i;
    }
    let edges: Vec<Vec<usize>> = left_front
        .iter()
        .map(|&v| {
            graph[v]
                .iter()
                .filter_map(|&w| (right_local[w] != usize::MAX).then_some(right_local[w]))
                .collect()
        })
        .collect();
    let (reached_left, reached_right) = minimum_cover_reach(&edges, right_front.len());
    let mut deleted = vec![false; n];
    for (i, &v) in left_front.iter().enumerate() {
        deleted[v] = !reached_left[i];
    }
    for (i, &v) in right_front.iter().enumerate() {
        deleted[v] = reached_right[i];
    }
    let mut result = Partition {
        left: Vec::new(),
        right: Vec::new(),
        separator: Vec::new(),
    };
    for v in 0..n {
        if deleted[v] {
            result.separator.push(v);
        } else if potential[v] <= cut {
            result.left.push(v);
        } else {
            result.right.push(v);
        }
    }
    (result.left.len() >= n / 4 && result.right.len() >= n / 4).then_some(result)
}

fn refine_separator(
    graph: &[Vec<usize>],
    distance: &[usize],
    cut: usize,
    partition: &mut Partition,
) {
    let left_front = &partition.separator;
    let right_front: Vec<usize> = partition
        .right
        .iter()
        .copied()
        .filter(|&v| distance[v] == cut + 1)
        .collect();
    let mut right_local = vec![usize::MAX; graph.len()];
    for (i, &v) in right_front.iter().enumerate() {
        right_local[v] = i;
    }
    let edges: Vec<Vec<usize>> = left_front
        .iter()
        .map(|&v| {
            graph[v]
                .iter()
                .filter_map(|&w| (right_local[w] != usize::MAX).then_some(right_local[w]))
                .collect()
        })
        .collect();
    let (reached_left, reached_right) = minimum_cover_reach(&edges, right_front.len());
    let right_removed = reached_right.iter().filter(|&&r| r).count();
    if partition.right.len() - right_removed < graph.len() / 4 {
        return;
    }
    let mut separator = Vec::new();
    for (u, &v) in left_front.iter().enumerate() {
        if reached_left[u] {
            partition.left.push(v);
        } else {
            separator.push(v);
        }
    }
    partition.right.retain(|&v| {
        if right_local[v] != usize::MAX && reached_right[right_local[v]] {
            separator.push(v);
            false
        } else {
            true
        }
    });
    partition.separator = separator;
}

fn minimum_cover_reach(edges: &[Vec<usize>], right_count: usize) -> (Vec<bool>, Vec<bool>) {
    let (matched_left, matched_right) = maximum_matching(edges, right_count);
    // Konig: start alternating paths at unmatched left vertices. A minimum
    // cover is (left not reached) union (right reached).
    let mut reached_left = vec![false; edges.len()];
    let mut reached_right = vec![false; right_count];
    let mut queue = Vec::new();
    for (u, &partner) in matched_left.iter().enumerate() {
        if partner == usize::MAX {
            reached_left[u] = true;
            queue.push(u);
        }
    }
    let mut head = 0;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        for &v in &edges[u] {
            if matched_left[u] == v || reached_right[v] {
                continue;
            }
            reached_right[v] = true;
            let next = matched_right[v];
            if next != usize::MAX && !reached_left[next] {
                reached_left[next] = true;
                queue.push(next);
            }
        }
    }
    (reached_left, reached_right)
}

fn maximum_matching(edges: &[Vec<usize>], right_count: usize) -> (Vec<usize>, Vec<usize>) {
    fn augment(
        u: usize,
        edges: &[Vec<usize>],
        left: &mut [usize],
        right: &mut [usize],
        distance: &mut [usize],
    ) -> bool {
        for &v in &edges[u] {
            let next = right[v];
            if next == usize::MAX
                || (distance[next] == distance[u] + 1
                    && augment(next, edges, left, right, distance))
            {
                left[u] = v;
                right[v] = u;
                return true;
            }
        }
        distance[u] = usize::MAX;
        false
    }
    let mut left = vec![usize::MAX; edges.len()];
    let mut right = vec![usize::MAX; right_count];
    let mut distance = vec![usize::MAX; edges.len()];
    loop {
        let mut queue = Vec::new();
        for u in 0..left.len() {
            if left[u] == usize::MAX {
                distance[u] = 0;
                queue.push(u);
            } else {
                distance[u] = usize::MAX;
            }
        }
        let mut head = 0;
        let mut found = false;
        while head < queue.len() {
            let u = queue[head];
            head += 1;
            for &v in &edges[u] {
                let next = right[v];
                if next == usize::MAX {
                    found = true;
                } else if distance[next] == usize::MAX {
                    distance[next] = distance[u] + 1;
                    queue.push(next);
                }
            }
        }
        if !found {
            break;
        }
        for u in 0..left.len() {
            if left[u] == usize::MAX {
                augment(u, edges, &mut left, &mut right, &mut distance);
            }
        }
    }
    (left, right)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(nx: usize, ny: usize, nz: usize) -> Vec<Vec<usize>> {
        let mut graph = vec![Vec::new(); nx * ny * nz];
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let v = x + nx * (y + ny * z);
                    for w in [
                        (x + 1 < nx).then_some(v + 1),
                        (y + 1 < ny).then_some(v + nx),
                        (z + 1 < nz).then_some(v + nx * ny),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        graph[v].push(w);
                        graph[w].push(v);
                    }
                }
            }
        }
        graph
    }

    #[test]
    fn balanced_mesh_separator_has_no_crossing_edge() {
        let graph = grid(11, 13, 15);
        let partition = separator(&graph).expect("mesh level separator");
        assert!(partition.left.len() >= graph.len() / 4);
        assert!(partition.right.len() >= graph.len() / 4);
        let mut side = vec![0u8; graph.len()];
        for &v in &partition.left {
            side[v] = 1;
        }
        for &v in &partition.right {
            side[v] = 2;
        }
        assert!(graph.iter().enumerate().all(|(v, row)| {
            row.iter()
                .all(|&w| side[v] == 0 || side[w] == 0 || side[v] == side[w])
        }));
    }

    #[test]
    fn distance_difference_can_recover_a_plane() {
        let graph = grid(21, 23, 25);
        let (a, _, _) = levels(&graph, 0);
        // These two corners differ in z only; the difference of their
        // distances is an axial coordinate despite each distance being a
        // Manhattan sum of three coordinates.
        let (b, _, _) = levels(&graph, 21 * 23 * 24);
        let cut = difference_separator(&graph, &a, &b).expect("axial separator");
        assert_eq!(cut.separator.len(), 21 * 23);
        let best = separator(&graph).expect("multistart separator");
        eprintln!("21x23x25 root separator {}", best.separator.len());
    }

    #[test]
    fn cover_refinement_shrinks_a_level_and_matching_reassigns_partners() {
        let (left, right) = maximum_matching(&[vec![0, 1], vec![0]], 2);
        assert_eq!(left.iter().filter(|&&v| v != usize::MAX).count(), 2);
        assert_eq!(right.iter().filter(|&&v| v != usize::MAX).count(), 2);

        let mut graph = vec![Vec::new(); 12];
        for v in 3..6 {
            graph[v].push(6);
            graph[6].push(v);
        }
        let distance = vec![0, 0, 0, 1, 1, 1, 2, 3, 3, 3, 3, 3];
        let mut partition = Partition {
            left: vec![0, 1, 2],
            separator: vec![3, 4, 5],
            right: vec![6, 7, 8, 9, 10, 11],
        };
        refine_separator(&graph, &distance, 1, &mut partition);
        assert_eq!(partition.separator, vec![6]);
        assert_eq!(partition.left, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(partition.right, vec![7, 8, 9, 10, 11]);
    }

    #[test]
    fn order_is_deterministic_permutation_for_mesh_and_disconnected_graph() {
        let mut graph = grid(9, 10, 11);
        let offset = graph.len();
        graph.extend(
            grid(8, 9, 10)
                .into_iter()
                .map(|row| row.into_iter().map(|w| w + offset).collect::<Vec<_>>()),
        );
        graph.push(Vec::new());
        let order = nested_dissection(&graph);
        assert_eq!(order, nested_dissection(&graph));
        let mut sorted = order;
        sorted.sort_unstable();
        assert_eq!(sorted, (0..graph.len()).collect::<Vec<_>>());
    }

    #[test]
    fn dense_and_empty_graphs_finish() {
        assert!(nested_dissection(&[]).is_empty());
        let n = 400;
        let graph: Vec<Vec<usize>> = (0..n)
            .map(|v| (0..n).filter(|&w| w != v).collect())
            .collect();
        let mut order = nested_dissection(&graph);
        order.sort_unstable();
        assert_eq!(order, (0..n).collect::<Vec<_>>());
    }
}
