use metaclaw_fem::solve::Preconditioner;
use metaclaw_fem::solve::krylov::{KrylovOptions, gmres};
use metaclaw_fem::solve::precond::{BlockJacobi, IdentityPreconditioner, Jacobi};
use metaclaw_fem::sparse::Csr;
use metaclaw_fem::sparse::pattern::{color_elements, element_pattern};
use metaclaw_fem::{C64, FemError, Result, par};
use std::collections::BTreeSet;
use std::time::Instant;

const ZERO: C64 = C64::new(0.0, 0.0);
const ONE: C64 = C64::new(1.0, 0.0);

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn real(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    }

    fn complex(&mut self) -> C64 {
        C64::new(self.real(), self.real())
    }
}

fn random_matrix(nrows: usize, ncols: usize, count: usize, seed: u64) -> Csr<C64> {
    let mut rng = SplitMix64(seed);
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut values = Vec::new();
    for _ in 0..count {
        rows.push((rng.next() % nrows as u64) as u32);
        cols.push((rng.next() % ncols as u64) as u32);
        values.push(rng.complex());
    }
    Csr::from_triplets(nrows, ncols, &rows, &cols, &values).unwrap()
}

fn diagonally_dominant(n: usize, width: usize) -> Csr<C64> {
    let mut rng = SplitMix64(42);
    let mut rows = Vec::with_capacity(n * width);
    let mut cols = Vec::with_capacity(n * width);
    let mut values = Vec::with_capacity(n * width);
    for row in 0..n {
        for offset in 0..width {
            rows.push(row as u32);
            cols.push(((row + offset) % n) as u32);
            let mut value = rng.complex();
            if offset == 0 {
                value.re += width as f64;
            }
            values.push(value);
        }
    }
    Csr::from_triplets(n, n, &rows, &cols, &values).unwrap()
}

fn rhs(n: usize) -> Vec<C64> {
    let mut rng = SplitMix64(65);
    (0..n).map(|_| rng.complex()).collect()
}

fn assert_close(actual: C64, expected: C64) {
    assert!((actual - expected).norm() < 1e-12, "{actual} vs {expected}");
}

fn complex_bits(values: &[C64]) -> Vec<[u64; 2]> {
    values
        .iter()
        .map(|value| [value.re.to_bits(), value.im.to_bits()])
        .collect()
}

#[test]
fn from_triplets_sums_duplicates_and_sorts() {
    let a = Csr::from_triplets(
        3,
        4,
        &[1, 0, 1, 1, 0, 1, 1],
        &[3, 2, 3, 0, 0, 3, 1],
        &[1e16, 2.0, -1e16, 4.0, 5.0, 1.0, 0.0],
    )
    .unwrap();
    a.validate().unwrap();
    assert_eq!(a.indptr, [0, 2, 5, 5]);
    assert_eq!(a.indices, [0, 2, 0, 1, 3]);
    assert_eq!(a.data, [5.0, 2.0, 4.0, 0.0, 1.0]);
    assert_eq!(a.diagonal(), [5.0, 0.0, 0.0]);
    assert_eq!(a.nnz(), 5);
    assert!(matches!(
        Csr::from_triplets(1, 1, &[1], &[0], &[0.0]),
        Err(FemError::Invalid(_))
    ));
    assert!(matches!(
        Csr::from_triplets(1, 1, &[0], &[], &[0.0]),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn validate_rejects_bad_forms() {
    let good = Csr::from_triplets(2, 3, &[0, 0, 1], &[0, 2, 1], &[1.0, 2.0, 3.0]).unwrap();
    for ptr in [
        vec![0, 3],
        vec![1, 2, 3],
        vec![0, 3, 2],
        vec![0, 4, 3],
        vec![0, 2, 4],
    ] {
        let mut a = good.clone();
        a.indptr = ptr;
        assert!(matches!(a.validate(), Err(FemError::Invalid(_))));
    }
    for indices in [vec![0, 2], vec![2, 0, 1], vec![0, 0, 1], vec![0, 3, 1]] {
        let mut a = good.clone();
        a.indices = indices;
        assert!(matches!(a.validate(), Err(FemError::Invalid(_))));
    }
}

#[test]
fn matvec_and_conj_transpose_match_dense() {
    let (m, n) = (15, 21);
    let a = random_matrix(m, n, 125, 3);
    let dense = a.to_dense().unwrap();
    let x = rhs(n);
    let mut y = vec![ZERO; m];
    a.matvec(&x, &mut y).unwrap();
    for (row, &actual) in dense.chunks_exact(n).zip(&y) {
        assert_close(actual, row.iter().zip(&x).map(|(&a, &b)| a * b).sum());
    }
    let x = rhs(m);
    let mut y = vec![ZERO; n];
    a.matvec_conj_transpose(&x, &mut y).unwrap();
    for (j, &actual) in y.iter().enumerate() {
        assert_close(
            actual,
            dense
                .chunks_exact(n)
                .zip(&x)
                .map(|(row, &x)| row[j].conj() * x)
                .sum(),
        );
    }
}

#[test]
fn matvec_bitwise_identical_across_threads() {
    let a = diagonally_dominant(10_000, 20);
    assert_eq!(a.nnz(), 200_000);
    let x = rhs(a.ncols);
    let run = |threads| {
        par::with_threads(threads, || {
            let mut y = vec![ZERO; a.nrows];
            a.matvec(&x, &mut y).unwrap();
            complex_bits(&y)
        })
        .unwrap()
    };
    let reference = run(1);
    for threads in [4, 16] {
        assert_eq!(run(threads), reference);
    }
}

#[test]
fn transpose_submatrix_add_matmul_match_dense() {
    let (m, n, p) = (13, 9, 17);
    let a = random_matrix(m, n, 85, 5);
    let b = random_matrix(m, n, 85, 17);
    let c = random_matrix(n, p, 100, 19);
    let ad = a.to_dense().unwrap();
    let bd = b.to_dense().unwrap();
    let cd = c.to_dense().unwrap();
    let transposed = a.transpose().to_dense().unwrap();
    let adjoint = a.conj_transpose().to_dense().unwrap();
    for (i, row) in ad.chunks_exact(n).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            assert_eq!(transposed[j * m + i], value);
            assert_eq!(adjoint[j * m + i], value.conj());
        }
    }
    let rows = [0, 3, 4, 11];
    let cols = [2, 3, 7];
    let sub = a.submatrix(&rows, &cols).unwrap().to_dense().unwrap();
    for (i, &row) in rows.iter().enumerate() {
        for (j, &col) in cols.iter().enumerate() {
            assert_eq!(sub[i * cols.len() + j], ad[row as usize * n + col as usize]);
        }
    }
    let alpha = C64::new(0.5, 0.75);
    let beta = C64::new(-2.0, 0.3);
    let sum = a.add_scaled(alpha, &b, beta).unwrap();
    for ((actual, a), b) in sum.to_dense().unwrap().into_iter().zip(&ad).zip(&bd) {
        assert_close(actual, alpha * a + beta * b);
    }
    let cancelled = a.add_scaled(ONE, &a, -ONE).unwrap();
    assert_eq!(cancelled.indices, a.indices);
    assert_eq!(cancelled.indptr, a.indptr);
    assert_eq!(cancelled.max_abs(), 0.0);
    let product = a.matmul(&c).unwrap().to_dense().unwrap();
    for (i, row) in product.chunks_exact(p).enumerate() {
        for (j, &actual) in row.iter().enumerate() {
            assert_close(actual, (0..n).map(|k| ad[i * n + k] * cd[k * p + j]).sum());
        }
    }
}

fn random_elements(ndof: u32, elements: usize) -> (Vec<usize>, Vec<u32>) {
    let mut rng = SplitMix64(2026);
    let mut ptr = vec![0];
    let mut dofs = Vec::new();
    for _ in 0..elements {
        let count = 6 + rng.next() as usize % 25;
        let mut seen = BTreeSet::new();
        while seen.len() < count {
            let dof = (rng.next() % u64::from(ndof)) as u32;
            if seen.insert(dof) {
                dofs.push(dof);
            }
        }
        ptr.push(dofs.len());
    }
    (ptr, dofs)
}

#[test]
fn element_pattern_union_of_blocks() {
    let ndof = 2049;
    let (ptr, dofs) = random_elements(ndof as u32, 400);
    let mut expected = vec![BTreeSet::new(); ndof];
    for pair in ptr.windows(2) {
        let block = &dofs[pair[0]..pair[1]];
        for &row in block {
            expected[row as usize].extend(block.iter().copied());
        }
    }
    let pattern = element_pattern(ndof, &ptr, &dofs).unwrap();
    for (pair, row) in pattern.indptr.windows(2).zip(expected) {
        assert!(pattern.indices[pair[0]..pair[1]].iter().copied().eq(row));
    }
    assert!(matches!(
        element_pattern(2, &[0, 2], &[1, 1]),
        Err(FemError::Invalid(_))
    ));
}

#[test]
fn pattern_position_finds_every_entry() {
    let (ptr, dofs) = random_elements(137, 30);
    let pattern = element_pattern(138, &ptr, &dofs).unwrap();
    for (row, pair) in pattern.indptr.windows(2).enumerate() {
        for position in pair[0]..pair[1] {
            assert_eq!(
                pattern.position(row as u32, pattern.indices[position]),
                Some(position)
            );
        }
    }
    assert_eq!(pattern.position(137, 137), None);
    assert_eq!(pattern.position(138, 0), None);
    let zero = pattern.to_csr_zeros::<f64>();
    zero.validate().unwrap();
    assert_eq!(zero.nnz(), pattern.nnz());
    assert_eq!(zero.max_abs(), 0.0);
}

#[test]
fn coloring_valid_deterministic_and_bounded() {
    let (ptr, dofs) = random_elements(152, 220);
    let vertices: Vec<BTreeSet<u32>> = ptr
        .windows(2)
        .map(|pair| dofs[pair[0]..pair[1]].iter().copied().collect())
        .collect();
    let colors = color_elements(152, &ptr, &dofs).unwrap();
    assert_eq!(colors, color_elements(152, &ptr, &dofs).unwrap());
    let mut assignments = vec![usize::MAX; vertices.len()];
    for (color, elements) in colors.iter().enumerate() {
        assert!(elements.windows(2).all(|pair| pair[0] < pair[1]));
        let mut used = BTreeSet::new();
        for &element in elements {
            let element = element as usize;
            assert_eq!(assignments[element], usize::MAX);
            assignments[element] = color;
            assert!(vertices[element].iter().all(|&dof| used.insert(dof)));
        }
    }
    let max_degree = vertices
        .iter()
        .enumerate()
        .map(|(i, element)| {
            let mut earlier_colors = BTreeSet::new();
            let mut degree = 0;
            for (j, other) in vertices.iter().enumerate() {
                if j != i && !element.is_disjoint(other) {
                    degree += 1;
                    if j < i {
                        earlier_colors.insert(assignments[j]);
                    }
                }
            }
            assert_eq!(
                Some(assignments[i]),
                (0..colors.len()).find(|c| !earlier_colors.contains(c))
            );
            degree
        })
        .max()
        .unwrap();
    assert!(colors.len() <= max_degree + 1);

    let clique = color_elements(1, &(0..=70).collect::<Vec<_>>(), &[0; 70]).unwrap();
    assert_eq!(clique, (0..70).map(|i| vec![i]).collect::<Vec<_>>());
}

#[test]
fn gmres_identity_converges_in_one_iteration() {
    let b = rhs(31);
    let a = Csr::identity(b.len());
    let mut m = IdentityPreconditioner { n: b.len() };
    let result = gmres(&a, &b, None, Some(&mut m), &KrylovOptions::default()).unwrap();
    assert!(result.converged);
    assert_eq!(result.iterations, 1);
    assert!(result.true_relative_residual <= 1e-10);
    for (&actual, &expected) in result.x.iter().zip(&b) {
        assert_close(actual, expected);
    }
}

#[test]
fn gmres_complex_nonsymmetric_converges() {
    let n = 2000;
    let a = diagonally_dominant(n, 10);
    let b = rhs(n);
    let opts = KrylovOptions {
        restart: 3,
        ..KrylovOptions::default()
    };
    let result = gmres(&a, &b, None, None, &opts).unwrap();
    assert!(result.converged);
    assert!(result.restarts > 0);
    assert!(result.true_relative_residual <= 1e-10);
    assert_eq!(result.residual_history.len(), result.iterations);
    let residual = a.residual_norm(&result.x, &b).unwrap();
    let bnorm = b.iter().map(C64::norm_sqr).sum::<f64>().sqrt();
    assert!((residual / bnorm - result.true_relative_residual).abs() < 1e-15);
}

#[test]
fn gmres_reports_not_converged_at_limit() {
    let a = diagonally_dominant(40, 4);
    let b = rhs(40);
    let opts = KrylovOptions {
        max_iterations: 1,
        ..KrylovOptions::default()
    };
    let result = gmres(&a, &b, None, None, &opts).unwrap();
    assert!(!result.converged);
    assert_eq!(result.iterations, 1);
    assert!(result.true_relative_residual > opts.rtol);
    let singular = gmres(&Csr::zeros(40, 40), &b, None, None, &opts).unwrap();
    assert!(!singular.converged);
    assert_eq!(singular.true_relative_residual, 1.0);
}

struct AlternatingJacobi {
    first: Jacobi,
    second: Jacobi,
    calls: usize,
}

impl Preconditioner<C64> for AlternatingJacobi {
    fn n(&self) -> usize {
        self.first.n()
    }

    fn apply(&mut self, r: &[C64], z: &mut [C64]) -> Result<()> {
        let jacobi = if self.calls.is_multiple_of(2) {
            &mut self.first
        } else {
            &mut self.second
        };
        self.calls += 1;
        jacobi.apply(r, z)
    }
}

#[test]
fn fgmres_with_varying_preconditioner() {
    let a = diagonally_dominant(500, 8);
    let mut scaled = a.clone();
    scaled.scale(C64::new(2.0, -0.5));
    let mut m = AlternatingJacobi {
        first: Jacobi::new(&a).unwrap(),
        second: Jacobi::new(&scaled).unwrap(),
        calls: 0,
    };
    let opts = KrylovOptions {
        flexible: true,
        ..KrylovOptions::default()
    };
    let result = gmres(&a, &rhs(500), None, Some(&mut m), &opts).unwrap();
    assert!(result.converged);
    assert!(result.true_relative_residual <= 1e-10);
    assert!(m.calls > 1);
    assert_eq!(m.calls, result.iterations);
}

#[test]
fn gmres_history_bitwise_identical_across_threads() {
    let a = diagonally_dominant(4500, 5);
    let b = rhs(4500);
    let run = |threads| {
        par::with_threads(threads, || {
            gmres(&a, &b, None, None, &KrylovOptions::default()).unwrap()
        })
        .unwrap()
    };
    let reference = run(1);
    assert!(reference.converged);
    for threads in [4, 16] {
        let result = run(threads);
        assert_eq!(result.iterations, reference.iterations);
        assert_eq!(result.restarts, reference.restarts);
        assert!(result.converged);
        assert_eq!(
            result.true_relative_residual.to_bits(),
            reference.true_relative_residual.to_bits()
        );
        assert!(
            result
                .residual_history
                .iter()
                .map(|x| x.to_bits())
                .eq(reference.residual_history.iter().map(|x| x.to_bits()))
        );
        assert_eq!(complex_bits(&result.x), complex_bits(&reference.x));
    }
}

#[test]
fn jacobi_refuses_zero_diagonal() {
    let a = Csr::from_triplets(2, 2, &[0, 1], &[0, 1], &[ONE, ZERO]).unwrap();
    assert!(matches!(Jacobi::new(&a), Err(FemError::Numerical(_))));
    let a = Csr::from_triplets(2, 2, &[0, 1], &[1, 0], &[ONE, ONE]).unwrap();
    assert!(matches!(Jacobi::new(&a), Err(FemError::Numerical(_))));
}

#[test]
fn block_jacobi_exact_on_block_diagonal_matrix() {
    let a = Csr::from_triplets(
        5,
        5,
        &[0, 2, 1, 1, 3, 3, 4],
        &[2, 0, 1, 3, 1, 3, 4],
        &[
            C64::new(2.0, 3.0),
            C64::new(1.0, -1.0),
            ONE,
            -ONE,
            ONE,
            ONE,
            C64::new(3.0, 1.0),
        ],
    )
    .unwrap();
    let mut m = BlockJacobi::new(&a, &[vec![0, 2], vec![1, 3]]).unwrap();
    let result = gmres(&a, &rhs(5), None, Some(&mut m), &KrylovOptions::default()).unwrap();
    assert!(result.converged);
    assert_eq!(result.iterations, 1);
    assert!(result.true_relative_residual <= 1e-10);
    for blocks in [
        vec![vec![0, 2], vec![2]],
        vec![vec![2, 0]],
        vec![vec![0, 9]],
    ] {
        assert!(matches!(
            BlockJacobi::new(&a, &blocks),
            Err(FemError::Invalid(_))
        ));
    }
}

#[test]
fn zero_rhs_returns_zero() {
    let a = Csr::identity(3);
    let result = gmres(
        &a,
        &[ZERO; 3],
        Some(&[ONE; 3]),
        None,
        &KrylovOptions::default(),
    )
    .unwrap();
    assert!(result.converged);
    assert_eq!(result.iterations, 0);
    assert_eq!(result.restarts, 0);
    assert!(result.residual_history.is_empty());
    assert_eq!(result.true_relative_residual, 0.0);
    assert_eq!(result.x, [ZERO; 3]);
}

#[test]
#[ignore]
fn bench_matvec_and_pattern() {
    let a = diagonally_dominant(100_000, 50);
    assert_eq!(a.nnz(), 5_000_000);
    let x = rhs(a.ncols);
    for threads in [1, 4, 16] {
        par::with_threads(threads, || {
            let mut y = vec![ZERO; a.nrows];
            let start = Instant::now();
            a.matvec(&x, &mut y).unwrap();
            println!(
                "matvec at {threads} threads: {:.3} ms",
                start.elapsed().as_secs_f64() * 1000.0
            );
            std::hint::black_box(y);
        })
        .unwrap();
    }
    let elements = 500_000;
    let width = 30;
    let ptr: Vec<_> = (0..=elements).map(|i| i * width).collect();
    let dofs: Vec<_> = (0..elements)
        .flat_map(|i| (0..width).map(move |offset| (i + offset) as u32))
        .collect();
    par::with_threads(4, || {
        let start = Instant::now();
        let pattern = element_pattern(elements + width - 1, &ptr, &dofs).unwrap();
        println!(
            "element_pattern at 4 threads: {:.3} ms",
            start.elapsed().as_secs_f64() * 1000.0
        );
        std::hint::black_box(pattern);
    })
    .unwrap();
}
