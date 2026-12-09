use metaclaw_fem::mesh::{predicates as fast, predicates_exact as exact};
use metaclaw_fem::{Point2, Point3};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut word = self.0;
        word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^ (word >> 31)
    }

    fn below(&mut self, bound: u64) -> u64 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let word = self.next();
            if word >= threshold {
                return word % bound;
            }
        }
    }

    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        let width = i64::from(hi) - i64::from(lo) + 1;
        (i64::from(lo) + self.below(width as u64) as i64) as i32
    }

    fn index(&mut self, len: usize) -> usize {
        self.below(len as u64) as usize
    }

    fn points<const DIM: usize, const N: usize>(&mut self) -> [[f64; DIM]; N] {
        std::array::from_fn(|_| {
            std::array::from_fn(|_| (self.next() >> 11) as f64 / 4_503_599_627_370_496.0 - 1.0)
        })
    }

    fn distinct<T: Copy + Default + PartialEq, const N: usize>(
        &mut self,
        mut draw: impl FnMut(&mut Self) -> T,
    ) -> [T; N] {
        let mut values = [T::default(); N];
        let mut filled = 0;
        while filled < N {
            let value = draw(self);
            if !values[..filled].contains(&value) {
                values[filled] = value;
                filled += 1;
            }
        }
        values
    }

    fn perturbed<const DIM: usize, const N: usize>(
        &mut self,
        generate: impl FnOnce(&mut Self) -> [[i32; DIM]; N],
        transform: impl Fn(f64) -> f64,
    ) -> [[f64; DIM]; N] {
        let grid = generate(self);
        let mut points = grid.map(|point| point.map(|x| transform(f64::from(x))));
        let point = self.index(N);
        let axis = self.index(DIM);
        let steps = i64::from(self.range(-4, 4));
        points[point][axis] = nudge(points[point][axis], steps);
        points
    }
}

fn sign(value: f64) -> i8 {
    assert!(value.is_finite(), "nonfinite determinant: {value}");
    i8::from(value > 0.0) - i8::from(value < 0.0)
}

fn check_orient2d(points: [Point2; 3]) {
    let [a, b, c] = points;
    assert_eq!(
        sign(fast::orient2d(a, b, c)),
        sign(exact::orient2d(a, b, c)),
        "{points:?}"
    );
}

fn check_orient3d(points: [Point3; 4]) {
    let [a, b, c, d] = points;
    assert_eq!(
        sign(fast::orient3d(a, b, c, d)),
        sign(exact::orient3d(a, b, c, d)),
        "{points:?}"
    );
}

fn check_incircle(points: [Point2; 4]) {
    let [a, b, c, d] = points;
    assert_eq!(
        sign(fast::incircle(a, b, c, d)),
        sign(exact::incircle(a, b, c, d)),
        "{points:?}"
    );
}

fn check_insphere(points: [Point3; 5]) {
    let [a, b, c, d, e] = points;
    assert_eq!(
        sign(fast::insphere(a, b, c, d, e)),
        sign(exact::insphere(a, b, c, d, e)),
        "{points:?}"
    );
}

#[test]
fn sign_conventions_match_exact_reference() {
    let (o, x, y) = ([0.0; 2], [1.0, 0.0], [0.0, 1.0]);
    check_orient2d([o, x, y]);
    check_orient2d([o, [1.0; 2], [2.0; 2]]);
    check_orient2d([[0.5; 2], [12.0; 2], [24.0; 2]]);
    check_orient2d([[0.5; 2], [12.0; 2], [24.0, 24.0 + f64::EPSILON * 32.0]]);
    for query in [[0.3; 2], [1.0; 2], [3.0; 2]] {
        check_incircle([o, x, y, query]);
    }

    let (o, x, y, z) = ([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    check_orient3d([o, x, y, z]);
    check_orient3d([o, y, x, z]);
    for query in [[0.25; 3], [3.0; 3], [1.0, 1.0, 0.0]] {
        check_insphere([o, x, y, z, query]);
    }
}

#[test]
fn random_points_match_exact() {
    let mut rng = SplitMix64(0x0ffd_4acb_d1c2_8bf7);
    for _ in 0..100_000 {
        check_orient2d(rng.points());
        check_orient3d(rng.points());
        check_incircle(rng.points());
        check_insphere(rng.points());
    }
}

fn nudge(x: f64, k: i64) -> f64 {
    if x == 0.0 {
        x
    } else {
        f64::from_bits(x.to_bits().wrapping_add_signed(k))
    }
}

fn grid_scale(sample: usize) -> f64 {
    if sample & 1 == 0 { 0.1 } else { 1e-3 }
}

fn degenerate_orient2d(rng: &mut SplitMix64) -> [[i32; 2]; 3] {
    let base: [i32; 2] = std::array::from_fn(|_| rng.range(-1000, 1000));
    let direction = loop {
        let direction = std::array::from_fn(|_| rng.range(-50, 50));
        if direction != [0; 2] {
            break direction;
        }
    };
    let parameters = rng.distinct(|rng| rng.range(-20, 20));
    parameters.map(|t| std::array::from_fn(|axis| base[axis] + t * direction[axis]))
}

fn degenerate_orient3d(rng: &mut SplitMix64) -> [[i32; 3]; 4] {
    let base: [i32; 3] = std::array::from_fn(|_| rng.range(-1000, 1000));
    let u: [i32; 3] = std::array::from_fn(|_| rng.range(-50, 50));
    let v: [i32; 3] = std::array::from_fn(|_| rng.range(-50, 50));
    std::array::from_fn(|_| {
        let i = rng.range(-10, 10);
        let j = rng.range(-10, 10);
        std::array::from_fn(|axis| base[axis] + i * u[axis] + j * v[axis])
    })
}

fn degenerate_incircle(rng: &mut SplitMix64) -> [[i32; 2]; 4] {
    const TRIPLES: [(i32, i32, i32); 8] = [
        (3, 4, 5),
        (5, 12, 13),
        (8, 15, 17),
        (7, 24, 25),
        (20, 21, 29),
        (9, 40, 41),
        (12, 35, 37),
        (11, 60, 61),
    ];
    let centre: [i32; 2] = std::array::from_fn(|_| rng.range(-1000, 1000));
    let (a, b, c) = TRIPLES[rng.index(TRIPLES.len())];
    let m = rng.range(1, 20);
    let offsets = [
        [a, b],
        [a, -b],
        [-a, b],
        [-a, -b],
        [b, a],
        [b, -a],
        [-b, a],
        [-b, -a],
        [c, 0],
        [-c, 0],
        [0, c],
        [0, -c],
    ];
    let chosen = rng.distinct(|rng| offsets[rng.index(offsets.len())]);
    chosen.map(|offset| std::array::from_fn(|axis| centre[axis] + m * offset[axis]))
}

fn degenerate_insphere(rng: &mut SplitMix64) -> [[i32; 3]; 5] {
    const QUADRUPLES: [(i32, i32, i32, i32); 8] = [
        (1, 2, 2, 3),
        (2, 3, 6, 7),
        (1, 4, 8, 9),
        (4, 4, 7, 9),
        (2, 6, 9, 11),
        (6, 6, 7, 11),
        (2, 5, 14, 15),
        (2, 10, 11, 15),
    ];
    let centre: [i32; 3] = std::array::from_fn(|_| rng.range(-1000, 1000));
    let (a, b, c, d) = QUADRUPLES[rng.index(QUADRUPLES.len())];
    let m = rng.range(1, 20);
    let cyclic = [[a, b, c], [b, c, a], [c, a, b]];
    let reversed = [[a, c, b], [b, a, c], [c, b, a]];
    // With two equal components, the cyclic permutations already cover all orders.
    let signed_count = if a == b || b == c { 24 } else { 48 };
    let chosen = rng.distinct(|rng| {
        let choice = rng.index(signed_count + 6);
        if choice < signed_count {
            let permutation = if choice < 24 {
                cyclic[choice / 8]
            } else {
                reversed[(choice - 24) / 8]
            };
            std::array::from_fn(|axis| {
                let component = permutation[axis];
                if choice & (1 << axis) == 0 {
                    component
                } else {
                    -component
                }
            })
        } else {
            let axis_choice = choice - signed_count;
            let mut offset = [0; 3];
            offset[axis_choice / 2] = if axis_choice & 1 == 0 { d } else { -d };
            offset
        }
    });
    chosen.map(|offset| std::array::from_fn(|axis| centre[axis] + m * offset[axis]))
}

fn check_generated(rng: &mut SplitMix64, transform: impl Fn(f64) -> f64 + Copy) {
    check_orient2d(rng.perturbed(degenerate_orient2d, transform));
    check_orient3d(rng.perturbed(degenerate_orient3d, transform));
    check_incircle(rng.perturbed(degenerate_incircle, transform));
    check_insphere(rng.perturbed(degenerate_insphere, transform));
}

#[test]
fn near_degenerate_points_match_exact() {
    let mut rng = SplitMix64(0x5e8c_221b_03d4_a627);
    for sample in 0..20_000 {
        let s = grid_scale(sample);
        check_generated(&mut rng, |x| x * s);
    }
}

fn check_at_scale(scale: f64, base: f64) {
    let point2 = |point: Point2| point.map(|x| base + scale * x);
    let point3 = |point: Point3| point.map(|x| base + scale * x);
    let (o, x, y) = ([0.0; 2], [1.0, 0.0], [0.0, 1.0]);
    check_orient2d([o, x, y].map(point2));
    check_orient2d([o, [1.0; 2], [2.0; 2]].map(point2));
    for query in [[0.25; 2], [1.0; 2], [3.0; 2]] {
        check_incircle([o, x, y, query].map(point2));
    }

    let (o, x, y, z) = ([0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]);
    check_orient3d([o, x, y, z].map(point3));
    check_orient3d([o, x, y, [1.0, 1.0, 0.0]].map(point3));
    for query in [[0.25; 3], [1.0, 1.0, 0.0], [3.0; 3]] {
        check_insphere([o, x, y, z, query].map(point3));
    }
}

#[test]
fn extreme_scales_match_exact() {
    let mut rng = SplitMix64(0x41de_c0c5_76fd_2a83);
    for (scale, base) in [
        (1e-12, 0.0),
        (1e-6, 0.0),
        (1e3, 0.0),
        (1e12, 0.0),
        (1e-9, 1e3),
    ] {
        check_at_scale(scale, base);
        for sample in 0..4_000 {
            let s = grid_scale(sample);
            check_generated(&mut rng, |x| {
                if base == 0.0 {
                    (x * s) * scale
                } else {
                    base + scale * x
                }
            });
        }

        let point2 = |point: Point2| point.map(|x| base + scale * x);
        let point3 = |point: Point3| point.map(|x| base + scale * x);
        for _ in 0..2_000 {
            check_orient2d(rng.points().map(point2));
            check_orient3d(rng.points().map(point3));
            check_incircle(rng.points().map(point2));
            check_insphere(rng.points().map(point3));
        }
    }
}

#[test]
fn out_of_range_inputs_use_exact() {
    let mut rng = SplitMix64(0x32a9_31eb_621c_f8d0);
    for scale in [1e150, 1e100, 1e-150, 1e-60] {
        check_at_scale(scale, 0.0);
        for sample in 0..500 {
            let s = grid_scale(sample);
            check_generated(&mut rng, |x| (x * s) * scale);
        }
    }
}

fn check_transpositions<T: Copy + std::fmt::Debug, const N: usize>(
    points: [T; N],
    movable: usize,
    determinant: impl Fn([T; N]) -> f64,
) {
    let expected = -sign(determinant(points));
    for first in 0..movable {
        for second in first + 1..movable {
            let mut swapped = points;
            swapped.swap(first, second);
            assert_eq!(
                sign(determinant(swapped)),
                expected,
                "{points:?}, swapping arguments {first} and {second}"
            );
        }
    }
}

#[test]
fn antisymmetry() {
    let mut rng = SplitMix64(0xa722_41ac_a91b_b68c);
    for _ in 0..1_000 {
        let [a, b, c, d] = rng.points();
        assert_eq!(
            sign(fast::orient2d(a, b, c)),
            -sign(fast::orient2d(b, a, c))
        );
        assert_eq!(
            sign(fast::incircle(a, b, c, d)),
            -sign(fast::incircle(b, a, c, d))
        );
        let [a, b, c, d, e] = rng.points();
        assert_eq!(
            sign(fast::orient3d(a, b, c, d)),
            -sign(fast::orient3d(b, a, c, d))
        );
        assert_eq!(
            sign(fast::insphere(a, b, c, d, e)),
            -sign(fast::insphere(b, a, c, d, e))
        );
    }

    for sample in 0..2_000 {
        let s = grid_scale(sample);
        let transform = |x| x * s;

        let points = rng.perturbed(degenerate_orient2d, transform);
        check_transpositions(points, 3, |[a, b, c]| fast::orient2d(a, b, c));
        let points = rng.perturbed(degenerate_orient3d, transform);
        check_transpositions(points, 4, |[a, b, c, d]| fast::orient3d(a, b, c, d));
        let points = rng.perturbed(degenerate_incircle, transform);
        check_transpositions(points, 3, |[a, b, c, d]| fast::incircle(a, b, c, d));
        let points = rng.perturbed(degenerate_insphere, transform);
        check_transpositions(points, 4, |[a, b, c, d, e]| fast::insphere(a, b, c, d, e));
    }
}

#[test]
fn sign_functions_agree() {
    let mut rng = SplitMix64(0x36a3_28f6_7295_e366);
    for _ in 0..1_000 {
        let [a, b, c, d] = rng.points();
        assert_eq!(fast::orient2d_sign(a, b, c), sign(fast::orient2d(a, b, c)));
        assert_eq!(
            fast::incircle_sign(a, b, c, d),
            sign(fast::incircle(a, b, c, d))
        );
        assert_eq!(fast::orient2d_sign(a, b, b), 0);
        assert_eq!(fast::incircle_sign(a, b, c, a), 0);
        let [a, b, c, d, e] = rng.points();
        assert_eq!(
            fast::orient3d_sign(a, b, c, d),
            sign(fast::orient3d(a, b, c, d))
        );
        assert_eq!(
            fast::insphere_sign(a, b, c, d, e),
            sign(fast::insphere(a, b, c, d, e))
        );
        assert_eq!(fast::orient3d_sign(a, b, c, c), 0);
        assert_eq!(fast::insphere_sign(a, b, c, d, a), 0);
    }
}

#[test]
#[ignore]
fn bench_orient3d_and_insphere() {
    use std::hint::black_box;
    use std::time::Instant;

    const CALLS: usize = 1_000_000;
    let mut rng = SplitMix64(0x103b_59d0_c76b_000c);
    let inputs: Vec<[Point3; 5]> = (0..CALLS).map(|_| rng.points()).collect();

    let start = Instant::now();
    for &points in &inputs {
        let [a, b, c, d, _] = black_box(points);
        black_box(fast::orient3d(a, b, c, d));
    }
    println!(
        "orient3d: {:.2} ns/call",
        start.elapsed().as_secs_f64() * 1e9 / CALLS as f64
    );

    let start = Instant::now();
    for &points in &inputs {
        let [a, b, c, d, e] = black_box(points);
        black_box(fast::insphere(a, b, c, d, e));
    }
    println!(
        "insphere: {:.2} ns/call",
        start.elapsed().as_secs_f64() * 1e9 / CALLS as f64
    );
}
