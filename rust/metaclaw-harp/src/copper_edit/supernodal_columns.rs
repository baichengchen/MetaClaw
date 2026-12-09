//! Normal multifrontal triangular solves for adjacent independent RHS lanes.
//! A row of L or U is streamed once across the lanes. Separate real and
//! imaginary lane arrays let the compiler vectorize across RHSs while keeping
//! the scalar solve's multiply/subtract order within each column.
use super::{Block, C64, cdiv};

#[derive(Clone, Copy)]
struct Lanes<const W: usize> {
    re: [f64; W],
    im: [f64; W],
}

impl<const W: usize> Lanes<W> {
    const ZERO: Self = Self {
        re: [0.; W],
        im: [0.; W],
    };

    #[inline]
    fn is_zero(&self) -> bool {
        self.re.iter().chain(&self.im).all(|&v| v == 0.)
    }

    #[inline]
    fn subtract_dot(&mut self, coefficients: &[C64], sources: &[Self]) {
        for (&a, x) in coefficients.iter().zip(sources) {
            for j in 0..W {
                self.re[j] -= a.re * x.re[j] - a.im * x.im[j];
                self.im[j] -= a.re * x.im[j] + a.im * x.re[j];
            }
        }
    }

    #[inline]
    fn divide(&mut self, pivot: C64) {
        for j in 0..W {
            let z = cdiv(C64::new(self.re[j], self.im[j]), pivot);
            self.re[j] = z.re;
            self.im[j] = z.im;
        }
    }
}

pub(super) fn solve(blocks: &[Block], rhs: &[C64], q: &[usize], k: usize) -> Vec<C64> {
    let mut out = vec![C64::new(0., 0.); rhs.len()];
    for start in (0..k).step_by(8) {
        let width = (k - start).min(8);
        if width <= 4 {
            solve_tile::<4>(blocks, rhs, q, k, start, width, &mut out);
        } else {
            solve_tile::<8>(blocks, rhs, q, k, start, width, &mut out);
        }
    }
    out
}

fn solve_tile<const W: usize>(
    blocks: &[Block],
    rhs: &[C64],
    q: &[usize],
    stride: usize,
    start: usize,
    width: usize,
    out: &mut [C64],
) {
    let mut y = vec![Lanes::<W>::ZERO; q.len()];
    for (&original, x) in q.iter().zip(&mut y) {
        let offset = original * stride + start;
        for (j, z) in rhs[offset..offset + width].iter().enumerate() {
            x.re[j] = z.re;
            x.im[j] = z.im;
        }
    }

    for b in blocks {
        let w = b.width;
        let end = b.first + w;
        // On a bank's localized sources many entire subtrees have no forward
        // contribution. Check the pivots after earlier fronts have updated y.
        if y[b.first..end].iter().all(Lanes::is_zero) {
            continue;
        }
        for i in 0..w {
            let mut x = y[b.first + i];
            x.subtract_dot(&b.panel[i * w..i * w + i], &y[b.first..b.first + i]);
            y[b.first + i] = x;
        }
        for (row, coefficients) in b.rows[w..].iter().zip(b.panel[w * w..].chunks_exact(w)) {
            let mut x = y[*row];
            x.subtract_dot(coefficients, &y[b.first..end]);
            y[*row] = x;
        }
    }

    let mut separator = Vec::new();
    for b in blocks.iter().rev() {
        let w = b.width;
        let tail = &b.rows[w..];
        let t = tail.len();
        // Gather the solved separator once and reuse its dense rows for every
        // pivot in the front. Across fronts the same scratch buffer is reused.
        separator.clear();
        separator.extend(tail.iter().map(|&row| y[row]));
        for i in (0..w).rev() {
            let diagonal = i * w + i;
            let mut x = y[b.first + i];
            x.subtract_dot(
                &b.panel[diagonal + 1..(i + 1) * w],
                &y[b.first + i + 1..b.first + w],
            );
            x.subtract_dot(&b.upper[i * t..(i + 1) * t], &separator);
            x.divide(b.panel[diagonal]);
            y[b.first + i] = x;
        }
    }
    for (&original, x) in q.iter().zip(y) {
        let offset = original * stride + start;
        for (j, z) in out[offset..offset + width].iter_mut().enumerate() {
            *z = C64::new(x.re[j], x.im[j]);
        }
    }
}
