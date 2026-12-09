use crate::Error;

/// Exact 31-int layout consumed by the original HARP native kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub v: [i32; 31],
}

impl Layout {
    pub fn new(cells: [usize; 3]) -> Result<Self, Error> {
        if cells.iter().any(|&n| n < 2 || n >= i32::MAX as usize) {
            return Err(Error::InvalidGrid);
        }
        let mut v = [0; 31];
        let (mut ne, mut nh, mut nw) = (0usize, 0usize, 0usize);
        for a in 0..3 {
            v[a] = cells[a] as i32;
            v[28 + a] = i32::try_from(nw).map_err(|_| Error::Overflow)?;
            nw = nw.checked_add(cells[a]).ok_or(Error::Overflow)?;
        }
        for c in 0..3 {
            v[13 + c] = i32::try_from(ne).map_err(|_| Error::Overflow)?;
            v[25 + c] = i32::try_from(nh).map_err(|_| Error::Overflow)?;
            let (mut ec, mut hc) = (1usize, 1usize);
            for a in 0..3 {
                let ed = cells[a] - usize::from(a != c);
                let hd = cells[a] + usize::from(a == c);
                v[4 + 3 * c + a] = ed as i32;
                v[16 + 3 * c + a] = hd as i32;
                ec = ec.checked_mul(ed).ok_or(Error::Overflow)?;
                hc = hc.checked_mul(hd).ok_or(Error::Overflow)?;
            }
            ne = ne.checked_add(ec).ok_or(Error::Overflow)?;
            nh = nh.checked_add(hc).ok_or(Error::Overflow)?;
        }
        // Original native flat field/history offsets are signed int32.
        if ne > i32::MAX as usize / 2
            || nh > i32::MAX as usize / 2
            || nw > (i32::MAX as usize - 3) / 2
        {
            return Err(Error::Overflow);
        }
        Ok(Self { v })
    }

    pub fn validate(&self) -> Result<(), Error> {
        let expected = Self::new([self.v[0] as usize, self.v[1] as usize, self.v[2] as usize])?;
        if *self != expected {
            return Err(Error::InvalidGrid);
        }
        Ok(())
    }

    #[inline(always)]
    pub fn dims(&self, electric: bool, component: usize) -> [usize; 3] {
        let b = if electric { 4 } else { 16 };
        [
            self.v[b + 3 * component] as usize,
            self.v[b + 3 * component + 1] as usize,
            self.v[b + 3 * component + 2] as usize,
        ]
    }

    #[inline(always)]
    pub fn offset(&self, electric: bool, component: usize) -> usize {
        self.v[if electric {
            13 + component
        } else {
            25 + component
        }] as usize
    }

    pub fn count(&self, electric: bool) -> usize {
        let d = self.dims(electric, 2);
        self.offset(electric, 2) + d[0] * d[1] * d[2]
    }

    pub fn profile_rows(&self) -> usize {
        (0..3).map(|a| 2 * self.v[a] as usize + 1).sum()
    }

    #[inline(always)]
    pub fn profile_row(&self, axis: usize, node: usize, electric: bool) -> usize {
        let mut row = node;
        for a in 0..axis {
            row += 2 * self.v[a] as usize + 1;
        }
        if !electric {
            row += self.v[axis] as usize + 1;
        }
        row
    }

    #[inline(always)]
    pub fn decode(&self, t: usize, electric: bool) -> (usize, [usize; 3]) {
        let c = if t >= self.offset(electric, 2) {
            2
        } else if t >= self.offset(electric, 1) {
            1
        } else {
            0
        };
        let d = self.dims(electric, c);
        let local = t - self.offset(electric, c);
        (
            c,
            [local / d[2] / d[1], (local / d[2]) % d[1], local % d[2]],
        )
    }

    /// Same result as [`Layout::decode`], with 32-bit divisions. `new` bounds
    /// every flat field index below `i32::MAX / 2`.
    #[inline(always)]
    pub fn decode32(&self, t: usize, electric: bool) -> (usize, [usize; 3]) {
        let c = if t >= self.offset(electric, 2) {
            2
        } else if t >= self.offset(electric, 1) {
            1
        } else {
            0
        };
        let d = self.dims(electric, c);
        let local = (t - self.offset(electric, c)) as u32;
        let row = local / d[2] as u32;
        (
            c,
            [
                (row / d[1] as u32) as usize,
                (row % d[1] as u32) as usize,
                (local % d[2] as u32) as usize,
            ],
        )
    }

    #[inline(always)]
    pub fn electric_index(&self, c: usize, mut g: [i32; 3]) -> Option<usize> {
        for (a, x) in g.iter_mut().enumerate() {
            if a == c {
                if *x < 0 || *x >= self.v[a] {
                    return None;
                }
            } else {
                if *x <= 0 || *x >= self.v[a] {
                    return None;
                }
                *x -= 1;
            }
        }
        let d = self.dims(true, c);
        Some(self.offset(true, c) + (g[0] as usize * d[1] + g[1] as usize) * d[2] + g[2] as usize)
    }

    #[inline(always)]
    pub fn magnetic_index(&self, c: usize, g: [i32; 3]) -> Option<usize> {
        let d = self.dims(false, c);
        for a in 0..3 {
            if g[a] < 0 || g[a] >= d[a] as i32 {
                return None;
            }
        }
        Some(self.offset(false, c) + (g[0] as usize * d[1] + g[1] as usize) * d[2] + g[2] as usize)
    }
}

#[inline(always)]
pub fn derivative_axis(electric: bool, component: usize, term: usize) -> usize {
    if electric {
        let a = if term == 0 {
            if component == 0 { 1 } else { 0 }
        } else if component == 2 {
            1
        } else {
            2
        };
        3 - a - component
    } else {
        (component + 1 + term) % 3
    }
}
