//! Original distant-focus Rayleigh–Sommerfeld surface arithmetic.
//! This is the existing analytical thin-screen model, not a Maxwell solver.
//! Grid midpoint, convolution offset and output phase origin are explicit.
use metaclaw_contracts::ApiError;
use num_complex::{Complex, Complex64 as C};
use rustfft::{FftNum, FftPlanner};
use std::f64::consts::PI;
type Result<T> = std::result::Result<T, ApiError>;
const C0: f64 = 299792458.;
fn invalid(v: impl std::fmt::Display) -> ApiError {
    ApiError::invalid(v.to_string())
}
fn valid(v: bool, label: &str) -> Result<()> {
    if v { Ok(()) } else { Err(invalid(label)) }
}
fn finite_fields(v: &[[C; 3]]) -> bool {
    v.iter()
        .flatten()
        .all(|c| c.re.is_finite() && c.im.is_finite())
}

#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub size: [f64; 2],
    pub origin: [f64; 3],
    pub cells: [usize; 2],
}
impl Surface {
    fn validate(self, count: usize) -> Result<()> {
        valid(
            count > 0 && count <= 4096,
            "Surface sample count must be in1..4096",
        )?;
        valid(
            self.size.iter().all(|v| v.is_finite() && *v > 0.)
                && self.origin.iter().all(|v| v.is_finite())
                && self.cells.iter().all(|v| *v > 0),
            "Invalid surface dimensions or origin",
        )
    }
    pub fn grid(self, count: usize) -> Result<(Vec<[f64; 3]>, Vec<usize>, f64)> {
        self.validate(count)?;
        let n = count
            .checked_mul(count)
            .ok_or_else(|| invalid("Surface size overflow"))?;
        let mut points = Vec::with_capacity(n);
        let mut cells = Vec::with_capacity(n);
        for y in 0..count {
            for x in 0..count {
                points.push([
                    (x as f64 + 0.5) * self.size[0] / count as f64 - self.size[0] / 2.
                        + self.origin[0],
                    (y as f64 + 0.5) * self.size[1] / count as f64 - self.size[1] / 2.
                        + self.origin[1],
                    self.origin[2],
                ]);
                cells.push((y * self.cells[1] / count) * self.cells[0] + x * self.cells[0] / count);
            }
        }
        Ok((points, cells, self.size[0] * self.size[1] / n as f64))
    }
}

/// Independent direct sum retains the original transmitted-side obliquity.
pub fn direct(
    points: &[[f64; 3]],
    surface: &[[f64; 3]],
    correction: &[[C; 3]],
    area: f64,
    frequency: f64,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<[C; 3]>> {
    valid(
        !surface.is_empty() && surface.len() == correction.len() && finite_fields(correction),
        "Invalid surface correction shape or values",
    )?;
    valid(
        area.is_finite()
            && area > 0.
            && frequency.is_finite()
            && frequency > 0.
            && surface
                .iter()
                .chain(points)
                .flatten()
                .all(|v| v.is_finite()),
        "Invalid direct propagation inputs",
    )?;
    let k = 2. * PI * frequency / C0;
    let mut out = Vec::with_capacity(points.len());
    for p in points {
        check()?;
        let mut sum = [C::new(0., 0.); 3];
        for (i, (s, f)) in surface.iter().zip(correction).enumerate() {
            if i % 4096 == 0 {
                check()?;
            }
            let d = [p[0] - s[0], p[1] - s[1], p[2] - s[2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            valid(
                r > 0.,
                "Observation intersects the phase-equivalent surface",
            )?;
            let kernel = C::new(1., k * r) * d[2].max(0.) * C::from_polar(1., -k * r)
                / (2. * PI * r.powi(3))
                * area;
            for c in 0..3 {
                sum[c] += kernel * f[c];
            }
        }
        out.push(sum);
    }
    valid(finite_fields(&out), "Non-finite direct field")?;
    Ok(out)
}

/// PocketFFT's supported complex small-prime sizes, independently tested against
/// the installed scipy.fft.next_fast_len. Padding is computational, not physical.
pub fn next_fast_len(n: usize) -> Result<usize> {
    valid(
        n > 0 && n <= 65536,
        "FFT extent exceeds bounded plane contract",
    )?;
    for candidate in n..=131072 {
        let mut value = candidate;
        for p in [2, 3, 5, 7, 11] {
            while value % p == 0 {
                value /= p;
            }
        }
        if value == 1 {
            return Ok(candidate);
        }
    }
    Err(invalid("No admitted FFT extent"))
}
#[derive(Clone, Copy, Debug)]
pub enum Precision {
    Complex64,
    Complex128,
}
#[derive(Debug)]
pub struct Plane {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub fields: Vec<[C; 3]>,
    pub padded: usize,
    pub precision: Precision,
    pub admitted_bytes: usize,
}

fn fft2<T: FftNum>(
    data: &mut [Complex<T>],
    n: usize,
    inverse: bool,
    planner: &mut FftPlanner<T>,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<()> {
    let plan = if inverse {
        planner.plan_fft_inverse(n)
    } else {
        planner.plan_fft_forward(n)
    };
    let mut scratch = vec![Complex::new(T::zero(), T::zero()); plan.get_inplace_scratch_len()];
    for row in data.chunks_exact_mut(n) {
        check()?;
        plan.process_with_scratch(row, &mut scratch);
    }
    let mut column = vec![Complex::new(T::zero(), T::zero()); n];
    for x in 0..n {
        check()?;
        for y in 0..n {
            column[y] = data[y * n + x];
        }
        plan.process_with_scratch(&mut column, &mut scratch);
        for y in 0..n {
            data[y * n + x] = column[y];
        }
    }
    if inverse {
        let scale = T::from_usize(n * n).ok_or_else(|| invalid("FFT scale conversion"))?;
        for v in data {
            *v = *v / scale;
        }
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn convolution<T: FftNum + Into<f64>>(
    correction: &[[C; 3]],
    surface: Surface,
    count: usize,
    height: f64,
    frequency: f64,
    center: [f64; 2],
    padded: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<[C; 3]>> {
    let convert = |v: C| Complex::<T>::new(T::from_f64(v.re).unwrap(), T::from_f64(v.im).unwrap());
    let zero = Complex::new(T::zero(), T::zero());
    let mut kernel = vec![zero; padded * padded];
    let dx = surface.size[0] / count as f64;
    let dy = surface.size[1] / count as f64;
    let k = 2. * PI * frequency / C0;
    for y in 0..2 * count - 1 {
        check()?;
        for x in 0..2 * count - 1 {
            let xx = (x as f64 - count as f64 + 0.5) * dx + center[0] - surface.origin[0];
            let yy = (y as f64 - count as f64 + 0.5) * dy + center[1] - surface.origin[1];
            let r = (xx * xx + yy * yy + height * height).sqrt();
            kernel[y * padded + x] = convert(
                C::new(1., k * r) * height * C::from_polar(1., -k * r) / (2. * PI * r.powi(3))
                    * dx
                    * dy,
            );
        }
    }
    let mut planner = FftPlanner::<T>::new();
    fft2(&mut kernel, padded, false, &mut planner, check)?;
    let mut out = vec![[C::new(0., 0.); 3]; count * count];
    let mut source = vec![zero; padded * padded];
    for c in 0..3 {
        if !correction.iter().any(|v| v[c] != C::new(0., 0.)) {
            continue;
        }
        source.fill(zero);
        for y in 0..count {
            for x in 0..count {
                source[y * padded + x] = convert(correction[y * count + x][c]);
            }
        }
        fft2(&mut source, padded, false, &mut planner, check)?;
        for (a, b) in source.iter_mut().zip(&kernel) {
            *a = *a * *b;
        }
        fft2(&mut source, padded, true, &mut planner, check)?;
        for y in 0..count {
            for x in 0..count {
                let v = source[(y + count - 1) * padded + x + count - 1];
                out[y * count + x][c] = C::new(v.re.into(), v.im.into());
            }
        }
    }
    valid(finite_fields(&out), "Non-finite FFT field")?;
    Ok(out)
}

/// Complete linear convolution; caller owns an explicit live-memory budget.
/// Both precision routes execute their actual FFT type. FP32 is not a cast of
/// an FP64 FFT. Output storage uses FP64 scalars to share the transport contract.
#[allow(clippy::too_many_arguments)]
pub fn plane(
    correction: &[[C; 3]],
    surface: Surface,
    count: usize,
    z: f64,
    frequency: f64,
    center: [f64; 2],
    padding_scale: f64,
    precision: Precision,
    max_bytes: usize,
    check: &mut dyn FnMut() -> Result<()>,
) -> Result<Plane> {
    surface.validate(count)?;
    check()?;
    valid(
        correction.len() == count * count && finite_fields(correction),
        "Correction must have shape [N,N,3] and finite values",
    )?;
    valid(
        frequency.is_finite()
            && frequency > 0.
            && z.is_finite()
            && z > surface.origin[2]
            && center.iter().all(|v| v.is_finite()),
        "Plane must be on the transmitted side with finite frequency/center",
    )?;
    valid(
        padding_scale.is_finite() && padding_scale >= 1.,
        "Convolution padding cannot truncate the linear support",
    )?;
    let extent = ((3 * count - 2) as f64 * padding_scale).ceil();
    valid(
        extent <= 65536.,
        "FFT extent exceeds bounded plane contract",
    )?;
    let padded = next_fast_len(extent as usize)?;
    // Conservative admission includes caller correction/output, both FFT arrays,
    // plans and scratch. It is an estimate, not measured resident memory.
    let admitted_bytes = padded
        .checked_mul(padded)
        .and_then(|v| v.checked_mul(5 * 16))
        .and_then(|v| v.checked_add(count * count * 3 * 16 * 2))
        .ok_or_else(|| invalid("FFT allocation size overflow"))?;
    valid(
        admitted_bytes <= max_bytes,
        "FFT plane exceeds the declared memory budget",
    )?;
    let fields = match precision {
        Precision::Complex64 => convolution::<f32>(
            correction,
            surface,
            count,
            z - surface.origin[2],
            frequency,
            center,
            padded,
            check,
        )?,
        Precision::Complex128 => convolution::<f64>(
            correction,
            surface,
            count,
            z - surface.origin[2],
            frequency,
            center,
            padded,
            check,
        )?,
    };
    let x = (0..count)
        .map(|i| (i as f64 - count as f64 / 2.) * (surface.size[0] / count as f64) + center[0])
        .collect();
    let y = (0..count)
        .map(|i| (i as f64 - count as f64 / 2.) * (surface.size[1] / count as f64) + center[1])
        .collect();
    Ok(Plane {
        x,
        y,
        fields,
        padded,
        precision,
        admitted_bytes,
    })
}

/// Original RegularGridInterpolator linear sampling, with bounds_error=true.
pub fn sample(plane: &Plane, points: &[[f64; 2]]) -> Result<Vec<[C; 3]>> {
    let n = plane.x.len();
    valid(
        n >= 2 && plane.y.len() == n && plane.fields.len() == n * n,
        "Interpolation requires a square plane with at least two samples",
    )?;
    valid(
        plane.x.iter().chain(&plane.y).all(|v| v.is_finite())
            && plane
                .x
                .windows(2)
                .chain(plane.y.windows(2))
                .all(|p| p[1] > p[0])
            && finite_fields(&plane.fields),
        "Interpolation plane coordinates/fields are invalid",
    )?;
    let locate = |axis: &[f64], v: f64| -> Result<(usize, f64)> {
        valid(
            v.is_finite() && v >= axis[0] && v <= axis[n - 1],
            "Dense plane window exceeds explicitly sampled convolution output",
        )?;
        let i = axis
            .partition_point(|x| *x <= v)
            .saturating_sub(1)
            .min(n - 2);
        Ok((i, (v - axis[i]) / (axis[i + 1] - axis[i])))
    };
    points
        .iter()
        .map(|p| {
            let (x, tx) = locate(&plane.x, p[0])?;
            let (y, ty) = locate(&plane.y, p[1])?;
            Ok(std::array::from_fn(|c| {
                plane.fields[y * n + x][c] * (1. - tx) * (1. - ty)
                    + plane.fields[y * n + x + 1][c] * tx * (1. - ty)
                    + plane.fields[(y + 1) * n + x][c] * (1. - tx) * ty
                    + plane.fields[(y + 1) * n + x + 1][c] * tx * ty
            }))
        })
        .collect()
}
