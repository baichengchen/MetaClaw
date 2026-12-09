//! RF characterization from admitted physical powers and coherent IQ samples.
//! Results are numerical definitions, not automatic PDK/wireless compliance.
use crate::{Error, Result, finite};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PowerPoint {
    pub input_dbm: f64,
    pub net_input_w: f64,
    pub output_fundamental_w: f64,
    pub dc_supply_w: f64,
    pub settled: bool,
    pub model_limits_passed: bool,
    pub numerical_refinement_passed: bool,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PowerMetrics {
    pub gain_db: f64,
    pub drain_efficiency: f64,
    pub pae: f64,
}
impl PowerPoint {
    pub fn metrics(&self) -> Result<PowerMetrics> {
        finite(&[
            self.input_dbm,
            self.net_input_w,
            self.output_fundamental_w,
            self.dc_supply_w,
        ])?;
        if !self.settled || !self.model_limits_passed || !self.numerical_refinement_passed {
            return Err(Error::Unsupported(
                "unsettled, unrefined or out-of-domain power point".into(),
            ));
        }
        if self.net_input_w <= 0. || self.output_fundamental_w <= 0. || self.dc_supply_w <= 0. {
            return Err(Error::InvalidInput("positive RF/DC powers required".into()));
        }
        Ok(PowerMetrics {
            gain_db: 10. * (self.output_fundamental_w / self.net_input_w).log10(),
            drain_efficiency: self.output_fundamental_w / self.dc_supply_w,
            pae: (self.output_fundamental_w - self.net_input_w) / self.dc_supply_w,
        })
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Compression {
    pub input_dbm: f64,
    pub output_dbm: f64,
    pub lower_index: usize,
    pub upper_index: usize,
    pub interpolated: bool,
}
pub fn compression(points: &[PowerPoint], drop_db: f64) -> Result<Option<Compression>> {
    if points.len() < 2 || !drop_db.is_finite() || drop_db <= 0. {
        return Err(Error::InvalidInput("compression sweep".into()));
    }
    let metrics: Vec<_> = points
        .iter()
        .map(PowerPoint::metrics)
        .collect::<Result<_>>()?;
    if points
        .windows(2)
        .any(|p| p[1].input_dbm <= p[0].input_dbm || p[1].net_input_w <= p[0].net_input_w)
    {
        return Err(Error::InvalidInput(
            "strictly increasing drive required".into(),
        ));
    }
    let target = metrics[0].gain_db - drop_db;
    for i in 1..points.len() {
        if metrics[i - 1].gain_db > target && metrics[i].gain_db <= target {
            let fraction =
                (metrics[i - 1].gain_db - target) / (metrics[i - 1].gain_db - metrics[i].gain_db);
            let output_dbm = |v: f64| 10. * (1000. * v).log10();
            return Ok(Some(Compression {
                input_dbm: points[i - 1].input_dbm
                    + fraction * (points[i].input_dbm - points[i - 1].input_dbm),
                output_dbm: output_dbm(points[i - 1].output_fundamental_w)
                    + fraction
                        * (output_dbm(points[i].output_fundamental_w)
                            - output_dbm(points[i - 1].output_fundamental_w)),
                lower_index: i - 1,
                upper_index: i,
                interpolated: true,
            }));
        }
    }
    Ok(None)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IntermodPoint {
    pub input_per_tone_dbm: f64,
    pub fundamental_dbm: f64,
    pub im3_dbm: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ThirdOrderIntercept {
    pub input_dbm: f64,
    pub output_dbm: f64,
    pub fundamental_slope: f64,
    pub im3_slope: f64,
    pub extrapolated: bool,
}
fn line(x: &[f64], y: &[f64]) -> Result<(f64, f64)> {
    let mx = x.iter().sum::<f64>() / x.len() as f64;
    let my = y.iter().sum::<f64>() / y.len() as f64;
    let xx = x.iter().map(|v| (v - mx).powi(2)).sum::<f64>();
    if xx <= f64::MIN_POSITIVE {
        return Err(Error::Singular);
    }
    let slope = x
        .iter()
        .zip(y)
        .map(|(x, y)| (x - mx) * (y - my))
        .sum::<f64>()
        / xx;
    Ok((slope, my - slope * mx))
}
/// Extrapolated intercept is admitted only in a measured slope-consistent region.
pub fn third_order_intercept(
    points: &[IntermodPoint],
    slope_tolerance: f64,
) -> Result<ThirdOrderIntercept> {
    if !(3..=10000).contains(&points.len())
        || !slope_tolerance.is_finite()
        || !(0. ..0.5).contains(&slope_tolerance)
    {
        return Err(Error::InvalidInput("IP3 regression controls".into()));
    }
    let x: Vec<_> = points.iter().map(|p| p.input_per_tone_dbm).collect();
    let f: Vec<_> = points.iter().map(|p| p.fundamental_dbm).collect();
    let im: Vec<_> = points.iter().map(|p| p.im3_dbm).collect();
    finite(&x)?;
    finite(&f)?;
    finite(&im)?;
    if x.windows(2).any(|v| v[1] <= v[0]) || f.iter().zip(&im).any(|(f, i)| i >= f) {
        return Err(Error::InvalidInput("IP3 low-drive samples".into()));
    }
    let (m1, b1) = line(&x, &f)?;
    let (m3, b3) = line(&x, &im)?;
    if (m1 - 1.).abs() > slope_tolerance || (m3 - 3.).abs() > slope_tolerance {
        return Err(Error::Unsupported(
            "IP3 requires first/third-order slopes".into(),
        ));
    }
    let input = (b3 - b1) / (m1 - m3);
    let output = m1 * input + b1;
    finite(&[input, output])?;
    Ok(ThirdOrderIntercept {
        input_dbm: input,
        output_dbm: output,
        fundamental_slope: m1,
        im3_slope: m3,
        extrapolated: input > x[x.len() - 1] || input < x[0],
    })
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Alignment {
    None,
    ComplexGain,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evm {
    pub rms_fraction: f64,
    pub gain_re: f64,
    pub gain_im: f64,
    pub samples: usize,
}
/// Caller supplies aligned, demodulated symbols. Carrier recovery, equalization,
/// protocol framing and standard-specific exclusions are not inferred.
pub fn evm(reference: &[Complex64], actual: &[Complex64], alignment: Alignment) -> Result<Evm> {
    if reference.is_empty() || reference.len() != actual.len() || reference.len() > 1_000_000 {
        return Err(Error::Dimension);
    }
    if reference
        .iter()
        .chain(actual)
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    let energy = reference.iter().map(|v| v.norm_sqr()).sum::<f64>();
    if !energy.is_finite() || energy <= 0. {
        return Err(Error::InvalidInput(
            "nonzero reference symbol energy".into(),
        ));
    }
    let gain = match alignment {
        Alignment::None => Complex64::new(1., 0.),
        Alignment::ComplexGain => {
            reference
                .iter()
                .zip(actual)
                .map(|(r, a)| r.conj() * a)
                .sum::<Complex64>()
                / energy
        }
    };
    if gain.norm_sqr() <= f64::MIN_POSITIVE {
        return Err(Error::Singular);
    }
    let error = reference
        .iter()
        .zip(actual)
        .map(|(r, a)| (*a / gain - *r).norm_sqr())
        .sum::<f64>();
    let value = (error / energy).sqrt();
    if !value.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(Evm {
        rms_fraction: value,
        gain_re: gain.re,
        gain_im: gain.im,
        samples: reference.len(),
    })
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Band {
    pub lower_hz: f64,
    pub upper_hz: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelPower {
    pub power_w: f64,
    pub bin_count: usize,
    pub band: Band,
}
/// Coherent rectangular-window complex baseband samples in sqrt(W).
/// This direct DFT is bounded reference extraction, not an envelope simulator.
pub fn channel_power(
    samples: &[Complex64],
    sample_rate_hz: f64,
    bands: &[Band],
) -> Result<Vec<ChannelPower>> {
    let n = samples.len();
    if !(2..=8192).contains(&n)
        || bands.is_empty()
        || !sample_rate_hz.is_finite()
        || sample_rate_hz <= 0.
    {
        return Err(Error::Budget);
    }
    if samples
        .iter()
        .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err(Error::NonFinite);
    }
    for (i, b) in bands.iter().enumerate() {
        if !b.lower_hz.is_finite()
            || !b.upper_hz.is_finite()
            || b.lower_hz >= b.upper_hz
            || b.lower_hz < -sample_rate_hz / 2.
            || b.upper_hz > sample_rate_hz / 2.
        {
            return Err(Error::InvalidInput("channel band".into()));
        }
        if bands[..i]
            .iter()
            .any(|a| b.lower_hz < a.upper_hz && a.lower_hz < b.upper_hz)
        {
            return Err(Error::InvalidInput("overlapping channel bands".into()));
        }
    }
    let mut out: Vec<_> = bands
        .iter()
        .map(|b| ChannelPower {
            power_w: 0.,
            bin_count: 0,
            band: *b,
        })
        .collect();
    for k in 0..n {
        let index = if k < n.div_ceil(2) {
            k as isize
        } else {
            k as isize - n as isize
        };
        let f = index as f64 * sample_rate_hz / n as f64;
        if let Some(band) = out
            .iter_mut()
            .find(|b| f >= b.band.lower_hz && f < b.band.upper_hz)
        {
            let coefficient = samples
                .iter()
                .enumerate()
                .map(|(t, &v)| {
                    v * Complex64::from_polar(
                        1.,
                        -std::f64::consts::TAU * k as f64 * t as f64 / n as f64,
                    )
                })
                .sum::<Complex64>()
                / n as f64;
            band.power_w += coefficient.norm_sqr();
            band.bin_count += 1;
        }
    }
    if out
        .iter()
        .any(|b| b.bin_count == 0 || !b.power_w.is_finite())
    {
        return Err(Error::InvalidInput("unresolved channel bandwidth".into()));
    }
    Ok(out)
}
pub fn adjacent_channel_ratio_db(
    main: &ChannelPower,
    adjacent: &ChannelPower,
) -> Result<Option<f64>> {
    if !main.power_w.is_finite()
        || !adjacent.power_w.is_finite()
        || main.power_w <= 0.
        || adjacent.power_w < 0.
    {
        return Err(Error::InvalidInput("channel powers".into()));
    }
    Ok((adjacent.power_w > 0.).then(|| 10. * (adjacent.power_w / main.power_w).log10()))
}
