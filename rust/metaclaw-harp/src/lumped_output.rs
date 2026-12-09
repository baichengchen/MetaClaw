//! Shared CPU/CUDA extraction of passive component loss from midpoint DFTs.
use crate::{lumped_scene::PreparedElement, observe::Complex64};
use serde_json::{Value, json};

/// Four DFT channels per element/frequency: V, I, resistor V, resistor I.
/// `source` is the Thevenin open-circuit voltage DFT, not delivered port V.
/// Loss is reported for the stated available source power; its default caller
/// value is one watt. This is spectral extraction, not a power-closure claim.
pub fn spectral_report(
    elements: &[PreparedElement],
    frequencies: &[f64],
    dft: &[Complex64],
    source: &[Complex64],
    reference_ohm: f64,
    available_power_w: f64,
) -> Result<Value, String> {
    if elements
        .len()
        .checked_mul(frequencies.len())
        .and_then(|n| n.checked_mul(4))
        != Some(dft.len())
        || source.len() != frequencies.len()
        || frequencies.iter().any(|f| !f.is_finite() || *f <= 0.)
        || !reference_ohm.is_finite()
        || reference_ohm <= 0.
        || !available_power_w.is_finite()
        || available_power_w <= 0.
        || dft
            .iter()
            .chain(source)
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
    {
        return Err("Lumped-element spectral output is incomplete or nonfinite.".into());
    }
    let pair = |z: Complex64| [z.re, z.im];
    let mut result = Vec::with_capacity(elements.len());
    for (element, prepared) in elements.iter().enumerate() {
        let mut samples = Vec::with_capacity(frequencies.len());
        for (f, &frequency) in frequencies.iter().enumerate() {
            let offset = 4 * (element * frequencies.len() + f);
            let [voltage, current, resistor_voltage, resistor_current] =
                <[Complex64; 4]>::try_from(&dft[offset..offset + 4])
                    .expect("validated four channels");
            let scale = source[f].re.abs().max(source[f].im.abs());
            if scale == 0. {
                return Err("Lumped-element loss requires a nonzero source spectrum.".into());
            }
            // Scale before products to avoid squaring tiny pulse spectra.
            let vr = Complex64 {
                re: resistor_voltage.re / scale,
                im: resistor_voltage.im / scale,
            };
            let ir = Complex64 {
                re: resistor_current.re / scale,
                im: resistor_current.im / scale,
            };
            let sr = source[f].re / scale;
            let si = source[f].im / scale;
            let loss_per_watt =
                4. * reference_ohm * (vr.re * ir.re + vr.im * ir.im) / (sr * sr + si * si);
            if !loss_per_watt.is_finite() || loss_per_watt < -1e-12 {
                return Err("Lumped-element resistor loss is nonfinite or negative.".into());
            }
            let loss_w = available_power_w * loss_per_watt.max(0.);
            if !loss_w.is_finite() {
                return Err("Lumped-element resistor loss exceeds floating-point range.".into());
            }
            samples.push(json!({"frequency_hz":frequency,
                "voltage_dft_v_s":pair(voltage),"current_dft_a_s":pair(current),
                "resistor_voltage_dft_v_s":pair(resistor_voltage),
                "resistor_current_dft_a_s":pair(resistor_current),
                "resistor_loss_w_per_available_source_w":loss_per_watt.max(0.),
                "resistor_loss_w":loss_w}));
        }
        result.push(json!({"id":prepared.id,"metadata":prepared.metadata(),
            "available_source_power_w":available_power_w,"source_reference_ohm":reference_ohm,
            "sample_clock":"(n+1/2)*dt","samples":samples}));
    }
    Ok(json!(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lumped::{Coefficients, Topology};
    #[test]
    fn fifty_ohm_matched_resistor_reports_one_available_watt() {
        let element = PreparedElement {
            id: "load".into(),
            indices: vec![0],
            weights: vec![1.],
            response: vec![0.01],
            beta: 0.01,
            inverse_denominator: 1. / 1.0001,
            coefficients: Coefficients::new(Topology::Series, Some(50.), None, None, 1e-12)
                .unwrap(),
            cell_capacitance_f: 1e-12,
        };
        // Arbitrary pulse DFT source 2 - 3j, load V=source/2 and I=V/50.
        let v = Complex64 { re: 1., im: -1.5 };
        let i = Complex64 {
            re: 0.02,
            im: -0.03,
        };
        let r = spectral_report(
            &[element],
            &[1e9],
            &[v, i, v, i],
            &[Complex64 { re: 2., im: -3. }],
            50.,
            1.,
        )
        .unwrap();
        assert!((r[0]["samples"][0]["resistor_loss_w"].as_f64().unwrap() - 1.).abs() < 1e-15);
    }
}
