//! Read-only per-point native field and direct scattering-power diagnosis.
use metaclaw_circuit::{
    coupling::{
        coax::{NativeCoaxObservation, UniformCoax, sample_scattering},
        extraction::ExtractionSamples,
    },
    hb::Fourier,
};
use nalgebra::{DMatrix, linalg::SymmetricEigen};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
use std::{fs, path::PathBuf};
fn loss_form(y: &[C]) -> Result<Value, Box<dyn std::error::Error>> {
    if y.len() != 4 {
        return Err("complete two-port admittance required".into());
    }
    let g = DMatrix::from_fn(2, 2, |i, j| (y[i * 2 + j] + y[j * 2 + i].conj()) * 0.5);
    let scale = g.iter().map(|z| z.norm()).fold(0_f64, f64::max);
    if scale == 0. {
        return Err("nonzero conductor loss required for diagnostic".into());
    }
    let eig = SymmetricEigen::try_new(g.map(|z| z / scale), 1e-14, 10000)
        .ok_or("Hermitian eigen convergence")?;
    let t = DMatrix::from_row_slice(
        2,
        2,
        &[
            C::new(1., 0.),
            C::new(1., 0.),
            C::new(1., 0.),
            C::new(-1., 0.),
        ],
    ) / C::new(2_f64.sqrt(), 0.);
    let modal = t.adjoint() * &g * &t;
    let matrix = |m: &DMatrix<C>| {
        (0..m.nrows())
            .map(|i| {
                (0..m.ncols())
                    .map(|j| Fourier::from(m[(i, j)]))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    Ok(
        json!({"Hermitian_Y_s":matrix(&g),"eigenvalues_s":eig.eigenvalues.iter().map(|v|v*scale).collect::<Vec<_>>(),"eigenvectors_columns":matrix(&eig.eigenvectors),
        "common_differential_loss_s":matrix(&modal),"common_vector":[1./2_f64.sqrt(),1./2_f64.sqrt()],"differential_vector":[1./2_f64.sqrt(),-1./2_f64.sqrt()],"negative_eigenvalue_retained":eig.eigenvalues.iter().any(|v|*v<0.),"clipping_performed":false}),
    )
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    if a.len() != 4 {
        return Err(
            "usage: diagnose-coax-fields REFERENCE.json MODEL.json DIRECT_NATIVE_INPUT.json NEW_OUTPUT.json"
                .into(),
        );
    }
    let reference: Value = serde_json::from_slice(&fs::read(&a[0])?)?;
    let g: UniformCoax = serde_json::from_value(reference["geometry"].clone())?;
    g.validate()?;
    let model: Value = serde_json::from_slice(&fs::read(&a[1])?)?;
    let model: metaclaw_circuit::coupling::PassiveStateSpace =
        serde_json::from_value(model["model"].clone())?;
    model.validate()?;
    let input: Value = serde_json::from_slice(&fs::read(&a[2])?)?;
    let network: ExtractionSamples = serde_json::from_value(input["network"].clone())?;
    network.validate()?;
    let observations: Vec<NativeCoaxObservation> =
        serde_json::from_value(input["observations"].clone())?;
    if network.samples.len() != 8
        || observations.len() != 8
        || input["diagnostic_role"] != "actual-source-bound-eight-direct-saved-field-frequencies"
    {
        return Err("exact direct-eight diagnostic source required".into());
    }
    let mut rows = Vec::new();
    let mut powers = Vec::new();
    let mut losses = Vec::new();
    for observation in &observations {
        let f = observation.frequency_hz;
        let response = g.planar_completion_response(f)?;
        let sample = network
            .samples
            .iter()
            .find(|v| metaclaw_contracts::native_quantity::representation_equal(v.frequency_hz, f))
            .ok_or("exact direct frequency")?;
        let s = sample_scattering(&sample.admittance_s)?;
        losses.push(json!({"frequency_hz":f,"native":loss_form(&sample.admittance_s.iter().copied().map(C::from).collect::<Vec<_>>())?,"model":loss_form(&model.admittance(f)?)?}));
        let deficit = 1. - s[0].norm_sqr() - s[2].norm_sqr();
        let loss = observation.copper_loss_w.iter().sum::<f64>();
        powers.push(json!({"frequency_hz":f,"direct_S11":Fourier::from(s[0]),"direct_S21":Fourier::from(s[2]),"direct_scattering_power_deficit_w":deficit,"independent_field_copper_loss_w":loss,"absolute_difference_w":deficit-loss,"relative_to_copper_loss":(deficit-loss).abs()/loss}));
        for (i, &point) in observation.points_m.iter().enumerate() {
            let (er, hr) = g.rms_fields(&response, point)?;
            let e = observation.electric_peak[i].map(|v| C::from(v) / 2_f64.sqrt());
            let h = observation.magnetic_peak[i].map(|v| C::from(v) / 2_f64.sqrt());
            let norm = |v: [C; 3]| v.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
            let ed = std::array::from_fn(|j| e[j] - er[j]);
            let hd = std::array::from_fn(|j| h[j] - hr[j]);
            let group = observation
                .quadrature_groups
                .iter()
                .find(|v| v.start <= i && i < v.start + v.count)
                .ok_or("bound field group")?;
            rows.push(json!({"frequency_hz":f,"point_index":i,"point_m":point,"radius_m":point[0].hypot(point[1]),"angle_rad":point[1].atan2(point[0]),"kind":group.kind,"count":group.count,"group_index":i-group.start,
                "native_E_rms":e.map(Fourier::from),"reference_E_rms":er.map(Fourier::from),"native_minus_reference_E_rms":ed.map(Fourier::from),"E_relative":norm(ed)/norm(er),
                "native_H_rms":h.map(Fourier::from),"reference_H_rms":hr.map(Fourier::from),"native_minus_reference_H_rms":hd.map(Fourier::from),"H_relative":norm(hd)/norm(hr)}));
        }
    }
    let out = PathBuf::from(&a[3]);
    if out.exists() {
        return Err("new output required".into());
    }
    fs::write(
        out,
        serde_json::to_vec_pretty(
            &json!({"schema":"metaclaw.coax-native-point-diagnosis/1","reference_law":"dc_completed_planar","source":network.provenance,"raw_point_rows":rows,"direct_scattering_vs_independent_loss":powers,"Hermitian_loss_eigenchannels":losses,"amplitude_or_phase_fit_performed":false,"native_surface_mesh_edge_lengths_observed":false,"physical_qualified":false}),
        )?,
    )?;
    Ok(())
}

#[test]
fn loss_diagnostic_distinguishes_common_and_differential_and_retains_complex_cross_terms() {
    let r = loss_form(&[
        C::new(1., 0.),
        C::new(-1., 0.),
        C::new(-1., 0.),
        C::new(1., 0.),
    ])
    .unwrap();
    assert!(
        r["common_differential_loss_s"][0][0]["re"]
            .as_f64()
            .unwrap()
            .abs()
            < 1e-14
    );
    assert!(
        (r["common_differential_loss_s"][1][1]["re"]
            .as_f64()
            .unwrap()
            - 2.)
            .abs()
            < 1e-14
    );
    let z = loss_form(&[
        C::new(2., 0.),
        C::new(0., 1.),
        C::new(0., -1.),
        C::new(2., 0.),
    ])
    .unwrap();
    let mut e = z["eigenvalues_s"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect::<Vec<_>>();
    e.sort_by(f64::total_cmp);
    assert!((e[0] - 1.).abs() < 1e-12 && (e[1] - 3.).abs() < 1e-12);
    assert_eq!(z["Hermitian_Y_s"][0][1]["im"], 1.);
}
