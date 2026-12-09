//! Analytical invariants of metaclaw_lens::planar_fields.
//!
//! Closed-form expectations only: outgoing-wave phase sign and 1/R amplitude,
//! polarization carried as declared, rotation composition for lattices and
//! custom elements, dipole transverse projection, cosine front half-space,
//! complex response interpolation, singular / oversize / unknown-model refusal,
//! and the streamed fields against the explicit basis with receive
//! conjugation. Every refusal test keeps a passing baseline so the error is
//! attributable to the single mutated field. Differential comparison against
//! the Python reference is run separately by the coordinator through
//! examples/planar_oracle.rs.
use metaclaw_lens::planar_fields::{
    ElementModel, MAX_BASIS_BYTES, SINGULAR_RADIUS_WAVELENGTHS, element_response, source_basis,
    source_fields, weighted_source_fields,
};
use metaclaw_lens::planar_weights::{C0, aperture_elements, excitation_weights};
use num_complex::Complex64;
use serde_json::{Value, json};
use std::f64::consts::PI;

const TOL: f64 = 1e-12;
/// 30 GHz: wavelength 9.99 mm, singular radius 0.999 um.
const F: f64 = 30e9;

fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

fn cclose(a: Complex64, b: Complex64, tol: f64) -> bool {
    (a - b).norm() <= tol
}

fn vclose(a: [Complex64; 3], b: [Complex64; 3], tol: f64) -> bool {
    a.iter().zip(b).all(|(&x, y)| cclose(x, y, tol))
}

fn vnorm(a: [Complex64; 3]) -> f64 {
    a.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// `vector * scalar` component-wise.
fn times(v: [f64; 3], z: Complex64) -> [Complex64; 3] {
    v.map(|x| z * x)
}

fn pose(rotation: [f64; 3], position: [f64; 3]) -> Value {
    json!({"position_m": position, "rotation_deg": rotation})
}

fn single(model: &str, polarization: [f64; 3], rotation: [f64; 3], position: [f64; 3]) -> Value {
    json!({
        "kind": "single", "counts": [1, 1], "pitch_m": [0.005, 0.005],
        "transform": pose(rotation, position), "polarization": polarization,
        "element_model": model, "elements": [], "response": [1, 0], "frequency_response": []
    })
}

fn lattice(
    kind: &str,
    counts: [i64; 2],
    model: &str,
    rotation: [f64; 3],
    position: [f64; 3],
) -> Value {
    json!({
        "kind": kind, "counts": counts, "pitch_m": [0.005, 0.005],
        "transform": pose(rotation, position), "polarization": [1, 0, 0],
        "element_model": model, "elements": [], "response": [1, 0], "frequency_response": []
    })
}

fn custom(elements: Vec<Value>, model: &str, polarization: [f64; 3], rotation: [f64; 3]) -> Value {
    json!({
        "kind": "custom", "elements": elements, "transform": pose(rotation, [0.0; 3]),
        "polarization": polarization, "element_model": model, "response": [1, 0], "frequency_response": []
    })
}

fn state(kind: &str, taper: &str) -> Value {
    json!({
        "kind": kind, "direction": [0.0, 0.0, 1.0], "focus_m": [0.0, 0.0, 0.2],
        "phase_model": "fixed_phase", "phase_bits": 0, "taper": taper
    })
}

fn explicit(weights: &[[f64; 2]]) -> Value {
    json!({"kind": "explicit", "weights": weights, "phase_model": "fixed_phase", "phase_bits": 0, "taper": "uniform"})
}

/// Independent closed form of the outgoing spherical wave `exp(-j k R) / R`.
fn wave(frequency: f64, radius: f64) -> Complex64 {
    let kr = 2.0 * PI * frequency / C0 * radius;
    c(kr.cos(), -kr.sin()) / radius
}

fn wavelength(frequency: f64) -> f64 {
    C0 / frequency
}

/// Field of a one-element aperture at one point via the explicit basis.
fn field_at(aperture: &Value, point: [f64; 3], frequency: f64) -> [Complex64; 3] {
    let basis = source_basis(aperture, &[point], frequency).unwrap();
    assert_eq!(basis.shape(), [1, 3, 1]);
    std::array::from_fn(|k| basis.get(0, k, 0).unwrap())
}

// ------------------------------------------------------------ spherical wave

#[test]
fn isotropic_element_is_outgoing_spherical_wave_times_declared_polarization() {
    let aperture = single("isotropic_scalar", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    let point = [0.03, 0.04, 0.12]; // R = 0.13 exactly
    let field = field_at(&aperture, point, F);
    let expected = times([1.0, 0.0, 0.0], wave(F, 0.13));
    assert!(vclose(field, expected, TOL), "{field:?} vs {expected:?}");
    // Amplitude is 1/R in relative units.
    assert!((vnorm(field) * 0.13 - 1.0).abs() <= TOL);

    // Outgoing convention: advancing R by lambda/8 retards the phase by pi/4
    // (exp(+j omega t) phasor, exp(-j k R) wave) and scales the amplitude by R1/R2.
    let r1 = 0.2;
    let r2 = r1 + wavelength(F) / 8.0;
    let e1 = field_at(&aperture, [0.0, 0.0, r1], F)[0];
    let e2 = field_at(&aperture, [0.0, 0.0, r2], F)[0];
    let ratio = e2 / e1;
    assert!(
        (ratio.arg() + PI / 4.0).abs() <= 1e-9,
        "phase step {}",
        ratio.arg()
    );
    assert!((ratio.norm() - r1 / r2).abs() <= 1e-9);
}

#[test]
fn complex_common_response_multiplies_the_wave() {
    let mut aperture = single("isotropic_scalar", [0.0, 0.0, 1.0], [0.0; 3], [0.0; 3]);
    let point = [0.0, 0.1, 0.0];
    let plain = field_at(&aperture, point, F)[2];
    aperture["response"] = json!([0, 1]);
    let rotated = field_at(&aperture, point, F)[2];
    assert!(
        cclose(rotated, plain * c(0.0, 1.0), TOL),
        "{rotated} vs j*{plain}"
    );
    aperture["response"] = json!([0.5, -0.25]);
    let scaled = field_at(&aperture, point, F)[2];
    assert!(cclose(scaled, plain * c(0.5, -0.25), TOL));
    // Missing response defaults to 1.
    aperture.as_object_mut().unwrap().remove("response");
    assert!(cclose(field_at(&aperture, point, F)[2], plain, 0.0));
}

#[test]
fn polarization_is_carried_as_declared_and_never_renormalized() {
    let aperture = single("isotropic_scalar", [0.6, 0.8, 0.0], [0.0; 3], [0.0; 3]);
    let field = field_at(&aperture, [0.0, 0.0, 0.25], F);
    assert!(vclose(field, times([0.6, 0.8, 0.0], wave(F, 0.25)), TOL));
    assert!(cclose(field[1] / field[0], c(0.8 / 0.6, 0.0), 1e-12));

    // Non-unit or missing polarization is refused rather than scaled.
    for bad in [
        json!([2.0, 0.0, 0.0]),
        json!([0.6, 0.8, 0.1]),
        json!([1.0, 0.0]),
        Value::Null,
    ] {
        let mut broken = aperture.clone();
        broken["polarization"] = bad.clone();
        assert!(
            source_basis(&broken, &[[0.0, 0.0, 0.25]], F).is_err(),
            "{bad}"
        );
    }
    let mut missing = aperture.clone();
    missing.as_object_mut().unwrap().remove("polarization");
    assert!(source_basis(&missing, &[[0.0, 0.0, 0.25]], F).is_err());
}

// ----------------------------------------------------------------- rotation

#[test]
fn aperture_pose_rotates_polarization_and_normal() {
    // Rz(90): local x polarization becomes world y.
    let rz = single(
        "isotropic_scalar",
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 90.0],
        [0.0; 3],
    );
    let field = field_at(&rz, [0.0, 0.0, 0.1], F);
    assert!(
        vclose(field, times([0.0, 1.0, 0.0], wave(F, 0.1)), TOL),
        "{field:?}"
    );

    // Ry(90): local x becomes world -z.
    let ry = single(
        "isotropic_scalar",
        [1.0, 0.0, 0.0],
        [0.0, 90.0, 0.0],
        [0.0; 3],
    );
    let field = field_at(&ry, [0.1, 0.0, 0.0], F);
    assert!(
        vclose(field, times([0.0, 0.0, -1.0], wave(F, 0.1)), TOL),
        "{field:?}"
    );

    // Rx(180) keeps x polarization but flips the cosine normal to -z.
    let flipped = single("cosine", [1.0, 0.0, 0.0], [180.0, 0.0, 0.0], [0.0; 3]);
    let back = field_at(&flipped, [0.0, 0.0, 0.1], F);
    let front = field_at(&flipped, [0.0, 0.0, -0.1], F);
    assert_eq!(vnorm(back), 0.0, "+z is now the back side");
    assert!(
        vclose(front, times([1.0, 0.0, 0.0], wave(F, 0.1)), TOL),
        "{front:?}"
    );

    // The pose position moves the element: the field is evaluated from there.
    let moved = single(
        "isotropic_scalar",
        [1.0, 0.0, 0.0],
        [0.0; 3],
        [0.0, 0.0, -0.05],
    );
    let field = field_at(&moved, [0.0, 0.0, 0.1], F);
    assert!(vclose(field, times([1.0, 0.0, 0.0], wave(F, 0.15)), TOL));
}

#[test]
fn custom_element_rotation_composes_world_then_element() {
    // World Rz(90) after element Rx(90): local y polarization -> Rx(90) y = z -> Rz(90) z = z,
    // local z normal -> Rx(90) z = -y -> Rz(90)(-y) = +x. The reversed order would give
    // polarization -x and normal -y, which the cosine model would zero at +x.
    let aperture = custom(
        vec![
            json!({"position_m": [0.0, 0.0, 0.0], "rotation_deg": [90.0, 0.0, 0.0], "polarization": [0.0, 1.0, 0.0]}),
        ],
        "cosine",
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 90.0],
    );
    let r = 0.15;
    let on_axis = field_at(&aperture, [r, 0.0, 0.0], F);
    assert!(
        vclose(on_axis, times([0.0, 0.0, 1.0], wave(F, r)), TOL),
        "{on_axis:?}"
    );
    assert_eq!(
        vnorm(field_at(&aperture, [-r, 0.0, 0.0], F)),
        0.0,
        "behind the rotated normal"
    );
    // Grazing: cos(90 deg) is ~6e-17 in floating point, so the field is only numerically zero.
    assert!(
        vnorm(field_at(&aperture, [0.0, 0.0, r], F)) <= 1e-14,
        "grazing to the rotated normal"
    );

    // Without an element rotation the aperture polarization and pose rotation apply alone.
    let plain = custom(
        vec![json!({"position_m": [0.0, 0.0, 0.0]})],
        "isotropic_scalar",
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 90.0],
    );
    assert!(vclose(
        field_at(&plain, [0.0, 0.0, r], F),
        times([0.0, 1.0, 0.0], wave(F, r)),
        TOL
    ));
    // An element polarization overrides the aperture one before rotation.
    let overridden = custom(
        vec![json!({"position_m": [0.0, 0.0, 0.0], "polarization": [0.0, 1.0, 0.0]})],
        "isotropic_scalar",
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 90.0],
    );
    assert!(vclose(
        field_at(&overridden, [0.0, 0.0, r], F),
        times([-1.0, 0.0, 0.0], wave(F, r)),
        TOL
    ));
}

// ------------------------------------------------------------ element models

#[test]
fn dipole_model_projects_polarization_onto_transverse_plane() {
    let aperture = single("dipole_radiative", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    let r = 0.2;
    // Along the dipole axis there is no radiated field.
    assert_eq!(vnorm(field_at(&aperture, [r, 0.0, 0.0], F)), 0.0);
    // Broadside the full polarization radiates, on both sides (no cosine).
    assert!(vclose(
        field_at(&aperture, [0.0, 0.0, r], F),
        times([1.0, 0.0, 0.0], wave(F, r)),
        TOL
    ));
    assert!(vclose(
        field_at(&aperture, [0.0, 0.0, -r], F),
        times([1.0, 0.0, 0.0], wave(F, r)),
        TOL
    ));
    // At 45 degrees in the xz-plane: x - d (d . x) = (0.5, 0, -0.5).
    let h = r / 2f64.sqrt();
    let field = field_at(&aperture, [h, 0.0, h], F);
    assert!(
        vclose(field, times([0.5, 0.0, -0.5], wave(F, r)), 1e-11),
        "{field:?}"
    );
    // The transverse field is orthogonal to the propagation direction.
    let dot = field[0] * h / r + field[2] * h / r;
    assert!(dot.norm() <= 1e-11);
}

#[test]
fn cosine_model_scales_by_front_cosine_and_zeroes_the_back_half_space() {
    let aperture = single("cosine", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    let r = 0.2;
    // Points in the yz-plane keep x transverse, so only the cosine factor remains.
    for (theta_deg, factor) in [
        (0.0, 1.0),
        (60.0, 0.5),
        (90.0, 0.0),
        (120.0, 0.0),
        (180.0, 0.0),
    ] {
        let theta = f64::to_radians(theta_deg);
        let field = field_at(&aperture, [0.0, r * theta.sin(), r * theta.cos()], F);
        let expected = times([factor, 0.0, 0.0], wave(F, r));
        assert!(
            vclose(field, expected, 1e-11),
            "theta {theta_deg}: {field:?} vs {expected:?}"
        );
        if theta_deg > 90.0 {
            assert_eq!(vnorm(field), 0.0, "theta {theta_deg} must be exactly zero");
        }
    }
    // Front and back differ only by the cosine gate: the dipole model radiates both ways.
    let dipole = single("dipole_radiative", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    assert!(vnorm(field_at(&dipole, [0.0, 0.0, -r], F)) > 1.0);
}

#[test]
fn element_model_names_round_trip_and_unknown_models_are_refused() {
    for (name, model) in [
        ("isotropic_scalar", ElementModel::IsotropicScalar),
        ("dipole_radiative", ElementModel::DipoleRadiative),
        ("cosine", ElementModel::Cosine),
    ] {
        assert_eq!(ElementModel::parse(name).unwrap(), model);
        assert_eq!(model.name(), name);
    }
    assert!(ElementModel::parse("patch").is_err());
    assert!(ElementModel::parse("").is_err());

    let mut aperture = single("cosine", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    assert!(source_basis(&aperture, &[[0.0, 0.0, 0.1]], F).is_ok());
    aperture["element_model"] = json!("patch");
    assert!(
        source_basis(&aperture, &[[0.0, 0.0, 0.1]], F).is_err(),
        "no fallback model"
    );
    aperture.as_object_mut().unwrap().remove("element_model");
    assert!(source_basis(&aperture, &[[0.0, 0.0, 0.1]], F).is_err());
}

// --------------------------------------------------------- frequency scaling

#[test]
fn fields_scale_with_wavelength() {
    // Scaling every length by `a` and the frequency by `1/a` keeps k R and all
    // angles, so the field only loses the 1/R amplitude factor `a`.
    let a = 2.5;
    let rotation = [20.0, -35.0, 50.0];
    let reference = single(
        "dipole_radiative",
        [0.0, 1.0, 0.0],
        rotation,
        [0.01, -0.02, 0.0],
    );
    let scaled = single(
        "dipole_radiative",
        [0.0, 1.0, 0.0],
        rotation,
        [0.01 * a, -0.02 * a, 0.0],
    );
    let e1 = field_at(&reference, [0.05, 0.03, 0.2], F);
    let e2 = field_at(&scaled, [0.05 * a, 0.03 * a, 0.2 * a], F / a);
    assert!(vnorm(e1) > 1.0, "non-trivial field");
    assert!(
        vclose(e2.map(|z| z * a), e1, 1e-9),
        "{e2:?} * {a} vs {e1:?}"
    );

    // At fixed geometry a frequency change moves only the phase: |E| is unchanged.
    let e3 = field_at(&reference, [0.05, 0.03, 0.2], 2.0 * F);
    assert!((vnorm(e3) - vnorm(e1)).abs() <= 1e-11);
    assert!(
        !vclose(e3, e1, 1e-3),
        "phase must differ at twice the frequency"
    );
}

// ----------------------------------------------------------- custom response

#[test]
fn custom_element_response_multiplies_the_common_response() {
    let mut aperture = custom(
        vec![
            json!({"position_m": [0.0, 0.0, 0.0], "response": [0.0, 1.0]}),
            json!({"position_m": [0.01, 0.0, 0.0]}),
        ],
        "isotropic_scalar",
        [0.0, 0.0, 1.0],
        [0.0; 3],
    );
    aperture["response"] = json!([0.5, 0.0]);
    let point = [0.0, 0.02, 0.1];
    let basis = source_basis(&aperture, &[point], F).unwrap();
    assert_eq!(basis.shape(), [1, 3, 2]);
    let r0 = (0.02f64 * 0.02 + 0.1 * 0.1).sqrt();
    let r1 = (0.01f64 * 0.01 + 0.02 * 0.02 + 0.1 * 0.1).sqrt();
    assert!(cclose(
        basis.get(0, 2, 0).unwrap(),
        wave(F, r0) * c(0.0, 0.5),
        TOL
    ));
    assert!(cclose(
        basis.get(0, 2, 1).unwrap(),
        wave(F, r1) * c(0.5, 0.0),
        TOL
    ));
    for component in 0..2 {
        assert_eq!(basis.get(0, component, 0).unwrap(), c(0.0, 0.0));
        assert_eq!(basis.get(0, component, 1).unwrap(), c(0.0, 0.0));
    }
    // A malformed element response is refused.
    aperture["elements"][1]["response"] = json!([1.0]);
    assert!(source_basis(&aperture, &[point], F).is_err());
}

// ------------------------------------------------------------- interpolation

#[test]
fn frequency_response_interpolates_real_and_imaginary_parts_linearly() {
    let mut aperture = single("isotropic_scalar", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    aperture["response"] = json!([7.0, 0.0]);
    aperture["frequency_response"] = json!([
        {"frequency_Hz": 20e9, "response": [0.0, 1.0]},
        {"frequency_Hz": 10e9, "response": [1.0, 0.0]},
        {"frequency_Hz": 40e9, "response": [-1.0, -1.0]}
    ]);
    for (frequency, expected) in [
        (15e9, c(0.5, 0.5)),
        (10e9, c(1.0, 0.0)),
        (20e9, c(0.0, 1.0)),
        (30e9, c(-0.5, 0.0)),
        (40e9, c(-1.0, -1.0)),
    ] {
        let value = element_response(&aperture, frequency).unwrap();
        assert!(
            cclose(value, expected, TOL),
            "{frequency}: {value} vs {expected}"
        );
    }
    // With rows present the scalar response is ignored, as in the reference.
    assert!(cclose(
        element_response(&aperture, 10e9).unwrap(),
        c(1.0, 0.0),
        0.0
    ));
    // The basis carries the interpolated response.
    let field = field_at(&aperture, [0.0, 0.0, 0.1], 15e9);
    assert!(vclose(
        field,
        times([1.0, 0.0, 0.0], wave(15e9, 0.1) * c(0.5, 0.5)),
        TOL
    ));

    // No rows: the scalar response applies; missing both: unity.
    aperture["frequency_response"] = json!([]);
    assert!(cclose(
        element_response(&aperture, 15e9).unwrap(),
        c(7.0, 0.0),
        0.0
    ));
    aperture["frequency_response"] = Value::Null;
    assert!(cclose(
        element_response(&aperture, 15e9).unwrap(),
        c(7.0, 0.0),
        0.0
    ));
    aperture
        .as_object_mut()
        .unwrap()
        .remove("frequency_response");
    aperture.as_object_mut().unwrap().remove("response");
    assert!(cclose(
        element_response(&aperture, 15e9).unwrap(),
        c(1.0, 0.0),
        0.0
    ));
}

#[test]
fn frequency_response_refuses_extrapolation_duplicates_and_malformed_rows() {
    let rows = json!([
        {"frequency_Hz": 10e9, "response": [1.0, 0.0]},
        {"frequency_Hz": 20e9, "response": [0.0, 1.0]}
    ]);
    let mut aperture = single("isotropic_scalar", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    aperture["frequency_response"] = rows.clone();
    assert!(element_response(&aperture, 15e9).is_ok());
    assert!(
        element_response(&aperture, 9.999e9).is_err(),
        "below the table"
    );
    assert!(
        element_response(&aperture, 20.001e9).is_err(),
        "above the table"
    );
    assert!(source_basis(&aperture, &[[0.0, 0.0, 0.1]], 25e9).is_err());

    let mut duplicated = aperture.clone();
    duplicated["frequency_response"]
        .as_array_mut()
        .unwrap()
        .push(json!({"frequency_Hz": 20e9, "response": [0.0, 0.0]}));
    assert!(
        element_response(&duplicated, 15e9).is_err(),
        "duplicate knot"
    );

    // A single knot covers exactly one frequency.
    let mut one = aperture.clone();
    one["frequency_response"] = json!([{"frequency_Hz": 12e9, "response": [0.25, 0.5]}]);
    assert!(cclose(
        element_response(&one, 12e9).unwrap(),
        c(0.25, 0.5),
        0.0
    ));
    assert!(element_response(&one, 12.5e9).is_err());

    for bad in [
        json!([{"frequency_Hz": 10e9, "response": [1.0]}, {"frequency_Hz": 20e9, "response": [0.0, 1.0]}]),
        json!([{"frequency_Hz": 1e13, "response": [1.0, 0.0]}, {"frequency_Hz": 20e9, "response": [0.0, 1.0]}]),
        json!([{"frequency_Hz": 10e9, "response": [1e7, 0.0]}, {"frequency_Hz": 20e9, "response": [0.0, 1.0]}]),
        json!([{"response": [1.0, 0.0]}, {"frequency_Hz": 20e9, "response": [0.0, 1.0]}]),
        json!([[10e9, 1.0, 0.0], {"frequency_Hz": 20e9, "response": [0.0, 1.0]}]),
        json!({"frequency_Hz": 10e9, "response": [1.0, 0.0]}),
    ] {
        let mut broken = aperture.clone();
        broken["frequency_response"] = bad.clone();
        assert!(element_response(&broken, 15e9).is_err(), "{bad}");
    }
}

// ------------------------------------------------------------------ refusals

#[test]
fn points_within_a_ten_thousandth_wavelength_of_an_element_are_singular() {
    let aperture = single("isotropic_scalar", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    let threshold = wavelength(F) * SINGULAR_RADIUS_WAVELENGTHS;
    assert!(
        source_basis(&aperture, &[[0.0; 3]], F).is_err(),
        "coincident point"
    );
    assert!(source_basis(&aperture, &[[0.5 * threshold, 0.0, 0.0]], F).is_err());
    assert!(
        source_basis(
            &aperture,
            &[[0.0, 0.0, 0.1], [0.0, 0.5 * threshold, 0.0]],
            F
        )
        .is_err(),
        "any point"
    );
    let near = field_at(&aperture, [2.0 * threshold, 0.0, 0.0], F);
    assert!(
        ((vnorm(near) * 2.0 * threshold) - 1.0).abs() <= 1e-9,
        "just outside the threshold"
    );

    // The streamed path refuses the same point.
    let spec = json!({"reference_frequency_Hz": F, "tx": aperture});
    let beam = json!({"tx": state("broadside", "uniform")});
    assert!(source_fields(&spec, "tx", &beam, &[[0.0, 0.0, 0.1], [0.0; 3]], F).is_err());
    assert!(source_fields(&spec, "tx", &beam, &[[0.0, 0.0, 0.1]], F).is_ok());
}

#[test]
fn nonfinite_or_unbounded_inputs_are_refused() {
    let aperture = single("dipole_radiative", [1.0, 0.0, 0.0], [0.0; 3], [0.0; 3]);
    let good = [[0.0, 0.0, 0.1]];
    assert!(source_basis(&aperture, &good, F).is_ok());
    for point in [
        [f64::NAN, 0.0, 0.1],
        [0.0, f64::INFINITY, 0.1],
        [0.0, 0.0, 1e7],
    ] {
        assert!(source_basis(&aperture, &[point], F).is_err(), "{point:?}");
        assert!(weighted_source_fields(&aperture, &[point], F, &[c(1.0, 0.0)]).is_err());
    }
    for frequency in [f64::NAN, f64::INFINITY, 0.0, -F, 1e5, 1e13] {
        assert!(
            source_basis(&aperture, &good, frequency).is_err(),
            "{frequency}"
        );
        assert!(element_response(&aperture, frequency).is_err());
    }
    let mut huge = aperture.clone();
    huge["response"] = json!([1e300, 0.0]);
    assert!(
        source_basis(&huge, &good, F).is_err(),
        "response magnitude bound"
    );
    let mut tilted = aperture.clone();
    tilted["transform"]["rotation_deg"] = json!([0.0, 0.0, 1e7]);
    assert!(
        source_basis(&tilted, &good, F).is_err(),
        "rotation magnitude bound"
    );
    assert!(
        source_basis(&json!([]), &good, F).is_err(),
        "aperture must be an object"
    );

    // Weights must be finite and one per element.
    assert!(weighted_source_fields(&aperture, &good, F, &[c(1.0, 0.0)]).is_ok());
    assert!(weighted_source_fields(&aperture, &good, F, &[c(f64::NAN, 0.0)]).is_err());
    assert!(weighted_source_fields(&aperture, &good, F, &[]).is_err());
    assert!(weighted_source_fields(&aperture, &good, F, &[c(1.0, 0.0); 2]).is_err());
    let basis = source_basis(&aperture, &good, F).unwrap();
    assert!(basis.apply_weights(&[c(0.0, f64::INFINITY)]).is_err());
    assert!(basis.apply_weights(&[c(1.0, 0.0); 2]).is_err());
}

#[test]
fn explicit_basis_is_bounded_while_streamed_fields_are_not() {
    let aperture = lattice("planar", [16, 16], "cosine", [0.0; 3], [0.0; 3]);
    let elements = aperture_elements(&aperture).unwrap().len();
    assert_eq!(elements, 256);
    let limit = MAX_BASIS_BYTES / (3 * elements * 16);
    let count = limit + 1;
    let points: Vec<[f64; 3]> = (0..count)
        .map(|i| {
            [
                (i % 101) as f64 * 1e-3 - 0.05,
                (i / 101) as f64 * 1e-3 - 0.05,
                0.3,
            ]
        })
        .collect();
    let error = source_basis(&aperture, &points, F).unwrap_err();
    assert!(format!("{error:?}").contains("source_fields"), "{error:?}");
    // Just inside the bound a smaller basis is fine.
    assert_eq!(
        source_basis(&aperture, &points[..64], F).unwrap().shape(),
        [64, 3, elements]
    );

    let spec = json!({"reference_frequency_Hz": F, "tx": aperture});
    let beam = json!({"tx": state("broadside", "hann")});
    let fields = source_fields(&spec, "tx", &beam, &points, F).unwrap();
    assert_eq!(fields.len(), count);
    assert!(
        fields
            .iter()
            .all(|f| f.iter().all(|z| z.re.is_finite() && z.im.is_finite()))
    );
    // The broadside beam is strongest near the axis, far above the corner sample.
    let axis = points
        .iter()
        .position(|p| p[0].abs() < 1e-9 && p[1].abs() < 1e-9)
        .unwrap();
    assert!(vnorm(fields[axis]) > 3.0 * vnorm(fields[0]));
}

// --------------------------------------------------- basis versus streaming

#[test]
fn basis_layout_is_contiguous_points_components_elements() {
    let aperture = custom(
        vec![
            json!({"position_m": [0.0, 0.0, 0.0], "polarization": [1.0, 0.0, 0.0]}),
            json!({"position_m": [0.01, 0.0, 0.0], "polarization": [0.0, 1.0, 0.0]}),
        ],
        "isotropic_scalar",
        [1.0, 0.0, 0.0],
        [0.0; 3],
    );
    let points = [[0.0, 0.0, 0.1], [0.02, 0.0, 0.1], [0.0, 0.03, 0.1]];
    let basis = source_basis(&aperture, &points, F).unwrap();
    assert_eq!(basis.shape(), [3, 3, 2]);
    assert_eq!((basis.points(), basis.elements()), (3, 2));
    assert_eq!(basis.data().len(), 18);
    for point in 0..3 {
        for component in 0..3 {
            for element in 0..2 {
                let index = (point * 3 + component) * 2 + element;
                assert_eq!(basis.index(point, component, element), Some(index));
                assert_eq!(
                    basis.get(point, component, element),
                    Some(basis.data()[index])
                );
            }
        }
        // Element 0 radiates only x, element 1 only y.
        assert!(basis.get(point, 0, 0).unwrap().norm() > 1.0);
        assert_eq!(basis.get(point, 1, 0).unwrap(), c(0.0, 0.0));
        assert_eq!(basis.get(point, 0, 1).unwrap(), c(0.0, 0.0));
        assert!(basis.get(point, 1, 1).unwrap().norm() > 1.0);
    }
    assert_eq!(basis.index(3, 0, 0), None);
    assert_eq!(basis.index(0, 3, 0), None);
    assert_eq!(basis.index(0, 0, 2), None);
    assert_eq!(basis.get(2, 2, 2), None);
    let data = basis.clone().into_data();
    assert_eq!(data, basis.data().to_vec());

    let empty = source_basis(&aperture, &[], F).unwrap();
    assert_eq!(empty.shape(), [0, 3, 2]);
    assert!(empty.data().is_empty());
    assert!(
        empty
            .apply_weights(&[c(1.0, 0.0), c(0.0, 1.0)])
            .unwrap()
            .is_empty()
    );
    assert!(
        weighted_source_fields(&aperture, &[], F, &[c(1.0, 0.0), c(0.0, 1.0)])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn streamed_fields_equal_basis_times_weights_with_receive_conjugation() {
    let tx = lattice(
        "planar",
        [2, 2],
        "dipole_radiative",
        [10.0, 20.0, 30.0],
        [0.01, 0.0, -0.1],
    );
    let rx = custom(
        vec![
            json!({"position_m": [0.0, 0.0, 0.0]}),
            json!({"position_m": [0.004, 0.0, 0.0], "rotation_deg": [0.0, 15.0, 0.0]}),
            json!({"position_m": [0.0, 0.006, 0.0], "response": [0.5, 0.5]}),
        ],
        "cosine",
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 45.0],
    );
    let reference = 28e9;
    let spec = json!({"reference_frequency_Hz": reference, "tx": tx, "rx": rx});
    let raw = [[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]];
    let beam = json!({"tx": state("steer", "hann"), "rx": explicit(&raw)});
    let points = [
        [0.0, 0.0, 0.2],
        [0.03, -0.02, 0.25],
        [-0.05, 0.04, 0.3],
        [0.01, 0.01, 0.12],
    ];

    // Transmit: streamed fields are bit-for-bit the basis contraction and the
    // explicit ascending-index sum.
    let tx_fields = source_fields(&spec, "tx", &beam, &points, F).unwrap();
    let tx_weights =
        excitation_weights(&spec["tx"], &beam["tx"], F, Some(reference), false).unwrap();
    let tx_basis = source_basis(&spec["tx"], &points, F).unwrap();
    assert_eq!(tx_fields, tx_basis.apply_weights(&tx_weights).unwrap());
    for (p, field) in tx_fields.iter().enumerate() {
        for (k, value) in field.iter().enumerate() {
            let mut acc = c(0.0, 0.0);
            for (n, &w) in tx_weights.iter().enumerate() {
                acc += tx_basis.get(p, k, n).unwrap() * w;
            }
            assert_eq!(*value, acc);
        }
        assert!(vnorm(*field) > 0.1, "non-trivial field at point {p}");
    }
    assert_eq!(
        tx_fields,
        weighted_source_fields(&spec["tx"], &points, F, &tx_weights).unwrap()
    );

    // Receive: explicit weights are `c` in `c^H v`, so the field is
    // sum_n conj(c_n) b_n / |c|, which differs from the forward sum.
    let rx_fields = source_fields(&spec, "rx", &beam, &points, F).unwrap();
    let rx_weights =
        excitation_weights(&spec["rx"], &beam["rx"], F, Some(reference), true).unwrap();
    let rx_basis = source_basis(&spec["rx"], &points, F).unwrap();
    assert_eq!(rx_fields, rx_basis.apply_weights(&rx_weights).unwrap());
    let norm = raw
        .iter()
        .map(|[re, im]| re * re + im * im)
        .sum::<f64>()
        .sqrt();
    for (p, field) in rx_fields.iter().enumerate() {
        for (k, value) in field.iter().enumerate() {
            let mut expected = c(0.0, 0.0);
            for (n, [re, im]) in raw.iter().enumerate() {
                expected += rx_basis.get(p, k, n).unwrap() * c(*re, -*im) / norm;
            }
            assert!(
                cclose(*value, expected, 1e-11),
                "point {p} component {k}: {value} vs {expected}"
            );
        }
    }
    let forward = excitation_weights(&spec["rx"], &beam["rx"], F, Some(reference), false).unwrap();
    let forward_fields = weighted_source_fields(&spec["rx"], &points, F, &forward).unwrap();
    let difference: f64 = rx_fields
        .iter()
        .zip(&forward_fields)
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).norm_sqr())
                .sum::<f64>()
        })
        .sum::<f64>()
        .sqrt();
    assert!(
        difference > 1e-3,
        "receive conjugation must change the field ({difference})"
    );
}

#[test]
fn two_isotropic_elements_interfere_in_closed_form() {
    let aperture = lattice("ula", [2, 1], "isotropic_scalar", [0.0; 3], [0.0; 3]);
    let d = 0.005;
    let positions = aperture_elements(&aperture).unwrap();
    assert_eq!(positions, vec![[-d / 2.0, 0.0, 0.0], [d / 2.0, 0.0, 0.0]]);
    let r = 0.2;
    let slant = (r * r + (d / 2.0) * (d / 2.0)).sqrt();
    let spec = json!({"reference_frequency_Hz": F, "tx": aperture});
    let point = [[0.0, 0.0, r]];

    // Equal explicit weights normalize to 1/sqrt(2) each: on axis both paths are equal.
    let beam = json!({"tx": explicit(&[[1.0, 0.0], [1.0, 0.0]])});
    let field = source_fields(&spec, "tx", &beam, &point, F).unwrap()[0];
    let expected = times([1.0, 0.0, 0.0], wave(F, slant) * 2f64.sqrt());
    assert!(vclose(field, expected, TOL), "{field:?} vs {expected:?}");

    // Focusing at the on-axis point gives the same coherent sum (equal path lengths).
    let mut focus = state("focus", "uniform");
    focus["focus_m"] = json!([0.0, 0.0, r]);
    let focused = source_fields(&spec, "tx", &json!({"tx": focus}), &point, F).unwrap()[0];
    assert!(vclose(focused, expected, TOL));

    // Opposite-phase weights cancel exactly on the symmetry axis.
    let null = json!({"tx": explicit(&[[1.0, 0.0], [-1.0, 0.0]])});
    let cancelled = source_fields(&spec, "tx", &null, &point, F).unwrap()[0];
    assert!(vnorm(cancelled) <= 1e-12, "{cancelled:?}");
}

#[test]
fn source_fields_requires_tx_or_rx_with_a_reference_frequency() {
    let aperture = lattice("ula", [4, 1], "isotropic_scalar", [0.0; 3], [0.0; 3]);
    let mut steer = state("steer", "uniform");
    steer["direction"] = json!([0.5, 0.0, 0.75f64.sqrt()]);
    let spec = json!({"reference_frequency_Hz": F, "tx": aperture.clone(), "rx": aperture});
    let beam = json!({"tx": steer.clone(), "rx": steer});
    let points = [[0.1, 0.0, 0.2]];
    assert!(source_fields(&spec, "tx", &beam, &points, F).is_ok());
    assert!(source_fields(&spec, "rx", &beam, &points, F).is_ok());
    assert!(source_fields(&spec, "lenses", &beam, &points, F).is_err());
    assert!(source_fields(&spec, "", &beam, &points, F).is_err());

    let mut no_rx = spec.clone();
    no_rx.as_object_mut().unwrap().remove("rx");
    assert!(source_fields(&no_rx, "rx", &beam, &points, F).is_err());
    assert!(source_fields(&no_rx, "tx", &beam, &points, F).is_ok());
    let mut no_state = beam.clone();
    no_state.as_object_mut().unwrap().remove("tx");
    assert!(source_fields(&spec, "tx", &no_state, &points, F).is_err());
    assert!(source_fields(&json!([]), "tx", &beam, &points, F).is_err());
    assert!(source_fields(&spec, "tx", &json!(null), &points, F).is_err());

    let mut no_reference = spec.clone();
    no_reference
        .as_object_mut()
        .unwrap()
        .remove("reference_frequency_Hz");
    assert!(source_fields(&no_reference, "tx", &beam, &points, F).is_err());
    let mut bad_reference = spec.clone();
    bad_reference["reference_frequency_Hz"] = json!("28e9");
    assert!(source_fields(&bad_reference, "tx", &beam, &points, F).is_err());

    // A null reference means "use the evaluation frequency" like the reference's None,
    // while a different fixed-phase reference squints the steered beam.
    let mut null_reference = spec.clone();
    null_reference["reference_frequency_Hz"] = Value::Null;
    let at_null = source_fields(&null_reference, "tx", &beam, &points, F).unwrap();
    assert_eq!(
        at_null,
        source_fields(&spec, "tx", &beam, &points, F).unwrap()
    );
    let mut other = spec.clone();
    other["reference_frequency_Hz"] = json!(2.0 * F);
    let squinted = source_fields(&other, "tx", &beam, &points, F).unwrap();
    assert!(
        !vclose(squinted[0], at_null[0], 1e-6),
        "fixed-phase reference must matter"
    );
}
