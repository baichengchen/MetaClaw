use metaclaw_lens::{planar_material::*, planar_weights::C0};
use num_complex::Complex64 as C;
use serde_json::json;

#[test]
fn air_zero_depth_and_passive_slab_limits() {
    let air = json!({"epsilon_r":1.,"loss_tangent":0.});
    for value in slab_transmission(&[0., 0.001, 0.05], 60e9, &air).unwrap() {
        assert!((value - 1.).norm() < 1e-12);
    }
    let pla = json!({"epsilon_r":2.57,"loss_tangent":0.015});
    let values = slab_transmission(&[0., 0.001, 0.01], 60e9, &pla).unwrap();
    assert!((values[0] - 1.).norm() < 1e-14);
    assert!(values.iter().all(|v| v.norm() <= 1. + 1e-12));
    assert!(values[2].norm() < values[1].norm());
    let n = C::new(2.57, -2.57 * 0.015).sqrt();
    assert_eq!(
        values,
        slab_transmission_index(&[0., 0.001, 0.01], 60e9, &[n, n, n]).unwrap()
    );
}

#[test]
fn grounded_reference_and_lossless_quarter_wave() {
    let material = json!({"epsilon_r":4.,"loss_tangent":0.});
    let f = 60e9;
    let h = C0 / f / 8.;
    let values = grounded_slab_reflection(&[0., h], f, &material, "face").unwrap();
    assert!((values[0] + 1.).norm() < 1e-14);
    assert!((values[1] - 1.).norm() < 1e-14);
    let referenced = grounded_slab_reflection(&[h], f, &material, "pec_plane").unwrap()[0];
    assert!((referenced - C::new(0., std::f64::consts::FRAC_PI_2).exp()).norm() < 1e-14);
    assert!(grounded_slab_reflection(&[h], f, &material, "unknown").is_err());
}

#[test]
fn mixing_endpoints_table_domain_and_unknown_model() {
    let mut material = json!({"epsilon_r":2.57,"loss_tangent":0.015,"effective_permittivity":{"model":"linear_volume_average"}});
    for law in ["linear_volume_average", "maxwell_garnett"] {
        material["effective_permittivity"]["model"] = json!(law);
        let values = effective_permittivity(&material, &[0., 1.]).unwrap();
        assert!((values[0] - 1.).norm() < 1e-14);
        assert!((values[1] - C::new(2.57, -2.57 * 0.015)).norm() < 1e-14);
    }
    material["effective_permittivity"] = json!({"model":"table","table":[{"infill_fraction":0.2,"epsilon_r":1.2,"loss_tangent":0.01},{"infill_fraction":0.8,"epsilon_r":2.4,"loss_tangent":0.03}]});
    let middle = effective_permittivity(&material, &[0.5]).unwrap()[0];
    assert!((middle - C::new(1.8, -0.036)).norm() < 1e-14);
    assert!(effective_permittivity(&material, &[0.1]).is_err());
    material["effective_permittivity"]["model"] = json!("unknown");
    assert!(effective_permittivity(&material, &[0.5]).is_err());
}

#[test]
fn unit_cell_interpolation_and_refused_shapes() {
    let table = json!({"frequency_grid_Hz":[59e9,61e9],"states":[{"transmission":[[0.5,0.2],[0.7,-0.4]]},{"transmission":[[0.1,0.],[0.1,0.]]}]});
    let values = unit_cell_transmission(&table, &[1, 0, 1], 60e9).unwrap();
    assert!((values[1] - C::new(0.6, -0.1)).norm() < 1e-14);
    assert_eq!(values[0], values[2]);
    assert!(unit_cell_transmission(&table, &[2], 60e9).is_err());
    assert!(unit_cell_transmission(&table, &[0], 62e9).is_err());
    assert!(
        surface_response(
            &json!({"family":"metal_zone_plate","interaction":"transmissive","mask":[0.5]}),
            60e9
        )
        .is_err()
    );
    assert!(
        surface_response(
            &json!({"family":"dielectric_grin","interaction":"reflective"}),
            60e9
        )
        .is_err()
    );
    assert!(
        surface_response(
            &json!({"family":"unknown","interaction":"transmissive"}),
            60e9
        )
        .is_err()
    );
}

#[test]
fn an_exact_interior_table_knot_preserves_its_signed_zero_phase() {
    let table = json!({"frequency_grid_Hz":[59e9,60e9,61e9],"states":[{"transmission":[[-0.9,-0.0],[-0.9,-0.0],[-0.9,-0.0]]}]});
    let value = unit_cell_transmission(&table, &[0], 60e9).unwrap()[0];
    assert!(value.im.is_sign_negative());
    assert_eq!(value.arg(), -std::f64::consts::PI);
}
