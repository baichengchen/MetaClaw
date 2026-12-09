use metaclaw_amplifier::{coupling, raw::Raw, terminal};
use num_complex::Complex64 as C;
use serde_json::{Value, json};
fn input(v: Value) -> coupling::Input {
    serde_json::from_value(v).unwrap()
}
#[test]
fn ideal_wave_through_works_without_singular_y_conversion() {
    let v = input(
        json!({"frequencies_Hz":[50e9],"blocks":[{"id":"through","ports":[["a","0"],["b","0"]],"kind":"S","data":[[[0,1],[1,0]]],"reference_ohm":50.,"convention":coupling::CONVENTION,"current_direction":coupling::CURRENT_DIRECTION}],"elements":[],"external_ports":[["a","0"],["b","0"]],"reference_ohm":50.,"incident_waves":null,"condition_limit":1e12}),
    );
    let r = coupling::compose(&v).unwrap();
    for row in 0..2 {
        for col in 0..2 {
            assert!(
                (r["S"][0][row][col]["re"].as_f64().unwrap() - if row == col { 0. } else { 1. })
                    .abs()
                    < 1e-14
            );
        }
    }
    assert!(r["normalized_residual"][0].as_f64().unwrap() < 1e-14);
}
#[test]
fn finite_shared_return_is_preserved_and_floating_terminal_refuses() {
    let mut v = input(
        json!({"frequencies_Hz":[50e9],"blocks":[],"elements":[{"id":"R","kind":"R","p":"a","n":"b","value":5.},{"id":"RG","kind":"R","p":"r","n":"0","value":2.}],"external_ports":[["a","0"],["b","r"]],"reference_ohm":50.,"incident_waves":null,"condition_limit":1e12}),
    );
    let r = coupling::compose(&v).unwrap();
    assert!((r["S"][0][0][0]["re"].as_f64().unwrap() - 7. / 107.).abs() < 1e-14);
    v.external_ports = vec![["a".into(), "b".into()]];
    v.elements.pop();
    assert!(coupling::compose(&v).is_err());
}
fn op() -> Raw {
    [
        ("v(c)", 1.3),
        ("v(b)", 0.89),
        ("v(e)", 0.),
        ("v(bn)", 0.),
        ("v(xq.t)", 10.),
        ("i(vt0)", -0.001),
        ("i(vt1)", -0.0001),
        ("i(vt2)", 0.0011),
        ("i(vt3)", 0.),
    ]
    .into_iter()
    .map(|(n, v)| (n.into(), vec![C::new(v, 0.)]))
    .collect()
}
fn ac(col: usize) -> Raw {
    let mut r = Raw::new();
    r.insert("frequency".into(), vec![C::new(58e9, 0.)]);
    for (row, n) in terminal::TERMINALS.iter().enumerate() {
        r.insert(
            format!("v({n})"),
            vec![C::new(if row == col { 1. } else { 0. }, 0.)],
        );
        r.insert(
            format!("i(vt{row})"),
            vec![C::new(if row == col { -0.003 } else { 0.001 }, 0.)],
        );
    }
    r
}
#[test]
fn active_basis_gauge_kcl_and_real_dc_are_required() {
    let good = terminal::readback(&[58e9], &op(), |_, c| Ok(ac(c)), &json!({})).unwrap();
    assert_eq!(good["terminal_order"], json!(terminal::TERMINALS));
    for mode in 0..4 {
        let r = terminal::readback(
            &[58e9],
            &op(),
            |_, c| {
                let mut raw = ac(c);
                if c == 0 {
                    match mode {
                        0 => raw.get_mut("v(c)").unwrap()[0] = C::new(0., 0.),
                        1 => raw.get_mut("i(vt0)").unwrap()[0] += C::new(0.1, 0.),
                        2 => raw.get_mut("frequency").unwrap()[0] = C::new(59e9, 0.),
                        _ => raw.get_mut("frequency").unwrap()[0].im = 1.,
                    }
                }
                Ok(raw)
            },
            &json!({}),
        );
        assert!(r.is_err());
    }
    let mut dc = op();
    dc.get_mut("v(c)").unwrap()[0].im = 0.1;
    assert!(terminal::dc(&dc).is_err());
}
#[test]
fn terminal_deck_preserves_four_independent_biases_and_frequency_roster() {
    let d = terminal::compile(
        &json!({"c":1.3,"b":0.89,"e":0.01,"bn":0.001}),
        &[48e9, 50.123e9],
    )
    .unwrap();
    assert_eq!(d.matches("ac lin 1 ").count(), 8);
    assert!(d.contains("VT3 bn 0 DC "));
    assert!(d.contains("XQ c b e bn npn13G2 Nx=10"));
    assert!(!d.contains("selft=0"));
    assert!(terminal::compile(&json!({"c":1.3,"b":0.89,"e":0.01}), &[50e9]).is_err());
}
