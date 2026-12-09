use metaclaw_harp::{
    observe::Complex64 as C,
    scene::multiport::{ExcitationHistory, SpectralColumn, extract_histories, extract_spectra},
    two_port::{extract_scattering_n, spectra_n},
};

fn fixture(references: &[f64], s: &[Vec<C>], driven: usize) -> SpectralColumn {
    let a = C {
        re: 1e-10,
        im: -0.4e-10,
    };
    let v = references
        .iter()
        .enumerate()
        .map(|(p, r)| {
            let b = C {
                re: s[p][driven].re * a.re - s[p][driven].im * a.im,
                im: s[p][driven].re * a.im + s[p][driven].im * a.re,
            };
            let incident = if p == driven { a } else { C::default() };
            C {
                re: r.sqrt() * (incident.re + b.re),
                im: r.sqrt() * (incident.im + b.im),
            }
        })
        .collect();
    SpectralColumn {
        driven_port: driven,
        voltage: vec![v],
        source_current: vec![C {
            re: 2. * a.re / references[driven].sqrt(),
            im: 2. * a.im / references[driven].sqrt(),
        }],
    }
}

fn error(a: C, b: C) -> f64 {
    (a.re - b.re).hypot(a.im - b.im)
}

#[test]
fn full_basis_preserves_requested_order_and_reuses_board_extractor() {
    let references = [50., 75., 120.];
    let s = vec![
        vec![
            C { re: 0.2, im: 0.05 },
            C { re: 0.1, im: -0.03 },
            C { re: 0.08, im: 0.02 },
        ],
        vec![
            C { re: 0.1, im: -0.03 },
            C { re: -0.1, im: 0.03 },
            C { re: 0.07, im: 0.01 },
        ],
        vec![
            C { re: 0.08, im: 0.02 },
            C { re: 0.07, im: 0.01 },
            C { re: 0.15, im: 0.02 },
        ],
    ];
    let spectra: Vec<_> = [2, 0, 1]
        .iter()
        .map(|&j| fixture(&references, &s, j))
        .collect();
    let result = extract_spectra(&spectra, &references, &[1e9]).unwrap();
    assert_eq!(
        result
            .columns
            .iter()
            .map(|c| c.driven_port)
            .collect::<Vec<_>>(),
        [2, 0, 1]
    );
    let actual = result.scattering.as_ref().unwrap();
    for p in 0..3 {
        for j in 0..3 {
            assert!(error(actual[0][p][j], s[p][j]) < 3e-16);
        }
    }
    assert!(result.reciprocity_max.unwrap() < 3e-16);
    assert!(result.largest_singular_value.unwrap() < 1.);

    let mut v = vec![vec![vec![C::default(); 3]; 3]];
    let mut i = v.clone();
    for column in &spectra {
        for (p, row) in v[0].iter_mut().enumerate() {
            row[column.driven_port] = column.voltage[0][p];
        }
        i[0][column.driven_port][column.driven_port] = column.source_current[0];
    }
    let board = extract_scattering_n(&v, &i, &references, 1e12).unwrap();
    assert_eq!(actual, &board.s);
    for column in &result.columns {
        for p in 0..3 {
            assert_eq!(
                column.incident[0][p],
                board.incident[0][p][column.driven_port]
            );
            assert_eq!(
                column.reflected[0][p],
                board.reflected[0][p][column.driven_port]
            );
        }
    }
}

#[test]
fn selected_columns_do_not_invent_uncomputed_matrix_metrics() {
    let references = [50., 75.];
    let s = vec![
        vec![C { re: 0.3, im: 0.2 }, C { re: 0.1, im: -0.02 }],
        vec![C { re: 0.1, im: -0.02 }, C { re: 0.2, im: -0.1 }],
    ];
    let result = extract_spectra(&[fixture(&references, &s, 1)], &references, &[2e9]).unwrap();
    assert!(result.scattering.is_none());
    assert!(result.reciprocity_max.is_none());
    assert!(result.largest_singular_value.is_none());
    for (p, row) in s.iter().enumerate() {
        assert!(error(result.columns[0].scattering[0][p], row[1]) < 3e-16);
    }
    let json = result.to_json();
    assert_eq!(json["excitation_columns"], serde_json::json!([1]));
    assert!(json["s"].is_null());
    assert_eq!(json["columns"][0]["a"][0].as_array().unwrap().len(), 2);
    assert_eq!(json["columns"][0]["b"][0].as_array().unwrap().len(), 2);
}

#[test]
fn singleton_and_unequal_references_have_correct_input_impedance() {
    let references = [73.];
    let s = vec![vec![C { re: 0.25, im: 0. }]];
    let result = extract_spectra(&[fixture(&references, &s, 0)], &references, &[1e9]).unwrap();
    assert!((result.columns[0].input_impedance_ohm[0].re - 73. * 1.25 / 0.75).abs() < 1e-12);
    assert_eq!(result.reciprocity_max, Some(0.));
    assert!((result.largest_singular_value.unwrap() - 0.25).abs() < 1e-15);
}

#[test]
fn history_wrapper_is_the_existing_midpoint_transform() {
    let histories = vec![ExcitationHistory {
        driven_port: 0,
        history: vec![
            vec![[0.2, 0.01, 1.], [0.1, 0., 0.]],
            vec![[0.3, 0.01, 0.8], [0.12, 0., 0.]],
            vec![[0.1, 0.01, 0.3], [0.07, 0., 0.]],
        ],
    }];
    let frequencies = [1e9, 1.2e9];
    let (voltage, source_current) = spectra_n(&histories[0].history, 0, &frequencies, 1e-11, 50.);
    let expected = extract_spectra(
        &[SpectralColumn {
            driven_port: 0,
            voltage,
            source_current,
        }],
        &[50., 75.],
        &frequencies,
    )
    .unwrap();
    let actual = extract_histories(&histories, &[50., 75.], &frequencies, 1e-11).unwrap();
    assert_eq!(actual.to_json(), expected.to_json());
}

#[test]
fn malformed_or_singular_inputs_refuse() {
    let references = [50., 75.];
    let s = vec![vec![C::default(); 2]; 2];
    let column = fixture(&references, &s, 0);
    assert!(extract_spectra(&[], &references, &[1e9]).is_err());
    assert!(extract_spectra(&[column.clone(), column.clone()], &references, &[1e9]).is_err());
    assert!(extract_spectra(std::slice::from_ref(&column), &[0., 75.], &[1e9]).is_err());
    assert!(extract_spectra(std::slice::from_ref(&column), &references, &[f64::NAN]).is_err());
    let mut missing = column.clone();
    missing.voltage[0].pop();
    assert!(extract_spectra(&[missing], &references, &[1e9]).is_err());
    let mut zero = column.clone();
    zero.source_current[0] = C::default();
    assert!(extract_spectra(&[zero], &references, &[1e9]).is_err());
    let mut foreign = column;
    foreign.driven_port = 2;
    assert!(extract_spectra(&[foreign], &references, &[1e9]).is_err());
    assert!(extract_histories(&[], &references, &[1e9], 0.).is_err());
}
