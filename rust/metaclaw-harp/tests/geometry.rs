use metaclaw_harp::{
    Error,
    physical::{Solid, exposed_union_faces},
};

fn box_(id: &str, bounds: [f64; 6]) -> Solid {
    Solid {
        id: id.into(),
        material: 0,
        bounds,
    }
}
fn area(boxes: &[Solid]) -> f64 {
    exposed_union_faces(boxes)
        .unwrap()
        .iter()
        .map(|f| {
            (0..3)
                .filter(|&a| a != f.normal_axis)
                .map(|a| f.bounds[2 * a + 1] - f.bounds[2 * a])
                .product::<f64>()
        })
        .sum()
}

#[test]
fn partitioned_cube_has_only_exterior_area() {
    let full = [box_("whole", [0., 2., 0., 2., 0., 2.])];
    let split = [
        box_("left", [0., 1., 0., 2., 0., 2.]),
        box_("right", [1., 2., 0., 2., 0., 2.]),
    ];
    assert_eq!(area(&full), 24.);
    assert_eq!(area(&split), 24.);
    assert!(
        exposed_union_faces(&split)
            .unwrap()
            .iter()
            .all(|f| !(f.normal_axis == 0 && f.bounds[0] == 1.))
    );
}

#[test]
fn partial_contact_subtracts_exact_shared_patch() {
    let boxes = [
        box_("main", [0., 1., 0., 2., 0., 2.]),
        box_("branch", [1., 2., 0.5, 1.5, 0.5, 1.5]),
    ];
    // Main 16 + branch6 minus both sides of the unit contact.
    assert_eq!(area(&boxes), 20.);
    assert_eq!(
        exposed_union_faces(&boxes)
            .unwrap()
            .iter()
            .filter(|f| f.normal_axis == 0 && f.bounds[0] == 1.)
            .count(),
        4
    );
}

#[test]
fn finite_overlap_and_touching_different_materials_refuse() {
    let first = box_("a", [0., 1., 0., 1., 0., 1.]);
    let overlap = box_("b", [0.5, 1.5, 0., 1., 0., 1.]);
    assert_eq!(
        exposed_union_faces(&[first.clone(), overlap]),
        Err(Error::Overlap)
    );
    let mut unlike = box_("c", [1., 2., 0., 1., 0., 1.]);
    unlike.material = 1;
    assert_eq!(exposed_union_faces(&[first, unlike]), Err(Error::Overlap));
}

#[test]
fn enclosed_cavity_surface_is_retained() {
    let boxes = [
        box_("left", [0., 1., 0., 3., 0., 3.]),
        box_("right", [2., 3., 0., 3., 0., 3.]),
        box_("bottom", [1., 2., 0., 1., 0., 3.]),
        box_("top", [1., 2., 2., 3., 0., 3.]),
        box_("back", [1., 2., 1., 2., 0., 1.]),
        box_("front", [1., 2., 1., 2., 2., 3.]),
    ];
    assert_eq!(area(&boxes), 60.); // outer54 + six unit cavity walls.
}
