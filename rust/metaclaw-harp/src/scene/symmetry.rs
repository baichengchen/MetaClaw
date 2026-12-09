//! Declared exterior symmetry and full-structure terminal conventions.
//!
//! A magnetic wall occupies the dual plane halfway across the exterior guard
//! interval. Electric walls occupy the exterior primary node plane. Geometry
//! touching a dual wall is extended only through that guard interval for the
//! aligned material compiler; every active control volume is unchanged.

use super::Result;
use serde_json::{Value, json};

pub const FACES: [&str; 6] = ["x_low", "x_high", "y_low", "y_high", "z_low", "z_high"];
const TOL: f64 = 1e-12;

/// One exact half-domain reduction with its source/measurement convention.
#[derive(Clone, Debug, PartialEq)]
pub struct Symmetry {
    pub plane: String,
    pub kind: String,
    pub position_m: f64,
}

impl Symmetry {
    /// The full structure uses the scene's 50-ohm reference. The half-domain
    /// voltage/current conventions require a different physical source load.
    pub fn port_resistance_ohm(&self) -> f64 {
        if self.kind == "magnetic" { 100. } else { 25. }
    }
    /// Multiply the measured half-domain input impedance by this factor.
    pub fn impedance_scale(&self) -> f64 {
        if self.kind == "magnetic" { 0.5 } else { 2. }
    }
    pub fn full_structure_factor(&self) -> f64 {
        2.
    }
    /// Scale a full-structure Thevenin voltage to the executed half port.
    pub fn source_voltage_full_to_half(&self) -> f64 {
        if self.kind == "magnetic" { 1. } else { 0.5 }
    }
    pub fn record(&self) -> Value {
        json!({
            "schema":"metaclaw.harp-symmetry/1", "used":true,
            "plane":self.plane, "kind":self.kind, "position_m":self.position_m,
            "wall_grid":if self.kind == "magnetic" {"dual"} else {"primary"},
            "full_structure_factor":self.full_structure_factor(),
            "impedance_half_to_full":self.impedance_scale(),
            "half_domain_source_resistance_ohm":self.port_resistance_ohm(),
            "full_structure_reference_ohm":50.,
            "voltage_half_to_full":if self.kind == "magnetic" {1.} else {2.},
            "current_half_to_full":if self.kind == "magnetic" {2.} else {1.},
            "source_voltage_full_to_half":self.source_voltage_full_to_half(),
            "source_amplitude_reference":"full_structure",
            "qualification":"structural symmetry admission; physical agreement requires a paired full-domain run"
        })
    }
}

pub(super) fn pmc_faces(scene: &Value) -> [bool; 6] {
    FACES.map(|name| scene["boundary"]["faces"][name] == "pmc")
}

pub(super) fn pec_faces(scene: &Value) -> [bool; 6] {
    FACES.map(|name| scene["boundary"]["faces"][name] == "pec")
}

pub(super) fn position(axes: &[Vec<f64>; 3], face: usize, pmc: bool) -> f64 {
    let axis = &axes[face / 2];
    if face.is_multiple_of(2) {
        if pmc {
            (axis[0] + axis[1]) / 2.
        } else {
            axis[0]
        }
    } else {
        let last = axis.len() - 1;
        if pmc {
            (axis[last - 1] + axis[last]) / 2.
        } else {
            axis[last]
        }
    }
}

pub(super) fn touching(x: f64, y: f64) -> bool {
    (x - y).abs() <= TOL
}

/// The only non-node-aligned coordinate admitted by the ordinary scene
/// compiler is an explicitly declared PMC exterior plane.
pub(super) fn is_dual_wall_coordinate(
    axes: &[Vec<f64>; 3],
    pmc: [bool; 6],
    a: usize,
    x: f64,
) -> bool {
    (0..2).any(|side| pmc[2 * a + side] && touching(x, position(axes, 2 * a + side, true)))
}

pub(super) fn extend_guard(bounds: &mut [f64; 6], axes: &[Vec<f64>; 3], pmc: [bool; 6]) {
    for face in 0..6 {
        if pmc[face] && touching(bounds[face], position(axes, face, true)) {
            let axis = &axes[face / 2];
            bounds[face] = if face % 2 == 0 {
                axis[0]
            } else {
                axis[axis.len() - 1]
            };
        }
    }
}

pub(super) fn admit(
    scene: &Value,
    axes: &[Vec<f64>; 3],
    aperture: [f64; 6],
    line: [[f64; 3]; 2],
    distributed: bool,
) -> Result<Option<Symmetry>> {
    let Some(value) = scene.get("symmetry") else {
        return Ok(None);
    };
    let object = value
        .as_object()
        .ok_or("Symmetry requires one exterior plane and one electric or magnetic kind.")?;
    if object.len() != 2 || !object.contains_key("plane") || !object.contains_key("kind") {
        return Err(
            "Symmetry requires one exterior plane and one electric or magnetic kind.".into(),
        );
    }
    let face = FACES
        .iter()
        .position(|name| value["plane"] == *name)
        .ok_or("Symmetry plane must name an exterior boundary face.")?;
    let kind = value["kind"]
        .as_str()
        .ok_or("Symmetry kind must be electric or magnetic.")?;
    let boundary = match kind {
        "magnetic" => "pmc",
        "electric" => "pec",
        _ => return Err("Symmetry kind must be electric or magnetic.".into()),
    };
    if scene["boundary"]["type"] != "faces" || scene["boundary"]["faces"][FACES[face]] != boundary {
        return Err("Symmetry kind must match the declared exterior PEC or PMC wall.".into());
    }
    if distributed {
        return Err(
            "Symmetry reductions currently require the uniform-current lumped port.".into(),
        );
    }
    let axis = face / 2;
    let wall = position(axes, face, kind == "magnetic");
    let direction = (0..3)
        .find(|&a| line[0][a] != line[1][a])
        .ok_or("Symmetry requires a nonzero axis-aligned port.")?;
    if !touching(aperture[face], wall) {
        return Err("A symmetry-reduced port must terminate on the declared plane; off-plane image ports are not implemented.".into());
    }
    if kind == "magnetic" {
        if direction == axis
            || !line.iter().all(|p| touching(p[axis], wall))
            || aperture[2 * axis + 1] <= aperture[2 * axis]
        {
            return Err("A magnetic symmetry port must carry tangential current in an aperture cut by the wall.".into());
        }
    } else if direction != axis || !line.iter().any(|p| touching(p[axis], wall)) {
        return Err(
            "An electric symmetry port must carry normal current and terminate on the wall.".into(),
        );
    }
    Ok(Some(Symmetry {
        plane: FACES[face].into(),
        kind: kind.into(),
        position_m: wall,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input(kind: &str, wall: &str) -> Value {
        json!({"symmetry":{"plane":"x_low","kind":kind},"boundary":{"type":"faces","faces":{"x_low":wall}}})
    }
    #[test]
    fn magnetic_cut_port_reports_full_structure_conventions() {
        let a = [
            vec![-1., 1., 3., 5.],
            vec![0., 1., 2., 3.],
            vec![0., 1., 2., 3.],
        ];
        let s = admit(
            &input("magnetic", "pmc"),
            &a,
            [0., 3., 1., 2., 1., 1.],
            [[0., 1., 1.], [0., 2., 1.]],
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(s.port_resistance_ohm(), 100.);
        assert_eq!(s.impedance_scale(), 0.5);
        assert_eq!(s.record()["current_half_to_full"], 2.);
        assert_eq!(s.record()["full_structure_factor"], 2.);
    }
    #[test]
    fn electric_half_gap_reports_full_structure_conventions() {
        let a = [
            vec![0., 1., 2., 3.],
            vec![0., 1., 2., 3.],
            vec![0., 1., 2., 3.],
        ];
        let s = admit(
            &input("electric", "pec"),
            &a,
            [0., 1., 1., 2., 1., 1.],
            [[0., 1.5, 1.], [1., 1.5, 1.]],
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(s.port_resistance_ohm(), 25.);
        assert_eq!(s.impedance_scale(), 2.);
        assert_eq!(s.record()["voltage_half_to_full"], 2.);
    }
    #[test]
    fn off_plane_and_wrong_polarity_ports_fail_closed() {
        let a = [
            vec![-1., 1., 3., 5.],
            vec![0., 1., 2., 3.],
            vec![0., 1., 2., 3.],
        ];
        assert!(
            admit(
                &input("magnetic", "pec"),
                &a,
                [0., 3., 1., 2., 1., 1.],
                [[0., 1., 1.], [0., 2., 1.]],
                false
            )
            .is_err()
        );
        assert!(
            admit(
                &input("magnetic", "pmc"),
                &a,
                [1., 3., 1., 2., 1., 1.],
                [[1., 1., 1.], [1., 2., 1.]],
                false
            )
            .is_err()
        );
        assert!(
            admit(
                &input("magnetic", "pmc"),
                &a,
                [0., 3., 1., 2., 1., 1.],
                [[0., 1.5, 1.], [3., 1.5, 1.]],
                false
            )
            .is_err()
        );
    }
    #[test]
    fn guard_extension_preserves_physical_wall_coordinate() {
        let a = [
            vec![-1., 1., 3., 5.],
            vec![0., 1., 2., 3.],
            vec![0., 1., 2., 3.],
        ];
        let mut b = [0., 3., 1., 2., 1., 1.];
        extend_guard(&mut b, &a, [true, false, false, false, false, false]);
        assert_eq!(b, [-1., 3., 1., 2., 1., 1.]);
        assert_eq!(position(&a, 0, true), 0.);
    }
}
