//! The crate's f64 twin of the vertex shader's placement (INTERFACE.md 1): part frame -> board frame.
//! Used by the tests (golden values of INTERFACE.md 1.1) and by anyone who needs a part's points on the
//! board without a GPU.

/// A part record as the shader reads it: x, y, rotation, zBase, zFar, side (the first six floats of `parts`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub x: f64,
    pub y: f64,
    pub rotation: f64,
    pub z_base: f64,
    pub z_far: f64,
    pub side: f64,
}

impl Placed {
    pub fn of_record(r: &[f32; 8]) -> Placed {
        Placed {
            x: r[0] as f64,
            y: r[1] as f64,
            rotation: r[2] as f64,
            z_base: r[3] as f64,
            z_far: r[4] as f64,
            side: r[5] as f64,
        }
    }
}

/// Board (X, Y, Z) of the part-frame point `q` (the instance transform already applied). `through`: the
/// instance is flagged `THROUGH`; `factor` the thickness factor; `inset` lane T's `uInset`.
pub fn place(q: [f64; 3], p: &Placed, through: bool, factor: f64, inset: f64) -> [f64; 3] {
    let (s, c) = p.rotation.to_radians().sin_cos();
    let f = factor.max(1e-6);
    let x = p.x + q[0] * c + q[1] * s;
    let y = p.y - q[0] * s + q[1] * c;
    let z = if through && q[2] < 0.0 {
        p.z_far + p.side * q[2] / f
    } else {
        p.z_base + p.side * (inset + q[2] / f)
    };
    [x, y, z]
}
