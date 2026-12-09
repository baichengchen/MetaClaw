use super::*;
use std::collections::BTreeMap;
pub fn wire(f: &Value, d: &Decoded) -> Result<()> {
    let b = &f["current_basis"];
    let nv = d.vertices.len() / 3;
    let ns = d.indices.len() / 2;
    let nc = d.currents.len() / 2;
    require(ns == nv - 1, "Wire segment count differs from solved basis")?;
    let u = floats(&b["material_u_m"], Some(&[nv]), true)?;
    let weights = floats(&b["source_weights"], Some(&[nc]), true)?;
    let source = bytes(&b["source_segments"], "|u1", Some(&[ns]))?;
    let charges = floats(&b["charge_c_per_m"], Some(&[ns, 2]), true)?;
    let mut expected = vec![0.0; nv];
    require(
        close(u[0], -0.029) && close(u[nv - 1], 0.029),
        "Wire material span differs",
    )?;
    let q = number(&f["curvature_m_inv"])?;
    for (i, u) in u.iter().enumerate() {
        require(
            bent_point(*u, 0., 0., q)
                .iter()
                .enumerate()
                .all(|(a, x)| close(d.vertices[3 * i + a], *x)),
            "Wire coordinates differ from bend",
        )?;
    }
    for i in 0..ns {
        require(
            d.indices[2 * i] == i as i32 && d.indices[2 * i + 1] == i as i32 + 1 && u[i + 1] > u[i],
            "Wire connectivity or material order differs",
        )?;
        let active = u[i] >= -0.001 - 1e-15 && u[i + 1] <= 0.001 + 1e-15;
        require(
            source[i] == u8::from(active),
            "Wire finite source differs from physical support",
        )?;
        let length = (0..3).fold(0.0_f64, |a, k| {
            a.hypot(d.vertices[3 * (i + 1) + k] - d.vertices[3 * i + k])
        });
        require(length > 0., "Degenerate wire segment")?;
        if active {
            expected[i] += length / 0.004;
            expected[i + 1] += length / 0.004;
        }
        let left = if i == 0 {
            [0., 0.]
        } else {
            [d.currents[2 * (i - 1)], d.currents[2 * (i - 1) + 1]]
        };
        let right = if i == ns - 1 {
            [0., 0.]
        } else {
            [d.currents[2 * i], d.currents[2 * i + 1]]
        };
        let scale = 2. * std::f64::consts::PI * 2.4e9 * length;
        let charge = [-(right[1] - left[1]) / scale, (right[0] - left[0]) / scale];
        require(
            (charges[2 * i] - charge[0]).hypot(charges[2 * i + 1] - charge[1])
                <= 1e-10 * charge[0].hypot(charge[1]).max(1e-12),
            "Wire charge violates current continuity",
        )?;
    }
    require(
        close(weights.iter().sum(), 1.)
            && weights
                .iter()
                .enumerate()
                .all(|(i, w)| close(*w, expected[i + 1])),
        "Source weights differ from finite source",
    )?;
    let current = weights.iter().enumerate().fold([0., 0.], |mut a, (i, w)| {
        a[0] += w * d.currents[2 * i];
        a[1] += w * d.currents[2 * i + 1];
        a
    });
    require(
        cclose(current, pair(&f["port"]["current_peak_a"])?),
        "Port current is not work-conjugate to solved current",
    )
}
pub fn printed(f: &Value, d: &Decoded) -> Result<()> {
    let g = &f["geometry"];
    let b = &f["current_basis"];
    let nv = d.vertices.len() / 3;
    let nt = d.indices.len() / 3;
    let nc = integer(&b["block_counts"][0], 200000)?;
    let nd = integer(&b["block_counts"][1], 200000)?;
    let uv = floats(&g["material_uv_m"], Some(&[nv, 2]), true)?;
    let offsets = floats(&g["layer_offsets_m"], Some(&[nv]), true)?;
    let tags = ints(&g["interface_ids"], Some(&[nt]))?;
    let protected = bytes(&g["protected_face_mask"], "|u1", Some(&[nt]))?;
    let source = bytes(&b["source_face_mask"], "|u1", Some(&[nt]))?;
    let edges = ints(&b["basis_edges"], Some(&[nd, 2]))?;
    let supports = ints(&b["basis_triangles"], Some(&[nd, 2]))?;
    let selected = ints(&b["conductor_basis_indices"], Some(&[nc]))?;
    let mut ranges = [
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ];
    let mut feeds: [Vec<i32>; 2] = Default::default();
    let q = number(&f["curvature_m_inv"])?;
    for i in 0..nv {
        let u = uv[2 * i];
        let v = uv[2 * i + 1];
        let z = offsets[i];
        ranges[0] = ranges[0].min(u);
        ranges[1] = ranges[1].max(u);
        ranges[2] = ranges[2].min(v);
        ranges[3] = ranges[3].max(v);
        require(
            u.abs() <= 0.032 + 1e-12
                && v.abs() <= 0.006 + 1e-12
                && close(z.abs(), 0.000125)
                && bent_point(u, v, z, q)
                    .iter()
                    .enumerate()
                    .all(|(a, x)| close(*x, d.vertices[3 * i + a])),
            "Printed material, layer or bend coordinates disagree",
        )?;
        if close(z, 0.000125) && v.abs() <= 0.001 + 1e-14 {
            if close(u, -0.001) {
                feeds[0].push(i as i32);
            }
            if close(u, 0.001) {
                feeds[1].push(i as i32);
            }
        }
    }
    require(
        ranges
            .iter()
            .zip([-0.032, 0.032, -0.006, 0.006])
            .all(|(a, b)| close(*a, b)),
        "Printed laminate dimensions incomplete",
    )?;
    type Incidence = BTreeMap<[i32; 2], Vec<(usize, [i32; 2])>>;
    let mut incidence = Incidence::new();
    let mut physical = vec![false; nt];
    for t in 0..nt {
        let face = &d.indices[3 * t..3 * t + 3];
        let tag = tags[t];
        let boundary = [
            face.iter().all(|i| close(offsets[*i as usize], 0.000125)),
            face.iter().all(|i| close(offsets[*i as usize], -0.000125)),
            face.iter().all(|i| close(uv[2 * (*i as usize)], -0.032)),
            face.iter().all(|i| close(uv[2 * (*i as usize)], 0.032)),
            face.iter()
                .all(|i| close(uv[2 * (*i as usize) + 1], -0.006)),
            face.iter().all(|i| close(uv[2 * (*i as usize) + 1], 0.006)),
        ];
        require(
            (0..=5).contains(&tag) && boundary[tag as usize],
            "Interface tag differs from support",
        )?;
        let width = face
            .iter()
            .all(|i| uv[2 * (*i as usize) + 1].abs() <= 0.001 + 1e-14);
        let within = |lo: f64, hi: f64| {
            face.iter().all(|i| {
                let u = uv[2 * (*i as usize)];
                u >= lo - 1e-14 && u <= hi + 1e-14
            })
        };
        let region = if tag == 0 && width && within(-0.029, -0.001) {
            1
        } else if tag == 0 && width && within(0.001, 0.029) {
            2
        } else {
            0
        };
        let active = tag == 0 && width && within(-0.001, 0.001);
        require(
            d.regions[t] == region
                && source[t] == u8::from(active)
                && protected[t] == u8::from(within(-0.002, 0.002)),
            "Printed metal, source or protected island tags disagree",
        )?;
        physical[t] = region != 0 || active;
        let a = face[0] as usize;
        let c = face[2] as usize;
        let z = face[1] as usize;
        let ab: [f64; 3] = std::array::from_fn(|k| d.vertices[3 * z + k] - d.vertices[3 * a + k]);
        let ac: [f64; 3] = std::array::from_fn(|k| d.vertices[3 * c + k] - d.vertices[3 * a + k]);
        let normal = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let u = face.iter().map(|i| uv[2 * (*i as usize)]).sum::<f64>() / 3.;
        let theta = if u == 0. {
            0.
        } else {
            u.signum() * q * (u.abs() - 0.002).max(0.)
        };
        let (s, c) = theta.sin_cos();
        let outward = [
            [-s, 0., c],
            [s, 0., -c],
            [-c, 0., -s],
            [c, 0., s],
            [0., -1., 0.],
            [0., 1., 0.],
        ][tag as usize];
        require(
            (0..3).map(|k| normal[k] * outward[k]).sum::<f64>() > 0.,
            "Degenerate or inward interface normal",
        )?;
        for i in 0..3 {
            let dir = [face[(i + 1) % 3], face[(i + 2) % 3]];
            let mut key = dir;
            key.sort();
            incidence.entry(key).or_default().push((t, dir));
        }
    }
    require(
        source.contains(&1) && incidence.len() == nd,
        "Incomplete source or RWG space",
    )?;
    let mut conductor = Vec::new();
    for (i, (edge, faces)) in incidence.iter().enumerate() {
        require(
            faces.len() == 2
                && faces[0].1[0] == faces[1].1[1]
                && faces[0].1[1] == faces[1].1[0]
                && edge[0] == edges[2 * i]
                && edge[1] == edges[2 * i + 1]
                && faces[0].0 as i32 == supports[2 * i]
                && faces[1].0 as i32 == supports[2 * i + 1],
            "Closed oriented RWG support differs from physical mesh",
        )?;
        if faces.iter().all(|(t, _)| physical[*t]) {
            conductor.push(i as i32);
        }
    }
    require(
        conductor == selected,
        "Conductor current support differs from RWG block",
    )?;
    for (side, key) in ["left_feed_vertex_ids", "right_feed_vertex_ids"]
        .iter()
        .enumerate()
    {
        require(
            !feeds[side].is_empty() && ints(&g[*key], Some(&[feeds[side].len()]))? == feeds[side],
            "Feed support differs from physical source edges",
        )?;
    }
    Ok(())
}
