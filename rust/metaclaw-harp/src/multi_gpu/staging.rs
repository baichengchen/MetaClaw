//! Exact staging of the existing canonical Yee arrays into padded slabs.
//!
//! Global constitutive coefficients and CPML profile rows are copied, never
//! recomputed at a local boundary. The scalar implementation is an arithmetic
//! reference for the transport, not an alternative production solve route.
use crate::float64::Coefficients as Coefficients64;
use crate::{
    Error, Layout, YeeCoefficients,
    tiled_grid::{Bounds64, Field, GlobalYee64},
};

/// The two precisions already supported by the canonical Yee kernels.
pub trait Real: Copy + Default + Send + Sync + core::fmt::Debug + 'static {
    const BYTES: usize;
    fn from_f64(value: f64) -> Self;
    fn as_f64(self) -> f64;
    fn finite(self) -> bool;
    fn bit_equal(self, other: Self) -> bool;
    fn validate_coefficients(domain: &PreparedDomain<Self>) -> Result<(), Error>;
    fn advance(domain: &mut PreparedDomain<Self>, field: Field);
}

/// Owned dense arrays, using exactly the legacy Layout and term-major histories.
#[derive(Clone, Debug)]
pub struct PreparedDomain<T: Real> {
    pub layout: Layout,
    pub dt: T,
    pub widths: Vec<T>,
    pub sh: Vec<T>,
    pub ie: Vec<T>,
    pub ca: Vec<T>,
    pub cb: Vec<T>,
    pub profiles: Vec<T>,
    pub pec: Vec<u8>,
    pub e: Vec<T>,
    pub h: Vec<T>,
    pub he: Vec<T>,
    pub hh: Vec<T>,
}

macro_rules! real_impl {
    ($t:ty, $coeff:ident, $update_e:path, $update_h:path) => {
        impl Real for $t {
            const BYTES: usize = core::mem::size_of::<Self>();
            fn from_f64(value: f64) -> Self {
                value as Self
            }
            fn as_f64(self) -> f64 {
                self as f64
            }
            fn finite(self) -> bool {
                self.is_finite()
            }
            fn bit_equal(self, other: Self) -> bool {
                self.to_bits() == other.to_bits()
            }
            fn validate_coefficients(d: &PreparedDomain<Self>) -> Result<(), Error> {
                let c = $coeff {
                    widths: &d.widths,
                    sh: &d.sh,
                    ie: &d.ie,
                    ca: &d.ca,
                    cb: &d.cb,
                    profiles: &d.profiles,
                    pec: &d.pec,
                };
                c.validate(&d.layout)
            }
            fn advance(d: &mut PreparedDomain<Self>, field: Field) {
                let c = $coeff {
                    widths: &d.widths,
                    sh: &d.sh,
                    ie: &d.ie,
                    ca: &d.ca,
                    cb: &d.cb,
                    profiles: &d.profiles,
                    pec: &d.pec,
                };
                if field == Field::Electric {
                    let n = d.e.len();
                    for i in 0..n {
                        let next =
                            $update_e(i, &d.layout, &c, &d.h, d.e[i], [d.he[i], d.he[n + i]]);
                        d.e[i] = next.value;
                        d.he[i] = next.history[0];
                        d.he[n + i] = next.history[1];
                    }
                } else {
                    let n = d.h.len();
                    for i in 0..n {
                        let next =
                            $update_h(i, &d.layout, d.dt, &c, &d.e, d.h[i], [d.hh[i], d.hh[n + i]]);
                        d.h[i] = next.value;
                        d.hh[i] = next.history[0];
                        d.hh[n + i] = next.history[1];
                    }
                }
            }
        }
        impl PreparedDomain<$t> {
            pub fn from_coefficients(
                layout: Layout,
                dt: $t,
                coefficients: $coeff<'_>,
            ) -> Result<Self, Error> {
                coefficients.validate(&layout)?;
                let ne = layout.count(true);
                let nh = layout.count(false);
                let out = Self {
                    layout,
                    dt,
                    widths: coefficients.widths.to_vec(),
                    sh: coefficients.sh.to_vec(),
                    ie: coefficients.ie.to_vec(),
                    ca: coefficients.ca.to_vec(),
                    cb: coefficients.cb.to_vec(),
                    profiles: coefficients.profiles.to_vec(),
                    pec: coefficients.pec.to_vec(),
                    e: vec![0.; ne],
                    h: vec![0.; nh],
                    he: vec![0.; 2 * ne],
                    hh: vec![0.; 2 * nh],
                };
                out.validate()?;
                Ok(out)
            }
        }
    };
}
real_impl!(
    f32,
    YeeCoefficients,
    crate::update_e_cell,
    crate::update_h_cell
);
real_impl!(
    f64,
    Coefficients64,
    crate::float64::update_e_cell,
    crate::float64::update_h_cell
);

impl<T: Real> PreparedDomain<T> {
    pub fn grid(&self) -> Result<GlobalYee64, Error> {
        GlobalYee64::new([
            self.layout.v[0] as u64,
            self.layout.v[1] as u64,
            self.layout.v[2] as u64,
        ])
    }
    pub fn validate(&self) -> Result<(), Error> {
        T::validate_coefficients(self)?;
        self.validate_state_shape()?;
        if !self.dt.finite() || self.dt.as_f64() <= 0. {
            return Err(Error::InvalidClock);
        }
        if [&self.e, &self.h, &self.he, &self.hh]
            .iter()
            .any(|v| v.iter().any(|x| !x.finite()))
        {
            return Err(Error::NonFinite);
        }
        Ok(())
    }
    fn validate_state_shape(&self) -> Result<(), Error> {
        self.layout.validate()?;
        let ne = self.layout.count(true);
        let nh = self.layout.count(false);
        if self.e.len() != ne
            || self.h.len() != nh
            || self.he.len() != 2 * ne
            || self.hh.len() != 2 * nh
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
    /// No allocation, coefficient change, source application or reduction.
    pub fn half_step(&mut self, field: Field) {
        T::advance(self, field);
    }
    pub fn field(&self, field: Field) -> &[T] {
        if field == Field::Electric {
            &self.e
        } else {
            &self.h
        }
    }
    pub fn field_mut(&mut self, field: Field) -> &mut [T] {
        if field == Field::Electric {
            &mut self.e
        } else {
            &mut self.h
        }
    }
    pub fn history(&self, field: Field) -> &[T] {
        if field == Field::Electric {
            &self.he
        } else {
            &self.hh
        }
    }
    pub fn history_mut(&mut self, field: Field) -> &mut [T] {
        if field == Field::Electric {
            &mut self.he
        } else {
            &mut self.hh
        }
    }
    pub fn bytes(&self) -> Result<usize, Error> {
        let scalar = [
            &self.widths,
            &self.sh,
            &self.ie,
            &self.ca,
            &self.cb,
            &self.profiles,
            &self.e,
            &self.h,
            &self.he,
            &self.hh,
        ]
        .iter()
        .try_fold(0usize, |a, v| a.checked_add(v.len()).ok_or(Error::Overflow))?;
        scalar
            .checked_mul(T::BYTES)
            .and_then(|x| x.checked_add(self.pec.len()))
            .ok_or(Error::Overflow)
    }
}

/// A padded local Layout with globally defined unique ownership.
#[derive(Clone, Debug)]
pub struct SlabPacket<T: Real> {
    pub domain: PreparedDomain<T>,
    pub origin: [u64; 3],
    pub primary: Bounds64,
    global: GlobalYee64,
    local: GlobalYee64,
}

#[derive(Clone, Copy)]
struct PacketBounds {
    global: GlobalYee64,
    local: GlobalYee64,
    primary: Bounds64,
    origin: [u64; 3],
}
impl PacketBounds {
    fn owned(self, field: Field, component: usize) -> Bounds64 {
        let mut bounds = self.primary;
        if field == Field::Magnetic && bounds.end[component] == self.global.cells()[component] {
            bounds.end[component] += 1;
        }
        intersection(
            bounds,
            self.global.bounds(field, component).expect("component"),
        )
    }
}

fn intersection(a: Bounds64, b: Bounds64) -> Bounds64 {
    let start = core::array::from_fn(|i| a.start[i].max(b.start[i]));
    Bounds64 {
        start,
        end: core::array::from_fn(|i| a.end[i].min(b.end[i]).max(start[i])),
    }
}

impl<T: Real> SlabPacket<T> {
    pub fn gather(
        source: &PreparedDomain<T>,
        primary: Bounds64,
        padding: u64,
    ) -> Result<Self, Error> {
        source.validate()?;
        let global = source.grid()?;
        if padding == 0
            || (0..3)
                .any(|a| primary.start[a] >= primary.end[a] || primary.end[a] > global.cells()[a])
        {
            return Err(Error::InvalidGrid);
        }
        let origin = primary.start.map(|x| x.saturating_sub(padding));
        let end: [u64; 3] = core::array::from_fn(|a| {
            primary.end[a]
                .saturating_add(padding)
                .min(global.cells()[a])
        });
        let dims: [u64; 3] = core::array::from_fn(|a| end[a] - origin[a]);
        let layout = Layout::new(dims.map(|x| x as usize))?;
        let local = GlobalYee64::new(dims)?;
        let ne = layout.count(true);
        let nh = layout.count(false);
        let mut widths = Vec::with_capacity(dims.iter().sum::<u64>() as usize);
        for a in 0..3 {
            let offset = source.layout.v[28 + a] as usize;
            widths.extend_from_slice(
                &source.widths[offset + origin[a] as usize..offset + end[a] as usize],
            );
        }
        let mut profiles = vec![T::default(); 3 * layout.profile_rows()];
        for a in 0..3 {
            for electric in [true, false] {
                let n = dims[a] as usize + usize::from(electric);
                for node in 0..n {
                    let dst = 3 * layout.profile_row(a, node, electric);
                    let src = 3 * source
                        .layout
                        .profile_row(a, node + origin[a] as usize, electric);
                    profiles[dst..dst + 3].copy_from_slice(&source.profiles[src..src + 3]);
                }
            }
        }
        let domain = PreparedDomain {
            layout,
            dt: source.dt,
            widths,
            profiles,
            ie: vec![T::default(); ne],
            sh: vec![T::default(); nh],
            ca: vec![T::default(); ne],
            cb: vec![T::default(); ne],
            pec: vec![0; ne],
            e: vec![T::default(); ne],
            h: vec![T::default(); nh],
            he: vec![T::default(); 2 * ne],
            hh: vec![T::default(); 2 * nh],
        };
        let mut out = Self {
            domain,
            origin,
            primary,
            global,
            local,
        };
        let map = out.bounds();
        map.runs(Field::Electric, false, |g, l, n| {
            out.domain.ie[l..l + n].copy_from_slice(&source.ie[g..g + n]);
            out.domain.ca[l..l + n].copy_from_slice(&source.ca[g..g + n]);
            out.domain.cb[l..l + n].copy_from_slice(&source.cb[g..g + n]);
            out.domain.pec[l..l + n].copy_from_slice(&source.pec[g..g + n]);
        });
        map.runs(Field::Magnetic, false, |g, l, n| {
            out.domain.sh[l..l + n].copy_from_slice(&source.sh[g..g + n]);
        });
        out.refresh(source)?;
        out.domain.validate()?;
        Ok(out)
    }
    pub fn global_grid(&self) -> GlobalYee64 {
        self.global
    }
    pub fn local_grid(&self) -> GlobalYee64 {
        self.local
    }
    pub fn global_to_local(&self, field: Field, global_index: u64) -> Option<usize> {
        let (c, p) = self.global.decode(field, global_index)?;
        let p = [
            p[0].checked_sub(self.origin[0])?,
            p[1].checked_sub(self.origin[1])?,
            p[2].checked_sub(self.origin[2])?,
        ];
        usize::try_from(self.local.index(field, c, p)?).ok()
    }
    pub fn local_to_global(&self, field: Field, local_index: usize) -> Option<u64> {
        let (c, p) = self.local.decode(field, local_index as u64)?;
        self.global
            .index(field, c, core::array::from_fn(|a| p[a] + self.origin[a]))
    }
    pub fn owned(&self, field: Field, component: usize) -> Option<Bounds64> {
        let mut bounds = self.primary;
        if field == Field::Magnetic
            && component < 3
            && bounds.end[component] == self.global.cells()[component]
        {
            bounds.end[component] = bounds.end[component].checked_add(1)?;
        }
        Some(intersection(bounds, self.global.bounds(field, component)?))
    }
    /// Lazy (global, local) indices, in increasing local/global component order.
    pub fn owned_indices(&self, field: Field) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.local.count(field) as usize).filter_map(move |li| {
            let (c, p) = self.local.decode(field, li as u64)?;
            let p = core::array::from_fn(|a| p[a] + self.origin[a]);
            self.owned(field, c)?
                .contains(p)
                .then(|| (self.global.index(field, c, p).unwrap() as usize, li))
        })
    }
    /// Visits corresponding global/local contiguous spans. X slabs retain
    /// entire yz planes. Other slab axes use the contiguous z rows.
    pub fn owned_runs(&self, field: Field, visit: impl FnMut(usize, usize, usize)) {
        self.bounds().runs(field, true, visit)
    }
    fn bounds(&self) -> PacketBounds {
        PacketBounds {
            local: self.local,
            global: self.global,
            primary: self.primary,
            origin: self.origin,
        }
    }
}
impl PacketBounds {
    fn runs(self, field: Field, owned: bool, mut visit: impl FnMut(usize, usize, usize)) {
        for c in 0..3 {
            let local = self.local.bounds(field, c).expect("component");
            let padded = Bounds64 {
                start: core::array::from_fn(|a| local.start[a] + self.origin[a]),
                end: core::array::from_fn(|a| local.end[a] + self.origin[a]),
            };
            let b = if owned { self.owned(field, c) } else { padded };
            if b.count().expect("validated bounds") == 0 {
                continue;
            }
            let global = self.global.bounds(field, c).expect("component");
            let indices = |q: [u64; 3]| {
                let p = core::array::from_fn(|a| q[a] - self.origin[a]);
                (
                    self.global.index(field, c, q).expect("global span") as usize,
                    self.local.index(field, c, p).expect("local span") as usize,
                )
            };
            if (1..3).all(|a| {
                b.start[a] == global.start[a]
                    && b.end[a] == global.end[a]
                    && b.start[a] == padded.start[a]
                    && b.end[a] == padded.end[a]
            }) {
                let (g, l) = indices(b.start);
                visit(g, l, b.count().expect("validated span") as usize);
            } else {
                let len = (b.end[2] - b.start[2]) as usize;
                for x in b.start[0]..b.end[0] {
                    for y in b.start[1]..b.end[1] {
                        let (g, l) = indices([x, y, b.start[2]]);
                        visit(g, l, len);
                    }
                }
            }
        }
    }
}
impl<T: Real> SlabPacket<T> {
    /// Refresh all local dynamic state. Allocation-free; geometry stays fixed.
    /// Gather the next dynamic endpoint into the already allocated slab.
    /// Coefficients are bound at construction and reused across all blocks.
    pub fn gather_into(&mut self, source: &PreparedDomain<T>) -> Result<(), Error> {
        source.validate_state_shape()?;
        self.domain.validate_state_shape()?;
        if source.grid()? != self.global || !source.dt.bit_equal(self.domain.dt) {
            return Err(Error::InvalidGrid);
        }
        self.copy_dynamic(source);
        Ok(())
    }
    pub fn refresh(&mut self, source: &PreparedDomain<T>) -> Result<(), Error> {
        self.gather_into(source)
    }
    fn copy_dynamic(&mut self, source: &PreparedDomain<T>) {
        // Use one copy-only mapping snapshot so the enclosing packet's fields
        // can be mutated while the extent iterator runs.
        let map = self.bounds();
        for field in [Field::Electric, Field::Magnetic] {
            let ln = map.local.count(field) as usize;
            let gn = map.global.count(field) as usize;
            map.runs(field, false, |g, l, n| {
                self.domain.field_mut(field)[l..l + n]
                    .copy_from_slice(&source.field(field)[g..g + n]);
                for term in 0..2 {
                    let (g, l) = (g + term * gn, l + term * ln);
                    self.domain.history_mut(field)[l..l + n]
                        .copy_from_slice(&source.history(field)[g..g + n]);
                }
            });
        }
    }
    /// Commit only owned samples; halo values are never written into the domain.
    pub fn scatter(&self, destination: &mut PreparedDomain<T>, field: Field) -> Result<(), Error> {
        destination.validate_state_shape()?;
        self.domain.validate_state_shape()?;
        if destination.grid()? != self.global || !destination.dt.bit_equal(self.domain.dt) {
            return Err(Error::InvalidGrid);
        }
        let ln = self.local.count(field) as usize;
        let gn = self.global.count(field) as usize;
        self.owned_runs(field, |gi, li, n| {
            destination.field_mut(field)[gi..gi + n]
                .copy_from_slice(&self.domain.field(field)[li..li + n]);
            for term in 0..2 {
                let (g, l) = (term * gn + gi, term * ln + li);
                destination.history_mut(field)[g..g + n]
                    .copy_from_slice(&self.domain.history(field)[l..l + n]);
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture<T: Real>() -> PreparedDomain<T> {
        let layout = Layout::new([11, 9, 13]).unwrap();
        let ne = layout.count(true);
        let nh = layout.count(false);
        let seq = |n: usize, base: f64| {
            (0..n)
                .map(|i| T::from_f64(base + (i % 17) as f64 * 0.0001))
                .collect()
        };
        let mut p = Vec::new();
        for i in 0..layout.profile_rows() {
            p.extend([
                T::from_f64(0.94 + i as f64 * 0.00001),
                T::from_f64(-0.003),
                T::from_f64(0.97),
            ]);
        }
        let mut d = PreparedDomain {
            layout,
            dt: T::from_f64(0.01),
            widths: seq(33, 0.9),
            sh: seq(nh, 0.3),
            ie: seq(ne, 0.7),
            ca: seq(ne, 0.99),
            cb: seq(ne, 0.01),
            profiles: p,
            pec: vec![0; ne],
            e: seq(ne, -0.02),
            h: seq(nh, 0.03),
            he: seq(2 * ne, 0.001),
            hh: seq(2 * nh, -0.001),
        };
        for i in (0..ne).step_by(31) {
            d.pec[i] = 1;
        }
        d.validate().unwrap();
        d
    }
    fn exact<T: Real>(a: &[T], b: &[T]) {
        assert_eq!(a.len(), b.len());
        for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
            assert!(a.bit_equal(b), "{i}: {a:?} != {b:?}");
        }
    }
    fn test_all_axes<T: Real>() {
        for axis in 0..3 {
            let original = fixture::<T>();
            let mut reference = original.clone();
            let mut distributed = original;
            let dims = reference.grid().unwrap().cells();
            let mut packets = Vec::new();
            for side in 0..2 {
                let mut cells = Bounds64 {
                    start: [0; 3],
                    end: dims,
                };
                if side == 0 {
                    cells.end[axis] = dims[axis] / 2;
                } else {
                    cells.start[axis] = dims[axis] / 2;
                }
                packets.push(SlabPacket::gather(&reference, cells, 1).unwrap());
            }
            for _ in 0..7 {
                for field in [Field::Magnetic, Field::Electric] {
                    reference.half_step(field);
                    for packet in &mut packets {
                        packet.refresh(&distributed).unwrap();
                        packet.domain.half_step(field);
                        packet.scatter(&mut distributed, field).unwrap();
                    }
                    exact(reference.field(field), distributed.field(field));
                    exact(reference.history(field), distributed.history(field));
                }
            }
        }
    }
    #[test]
    fn exact_fp32_all_axes_cpml_and_pec() {
        test_all_axes::<f32>();
    }
    #[test]
    fn exact_fp64_all_axes_cpml_and_pec() {
        test_all_axes::<f64>();
    }
    fn temporal<T: Real>() {
        for axis in 0..3 {
            for steps in 1..=4u64 {
                let original = fixture::<T>();
                let mut reference = original.clone();
                let mut distributed = original;
                let dims = reference.grid().unwrap().cells();
                let mut packets = Vec::new();
                for side in 0..2 {
                    let mut cells = Bounds64 {
                        start: [0; 3],
                        end: dims,
                    };
                    if side == 0 {
                        cells.end[axis] = dims[axis] / 2;
                    } else {
                        cells.start[axis] = dims[axis] / 2;
                    }
                    // The canonical local Layout omits boundary tangential E.
                    // One extra guard cell protects k full H/E endpoint pairs.
                    packets.push(SlabPacket::gather(&reference, cells, steps + 1).unwrap());
                }
                for _ in 0..steps {
                    for field in [Field::Magnetic, Field::Electric] {
                        reference.half_step(field);
                        for packet in &mut packets {
                            packet.domain.half_step(field);
                        }
                    }
                }
                for packet in &packets {
                    for field in [Field::Electric, Field::Magnetic] {
                        packet.scatter(&mut distributed, field).unwrap();
                    }
                }
                for field in [Field::Electric, Field::Magnetic] {
                    exact(reference.field(field), distributed.field(field));
                    exact(reference.history(field), distributed.history(field));
                }
            }
        }
    }
    #[test]
    fn temporal_fp32_endpoint_guard() {
        temporal::<f32>();
    }
    #[test]
    fn temporal_fp64_endpoint_guard() {
        temporal::<f64>();
    }
    #[test]
    fn refuses_empty_or_unpadded_ranges() {
        let d = fixture::<f64>();
        let primary = Bounds64 {
            start: [0; 3],
            end: [11, 9, 13],
        };
        assert!(SlabPacket::gather(&d, primary, 0).is_err());
        assert!(
            SlabPacket::gather(
                &d,
                Bounds64 {
                    start: [1; 3],
                    end: [1; 3]
                },
                1
            )
            .is_err()
        );
    }
}
