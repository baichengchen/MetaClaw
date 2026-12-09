//! Opt-in resident FP64 discrete-frequency polish. Kernels retain both sparse
//! curls, Jacobi factors, work vectors and scalar recurrences on the device.
//! One batch completion/readback, no iteration readback or allocation.
use crate::driver::KernelArena;
use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_harp::{
    copper_edit::{C64, sparse::Csr},
    frequency_sweep::point::{PointControls, PointReceipt, PreparedPoint, recycle_coefficients},
};
use metaclaw_harp_device::frequency_sweep::{
    AxpyView, DotView, FOLD_LANES, FoldView, KrylovView, LANES, OperatorView,
};
use std::time::Instant;

fn error(message: impl Into<String>) -> ApiError {
    ApiError::new(ErrorCode::InvalidInput, message)
}
fn complex(v: &[C64]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(v.len() * 16);
    for z in v {
        bytes.extend_from_slice(&z.re.to_ne_bytes());
        bytes.extend_from_slice(&z.im.to_ne_bytes());
    }
    bytes
}
fn ids(v: &[usize]) -> Vec<u8> {
    v.iter().flat_map(|&z| (z as u64).to_ne_bytes()).collect()
}
fn reals(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|z| z.to_ne_bytes()).collect()
}
fn words(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|z| z.to_ne_bytes()).collect()
}
fn decode(v: &[u8]) -> Vec<C64> {
    v.chunks_exact(16)
        .map(|p| {
            C64::new(
                f64::from_ne_bytes(p[..8].try_into().expect("size")),
                f64::from_ne_bytes(p[8..].try_into().expect("size")),
            )
        })
        .collect()
}
fn valid_matrix(m: &Csr<C64>) -> bool {
    m.nrows > 0
        && m.ncols > 0
        && !m.data.is_empty()
        && m.indptr.len() == m.nrows + 1
        && m.indptr.first() == Some(&0)
        && m.indptr.last() == Some(&m.data.len())
        && m.indices.len() == m.data.len()
        && m.indptr.windows(2).all(|w| w[0] <= w[1])
        && m.indices.iter().all(|&i| i < m.ncols)
        && m.data.iter().all(|z| z.re.is_finite() && z.im.is_finite())
}
struct MatrixSlots {
    rows: usize,
    cols: usize,
    values: usize,
}
struct Vectors {
    b: usize,
    x: usize,
    ax: usize,
    r: usize,
    rhat: usize,
    p: usize,
    phat: usize,
    v: usize,
    s: usize,
    shat: usize,
    t: usize,
    h: usize,
    part: usize,
    folded: usize,
    projection: usize,
    scalars: usize,
}

/// Owns a single CUDA context and an immutable-topology family of frequency
/// points. `update_point` replaces coefficients in place; no allocation. The
/// four most recent converged solutions and the current transient DFT form a
/// minimum-residual starting subspace at each prepared frequency.
pub struct PointSession {
    arena: Option<KernelArena>,
    module: usize,
    n: usize,
    nh: usize,
    bytes: usize,
    point: PreparedPoint,
    ch: MatrixSlots,
    ce: MatrixSlots,
    local: usize,
    inverse: usize,
    port: usize,
    vectors: Vectors,
    ops: [usize; 3],
    krylov: usize,
    folds: [usize; 3],
    basis: [usize; 5],
    images: [usize; 5],
    recent: Vec<usize>,
    mr_op: usize,
    dot: usize,
    axpy: usize,
    dot_result: usize,
    transfer_up: core::cell::Cell<usize>,
    transfer_down: core::cell::Cell<usize>,
    poisoned: bool,
    graphs: Vec<(usize, usize)>,
}
impl PointSession {
    pub fn required_device_bytes(point: &PreparedPoint) -> Result<usize, ApiError> {
        let n = point.dimension();
        let nh = point.ch.nrows;
        point
            .coefficient_bytes()
            .checked_add(
                n.checked_mul(21 * 16)
                    .ok_or_else(|| error("Frequency polish size overflow."))?,
            )
            .and_then(|v| {
                v.checked_add(
                    nh * 16
                        + 3 * (LANES + FOLD_LANES) * 16
                        + 16
                        + 12 * 16
                        + 16
                        + 3 * std::mem::size_of::<FoldView>()
                        + std::mem::size_of::<DotView>()
                        + std::mem::size_of::<AxpyView>()
                        + 4 * std::mem::size_of::<OperatorView>()
                        + std::mem::size_of::<KrylovView>(),
                )
            })
            .ok_or_else(|| error("Frequency polish size overflow."))
    }
    pub fn new(
        point: &PreparedPoint,
        ptx: &str,
        device: i32,
        max_device_bytes: usize,
    ) -> Result<Self, ApiError> {
        let n = point.dimension();
        let nh = point.ch.nrows;
        if n == 0
            || n > 30_000_000
            || nh > 30_000_000
            || !valid_matrix(&point.ch)
            || !valid_matrix(&point.ce)
            || point.ch.ncols != n
            || point.ce.nrows != n
            || point.ce.ncols != nh
            || point.port.len() != n
            || point.inverse_diagonal.len() != n
            || point
                .local
                .iter()
                .chain(&point.inverse_diagonal)
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
            || point.port.iter().any(|z| !z.is_finite())
            || !point.port_factor.re.is_finite()
            || !point.port_factor.im.is_finite()
        {
            return Err(error("Frequency polish prepared operator is invalid."));
        }
        let bytes = Self::required_device_bytes(point)?;
        if bytes > max_device_bytes {
            return Err(error(
                "Frequency polish exceeds the device allocation budget.",
            ));
        }
        let mut arena = KernelArena::create(device)?;
        let built = (|| {
            let module = arena.load_ptx(ptx)?;
            let mut matrix = |m: &Csr<C64>| -> Result<MatrixSlots, ApiError> {
                Ok(MatrixSlots {
                    rows: arena.upload(&ids(&m.indptr))?,
                    cols: arena.upload(&ids(&m.indices))?,
                    values: arena.upload(&complex(&m.data))?,
                })
            };
            let ch = matrix(&point.ch)?;
            let ce = matrix(&point.ce)?;
            let local = arena.upload(&complex(&point.local))?;
            let inverse = arena.upload(&complex(&point.inverse_diagonal))?;
            let port = arena.upload(&reals(&point.port))?;
            let mut alloc = |count: usize| arena.allocate_zeroed(count * 16);
            let vectors = Vectors {
                b: alloc(n)?,
                x: alloc(n)?,
                ax: alloc(n)?,
                r: alloc(n)?,
                rhat: alloc(n)?,
                p: alloc(n)?,
                phat: alloc(n)?,
                v: alloc(n)?,
                s: alloc(n)?,
                shat: alloc(n)?,
                t: alloc(n)?,
                h: alloc(nh)?,
                part: alloc(3 * LANES)?,
                folded: alloc(3 * FOLD_LANES)?,
                projection: alloc(1)?,
                scalars: alloc(12)?,
            };
            let mut basis = [0; 5];
            let mut images = [0; 5];
            for id in basis.iter_mut().chain(&mut images) {
                *id = alloc(n)?;
            }
            let dot_result = alloc(1)?;
            let mut folds = [0; 3];
            for (i, descriptor) in folds.iter_mut().enumerate() {
                *descriptor = arena.upload(&words(&[
                    arena.pointer(vectors.part)?,
                    arena.pointer(vectors.folded)?,
                    (i + 1) as u64,
                ]))?;
            }
            let dot = arena.allocate_zeroed(std::mem::size_of::<DotView>())?;
            let axpy = arena.allocate_zeroed(std::mem::size_of::<AxpyView>())?;
            let mr_op = arena.allocate_zeroed(std::mem::size_of::<OperatorView>())?;
            let mut ops = [0; 3];
            for (slot, (x, y)) in [
                (vectors.x, vectors.ax),
                (vectors.phat, vectors.v),
                (vectors.shat, vectors.t),
            ]
            .into_iter()
            .enumerate()
            {
                let w = [
                    n as u64,
                    nh as u64,
                    arena.pointer(ch.rows)?,
                    arena.pointer(ch.cols)?,
                    arena.pointer(ch.values)?,
                    arena.pointer(ce.rows)?,
                    arena.pointer(ce.cols)?,
                    arena.pointer(ce.values)?,
                    arena.pointer(local)?,
                    arena.pointer(port)?,
                    point.port_factor.re.to_bits(),
                    point.port_factor.im.to_bits(),
                    arena.pointer(x)?,
                    arena.pointer(vectors.h)?,
                    arena.pointer(y)?,
                    arena.pointer(vectors.part)?,
                    arena.pointer(vectors.folded)?,
                    arena.pointer(vectors.projection)?,
                ];
                let encoded = words(&w);
                if encoded.len() != std::mem::size_of::<OperatorView>() {
                    return Err(error("Frequency polish operator ABI mismatch."));
                }
                ops[slot] = arena.upload(&encoded)?;
            }
            let w = [
                n as u64,
                1e-8f64.to_bits(),
                arena.pointer(vectors.b)?,
                arena.pointer(inverse)?,
                arena.pointer(vectors.x)?,
                arena.pointer(vectors.ax)?,
                arena.pointer(vectors.r)?,
                arena.pointer(vectors.rhat)?,
                arena.pointer(vectors.p)?,
                arena.pointer(vectors.phat)?,
                arena.pointer(vectors.v)?,
                arena.pointer(vectors.s)?,
                arena.pointer(vectors.shat)?,
                arena.pointer(vectors.t)?,
                arena.pointer(vectors.part)?,
                arena.pointer(vectors.folded)?,
                arena.pointer(vectors.scalars)?,
            ];
            let encoded = words(&w);
            if encoded.len() != std::mem::size_of::<KrylovView>() {
                return Err(error("Frequency polish Krylov ABI mismatch."));
            }
            let krylov = arena.upload(&encoded)?;
            Ok((
                module, ch, ce, local, inverse, port, vectors, ops, krylov, folds, basis, images,
                dot, axpy, mr_op, dot_result,
            ))
        })();
        match built {
            Ok((
                module,
                ch,
                ce,
                local,
                inverse,
                port,
                vectors,
                ops,
                krylov,
                folds,
                basis,
                images,
                dot,
                axpy,
                mr_op,
                dot_result,
            )) => Ok(Self {
                arena: Some(arena),
                module,
                n,
                nh,
                bytes,
                point: point.clone(),
                ch,
                ce,
                local,
                inverse,
                port,
                vectors,
                ops,
                krylov,
                folds,
                basis,
                images,
                recent: Vec::with_capacity(4),
                dot,
                axpy,
                mr_op,
                dot_result,
                transfer_up: core::cell::Cell::new(
                    point.coefficient_bytes()
                        + 3 * std::mem::size_of::<OperatorView>()
                        + 3 * std::mem::size_of::<FoldView>()
                        + std::mem::size_of::<KrylovView>(),
                ),
                transfer_down: core::cell::Cell::new(0),
                poisoned: false,
                graphs: Vec::new(),
            }),
            Err(e) => {
                let _ = arena.close();
                Err(e)
            }
        }
    }
    pub fn update_point(&mut self, point: &PreparedPoint) -> Result<(), ApiError> {
        if self.poisoned || self.arena.is_none() {
            return Err(error("Frequency polish session is closed or poisoned."));
        }
        if !valid_matrix(&point.ch)
            || !valid_matrix(&point.ce)
            || point.ch.ncols != self.n
            || point.ce.nrows != self.n
            || point.ce.ncols != self.nh
            || point.ch.indptr != self.point.ch.indptr
            || point.ch.indices != self.point.ch.indices
            || point.ce.indptr != self.point.ce.indptr
            || point.ce.indices != self.point.ce.indices
            || point.dimension() != self.n
            || point.ch.nrows != self.nh
            || point.port.len() != self.n
            || point.inverse_diagonal.len() != self.n
            || point
                .local
                .iter()
                .chain(&point.inverse_diagonal)
                .chain(&point.ch.data)
                .chain(&point.ce.data)
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
            || point.port.iter().any(|z| !z.is_finite())
            || !point.port_factor.re.is_finite()
            || !point.port_factor.im.is_finite()
        {
            return Err(error(
                "Frequency recycling requires unchanged finite operator topology.",
            ));
        }
        let arena = self.arena.as_ref().expect("open");
        let result = (|| {
            arena.write(self.ch.values, &complex(&point.ch.data))?;
            arena.write(self.ce.values, &complex(&point.ce.data))?;
            arena.write(self.local, &complex(&point.local))?;
            arena.write(self.inverse, &complex(&point.inverse_diagonal))?;
            arena.write(self.port, &reals(&point.port))?;
            for &op in &self.ops {
                let mut descriptor = arena.read(op)?;
                descriptor[80..88].copy_from_slice(&point.port_factor.re.to_ne_bytes());
                descriptor[88..96].copy_from_slice(&point.port_factor.im.to_ne_bytes());
                arena.write(op, &descriptor)?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.poisoned = true;
        } else {
            self.transfer_up.set(
                self.transfer_up.get()
                    + (point.ch.data.len() + point.ce.data.len() + self.n * 2) * 16
                    + self.n * 8
                    + self.ops.len() * std::mem::size_of::<OperatorView>(),
            );
            self.transfer_down.set(
                self.transfer_down.get() + self.ops.len() * std::mem::size_of::<OperatorView>(),
            );
            self.point = point.clone();
        }
        result
    }
    fn launch(&self, name: &str, descriptor: usize, count: usize) -> Result<(), ApiError> {
        // SAFETY: Every descriptor is encoded from the exact shared repr(C)
        // ABI above; all pointers are this arena's admitted nonaliasing buffers.
        unsafe {
            self.arena.as_ref().expect("open").launch_descriptor(
                self.module,
                name,
                descriptor,
                count,
            )
        }
    }
    fn op(&self, slot: usize) -> Result<(), ApiError> {
        self.apply(self.ops[slot])
    }
    fn apply(&self, d: usize) -> Result<(), ApiError> {
        self.launch("sweep_port_partial", d, LANES)?;
        self.fold(1)?;
        self.launch("sweep_port_sum", d, 1)?;
        self.launch("sweep_curl_h", d, self.nh)?;
        self.launch("sweep_curl_e", d, self.n)
    }
    fn k(&self, name: &str, count: usize) -> Result<(), ApiError> {
        self.launch(name, self.krylov, count)
    }
    fn fold(&self, channels: usize) -> Result<(), ApiError> {
        self.launch(
            "sweep_fold",
            self.folds[channels - 1],
            channels * FOLD_LANES,
        )
    }
    fn initialize(&self) -> Result<(), ApiError> {
        self.k("sweep_initialize", self.n)?;
        self.k("sweep_initial_partial", LANES)?;
        self.fold(2)?;
        self.k("sweep_initial_sum", 1)
    }
    fn axpy(&self, x: usize, v: usize, coefficient: C64) -> Result<(), ApiError> {
        let a = self.arena.as_ref().expect("open");
        self.write(
            self.axpy,
            &words(&[
                self.n as u64,
                a.pointer(x)?,
                a.pointer(v)?,
                coefficient.re.to_bits(),
                coefficient.im.to_bits(),
            ]),
        )?;
        self.launch("sweep_axpy", self.axpy, self.n)
    }
    fn dot(&self, lhs: usize, rhs: usize) -> Result<C64, ApiError> {
        let a = self.arena.as_ref().expect("open");
        self.write(
            self.dot,
            &words(&[
                self.n as u64,
                a.pointer(lhs)?,
                a.pointer(rhs)?,
                a.pointer(self.vectors.part)?,
                a.pointer(self.vectors.folded)?,
                a.pointer(self.dot_result)?,
            ]),
        )?;
        self.launch("sweep_dot", self.dot, LANES)?;
        self.fold(1)?;
        self.launch("sweep_dot_sum", self.dot, 1)?;
        Ok(decode(&self.read(self.dot_result)?)[0])
    }
    fn read(&self, index: usize) -> Result<Vec<u8>, ApiError> {
        let value = self.arena.as_ref().expect("open").read(index)?;
        self.transfer_down
            .set(self.transfer_down.get() + value.len());
        Ok(value)
    }
    fn write(&self, index: usize, value: &[u8]) -> Result<(), ApiError> {
        self.arena.as_ref().expect("open").write(index, value)?;
        self.transfer_up.set(self.transfer_up.get() + value.len());
        Ok(())
    }
    fn project(&self, slots: &[usize]) -> Result<(), ApiError> {
        let a = self.arena.as_ref().expect("open");
        let mut operator = self.read(self.ops[0])?;
        for &slot in slots {
            operator[96..104].copy_from_slice(&a.pointer(self.basis[slot])?.to_ne_bytes());
            operator[112..120].copy_from_slice(&a.pointer(self.images[slot])?.to_ne_bytes());
            self.write(self.mr_op, &operator)?;
            self.apply(self.mr_op)?;
        }
        let n = slots.len();
        let mut gram = vec![C64::default(); n * n];
        let mut projected = Vec::with_capacity(n);
        for (i, &left) in slots.iter().enumerate() {
            projected.push(self.dot(self.images[left], self.vectors.b)?);
            for (j, &right) in slots.iter().enumerate().take(i + 1) {
                let value = self.dot(self.images[left], self.images[right])?;
                gram[i * n + j] = value;
                gram[j * n + i] = value.conj();
            }
        }
        let coefficients =
            recycle_coefficients(&gram, &projected).map_err(|e| error(e.to_string()))?;
        a.zero(self.vectors.x)?;
        for (&slot, coefficient) in slots.iter().zip(coefficients) {
            self.axpy(self.vectors.x, self.basis[slot], coefficient)?;
        }
        Ok(())
    }
    fn iteration(&self) -> Result<(), ApiError> {
        self.k("sweep_rho_partial", LANES)?;
        self.fold(1)?;
        self.k("sweep_beta", 1)?;
        self.k("sweep_direction", self.n)?;
        self.op(1)?;
        self.k("sweep_alpha_partial", LANES)?;
        self.fold(1)?;
        self.k("sweep_alpha", 1)?;
        self.k("sweep_residual_s", self.n)?;
        self.op(2)?;
        self.k("sweep_omega_partial", LANES)?;
        self.fold(3)?;
        self.k("sweep_omega", 1)?;
        self.k("sweep_update", self.n)?;
        self.k("sweep_iteration_done", 1)
    }
    /// `initial_guess` is the native energy-normalized electric DFT phasor at
    /// this frequency (including the caller's DFT/source normalization). With
    /// None, the last four converged solutions can form the starting subspace.
    pub fn solve(
        &mut self,
        rhs: &[C64],
        initial_guess: Option<&[C64]>,
        controls: PointControls,
    ) -> Result<(PointReceipt, Vec<C64>), ApiError> {
        self.solve_with_basis(rhs, initial_guess, controls, 4)
    }
    pub fn solve_with_basis(
        &mut self,
        rhs: &[C64],
        initial_guess: Option<&[C64]>,
        controls: PointControls,
        max_recycled: usize,
    ) -> Result<(PointReceipt, Vec<C64>), ApiError> {
        controls.validate().map_err(|e| error(e.to_string()))?;
        if max_recycled > 4 {
            return Err(error("At most four recycled solutions are supported."));
        }
        if self.poisoned || self.arena.is_none() {
            return Err(error("Frequency polish session is closed or poisoned."));
        }
        if rhs.len() != self.n
            || rhs.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
            || rhs.iter().all(|z| z.re == 0. && z.im == 0.)
            || initial_guess.is_some_and(|x| {
                x.len() != self.n || x.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
            })
        {
            return Err(error(
                "Frequency polish requires a nonzero finite right hand side and finite vectors of the prepared dimension.",
            ));
        }
        let result = self.solve_inner(rhs, initial_guess, controls, max_recycled);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
    fn solve_inner(
        &mut self,
        rhs: &[C64],
        initial_guess: Option<&[C64]>,
        controls: PointControls,
        max_recycled: usize,
    ) -> Result<(PointReceipt, Vec<C64>), ApiError> {
        let started = Instant::now();
        let mut apps = 0;
        let a = self.arena.as_ref().expect("open");
        self.write(self.vectors.b, &complex(rhs))?;
        if let Some(x) = initial_guess {
            self.write(self.vectors.x, &complex(x))?;
        } else {
            a.zero(self.vectors.x)?;
        }
        let mut descriptor = self.read(self.krylov)?;
        descriptor[8..16].copy_from_slice(&controls.relative_tolerance.to_ne_bytes());
        self.write(self.krylov, &descriptor)?;
        let recycled = max_recycled.min(self.recent.len());
        if recycled > 0 {
            let mut slots = self.recent[self.recent.len() - recycled..].to_vec();
            if initial_guess.is_some() {
                a.zero(self.basis[4])?;
                self.axpy(self.basis[4], self.vectors.x, C64::new(1., 0.))?;
                slots.insert(0, 4);
            }
            self.project(&slots)?;
            apps += slots.len();
        }
        self.op(0)?;
        apps += 1;
        self.initialize()?;
        let first = decode(&self.read(self.vectors.scalars)?);
        let initial_relative_residual = (first[6].re / first[5].re).sqrt();
        let mut reason = "budget";
        let mut converged = false;
        // The captured graph contains a complete fixed batch; recurrence scalars
        // deactivate arithmetic after convergence/breakdown. No host round trips.
        let graph = if let Some((_, graph)) = self
            .graphs
            .iter()
            .find(|(batch, _)| *batch == controls.batch_iterations)
        {
            *graph
        } else {
            self.arena.as_mut().expect("open").begin_capture()?;
            for _ in 0..controls.batch_iterations {
                self.iteration()?;
            }
            let graph = self.arena.as_mut().expect("open").end_capture()?;
            self.graphs.push((controls.batch_iterations, graph));
            graph
        };
        let mut launched = 0;
        let mut iterations = 0;
        let mut restarts = 0;
        let mut plateau_batches = 0;
        let mut plateau_reference = initial_relative_residual;
        let relative = loop {
            self.op(0)?;
            apps += 1;
            self.k("sweep_true_partial", LANES)?;
            self.fold(1)?;
            self.k("sweep_true_sum", 1)?;
            let scalars = decode(&self.read(self.vectors.scalars)?);
            let relative = (scalars[6].re / scalars[5].re).sqrt();
            let current_iterations = scalars[8].re as usize;
            if relative.is_finite() && relative <= controls.relative_tolerance {
                converged = true;
                reason = "true residual";
                iterations += current_iterations;
                break relative;
            }
            if launched >= controls.max_iterations {
                iterations += current_iterations;
                break relative;
            }
            if relative <= 0.5 * plateau_reference {
                plateau_reference = relative;
                plateau_batches = 0;
            }
            if scalars[7].re != 0. || !relative.is_finite() || plateau_batches >= 200 {
                if restarts == 5 {
                    iterations += current_iterations;
                    reason = if plateau_batches >= 200 {
                        "stagnated"
                    } else {
                        "Krylov breakdown"
                    };
                    break relative;
                }
                iterations += current_iterations;
                restarts += 1;
                plateau_batches = 0;
                plateau_reference = relative;
                self.initialize()?;
            }
            let remaining = controls.max_iterations - launched;
            let batch = remaining.min(controls.batch_iterations);
            if batch == controls.batch_iterations {
                self.arena.as_ref().expect("open").replay(graph)?;
            } else {
                for _ in 0..batch {
                    self.iteration()?;
                }
            }
            launched += batch;
            apps += 2 * batch;
            plateau_batches += 1;
        };
        let solution = decode(&self.read(self.vectors.x)?);
        let cpu = self
            .point
            .relative_residual(rhs, &solution)
            .unwrap_or(f64::INFINITY);
        if converged && cpu > controls.relative_tolerance {
            converged = false;
            reason = "CPU true residual failed";
        }
        if converged && max_recycled > 0 {
            let slot = if self.recent.len() == 4 {
                self.recent.remove(0)
            } else {
                (0..4)
                    .find(|v| !self.recent.contains(v))
                    .expect("free basis slot")
            };
            self.arena.as_ref().expect("open").zero(self.basis[slot])?;
            self.axpy(self.basis[slot], self.vectors.x, C64::new(1., 0.))?;
            self.recent.push(slot);
        }
        Ok((
            PointReceipt {
                converged,
                reason,
                iterations,
                operator_applications: apps,
                true_relative_residual: relative,
                owned_device_bytes: self.bytes,
                wall_seconds: started.elapsed().as_secs_f64(),
                used_recycled_initial_guess: recycled != 0,
                restarts,
                recycled_vectors: recycled,
                initial_relative_residual,
                true_relative_residual_cpu: cpu,
                host_to_device_bytes: self.transfer_up.replace(0),
                device_to_host_bytes: self.transfer_down.replace(0),
            },
            solution,
        ))
    }
    pub fn close(mut self) -> Result<(), ApiError> {
        self.arena.take().expect("open").close()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use metaclaw_harp::copper_edit::harmonic::{HarmonicExecutor, HarmonicMode};
    #[test]
    fn abi_and_malformed_operator_admission() {
        assert_eq!(std::mem::size_of::<OperatorView>(), 18 * 8);
        assert_eq!(std::mem::size_of::<KrylovView>(), 17 * 8);
        let c = Csr::from_triplets(1, 2, &[0, 0], &[0, 1], &[1., -1.]);
        let e = HarmonicExecutor::new(
            &c,
            &[0.1, 0.2],
            Some(0.01),
            HarmonicMode::Discrete,
            None,
            &[],
        )
        .unwrap();
        let mut p = PreparedPoint::from_executor(&e, 1.).unwrap();
        p.ch.data.pop();
        assert!(PointSession::new(&p, "", 0, usize::MAX).is_err());
    }
    #[test]
    #[ignore = "requires an admitted GPU and HARP_SWEEP_PTX"]
    fn cuda_true_residual_and_recycling() {
        let ptx = std::fs::read_to_string(std::env::var("HARP_SWEEP_PTX").expect("HARP_SWEEP_PTX"))
            .unwrap();
        let n = 7;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut values = Vec::new();
        for r in 0..n - 1 {
            rows.extend([r, r]);
            cols.extend([r, r + 1]);
            values.extend([1., -1.]);
        }
        let curl = Csr::from_triplets(n - 1, n, &rows, &cols, &values);
        let e = HarmonicExecutor::new(
            &curl,
            &vec![0.3; n],
            Some(0.01),
            HarmonicMode::Discrete,
            Some((&vec![0.2; n], 1)),
            &[50.],
        )
        .unwrap();
        let first = PreparedPoint::from_executor(&e, 0.25).unwrap();
        let mut session = PointSession::new(&first, &ptx, 0, 4 * 1024 * 1024).unwrap();
        let expected: Vec<_> = (0..n)
            .map(|i| C64::new(1. + i as f64 / 9., 0.2 - i as f64 / 11.))
            .collect();
        let initial: Vec<_> = expected.iter().map(|z| *z * 0.8).collect();
        let mut reports = Vec::new();
        for (index, f) in [0.25, 0.26, 0.27].iter().enumerate() {
            let point = PreparedPoint::from_executor(&e, *f).unwrap();
            if index > 0 {
                session.update_point(&point).unwrap();
            }
            let mut rhs = vec![C64::new(0., 0.); n];
            let mut h = vec![C64::new(0., 0.); n - 1];
            point.apply(&expected, &mut h, &mut rhs).unwrap();
            let (receipt, x) = session
                .solve(
                    &rhs,
                    if index == 0 { Some(&initial) } else { None },
                    PointControls {
                        relative_tolerance: 1e-10,
                        max_iterations: 128,
                        batch_iterations: 8,
                    },
                )
                .unwrap();
            let mut ax = vec![C64::new(0., 0.); n];
            point.apply(&x, &mut h, &mut ax).unwrap();
            let rr = ax
                .iter()
                .zip(&rhs)
                .map(|(a, b)| (*a - *b).norm_sqr())
                .sum::<f64>()
                .sqrt()
                / rhs.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
            assert!(receipt.converged, "{receipt:?}");
            assert!(rr < 1e-10, "{rr}");
            reports.push((
                receipt.true_relative_residual,
                rr,
                receipt.operator_applications,
            ));
        }
        session.close().unwrap();
        eprintln!(
            "GPU point arithmetic (resident residual, CPU oracle residual, applications): {reports:?}"
        );
    }
}
