"""Independent physical quadrature of retained hybrid Maxwell fields.

The caller supplies oriented local Nedelec moments and twelve auxiliary
coordinates after the existing exact P1/P2 extraction. This module consumes
both state parts and reconstructs physical E/H from original vertices. It
never reads an assembled mass, inverse metric, loss, or radiation matrix.
RMS phasors use exp(+j omega t): no one-half factor occurs in real power.
Numerical agreement does not establish spatial accuracy or qualification.
"""
from functools import lru_cache
import math
import numpy as np
from scipy import sparse
from . import fem_nedelec2_60 as element
from .charge_correction60 import paired_product


class PreparedLocalExtraction:
    """Bounded topology-only extraction; never requires power matrices.

    Assembly lineage and immutable state-file identity are the external
    reader's responsibility. This object snapshots the numeric orientation,
    embedding, free-coordinate and variable3/12 auxiliary contracts.
    """
    def __init__(self, plan, free_electric, auxiliary_offsets, *, memory_budget_bytes):
        from dataclasses import replace
        from .fem_nedelec2_hybrid60 import HybridPlan
        if not isinstance(plan, HybridPlan):
            raise ValueError('Retained original hybrid topology plan required')
        if (not isinstance(free_electric, np.ndarray) or free_electric.dtype != np.int64
                or free_electric.ndim != 1 or not isinstance(auxiliary_offsets, np.ndarray)
                or auxiliary_offsets.dtype != np.int64
                or auxiliary_offsets.shape != (len(plan.tetrahedra)+1,)):
            raise ValueError('Original int64 free coordinates and auxiliary offsets required')
        keys = ('tetrahedra','edges','faces','marked_cells','active_edges','active_faces',
                'auxiliary_sizes','cell_edge_indices','cell_face_indices')
        stored = sum(getattr(plan,k).nbytes for k in keys)+free_electric.nbytes+auxiliary_offsets.nbytes
        stored += sum(a.nbytes for m in (plan.embedding_times6,plan.gradient_times6)
                      for a in (m.data,m.indices,m.indptr))
        estimate = 2*stored+8*plan.electric_size+64*2**20
        if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
            raise MemoryError('Topology extraction snapshot workspace admission')
        if (len(free_electric)<1 or np.any(free_electric<0) or np.any(free_electric>=plan.electric_size)
                or np.any(np.diff(free_electric)<=0) or auxiliary_offsets[0]!=0
                or not np.array_equal(np.diff(auxiliary_offsets),plan.auxiliary_sizes)
                or not np.isin(plan.auxiliary_sizes,[3,12]).all()):
            raise ValueError('Exact free ordering and variable3/12 auxiliary partition required')
        def frozen(a):
            a=a.copy();a.setflags(write=False);return a
        self.plan=replace(plan,**{k:frozen(getattr(plan,k)) for k in keys},
                          embedding_times6=plan.embedding_times6.copy(),gradient_times6=plan.gradient_times6.copy())
        self.lookup=np.full(plan.electric_size,-1,np.int64)
        self.lookup[free_electric]=np.arange(len(free_electric))
        self.lookup.setflags(write=False)
        self.offsets=frozen(auxiliary_offsets);self.ne=len(free_electric)
        self.n=self.ne+int(auxiliary_offsets[-1]);self.resident_bytes=stored+8*plan.electric_size

    def extract(self, high, low, cell_ids, *, memory_budget_bytes, checkpoint=None, paired_backend=None):
        if (not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or high.ndim!=2
                or high.shape[0]!=self.n or not 1<=high.shape[1]<=17
                or not isinstance(low,np.ndarray) or low.dtype!=np.complex128 or low.shape!=high.shape
                or not isinstance(cell_ids,np.ndarray) or cell_ids.dtype!=np.int64 or cell_ids.ndim!=1
                or not 1<=len(cell_ids)<=64):
            raise ValueError('Bounded explicit cells and complete original paired state dimensions required')
        estimate=self.resident_bytes+high.nbytes+low.nbytes+128*2**20
        if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
            raise MemoryError('Global-pair plus local extraction workspace admission')
        if (np.any(cell_ids<0) or np.any(cell_ids>=len(self.plan.tetrahedra))
                or len(np.unique(cell_ids))!=len(cell_ids)):
            raise ValueError('Distinct existing original cells required')
        ptr=[0];columns=[];values=[]
        scales=np.asarray(element.reference_element().curl_row_scales,float)
        for cell in cell_ids:
            if checkpoint:checkpoint()
            local=self.plan.local_to_global(int(cell));mapped=self.lookup[local.indices];keep=mapped>=0
            counts=np.bincount(np.repeat(np.arange(20),np.diff(local.indptr))[keep],minlength=20)
            columns.extend(mapped[keep].tolist());values.extend(local.data[keep].tolist())
            ptr.extend((ptr[-1]+np.cumsum(counts)).tolist())
            first,last=map(int,self.offsets[cell:cell+2])
            q=sparse.csr_matrix(np.eye(12) if last-first==12 else np.tile(np.eye(3),(4,1))/(4*scales[:,None]))
            columns.extend((self.ne+first+q.indices).tolist());values.extend(q.data.tolist())
            ptr.extend((ptr[-1]+q.indptr[1:]).tolist())
        columns=np.asarray(columns,np.int64);used=np.unique(columns)
        operator=sparse.csr_matrix((np.asarray(values,complex),np.searchsorted(used,columns),np.asarray(ptr,np.int64)),
                                  shape=(32*len(cell_ids),len(used)))
        h,l=_product(operator,high[used],low[used],memory_budget_bytes-estimate+128*2**20,checkpoint,paired_backend)
        return h.reshape(len(cell_ids),32,-1),l.reshape(len(cell_ids),32,-1)


@lru_cache(maxsize=1)
def volume_rule():
    """Positive Duffy 4x3x3 rule, exact for tetrahedral degree <=4.

    x=u, y=(1-u)v, z=(1-u)(1-v)w; Jacobian=(1-u)^2(1-v).
    A degree-four monomial becomes degrees <=6,5,4 respectively.
    """
    rules = [np.polynomial.legendre.leggauss(n) for n in (4, 3, 3)]
    points, weights = [], []
    for i, u in enumerate((rules[0][0]+1)/2):
        for j, v in enumerate((rules[1][0]+1)/2):
            for k, w in enumerate((rules[2][0]+1)/2):
                points.append((u, (1-u)*v, (1-u)*(1-v)*w))
                weights.append(rules[0][1][i]*rules[1][1][j]*rules[2][1][k]/8*(1-u)**2*(1-v))
    p, w = np.asarray(points, float), np.asarray(weights, float)
    p.setflags(write=False); w.setflags(write=False)
    return p, w


@lru_cache(maxsize=1)
def surface_rule():
    """Positive 3x3 triangle rule, exact through degree four."""
    x, w = np.polynomial.legendre.leggauss(3)
    x, w = (x+1)/2, w/2
    points = np.asarray([(u, (1-u)*v) for u in x for v in x])
    weights = np.asarray([w[i]*w[j]*(1-u) for i, u in enumerate(x) for j, v in enumerate(x)])
    points.setflags(write=False); weights.setflags(write=False)
    return points, weights


def _admit(vertices, high, low, memory_budget_bytes, points):
    if (not isinstance(vertices, np.ndarray) or vertices.dtype != np.float64
            or vertices.ndim != 3 or vertices.shape[1:] != (4, 3)
            or not 1 <= len(vertices) <= 64):
        raise ValueError('One to64 original float64 tetrahedra required')
    if (not isinstance(high, np.ndarray) or high.dtype != np.complex128
            or high.ndim != 3 or high.shape[:2] != (len(vertices), 32)
            or not 1 <= high.shape[2] <= 17 or not isinstance(low, np.ndarray)
            or low.dtype != np.complex128 or low.shape != high.shape):
        raise ValueError('Both local32-row high/low states for1..17 columns required')
    estimate = (vertices.nbytes+high.nbytes+low.nbytes+64*2**20
                + len(vertices)*points*(3*44*64+3*high.shape[2]*16*16))
    if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
        raise MemoryError('Independent physical quadrature aggregate workspace admission')
    if not all(np.isfinite(a).all() for a in (vertices, high, low)):
        raise ValueError('Finite original vertices and both paired states required')
    return estimate


def _scalar(value, name):
    if (isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value)
            or not np.isscalar(value) or not np.isfinite(value) or value <= 0):
        raise ValueError('Finite positive '+name+' required')
    return float(value)


def _product(matrix, high, low, budget, checkpoint, backend):
    matrix = matrix.tocsr()
    matrix.sum_duplicates(); matrix.eliminate_zeros(); matrix.sort_indices()
    if backend is not None:
        from .paired_csr60 import CompiledPairedCSR
        if not isinstance(backend, CompiledPairedCSR):
            raise ValueError('Explicit compiled paired arithmetic instance required')
    h = np.empty((matrix.shape[0], high.shape[1]), complex)
    l = np.empty_like(h)
    for first in range(0, high.shape[1], 4):
        if checkpoint: checkpoint()
        last = min(first+4, high.shape[1])
        function = paired_product if backend is None else backend.product
        h[:, first:last], l[:, first:last] = function(
            matrix, high[:, first:last], low[:, first:last],
            memory_budget_bytes=budget, checkpoint=checkpoint)
    return h, l


def compose_local_pairs(high, low, coefficients, *, memory_budget_bytes,
                        checkpoint=None, paired_backend=None):
    """Actual16 basis coefficients -> physical drives, retaining interference.

    The independently solved coherent17th is never an extra physical basis.
    Coefficients carry their caller-bound RMS drive normalization unchanged.
    """
    if (not isinstance(high, np.ndarray) or high.dtype != np.complex128
            or high.ndim != 3 or high.shape[1:] != (32, 17)
            or not 1 <= len(high) <= 64 or not isinstance(low, np.ndarray)
            or low.dtype != np.complex128 or low.shape != high.shape
            or not isinstance(coefficients, np.ndarray) or coefficients.dtype != np.complex128
            or coefficients.ndim != 2 or coefficients.shape[0] != 16
            or not 1 <= coefficients.shape[1] <= 17):
        raise ValueError('All17 local pairs and explicit16 by1..17 physical drive coefficients required')
    rows = 32*len(high); drives = coefficients.shape[1]
    estimate = high.nbytes+low.nbytes+rows*16*drives*96+64*2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes < estimate:
        raise MemoryError('Composed local source workspace admission')
    if not all(np.isfinite(a).all() for a in (high, low, coefficients)):
        raise ValueError('Finite local pairs and bound drive coefficients required')
    operator = sparse.kron(sparse.eye(rows, format='csr'), sparse.csr_matrix(coefficients.T), format='csr')
    h, l = _product(operator, high[:, :, :16].reshape(-1, 1), low[:, :, :16].reshape(-1, 1),
                    memory_budget_bytes-estimate+64*2**20, checkpoint, paired_backend)
    return h.reshape(len(high), 32, drives), l.reshape(len(high), 32, drives)


def compose_basis_rows(high, low, coefficients, *, memory_budget_bytes,
                       checkpoint=None, paired_backend=None):
    """Stream <=65536 original rows into one or two external physical drives.

    Input columns are exactly the sixteen independent physical sources.
    Each output keeps compensated high/low parts for later local extraction.
    """
    if (not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or high.ndim!=2
            or high.shape[1]!=16 or not 1<=len(high)<=65536
            or not isinstance(low,np.ndarray) or low.dtype!=np.complex128 or low.shape!=high.shape
            or not isinstance(coefficients,np.ndarray) or coefficients.dtype!=np.complex128
            or coefficients.ndim!=2 or coefficients.shape[0]!=16 or not 1<=coefficients.shape[1]<=2):
        raise ValueError('Bounded original16 basis rows and one or two explicit physical drives required')
    estimate=high.nbytes+low.nbytes+len(high)*16*coefficients.shape[1]*96+64*2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
        raise MemoryError('Streaming physical-drive composition workspace admission')
    if not all(np.isfinite(a).all() for a in (high,low,coefficients)):
        raise ValueError('Finite paired basis rows and physical drive coefficients required')
    operator=sparse.kron(sparse.eye(len(high),format='csr'),sparse.csr_matrix(coefficients.T),format='csr')
    h,l=_product(operator,high.reshape(-1,1),low.reshape(-1,1),memory_budget_bytes-estimate+64*2**20,checkpoint,paired_backend)
    if not np.isfinite(h).all() or not np.isfinite(l).all():
        raise ValueError('Nonfinite composed physical state pair')
    return h.reshape(len(high),-1),l.reshape(len(high),-1)


def observe(vertices, high, low, reference_points, *, frequency_hz,
            memory_budget_bytes, checkpoint=None, paired_backend=None):
    """Reconstruct E and actual auxiliary H at physical quadrature points.

    Signed affine Piola maps preserve tetrahedron orientation. Auxiliary
    integer nodal transformation is compensated before floating geometry.
    No local/global Maxwell matrix or equation residual is constructed here.
    """
    if (not isinstance(reference_points, np.ndarray) or reference_points.dtype != np.float64
            or reference_points.ndim != 2 or reference_points.shape[1] != 3
            or not 1 <= len(reference_points) <= 64):
        raise ValueError('One to64 float64 reference points required')
    estimate = _admit(vertices, high, low, memory_budget_bytes, len(reference_points))
    frequency = _scalar(frequency_hz, 'frequency')
    if (not np.isfinite(reference_points).all() or np.any(reference_points < -1e-13)
            or np.any(reference_points.sum(axis=1) > 1+1e-13)):
        raise ValueError('Reference points must lie inside the tetrahedron')
    if checkpoint: checkpoint()
    jacobian = np.swapaxes(vertices[:, 1:]-vertices[:, :1], 1, 2)
    determinant = np.linalg.det(jacobian)
    condition = np.linalg.cond(jacobian)
    if (not np.isfinite(determinant).all() or np.any(determinant == 0)
            or not np.isfinite(condition).all() or np.any(condition > 1e10)):
        raise ValueError('Nondegenerate original tetrahedra with condition <=1e10 required')
    inverse = np.linalg.inv(jacobian)
    volume = abs(determinant)/6
    if not np.isfinite(inverse).all() or np.any(volume <= 0):
        raise ValueError('Finite positive original physical volumes required')
    bary = np.column_stack((1-reference_points.sum(axis=1), reference_points))
    electric_ref, _ = element.tabulate(reference_points)
    electric = np.einsum('cab,pib->cpai', inverse.transpose(0, 2, 1), electric_ref)
    scales = np.asarray(element.reference_element().curl_row_scales, np.int64)
    integer = np.kron(20*np.eye(4, dtype=np.int64)-4*np.ones((4, 4), dtype=np.int64), np.eye(3, dtype=np.int64))*scales[None, :]
    auxiliary_geometry = (determinant[:, None, None]*inverse).transpose(0, 2, 1)
    auxiliary = (1j/(2*math.pi*frequency*volume[:, None, None, None, None])
                 * np.einsum('pv,cab->cpavb', bary, auxiliary_geometry))
    count, points, sources = len(vertices), len(reference_points), high.shape[2]
    working = memory_budget_bytes-estimate+64*2**20
    emap = sparse.block_diag([sparse.csr_matrix(row.reshape(3*points, 20).astype(complex)) for row in electric], format='csr')
    imap = sparse.kron(sparse.eye(count, format='csr'), sparse.csr_matrix(integer.astype(complex)), format='csr')
    hmap = sparse.block_diag([sparse.csr_matrix(row.reshape(3*points, 12)) for row in auxiliary], format='csr')
    eh, el = _product(emap, high[:, :20].reshape(20*count, sources), low[:, :20].reshape(20*count, sources), working, checkpoint, paired_backend)
    ah, al = _product(imap, high[:, 20:].reshape(12*count, sources), low[:, 20:].reshape(12*count, sources), working, checkpoint, paired_backend)
    hh, hl = _product(hmap, ah, al, working, checkpoint, paired_backend)
    e, h = (eh+el).reshape(count, points, 3, sources), (hh+hl).reshape(count, points, 3, sources)
    if not np.isfinite(e).all() or not np.isfinite(h).all():
        raise ValueError('Nonfinite reconstructed physical fields')
    return dict(E_RMS_V_m=e, H_RMS_A_m=h, volume_m3=volume,
                absolute_jacobian=abs(determinant), estimated_workspace_bytes=estimate,
                both_state_parts_consumed=True, state_recombined_before_projection=False,
                final_fields_rounded_complex128=True, assembled_power_matrices_consumed=False,
                phasor_convention='RMS exp(+j omega t)', physical_qualification=False)


def integrate_volume(vertices, high, low, *, frequency_hz, epsilon_F_m,
                     mu_H_m, sigma_S_m, memory_budget_bytes,
                     checkpoint=None, paired_backend=None):
    """Per-cell/per-column Joule, electric and magnetic physical integrals."""
    points, weights = volume_rule()
    _admit(vertices, high, low, memory_budget_bytes, len(points))
    materials = (epsilon_F_m, mu_H_m, sigma_S_m)
    if any(not isinstance(a, np.ndarray) or a.dtype != np.float64 or a.shape != (len(vertices),) for a in materials):
        raise ValueError('Exact float64 material vector for every supplied cell required')
    if (not all(np.isfinite(a).all() for a in materials) or np.any(epsilon_F_m <= 0)
            or np.any(mu_H_m <= 0) or np.any(sigma_S_m < 0)):
        raise ValueError('Finite positive epsilon/mu and nonnegative conductivity required')
    fields = observe(vertices, high, low, points, frequency_hz=frequency_hz,
                     memory_budget_bytes=memory_budget_bytes, checkpoint=checkpoint, paired_backend=paired_backend)
    e, h = fields['E_RMS_V_m'], fields['H_RMS_A_m']
    e2 = np.einsum('cpas,cpas,p,c->cs', e.conj(), e, weights, fields['absolute_jacobian']).real
    h2 = np.einsum('cpas,cpas,p,c->cs', h.conj(), h, weights, fields['absolute_jacobian']).real
    if not np.isfinite(e2).all() or not np.isfinite(h2).all() or np.any(e2 < 0) or np.any(h2 < 0):
        raise ValueError('Finite nonnegative spatial squared-field integrals required')
    with np.errstate(over='ignore', invalid='ignore'):
        joule=sigma_S_m[:, None]*e2
        electric=epsilon_F_m[:, None]*e2
        magnetic=mu_H_m[:, None]*h2
    if not all(np.isfinite(a).all() for a in (joule,electric,magnetic)):
        raise ValueError('Material-weighted spatial power integrals overflowed')
    return dict(Joule_W=joule,
                electric_integral_J=electric,
                magnetic_integral_J=magnetic,
                volume_m3=fields['volume_m3'], quadrature_points=len(points),
                volume_polynomial_degree_exact=4, both_state_parts_consumed=True,
                final_fields_rounded_complex128=True,
                assembled_power_matrices_consumed=False, phasor_convention='RMS exp(+j omega t)',
                physical_qualification=False)


def integrate_exterior(vertices, high, low, local_faces, *, frequency_hz,
                       exterior_admittance_S, memory_budget_bytes,
                       checkpoint=None, paired_backend=None):
    """Actual E cross H* outward flux and separate imposed-admittance power.

    Each face is identified by three distinct local vertex indices. Normals
    are oriented away from the fourth vertex, never by input triangle order.
    Auxiliary H need not obey the radiation law pointwise; both quantities
    are retained independently and neither is forced to equal the other.
    """
    uv, weights = surface_rule()
    _admit(vertices, high, low, memory_budget_bytes, len(uv))
    if (not isinstance(local_faces, np.ndarray) or local_faces.dtype != np.int64
            or local_faces.shape != (len(vertices), 3)
            or np.any(local_faces < 0) or np.any(local_faces > 3)
            or any(len(set(row)) != 3 for row in local_faces)):
        raise ValueError('Three distinct local vertex IDs for every exterior face required')
    admittance = _scalar(exterior_admittance_S, 'exterior admittance')
    flux = np.empty((len(vertices), high.shape[2]), complex)
    imposed = np.empty_like(flux.real); areas = np.empty(len(vertices))
    normals = np.empty((len(vertices), 3))
    reference = np.asarray(element.VERTICES, float)
    for k, ids in enumerate(local_faces):
        if checkpoint: checkpoint()
        triangle = vertices[k, ids]; opposite = next(i for i in range(4) if i not in ids)
        normal = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        twice_area = np.linalg.norm(normal)
        if not np.isfinite(twice_area) or twice_area <= 0:
            raise ValueError('Nondegenerate exterior triangle required')
        if normal @ (vertices[k, opposite]-triangle[0]) > 0: normal *= -1
        normal /= twice_area; normals[k] = normal; areas[k] = twice_area/2
        rt = reference[ids]
        points = rt[0] + uv[:, :1]*(rt[1]-rt[0]) + uv[:, 1:]*(rt[2]-rt[0])
        fields = observe(vertices[k:k+1], high[k:k+1], low[k:k+1], points,
                         frequency_hz=frequency_hz, memory_budget_bytes=memory_budget_bytes,
                         checkpoint=checkpoint, paired_backend=paired_backend)
        e, h = fields['E_RMS_V_m'][0], fields['H_RMS_A_m'][0]
        poynting = np.cross(e.transpose(0, 2, 1), h.conj().transpose(0, 2, 1))
        flux[k] = twice_area*np.einsum('psa,a,p->s', poynting, normal, weights)
        tangent = e-np.einsum('pas,a->ps', e, normal)[:, None, :]*normal[None, :, None]
        imposed[k] = admittance*twice_area*np.einsum('pas,pas,p->s', tangent.conj(), tangent, weights).real
    if not np.isfinite(flux).all() or not np.isfinite(imposed).all():
        raise ValueError('Nonfinite physical exterior power integrals')
    return dict(outward_complex_flux_W=flux, imposed_admittance_W=imposed,
                area_m2=areas, outward_normals=normals, surface_polynomial_degree_exact=4,
                actual_auxiliary_H_consumed=True, radiation_condition_pointwise_assumed=False,
                both_state_parts_consumed=True, assembled_power_matrices_consumed=False,
                final_fields_rounded_complex128=True,
                phasor_convention='RMS exp(+j omega t)', physical_qualification=False)
