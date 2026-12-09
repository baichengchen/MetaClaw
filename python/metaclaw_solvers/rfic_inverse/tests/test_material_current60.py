from copy import deepcopy
import math

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.field_observations60 import component_shapes
from metaclaw_solvers.rfic_inverse.material_current60 import feed_operators, observe_feed

AXES = [np.array([-2., -1., 0., 1., 2.])*1e-6 for _ in range(3)]
EPS0 = 8.8541878188e-12
FREQ = 60e9


def body(name, low, high, sigma, epsilon, loss=0.):
    low=list(map(float,low));high=list(map(float,high))
    return dict(object_id=name, outer_um=[[low[0], low[1]], [high[0], low[1]],
        [high[0], high[1]], [low[0], high[1]]], holes_um=[], z_min_um=low[2],
        thickness_um=high[2]-low[2], conductivity_S_m=sigma,
        relative_permittivity=epsilon, loss_tangent=loss)


def scene(pure=False):
    x0, x1, z0, z1 = (-.5, .5, -.5, .5) if pure else (-.25, .5, -.25, .75)
    return dict(candidate_id="analytical_shared_tangent_control", units="um",
        numerical_geometry=dict(units="um", conductors=[body("feed", [x0,-2,z0], [x1,2,z1], 13., 3., .07)],
        background_volumes=[body("left", [-2,-2,-2], [x0,2,2], 2., 11.9),
            body("right", [x1,-2,-2], [2,2,2], 2., 11.9),
            body("below", [x0,-2,-2], [x1,2,z0], 2., 11.9),
            body("above", [x0,-2,z1], [x1,2,2], 2., 11.9)]))


def analytic_native(s, axes=AXES):
    """Independent constant host + cuboid replacement volume formula."""
    centers=[(a[:-1]+a[1:])/2 for a in axes]
    metal=s["numerical_geometry"]["conductors"][0]
    xy=np.asarray(metal["outer_um"])*1e-6
    low=np.r_[xy.min(axis=0),metal["z_min_um"]*1e-6]
    high=np.r_[xy.max(axis=0),(metal["z_min_um"]+metal["thickness_um"])*1e-6]
    omega=2*np.pi*FREQ
    def eps(b): return b["relative_permittivity"]*(1-1j*b.get("loss_tangent",0))-1j*b["conductivity_S_m"]/(omega*EPS0)
    em=eps(metal);eh=eps(s["numerical_geometry"]["background_volumes"][0])
    values=[];electric=[]
    shapes=component_shapes(axes)[0]
    for c,shape in enumerate(shapes):
        v=np.empty(shape,complex);e=np.empty(shape,complex)
        for ij in np.ndindex(shape):
            sl=np.array([axes[q][ij[q]] if q==c else centers[q][ij[q]] for q in range(3)])
            sh=np.array([axes[q][ij[q]+1] if q==c else centers[q][ij[q]+1] for q in range(3)])
            fraction=np.prod(np.maximum(0,np.minimum(sh,high)-np.maximum(sl,low)))/np.prod(sh-sl)
            v[ij]=eh+fraction*(em-eh)
            e[ij]=(2+3j)+(1-.5j)*(sl[c]+sh[c])/(2e-6) if c==1 else 9-4j
        values.extend(v.ravel(order="F"));electric.extend(e.ravel(order="F"))
    return np.asarray(values),np.asarray(electric)[:,None],1j*omega*EPS0*em,1j*omega*EPS0*eh


def build(s=None, **kwargs):
    s=scene() if s is None else s
    eps,high,ym,yh=analytic_native(s)
    options=dict(object_id="feed",axis=1,position_m=.1e-6,normal_sign=1,epsilon0_F_m=EPS0)
    options.update(kwargs)
    op,metadata=feed_operators(s,deepcopy(s),AXES,eps,FREQ,**options)
    return op,metadata,high,ym,yh


def test_material_area_applied_once_matches_analytic_complex_flux():
    op,meta,hi,ym,yh=build()
    actual=observe_feed(op,hi,np.zeros_like(hi))
    e=2+3j+(1-.5j)*.1
    area=.75*1e-12
    np.testing.assert_allclose(actual["selected_material"],ym*area*e,rtol=2e-15)
    assert meta["cross_section_area_m2"]==pytest.approx(area)
    # The full transverse support is x[-.5,.5], z[-.5,1.5], a 2 um² area.
    np.testing.assert_allclose(actual["complement_materials"],yh*(2e-12-area)*e,rtol=2e-15)
    assert not np.allclose(actual["selected_material"],actual["historical_masked_average_J"],rtol=.01,atol=0)
    assert meta["physical_eligibility"] is False


def test_all_material_partitions_sum_to_original_native_full_dual_flux():
    op,_,hi,_,_=build()
    rng=np.random.default_rng(291)
    high=rng.normal(size=(len(hi),3))+1j*rng.normal(size=(len(hi),3))
    low=rng.normal(size=high.shape)*1e-14
    actual=observe_feed(op,high,low)
    np.testing.assert_allclose(actual["selected_material"]+actual["complement_materials"],
        actual["full_native_dual_support"],rtol=3e-15,atol=1e-26)


def test_pure_dual_cell_equals_original_total_current_observer():
    op,_,hi,_,_=build(scene(pure=True))
    actual=observe_feed(op,hi,np.zeros_like(hi))
    np.testing.assert_allclose(actual["selected_material"],actual["historical_masked_average_J"],rtol=2e-15)
    np.testing.assert_allclose(actual["complement_materials"],0,atol=0)


def test_sign_complex_phase_and_low_state_preserved_without_rms_fit():
    op,_,hi,ym,_=build(normal_sign=-1)
    actual=observe_feed(op,hi*2j,hi*.125j)
    expected=-2.125j*ym*.75*1e-12*(2+3j+(1-.5j)*.1)
    np.testing.assert_allclose(actual["selected_material"],expected,rtol=2e-15)


@pytest.mark.parametrize("axis",[0,2])
def test_cartesian_permutation_preserves_physical_material_flux(axis):
    original=scene();permutation=[0,1,2];permutation[axis],permutation[1]=permutation[1],permutation[axis]
    s=deepcopy(original)
    for group in ("conductors","background_volumes"):
        transformed=[]
        for b in s["numerical_geometry"][group]:
            xy=np.asarray(b["outer_um"]);low=np.r_[xy.min(axis=0),b["z_min_um"]]
            high=np.r_[xy.max(axis=0),b["z_min_um"]+b["thickness_um"]]
            transformed.append(body(b["object_id"],low[permutation],high[permutation],b["conductivity_S_m"],
                                    b["relative_permittivity"],b["loss_tangent"]))
        s["numerical_geometry"][group]=transformed
    eps,hi,ym,_=analytic_native(original);shapes=component_shapes(AXES)[0]
    offsets=np.r_[0,np.cumsum([math.prod(shape) for shape in shapes])]
    def permute(values):
        return np.concatenate([values[offsets[c]:offsets[c+1]].reshape(shapes[c],order="F").transpose(permutation).ravel(order="F")
                               for c in permutation])
    operators,_=feed_operators(s,s,AXES,permute(eps),FREQ,object_id="feed",axis=axis,
        position_m=.1e-6,normal_sign=1,epsilon0_F_m=EPS0)
    actual=observe_feed(operators,permute(hi[:,0])[:,None],np.zeros_like(hi))
    np.testing.assert_allclose(actual["selected_material"],ym*.75e-12*(2+3j+(1-.5j)*.1),rtol=2e-15)


@pytest.mark.parametrize("change", ["candidate","material","geometry","order"])
def test_changed_retained_scene_rejected(change):
    s=scene();other=deepcopy(s);eps,*_=analytic_native(s)
    if change=="candidate":other["candidate_id"]="foreign"
    if change=="material":other["numerical_geometry"]["conductors"][0]["conductivity_S_m"]+=1
    if change=="geometry":other["numerical_geometry"]["conductors"][0]["outer_um"][0][0]+=.1
    if change=="order":other["numerical_geometry"]["background_volumes"].reverse()
    with pytest.raises(ValueError,match="candidate differs"):
        feed_operators(s,other,AXES,eps,FREQ,object_id="feed",axis=1,position_m=0.,normal_sign=1,epsilon0_F_m=EPS0)


def test_normal_transition_cannot_use_tangential_interface_assumption():
    s=scene();metal=s["numerical_geometry"]["conductors"][0]
    metal["outer_um"][0][1]=metal["outer_um"][1][1]=-.25
    eps,*_=analytic_native(s)
    with pytest.raises(ValueError,match="normal material"):
        feed_operators(s,s,AXES,eps,FREQ,object_id="feed",axis=1,position_m=.1e-6,normal_sign=1,epsilon0_F_m=EPS0)


@pytest.mark.parametrize("change",["constitutive","epsilon0","overlap","duplicate","slant","compact","active","memory","work","endpoint"])
def test_unadmitted_partition_or_geometry_refused(change):
    s=scene();eps,*_=analytic_native(s)
    kwargs=dict(object_id="feed",axis=1,position_m=.1e-6,normal_sign=1,epsilon0_F_m=EPS0)
    if change=="constitutive":eps*=2
    if change=="epsilon0":kwargs["epsilon0_F_m"]=EPS0*2
    if change=="overlap":s["numerical_geometry"]["background_volumes"].append(body("overlap",[-1,-2,-1],[1,2,1],1,2))
    if change=="duplicate":s["numerical_geometry"]["background_volumes"][0]["object_id"]="feed"
    if change=="slant":s["numerical_geometry"]["conductors"][0]["outer_um"][0][0]+=.1
    if change=="compact":s["partition"]={"bn":{"exclusion_volume":{"pending":True}}}
    if change=="active":eps[0]=1+1j
    if change=="memory":kwargs["memory_budget_bytes"]=1
    if change=="work":kwargs["max_partition_cells"]=1
    if change=="endpoint":kwargs["position_m"]=2e-6
    with pytest.raises((ValueError,MemoryError)):
        feed_operators(s,s,AXES,eps,FREQ,**kwargs)


def test_checkpoint_cancellation_inside_geometry_work():
    def cancelled():raise TimeoutError("observer deadline")
    with pytest.raises(TimeoutError,match="deadline"):
        build(checkpoint=cancelled)


@pytest.mark.parametrize("change",["missing","state","nan","memory"])
def test_field_projection_admission(change):
    op,_,hi,_,_=build();lo=np.zeros_like(hi)
    if change=="missing":op.pop("complement_materials")
    if change=="state":lo=lo[:-1]
    if change=="nan":hi[0,0]=np.nan
    with pytest.raises((ValueError,MemoryError)):
        observe_feed(op,hi,lo,memory_budget_bytes=1 if change=="memory" else 2**20)


@pytest.mark.parametrize("change",["selected","complement","full","dense","unsorted"])
def test_mutated_or_noncanonical_operators_rejected_before_projection(change):
    op,_,hi,_,_=build()
    key={"selected":"selected_material","complement":"complement_materials","full":"full_native_dual_support"}.get(change)
    if key:op[key].data[0]*=1.01
    if change=="dense":op["selected_material"]=op["selected_material"].toarray()
    if change=="unsorted":
        op["selected_material"].indices=op["selected_material"].indices[::-1].copy()
        op["selected_material"].has_sorted_indices=False
        op["selected_material"].has_canonical_format=False
    with pytest.raises(ValueError,match="operators"):
        observe_feed(op,hi,np.zeros_like(hi))
