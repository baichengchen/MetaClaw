"""Analytical/manufactured controls only; no semiconductor or native evidence."""
from copy import deepcopy
import math

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.bulk_calibration60 import (
    prospective_descriptor, validate_descriptor, box_control_surface, surface_quadrature,
    verify_normalization, observe_surface, observe_volume_loss, power_balance,
)
from metaclaw_solvers.rfic_inverse.contract60 import SCHEMA, STUDY_ID, validate_native_inputs

EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6
TIMESTAMP = "2026-09-25T12:00:00.000+00:00"


def prospective_scene():
    shapes, devices, selected = [], [], {}
    for x, name, model, terminals, parameters in (
        (10., "Q1", "npn13G2", dict(C="C", B="B", E="E", BN="BN"), dict(Nx=10, Ny=1, selft=1)),
        (20., "RSTAB", "rhigh", dict(PLUS0="RP", MINUS0="RN", BN="BN"), dict(w=1., l=8., b=0)),
        (30., "TAP", "ptap1", dict(TIE="TAP", SUB="BN"), dict(w=2., l=2.)),
    ):
        identity = name+"/footprint"
        shapes.append(dict(id=identity, layer_id="synthetic:active", ownership="compact_device", instance_id=name,
                           outer_um=[[x,0.],[x+1.,0.],[x+1.,1.],[x,1.]], holes_um=[]))
        devices.append(dict(id=name, model=model, parameters=parameters, terminals=terminals,
                            object_ids=[identity], ownership="unchanged_pdk_compact", fields_in_interior=False))
        selected[name] = [dict(layout_index=len(shapes)-1, object_id=identity, layer_id="synthetic:active")]
    conductor = dict(object_id="source_metal", layer_id="M1", outer_um=[[-5.,0.],[-4.,0.],[-4.,1.],[-5.,1.]],
                     holes_um=[], z_min_um=1., thickness_um=.4, conductivity_S_m=5.8e7,
                     relative_permittivity=1., net_id="B")
    background = dict(object_id="silicon", outer_um=[[-10.,-10.],[50.,-10.],[50.,50.],[-10.,50.]],
        holes_um=[], z_min_um=-5., thickness_um=5., relative_permittivity=11.9,
        relative_permeability=1., conductivity_S_m=10., loss_tangent=0.)
    scene = dict(schema=SCHEMA, study_id=STUDY_ID, candidate_id="synthetic_bulk_descriptor_only",
        family_id="manufactured_test", revision="r1", units="um", parameters={}, lineage={},
        technology={}, bias={}, layout=dict(flattened_shapes=shapes), partition=dict(devices=devices),
        numerical_geometry=dict(units="um", conductors=[conductor], background_volumes=[background]),
        ports=[dict(id="pending", positive_node="B", negative_node="E", positive_object_ids=["source_metal"],
            negative_object_ids=[], reference_ohm=50., aperture_um=None, integration_line_um=None,
            reference_plane=None, normalization="rms_power_waves", current_direction="into_passive")],
        domain=dict(bounds_um=[-10.,-10.,-5.,50.,50.,5.], boundary="radiation"),
        qualification=dict(status="unqualified", blockers=["Synthetic descriptor only"]))
    return scene, selected


def test_prospective_preserves_compact_models_and_separates_physical_cuts():
    scene, ids = prospective_scene(); before = deepcopy(scene)
    record = prospective_descriptor(scene, ids, created_at=TIMESTAMP)
    assert validate_descriptor(record, scene) == record
    assert scene == before
    assert record["original_compact_devices"] == scene["partition"]["devices"]
    electrodes = record["numerical_electrodes"]
    assert [e["physical_node"] for e in electrodes] == ["Q1_BN", "RSTAB_BN", "TAP_SUB"]
    assert [e["source_logical_node"] for e in electrodes] == ["BN", "BN", "BN"]
    assert electrodes[0]["bounds_um"] == [9.5,-.5,-1.,11.5,1.5,0.]
    assert all(e["background_replaced_once"] == ["silicon"] for e in electrodes)
    assert all(e["material"]["solve_inside"] and e["feed_geometry"] is None for e in electrodes)
    assert record["gds_changes"] == []
    assert all(record[k] is False for k in ("native_execution_allowed", "physical_eligibility", "native_evidence_verified"))
    with pytest.raises(ValueError, match="unqualified"):
        validate_native_inputs(scene, purpose="qualification")
    scene["partition"]["devices"][0]["parameters"]["Nx"] = 8
    assert record["original_compact_devices"][0]["parameters"]["Nx"] == 10
    with pytest.raises(ValueError, match="differs"):
        validate_descriptor(record, scene)


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(physical_eligibility=True),
    lambda d: d["original_compact_devices"][0]["parameters"].update(Nx=8),
    lambda d: d["numerical_electrodes"][1].update(physical_node="Q1_BN"),
    lambda d: d["numerical_electrodes"][0].update(feed_geometry={"ready":True}),
    lambda d: d["numerical_electrodes"][0]["bounds_um"].__setitem__(0,9.),
    lambda d: d["assumption_parameters"].update(unknown=1),
])
def test_descriptor_cannot_mutate_into_physical_admission(mutation):
    scene, ids = prospective_scene()
    record = prospective_descriptor(scene, ids, created_at=TIMESTAMP)
    mutation(record)
    with pytest.raises(ValueError):
        validate_descriptor(record, scene)


@pytest.mark.parametrize("parameters", [dict(halo_um=.7),dict(depth_um=3.),dict(conductivity_S_m=0.),
    dict(conductivity_S_m=float("nan")),dict(created_at="2026-09-25T12:00:00"),dict(halo_um=True)])
def test_undeclared_or_nonphysical_prospective_parameters_rejected(parameters):
    scene, ids = prospective_scene()
    with pytest.raises(ValueError):
        prospective_descriptor(scene, ids, **(dict(created_at=TIMESTAMP)|parameters))


@pytest.mark.parametrize("mutation", [
    lambda s,i: i.update(Q1=deepcopy(i["RSTAB"])),
    lambda s,i: s["layout"]["flattened_shapes"][0].update(ownership="em_owned"),
    lambda s,i: s["layout"]["flattened_shapes"][1].update(outer_um=[[10.,0.],[11.,0.],[11.,1.],[10.,1.]]),
    lambda s,i: s["layout"]["flattened_shapes"][0].update(outer_um=[[-10.,0.],[-9.,0.],[-9.,1.],[-10.,1.]]),
    lambda s,i: s["numerical_geometry"]["conductors"][0].update(z_min_um=-.5,
        outer_um=[[10.,0.],[11.,0.],[11.,1.],[10.,1.]]),
    lambda s,i: s["numerical_geometry"].update(background_volumes=[]),
])
def test_ownership_overlap_and_background_errors_rejected(mutation):
    scene, ids = prospective_scene(); mutation(scene, ids)
    with pytest.raises(ValueError):
        prospective_descriptor(scene, ids, created_at=TIMESTAMP)


def test_repeated_gds_ids_bind_exact_layer_and_polygon_instead_of_last_object():
    scene, selections = prospective_scene()
    duplicate = deepcopy(scene["layout"]["flattened_shapes"][0])
    duplicate.update(layer_id="synthetic:other", outer_um=[[40.,0.],[41.,0.],[41.,1.],[40.,1.]])
    scene["layout"]["flattened_shapes"].append(duplicate)
    record = prospective_descriptor(scene,selections,created_at=TIMESTAMP)
    assert record["numerical_electrodes"][0]["bounds_um"] == [9.5,-.5,-1.,11.5,1.5,0.]
    selections["Q1"][0]["layout_index"] = 3
    with pytest.raises(ValueError,match="exact compact-owned"):
        prospective_descriptor(scene,selections,created_at=TIMESTAMP)
    selections["Q1"][0]["layer_id"] = "synthetic:other"
    record = prospective_descriptor(scene,selections,created_at=TIMESTAMP)
    assert record["numerical_electrodes"][0]["bounds_um"] == [39.5,-.5,-1.,41.5,1.5,0.]


def normalization(shape=(2,2), amplitude="rms"):
    v = np.full(shape,1.+2j); i = np.full(shape,.02-.01j)
    scale = math.sqrt(2) if amplitude == "peak" else 1.
    return dict(amplitude=amplitude, convention="exp_positive_j_omega_t", raw_voltage_V=v*scale,
                raw_current_A=i*scale, reference_voltage_rms_V=v, reference_current_rms_A=i)


def constant_samples(surface, *, amplitude="rms", order=4):
    samples = surface_quadrature(surface, order=order)
    phasors = np.asarray([[1.+2j,-2.+.5j],[.3-.2j,3.+4j]])
    scale = math.sqrt(2) if amplitude == "peak" else 1.
    for s in samples.values():
        n = len(s["weights_m2"])
        e = np.zeros((2,2,n,3),complex); h = e.copy()
        e[:,:,:,0] = phasors[:,:,None]*scale
        h[:,:,:,2] = (.01+.02j)*phasors[:,:,None]*scale
        s.update(E=e,H=h,conductivity_S_m=np.full(n,2.),dielectric_loss_S_m=np.full(n,.3),
                 epsilon_real_F_m=np.full(n,3*EPS0))
    return samples, phasors


def full_feed_box():
    return box_control_surface([0.,0.,0.,1e-3,2e-3,3e-3],feed_face="x-",
                               feed_uv_bounds_m=[0.,0.,2e-3,3e-3])


def test_closed_box_feed_partition_has_exact_outward_area_and_quadrature():
    surface = box_control_surface([0.,0.,0.,1.,2.,3.],feed_face="x-",feed_uv_bounds_m=[.4,.5,1.4,2.5])
    assert len(surface["patches"]) == 10
    assert sum(p["area_m2"] for p in surface["patches"]) == pytest.approx(22.)
    assert sum(p["area_m2"] for p in surface["patches"] if p["role"]=="feed") == pytest.approx(2.)
    # Divergence theorem: integral n_i*x_j dA = volume*delta_ij.
    moment = np.zeros((3,3)); normals = np.zeros(3)
    samples = surface_quadrature(surface,order=3)
    for p in surface["patches"]:
        s = samples[p["id"]]
        normals += np.asarray(p["normal"])*sum(s["weights_m2"])
        moment += np.outer(p["normal"],np.sum(s["points_m"]*s["weights_m2"][:,None],axis=0))
    np.testing.assert_allclose(normals,0.,atol=1e-14)
    np.testing.assert_allclose(moment,6*np.eye(3),atol=1e-14)


def test_total_complex_current_includes_dielectric_loss_and_displacement_once():
    surface = full_feed_box(); samples, phasors = constant_samples(surface)
    f = np.asarray([58e9,62e9])
    result = observe_surface(surface,f,["a","b"],samples,normalization=normalization())
    expected_conduction = 2.3*phasors*6e-6
    expected_displacement = 2j*np.pi*f[:,None]*3*EPS0*phasors*6e-6
    xplus = next(r for p,r in result["patches"].items() if p.startswith("x+"))
    np.testing.assert_allclose(xplus["conduction_and_dielectric_loss_A"],expected_conduction,rtol=1e-14)
    np.testing.assert_allclose(xplus["displacement_A"],expected_displacement,rtol=1e-14)
    np.testing.assert_allclose(result["feed_current_into_A"],expected_conduction+expected_displacement,rtol=1e-14)
    np.testing.assert_allclose(result["exterior_current_out_A"],result["feed_current_into_A"],rtol=1e-14)
    assert np.max(result["current_balance_relative_error"]) < 1e-14
    assert result["physical_eligibility"] is result["native_evidence_verified"] is False
    for s in samples.values(): s["E"] *= -1; s["H"] *= -1
    reversed_result = observe_surface(surface,f,["a","b"],samples,normalization=normalization())
    np.testing.assert_allclose(reversed_result["feed_current_into_A"],-result["feed_current_into_A"])
    for p in result["patches"]:
        np.testing.assert_allclose(reversed_result["patches"][p]["complex_power_out_VA"],
                                   result["patches"][p]["complex_power_out_VA"])


def test_peak_normalization_is_verified_not_fitted_and_preserves_power():
    surface = full_feed_box()
    rms,_ = constant_samples(surface); peak,_ = constant_samples(surface,amplitude="peak")
    a = observe_surface(surface,[58e9,62e9],["a","b"],rms,normalization=normalization())
    b = observe_surface(surface,[58e9,62e9],["a","b"],peak,normalization=normalization(amplitude="peak"))
    np.testing.assert_allclose(a["feed_current_into_A"],b["feed_current_into_A"],rtol=1e-14)
    for p in a["patches"]:
        np.testing.assert_allclose(a["patches"][p]["complex_power_out_VA"],b["patches"][p]["complex_power_out_VA"],rtol=1e-14)
    assert b["normalization"]["amplitude_to_rms"] == 1/math.sqrt(2)
    assert not b["normalization"]["native_evidence_verified"]


@pytest.mark.parametrize("zero_quantity", ["voltage", "current"])
def test_informative_other_quantity_identifies_a_zero_voltage_or_current_reference(zero_quantity):
    record=normalization()
    record["raw_"+zero_quantity+("_V" if zero_quantity=="voltage" else "_A")][:]=0.
    record["reference_"+zero_quantity+"_rms"+("_V" if zero_quantity=="voltage" else "_A")][:]=0.
    assert verify_normalization(record)["maximum_relative_error"] == 0.


def test_partial_feed_includes_remaining_face_and_vacuum_displacement():
    surface=box_control_surface([0.,0.,0.,1e-3,2e-3,3e-3],feed_face="x-",
                                feed_uv_bounds_m=[.5e-3,.5e-3,1.5e-3,2.5e-3])
    samples,phasors=constant_samples(surface)
    for sample in samples.values():
        sample["conductivity_S_m"][:]=0.; sample["dielectric_loss_S_m"][:]=0.
        sample["epsilon_real_F_m"][:]=EPS0
    f=np.asarray([58e9,62e9])
    result=observe_surface(surface,f,["a","b"],samples,normalization=normalization())
    expected=2j*np.pi*f[:,None]*EPS0*phasors*2e-6
    np.testing.assert_allclose(result["feed_current_into_A"],expected,rtol=1e-14)
    np.testing.assert_allclose(result["exterior_current_out_A"],expected,rtol=1e-14)
    assert np.max(result["current_balance_relative_error"]) < 1e-14
    assert all(np.all(row["conduction_and_dielectric_loss_A"]==0) for row in result["patches"].values())


@pytest.mark.parametrize("mutation", [
    lambda n: n.update(amplitude="unknown"),lambda n: n.update(convention="unknown"),
    lambda n: n.update(raw_voltage_V=n["raw_voltage_V"]*1j),
    lambda n: n.update(raw_current_A=n["raw_current_A"]*math.sqrt(2)),
    lambda n: n.update(verified=True),lambda n: n.pop("raw_current_A"),
    lambda n: [n[k].__setitem__((0,0),0.) for k in n if isinstance(n[k],np.ndarray)],
])
def test_unknown_phase_scale_or_unidentified_column_cannot_admit_normalization(mutation):
    value = normalization(); mutation(value)
    with pytest.raises(ValueError): verify_normalization(value)


@pytest.mark.parametrize("mutation", [
    lambda s,q: s["patches"].pop(),
    lambda s,q: s["patches"][0].update(normal=[1.,0.,0.]),
    lambda s,q: q.pop(next(iter(q))),
    lambda s,q: q[next(iter(q))]["weights_m2"].__imul__(.5),
    lambda s,q: q[next(iter(q))]["points_m"].__setitem__((0,0),.1),
    lambda s,q: q[next(iter(q))]["conductivity_S_m"].__setitem__(0,-1.),
    lambda s,q: q[next(iter(q))]["epsilon_real_F_m"].__setitem__(0,0.),
    lambda s,q: q[next(iter(q))]["H"].__setitem__((0,0,0,0),float("nan")),
])
def test_incomplete_or_inconsistent_closed_surface_observations_rejected(mutation):
    surface = full_feed_box(); samples,_ = constant_samples(surface); mutation(surface,samples)
    with pytest.raises(ValueError):
        observe_surface(surface,[58e9,62e9],["a","b"],samples,normalization=normalization())


@pytest.mark.parametrize("frequency,sources,norm", [([60e9+1j,62e9],["a","b"],normalization()),
    ([62e9,58e9],["a","b"],normalization()),([58e9,62e9],["a","a"],normalization()),
    ([58e9,62e9],["a","b"],normalization((1,2)))])
def test_column_identity_and_frequency_shape_errors_rejected(frequency,sources,norm):
    surface=full_feed_box(); samples,_=constant_samples(surface)
    with pytest.raises(ValueError): observe_surface(surface,frequency,sources,samples,normalization=norm)


def test_exact_lossy_maxwell_plane_wave_closes_surface_and_volume_power():
    """Independent homogeneous Maxwell solution, not an electrode qualification.

    exp(+jwt), E along z and H along -y propagate/attenuate along +x.
    Volume quadrature and analytical integral are independent of surface sums.
    """
    f=np.asarray([1e9,2e9]); omega=2*np.pi*f
    eps=4*EPS0; sigma=.3; dielectric_loss=.1; total_loss=sigma+dielectric_loss
    k=omega*np.sqrt(MU0*(eps-1j*total_loss/omega))
    assert np.all(k.imag < 0)
    length=.015; width=.003; height=.002; area=width*height
    source=np.asarray([1.+.5j,-2.+3j])
    surface=box_control_surface([0.,0.,0.,length,width,height],feed_face="x-",
                                feed_uv_bounds_m=[0.,0.,width,height])
    samples=surface_quadrature(surface,order=12)
    def fields(points):
        amplitude=np.exp(-1j*k[:,None,None]*points[None,None,:,0])*source[None,:,None]
        e=np.zeros((*amplitude.shape,3),complex); h=e.copy()
        e[:,:,:,2]=amplitude; h[:,:,:,1]=-k[:,None,None]/(omega[:,None,None]*MU0)*amplitude
        return e,h
    for s in samples.values():
        e,h=fields(s["points_m"]); n=len(s["weights_m2"])
        s.update(E=e,H=h,conductivity_S_m=np.full(n,sigma),dielectric_loss_S_m=np.full(n,dielectric_loss),
                 epsilon_real_F_m=np.full(n,eps))
    observed=observe_surface(surface,f,["a","b"],samples,normalization=normalization())
    expected_in=area*abs(source[None,:])**2*np.conj(k[:,None])/(omega[:,None]*MU0)
    expected_out=expected_in*np.exp(2*k.imag[:,None]*length)
    np.testing.assert_allclose(observed["feed_complex_power_into_VA"],expected_in,rtol=1e-13)
    np.testing.assert_allclose(observed["exterior_complex_power_out_VA"],expected_out,rtol=1e-13)
    # The x-only E intensity is integrated independently in volume.
    nodes,weights=np.polynomial.legendre.leggauss(16)
    points=np.column_stack(((nodes+1)*length/2,np.full(16,width/2),np.full(16,height/2)))
    e,_=fields(points)
    loss=observe_volume_loss(e,weights*length*area/2,np.full(16,sigma),np.full(16,dielectric_loss),
                             normalization=normalization())
    analytic=total_loss*area*abs(source[None,:])**2*np.expm1(2*k.imag[:,None]*length)/(2*k.imag[:,None])
    np.testing.assert_allclose(loss,analytic,rtol=1e-13)
    balance=power_balance(observed,loss)
    assert np.max(balance["relative_error"]) < 1e-13
    assert np.max(observed["current_balance_relative_error"]) < 1e-13
    assert np.any(abs(balance["reactive_power_into_VAR"]) > 0)
    # Peak fields require 1/2 in bilinear power: conversion applies to both E/H.
    peak_loss=observe_volume_loss(e*math.sqrt(2),weights*length*area/2,np.full(16,sigma),
        np.full(16,dielectric_loss),normalization=normalization(amplitude="peak"))
    np.testing.assert_allclose(peak_loss,loss,rtol=1e-14)
    assert balance["physical_eligibility"] is False


def test_volume_and_power_inputs_fail_closed_and_loss_mismatch_is_retained():
    e=np.ones((2,2,3,3),complex); norm=normalization()
    with pytest.raises(ValueError,match="every frequency"):
        observe_volume_loss(e,[1.,1.,1.],[1.,1.,1.],[0.,0.,0.],normalization=normalization((1,2)))
    with pytest.raises(ValueError,match="passive"):
        observe_volume_loss(e,[1.,1.,1.],[-1.,1.,1.],[0.,0.,0.],normalization=norm)
    surface=full_feed_box(); samples,_=constant_samples(surface)
    result=observe_surface(surface,[58e9,62e9],["a","b"],samples,normalization=norm)
    balance=power_balance(result,np.ones((2,2)))
    np.testing.assert_allclose(balance["relative_error"],1.)
    with pytest.raises(ValueError,match="real"):
        power_balance(result,np.ones((2,2))*1j)
