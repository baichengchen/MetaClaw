"""Finite-material/source compiler checks, not native Maxwell proof."""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.pngf60 import GridPolicy, grid, lower_scene, _port_sheet, _axis_aligned_port_sheet
from metaclaw_solvers.rfic_inverse.tests.test_contract60 import complete_calibration_scene, complete_bn_scene
from metaclaw_solvers.pngf_reference.rfic_contract import create_contract


def fixture():
    scene=complete_calibration_scene()
    scene["ports"][0]["integration_line_um"]=[[3.,.5,.25],[1.,.5,.25]]
    return scene


def test_full_finite_geometry_and_power_conjugate_sheet_compiles_existing_native_contract():
    scene=fixture(); result=lower_scene(scene)
    assert not result["qualified"]
    assert result["scene"]["coverage"]["canonical_conductor_count"]==2
    assert result["scene"]["fixed_material_edges"]
    assert any(row[5]>0 for row in result["scene"]["fixed_material_edges"])
    contract=create_contract(result["scene"],{},result["projections"])
    assert contract["factor_source_count"]==1
    axes=[np.asarray(a) for a in result["scene"]["axes_m"]]
    for row,j,v in zip(result["scene"]["selected_edges"],result["source_current_density_A_m2"][:,0],result["voltage_weights_m"][0]):
        c,*ijk=row
        volume=np.prod([(axes[q][ijk[q]+1]-axes[q][ijk[q]]) if q==c else (axes[q][ijk[q]+1]-axes[q][ijk[q]-1])/2 for q in range(3)])
        assert v == pytest.approx(-j*volume,rel=1e-13)
    assert result["grid"]["mesh_convergence_qualified"] is False


def test_source_integrates_one_ampere_on_every_section_and_has_finite_width():
    scene=fixture(); axes,*_=grid(scene)
    path=_port_sheet(scene["ports"][0],axes)
    sections={}
    for (c,i,j,k),(current,_) in path.items():
        index=[i,j,k]
        area=np.prod([(axes[q][index[q]+1]-axes[q][index[q]-1])/2 for q in range(3) if q!=c])
        sections[index[c]]=sections.get(index[c],0)+current*area
    np.testing.assert_allclose(list(sections.values()),-1.,rtol=1e-13,atol=0)
    assert len({row[3] for row in path})>1


def test_exact_mesh_does_not_round_away_a_narrow_contact():
    scene=fixture()
    scene["numerical_geometry"]["conductors"][0]["outer_um"]=[[0.,0.],[.005,0.],[.005,1.],[0.,1.]]
    scene["ports"][0]["integration_line_um"]=None
    # Grid planning accepts saved development state; launching still requires
    # its matching signed physical contact rather than the previous aperture.
    axes,*_=grid(scene)
    assert np.any(axes[0]==.005e-6)
    with pytest.raises(ValueError,match="integration line unresolved"):
        lower_scene(scene)


def test_missing_aperture_never_uses_old_air_route():
    scene=fixture(); scene["ports"][0]["aperture_um"]=None
    with pytest.raises(ValueError,match="aperture unresolved"):lower_scene(scene)


def test_reversing_physical_sheet_reverses_source_and_voltage():
    scene=fixture(); axes,*_=grid(scene)
    forward=_port_sheet(scene["ports"][0],axes)
    port=deepcopy(scene["ports"][0]);port["integration_line_um"].reverse()
    reverse=_port_sheet(port,axes)
    assert set(forward)==set(reverse)
    for k in forward:np.testing.assert_allclose(reverse[k],-np.asarray(forward[k]),rtol=0,atol=0)


def test_cell_and_material_limits_prevent_native_dispatch():
    with pytest.raises(ValueError,match="exceeding"):grid(fixture(),policy=GridPolicy(maximum_cells=1))
    with pytest.raises(MemoryError,match="material edge"):lower_scene(fixture(),policy=GridPolicy(maximum_material_edges=1))


def test_lossy_background_replaced_by_conductor_without_double_counting():
    scene=fixture()
    scene["numerical_geometry"]["background_volumes"]=[dict(object_id="oxide",outer_um=[[-1.,-1.],[5.,-1.],[5.,2.],[-1.,2.]],
        holes_um=[],z_min_um=-1.,thickness_um=2.,relative_permittivity=4.1,relative_permeability=1.,conductivity_S_m=2.,loss_tangent=.01)]
    result=lower_scene(scene)
    assert all(row[4]>=1 and row[5]>=0 for row in result["scene"]["fixed_material_edges"])
    assert all(row[5]<=3e7 for row in result["scene"]["fixed_material_edges"])
    assert result["scene"]["background_boxes"][0][7]>2


def test_nonmagnetic_limit_and_same_column_rank_are_explicit():
    scene=fixture(); scene["ports"].append(deepcopy(scene["ports"][0]));scene["ports"][1]["id"]="same_source"
    with pytest.raises(ValueError,match="not independent"):lower_scene(scene)


def test_whitney_projection_matches_independent_axis_sheet_formula_on_nonuniform_grid():
    scene=fixture();axes,*_=grid(scene)
    exact=_axis_aligned_port_sheet(scene["ports"][0],axes)
    general=_port_sheet(scene["ports"][0],axes)
    for edge in set(exact)|set(general):
        np.testing.assert_allclose(general.get(edge,(0.,0.)),exact.get(edge,(0.,0.)),rtol=2e-13,atol=1e-15)


def tilted_fixture():
    axes=[np.asarray([-3.,-1.1,-.3,.1,.7,1.8,2.7,4.])*1e-6 for _ in range(3)]
    origin=np.array([-.2,.3,.4]);d=np.array([2.,1.,1.]);w=np.array([-.4,.8,0.])
    port=dict(aperture_um=[origin.tolist(),(origin+d).tolist(),(origin+d+w).tolist(),(origin+w).tolist()],
              integration_line_um=[(origin+w/2).tolist(),(origin+w/2+d).tolist()])
    return axes,origin,d,w,port


def test_tilted_sheet_integrates_constant_and_affine_fields_without_moving_planes():
    axes,origin,d,w,port=tilted_fixture()
    source=_port_sheet(port,axes)
    assert {k[0] for k in source}=={0,1,2}
    constants=np.array([1.+2j,-3.+.2j,2.-.4j])
    gradients=np.array([[0,.3j,.2],[.7,0,-.2j],[.1j,-.6,0]])
    voltage=0j
    conjugate=0j
    for (c,*edge),(current,weight) in source.items():
        point=np.array([(axes[q][edge[q]]+axes[q][edge[q]+1])/2 if q==c else axes[q][edge[q]] for q in range(3)])*1e6
        field=constants[c]+gradients[c]@point
        voltage+=weight*field
        volume=np.prod([(axes[q][edge[q]+1]-axes[q][edge[q]]) if q==c else (axes[q][edge[q]+1]-axes[q][edge[q]-1])/2 for q in range(3)])
        conjugate+=current*volume*field
    expected=-1e-6*d@(constants+gradients@(origin+d/2+w/2))
    assert voltage==pytest.approx(expected,rel=3e-13,abs=1e-18)
    assert voltage==pytest.approx(-conjugate,rel=3e-13,abs=1e-18)
    reverse=deepcopy(port);reverse["integration_line_um"].reverse()
    backward=_port_sheet(reverse,axes)
    for edge in set(source)|set(backward):
        np.testing.assert_allclose(backward.get(edge,(0.,0.)),-np.asarray(source.get(edge,(0.,0.))),rtol=1e-11,atol=1e-15)


def test_tilted_quadrature_exactly_integrates_bilinear_edge_field():
    axes,origin,d,w,port=tilted_fixture();source=_port_sheet(port,axes)
    # E_x(y,z)=y*z in micrometre coordinate units. This is exactly within the
    # transverse bilinear edge space; its rectangle integral has a closed form.
    actual=0.
    for (c,*edge),(_,voltage) in source.items():
        if c==0:actual+=voltage*axes[1][edge[1]]*axes[2][edge[2]]*1e12
    midpoint=origin+d/2+w/2
    integral=midpoint[1]*midpoint[2]+(d[1]*d[2]+w[1]*w[2])/12
    assert actual==pytest.approx(-d[0]*1e-6*integral,rel=2e-13,abs=1e-18)
    with pytest.raises(MemoryError,match="allocation"):
        _port_sheet(port,axes,maximum_intersected_cells=1)


def test_tilted_source_rejects_parallelogram_or_shortened_reference_plane():
    axes,origin,d,w,port=tilted_fixture()
    port["aperture_um"][2][0]+=.2
    with pytest.raises(ValueError,match="reference planes|rectangle"):_port_sheet(port,axes)
    axes,origin,d,w,port=tilted_fixture()
    port["integration_line_um"][1]=(origin+w/2+.9*d).tolist()
    with pytest.raises(ValueError,match="reference planes"):_port_sheet(port,axes)


def test_declared_bulk_box_is_not_an_implemented_semiconductor_flux_boundary():
    with pytest.raises(ValueError,match="semiconductor bulk-flux"):
        lower_scene(complete_bn_scene())
