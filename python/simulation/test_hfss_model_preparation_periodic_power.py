"""Analytic air-wave tests for independent HFSS field postprocessing only."""
from copy import deepcopy
import math

import numpy as np
import pytest

from simulation.adapters.hfss_construction import model_preparation_periodic_power as power


def specification():
    lx, ly = 5., 8.
    return {"model_kind":"two_sided_unbacked_periodic_screen","time_convention":"exp(+j*omega*t)",
            "geometry":{"lx_mm":lx,"ly_mm":ly},"ports":{"P1_z_mm":2.35,"P2_z_mm":-2.35},
            "modes_per_port":[{"m":m,"n":0,"polarization":p,"cutoff_ghz":power.C0_M_S/(lx*1e6)*m,
                               "forbidden_for_ideal_00_input":m%2==1} for m in (0,1,2) for p in ("TE","TM")]}


def grid(closed=False, count=16):
    return (np.linspace(-2.5,2.5,count+1 if closed else count,endpoint=closed),
            np.linspace(-4,4,count+1 if closed else count,endpoint=closed))


def plane_wave(x,y,*,m=0,n=0,polarization="TM",direction=1,amplitude=1.,frequency=81.):
    """Construct an independent Maxwell air plane wave, not a solver result."""
    k0=2*math.pi*frequency*1e9/power.C0_M_S
    kx,ky=2*math.pi*m/.005,2*math.pi*n/.008
    kt=math.hypot(kx,ky)
    kz=np.sqrt(complex(k0*k0-kt*kt))
    if kz.imag>0:kz=-kz
    u=np.array([kx/kt,ky/kt,0.]) if kt else np.array([1.,0.,0.])
    te=np.array([-u[1],u[0],0.])
    electric=te.astype(complex) if polarization=="TE" else direction*kz/k0*u-np.array([0,0,kt/k0])
    propagation=np.array([kx,ky,direction*kz],dtype=complex)
    magnetic=np.cross(propagation,electric)/(power.ETA0_OHM*k0)
    phase=amplitude*np.exp(-1j*(ky*y[:,None]*1e-3+kx*x[None,:]*1e-3))
    return phase[:,:,None]*electric,phase[:,:,None]*magnetic


def evaluate(spec,x,y,e,h,*,port="P1",incident="P1_X00",frequency=81.):
    return power.decompose_plane(spec,frequency_ghz=frequency,port=port,plane_z_mm=1.4 if port=="P1" else -1.4,
                                 x_mm=x,y_mm=y,electric_v_m=e,magnetic_a_m=h,incident_column=incident)


def peak_e():
    return math.sqrt(2*power.ETA0_OHM/(5*8*1e-6))


@pytest.mark.parametrize("incident",["P1_X00","P1_Y00","P2_X00","P2_Y00"])
@pytest.mark.parametrize("closed",[False,True])
def test_empty_cell_unit_power_transmission_and_four_fixed_global_columns(incident,closed):
    spec=specification();x,y=grid(closed)
    direction=-1 if incident.startswith("P1_") else 1
    polarization="TM" if incident[3]=="X" else "TE"
    # For -Z TM the explicit mathematical modal E vector is -X. Set its
    # amplitude negative to launch the requested fixed global+X electric field.
    amplitude=peak_e()*(-1 if direction==-1 and polarization=="TM" else 1)
    e,h=plane_wave(x,y,direction=direction,polarization=polarization,amplitude=amplitude)
    top=evaluate(spec,x,y,e,h,port="P1",incident=incident)
    bottom=evaluate(spec,x,y,e,h,port="P2",incident=incident)
    result=power.aggregate_planes(top,bottom,material_absorption_w=0.)
    assert result["total_propagating_R"]==pytest.approx(0,abs=1e-25)
    assert result["total_propagating_T"]==pytest.approx(1,abs=1e-12)
    assert abs(result["residual_absorption"])<1e-12
    assert result["aggregate_unexpected_incoming_normalized_amplitude_L1"]<1e-13
    assert result["modal_independent_flux_disagreement_over_incident_max"]<1e-12
    assert top["independent_global_z_poynting_power_w"]==pytest.approx(direction,abs=1e-12)
    assert top["native_floquet_basis_phase_qualified"] is False
    assert result["scientifically_validated"] is False
    assert top["grid"]["duplicate_endpoints_excluded_from_quadrature"] is closed


def test_higher_order_real_power_included_and_forbidden_channel_not_zeroed():
    spec=specification();x,y=grid()
    e0,h0=plane_wave(x,y,direction=-1,amplitude=-peak_e())
    er,hr=plane_wave(x,y,m=1,polarization="TE",direction=1,amplitude=.2*peak_e())
    top=evaluate(spec,x,y,e0+er,h0+hr)
    order=next(row for row in top["modes"] if row["m"]==1 and row["polarization"]=="TE")
    cosine=math.sqrt(1-(power.C0_M_S/(.005*81e9))**2)
    assert order["outgoing_real_power_w"]==pytest.approx(.04*cosine,abs=1e-12)
    assert top["outgoing_forbidden_propagating_power_w"]==pytest.approx(.04*cosine,abs=1e-12)
    assert top["modal_independent_flux_disagreement_over_incident_power"]<1e-12
    assert top["unexpected_incoming_normalized_amplitude_L1"]<1e-12


def test_evanescent_negative_imaginary_kz_branch_and_separate_nonpower_amplitude():
    spec=specification();x,y=grid()
    e0,h0=plane_wave(x,y,direction=-1,amplitude=-peak_e())
    ee,he=plane_wave(x,y,m=2,polarization="TE",direction=1,amplitude=.3*peak_e())
    result=evaluate(spec,x,y,e0+ee,h0+he)
    order=next(row for row in result["modes"] if row["m"]==2 and row["polarization"]=="TE")
    assert order["kz_per_m_re_im"][1]<0
    assert order["propagating_real_power"] is False
    assert order["outgoing_real_power_w"] is None
    assert order["outgoing_E_amplitude_over_expected_00_re_im"]==pytest.approx([.3,0.],abs=1e-12)
    assert result["outgoing_propagating_power_w"]<1e-20
    assert result["independent_global_z_poynting_power_w"]==pytest.approx(-1,abs=1e-12)


def test_conservative_l1_unexpected_incoming_purity_sums_both_planes():
    spec=specification();x,y=grid()
    e0,h0=plane_wave(x,y,direction=-1,amplitude=-peak_e())
    unwanted,h_unwanted=plane_wave(x,y,m=1,polarization="TE",direction=-1,amplitude=.01*peak_e())
    top=evaluate(spec,x,y,e0+unwanted,h0+h_unwanted)
    wrong_side,h_wrong_side=plane_wave(x,y,polarization="TE",direction=1,amplitude=.02*peak_e())
    bottom=evaluate(spec,x,y,wrong_side,h_wrong_side,port="P2")
    result=power.aggregate_planes(top,bottom)
    assert result["source_purity_policy"]==power.SOURCE_PURITY_POLICY
    assert result["aggregate_unexpected_incoming_normalized_amplitude_L1"]==pytest.approx(.03,abs=1e-12)


@pytest.mark.parametrize("mutation",["sparse","nonuniform","shifted","partial_cell","nan","lost_component","inconsistent_periodic_edges","duplicate_modes","time_phase","grazing"])
def test_unsupported_or_inconsistent_plane_exports_refuse(mutation):
    spec=specification();x,y=grid(mutation=="inconsistent_periodic_edges",count=8 if mutation=="sparse" else 16)
    e,h=plane_wave(x,y,direction=-1,amplitude=-peak_e())
    frequency=81.
    if mutation=="nonuniform":x[3]+=.01
    elif mutation=="shifted":x+=.1
    elif mutation=="partial_cell":x=x[:-2];e=e[:,:-2];h=h[:,:-2]
    elif mutation=="nan":e[0,0,0]=complex(float("nan"),0)
    elif mutation=="lost_component":e=e[:,:,:2]
    elif mutation=="inconsistent_periodic_edges":e[-1,-1,0]*=1.01
    elif mutation=="duplicate_modes":spec["modes_per_port"][-1]=deepcopy(spec["modes_per_port"][0])
    elif mutation=="time_phase":spec["time_convention"]="exp(-j*omega*t)"
    elif mutation=="grazing":frequency=power.C0_M_S/.005/1e9
    with pytest.raises(ValueError):evaluate(spec,x,y,e,h,frequency=frequency)


def test_two_plane_aggregation_rejects_cross_source_or_frequency_receipts():
    spec=specification();x,y=grid();e,h=plane_wave(x,y,direction=-1,amplitude=-peak_e())
    top=evaluate(spec,x,y,e,h);bottom=evaluate(spec,x,y,e,h,port="P2")
    bad=deepcopy(bottom);bad["incident_column"]="P2_Y00"
    with pytest.raises(ValueError):power.aggregate_planes(top,bad)
    bad=deepcopy(bottom);bad["frequency_ghz"]=82
    with pytest.raises(ValueError):power.aggregate_planes(top,bad)
    with pytest.raises(ValueError):power.aggregate_planes(bottom,top)
    with pytest.raises(ValueError):power.aggregate_planes(top,bottom,material_absorption_w=-.1)
