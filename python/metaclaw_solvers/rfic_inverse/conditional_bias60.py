"""Finite-cap static basis to unchanged native-device bias input.

This compiler launches no solver. It uses one actual contact as a voltage
reference and preserves the original principal conductance block exactly.
Local returns and all three substrate interfaces remain independent nodes.
"""
import math
import re
import numpy as np
from . import conditional_dc60


ORDERS = {'npn13G2': ('C', 'B', 'E', 'BN'),
          'cap_rfcmim': ('PLUS', 'MINUS', 'TIE'),
          'rhigh': ('PLUS0', 'MINUS0', 'BN'), 'ptap1': ('TIE', 'SUB')}
GAUGE = 'LOCAL_RETURN_RF_IN'


def conductance_stamp(contact_ids, conductance, *, gauge_contact):
    """Stamp the unmodified principal G using voltage-controlled currents.

    With V_ref=0, deleting its row/column is gauge elimination. The omitted
    row is reconstructed by KCL solely to check roundoff; it is never offered
    as a newly measured contact current. No symmetrization, off-diagonal
    clipping, fitted resistor, or common-return identification is performed.
    """
    if (not isinstance(contact_ids, (tuple, list)) or not 2 <= len(contact_ids) <= 32
            or any(type(n) is not str or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,127}', n) for n in contact_ids)
            or len({n.lower() for n in contact_ids}) != len(contact_ids)
            or gauge_contact not in contact_ids):
        raise ValueError('Distinct bounded native contact names and an actual gauge contact required')
    g = conductance; n = len(contact_ids)
    if not isinstance(g, np.ndarray) or g.dtype != np.float64 or g.shape != (n, n) or not np.isfinite(g).all():
        raise ValueError('Complete original real conductance required')
    scale = max(float(np.linalg.norm(g)), np.finfo(float).tiny)
    if scale == np.finfo(float).tiny:
        raise ValueError('Nonzero finite conductivity network required')
    off = g.copy(); np.fill_diagonal(off, 0.)
    if (max(np.linalg.norm(g.sum(axis=0)), np.linalg.norm(g.sum(axis=1)), np.linalg.norm(g-g.T)) > 1e-10*scale
            or np.linalg.eigvalsh((g+g.T)/2).min() < -1e-10*scale or off.max() > 1e-10*scale):
        raise ValueError('Original conductance conservation, reciprocity or passivity failed')
    reference = contact_ids.index(gauge_contact); kept = [i for i in range(n) if i != reference]
    principal = g[np.ix_(kept, kept)].copy()
    # This reconstruction measures the difference caused by gauge elimination
    # in floating-point arithmetic; acceptance is fixed before any native run.
    lifted = np.zeros_like(g); lifted[np.ix_(kept, kept)] = principal
    lifted[kept, reference] = -principal.sum(axis=1)
    lifted[reference, kept] = -principal.sum(axis=0)
    lifted[reference, reference] = principal.sum()
    relative = float(np.linalg.norm(lifted-g)/scale)
    if not math.isfinite(relative) or relative > 1e-10:
        raise ValueError('Gauge elimination changes original conductance above numerical bound')
    lines = [f'VGAUGE {gauge_contact} 0 0']
    for i in kept:
        for j in kept:
            if g[i, j] != 0.:
                lines.append(f'GDC_{i}_{j} {contact_ids[i]} {gauge_contact} {contact_ids[j]} {gauge_contact} {g[i,j]:.17g}')
    return dict(lines=lines, gauge_contact=gauge_contact, kept_contact_ids=tuple(contact_ids[i] for i in kept),
                original_principal_G_S=principal, gauge_roundoff_relative=relative,
                common_return_short=False, physical_qualification=False)


def _device_lines(scene, contact_ids):
    from .dc60 import tap_resistance_ohm
    lines=[]
    for d in scene['partition']['devices']:
        model=d['model']; p=d['parameters']; local=[]
        if model not in ORDERS or set(d['terminals']) != set(ORDERS[model]):
            raise ValueError('Unchanged complete native compact terminals required')
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', d['id']):
            raise ValueError('Original native device identifier required')
        for terminal in ORDERS[model]:
            node=d['terminals'][terminal]
            if node not in contact_ids:raise ValueError('Every compact terminal must have an actual finite cap')
            inner=f'I_{d["id"]}_{terminal}'
            lines.append(f'VS_{d["id"]}_{terminal} {node} {inner} 0');local.append(inner)
        if model=='npn13G2':
            if (any(type(p[k]) is not int or p[k]<=0 for k in ('Nx','Ny'))
                    or type(p['selft']) is not int or p['selft'] not in (0,1)):
                raise ValueError('Native emitter counts and self-heating flag must be explicit integers')
            args=f'Nx={p["Nx"]} Ny={p["Ny"]} selft={p["selft"]} dtemp=0'
        else:
            dimensions=('w_m','l_m','wfeed_m') if model=='cap_rfcmim' else ('w_m','l_m')
            if any(type(p[k]) not in (int,float) or not math.isfinite(p[k]) or p[k]<=0 for k in dimensions):
                raise ValueError('Original positive finite native device dimensions required')
            args=f'w={p["w_m"]:.17g} l={p["l_m"]:.17g}'
            if model=='cap_rfcmim':args+=f' wfeed={p["wfeed_m"]:.17g}'
            elif model=='rhigh':
                if type(p['b']) not in (int,float) or not math.isfinite(p['b']):
                    raise ValueError('Explicit finite native resistor parameter required')
                args+=f' b={p["b"]}'
            else:args+=f' R={tap_resistance_ohm(p["w_m"],p["l_m"]):.17g}'
        lines.append(f'X{d["id"]} {" ".join(local)} {model} {args}')
    return lines


def _compile_deck(scene, descriptor, contact_ids, g):
    stamp=conductance_stamp(contact_ids,g,gauge_contact=GAUGE)
    if scene['bias']['temperature_C'] != 27.:
        raise ValueError('Frozen native model temperature is27C')
    lines=['Finite-cap conditional60 static network and unchanged native compact devices',
           '.lib "models/cornerHBT.lib" hbt_typ','.lib "models/cornerRES.lib" res_typ',
           '.lib "models/cornerCAP.lib" cap_typ','.temp 27',
           '.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200']
    lines.extend(stamp['lines']);lines.extend(_device_lines(scene,contact_ids))
    ports={p['id']:p for p in descriptor['ports']}
    for name,bias in (('VCC','collector_supply_V'),('VBIAS','base_bias_supply_V')):
        p=ports[name];value=scene['bias'][bias]
        if type(value) not in (float,int) or not math.isfinite(value):raise ValueError('Finite original bias required')
        lines.append(f'V{name} {p["positive_node"]} {p["negative_node"]} {value:.17g}')
    for i,name in enumerate(('RF_IN','RF_OUT')):
        p=ports[name];lines.append(f'RPORT{i+1} {p["positive_node"]} {p["negative_node"]} 50')
    lines+=['.control','pre_osdi models/r3_cmc.osdi','set filetype=ascii','set numdgt=17',
            'op','write op.raw all','quit','.endc','.end','']
    return '\n'.join(lines),stamp


def prepare(raw_arrays,cad,contract,descriptor,original_scene,interior_responses,*,memory_budget_bytes,checkpoint=None,profile=conditional_dc60.DEFAULT_PROFILE):
    """Rebind original mesh and solve responses before preparing a native deck.

    The response array must come from a separately budgeted static solve.
    This source-level input preparation grants no native or physical readiness.
    """
    admission=conditional_dc60.admission_for_profile(profile)
    x=interior_responses
    if (not isinstance(x,np.ndarray) or x.dtype!=np.float64 or x.ndim!=2
            or not 0<=x.shape[0]<=admission.max_nodes or not 2<=x.shape[1]<=32):
        raise ValueError('Bounded explicit complete original float64 response array required')
    if type(memory_budget_bytes) is not int or not 0<memory_budget_bytes<=admission.max_combined_memory_bytes:
        raise ValueError('Explicit total native-input preparation allocation within its named profile required')
    if x.nbytes>=memory_budget_bytes:raise MemoryError('Resident response exhausts preparation allocation')
    options={} if profile==conditional_dc60.DEFAULT_PROFILE else {'profile':profile}
    bound=conditional_dc60.assemble_candidate(raw_arrays,cad,contract,descriptor,original_scene,
        memory_budget_bytes=memory_budget_bytes-x.nbytes,checkpoint=checkpoint,**options)
    system=bound['system']
    retained=bound['estimated_combined_workspace_bytes']-system.estimated_workspace_bytes
    dc=conditional_dc60.read_responses(system,interior_responses,
        memory_budget_bytes=memory_budget_bytes-retained,checkpoint=checkpoint)
    if not dc['metrics']['numerical_gates_passed']:
        raise ValueError('Original static basis residual, flux or all-cell power failed')
    if tuple(descriptor['unique_caps']) != tuple(dc['contact_ids']):
        raise ValueError('Original finite-cap order changed')
    deck,stamp=_compile_deck(original_scene,descriptor,dc['contact_ids'],dc['G_S'])
    return dict(deck=deck,static_response=dc,gauge=stamp,candidate_id=original_scene['candidate_id'],
                original_materials_and_caps_rebound=True,native_execution=False,
                native_operating_point_verified=False,mesh_refinement_verified=False,
                physical_interface_qualified=False,resource_profile=profile)
