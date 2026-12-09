"""Separate exterior-bulk and metal DC reduction for the local-access candidate.

The finite semiconductor faces are an explicit engineering electrode limit,
not PDK metal or a TCAD reconstruction. Exterior conductivity is solved once;
local substrate/tap terms remain in the unchanged compact models. The complete
native operating point still requires boundary and refinement qualification.
"""
from copy import deepcopy
from pathlib import Path
import math
import numpy as np

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier.circuit import parse_raw
from metaclaw_solvers.rfic_amplifier.native_boundary import execute_native
from .dc60 import physical_electrodes,tap_resistance_ohm,native_operating_point
from .interface60 import (_subtract_box,compile_composition_manifest,validate_parent_ownership)
from .coupling60 import candidate_binding

SCHEMA='metahz.rfic60-separated-bulk-dc/1'
REDUCTION_SCHEMA='metahz.rfic60-separated-bulk-reduction/1'


def component_preflight(component,*,max_step_um,refinement_regions_um=None,grading_policy=None):
    """Exact occupied-cell union count by coordinate sweeps, without cell arrays.

    The solver still owns resource admission. This only avoids constructing a
    potentially huge Python set merely to discover that a mesh is too large.
    """
    from .dc_spreading import _axes,_box
    if type(max_step_um) not in (int,float) or not math.isfinite(max_step_um) or max_step_um<=0:
        raise ValueError('Positive finite planning step required')
    boxes=[_box(row) for row in component['conductors']]
    axes=_axes(boxes,component['electrodes'],max_step_um,refinement_regions_um or [],grading_policy)
    integer=[]
    for b in boxes:
        integer.append(tuple(int(np.searchsorted(axes[q%3],round(b[q],9))) for q in range(6)))
    xs=sorted({b[q] for b in integer for q in (0,3)});total=0
    for x0,x1 in zip(xs,xs[1:]):
        rectangles=[(b[1],b[2],b[4],b[5]) for b in integer if b[0]<=x0 and x1<=b[3]]
        ys=sorted({b[q] for b in rectangles for q in (0,2)});area=0
        for y0,y1 in zip(ys,ys[1:]):
            intervals=sorted((b[1],b[3]) for b in rectangles if b[0]<=y0 and y1<=b[2])
            stop=None;length=0
            for lo,hi in intervals:
                length+=max(0,hi-(lo if stop is None else max(lo,stop)))
                stop=hi if stop is None else max(stop,hi)
            area+=(y1-y0)*length
        total+=(x1-x0)*area
    return dict(axis_cells=[len(a)-1 for a in axes],occupied_cells=total,matrix_not_assembled=True,
        occupied_cell_arrays_not_allocated=True,numerical_factor_memory_not_guaranteed_by_cell_count=True)


def physical_inputs(scene,ownership):
    """Exact disconnected ohmic components; only compact models couple them."""
    compile_composition_manifest(scene);validate_parent_ownership(ownership,scene)
    electrodes=physical_electrodes(scene)
    ports={p['id']:p for p in scene['ports']}
    # Current enters the finite physical side face; the 1x2 um DC contact patch
    # is an explicit fixture assumption on the actual external landing/rail.
    for identifier in ('RF_IN','RF_OUT','VBIAS','VCC'):
        port=ports[identifier];points=port['integration_line_um'];z0=min(p[2] for p in port['aperture_um']);z1=max(p[2] for p in port['aperture_um'])
        for side,node,point,objects in (('positive',port['positive_node'],points[1],port['positive_object_ids']),
                                      ('negative',port['negative_node'],points[0],port['negative_object_ids'])):
            patch=[point[0],point[1]-.5,z0,point[0],point[1]+.5,z1]
            row=dict(id=node,boxes_um=[patch],evidence='Explicit 1x2 um external DC fixture patch on the actual local port face',object_ids=deepcopy(objects))
            if side=='positive':electrodes[next(i for i,r in enumerate(electrodes) if r['id']==node)]=row
            else:electrodes.append(row)
    bulk_electrodes=[dict(id=e['physical_node'],boxes_um=[deepcopy(e['bounds_um'])],
        evidence='Finite engineering compact-owned interior boundary; equipotential limit pending electrode calibration')
        for e in ownership['descriptor']['numerical_electrodes']]
    cuts=[r['boxes_um'][0] for r in bulk_electrodes];volumes=[]
    for original in scene['numerical_geometry']['background_volumes']:
        if original['conductivity_S_m']<=0:continue
        ring=original['outer_um'];xs={p[0] for p in ring};ys={p[1] for p in ring}
        if original['holes_um'] or len(xs)!=2 or len(ys)!=2 or len(ring)!=4:
            raise ValueError('Exterior DC requires exact rectilinear finite bulk geometry')
        pieces=[[min(xs),min(ys),original['z_min_um'],max(xs),max(ys),original['z_min_um']+original['thickness_um']]]
        for cut in cuts:pieces=[p for box in pieces for p in _subtract_box(box,cut)]
        for index,b in enumerate(pieces):
            row=deepcopy(original);row.update(object_id=original['object_id']+f'/dc/{index}',
                outer_um=[[b[0],b[1]],[b[3],b[1]],[b[3],b[4]],[b[0],b[4]]],z_min_um=b[2],thickness_um=b[5]-b[2],
                layer_id='engineering_external_bulk',net_id='EXTERIOR_BULK')
            volumes.append(row)
    if not volumes or [r['id'] for r in bulk_electrodes]!=['Q1_BN','RSTAB_BN','TAP_SUB']:
        raise ValueError('Three distinct source-bound exterior-bulk cuts required')
    return dict(metal=dict(conductors=deepcopy(scene['numerical_geometry']['conductors']),electrodes=electrodes),
        bulk=dict(conductors=volumes,electrodes=bulk_electrodes),
        ownership=deepcopy(ownership),binding=candidate_binding(scene),
        boundary='Insulating exterior finite die; separate equipotential compact interfaces; no ideal bulk short')


def _validate_part(part,expected,scope):
    if scope=='bulk' and (part.get('coverage',{}).get('region_scope')!='exterior_bulk'
            or part['coverage'].get('physical_interface_qualified') is not False):
        raise ValueError('New explicit conditional exterior-bulk native reduction scope required')
    names=[r['id'] for r in expected['electrodes']]
    if part.get('geometry_input')!=expected or part.get('terminals')!=names:
        raise ValueError('DC component geometry/electrodes differ from exact separated inputs')
    if np.iscomplexobj(part.get('G_S')):raise ValueError('Static conductance must be real')
    g=np.asarray(part.get('G_S'),float);index={n:i for i,n in enumerate(names)}
    if g.shape!=(len(names),len(names)) or not np.isfinite(g).all():raise ValueError('Complete finite DC component conductance required')
    stamped=np.zeros_like(g);pairs=set()
    for branch in part.get('dc_branches',[]):
        p,n,r=branch.get('p'),branch.get('n'),branch.get('value')
        if (branch.get('kind')!='R' or branch.get('method')!='qualified_static_conduction' or p not in index or n not in index or p==n
                or type(r) not in (int,float) or not math.isfinite(r) or r<=0 or tuple(sorted((p,n))) in pairs):
            raise ValueError('Invalid or repeated physical DC component branch')
        pairs.add(tuple(sorted((p,n))));v=np.zeros(len(names));v[index[p]]=1;v[index[n]]=-1;stamped+=np.outer(v,v)/r
    scale=max(float(np.linalg.norm(g,np.inf)),np.finfo(float).tiny)
    if not pairs or np.linalg.norm(stamped-g,np.inf)/scale>1e-12:
        raise ValueError('DC component branches differ from its complete conductance Laplacian')
    return part


def bind_reductions(scene,ownership,metal,bulk):
    inputs=physical_inputs(scene,ownership)
    for name,part in (('metal',metal),('bulk',bulk)):_validate_part(part,inputs[name],name)
    return dict(schema=REDUCTION_SCHEMA,binding=candidate_binding(scene),geometry_input=inputs,
        metal=deepcopy(metal),bulk=deepcopy(bulk),terminals=metal['terminals']+bulk['terminals'],
        exact_component_separation=True,physical_eligibility=False)


def validate_reduction(scene,reduction):
    if not isinstance(reduction,dict) or reduction.get('schema')!=REDUCTION_SCHEMA:
        raise ValueError('Explicit separated-bulk reduction required')
    expected=bind_reductions(scene,reduction['geometry_input']['ownership'],reduction['metal'],reduction['bulk'])
    if reduction!=expected:raise ValueError('Separated DC binding or physical scope differs')
    return reduction


def compile_dc_deck(scene,reduction):
    """All three bulk voltages remain independent unknowns in the native deck."""
    validate_reduction(scene,reduction)
    lines=['Physical60 local access plus separate exterior-bulk DC and unchanged compact models',
        '.lib "models/cornerHBT.lib" hbt_typ','.lib "models/cornerRES.lib" res_typ',
        '.lib "models/cornerCAP.lib" cap_typ','.temp 27','.options reltol=1e-9 abstol=1e-15 vntol=1e-12 itl1=200']
    for name in ('metal','bulk'):
        for index,b in enumerate(reduction[name]['dc_branches']):lines.append(f'RDC_{name}_{index} {b["p"]} {b["n"]} {b["value"]:.17g}')
    orders={'npn13G2':['C','B','E','BN'],'cap_rfcmim':['PLUS','MINUS','TIE'],'rhigh':['PLUS0','MINUS0','BN'],'ptap1':['TIE','SUB']}
    for d in scene['partition']['devices']:
        p=d['parameters'];local=[]
        for terminal in orders[d['model']]:
            inner=f'I_{d["id"]}_{terminal}';lines.append(f'VS_{d["id"]}_{terminal} {d["terminals"][terminal]} {inner} 0');local.append(inner)
        if d['model']=='npn13G2':args=f'Nx={p["Nx"]} Ny={p["Ny"]} selft={p["selft"]} dtemp=0'
        else:
            args=f'w={p["w_m"]:.17g} l={p["l_m"]:.17g}'
            if d['model']=='cap_rfcmim':args+=f' wfeed={p["wfeed_m"]:.17g}'
            elif d['model']=='rhigh':args+=f' b={p["b"]}'
            else:args+=f' R={tap_resistance_ohm(p["w_m"],p["l_m"]):.17g}'
        lines.append(f'X{d["id"]} {" ".join(local)} {d["model"]} {args}')
    ports={p['id']:p for p in scene['ports']}
    lines.append('VRETURN RETURN_PAD 0 0')
    for name,bias in (('VCC','collector_supply_V'),('VBIAS','base_bias_supply_V')):
        p=ports[name];lines.append(f'V{name} {p["positive_node"]} {p["negative_node"]} {scene["bias"][bias]:.17g}')
    for i,name in enumerate(('RF_IN','RF_OUT')):
        p=ports[name];lines.append(f'RPORT{i+1} {p["positive_node"]} {p["negative_node"]} 50')
    return '\n'.join(lines+['.control','pre_osdi models/r3_cmc.osdi','set filetype=ascii','set numdgt=17','op','write op.raw all','quit','.endc','.end',''])


def readback_native_bias(scene,reduction,root,*,solver=None):
    root=Path(root);expected=compile_dc_deck(scene,reduction)
    if (root/'circuit.cir').read_text(encoding='ascii')!=expected:raise ValueError('Native separated-bulk deck differs from exact request')
    raw=parse_raw(root/'op.raw');scalar=lambda key:float(raw[key.lower()][0].real)
    potentials={n:scalar(f'v({n})') for n in reduction['terminals']};devices={}
    for d in scene['partition']['devices']:
        devices[d['id']]=dict(terminal_voltages_V={t:potentials[n] for t,n in d['terminals'].items()},
            terminal_currents_into_A={t:scalar(f'i(vs_{d["id"]}_{t})') for t in d['terminals']},
            temperature_C=27.+scalar('v(xq1.t)') if d['id']=='Q1' else 27.)
    op,violations=native_operating_point(scene,devices);ports={p['id']:p for p in scene['ports']}
    supplies={name:dict(positive_node=ports[name]['positive_node'],negative_node=ports[name]['negative_node'],
        voltage_V=potentials[ports[name]['positive_node']]-potentials[ports[name]['negative_node']],
        current_into_source_A=scalar('i(v'+name+')')) for name in ('VCC','VBIAS')}
    return dict(schema=SCHEMA,candidate_id=scene['candidate_id'],binding=candidate_binding(scene),
        geometry_input=deepcopy(reduction['geometry_input']),parameters=deepcopy(scene['parameters']),bias=deepcopy(scene['bias']),
        node_voltages_V=potentials,devices=devices,operating_point=op,operating_point_violations=violations,supplies=supplies,
        total_supply_power_W=sum(-s['voltage_V']*s['current_into_source_A'] for s in supplies.values()),
        gauge_reference=dict(node='RETURN_PAD',voltage_V=potentials['RETURN_PAD'],current_A=scalar('i(vreturn)')),
        solver=deepcopy(solver) if solver else None,native_model_statements_unchanged=True,
        native_evidence_verified=False,physical_eligibility=False,
        status='Separated-bulk diagnostic native bias; interface and refinement evidence required')


def run_native_bias(scene,reduction,root,*,ledger,timeout_seconds=60):
    solver=execute_native(compile_dc_deck(scene,reduction),Path(root),ledger=ledger,
        case='physical60_separated_bulk_DC',resources=dict(dc_points=1,source_rhs=0,frequencies_Hz=[]),
        timeout_seconds=timeout_seconds,family='native_bias',compact_models=True)
    result=readback_native_bias(scene,reduction,root,solver=solver)
    yaml_io.write_yaml(Path(root)/'result.yaml',result,overwrite=False)
    return result


def validate_native_point(scene,reduction,dc):
    """Numerical/source admission for new native linearization, never raw proof."""
    deck=compile_dc_deck(scene,reduction)
    if (not isinstance(dc,dict) or dc.get('schema')!=SCHEMA or dc.get('binding')!=candidate_binding(scene)
            or dc.get('candidate_id')!=scene['candidate_id'] or dc.get('geometry_input')!=reduction['geometry_input']
            or dc.get('parameters')!=scene['parameters'] or dc.get('bias')!=scene['bias']
            or not isinstance(dc.get('solver'),dict)
            or dc['solver'].get('native_executed') is not True
            or set(dc.get('devices',{}))!={d['id'] for d in scene['partition']['devices']}):
        raise ValueError('Matching separated-bulk native DC data required')
    potentials=dc.get('node_voltages_V',{})
    valid=lambda v:type(v) in (int,float) and math.isfinite(v)
    if set(potentials)!=set(reduction['terminals']) or not all(valid(v) for v in potentials.values()):
        raise ValueError('Complete finite separated-bulk node potentials required')
    for device in scene['partition']['devices']:
        point=dc['devices'][device['id']]
        for key in ('terminal_voltages_V','terminal_currents_into_A'):
            values=point.get(key,{})
            if set(values)!=set(device['terminals']) or not all(valid(v) for v in values.values()):
                raise ValueError('Every finite native compact terminal observation required')
        if (not valid(point.get('temperature_C')) or abs(sum(point['terminal_currents_into_A'].values()))>1e-10
                or any(abs(point['terminal_voltages_V'][t]-potentials[n])>1e-10 for t,n in device['terminals'].items())):
            raise ValueError('Native compact KCL, node voltage or temperature differs')
    ports={p['id']:p for p in scene['ports']}
    if not isinstance(dc.get('supplies'),dict) or set(dc['supplies'])!={'VCC','VBIAS'}:
        raise ValueError('Exact VCC/VBIAS supply roster required')
    for name,bias in (('VCC','collector_supply_V'),('VBIAS','base_bias_supply_V')):
        port=ports[name];s=dc.get('supplies',{}).get(name,{})
        actual=potentials[port['positive_node']]-potentials[port['negative_node']]
        if (abs(actual-scene['bias'][bias])>1e-10 or any(s.get(k)!=port[k] for k in ('positive_node','negative_node'))
                or not valid(s.get('voltage_V')) or abs(s['voltage_V']-actual)>1e-10 or not valid(s.get('current_into_source_A'))):
            raise ValueError('Frozen supplies must use their distinct actual return cuts')
    power=sum(-s['voltage_V']*s['current_into_source_A'] for s in dc['supplies'].values())
    gauge=dc.get('gauge_reference',{})
    if (not valid(dc.get('total_supply_power_W')) or power<0
            or abs(dc['total_supply_power_W']-power)>1e-12
            or gauge.get('node')!='RETURN_PAD' or not valid(gauge.get('current_A'))
            or not valid(gauge.get('voltage_V')) or abs(gauge['voltage_V'])>1e-10
            or abs(gauge['voltage_V']-potentials['RETURN_PAD'])>1e-10):
        raise ValueError('Native supply power or gauge reference is inconsistent')
    op,violations=native_operating_point(scene,dc['devices'])
    if violations or dc.get('operating_point_violations')!=[] or dc.get('operating_point')!=op:
        raise ValueError('Actual native terminal point violates candidate limits or declared metadata')
    return deck
