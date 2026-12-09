"""Explicit physical CMIM output-block version of the two-CE diagnostic.

Preparation generates one actual local process cell and a dimension-identical
compact-model card. It does not place that cell in the PA, route it, or qualify
an RF replacement for the historical 1uF fixture. Native dispatch stays outside.
"""
from copy import deepcopy
from pathlib import Path
import importlib
import json
import math
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same,identifier
from . import amplifier_two_stage as single,amplifier_two_stage_band as band,channel_circuit as cc
from . import physical_components as pc,process_terminals,process_stack,channel_layout as exact

SCHEMA='metahz.rfic-two-ce-output-block-diagnostic/1'
VERSION='two-ce-physical-output-cmim-20261005-v1'
CELL='XS2_C12'
INITIAL_F=100e-15

# An additive policy sidecar: legacy recipe/request/reopen identities stay intact.
COMPACT_SIZING_VERSION='output-cmim-compact-cap-typ-25c-20261005-v1'
COMPACT_SIZING_FILE='compact-coupling-sizing.yaml'


def _compact_cap_source(model_root):
    """Read the exact supported cap_typ branch, not a general SPICE evaluator."""
    import re
    root=Path(model_root).absolute()
    from .amplifier_two_stage_physical import _Witness
    for member in (root,*root.parents):_Witness._plain(member)
    root=root.resolve(strict=True)
    paths=[root/'capacitors_mod.lib',root/'cornerCAP.lib']
    # The ordinary circuit entrypoint takes the directory containing model files.
    if not paths[0].is_file():paths=[root/'ngspice'/p.name for p in paths]
    for path in paths:
        for member in (path,*path.parents):_Witness._plain(member)
        if path.stat().st_size>2*1024**2:raise ValueError('Bounded CMIM compact source required')
    texts=[p.read_text(encoding='latin1') for p in paths]
    active=lambda text:[line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith('*')]
    lines=active(texts[0]);start=lines.index('.subckt cap_cmim PLUS MINUS');end=lines.index('.ends cap_cmim',start)
    expected=['.subckt cap_cmim PLUS MINUS','.param l=7u','.param w=7u','.param mm_ok=0','.param sf=1E-6','.param ic=1E10',
        'R1 PLUS 1 r=55m','.if (ic>1E9)','C1 1 MINUS cmim_core l=l/sf w=w/sf scale=1','.else',
        'C1 1 MINUS cmim_core l=l/sf w=w/sf ic=ic scale=1','.endif','.ends cap_cmim']
    if lines[start:end+1]!=expected or lines.count(expected[0])!=1:raise ValueError('Unsupported cap_cmim wrapper semantics')
    model=[line for line in lines if line.lower().startswith('.model cmim_core ')]
    number=r'([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)'
    match=re.fullmatch(r'\.model cmim_core C \(TC1='+number+r' TC2='+number+r' TNOM='+number+r' CJ=cap_carea CJSW='+number+r'\)',model[0]) if len(model)==1 else None
    if not match:raise ValueError('Unsupported CMIM core capacitance equation')
    tc1,tc2,tnom,edge=map(float,match.groups())
    corner=active(texts[1]);a=corner.index('.LIB cap_typ');b=corner.index('.ENDL cap_typ',a)
    section=corner[a:b+1]
    density=re.fullmatch(r'\.param cap_carea = '+number,section[1]) if len(section)==5 else None
    if not density or section[2:]!=['.param cap_cpara  = 1.0','.include capacitors_mod.lib','.ENDL cap_typ'] or corner.count('.LIB cap_typ')!=1:
        raise ValueError('Unsupported typical capacitor corner')
    area=float(density.group(1))
    if not all(math.isfinite(v) for v in (tc1,tc2,tnom,edge,area)) or min(area,edge)<=0:raise ValueError('Finite positive compact capacitance coefficients required')
    return dict(corner='cap_typ',temperature_c=25.,nominal_temperature_c=tnom,tc1_per_c=tc1,tc2_per_c2=tc2,
        area_f_per_um2=area,perimeter_f_per_um=edge,series_resistance_ohm=.055,
        dimension_semantics='raw model l/w in micrometres; no PCell cmim_lwd addition',
        sources=[dict(path=str(p),text=t) for p,t in zip(paths,texts)])


def _compact_capacitance(source,parameters):
    w,l=(parameters[k]*1e6 for k in ('w','l'))
    dt=source['temperature_c']-source['nominal_temperature_c']
    factor=1+source['tc1_per_c']*dt+source['tc2_per_c2']*dt*dt
    value=(source['area_f_per_um2']*w*l+source['perimeter_f_per_um']*2*(w+l))*factor
    if not all(math.isfinite(v) and v>0 for v in (w,l,factor,value)):raise ValueError('Invalid compact capacitance domain')
    return value


def compact_reactance_recipe(pdk_source,*,minimum_frequency_hz,maximum_series_reactance_ohm,model_root=cc.MODEL_ROOT):
    """New nominal sizing policy; only native two-drive readback can accept X."""
    legacy=reactance_recipe(pdk_source,minimum_frequency_hz=minimum_frequency_hz,maximum_series_reactance_ohm=maximum_series_reactance_ohm)
    source=_compact_cap_source(model_root);root=Path(pdk_source).resolve(strict=True)
    utility=importlib.import_module(pc._pdk(root)+'.ihp.utility_functions')
    tech=json.loads((root/'sg13g2_tech.json').read_text())['techParams'];grid=float(tech['grid'])*1e-6
    if not math.isfinite(grid) or grid<=0:raise ValueError('Actual finite process grid required')
    required=legacy['required_capacitance_f'];dt=25.-source['nominal_temperature_c']
    factor=1+source['tc1_per_c']*dt+source['tc2_per_c2']*dt*dt
    if not math.isfinite(factor) or factor<=0:raise ValueError('Invalid compact temperature factor')
    # Solve a*s^2+4*p*s=C/factor in micrometres, then actual fabrication grid.
    a=source['area_f_per_um2'];p=source['perimeter_f_per_um'];c=required/factor
    side_um=2*c/(4*p+math.sqrt((4*p)**2+4*a*c))
    steps=math.ceil(side_um*1e-6/grid)
    part=None
    for offset in range(3):
        size=(steps+offset)*grid
        if not legacy['recipe']['limits']['cmim_minLW']<=size<=legacy['recipe']['limits']['cmim_maxLW']:
            raise ValueError('Compact sizing exceeds actual process dimension domain')
        candidate=recipe(root,utility.CbCapCalc('C',0,size,size,'cmim'))
        if any(not math.isclose(v,size,rel_tol=0,abs_tol=1e-18) for v in candidate['model_parameters'].values()):raise ValueError('Process grid sizing did not regenerate exact model dimensions')
        if _compact_capacitance(source,candidate['model_parameters'])>=required:part=candidate;break
    if part is None:raise ValueError('Compact sizing cannot satisfy bound on source grid')
    cap=_compact_capacitance(source,part['model_parameters'])
    return dict(schema='metahz.rfic-output-compact-coupling-sizing/1',version=COMPACT_SIZING_VERSION,recipe=part,
        minimum_frequency_hz=float(minimum_frequency_hz),maximum_series_reactance_ohm=float(maximum_series_reactance_ohm),
        required_capacitance_f=required,pcell_estimate_f=part['source_estimate_f'],compact_estimate_f=cap,
        compact_estimated_reactance_ohm=1/(2*math.pi*minimum_frequency_hz*cap),compact_source=source,
        native_two_drive_verification_required=True,model_domain_qualified=False,physical_qualified=False,rf_qualified=False,adopted=False,
        matched_gain_requirement_db=20.,scope='Nominal cap_typ at25C sizing; no RF-domain, gain or physical acceptance')


def prepare_compact_reactance_limited(capsule_root,destination,*,pdk_source,artifact_id,maximum_series_reactance_ohm,model_root=cc.MODEL_ROOT,executable=None):
    """Explicit new preparation path; never changes legacy x5 candidates."""
    from .amplifier_two_stage_physical import _Witness
    witness=_Witness();files=_pcell_files(pdk_source)
    for _,path in files:witness.file(path)
    source=_compact_cap_source(model_root)
    for row in source['sources']:witness.file(Path(row['path']))
    sizing=compact_reactance_recipe(pdk_source,minimum_frequency_hz=min(band.FREQUENCIES),maximum_series_reactance_ohm=maximum_series_reactance_ohm,model_root=model_root)
    request=prepare(capsule_root,destination,pdk_source=pdk_source,artifact_id=artifact_id,capacitance_f=sizing['recipe']['requested_f'],model_root=model_root,executable=executable)
    if not same(request['output_block'],sizing['recipe']) or files!=_pcell_files(pdk_source):raise ValueError('Compact sizing source changed during preparation')
    witness.current();yaml_io.write_yaml(Path(destination)/COMPACT_SIZING_FILE,sizing)
    validate_compact_prepared(destination);witness.current();return request


def validate_compact_prepared(run_dir):
    root=Path(run_dir).resolve(strict=True);request=validate_prepared(root)
    value=yaml_io.read_yaml(root/COMPACT_SIZING_FILE)
    source=yaml_io.read_yaml(root/'source_diagnostic/request.yaml')
    original=next(r['original'] for r in source['snapshots'] if r['path']=='models/cornerCAP.lib')
    expected=compact_reactance_recipe(request['pdk_source'],minimum_frequency_hz=min(band.FREQUENCIES),maximum_series_reactance_ohm=value['maximum_series_reactance_ohm'],model_root=Path(original).parent)
    if not same(value,expected) or not same(value['recipe'],request['output_block']) or source['temperature_c']!=25.:
        raise ValueError('Compact coupling policy/source/temperature changed')
    for row in expected['compact_source']['sources']:
        if (root/'source_diagnostic/models'/Path(row['path']).name).read_text(encoding='latin1')!=row['text']:raise ValueError('Sizing model is not the staged circuit model')
    return value


def _compact_loading_verdict(policy,loading):
    samples=loading['samples']
    if [s['frequency_hz'] for s in samples]!=list(band.FREQUENCIES):raise ValueError('Complete frozen loading frequencies required')
    observed=[]
    for sample in samples:
        if len(sample['independent_drives'])!=2:raise ValueError('Both independent native drives required')
        caps=[]
        for drive in sample['independent_drives']:
            cap=drive['intrinsic_capacitance_from_native_f'];z=drive['series_impedance_ohm_ri']
            if type(cap) not in (int,float) or not math.isfinite(cap) or cap<=0 or len(z)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in z) or z[1]>=0:
                raise ValueError('Finite capacitive native loading required')
            if not math.isclose(cap,policy['compact_estimate_f'],rel_tol=1e-8,abs_tol=0.):raise ValueError('Native capacitance disagrees with frozen compact sizing model')
            if not math.isclose(-z[1],1/(2*math.pi*sample['frequency_hz']*cap),rel_tol=1e-8,abs_tol=0.):raise ValueError('Native capacitance/reactance relation changed')
            caps.append(cap);observed.append(abs(z[1]))
        if not math.isclose(*caps,rel_tol=1e-8,abs_tol=0.):raise ValueError('Independent native drives disagree')
    return dict(status='PASS' if max(observed)<=policy['maximum_series_reactance_ohm'] else 'NOT_MET',
        maximum_observed_reactance_ohm=max(observed),maximum_allowed_reactance_ohm=policy['maximum_series_reactance_ohm'],
        scope='Both native independent drives at the five frozen samples only; no continuous-band or gain acceptance')


def inspect_compact_loading(run_dir):
    """Fresh native readback is mandatory; no caller-provided success report."""
    from .amplifier_two_stage_physical import _Witness
    root=Path(run_dir).resolve(strict=True);witness=_Witness();witness.tree(root)
    frozen=yaml_io.read_yaml(root/'request.yaml');source=yaml_io.read_yaml(root/'source_diagnostic/request.yaml')
    for row in source['snapshots']:witness.file(Path(row['original']))
    files=_pcell_files(frozen['pdk_source'])
    for _,path in files:witness.file(path)
    witness.file(source['command'][0]);witness.current()
    policy=validate_compact_prepared(root);loading=inspect_loading(root);verdict=_compact_loading_verdict(policy,loading)
    if files!=_pcell_files(frozen['pdk_source']):raise ValueError('PCell membership changed during compact loading readback')
    witness.current()
    return dict(schema='metahz.rfic-output-compact-coupling-readback/1',version=COMPACT_SIZING_VERSION,policy=policy,loading=loading,
        native_loading_constraint=verdict,physical_qualified=False,rf_qualified=False,adopted=False,model_domain_qualified=False)


def reactance_recipe(pdk_source,*,minimum_frequency_hz,maximum_series_reactance_ohm):
    """Size a realizable CMIM for an explicit loading constraint, not RF gain.

    The initial100fF was borrowed from C13. This alternate sizing relation is
    specifically the output coupling requirement |Xc|<=Xmax at the band bottom.
    It uses actual process sizing/limits; no ideal inductor or matching claim.
    """
    for name,value in (('minimum_frequency_hz',minimum_frequency_hz),('maximum_series_reactance_ohm',maximum_series_reactance_ohm)):
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:raise ValueError('Finite positive '+name+' required')
    capacitance=1/(2*math.pi*minimum_frequency_hz*maximum_series_reactance_ohm)
    part=recipe(pdk_source,capacitance)
    if part['source_estimate_f']<capacitance:
        root=Path(pdk_source).resolve(strict=True);tech=json.loads((root/'sg13g2_tech.json').read_text())['techParams']
        grid=float(tech['grid'])*1e-6
        if not math.isfinite(grid) or grid<=0:raise ValueError('Actual finite process fabrication grid required')
        utility=importlib.import_module(pc._pdk(root)+'.ihp.utility_functions')
        # Existing arbitrary-C recipe rounds to nearest; this inequality needs
        # the next actual legal grid size, evaluated by the same PDK calculator.
        size=part['model_parameters']['w']+grid
        part=recipe(root,utility.CbCapCalc('C',0,size,size,'cmim'))
    achieved=1/(2*math.pi*minimum_frequency_hz*part['source_estimate_f'])
    if achieved>maximum_series_reactance_ohm:raise ValueError('Quantized process sizing does not meet the requested reactance constraint')
    return dict(schema='metahz.rfic-output-coupling-sizing/1',recipe=part,
        minimum_frequency_hz=float(minimum_frequency_hz),maximum_series_reactance_ohm=float(maximum_series_reactance_ohm),
        required_capacitance_f=capacitance,
        nominal_estimated_reactance_ohm=achieved,relation='C >= 1/(2*pi*f_min*X_max)',
        scope='Nominal process-capacitance sizing only; no PEX, model-band validity or gain acceptance',
        matched_gain_requirement_db=20.,physical_qualified=False,rf_qualified=False,adopted=False)


def prepare_reactance_limited(capsule_root,destination,*,pdk_source,artifact_id,maximum_series_reactance_ohm,model_root=cc.MODEL_ROOT,executable=None):
    """Prepare the existing exact circuit/PCell path; caller owns any dispatch."""
    sizing=reactance_recipe(pdk_source,minimum_frequency_hz=min(band.FREQUENCIES),maximum_series_reactance_ohm=maximum_series_reactance_ohm)
    request=prepare(capsule_root,destination,pdk_source=pdk_source,artifact_id=artifact_id,
        capacitance_f=sizing['recipe']['requested_f'],model_root=model_root,executable=executable)
    if not same(sizing['recipe'],request['output_block']):raise ValueError('Process output-sizing source changed during preparation')
    yaml_io.write_yaml(Path(destination)/'coupling-sizing.yaml',sizing)
    return request


def loading_sample(raw,*,frequency_hz,series_resistance_ohm):
    """Observe the actual internal cap drop using a native independent drive.

    Native phasors use peak amplitudes. This is a local series-path consistency
    check on the explicit compact model, not a physical impedance extraction.
    """
    for value in (frequency_hz,series_resistance_ohm):
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:raise ValueError('Finite positive sample frequency and model resistance required')
    if cc._scalar(raw,'frequency',real=True)!=frequency_hz:raise ValueError('Output-loading frequency differs')
    collector=cc._scalar(raw,'v(s2_collector)');internal=cc._scalar(raw,'v(xs2_c12.1)');port=cc._scalar(raw,'v(rf_out)')
    # VP1 current flows from DUT through RP1 into the external source/load.
    current=cc._scalar(raw,'i(vp1)')
    if abs(current)<=1e-15:raise ValueError('Output loading is unobservable at zero current')
    residual=collector-internal-series_resistance_ohm*current
    scale=max(abs(collector),abs(internal),series_resistance_ohm*abs(current),1e-12)
    if abs(residual)>1e-8*scale:raise ValueError('Internal CMIM resistor/current relation differs from source topology')
    zcap=(internal-port)/current;zseries=(collector-port)/current
    if zcap.imag>=0 or abs(zcap.real)>1e-7*max(abs(zcap),1.):raise ValueError('Observed intrinsic output element is not the admitted capacitive branch')
    effective=-1/(2*math.pi*frequency_hz*zcap.imag)
    ri=lambda value:[float(value.real),float(value.imag)]
    return dict(collector_voltage_ri=ri(collector),external_port_voltage_ri=ri(port),series_current_outward_ri=ri(current),
        intrinsic_cap_voltage_ri=ri(internal-port),series_impedance_ohm_ri=ri(zseries),
        intrinsic_capacitance_from_native_f=effective,compact_series_loss_W=.5*series_resistance_ohm*abs(current)**2,
        collector_branch_power_W=.5*(collector*current.conjugate()).real,
        external_branch_power_W=.5*(port*current.conjugate()).real,
        voltage_identity_absolute_error_V=abs(residual))


def inspect_loading(run_dir):
    """Re-admit saved native outputs and report both-drive collector loading."""
    from .amplifier_two_stage_physical import _Witness
    root=Path(run_dir).resolve(strict=True);witness=_Witness();witness.tree(root)
    frozen=yaml_io.read_yaml(root/'request.yaml');source=yaml_io.read_yaml(root/'source_diagnostic/request.yaml')
    for row in source['snapshots']:witness.file(Path(row['original']))
    files=_pcell_files(frozen['pdk_source'])
    for _,path in files:witness.file(path)
    witness.file(source['command'][0])
    parsed=parse(root);resistance=parsed['model_ownership']['series_resistance_ohm'];samples=[]
    for i,frequency in enumerate(band.FREQUENCIES):
        drives=[loading_sample(single._analysis_raw(root/name),frequency_hz=frequency,series_resistance_ohm=resistance) for name in band.ac_names(i)]
        if not math.isclose(drives[0]['intrinsic_capacitance_from_native_f'],drives[1]['intrinsic_capacitance_from_native_f'],rel_tol=1e-8,abs_tol=0.):raise ValueError('Independent drives disagree on the same linearized output capacitance')
        s22=complex(*parsed['samples'][i]['S_ri'][1][1]);z0=parsed['reference_ohm'][1]
        if abs(1-s22)<=1e-15:raise ValueError('Matched-source output impedance is singular')
        impedance=z0*(1+s22)/(1-s22)
        samples.append(dict(frequency_hz=frequency,independent_drives=drives,
            matched_source_output_impedance_ohm_ri=[impedance.real,impedance.imag],
            matched_transducer_gain_db=parsed['samples'][i]['matched_transducer_gain_db']))
    if files!=_pcell_files(frozen['pdk_source']):raise ValueError('PCell input membership changed during loading readback')
    witness.current()
    return dict(schema='metahz.rfic-output-coupling-loading/1',request=deepcopy(frozen),stage_dc=deepcopy(parsed['stage_dc']),samples=samples,
        scope='Native linearized internal output branch and matched-source external impedance; original50ohm external planes retained',
        physical_qualified=False,rf_qualified=False,adopted=False,
        limitations=['Output matching, plate/access parasitics and coupled interconnect remain unresolved',
            'Branch powers scale with the native1V AC normalization; they are not nonlinear delivered-power or PAE measurements',
            'Changing capacitance does not remove the other unimplemented internal bias/emitter/substrate fixtures',
            'Current model-domain evidence does not qualify59–61GHz physical behavior;20dB requirement unchanged'])


def recipe(pdk_source,capacitance_f=INITIAL_F):
    if type(capacitance_f) not in (int,float) or not math.isfinite(capacitance_f) or capacitance_f<=0:
        raise ValueError('Finite positive physical output-block design variable required')
    root=Path(pdk_source).resolve(strict=True)
    tech=json.loads((root/'sg13g2_tech.json').read_text())['techParams']
    numeric=importlib.import_module(pc._pdk(root)+'.ihp.utility_functions').Numeric
    limits={k:float(numeric(tech[k])) for k in ('cmim_minLW','cmim_maxLW','cmim_minC','cmim_maxC')}
    if any(not math.isfinite(v) or v<=0 for v in limits.values()) or limits['cmim_minLW']>limits['cmim_maxLW'] or limits['cmim_minC']>limits['cmim_maxC']:
        raise ValueError('Actual positive ordered CMIM process limits required')
    if not limits['cmim_minC']<=capacitance_f<=limits['cmim_maxC']:
        raise ValueError('Requested output block exceeds local CMIM capacitance range')
    sized=pc.capacitor_parameters(root,capacitance_f)
    if any(not limits['cmim_minLW']<=sized[k]<=limits['cmim_maxLW'] for k in ('width_m','length_m')) or not limits['cmim_minC']<=sized['estimated_f']<=limits['cmim_maxC']:
        raise ValueError('Generated output block exceeds actual CMIM dimensions/capacitance')
    if tech['cmim_model']!='cap_cmim':raise ValueError('Actual CMIM compact model changed')
    return dict(version=VERSION,id=CELL,model='cap_cmim',generator='cmim',requested_f=float(capacitance_f),source_estimate_f=sized['estimated_f'],
        pcell_parameters=deepcopy(sized['parameters']),model_parameters=dict(w=sized['width_m'],l=sized['length_m']),
        connections={'PLUS':'S2_COLLECTOR','MINUS':'RF_OUT'},physical_terminal_map={'PLUS':'PLUS','MINUS':'MINUS'},limits=limits,
        initial_hypothesis='100fF uses the existing C13 matching/stabilization sizing recipe; not an output matching or 1uF equivalence claim',
        source_recipe='physical_components.capacitor_parameters; rfic_amplifier/layout.py retained C13 100fF',
        ownership={'compact':'cap_cmim owns intrinsic capacitance and compact series resistance once',
            'external':'plate parasitics, access wiring and external coupling require extraction'},
        physical_placement='unplaced_standalone_process_cell',body_access_qualified=False,model_domain_qualified=False,physical_qualified=False,adopted=False)


def topology(original,part):
    if original.get('version')!=single.VERSION or original.get('case')!='baseline':raise ValueError('Exact original two-CE baseline graph required')
    graph=deepcopy(original);leaves=graph['leaves'];ids=[l['id'] for l in leaves]
    if len(ids)!=21 or len(set(ids))!=21 or ids.count('CS2_C12')!=1 or CELL in ids:raise ValueError('Exact original leaf inventory required')
    old=leaves[ids.index('CS2_C12')]
    if old['terminals']!=['S2_COLLECTOR','RF_OUT'] or old['source_leaf_id']!='CC12' or old['ownership']!='unextracted_circuit_fixture' or len(old['source_tail'])!=1 or float(old['source_tail'][0])!=1e-6:
        raise ValueError('Only historical internal 1uF output fixture may be replaced')
    if part['id']!=CELL or part['model']!='cap_cmim' or part['connections']!={'PLUS':'S2_COLLECTOR','MINUS':'RF_OUT'} or set(part['model_parameters'])!={'w','l'}:
        raise ValueError('Actual two-terminal output CMIM correspondence required')
    params=part['model_parameters']
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<=0 for v in params.values()):raise ValueError('Finite process dimensions required')
    tail=['cap_cmim',*[f'{key}={params[key]:.17g}' for key in ('w','l')]]
    leaves[ids.index('CS2_C12')]=dict(id=CELL,stage=2,source_leaf_id='new_physical_output_cmim',terminals=old['terminals'],source_tail=tail,
        ownership='actual_compact_model',card=' '.join([CELL,*old['terminals'],*tail]))
    graph.update(version=VERSION,case='output_block_cmim',parent_version=single.VERSION,output_block=deepcopy(part),
        replaced_leaf=deepcopy(old),topology_change_reason='Replace internal ideal 1uF block by dimension-bound process CMIM; new diagnostic only',
        physical_placement='only_output_cell_generated_no_parent_placement',source_geometry_reused_as_two_stage=False)
    return graph


def _generated(pdk_source,part):
    import pya
    source=Path(pdk_source).resolve(strict=True);layout=pya.Layout();layout.dbu=.005
    stack=process_stack.manifest(source);package=pc._pdk(source)
    cell,parameters,pins=process_terminals.generate_pcell(layout,source,package,'cmim',CELL,part['pcell_parameters'],stack)
    if {p['terminal']:p['layer'] for p in pins}!={'PLUS':'TopMetal1','MINUS':'Metal5'}:raise ValueError('Actual finite CMIM source pins differ')
    terminals=[process_terminals.transform_terminal(pin,component_id='pa_ch_00',device_id=CELL,
        circuit_binding=dict(device=CELL,pin=pin['terminal'],net=part['connections'][pin['terminal']],binding_scope='unrouted source model intent only')) for pin in pins]
    record=dict(schema='metahz.rfic-output-cmim-source/1',version=VERSION,top_cell=CELL,dbu_um=layout.dbu,
        recipe=deepcopy(part),actual_pcell_parameters=parameters,terminals=terminals,
        source_bounds_dbu=[cell.bbox().left,cell.bbox().bottom,cell.bbox().right,cell.bbox().top],
        placement=None,parent_fit_verified=False,physical_routes=[],physical_qualified=False,rf_qualified=False,adopted=False)
    return layout,cell,record


def _pcell_files(pdk_source):
    root=Path(pdk_source).absolute()
    from .amplifier_two_stage_physical import _Witness
    for p in (root,*root.parents):_Witness._plain(p)
    paths=[]
    for p in root.rglob('*'):
        _Witness._plain(p)
        if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':paths.append(p)
    tech=root.parent.parent/'tech'
    extras=[tech/'xsect/sg13g2_for_EM.xs',tech/'sg13g2.lyp',process_stack.layout.ASSETS/'SG13G2.xml']
    for p in extras:
        for member in (p,*p.parents):_Witness._plain(member)
    return [(f'pcell-source/{p.relative_to(root).as_posix()}',p) for p in sorted(paths)]+[(f'pcell-extra/{i}/{p.name}',p) for i,p in enumerate(extras)]


def _models(source_root):
    from .whitebox_sources import validate_compact_model_terms
    path=Path(source_root)/'models/capacitors_mod.lib';text=path.read_text(encoding='latin1')
    validate_compact_model_terms(text, 'cap_cmim')
    return dict(path=str(path),terminal_order=['PLUS','MINUS'],series_resistance_ohm=.055,
        plate_parasitics='external_extraction_required',model_domain_qualified=False)


def _request(root,source,part,graph,pdk_source,snapshots,artifact_id):
    identifier(artifact_id,'development_artifact_id')
    base=band._expected(root,source,'baseline')
    base.update(schema=SCHEMA,version=VERSION,case='output_block_cmim',topology=graph,output_block=part,
        development_artifact_id=artifact_id,
        pdk_source=str(Path(pdk_source).resolve()),pcell_snapshots=snapshots,model_ownership=_models(root/'source_diagnostic'),
        physical_geometry='output-block.gds',physical_record='output-block.yaml',
        geometry_scope='standalone actual CMIM only; original two-stage placement/routing has not adopted it',
        remaining_fixture_leaf_ids=[r['id'] for r in graph['leaves'] if r['ownership']=='unextracted_circuit_fixture'],
        native_dispatched=False,parent_fit_verified=False)
    return base


def prepare(capsule_root,destination,*,pdk_source,artifact_id,capacitance_f=INITIAL_F,model_root=cc.MODEL_ROOT,executable=None):
    identifier(artifact_id,'development_artifact_id')
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    files=_pcell_files(pdk_source)
    if sum(p.stat().st_size for _,p in files)>128*1024**2:raise ValueError('Bounded actual PCell source required')
    captured={str(p):p.read_bytes() for _,p in files}
    if sum(map(len,captured.values()))>128*1024**2:raise ValueError('PCell source changed beyond byte bound')
    source=cc.prepare(capsule_root,root/'source_diagnostic',model_root=model_root,executable=executable)
    original=single.topology((root/'source_diagnostic/source/pa_ch_00.sp').read_text(),'baseline')
    part=recipe(pdk_source,capacitance_f);graph=topology(original,part);layout,cell,physical=_generated(pdk_source,part)
    snapshots=[]
    for name,path in files:
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(captured[str(path)])
        snapshots.append(dict(path=name,original=str(path)))
    if files!=_pcell_files(pdk_source) or any(path.read_bytes()!=captured[str(path)] for _,path in files):raise ValueError('PCell sources changed during generation')
    physical.update(artifact_id=artifact_id,source_binding=deepcopy(source['source_binding']))
    layout.write(str(root/'output-block.gds'));yaml_io.write_yaml(root/'output-block.yaml',physical)
    request=_request(root,source,part,graph,pdk_source,snapshots,artifact_id)
    (root/'circuit.cir').write_text(band.deck(graph),encoding='utf-8',newline='\n')
    yaml_io.write_yaml(root/'request.yaml',request);validate_prepared(root);return request


def validate_prepared(run_dir):
    import pya
    root=Path(run_dir).resolve(strict=True);request=yaml_io.read_yaml(root/'request.yaml',max_bytes=32*1024**2)
    if request.get('schema')!=SCHEMA or request.get('version')!=VERSION:raise ValueError('Explicit new output-block diagnostic required')
    files=_pcell_files(request['pdk_source']);wanted=[dict(path=n,original=str(p)) for n,p in files]
    if not same(wanted,request['pcell_snapshots']):raise ValueError('Exact PCell source closure changed')
    for name,path in files:
        if (root/name).read_bytes()!=path.read_bytes():raise ValueError('PCell source snapshot changed')
    source=cc.validate_prepared(root/'source_diagnostic');part=recipe(request['pdk_source'],request['output_block']['requested_f'])
    graph=topology(single.topology((root/'source_diagnostic/source/pa_ch_00.sp').read_text(),'baseline'),part)
    expected=_request(root,source,part,graph,request['pdk_source'],wanted,request['development_artifact_id'])
    if not same(request,expected) or (root/'circuit.cir').read_text()!=band.deck(graph):raise ValueError('Dimension-bound output topology/deck changed')
    regenerated,cell,physical=_generated(request['pdk_source'],part)
    physical.update(artifact_id=request['development_artifact_id'],source_binding=deepcopy(source['source_binding']))
    if not same(physical,yaml_io.read_yaml(root/'output-block.yaml')):raise ValueError('Physical output-cell metadata changed')
    observed=pya.Layout();observed.read(str(root/'output-block.gds'))
    if observed.dbu!=regenerated.dbu or [c.name for c in observed.top_cells()]!=[CELL]:raise ValueError('Output-cell grid/top changed')
    exact._equal(exact._observed(regenerated,cell,pya.Trans()),exact._observed(observed,observed.cell(CELL),pya.Trans()))
    if files!=_pcell_files(request['pdk_source']):raise ValueError('PCell source membership changed during validation')
    for name,path in files:
        if (root/name).read_bytes()!=path.read_bytes():raise ValueError('PCell source changed during validation')
    cc.validate_prepared(root/'source_diagnostic')
    return request


def parse(run_dir):
    root=Path(run_dir).resolve(strict=True);request=validate_prepared(root);receipt=single._receipt(root,request)
    if {p.name for p in root.glob('*.raw')}-{n for n in request['outputs'] if n.endswith('.raw')}:raise ValueError('Unexpected native plot')
    samples=[];first=None
    for index,frequency in enumerate(band.FREQUENCIES):
        value=single._parse_outputs(root,request,receipt,frequency_hz=frequency,ac_outputs=band.ac_names(index))
        if first is None:first=value
        elif not same(value['stage_dc'],first['stage_dc']) or not same(value['boundary_dc_V'],first['boundary_dc_V']):raise ValueError('Shared DC changed')
        samples.append(dict(frequency_hz=frequency,S_ri=value['S_ri'][0],voltage_ri=value['voltage_ri'][0],current_into_dut_ri=value['current_into_dut_ri'][0],
            matched_transducer_gain_db=value['matched_transducer_gain_db'],frequency_local_linear_stability=value['frequency_local_linear_stability'],
            power_identity_absolute_error_W=value['power_identity_absolute_error_W']))
    return {**deepcopy(request),'execution_receipt':receipt,'samples':samples,'stage_dc':first['stage_dc'],'boundary_dc_V':first['boundary_dc_V'],
        'native_numerical_diagnostics':first['native_numerical_diagnostics'],'model_validity':first['model_validity'],
        'limitations':['New output-block topology, not an RF-equivalent replacement of historical1uF',
            'Only standalone output CMIM masks generated; parent placement, access routes, plate parasitics and loaded extraction absent',
            'Ten other original fixture leaves remain unimplemented; L8 choke and substrate/emitter paths are not physical circuits',
            'Five discrete matched50ohm small-signal samples only; no continuous-band or canonical RF qualification',
            'Model-domain, thermal, antenna load and nonlinear behavior remain unqualified']}
