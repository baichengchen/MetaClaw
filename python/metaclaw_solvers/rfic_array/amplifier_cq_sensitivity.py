"""Local source-grid CQ pair using canonical edits and the existing band adapter.

No native dispatch or optimizer. Existing measured controls are revalidated;
two new physical-source candidates remain private, unadopted diagnostics.
"""
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.component_models import catalog
from metaclaw_core.rfdesign.design import instance_by_id
from metaclaw_core.rfdesign.project import apply_transaction
from metaclaw_core.rfdesign.records import same
from . import amplifier_two_stage_band as band,channel_circuit as cc
from . import component_mapping,physical_components

SCHEMA='metahz.rfic-cq-source-grid-sensitivity/1'
VERSION='source-grid-cq-pair-20261004-v1'
CID='pa_ch_00'
PAIR=('lower','upper')


def _control_identity(name,value):
    if (value.get('schema')!=band.SCHEMA or value.get('version')!=band.VERSION
        or value.get('case')!=name or not same(value.get('frequencies_hz'),list(band.FREQUENCIES))
        or any(value.get(flag) is not False for flag in ('physical_qualified','adopted',
            'rf_requirement_evaluated','continuous_band_verified'))):
        raise ValueError('Exact measured control case/version/frequencies and false qualification required')
    receipt=value['execution_receipt'];charge=receipt['ledger_receipt']
    if (not isinstance(charge.get('id'),str) or not charge['id']
        or not isinstance(value.get('source_geometry_artifact_id'),str) or not value['source_geometry_artifact_id']):
        raise ValueError('Actual control artifact and execution identity required')
    return {'case':name,'source_binding':deepcopy(value['source_binding']),
        'source_geometry_artifact_id':value['source_geometry_artifact_id'],
        'execution_receipt':deepcopy(receipt),
        'sampled_minimum_matched_transducer_gain_db':value['sampled_minimum_matched_transducer_gain_db']}


def _same_models(reference,candidate):
    """Compare actual captured model bytes and executable, not model labels."""
    reference=Path(reference);candidate=Path(candidate)
    a=cc.validate_prepared(reference/'source_diagnostic')
    b=cc.validate_prepared(candidate/'source_diagnostic')
    names={item['path'] for item in a['snapshots'] if item['path'].startswith('models/')}
    if (a['command'][0]!=b['command'][0] or not names
        or {item['path'] for item in b['snapshots'] if item['path'].startswith('models/')}!=names
        or any(cc._contained(reference/'source_diagnostic',name).read_bytes()!=
               cc._contained(candidate/'source_diagnostic',name).read_bytes() for name in names)):
        raise ValueError('CQ comparison changed executable or actual compact-model closure')


def _cq(project):
    inst=instance_by_id(project['design'],CID)
    return inst['overrides'].get('cq',project['design']['masters'][inst['master_id']]['parameters']['cq'])


def _side_parameters(leaf):
    if leaf['id']!='XS1_CQ' or leaf['terminals']!=['RF_IN','S1_MATCH'] or leaf['source_tail'][0]!='cap_cmim':
        raise ValueError('Exact actual stage1 input capacitor identity required')
    fields=leaf['source_tail'][1:]
    if len(fields)!=2 or {item.split('=')[0] for item in fields}!={'w','l'}:
        raise ValueError('Exact CMIM dimensional parameters required')
    values={item.split('=')[0]:float(item.split('=')[1]) for item in fields}
    if any(not math.isfinite(v) or v<=0 for v in values.values()) or values['w']!=values['l']:
        raise ValueError('Finite square source CQ required')
    return values


def _compare_graph(reference,candidate,side_m):
    """Changing only XS1_CQ dimensions must preserve every other source leaf."""
    a=deepcopy(reference);b=deepcopy(candidate)
    aa=[leaf for leaf in a['leaves'] if leaf['id']=='XS1_CQ']
    bb=[leaf for leaf in b['leaves'] if leaf['id']=='XS1_CQ']
    if len(aa)!=1 or len(bb)!=1:raise ValueError('One exact stage1 CQ required')
    _side_parameters(aa[0]);dimensions=_side_parameters(bb[0])
    for leaf in (aa[0],bb[0]):
        if leaf['card']!=' '.join([leaf['id'],*leaf['terminals'],*leaf['source_tail']]):
            raise ValueError('CQ circuit card differs from inspectable leaf identity')
    if not all(math.isclose(value,side_m,rel_tol=0.,abs_tol=1e-18) for value in dimensions.values()):
        raise ValueError('Compiled CQ differs from frozen snapped source dimensions')
    # Decimal text/unit conversion only:1e-18m is less than one billionth of
    # the admitted5nm source grid. It cannot admit a geometric grid change.
    for key in ('source_tail','card'):bb[0][key]=deepcopy(aa[0][key])
    if not same(a,b):raise ValueError('CQ sensitivity changed another topology leaf or ownership')
    return dimensions


def plan(reference_comparison,*,pdk_source):
    """Reopen actual controls, then freeze exactly adjacent legal source sides."""
    reference=Path(reference_comparison).resolve(strict=True)
    controls={name:band.parse(reference/name) for name in ('baseline','capacitor_omitted_1k')}
    identities={name:_control_identity(name,value) for name,value in controls.items()}
    if len({row['execution_receipt']['ledger_receipt']['id'] for row in identities.values()})!=2:
        raise ValueError('Distinct actual control executions required')
    if len({row['source_geometry_artifact_id'] for row in identities.values()})!=2:
        raise ValueError('Distinct actual control source artifacts required')
    _same_models(reference/'baseline',reference/'capacitor_omitted_1k')
    baseline=controls['baseline'];omitted=controls['capacitor_omitted_1k']
    if not same(baseline['source_binding'],omitted['source_binding']):
        raise ValueError('Measured controls have different canonical source bindings')
    source_root=reference/'baseline/source_diagnostic/source'
    project=yaml_io.read_yaml(source_root/'project.yaml')
    if not same(project,yaml_io.read_yaml(reference/'capacitor_omitted_1k/source_diagnostic/source/project.yaml')):
        raise ValueError('Measured controls differ in canonical project inputs')
    cq=_cq(project)
    if (not isinstance(cq,dict) or cq.get('unit')!='F' or cq.get('quantity_kind')!='capacitance'
            or type(cq.get('value')) not in (int,float) or not math.isfinite(cq['value'])):
        raise ValueError('Canonical finite CQ capacitance required')
    leaf=next(leaf for leaf in baseline['topology']['leaves'] if leaf['id']=='XS1_CQ')
    original=_side_parameters(leaf)['w']
    source=Path(pdk_source).resolve(strict=True)
    compiled=yaml_io.read_yaml(source_root/'whitebox.yaml',max_bytes=16*1024**2)
    cells=[cell for cell in compiled['components'] if cell['component_id']==CID]
    devices=[device for cell in cells for device in cell['devices'] if device['local_id']=='CQ']
    if (len(cells)!=1 or len(devices)!=1 or devices[0]['model_ref']!='cap_cmim'
        or Path(devices[0]['pcell_ref']).resolve(strict=True)!=source/'ihp/cmim_code.py'):
        raise ValueError('Requested PDK source is not the baseline actual CQ generator')
    tech=json.loads((source/'sg13g2_tech.json').read_text(encoding='utf-8'))['techParams']
    grid=float(tech['grid'])*1e-6
    if grid!=5e-9:raise ValueError('Current PA generator requires the retained5nm physical source grid')
    utility=importlib.import_module(physical_components._pdk(source)+'.ihp.utility_functions')
    base_size=physical_components.capacitor_parameters(source,cq['value'])
    if not math.isclose(base_size['width_m'],original,rel_tol=0.,abs_tol=1e-18):
        raise ValueError('Measured baseline CQ no longer matches actual PDK sizing')
    field=next(row for row in catalog('amplifier')['parameters'] if row['parameter']=='cq')
    number=round(original/grid);rows=[]
    for name,offset in zip(PAIR,(-1,1)):
        side=(number+offset)*grid
        requested=float(utility.CbCapCalc('C',0,side,side,'cmim'))
        if not math.isfinite(requested) or not field['minimum']<=requested<=field['maximum']:
            raise ValueError('Adjacent source-grid CQ leaves canonical parameter bounds')
        sized=physical_components.capacitor_parameters(source,requested)
        if (not math.isclose(sized['width_m'],side,rel_tol=0.,abs_tol=1e-18)
                or not math.isclose(sized['length_m'],side,rel_tol=0.,abs_tol=1e-18)):
            raise ValueError('Adjacent source-grid CQ does not roundtrip through actual sizing')
        transaction=component_mapping.candidate_transaction(project,CID,{'cq_ff':requested*1e15},
            idempotency_key='cq_source_grid_'+name+'_v1')
        # The mapper converts through fF. Freeze that actual canonical float,
        # and require it still produces the same physical grid dimensions.
        applied=apply_transaction(project,transaction)
        if applied['status']!='applied':raise ValueError('Canonical CQ transaction rejected: '+str(applied['issues']))
        candidate_value=_cq(applied['project'])['value']
        canonical_size=physical_components.capacitor_parameters(source,candidate_value)
        if not same(canonical_size,sized):
            # desired_f can differ solely due to the existing unit conversion;
            # all generated/model-relevant source fields must remain exact.
            a=deepcopy(canonical_size);b=deepcopy(sized);a.pop('desired_f');b.pop('desired_f')
            if not same(a,b):raise ValueError('Canonical unit conversion changed generated CQ')
        rows.append({'case':name,'source_side_grid_index':number+offset,'side_m':side,
            'requested_f':candidate_value,'sizing':canonical_size,'transaction':transaction,
            'project':applied['project'],'invalidation':applied['invalidation']})
    if not rows[0]['side_m']<original<rows[1]['side_m'] or not rows[0]['requested_f']<cq['value']<rows[1]['requested_f']:
        raise ValueError('Adjacent grid pair must bracket both actual geometry and original requested CQ')
    return {'schema':SCHEMA,'version':VERSION,'reference_comparison':str(reference),'pdk_source':str(source),
        'source_binding':baseline['source_binding'],'source_project':project,'original_requested_f':cq['value'],
        'original_side_m':original,'source_grid_m':grid,'baseline_graph':baseline['topology'],
        'controls':identities,
        'cases':rows,'physical_qualified':False,'adopted':False,'native_dispatched':False,
        'scope':'Adjacent source-grid local CQ difference, not an optimum or a canonical RF verdict'}


def prepare(reference_comparison,destination,*,pdk_source,model_root,executable,z_translation_m):
    from . import physical_design,channel_capsule
    frozen=plan(reference_comparison,pdk_source=pdk_source)
    root=Path(destination).resolve();root.mkdir(parents=True,exist_ok=False)
    yaml_io.write_yaml(root/'plan.yaml',frozen)
    for row in frozen['cases']:
        target=root/row['case'];target.mkdir()
        project=row['project']
        candidate=physical_design.build(project,target/'geometry',pdk_source=pdk_source,
            component_ids=['pa_ch_00','pc_ch_00'])
        projection=physical_design.geometry_projection(candidate,
            artifact_id='pa_cq_grid_'+row['case']+'_v1',z_translation_m=z_translation_m)
        capsule=channel_capsule.prepare(project,projection,pdk_source=pdk_source,recipe_variant='process_primitives')
        channel_capsule.write(capsule,target/'capsule')
        request=band.prepare(target/'capsule',target/'circuit',case='baseline',model_root=model_root,executable=executable)
        _compare_graph(frozen['baseline_graph'],request['topology'],row['side_m'])
    return validate_prepared(root)


def validate_prepared(destination):
    root=Path(destination).resolve(strict=True);frozen=yaml_io.read_yaml(root/'plan.yaml',max_bytes=16*1024**2)
    actual=plan(frozen['reference_comparison'],pdk_source=frozen['pdk_source'])
    if not same(frozen,actual):raise ValueError('Measured controls, PDK recipe or canonical pair changed')
    reference=Path(frozen['reference_comparison'])/'baseline'
    for row in frozen['cases']:
        request=band.validate_prepared(root/row['case']/'circuit')
        _same_models(reference,root/row['case']/'circuit')
        captured=yaml_io.read_yaml(root/row['case']/'circuit/source_diagnostic/source/project.yaml')
        if not same(captured,row['project']):raise ValueError('Candidate canonical project changed')
        _compare_graph(frozen['baseline_graph'],request['topology'],row['side_m'])
    return frozen


def collect(destination):
    root=Path(destination).resolve(strict=True);frozen=validate_prepared(root)
    measured={name:band.parse(root/name/'circuit') for name in PAIR}
    controls={name:band.parse(Path(frozen['reference_comparison'])/name)
              for name in ('baseline','capacitor_omitted_1k')}
    width=frozen['cases'][1]['side_m']-frozen['cases'][0]['side_m']
    samples=[]
    for i,freq in enumerate(band.FREQUENCIES):
        low=measured['lower']['samples'][i]['matched_transducer_gain_db']
        high=measured['upper']['samples'][i]['matched_transducer_gain_db']
        samples.append({'frequency_hz':freq,'lower_gain_db':low,'upper_gain_db':high,
            'finite_difference_gain_db_per_m':(high-low)/width if low is not None and high is not None else None})
    return {'schema':SCHEMA,'version':VERSION,'plan':frozen,'controls':controls,'measured':measured,
        'finite_differences':samples,'physical_qualified':False,'adopted':False,
        'rf_requirement_evaluated':False,'continuous_band_verified':False,
        'scope':'Two measured adjacent-grid candidates, not a derivative certificate or optimizer selection; gain definition remains unresolved'}
