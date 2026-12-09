"""Explicit PA development topology; source preparation, never RF admission.

Repeats the existing C13/R1 source sizing recipes. The open comparison omits
C_FB entirely, not a fictitious near-open resistor or a qualified metal cut.
"""
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import json
import math

from metaclaw_core.rfdesign import units
from metaclaw_core.rfdesign.records import same

VERSION = 'pa-collector-base-ac-feedback-20261004-v1'
FEEDBACK = 'process_pa_ac_feedback_v1'
OPEN = 'process_pa_ac_feedback_open_v1'
FEEDBACK_1K = 'process_pa_ac_feedback_1k_v1'
OPEN_1K = 'process_pa_ac_feedback_1k_open_v1'
POSITIVE_VARIANTS = (FEEDBACK, FEEDBACK_1K)
OMITTED_VARIANTS = (OPEN, OPEN_1K)
VARIANTS = (*POSITIVE_VARIANTS, *OMITTED_VARIANTS)
BASE_VARIANTS = (None, 'process_primitives', 'historical_fixture', 'process_common_substrate')
CAPACITANCE_F = 100e-15
RESISTANCE_OHM = 5000.0


def validate_variant(variant):
    if variant not in (None, *VARIANTS):
        raise ValueError('Unknown PA feedback development recipe')
    return variant


def _length(value):
    """Exact source calculator engineering-length syntax, not caller SPICE."""
    if not isinstance(value, str) or not value.endswith('u'):
        raise ValueError('Source PCell micrometre length required')
    result = float(value[:-1])*1e-6
    if not math.isfinite(result) or result <= 0:
        raise ValueError('Positive source PCell length required')
    return result


def recipe(pdk_source, variant):
    from . import physical_components as pc
    if validate_variant(variant) is None:
        raise ValueError('Explicit feedback or device-omission comparison required')
    cap = pc.capacitor_parameters(pdk_source, CAPACITANCE_F)
    resistance=1000.0 if variant in (FEEDBACK_1K,OPEN_1K) else RESISTANCE_OHM
    resistor = pc.resistor_parameters(pdk_source, resistance)
    rp = resistor['parameters']
    parts = []
    if variant in POSITIVE_VARIANTS:
        parts.append(dict(id='C_FB', primitive_id='ihp_cmim', generator='cmim',
            pcell_parameters=deepcopy(cap['parameters']),
            model_parameters={'w':cap['width_m'], 'l':cap['length_m']},
            connections={'PLUS':'COLLECTOR', 'MINUS':'FB_MID'},
            terminal_map={'PLUS':'PLUS', 'MINUS':'MINUS'},
            requested_value=CAPACITANCE_F, source_estimate=cap['estimated_f'], unit='F'))
    parts.append(dict(id='R_FB', primitive_id='ihp_rhigh', generator='rhigh',
        pcell_parameters=deepcopy(rp),
        model_parameters={'w':_length(rp['w']), 'l':_length(rp['l']),
                          'b':int(rp['b']), 'ps':float(Decimal(rp['ps'][:-1])*Decimal('0.000001'))},
        connections={'1':'FB_MID', '2':'BASE', 'bn':'SUBSTRATE'},
        terminal_map={'1':'PLUS0', '2':'MINUS0'},
        requested_value=resistance, source_estimate=resistor['estimated_ohm'], unit='ohm'))
    return dict(version=VERSION, variant=variant, parts=parts,
        comparison='capacitor_device_omitted' if variant in OMITTED_VARIANTS else 'collector_base_ac_feedback',
        requested={'capacitance_f':CAPACITANCE_F, 'resistance_ohm':resistance},
        omitted_device_ids=['C_FB'] if variant in OMITTED_VARIANTS else [],
        source_recipes=['C13', 'phase_gate_rhigh_1000ohm' if resistance==1000. else 'R1'], temperature_c=25.0,
        physical_interconnect='unconnected', body_access_verified=False,
        model_domain_qualified=False, physical_qualified=False, adopted=False,
        loss_ownership='cap_cmim owns compact series R; rhigh owns compact contact/body effects; external routes unextracted')


def quantities(part):
    return {name:units.quantity(value, '1' if name == 'b' else 'm',
                               'count' if name == 'b' else 'length')
            for name,value in part['model_parameters'].items()}


def _shape_signature(shapes):
    """Translation-invariant full projected masks, including holes and layers."""
    if not shapes:
        raise ValueError('Feedback primitive source masks missing')
    points = [p for s in shapes for p in s['outer_m']]
    origin = [min(p[i] for p in points) for i in (0,1)]
    def ring(points):
        # Projection is metres from a 5nm source grid. Reject off-grid changes.
        result=[]
        for point in points:
            values=[]
            for i in (0,1):
                v=(point[i]-origin[i])/5e-9
                if type(point[i]) not in (float,int) or not math.isfinite(v) or abs(v-round(v))>1e-5:
                    raise ValueError('Feedback source mask is not on the retained fabrication grid')
                values.append(round(v))
            result.append(values)
        return result
    return sorted(json.dumps({'layer':s['layer_id'], 'outer':ring(s['outer_m']),
        'holes':[ring(r) for r in s.get('holes_m',[])]},sort_keys=True) for s in shapes)


def _validate_generated_rhigh(shapes, projection, instance, source, part):
    """Regenerate the actual 1k PCell in memory; exact all-mask/pin comparison.

    This is source geometry consistency, not DRC/extraction or RF admission.
    No output file, native executable or solver is created/launched.
    """
    import pya
    from . import physical_components as pc,process_terminals,process_stack
    if source is None:raise ValueError('Actual local PDK source required for 1k feedback mask validation')
    kl=pya.Layout();kl.dbu=.005;package=pc._pdk(source);stack=process_stack.manifest(source)
    cell,_,pins=process_terminals.generate_pcell(kl,source,package,'rhigh','R_FB',part['pcell_parameters'],stack)
    expected={}
    for index in kl.layer_indices():
        it=cell.begin_shapes_rec(index);it.shape_flags=pya.Shapes.SRegions
        region=pya.Region(it)
        if not region.is_empty():
            info=kl.get_info(index);expected[(info.layer,info.datatype)]=region
    layers={r['id']:r for r in projection['source_layers']};actual={};source_shapes={}
    def integer(value):
        x=value/5e-9
        if type(value) not in (int,float) or not math.isfinite(x) or abs(x-round(x))>1e-5:
            raise ValueError('Feedback mask/pin is off source DBU')
        return round(x)
    for shape in shapes:
        layer=layers[shape['layer_id']];key=(layer['gds_layer'],layer['datatype'])
        source_id=shape['source_shape_id']
        source_geometry=[list(key),shape['outer_m'],shape.get('holes_m',[])]
        if source_id in source_shapes and not same(source_shapes[source_id],source_geometry):
            raise ValueError('Projected source mask copies disagree')
        source_shapes[source_id]=deepcopy(source_geometry)
        polygon=pya.Polygon([pya.Point(*[integer(v) for v in p]) for p in shape['outer_m']])
        for hole in shape.get('holes_m',[]):polygon.insert_hole([pya.Point(*[integer(v) for v in p]) for p in hole])
        actual.setdefault(key,pya.Region()).insert(polygon)
    if not expected or set(actual)!=set(expected):raise ValueError('Actual 1k feedback source mask layers differ')
    def origin(regions):return (min(r.bbox().left for r in regions.values()),min(r.bbox().bottom for r in regions.values()))
    eo=origin(expected);ao=origin(actual)
    et=pya.Trans(0,False,-eo[0],-eo[1]);at=pya.Trans(0,False,-ao[0],-ao[1])
    if any(not (expected[k].transformed(et)^actual[k].transformed(at)).is_empty() for k in expected):
        raise ValueError('Actual 1k feedback masks differ from regenerated PCell')
    for pin in pins:
        rows=[p for p in instance['terminals'] if p['id']==instance['component_id']+'.R_FB.'+pin['terminal']]
        if len(rows)!=1 or rows[0]['physical_layer_id']!=pin['physical_layer_id']:
            raise ValueError('Actual 1k feedback physical pin layer differs')
        def region(points,shift,offset):
            return pya.Region(pya.Polygon([pya.Point(integer(p[0]*1e-6-shift[0])-offset[0],
                integer(p[1]*1e-6-shift[1])-offset[1]) for p in points]))
        if not (region(rows[0]['polygon_um'],instance['translation_m'],ao)^region(pin['polygon_um'],[0.,0.],eo)).is_empty():
            raise ValueError('Actual 1k feedback finite pin differs from regenerated PCell')


def validate_projection(projection, component_id, variant, *, expected_recipe=None, pdk_source=None):
    """Source masks/pin correspondences only, never physical net connectivity."""
    if variant not in (*BASE_VARIANTS,*VARIANTS):
        raise ValueError('Unknown PA source recipe variant')
    if projection is None:
        return
    rows=[i for i in projection['instances'] if i['component_id']==component_id]
    if not rows and variant in BASE_VARIANTS:
        return # Preserve historical inspectable, unplaced source behavior.
    if len(rows)!=1:
        raise ValueError('Exact PA source geometry occurrence required')
    instance=rows[0]; master=projection['masters'][instance['master_id']]
    metadata=master.get('pa_feedback_recipe')
    if variant in VARIANTS:
        if (not isinstance(metadata,dict) or metadata.get('version')!=VERSION
                or metadata.get('variant')!=variant
                or any(metadata.get(k) is not False for k in
                       ('physical_qualified','model_domain_qualified','body_access_verified','adopted'))
                or metadata.get('physical_interconnect')!='unconnected'
                or (expected_recipe is not None and not same(metadata,expected_recipe))):
            raise ValueError('PA feedback source recipe and projection identity differ')
    elif metadata is not None:
        raise ValueError('Baseline geometry contains a PA feedback recipe')
    prefix=master['source_component_id']+'.'
    shapes=master['polygons']+master.get('mask_polygons_2d',[])
    def owned(ident):
        return [s for s in shapes if s.get('source_instance_id')==prefix+ident]
    expected={'R_FB','C_FB'} if variant in POSITIVE_VARIANTS else {'R_FB'} if variant in OMITTED_VARIANTS else set()
    actual={ident for ident in ('C_FB','R_FB') if owned(ident)}
    if actual!=expected:
        raise ValueError('PA feedback source recipe and actual geometry roster differ')
    for ident,reference in [('C_FB','C13'),('R_FB','R1')]:
        if ident not in expected:continue
        if ident=='R_FB' and variant in (FEEDBACK_1K,OPEN_1K):
            if expected_recipe is None or pdk_source is None:raise ValueError('Fresh source recipe required for 1k feedback masks')
            actual_recipe=recipe(pdk_source,variant)
            if not same(expected_recipe,actual_recipe):raise ValueError('1k feedback source recipe changed')
            part=next(p for p in actual_recipe['parts'] if p['id']=='R_FB')
            _validate_generated_rhigh(owned(ident),projection,instance,pdk_source,part)
        elif _shape_signature(owned(ident))!=_shape_signature(owned(reference)):
            raise ValueError('PA feedback masks differ from the frozen repeated C13/R1 source recipe')
        pins={'PLUS':('PLUS','COLLECTOR'),'MINUS':('MINUS','FB_MID')} if ident=='C_FB' else {
            'PLUS0':('1','FB_MID'),'MINUS0':('2','BASE')}
        for name,(model_pin,net) in pins.items():
            terminals=[t for t in instance['terminals'] if t['id']==component_id+'.'+ident+'.'+name]
            if len(terminals)!=1 or terminals[0].get('circuit_binding',{}).get('pin')!=model_pin or terminals[0]['circuit_binding'].get('net')!=net:
                raise ValueError('PA feedback physical pin/source correspondence changed')
    return {'source_masks_consistent':True,'physical_connectivity_verified':False}


def validate_compiled(cell, projection):
    """Additional narrow diagnostic boundary for actual compiled branch leaves."""
    variant=cell['source']['recipe_version'].split('.')[-1]
    if variant not in (*BASE_VARIANTS,*VARIANTS):
        raise ValueError('Unknown compiled PA recipe variant')
    parts={d['local_id']:d for d in cell['devices']}
    expected={'R_FB','C_FB'} if variant in POSITIVE_VARIANTS else {'R_FB'} if variant in OMITTED_VARIANTS else set()
    if set(parts)&{'R_FB','C_FB'} != expected:
        raise ValueError('Compiled PA feedback roster/recipe changed')
    if variant in VARIANTS:
        # Reuse the real generator source, not a caller-provided numerical
        # duplicate. Development diagnostics require this local dependency.
        source=Path(parts['R_FB']['pcell_ref']).resolve(strict=True).parents[1]
        from .whitebox_sources import VERSION as source_version
        if (cell['source']['recipe_version']!=source_version+'.'+variant
                or cell['source']['recipe_id']!='common_emitter_ac_feedback_development'):
            raise ValueError('PA feedback generator recipe identity changed')
        expected_recipe=recipe(source,variant)
        frozen={p['id']:p for p in expected_recipe['parts']}
    else:
        frozen={};expected_recipe=None;source=None
    validate_projection(projection,cell['component_id'],variant,expected_recipe=expected_recipe,pdk_source=source)
    for ident,reference,model,nodes in [
        ('C_FB','C13','cap_cmim',{'PLUS':'COLLECTOR','MINUS':'FB_MID'}),
        ('R_FB','R1','rhigh',{'1':'FB_MID','2':'BASE','bn':'SUBSTRATE'})]:
        if ident not in expected:continue
        part=parts[ident]
        if (part['model_ref']!=model or part['local_connections']!=nodes
                or (not (ident=='R_FB' and variant in (FEEDBACK_1K,OPEN_1K))
                    and not same(part['parameters'],parts[reference]['parameters']))
                or not same(part['parameters'],quantities(frozen[ident]))):
            raise ValueError('Feedback compact model/dimensions/terminals differ from frozen source recipe')
    return variant


def prepare_comparison(project, destination, *, pdk_source, model_root, executable, z_translation_m, feedback_variant=FEEDBACK):
    """Build three fresh source/circuit preparations; allocate/dispatch nothing.

    Each case retains its own geometry identity. The open case is a capacitor
    omission control, not a conductor-gap qualification or an adopted design.
    """
    from metaclaw_core import yaml_io
    from . import physical_design, channel_capsule, channel_circuit
    if feedback_variant not in POSITIVE_VARIANTS:raise ValueError('Explicit positive feedback comparison variant required')
    omitted=OPEN_1K if feedback_variant==FEEDBACK_1K else OPEN
    identity='pa_ac_feedback_1k_' if feedback_variant==FEEDBACK_1K else 'pa_ac_feedback_'
    target=Path(destination).resolve(); target.mkdir(parents=True,exist_ok=False)
    cases=[]
    for name,variant in [('baseline',None),('feedback',feedback_variant),('capacitor_omitted',omitted)]:
        root=target/name;root.mkdir()
        candidate=physical_design.build(project,root/'geometry',pdk_source=pdk_source,
            component_ids=['pa_ch_00','pc_ch_00'],pa_recipe_variant=variant)
        projection=physical_design.geometry_projection(candidate,
            artifact_id=identity+name+'_v1',z_translation_m=z_translation_m)
        capsule=channel_capsule.prepare(project,projection,pdk_source=pdk_source,
            recipe_variant=variant or 'process_primitives')
        channel_capsule.write(capsule,root/'capsule')
        request=channel_circuit.prepare(root/'capsule',root/'circuit',model_root=model_root,executable=executable)
        cases.append({'case':name,'recipe_variant':variant,'request':request,
                      'fit_issues':candidate['fit_issues'],'native_dispatched':False})
    result={'version':VERSION,'cases':cases,'physical_qualified':False,'adopted':False,
            'scope':'25C schematic comparison preparation; geometry unrouted and model validity unestablished'}
    yaml_io.write_yaml(target/'comparison.yaml',result)
    return result
