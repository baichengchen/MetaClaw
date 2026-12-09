"""Process-bound Learning Studio passive capsules, using admitted local PCells.

The worker recomputes a seed with shared/rf-learning/cli.mjs before entry. This
module selects a real primitive; it does not evaluate an ideal target as if it
were the generated device. Native extraction and circuit execution are separate.
"""
from copy import deepcopy
import importlib
import json
import math
from pathlib import Path
import re

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import identifier
from metaclaw_solvers.rfic_amplifier import layout as layout_io
from . import physical_components, process_stack, process_terminals

SCHEMA = 'metahz.learning-process-component/1'
REVISION = 'learning-cmim-process-v1'


def select_target(seed, component_id):
    if (not isinstance(seed, dict) or seed.get('schema') != 'metahz.learning-physical-seed/1'
            or seed.get('physical_qualified') is not False or seed.get('process_binding') is not None):
        raise ValueError('An unqualified canonical Learning Studio physical seed is required')
    identifier(component_id, 'component_id')
    rows = [row for row in seed.get('targets', []) if row.get('component_id') == component_id]
    if len(rows) != 1:
        raise ValueError('Selected component must have exactly one canonical target')
    target = rows[0]
    if target.get('kind') != 'C' or target.get('unit') != 'F':
        raise ValueError('Only the admitted local CMIM capacitor mapping is implemented')
    value = target.get('requested_value')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError('Requested capacitance must be positive and finite in farads')
    return deepcopy(target)


def build(seed, component_id, destination, *, pdk_source, design_binding):
    """Generate a fresh exact mask capsule; no native dispatch or qualification."""
    target = select_target(seed, component_id)
    required = {'project_id', 'design_id', 'design_revision_id', 'architecture',
                'job_id', 'artifact_id', 'component_id'}
    if not isinstance(design_binding, dict) or set(design_binding) != required:
        raise ValueError('Complete authoritative project/job/revision binding required')
    for key, value in design_binding.items():
        # Owned runtime jobs use uuid.hex[:12], including digit-leading IDs.
        # Historical named capsules retain the canonical identifier contract;
        # component/project identities must not inherit the job exception.
        if key == 'job_id' and isinstance(value, str) and re.fullmatch(r'[0-9a-f]{12}', value):
            continue
        identifier(value, key)
    if design_binding['component_id'] != component_id:
        raise ValueError('Selected component differs from the bound component')
    source = Path(pdk_source).resolve(strict=True)
    package = physical_components._pdk(source)
    utility = importlib.import_module(package + '.ihp.utility_functions')
    tech = json.loads((source/'sg13g2_tech.json').read_text())['techParams']
    value = target['requested_value']
    if tech['cmim_model'] != 'cap_cmim':
        raise ValueError('Admitted CMIM compact model identity differs from selected process')
    if not utility.Numeric(tech['cmim_minC']) <= value <= utility.Numeric(tech['cmim_maxC']):
        raise ValueError('Capacitance target outside declared process domain; no clamped substitute')
    sizing = physical_components.capacitor_parameters(source, value)
    stack = process_stack.manifest(source)
    import pya
    native = pya.Layout()
    native.dbu = stack['fabrication_grid_m']*1e6
    cell, parameters, pins = process_terminals.generate_pcell(native, source, package,
        'cmim', 'learning_cmim', sizing['parameters'], stack)
    if parameters['model'] != 'cap_cmim' or {p['terminal'] for p in pins} != {'PLUS', 'MINUS'}:
        raise ValueError('Generated primitive/model/terminal contract differs from CMIM')
    terminals = [process_terminals.transform_terminal(p, component_id=component_id,
        device_id='cmim', circuit_binding={'device':'XC0', 'pin':p['terminal'],
        'net':'P' if p['terminal']=='PLUS' else 'N'}) for p in pins]
    by_name = {p['terminal']:p for p in terminals}
    by_name['PLUS']['reference_terminal_id'] = by_name['MINUS']['id']
    by_name['MINUS']['reference_terminal_id'] = by_name['PLUS']['id']
    for pin in terminals:
        pin['voltage_reference'] = 'P minus N; N is the explicit local return terminal'
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    gds = destination/'geometry.gds'
    native.write(str(gds))
    scene = layout_io.import_gds(gds, layout_io.ASSETS/'SG13G2.xml',
        top_cell=cell.name, source_revision=REVISION)
    # Imported 2D masks are exact; authoritative physical elevations are the
    # source cross-section, not the Academy equivalent electrical stack.
    scene.update(component_id=component_id, design_revision_id=design_binding['design_revision_id'],
        process_stack=stack, terminals=terminals, physical_qualified=False)
    for shape in scene['flattened_shapes']:
        shape.update(instance_id=component_id+'.cmim', ownership='compact_cmim_core',
            external_em_included=False, mapping='exact_source_pcell')
    model_source = source.parents[2]/'ngspice/models/capacitors_mod.lib'
    text = model_source.read_text(encoding='utf-8')
    if '.subckt cap_cmim' not in text.lower():
        raise ValueError('Local CMIM source model card is missing')
    circuit = (f'* Actual generated cmim; {design_binding["artifact_id"]}\n'
        '.subckt learning_cmim P N\n'
        f'XC0 P N cap_cmim w={sizing["width_m"]:.15g} l={sizing["length_m"]:.15g} m=1\n'
        '.ends learning_cmim\n')
    (destination/'component.cir').write_text(circuit, encoding='ascii')
    result = dict(schema=SCHEMA, generator_revision=REVISION, design_binding=deepcopy(design_binding),
        seed=deepcopy(seed), component_id=component_id, target=target, primitive='cmim',
        model='cap_cmim', model_source=str(model_source), process_source=str(source),
        pcell_parameters=parameters, sizing=sizing, terminals=terminals, scene=scene,
        top_cell=cell.name, artifact_id=design_binding['artifact_id'],
        paths={'geometry_gds':'geometry.gds', 'source_netlist':'component.cir',
               'manifest':'component.json', 'scene':'scene.json'},
        evidence_class='GENERATED_PROCESS_GEOMETRY', native_status='NOT_EXECUTED',
        electrical_status='NOT_EXECUTED', physical_qualified=False,
        ownership={'core':'cap_cmim compact model (geometry dimensions bound)',
            'series_resistance':'cap_cmim internal R1; not separately added',
            'plate_to_substrate':'external parasitic extraction required; not in present circuit',
            'access_and_return':'exact finite P/N pin regions; parent routing unextracted',
            'duplicate_em_core':False},
        invalidated_descendants=['prior_native_extraction','prior_electrical_result','prior_em_result'],
        blockers=['NATIVE_RECOGNITION_NOT_EXECUTED','PARENT_ACCESS_UNEXTRACTED',
            'PLATE_SUBSTRATE_PARASITICS_UNEXTRACTED','MODEL_FREQUENCY_DOMAIN_UNQUALIFIED',
            'DRC_NOT_EXECUTED'])
    for name, record in [('scene.json',scene), ('component.json',result), ('seed.json',seed)]:
        (destination/name).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def prepare_native(component_root, *, profile, destination):
    """Lower current process masks through the existing extraction producer."""
    from . import extraction_request, extraction_backend
    root = Path(component_root).resolve(strict=True)
    record = json.loads((root/'component.json').read_text(encoding='utf-8'))
    if record['schema'] != SCHEMA or record['model'] != 'cap_cmim':
        raise ValueError('Unsupported process capsule')
    binding = {k:record['design_binding'][k] for k in
        ('project_id','design_id','design_revision_id','architecture')}
    request = extraction_request.prepare('geometry.gds','component.cir',input_root=root,
        top_cell=record['top_cell'], profile=profile, destination=destination,
        context={'mode':'component_local_with_parent_obligations',
            'parent_obligations':['parent_access_return_unextracted','plate_substrate_parasitics_unextracted']},
        source_binding=binding, geometry_artifact_id=record['artifact_id'],
        component_id='learning_'+record['component_id'], required_families=['cap_cmim'])
    extraction_backend.prepare(request, destination, profile=profile)
    return request


def main():
    """Owned runtime CLI boundary; callers supply server-controlled engine data."""
    import argparse
    from .process_geometry_worker import inspect_engine
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('request', 'seed', 'out', 'result'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    request = yaml_io.read_yaml(args.request, max_bytes=16*1024**2)
    seed = yaml_io.read_yaml(args.seed, max_bytes=1024**2)
    if seed != request['learning']['seed']:
        raise ValueError('Validated seed differs from owned request')
    engine = inspect_engine(request['learning_engine']['geometry_engine'])
    project = request['project']
    binding = dict(project_id=project['project_id'], design_id=project['design_id'],
        design_revision_id=project['revision']['design_revision_id'],
        architecture=project['architecture'], job_id=request['job_id'],
        artifact_id='learning_'+request['job_id'], component_id=request['learning']['component_id'])
    result = build(seed, binding['component_id'], args.out,
        pdk_source=engine['pdk_source'], design_binding=binding)
    with args.result.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
