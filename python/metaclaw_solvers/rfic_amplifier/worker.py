"""Known local amplifier worker for the existing RFIC durable job service."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import traceback

from metaclaw_core import yaml_io
from metaclaw_core.rfic_amplifier_contract import MODEL_SCHEMA, RESULT_SCHEMA, RUN_ID, validate_project, validate_result
from .source_model import reference_profile


def now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def describe(project=None, *, layout_revision=None):
    """Describe one offered die: the project's, else ``layout_revision``, else the default.

    The source core is the default. The routed die is offered, and becomes the
    default, only while the operator's field evidence names it.
    """
    profile = reference_profile()
    profile.setdefault('capabilities', {})
    from .run_policy import remaining_allowance
    allowance = remaining_allowance()
    for analysis, family in (('dc_ac','circuit'),('nonlinear','nonlinear')):
        if profile['capabilities'][analysis]['ready'] and not allowance['families'][family]['allowed']:
            profile['capabilities'][analysis] = dict(ready=False, reason=
                f'Native {analysis} qualification passed; this task\'s finite {family} execution allowance is exhausted. Saved results remain available. A new operator allocation is required for another run.')
    for kind in ('passive_em','fields'):
        profile['capabilities'].setdefault(kind, {'ready':False,'reason':'No qualified native die-core extraction and complex field basis.'})
    from .run_policy import EVIDENCE
    from .runtime_config import qualification_root
    diagnostic_path = qualification_root(EVIDENCE)/'layout-em/native-refinement.yaml'
    passive_diagnostic = None
    if diagnostic_path.is_file():
        diagnostic = yaml_io.read_yaml(diagnostic_path)
        passive_diagnostic = {key:diagnostic.get(key) for key in (
            'native_execution','temporal_decay','geometry_fidelity','complete_Nport_and_field_basis','admitted_for_circuit_or_UI_fields')}
        if diagnostic.get('admitted_for_circuit_or_UI_fields') is False:
            profile['capabilities']['passive_em'] = dict(ready=False, reason=
                'Native openEMS core diagnostics completed, but unresolved via solids fail geometry fidelity. No qualified complete four-port extraction is available.')
            profile['capabilities']['fields'] = dict(ready=False, reason=
                'Native diagnostic E/H exists, but unresolved vias, the incomplete four-port basis and unqualified device reference planes prevent a circuit-driven physical overlay.')
    field_fallback = profile['capabilities']['fields']
    model = dict(schema=MODEL_SCHEMA, project=profile['project'],
                 admitted_settings=profile['admitted_settings'], capabilities=profile['capabilities'],
                 solver=profile.get('solver',{}), sources=profile.get('sources',[]),
                 circuit={'instances':profile.get('instances',[]),'nets':profile.get('nets',[])},
                 readiness={**profile.get('readiness',{}),'passive_diagnostic':passive_diagnostic}, run_allowance=allowance, coverage={}, layout=None,
                 limitations=list(profile.get('readiness',{}).get('limitations',[])))
    field_evidence = qualification_root(EVIDENCE)/'field-overlay'
    try:
        from . import layout as layouts
        requested = project.get('layout_revision') if isinstance(project, dict) else layout_revision
        layout = routed_field_die_layout(field_evidence) if requested in (None, layouts.CANDIDATE_REVISION) else None
        if layout is not None:
            # The routed die is one fixed geometry: it carries the preset
            # physical parameters and admits no physical edit.
            model['project']['layout_revision'] = layout['source']['revision_id']
            layout['parameters'] = deepcopy(model['project']['physical_parameters'])
            for key in [key for key in model['admitted_settings'] if key.startswith('physical_parameters.')]:
                del model['admitted_settings'][key]
        else:
            layout = layouts.resolve_layout({} if project is None else project['physical_parameters'])
        model['layout'] = layout
        # The layout producer explicitly qualifies any supported physical edit.
        if 'default_parameters' in layout:
            model['project']['physical_parameters'] = deepcopy(layout['default_parameters'])
        model['admitted_settings'].update(layout.get('admitted_settings',{}))
        model['coverage'].update(layout.get('coverage',{}))
    except (ImportError, FileNotFoundError) as exc:
        model['limitations'].append('Layout import unavailable: '+str(exc))
    if project is not None:
        model['project'] = validate_project(project,model)
    model['capabilities']['fields'], overlay = field_overlay_capability(
        model['layout'], model['project'], field_evidence, field_fallback)
    if overlay is not None:
        model['field_overlay'] = overlay
    return model


def layout_geometry_revision(layout):
    """The identity of the geometry this model displays; a changed variant has its own."""
    if not isinstance(layout, dict):
        return None
    variant = layout.get('variant') if isinstance(layout.get('variant'), dict) else {}
    return variant.get('geometry_revision') or layout.get('source', {}).get('revision_id')


def routed_field_die_layout(evidence):
    """The routed die's layout, offered only while the field evidence names that die.

    No manifest, an unreadable one, another die's basis or a routed asset of a
    different geometry revision all return None: the source core stays displayed.
    """
    from .fields import ROUTED_FIELD_DIE
    path = Path(evidence)/'manifest.yaml'
    if not path.is_file():
        return None
    try:
        manifest = yaml_io.read_yaml(path, max_bytes=256*1024)
        if manifest['basis']['geometry_revision'] != ROUTED_FIELD_DIE:
            return None
        from .layout import resolve_candidate_layout
        layout = resolve_candidate_layout()
    except (ValueError, KeyError, TypeError, OSError):
        return None
    return layout if layout_geometry_revision(layout) == ROUTED_FIELD_DIE else None


def field_overlay_capability(layout, project, evidence, fallback):
    """Admit the circuit-driven overlay only on its exact die, run, ports and settings.

    Returns ``(capability, artifact)``. Any missing evidence, mismatch or
    numerical refusal leaves the capability not ready and the artifact absent.
    """
    from .fields import CIRCUIT_SETTINGS, ROUTED_FIELD_DIE, circuit_driven_overlay, load_field_evidence
    refuse = lambda reason: (dict(ready=False, reason=reason), None)
    if not (evidence/'manifest.yaml').is_file():
        return dict(fallback), None
    revision = layout_geometry_revision(layout)
    if revision != ROUTED_FIELD_DIE:
        return refuse(f'The coupled field basis belongs to routed die {ROUTED_FIELD_DIE}. '
                      f'This model shows {revision or "no geometry"}, so no field is drawn on it.')
    try:
        flat = {**project['analysis'], **project['source'], **project['parameters']}
        settings = {key: flat[key] for key in CIRCUIT_SETTINGS}
        manifest, columns = load_field_evidence(evidence)
        artifact = circuit_driven_overlay(manifest, columns, geometry_revision=revision,
            physical_parameters=layout.get('parameters', project['physical_parameters']), circuit_settings=settings)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        return refuse(f'Circuit-driven field overlay refused: {exc}')
    return dict(ready=True, reason=''), artifact


def execute(directory):
    from .circuit import run_circuit
    directory = directory.resolve(strict=True)
    request = yaml_io.read_yaml(directory/'request.yaml',max_bytes=128*1024)
    if not RUN_ID.fullmatch(directory.name) or request.get('run_id') != directory.name or not RUN_ID.fullmatch(request.get('input_id','')):
        raise ValueError('Invalid runtime-owned amplifier directory or request identity')
    requested = request['project'].get('layout_revision') if isinstance(request.get('project'),dict) else None
    reference = describe(layout_revision=requested if isinstance(requested,str) else None)
    project = validate_project(request['project'],reference)
    if not reference['capabilities'][project['analysis']['kind']]['ready']:
        raise RuntimeError('Requested native amplifier analysis is unavailable')
    cancel = lambda: (directory/'cancel.requested').exists()
    if cancel():
        raise RuntimeError('Cancelled before native execution')
    yaml_io.write_yaml(directory/'input.yaml',project,overwrite=(directory/'input.yaml').exists())
    resolved_model = describe(project)
    yaml_io.write_yaml(directory/'model-snapshot.yaml',resolved_model,max_bytes=16*1024*1024)
    native = run_circuit(project,directory,cancel_check=cancel)
    if cancel():
        raise RuntimeError('Cancelled after native execution; result not admitted')
    artifacts = {}
    native_paths = native.pop('artifacts',[])
    if isinstance(native_paths,dict):
        native_paths = [v.get('path',k) if isinstance(v,dict) else v for k,v in native_paths.items()]
    for index, item in enumerate(native_paths):
        if isinstance(item,dict):
            item = item['path']
        path = Path(item)
        if not path.is_absolute():
            path = directory/path
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(directory) or path.stat().st_size > 128*1024*1024:
            raise ValueError('Native artifact is missing or outside the immutable run')
        if path.parent != directory:
            destination = directory/f'native-{index:03d}-{path.name}'
            shutil.copyfile(path,destination)
            path = destination
        artifacts[path.name] = {'path':path.name,'bytes':path.stat().st_size}
    for name in ('model-snapshot.yaml','input.yaml'):
        artifacts[name] = {'path':name,'bytes':(directory/name).stat().st_size}
    result = dict(schema=RESULT_SCHEMA,run_id=request['run_id'],input_id=request['input_id'],
                  project=project,created_at=now(),**native,artifacts=artifacts)
    validate_result(result,project,request['run_id'],request['input_id'])
    yaml_io.write_yaml(directory/'result.yaml',result,max_bytes=16*1024*1024)
    yaml_io.write_yaml(directory/'run.yaml',dict(schema='metahz.rfic-amplifier-run/v1',
        run_id=request['run_id'],input_id=request['input_id'],project_revision=project['revision'],
        created_at=request['created_at'],updated_at=now(),status='running',calculation_status='completed',
        solver=native['solver'],admission='Calculation complete; parent admission pending.'),max_bytes=512*1024)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--describe',action='store_true')
    parser.add_argument('--candidate',action='store_true',help='Describe the separate unqualified PDK layout candidate')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--project',type=Path)
    args = parser.parse_args(argv)
    try:
        if args.candidate and args.output and not args.describe and not args.run_dir and not args.project:
            from .layout import resolve_candidate_layout
            yaml_io.write_yaml(args.output,resolve_candidate_layout(),max_bytes=16*1024*1024)
        elif args.describe and args.output and not args.run_dir and not args.candidate:
            project = yaml_io.read_yaml(args.project,max_bytes=128*1024) if args.project else None
            yaml_io.write_yaml(args.output,describe(project),max_bytes=16*1024*1024)
        elif args.run_dir and not args.describe and not args.candidate and args.output is None and args.project is None:
            execute(args.run_dir)
        else:
            parser.error('Use --run-dir, --describe --output [--project], or --candidate --output')
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
