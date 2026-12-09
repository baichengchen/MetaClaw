"""Source-bound extraction from copied, closed native antenna solutions.

The ordinary managed license, process, source and private Job gates still run.
This module never calls Analyze or counts retrieval as a solve. Explicit
auxiliary diagnostics run later in the owned copy with their own solve records;
they cannot replace the original result's analysis ownership.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from . import data_protocol
from . import antenna_adaptive_pass as adaptive_pass

PREFIX = 'hfss/antenna-recovery/'
# These options do not change the original recovered solution. Some request a
# separately recorded auxiliary solve; they are not all postprocessing tasks.
RETAINED_DIAGNOSTIC_KEYS = {'port_profile','port_profile_offset_m','builtin_power_diagnostic',
    'nested_flux_boxes','radiation_flux_box','port_current_contour','trace_rank_diagnostic','copper_mesh_observation',
    'mesh_only_diagnostic','complex_vector_probe','algebraic_diagnostic','adaptive_continuation'}


def require(ok, message):
    if not ok:
        raise ValueError('HFSS retained antenna: ' + message)


def selected(simir):
    design = simir.get('metadata', {}).get('canonical_design', {})
    return design.get('kind') == 'antenna_scene' and 'retained_export' in design['request'].get('hfss_numerics', {})


def validate_proofs(simir, original, report):
    source = deepcopy(simir['metadata']['canonical_design']['request'])
    recovery = source['hfss_numerics'].pop('retained_export')
    original_request=deepcopy(original['metadata']['canonical_design']['request'])
    for key in RETAINED_DIAGNOSTIC_KEYS:
        source['hfss_numerics'].pop(key,None)
        original_request['hfss_numerics'].pop(key,None)
    require(recovery['action'] == 'reopen_existing_solution_only'
        and source == original_request,
        'Recovery must preserve every original scene, source and solve numerical setting')
    require(source['scene']['frequencies_hz'] == [60e9]
        and source['hfss_numerics']['execution_policy'] == 'isolated_readonly_dso_v1'
        and 'resident_fresh_repeats' not in source['hfss_numerics'], 'Recovery scope differs')
    completed=(report.get('status')=='completed' and report.get('success') is True
        and report.get('operational_completion_observed') is True and report.get('error') is None)
    reviewed_failure=(report.get('stage')=='native_exports' and report.get('status')=='failed'
        and (report.get('error') or {}).get('message') in {
            'HFSS aperture observation: Native sample coordinates differ from SI points',
            'Fresh HFSS owned records require an explicit YAML filename'})
    require(completed or reviewed_failure,'Only a completed owned result or reviewed extraction failure is admitted')
    require(not report.get('resident_fresh') and not report.get('fixed_geometry_transitions'),
            'Recovery requires one unambiguous original native solve state')
    require(report.get('construction', {}).get('accepted') is True
        and report.get('native_reopen', {}).get('verified') is True
        and report.get('solved_project_before_exports', {}).get('size', 0) > 0,
        'Native construction, fresh readback or saved solved state missing')
    solves = report.get('setups', [])
    require(len(solves) == 1 and solves[0]['resource_solve'].get('native_analyze_completed') is True
        and solves[0]['resource_solve'].get('accepted') is True, 'Original native solve completion missing')
    release = report.get('release_desktop', {})
    require(release.get('success') is True and release.get('owned_processes_exit_verified') is True
        and release.get('unexpected_new_processes') == []
        and report.get('readonly_resource_closure', {}).get('terminal_verified') is True,
        'Original owned process/configuration closure incomplete')
    if 'adaptive_continuation' in simir['metadata']['canonical_design']['request']['hfss_numerics']:
        # The separately declared continuation control binds its expected donor
        # facts to this bound original. The original numerical identity compared
        # above, including the donor's own batch_resources, is left untouched.
        from . import antenna_adaptive_continuation
        antenna_adaptive_continuation.donor_binding(antenna_adaptive_continuation.selected(simir), original, report)
    # Scientific convergence is deliberately not required for a diagnostic
    # export. It remains an independent qualification, never invented here.


def support(simir):
    if not selected(simir):
        return {}
    if adaptive_pass.selected(simir):
        return adaptive_pass.support(simir)
    root = Path(simir['metadata']['canonical_design']['request']['hfss_numerics']['retained_export']['source_run_root']).resolve(strict=True)
    fixed = {'original.yaml': root/'bound-runtime/hfss/simir_input.yaml',
        'report.yaml': root/'evidence/hfss-run-report.yaml'}
    validate_proofs(simir, *(data_protocol.loads(fixed[key].read_bytes()) for key in ('original.yaml','report.yaml')))
    paths = sorted((root/'project').rglob('*'))
    require(paths and all(not p.is_symlink() and not getattr(p.lstat(),'st_file_attributes',0)&0x400 for p in paths),
        'Retained project contains a reparse path')
    files = [p for p in paths if p.is_file()]
    require(any(p.name == 'CanonicalDesign.aedt' for p in files)
        and any(p.suffix == '.asol' for p in files)
        and any(p.name.startswith('fields.evtrs_') for p in files)
        and not any(p.name.casefold().endswith('.lock') for p in files)
        and 1 < len(files) < 10000 and sum(p.stat().st_size for p in files) < 4*2**30,
        'Closed saved project and actual retained fields required')
    fixed.update({'project/'+p.relative_to(root/'project').as_posix():p for p in files})
    if 'trace_rank_diagnostic' in simir['metadata']['canonical_design']['request']['hfss_numerics']:
        rf_path=root/'exports/antenna-complex-rf.yaml'
        rf=data_protocol.loads(rf_path.read_bytes())
        require(rf.get('frequencies_hz')==[60e9] and rf.get('port_field_observation'),
            'Original native S and aperture observations are required for trace reproduction')
        fixed['reference/antenna-complex-rf.yaml']=rf_path
        for raw in rf['port_field_observation']['native_files']:
            path=Path(raw).resolve(strict=True)
            require(path.is_relative_to(root/'exports/port-field-observation') and not path.is_symlink()
                and path.suffix in ('.pts','.fld'),'Original aperture reference escaped its owned export directory')
            fixed['reference/'+path.name]=path
    return {PREFIX+name:path for name,path in fixed.items()}


def recover_project(simir, bound_runtime, project_path, backend):
    if adaptive_pass.selected(simir):
        return adaptive_pass.recover_project(simir, bound_runtime, project_path, backend)
    def read(name):
        return data_protocol.loads(backend.retained_bound_member(bound_runtime,PREFIX+name)[1])
    original, report = read('original.yaml'), read('report.yaml')
    validate_proofs(simir,original,report)
    target = Path(project_path)
    require(not target.exists(), 'Native recovery must be create-only')
    members = [name for name in bound_runtime['manifest']['files'] if name.startswith(PREFIX+'project/')]
    require(members, 'No immutable recovery project members')
    for name in members:
        relative = Path(name[len(PREFIX+'project/'):])
        require(not relative.is_absolute() and '..' not in relative.parts, 'Retained member escaped')
        _, raw = backend.retained_bound_member(bound_runtime,name)
        destination = target.parent/relative; destination.parent.mkdir(parents=True,exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(raw)
    descriptor=report['solved_project'] if report.get('success') is True else report['solved_project_before_exports']
    require(target.stat().st_size == descriptor['size'], 'Saved project length differs')
    built = deepcopy(report['construction'])
    built['output_sha256'] = backend.sha256_file(target)
    built['retained_solution_reopened_only'] = True
    built['original_native_run_id'] = report['plan']['run_id']
    original_project=Path(descriptor['path']).resolve()
    require(target.resolve()!=original_project,'Recovery target cannot be the original RF evidence project')
    built['retained_copy_lineage']={'original_native_run_id':report['plan']['run_id'],
        'original_project_path':str(original_project),'owned_copy_path':str(target.resolve()),
        'source_project_member':PREFIX+'project/'+target.name,
        'create_only_copy_observed':True,'fresh_solve_performed':False}
    return built


def solution_name(simir):
    """The native solution a validated retained request reads: the solved
    DesignSweep for ordinary recovery, LastAdaptive only for the typed
    adaptive-pass snapshot (its DesignSweep is unsolved and never substituted)."""
    return adaptive_pass.SOLUTION if adaptive_pass.selected(simir) else 'DesignSweep'


def observe_solution(hfss, setup, output_dir, *, simir=None, built=None):
    adaptive = isinstance(built, dict) and adaptive_pass.LINEAGE_KEY in built
    require(simir is None or adaptive_pass.selected(simir) == adaptive,
        'Retained request and copied project lineage disagree')
    if adaptive:
        return adaptive_pass.observe(hfss, setup, output_dir, built)
    from .antenna_isolation import profile_observations
    rosters = {name:list(hfss.osolution.ListVariations(setup.name+' : '+name))
        for name in ('LastAdaptive','DesignSweep')}
    require(all(rosters.values()), 'Copied native solution roster is absent')
    path = Path(output_dir)/'retained-original-solve.prof'
    require(not path.exists(), 'Recovery profile exists')
    returned = hfss.export_profile(setup.name,variation='',output_file=str(path))
    require(Path(str(returned)).resolve() == path.resolve() and path.is_file(), 'Retained profile export failed')
    observation = profile_observations(path.read_text(encoding='latin-1'))
    return {'schema':'metaclaw.hfss-retained-antenna-export/1', 'accepted':True,
        'retained_solution_observed':True, 'native_analyze_completed':False,
        'analyze_setup_returned_true':False, 'fresh_solve_performed':False,
        'native_solution_rosters':rosters, 'profile_path':str(path), **observation,
        'timing_meaning':'original profile is historical; current run costs only preparation, reopen and extraction'}
