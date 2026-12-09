"""Prospective initial-mesh phase; not registered with any native entrypoint.

The contained caller must provide its separately reviewed resource_mesh action,
owned save/reopen and final release. This module neither launches Desktop nor
admits a request. It never invokes Analyze or upgrades an initial mesh to a
network/convergence result. The missing resource/P0 integration remains a hold.
"""
from pathlib import Path

from . import hfss60_mesh_stats as stats


def require(value, message):
    if not value:
        raise ValueError(message)


def native_inventory(hfss, *, setup, expected_parts, model_unit):
    """Read exact uncached identities, units and the complete solve-inside roster."""
    require(isinstance(setup, str) and setup and len(set(expected_parts)) == len(expected_parts),
            'Explicit unique native setup/volume roster required')
    project = str(hfss.oproject.GetName())
    design = str(hfss.odesign.GetName())
    require(project == hfss.project_name and design == hfss.design_name,
            'Native project/design identity differs from the owned handle')
    require(list(hfss.odesign.GetModule('AnalysisSetup').GetSetups()) == [setup],
            'Single exact native setup required')
    editor = hfss.odesign.SetActiveEditor('3D Modeler')
    require(editor.GetModelUnits() == model_unit, 'Uncached native model units differ')
    solids = list(editor.GetObjectsInGroup('Solids'))
    require(len(solids) == len(set(solids)) and set(solids) == set(expected_parts),
            'Complete unchanged native volume roster required')
    for name in solids:
        value = editor.GetPropertyValue('Geometry3DAttributeTab', name, 'Solve Inside')
        require(value is True or isinstance(value, str) and value.casefold() == 'true',
                'Every conditional finite volume must remain solve-inside')
    return dict(project=project, design=design, setup=setup,
                expected_parts=list(expected_parts), model_unit=model_unit)


def export_inventory(hfss, *, setup, expected_parts, model_unit, destination,
                     observation_phase, checkpoint):
    """Export one fresh statistics file; no mesh generation or solve occurs."""
    checkpoint()
    binding = native_inventory(hfss, setup=setup, expected_parts=expected_parts, model_unit=model_unit)
    path = Path(destination).absolute()
    require(path.parent.is_dir() and not path.exists() and not path.is_symlink(),
            'Fresh native mesh-statistics destination required')
    require(observation_phase in stats.PHASES, 'Explicit initial-mesh observation phase required')
    returned = hfss.odesign.ExportMeshStats(setup, '', str(path), False)
    checkpoint()
    require(returned is None, 'Native ExportMeshStats returned an unexpected result')
    observed = stats.read_mesh_stats(path, **binding, observation_phase=observation_phase)
    # A retained file is observational data; the caller proves save/reopen and
    # ownership separately, so the pure reader flags intentionally stay false.
    return dict(path=str(path), statistics=observed,
                uncached_identity_unit_volume_readback=True,
                native_statistics_export_observed=True)


def generate_and_observe(hfss, setup, *, expected_parts, model_unit, evidence_dir,
                         resource_contract, host_transaction, bound_runtime,
                         run_id, backend, checkpoint):
    """Call the fixed future resource action, then retain the initial inventory.

    ``backend.generate_mesh_with_resource_contract`` is intentionally absent
    from the current backend. Registration must wait for its independently
    reviewed selection/restore and post-release P0 closure implementation.
    No missing-method fallback or naked GenerateMesh dispatch is permitted.
    """
    action = getattr(backend, 'generate_mesh_with_resource_contract', None)
    require(callable(action), 'Explicit contained resource_mesh action is not integrated')
    require(getattr(setup, 'name', None), 'Actual native setup handle required')
    checkpoint()
    native_inventory(hfss, setup=setup.name, expected_parts=expected_parts, model_unit=model_unit)
    before = backend.solver_error_message_snapshot(hfss)
    receipt = action(hfss, setup, resource_contract=resource_contract,
                     host_dso_transaction=host_transaction, evidence_dir=Path(evidence_dir),
                     run_id=run_id, bound_input_manifest_sha256=bound_runtime['manifest_sha256'],
                     runner_sha256=bound_runtime['manifest']['files']['hfss/runner.py'])
    checkpoint()
    require(isinstance(receipt, dict) and receipt.get('schema') == 'metaclaw.hfss_resource_mesh/1'
            and receipt.get('accepted') is True and receipt.get('setup') == setup.name
            and type(receipt.get('generate_mesh_returncode')) is int
            and receipt['generate_mesh_returncode'] == 0
            and receipt.get('native_analyze_started') is False
            and receipt.get('dso_selection_verified') is True
            and receipt.get('dso_restore_verified') is True,
            'Exact successful initial-mesh resource receipt required')
    require(backend.solver_message_delta(before, backend.solver_error_message_snapshot(hfss)) == [],
            'Fresh native errors appeared during initial mesh generation')
    observed = export_inventory(hfss, setup=setup.name, expected_parts=expected_parts,
        model_unit=model_unit, destination=Path(evidence_dir)/'initial-generated.mstat',
        observation_phase=stats.PHASES[0], checkpoint=checkpoint)
    return dict(resource_mesh=receipt, initial_inventory=observed,
                initial_generate_mesh_observed=True, saved_mesh_persistence_verified=False,
                owned_cleanup_pending=True, mesh_pilot_completed=False,
                solver_execution_verified=False, convergence_verified=False,
                physical_qualification=False, production_admission=False)


def observe_saved_reopen(hfss, *, setup, expected_parts, model_unit, evidence_dir,
                         initial_inventory, checkpoint):
    """Compare a fresh wrapper's inventory; the caller must prove owned reopen."""
    after = export_inventory(hfss, setup=setup, expected_parts=expected_parts,
        model_unit=model_unit, destination=Path(evidence_dir)/'initial-reopened.mstat',
        observation_phase=stats.PHASES[1], checkpoint=checkpoint)
    comparison = stats.compare_saved_mesh_stats(initial_inventory['statistics'], after['statistics'])
    return dict(reopened_inventory=after, comparison=comparison,
                owned_reopen_verified=False, owned_cleanup_pending=True,
                mesh_pilot_completed=False, solver_execution_verified=False,
                physical_qualification=False, production_admission=False)
